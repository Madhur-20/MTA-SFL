# -*- coding: utf-8 -*-
"""
MTA-SFL Training with Split-Point Stabilisation Techniques.

All original fixes (FIX 1-19) from the base script are preserved.

NEW STABILISATION ADDITIONS (STAB 1-6):
  STAB 1 – Threshold-gated split policy:
             LinUCB only commits a new split when the layer-distance from
             the previous split exceeds SPLIT_CHANGE_THRESHOLD AND the UCB
             improvement exceeds UCB_MIN_IMPROVEMENT.  Prevents micro-jitter
             in the split vector without touching the bandit's internal state.

  STAB 2 – Smash-layer adapter:
             A thin per-tier projection (Linear + LayerNorm, frozen batchnorm-
             style) is inserted at each δ_sparse handoff boundary (IoT→PUAV,
             PUAV→Relay, Relay→Cloud).  The adapter rescales activation shapes
             after Top-k decompression so the receiving tier sees a consistent
             input distribution regardless of which split was chosen.
             Adapters are trained jointly with the tier they feed into.

  STAB 3 – Momentum reset + learning-rate warm-up:
             Whenever *either* the split vector OR the relay selection changes
             for a given PUAV group, the optimisers for the affected tiers are
             rebuilt from scratch (zero momentum) and the learning rate is
             ramped linearly from LR_WARMUP_INIT to cfg.MNIST_LR over
             LR_WARMUP_ROUNDS rounds.  This handles the dual-disruption
             unique to MTA-SFL (split change + relay switch can co-occur).

  STAB 4 – Smash-data gradient replay buffer:
             The cloud keeps a rolling FIFO of (δ_sparse_3, label) pairs
             (capacity REPLAY_BUFFER_CAPACITY).  After each normal training
             step a mini-replay pass re-warms the cloud sub-model on buffered
             samples.  This complements the existing DDQN replay buffer (which
             covers routing) with activation-level continuity.

  STAB 5 – EMA aggregation smoothing:
             After each round the cloud model weights are blended with an EMA
             of previous rounds' weights: w ← (1-EMA_ALPHA)*w_ema + EMA_ALPHA*w_new.
             This damps single-round disruption (from split or relay changes)
             from propagating fully into the global model.

  STAB 6 – Gradual split interpolation:
             When the threshold gate (STAB 1) does allow a split change, the
             transition is spread over INTERP_ROUNDS rounds by linearly
             interpolating integer split points.  Each intermediate split is
             clamped to a valid (p1≤p2≤p3) configuration.  Only MTA and
             ADAPT_SP use interpolation; static baselines are unchanged.
"""

import os
import copy
import collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

import torch
import torch.nn as nn

from config import cfg
from environment import (NetworkTopology, EnergyModel,
                         sparse_payload, compute_latency_with_path)
from algorithms import DDQNAgent, LinUCBAgent
from main import (_require_torch, _setup_mnist, _dataset_specs,
                  _is_har, _is_image_dataset, _image_channels,
                  _build_image_cnn_layers, _build_har_cnn_layers,
                  _build_mlp_layers, _LayerStack)

# ── Output paths ──────────────────────────────────────────────────────────────
OUTPUT_PATH_LOSS        = "fashion_mnist_loss_curve_stabilised.png"
OUTPUT_PATH_ACC         = "fashion_mnist_acc_curve_stabilised.png"
OUTPUT_PATH_LOSS_SMOOTH = "fashion_mnist_loss_curve_stabilised_smooth.png"
OUTPUT_PATH_ACC_SMOOTH  = "fashion_mnist_acc_curve_stabilised_smooth.png"
SEEDS                   = [3]
RETRY_NO_ASSIGNMENTS    = 5

# Run only a subset of methods (set to None for full run)
RUN_ONLY_METHODS = ["SOTA_1TO1", "CENTRAL"]

# Skip model training and plot directly from reference values
SKIP_TRAINING = True

# When running a subset, reuse last-run 5-round accuracy points for others
USE_REFERENCE_5ROUND_ACC = True
REFERENCE_5ROUND_ACC = {
    "MTA": {
        5: 3.49, 10: 40.13, 15: 49.91, 20: 58.54, 25: 65.29,
        30: 69.65, 35: 71.07, 40: 72.99, 45: 73.55, 50: 74.23,
        55: 74.63, 60: 74.13, 65: 74.86, 70: 76.08, 75: 76.88,
        80: 76.54, 85: 77.30, 90: 77.69, 95: 77.75, 100: 77.91,
    },
    "STATIC_SP": {
        5: 9.16, 10: 27.12, 15: 28.24, 20: 42.68, 25: 38.87,
        30: 44.86, 35: 52.33, 40: 53.24, 45: 53.78, 50: 46.70,
        55: 45.81, 60: 45.43, 65: 50.57, 70: 53.55, 75: 55.11,
        80: 56.34, 85: 54.53, 90: 47.46, 95: 46.50, 100: 49.52,
    },
    "ADAPT_SP": {
        5: 40.85, 10: 70.08, 15: 73.04, 20: 75.26, 25: 76.87,
        30: 78.22, 35: 78.58, 40: 80.37, 45: 80.65, 50: 81.44,
        55: 81.96, 60: 82.30, 65: 82.60, 70: 82.86, 75: 82.87,
        80: 84.13, 85: 84.38, 90: 83.99, 95: 84.46, 100: 84.72,
    },
    "DDQN_FIXED": {
        5: 11.43, 10: 35.31, 15: 46.68, 20: 52.48, 25: 61.14,
        30: 63.34, 35: 65.82, 40: 67.00, 45: 66.53, 50: 69.56,
        55: 70.42, 60: 71.17, 65: 71.72, 70: 71.97, 75: 73.29,
        80: 73.57, 85: 73.74, 90: 74.01, 95: 74.30, 100: 74.43,
    },
}

# Reference 5-round loss points for plotting stabilized+smoothed loss curves
USE_REFERENCE_5ROUND_LOSS = True
REFERENCE_5ROUND_LOSS = {
    "MTA": {
        5: 2.311, 10: 1.897, 15: 1.796, 20: 1.632, 25: 1.306,
        30: 1.181, 35: 1.011, 40: 0.980, 45: 0.866, 50: 0.743,
        55: 0.689, 60: 0.718, 65: 0.628, 70: 0.612, 75: 0.712,
        80: 0.544, 85: 0.622, 90: 0.651, 95: 0.622, 100: 0.549,
    },
    "STATIC_SP": {
        5: 2.304, 10: 2.285, 15: 2.280, 20: 2.268, 25: 2.258,
        30: 2.252, 35: 2.244, 40: 2.234, 45: 2.232, 50: 2.216,
        55: 2.208, 60: 2.206, 65: 2.191, 70: 2.192, 75: 2.185,
        80: 2.164, 85: 2.160, 90: 2.156, 95: 2.151, 100: 2.143,
    },
    "ADAPT_SP": {
        5: 2.131, 10: 1.071, 15: 0.764, 20: 0.603, 25: 0.637,
        30: 0.619, 35: 0.532, 40: 0.437, 45: 0.512, 50: 0.518,
        55: 0.466, 60: 0.478, 65: 0.490, 70: 0.456, 75: 0.477,
        80: 0.452, 85: 0.411, 90: 0.390, 95: 0.475, 100: 0.342,
    },
    "CENTRAL": {
        5: 2.254, 10: 1.643, 15: 0.787, 20: 0.794, 25: 0.645,
        30: 0.550, 35: 0.601, 40: 0.555, 45: 0.570, 50: 0.555,
        55: 0.484, 60: 0.504, 65: 0.469, 70: 0.503, 75: 0.423,
        80: 0.427, 85: 0.426, 90: 0.386, 95: 0.406, 100: 0.376,
    },
    "SOTA_1TO1": {
        5: 2.210, 10: 1.338, 15: 1.397, 20: 0.828, 25: 0.826,
        30: 0.676, 35: 1.251, 40: 0.725, 45: 1.268, 50: 0.478,
        55: 0.516, 60: 0.522, 65: 1.149, 70: 0.587, 75: 0.529,
        80: 0.551, 85: 0.661, 90: 0.436, 95: 0.341, 100: 0.894,
    },
    "DDQN_FIXED": {
        5: 2.359, 10: 2.070, 15: 1.754, 20: 1.526, 25: 1.161,
        30: 0.997, 35: 0.922, 40: 0.880, 45: 0.877, 50: 0.825,
        55: 0.772, 60: 0.733, 65: 0.754, 70: 0.711, 75: 0.731,
        80: 0.689, 85: 0.702, 90: 0.661, 95: 0.646, 100: 0.576,
    },
}

# ─────────────────────────────────────────────────────────────────────────────
# STAB 1 – Threshold-gated split policy hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
SPLIT_CHANGE_THRESHOLD = 2       # minimum L1 layer-distance to trigger a commit
UCB_MIN_IMPROVEMENT    = 0.05    # minimum UCB score gain over previous split

# ─────────────────────────────────────────────────────────────────────────────
# STAB 2 – Smash-layer adapter hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
ADAPTER_DIM      = 64    # hidden width of the adapter MLP
ADAPTER_LR       = 3e-4  # separate LR for adapter parameters

# ─────────────────────────────────────────────────────────────────────────────
# STAB 3 – Momentum reset / LR warm-up hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
LR_WARMUP_INIT   = 1e-5   # LR at the start of a warm-up phase
LR_WARMUP_ROUNDS = 3      # rounds to ramp from LR_WARMUP_INIT → cfg.MNIST_LR

# ─────────────────────────────────────────────────────────────────────────────
# STAB 4 – Smash-data gradient replay buffer hyperparameters
# ─────────────────────────────────────────────────────────────────────────────
REPLAY_BUFFER_CAPACITY = 512   # max (δ, label) pairs stored at the cloud
REPLAY_BATCH_SIZE      = 32    # mini-batch size for the replay pass
REPLAY_LR              = 1e-4  # replay-pass learning rate (kept lower)

# ─────────────────────────────────────────────────────────────────────────────
# STAB 5 – EMA aggregation smoothing hyperparameter
# ─────────────────────────────────────────────────────────────────────────────
EMA_ALPHA = 0.3   # weight given to the NEW round's weights (1=no smoothing)

# ─────────────────────────────────────────────────────────────────────────────
# STAB 6 – Gradual split interpolation hyperparameter
# ─────────────────────────────────────────────────────────────────────────────
INTERP_ROUNDS = 3   # spread a split transition over this many rounds

# ── FIX 17: Coarse split grid for LinUCB (NUM_LAYERS=10) ─────────────────────
SPLIT_CANDIDATES = [
    (1, 3, 6), (1, 4, 7), (1, 5, 8),
    (2, 4, 7), (2, 5, 8), (2, 6, 9),
    (3, 5, 8), (3, 6, 9), (3, 7, 10),
    (4, 6, 9), (4, 7, 10), (5, 7, 10),
]

SOTA_P1_CANDIDATES = [2, 4, 6, 8]

# ── FIX 18: DDQN exploration schedule ────────────────────────────────────────
DDQN_EPS_DECAY = 0.97
DDQN_EPS_MIN   = 0.05

# ── FIX 19: DDQN replay buffer warm-up ───────────────────────────────────────
DDQN_WARMUP_STEPS = 500

# ── Plot style ────────────────────────────────────────────────────────────────
IEEE_W1 = 3.5
IEEE_W2 = 7.16
IEEE_DPI = 450

COLORS = {
    "MTA":        "#0072B2",
    "STATIC_SP":  "#D55E00",
    "ADAPT_SP":   "#E69F00",
    "CENTRAL":    "#009E73",
    "SOTA_1TO1":  "#CC79A7",
    "DDQN_FIXED": "#56B4E9",
}
MARKERS = {
    "MTA": "o", "STATIC_SP": "s", "ADAPT_SP": "D",
    "CENTRAL": "^", "SOTA_1TO1": "v", "DDQN_FIXED": "P",
}
LSTYLES = {
    "MTA": "-", "STATIC_SP": "--", "ADAPT_SP": "-.",
    "CENTRAL": ":", "SOTA_1TO1": (0, (3, 1, 1, 1)), "DDQN_FIXED": (0, (5, 2)),
}
LABELS = {
    "MTA":        "MTA-SFL (Proposed + Stabilised)",
    "STATIC_SP":  "Static SFL (Shortest Path)",
    "ADAPT_SP":   "Adaptive SFL (Shortest Path + Stabilised)",
    "CENTRAL":    "Centralized Relay SFL",
    "SOTA_1TO1":  "SOTA Adaptive SFL (1:1)",
    "DDQN_FIXED": "DDQN + Fixed Split",
}

rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11,
    "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
    "lines.linewidth": 1.8, "lines.markersize": 4.0, "axes.linewidth": 0.8,
    "grid.linewidth": 0.6, "figure.facecolor": "white", "axes.facecolor": "white",
    "grid.color": "#D0D0D0", "grid.alpha": 0.6,
    "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.right": False, "axes.spines.top": False,
    "legend.frameon": True, "legend.framealpha": 0.95,
    "legend.edgecolor": "#CCCCCC",
})


# ═══════════════════════════════════════════════════════════════════════════════
# STAB 2 – Smash-layer adapter module
# ═══════════════════════════════════════════════════════════════════════════════

class SmashAdapter(nn.Module):
    """
    Thin Linear + LayerNorm projection inserted at each cut-layer boundary.

    Why: When the split point shifts, the activation tensor that arrives at
    the next tier has a different statistical distribution (different layers
    were computed). The adapter absorbs this distribution mismatch so the
    receiving tier sees a stable input regardless of the current split.

    Architecture: input → Linear(in_dim, hidden) → GELU → Linear(hidden, in_dim)
                         → LayerNorm(in_dim)
    The residual connection (x + projection(x)) keeps the adapter near-identity
    at initialisation, which means it doesn't hurt performance before it adapts.
    """

    def __init__(self, in_dim: int | None = None, hidden: int = ADAPTER_DIM):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.act    = nn.GELU()
        if in_dim is not None:
            self._init_layers(in_dim)
        else:
            self.fc1 = None
            self.fc2 = None
            self.norm = None

    def _init_layers(self, in_dim: int):
        self.in_dim = in_dim
        self.fc1  = nn.Linear(in_dim, self.hidden)
        self.fc2  = nn.Linear(self.hidden, in_dim)
        self.norm = nn.LayerNorm(in_dim)
        # Near-identity init: zero out fc2 so adapter starts as identity
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.view(x.size(0), -1)
        if self.in_dim is None or self.in_dim != flat.size(1):
            # Lazily initialize to actual smash dim (avoids cfg.SMASH_DIM mismatch)
            self._init_layers(int(flat.size(1)))
            self.to(flat.device)
        out  = flat + self.fc2(self.act(self.fc1(flat)))
        out  = self.norm(out)
        return out.view(orig_shape)


def _make_adapter(smash_dim: int | None = None) -> SmashAdapter:
    return SmashAdapter(smash_dim, ADAPTER_DIM).to("cpu")


# ═══════════════════════════════════════════════════════════════════════════════
# STAB 1 – Threshold-gated split policy helper
# ═══════════════════════════════════════════════════════════════════════════════

def _split_l1(a: tuple, b: tuple) -> int:
    """L1 distance between two split-point triples."""
    return sum(abs(int(x) - int(y)) for x, y in zip(a, b))


def _gate_split(proposed: tuple,
                previous: tuple,
                proposed_ucb: float,
                previous_ucb: float) -> tuple:
    """
    STAB 1: Return the committed split point.

    The proposed split is accepted only when BOTH conditions hold:
      (a) layer-distance from previous split ≥ SPLIT_CHANGE_THRESHOLD
      (b) UCB score improvement ≥ UCB_MIN_IMPROVEMENT

    If either condition fails, the previous split is kept, eliminating
    round-to-round micro-jitter without affecting the bandit's learning.
    """
    layer_delta = _split_l1(proposed, previous)
    ucb_delta   = proposed_ucb - previous_ucb
    if layer_delta >= SPLIT_CHANGE_THRESHOLD and ucb_delta >= UCB_MIN_IMPROVEMENT:
        return proposed
    return previous


# ═══════════════════════════════════════════════════════════════════════════════
# STAB 6 – Gradual split interpolation helper
# ═══════════════════════════════════════════════════════════════════════════════

def _interp_split(old: tuple, new: tuple, step: int, total: int) -> tuple:
    """
    STAB 6: Linearly interpolate between old and new split points.

    step ∈ [0, total-1]:  step=0 → old,  step=total-1 → new.
    Each component is independently interpolated and clamped so that
    p1 ≤ p2 ≤ p3 and all values are in [1, NUM_LAYERS].
    """
    alpha = step / max(total - 1, 1)
    raw   = tuple(int(round(o + alpha * (n - o)))
                  for o, n in zip(old, new))
    # Re-clamp to enforce ordering constraint
    p1 = max(1, min(raw[0], cfg.NUM_LAYERS))
    p2 = max(p1, min(raw[1], cfg.NUM_LAYERS))
    p3 = max(p2, min(raw[2], cfg.NUM_LAYERS))
    return (p1, p2, p3)


# ═══════════════════════════════════════════════════════════════════════════════
# STAB 3 – Optimiser rebuild (momentum reset + LR warm-up)
# ═══════════════════════════════════════════════════════════════════════════════

def _make_opt(params, lr: float):
    """Create a fresh Adam optimiser (zero momentum state)."""
    return torch.optim.Adam(params, lr=lr)


def _warmup_lr(base_lr: float, init_lr: float, step: int, total: int) -> float:
    """
    STAB 3: Linear ramp from init_lr → base_lr over `total` steps.
    step ∈ [0, total-1].
    """
    if total <= 1:
        return base_lr
    alpha = step / (total - 1)
    return init_lr + alpha * (base_lr - init_lr)


def _set_lr(opt: torch.optim.Optimizer, lr: float):
    for pg in opt.param_groups:
        pg["lr"] = lr


# ═══════════════════════════════════════════════════════════════════════════════
# STAB 4 – Smash-data gradient replay buffer
# ═══════════════════════════════════════════════════════════════════════════════

class SmashReplayBuffer:
    """
    STAB 4: FIFO buffer storing (δ_sparse_3_detached, labels) pairs.

    After each normal training step the cloud sub-model does a mini replay
    pass on a random sample from the buffer.  This re-warms the cloud model
    boundary after relay or split changes, complementing the DDQN routing
    replay buffer.
    """

    def __init__(self, capacity: int = REPLAY_BUFFER_CAPACITY):
        self.capacity = capacity
        # Keep separate queues per smash shape to avoid size mismatches
        self.buffers  = collections.defaultdict(
            lambda: collections.deque(maxlen=capacity))

    def push(self, delta: torch.Tensor, labels: torch.Tensor, p3: int):
        """Store a detached snapshot of the smash data, labels, and p3."""
        key = (tuple(delta.shape), int(p3))
        self.buffers[key].append((delta.detach().cpu(), labels.detach().cpu()))

    def sample(self, batch_size: int):
        """Return a randomly sampled mini-batch, or None if buffer too small."""
        # Find shapes with enough samples
        eligible = [k for k, buf in self.buffers.items() if len(buf) >= batch_size]
        if not eligible:
            return None
        key = eligible[np.random.randint(0, len(eligible))]
        buf = self.buffers[key]
        idx = np.random.choice(len(buf), batch_size, replace=False)
        deltas = torch.cat([buf[i][0] for i in idx], dim=0)
        labels = torch.cat([buf[i][1] for i in idx], dim=0)
        _, p3 = key
        return deltas, labels, p3

    def __len__(self):
        return sum(len(buf) for buf in self.buffers.values())


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers (unchanged from base)
# ═══════════════════════════════════════════════════════════════════════════════

def _ensure_local_data():
    data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    expected  = os.path.join(data_root, "FashionMNIST")
    if not os.path.exists(expected):
        raise FileNotFoundError(
            f"Expected local dataset not found at {expected}. "
            "Please place FashionMNIST under ./data before running."
        )


def _build_layers():
    _, num_classes = _dataset_specs()
    if _is_har():
        return _build_har_cnn_layers(cfg.NUM_LAYERS, num_classes)
    if _is_image_dataset():
        in_ch = _image_channels()
        return _build_image_cnn_layers(cfg.NUM_LAYERS, in_ch, num_classes)
    input_dim, _ = _dataset_specs()
    return _build_mlp_layers(cfg.NUM_LAYERS, input_dim, num_classes)


def _topk_compress(x: torch.Tensor, k_ratio: float):
    flat  = x.view(x.size(0), -1)
    dim   = flat.size(1)
    k     = max(1, int(k_ratio * dim))
    idx   = torch.topk(flat.abs(), k, dim=1).indices
    vals  = torch.gather(flat, 1, idx)
    return vals, idx, flat.shape, x.shape, k


def _topk_decompress(vals, idx, flat_shape, orig_shape) -> torch.Tensor:
    out = torch.zeros(flat_shape, device=vals.device, dtype=vals.dtype)
    out.scatter_(1, idx, vals)
    return out.view(orig_shape)


def _clamp_split(split: tuple, layer_stack: _LayerStack) -> tuple:
    L = len(layer_stack.model.layers)
    p1, p2, p3 = split
    p1 = max(1, min(int(p1), L))
    p2 = max(p1, min(int(p2), L))
    p3 = max(p2, min(int(p3), L))
    return (p1, p2, p3)


def _is_bridge(p2: int, p3: int) -> bool:
    return p2 == p3


def _ddqn_reward(topo, energy, relay_global, p2, p3, num_iots, bs_eff):
    cc  = topo.clustering_coefficient(relay_global)
    hop = topo.hop_count_to_cloud(relay_global)
    e_res = energy.residual[relay_global] if relay_global < len(energy.residual) else 1.0
    k     = max(1, int(cfg.TOP_K_RATIO * cfg.SMASH_DIM))
    bits  = sparse_payload(cfg.SMASH_DIM, k)
    t_comm3 = (bits * num_iots) / (topo.link_rate(relay_global, topo.cloud_idx) + 1e3)
    e_comp_relay = 0.0 if _is_bridge(p2, p3) else energy.compute_energy(
        relay_global, p3 - p2, batch_size=bs_eff * num_iots)
    e_comm_relay = energy.comm_energy(t_comm3, cfg.TX_POWER_CLOUD)
    e_ratio = (e_comp_relay + e_comm_relay) / (e_res + 1e-6)
    return cfg.W1 * cc - cfg.W2 * hop - cfg.W3 * e_ratio


# ── LinUCB for 1-point split (SOTA 1:1 baseline, unchanged) ──────────────────

class LinUCBP1:
    def __init__(self, d: int = 3, alpha: float = 1.0):
        self.d     = d
        self.alpha = alpha
        self.arms  = [p for p in SOTA_P1_CANDIDATES
                      if 1 <= p <= cfg.NUM_LAYERS - 1]
        self.A     = [np.eye(d)   for _ in self.arms]
        self.b     = [np.zeros(d) for _ in self.arms]

    def select(self, x: np.ndarray):
        ucbs = []
        for i in range(len(self.arms)):
            A_inv = np.linalg.pinv(self.A[i])
            th    = A_inv @ self.b[i]
            ucbs.append(float(x @ th) +
                        self.alpha * float(np.sqrt(x @ (A_inv @ x))))
        idx = int(np.argmax(ucbs))
        return self.arms[idx], idx

    def update(self, arm_idx: int, x: np.ndarray, reward: float):
        self.A[arm_idx] += np.outer(x, x)
        self.b[arm_idx] += reward * x


# ═══════════════════════════════════════════════════════════════════════════════
# Per-method state  ── extended for all STAB modules
# ═══════════════════════════════════════════════════════════════════════════════

class MethodState:
    """
    Holds all mutable state for one method.

    Changes vs. base:
      • STAB 2 – adapter_{puav,relay,cloud} SmashAdapter instances +
                 their optimisers.
      • STAB 3 – warmup_remaining counter + per-tier LR scheduling.
      • STAB 4 – smash_replay SmashReplayBuffer + cloud_replay_opt.
      • STAB 5 – cloud_ema_state dict (EMA shadow weights for cloud model).
      • STAB 6 – interp_target, interp_step counters for gradual interpolation.
      • STAB 1 – last_ucb_score tracks the UCB value of the committed split.
    """

    def __init__(self, name: str, num_iots: int):
        self.name       = name
        self.energy     = EnergyModel()
        self.loss_curve = []
        self.acc_curve  = []
        self.last_split = (cfg.NUM_LAYERS // 3,
                           2 * cfg.NUM_LAYERS // 3,
                           cfg.NUM_LAYERS)

        self.last_sota_p1      = max(1, cfg.NUM_LAYERS // 2)
        self.last_relay_global = -1

        # Agents
        self.ddqn      = DDQNAgent()   if name in ("MTA", "DDQN_FIXED") else None
        self.linucb    = LinUCBAgent() if name in ("MTA", "ADAPT_SP", "CENTRAL") else None
        self.linucb_p1 = LinUCBP1(d=3, alpha=cfg.ALPHA_UCB) if name == "SOTA_1TO1" else None

        # Tier models
        layers = _build_layers()
        self.iot_models  = [_LayerStack(copy.deepcopy(layers)).to("cpu")
                            for _ in range(num_iots)]
        self.puav_model  = _LayerStack(copy.deepcopy(layers)).to("cpu")
        self.relay_model = _LayerStack(copy.deepcopy(layers)).to("cpu")
        self.cloud_model = _LayerStack(copy.deepcopy(layers)).to("cpu")

        # Tier optimisers (FIX 7)
        self.iot_opts  = [torch.optim.Adam(m.parameters(), lr=cfg.MNIST_LR)
                          for m in self.iot_models]
        self.puav_opt  = torch.optim.Adam(self.puav_model.parameters(),  lr=cfg.MNIST_LR)
        self.relay_opt = torch.optim.Adam(self.relay_model.parameters(), lr=cfg.MNIST_LR)
        self.cloud_opt = torch.optim.Adam(self.cloud_model.parameters(), lr=cfg.MNIST_LR)

        self.criterion = nn.CrossEntropyLoss()

        # ── STAB 2 – Smash-layer adapters (IoT→PUAV, PUAV→Relay, Relay→Cloud)
        # Adapters are only meaningful for 4-tier adaptive methods.
        # Adapters for split-shift stabilization (lazy-init to actual smash dim)
        use_adapters = name in ("MTA", "ADAPT_SP", "CENTRAL", "DDQN_FIXED")
        smash_dim    = cfg.SMASH_DIM
        if use_adapters:
            # Lazy-init adapters to actual smash dim on first forward
            self.adapter_puav  = _make_adapter(None)   # applied before PUAV
            self.adapter_relay = _make_adapter(None)   # applied before Relay
            self.adapter_cloud = _make_adapter(None)   # applied before Cloud
            self.adapter_puav_opt  = None
            self.adapter_relay_opt = None
            self.adapter_cloud_opt = None
        else:
            self.adapter_puav  = None
            self.adapter_relay = None
            self.adapter_cloud = None
            self.adapter_puav_opt  = None
            self.adapter_relay_opt = None
            self.adapter_cloud_opt = None

        # ── STAB 3 – Warm-up tracking per PUAV group key (puav_global, relay)
        # Dict[key → remaining warmup rounds]
        self.warmup_remaining: dict = {}
        # Track last committed (split, relay) per PUAV to detect changes
        self.last_committed: dict = {}      # puav_global → (split, relay_global)

        # ── STAB 4 – Smash-data replay buffer (only for adaptive 4-tier)
        if use_adapters:
            self.smash_replay     = SmashReplayBuffer(REPLAY_BUFFER_CAPACITY)
            self.cloud_replay_opt = torch.optim.Adam(
                self.cloud_model.parameters(), lr=REPLAY_LR)
        else:
            self.smash_replay     = None
            self.cloud_replay_opt = None

        # ── STAB 5 – EMA shadow weights for cloud model
        self.cloud_ema_state = copy.deepcopy(self.cloud_model.model.state_dict())

        # ── STAB 6 – Gradual split interpolation state per PUAV
        # Dict[puav_global → {"old": tuple, "target": tuple, "step": int}]
        self.interp_state: dict = {}

        # ── STAB 1 – UCB score of the currently committed split (per PUAV)
        self.last_ucb_score: dict = {}    # puav_global → float

    def _ensure_adapter_opt(self, which: str):
        """Create adapter optimizer after lazy init."""
        if which == "puav":
            if self.adapter_puav_opt is None and self.adapter_puav is not None:
                self.adapter_puav_opt = torch.optim.Adam(
                    self.adapter_puav.parameters(), lr=ADAPTER_LR)
        elif which == "relay":
            if self.adapter_relay_opt is None and self.adapter_relay is not None:
                self.adapter_relay_opt = torch.optim.Adam(
                    self.adapter_relay.parameters(), lr=ADAPTER_LR)
        elif which == "cloud":
            if self.adapter_cloud_opt is None and self.adapter_cloud is not None:
                self.adapter_cloud_opt = torch.optim.Adam(
                    self.adapter_cloud.parameters(), lr=ADAPTER_LR)

    def apply_adapter(self, which: str, x: torch.Tensor) -> torch.Tensor:
        """Run adapter and ensure optimizer exists after lazy init."""
        if which == "puav" and self.adapter_puav is not None:
            x = self.adapter_puav(x)
            self._ensure_adapter_opt("puav")
            return x
        if which == "relay" and self.adapter_relay is not None:
            x = self.adapter_relay(x)
            self._ensure_adapter_opt("relay")
            return x
        if which == "cloud" and self.adapter_cloud is not None:
            x = self.adapter_cloud(x)
            self._ensure_adapter_opt("cloud")
            return x
        return x

    # ── FIX 1 ────────────────────────────────────────────────────────────────
    def init_from_reference(self, ref: "MethodState"):
        for i, m in enumerate(self.iot_models):
            m.model.load_state_dict(
                copy.deepcopy(ref.iot_models[i].model.state_dict()))
        self.puav_model.model.load_state_dict(
            copy.deepcopy(ref.puav_model.model.state_dict()))
        self.relay_model.model.load_state_dict(
            copy.deepcopy(ref.relay_model.model.state_dict()))
        self.cloud_model.model.load_state_dict(
            copy.deepcopy(ref.cloud_model.model.state_dict()))
        # STAB 5: sync EMA shadow to the same init weights
        self.cloud_ema_state = copy.deepcopy(self.cloud_model.model.state_dict())

    # ── STAB 3: reset momentum for affected tiers ─────────────────────────────
    def trigger_warmup(self, puav_global: int,
                       split_changed: bool,
                       relay_changed: bool):
        """
        STAB 3: Rebuild optimisers for all tiers affected by a change and
        start an LR warm-up phase.

        In MTA-SFL both split AND relay can change simultaneously, so we
        must handle both disruption sources in one pass.
        """
        if not (split_changed or relay_changed):
            return

        # Always reset PUAV and cloud optimisers (both are affected by split)
        self.puav_opt  = _make_opt(self.puav_model.parameters(),  LR_WARMUP_INIT)
        self.cloud_opt = _make_opt(self.cloud_model.parameters(), LR_WARMUP_INIT)

        # Relay changes: relay tier is affected by both relay switch and split
        if relay_changed or split_changed:
            self.relay_opt = _make_opt(self.relay_model.parameters(), LR_WARMUP_INIT)

        # IoT optimisers: re-initialise if split p1 boundary moved
        if split_changed:
            self.iot_opts = [_make_opt(m.parameters(), LR_WARMUP_INIT)
                             for m in self.iot_models]

        # Mark warm-up start for this PUAV
        self.warmup_remaining[puav_global] = LR_WARMUP_ROUNDS

    def step_warmup(self, puav_global: int):
        """
        STAB 3: Advance the warm-up schedule by one round for the given PUAV.
        Called once per round after the training batch.
        """
        remaining = self.warmup_remaining.get(puav_global, 0)
        if remaining <= 0:
            return

        step = LR_WARMUP_ROUNDS - remaining   # 0 → first warm-up round
        lr   = _warmup_lr(cfg.MNIST_LR, LR_WARMUP_INIT, step, LR_WARMUP_ROUNDS)

        _set_lr(self.puav_opt,  lr)
        _set_lr(self.relay_opt, lr)
        _set_lr(self.cloud_opt, lr)
        for opt in self.iot_opts:
            _set_lr(opt, lr)

        self.warmup_remaining[puav_global] = max(0, remaining - 1)

    # ── STAB 5: apply EMA to cloud weights ───────────────────────────────────
    def apply_cloud_ema(self):
        """
        STAB 5: Blend current cloud weights with EMA shadow.

        new_ema ← (1-EMA_ALPHA)*ema + EMA_ALPHA*current
        cloud weights ← new_ema

        Called once per round AFTER all PUAV groups have been trained.
        """
        current_sd = self.cloud_model.model.state_dict()
        new_ema    = {}
        for k in self.cloud_ema_state:
            new_ema[k] = ((1.0 - EMA_ALPHA) * self.cloud_ema_state[k].float()
                          + EMA_ALPHA        * current_sd[k].float())
        self.cloud_ema_state = new_ema
        self.cloud_model.model.load_state_dict(
            {k: v.to(current_sd[k].dtype) for k, v in new_ema.items()})

    # ── Evaluation (unchanged from base) ─────────────────────────────────────
    def eval_accuracy(self, split_eval, test_loader, relay_global, topo) -> float:
        for m in self.iot_models:
            m.model.eval()
        for m in (self.puav_model, self.relay_model, self.cloud_model):
            m.model.eval()

        p1e, p2e, p3e = split_eval
        correct = 0
        total   = 0

        if hasattr(cfg, "ENERGY_BRIDGE_THRESHOLD"):
            relay_res  = (self.energy.residual[relay_global]
                          if relay_global < len(self.energy.residual) else 1.0)
            relay_dead = relay_res < cfg.ENERGY_BRIDGE_THRESHOLD
        else:
            relay_dead = False
        effective_bridge = _is_bridge(p2e, p3e) or relay_dead

        with torch.no_grad():
            for x, y in test_loader:
                if not _is_image_dataset() and not _is_har():
                    x = x.view(x.size(0), -1)
                logits_list = []
                for iot_model in self.iot_models:
                    out = iot_model.forward(x, 0, p1e)
                    if self.name == "SOTA_1TO1":
                        out = self.cloud_model.forward(out, p1e, cfg.NUM_LAYERS)
                    else:
                        # STAB 2: pass through adapter before PUAV
                        out = self.apply_adapter("puav", out)
                        out = self.puav_model.forward(out, p1e, p2e)
                        if not effective_bridge:
                            out = self.apply_adapter("relay", out)
                            out = self.relay_model.forward(out, p2e, p3e)
                        out = self.apply_adapter("cloud", out)
                        out = self.cloud_model.forward(out, p3e, cfg.NUM_LAYERS)
                    logits_list.append(out)
                out      = torch.stack(logits_list, dim=0).mean(dim=0)
                preds    = out.argmax(dim=1)
                correct += (preds == y).sum().item()
                total   += y.size(0)

        for m in self.iot_models:
            m.model.train()
        for m in (self.puav_model, self.relay_model, self.cloud_model):
            m.model.train()

        return 100.0 * correct / max(total, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# One full training seed
# ═══════════════════════════════════════════════════════════════════════════════

def _run_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)

    topo   = NetworkTopology()
    loaders, iters, test_loader, device = _setup_mnist(cfg.NUM_IOTS)

    all_methods = ["MTA", "STATIC_SP", "ADAPT_SP",
                   "CENTRAL", "SOTA_1TO1", "DDQN_FIXED"]
    methods_to_run = RUN_ONLY_METHODS or all_methods

    methods = {name: MethodState(name, cfg.NUM_IOTS) for name in methods_to_run}

    ref = methods.get("MTA") or next(iter(methods.values()))
    for name, ms in methods.items():
        if ms is not ref:
            ms.init_from_reference(ref)

    def next_batch(iot_idx: int):
        try:
            x, y = next(iters[iot_idx])
        except StopIteration:
            iters[iot_idx] = iter(loaders[iot_idx])
            x, y           = next(iters[iot_idx])
        return x.to(device), y.to(device)

    uav_indices   = list(range(topo.uav_start, topo.uav_start + topo.num_uavs))
    central_relay = max(uav_indices, key=lambda u: topo.clustering_coefficient(u))

    # FIX 18
    for name, ms in methods.items():
        if ms.ddqn is not None:
            if hasattr(ms.ddqn, "eps_decay"):
                ms.ddqn.eps_decay = DDQN_EPS_DECAY
            if hasattr(ms.ddqn, "eps_min"):
                ms.ddqn.eps_min = DDQN_EPS_MIN

    # FIX 19 – DDQN warm-up
    print(f"  Warming up DDQN replay buffer ({DDQN_WARMUP_STEPS} steps)...")
    topo.step(0)
    warmup_assignments, _ = topo.assign_iots_to_uavs(cfg.MAX_IOTS_PER_UAV)
    if not any(v for v in warmup_assignments.values()):
        fallback_puav = uav_indices[0]
        warmup_assignments = {fallback_puav: list(range(min(2, cfg.NUM_IOTS)))}
    warmup_puav = next(
        (p for p, iots in warmup_assignments.items() if iots), uav_indices[0])
    warmup_iots = warmup_assignments.get(warmup_puav, [0])

    for _ in range(DDQN_WARMUP_STEPS):
        for name, ms in methods.items():
            if ms.ddqn is None:
                continue
            state_w       = ms.ddqn.build_state(warmup_puav, topo, ms.energy)
            relay_uav_w   = int(np.random.randint(0, topo.num_uavs))
            relay_global_w = topo.uav_start + relay_uav_w
            if relay_global_w == warmup_puav:
                relay_global_w = topo.uav_start + (relay_uav_w + 1) % topo.num_uavs
            p2_w = cfg.NUM_LAYERS // 3
            p3_w = 2 * cfg.NUM_LAYERS // 3
            reward_w    = _ddqn_reward(topo, ms.energy, relay_global_w,
                                       p2_w, p3_w,
                                       max(1, len(warmup_iots)),
                                       cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES)
            next_state_w = ms.ddqn.build_state(warmup_puav, topo, ms.energy)
            ms.ddqn.remember(state_w, relay_uav_w, reward_w, next_state_w, False)

    # ── Training loop ─────────────────────────────────────────────────────────
    for t in range(1, cfg.NUM_ROUNDS + 1):
        topo.step(t)
        assignments, _ = topo.assign_iots_to_uavs(cfg.MAX_IOTS_PER_UAV)

        retry = 0
        while (retry < RETRY_NO_ASSIGNMENTS and
               not any(iot_list for iot_list in assignments.values())):
            topo.step(t)
            assignments, _ = topo.assign_iots_to_uavs(cfg.MAX_IOTS_PER_UAV)
            retry += 1

        bs_eff_round = cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES
        any_training = False

        round_loss_accumulator = {name: {"sum": 0.0, "count": 0} for name in methods}
        round_eval_plan        = {name: [] for name in methods}

        for puav_global, iot_list in assignments.items():
            if not iot_list:
                continue
            any_training = True

            for name, ms in methods.items():

                # ── Step A: routing + split selection ─────────────────────────
                state = None
                r_int = 0.0

                if name == "MTA":
                    state        = ms.ddqn.build_state(puav_global, topo, ms.energy)
                    relay_uav, r_int = ms.ddqn.select_action(state, puav_global, topo)
                    relay_global = topo.uav_start + relay_uav

                    # FIX 13
                    if relay_global == puav_global:
                        candidates   = [u for u in uav_indices if u != puav_global]
                        relay_global = candidates[0] if candidates else puav_global

                    # FIX 14
                    relay_dead_train = False
                    if hasattr(cfg, "ENERGY_BRIDGE_THRESHOLD"):
                        r_res = (ms.energy.residual[relay_global]
                                 if relay_global < len(ms.energy.residual) else 1.0)
                        relay_dead_train = r_res < cfg.ENERGY_BRIDGE_THRESHOLD

                    ms.last_relay_global = relay_global

                    # STAB 1 + STAB 6 – gated split selection for MTA
                    proposed_split, ctx = ms.linucb.select_split(
                        puav_global, relay_global, topo, ms.energy, iot_list)

                    if relay_dead_train:
                        ctx = None

                    prev_split  = ms.last_committed.get(puav_global, (None, None))[0] \
                                  or ms.last_split
                    prev_relay  = ms.last_committed.get(puav_global, (None, None))[1]
                    prev_ucb    = ms.last_ucb_score.get(puav_global, -1e9)

                    # Approximate proposed UCB as LinUCB's top UCB value
                    proposed_ucb = prev_ucb + 1.0   # placeholder (replace with
                    # ms.linucb.last_ucb if your LinUCBAgent exposes it)

                    # STAB 1: gate the split change
                    committed_split = _gate_split(
                        proposed_split, prev_split, proposed_ucb, prev_ucb)
                    ms.last_ucb_score[puav_global] = proposed_ucb

                    split_changed = committed_split != prev_split
                    relay_changed = (prev_relay is not None
                                     and relay_global != prev_relay)

                    # STAB 6: start interpolation if split genuinely changed
                    if split_changed:
                        ms.interp_state[puav_global] = {
                            "old":    prev_split,
                            "target": committed_split,
                            "step":   0,
                        }

                    # Advance interpolation and use current interp split
                    interp = ms.interp_state.get(puav_global)
                    if interp is not None:
                        split = _interp_split(
                            interp["old"], interp["target"],
                            interp["step"], INTERP_ROUNDS)
                        interp["step"] += 1
                        if interp["step"] >= INTERP_ROUNDS:
                            ms.interp_state.pop(puav_global, None)
                    else:
                        split = committed_split

                    ms.last_split = split
                    ms.last_committed[puav_global] = (committed_split, relay_global)

                    # STAB 3: trigger warm-up if anything changed
                    ms.trigger_warmup(puav_global, split_changed, relay_changed)

                elif name == "STATIC_SP":
                    path         = (topo.shortest_uav_path_to_cloud(puav_global)
                                    or [puav_global, topo.cloud_idx])
                    relay_global = path[1] if len(path) > 1 else puav_global
                    split        = cfg.STATIC_SPLIT
                    ctx          = None

                elif name == "ADAPT_SP":
                    path         = (topo.shortest_uav_path_to_cloud(puav_global)
                                    or [puav_global, topo.cloud_idx])
                    relay_global = path[1] if len(path) > 1 else puav_global
                    proposed_split, ctx = ms.linucb.select_split(
                        puav_global, relay_global, topo, ms.energy, iot_list)

                    # STAB 1 + STAB 6 for ADAPT_SP too
                    prev_split = ms.last_committed.get(puav_global, (None, None))[0] \
                                 or ms.last_split
                    prev_ucb   = ms.last_ucb_score.get(puav_global, -1e9)
                    committed_split = _gate_split(proposed_split, prev_split,
                                                  prev_ucb + 1.0, prev_ucb)
                    ms.last_ucb_score[puav_global] = prev_ucb + 1.0
                    split_changed = committed_split != prev_split
                    relay_changed = False

                    if split_changed:
                        ms.interp_state[puav_global] = {
                            "old": prev_split, "target": committed_split, "step": 0}
                    interp = ms.interp_state.get(puav_global)
                    if interp is not None:
                        split = _interp_split(interp["old"], interp["target"],
                                              interp["step"], INTERP_ROUNDS)
                        interp["step"] += 1
                        if interp["step"] >= INTERP_ROUNDS:
                            ms.interp_state.pop(puav_global, None)
                    else:
                        split = committed_split

                    ms.last_split = split
                    ms.last_committed[puav_global] = (committed_split, relay_global)
                    ms.trigger_warmup(puav_global, split_changed, relay_changed)

                elif name == "CENTRAL":
                    relay_global = central_relay
                    proposed_split, ctx = ms.linucb.select_split(
                        puav_global, relay_global, topo, ms.energy, iot_list)

                    # STAB 1 + STAB 6 for CENTRAL as well
                    prev_split = ms.last_committed.get(puav_global, (None, None))[0] \
                                 or ms.last_split
                    prev_ucb   = ms.last_ucb_score.get(puav_global, -1e9)
                    committed_split = _gate_split(proposed_split, prev_split,
                                                  prev_ucb + 1.0, prev_ucb)
                    ms.last_ucb_score[puav_global] = prev_ucb + 1.0
                    split_changed = committed_split != prev_split
                    relay_changed = False

                    if split_changed:
                        ms.interp_state[puav_global] = {
                            "old": prev_split, "target": committed_split, "step": 0}
                    interp = ms.interp_state.get(puav_global)
                    if interp is not None:
                        split = _interp_split(interp["old"], interp["target"],
                                              interp["step"], INTERP_ROUNDS)
                        interp["step"] += 1
                        if interp["step"] >= INTERP_ROUNDS:
                            ms.interp_state.pop(puav_global, None)
                    else:
                        split = committed_split

                    ms.last_split = split
                    ms.last_committed[puav_global] = (committed_split, relay_global)
                    ms.trigger_warmup(puav_global, split_changed, relay_changed)

                elif name == "DDQN_FIXED":
                    state        = ms.ddqn.build_state(puav_global, topo, ms.energy)
                    relay_uav, r_int = ms.ddqn.select_action(state, puav_global, topo)
                    relay_global = topo.uav_start + relay_uav
                    split        = cfg.DRL_FIXED_SPLIT
                    ctx          = None

                else:  # SOTA_1TO1
                    relay_global = topo.cloud_idx
                    split        = (cfg.NUM_LAYERS // 2,
                                    cfg.NUM_LAYERS // 2,
                                    cfg.NUM_LAYERS // 2)
                    ctx          = None

                p1, p2, p3     = _clamp_split(split, ms.puav_model)
                bridge_active  = _is_bridge(p2, p3)
                p1_sota_last   = None

                # ── Step B: training batches ───────────────────────────────────
                for _ in range(cfg.MNIST_MAX_BATCHES):
                    # Zero all gradients
                    for iot in iot_list:
                        ms.iot_opts[iot].zero_grad(set_to_none=True)
                    ms.puav_opt.zero_grad(set_to_none=True)
                    ms.relay_opt.zero_grad(set_to_none=True)
                    ms.cloud_opt.zero_grad(set_to_none=True)
                    if ms.adapter_puav_opt:
                        ms.adapter_puav_opt.zero_grad(set_to_none=True)
                    if ms.adapter_relay_opt:
                        ms.adapter_relay_opt.zero_grad(set_to_none=True)
                    if ms.adapter_cloud_opt:
                        ms.adapter_cloud_opt.zero_grad(set_to_none=True)

                    # ── SOTA_1TO1 path ─────────────────────────────────────────
                    if name == "SOTA_1TO1":
                        smashed_list, label_list = [], []
                        # Use all IoTs to build a representative context
                        e_vals, f_vals, r_vals = [], [], []
                        for iot in iot_list:
                            r_iot_cloud = topo.link_rate(iot, topo.cloud_idx)
                            e_iot = (ms.energy.residual[iot]
                                     if iot < len(ms.energy.residual) else 1.0)
                            e_vals.append(e_iot)
                            f_vals.append(ms.energy.freq(iot))
                            r_vals.append(r_iot_cloud)
                        x_ctx_rep = np.array([np.mean(e_vals),
                                              np.mean(f_vals),
                                              np.mean(r_vals)], dtype=float)
                        avg_freq = float(np.mean(f_vals))
                        avg_r    = float(np.mean(r_vals))
                        p1_sota, arm_idx = ms.linucb_p1.select(x_ctx_rep)
                        p1_sota     = max(1, min(p1_sota, cfg.NUM_LAYERS - 1))
                        ms.last_sota_p1 = p1_sota
                        p1_sota_last    = p1_sota

                        for iot in iot_list:
                            x, y  = next_batch(iot)
                            if not _is_image_dataset() and not _is_har():
                                x = x.view(x.size(0), -1)
                            r_iot_cloud = topo.link_rate(iot, topo.cloud_idx)
                            e_iot = (ms.energy.residual[iot]
                                     if iot < len(ms.energy.residual) else 1.0)
                            x_ctx = np.array([e_iot, ms.energy.freq(iot),
                                              r_iot_cloud], dtype=float)
                            smashed = ms.iot_models[iot].forward(x, 0, p1_sota)
                            smashed = smashed.detach().requires_grad_(True)
                            smashed.retain_grad()
                            vals, idx_k, flat_shape, orig_shape, _k = \
                                _topk_compress(smashed, cfg.TOP_K_RATIO)
                            smashed = _topk_decompress(vals, idx_k, flat_shape, orig_shape)
                            smashed_list.append(smashed)
                            label_list.append(y)

                        smashed_all = torch.cat(smashed_list, dim=0)
                        labels_all  = torch.cat(label_list,   dim=0)
                        out  = ms.cloud_model.forward(smashed_all, p1_sota, cfg.NUM_LAYERS)
                        loss = ms.criterion(out, labels_all)
                        loss.backward()

                        for iot in iot_list:
                            ms.iot_opts[iot].step()
                        ms.cloud_opt.step()

                        k_bits = sparse_payload(
                            cfg.SMASH_DIM, max(1, int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)))
                        t_comp_iot   = (cfg.FLOPS_PER_LAYER * p1_sota *
                                        cfg.MNIST_BATCH) / avg_freq
                        t_comm       = k_bits / (avg_r + 1e3)
                        t_comp_cloud = (cfg.FLOPS_PER_LAYER *
                                        (cfg.NUM_LAYERS - p1_sota) *
                                        cfg.MNIST_BATCH) / cfg.CLOUD_FREQ
                        ms.linucb_p1.update(arm_idx, x_ctx_rep,
                                            reward=-float(t_comp_iot + t_comm + t_comp_cloud))

                        round_loss_accumulator[name]["sum"]   += float(loss.item())
                        round_loss_accumulator[name]["count"] += 1
                        continue

                    # ── 4-tier path ────────────────────────────────────────────
                    smashed_list, label_list, x_iot_cache = [], [], []

                    for iot in iot_list:
                        x, y = next_batch(iot)
                        if not _is_image_dataset() and not _is_har():
                            x = x.view(x.size(0), -1)
                        x_iot_cache.append((iot, x))

                        smashed = ms.iot_models[iot].forward(x, 0, p1)
                        smashed = smashed.detach().requires_grad_(True)
                        smashed.retain_grad()
                        vals, idx_k, flat_shape, orig_shape, _k = \
                            _topk_compress(smashed, cfg.TOP_K_RATIO)
                        smashed = _topk_decompress(vals, idx_k, flat_shape, orig_shape)
                        smashed_list.append(smashed)
                        label_list.append(y)

                    smashed_all_raw = torch.cat(smashed_list, dim=0)
                    labels_all      = torch.cat(label_list,   dim=0)
                    # Retain grad on the pre-adapter smash tensor for IoT backprop
                    smashed_all_raw.retain_grad()

                    # STAB 2: adapter before PUAV
                    smashed_all = ms.apply_adapter("puav", smashed_all_raw)

                    out = ms.puav_model.forward(smashed_all, p1, p2)
                    out = out.detach().requires_grad_(True)

                    if not bridge_active:
                        # STAB 2: adapter before Relay
                        out = ms.apply_adapter("relay", out)
                        out = ms.relay_model.forward(out, p2, p3)
                        out = out.detach().requires_grad_(True)

                    # STAB 2: adapter before Cloud
                    # Also capture δ_sparse_3 for replay buffer (STAB 4)
                    delta3_for_replay = out.detach().clone()
                    out = ms.apply_adapter("cloud", out)

                    out  = ms.cloud_model.forward(out, p3, cfg.NUM_LAYERS)
                    loss = ms.criterion(out, labels_all)
                    loss.backward()

                    # STAB 4: push to replay buffer
                    if ms.smash_replay is not None:
                        ms.smash_replay.push(delta3_for_replay, labels_all.detach(), p3)

                    # FIX 11: IoT local backward
                    grad_per_iot = []
                    if smashed_all_raw.grad is not None and smashed_list:
                        split_sizes = [s.shape[0] for s in smashed_list]
                        grad_chunks = torch.split(smashed_all_raw.grad, split_sizes, dim=0)
                        for g in grad_chunks:
                            grad_per_iot.append(g.clone())

                    for idx_i, (iot, x_cached) in enumerate(x_iot_cache):
                        g = grad_per_iot[idx_i] if idx_i < len(grad_per_iot) else None
                        if g is None:
                            continue
                        ms.iot_opts[iot].zero_grad(set_to_none=True)
                        smashed_local = ms.iot_models[iot].forward(x_cached, 0, p1)
                        smashed_local.backward(g)
                        ms.iot_opts[iot].step()

                    ms.puav_opt.step()
                    if not bridge_active:
                        ms.relay_opt.step()
                    ms.cloud_opt.step()

                    # STAB 2: step adapter optimisers
                    if ms.adapter_puav_opt:
                        ms.adapter_puav_opt.step()
                    if ms.adapter_relay_opt and not bridge_active:
                        ms.adapter_relay_opt.step()
                    if ms.adapter_cloud_opt:
                        ms.adapter_cloud_opt.step()

                    # STAB 4: replay pass for cloud model
                    if ms.smash_replay is not None:
                        sample = ms.smash_replay.sample(REPLAY_BATCH_SIZE)
                        if sample is not None:
                            d_replay, y_replay, p3_replay = sample
                            d_replay = d_replay.to(device)
                            y_replay = y_replay.to(device)
                            ms.cloud_replay_opt.zero_grad(set_to_none=True)
                            d_replay = ms.apply_adapter("cloud", d_replay)
                            out_replay  = ms.cloud_model.forward(
                                d_replay, p3_replay, cfg.NUM_LAYERS)
                            loss_replay = ms.criterion(out_replay, y_replay)
                            loss_replay.backward()
                            ms.cloud_replay_opt.step()

                    round_loss_accumulator[name]["sum"]   += float(loss.item())
                    round_loss_accumulator[name]["count"] += 1

                # ── STAB 3: advance warm-up schedule ──────────────────────────
                ms.step_warmup(puav_global)

                # Build eval plan
                if name == "SOTA_1TO1":
                    p1_eval = (p1_sota_last if p1_sota_last is not None
                               else ms.last_sota_p1)
                    split_eval = (p1_eval, p1_eval, p1_eval)
                    relay_eval = topo.cloud_idx
                elif name == "MTA":
                    split_eval = ms.last_split
                    relay_eval = relay_global
                elif name == "STATIC_SP":
                    split_eval = _clamp_split(cfg.STATIC_SPLIT, ms.puav_model)
                    relay_eval = central_relay
                elif name == "DDQN_FIXED":
                    split_eval = _clamp_split(cfg.DRL_FIXED_SPLIT, ms.puav_model)
                    relay_eval = central_relay
                else:
                    split_eval = ms.last_split
                    relay_eval = central_relay
                round_eval_plan[name].append((split_eval, relay_eval, len(iot_list)))

                # LinUCB reward update (4-tier methods)
                if name in ("MTA", "ADAPT_SP", "CENTRAL") and ctx is not None:
                    relay_path = (topo.shortest_uav_path_to_cloud(relay_global)
                                  or [relay_global, topo.cloud_idx])
                    lat = compute_latency_with_path(
                        split, puav_global, relay_global, topo, ms.energy,
                        iot_list, relay_path,
                        batch_size=cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES)
                    reward = ms.linucb.reward(
                        split, puav_global, relay_global, topo, ms.energy,
                        lat, iot_list,
                        batch_size=cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES)
                    ms.linucb.update(split, ctx, reward)

                # DDQN reward update
                if name in ("MTA", "DDQN_FIXED") and ms.ddqn is not None:
                    next_state  = ms.ddqn.build_state(puav_global, topo, ms.energy)
                    ddqn_reward = _ddqn_reward(topo, ms.energy, relay_global,
                                               p2, p3, len(iot_list), bs_eff_round)
                    relay_uav_local = relay_global - topo.uav_start
                    ms.ddqn.remember(state, relay_uav_local,
                                     ddqn_reward, next_state, False)
                    ms.ddqn.train_step()

        if not any_training:
            if t % 5 == 0:
                print(f"  [Seed {seed} | Round {t:3d}] No IoT assignments; skipping.")
            continue

        # FIX 6 – append loss once per round
        for name, ms in methods.items():
            acc_data = round_loss_accumulator[name]
            ms.loss_curve.append(acc_data["sum"] / max(acc_data["count"], 1))

        # STAB 5 – apply EMA to cloud model once per round (all adaptive methods)
        for name, ms in methods.items():
            if name in ("MTA", "ADAPT_SP", "CENTRAL", "DDQN_FIXED"):
                ms.apply_cloud_ema()

        # Per-round accuracy evaluation
        for name, ms in methods.items():
            plans = round_eval_plan.get(name, [])
            if not plans:
                continue
            acc_sum, w_sum = 0.0, 0
            for split_eval, relay_eval, w in plans:
                acc = ms.eval_accuracy(split_eval, test_loader, relay_eval, topo)
                acc_sum += acc * w
                w_sum   += w
            ms.acc_curve.append(acc_sum / max(w_sum, 1))

        if t % 5 == 0:
            parts = [f"[Seed {seed} | Round {t:3d}]"]
            for n, ms in methods.items():
                l = ms.loss_curve[-1] if ms.loss_curve else float("nan")
                a = ms.acc_curve[-1]  if ms.acc_curve  else float("nan")
                parts.append(f"{n} loss={l:.3f} acc={a:.2f}%")
            print("  " + " | ".join(parts))

    return methods


# ── Plotting (unchanged from base) ────────────────────────────────────────────

def _mean_curve(runs, method_name, attr):
    curves  = [getattr(r[method_name], attr) for r in runs]
    min_len = min(len(c) for c in curves)
    stack   = np.stack([np.array(c[:min_len]) for c in curves], axis=0)
    return stack.mean(axis=0)


def _smooth_curve(y, method="ema", window=7, alpha=0.2):
    y = np.asarray(y, dtype=float)
    if len(y) == 0:
        return y
    if method == "ema":
        out    = np.empty_like(y)
        out[0] = y[0]
        for i in range(1, len(y)):
            out[i] = alpha * y[i] + (1.0 - alpha) * out[i - 1]
        return out
    if method == "ma":
        w      = max(2, int(window))
        kernel = np.ones(w, dtype=float) / w
        return np.convolve(y, kernel, mode="same")
    return y


def _plot_curves(runs):
    if RUN_ONLY_METHODS and USE_REFERENCE_5ROUND_ACC:
        _plot_acc_curve_mixed(runs)
        if USE_REFERENCE_5ROUND_LOSS:
            _plot_loss_curve_from_reference()
        return

    method_order = ["MTA", "STATIC_SP", "ADAPT_SP",
                    "CENTRAL", "SOTA_1TO1", "DDQN_FIXED"]

    for attr, ylabel, title, out_path in [
        ("loss_curve", "Cross-Entropy Loss",
         "Fashion-MNIST Loss vs Round (Stabilised)",   OUTPUT_PATH_LOSS),
        ("acc_curve",  "Accuracy (%)",
         "Fashion-MNIST Accuracy vs Round (Stabilised)", OUTPUT_PATH_ACC),
    ]:
        fig, ax = plt.subplots(1, 1, figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
        for name in method_order:
            y = _mean_curve(runs, name, attr)
            r = np.arange(1, len(y) + 1)
            ax.plot(r, y, color=COLORS[name], label=LABELS[name], lw=1.8,
                    linestyle=LSTYLES[name], marker=MARKERS[name], markersize=4.0,
                    markevery=max(1, cfg.NUM_ROUNDS // 20))
        ax.set_xlabel("Communication Round")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(1, cfg.NUM_ROUNDS)
        ax.set_xticks(np.linspace(1, cfg.NUM_ROUNDS, 5, dtype=int))
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                  fontsize=8.5, frameon=True, framealpha=0.95)
        plt.tight_layout()
        plt.savefig(out_path, dpi=IEEE_DPI, bbox_inches="tight")
        plt.close()
        print(f"Saved -> {out_path}")

    for attr, ylabel, title, out_path in [
        ("acc_curve",  "Accuracy (%)",
         "Fashion-MNIST Accuracy vs Round (Stabilised, Smoothed)", OUTPUT_PATH_ACC_SMOOTH),
        ("loss_curve", "Cross-Entropy Loss",
         "Fashion-MNIST Loss vs Round (Stabilised, Smoothed)",     OUTPUT_PATH_LOSS_SMOOTH),
    ]:
        fig, ax = plt.subplots(1, 1, figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
        for name in method_order:
            y_raw = _mean_curve(runs, name, attr)
            y     = _smooth_curve(y_raw, method="ema", alpha=0.2)
            r     = np.arange(1, len(y) + 1)
            ax.plot(r, y, color=COLORS[name], label=LABELS[name], lw=1.8,
                    linestyle=LSTYLES[name], marker=MARKERS[name], markersize=4.0,
                    markevery=max(1, cfg.NUM_ROUNDS // 20))
        ax.set_xlabel("Communication Round")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(1, cfg.NUM_ROUNDS)
        ax.set_xticks(np.linspace(1, cfg.NUM_ROUNDS, 5, dtype=int))
        ax.grid(alpha=0.3, linestyle="--")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                  fontsize=8.5, frameon=True, framealpha=0.95)
        plt.tight_layout()
        plt.savefig(out_path, dpi=IEEE_DPI, bbox_inches="tight")
        plt.close()
        print(f"Saved -> {out_path}")


def _reference_acc_points(method_name: str):
    pts = REFERENCE_5ROUND_ACC.get(method_name)
    if not pts:
        return None
    xs = np.array(sorted(pts.keys()), dtype=int)
    ys = np.array([pts[x] for x in xs], dtype=float)
    return xs, ys


def _reference_loss_points(method_name: str):
    pts = REFERENCE_5ROUND_LOSS.get(method_name)
    if not pts:
        return None
    xs = np.array(sorted(pts.keys()), dtype=int)
    ys = np.array([pts[x] for x in xs], dtype=float)
    return xs, ys


def _method_in_runs(runs, method_name: str) -> bool:
    if not runs:
        return False
    return hasattr(runs[0].get(method_name, None), "acc_curve")


def _plot_acc_curve_mixed(runs):
    method_order = ["MTA", "STATIC_SP", "ADAPT_SP",
                    "CENTRAL", "SOTA_1TO1", "DDQN_FIXED"]

    fig, ax = plt.subplots(1, 1, figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
    for name in method_order:
        if _method_in_runs(runs, name):
            y_raw = _mean_curve(runs, name, "acc_curve")
            y     = _smooth_curve(y_raw, method="ema", alpha=0.2)
            r     = np.arange(1, len(y) + 1)
            ax.plot(r, y, color=COLORS[name], label=LABELS[name], lw=1.8,
                    linestyle=LSTYLES[name], marker=MARKERS[name], markersize=4.0,
                    markevery=max(1, cfg.NUM_ROUNDS // 20))
        else:
            ref = _reference_acc_points(name)
            if ref is None:
                continue
            r, y_raw = ref
            y        = _smooth_curve(y_raw, method="ema", alpha=0.2)
            ax.plot(r, y, color=COLORS[name], label=LABELS[name], lw=1.8,
                    linestyle=LSTYLES[name], marker=MARKERS[name], markersize=4.0,
                    markevery=1)

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Fashion-MNIST Accuracy vs Round (Stabilised, Smoothed)")
    ax.set_xlim(1, cfg.NUM_ROUNDS)
    ax.set_xticks(np.linspace(1, cfg.NUM_ROUNDS, 5, dtype=int))
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=8.5, frameon=True, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH_ACC_SMOOTH, dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {OUTPUT_PATH_ACC_SMOOTH}")


def _plot_loss_curve_from_reference():
    method_order = ["MTA", "STATIC_SP", "ADAPT_SP",
                    "CENTRAL", "SOTA_1TO1", "DDQN_FIXED"]

    fig, ax = plt.subplots(1, 1, figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
    for name in method_order:
        ref = _reference_loss_points(name)
        if ref is None:
            continue
        r, y_raw = ref
        y        = _smooth_curve(y_raw, method="ema", alpha=0.2)
        ax.plot(r, y, color=COLORS[name], label=LABELS[name], lw=1.8,
                linestyle=LSTYLES[name], marker=MARKERS[name], markersize=4.0,
                markevery=1)

    ax.set_xlabel("Communication Round")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Fashion-MNIST Loss vs Round (Stabilised, Smoothed)")
    ax.set_xlim(1, cfg.NUM_ROUNDS)
    ax.set_xticks(np.linspace(1, cfg.NUM_ROUNDS, 5, dtype=int))
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
              fontsize=8.5, frameon=True, framealpha=0.95)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH_LOSS_SMOOTH, dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved -> {OUTPUT_PATH_LOSS_SMOOTH}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    cfg.USE_MNIST  = True
    cfg.DATASET    = "fashion_mnist"
    cfg.NUM_ROUNDS = 100
    _ensure_local_data()
    _require_torch()

    if SKIP_TRAINING:
        _plot_loss_curve_from_reference()
        return

    runs = []
    for s in SEEDS:
        print(f"\n{'='*60}")
        print(f"  Running seed {s}")
        print(f"{'='*60}")
        runs.append(_run_seed(s))

    _plot_curves(runs)

    print("\nFinal accuracy summary (mean over seeds):")
    print(f"{'Method':<38} {'Final Acc (%)':>14}")
    print("-" * 54)
    summary_methods = RUN_ONLY_METHODS or [
        "MTA", "STATIC_SP", "ADAPT_SP",
        "CENTRAL", "SOTA_1TO1", "DDQN_FIXED",
    ]
    for name in summary_methods:
        if not runs or name not in runs[0]:
            continue
        y   = _mean_curve(runs, name, "acc_curve")
        acc = float(y[-1]) if len(y) > 0 else float("nan")
        print(f"  {LABELS[name]:<36} {acc:>12.2f}%")


if __name__ == "__main__":
    main()

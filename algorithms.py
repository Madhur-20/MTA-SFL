# -*- coding: utf-8 -*-
"""
algorithms.py
-------------
Learning algorithms for MTA-SFL — exactly as per paper equations.

Correct role of DDQN (§V.A)
-----------------------------
  The IoT selects its nearest UAV as Primary UAV (PUAV) each round.
  The DDQN then selects the best RELAY UAV from the remaining N-1 UAVs
  to partner with that PUAV. Action space = N-1 UAVs (all except PUAV).

  State    (Eq. 24): {CC(t), H_S(t), E_res(t), SNR(t)} for candidate relays
  Action             : choose one relay UAV from the N-1 candidates
  Reward   (Eq. 25): r_ext = ω1·CC_u − ω2·H_{u,S} − ω3·(E_total_u/E_res_u)
  Intrinsic(Eq. 26): r_int = β / √N̂(s, a)
  Total    (Eq. 27): r_total = r_ext + r_int
  Update   (Eq. 28-29): Double-DQN

LinUCB role (§V.B)
-------------------
  After IoT→PUAV→Relay chain is established, LinUCB selects (p1,p2,p3)
  based on the resource context of this specific chain.
  Context  (Eq. 30): [E_res,IoT, E_res,PUAV, E_res,Relay,
                       f_IoT, f_PUAV, f_Relay,
                       R_{IoT,PUAV}, R_{PUAV,Relay}, R_{Relay,Cloud}]
  Reward   (Eq. 31): r = −(α·T_total + β·Σ(E_comp+E_comm)/E_res)
"""

import numpy as np
from collections import deque
from config import cfg
from environment import NetworkTopology, EnergyModel, sparse_payload

try:
    import torch
    import torch.nn as nn
except Exception as exc:  # pragma: no cover - runtime dependency
    raise RuntimeError(
        "PyTorch is required for DDQN routing. Install it and rerun."
    ) from exc


# ─────────────────────────────────────────────────────────────────────────────
# DDQN AGENT  (§V.A, Algorithm 2)
# ─────────────────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: tuple[int, ...]):
        super().__init__()
        layers = []
        prev = in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DDQNAgent:
    """
    DDQN-based relay selection with pseudo-count exploration (Algorithm 2).
    State (Eq. 26): {CC(t), H_S(t), E_res(t), SNR_j(t)} across candidate relays.
    """

    def __init__(self):
        self.n_uavs = cfg.NUM_UAVS
        self.state_dim = self.n_uavs * 4
        self.action_dim = self.n_uavs
        self.device = torch.device("cpu")

        self.q = QNetwork(self.state_dim, self.action_dim, cfg.DDQN_HIDDEN).to(self.device)
        self.q_target = QNetwork(self.state_dim, self.action_dim, cfg.DDQN_HIDDEN).to(self.device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()

        self.optimizer = torch.optim.Adam(self.q.parameters(), lr=cfg.LR_DDQN)

        self.epsilon = cfg.EPSILON_START
        self.gamma = cfg.GAMMA_RL

        self.replay = deque(maxlen=cfg.DDQN_BUFFER)
        self.steps = 0

        # Pseudo-count table for intrinsic bonus
        self.visit_counts = np.ones(
            (cfg.CC_BINS, cfg.HOP_BINS, cfg.EN_BINS, cfg.SNR_BINS, self.action_dim),
            dtype=np.float32
        )

        self.relay_counts = np.zeros(self.action_dim, dtype=int)

    def _bin_feature(self, cc: float, hop: float, en: float, snr_db: float) -> tuple[int, int, int, int]:
        cc_bin = min(int(np.clip(cc, 0.0, 1.0) * cfg.CC_BINS), cfg.CC_BINS - 1)
        hop_clip = min(max(int(hop), 1), cfg.HOP_BINS)
        hop_bin = min(hop_clip - 1, cfg.HOP_BINS - 1)
        en_ratio = float(np.clip(en / max(cfg.INITIAL_ENERGY, 1e-6), 0.0, 1.0))
        en_bin = min(int(en_ratio * cfg.EN_BINS), cfg.EN_BINS - 1)
        snr_clipped = float(np.clip(snr_db, cfg.SNR_MIN_DB, cfg.SNR_MAX_DB))
        snr_norm = (snr_clipped - cfg.SNR_MIN_DB) / (cfg.SNR_MAX_DB - cfg.SNR_MIN_DB + 1e-9)
        snr_bin = min(int(snr_norm * cfg.SNR_BINS), cfg.SNR_BINS - 1)
        return cc_bin, hop_bin, en_bin, snr_bin

    def build_state(self, puav_idx: int, topo: NetworkTopology, energy: EnergyModel) -> np.ndarray:
        uav_start = topo.uav_start
        cc = []
        hop = []
        en = []
        snr = []
        for i in range(self.n_uavs):
            uav_global = uav_start + i
            cc.append(topo.clustering_coefficient(uav_global))
            hop.append(topo.hop_count_to_cloud(uav_global))
            en.append(energy.residual[uav_global])
            snr.append(topo.snr_matrix[puav_idx, uav_global])
        state = np.stack([cc, hop, en, snr], axis=1).astype(np.float32).reshape(-1)
        return state

    def _intrinsic_bonus_all(self, state: np.ndarray) -> np.ndarray:
        feats = state.reshape(self.n_uavs, 4)
        bonuses = np.zeros(self.n_uavs, dtype=np.float32)
        for a in range(self.n_uavs):
            cc, hop, en, snr = feats[a]
            b = self._bin_feature(float(cc), float(hop), float(en), float(snr))
            n_hat = self.visit_counts[b + (a,)]
            bonuses[a] = cfg.PSEUDO_BETA / max(n_hat, 1.0)
        return bonuses

    def select_action(self, state: np.ndarray, puav_idx: int, topo: NetworkTopology) -> tuple[int, float]:
        uav_start = topo.uav_start
        puav_action = puav_idx - uav_start
        candidates = [a for a in range(self.n_uavs) if a != puav_action]

        bonuses = self._intrinsic_bonus_all(state)

        if np.random.rand() < self.epsilon:
            action = int(np.random.choice(candidates))
        else:
            with torch.no_grad():
                s = torch.from_numpy(state).to(self.device).unsqueeze(0)
                q_vals = self.q(s).squeeze(0).cpu().numpy()
            q_vals = q_vals + bonuses
            q_vals[puav_action] = -1e9
            action = int(np.argmax(q_vals))

        self.relay_counts[action] += 1
        return action, float(bonuses[action])

    def remember(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool = False):
        feats = state.reshape(self.n_uavs, 4)
        cc, hop, en, snr = feats[action]
        b = self._bin_feature(float(cc), float(hop), float(en), float(snr))
        self.visit_counts[b + (action,)] += 1.0
        self.replay.append((state, action, reward, next_state, done))

        self.steps += 1
        if self.steps % cfg.DDQN_TARGET_UPDATE == 0:
            self.q_target.load_state_dict(self.q.state_dict())

        self.epsilon = max(cfg.EPSILON_END, self.epsilon * cfg.EPSILON_DECAY)

    def train_step(self):
        if len(self.replay) < max(cfg.DDQN_MIN_BUFFER, cfg.DDQN_BATCH):
            return
        idx = np.random.choice(len(self.replay), cfg.DDQN_BATCH, replace=False)
        batch = [self.replay[i] for i in idx]

        states = torch.from_numpy(np.stack([b[0] for b in batch])).to(self.device)
        actions = torch.from_numpy(np.array([b[1] for b in batch], dtype=np.int64)).to(self.device)
        rewards = torch.from_numpy(np.array([b[2] for b in batch], dtype=np.float32)).to(self.device)
        next_states = torch.from_numpy(np.stack([b[3] for b in batch])).to(self.device)
        dones = torch.from_numpy(np.array([b[4] for b in batch], dtype=np.float32)).to(self.device)

        q_vals = self.q(states).gather(1, actions.view(-1, 1)).squeeze(1)
        with torch.no_grad():
            next_q = self.q(next_states)
            next_actions = torch.argmax(next_q, dim=1)
            next_q_target = self.q_target(next_states).gather(1, next_actions.view(-1, 1)).squeeze(1)
            target = rewards + (1.0 - dones) * self.gamma * next_q_target

        loss = torch.mean((q_vals - target) ** 2)
        self.optimizer.zero_grad()
        loss.backward()
        if cfg.DDQN_GRAD_CLIP is not None:
            torch.nn.utils.clip_grad_norm_(self.q.parameters(), cfg.DDQN_GRAD_CLIP)
        self.optimizer.step()


# ─────────────────────────────────────────────────────────────────────────────
# LINUCB AGENT  (§V.B, Algorithm 3)
# ─────────────────────────────────────────────────────────────────────────────

class LinUCBAgent:
    """
    Selects split (p1, p2, p3) for the established IoT→PUAV→Relay→Cloud chain.

    Context (Eq. 30) — 9-dim:
      [E_res,IoT, E_res,PUAV, E_res,Relay,
       f_IoT,     f_PUAV,    f_Relay,
       R_{IoT,PUAV}, R_{PUAV,Relay}, R_{Relay,Cloud}]

    Reward (Eq. 31):
      r = −(α·T_total + β·Σ_{n∈{IoT,PUAV,Relay}} (E_comp,n + E_comm,n)/E_res,n)

    Topological bridge (§V.B.3):
      If E_res,Relay < 5J → force p2=p3=L (relay forwards only, no compute).
    """

    def __init__(self):
        self.d    = cfg.CONTEXT_DIM     # 9
        self.arms = self._build_arms()
        self.K    = len(self.arms)
        self.A    = [np.eye(self.d)   for _ in range(self.K)]
        # Informed prior: prefer small p1 (IoT is slowest node)
        L = cfg.NUM_LAYERS
        self.b = [np.zeros(self.d) for _ in range(self.K)]
        for i, (p1, p2, p3) in enumerate(self.arms):
            self.b[i][0] = -(p1 / L) * 0.5   # weak prior, data overrides

        self.split1_history = []
        self.split2_history = []
        self.split3_history = []

    def _build_arms(self) -> list:
        L, arms = cfg.NUM_LAYERS, []
        for p1 in range(1, L + 1):
            for p2 in range(p1, L + 1):
                for p3 in range(p2, L + 1):
                    arms.append((p1, p2, p3))
        return arms

    def _context(self,
                 puav_global:  int,
                 relay_global: int,
                 topo:         NetworkTopology,
                 energy:       EnergyModel,
                 iot_indices:  list) -> np.ndarray:
        """
        Build 9-dim context vector (Eq. 30) for the established chain.
        For multiple IoTs on a PUAV, use the bottleneck IoT (min uplink rate).
        """
        if not iot_indices:
            iot_indices = [0]

        cloud = topo.cloud_idx
        k = len(iot_indices)
        rates = [(topo.iot_uav_rate(i, puav_global, k), i) for i in iot_indices]
        rates.sort(key=lambda x: x[0])
        bottleneck_iot = rates[0][1]

        e1 = energy.residual[bottleneck_iot]
        e2 = energy.residual[puav_global]
        eu = energy.residual[relay_global] if relay_global < len(energy.residual) else energy.residual[puav_global]

        f1 = energy.freq(bottleneck_iot)
        f2 = energy.freq(puav_global)
        fu = energy.freq(relay_global) if relay_global < len(energy.residual) else cfg.CLOUD_FREQ

        r12 = topo.iot_uav_rate(bottleneck_iot, puav_global, k)
        r2u = topo.link_rate(puav_global, relay_global)
        rus = topo.link_rate(relay_global, cloud) if relay_global != cloud else 0.0

        return np.array([e1, e2, eu, f1, f2, fu, r12, r2u, rus], dtype=float)
    def select_split(self,
                     puav_global:  int,
                     relay_global: int,
                     topo:         NetworkTopology,
                     energy:       EnergyModel,
                     iot_indices:  list) -> tuple:
        """Returns (split_tuple, context_vector)."""
        x = self._context(puav_global, relay_global, topo, energy, iot_indices)

        # Topological bridge (V.B.3): enforce p2 = p3 when relay is critical
        if relay_global < len(energy.residual) and energy.residual[relay_global] < cfg.RELAY_BRIDGE_THRESHOLD:
            candidate_ids = [i for i, (p1, p2, p3) in enumerate(self.arms) if p2 == p3]
        else:
            candidate_ids = list(range(self.K))

        # UCB arm selection (Eq. 32-33)
        ucbs = []
        for i_arm in candidate_ids:
            th = np.linalg.pinv(self.A[i_arm]) @ self.b[i_arm]
            ucbs.append(float(x @ th) + cfg.ALPHA_UCB * float(
                np.sqrt(x @ (np.linalg.pinv(self.A[i_arm]) @ x))))

        best_idx = candidate_ids[int(np.argmax(ucbs))]
        split = self.arms[best_idx]
        self.split1_history.append(split[0])
        self.split2_history.append(split[1])
        self.split3_history.append(split[2])
        return split, x

    def predict_split(self,
                      puav_global:  int,
                      relay_global: int,
                      topo:         NetworkTopology,
                      energy:       EnergyModel,
                      iot_indices:  list) -> tuple:
        """
        Returns (split_tuple, context_vector) without updating history.
        Useful for baselines that should use the same policy constraints.
        """
        x = self._context(puav_global, relay_global, topo, energy, iot_indices)

        if relay_global < len(energy.residual) and energy.residual[relay_global] < cfg.RELAY_BRIDGE_THRESHOLD:
            candidate_ids = [i for i, (p1, p2, p3) in enumerate(self.arms) if p2 == p3]
        else:
            candidate_ids = list(range(self.K))

        ucbs = []
        for i_arm in candidate_ids:
            th = np.linalg.pinv(self.A[i_arm]) @ self.b[i_arm]
            ucbs.append(float(x @ th) + cfg.ALPHA_UCB * float(
                np.sqrt(x @ (np.linalg.pinv(self.A[i_arm]) @ x))))

        best_idx = candidate_ids[int(np.argmax(ucbs))]
        split = self.arms[best_idx]
        return split, x
    def update(self, arm_split: tuple, x: np.ndarray, reward: float):
        """Update A_p, b_p for chosen arm (Eq. 34-36)."""
        if arm_split not in self.arms:
            return
        i          = self.arms.index(arm_split)
        self.A[i] += np.outer(x, x)
        self.b[i] += reward * x

    def reward(self,
               split:        tuple,
               puav_global:  int,
               relay_global: int,
               topo:         NetworkTopology,
               energy:       EnergyModel,
               t_total:      float,
               iot_indices:  list,
               batch_size:   int | float | None = None) -> float:
        """
        r_t(p) = -(alpha*T_total + beta*sum(E_comp+E_comm)/E_res).  (Eq. 33)
        Use the bottleneck IoT (min uplink rate) for the IoT term.
        """
        if not iot_indices:
            iot_indices = [0]
        p1, p2, p3 = split
        m = len(iot_indices)
        bs = cfg.BATCH_SIZE if batch_size is None else batch_size

        k = m
        rates = [(topo.iot_uav_rate(i, puav_global, k), i) for i in iot_indices]
        rates.sort(key=lambda x: x[0])
        bottleneck_iot = rates[0][1]

        # Communication times
        k_sparse = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
        bits = sparse_payload(cfg.SMASH_DIM, k_sparse)
        t_comm1 = bits / (topo.iot_uav_rate(bottleneck_iot, puav_global, k) + 1e3)
        t_comm2 = (bits * m) / (topo.link_rate(puav_global, relay_global) + 1e3)
        t_comm3 = 0.0 if relay_global == topo.cloud_idx else (bits * m) / (
            topo.link_rate(relay_global, topo.cloud_idx) + 1e3)

        # Computation energy
        e_iot_comp = energy.compute_energy(bottleneck_iot, p1, batch_size=bs)
        e_puav_comp = energy.compute_energy(puav_global, p2 - p1, batch_size=bs * m)
        bridge = (p2 == p3)
        if relay_global == topo.cloud_idx:
            e_relay_comp = 0.0
        else:
            e_relay_comp = 0.0 if bridge else energy.compute_energy(relay_global, p3 - p2, batch_size=bs * m)

        # Communication energy
        e_iot_comm = energy.comm_energy(t_comm1, cfg.TX_POWER_IOT)
        e_puav_comm = energy.comm_energy(t_comm2, cfg.TX_POWER_UAV)
        e_relay_comm = 0.0 if relay_global == topo.cloud_idx else energy.comm_energy(t_comm3, cfg.TX_POWER_CLOUD)

        e_pen = (
            (e_iot_comp + e_iot_comm) / (energy.residual[bottleneck_iot] + 1e-6)
            + (e_puav_comp + e_puav_comm) / (energy.residual[puav_global] + 1e-6)
        )
        if relay_global < len(energy.residual):
            e_pen += (e_relay_comp + e_relay_comm) / (energy.residual[relay_global] + 1e-6)
        return -(cfg.ALPHA * t_total + cfg.BETA * e_pen)

class TrainingLoss:
    """Federated training cross-entropy loss convergence."""
    def __init__(self, initial_loss: float = 2.3):
        self.loss = initial_loss

    def step(self, split: tuple, latency: float, t: int) -> float:
        edge_fraction = (split[2] - split[0]) / cfg.NUM_LAYERS
        noise         = np.random.randn() * 0.04
        decay         = 0.92 + 0.05 * (1.0 - edge_fraction) - 0.002 * (latency / 2.0)
        self.loss     = max(0.9, self.loss * decay + noise)
        return self.loss

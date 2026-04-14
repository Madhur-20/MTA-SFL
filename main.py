# -*- coding: utf-8 -*-
"""
main.py
-------
MTA-SFL simulation with correct UAV swarm architecture.

Each round:
  1. topo.step(t)       — UAVs drift, graph updates, IoT→Cloud SNR refreshes
  2. puav = nearest UAV to IoT  (any UAV can be PUAV)
  3. DDQN selects relay from remaining N-1 UAVs  (any UAV can be Relay)
  4. LinUCB selects (p1,p2,p3) for IoT→PUAV→Relay→Cloud chain
  5. Latency computed for MTA-SFL and both baselines
  6. Agent updates, energy update, metrics recorded

Three systems compared
----------------------
  MTA-SFL         : 4-tier adaptive, DDQN routing + LinUCB splitting
  Static SFL      : 4-tier fixed — always UAV0 as PUAV, UAV1 as Relay,
                    split (6,12,18), no adaptation
  Adaptive 3-Tier : IoT → PUAV → Relay → Cloud, adaptive split
                    with closest-relay selection
  DRL + Fixed SFL : PUAV/Relay picked by DDQN, split points fixed
"""

import sys
import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config      import cfg
from environment import (NetworkTopology, EnergyModel,
                         compute_latency,
                         baseline_static_latency,
                         baseline_static_shortestpath_latency,
                         baseline_adaptive_shortestpath_latency,
                         baseline_centralized_relay_latency,
                         baseline_sota_adaptive_1to1_latency,
                         baseline_hierarchical_nosplit_latency,
                         compression_ratio,
                         sparse_payload,
                         flops)
from algorithms  import DDQNAgent, LinUCBAgent, TrainingLoss

OUTPUT_PATH = "MTA_SFL_dashboard.png"


# -----------------------------------------------------------------------------
# DASHBOARD HELPERS
# -----------------------------------------------------------------------------

def _styled_ax(fig, gs_pos):
    ax = fig.add_subplot(gs_pos, facecolor=cfg.AX_COLOR)
    ax.tick_params(colors=cfg.TEXT_COLOR, labelsize=8)
    for spine in ax.spines.values():
        spine.set_edgecolor('#30363d')
    ax.xaxis.label.set_color(cfg.TEXT_COLOR)
    ax.yaxis.label.set_color(cfg.TEXT_COLOR)
    ax.title.set_color(cfg.TEXT_COLOR)
    ax.grid(color='#21262d', linewidth=0.6, alpha=0.7)
    return ax


def _legend(ax):
    ax.legend(fontsize=7, framealpha=0.3, labelcolor=cfg.TEXT_COLOR,
              facecolor=cfg.AX_COLOR, edgecolor='#30363d')


def _moving_avg(x, w=5):
    return np.convolve(x, np.ones(w) / w, mode='valid')


# -----------------------------------------------------------------------------
# DATASET SPLIT-LEARNING HELPERS
# -----------------------------------------------------------------------------

def _require_torch():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "PyTorch/torchvision are required for dataset mode. "
            "Install them first, then rerun."
        ) from exc


def _build_mlp_layers(num_layers: int, input_dim: int, num_classes: int, hidden: int = 256):
    import torch.nn as nn

    layers = []
    for i in range(num_layers):
        if i == 0:
            layers.append(nn.Linear(input_dim, hidden))
        elif i == num_layers - 1:
            layers.append(nn.Linear(hidden, num_classes))
        else:
            if i % 2 == 1:
                layers.append(nn.ReLU())
            else:
                layers.append(nn.Linear(hidden, hidden))
    return nn.ModuleList(layers)


def _build_image_cnn_layers(num_layers: int, in_channels: int, num_classes: int):
    import torch.nn as nn

    # Compact CNN for MNIST/Fashion-MNIST/CIFAR-10
    layers = [
        nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),  # /2
        nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2),  # /4
        nn.Flatten(),
        nn.Linear(64 * 7 * 7 if in_channels == 1 else 64 * 8 * 8, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes),
    ]

    base_len = len(layers)
    if num_layers < base_len:
        raise ValueError(
            f"NUM_LAYERS ({num_layers}) is too small for Image CNN. "
            f"Set NUM_LAYERS >= {base_len}."
        )
    if num_layers > base_len:
        # Pad with identity layers so split-learning can still pick any split point.
        layers.extend([nn.Identity() for _ in range(num_layers - base_len)])

    return nn.ModuleList(layers)


def _build_har_cnn_layers(num_layers: int, num_classes: int):
    import torch.nn as nn

    # CNN over 9-channel, 128-timestep signals
    layers = [
        nn.Conv1d(9, 32, kernel_size=5, stride=1, padding=2),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2),  # 128 -> 64
        nn.Conv1d(32, 64, kernel_size=5, stride=1, padding=2),
        nn.ReLU(),
        nn.MaxPool1d(kernel_size=2),  # 64 -> 32
        nn.Flatten(),
        nn.Linear(64 * 32, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes),
    ]

    base_len = len(layers)
    if num_layers < base_len:
        raise ValueError(
            f"NUM_LAYERS ({num_layers}) is too small for HAR CNN. "
            f"Set NUM_LAYERS >= {base_len}."
        )
    if num_layers > base_len:
        # Pad with identity layers so split-learning can still pick any split point.
        layers.extend([nn.Identity() for _ in range(num_layers - base_len)])

    return nn.ModuleList(layers)


def _topk_compress(x, k_ratio: float):
    import torch
    flat = x.view(x.size(0), -1)
    dim = flat.size(1)
    k = max(1, int(k_ratio * dim))
    idx = torch.topk(flat.abs(), k, dim=1).indices
    vals = torch.gather(flat, 1, idx)
    return vals, idx, flat.shape, x.shape, k


def _topk_decompress(vals, idx, flat_shape, orig_shape):
    import torch
    out = torch.zeros(flat_shape, device=vals.device, dtype=vals.dtype)
    out.scatter_(1, idx, vals)
    return out.view(orig_shape)


class _LayerStack:
    def __init__(self, layers):
        import torch.nn as nn
        self.model = nn.Module()
        self.model.layers = layers

    def parameters(self):
        return self.model.layers.parameters()

    def to(self, device):
        self.model.to(device)
        return self

    def forward(self, x, start: int, end: int):
        for i in range(start, end):
            x = self.model.layers[i](x)
        return x


def _dataset_label() -> str:
    name = str(cfg.DATASET).strip().lower()
    if name in ("mnist",):
        return "MNIST"
    if name in ("fashion_mnist", "fashion-mnist", "fashion"):
        return "Fashion-MNIST"
    if name in ("cifar10", "cifar-10", "cifar"):
        return "CIFAR-10"
    if name in ("cifar100", "cifar-100"):
        return "CIFAR-100"
    if name in ("uci_har", "uci-har", "har"):
        return "UCI HAR"
    return cfg.DATASET


def _is_har() -> bool:
    name = str(cfg.DATASET).strip().lower()
    return name in ("uci_har", "uci-har", "har")


def _dataset_specs() -> tuple[int, int]:
    name = str(cfg.DATASET).strip().lower()
    if name in ("mnist", "fashion_mnist", "fashion-mnist", "fashion"):
        return 28 * 28, 10
    if name in ("cifar10", "cifar-10", "cifar"):
        return 32 * 32 * 3, 10
    if name in ("cifar100", "cifar-100"):
        return 32 * 32 * 3, 100
    if name in ("uci_har", "uci-har", "har"):
        return cfg.UCI_HAR_INPUT_DIM, cfg.UCI_HAR_CLASSES
    raise ValueError(
        f"Unknown dataset '{cfg.DATASET}'. Use 'mnist', 'fashion_mnist', 'cifar10', 'cifar100', or 'uci_har'."
    )


def _is_image_dataset() -> bool:
    name = str(cfg.DATASET).strip().lower()
    return name in ("mnist", "fashion_mnist", "fashion-mnist", "fashion",
                    "cifar10", "cifar-10", "cifar", "cifar100", "cifar-100")


def _image_channels() -> int:
    name = str(cfg.DATASET).strip().lower()
    if name in ("mnist", "fashion_mnist", "fashion-mnist", "fashion"):
        return 1
    if name in ("cifar10", "cifar-10", "cifar", "cifar100", "cifar-100"):
        return 3
    raise ValueError(f"Unknown image dataset '{cfg.DATASET}'.")


def _load_uci_har(root: str):
    import os
    import zipfile
    import urllib.request
    import numpy as np
    import torch
    from torch.utils.data import TensorDataset
    # Always resolve to an absolute path (avoid cwd surprises)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.join(base_dir, root)

    data_dir = os.path.join(root, "UCI HAR Dataset")
    if not os.path.isdir(data_dir):
        os.makedirs(root, exist_ok=True)

        # Prefer an existing zip if present (two common names)
        zip_candidates = [
            os.path.join(root, "UCI_HAR_Dataset.zip"),
            os.path.join(root, "UCI HAR Dataset.zip"),
        ]
        zip_path = next((p for p in zip_candidates if os.path.exists(p)), None)
        if zip_path is None:
            zip_path = zip_candidates[0]
            urllib.request.urlretrieve(cfg.UCI_HAR_URL, zip_path)

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(root)

    # Load raw inertial signals (9 channels x 128 timesteps)
    def _load_signals(split: str):
        base = os.path.join(data_dir, split, "Inertial Signals")
        names = [
            "body_acc_x", "body_acc_y", "body_acc_z",
            "body_gyro_x", "body_gyro_y", "body_gyro_z",
            "total_acc_x", "total_acc_y", "total_acc_z",
        ]
        arrays = []
        for name in names:
            path = os.path.join(base, f"{name}_{split}.txt")
            arrays.append(np.loadtxt(path, dtype=np.float32))
        # Each array: (N, 128). Stack to (N, 9, 128)
        return np.stack(arrays, axis=1)

    train_x = _load_signals("train")
    test_x = _load_signals("test")
    train_y = np.loadtxt(os.path.join(data_dir, "train", "y_train.txt"), dtype=np.int64)
    test_y = np.loadtxt(os.path.join(data_dir, "test", "y_test.txt"), dtype=np.int64)

    # Labels are 1..6; shift to 0..5
    train_y = train_y - 1
    test_y = test_y - 1

    train_ds = TensorDataset(torch.from_numpy(train_x), torch.from_numpy(train_y))
    test_ds = TensorDataset(torch.from_numpy(test_x), torch.from_numpy(test_y))
    return train_ds, test_ds


def _setup_mnist(num_iots: int):
    import torch
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    ds_name = str(cfg.DATASET).strip().lower()
    if ds_name in ("mnist",):
        train = datasets.MNIST(root="data", train=True, download=False, transform=transform)
        test = datasets.MNIST(root="data", train=False, download=False, transform=transform)
    elif ds_name in ("fashion_mnist", "fashion-mnist", "fashion"):
        train = datasets.FashionMNIST(root="data", train=True, download=False, transform=transform)
        test = datasets.FashionMNIST(root="data", train=False, download=False, transform=transform)
    elif ds_name in ("cifar10", "cifar-10", "cifar"):
        train = datasets.CIFAR10(root="data", train=True, download=False, transform=transform)
        test = datasets.CIFAR10(root="data", train=False, download=False, transform=transform)
    elif ds_name in ("cifar100", "cifar-100"):
        train = datasets.CIFAR100(root="data", train=True, download=False, transform=transform)
        test = datasets.CIFAR100(root="data", train=False, download=False, transform=transform)
    elif ds_name in ("uci_har", "uci-har", "har"):
        train, test = _load_uci_har("data")
    else:
        raise ValueError(
            f"Unknown dataset '{cfg.DATASET}'. Use 'mnist', 'fashion_mnist', 'cifar10', 'cifar100', or 'uci_har'."
        )

    if cfg.MNIST_SUBSET:
        subset_idx = list(range(min(cfg.MNIST_SUBSET, len(train))))
        train = Subset(train, subset_idx)

    # Partition indices across IoTs
    indices = list(range(len(train)))
    splits = np.array_split(indices, num_iots)

    loaders = []
    for split in splits:
        subset = Subset(train, list(split))
        loaders.append(DataLoader(subset,
                                  batch_size=cfg.MNIST_BATCH,
                                  shuffle=True,
                                  drop_last=True))
    iters = [iter(dl) for dl in loaders]
    test_loader = DataLoader(test, batch_size=cfg.MNIST_BATCH, shuffle=False)
    device = torch.device("cpu")
    return loaders, iters, test_loader, device

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_simulation(seed: int | None = None, report_mode: str = "full") -> dict:
    if seed is None:
        seed = int(time.time())
    np.random.seed(seed)

    topo    = NetworkTopology()
    energy  = EnergyModel()
    ddqn    = DDQNAgent()
    linucb  = LinUCBAgent()
    linucb_sp = LinUCBAgent()
    linucb_central = LinUCBAgent()
    loss_fn = TrainingLoss()

    use_mnist = bool(cfg.USE_MNIST)

    if use_mnist:
        _require_torch()
        import torch
        import torch.nn as nn

        loaders, iters, test_loader, device = _setup_mnist(cfg.NUM_IOTS)
        _, num_classes = _dataset_specs()

        if _is_har():
            layer_builder = lambda: _build_har_cnn_layers(cfg.NUM_LAYERS, num_classes)
        elif _is_image_dataset():
            in_ch = _image_channels()
            layer_builder = lambda: _build_image_cnn_layers(cfg.NUM_LAYERS, in_ch, num_classes)
        else:
            input_dim, _ = _dataset_specs()
            layer_builder = lambda: _build_mlp_layers(cfg.NUM_LAYERS, input_dim, num_classes)

        iot_models = [_LayerStack(layer_builder()).to(device)
                      for _ in range(cfg.NUM_IOTS)]
        puav_model  = _LayerStack(layer_builder()).to(device)
        relay_model = _LayerStack(layer_builder()).to(device)
        cloud_model = _LayerStack(layer_builder()).to(device)

        iot_opts = [torch.optim.Adam(m.parameters(), lr=cfg.MNIST_LR)
                    for m in iot_models]
        shared_params = (list(puav_model.parameters())
                         + list(relay_model.parameters())
                         + list(cloud_model.parameters()))
        shared_opt = torch.optim.Adam(shared_params, lr=cfg.MNIST_LR)
        criterion = nn.CrossEntropyLoss()


        def eval_accuracy(split_eval: tuple):
            # Use IoT0 + shared PUAV/Relay/Cloud for evaluation
            iot_models[0].model.eval()
            puav_model.model.eval()
            relay_model.model.eval()
            cloud_model.model.eval()

            correct = 0
            total = 0
            p1e, p2e, p3e = split_eval
            with torch.no_grad():
                for x, y in test_loader:
                    x = x.to(device)
                    if _is_image_dataset():
                        # Keep image shape for 2D CNN
                        pass
                    elif not _is_har():
                        x = x.view(x.size(0), -1)
                    y = y.to(device)
                    out = iot_models[0].forward(x, 0, p1e)
                    out = puav_model.forward(out, p1e, p2e)
                    out = relay_model.forward(out, p2e, p3e)
                    out = cloud_model.forward(out, p3e, cfg.NUM_LAYERS)
                    preds = out.argmax(dim=1)
                    correct += (preds == y).sum().item()
                    total += y.size(0)

            iot_models[0].model.train()
            puav_model.model.train()
            relay_model.model.train()
            cloud_model.model.train()
            return 100.0 * correct / max(total, 1)

        def next_batch(iot_idx: int):
            try:
                x, y = next(iters[iot_idx])
            except StopIteration:
                iters[iot_idx] = iter(loaders[iot_idx])
                x, y = next(iters[iot_idx])
            return x.to(device), y.to(device)

    k_sparse = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)

    mta_lat    = []
    static_lat = []
    static_sp_lat = []
    adaptive_sp_lat = []
    central_lat = []
    sota_lat = []
    tier3_lat  = []
    hfl_lat    = []
    drl_lat    = []
    loss_curve = []
    cc_curve   = []
    cr_curve   = []
    rew_curve  = []
    split1_curve = []
    split2_curve = []
    split3_curve = []
    puav_history  = []
    relay_history = []
    unassigned_curve = []
    acc_curve = []
    last_split = (cfg.NUM_LAYERS // 3, 2 * cfg.NUM_LAYERS // 3, cfg.NUM_LAYERS)

    print("=" * 70)
    print("  Multi-Tier Adaptive Split Federated Learning (MTA-SFL)")
    print("  UAV Swarm Simulation  |  Cloud Server @ ~1000 m")
    print(f"  Swarm: {cfg.NUM_UAVS} UAVs | IoTs: {cfg.NUM_IOTS} | cap k={cfg.MAX_IOTS_PER_UAV}")
    if use_mnist:
        print(f"  Mode: {_dataset_label()} split-learning (real training time)")
    if report_mode == "datasets":
        print("  Comparing: MTA-SFL | Static SFL (Shortest Path) | Adaptive SFL (Shortest Path) | "
              "Centralized Relay | SOTA Adaptive SFL (1:1) | DDQN+Fixed")
    else:
        print("  Comparing: MTA-SFL | Static SFL (4-tier) | Static SFL (Shortest Path) | "
              "Adaptive SFL (Shortest Path) | Centralized Relay | "
              "SOTA Adaptive SFL (1:1) | Adaptive 3-Tier | H-FL | DDQN+Fixed")
    print("=" * 70)

    for t in range(1, cfg.NUM_ROUNDS + 1):
        bs_eff = cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES if use_mnist else cfg.BATCH_SIZE

        # Step 1: Update topology
        topo.step(t)

        # Step 2: IoT -> UAV association by best SNR with capacity k
        assignments, unassigned = topo.assign_iots_to_uavs(cfg.MAX_IOTS_PER_UAV)
        connected_iots = [iot for group in assignments.values() for iot in group]
        unassigned_curve.append(len(unassigned))

        group_records = []
        round_mta_sum = 0.0
        round_cc_sum  = 0.0
        round_rew_sum = 0.0
        round_split_sum = np.zeros(3, dtype=float)
        round_t3_sum = 0.0
        round_drl_sum = 0.0
        round_loss_sum = 0.0
        round_count = 0
        puav_weighted = 0.0
        round_train_sum = 0.0

        for puav_global, iot_list in assignments.items():
            if not iot_list:
                continue

            state = ddqn.build_state(puav_global, topo, energy)
            relay_uav, r_int = ddqn.select_action(state, puav_global, topo)
            relay_global = topo.uav_start + relay_uav

            split, ctx = linucb.select_split(
                puav_global, relay_global, topo, energy, iot_list)
            p1, p2, p3 = split
            bridge      = (p2 == p3)
            drl_split   = cfg.DRL_FIXED_SPLIT

            relay_closest = topo.closest_uav_to_uav(puav_global)
            if relay_closest is None:
                relay_closest = puav_global
            split_t3, _ = linucb.predict_split(
                puav_global, relay_closest, topo, energy, iot_list)

            # ---------------------------------------------------------
            # MTA latency: real dataset training time + simulated comm
            # ---------------------------------------------------------
            if use_mnist:
                # Real training time for this PUAV batch
                for iot in iot_list:
                    iot_opts[iot].zero_grad(set_to_none=True)
                shared_opt.zero_grad(set_to_none=True)

                smashed_list = []
                label_list = []
                t_comm1_max = 0.0

                t_real = 0.0
                loss_val = 0.0

                for _ in range(cfg.MNIST_MAX_BATCHES):
                    t0 = time.perf_counter()
                    smashed_list.clear()
                    label_list.clear()
                    t_comm1_max = 0.0
                    bits = None

                    for iot in iot_list:
                        x, y = next_batch(iot)
                        if _is_image_dataset():
                            pass
                        elif not _is_har():
                            x = x.view(x.size(0), -1)
                        smashed = iot_models[iot].forward(x, 0, p1)

                        # Top-k sparsification (compress + decompress)
                        vals, idx, flat_shape, orig_shape, k = _topk_compress(smashed, cfg.TOP_K_RATIO)
                        smashed = _topk_decompress(vals, idx, flat_shape, orig_shape)

                        smashed_list.append(smashed)
                        label_list.append(y)

                        # OFDMA uplink comm time (simulated)
                        if bits is None:
                            dim = flat_shape[1]
                            bits = sparse_payload(dim, k)
                        t_comm1 = bits / (topo.iot_uav_rate(iot, puav_global, len(iot_list)) + 1e3)
                        t_comm1_max = max(t_comm1_max, t_comm1)

                    smashed_all = torch.cat(smashed_list, dim=0)
                    labels_all = torch.cat(label_list, dim=0)

                    out = puav_model.forward(smashed_all, p1, p2)
                    out = relay_model.forward(out, p2, p3)
                    out = cloud_model.forward(out, p3, cfg.NUM_LAYERS)

                    loss = criterion(out, labels_all)
                    loss.backward()

                    for iot in iot_list:
                        iot_opts[iot].step()
                        iot_opts[iot].zero_grad(set_to_none=True)
                    shared_opt.step()
                    shared_opt.zero_grad(set_to_none=True)

                    t1 = time.perf_counter()
                    t_real += (t1 - t0)
                    loss_val += float(loss.item())

                # Simulated comm for PUAV->Relay and Relay->Cloud
                m = len(iot_list) * cfg.MNIST_MAX_BATCHES
                if bits is None:
                    k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
                    bits = sparse_payload(cfg.SMASH_DIM, k)
                t_comm2 = (bits * m) / (topo.link_rate(puav_global, relay_global) + 1e3)
                t_comm3 = (bits * m) / (topo.link_rate(relay_global, topo.cloud_idx) + 1e3)

                t_mta = t_real + t_comm1_max + t_comm2 + t_comm3
                loss_val = loss_val / max(cfg.MNIST_MAX_BATCHES, 1)
            else:
                t_mta = compute_latency(split, puav_global, relay_global, topo, energy, iot_list)
                t_real = 0.0
                loss_val = None
                m = len(iot_list)
                k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
                bits = sparse_payload(cfg.SMASH_DIM, k)
                t_comm2 = (bits * m) / (topo.link_rate(puav_global, relay_global) + 1e3)
                t_comm3 = (bits * m) / (topo.link_rate(relay_global, topo.cloud_idx) + 1e3)

            # DRL routing + fixed split baseline (same relay as DDQN)
            t_drl = compute_latency(drl_split, puav_global, relay_global, topo, energy, iot_list,
                                    batch_size=bs_eff)
            # Adaptive 3-tier baseline uses same LinUCB policy constraints
            t_t3  = compute_latency(split_t3, puav_global, relay_closest, topo, energy, iot_list,
                                    batch_size=bs_eff)

            # DDQN extrinsic reward (Eq. 27) using actual relay energy
            cc = topo.clustering_coefficient(relay_global)
            hop = topo.hop_count_to_cloud(relay_global)
            e_res = energy.residual[relay_global]
            e_comp_relay = 0.0 if bridge else energy.compute_energy(
                relay_global, p3 - p2, batch_size=bs_eff * len(iot_list))
            e_comm_relay = energy.comm_energy(t_comm3, cfg.TX_POWER_CLOUD)
            e_hover_relay = energy.hover_energy(t_mta)
            e_ratio = (e_comp_relay + e_comm_relay + e_hover_relay) / (e_res + 1e-6)
            r_ext   = cfg.W1 * cc - cfg.W2 * hop - cfg.W3 * e_ratio
            r_total = r_ext + r_int
            r_linucb = linucb.reward(
                split, puav_global, relay_global, topo, energy, t_mta, iot_list, batch_size=bs_eff)

            group_records.append({
                "puav": puav_global,
                "relay": relay_global,
                "relay_uav": relay_uav,
                "state": state,
                "r_int": r_int,
                "split": split,
                "ctx": ctx,
                "t_mta": t_mta,
                "r_total": r_total,
                "r_linucb": r_linucb,
                "iot_list": iot_list,
                "bridge": bridge,
                "t_comm2": t_comm2,
                "t_comm3": t_comm3,
            })

            round_mta_sum += t_mta * len(iot_list)
            round_t3_sum  += t_t3 * len(iot_list)
            round_drl_sum += t_drl * len(iot_list)
            round_train_sum += t_real * len(iot_list)
            round_cc_sum  += topo.clustering_coefficient(relay_global) * len(iot_list)
            round_rew_sum += r_ext * len(iot_list)
            round_split_sum += np.array(split) * len(iot_list)
            if loss_val is not None:
                round_loss_sum += loss_val * len(iot_list)
            round_count   += len(iot_list)
            puav_weighted += (puav_global - topo.uav_start) * len(iot_list)

        if round_count == 0:
            # No IoTs connected this round; skip metrics to avoid div-by-zero
            continue

        t_mta_round = round_mta_sum / round_count
        t_train_round = (round_train_sum / round_count) if use_mnist else 0.0
        t_static    = baseline_static_latency(topo, energy, connected_iots, batch_size=bs_eff) + t_train_round
        t_static_sp = baseline_static_shortestpath_latency(topo, energy, connected_iots,
                                                           batch_size=bs_eff) + t_train_round
        t_adapt_sp  = baseline_adaptive_shortestpath_latency(topo, energy, connected_iots,
                                                             linucb_sp, batch_size=bs_eff) + t_train_round
        t_central   = baseline_centralized_relay_latency(topo, energy, connected_iots,
                                                         linucb_central, batch_size=bs_eff) + t_train_round
        t_sota      = baseline_sota_adaptive_1to1_latency(topo, energy, connected_iots,
                                                          batch_size=bs_eff) + t_train_round
        t_3tier     = (round_t3_sum / round_count) + t_train_round
        t_hfl       = baseline_hierarchical_nosplit_latency(topo, energy, connected_iots, batch_size=bs_eff) + t_train_round
        t_drl_round = (round_drl_sum / round_count) + t_train_round

        # Step 7: Agent updates (use next-state topology)
        topo.step(t)
        for rec in group_records:
            puav = rec["puav"]
            s_next = ddqn.build_state(puav, topo, energy)
            ddqn.remember(rec["state"], rec["relay_uav"], rec["r_total"], s_next, False)
            ddqn.train_step()
            linucb.update(rec["split"], rec["ctx"], rec["r_linucb"])

        # Step 8: Energy update (simulated)
        k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
        bits = sparse_payload(cfg.SMASH_DIM, k)
        bs_eff = cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES if use_mnist else cfg.BATCH_SIZE
        for rec in group_records:
            p1, p2, p3 = rec["split"]
            bridge = rec["bridge"]
            iot_list = rec["iot_list"]
            puav = rec["puav"]
            relay = rec["relay"]
            m = len(iot_list)

            # IoTs compute and uplink on OFDMA
            for iot in iot_list:
                t_comm1 = bits / (topo.iot_uav_rate(iot, puav, m) + 1e3)
                e_comp_iot = energy.compute_energy(iot, p1, batch_size=bs_eff)
                energy.update(iot, e_comp_iot, energy.comm_energy(t_comm1, cfg.TX_POWER_IOT))

            # PUAV compute/comm on stacked batch
            t_comm2 = rec.get("t_comm2", (bits * m) / (topo.link_rate(puav, relay) + 1e3))
            e_comp_puav = energy.compute_energy(puav, p2 - p1, batch_size=bs_eff * m)
            energy.update(puav,
                          e_comp_puav, energy.comm_energy(t_comm2, cfg.TX_POWER_UAV),
                          energy.hover_energy(rec["t_mta"]))

            # Relay compute/comm on stacked batch
            t_comm3 = rec.get("t_comm3", (bits * m) / (topo.link_rate(relay, topo.cloud_idx) + 1e3))
            e_comp_relay = 0.0 if bridge else energy.compute_energy(relay, p3 - p2, batch_size=bs_eff * m)
            energy.update(relay,
                          e_comp_relay, energy.comm_energy(t_comm3, cfg.TX_POWER_CLOUD),
                          energy.hover_energy(rec["t_mta"]))

        # Step 9: Record metrics
        avg_split = (round_split_sum / round_count).round().astype(int)
        last_split = (int(avg_split[0]), int(avg_split[1]), int(avg_split[2]))
        if use_mnist:
            loss = round_loss_sum / round_count
        else:
            loss = loss_fn.step(tuple(avg_split), t_mta_round, t)
        cc_v = round_cc_sum / round_count
        cr_v = compression_ratio(cfg.SMASH_DIM, k_sparse)

        mta_lat.append(t_mta_round); static_lat.append(t_static)
        static_sp_lat.append(t_static_sp)
        adaptive_sp_lat.append(t_adapt_sp)
        central_lat.append(t_central)
        sota_lat.append(t_sota)
        tier3_lat.append(t_3tier); hfl_lat.append(t_hfl); drl_lat.append(t_drl_round); loss_curve.append(loss)
        cc_curve.append(cc_v); cr_curve.append(cr_v)
        rew_curve.append(round_rew_sum / round_count)
        split1_curve.append(avg_split[0])
        split2_curve.append(avg_split[1])
        split3_curve.append(avg_split[2])
        puav_history.append(puav_weighted / round_count)

        if group_records:
            relay_history.append(group_records[0]["relay_uav"])
        else:
            relay_history.append(-1)

        if use_mnist and (t % cfg.MNIST_TEST_EVERY == 0):
            acc = eval_accuracy(last_split)
            acc_curve.append(acc)
        elif use_mnist:
            acc_curve.append(acc_curve[-1] if acc_curve else 0.0)

        if t % 10 == 0:
            if report_mode == "datasets":
                print(f"  Round {t:3d} | MTA: {t_mta_round:.3f}s | "
                      f"SP-Static: {t_static_sp:.3f}s | "
                      f"SP-Adapt: {t_adapt_sp:.3f}s | "
                      f"Central: {t_central:.3f}s | "
                      f"SOTA-1:1: {t_sota:.3f}s | "
                      f"DDQN+Fixed: {t_drl_round:.3f}s | "
                      f"Loss: {loss:.3f} | "
                      f"Connected IoTs: {round_count} | "
                      f"Unassigned: {len(unassigned)}")
            else:
                print(f"  Round {t:3d} | MTA: {t_mta_round:.3f}s | "
                      f"Static: {t_static:.3f}s | "
                      f"SP-Static: {t_static_sp:.3f}s | "
                      f"SP-Adapt: {t_adapt_sp:.3f}s | "
                      f"Central: {t_central:.3f}s | "
                      f"SOTA-1:1: {t_sota:.3f}s | "
                      f"3-Tier: {t_3tier:.3f}s | "
                      f"H-FL: {t_hfl:.3f}s | "
                      f"DDQN+Fixed: {t_drl_round:.3f}s | "
                      f"Loss: {loss:.3f} | "
                      f"Connected IoTs: {round_count} | "
                      f"Unassigned: {len(unassigned)}")

    mta  = np.array(mta_lat)
    sta  = np.array(static_lat)
    stp  = np.array(static_sp_lat)
    asp  = np.array(adaptive_sp_lat)
    cen  = np.array(central_lat)
    sot  = np.array(sota_lat)
    t3   = np.array(tier3_lat)
    th   = np.array(hfl_lat)
    td   = np.array(drl_lat)

    red_static = (1 - mta.mean() / sta.mean()) * 100
    red_stp    = (1 - mta.mean() / stp.mean()) * 100
    red_asp    = (1 - mta.mean() / asp.mean()) * 100
    red_cen    = (1 - mta.mean() / cen.mean()) * 100
    red_sot    = (1 - mta.mean() / sot.mean()) * 100
    red_3tier  = (1 - mta.mean() / t3.mean())  * 100
    red_hfl    = (1 - mta.mean() / th.mean())  * 100
    red_drl    = (1 - mta.mean() / td.mean())  * 100

    print()
    print("  Simulation complete.")
    print(f"  {'System':<34} {'Avg Latency':>12}  {'MTA Reduction':>14}")
    print(f"  {'-'*58}")
    print(f"  {'MTA-SFL':<34} {mta.mean():>11.4f}s  {'-':>14}")
    if report_mode != "datasets":
        print(f"  {'Static SFL (4-tier)':<34} {sta.mean():>11.4f}s  {red_static:>+13.1f}%")
    print(f"  {'Static SFL (Shortest Path)':<34} {stp.mean():>11.4f}s  {red_stp:>+13.1f}%")
    print(f"  {'Adaptive SFL (Shortest Path)':<34} {asp.mean():>11.4f}s  {red_asp:>+13.1f}%")
    print(f"  {'Centralized Relay SFL':<34} {cen.mean():>11.4f}s  {red_cen:>+13.1f}%")
    print(f"  {'SOTA Adaptive SFL (1:1)':<34} {sot.mean():>11.4f}s  {red_sot:>+13.1f}%")
    if report_mode != "datasets":
        print(f"  {'Adaptive 3-Tier (Shortest Path)':<34} {t3.mean():>11.4f}s  {red_3tier:>+13.1f}%")
        print(f"  {'H-FL (No Split)':<34} {th.mean():>11.4f}s  {red_hfl:>+13.1f}%")
    print(f"  {'DDQN + Fixed Split':<34} {td.mean():>11.4f}s  {red_drl:>+13.1f}%")
    if report_mode != "datasets":
        print(f"  MTA < Static: {(mta<sta).sum()}/{len(mta)} rounds   "
              f"MTA < SP-Static: {(mta<stp).sum()}/{len(mta)} rounds   "
              f"MTA < SP-Adapt: {(mta<asp).sum()}/{len(mta)} rounds")
        print(f"  MTA < Central: {(mta<cen).sum()}/{len(mta)} rounds   "
              f"MTA < SOTA-1:1: {(mta<sot).sum()}/{len(mta)} rounds   "
              f"MTA < 3-Tier: {(mta<t3).sum()}/{len(mta)} rounds")
        print(f"  MTA < H-FL: {(mta<th).sum()}/{len(mta)} rounds   "
              f"MTA < DDQN+Fixed: {(mta<td).sum()}/{len(mta)} rounds")
    else:
        print(f"  MTA < SP-Static: {(mta<stp).sum()}/{len(mta)} rounds   "
              f"MTA < SP-Adapt: {(mta<asp).sum()}/{len(mta)} rounds   "
              f"MTA < Central: {(mta<cen).sum()}/{len(mta)} rounds")
        print(f"  MTA < SOTA-1:1: {(mta<sot).sum()}/{len(mta)} rounds   "
              f"MTA < DDQN+Fixed: {(mta<td).sum()}/{len(mta)} rounds")
    print(f"  Avg Compression Ratio: {np.mean(cr_curve):.2f}x")
    print(f"  Avg Unassigned IoTs: {np.mean(unassigned_curve):.2f}")

    return {
        "mta_latencies"    : mta,
        "static_latencies" : sta,
        "static_sp_latencies": stp,
        "adaptive_sp_latencies": asp,
        "central_latencies": cen,
        "sota_latencies": sot,
        "tier3_latencies"  : t3,
        "hfl_latencies"    : th,
        "drl_latencies"    : td,
        "loss_curve"       : np.array(loss_curve),
        "cc_curve"         : np.array(cc_curve),
        "cr_curve"         : np.array(cr_curve),
        "reward_curve"     : np.array(rew_curve),
        "split1_curve"     : np.array(split1_curve),
        "split2_curve"     : np.array(split2_curve),
        "split3_curve"     : np.array(split3_curve),
        "relay_counts"     : ddqn.relay_counts.copy(),
        "puav_history"     : np.array(puav_history),
        "acc_curve"       : np.array(acc_curve),
    }


def plot_dashboard(results: dict, save_path: str):
    mta    = results['mta_latencies']
    static = results['static_latencies']
    stp    = results.get('static_sp_latencies', np.array([]))
    asp    = results.get('adaptive_sp_latencies', np.array([]))
    cen    = results.get('central_latencies', np.array([]))
    sot    = results.get('sota_latencies', np.array([]))
    tier3  = results['tier3_latencies']
    hfl    = results['hfl_latencies']
    drl    = results['drl_latencies']
    loss   = results['loss_curve']
    acc    = results.get('acc_curve', np.array([]))
    cc     = results['cc_curve']
    cr     = results['cr_curve']
    rew    = results['reward_curve']
    sp1    = results['split1_curve']
    sp2    = results['split2_curve']
    sp3    = results['split3_curve']
    rcnt   = results['relay_counts']

    T      = len(mta)
    rounds = np.arange(1, T + 1)

    red_vs_static = (1.0 - mta / (static + 1e-9)) * 100.0
    red_vs_stp    = (1.0 - mta / (stp    + 1e-9)) * 100.0 if len(stp) else None
    red_vs_asp    = (1.0 - mta / (asp    + 1e-9)) * 100.0 if len(asp) else None
    red_vs_cen    = (1.0 - mta / (cen    + 1e-9)) * 100.0 if len(cen) else None
    red_vs_sot    = (1.0 - mta / (sot    + 1e-9)) * 100.0 if len(sot) else None
    red_vs_3tier  = (1.0 - mta / (tier3  + 1e-9)) * 100.0
    red_vs_hfl    = (1.0 - mta / (hfl    + 1e-9)) * 100.0
    red_vs_drl    = (1.0 - mta / (drl    + 1e-9)) * 100.0
    avg_rs = float(np.mean(red_vs_static))
    avg_stp = float(np.mean(red_vs_stp)) if red_vs_stp is not None else None
    avg_asp = float(np.mean(red_vs_asp)) if red_vs_asp is not None else None
    avg_cen = float(np.mean(red_vs_cen)) if red_vs_cen is not None else None
    avg_sot = float(np.mean(red_vs_sot)) if red_vs_sot is not None else None
    avg_r3 = float(np.mean(red_vs_3tier))
    avg_rh = float(np.mean(red_vs_hfl))
    avg_rd = float(np.mean(red_vs_drl))
    avg_cr = float(np.mean(cr))

    fig = plt.figure(figsize=(18, 13), facecolor=cfg.BG_COLOR)
    cloud_dist = float(np.linalg.norm(np.array(cfg.CLOUD_POS) - np.array(cfg.IOT_CENTER)))
    fig.suptitle(
        "Multi-Tier Adaptive Split Federated Learning (MTA-SFL)\n"
        f"{_dataset_label()}  |  UAV Swarm Simulation  |  Cloud Server @ ~{cloud_dist:.0f} m  |  "
        f"{cfg.NUM_UAVS} UAVs | {cfg.NUM_IOTS} IoTs | k={cfg.MAX_IOTS_PER_UAV}",
        fontsize=13, fontweight='bold', color=cfg.TEXT_COLOR, y=0.98,
    )
    gs = gridspec.GridSpec(3, 3, figure=fig,
                           hspace=0.44, wspace=0.35,
                           left=0.06, right=0.97,
                           top=0.92, bottom=0.06)

    # [0,0] Latency 3-way
    ax1 = _styled_ax(fig, gs[0, 0])
    if len(stp):
        ax1.plot(rounds, stp,  color=cfg.GOLD, lw=1.0, ls=':',
                 label='Static SFL (Shortest Path)', alpha=0.8)
    if len(asp):
        ax1.plot(rounds, asp,  color=cfg.TEAL, lw=1.0, ls=':',
                 label='Adaptive SFL (Shortest Path)', alpha=0.8)
    if len(cen):
        ax1.plot(rounds, cen,  color=cfg.BAR_BLUE, lw=1.0, ls=':',
                 label='Centralized Relay SFL', alpha=0.8)
    if len(sot):
        ax1.plot(rounds, sot,  color=cfg.PURPLE, lw=1.0, ls=':',
                 label='SOTA Adaptive SFL (1:1)', alpha=0.8)
    ax1.plot(rounds, tier3,  color=cfg.PURPLE, lw=1.1, ls='-.',
             label='Adaptive 3-Tier SFL (Closest Relay)', alpha=0.85)
    ax1.plot(rounds, hfl,    color=cfg.TEAL,   lw=1.1, ls='-.',
             label='H-FL (No Split)', alpha=0.85)
    ax1.plot(rounds, drl,    color=cfg.GOLD,   lw=1.1, ls='--',
             label='DDQN + Fixed Split', alpha=0.85)
    ax1.plot(rounds, static, color=cfg.CORAL,  lw=1.1, ls='--',
             label='Static SFL (4-tier)',        alpha=0.85)
    ax1.plot(rounds, mta,    color=cfg.CYAN,   lw=1.8,
             label='MTA-SFL (proposed)')
    ax1.set_title('End-to-End Latency: 3-Way Comparison', fontsize=9)
    ax1.set_xlabel('Round', fontsize=8)
    ax1.set_ylabel('Latency (s)', fontsize=8)
    _legend(ax1)

    # [0,1] Test Accuracy (dataset)
    if acc is not None and len(acc) == len(rounds) and np.max(acc) > 0:
        ax_acc = _styled_ax(fig, gs[0, 1])
        if len(acc) >= 5:
            acc_ma = _moving_avg(acc, 5)
            ax_acc.plot(rounds[4:], acc_ma, color=cfg.GOLD, lw=1.8,
                        label='Test accuracy')
        ax_acc.set_title(f'{_dataset_label()} Test Accuracy (Test Set %)', fontsize=9)
        ax_acc.set_xlabel('Round', fontsize=8)
        ax_acc.set_ylabel('Accuracy', fontsize=8)
        ax_acc.set_ylim(0, 100)
        _legend(ax_acc)
    else:
        fig.add_subplot(gs[0, 1]).set_visible(False)

    # [0,2] Latency Reduction
    ax2 = _styled_ax(fig, gs[0, 2])
    ax2.fill_between(rounds, red_vs_static, 0,
                     where=(red_vs_static > 0), color=cfg.CORAL,  alpha=0.25)
    if red_vs_stp is not None:
        ax2.fill_between(rounds, red_vs_stp, 0,
                         where=(red_vs_stp > 0), color=cfg.GOLD,  alpha=0.18)
    if red_vs_asp is not None:
        ax2.fill_between(rounds, red_vs_asp, 0,
                         where=(red_vs_asp > 0), color=cfg.TEAL,  alpha=0.18)
    if red_vs_cen is not None:
        ax2.fill_between(rounds, red_vs_cen, 0,
                         where=(red_vs_cen > 0), color=cfg.BAR_BLUE,  alpha=0.15)
    if red_vs_sot is not None:
        ax2.fill_between(rounds, red_vs_sot, 0,
                         where=(red_vs_sot > 0), color=cfg.PURPLE,  alpha=0.15)
    ax2.fill_between(rounds, red_vs_3tier, 0,
                     where=(red_vs_3tier > 0),  color=cfg.PURPLE, alpha=0.25)
    ax2.fill_between(rounds, red_vs_hfl, 0,
                     where=(red_vs_hfl > 0),  color=cfg.TEAL, alpha=0.20)
    ax2.fill_between(rounds, red_vs_drl, 0,
                     where=(red_vs_drl > 0),  color=cfg.GOLD, alpha=0.18)
    ax2.plot(rounds, red_vs_static, color=cfg.CORAL,  lw=1.2,
             label=f'vs Static SFL     (avg {avg_rs:.1f}%)')
    if red_vs_stp is not None:
        ax2.plot(rounds, red_vs_stp, color=cfg.GOLD,  lw=1.1,
                 label=f'vs Static SP     (avg {avg_stp:.1f}%)')
    if red_vs_asp is not None:
        ax2.plot(rounds, red_vs_asp, color=cfg.TEAL,  lw=1.1,
                 label=f'vs Adaptive SP   (avg {avg_asp:.1f}%)')
    if red_vs_cen is not None:
        ax2.plot(rounds, red_vs_cen, color=cfg.BAR_BLUE,  lw=1.1,
                 label=f'vs Central Relay (avg {avg_cen:.1f}%)')
    if red_vs_sot is not None:
        ax2.plot(rounds, red_vs_sot, color=cfg.PURPLE,  lw=1.1,
                 label=f'vs SOTA 1:1      (avg {avg_sot:.1f}%)')
    ax2.plot(rounds, red_vs_3tier,  color=cfg.PURPLE, lw=1.2,
             label=f'vs Adaptive 3-Tier (avg {avg_r3:.1f}%)')
    ax2.plot(rounds, red_vs_hfl,  color=cfg.TEAL, lw=1.2,
             label=f'vs H-FL (avg {avg_rh:.1f}%)')
    ax2.plot(rounds, red_vs_drl,  color=cfg.GOLD, lw=1.2,
             label=f'vs DDQN+Fixed (avg {avg_rd:.1f}%)')
    ax2.axhline(avg_rs, color=cfg.CORAL,  ls='--', lw=0.9, alpha=0.6)
    if avg_stp is not None:
        ax2.axhline(avg_stp, color=cfg.GOLD,  ls='--', lw=0.9, alpha=0.5)
    if avg_asp is not None:
        ax2.axhline(avg_asp, color=cfg.TEAL,  ls='--', lw=0.9, alpha=0.5)
    if avg_cen is not None:
        ax2.axhline(avg_cen, color=cfg.BAR_BLUE,  ls='--', lw=0.9, alpha=0.5)
    if avg_sot is not None:
        ax2.axhline(avg_sot, color=cfg.PURPLE,  ls='--', lw=0.9, alpha=0.5)
    ax2.axhline(avg_r3, color=cfg.PURPLE, ls='--', lw=0.9, alpha=0.6)
    ax2.axhline(avg_rh, color=cfg.TEAL,   ls='--', lw=0.9, alpha=0.6)
    ax2.axhline(avg_rd, color=cfg.GOLD,   ls='--', lw=0.9, alpha=0.6)
    ax2.axhline(0, color='#30363d', lw=0.8)
    ax2.set_title('MTA-SFL Latency Reduction vs Baselines (%)', fontsize=9)
    ax2.set_xlabel('Round', fontsize=8)
    ax2.set_ylabel('Reduction (%)', fontsize=8)
    _legend(ax2)

    # [1,0] Training Loss
    ax3 = _styled_ax(fig, gs[1, 0])
    ax3.plot(rounds, loss, color=cfg.GOLD, lw=1.5)
    ax3.set_title('Training Loss Convergence', fontsize=9)
    ax3.set_xlabel('Round', fontsize=8)
    ax3.set_ylabel('Loss', fontsize=8)

    # [1,1] Clustering Coefficient of chosen relay
    ax4 = _styled_ax(fig, gs[1, 1])
    ax4.plot(rounds, cc, color=cfg.TEAL, lw=1.3)
    ax4.set_ylim(0, 1)
    ax4.set_title('Relay UAV Clustering Coefficient', fontsize=9)
    ax4.set_xlabel('Round', fontsize=8)
    ax4.set_ylabel('CC', fontsize=8)

    # [1,2] Compression Ratio
    ax5 = _styled_ax(fig, gs[1, 2])
    ax5.bar(rounds, cr, color=cfg.BAR_BLUE, width=0.8, alpha=0.85)
    ax5.axhline(avg_cr, color=cfg.CORAL, ls='--', lw=1.1,
                label=f'Avg: {avg_cr:.2f}x')
    ax5.set_title('Top-k Sparsification Compression Ratio', fontsize=9)
    ax5.set_xlabel('Round', fontsize=8)
    ax5.set_ylabel('CR', fontsize=8)
    _legend(ax5)

    # [2,0] Split points p1, p2, p3
    ax6 = _styled_ax(fig, gs[2, 0])
    r6   = np.arange(1, len(sp1) + 1)
    ax6.scatter(r6, sp1, color=cfg.CYAN,   s=14, alpha=0.85,
                label='p1 – IoT/PUAV',    zorder=3)
    ax6.scatter(r6, sp2, color=cfg.GOLD,   s=14, alpha=0.75,
                label='p2 – PUAV/Relay',  zorder=3)
    ax6.scatter(r6, sp3, color=cfg.PURPLE, s=14, alpha=0.65,
                label='p3 – Relay/Cloud', zorder=3)
    ax6.axhline(cfg.NUM_LAYERS, color='#30363d', lw=0.8, ls='--')
    ax6.set_ylim(0, cfg.NUM_LAYERS + 2)
    ax6.set_title('LinUCB: Adaptive Split Points (p1, p2, p3)', fontsize=9)
    ax6.set_xlabel('Round', fontsize=8)
    ax6.set_ylabel('Layer Index', fontsize=8)
    _legend(ax6)

    # [2,1] DDQN Relay UAV selection distribution
    ax7 = _styled_ax(fig, gs[2, 1])
    uav_labels = [f'UAV {i}' for i in range(cfg.NUM_UAVS)]
    ax7.bar(uav_labels, rcnt, color=cfg.CORAL, alpha=0.85)
    ax7.set_title('DDQN: Relay UAV Selection Distribution', fontsize=9)
    ax7.set_xlabel('Relay UAV', fontsize=8)
    ax7.set_ylabel('Selection Count', fontsize=8)
    ax7.tick_params(axis='x', rotation=30)

    # [2,2] DDQN reward moving average
    ax8 = _styled_ax(fig, gs[2, 2])
    ma_rew    = _moving_avg(rew, 5)
    ma_rounds = rounds[4:]
    ax8.plot(ma_rounds, ma_rew, color=cfg.TEAL, lw=1.4)
    ax8.axhline(0, color='#30363d', lw=0.8)
    ax8.set_title('DDQN Topological Reward (Moving Avg)', fontsize=9)
    ax8.set_xlabel('Round', fontsize=8)
    ax8.set_ylabel('Reward', fontsize=8)

    plt.savefig(save_path, dpi=160, bbox_inches='tight',
                facecolor=cfg.BG_COLOR)
    plt.close()
    print(f"\n  Dashboard saved -> {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    results = run_simulation(seed=None)
    plot_dashboard(results, OUTPUT_PATH)

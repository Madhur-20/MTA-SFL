# -*- coding: utf-8 -*-
"""
Real training curves for MNIST: MTA-SFL + 5 baselines.
Logs every 5 rounds.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import cfg
from environment import NetworkTopology, EnergyModel, sparse_payload, compute_latency_with_path
from algorithms import DDQNAgent, LinUCBAgent
from main import (_require_torch, _setup_mnist, _dataset_specs,
                  _is_har, _is_image_dataset, _image_channels,
                  _build_image_cnn_layers, _build_har_cnn_layers,
                  _build_mlp_layers, _LayerStack)

import torch

OUTPUT_PATH_LOSS = "mnist_loss_curve_real.png"
OUTPUT_PATH_ACC = "mnist_acc_curve_real.png"
SEEDS = [1, 2]

# Paper-style palette (matches latency figure)
COLORS = {
    "MTA": "#1f77b4",        # blue
    "STATIC_SP": "#d95f02",  # orange
    "ADAPT_SP": "#cc79a7",   # magenta
    "CENTRAL": "#1b9e77",    # green
    "SOTA_1TO1": "#9467bd",  # purple
    "DDQN_FIXED": "#ffd700", # gold
}

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})


def _ensure_local_data():
    data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    expected = os.path.join(data_root, "MNIST")
    if not os.path.exists(expected):
        raise FileNotFoundError(
            f"Expected local dataset not found at {expected}. "
            "Please place MNIST under ./data before running."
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


def _clamp_split(split: tuple, layer_stack: _LayerStack) -> tuple:
    L = len(layer_stack.model.layers)
    p1, p2, p3 = split
    p1 = max(1, min(int(p1), L))
    p2 = max(p1, min(int(p2), L))
    p3 = max(p2, min(int(p3), L))
    return (p1, p2, p3)


class LinUCBP1:
    """LinUCB-style bandit over p1 only (1:1 topology)."""
    def __init__(self, d: int, alpha: float = 1.0):
        self.d = d
        self.alpha = alpha
        self.arms = list(range(1, cfg.NUM_LAYERS + 1))
        self.A = [np.eye(d) for _ in self.arms]
        self.b = [np.zeros(d) for _ in self.arms]

    def select(self, x: np.ndarray) -> tuple[int, int]:
        ucbs = []
        for i in range(len(self.arms)):
            th = np.linalg.pinv(self.A[i]) @ self.b[i]
            ucbs.append(float(x @ th) + self.alpha * float(np.sqrt(x @ (np.linalg.pinv(self.A[i]) @ x))))
        idx = int(np.argmax(ucbs))
        return self.arms[idx], idx

    def update(self, arm_idx: int, x: np.ndarray, reward: float):
        self.A[arm_idx] += np.outer(x, x)
        self.b[arm_idx] += reward * x


class MethodState:
    def __init__(self, name: str, num_iots: int):
        import torch
        import torch.nn as nn
        self.name = name
        self.energy = EnergyModel()
        self.ddqn = DDQNAgent() if name in ("MTA", "DDQN_FIXED") else None
        self.linucb = LinUCBAgent() if name in ("MTA", "ADAPT_SP", "CENTRAL") else None
        self.linucb_p1 = LinUCBP1(d=3, alpha=cfg.ALPHA_UCB) if name == "SOTA_1TO1" else None
        self.loss_curve = []
        self.acc_curve = []
        self.last_split = (cfg.NUM_LAYERS // 3, 2 * cfg.NUM_LAYERS // 3, cfg.NUM_LAYERS)

        layers = _build_layers()
        self.iot_models = [_LayerStack(layers).to("cpu") for _ in range(num_iots)]
        self.puav_model = _LayerStack(_build_layers()).to("cpu")
        self.relay_model = _LayerStack(_build_layers()).to("cpu")
        self.cloud_model = _LayerStack(_build_layers()).to("cpu")

        self.iot_opts = [torch.optim.Adam(m.parameters(), lr=cfg.MNIST_LR)
                         for m in self.iot_models]
        shared_params = (list(self.puav_model.parameters())
                         + list(self.relay_model.parameters())
                         + list(self.cloud_model.parameters()))
        self.shared_opt = torch.optim.Adam(shared_params, lr=cfg.MNIST_LR)
        self.criterion = nn.CrossEntropyLoss()

    def eval_accuracy(self, split_eval: tuple, test_loader):
        import torch
        self.iot_models[0].model.eval()
        self.puav_model.model.eval()
        self.relay_model.model.eval()
        self.cloud_model.model.eval()
        correct = 0
        total = 0
        p1e, p2e, p3e = split_eval
        with torch.no_grad():
            for x, y in test_loader:
                if _is_image_dataset():
                    pass
                elif not _is_har():
                    x = x.view(x.size(0), -1)
                out = self.iot_models[0].forward(x, 0, p1e)
                out = self.puav_model.forward(out, p1e, p2e)
                out = self.relay_model.forward(out, p2e, p3e)
                out = self.cloud_model.forward(out, p3e, cfg.NUM_LAYERS)
                preds = out.argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
        self.iot_models[0].model.train()
        self.puav_model.model.train()
        self.relay_model.model.train()
        self.cloud_model.model.train()
        return 100.0 * correct / max(total, 1)


def _run_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)

    topo = NetworkTopology()
    loaders, iters, test_loader, device = _setup_mnist(cfg.NUM_IOTS)

    methods = {
        "MTA": MethodState("MTA", cfg.NUM_IOTS),
        "STATIC_SP": MethodState("STATIC_SP", cfg.NUM_IOTS),
        "ADAPT_SP": MethodState("ADAPT_SP", cfg.NUM_IOTS),
        "CENTRAL": MethodState("CENTRAL", cfg.NUM_IOTS),
        "SOTA_1TO1": MethodState("SOTA_1TO1", cfg.NUM_IOTS),
        "DDQN_FIXED": MethodState("DDQN_FIXED", cfg.NUM_IOTS),
    }

    def next_batch(iot_idx: int):
        try:
            x, y = next(iters[iot_idx])
        except StopIteration:
            iters[iot_idx] = iter(loaders[iot_idx])
            x, y = next(iters[iot_idx])
        return x.to(device), y.to(device)

    uav_indices = list(range(topo.uav_start, topo.uav_start + topo.num_uavs))
    central_relay = max(uav_indices, key=lambda u: topo.clustering_coefficient(u))

    for t in range(1, cfg.NUM_ROUNDS + 1):
        topo.step(t)
        assignments, _ = topo.assign_iots_to_uavs(cfg.MAX_IOTS_PER_UAV)

        for puav_global, iot_list in assignments.items():
            if not iot_list:
                continue

            for name, ms in methods.items():
                round_loss_sum = 0.0
                round_loss_count = 0

                if name == "MTA":
                    state = ms.ddqn.build_state(puav_global, topo, ms.energy)
                    relay_uav, _ = ms.ddqn.select_action(state, puav_global, topo)
                    relay_global = topo.uav_start + relay_uav
                    split, ctx = ms.linucb.select_split(puav_global, relay_global, topo, ms.energy, iot_list)
                elif name == "STATIC_SP":
                    relay_path = topo.shortest_uav_path_to_cloud(puav_global) or [puav_global, topo.cloud_idx]
                    relay_global = relay_path[1] if len(relay_path) > 1 else puav_global
                    split = cfg.STATIC_SPLIT
                    ctx = None
                elif name == "ADAPT_SP":
                    relay_path = topo.shortest_uav_path_to_cloud(puav_global) or [puav_global, topo.cloud_idx]
                    relay_global = relay_path[1] if len(relay_path) > 1 else puav_global
                    split, ctx = ms.linucb.select_split(puav_global, relay_global, topo, ms.energy, iot_list)
                elif name == "CENTRAL":
                    relay_global = central_relay
                    split, ctx = ms.linucb.select_split(puav_global, relay_global, topo, ms.energy, iot_list)
                elif name == "DDQN_FIXED":
                    state = ms.ddqn.build_state(puav_global, topo, ms.energy)
                    relay_uav, _ = ms.ddqn.select_action(state, puav_global, topo)
                    relay_global = topo.uav_start + relay_uav
                    split = cfg.DRL_FIXED_SPLIT
                    ctx = None
                else:
                    relay_global = topo.cloud_idx
                    split = (cfg.NUM_LAYERS // 3, cfg.NUM_LAYERS // 3, cfg.NUM_LAYERS // 3)
                    ctx = None

                p1, p2, p3 = _clamp_split(split, ms.puav_model)
                ms.last_split = (p1, p2, p3)

                for _ in range(cfg.MNIST_MAX_BATCHES):
                    for iot in iot_list:
                        ms.iot_opts[iot].zero_grad(set_to_none=True)
                    ms.shared_opt.zero_grad(set_to_none=True)

                    smashed_list = []
                    label_list = []

                    for iot in iot_list:
                        x, y = next_batch(iot)
                        if _is_image_dataset():
                            pass
                        elif not _is_har():
                            x = x.view(x.size(0), -1)

                        if name == "SOTA_1TO1":
                            # LinUCB over p1 only (context: E_res, f_iot, R_iot_cloud)
                            r_iot_cloud = topo.link_rate(iot, topo.cloud_idx)
                            x_ctx = np.array([ms.energy.residual[iot], ms.energy.freq(iot), r_iot_cloud], dtype=float)
                            p1_sota, arm_idx = ms.linucb_p1.select(x_ctx)
                            p1_sota = min(p1_sota, len(ms.cloud_model.model.layers))
                            out = ms.iot_models[iot].forward(x, 0, p1_sota)
                            out = ms.cloud_model.forward(out, p1_sota, cfg.NUM_LAYERS)
                            loss = ms.criterion(out, y)
                            loss.backward()
                            ms.iot_opts[iot].step()
                            ms.iot_opts[iot].zero_grad(set_to_none=True)
                            ms.shared_opt.step()
                            ms.shared_opt.zero_grad(set_to_none=True)
                            round_loss_sum += float(loss.item())
                            round_loss_count += 1
                            # Reward: negative latency for IoT->Cloud 1:1
                            k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
                            bits = sparse_payload(cfg.SMASH_DIM, k)
                            t_comp_iot = (cfg.FLOPS_PER_LAYER * p1_sota * (cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES)) / ms.energy.freq(iot)
                            t_comm = bits / (r_iot_cloud + 1e3)
                            t_comp_cloud = (cfg.FLOPS_PER_LAYER * (cfg.NUM_LAYERS - p1_sota) * (cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES)) / cfg.CLOUD_FREQ
                            t_total = t_comp_iot + t_comm + t_comp_cloud
                            ms.linucb_p1.update(arm_idx, x_ctx, reward=-float(t_total))
                            continue

                        smashed = ms.iot_models[iot].forward(x, 0, p1)
                        vals, idx, flat_shape, orig_shape, _k = _topk_compress(smashed, cfg.TOP_K_RATIO)
                        smashed = _topk_decompress(vals, idx, flat_shape, orig_shape)
                        smashed_list.append(smashed)
                        label_list.append(y)

                    if name == "SOTA_1TO1":
                        continue

                    smashed_all = torch.cat(smashed_list, dim=0)
                    labels_all = torch.cat(label_list, dim=0)

                    out = ms.puav_model.forward(smashed_all, p1, p2)
                    out = ms.relay_model.forward(out, p2, p3)
                    out = ms.cloud_model.forward(out, p3, cfg.NUM_LAYERS)

                    loss = ms.criterion(out, labels_all)
                    loss.backward()

                    for iot in iot_list:
                        ms.iot_opts[iot].step()
                        ms.iot_opts[iot].zero_grad(set_to_none=True)
                    ms.shared_opt.step()
                    ms.shared_opt.zero_grad(set_to_none=True)
                    round_loss_sum += float(loss.item())
                    round_loss_count += 1

                if round_loss_count > 0:
                    ms.loss_curve.append(round_loss_sum / round_loss_count)

                if name in ("MTA", "ADAPT_SP", "CENTRAL"):
                    lat = compute_latency_with_path(
                        split, puav_global, relay_global, topo, ms.energy, iot_list,
                        topo.shortest_uav_path_to_cloud(relay_global) or [relay_global, topo.cloud_idx],
                        batch_size=cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES
                    )
                    reward = ms.linucb.reward(split, puav_global, relay_global, topo,
                                              ms.energy, lat, iot_list,
                                              batch_size=cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES)
                    ms.linucb.update(split, ctx, reward)

        for name, ms in methods.items():
            if name == "SOTA_1TO1":
                # For 1:1, evaluate using IoT->Cloud only (p2=p3=p1)
                p1_eval = max(1, min(cfg.NUM_LAYERS, ms.last_split[0]))
                split_eval = (p1_eval, p1_eval, p1_eval)
            elif name == "STATIC_SP":
                split_eval = _clamp_split(cfg.STATIC_SPLIT, ms.puav_model)
            elif name == "DDQN_FIXED":
                split_eval = _clamp_split(cfg.DRL_FIXED_SPLIT, ms.puav_model)
            else:
                split_eval = ms.last_split
            acc = ms.eval_accuracy(split_eval, test_loader)
            ms.acc_curve.append(acc)

        if t % 5 == 0:
            avg_loss = {name: float(ms.loss_curve[-1]) if ms.loss_curve else float("nan")
                        for name, ms in methods.items()}
            avg_acc = {name: float(ms.acc_curve[-1]) for name, ms in methods.items()}
            print(f"  [Seed {seed} | Round {t:3d}] "
                  f"MTA loss={avg_loss['MTA']:.3f}, acc={avg_acc['MTA']:.2f} | "
                  f"SP-Static loss={avg_loss['STATIC_SP']:.3f}, acc={avg_acc['STATIC_SP']:.2f} | "
                  f"SP-Adapt loss={avg_loss['ADAPT_SP']:.3f}, acc={avg_acc['ADAPT_SP']:.2f} | "
                  f"Central loss={avg_loss['CENTRAL']:.3f}, acc={avg_acc['CENTRAL']:.2f} | "
                  f"SOTA loss={avg_loss['SOTA_1TO1']:.3f}, acc={avg_acc['SOTA_1TO1']:.2f} | "
                  f"DDQN+Fixed loss={avg_loss['DDQN_FIXED']:.3f}, acc={avg_acc['DDQN_FIXED']:.2f}")

    return methods


def main():
    cfg.USE_MNIST = True
    cfg.DATASET = "mnist"
    cfg.NUM_ROUNDS = 100
    _ensure_local_data()
    _require_torch()

    runs = []
    for s in SEEDS:
        runs.append(_run_seed(s))

    # Aggregate mean across seeds (truncate to shortest length)
    def mean_curve(method_name: str, attr: str):
        curves = [getattr(r[method_name], attr) for r in runs]
        min_len = min(len(c) for c in curves)
        stack = np.stack([np.array(c[:min_len]) for c in curves], axis=0)
        return stack.mean(axis=0)

    # Plot
    # Use mean curves across seeds
    rounds = None

    # Loss plot (paper-style small)
    fig, ax = plt.subplots(1, 1, figsize=(2.4, 3.0))
    for name, label in [
        ("MTA", "MTA-SFL"),
        ("STATIC_SP", "Static SFL (Shortest Path)"),
        ("ADAPT_SP", "Adaptive SFL (Shortest Path)"),
        ("CENTRAL", "Centralized Relay SFL"),
        ("SOTA_1TO1", "SOTA Adaptive SFL (1:1)"),
        ("DDQN_FIXED", "DDQN + Fixed Split"),
    ]:
        y = mean_curve(name, "loss_curve")
        r = np.arange(1, len(y) + 1)
        ax.plot(r, y, color=COLORS[name], lw=1.2, marker='o', markersize=2.2, markevery=5)
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("MNIST\nLoss vs Round")
    ax.set_xlabel("Round")
    ax.set_xlim(0, cfg.NUM_ROUNDS)
    ax.set_xticks([0, cfg.NUM_ROUNDS//2, cfg.NUM_ROUNDS])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0),
              fontsize=5, frameon=True, framealpha=0.6)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH_LOSS, dpi=200, bbox_inches="tight")
    plt.close()

    # Accuracy plot (paper-style small)
    fig, ax = plt.subplots(1, 1, figsize=(2.4, 3.0))
    for name, label in [
        ("MTA", "MTA-SFL"),
        ("STATIC_SP", "Static SFL (Shortest Path)"),
        ("ADAPT_SP", "Adaptive SFL (Shortest Path)"),
        ("CENTRAL", "Centralized Relay SFL"),
        ("SOTA_1TO1", "SOTA Adaptive SFL (1:1)"),
        ("DDQN_FIXED", "DDQN + Fixed Split"),
    ]:
        y = mean_curve(name, "acc_curve")
        r = np.arange(1, len(y) + 1)
        ax.plot(r, y, color=COLORS[name], lw=1.2, marker='o', markersize=2.2, markevery=5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MNIST\nAccuracy vs Round")
    ax.set_xlabel("Round")
    ax.set_xlim(0, cfg.NUM_ROUNDS)
    ax.set_xticks([0, cfg.NUM_ROUNDS//2, cfg.NUM_ROUNDS])
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.02, 1.0),
              fontsize=5, frameon=True, framealpha=0.6)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH_ACC, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plots -> {OUTPUT_PATH_LOSS}, {OUTPUT_PATH_ACC}")


if __name__ == "__main__":
    main()

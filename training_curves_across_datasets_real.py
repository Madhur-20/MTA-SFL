# -*- coding: utf-8 -*-
"""
Real training curves for MTA-SFL and 5 baselines across datasets.

Baselines:
1) Static SFL (Shortest Path)
2) Adaptive SFL (Shortest Path)
3) Centralized Relay SFL
4) SOTA Adaptive SFL (1:1)
5) DDQN + Fixed Split
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import cfg
from environment import (NetworkTopology, EnergyModel, sparse_payload,
                         compute_latency_with_path)
from algorithms import DDQNAgent, LinUCBAgent
from main import (_require_torch, _setup_mnist, _dataset_specs,
                  _is_har, _is_image_dataset, _image_channels,
                  _build_image_cnn_layers, _build_har_cnn_layers,
                  _build_mlp_layers, _LayerStack)


OUTPUT_PATH = "training_convergence_across_datasets_real.png"

DATASETS = [
    ("cifar10", "CIFAR-10"),
    ("cifar100", "CIFAR-100"),
    ("mnist", "MNIST"),
    ("fashion_mnist", "Fashion-MNIST"),
    ("uci_har", "UCI HAR"),
]

SEEDS = [1]


def _ensure_local_data(dataset: str):
    data_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
    ds = dataset.lower()
    if ds == "mnist":
        expected = os.path.join(data_root, "MNIST")
    elif ds == "fashion_mnist":
        expected = os.path.join(data_root, "FashionMNIST")
    elif ds == "cifar10":
        expected = os.path.join(data_root, "cifar-10-batches-py")
    elif ds == "cifar100":
        expected = os.path.join(data_root, "cifar-100-python")
    elif ds == "uci_har":
        expected = os.path.join(data_root, "UCI HAR Dataset")
    else:
        raise ValueError(f"Unknown dataset '{dataset}'.")
    if not os.path.exists(expected):
        raise FileNotFoundError(
            f"Expected local dataset not found at {expected}. "
            "Please place the dataset under ./data before running."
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


def _choose_sota_split(iot_idx: int, topo: NetworkTopology, energy: EnergyModel, bs_eff: int) -> int:
    """
    For 1:1 baseline, choose p1 that minimizes latency IoT->Cloud.
    """
    k = int(cfg.TOP_K_RATIO * cfg.SMASH_DIM)
    bits = sparse_payload(cfg.SMASH_DIM, k)
    best_p1 = 1
    best = float("inf")
    f_iot = energy.freq(iot_idx)
    r_iot_cloud = topo.link_rate(iot_idx, topo.cloud_idx)
    for p1 in range(1, cfg.NUM_LAYERS + 1):
        e_comp_iot = energy.compute_energy(iot_idx, p1, batch_size=bs_eff)
        if e_comp_iot >= energy.residual[iot_idx]:
            continue
        t_comp_iot = (cfg.FLOPS_PER_LAYER * p1 * bs_eff) / f_iot
        t_comm = bits / (r_iot_cloud + 1e3)
        t_comp_cloud = (cfg.FLOPS_PER_LAYER * (cfg.NUM_LAYERS - p1) * bs_eff) / cfg.CLOUD_FREQ
        total = t_comp_iot + t_comm + t_comp_cloud
        if total < best:
            best = total
            best_p1 = p1
    return best_p1


class MethodState:
    def __init__(self, name: str, num_iots: int):
        import torch
        import torch.nn as nn
        self.name = name
        self.topo = None
        self.energy = EnergyModel()
        self.ddqn = DDQNAgent() if name in ("MTA", "DDQN_FIXED") else None
        self.linucb = LinUCBAgent() if name in ("MTA", "ADAPT_SP", "CENTRAL") else None
        self.loss_curve = []
        self.acc_curve = []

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


def run_dataset(seed: int, dataset_key: str):
    import torch
    np.random.seed(seed)
    torch.manual_seed(seed)

    cfg.DATASET = dataset_key
    cfg.USE_MNIST = True
    _require_torch()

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

    def next_batch(method_state: MethodState, iot_idx: int):
        try:
            x, y = next(iters[iot_idx])
        except StopIteration:
            iters[iot_idx] = iter(loaders[iot_idx])
            x, y = next(iters[iot_idx])
        return x.to(device), y.to(device)

    # Fixed relay for centralized baseline: highest CC UAV
    uav_indices = list(range(topo.uav_start, topo.uav_start + topo.num_uavs))
    central_relay = max(uav_indices, key=lambda u: topo.clustering_coefficient(u))
    central_path = topo.shortest_uav_path_to_cloud(central_relay) or [central_relay, topo.cloud_idx]

    for t in range(1, cfg.NUM_ROUNDS + 1):
        topo.step(t)
        assignments, unassigned = topo.assign_iots_to_uavs(cfg.MAX_IOTS_PER_UAV)
        connected_iots = [iot for group in assignments.values() for iot in group]

        for name, ms in methods.items():
            ms.topo = topo

        # --- For each PUAV group, train each method ---
        for puav_global, iot_list in assignments.items():
            if not iot_list:
                continue

            for name, ms in methods.items():
                round_loss_sum = 0.0
                round_loss_count = 0
                # Choose relay + split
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
                    # SOTA 1:1 handled per IoT below
                    relay_global = topo.cloud_idx
                    split = (cfg.NUM_LAYERS // 3, cfg.NUM_LAYERS // 3, cfg.NUM_LAYERS // 3)
                    ctx = None

                p1, p2, p3 = _clamp_split(split, ms.puav_model)

                # --- Training ---
                for _ in range(cfg.MNIST_MAX_BATCHES):
                    for iot in iot_list:
                        ms.iot_opts[iot].zero_grad(set_to_none=True)
                    ms.shared_opt.zero_grad(set_to_none=True)

                    smashed_list = []
                    label_list = []

                    for iot in iot_list:
                        x, y = next_batch(ms, iot)
                        if _is_image_dataset():
                            pass
                        elif not _is_har():
                            x = x.view(x.size(0), -1)

                        if name == "SOTA_1TO1":
                            p1_sota = _choose_sota_split(
                                iot, topo, ms.energy, cfg.MNIST_BATCH * cfg.MNIST_MAX_BATCHES
                            )
                            # Clamp in case NUM_LAYERS changed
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

                # --- LinUCB update for adaptive baselines ---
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

        # Evaluate accuracy every round
        for name, ms in methods.items():
            split_eval = (cfg.NUM_LAYERS // 3, 2 * cfg.NUM_LAYERS // 3, cfg.NUM_LAYERS)
            acc = ms.eval_accuracy(split_eval, test_loader)
            ms.acc_curve.append(acc)

        if t % 10 == 0:
            avg_loss = {
                name: float(ms.loss_curve[-1]) if ms.loss_curve else float("nan")
                for name, ms in methods.items()
            }
            avg_acc = {name: float(ms.acc_curve[-1]) for name, ms in methods.items()}
            print(f"  [Round {t:3d}] "
                  f"MTA loss={avg_loss['MTA']:.3f}, acc={avg_acc['MTA']:.2f} | "
                  f"SP-Static loss={avg_loss['STATIC_SP']:.3f}, acc={avg_acc['STATIC_SP']:.2f} | "
                  f"SP-Adapt loss={avg_loss['ADAPT_SP']:.3f}, acc={avg_acc['ADAPT_SP']:.2f} | "
                  f"Central loss={avg_loss['CENTRAL']:.3f}, acc={avg_acc['CENTRAL']:.2f} | "
                  f"SOTA loss={avg_loss['SOTA_1TO1']:.3f}, acc={avg_acc['SOTA_1TO1']:.2f} | "
                  f"DDQN+Fixed loss={avg_loss['DDQN_FIXED']:.3f}, acc={avg_acc['DDQN_FIXED']:.2f}")

    return methods


def main():
    cfg.NUM_ROUNDS = 100
    all_results = {ds_key: [] for ds_key, _ in DATASETS}
    for ds_key, label in DATASETS:
        _ensure_local_data(ds_key)
        for s in SEEDS:
            results = run_dataset(s, ds_key)
            all_results[ds_key].append(results)

    # --- Plot ---
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(14, 6), sharex=True)

    for col, (ds_key, label) in enumerate(DATASETS):
        runs = all_results[ds_key]
        rounds = np.arange(1, cfg.NUM_ROUNDS + 1)

        def mean_std(method_name, curve_name):
            curves = [np.array(r[method_name].__dict__[curve_name][:cfg.NUM_ROUNDS]) for r in runs]
            stack = np.stack(curves, axis=0)
            return stack.mean(axis=0), stack.std(axis=0)

        # Loss row
        ax = axes[0, col]
        for method_name, color, style in [
            ("MTA", "#1f77b4", "-"),
            ("STATIC_SP", "#d95f02", "--"),
            ("ADAPT_SP", "#cc79a7", "--"),
            ("CENTRAL", "#1b9e77", "--"),
            ("SOTA_1TO1", "#9467bd", "--"),
            ("DDQN_FIXED", "#ffd700", "--"),
        ]:
            mean, std = mean_std(method_name, "loss_curve")
            ax.plot(rounds, mean, color=color, linestyle=style, label=method_name)
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.1)
        ax.set_title(f"{label}\nLoss vs Round")
        ax.set_ylabel("Cross-Entropy Loss")
        ax.grid(alpha=0.2)

        # Acc row
        ax = axes[1, col]
        for method_name, color, style in [
            ("MTA", "#1f77b4", "-"),
            ("STATIC_SP", "#d95f02", "--"),
            ("ADAPT_SP", "#cc79a7", "--"),
            ("CENTRAL", "#1b9e77", "--"),
            ("SOTA_1TO1", "#9467bd", "--"),
            ("DDQN_FIXED", "#ffd700", "--"),
        ]:
            mean, std = mean_std(method_name, "acc_curve")
            ax.plot(rounds, mean, color=color, linestyle=style, label=method_name)
            ax.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.1)
        ax.set_title(f"{label}\nAccuracy vs Round")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("Round")
        ax.grid(alpha=0.2)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8)
    fig.suptitle("Training Convergence: Loss and Accuracy Across Datasets (Mean ± Std)", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nSaved plot -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

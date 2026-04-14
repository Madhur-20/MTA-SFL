# -*- coding: utf-8 -*-
"""
Latency comparison across datasets.

Runs the MTA-SFL simulation in dataset-training mode for each dataset
found in ./data and plots average end-to-end latency (ms).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import cfg
from main import run_simulation


OUTPUT_PATH = "latency_comparison_across_datasets_new.png"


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


def main():
    # Force dataset training mode
    cfg.USE_MNIST = True

    datasets = [
        ("cifar10", "CIFAR-10"),
        ("cifar100", "CIFAR-100"),
        ("mnist", "MNIST"),
        ("fashion_mnist", "Fashion-MNIST"),
        ("uci_har", "UCI HAR"),
    ]

    labels = []
    mta_means = []
    static_sp_means = []
    adaptive_sp_means = []
    central_means = []
    sota_means = []
    ddqn_fixed_means = []
    red_static_sp_pct = []
    red_adaptive_sp_pct = []
    red_central_pct = []
    red_sota_pct = []
    red_ddqn_fixed_pct = []

    for ds_key, label in datasets:
        _ensure_local_data(ds_key)
        cfg.DATASET = ds_key
        print("\n" + "=" * 70)
        print(f"Running dataset: {label}")
        print("=" * 70)

        results = run_simulation(seed=None, report_mode="datasets")

        mta = float(np.mean(results["mta_latencies"])) * 1000.0
        stp = float(np.mean(results["static_sp_latencies"])) * 1000.0
        asp = float(np.mean(results["adaptive_sp_latencies"])) * 1000.0
        cen = float(np.mean(results["central_latencies"])) * 1000.0
        sot = float(np.mean(results["sota_latencies"])) * 1000.0
        ddq = float(np.mean(results["drl_latencies"])) * 1000.0

        labels.append(label)
        mta_means.append(mta)
        static_sp_means.append(stp)
        adaptive_sp_means.append(asp)
        central_means.append(cen)
        sota_means.append(sot)
        ddqn_fixed_means.append(ddq)
        red_static_sp_pct.append(((stp - mta) / stp) * 100.0)
        red_adaptive_sp_pct.append(((asp - mta) / asp) * 100.0)
        red_central_pct.append(((cen - mta) / cen) * 100.0)
        red_sota_pct.append(((sot - mta) / sot) * 100.0)
        red_ddqn_fixed_pct.append(((ddq - mta) / ddq) * 100.0)

    print("\n" + "-" * 70)
    print("Per-dataset latency reduction (MTA-SFL):")
    for label, rs, ra, rc, rsot, rdq in zip(labels, red_static_sp_pct, red_adaptive_sp_pct,
                                           red_central_pct, red_sota_pct, red_ddqn_fixed_pct):
        print(f"{label:14s} | vs Static SP: {rs:6.2f}% | vs Adaptive SP: {ra:6.2f}% | "
              f"vs Central: {rc:6.2f}% | vs SOTA 1:1: {rsot:6.2f}% | vs DDQN+Fixed: {rdq:6.2f}%")

    # Macro-average reduction: average of per-dataset % reductions
    macro_static_sp = float(np.mean(red_static_sp_pct))
    macro_adaptive_sp = float(np.mean(red_adaptive_sp_pct))
    macro_central = float(np.mean(red_central_pct))
    macro_sota = float(np.mean(red_sota_pct))
    macro_ddqn_fixed = float(np.mean(red_ddqn_fixed_pct))

    # Reduction from pooled means: compute % reduction using mean latencies
    mean_mta = float(np.mean(mta_means))
    mean_static_sp = float(np.mean(static_sp_means))
    mean_adaptive_sp = float(np.mean(adaptive_sp_means))
    mean_central = float(np.mean(central_means))
    mean_sota = float(np.mean(sota_means))
    mean_ddqn_fixed = float(np.mean(ddqn_fixed_means))
    pooled_static_sp = ((mean_static_sp - mean_mta) / mean_static_sp) * 100.0
    pooled_adaptive_sp = ((mean_adaptive_sp - mean_mta) / mean_adaptive_sp) * 100.0
    pooled_central = ((mean_central - mean_mta) / mean_central) * 100.0
    pooled_sota = ((mean_sota - mean_mta) / mean_sota) * 100.0
    pooled_ddqn_fixed = ((mean_ddqn_fixed - mean_mta) / mean_ddqn_fixed) * 100.0

    print("\nLatency reduction (MTA-SFL) summary:")
    print(f"Macro-avg vs Static SP: {macro_static_sp:.2f}%")
    print(f"Macro-avg vs Adaptive SP: {macro_adaptive_sp:.2f}%")
    print(f"Macro-avg vs Central Relay: {macro_central:.2f}%")
    print(f"Macro-avg vs SOTA 1:1: {macro_sota:.2f}%")
    print(f"Macro-avg vs DDQN+Fixed: {macro_ddqn_fixed:.2f}%")
    print(f"Pooled-mean vs Static SP: {pooled_static_sp:.2f}%")
    print(f"Pooled-mean vs Adaptive SP: {pooled_adaptive_sp:.2f}%")
    print(f"Pooled-mean vs Central Relay: {pooled_central:.2f}%")
    print(f"Pooled-mean vs SOTA 1:1: {pooled_sota:.2f}%")
    print(f"Pooled-mean vs DDQN+Fixed: {pooled_ddqn_fixed:.2f}%")
    print("-" * 70)

    x = np.arange(len(labels))
    width = 0.12

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    # Match colors from the reference plot
    ax.bar(x - 2 * width, mta_means, width, label="MTA-SFL", color="#1f77b4")
    ax.bar(x - width, static_sp_means, width, label="Static SFL (Shortest Path)", color="#d95f02")
    ax.bar(x, adaptive_sp_means, width, label="Adaptive SFL (Shortest Path)", color="#cc79a7")
    ax.bar(x + width, central_means, width, label="Centralized Relay SFL", color="#1b9e77")
    ax.bar(x + 2 * width, sota_means, width, label="SOTA Adaptive SFL (1:1)", color="#9467bd")
    ax.bar(x + 3 * width, ddqn_fixed_means, width, label="DDQN + Fixed Split", color="#ffd700")

    ax.set_title("(a) Latency Comparison Across Datasets")
    ax.set_ylabel("Avg End-to-End Latency (ms)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=200)
    plt.close()
    print(f"\nSaved plot -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

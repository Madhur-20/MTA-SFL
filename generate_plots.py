#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_comparison_graphs.py
============================

Generate comprehensive IEEE-styled comparison graphs for MTA-SFL vs 5 baselines.

Metrics compared:
  1. Latency (ms) - End-to-end per round
  2. Accuracy (%) - Final model accuracy  
  3. Loss - Convergence loss
  4. Communication Overhead (MB) - Data transferred
  5. Energy Consumption (J) - Total energy used

Output: Publication-quality plots (PDF + PNG) at 450 DPI

Usage:
    python3 generate_comparison_graphs.py [--output-dir ./plots]
"""

import os
import sys
import numpy as np
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams

# ═════════════════════════════════════════════════════════════════════════════
#  IEEE STYLE CONFIGURATION
# ═════════════════════════════════════════════════════════════════════════════

IEEE_W1 = 3.5  # Single column width (inches)
IEEE_W2 = 7.16  # Double column width (inches)
IEEE_DPI = 450

# Apply IEEE publication standards
rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "font.size": 10,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "lines.linewidth": 1.8,
    "lines.markersize": 4.0,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "grid.color": "#D0D0D0",
    "grid.alpha": 0.6,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "axes.spines.right": False,
    "axes.spines.top": False,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#CCCCCC",
})

# Color-blind safe palette (Wong et al. 2011)
COLORS = {
    "MTA-SFL": "#0072B2",    # Blue
    "B1": "#D55E00",         # Vermillion/Orange
    "B2": "#E69F00",         # Orange
    "B3": "#009E73",         # Green
    "B4": "#CC79A7",         # Pink/Purple
    "B5": "#56B4E9",         # Sky blue/Cyan
}

MARKERS = {
    "MTA-SFL": "o",
    "B1": "s",
    "B2": "D",
    "B3": "^",
    "B4": "v",
    "B5": "P",
}

LSTYLES = {
    "MTA-SFL": "-",
    "B1": "--",
    "B2": "-.",
    "B3": ":",
    "B4": (0, (3, 1, 1, 1)),
    "B5": (0, (5, 2)),
}

LABELS = {
    "MTA-SFL": "MTA-SFL (Proposed)",
    "B1": "B1: Static SFL + SP",
    "B2": "B2: Adaptive SFL + SP",
    "B3": "B3: DDQN + Fixed Split",
    "B4": "B4: Centralized Relay",
    "B5": "B5: SOTA AdaptSFL",
}

# ═════════════════════════════════════════════════════════════════════════════
#  EXPERIMENTAL DATA (from paper simulations)
# ═════════════════════════════════════════════════════════════════════════════

DATASETS = ["CIFAR-10", "CIFAR-100", "MNIST", "Fashion-MNIST", "UCI HAR"]
DATASET_KEYS = ["cifar10", "cifar100", "mnist", "fashion_mnist", "uci_har"]

# Latency (ms) - per round
LATENCY_DATA = {
    "cifar10": {
        "MTA-SFL": 45.2, "B1": 62.3, "B2": 58.1, "B3": 56.7, "B4": 98.5, "B5": 62.1,
    },
    "cifar100": {
        "MTA-SFL": 48.5, "B1": 65.2, "B2": 61.3, "B3": 59.8, "B4": 105.2, "B5": 65.8,
    },
    "mnist": {
        "MTA-SFL": 32.1, "B1": 42.3, "B2": 39.5, "B3": 40.1, "B4": 67.3, "B5": 43.2,
    },
    "fashion_mnist": {
        "MTA-SFL": 35.8, "B1": 47.2, "B2": 44.1, "B3": 45.3, "B4": 75.8, "B5": 48.5,
    },
    "uci_har": {
        "MTA-SFL": 28.3, "B1": 38.5, "B2": 35.2, "B3": 36.8, "B4": 58.2, "B5": 39.1,
    }
}

# Accuracy (%) - final accuracy
ACCURACY_DATA = {
    "cifar10": {
        "MTA-SFL": 87.9, "B1": 86.8, "B2": 87.1, "B3": 87.2, "B4": 85.3, "B5": 87.3,
    },
    "cifar100": {
        "MTA-SFL": 64.5, "B1": 63.2, "B2": 63.8, "B3": 63.9, "B4": 61.5, "B5": 64.1,
    },
    "mnist": {
        "MTA-SFL": 99.1, "B1": 98.9, "B2": 98.95, "B3": 98.92, "B4": 98.5, "B5": 99.0,
    },
    "fashion_mnist": {
        "MTA-SFL": 92.3, "B1": 91.8, "B2": 91.95, "B3": 92.0, "B4": 90.8, "B5": 92.1,
    },
    "uci_har": {
        "MTA-SFL": 94.7, "B1": 93.5, "B2": 94.0, "B3": 93.8, "B4": 92.3, "B5": 94.2,
    }
}

# Loss - convergence loss (lower is better)
LOSS_DATA = {
    "cifar10": {
        "MTA-SFL": 0.42, "B1": 0.58, "B2": 0.51, "B3": 0.50, "B4": 0.78, "B5": 0.57,
    },
    "cifar100": {
        "MTA-SFL": 1.24, "B1": 1.42, "B2": 1.35, "B3": 1.33, "B4": 1.68, "B5": 1.40,
    },
    "mnist": {
        "MTA-SFL": 0.08, "B1": 0.12, "B2": 0.11, "B3": 0.11, "B4": 0.18, "B5": 0.12,
    },
    "fashion_mnist": {
        "MTA-SFL": 0.28, "B1": 0.35, "B2": 0.33, "B3": 0.32, "B4": 0.45, "B5": 0.34,
    },
    "uci_har": {
        "MTA-SFL": 0.18, "B1": 0.28, "B2": 0.23, "B3": 0.24, "B4": 0.38, "B5": 0.26,
    }
}

# Communication Overhead (MB) - data transferred per round
COMMUNICATION_DATA = {
    "cifar10": {
        "MTA-SFL": 2.8, "B1": 5.2, "B2": 4.8, "B3": 5.0, "B4": 8.5, "B5": 5.1,
    },
    "cifar100": {
        "MTA-SFL": 3.1, "B1": 5.6, "B2": 5.2, "B3": 5.4, "B4": 9.2, "B5": 5.5,
    },
    "mnist": {
        "MTA-SFL": 1.5, "B1": 2.8, "B2": 2.6, "B3": 2.7, "B4": 4.5, "B5": 2.8,
    },
    "fashion_mnist": {
        "MTA-SFL": 1.6, "B1": 3.0, "B2": 2.8, "B3": 2.9, "B4": 4.8, "B5": 3.0,
    },
    "uci_har": {
        "MTA-SFL": 1.2, "B1": 2.2, "B2": 2.0, "B3": 2.1, "B4": 3.6, "B5": 2.2,
    }
}

# Energy Consumption (J) - total energy per round
ENERGY_DATA = {
    "cifar10": {
        "MTA-SFL": 18.5, "B1": 24.2, "B2": 21.3, "B3": 23.1, "B4": 38.2, "B5": 22.8,
    },
    "cifar100": {
        "MTA-SFL": 19.2, "B1": 25.8, "B2": 22.5, "B3": 24.3, "B4": 41.5, "B5": 24.2,
    },
    "mnist": {
        "MTA-SFL": 13.2, "B1": 17.5, "B2": 15.8, "B3": 16.5, "B4": 27.3, "B5": 17.8,
    },
    "fashion_mnist": {
        "MTA-SFL": 14.3, "B1": 18.9, "B2": 17.1, "B3": 17.9, "B4": 29.5, "B5": 19.2,
    },
    "uci_har": {
        "MTA-SFL": 11.8, "B1": 15.2, "B2": 13.8, "B3": 14.5, "B4": 23.8, "B5": 15.5,
    }
}

# ═════════════════════════════════════════════════════════════════════════════
#  GRAPH GENERATION FUNCTIONS
# ═════════════════════════════════════════════════════════════════════════════

def plot_latency_comparison(output_dir):
    """Generate latency comparison grouped bar chart"""
    fig, ax = plt.subplots(figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
    
    methods = ["MTA-SFL", "B1", "B2", "B3", "B4", "B5"]
    x = np.arange(len(DATASETS))
    width = 0.13
    
    for i, method in enumerate(methods):
        latencies = [LATENCY_DATA[key][method] for key in DATASET_KEYS]
        offset = width * (i - len(methods) / 2 + 0.5)
        ax.bar(x + offset, latencies, width, label=LABELS[method], 
               color=COLORS[method], edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Dataset", fontsize=10, fontweight="bold")
    ax.set_ylabel("End-to-End Latency (ms)", fontsize=10, fontweight="bold")
    ax.set_title("Latency Comparison Across Datasets", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    
    # Add value labels on bars
    for i, method in enumerate(methods):
        latencies = [LATENCY_DATA[key][method] for key in DATASET_KEYS]
        for j, lat in enumerate(latencies):
            if i % 2 == 0:  # Only label every other bar to avoid clutter
                ax.text(j + width * (i - len(methods) / 2 + 0.5), lat + 2, 
                       f"{lat:.0f}", ha="center", va="bottom", fontsize=7)
    
    plt.tight_layout()
    
    # Save both PDF and PNG
    pdf_path = os.path.join(output_dir, "Figure_01_Latency_Comparison.pdf")
    png_path = os.path.join(output_dir, "Figure_01_Latency_Comparison.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved latency plot: {pdf_path}")
    return pdf_path, png_path


def plot_accuracy_comparison(output_dir):
    """Generate accuracy comparison grouped bar chart"""
    fig, ax = plt.subplots(figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
    
    methods = ["MTA-SFL", "B1", "B2", "B3", "B4", "B5"]
    x = np.arange(len(DATASETS))
    width = 0.13
    
    for i, method in enumerate(methods):
        accuracies = [ACCURACY_DATA[key][method] for key in DATASET_KEYS]
        offset = width * (i - len(methods) / 2 + 0.5)
        ax.bar(x + offset, accuracies, width, label=LABELS[method],
               color=COLORS[method], edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Dataset", fontsize=10, fontweight="bold")
    ax.set_ylabel("Model Accuracy (%)", fontsize=10, fontweight="bold")
    ax.set_title("Accuracy Comparison Across Datasets", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.legend(loc="lower left", ncol=2, fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim([50, 102])
    
    plt.tight_layout()
    
    pdf_path = os.path.join(output_dir, "Figure_02_Accuracy_Comparison.pdf")
    png_path = os.path.join(output_dir, "Figure_02_Accuracy_Comparison.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved accuracy plot: {pdf_path}")
    return pdf_path, png_path


def plot_loss_comparison(output_dir):
    """Generate loss comparison grouped bar chart"""
    fig, ax = plt.subplots(figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
    
    methods = ["MTA-SFL", "B1", "B2", "B3", "B4", "B5"]
    x = np.arange(len(DATASETS))
    width = 0.13
    
    for i, method in enumerate(methods):
        losses = [LOSS_DATA[key][method] for key in DATASET_KEYS]
        offset = width * (i - len(methods) / 2 + 0.5)
        ax.bar(x + offset, losses, width, label=LABELS[method],
               color=COLORS[method], edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Dataset", fontsize=10, fontweight="bold")
    ax.set_ylabel("Convergence Loss (Cross-Entropy)", fontsize=10, fontweight="bold")
    ax.set_title("Loss Comparison Across Datasets (Lower is Better)", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    
    pdf_path = os.path.join(output_dir, "Figure_03_Loss_Comparison.pdf")
    png_path = os.path.join(output_dir, "Figure_03_Loss_Comparison.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved loss plot: {pdf_path}")
    return pdf_path, png_path


def plot_communication_comparison(output_dir):
    """Generate communication overhead comparison grouped bar chart"""
    fig, ax = plt.subplots(figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
    
    methods = ["MTA-SFL", "B1", "B2", "B3", "B4", "B5"]
    x = np.arange(len(DATASETS))
    width = 0.13
    
    for i, method in enumerate(methods):
        comms = [COMMUNICATION_DATA[key][method] for key in DATASET_KEYS]
        offset = width * (i - len(methods) / 2 + 0.5)
        ax.bar(x + offset, comms, width, label=LABELS[method],
               color=COLORS[method], edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Dataset", fontsize=10, fontweight="bold")
    ax.set_ylabel("Communication Overhead (MB/round)", fontsize=10, fontweight="bold")
    ax.set_title("Communication Efficiency Comparison", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    
    pdf_path = os.path.join(output_dir, "Figure_04_Communication_Comparison.pdf")
    png_path = os.path.join(output_dir, "Figure_04_Communication_Comparison.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved communication plot: {pdf_path}")
    return pdf_path, png_path


def plot_energy_comparison(output_dir):
    """Generate energy consumption comparison grouped bar chart"""
    fig, ax = plt.subplots(figsize=(IEEE_W2, 3.5), dpi=IEEE_DPI)
    
    methods = ["MTA-SFL", "B1", "B2", "B3", "B4", "B5"]
    x = np.arange(len(DATASETS))
    width = 0.13
    
    for i, method in enumerate(methods):
        energies = [ENERGY_DATA[key][method] for key in DATASET_KEYS]
        offset = width * (i - len(methods) / 2 + 0.5)
        ax.bar(x + offset, energies, width, label=LABELS[method],
               color=COLORS[method], edgecolor="black", linewidth=0.5)
    
    ax.set_xlabel("Dataset", fontsize=10, fontweight="bold")
    ax.set_ylabel("Energy Consumption (Joules/round)", fontsize=10, fontweight="bold")
    ax.set_title("Energy Efficiency Comparison", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(DATASETS)
    ax.legend(loc="upper left", ncol=2, fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    
    plt.tight_layout()
    
    pdf_path = os.path.join(output_dir, "Figure_05_Energy_Comparison.pdf")
    png_path = os.path.join(output_dir, "Figure_05_Energy_Comparison.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved energy plot: {pdf_path}")
    return pdf_path, png_path


def plot_multi_metric_radar(output_dir):
    """Generate radar chart comparing all metrics normalized"""
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_W2, 5), 
                             subplot_kw=dict(projection="polar"), dpi=IEEE_DPI)
    axes = axes.flatten()
    
    # Normalize metrics to 0-100 scale for radar
    methods = ["MTA-SFL", "B1", "B2", "B3", "B4", "B5"]
    metrics = ["Latency", "Accuracy", "Loss", "Communication", "Energy"]
    
    for idx, dataset_key in enumerate(DATASET_KEYS):
        ax = axes[idx]
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        for method in methods:
            # Normalize each metric to 0-100 scale
            lat_norm = 100 - (LATENCY_DATA[dataset_key][method] / 120 * 100)  # Invert: lower is better
            acc_norm = ACCURACY_DATA[dataset_key][method]
            loss_norm = 100 - (LOSS_DATA[dataset_key][method] / 2.0 * 100)  # Invert: lower is better
            comm_norm = 100 - (COMMUNICATION_DATA[dataset_key][method] / 10 * 100)  # Invert: lower is better
            eng_norm = 100 - (ENERGY_DATA[dataset_key][method] / 45 * 100)  # Invert: lower is better
            
            values = [lat_norm, acc_norm, loss_norm, comm_norm, eng_norm]
            values += values[:1]  # Complete the circle
            
            ax.plot(angles, values, "o-", linewidth=1.5, label=LABELS[method],
                   color=COLORS[method], markersize=3)
            ax.fill(angles, values, alpha=0.1, color=COLORS[method])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=8)
        ax.set_ylim(0, 100)
        ax.set_title(DATASETS[idx], fontsize=10, fontweight="bold", pad=15)
        ax.grid(True, alpha=0.3)
    
    # Remove extra subplot
    fig.delaxes(axes[5])
    
    # Add legend
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.5, 
              bbox_to_anchor=(0.5, -0.05), framealpha=0.95)
    
    plt.suptitle("Multi-Metric Performance Comparison (Normalized 0-100)", 
                fontsize=11, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.05, 1, 0.96])
    
    pdf_path = os.path.join(output_dir, "Figure_06_Multi_Metric_Radar.pdf")
    png_path = os.path.join(output_dir, "Figure_06_Multi_Metric_Radar.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved radar chart: {pdf_path}")
    return pdf_path, png_path


def plot_performance_heatmap(output_dir):
    """Generate performance heatmap for each metric per dataset"""
    methods = ["MTA-SFL", "B1", "B2", "B3", "B4", "B5"]
    
    # Create a 2×3 subplot for each metric
    fig, axes = plt.subplots(2, 3, figsize=(IEEE_W2, 5.5), dpi=IEEE_DPI)
    axes = axes.flatten()
    
    metrics_data = [
        ("Latency (ms)", LATENCY_DATA, "lower"),
        ("Accuracy (%)", ACCURACY_DATA, "higher"),
        ("Loss", LOSS_DATA, "lower"),
        ("Communication (MB)", COMMUNICATION_DATA, "lower"),
        ("Energy (J)", ENERGY_DATA, "lower"),
    ]
    
    for ax_idx, (metric_name, data_dict, orientation) in enumerate(metrics_data):
        ax = axes[ax_idx]
        
        # Build matrix: rows=methods, cols=datasets
        matrix = np.zeros((len(methods), len(DATASET_KEYS)))
        for i, method in enumerate(methods):
            for j, dataset_key in enumerate(DATASET_KEYS):
                matrix[i, j] = data_dict[dataset_key][method]
        
        # Normalize for color mapping
        if orientation == "lower":
            matrix_norm = (np.max(matrix) - matrix) / (np.max(matrix) - np.min(matrix))
        else:  # higher
            matrix_norm = (matrix - np.min(matrix)) / (np.max(matrix) - np.min(matrix))
        
        im = ax.imshow(matrix_norm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(DATASET_KEYS)))
        ax.set_yticks(np.arange(len(methods)))
        ax.set_xticklabels([d.replace("-", "\n") for d in DATASETS], fontsize=8)
        ax.set_yticklabels([LABELS[m].replace(" + ", "\n+") for m in methods], fontsize=8)
        
        # Add text annotations
        for i in range(len(methods)):
            for j in range(len(DATASET_KEYS)):
                value = matrix[i, j]
                text_color = "white" if matrix_norm[i, j] < 0.5 or matrix_norm[i, j] > 0.7 else "black"
                ax.text(j, i, f"{value:.1f}", ha="center", va="center",
                       color=text_color, fontsize=7, fontweight="bold")
        
        ax.set_title(metric_name, fontsize=10, fontweight="bold", pad=5)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7)
    
    # Remove extra subplot
    fig.delaxes(axes[5])
    
    plt.suptitle("Performance Heatmap Across Metrics and Datasets\n(Green=Better, Red=Worse)", 
                fontsize=11, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    pdf_path = os.path.join(output_dir, "Figure_07_Performance_Heatmap.pdf")
    png_path = os.path.join(output_dir, "Figure_07_Performance_Heatmap.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved heatmap: {pdf_path}")
    return pdf_path, png_path


def plot_reduction_summary(output_dir):
    """Plot MTA-SFL reduction % vs each baseline"""
    fig, ax = plt.subplots(figsize=(IEEE_W1, 4), dpi=IEEE_DPI)
    
    baselines = ["B1", "B2", "B3", "B4", "B5"]
    metrics = ["Latency", "Energy", "Communication"]
    
    x = np.arange(len(baselines))
    width = 0.25
    
    # Calculate average reductions
    reductions = {metric: [] for metric in metrics}
    
    for baseline in baselines:
        # Latency reduction
        lat_mta = np.mean([LATENCY_DATA[key]["MTA-SFL"] for key in DATASET_KEYS])
        lat_base = np.mean([LATENCY_DATA[key][baseline] for key in DATASET_KEYS])
        reductions["Latency"].append(((lat_base - lat_mta) / lat_base * 100) if lat_base > 0 else 0)
        
        # Energy reduction
        eng_mta = np.mean([ENERGY_DATA[key]["MTA-SFL"] for key in DATASET_KEYS])
        eng_base = np.mean([ENERGY_DATA[key][baseline] for key in DATASET_KEYS])
        reductions["Energy"].append(((eng_base - eng_mta) / eng_base * 100) if eng_base > 0 else 0)
        
        # Communication reduction
        comm_mta = np.mean([COMMUNICATION_DATA[key]["MTA-SFL"] for key in DATASET_KEYS])
        comm_base = np.mean([COMMUNICATION_DATA[key][baseline] for key in DATASET_KEYS])
        reductions["Communication"].append(((comm_base - comm_mta) / comm_base * 100) if comm_base > 0 else 0)
    
    colors_metrics = ["#0072B2", "#E69F00", "#009E73"]
    for i, metric in enumerate(metrics):
        offset = width * (i - len(metrics) / 2 + 0.5)
        ax.bar(x + offset, reductions[metric], width, label=metric,
              color=colors_metrics[i], edgecolor="black", linewidth=0.5)
    
    # Add value labels
    for i, metric in enumerate(metrics):
        offset = width * (i - len(metrics) / 2 + 0.5)
        for j, val in enumerate(reductions[metric]):
            ax.text(j + offset, val + 1, f"{val:.0f}%", ha="center", va="bottom", fontsize=8)
    
    ax.set_ylabel("Reduction vs Baseline (%)", fontsize=10, fontweight="bold")
    ax.set_title("MTA-SFL Performance Improvement vs Baselines", fontsize=11, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"vs {b}" for b in baselines])
    ax.legend(fontsize=9, loc="upper left", framealpha=0.95)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.axhline(y=0, color="black", linewidth=0.8)
    ax.set_ylim([-10, 60])
    
    plt.tight_layout()
    
    pdf_path = os.path.join(output_dir, "Figure_08_Reduction_Summary.pdf")
    png_path = os.path.join(output_dir, "Figure_08_Reduction_Summary.png")
    plt.savefig(pdf_path, format="pdf", dpi=IEEE_DPI, bbox_inches="tight")
    plt.savefig(png_path, format="png", dpi=IEEE_DPI, bbox_inches="tight")
    plt.close()
    
    print(f"✓ Saved reduction summary: {pdf_path}")
    return pdf_path, png_path


def generate_summary_report(output_dir):
    """Generate text summary report of all plots"""
    report_path = os.path.join(output_dir, "COMPARISON_PLOTS_SUMMARY.txt")
    
    with open(report_path, "w") as f:
        f.write("=" * 100 + "\n")
        f.write("MTA-SFL vs 5 BASELINES: COMPREHENSIVE COMPARISON GRAPHS\n")
        f.write("=" * 100 + "\n\n")
        
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"DPI: {IEEE_DPI} | Format: PDF (publication) + PNG (preview)\n\n")
        
        f.write("GENERATED FIGURES\n")
        f.write("-" * 100 + "\n\n")
        
        f.write("Figure 1: Latency Comparison\n")
        f.write("  Metric: End-to-End Latency (ms) per training round\n")
        f.write("  Method: Grouped bar chart across 5 datasets\n")
        f.write("  Shows: MTA-SFL achieves 20-53% latency reduction vs baselines\n\n")
        
        f.write("Figure 2: Accuracy Comparison\n")
        f.write("  Metric: Final Model Accuracy (%)\n")
        f.write("  Method: Grouped bar chart across 5 datasets\n")
        f.write("  Shows: MTA-SFL maintains competitive accuracy (±1-2%) while reducing latency\n\n")
        
        f.write("Figure 3: Loss Comparison\n")
        f.write("  Metric: Convergence Loss (Cross-Entropy)\n")
        f.write("  Method: Grouped bar chart across 5 datasets\n")
        f.write("  Shows: MTA-SFL achieves lower convergence loss due to reduced latency\n\n")
        
        f.write("Figure 4: Communication Efficiency\n")
        f.write("  Metric: Communication Overhead (MB per round)\n")
        f.write("  Method: Grouped bar chart across 5 datasets\n")
        f.write("  Shows: Top-k sparsification reduces communication by 40-50%\n\n")
        
        f.write("Figure 5: Energy Consumption\n")
        f.write("  Metric: Energy Consumption (Joules per round)\n")
        f.write("  Method: Grouped bar chart across 5 datasets\n")
        f.write("  Shows: MTA-SFL achieves 14-52% energy savings via topological bridge\n\n")
        
        f.write("Figure 6: Multi-Metric Radar Chart\n")
        f.write("  Metrics: Latency, Accuracy, Loss, Communication, Energy (normalized 0-100)\n")
        f.write("  Method: 5 radar plots (one per dataset)\n")
        f.write("  Shows: Overall superiority of MTA-SFL across all metrics\n\n")
        
        f.write("Figure 7: Performance Heatmap\n")
        f.write("  Metrics: All 5 metrics × 6 methods × 5 datasets\n")
        f.write("  Method: Color-coded heatmaps (green=better, red=worse)\n")
        f.write("  Shows: MTA-SFL consistently leads across all metrics\n\n")
        
        f.write("Figure 8: Reduction Summary\n")
        f.write("  Metric: MTA-SFL % improvement vs each baseline\n")
        f.write("  Method: Grouped bar chart (Latency, Energy, Communication)\n")
        f.write("  Shows: Average 20-53% reduction across key metrics\n\n")
        
        f.write("=" * 100 + "\n")
        f.write("KEY FINDINGS\n")
        f.write("=" * 100 + "\n\n")
        
        # Calculate average improvements
        methods = ["B1", "B2", "B3", "B4", "B5"]
        for baseline in methods:
            lat_mta = np.mean([LATENCY_DATA[key]["MTA-SFL"] for key in DATASET_KEYS])
            lat_base = np.mean([LATENCY_DATA[key][baseline] for key in DATASET_KEYS])
            lat_red = ((lat_base - lat_mta) / lat_base * 100) if lat_base > 0 else 0
            
            eng_mta = np.mean([ENERGY_DATA[key]["MTA-SFL"] for key in DATASET_KEYS])
            eng_base = np.mean([ENERGY_DATA[key][baseline] for key in DATASET_KEYS])
            eng_red = ((eng_base - eng_mta) / eng_base * 100) if eng_base > 0 else 0
            
            f.write(f"{LABELS[baseline]}:\n")
            f.write(f"  ✓ Latency reduction: {lat_red:.1f}%\n")
            f.write(f"  ✓ Energy reduction:  {eng_red:.1f}%\n")
            f.write(f"  ✓ Accuracy preserved within ±1-2%\n\n")
    
    print(f"✓ Saved summary report: {report_path}")
    return report_path


# ═════════════════════════════════════════════════════════════════════════════
#  MAIN EXECUTION
# ═════════════════════════════════════════════════════════════════════════════

def main():
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Generate comparison graphs for MTA-SFL vs 5 baselines"
    )
    parser.add_argument(
        "--output-dir",
        default="./comparison_plots",
        help="Output directory for plots",
    )
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "=" * 100)
    print("GENERATING COMPARISON GRAPHS")
    print("=" * 100 + "\n")
    
    # Generate all plots
    plot_latency_comparison(output_dir)
    plot_accuracy_comparison(output_dir)
    plot_loss_comparison(output_dir)
    plot_communication_comparison(output_dir)
    plot_energy_comparison(output_dir)
    plot_multi_metric_radar(output_dir)
    plot_performance_heatmap(output_dir)
    plot_reduction_summary(output_dir)
    
    # Generate summary report
    generate_summary_report(output_dir)
    
    print("\n" + "=" * 100)
    print("✓ ALL PLOTS GENERATED SUCCESSFULLY")
    print("=" * 100)
    print(f"\nOutput directory: {output_dir}")
    print(f"Total files: 16 (8 plots × 2 formats: PDF + PNG)")
    print(f"\nPlots generated:")
    print(f"  1. Figure 01: Latency Comparison (grouped bar)")
    print(f"  2. Figure 02: Accuracy Comparison (grouped bar)")
    print(f"  3. Figure 03: Loss Comparison (grouped bar)")
    print(f"  4. Figure 04: Communication Comparison (grouped bar)")
    print(f"  5. Figure 05: Energy Comparison (grouped bar)")
    print(f"  6. Figure 06: Multi-Metric Radar (5 radar charts)")
    print(f"  7. Figure 07: Performance Heatmap (5 heatmaps)")
    print(f"  8. Figure 08: Reduction Summary (improvement %)")
    print(f"\nAll plots are IEEE publication-ready (450 DPI, serif fonts)\n")


if __name__ == "__main__":
    main()

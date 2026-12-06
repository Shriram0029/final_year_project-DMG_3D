"""
Generates comparison charts (baseline vs DMG-3D vs DynConv) from:
  - outputs/logs/benchmark_results.yaml         (from evaluation/benchmark.py)
  - outputs/logs/<model>_test_result.txt        (from training/train.py)

Produces outputs/figures/compute_comparison.png with three panels:
  1. Latency (ms/clip) -- lower is better, all 3 models
  2. Accuracy (%) -- from actual trained-model test results, all 3 models
  3. Active-tile fraction per conv block -- DMG-3D vs DynConv side by side
     (shows where the sparsity is actually coming from, and whether the
     motion-derived gate or the learned gate ends up sparser)

Usage:
    python -m visualization.compute_comparison --config training/config.yaml
"""

import os
import sys
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MODEL_NAMES = ["baseline", "dmg3d", "dynconv"]
MODEL_LABELS = ["Baseline\n3D-CNN", "DMG-3D", "DynConv-3D"]
MODEL_COLORS = ["#7f8fa6", "#38ada9", "#e67e22"]


def _read_test_result(path):
    if not os.path.exists(path):
        return None
    vals = {}
    with open(path) as f:
        for line in f:
            k, v = line.strip().split("=")
            vals[k] = float(v)
    return vals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_path", default="outputs/logs/benchmark_results.yaml")
    parser.add_argument("--logs_dir", default="outputs/logs")
    parser.add_argument("--out_path", default="outputs/figures/compute_comparison.png")
    args = parser.parse_args()

    with open(args.benchmark_path) as f:
        bench = yaml.safe_load(f)

    test_results = {
        name: _read_test_result(os.path.join(args.logs_dir, f"{name}_test_result.txt"))
        for name in MODEL_NAMES
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    # --- Panel 1: Latency, all models present in the benchmark file ---
    ax = axes[0]
    present = [n for n in MODEL_NAMES if f"{n}_latency_ms" in bench]
    labels = [MODEL_LABELS[MODEL_NAMES.index(n)] for n in present]
    colors = [MODEL_COLORS[MODEL_NAMES.index(n)] for n in present]
    latencies = [bench[f"{n}_latency_ms"] for n in present]
    bars = ax.bar(labels, latencies, color=colors)
    ax.set_ylabel("Latency (ms / clip)")
    ax.set_title("Inference Latency (measured, lower is better)")
    for b, v in zip(bars, latencies):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}", ha="center", va="bottom")

    # --- Panel 2: Accuracy, all models with a trained checkpoint ---
    ax = axes[1]
    acc_present = [n for n in present if test_results.get(n)]
    if acc_present:
        acc_labels = [MODEL_LABELS[MODEL_NAMES.index(n)] for n in acc_present]
        acc_colors = [MODEL_COLORS[MODEL_NAMES.index(n)] for n in acc_present]
        accs = [test_results[n]["test_acc"] * 100 for n in acc_present]
        bars = ax.bar(acc_labels, accs, color=acc_colors)
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_title("Accuracy (from trained checkpoints)")
        ax.set_ylim(0, 105)
        for b, v in zip(bars, accs):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom")
    else:
        ax.text(0.5, 0.5, "Run training/train.py for each\nmodel first to populate this panel",
                 ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Accuracy (no trained checkpoints found yet)")

    # --- Panel 3: Sparsity per block, DMG-3D vs DynConv side by side ---
    ax = axes[2]
    dmg3d_fracs = bench.get("dmg3d_avg_active_fraction_per_block")
    dynconv_fracs = bench.get("dynconv_avg_active_fraction_per_block")
    if dmg3d_fracs or dynconv_fracs:
        n_blocks = max(len(dmg3d_fracs or []), len(dynconv_fracs or []))
        blocks = [f"ConvBlock{i+1}" for i in range(n_blocks)]
        x = np.arange(n_blocks)
        width = 0.35
        if dmg3d_fracs:
            ax.bar(x - width / 2, [f * 100 for f in dmg3d_fracs], width,
                   label="DMG-3D", color=MODEL_COLORS[1])
        if dynconv_fracs:
            ax.bar(x + width / 2, [f * 100 for f in dynconv_fracs], width,
                   label="DynConv-3D", color=MODEL_COLORS[2])
        ax.set_xticks(x)
        ax.set_xticklabels(blocks)
        ax.set_ylabel("Active Tile Fraction (%)")
        idle_note = f" (DMG-3D idle-bypass: {bench.get('dmg3d_idle_fraction', 0)*100:.1f}%)" if "dmg3d_idle_fraction" in bench else ""
        ax.set_title(f"Sparsity by Block{idle_note}")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "No sparsity stats found", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    plt.savefig(args.out_path, dpi=150)
    print(f"Saved comparison chart to {args.out_path}")


if __name__ == "__main__":
    main()

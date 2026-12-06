"""
Publication-quality figures. Reads outputs/logs/<model>_metrics.json,
outputs/logs/<model>_train_log.csv, outputs/logs/benchmark_results.yaml.

Usage:
    python -m visualization.paper_figures
"""

import os
import csv
import json
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PAPER_DPI = 300
MODEL_NAMES = ["baseline", "dmg3d", "dynconv"]
MODEL_LABELS = {"baseline": "Baseline 3D-CNN", "dmg3d": "DMG-3D", "dynconv": "DynConv-3D"}
MODEL_COLORS = {"baseline": "#7f8fa6", "dmg3d": "#38ada9", "dynconv": "#e67e22"}


def _load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _load_train_log(path):
    if not os.path.exists(path):
        return None
    rows = {"epoch": [], "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k in rows:
                rows[k].append(float(row[k]))
    return rows


def plot_confusion_matrix(metrics, model_name, out_dir):
    cm = np.array(metrics["confusion_matrix"])
    class_names = metrics["class_names"]
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True).clip(min=1)
    n = len(class_names)
    fig_size = max(5, n * 0.55)
    fig, ax = plt.subplots(figsize=(fig_size, fig_size))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(class_names, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix -- {MODEL_LABELS.get(model_name, model_name)}\n(accuracy={metrics['accuracy']:.3f})")
    for i in range(n):
        for j in range(n):
            color = "white" if cm_norm[i, j] > 0.5 else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax, label="Row-normalized fraction")
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"confusion_matrix_{model_name}.png")
    plt.savefig(out_path, dpi=PAPER_DPI); plt.close(fig)
    print(f"Saved {out_path}")


def plot_per_class_f1_comparison(all_metrics, out_dir):
    present = {name: m for name, m in all_metrics.items() if m is not None}
    if not present:
        return
    any_model = next(iter(present.values()))
    class_names = any_model["class_names"]
    n_classes = len(class_names); n_models = len(present)
    fig, ax = plt.subplots(figsize=(max(8, n_classes * 0.9), 5))
    x = np.arange(n_classes); width = 0.8 / n_models
    for i, (name, m) in enumerate(present.items()):
        f1s = [m["per_class"].get(c, {}).get("f1", 0.0) for c in class_names]
        ax.bar(x + i * width - 0.4 + width / 2, f1s, width, label=MODEL_LABELS.get(name, name), color=MODEL_COLORS.get(name))
    ax.set_xticks(x); ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("F1 score"); ax.set_ylim(0, 1.05)
    ax.set_title("Per-Class F1 Score Comparison"); ax.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, "per_class_f1_comparison.png")
    plt.savefig(out_path, dpi=PAPER_DPI); plt.close(fig)
    print(f"Saved {out_path}")


def plot_training_curves(log, model_name, out_dir, best_epoch=None):
    if log is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = log["epoch"]
    axes[0].plot(epochs, log["train_loss"], label="Train loss", color="#e17055")
    axes[0].plot(epochs, log["val_loss"], label="Val loss", color="#0984e3")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{MODEL_LABELS.get(model_name, model_name)} -- Loss"); axes[0].legend()
    axes[1].plot(epochs, log["train_acc"], label="Train acc", color="#e17055")
    axes[1].plot(epochs, log["val_acc"], label="Val acc", color="#0984e3")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Accuracy"); axes[1].set_ylim(0, 1.05)
    axes[1].set_title(f"{MODEL_LABELS.get(model_name, model_name)} -- Accuracy"); axes[1].legend()
    if best_epoch:
        for ax in axes:
            ax.axvline(best_epoch, color="green", linestyle="--", alpha=0.6, label=f"Best epoch ({best_epoch})")
        axes[0].legend(); axes[1].legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, f"training_curves_{model_name}.png")
    plt.savefig(out_path, dpi=PAPER_DPI); plt.close(fig)
    print(f"Saved {out_path}")


def plot_metrics_summary_table(all_metrics, out_dir):
    present = {name: m for name, m in all_metrics.items() if m is not None}
    if not present:
        return
    cols = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)",
            "Precision (weighted)", "Recall (weighted)", "F1 (weighted)"]
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro",
            "precision_weighted", "recall_weighted", "f1_weighted"]
    rows, row_labels = [], []
    for name, m in present.items():
        rows.append([f"{m[k]:.3f}" for k in keys])
        row_labels.append(MODEL_LABELS.get(name, name))
    fig, ax = plt.subplots(figsize=(1.6 * len(cols), 0.8 + 0.5 * len(rows)))
    ax.axis("off")
    table = ax.table(cellText=rows, rowLabels=row_labels, colLabels=cols, cellLoc="center", loc="center")
    table.auto_set_font_size(False); table.set_fontsize(9); table.scale(1, 1.8)
    for j in range(len(cols)):
        table[0, j].set_facecolor("#0d1240"); table[0, j].set_text_props(color="white", weight="bold")
    ax.set_title("Classification Metrics Summary", pad=20, fontsize=13, weight="bold")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "metrics_summary_table.png")
    plt.savefig(out_path, dpi=PAPER_DPI, bbox_inches="tight"); plt.close(fig)
    print(f"Saved {out_path}")


def plot_hardware_comparison(bench, out_dir):
    if bench is None:
        return
    present = [n for n in MODEL_NAMES if f"{n}_latency_ms" in bench]
    if not present:
        return
    labels = [MODEL_LABELS.get(n, n) for n in present]
    colors = [MODEL_COLORS.get(n) for n in present]
    metrics_to_plot = [("latency_ms", "Latency (ms)"), ("fps", "Throughput (FPS)"), ("vram_mb", "Peak VRAM (MB)"),
                       ("gpu_util_pct", "Avg GPU Utilization (%)"), ("gpu_power_w", "Avg Power Draw (W)"),
                       ("params_m", "Parameters (M)")]
    available = [(k, t) for k, t in metrics_to_plot if any(bench.get(f"{n}_{k}") is not None for n in present)]
    if not available:
        return
    n_panels = len(available); ncols = 3; nrows = (n_panels + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows))
    axes = np.array(axes).reshape(-1)
    for ax, (key, title) in zip(axes, available):
        vals = [bench.get(f"{n}_{key}") for n in present]
        vals_plot = [v if v is not None else 0 for v in vals]
        bars = ax.bar(labels, vals_plot, color=colors)
        ax.set_title(title, fontsize=10); ax.tick_params(axis="x", labelsize=8, rotation=20)
        for b, v in zip(bars, vals):
            if v is not None:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    for ax in axes[len(available):]:
        ax.axis("off")
    plt.suptitle("Hardware Performance Comparison", fontsize=13, weight="bold")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "hardware_comparison.png")
    plt.savefig(out_path, dpi=PAPER_DPI); plt.close(fig)
    print(f"Saved {out_path}")


def plot_sparsity_comparison(bench, out_dir):
    if bench is None:
        return
    dmg3d_fracs = bench.get("dmg3d_avg_active_fraction_per_block")
    dynconv_fracs = bench.get("dynconv_avg_active_fraction_per_block")
    if not dmg3d_fracs and not dynconv_fracs:
        return
    n_blocks = max(len(dmg3d_fracs or []), len(dynconv_fracs or []))
    blocks = [f"ConvBlock{i+1}" for i in range(n_blocks)]
    x = np.arange(n_blocks); width = 0.35
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if dmg3d_fracs:
        ax.bar(x - width / 2, [f * 100 for f in dmg3d_fracs], width, label="DMG-3D", color=MODEL_COLORS["dmg3d"])
    if dynconv_fracs:
        ax.bar(x + width / 2, [f * 100 for f in dynconv_fracs], width, label="DynConv-3D", color=MODEL_COLORS["dynconv"])
    ax.set_xticks(x); ax.set_xticklabels(blocks)
    ax.set_ylabel("Active Tile Fraction (%)")
    idle = bench.get("dmg3d_idle_fraction")
    idle_note = f" (DMG-3D idle-bypass: {idle*100:.1f}%)" if idle is not None else ""
    ax.set_title(f"Sparsity by Conv Block{idle_note}")
    ax.set_ylim(0, 105); ax.legend()
    plt.tight_layout()
    out_path = os.path.join(out_dir, "sparsity_comparison.png")
    plt.savefig(out_path, dpi=PAPER_DPI); plt.close(fig)
    print(f"Saved {out_path}")


def plot_efficiency_accuracy_tradeoff(bench, all_metrics, out_dir):
    """
    THE key tradeoff figure: GFLOPs, Power, and Accuracy side by side for
    all 3 models -- directly answers "did DMG-3D actually reduce compute
    and power while keeping accuracy competitive?" in one glance. Also
    produces a scatter-style efficiency plot (GFLOPs vs Accuracy, point
    size = power draw) in the classic "efficient-ML paper" style.
    """
    if bench is None:
        return

    present = [n for n in MODEL_NAMES if f"{n}_latency_ms" in bench or n == "baseline"]
    gflops_key = {"baseline": "baseline_gflops", "dmg3d": "dmg3d_approx_gflops", "dynconv": "dynconv_approx_gflops"}
    gflops = {n: bench.get(gflops_key[n]) for n in present}
    power = {n: bench.get(f"{n}_gpu_power_w") for n in present}
    acc = {n: (all_metrics.get(n) or {}).get("accuracy") for n in present}

    have_gflops = any(v is not None for v in gflops.values())
    have_power = any(v is not None for v in power.values())
    have_acc = any(v is not None for v in acc.values())
    if not (have_gflops or have_power or have_acc):
        print("No GFLOPs/power/accuracy data available -- skipping efficiency tradeoff figure.")
        return

    labels = [MODEL_LABELS.get(n, n) for n in present]
    colors = [MODEL_COLORS.get(n) for n in present]

    # --- 3-panel bar comparison ---
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    panels = [("GFLOPs", gflops, "GFLOPs / clip (lower is better)"),
              ("Power (W)", power, "Avg GPU power draw (lower is better)"),
              ("Accuracy", acc, "Test accuracy (higher is better)")]
    for ax, (title, data, subtitle) in zip(axes, panels):
        vals = [data[n] for n in present]
        vals_plot = [v if v is not None else 0 for v in vals]
        bars = ax.bar(labels, vals_plot, color=colors)
        for b, v in zip(bars, vals):
            if v is not None:
                txt = f"{v:.3f}" if title == "Accuracy" else f"{v:.2f}"
                ax.text(b.get_x() + b.get_width() / 2, b.get_height(), txt, ha="center", va="bottom", fontsize=9)
            else:
                ax.text(b.get_x() + b.get_width() / 2, 0, "N/A", ha="center", va="bottom", fontsize=9, color="gray")
        ax.set_title(subtitle, fontsize=10)
        ax.tick_params(axis="x", labelsize=9, rotation=15)
        if title == "Accuracy":
            ax.set_ylim(0, 1.05)
    plt.suptitle("Efficiency vs. Accuracy Tradeoff", fontsize=14, weight="bold")
    plt.tight_layout()
    out_path = os.path.join(out_dir, "efficiency_accuracy_tradeoff.png")
    plt.savefig(out_path, dpi=PAPER_DPI); plt.close(fig)
    print(f"Saved {out_path}")

    # --- Scatter-style tradeoff plot (classic efficient-ML paper figure) ---
    if have_gflops and have_acc:
        fig, ax = plt.subplots(figsize=(6.5, 5.5))
        for n in present:
            if gflops[n] is None or acc[n] is None:
                continue
            size = 300
            if power.get(n) is not None:
                # scale marker size by power draw so it's visible on the plot too
                size = max(150, power[n] * 15)
            ax.scatter(gflops[n], acc[n], s=size, color=MODEL_COLORS.get(n), alpha=0.75,
                       edgecolors="black", linewidth=1, label=MODEL_LABELS.get(n, n))
            ax.annotate(MODEL_LABELS.get(n, n), (gflops[n], acc[n]),
                        textcoords="offset points", xytext=(10, 8), fontsize=9)
        ax.set_xlabel("GFLOPs / clip (lower is better)")
        ax.set_ylabel("Test Accuracy (higher is better)")
        ax.set_title("Accuracy vs. Compute Cost\n(marker size ~ GPU power draw)")
        ax.set_ylim(0, 1.05)
        plt.tight_layout()
        out_path = os.path.join(out_dir, "efficiency_scatter.png")
        plt.savefig(out_path, dpi=PAPER_DPI); plt.close(fig)
        print(f"Saved {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs_dir", default="outputs/logs")
    parser.add_argument("--out_dir", default="outputs/figures")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    all_metrics = {}
    for name in MODEL_NAMES:
        metrics = _load_json(os.path.join(args.logs_dir, f"{name}_metrics.json"))
        all_metrics[name] = metrics
        if metrics is not None:
            plot_confusion_matrix(metrics, name, args.out_dir)
        log = _load_train_log(os.path.join(args.logs_dir, f"{name}_train_log.csv"))
        best_epoch = metrics.get("best_epoch") if metrics else None
        plot_training_curves(log, name, args.out_dir, best_epoch=best_epoch)

    plot_per_class_f1_comparison(all_metrics, args.out_dir)
    plot_metrics_summary_table(all_metrics, args.out_dir)

    bench_path = os.path.join(args.logs_dir, "benchmark_results.yaml")
    bench = None
    if os.path.exists(bench_path):
        with open(bench_path) as f:
            bench = yaml.safe_load(f)
    plot_hardware_comparison(bench, args.out_dir)
    plot_sparsity_comparison(bench, args.out_dir)
    plot_efficiency_accuracy_tradeoff(bench, all_metrics, args.out_dir)

    print(f"\nAll figures saved to {args.out_dir} at {PAPER_DPI} DPI.")


if __name__ == "__main__":
    main()

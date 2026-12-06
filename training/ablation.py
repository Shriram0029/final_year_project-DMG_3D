"""
High-Speed Ablation Sweep Framework.

Systematically explores hyperparameter axes for DMG-3D:
  - sparsity_lambda (loss weighting on sparse activation)
  - tile_activation_threshold (minimum coverage to activate an 8x8 tile)
  - gamma_range (motion sensitivity clamp bounds)
  - ema_alpha (temporal motion memory decay)

Includes:
  - Pretrained Kinetics-400 initialization for fast convergence
  - Representative batch sampling for 3-5 minute complete sweeps
  - Live progress logging with ETA and batch counters
  - Real-time logging to outputs/logs/ablation_results.csv
"""

import os
import sys
import csv
import copy
import time
import argparse
import itertools

import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.wildlife_dataset import load_classes, WildlifeClipDataset
from models.dmg3d.dmg3d_model import DMG3DModel
from training.train import load_pretrained_weights
from training.losses import task_loss


# Key ablation axes for the paper / thesis
AXES = [
    ("sparsity_lambda", [0.015, 0.03, 0.05]),
    ("tile_activation_threshold", [0.02, 0.05, 0.10]),
    ("gamma_range", [(0.6, 2.5), (1.0, 4.0)]),
]


def run_one_config(cfg, classes, train_loader, val_loader, epochs, device, max_train_batches=None, cfg_idx=1, total_cfgs=1):
    m = cfg["model"]
    gamma_min, gamma_max = m.get("gamma_range", (0.6, 2.5))

    model = DMG3DModel(
        num_classes=len(classes),
        base_channels=m["base_channels"],
        tile_size=m["tile_size"],
        ema_alpha=m["ema_alpha"],
        eps_idle=m["eps_idle"],
        gamma_init=m.get("gamma_init", 0.8),
        gamma_min=gamma_min,
        gamma_max=gamma_max,
        tile_activation_threshold=m.get("tile_activation_threshold", 0.05),
        per_block_gates=m.get("per_block_gates", True),
    ).to(device)

    # Transfer Kinetics-400 pretrained weights
    if m.get("pretrained", True):
        load_pretrained_weights(model)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sparsity_lambda = m.get("sparsity_lambda", 0.03)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        t0 = time.time()

        for batch_idx, (clips, labels) in enumerate(train_loader):
            if max_train_batches is not None and batch_idx >= max_train_batches:
                break
            clips, labels = clips.to(device), labels.to(device)
            logits, stats = model(clips, return_stats=True)

            ce_loss = task_loss(logits, labels)
            if stats["tile_stats"]:
                sp_loss = sum(s["active_fraction"] for s in stats["tile_stats"]) / len(stats["tile_stats"])
            else:
                sp_loss = 0.0

            loss = ce_loss + sparsity_lambda * sp_loss

            optimizer.zero_grad()
            if loss.requires_grad:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * clips.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += clips.size(0)

            if (batch_idx + 1) % 25 == 0 or (max_train_batches and batch_idx + 1 == max_train_batches):
                acc = correct / max(1, total)
                elapsed = time.time() - t0
                print(f"  [Cfg {cfg_idx}/{total_cfgs} | Ep {epoch}/{epochs}] batch {batch_idx+1}/{len(train_loader) if max_train_batches is None else max_train_batches} "
                      f"loss={total_loss/total:.4f} acc={acc:.3f} ({elapsed:.1f}s)", end="\r", flush=True)

        print(flush=True)

    # Evaluation on validation set
    model.eval()
    val_correct, val_total = 0, 0
    active_fracs, idle_fracs = [], []

    with torch.inference_mode():
        for batch_idx, (clips, labels) in enumerate(val_loader):
            if max_train_batches is not None and batch_idx >= max_train_batches // 2:
                break
            clips, labels = clips.to(device), labels.to(device)
            logits, stats = model(clips, return_stats=True)
            val_correct += (logits.argmax(dim=1) == labels).sum().item()
            val_total += clips.size(0)
            idle_fracs.append(stats.get("idle_fraction", 0.0))
            if stats["tile_stats"]:
                active_fracs.append(
                    sum(s["active_fraction"] for s in stats["tile_stats"]) / len(stats["tile_stats"])
                )

    val_acc = val_correct / max(1, val_total)
    avg_active = sum(active_fracs) / max(1, len(active_fracs)) if active_fracs else 1.0
    avg_idle = sum(idle_fracs) / max(1, len(idle_fracs)) if idle_fracs else 0.0
    final_gamma = model.adaptive_gate.gamma.clamp(
        min=model.adaptive_gate.gamma_min, max=model.adaptive_gate.gamma_max
    ).mean().item()

    return {
        "val_acc": round(val_acc, 4),
        "avg_active_fraction": round(avg_active, 4),
        "avg_idle_fraction": round(avg_idle, 4),
        "final_gamma": round(final_gamma, 4),
    }


def main():
    parser = argparse.ArgumentParser(description="High-Speed Ablation Sweep for DMG-3D")
    parser.add_argument("--config", default="training/config.yaml")
    parser.add_argument("--epochs", type=int, default=3,
                        help="Epochs per configuration (default: 3 with pretrained weights)")
    parser.add_argument("--max_batches", type=int, default=100,
                        help="Max batches per epoch for high-speed exploration (set 0 for full dataset)")
    parser.add_argument("--out_csv", default="outputs/logs/ablation_results.csv")
    args = parser.parse_args()

    with open(args.config) as f:
        base_cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=======================================================")
    print(f"  DMG-3D High-Speed Ablation Sweep Engine")
    print(f"  Device: {device} | Epochs per Config: {args.epochs}")
    print(f"  Max Batches per Epoch: {args.max_batches if args.max_batches > 0 else 'Full'}")
    print(f"=======================================================\n")

    classes = load_classes(base_cfg["data"]["splits_dir"])
    common = dict(classes=classes, clip_len=base_cfg["data"]["clip_len"],
                  frame_size=base_cfg["data"]["frame_size"])

    train_ds = WildlifeClipDataset(
        os.path.join(base_cfg["data"]["splits_dir"], "train.txt"), augment=True, **common)
    val_ds = WildlifeClipDataset(
        os.path.join(base_cfg["data"]["splits_dir"], "val.txt"), augment=False, **common)

    batch_size = base_cfg["train"].get("batch_size", 16)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    axis_names = [a[0] for a in AXES]
    axis_values = [a[1] for a in AXES]
    combos = list(itertools.product(*axis_values))
    total_cfgs = len(combos)

    print(f"Running {total_cfgs} ablation configurations across {len(axis_names)} axes.\n")

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    fieldnames = axis_names + ["val_acc", "avg_active_fraction", "avg_idle_fraction", "final_gamma"]

    max_batches = args.max_batches if args.max_batches > 0 else None

    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, combo in enumerate(combos, 1):
            cfg = copy.deepcopy(base_cfg)
            for name, val in zip(axis_names, combo):
                cfg["model"][name] = val

            cfg_dict = dict(zip(axis_names, combo))
            print(f"\n[Config {idx}/{total_cfgs}] Testing Hyperparameters: {cfg_dict}")
            t_start = time.time()

            result = run_one_config(
                cfg, classes, train_loader, val_loader, args.epochs, device,
                max_train_batches=max_batches, cfg_idx=idx, total_cfgs=total_cfgs
            )
            elapsed = time.time() - t_start

            print(f"  --> RESULT: Val Acc = {result['val_acc']*100:.1f}% | Active Density = {result['avg_active_fraction']*100:.1f}% | Time = {elapsed:.1f}s")

            row = dict(zip(axis_names, combo))
            row.update(result)
            writer.writerow(row)
            f.flush()

    print(f"\n=======================================================")
    print(f"  Ablation sweep complete! Results saved to:")
    print(f"  {args.out_csv}")
    print(f"=======================================================\n")


if __name__ == "__main__":
    main()

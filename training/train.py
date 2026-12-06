"""
Shared training loop for ALL models (baseline / dmg3d / dynconv).
"""

import os
import sys
import json
import time
import argparse
import random

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.wildlife_dataset import build_splits, load_classes, WildlifeClipDataset
from models.resnet3d_baseline import ResNet3DBaseline
from models.dmg3d.dmg3d_model import DMG3DModel
from models.dynconv_baseline import DynConv3DModel
from training.losses import task_loss, sparsity_loss_from_masks, sparsity_loss_weighted, estimate_block_flop_weights
from evaluation.metrics import compute_classification_metrics

GATED_MODELS = ("dmg3d", "dynconv")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_dataloaders(cfg):
    counts, fallback = build_splits(
        raw_dir=cfg["data"]["raw_dir"], splits_dir=cfg["data"]["splits_dir"],
        cache_dir=cfg["data"].get("cache_dir", "data/processed"),
        frame_size=cfg["data"]["frame_size"], clip_len=cfg["data"]["clip_len"],
        stride=cfg["data"]["stride"], val_frac=cfg["data"]["val_frac"],
        test_frac=cfg["data"]["test_frac"], seed=cfg["seed"],
    )
    classes = load_classes(cfg["data"]["splits_dir"])
    common = dict(classes=classes, clip_len=cfg["data"]["clip_len"], frame_size=cfg["data"]["frame_size"])
    train_ds = WildlifeClipDataset(os.path.join(cfg["data"]["splits_dir"], "train.txt"), augment=True, **common)
    val_ds = WildlifeClipDataset(os.path.join(cfg["data"]["splits_dir"], "val.txt"), augment=False, **common)
    test_ds = WildlifeClipDataset(os.path.join(cfg["data"]["splits_dir"], "test.txt"), augment=False, **common)

    train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"], shuffle=True, num_workers=cfg["train"]["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=cfg["train"]["batch_size"], shuffle=False, num_workers=cfg["train"]["num_workers"])
    return train_loader, val_loader, test_loader, classes, fallback


def load_pretrained_weights(model):
    """Transfer Kinetics-400 3D-ResNet pretrained weights (parameters + BatchNorm buffers) into model backbone."""
    try:
        import torchvision.models.video as video_models
        if hasattr(video_models, "R3D_18_Weights"):
            tv_model = video_models.r3d_18(weights=video_models.R3D_18_Weights.KINETICS400_V1)
        else:
            tv_model = video_models.r3d_18(pretrained=True)

        tv_dict = tv_model.state_dict()
        model_dict = model.state_dict()
        transferred = 0

        for key, tensor in list(model_dict.items()):
            if "fc" in key:
                continue

            # 1. Direct match
            if key in tv_dict and tv_dict[key].shape == tensor.shape:
                model_dict[key].copy_(tv_dict[key])
                transferred += 1
                continue

            # 2. Mapped names for convblocks to torchvision r3d_18 layers
            tv_key = key
            tv_key = tv_key.replace("convblock1.block.", "layer2.0.").replace("convblock2.block.", "layer3.0.").replace("convblock3.block.", "layer4.0.")
            tv_key = tv_key.replace("convblock1.", "layer2.0.").replace("convblock2.", "layer3.0.").replace("convblock3.", "layer4.0.")
            
            # Map basic block inner conv/bn sublayers
            tv_key = tv_key.replace(".conv1.", ".conv1.0.").replace(".bn1.", ".conv1.1.")
            tv_key = tv_key.replace(".conv2.", ".conv2.0.").replace(".bn2.", ".conv2.1.")

            candidates = [
                tv_key,
                key.replace("convblock1.block.", "layer2.0.").replace("convblock2.block.", "layer3.0.").replace("convblock3.block.", "layer4.0."),
                key.replace("convblock1.", "layer2.0.").replace("convblock2.", "layer3.0.").replace("convblock3.", "layer4.0."),
            ]

            for cand in candidates:
                if cand in tv_dict:
                    tv_tensor = tv_dict[cand]
                    if tv_tensor.shape == tensor.shape:
                        model_dict[key].copy_(tv_tensor)
                        transferred += 1
                        break
                    elif tv_tensor.dim() == tensor.dim():
                        slices = tuple(slice(0, min(s_p, s_tv)) for s_p, s_tv in zip(tensor.shape, tv_tensor.shape))
                        model_dict[key][slices].copy_(tv_tensor[slices])
                        transferred += 1
                        break

        model.load_state_dict(model_dict)
        print(f"[Pretrained Weights] Successfully transferred {transferred} Kinetics-400 tensors (weights + BN buffers) into backbone.")
    except Exception as e:
        print(f"[Pretrained Weights Warning] Could not load Kinetics-400 weights: {e}")


def build_model(model_name, num_classes, cfg):
    m = cfg["model"]
    if model_name == "baseline":
        model = ResNet3DBaseline(num_classes=num_classes, base_channels=m["base_channels"])
    elif model_name == "dmg3d":
        model = DMG3DModel(
            num_classes=num_classes, base_channels=m["base_channels"], tile_size=m["tile_size"],
            ema_alpha=m["ema_alpha"], eps_idle=m["eps_idle"], gamma_init=m["gamma_init"],
            gamma_min=m.get("gamma_min", 0.5), gamma_max=m.get("gamma_max", 4.0),
            local_gate=m.get("local_gate", False), local_window=m.get("local_window", 9),
            tile_activation_threshold=m.get("tile_activation_threshold", 0.1),
            per_block_gates=m.get("per_block_gates", True),
        )
    elif model_name == "dynconv":
        model = DynConv3DModel(num_classes=num_classes, base_channels=m["base_channels"], tile_size=m["tile_size"])
    else:
        raise ValueError(f"Unknown model: {model_name}")

    if m.get("pretrained", True):
        load_pretrained_weights(model)

    return model


def run_epoch(model, loader, optimizer, device, model_name, cfg, train=True,
              epoch_label="", log_every=20, block_flop_weights=None, epoch_num=1):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0
    n_batches = len(loader)
    phase = "train" if train else "val  "
    t_start = time.time()

    # Sparsity loss warmup schedule (Phase 1)
    sparsity_lambda = cfg["model"].get("sparsity_lambda", 0.05)
    warmup_epochs = cfg["train"].get("sparsity_warmup_epochs", 5)
    if epoch_num <= warmup_epochs:
        effective_lambda = sparsity_lambda * (epoch_num / max(1, warmup_epochs))
    else:
        effective_lambda = sparsity_lambda

    with torch.set_grad_enabled(train):
        for batch_idx, (clips, labels) in enumerate(loader):
            clips, labels = clips.to(device), labels.to(device)

            if model_name in GATED_MODELS:
                logits, stats = model(clips, return_stats=True)
                loss = task_loss(logits, labels)
                if stats.get("masks"):
                    sp_loss = torch.stack([m.mean() for m in stats["masks"]]).mean()
                else:
                    sp_loss = torch.tensor(0.0, device=device)
                loss = loss + effective_lambda * sp_loss
            else:
                logits = model(clips)
                loss = task_loss(logits, labels)

            if train:
                optimizer.zero_grad()
                if loss.requires_grad:
                    loss.backward()
                    optimizer.step()

            total_loss += loss.item() * clips.size(0)
            preds = logits.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += clips.size(0)

            if log_every and (batch_idx + 1) % log_every == 0:
                elapsed = time.time() - t_start
                rate = (batch_idx + 1) / elapsed
                eta_sec = (n_batches - batch_idx - 1) / max(rate, 1e-6)
                print(f"  [{epoch_label}{phase}] batch {batch_idx + 1:5d}/{n_batches} "
                      f"loss={total_loss/max(1,total):.4f} acc={correct/max(1,total):.3f} "
                      f"({rate:.2f} batch/s, ETA {eta_sec/60:.1f} min)")

    return total_loss / max(1, total), correct / max(1, total)


def run_full_evaluation(model, loader, device, model_name, classes):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for clips, labels in loader:
            clips = clips.to(device)
            if model_name in GATED_MODELS:
                logits, _ = model(clips, return_stats=True)
            else:
                logits = model(clips)
            all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())
    return compute_classification_metrics(all_labels, all_preds, classes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["baseline", "dmg3d", "dynconv"], required=True)
    parser.add_argument("--config", default="training/config.yaml")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader, classes, fallback = build_dataloaders(cfg)
    num_classes = len(classes)
    print(f"Classes ({num_classes}): {classes}")
    if fallback:
        print(f"NOTE: {fallback} used a leaky clip-level split.")

    model = build_model(args.model, num_classes, cfg).to(device)

    freeze_epochs = cfg["train"].get("freeze_backbone_epochs", 0) if cfg["model"].get("pretrained", True) else 0
    if freeze_epochs > 0:
        print(f"[Two-Stage Training] Stage 1: Freezing backbone for first {freeze_epochs} epochs to calibrate classifier head...")
        for name, p in model.named_parameters():
            if "fc" not in name and "adaptive_gate" not in name:
                p.requires_grad = False
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-3, weight_decay=cfg["train"]["weight_decay"]
        )
        scheduler = None
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["train"]["epochs"], eta_min=1e-6)

    block_flop_weights = None
    if args.model == "dmg3d":
        block_flop_weights = estimate_block_flop_weights(
            base_channels=cfg["model"]["base_channels"], frame_size=cfg["data"]["frame_size"],
            clip_len=cfg["data"]["clip_len"], tile_size=cfg["model"]["tile_size"])
        total = sum(block_flop_weights)
        print(f"DMG-3D per-block FLOP weights (for sparsity loss): "
              f"{[round(w/total,3) for w in block_flop_weights]}")

    max_epochs = cfg["train"]["epochs"]
    patience = cfg["train"].get("patience", None)
    best_val_acc = -1.0
    epochs_without_improvement = 0
    stopped_early = False
    best_epoch = 0

    ckpt_dir = "outputs/checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, f"{args.model}_best.pt")

    log_path = f"outputs/logs/{args.model}_train_log.csv"
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    with open(log_path, "w") as f:
        f.write("epoch,train_loss,train_acc,val_loss,val_acc\n")

    if cfg["train"].get("compile", False) and hasattr(torch, "compile"):
        print("[Optimization] Compiling model with torch.compile()...")
        model = torch.compile(model)

    for epoch in range(1, max_epochs + 1):
        # Unfreeze backbone when entering Stage 2
        if freeze_epochs > 0 and epoch == freeze_epochs + 1:
            print(f"[Two-Stage Training] Stage 2: Unfreezing entire backbone for fine-tuning at lr={cfg['train']['lr']} with Cosine Annealing...")
            for p in model.parameters():
                p.requires_grad = True
            backbone_params = [p for n, p in model.named_parameters() if "fc" not in n]
            head_params = [p for n, p in model.named_parameters() if "fc" in n]
            optimizer = torch.optim.Adam([
                {"params": backbone_params, "lr": cfg["train"]["lr"]},
                {"params": head_params, "lr": cfg["train"]["lr"] * 5}
            ], weight_decay=cfg["train"]["weight_decay"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max_epochs - freeze_epochs, eta_min=1e-6
            )

        ep_label = f"epoch {epoch}/{max_epochs} "
        train_loss, train_acc = run_epoch(model, train_loader, optimizer, device, args.model, cfg,
                                           train=True, epoch_label=ep_label, block_flop_weights=block_flop_weights,
                                           epoch_num=epoch)
        val_loss, val_acc = run_epoch(model, val_loader, optimizer, device, args.model, cfg,
                                       train=False, epoch_label=ep_label, block_flop_weights=block_flop_weights,
                                       epoch_num=epoch)

        if scheduler is not None:
            scheduler.step()

        improved = val_acc > best_val_acc
        print(f"[{args.model}] epoch {epoch:3d}/{max_epochs} train_loss={train_loss:.4f} "
              f"train_acc={train_acc:.3f} val_loss={val_loss:.4f} val_acc={val_acc:.3f}"
              f"{'  * best' if improved else ''}")

        with open(log_path, "a") as f:
            f.write(f"{epoch},{train_loss:.4f},{train_acc:.4f},{val_loss:.4f},{val_acc:.4f}\n")

        if improved:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            torch.save(model.state_dict(), ckpt_path)
        else:
            epochs_without_improvement += 1

        if patience and epochs_without_improvement >= patience:
            print(f"[{args.model}] Early stopping at epoch {epoch}.")
            stopped_early = True
            break

    if not stopped_early:
        print(f"[{args.model}] Completed all {max_epochs} epochs (best val_acc={best_val_acc:.3f} at epoch {best_epoch}).")

    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        print(f"[{args.model}] Reloaded best checkpoint (epoch {best_epoch}) for final test evaluation.")

    metrics = run_full_evaluation(model, test_loader, device, args.model, classes)
    metrics["best_epoch"] = best_epoch
    metrics["stopped_early"] = stopped_early
    metrics["total_epochs_run"] = epoch

    print(f"[{args.model}] FINAL test accuracy={metrics['accuracy']:.4f} f1_macro={metrics['f1_macro']:.4f}")

    with open(f"outputs/logs/{args.model}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    with open(f"outputs/logs/{args.model}_test_result.txt", "w") as f:
        f.write(f"test_acc={metrics['accuracy']:.4f}\ntest_f1_macro={metrics['f1_macro']:.4f}\n")


if __name__ == "__main__":
    main()

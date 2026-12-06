"""
Ponder-cost visualization (named after the DynConv/SACT papers' "ponder
cost maps"): for a real clip, shows which spatial regions DMG-3D's gate
decided were active (computed) vs skipped (background), overlaid on the
actual frame -- the qualitative "does it focus on the animal?" check.

Usage:
    python -m visualization.ponder_maps --video path/to/clip.mp4 --start_frame 0
"""

import os
import sys
import argparse

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.wildlife_dataset import _read_clip, load_classes
from models.dmg3d.dmg3d_model import DMG3DModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--config", default="training/config.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/dmg3d_best.pt")
    parser.add_argument("--out_path", default="outputs/figures/ponder_map.png")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    classes = load_classes(cfg["data"]["splits_dir"])
    m = cfg["model"]
    model = DMG3DModel(
        num_classes=len(classes), base_channels=m["base_channels"], tile_size=m["tile_size"],
        ema_alpha=m["ema_alpha"], eps_idle=m["eps_idle"], gamma_init=m["gamma_init"],
        gamma_min=m.get("gamma_min", 0.5), gamma_max=m.get("gamma_max", 4.0),
        local_gate=m.get("local_gate", False), local_window=m.get("local_window", 9),
        tile_activation_threshold=m.get("tile_activation_threshold", 0.1),
    )
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location="cpu"))
        print(f"Loaded trained weights from {args.checkpoint}")
    else:
        print(f"WARNING: no checkpoint at {args.checkpoint} -- using random-init weights, "
              f"so the mask pattern reflects an UNTRAINED gate, not a learned one.")
    model.eval()

    clip_len, frame_size = cfg["data"]["clip_len"], cfg["data"]["frame_size"]
    clip = _read_clip(args.video, clip_len, frame_size, start_frame=args.start_frame)
    batch = clip.unsqueeze(0)

    with torch.no_grad():
        logits, stats = model(batch, return_stats=True)

    pred_class = classes[logits.argmax(dim=1).item()]
    is_idle = stats["idle_fraction"] > 0.5

    # Middle frame of the clip for the visual (most representative of the whole clip)
    mid_t = clip_len // 2
    frame_rgb = (clip[:, mid_t].permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    axes[0].imshow(frame_rgb)
    axes[0].set_title(f"Input frame (t={mid_t})\nPredicted: {pred_class}")
    axes[0].axis("off")

    if is_idle or not stats["masks"]:
        axes[1].imshow(frame_rgb)
        axes[1].imshow(np.zeros(frame_rgb.shape[:2]), cmap="Reds", alpha=0.0)
        axes[1].set_title("Idle-bypassed: whole clip skipped\n(0 backbone FLOPs)")
        axes[1].axis("off")
    else:
        # Use the first (finest-resolution) mask -- upsample to frame_size
        # for overlay, then sum over channels/time for a single heatmap,
        # matching the "ponder cost map" convention from DynConv/SACT.
        mask = stats["masks"][0][0, 0, mid_t if stats["masks"][0].shape[2] > mid_t else 0]
        mask_np = mask.detach().cpu().numpy()
        mask_resized = cv2.resize(mask_np, (frame_size, frame_size), interpolation=cv2.INTER_NEAREST)

        axes[1].imshow(frame_rgb)
        axes[1].imshow(mask_resized, cmap="jet", alpha=0.45, vmin=0, vmax=1)
        active_pct = mask_np.mean() * 100
        axes[1].set_title(f"DMG-3D active regions ({active_pct:.1f}% of area computed)")
        axes[1].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    plt.savefig(args.out_path, dpi=150)
    print(f"Saved ponder map to {args.out_path}")


if __name__ == "__main__":
    main()

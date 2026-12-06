"""
Localization/detection extension.

DMG-3D's (and DynConv's) gating mask already marks "where the network
thinks something is happening" -- this module turns that mask into actual
bounding boxes via connected-component labeling, so classification comes
with a near-zero-extra-cost localization signal.

This is NOT a trained detector -- it's a post-hoc extraction from the
existing gate, so it inherits whatever spatial precision the gate itself
has learned. Treat it as a genuinely free byproduct, not a substitute for
a purpose-built detection head; report its IoU against ground truth (if
you have box annotations) as a qualitative/quantitative bonus, not the
project's primary metric.

Usage:
    python -m evaluation.localization --video path/to/clip.mp4 --start_frame 0
"""

import os
import sys
import argparse

import cv2
import numpy as np
import torch
import yaml
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.wildlife_dataset import _read_clip, load_classes
from models.dmg3d.dmg3d_model import DMG3DModel


def mask_to_boxes(mask_2d, min_area=4):
    """
    mask_2d: 2D numpy array (H, W) of 0/1 values (a single frame's gate mask).
    Returns a list of (x, y, w, h) boxes, one per connected component,
    dropping components smaller than min_area pixels (noise-sized specks).
    """
    labeled, n_components = ndimage.label(mask_2d > 0.5)
    boxes = []
    for comp_id in range(1, n_components + 1):
        ys, xs = np.where(labeled == comp_id)
        if len(xs) < min_area:
            continue
        x0, x1 = xs.min(), xs.max()
        y0, y1 = ys.min(), ys.max()
        boxes.append((int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)))
    return boxes


def iou(box_a, box_b):
    """Standard IoU between two (x, y, w, h) boxes."""
    ax0, ay0, aw, ah = box_a
    ax1, ay1 = ax0 + aw, ay0 + ah
    bx0, by0, bw, bh = box_b
    bx1, by1 = bx0 + bw, by0 + bh

    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0, ix1 - ix0) * max(0, iy1 - iy0)
    area_a = aw * ah
    area_b = bw * bh
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def extract_localization(model, clip_batch, frame_size, mask_source=0):
    """
    Runs the model, extracts the mask from gating stage `mask_source`
    (0 = first/finest-resolution ConvBlock's mask, matching ponder_maps.py's
    convention), and returns per-frame bounding boxes upsampled back to
    frame_size.

    Returns: list of length T, each entry a list of (x,y,w,h) boxes for
    that frame.
    """
    with torch.no_grad():
        logits, stats = model(clip_batch, return_stats=True)

    if not stats["masks"]:
        # Whole clip was idle-bypassed -- nothing to localize.
        T = clip_batch.shape[2]
        return logits, [[] for _ in range(T)]

    mask = stats["masks"][mask_source][0, 0]  # [T, h, w] for this sample
    T = mask.shape[0]

    boxes_per_frame = []
    for t in range(T):
        m = mask[t].cpu().numpy()
        m_resized = cv2.resize(m, (frame_size, frame_size), interpolation=cv2.INTER_NEAREST)
        boxes_per_frame.append(mask_to_boxes(m_resized))

    return logits, boxes_per_frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--config", default="training/config.yaml")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/dmg3d_best.pt")
    parser.add_argument("--out_path", default="outputs/figures/localization.png")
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
    model.eval()

    clip_len, frame_size = cfg["data"]["clip_len"], cfg["data"]["frame_size"]
    clip = _read_clip(args.video, clip_len, frame_size, start_frame=args.start_frame)
    batch = clip.unsqueeze(0)

    logits, boxes_per_frame = extract_localization(model, batch, frame_size)
    pred_class = classes[logits.argmax(dim=1).item()]

    # Draw boxes on the middle frame for a quick visual check
    mid_t = clip_len // 2
    frame_rgb = (clip[:, mid_t].permute(1, 2, 0).numpy() * 255).astype(np.uint8).copy()
    for (x, y, w, h) in boxes_per_frame[mid_t]:
        cv2.rectangle(frame_rgb, (x, y), (x + w, y + h), (255, 0, 0), 2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(5, 5))
    plt.imshow(frame_rgb)
    plt.title(f"Predicted: {pred_class} | {len(boxes_per_frame[mid_t])} box(es) at t={mid_t}")
    plt.axis("off")
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out_path, dpi=150)
    print(f"Saved localization visualization to {args.out_path}")
    print(f"Boxes per frame: {[len(b) for b in boxes_per_frame]}")


if __name__ == "__main__":
    main()

"""
Plots the motion index S_t and per-frame active-pixel fraction across a
single clip's timeline -- shows how DMG-3D's gating responds as motion
appears/settles within a clip (e.g. an animal walking into frame then
pausing).

Usage:
    python -m visualization.sparsity_over_time --video path/to/clip.mp4 --start_frame 0
"""

import os
import sys
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.wildlife_dataset import _read_clip
from models.dmg3d.motion_engine import MotionHistoryEngine
from models.dmg3d.adaptive_gate import AdaptiveGate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--start_frame", type=int, default=0)
    parser.add_argument("--config", default="training/config.yaml")
    parser.add_argument("--out_path", default="outputs/figures/sparsity_over_time.png")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    clip_len, frame_size = cfg["data"]["clip_len"], cfg["data"]["frame_size"]
    m = cfg["model"]

    clip = _read_clip(args.video, clip_len, frame_size, start_frame=args.start_frame)
    batch = clip.unsqueeze(0)

    engine = MotionHistoryEngine(alpha=m["ema_alpha"])
    gate = AdaptiveGate(num_channels=1, init_gamma=m["gamma_init"],
                        gamma_min=m.get("gamma_min", 0.5), gamma_max=m.get("gamma_max", 4.0),
                        local=m.get("local_gate", False), window_size=m.get("local_window", 9))

    with torch.no_grad():
        R, H = engine(batch)
        mask, theta = gate(H)

    # Per-frame scalars for the timeline plot
    S_per_frame = H.mean(dim=(1, 3, 4))[0].numpy()          # [T]
    active_frac_per_frame = mask.mean(dim=(1, 3, 4))[0].numpy()  # [T]

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    t = list(range(clip_len))

    ax1.plot(t, S_per_frame, color="#e17055", marker="o", label="Motion index (S_t)")
    ax1.axhline(m["eps_idle"], color="#e17055", linestyle="--", alpha=0.6,
                label=f"eps_idle ({m['eps_idle']})")
    ax1.set_xlabel("Frame index within clip")
    ax1.set_ylabel("Motion index (S_t)", color="#e17055")
    ax1.tick_params(axis="y", labelcolor="#e17055")

    ax2 = ax1.twinx()
    ax2.plot(t, active_frac_per_frame * 100, color="#0984e3", marker="s",
              label="Active pixel fraction (%)")
    ax2.set_ylabel("Active pixel fraction (%)", color="#0984e3")
    ax2.tick_params(axis="y", labelcolor="#0984e3")
    ax2.set_ylim(0, 105)

    fig.suptitle(f"Motion & Gating Over Time -- {os.path.basename(args.video)}\n"
                 f"(start_frame={args.start_frame})")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out_path), exist_ok=True)
    plt.savefig(args.out_path, dpi=150)
    print(f"Saved sparsity-over-time plot to {args.out_path}")


if __name__ == "__main__":
    main()

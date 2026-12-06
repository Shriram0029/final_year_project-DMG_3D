"""
Demo dashboard. Upload a wildlife clip, runs baseline / DMG-3D / DynConv
side by side: prediction, the DMG-3D gating mask overlaid on the frame,
extracted bounding boxes from that mask, and an estimated compute-saved
figure.

Usage:
    streamlit run app.py
"""

import os
import sys
import tempfile

import cv2
import numpy as np
import streamlit as st
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from datasets.wildlife_dataset import read_clip_from_video, load_classes
from models.resnet3d_baseline import ResNet3DBaseline
from models.dmg3d.dmg3d_model import DMG3DModel
from models.dynconv_baseline import DynConv3DModel

try:
    from evaluation.localization import mask_to_boxes
except Exception:
    def mask_to_boxes(mask_np, *args, **kwargs):
        return []  # localization module optional for the demo to still run


st.set_page_config(page_title="DMG-3D Demo", layout="wide")


@st.cache_resource
def load_models(config_path="training/config.yaml", checkpoint_dir="outputs/checkpoints"):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    classes = load_classes(cfg["data"]["splits_dir"])
    m = cfg["model"]

    models = {
        "Baseline 3D-CNN": ResNet3DBaseline(num_classes=len(classes), base_channels=m["base_channels"]),
        "DMG-3D": DMG3DModel(
            num_classes=len(classes), base_channels=m["base_channels"], tile_size=m["tile_size"],
            ema_alpha=m["ema_alpha"], eps_idle=m["eps_idle"], gamma_init=m["gamma_init"],
            gamma_min=m.get("gamma_min", 0.5), gamma_max=m.get("gamma_max", 4.0),
            local_gate=m.get("local_gate", False), local_window=m.get("local_window", 9),
            tile_activation_threshold=m.get("tile_activation_threshold", 0.1),
        ),
        "DynConv-3D": DynConv3DModel(
            num_classes=len(classes), base_channels=m["base_channels"], tile_size=m["tile_size"]),
    }

    ckpt_names = {"Baseline 3D-CNN": "baseline", "DMG-3D": "dmg3d", "DynConv-3D": "dynconv"}
    loaded_flags = {}
    for label, model in models.items():
        ckpt_path = os.path.join(checkpoint_dir, f"{ckpt_names[label]}_best.pt")
        if os.path.exists(ckpt_path):
            model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
            loaded_flags[label] = True
        else:
            loaded_flags[label] = False
        model.eval()

    return models, classes, cfg, loaded_flags


def main():
    st.title("DMG-3D vs. Baseline vs. DynConv -- Wildlife Video Demo")
    st.caption(
        "Upload a camera-trap clip. Runs all three models, shows the "
        "predicted species, DMG-3D's gating mask overlaid on the frame, "
        "extracted bounding boxes from that mask, and an estimated "
        "compute-saved figure."
    )

    models, classes, cfg, loaded_flags = load_models()

    missing = [k for k, v in loaded_flags.items() if not v]
    if missing:
        st.warning(
            f"No trained checkpoint found for: {', '.join(missing)}. "
            f"Predictions from those models will reflect an UNTRAINED "
            f"network -- run `python -m training.train --model <name>` "
            f"for each model first for meaningful results."
        )

    uploaded = st.file_uploader("Upload a video clip", type=["mp4", "avi", "mov", "mkv", "MOV"])
    start_frame = st.number_input("Start frame", min_value=0, value=0, step=1)

    if uploaded is None:
        st.info("Upload a clip to run the demo.")
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded.name)[1]) as tmp:
        tmp.write(uploaded.read())
        video_path = tmp.name

    clip_len, frame_size = cfg["data"]["clip_len"], cfg["data"]["frame_size"]
    # Ad-hoc read: decode directly from the uploaded file -- it was never
    # part of the cached training set, so there's nothing to look up in
    # the cache (see datasets/wildlife_dataset.py's module docstring for
    # why these are two separate functions).
    clip = read_clip_from_video(video_path, clip_len, frame_size, start_frame=int(start_frame))
    batch = clip.unsqueeze(0)

    mid_t = clip_len // 2
    frame_rgb = (clip[:, mid_t].permute(1, 2, 0).numpy() * 255).astype(np.uint8)

    st.subheader("Input frame")
    st.image(frame_rgb, width=300)

    st.subheader("Predictions")
    cols = st.columns(3)
    results = {}
    for col, (label, model) in zip(cols, models.items()):
        with torch.no_grad():
            if label == "Baseline 3D-CNN":
                logits = model(batch)
                stats = None
            else:
                logits, stats = model(batch, return_stats=True)
        pred = classes[logits.argmax(dim=1).item()]
        conf = torch.softmax(logits, dim=1).max().item()
        results[label] = (pred, conf, stats)
        with col:
            st.metric(label, pred, f"{conf*100:.1f}% confidence")

    st.subheader("DMG-3D: where it chose to compute")
    dmg_stats = results["DMG-3D"][2]
    box_col, savings_col = st.columns([2, 1])

    with box_col:
        if dmg_stats["idle_fraction"] > 0.5 or not dmg_stats["masks"]:
            st.image(frame_rgb, width=400, caption="Idle-bypassed: whole clip skipped (0 backbone FLOPs)")
        else:
            mask = dmg_stats["masks"][0][0, 0, mid_t if dmg_stats["masks"][0].shape[2] > mid_t else 0]
            mask_np = mask.detach().cpu().numpy()
            mask_resized = cv2.resize(mask_np, (frame_size, frame_size), interpolation=cv2.INTER_NEAREST)

            heat = (mask_resized * 255).astype(np.uint8)
            heat_color = cv2.cvtColor(cv2.applyColorMap(heat, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
            blended = cv2.addWeighted(frame_rgb.copy(), 0.6, heat_color, 0.4, 0)

            boxes = mask_to_boxes(mask_resized)
            for (x, y, w, h) in boxes:
                cv2.rectangle(blended, (x, y), (x + w, y + h), (255, 255, 255), 2)

            st.image(blended, width=400,
                     caption=f"{mask_np.mean()*100:.1f}% of area computed, {len(boxes)} region(s) detected")

    with savings_col:
        active_fracs = dmg_stats["tile_stats"]
        if active_fracs:
            avg_active = sum(s["active_fraction"] for s in active_fracs) / len(active_fracs)
            st.metric("Estimated compute saved", f"{(1-avg_active)*100:.1f}%",
                      help="Averaged active-tile fraction across DMG-3D's 3 conv blocks, "
                           "relative to a fully-dense pass. Theoretical estimate, not a "
                           "live hardware measurement.")
            for i, s in enumerate(active_fracs):
                st.progress(s["active_fraction"], text=f"ConvBlock{i+1}: {s['active_fraction']*100:.0f}% active")
        else:
            st.metric("Estimated compute saved", "100%", help="Whole clip idle-bypassed.")

    os.unlink(video_path)


if __name__ == "__main__":
    main()

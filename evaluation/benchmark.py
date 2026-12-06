"""
Benchmark all models: FLOPs, real measured latency/FPS, VRAM, GPU
utilization/power (NVML), and sparsity stats.

METHODOLOGY NOTE on power/utilization numbers: the default workload here
(batch_size=1, n_iters=30) is intentionally heavier than earlier versions
of this script (which used n_iters=10) -- a very short burst at low
utilization produces power/util readings dominated by GPU idle-power and
sampling noise, not the actual computational difference between models.
If you still see near-identical power draw across models (e.g. all within
~2% of each other) with low gpu_util_pct (single digits), that is a sign
the workload is STILL too light to separate them meaningfully -- increase
--batch_size and/or --n_iters until gpu_util_pct climbs into at least the
20-30%+ range before trusting power comparisons.

Usage:
    python -m evaluation.benchmark --config training/config.yaml --n_clips 20
    python -m evaluation.benchmark --batch_size 8 --n_iters 50   # heavier, more reliable power readings
"""

import os
import sys
import argparse
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datasets.wildlife_dataset import load_classes, WildlifeClipDataset
from models.resnet3d_baseline import ResNet3DBaseline
from models.dmg3d.dmg3d_model import DMG3DModel
from models.dynconv_baseline import DynConv3DModel
from evaluation.metrics import GPUMonitor

try:
    from thop import profile as thop_profile
    THOP_AVAILABLE = True
except ImportError:
    THOP_AVAILABLE = False

GATED_MODELS = ("dmg3d", "dynconv")


def measure_latency_and_gpu(model, sample_batch, n_warmup=5, n_iters=30, device="cpu"):
    model.eval()
    sample_batch = sample_batch.to(device)
    monitor = GPUMonitor()

    with torch.inference_mode():
        for _ in range(n_warmup):
            model(sample_batch)
        if device == "cuda":
            torch.cuda.synchronize()

        monitor.start()
        t0 = time.time()
        for _ in range(n_iters):
            model(sample_batch)
            monitor.sample()
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = time.time() - t0

    gpu_stats = monitor.stop()
    per_iter_ms = (elapsed / n_iters) * 1000
    fps = sample_batch.shape[0] / (elapsed / n_iters)
    return per_iter_ms, fps, gpu_stats


def measure_peak_memory(model, sample_batch, device):
    model.eval()
    sample_batch = sample_batch.to(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            model(sample_batch)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / (1024 ** 2)
    return None


def collect_sparsity_stats(model, loader, device, model_name, max_batches=10):
    model.eval()
    idle_fractions, tile_fracs_per_block = [], [[], [], []]
    with torch.no_grad():
        for i, (clips, _) in enumerate(loader):
            if i >= max_batches:
                break
            clips = clips.to(device)
            _, stats = model(clips, return_stats=True)
            idle_fractions.append(stats.get("idle_fraction", 0.0))
            for b, s in enumerate(stats["tile_stats"]):
                tile_fracs_per_block[b].append(s["active_fraction"])
    avg_idle = sum(idle_fractions) / max(1, len(idle_fractions))
    avg_tile_fracs = [sum(f) / max(1, len(f)) if f else None for f in tile_fracs_per_block]
    return avg_idle, avg_tile_fracs


def build_all_models(num_classes, cfg, device):
    m = cfg["model"]
    models = {
        "baseline": ResNet3DBaseline(num_classes=num_classes, base_channels=m["base_channels"]),
        "dmg3d": DMG3DModel(
            num_classes=num_classes, base_channels=m["base_channels"], tile_size=m["tile_size"],
            ema_alpha=m["ema_alpha"], eps_idle=m["eps_idle"], gamma_init=m["gamma_init"],
            gamma_min=m.get("gamma_min", 0.5), gamma_max=m.get("gamma_max", 4.0),
            local_gate=m.get("local_gate", False), local_window=m.get("local_window", 9),
            tile_activation_threshold=m.get("tile_activation_threshold", 0.1),
            per_block_gates=m.get("per_block_gates", True),
        ),
        "dynconv": DynConv3DModel(num_classes=num_classes, base_channels=m["base_channels"], tile_size=m["tile_size"]),
    }
    return {name: model.to(device) for name, model in models.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="training/config.yaml")
    parser.add_argument("--n_clips", type=int, default=20)
    parser.add_argument("--checkpoint_dir", default="outputs/checkpoints")
    parser.add_argument("--batch_size", type=int, default=1,
                         help="Benchmark batch size. Raise this for more reliable "
                              "power/GPU-utilization readings (see module docstring).")
    parser.add_argument("--n_iters", type=int, default=30,
                         help="Timed iterations per model. Raise for more reliable "
                              "power/GPU-utilization readings.")
    parser.add_argument("--models", nargs="+", default=None,
                         help="Specific models to benchmark (e.g. --models baseline dmg3d). Default: all.")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Benchmarking on device: {device} (batch_size={args.batch_size}, n_iters={args.n_iters})")
    if device == "cpu":
        print("NOTE: VRAM/GPU-utilization/power numbers are only meaningful on a CUDA device.")

    classes = load_classes(cfg["data"]["splits_dir"])
    num_classes = len(classes)
    models = build_all_models(num_classes, cfg, device)
    if args.models:
        models = {k: v for k, v in models.items() if k in args.models}

    for name, model in models.items():
        ckpt_path = os.path.join(args.checkpoint_dir, f"{name}_best.pt")
        if os.path.exists(ckpt_path):
            try:
                model.load_state_dict(torch.load(ckpt_path, map_location=device))
                print(f"Loaded trained weights for {name} from {ckpt_path}")
            except Exception as e:
                print(f"Warning: Could not load checkpoint for {name} ({e}) -- using random init.")
        else:
            print(f"No checkpoint found for {name} at {ckpt_path} -- using random init.")

    clip_len, frame_size = cfg["data"]["clip_len"], cfg["data"]["frame_size"]
    test_ds = WildlifeClipDataset(
        os.path.join(cfg["data"]["splits_dir"], "test.txt"), classes=classes,
        clip_len=clip_len, frame_size=frame_size)
    from torch.utils.data import DataLoader
    test_loader_bench = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    try:
        sample_batch, _ = next(iter(test_loader_bench))
        sample_batch = sample_batch.to(device)
    except Exception:
        sample_batch = torch.randn(args.batch_size, 3, clip_len, frame_size, frame_size).to(device)

    results = {}

    if THOP_AVAILABLE:
        macs, params = thop_profile(models["baseline"], inputs=(sample_batch[:1],), verbose=False)
        results["baseline_gflops"] = macs / 1e9
        results["baseline_params_m"] = params / 1e6
    else:
        results["baseline_gflops"] = None
        results["baseline_params_m"] = sum(p.numel() for p in models["baseline"].parameters()) / 1e6

    for name, model in models.items():
        lat_ms, fps, gpu_stats = measure_latency_and_gpu(model, sample_batch, n_iters=args.n_iters, device=device)
        results[f"{name}_latency_ms"] = lat_ms
        results[f"{name}_fps"] = fps
        results[f"{name}_vram_mb"] = measure_peak_memory(model, sample_batch, device)
        results[f"{name}_params_m"] = sum(p.numel() for p in model.parameters()) / 1e6
        results[f"{name}_gpu_available"] = gpu_stats["available"]
        results[f"{name}_gpu_util_pct"] = gpu_stats["avg_utilization_pct"]
        results[f"{name}_gpu_power_w"] = gpu_stats["avg_power_w"]
        results[f"{name}_gpu_peak_power_w"] = gpu_stats["peak_power_w"]

        if gpu_stats["available"] and gpu_stats["avg_utilization_pct"] is not None and gpu_stats["avg_utilization_pct"] < 15:
            print(f"  WARNING: {name} GPU utilization only {gpu_stats['avg_utilization_pct']:.0f}% during "
                  f"benchmarking -- power/util numbers for this model are likely dominated by idle draw, "
                  f"not real compute. Re-run with --batch_size 8 or higher for a trustworthy comparison.")

        if name in GATED_MODELS:
            test_ds = WildlifeClipDataset(
                os.path.join(cfg["data"]["splits_dir"], "test.txt"), classes=classes,
                clip_len=clip_len, frame_size=frame_size)
            from torch.utils.data import DataLoader
            test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
            avg_idle, avg_tile_fracs = collect_sparsity_stats(
                model, test_loader, device, name, max_batches=min(args.n_clips, len(test_ds)))
            results[f"{name}_idle_fraction"] = avg_idle
            results[f"{name}_avg_active_fraction_per_block"] = avg_tile_fracs

            if results["baseline_gflops"] and all(f is not None for f in avg_tile_fracs):
                avg_frac = sum(avg_tile_fracs) / len(avg_tile_fracs)
                non_idle_frac = 1 - avg_idle
                results[f"{name}_approx_gflops"] = results["baseline_gflops"] * avg_frac * non_idle_frac

    print("\n=== Benchmark Results ===")
    for k, v in results.items():
        print(f"  {k}: {v}")

    os.makedirs("outputs/logs", exist_ok=True)
    with open("outputs/logs/benchmark_results.yaml", "w") as f:
        yaml.safe_dump(results, f)
    print("\nSaved to outputs/logs/benchmark_results.yaml")
    return results


if __name__ == "__main__":
    main()

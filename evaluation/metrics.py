"""
Comprehensive evaluation metrics.

Two independent pieces:

1. Classification metrics (compute_classification_metrics) -- accuracy,
   macro/weighted precision/recall/F1, per-class breakdown, confusion
   matrix. Pure sklearn, no GPU/hardware dependency.

2. GPU hardware monitoring (GPUMonitor) -- samples utilization.gpu and
   power.draw via NVML (nvidia-ml-py's `pynvml` bindings) DURING a timed
   inference loop, so the numbers reflect actual load under the benchmark,
   not an idle reading. Gracefully degrades to None values (with a clear
   one-time warning) on machines with no NVIDIA GPU or without the
   `nvidia-ml-py` package installed -- this must never crash a benchmark
   run just because hardware monitoring isn't available.
"""

import warnings

import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)


def compute_classification_metrics(y_true, y_pred, class_names):
    """
    y_true, y_pred: 1D array-like of integer class indices.
    class_names: ordered list of class name strings (index == class id).

    Returns a dict:
        accuracy: float
        precision_macro / recall_macro / f1_macro: float
        precision_weighted / recall_weighted / f1_weighted: float
        per_class: {class_name: {precision, recall, f1, support}}
        confusion_matrix: 2D list (rows=true, cols=pred), ordered by class_names
        class_names: the class_names list (kept alongside the matrix for plotting)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(class_names)))

    accuracy = accuracy_score(y_true, y_pred)

    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0)
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="weighted", zero_division=0)

    p_per, r_per, f1_per, support_per = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)

    per_class = {}
    for i, name in enumerate(class_names):
        per_class[name] = {
            "precision": float(p_per[i]),
            "recall": float(r_per[i]),
            "f1": float(f1_per[i]),
            "support": int(support_per[i]),
        }

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": float(accuracy),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "class_names": list(class_names),
    }


class GPUMonitor:
    """
    Samples NVIDIA GPU utilization (%) and power draw (W) via NVML during
    a benchmark loop.

    Usage:
        mon = GPUMonitor(device_index=0)
        mon.start()
        ... run your timed inference loop ...
        stats = mon.stop()
        # stats = {"available": True, "avg_utilization_pct": .., "avg_power_w": ..,
        #          "peak_power_w": .., "n_samples": ..}

    If NVML/pynvml isn't available or there's no NVIDIA GPU, `available`
    is False and the numeric fields are None -- callers should check
    `available` before using the numbers, never assume they're populated.
    """

    _warned_unavailable = False

    def __init__(self, device_index=0):
        self.device_index = device_index
        self._handle = None
        self._samples_util = []
        self._samples_power = []
        self._pynvml = None
        self._sampling = False

        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
            self._pynvml = pynvml
        except Exception as e:
            if not GPUMonitor._warned_unavailable:
                warnings.warn(
                    f"GPU monitoring unavailable ({type(e).__name__}: {e}). "
                    f"Install 'nvidia-ml-py' (pip install nvidia-ml-py) on a "
                    f"machine with an NVIDIA GPU to enable utilization/power "
                    f"metrics. Continuing without them.",
                    stacklevel=2,
                )
                GPUMonitor._warned_unavailable = True
            self._handle = None

    @property
    def is_available(self):
        return self._handle is not None

    def sample(self):
        """Take one reading. Call this repeatedly inside your timed loop
        (e.g. once per inference iteration) for a representative average."""
        if not self.is_available:
            return
        try:
            util = self._pynvml.nvmlDeviceGetUtilizationRates(self._handle)
            power_mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
            self._samples_util.append(util.gpu)
            self._samples_power.append(power_mw / 1000.0)  # mW -> W
        except Exception:
            pass  # a single failed sample shouldn't abort the benchmark

    def start(self):
        self._samples_util = []
        self._samples_power = []
        self._sampling = True

    def stop(self):
        self._sampling = False
        if not self.is_available or not self._samples_util:
            return {
                "available": False,
                "avg_utilization_pct": None,
                "avg_power_w": None,
                "peak_power_w": None,
                "n_samples": 0,
            }
        return {
            "available": True,
            "avg_utilization_pct": float(np.mean(self._samples_util)),
            "avg_power_w": float(np.mean(self._samples_power)),
            "peak_power_w": float(np.max(self._samples_power)),
            "n_samples": len(self._samples_util),
        }

    def shutdown(self):
        """Call once at the very end of the process (not per-benchmark) to
        release the NVML handle cleanly. Safe to skip -- NVML cleans up on
        process exit regardless."""
        if self._pynvml is not None:
            try:
                self._pynvml.nvmlShutdown()
            except Exception:
                pass


if __name__ == "__main__":
    # Quick sanity check with synthetic labels/predictions
    y_true = [0, 0, 1, 1, 2, 2, 2]
    y_pred = [0, 1, 1, 1, 2, 2, 0]
    classes = ["fox", "jackal", "raven"]

    m = compute_classification_metrics(y_true, y_pred, classes)
    print("accuracy:", m["accuracy"])
    print("f1_macro:", m["f1_macro"])
    print("per_class:", m["per_class"])
    print("confusion_matrix:", m["confusion_matrix"])

    mon = GPUMonitor()
    print("\nGPU monitor available:", mon.is_available)
    mon.start()
    for _ in range(3):
        mon.sample()
    print("GPU stats:", mon.stop())

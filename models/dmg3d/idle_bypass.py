"""
Global Scene Idle Bypass.

    S_t = (1 / (H*W)) * sum(H_t)
    if S_t < eps_idle: skip the entire backbone pass, return cached/idle state.

Because eps_idle needs to be picked relative to the actual motion-history
scale of your footage, `calibrate()` gives you a quick way to set it from a
sample of known-idle clips rather than guessing a number.
"""

import torch
import torch.nn as nn


class IdleBypass(nn.Module):
    def __init__(self, eps_idle=0.02, idle_logits=None, num_classes=4):
        super().__init__()
        self.eps_idle = eps_idle
        # A learned/fixed fallback logit vector to return for idle clips
        # (e.g. weighted toward a "no animal / background" class if you add
        # one, or toward the least-harmful default prediction).
        if idle_logits is None:
            idle_logits = torch.zeros(num_classes)
        self.register_buffer("idle_logits", idle_logits)

    def global_motion_index(self, H):
        # H: [B, 1, T, Hh, Ww] -> per-clip scalar S_t averaged over the clip
        return H.mean(dim=(1, 2, 3, 4))  # [B]

    def forward(self, H):
        """
        Returns:
            is_idle: bool tensor [B] -- True where the whole clip can bypass
                     the backbone entirely
            S: the raw motion index per clip, for logging/calibration
        """
        S = self.global_motion_index(H)
        is_idle = S < self.eps_idle
        return is_idle, S

    @staticmethod
    def calibrate(motion_indices, percentile=95):
        """
        Suggests an eps_idle threshold from a batch of S values computed on
        clips YOU have manually confirmed are genuinely idle/background-only.
        Uses the given percentile of those values (95th by default) so a few
        outlier-noisy idle clips don't blow the threshold up.
        """
        import numpy as np
        arr = np.asarray([float(x) for x in motion_indices])
        return float(np.percentile(arr, percentile))


if __name__ == "__main__":
    bypass = IdleBypass(eps_idle=0.02, num_classes=4)
    H_active = torch.rand(2, 1, 16, 112, 112) * 0.1  # clearly active
    H_idle = torch.rand(2, 1, 16, 112, 112) * 0.001  # near-static
    for name, H in [("active", H_active), ("idle", H_idle)]:
        is_idle, S = bypass(H)
        print(name, "S:", S.tolist(), "is_idle:", is_idle.tolist())

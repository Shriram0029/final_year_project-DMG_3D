import torch
import torch.nn as nn
from models.resnet3d_baseline import BasicBlock3D
from models.dmg3d.motion_engine import MotionHistoryEngine
from models.dmg3d.adaptive_gate import AdaptiveGate
from models.dmg3d.sparse_conv import TiledSparseConv3D, downsample_mask
from models.dmg3d.idle_bypass import IdleBypass

class DMG3DModel(nn.Module):
    def __init__(self, num_classes=4, in_channels=3, base_channels=32, tile_size=8,
                 ema_alpha=0.9, eps_idle=0.02, gamma_init=0.8, gamma_min=0.6, gamma_max=2.5,
                 local_gate=False, local_window=9, tile_activation_threshold=0.05,
                 per_block_gates=True):
        """
        per_block_gates: ROOT-CAUSE FIX for weak GFLOPs reduction in deeper
            blocks. Max-pool mask propagation alone is monotonically
            dilating (verified: a random mask at 54% density reaches ~95%
            after one pool, 100% after two -- purely from the pooling math,
            independent of training). With per_block_gates=True, each
            block ANDs the propagated (pooled) mask with a FRESH threshold
            computed on the motion signal downsampled to that block's own
            resolution -- this can only keep or REMOVE active area, never
            add it, giving blocks 2/3 real independent sparsifying power
            instead of just inheriting block 1's inflated mask. Costs 2
            extra small gamma parameters (one per extra block) -- still
            effectively parameter-free. Set False to reproduce the
            original spec-faithful pure-pooling behavior.
        """
        super().__init__()
        c = base_channels
        self.per_block_gates = per_block_gates
        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c, kernel_size=(3,7,7), stride=(1,2,2), padding=(1,3,3), bias=False),
            nn.BatchNorm3d(c), nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1,3,3), stride=(1,2,2), padding=(0,1,1)))
        self.motion_engine = MotionHistoryEngine(alpha=ema_alpha)
        gate_mode = "local" if local_gate else "global"
        self.adaptive_gate = AdaptiveGate(num_channels=c, init_gamma=gamma_init, gamma_min=gamma_min,
                                           gamma_max=gamma_max, mode=gate_mode, local_window=local_window)
        if per_block_gates:
            # Independent gates for blocks 2 and 3, each with their OWN
            # learnable gamma -- deeper blocks can learn a different
            # (often stricter) sensitivity than block 1.
            self.adaptive_gate2 = AdaptiveGate(num_channels=c*2, init_gamma=gamma_init, gamma_min=gamma_min,
                                                gamma_max=gamma_max, mode=gate_mode, local_window=local_window)
            self.adaptive_gate3 = AdaptiveGate(num_channels=c*4, init_gamma=gamma_init, gamma_min=gamma_min,
                                                gamma_max=gamma_max, mode=gate_mode, local_window=local_window)
        self.idle_bypass = IdleBypass(eps_idle=eps_idle, num_classes=num_classes)
        self.convblock1 = TiledSparseConv3D(BasicBlock3D(c, c*2, stride=2), tile_size=tile_size, tile_activation_threshold=tile_activation_threshold)
        self.convblock2 = TiledSparseConv3D(BasicBlock3D(c*2, c*4, stride=2), tile_size=max(2, tile_size//2), tile_activation_threshold=tile_activation_threshold)
        self.convblock3 = TiledSparseConv3D(BasicBlock3D(c*4, c*8, stride=2), tile_size=max(1, tile_size//4), tile_activation_threshold=tile_activation_threshold)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(c*8, num_classes)

    def _regate(self, H_active, propagated_mask, target_size, gate_module):
        """AND the propagated (pooled, dilated) mask with a fresh
        threshold computed at this block's own resolution, preserving
        a 1-tile morphological context margin for receptive field continuity."""
        H_resized = torch.nn.functional.interpolate(H_active, size=target_size, mode="nearest")
        fresh_mask, _ = gate_module(H_resized)
        if target_size[-1] >= 4:
            fresh_mask_dilated = torch.nn.functional.max_pool3d(
                fresh_mask, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1)
            )
        else:
            fresh_mask_dilated = fresh_mask
        return propagated_mask * fresh_mask_dilated

    def forward(self, clip, return_stats=False):
        B = clip.shape[0]; device = clip.device
        _, H_t = self.motion_engine(clip)
        is_idle, S = self.idle_bypass(H_t)
        logits = torch.zeros(B, self.fc.out_features, device=device)
        stats = {"idle_fraction": float(is_idle.float().mean().item()), "motion_index": S.detach().cpu().tolist(),
                 "tile_stats": [], "masks": []}
        active_idx = (~is_idle).nonzero(as_tuple=True)[0]
        if active_idx.numel() == 0:
            logits[:] = self.idle_bypass.idle_logits
            return (logits, stats) if return_stats else logits
        x_active = clip.index_select(0, active_idx)
        H_active = H_t.index_select(0, active_idx)
        x = self.stem(x_active)
        mask = torch.nn.functional.interpolate(H_active, size=x.shape[2:], mode="nearest")
        mask, _ = self.adaptive_gate(mask)
        x, s1 = self.convblock1(x, mask)

        mask2 = downsample_mask(mask, kernel_size=2)
        if self.per_block_gates:
            mask2 = self._regate(H_active, mask2, mask2.shape[2:], self.adaptive_gate2)
        x, s2 = self.convblock2(x, mask2)

        mask3 = downsample_mask(mask2, kernel_size=2)
        if self.per_block_gates:
            mask3 = self._regate(H_active, mask3, mask3.shape[2:], self.adaptive_gate3)
        x, s3 = self.convblock3(x, mask3)

        # Mask-Normalized Global Average Pooling (prevents zero-dilution of feature vectors)
        if mask3.shape[2:] != x.shape[2:]:
            m_weight = torch.nn.functional.interpolate(mask3, size=x.shape[2:], mode="nearest")
        else:
            m_weight = mask3
        active_count = m_weight.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
        x = (x.sum(dim=(2, 3, 4), keepdim=True) / active_count).flatten(1)

        x = self.dropout(x)
        active_logits = self.fc(x)
        logits.index_copy_(0, active_idx, active_logits)
        logits[is_idle] = self.idle_bypass.idle_logits
        stats["tile_stats"] = [s1, s2, s3]
        stats["masks"] = [mask, mask2, mask3]
        return (logits, stats) if return_stats else logits

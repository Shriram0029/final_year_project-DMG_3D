"""
DynConv-3D: a learned spatial-gating baseline, adapted from DynConv
(Verelst & Tuytelaars, "Dynamic Convolutions: Exploiting Spatial Sparsity
for Faster Inference", CVPR 2020) to 3D video clips.

Key differences from DMG-3D (the whole point of this baseline):
    - The gating mask here is LEARNED by a small conv "mask unit" trained
      end-to-end (Gumbel-Softmax style, simplified to a plain sigmoid +
      straight-through threshold here since we don't need temperature
      annealing for a single-clip decision), NOT derived from motion
      statistics.
    - No motion engine, no EMA memory, no idle-bypass -- DynConv has no
      concept of "temporal change", only "which pixels does the network
      itself decide are worth computing on" for THIS frame's features.
    - Uses the same TiledSparseConv3D realization layer as DMG-3D, so the
      compute-saving mechanism is identical between the two models and any
      difference in FLOPs/latency/accuracy is attributable to the GATING
      STRATEGY, not the sparse-execution machinery.

This lets DMG-3D be benchmarked against something from the literature,
not just a hand-built dense baseline.
"""

import torch
import torch.nn as nn

from models.resnet3d_baseline import BasicBlock3D
from models.dmg3d.sparse_conv import TiledSparseConv3D, downsample_mask
from models.dmg3d.adaptive_gate import _STEStep

ste_step = _STEStep.apply


class MaskUnit(nn.Module):
    """Small learned gating network (DynConv's 'mask unit'): a single 1x1x1
    conv predicting a per-pixel soft gating logit from the current feature
    map, converted to a hard binary mask via the same STE trick."""

    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, 1, kernel_size=1)
        # Initialize with positive bias so all gates start fully OPEN (active),
        # matching Verelst & Tuytelaars (CVPR 2020) and avoiding premature gate collapse
        nn.init.constant_(self.conv.bias, 1.5)
        nn.init.kaiming_normal_(self.conv.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        logit = torch.clamp(self.conv(x), min=-2.0, max=2.0)
        mask = ste_step(logit)
        return mask


class DynConv3DModel(nn.Module):
    """
    Same backbone shape as ResNet3DBaseline / DMG3DModel (stem + 3
    ConvBlocks + pool + FC) so all three models are directly comparable,
    with learned per-block MaskUnits.
    """

    def __init__(self, num_classes=4, in_channels=3, base_channels=32, tile_size=8, tile_activation_threshold=0.05):
        super().__init__()
        c = base_channels

        self.stem = nn.Sequential(
            nn.Conv3d(in_channels, c, kernel_size=(3, 7, 7),
                      stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
            nn.BatchNorm3d(c),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1)),
        )

        self.mask_unit1 = MaskUnit(c)
        self.convblock1 = TiledSparseConv3D(BasicBlock3D(c, c * 2, stride=2), tile_size=tile_size, tile_activation_threshold=tile_activation_threshold)

        self.mask_unit2 = MaskUnit(c * 2)
        self.convblock2 = TiledSparseConv3D(BasicBlock3D(c * 2, c * 4, stride=2), tile_size=max(2, tile_size // 2), tile_activation_threshold=tile_activation_threshold)

        self.mask_unit3 = MaskUnit(c * 4)
        self.convblock3 = TiledSparseConv3D(BasicBlock3D(c * 4, c * 8, stride=2), tile_size=max(1, tile_size // 4), tile_activation_threshold=tile_activation_threshold)

        self.dropout = nn.Dropout(p=0.5)
        self.fc = nn.Linear(c * 8, num_classes)

    def forward(self, clip, return_stats=False):
        x = self.stem(clip)

        mask1 = self.mask_unit1(x)
        x, s1 = self.convblock1(x, mask1)

        mask2 = self.mask_unit2(x)
        x, s2 = self.convblock2(x, mask2)

        mask3 = self.mask_unit3(x)
        x, s3 = self.convblock3(x, mask3)

        # Mask-Normalized Pooling to prevent zero-dilution of features
        if mask3.shape[2:] != x.shape[2:]:
            m_weight = torch.nn.functional.interpolate(mask3, size=x.shape[2:], mode="nearest")
        else:
            m_weight = mask3
        active_count = m_weight.sum(dim=(2, 3, 4), keepdim=True).clamp(min=1.0)
        x = (x.sum(dim=(2, 3, 4), keepdim=True) / active_count).flatten(1)

        x = self.dropout(x)
        logits = self.fc(x)

        if return_stats:
            stats = {
                "idle_fraction": 0.0,
                "tile_stats": [s1, s2, s3],
                "masks": [mask1, mask2, mask3],
            }
            return logits, stats
        return logits


if __name__ == "__main__":
    model = DynConv3DModel(num_classes=4, base_channels=16, tile_size=8)
    dummy = torch.rand(2, 3, 16, 112, 112)
    out, stats = model(dummy, return_stats=True)
    print("DynConv-3D output shape:", out.shape)
    print("tile_stats:", stats["tile_stats"])

    # Gradient check -- mask unit weights must receive gradients
    loss = torch.nn.functional.cross_entropy(out, torch.tensor([0, 1]))
    loss.backward()
    print("mask_unit1 conv grad is not None:", model.mask_unit1.conv.weight.grad is not None)

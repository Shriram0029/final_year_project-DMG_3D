"""Losses shared by the training script."""

import torch
import torch.nn.functional as F


def task_loss(logits, labels, label_smoothing=0.1):
    return F.cross_entropy(logits, labels, label_smoothing=label_smoothing)


def sparsity_loss(tile_stats, target_active_fraction=0.3):
    """MONITORING ONLY -- not differentiable (stats are plain floats)."""
    if not tile_stats:
        return torch.tensor(0.0)
    fracs = torch.tensor([s["active_fraction"] for s in tile_stats])
    return (fracs.mean() - target_active_fraction) ** 2


def sparsity_loss_from_masks(masks, target_active_fraction=0.3):
    """TRAINABLE version -- operates on real mask tensors so gradients
    reach gamma. Treats all blocks EQUALLY (unweighted mean) -- see
    sparsity_loss_weighted() below for why that's not ideal once you care
    about actual GFLOPs/power, not just an abstract average sparsity."""
    if not masks:
        return torch.tensor(0.0)
    frac = torch.stack([m.mean() for m in masks]).mean()
    return (frac - target_active_fraction) ** 2


def sparsity_loss_weighted(masks, block_flop_weights, target_active_fraction=0.3,
                            per_block_targets=None):
    """
    FLOP-aware sparsity loss. An unweighted average (sparsity_loss_from_masks)
    lets the optimizer "cheat" by making the CHEAPEST block to sparsify
    very sparse (typically block 1 -- most localized motion signal) while
    leaving expensive deeper blocks (more channels = more FLOPs per active
    tile) almost fully dense, since the average still looks fine. This
    directly explains a real observed result: block1 at 54% active, blocks
    2/3 at 97-100% active, despite a seemingly reasonable overall average.

    block_flop_weights: relative FLOP cost of each block (e.g. proportional
        to channels^2 -- a block with 4x the channels of another costs
        roughly 4x the FLOPs per active tile). Get real weights from
        evaluation/benchmark.py's per-block GFLOPs breakdown, or estimate
        from channel counts if you haven't measured it directly.
    per_block_targets: optional list of target active fractions, one per
        block (overrides target_active_fraction for blocks where you want
        a stricter or looser target than the others -- e.g. push block 3
        harder than block 1 since it's the most expensive).
    """
    if not masks:
        return torch.tensor(0.0)

    fracs = torch.stack([m.mean() for m in masks])

    weights = torch.tensor(block_flop_weights, dtype=torch.float32, device=fracs.device)
    weights = weights / weights.sum()  # normalize to sum to 1

    if per_block_targets is not None:
        targets = torch.tensor(per_block_targets, dtype=torch.float32, device=fracs.device)
    else:
        targets = torch.full_like(fracs, target_active_fraction)

    # Weighted squared error -- deeper/more-expensive blocks contribute
    # more to the loss for the SAME deviation from target, so the
    # optimizer is pushed harder to sparsify them rather than coasting on
    # an already-sparse cheap block.
    per_block_loss = weights * (fracs - targets) ** 2
    return per_block_loss.sum()


def estimate_block_flop_weights(base_channels, frame_size, clip_len, tile_size):
    """
    Measures REAL (not guessed) relative FLOP cost of each of DMG-3D's 3
    conv blocks via thop, run on each block in isolation at its expected
    dense input shape. Channels alone aren't a reliable proxy here --
    each block also operates at a different (shrinking) spatial
    resolution, so the two effects partly offset and need to be measured
    together, not estimated from channel counts alone.
    """
    from thop import profile
    from models.resnet3d_baseline import BasicBlock3D

    c = base_channels
    # Stem reduces spatial dims by 4x (stride 2 conv + stride 2 maxpool);
    # each subsequent block halves it again.
    s0 = frame_size // 4
    s1, s2, s3 = s0, s0 // 2, s0 // 4

    blocks_and_shapes = [
        (BasicBlock3D(c, c * 2, stride=2), (1, c, clip_len, s0, s0)),
        (BasicBlock3D(c * 2, c * 4, stride=2), (1, c * 2, clip_len, s1, s1)),
        (BasicBlock3D(c * 4, c * 8, stride=2), (1, c * 4, clip_len, s2, s2)),
    ]

    weights = []
    for block, shape in blocks_and_shapes:
        dummy = torch.randn(*shape)
        macs, _ = profile(block, inputs=(dummy,), verbose=False)
        weights.append(macs)

    return weights


if __name__ == "__main__":
    w = estimate_block_flop_weights(base_channels=32, frame_size=112, clip_len=16, tile_size=8)
    total = sum(w)
    print("Per-block FLOP weights (raw MACs):", w)
    print("Normalized:", [round(x / total, 4) for x in w])

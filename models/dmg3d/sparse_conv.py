"""Block-Sparse Realization Layer (coverage-based tile activation, root-cause fixed)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def downsample_mask(mask, kernel_size=2):
    B, _, T, H, W = mask.shape
    mask2d = mask.permute(0, 2, 1, 3, 4).reshape(B * T, 1, H, W)
    pooled = F.max_pool2d(mask2d, kernel_size=kernel_size)
    _, _, H2, W2 = pooled.shape
    pooled = pooled.reshape(B, T, 1, H2, W2).permute(0, 2, 1, 3, 4)
    return pooled


class TiledSparseConv3D(nn.Module):
    def __init__(self, block, tile_size=8, tile_activation_threshold=0.1):
        super().__init__()
        self.block = block
        self.tile_size = tile_size
        self._shape_cache = {}
        self.tile_activation_threshold = tile_activation_threshold

    def _tile_mask_to_flags(self, mask):
        """Coverage fraction per tile (mean, not max -- root-cause fix)."""
        B, _, T, H, W = mask.shape
        ts = self.tile_size
        nH, nW = H // ts, W // ts
        m = mask.view(B, T, nH, ts, nW, ts).mean(dim=(1, 3, 5))
        return m

    def forward(self, x, mask):
        B, C, T, H, W = x.shape
        ts = self.tile_size

        orig_H, orig_W = H, W
        pad_h = (ts - H % ts) % ts
        pad_w = (ts - W % ts) % ts
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            mask = F.pad(mask, (0, pad_w, 0, pad_h))
            H, W = H + pad_h, W + pad_w

        nH, nW = H // ts, W // ts

        tile_active = self._tile_mask_to_flags(mask)

        flags = (tile_active.detach().view(-1) > self.tile_activation_threshold)
        active_idx = flags.nonzero(as_tuple=True)[0]
        n_active = int(active_idx.numel())
        total_tiles = flags.numel()

        sparsity_stats = {
            "total_tiles": total_tiles,
            "active_tiles": n_active,
            "active_fraction": float(n_active) / max(1, total_tiles),
        }

        # Fast-Path 1: 100% Active Tiles (bypass all tile gather/scatter memory copies)
        if n_active == total_tiles:
            computed = self.block(x)
            if self.training:
                gate_mean = tile_active.mean()
                computed = computed + (gate_mean - gate_mean.detach()) * computed
            if pad_h or pad_w:
                scale = computed.shape[3] / H
                out_h = round(orig_H * scale)
                out_w = round(orig_W * scale)
                computed = computed[:, :, :, :out_h, :out_w]
            return computed, sparsity_stats

        # Tile-wise sparse execution path
        x_tiles = x.view(B, C, T, nH, ts, nW, ts)
        x_tiles = x_tiles.permute(0, 3, 5, 1, 2, 4, 6).contiguous()
        x_tiles = x_tiles.view(B * nH * nW, C, T, ts, ts)

        cache_key = (C, T, ts)
        if cache_key in self._shape_cache:
            C_out, T_out, ts_out = self._shape_cache[cache_key]
        else:
            was_training = self.block.training
            self.block.eval()
            with torch.no_grad():
                probe_out = self.block(x_tiles[:1])
            self.block.train(was_training)
            C_out, T_out, ts_out = probe_out.shape[1], probe_out.shape[2], probe_out.shape[3]
            self._shape_cache[cache_key] = (C_out, T_out, ts_out)

        # Fast-Path 2: Zero Active Tiles
        if n_active == 0:
            scale = ts_out / ts
            out_h = round(orig_H * scale)
            out_w = round(orig_W * scale)
            out = torch.zeros(B, C_out, T_out, out_h, out_w, device=x.device, dtype=x.dtype)
            return out, sparsity_stats

        out_tiles = torch.zeros(
            B * nH * nW, C_out, T_out, ts_out, ts_out,
            device=x.device, dtype=x.dtype,
        )

        gathered = x_tiles.index_select(0, active_idx)
        needs_dup = (
            self.training and gathered.shape[0] == 1
            and any(isinstance(m, (torch.nn.BatchNorm3d, torch.nn.BatchNorm2d,
                                    torch.nn.BatchNorm1d))
                    for m in self.block.modules())
        )
        if needs_dup:
            gathered = torch.cat([gathered, gathered], dim=0)

        computed = self.block(gathered)

        if needs_dup:
            computed = computed[:1]

        if self.training:
            gate_vals = tile_active.view(-1).index_select(0, active_idx).view(-1, 1, 1, 1, 1)
            computed = computed + (gate_vals - gate_vals.detach()) * computed

        out_tiles.index_copy_(0, active_idx, computed)

        out = out_tiles.view(B, nH, nW, C_out, T_out, ts_out, ts_out)
        out = out.permute(0, 3, 4, 1, 5, 2, 6).contiguous()
        out = out.view(B, C_out, T_out, nH * ts_out, nW * ts_out)

        if pad_h or pad_w:
            scale = ts_out / ts
            out_h = round(orig_H * scale)
            out_w = round(orig_W * scale)
            out = out[:, :, :, :out_h, :out_w]

        return out, sparsity_stats


if __name__ == "__main__":
    from models.resnet3d_baseline import BasicBlock3D
    block = BasicBlock3D(16, 16, stride=1)
    sparse = TiledSparseConv3D(block, tile_size=8)
    x = torch.randn(2, 16, 8, 32, 32)
    mask = torch.zeros(2, 1, 8, 32, 32)
    mask[:, :, :, :16, :16] = 1.0
    out, stats = sparse(x, mask)
    print("output shape:", out.shape)
    print("sparsity stats:", stats)

import torch
import torch.nn as nn
import torch.nn.functional as F

class _STEStep(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): return (x > 0).float()
    @staticmethod
    def backward(ctx, grad_output): return grad_output
ste_step = _STEStep.apply

class AdaptiveGate(nn.Module):
    def __init__(self, num_channels=1, init_gamma=1.0, mode="global", local_window=15, gamma_min=0.5, gamma_max=4.0):
        super().__init__()
        self.gamma = nn.Parameter(torch.full((num_channels,), float(init_gamma)))
        self.mode = mode
        self.local_window = local_window
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max
    def _global_stats(self, H):
        B = H.shape[0]
        flat = H.view(B, -1)
        mu = flat.mean(dim=1).view(B,1,1,1,1)
        sigma = flat.std(dim=1).view(B,1,1,1,1)
        return mu, sigma
    def _local_stats(self, H):
        B, _, T, Hh, Ww = H.shape
        w = self.local_window; pad = w // 2
        H2d = H.permute(0,2,1,3,4).reshape(B*T,1,Hh,Ww)
        mu2d = F.avg_pool2d(H2d, kernel_size=w, stride=1, padding=pad, count_include_pad=False)
        mean_sq = F.avg_pool2d(H2d**2, kernel_size=w, stride=1, padding=pad, count_include_pad=False)
        var2d = (mean_sq - mu2d**2).clamp(min=0)
        sigma2d = var2d.sqrt()
        mu = mu2d.reshape(B,T,1,Hh,Ww).permute(0,2,1,3,4)
        sigma = sigma2d.reshape(B,T,1,Hh,Ww).permute(0,2,1,3,4)
        return mu, sigma
    def forward(self, H):
        if self.mode == "local":
            mu, sigma = self._local_stats(H)
        else:
            mu, sigma = self._global_stats(H)
        gamma_scalar = self.gamma.clamp(min=self.gamma_min, max=self.gamma_max).mean()
        theta = mu + gamma_scalar * sigma
        mask = ste_step(H - theta)
        return mask, theta
"""Temporal Spectral Gating (TSG); original operations and parameter names."""
import torch
from torch import nn
import torch.nn.functional as F


class TemporalSpectralGating(nn.Module):
    def __init__(self, in_channels, min_freq=1, lam=0.2, mode='time'):
        """Gate temporal features with optional low-frequency attenuation.

        ``time`` matches ``fft`` when min_freq=1 (DC attenuation).
        ``none`` bypasses attenuation but retains attention and residual layers.
        The existing time-mode behavior for other min_freq values is preserved.
        """
        super().__init__()
        assert mode in ('fft', 'time', 'none'), f"Unsupported TSG mode: {mode}"
        self.min_freq = min_freq
        self.lam = lam
        self.mode = mode

        self.channel_conv1 = nn.Conv3d(in_channels, in_channels // 4, 1, bias=False)
        self.channel_conv2 = nn.Conv3d(in_channels // 4, in_channels, 1, bias=False)
        self.spatial_conv = nn.Conv3d(in_channels, 1, 1, bias=False)

        self.relu = nn.ReLU(inplace=True)
        self.sigmoid = nn.Sigmoid()

        groups = min(16, in_channels)
        self.out_conv = nn.Sequential(
            nn.Conv3d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(groups, in_channels)
        )

    def forward(self, x):
        B, C, T, H, W = x.shape

        if self.mode == 'fft':
            x_freq = torch.fft.rfft(x, dim=2, norm='ortho')
            mask = torch.ones_like(x_freq)
            if self.min_freq > 0:
                mask[:, :, :self.min_freq, :, :] = self.lam
            x_high_motion = torch.fft.irfft(x_freq * mask, n=T, dim=2, norm='ortho')
        elif self.mode == 'time':
            if self.min_freq == 1:
                x_high_motion = x - (1.0 - self.lam) * x.mean(dim=2, keepdim=True)
            else:
                x_high_motion = x
        else:  # 'none'
            x_high_motion = x

        avg_out = F.adaptive_avg_pool3d(x_high_motion, 1)
        max_out = F.adaptive_max_pool3d(x_high_motion, 1)

        avg_feat = self.channel_conv1(self.relu(avg_out))
        max_feat = self.channel_conv1(self.relu(max_out))
        channel_weight = self.sigmoid(self.channel_conv2(avg_feat + max_feat))
        channel_out = x * channel_weight

        spatial_weight = self.sigmoid(self.spatial_conv(x_high_motion))
        spatial_out = x * spatial_weight

        out = self.out_conv(channel_out + spatial_out)
        return x + out

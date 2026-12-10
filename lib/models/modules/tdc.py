"""Temporal difference operators and motion enhancement.

The active enhancement uses three temporal-difference branches followed by
GroupNorm (8 groups). RMSNorm is retained for legacy imports but is not used by
the default model. Kernel transforms, branch order and normalization are
preserved from SpecMotion.py.
"""
import torch
from torch import nn
import torch.nn.functional as F


class TDC(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(5, 3, 3), stride=1, padding=(2, 1, 1), groups=1,
                 bias=False, step=1):
        super().__init__()
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding,
                              groups=groups, bias=bias)
        self.step = step
        self.groups = groups

    def get_time_gradient_weight(self):
        weight = self.conv.weight
        kT, kH, kW = weight.shape[2:]

        if kT == 5:
            if self.step == -1:
                w0 = -weight[:, :, 0:1, :, :]
                w1 = -weight[:, :, 1:2, :, :]
                w2 = -weight[:, :, 2:3, :, :]
                w3 = -weight[:, :, 3:4, :, :]
                w4 = (
                    weight[:, :, 0:1, :, :] + weight[:, :, 1:2, :, :]
                    + weight[:, :, 2:3, :, :] + weight[:, :, 3:4, :, :]
                    + weight[:, :, 4:5, :, :]
                )
                grad_weight = torch.cat([w0, w1, w2, w3, w4], dim=2)

            elif self.step == 1:
                w0 = -weight[:, :, 1:2, :, :]
                w1 = weight[:, :, 1:2, :, :] - weight[:, :, 2:3, :, :]
                w2 = weight[:, :, 2:3, :, :] - weight[:, :, 3:4, :, :]
                w3 = weight[:, :, 3:4, :, :] - weight[:, :, 4:5, :, :]
                w4 = weight[:, :, 4:5, :, :]
                grad_weight = torch.cat([w0, w1, w2, w3, w4], dim=2)

            elif self.step == 2:
                w0 = -weight[:, :, 2:3, :, :]
                w1 = -weight[:, :, 3:4, :, :]
                w2 = weight[:, :, 2:3, :, :] - weight[:, :, 4:5, :, :]
                w3 = weight[:, :, 3:4, :, :]
                w4 = weight[:, :, 4:5, :, :]
                grad_weight = torch.cat([w0, w1, w2, w3, w4], dim=2)
        else:
            grad_weight = weight

        bias = self.conv.bias
        if bias is None:
            bias = torch.zeros(weight.shape[0], device=weight.device, dtype=weight.dtype)

        return grad_weight, bias

    def forward(self, x):
        weight, bias = self.get_time_gradient_weight()
        x_diff = F.conv3d(x, weight, bias, stride=self.conv.stride, groups=self.groups, padding=self.conv.padding)
        return x_diff


class RepConv3D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(5, 3, 3), stride=1, padding=(2, 1, 1), groups=1,
                 deploy=False):
        super(RepConv3D, self).__init__()
        self.deploy = deploy
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.groups = groups
        if self.deploy:
            self.conv_reparam = nn.Conv3d(in_channels, out_channels, kernel_size, stride, padding, groups=groups,
                                          bias=True)
        else:
            self.l_tdc = nn.Sequential(
                TDC(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False, step=-1),
                nn.BatchNorm3d(out_channels))
            self.s_tdc = nn.Sequential(
                TDC(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False, step=1),
                nn.BatchNorm3d(out_channels))
            self.m_tdc = nn.Sequential(
                TDC(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False, step=2),
                nn.BatchNorm3d(out_channels))

    def forward(self, x):
        if self.deploy:
            out = F.relu(self.conv_reparam(x))
        else:
            out = self.s_tdc(x) + self.m_tdc(x) + self.l_tdc(x)
            out = F.relu(out)
        return out

    def get_equivalent_kernel_bias(self):
        kernel_s_tdc, bias_s_tdc = self._fuse_conv_bn(self.s_tdc)
        kernel_m_tdc, bias_m_tdc = self._fuse_conv_bn(self.m_tdc)
        kernel_l_tdc, bias_l_tdc = self._fuse_conv_bn(self.l_tdc)
        return kernel_s_tdc + kernel_m_tdc + kernel_l_tdc, bias_s_tdc + bias_m_tdc + bias_l_tdc

    def switch_to_deploy(self):
        if self.deploy: return
        kernel, bias = self.get_equivalent_kernel_bias()
        self.conv_reparam = nn.Conv3d(self.in_channels, self.out_channels, (5, 3, 3), self.stride, (2, 1, 1),
                                      groups=self.groups, bias=True)
        self.conv_reparam.weight.data = kernel
        self.conv_reparam.bias.data = bias
        self.deploy = True
        del self.s_tdc, self.m_tdc, self.l_tdc

    @staticmethod
    def _fuse_conv_bn(branch):
        if branch is None: return 0, 0

        def find_conv(module):
            if isinstance(module, nn.Conv3d): return module
            for child in module.children():
                conv = find_conv(child)
                if conv is not None: return conv
            return None

        conv = find_conv(branch[0])
        bn = branch[1]
        w, bias = branch[0].get_time_gradient_weight() if hasattr(branch[0], 'get_time_gradient_weight') else (
            conv.weight, conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean))
        mean, var_sqrt, gamma, beta = bn.running_mean, torch.sqrt(bn.running_var + bn.eps), bn.weight, bn.bias
        w = w * (gamma / var_sqrt).reshape(-1, 1, 1, 1, 1)
        bias = (bias - mean) / var_sqrt * gamma + beta
        return w, bias


class RMSNorm(nn.Module):
    def __init__(self, channels, eps=1e-5, affine=True):
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(channels))

    def forward(self, x):
        rms = torch.sqrt(torch.mean(x ** 2, dim=(2, 3, 4), keepdim=True) + self.eps)  # (B, C, 1, 1, 1)
        x = x / rms
        if self.affine:
            x = x * self.weight.view(1, -1, 1, 1, 1)
        return x


class TemporalDifferenceEnhancement(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.tdcr_extractor = RepConv3D(in_channels, in_channels, deploy=False)

        self.energy_norm = nn.GroupNorm(num_groups=8, num_channels=in_channels)

    def forward(self, x):

        motion_feat_3d = self.tdcr_extractor(x)

        motion_feat_3d = self.energy_norm(motion_feat_3d)

        motion_residual = motion_feat_3d

        return motion_residual

# Historical import name; this alias introduces no additional module nesting.
SpecMotion_Ultimate = TemporalDifferenceEnhancement

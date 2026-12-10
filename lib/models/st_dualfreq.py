"""ST-DualFreq detector: spatial HFP, temporal TSG, and TDC enhancement.

Built on the supplied DSFNet two-stream detector and DLA feature aggregation.
See THIRD_PARTY_NOTICES.md for inherited-code attribution.

Input: [B, 3, 5, H, W]. Output: [{head_name: head_tensor, ...}]. Historical
attribute names (including base3d.thfp and base3d.SpecMotion) are intentionally
retained so state_dict checkpoints do not need key conversion.
"""
import torch
from torch import nn

from .backbones.dla import dla34, DLAUp, IDAUp, fill_fc_weights
from .modules.hfp import HFP
from .modules.tsg import TemporalSpectralGating
from .modules.tdc import TemporalDifferenceEnhancement


class BasicConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding=0):
        super(BasicConv3d, self).__init__()
        self.conv = nn.Conv3d(in_channels, out_channels,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm3d(out_channels,
                                 eps=0.001,
                                 momentum=0.1,
                                 affine=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class TemporalStream(nn.Module):
    def __init__(self, channel_input, channels, tsg_mode='time', use_tdc=True):
        super(TemporalStream, self).__init__()
        self.use_tdc = use_tdc

        self.branch1 = nn.Sequential(
            BasicConv3d(in_channels=channel_input, out_channels=channels[0], kernel_size=(1, 1, 5), stride=(1, 1, 1),
                        padding=(0, 0, 2)),
            BasicConv3d(in_channels=channels[0], out_channels=channels[0], kernel_size=(1, 5, 1), stride=(1, 1, 1),
                        padding=(0, 2, 0)),
            BasicConv3d(in_channels=channels[0], out_channels=channels[0], kernel_size=(3, 1, 1), stride=(1, 1, 1),
                        padding=(1, 0, 0)),
        )

        self.branch2 = nn.Sequential(
            BasicConv3d(in_channels=channels[0], out_channels=channels[1], kernel_size=(1, 1, 3), stride=(1, 1, 1),
                        padding=(0, 0, 1)),
            BasicConv3d(in_channels=channels[1], out_channels=channels[1], kernel_size=(1, 3, 1), stride=(1, 1, 1),
                        padding=(0, 1, 0)),
            BasicConv3d(in_channels=channels[1], out_channels=channels[1], kernel_size=(3, 1, 1), stride=(1, 1, 1),
                        padding=(1, 0, 0)),
        )

        self.branch3 = nn.Sequential(
            BasicConv3d(in_channels=channels[1], out_channels=channels[2], kernel_size=(1, 1, 3), stride=(1, 1, 1),
                        padding=(0, 0, 1)),
            BasicConv3d(in_channels=channels[2], out_channels=channels[2], kernel_size=(1, 3, 1), stride=(1, 1, 1),
                        padding=(0, 1, 0)),
            BasicConv3d(in_channels=channels[2], out_channels=channels[2], kernel_size=(3, 1, 1), stride=(1, 1, 1),
                        padding=(1, 0, 0)),
        )

        self.maxpool = nn.MaxPool3d([1, 2, 2])
        self.maxpool1 = nn.MaxPool3d([3, 1, 1])
        self.thfp = TemporalSpectralGating(in_channels=channels[0], min_freq=1, lam=0.2, mode=tsg_mode)
        self.SpecMotion = TemporalDifferenceEnhancement(in_channels=channels[2])

        scales = [2 ** i for i in range(len(channels[0:]))]
        self.dla_up = DLAUp(0, channels[0:], scales)

    def forward(self, x):
        layers = []

        x = self.branch1(x)
        x = self.thfp(x)
        layers.append(self.maxpool1(x).squeeze(2))
        x = self.maxpool(x)

        x = self.branch2(x)
        layers.append(self.maxpool1(x).squeeze(2))
        x = self.maxpool(x)

        x = self.branch3(x)
        if self.use_tdc:
            motion_residual = self.SpecMotion(x)
            x = x + motion_residual
        layers.append(self.maxpool1(x).squeeze(2))

        layersnew = self.dla_up(layers)
        return layersnew


class STDualFreq(nn.Module):
    def __init__(self, heads, final_kernel, head_conv, out_channel=0,
                 use_dct=True, tsg_mode='time', use_tdc=True):
        super(STDualFreq, self).__init__()
        self.first_level = 0
        self.last_level = 3
        self.base = dla34(pretrained=True)

        channels = [16, 32, 64, 128, 256]
        scales = [2 ** i for i in range(len(channels[self.first_level:]))]
        self.dla_up = DLAUp(self.first_level, channels[self.first_level:], scales)

        self.hfp_level0 = HFP(in_channels=16, ratio=(0.25, 0.25), patch=(8, 8), isdct=use_dct)
        self.hfp_level1 = HFP(in_channels=32, ratio=(0.25, 0.25), patch=(4, 4), isdct=use_dct)

        channel_input = 3
        channels3d = [16, 32, 64]
        self.base3d = TemporalStream(channel_input, channels3d, tsg_mode=tsg_mode, use_tdc=use_tdc)

        channelsFuse = [16, 16, 32, 64]
        self.first_level = 1
        self.last_level = 4

        if out_channel == 0:
            out_channel = channelsFuse[self.first_level]

        self.ida_up = IDAUp(out_channel, channelsFuse[self.first_level:self.last_level],
                            [2 ** i for i in range(self.last_level - self.first_level)])

        self.heads = heads
        for head in self.heads:
            classes = self.heads[head]
            if head_conv > 0:
                fc = nn.Sequential(
                    nn.Conv2d(channelsFuse[self.first_level], head_conv,
                              kernel_size=3, padding=1, bias=True),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(head_conv, classes,
                              kernel_size=final_kernel, stride=1,
                              padding=final_kernel // 2, bias=True))
                if 'hm' in head:
                    fc[-1].bias.data.fill_(-2.19)
                else:
                    fill_fc_weights(fc)
            else:
                fc = nn.Conv2d(channelsFuse[self.first_level], classes,
                               kernel_size=final_kernel, stride=1,
                               padding=final_kernel // 2, bias=True)
                if 'hm' in head:
                    fc.bias.data.fill_(-2.19)
                else:
                    fill_fc_weights(fc)
            self.__setattr__(head, fc)

    def forward(self, x):
        xx = x[:, :, 0, :, :]
        layersspatial = self.base(xx)

        layersspatial[0] = self.hfp_level0(layersspatial[0])
        layersspatial[1] = self.hfp_level1(layersspatial[1])

        layers1 = self.dla_up(layersspatial)
        layerstemporal = self.base3d(x)

        layers = []
        for ii in range(3):
            layers.append(layers1[ii] + layerstemporal[ii])

        y = []
        for i in range(self.last_level - self.first_level):
            y.append(layers[i].clone())
        self.ida_up(y, 0, len(y))

        z = {}
        for head in self.heads:
            z[head] = self.__getattr__(head)(y[-1])

        return [z]


def ST_DualFreq(heads, head_conv=128, use_dct=True, tsg_mode='time', use_tdc=True):
    model = STDualFreq(heads, final_kernel=1, head_conv=head_conv,
                   use_dct=use_dct, tsg_mode=tsg_mode, use_tdc=use_tdc)
    return model

# Aliases for external code using historical class/function names.
DLASeg = STDualFreq
baseNet3D = TemporalStream
DSFNet_with_Static = ST_DualFreq

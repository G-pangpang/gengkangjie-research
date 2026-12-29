"""EllSeg network (DenseNet2D, encoder and decoder only), reduced to what inference needs.

Adapted from EllSeg (https://github.com/RSKothari/EllSeg, models/RITnet_v3.py and utils.convBlock).
Copyright (c) 2021 Rakshit Kothari, Aayush Chaudhary, Reynold Bailey, Jeff Pelz, and Gabriel Diaz. MIT License:
see THIRD_PARTY_LICENSES.txt. Changes: losses, ellipse-regression branch and training code removed; layers and
parameter names of the encoder and decoder are unchanged.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def _sizes(chz, growth, blks=4):
    inter = [chz * (i + 1) for i in range(blks)]
    op = [int(growth * chz * (i + 1)) for i in range(blks)]
    ip = [chz] + op[:-1]
    return dict(enc=dict(inter=inter, op=op, ip=ip),
                dec=dict(skip=[a + b for a, b in zip(ip[::-1], inter[::-1])], ip=op[::-1], op=op[::-1][1:] + [chz]))


class ConvBlock(nn.Module):
    def __init__(self, in_c, inter_c, out_c):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, inter_c, 3, padding=1)
        self.conv2 = nn.Conv2d(inter_c, out_c, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_c)

    def forward(self, x):
        return self.bn(F.leaky_relu(self.conv2(F.leaky_relu(self.conv1(x)))))


class TransitionDown(nn.Module):
    def __init__(self, in_c, out_c, down):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, 1)
        self.max_pool = nn.AvgPool2d(down) if down else None
        self.norm = nn.InstanceNorm2d(in_c)

    def forward(self, x):
        x = self.conv(F.leaky_relu(self.norm(x)))
        return self.max_pool(x) if self.max_pool is not None else x


class DownBlock(nn.Module):
    def __init__(self, in_c, inter_c, op_c, down):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, inter_c, 3, padding=1)
        self.conv21 = nn.Conv2d(in_c + inter_c, inter_c, 1)
        self.conv22 = nn.Conv2d(inter_c, inter_c, 3, padding=1)
        self.conv31 = nn.Conv2d(in_c + 2 * inter_c, inter_c, 1)
        self.conv32 = nn.Conv2d(inter_c, inter_c, 3, padding=1)
        self.bn = nn.InstanceNorm2d(in_c)
        self.TD = TransitionDown(inter_c + in_c, op_c, down)

    def forward(self, x):
        x1 = F.leaky_relu(self.conv1(self.bn(x)))
        x21 = torch.cat([x, x1], 1)
        x22 = F.leaky_relu(self.conv22(self.conv21(x21)))
        out = F.leaky_relu(self.conv32(self.conv31(torch.cat([x21, x22], 1))))
        out = torch.cat([out, x], 1)
        return out, self.TD(out)


class UpBlock(nn.Module):
    def __init__(self, skip_c, in_c, out_c):
        super().__init__()
        self.conv11 = nn.Conv2d(skip_c + in_c, out_c, 1)
        self.conv12 = nn.Conv2d(out_c, out_c, 3, padding=1)
        self.conv21 = nn.Conv2d(skip_c + in_c + out_c, out_c, 1)
        self.conv22 = nn.Conv2d(out_c, out_c, 3, padding=1)

    def forward(self, skip, x):
        x = torch.cat([F.interpolate(x, mode='bilinear', align_corners=False, scale_factor=2), skip], 1)
        x1 = F.leaky_relu(self.conv12(self.conv11(x)))
        return F.leaky_relu(self.conv22(self.conv21(torch.cat([x, x1], 1))))


class Encoder(nn.Module):
    def __init__(self, chz, growth):
        super().__init__()
        s = _sizes(chz, growth)['enc']
        self.head = ConvBlock(1, chz, chz)
        for i in range(4):
            setattr(self, f'down_block{i + 1}', DownBlock(s['ip'][i], s['inter'][i], s['op'][i], 2))
        self.bottleneck = DownBlock(s['op'][3], s['inter'][3], s['op'][3], 0)

    def forward(self, x):
        x = self.head(x)
        s1, x = self.down_block1(x)
        s2, x = self.down_block2(x)
        s3, x = self.down_block3(x)
        s4, x = self.down_block4(x)
        return s4, s3, s2, s1, self.bottleneck(x)[1]


class Decoder(nn.Module):
    def __init__(self, chz, out_c, growth):
        super().__init__()
        s = _sizes(chz, growth)['dec']
        for i in range(4):
            setattr(self, f'up_block{4 - i}', UpBlock(s['skip'][i], s['ip'][i], s['op'][i]))
        self.final = ConvBlock(chz, chz, out_c)

    def forward(self, s4, s3, s2, s1, x):
        x = self.up_block4(s4, x)
        x = self.up_block3(s3, x)
        x = self.up_block2(s2, x)
        x = self.up_block1(s1, x)
        return self.final(x)


class EllSegSegmenter(nn.Module):
    """Three-class segmentation (background, iris, pupil) of the full, not only visible, structures."""

    def __init__(self, chz=32, growth=1.2):
        super().__init__()
        self.enc, self.dec = Encoder(chz, growth), Decoder(chz, 3, growth)

    def forward(self, x01):                    # x01: grey image in [0, 1], (B, 1, 240, 320)
        z = (x01 - x01.mean((2, 3), keepdim=True)) / x01.std((2, 3), keepdim=True).clamp_min(1e-6)
        return self.dec(*self.enc(z))

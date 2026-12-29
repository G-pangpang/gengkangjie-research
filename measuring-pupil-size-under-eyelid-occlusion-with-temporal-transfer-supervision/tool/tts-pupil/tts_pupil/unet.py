"""ResNet-34 U-Net of the paper (inference part). Layer names match the training code, so its checkpoints load unchanged."""
import math
import torch
import torch.nn.functional as F
from torchvision.models import resnet34


class _Up(torch.nn.Module):
    def __init__(self, a, b, out):
        super().__init__()
        self.up = torch.nn.ConvTranspose2d(a, out, 2, 2)
        self.conv = torch.nn.Sequential(
            torch.nn.Conv2d(out + b, out, 3, padding=1), torch.nn.GroupNorm(8, out), torch.nn.SiLU(),
            torch.nn.Conv2d(out, out, 3, padding=1), torch.nn.GroupNorm(8, out), torch.nn.SiLU())

    def forward(self, x, s):
        return self.conv(torch.cat([self.up(x), s], 1))


class PupilUNet(torch.nn.Module):
    def __init__(self):
        super().__init__()
        r = resnet34(weights=None)
        r.conv1 = torch.nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        self.stem = torch.nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layers = torch.nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.ups = torch.nn.ModuleList([_Up(512, 256, 128), _Up(128, 128, 96), _Up(96, 64, 64), _Up(64, 64, 32)])
        self.head = torch.nn.Sequential(torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.SiLU(), torch.nn.Conv2d(64, 18, 1))
        self.presence = torch.nn.Linear(512, 1)
        self.register_buffer('gx', torch.arange(160).float() * 4 + 1.5, persistent=False)
        self.register_buffer('gy', torch.arange(120).float() * 4 + 1.5, persistent=False)

    def forward(self, x01):
        """x01: grey image in [0, 1], (B, 1, 240, 320). Returns the pupil (cx, cy, log radius, ex, ey) in 640x480 px,
        the log scales of the predicted centre and log-size errors, and the pupil-presence probability."""
        x = F.pad((x01 - 0.45) / 0.25, (0, 0, 0, 16), mode='replicate')
        s0 = self.stem(x)
        s1 = self.layers[0](self.pool(s0))
        s2 = self.layers[1](s1)
        s3 = self.layers[2](s2)
        z = self.layers[3](s3)
        presence = torch.sigmoid(self.presence(z.mean((2, 3)))[:, 0].float())
        for up, s in zip(self.ups, [s3, s2, s1, s0]):
            z = up(z, s)
        h = self.head(z[:, :, :120]).float()[:, 3:9]
        w = h[:, 0].flatten(1).softmax(1).reshape_as(h[:, 0])
        cx, cy = (w.sum(1) * self.gx).sum(1), (w.sum(2) * self.gy).sum(1)
        m = (w[:, None] * h[:, 1:]).flatten(2).sum(2)          # rho, ex, ey, two log-scale uncertainties
        e = 0.9 * m[:, 1:3] / torch.sqrt(1 + m[:, 1:3].square().sum(1, keepdim=True))
        pupil = torch.stack([cx, cy, m[:, 0] + math.log(25.0), e[:, 0], e[:, 1]], 1)
        return pupil, torch.stack([m[:, 3], m[:, 4] - 3], 1), presence

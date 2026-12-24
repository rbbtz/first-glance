"""The network: MobileNetV3 features, a small feature pyramid and a learned sense of where people tend to look."""
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class Glance(nn.Module):
    def __init__(self, width=64, pretrained=True):
        super().__init__()
        self.b = timm.create_model("mobilenetv3_large_100", pretrained=pretrained, features_only=True, out_indices=(1, 2, 3, 4))
        sizes = self.b.feature_info.channels()
        self.lat = nn.ModuleList(nn.Conv2d(c, width, 1) for c in sizes)
        self.glob = nn.Sequential(nn.Conv2d(sizes[-1], width, 1), nn.Hardswish())
        self.mix = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 5, padding=2, groups=width, bias=False), nn.BatchNorm2d(width), nn.Conv2d(width, width, 1), nn.Hardswish()) for _ in sizes
        )
        self.prior = nn.Parameter(torch.zeros(1, 8, 9, 9))  # Learned habits, such as looking left and high.
        self.wp = nn.Conv2d(width + 8, width, 1)
        self.drop = nn.Dropout2d(0.2)
        self.out = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.Hardswish(), nn.Conv2d(width, 2, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        """Takes 288 by 288 pictures from 0 to 1. Returns raw scores for one and three seconds on a 72 by 72 grid."""
        f = self.b((x - self.mean) / self.std)
        y = self.lat[3](f[3]) + self.glob(f[3].mean((2, 3), keepdim=True))
        y = self.wp(torch.cat([y, self.prior.expand(y.shape[0], -1, -1, -1)], 1))
        y = self.mix[3](self.drop(y)) + y
        for i in (2, 1, 0):
            y = F.interpolate(y, scale_factor=2, mode="bilinear", align_corners=False) + self.lat[i](f[i])
            y = self.mix[i](y) + y
        return self.out(y)


def chance(scores, mask):
    """Turns scores into the share of looks each square gets. Squares outside the design get none."""
    return torch.softmax(scores.float().masked_fill(mask < 0.5, -1e4).flatten(2), 2).view(scores.shape)


def even(y, mask):
    y = y * mask
    return y / (y.sum((2, 3), keepdim=True) + 1e-8)


def match(p, y, mask):
    """Correlation between two maps inside the design. 1 is a perfect match."""
    n = mask.sum((2, 3), keepdim=True)
    a = (p - (p * mask).sum((2, 3), keepdim=True) / n) * mask
    b = (y - (y * mask).sum((2, 3), keepdim=True) / n) * mask
    return (a * b).sum((2, 3)) / ((a * a).sum((2, 3)) * (b * b).sum((2, 3)) + 1e-20).sqrt()

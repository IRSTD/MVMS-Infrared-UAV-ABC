"""Experimental scale routing. Accuracy and literature novelty are unverified."""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.block import C2f


class ScaleRoute(nn.Module):
    """Spatial routing of local detail and three learned context ranges."""
    def __init__(self, channels):
        super().__init__()
        hidden = max(16, channels // 4)
        self.reduce = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                    nn.BatchNorm2d(hidden), nn.SiLU())
        self.context = nn.ModuleList([
            nn.Sequential(nn.Conv2d(hidden, hidden, 3, padding=d, dilation=d,
                                    groups=hidden, bias=False),
                          nn.BatchNorm2d(hidden), nn.SiLU())
            for d in (1, 2, 3)
        ])
        # Signed high-pass detail is not clipped, allowing bright/dark responses.
        self.detail = nn.Conv2d(hidden, hidden, 1, bias=False)
        self.router = nn.Sequential(nn.Conv2d(hidden * 2, hidden, 1), nn.SiLU(),
                                    nn.Conv2d(hidden, 4, 1))
        nn.init.zeros_(self.router[-1].weight)
        nn.init.zeros_(self.router[-1].bias)
        self.expand = nn.Conv2d(hidden, channels, 1, bias=False)
        self.gain = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        z = self.reduce(x)
        # Replicate padding avoids an artificial zero-padded edge contrast.
        detail = z - F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
        branches = [self.detail(detail)] + [op(z) for op in self.context]
        weights = self.router(torch.cat((z, detail.abs()), dim=1)).softmax(dim=1)
        mixed = sum(weights[:, i:i + 1] * b for i, b in enumerate(branches))
        return x + self.gain.tanh() * self.expand(mixed)


class C2fScaleRoute(C2f):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.scale_route = ScaleRoute(c2)

    def forward(self, x):
        return self.scale_route(super().forward(x))

    def forward_split(self, x):
        return self.scale_route(super().forward_split(x))

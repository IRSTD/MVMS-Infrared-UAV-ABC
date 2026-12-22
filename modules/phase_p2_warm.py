import torch
from torch import nn
from torch.nn import functional as F


class PhaseP2Warm(nn.Module):
    """PhaseP2 with a fixed small residual gain for joint training."""
    def __init__(self, center=True, gain=0.10):
        super().__init__()
        self.center = center
        self.gain = float(gain)
        self.context = nn.Conv2d(2, 2, 1)
        nn.init.zeros_(self.context.weight)
        nn.init.zeros_(self.context.bias)

    def forward(self, features):
        shallow, coarse = features
        energy = shallow.float().square().mean(1, keepdim=True).add(1e-6).sqrt()
        phases = F.pixel_unshuffle(energy, 2)
        mean = phases.mean(1, keepdim=True)
        relative = ((phases - mean) / (mean + 1e-3)).to(shallow.dtype)
        context = coarse.float().square().mean(1, keepdim=True).add(1e-6).sqrt()
        strength, bias = self.context(torch.cat((mean, context), 1).to(shallow.dtype)).chunk(2, 1)
        gates = (strength * relative + bias).tanh()
        if self.center:
            gates = gates - gates.mean(1, keepdim=True)
        detail = shallow * (1 + 0.25 * F.pixel_shuffle(gates, 2))
        up = F.interpolate(coarse, size=shallow.shape[-2:], mode='nearest')
        return torch.cat((up, shallow + self.gain * (detail - shallow)), 1)

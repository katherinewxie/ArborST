"""Method H residual U-Net with six morphology and endothelial evidence channels."""
import torch
import torch.nn.functional as F
from torch import nn

from .layers import Res


class MethodH(nn.Module):
    def __init__(self, inputs=6, width=(24, 48, 96, 192, 256), proteins=4):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv2d(inputs, w[0], 5, 1, 2, bias=False), nn.BatchNorm2d(w[0]), nn.SiLU(True), Res(w[0], w[0]))
        self.enc = nn.ModuleList([nn.Sequential(Res(a, b, 2), Res(b, b)) for a, b in zip(w, w[1:])])
        self.dec = nn.ModuleList([Res(b + a, a) for a, b in zip(w, w[1:])])
        self.out = nn.Conv2d(w[0], 5, 1)          # background, lumen, wall | whole vessel | distance
        self.prot = nn.Conv2d(w[0], proteins, 1)  # training only

    def forward(self, x, protein=False):
        x = self.stem(x.contiguous(memory_format=torch.channels_last))
        skip = [x]
        for f in self.enc:
            skip.append(f(skip[-1]))
        x = skip.pop()
        for f in reversed(self.dec):
            s = skip.pop()
            x = f(torch.cat([F.interpolate(x, size=s.shape[-2:], mode="nearest"), s], 1))
        return (self.out(x), self.prot(x)) if protein else self.out(x)

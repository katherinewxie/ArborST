"""Residual blocks and loss functions used by the six-channel morphology network."""
import torch
import torch.nn.functional as F
from torch import nn


class Res(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(True),
                               nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.s = nn.Identity() if a == b and stride == 1 else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return F.silu(self.f(x) + self.s(x), True)


def soft_dice(p, t, w):
    return 1 - (2 * (w * p * t).sum((0, 2, 3)) + 1) / ((w * (p + t)).sum((0, 2, 3)) + 1)


def skeleton(x, k=5):
    er = lambda v: -F.max_pool2d(-v, 3, 1, 1)
    op = lambda v: F.max_pool2d(er(v), 3, 1, 1)
    s = F.relu(x - op(x))
    for _ in range(k):
        x = er(x)
        d = F.relu(x - op(x))
        s = s + F.relu(d - s * d)
    return s


def cl_dice(p, t, w):
    p, t = F.avg_pool2d(p * w, 2), F.max_pool2d(t * w, 2)
    sp, st = skeleton(p), skeleton(t)
    a, b = ((sp * t).sum() + 1) / (sp.sum() + 1), ((st * p).sum() + 1) / (st.sum() + 1)
    return 1 - 2 * a * b / (a + b)


def loss_fn(out, prot, sem, weight, dist, protein, pok, c):
    """Mask terms see only decided pixels; the protein term also learns from `ignore`, but not from bad alignment."""
    out = out.float()
    ok = (sem != 255).float() * weight
    t = torch.where(sem == 255, 0, sem).long()
    cw = torch.tensor(c["class_weight"], device=out.device)
    ce = F.cross_entropy(out[:, :3], t, reduction="none", weight=cw)
    onehot = F.one_hot(t, 3).permute(0, 3, 1, 2).float()
    p = out[:, :3].softmax(1)
    w = ok[:, None]
    ves = (t > 0).float()[:, None]
    pv = out[:, 3:4].sigmoid()
    L = {"ce": (ce * ok).sum() / ok.sum().clamp_min(1), "dice": soft_dice(p[:, 1:], onehot[:, 1:], w).mean(),
         "vessel": soft_dice(pv, ves, w).mean() + (F.binary_cross_entropy_with_logits(out[:, 3:4], ves, reduction="none") * w).sum() / w.sum().clamp_min(1),
         "cldice": cl_dice(p[:, 2:3], onehot[:, 2:3], w), "dist": (F.smooth_l1_loss(out[:, 4], dist, reduction="none") * ok).sum() / ok.sum().clamp_min(1)}
    if prot is not None:
        m = pok[:, None].float()
        emph = 1 + 4 * protein
        L["protein"] = (F.smooth_l1_loss(prot.float(), protein, reduction="none", beta=0.1) * m * emph).sum() / (m.sum() * protein.shape[1]).clamp_min(1)
    return sum(c["loss"][k] * v for k, v in L.items()), {k: v.detach() for k, v in L.items()}

"""Vessel matching used for thresholds, tuning and the final comparison. NumPy and SciPy only.

A vessel is one 8-connected component of wall + lumen, for labels and for every method alike.
IoU uses pixels outside `ignore`. IoU >= 0.5 pairs are one-to-one. An unmatched prediction with more than half
of its original area in `ignore` is neither right nor wrong.
"""
import numpy as np
from scipy import ndimage as ndi

from .common import SHARED as CFG

EIGHT = np.ones((3, 3), int)
MIN_PX = int(CFG["evaluation"]["min_area_um2"] / CFG["grid_um"] ** 2)


def instances(mask, min_px):
    lab, n = ndi.label(mask, EIGHT)
    size = np.bincount(lab.ravel(), minlength=n + 1)
    keep = size >= min_px
    keep[0] = False
    new = np.where(keep, np.cumsum(keep), 0).astype(np.int32)
    return new[lab], int(keep.sum())


def match(pred, ref, valid, thr=0.5):
    """pred and ref are instance rasters. Returns matched id pairs and the counted unmatched ids."""
    k = np.flatnonzero((pred > 0) | (ref > 0))  # vessels cover about 2% of a section
    pred, ref, valid = pred.ravel()[k], ref.ravel()[k], valid.ravel()[k]
    np_, nr = int(pred.max(initial=0)) + 1, int(ref.max(initial=0)) + 1
    full = np.bincount(pred.ravel(), minlength=np_)
    p, r = np.where(valid, pred, 0), np.where(valid, ref, 0)
    ap, ar = np.bincount(p.ravel(), minlength=np_), np.bincount(r.ravel(), minlength=nr)
    both = (p > 0) & (r > 0)
    key, n = np.unique(p[both].astype(np.int64) * nr + r[both], return_counts=True)
    i, j = key // nr, key % nr
    iou = n / (ap[i] + ar[j] - n)
    o = np.argsort(-iou, kind="stable")
    pairs, up, ur = [], set(), set()
    for k in o[iou[o] >= thr]:  # overlap of 0.5 or more is unique apart from exact ties
        if i[k] not in up and j[k] not in ur:
            pairs.append((int(i[k]), int(j[k]), float(iou[k])))
            up.add(i[k]), ur.add(j[k])
    ids = np.arange(1, np_)
    um = np.array([a for a in ids if a not in up and full[a] > 0], int)
    fp = um[(1 - ap[um] / np.maximum(full[um], 1)) <= 0.5] if len(um) else um
    fn = np.array([b for b in range(1, nr) if b not in ur and ar[b] > 0], int)
    return pairs, fp, fn


def f1(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def dice(a, b, valid):
    a, b = a & valid, b & valid
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


def masks(p, thr):
    """Frozen rule: vessel = mean of wall+lumen and whole-vessel probability above thr; lumen where it beats wall."""
    f = p.astype(np.float32) / 255
    inst, _ = instances((f[1] + f[2] + f[3]) / 2 >= thr, MIN_PX)
    ves = inst > 0
    lumen = ves & (f[1] > f[2])
    return ves & ~lumen, lumen, inst

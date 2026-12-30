"""Polygons to pixels. NumPy only, so preprocessing and the standalone predictor share one implementation.

Pixel i has its centre at origin + i * pitch. A pixel belongs to a polygon if its centre is inside (even-odd rule,
which also gives self-crossing outlines a defined result). Where polygons overlap, the cell with the higher score owns
the pixel; equal scores go to the first cell in the table. Masks, rims and scores are all read from this one ownership map.
"""
import numpy as np
import pandas as pd


def rings(d):
    """Contiguous vertex lists -> list of (cell_id, xy). A cell can have several nuclei, one per label_id."""
    key = d["label_id"].to_numpy() if "label_id" in d else pd.factorize(d["cell_id"])[0]
    at = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(d)]
    if len(np.unique(key)) != len(at) - 1:
        raise ValueError("Vertices of one polygon must be contiguous")
    xy, ids = d[["vertex_x", "vertex_y"]].to_numpy(float), d["cell_id"].astype(str).to_numpy()
    return [(ids[a], xy[a:b]) for a, b in zip(at, at[1:])]


def fill(xy):
    """Rows, columns of pixel centres inside one polygon given in pixel units."""
    if len(xy) < 3 or not np.isfinite(xy).all():
        return np.zeros(0, int), np.zeros(0, int)
    x0, y0 = np.ceil(xy.min(0)).astype(int)
    x1, y1 = np.floor(xy.max(0)).astype(int)
    if x1 < x0 or y1 < y0:
        return np.zeros(0, int), np.zeros(0, int)
    a, b = xy, np.roll(xy, -1, 0)
    y = np.arange(y0, y1 + 1)[:, None]
    cross = (a[:, 1] <= y) != (b[:, 1] <= y)
    with np.errstate(divide="ignore", invalid="ignore"):
        at = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    at = np.where(cross, at, -np.inf)  # an edge flips every pixel to its left
    inside = (at[:, None, :] > np.arange(x0, x1 + 1)[None, :, None]).sum(2) % 2 == 1
    r, c = np.nonzero(inside)
    return r + y0, c + x0


def owners(polys, index, score, shape, origin, pitch):
    """Ownership map: 0 outside, k + 1 for row k of the cell table. Returns the map and simple counts."""
    H, W = shape
    out, unknown, empty, claimed = np.zeros(shape, np.int32), 0, 0, 0
    row = index.get_indexer([k for k, _ in polys])
    order = sorted(range(len(polys)), key=lambda i: (score[row[i]] if row[i] >= 0 else -1, -row[i], -i))  # best drawn last
    for i in order:
        if row[i] < 0:
            unknown += 1
            continue
        r, c = fill((polys[i][1] - origin) / pitch)
        empty += len(r) == 0
        k = (r >= 0) & (c >= 0) & (r < H) & (c < W)
        out[r[k], c[k]] = row[i] + 1
        claimed += int(k.sum())
    return out, dict(polygons=len(polys), unknown_id=unknown, empty=int(empty), overlap_share=1 - float((out > 0).sum()) / max(claimed, 1))


def rims(cell):
    """One-pixel inner rim of every owned cell. Both sides of a shared border are kept. Array edges are not borders."""
    e = np.zeros(cell.shape, bool)
    v, h = cell[1:] != cell[:-1], cell[:, 1:] != cell[:, :-1]
    e[1:] |= v
    e[:-1] |= v
    e[:, 1:] |= h
    e[:, :-1] |= h
    return e & (cell > 0)


def channels(cell, nuc, score, blood, dapi):
    """The six channels, in the fixed order, for an array window. score and blood are per cell row."""
    s, b = np.r_[0, score].astype(np.float32), np.r_[False, blood]
    return np.stack([b[cell], b[nuc], rims(cell), nuc > 0, dapi, s[cell]]).astype(np.float32)

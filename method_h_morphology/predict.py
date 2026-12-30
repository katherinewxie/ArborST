"""Held-out prediction, and the standalone predictor for a new section.

python -m method_h_morphology.predict oof base 0-8 11,22,33 [name] [roles]     checkpoints of that fold only
python -m method_h_morphology.predict expansion 0-8                            diagnostic: outlines from nuclei + 5 um
python -m method_h_morphology.predict bundle --help                            new section, no training files, no protein
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from .metrics import masks

from . import train as TR
from .common import CHANNELS, OUT, PITCH, PLAN, T, donor, folds, scored, sections
from .net import MethodH
from .raster import owners, rings

N, DEV = TR.N, TR.DEV


def load(paths):
    if not paths:
        raise FileNotFoundError("Provide --weights or restore the final Method H checkpoints")
    nets = []
    for p in paths:
        z = torch.load(p, map_location=DEV, weights_only=False)
        if z["plan"]["channels"] != CHANNELS:
            raise RuntimeError(f"{p}: channel order differs")
        net = MethodH().to(DEV, memory_format=torch.channels_last)
        net.load_state_dict(z["state"])
        nets.append(net.eval())
    return nets


def window():
    r = torch.linspace(0, 1, N // 2 + 1)[1:]
    ramp = torch.cat([r, r.flip(0)]).clamp_min(.02)
    return ramp[:, None] * ramp[None]


def positions(H, W, st):
    pos = [(y, x) for y in range(0, max(H - N, 0) + st, st) for x in range(0, max(W - N, 0) + st, st)]
    return list(dict.fromkeys((min(y, H - N), min(x, W - N)) for y, x in pos))


@torch.no_grad()
def section(nets, data, s, zero=(), spread=False, aug=None, views=2):
    """Mean class and vessel probabilities over overlapping tiles, networks and 2 (flip) or 8 (flips and rotations) views, times 255.
    With `spread`, also the standard deviation of the vessel probability between networks."""
    d = data.s[s]["dapi"]
    H, W = d.shape
    acc, cnt, win = torch.zeros(4 + spread, H, W), torch.zeros(H, W), window()
    gpu = win.to(DEV)
    pos = [p for p in positions(H, W, T["stride_px"]) if d[p[0]:p[0] + N:8, p[1]:p[1] + N:8].any()]
    for i in range(0, len(pos), 8):
        k = pos[i:i + 8]
        x = data.batch([(s, x + (N - 1) / 2, y + (N - 1) / 2) for y, x in k], protein=False, zero=zero, aug=aug)["x"]
        each = []
        for net in nets:
            o = 0
            for r, f in [(r, f) for r in range(views // 2) for f in (False, True)]:
                v = torch.rot90(x, r, (-2, -1))
                with torch.autocast(DEV, torch.float16 if DEV == "cuda" else torch.bfloat16):
                    q = net(v.flip(-1) if f else v)
                q = torch.rot90(q.float().flip(-1) if f else q.float(), -r, (-2, -1))
                o = o + torch.cat([q[:, :3].softmax(1), q[:, 3:4].sigmoid()], 1) / views
            each.append(o)
        each = torch.stack(each)
        o = each.mean(0)
        if spread:
            v = (each[:, :, 1] + each[:, :, 2] + each[:, :, 3]) / 2
            o = torch.cat([o, v.std(0, correction=0)[:, None]], 1)
        for (y, x), v in zip(k, (o * gpu).cpu()):
            acc[:, y:y + N, x:x + N] += v
            cnt[y:y + N, x:x + N] += win
    acc /= cnt.clamp_min(1e-6)
    return (acc * 255).round().clamp(0, 255).to(torch.uint8).numpy()  # background, lumen, wall, vessel(, spread)


def expand(nucleus, um=5.0, block=2048):
    """Cells drawn as nuclei grown by `um`, meeting halfway: what a DAPI-only segmentation would give."""
    from scipy.ndimage import distance_transform_edt
    r, out = int(np.ceil(um / PITCH)) + 1, np.zeros(nucleus.shape, np.int32)
    H, W = nucleus.shape
    for y in range(0, H, block):
        for x in range(0, W, block):
            a, b = max(y - r, 0), max(x - r, 0)
            v = np.asarray(nucleus[a:y + block + r, b:x + block + r])
            if not v.any():
                continue
            dist, (i, j) = distance_transform_edt(v == 0, return_indices=True)
            g = np.where(dist <= um / PITCH, v[i, j], 0)
            t = out[y:y + block, x:x + block]
            t[:] = g[y - a:y - a + t.shape[0], x - b:x - b + t.shape[1]]
    return out


def outer(variant, which, seeds, name, roles=("test", "validation"), change=None, views=2):
    data = TR.Data(targets=False)
    pick = json.loads((OUT / "selection.json").read_text())["selected"] if variant == "selected" else None
    for f in folds()[which[0]:which[1] + 1]:
        v = pick[str(f["fold"])] if pick else variant
        if views is None:  # chosen on the validation donor
            n_views = json.loads((OUT / "selection_views.json").read_text())["selected"][str(f["fold"])]
        else:
            n_views = views
        nets = load([OUT / "checkpoints" / v / f"fold{f['fold']}_seed{k}.pt" for k in seeds])
        for role in roles:
            data.restrict([f[role]])
            for s in [s for s in sections() if donor(s) == f[role] and scored(s)]:
                dst = OUT / "predictions" / name / f"fold{f['fold']}_{role}" / f"{s}.npz"
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                if change:
                    data.s[s]["cell"] = change(data.s[s]["nucleus"])
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                aug, zero = TR.settings(v)
                p = section(nets, data, s, zero, aug=aug, views=n_views)
                sec = time.time() - t
                np.savez_compressed(dst.with_suffix(".tmp.npz"), p=p, seconds=sec, gpu_gb=torch.cuda.max_memory_allocated() / 1e9)
                dst.with_suffix(".tmp.npz").rename(dst)
                print(name, v, f["fold"], role, s, round(sec, 1), flush=True)


def table(p):
    if str(p).endswith(".parquet"):
        frame = pd.read_parquet(p)
    else:
        frame = pd.read_csv(p, sep=None, engine="python", dtype={"cell_id": str})
    if "cell_id" not in frame or frame.cell_id.isna().any():
        raise ValueError(f"Missing cell IDs in {p}")
    frame["cell_id"] = frame.cell_id.map(lambda x: x.decode() if isinstance(x, bytes) else str(x))
    return frame


def read_new(a):
    """Inputs of a new section -> the same record the training store holds. Coordinates are um in one frame."""
    if a.dapi.endswith(".npy"):
        im = np.load(a.dapi).astype(np.float32)
    else:
        import tifffile
        with tifffile.TiffFile(a.dapi, is_ome=False) as f:  # is_ome=False: never follow links to other stain channels
            im = f.pages[0].asarray().astype(np.float32)
    if im.ndim != 2 or not im.size or not np.isfinite(im).all():
        raise ValueError("Need one finite two-dimensional DAPI image")
    if not np.isfinite([a.um, a.x0, a.y0]).all() or a.um <= 0:
        raise ValueError("Need a positive pixel size and finite image origin")
    k = a.um / PITCH
    H, W = max(int(im.shape[0] * k), 1), max(int(im.shape[1] * k), 1)
    im = torch.nn.functional.interpolate(torch.from_numpy(im)[None, None], size=(H, W), mode="area" if k < 1 else "bilinear")[0, 0].numpy()
    lo, hi = np.percentile(im[::7, ::7], 1), np.percentile(im[::7, ::7], 99.8)
    dapi = np.rint(np.sqrt(np.clip((im - lo) / max(hi - lo, 1), 0, 1)) * 255).astype(np.uint8)
    c = table(a.calls)
    need = {"cell_id", "score", "blood"}
    if (not need <= set(c) or c.cell_id.duplicated().any() or not c.blood.isin([True, False]).all()
            or not pd.api.types.is_numeric_dtype(c.score) or c.score.isna().any() or not c.score.between(0, 1).all()):
        raise ValueError(f"--calls needs unique cell_id, score in [0, 1] and blood (true or false); found {list(c)}")
    index, score = pd.Index(c.cell_id.astype(str)), c.score.to_numpy(np.float32)
    r = dict(dapi=dapi, donor="new", score=torch.from_numpy(np.r_[np.float32(0), score]), blood=torch.from_numpy(np.r_[False, c.blood.to_numpy(bool)]))
    for name, path in (("cell", a.cells), ("nucleus", a.nuclei)):
        r[name], n = owners(rings(table(path)), index, score, (H, W), np.array([a.x0, a.y0]), PITCH)
        print(name, n)
        if n["unknown_id"] == n["polygons"]:
            raise ValueError(f"No cell_id in {path} matches the calls table")
    return r


def bundle(a):
    data = object.__new__(TR.Data)
    record = read_new(a)
    height, width = record["dapi"].shape
    # Keep physical registration in small fields. Pad after resampling, then trim before decoding.
    if min(height, width) < N:
        pad = ((0, max(N - height, 0)), (0, max(N - width, 0)))
        for key in ("cell", "nucleus", "dapi"):
            record[key] = np.pad(record[key], pad)
    data.s = {"new": record}
    data.restrict(["new"])
    paths = a.weights or sorted((OUT / "checkpoints/final").glob("*.pt"))
    p = section(load(paths), data, "new", spread=True, views=a.views)[:, :height, :width]
    thr = a.threshold if a.threshold is not None else json.loads((OUT / "checkpoints/final/threshold.json").read_text())["threshold"]
    if not 0 <= thr <= 1:
        raise ValueError("Expected threshold in [0, 1]")
    w, l, inst = masks(p, thr)
    prob = ((p[1].astype(np.uint16) + p[2] + p[3]) // 2).clip(0, 255).astype(np.uint8)
    np.savez_compressed(a.out, wall_probability=p[2], lumen_probability=p[1], vessel_probability=prob, disagreement=p[4], wall=w, lumen=l, instance=inst,
                        pixel_um=PITCH, x0_um=a.x0, y0_um=a.y0, threshold=thr)
    n = int(inst.max()) + 1
    at = np.nonzero(inst)
    i = inst[at]
    size = np.maximum(np.bincount(i, minlength=n), 1)
    mean = lambda v: np.bincount(i, v, minlength=n) / size
    cell = data.s["new"]["blood"].numpy()[data.s["new"]["cell"][at]]
    pd.DataFrame(dict(profile=np.arange(n), x_um=mean(at[1]) * PITCH + a.x0, y_um=mean(at[0]) * PITCH + a.y0, area_um2=size * PITCH**2, lumen_um2=np.bincount(i, l[at], minlength=n) * PITCH**2,
                      vessel_probability=mean(prob[at] / 255), disagreement=mean(p[4][at] / 255), blood_cell_share=mean(cell))).iloc[1:].to_csv(str(a.out).removesuffix(".npz") + ".profiles.tsv", sep="\t", index=False, float_format="%.4f")
    print("profiles", n - 1, "->", a.out)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    if sys.argv[1] == "bundle":
        q = argparse.ArgumentParser(prog="method_h_morphology.predict bundle")
        q.add_argument("--dapi", required=True, help="nuclear image, .npy or .tif, first page")
        q.add_argument("--um", type=float, default=0.2125, help="its pixel size")
        q.add_argument("--cells", required=True, help="outlines: cell_id, vertex_x, vertex_y in um, vertices of one cell contiguous (Xenium cell_boundaries.parquet)")
        q.add_argument("--nuclei", required=True, help="the same for nuclei, optional label_id when a cell has several")
        q.add_argument("--calls", required=True, help="cell_id, score in [0, 1], blood (true or false), from any classifier")
        q.add_argument("--x0", type=float, default=0.0, help="um position of the image corner in the outline coordinates")
        q.add_argument("--y0", type=float, default=0.0)
        q.add_argument("--weights", nargs="*")
        q.add_argument("--threshold", type=float)
        q.add_argument("--views", type=int, choices=(2, 8), default=8)
        q.add_argument("--out", required=True)
        bundle(q.parse_args(sys.argv[2:]))
    elif sys.argv[1] == "expansion":
        a, z = [int(k) for k in (sys.argv[2].split("-") * 2)[:2]]
        outer("selected", (a, z), T["seeds"], "nuclear_expansion", ("test",), expand, None)
    else:
        a, z = [int(k) for k in (sys.argv[3].split("-") * 2)[:2]]
        roles = tuple(sys.argv[6].split(",")) if len(sys.argv) > 6 else ("test", "validation")
        name = sys.argv[5] if len(sys.argv) > 5 else sys.argv[2]
        outer(sys.argv[2], (a, z), [int(k) for k in sys.argv[4].split(",")], name, roles, views=8 if name == "views8" else None if name == "selected" else 2)

"""Replay the held-out A/H comparison from masks and independently check the saved scores."""
import json
import numpy as np
import pandas as pd

from .common import OUT, PLAN, REFERENCE, ROOT, LABELS, folds
from .metrics import MIN_PX, dice, f1, instances, masks, match

E = PLAN["evaluation"]
DST = OUT / "comparison"


def extra(r, wall, lumen):
    """Wall precision and recall per pixel. Splitting and merging count overlaps of at least `touch` of a labelled vessel's decided area."""
    inst, _ = instances(wall | lumen, MIN_PX)
    ref, sem, valid = r["inst"], r["semantic"], r["valid"]
    w = wall & (inst > 0) & valid
    t = (sem == 2) & valid
    o = dict(wall_precision=float((w & t).sum() / max(w.sum(), 1)), wall_recall=float((w & t).sum() / max(t.sum(), 1)))
    m = (ref > 0) & valid
    area = np.bincount(ref[m], minlength=int(ref.max()) + 1)
    k = m & (inst > 0)
    key, n = np.unique(ref[k].astype(np.int64) * (int(inst.max()) + 1) + inst[k], return_counts=True)
    a, b = key // (int(inst.max()) + 1), key % (int(inst.max()) + 1)
    hit = n / area[a] >= E["touch"]
    parts, joined = np.bincount(a[hit], minlength=len(area)), np.bincount(b[hit], minlength=int(inst.max()) + 1)
    return o | dict(labelled=int((area > 0).sum()), touched=int((parts > 0).sum()), split=int((parts > 1).sum()), touching=int((joined > 0).sum()), merged=int((joined > 1).sum()))



def threshold(v):
    """Pick a threshold on the inner donor only. Break ties towards 0.5."""
    out = {}
    for name, rows in v.groupby("method"):
        out[name] = {}
        for fold in folds():
            scores = rows[rows.donor == fold["validation"]].groupby("setting").f1.mean()
            out[name][fold["test"]] = float(max(scores.index, key=lambda t: (round(scores[t], 6), -abs(t - .5))))
    return out


def evaluate(r, wall, lumen):
    inst, _ = instances(wall | lumen, MIN_PX)
    valid = r["valid"]
    pairs, fp, fn = match(inst, r["inst"], valid)
    return dict(wall_dice=dice(wall & (inst > 0), r["semantic"] == 2, valid),
                f1=f1(len(pairs), len(fp), len(fn)), **extra(r, wall, lumen))


def replay():
    scores = pd.read_parquet(DST / "scores.parquet")
    h = scores[scores.method == "selected"]
    cuts = threshold(h[h.role == "validation"])["selected"]
    a = pd.read_parquet(DST / "reference_scores.parquet")
    a = a[a.method == "A"]
    gaps = a.groupby(["setting", "donor"]).f1.mean().unstack()
    for fold in folds():
        gap = max([4, 2, 8], key=lambda g: round(gaps.loc[g, fold["train"]].mean(), 6))
        for s in fold["scored_sections"]:
            sem = np.load(OUT / "labels" / LABELS / s / "semantic.npz")["a"]
            valid = (sem != 255) & np.load(REFERENCE / "protein" / s / "own.npy")
            ref, _ = instances((sem == 1) | (sem == 2), MIN_PX)
            r = dict(inst=ref, semantic=sem, valid=valid)
            path = ROOT / "data/derived/geometry_cache" / s / f"ArborST-A_g{gap}" / s / "masks.npz"
            with np.load(path) as z:
                def up(key):
                    m = z[key].repeat(2, 0).repeat(2, 1) > 0
                    return np.pad(m, [(0, max(0, n - k)) for n, k in zip(sem.shape, m.shape)])[:sem.shape[0], :sem.shape[1]]
                result_a = evaluate(r, up("blood_wall"), up("blood_lumen"))
            path = OUT / "predictions/selected" / f"fold{fold['fold']}_test" / f"{s}.npz"
            with np.load(path) as z:
                result_h = evaluate(r, *masks(z["p"], cuts[fold["test"]])[:2])
            for name, record, result in [
                ("A", a[(a.section == s) & (a.setting == gap)], result_a),
                ("H", h[(h.section == s) & (h.role == "test")], result_h),
            ]:
                if len(record) != 1 or (name == "H" and record.setting.item() != cuts[fold["test"]]):
                    raise ValueError(f"Unmatched section or threshold {s} {name}")
                for k, value in result.items():
                    if not np.isclose(record[k].item(), value, rtol=0, atol=1e-12):
                        raise ValueError((s, name, k, value, record[k].item()))
            print(s, "matched", flush=True)


if __name__ == "__main__":
    replay()

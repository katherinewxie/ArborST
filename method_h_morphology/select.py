"""Choices made in each fold from its inner-validation sections only.

run.sh select          one configuration per fold -> selection.json
run.sh select views    2 or 8 views at inference for that configuration -> selection_views.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .metrics import dice, masks

from .common import REFERENCE, LABELS, OUT, PLAN, donor, folds, scored, sections

S = PLAN["selection"]


def wall(a):
    """Wall Dice of one validation section at the fixed threshold."""
    name, fold, s = a
    with np.load(OUT / "predictions" / (name if name == "views8" else f"screen_{name}") / f"fold{fold}_validation" / f"{s}.npz") as z:
        w, _, _ = masks(z["p"], S["threshold"])
    sem = np.load(REFERENCE / "store" / s / f"semantic_{LABELS}.npy")
    return dice(w, sem == 2, (sem != 255) & np.load(REFERENCE / "protein" / s / "own.npy"))


def choose(score):
    """First configuration in the fixed order that lies within the tie distance of the best."""
    best = max(score.values())
    return next(k for k in S["order"] if best - score[k] <= S["tie"])


def views():
    dst, pick = OUT / "selection_views.json", json.loads((OUT / "selection.json").read_text())
    if dst.exists():
        raise SystemExit("selection_views.json exists: the choice is made once")
    jobs = [("views8", f["fold"], s) for f in folds() for s in sections() if donor(s) == f["validation"] and scored(s)]
    with ProcessPoolExecutor(8) as ex:
        v = dict(zip(jobs, ex.map(wall, jobs)))
    out = {}
    for f in folds():
        i = str(f["fold"])
        out[i] = {"2": pick["validation_wall_dice"][i][pick["selected"][i]], "8": float(np.mean([v[j] for j in jobs if j[1] == f["fold"]]))}
    r = dict(tie=S["tie"], validation_wall_dice=out, selected={i: 8 if t["8"] - t["2"] > S["tie"] else 2 for i, t in out.items()})
    dst.write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    if sys.argv[1:] == ["views"]:
        views()
        raise SystemExit
    dst = OUT / "selection.json"
    if dst.exists():
        raise SystemExit("selection.json exists: the choice is made once")
    jobs = [(k, f["fold"], s) for f in folds() for s in sections() if donor(s) == f["validation"] and scored(s) for k in S["order"]]
    with ProcessPoolExecutor(8) as ex:
        v = dict(zip(jobs, ex.map(wall, jobs)))
    table = {f["fold"]: {k: float(np.mean([v[j] for j in jobs if j[:2] == (k, f["fold"])])) for k in S["order"]} for f in folds()}
    out = dict(metric=S["metric"], tie=S["tie"], validation_wall_dice=table, selected={i: choose(t) for i, t in table.items()})
    dst.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))

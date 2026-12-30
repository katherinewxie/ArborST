"""Models for new sections, fitted on all nine donors with the fixed schedule. They have no held-out score of their own.

python -m method_h_morphology.final 11          one network per seed
python -m method_h_morphology.final threshold   median of the nine cross-validation thresholds
python -m method_h_morphology.final curves      training histories for the report
"""
import json
import sys
from collections import Counter

import numpy as np
import torch

from . import train as TR
from .common import OUT, PLAN, T, commit, folds

DST = OUT / "checkpoints/final"


def variant():
    """The configuration selected in most folds; ties go to the earlier one in the fixed order."""
    n, order = Counter(json.loads((OUT / "selection.json").read_text())["selected"].values()), PLAN["selection"]["order"]
    return max(n, key=lambda k: (n[k], -order.index(k)))


if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "threshold":
        q = json.loads((OUT / "comparison/summary.json").read_text())["threshold"]["H selected"]
        (DST / "threshold.json").write_text(json.dumps(dict(threshold=float(np.median(list(q.values()))), source="median of the nine folds")))
    elif sys.argv[1] == "curves":
        c = []
        for p in sorted((OUT / "checkpoints").glob("*/fold*_seed*.pt")):
            z = torch.load(p, map_location="cpu", weights_only=False)
            h = z["history"]
            c.append(dict(variant=z["variant"], fold=z["fold"]["fold"], test=z["fold"]["test"], seed=z["seed"], seconds=h[-1]["seconds"], **{k: [round(r[k], 5) for r in h] for k in ("step", "loss", "vessel", "wall", "lumen")}))
        (OUT / "comparison").mkdir(exist_ok=True)
        (OUT / "comparison/curves.json").write_text(json.dumps(c))
        print(len(c), "histories")
    else:
        seed, v = int(sys.argv[1]), variant()
        dst = DST / f"seed{seed}.pt"
        if not dst.exists():
            d = sorted({k for f in folds() for k in f["train"]})
            data, n = TR.Data(), iter(range(1, 999))
            TR.evaluate = lambda *a: [next(n)] * 3  # no held-out donor is left, so the last weights of the schedule are kept
            f = dict(fold=9, test="none", validation=d[0], train=d)
            st, h = TR.fit(data, f, seed, v)
            torch.save(dict(state=st, seed=seed, fold=f, variant=v, plan=PLAN, training=T, commit=commit()), dst)

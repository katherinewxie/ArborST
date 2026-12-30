"""Write the graded score next to the original one, and repeat the score choice inside each fold's training donors.

run.sh score_check   -> store/*/graded.npy, reports/score_choice.tsv
Question: among cells not called blood endothelial, which form of the margin tells the cells that lie on labelled wall from the rest?
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import calls
from .common import REFERENCE, LABELS, OUT, STORE, donor, folds, info, scored, sections


def one(s):
    t = calls.run(info(s)["xenium_bundle"])
    g = calls.graded(t.n, t.margin, t.veto)
    if not np.array_equal(g > calls.C["hard"], t.blood):
        raise RuntimeError(f"{s}: graded score and call disagree")
    np.save(STORE / s / "graded.npy", g)
    if not scored(s):
        return None
    sem, cell = np.load(REFERENCE / "store" / s / f"semantic_{LABELS}.npy"), np.load(STORE / s / "cell.npy")
    ok = (cell > 0) & (sem != 255)
    area, on = np.bincount(cell[ok], minlength=len(t) + 1)[1:], np.bincount(cell[ok & (sem > 0)], minlength=len(t) + 1)[1:]
    k = (area > 40) & ~t.blood.to_numpy() & (t.n.to_numpy() >= 10)
    y, m, n = (on / np.maximum(area, 1))[k] > .5, t.margin.to_numpy()[k], t.n.to_numpy()[k]
    b = g[t.blood.to_numpy()]
    return dict(section=s, donor=donor(s), margin=roc_auc_score(y, m), margin_per_root=roc_auc_score(y, m / np.sqrt(n)), margin_per_transcript=roc_auc_score(y, m / n),
                on_wall=int(y.sum()), original_below_005=float((t.score.to_numpy()[k][y] < .05).mean()), graded_below_005=float((g[k][y] < .05).mean()),
                graded_on_wall=float(np.median(g[k][y])), graded_elsewhere=float(np.median(g[k][~y])), graded_blood=float(np.median(b)))


if __name__ == "__main__":
    with ProcessPoolExecutor(8) as ex:
        d = pd.DataFrame([r for r in ex.map(one, sections()) if r])
    f = ["margin", "margin_per_root", "margin_per_transcript"]
    by = d.groupby("donor").mean(numeric_only=True)
    rows = [dict(fold=k["fold"], test=k["test"], **by.loc[k["train"]].mean(), best=by.loc[k["train"], f].mean().idxmax()) for k in folds()]
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "reports/score_choice.tsv", sep="\t", index=False, float_format="%.4g")
    print(out.round(3).to_string())

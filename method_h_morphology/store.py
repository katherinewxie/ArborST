"""Per-section store: ownership maps of cells and nuclei, per-cell score, and registered DAPI. No transcripts, no protein.

python -m method_h_morphology.store        builds every section and writes reports/geometry.tsv
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from . import calls
from .common import REFERENCE, OUT, P, PITCH, STORE, donor, info, scored, sections, shape
from .raster import owners, rims, rings


def build(s):
    q, d = info(s), STORE / s
    d.mkdir(parents=True, exist_ok=True)
    x, origin = P["xenium"] / q["xenium_bundle"], np.array([q["x_origin_um"], q["y_origin_um"]], float)
    t = calls.run(q["xenium_bundle"])
    index, score = pd.Index(t.cell_id), t.score.to_numpy()
    own = np.load(REFERENCE / "protein" / s / "own.npy")  # split of regions shared by two donors, holds no protein values
    rec = dict(section=s, donor=donor(s), scored=scored(s))
    maps = {}
    for k in ("cell", "nucleus"):
        m, c = owners(rings(pd.read_parquet(x / f"{k}_boundaries.parquet")), index, score, shape(s), origin, PITCH)
        m[~own] = 0
        np.save(d / f"{k}.npy", m)
        maps[k] = m
        rec |= {f"{k}_{a}": b for a, b in c.items()}
    np.save(d / "score.npy", score)
    np.save(d / "blood.npy", t.blood.to_numpy())
    cell, nuc = maps["cell"], maps["nucleus"]
    here, has = np.unique(cell[cell > 0]) - 1, np.unique(nuc[nuc > 0]) - 1
    b = t.blood.to_numpy()[here]
    method = pd.read_parquet(x / "cells.parquet", columns=["segmentation_method"]).segmentation_method.str
    bec = np.r_[False, t.blood.to_numpy()]
    dapi = np.load(REFERENCE / "store" / s / "dapi.npy", mmap_mode="r")
    # does DAPI sit where the nuclei are drawn? contrast now against the best of small shifts
    n, v = nuc[::1] > 0, np.asarray(dapi, np.float32)
    shift = {(dy, dx): float(v[8:-8, 8:-8][n[8 - dy:n.shape[0] - 8 - dy, 8 - dx:n.shape[1] - 8 - dx]].mean()) for dy in (-2, 0, 2) for dx in (-2, 0, 2)}
    best = max(shift, key=shift.get)
    tissue = dapi[::8, ::8] > 0
    rec |= dict(cells=len(here), blood=int(b.sum()), blood_share=float(b.mean()), uncertain=int(((score[here] > .1) & (score[here] <= .5)).sum()),
                low_count=float((t.n.to_numpy()[here] < 10).mean()), lymph_veto=int(t.veto.to_numpy()[here].sum()),
                no_nucleus=float((~np.isin(here, has)).mean()), blood_no_nucleus=float((~np.isin(here[b], has)).mean()),
                nucleus_outside_own_cell=float((nuc[nuc > 0] != cell[nuc > 0]).mean()),
                stain_outline=float((~method.contains("nucleus expansion").to_numpy()[here]).mean()),
                cell_area=float((cell > 0).mean()), blood_area_mm2=float(bec[cell].sum() * PITCH**2 / 1e6), rim_area=float(rims(cell).mean()),
                dapi_in_nuclei=shift[0, 0] / 255, dapi_elsewhere=float(v[(cell == 0) & own][::7].mean()) / 255, dapi_best_shift_um=f"{best[0] * PITCH:g},{best[1] * PITCH:g}", tissue=float(tissue.mean()))
    return rec


if __name__ == "__main__":
    ss = sys.argv[1:] or sorted(sections(), key=lambda s: -np.prod(shape(s)))
    for b in sorted({info(s)["xenium_bundle"] for s in ss}):  # once per region, two sections can share one
        (STORE.parent / "calls").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(8) as ex:
        list(ex.map(calls.run, sorted({info(s)["xenium_bundle"] for s in ss})))
        r = pd.DataFrame(list(ex.map(build, ss))).sort_values("section")
    (OUT / "reports").mkdir(parents=True, exist_ok=True)
    if not sys.argv[1:]:
        r.to_csv(OUT / "reports/geometry.tsv", sep="\t", index=False, float_format="%.4g")
    print(r.T.to_string())

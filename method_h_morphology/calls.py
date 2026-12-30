"""Blood endothelial score and call per segmented cell. RNA stops here: the network sees only the result.

The classifier is AR's (.likelihood): log likelihood of a cell's counts under a blood endothelial profile
minus the best of 15 other cell classes. Its profiles come from nine donors outside this study.
score = min(1, n / 10) * sigmoid(margin / tau). It is an evidence score, not a calibrated probability.
Another dataset can replace this step with any table of cell_id, score and blood.
"""
import json

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from scipy import sparse

from .common import CACHE, P, PLAN, ROOT

C = PLAN["calls"]


def score(n, margin, veto):
    """The hard call is score > 0.5, which is the same as AR's rule: n >= 10, margin > 0 and no lymphatic veto."""
    n, margin, veto = (np.asarray(k) for k in (n, margin, veto))
    s = np.minimum(1, n / C["min_counts"]) / (1 + np.exp(-np.clip(margin / C["tau"], -60, 60)))
    s = np.where((n < C["min_counts"]) | veto, np.minimum(s, C["ineligible_cap"]), s)
    # single precision could round a tiny positive margin down to 0.5 and lose the call
    return np.where((n >= C["min_counts"]) & (margin > 0) & ~veto, np.maximum(s, 0.5001), np.minimum(s, 0.5)).astype(np.float32)


def graded(n, margin, veto):
    """The same evidence per transcript. It does not saturate, so cells next to a vessel keep a middle score. Same hard calls."""
    n, margin, veto = (np.asarray(k) for k in (n, margin, veto))
    s = np.minimum(1, n / C["min_counts"]) / (1 + np.exp(-np.clip(margin / np.maximum(n, 1) / C["graded_tau"], -60, 60)))
    yes = (n >= C["min_counts"]) & (margin > 0) & ~veto
    return np.where(yes, np.maximum(s, 0.5001), np.minimum(s, C["ineligible_cap"])).astype(np.float32)


def matrix(bundle):
    """Cell by gene counts of assigned gene transcripts with qv >= 20, checked against Xenium's own totals."""
    from .likelihood import Matrix
    cells = pd.read_parquet(P["xenium"] / bundle / "cells.parquet")
    ids = pd.Index(cells.cell_id.astype(str))
    d = P["transcripts"] / bundle
    genes = pd.Index(sorted(x["type"]["data"]["name"] for x in json.loads((d / "gene_panel.json").read_text())["payload"]["targets"]
                            if x["type"]["descriptor"] == "gene"))
    f, x = pq.ParquetFile(d / "transcripts.parquet"), sparse.csr_matrix((len(ids), len(genes)), dtype=np.int64)
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["cell_id", "feature_name", "qv", "is_gene"])
        t = t.filter(pc.and_(pc.greater_equal(t["qv"], 20), t["is_gene"]))
        c, g = (t[k].combine_chunks().dictionary_encode() for k in ("cell_id", "feature_name"))
        text = lambda a: [k.decode() if isinstance(k, bytes) else k for k in a.dictionary.to_pylist()]
        ci, gi = ids.get_indexer(text(c))[c.indices.to_numpy()], genes.get_indexer(text(g))[g.indices.to_numpy()]
        k = ci >= 0
        x = x + sparse.coo_matrix((np.ones(k.sum(), np.int64), (ci[k], gi[k])), shape=x.shape).tocsr()
    if not np.array_equal(np.asarray(x.sum(1)).ravel(), cells.transcript_counts.to_numpy()):
        raise RuntimeError(f"Counts differ from cells.parquet in {bundle}")
    x.sum_duplicates()
    return Matrix(ids, genes, x)


def run(bundle):
    """One table per Xenium region: cell_id, n, margin, veto, score, blood."""
    dst = CACHE / "calls" / f"{bundle}.parquet"
    if not dst.exists():
        from .likelihood import Caller
        d = Caller.load(ROOT / "results/rna_review/profiles.npz")(matrix(bundle))
        d["score"] = score(d.n, d.margin, d.veto)
        if not np.array_equal(d.score > C["hard"], d.blood):
            raise RuntimeError("Score and call disagree")
        dst.parent.mkdir(parents=True, exist_ok=True)
        d.to_parquet(dst)
    return pd.read_parquet(dst)

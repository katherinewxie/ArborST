"""Cell calls for a new human Xenium section measured with the hAtlas v1.1 5K panel.

run.sh make_calls /absolute/path/to/xenium_output calls.csv
The folder must hold cells.parquet, transcripts.parquet and gene_panel.json. Other panels or species need their own classifier:
any table with cell_id, score (0 to 1) and blood (true or false) works, as long as the score is on a scale like `graded` in calls.py.
"""
import sys
from pathlib import Path

from .calls import C, graded, matrix
from .common import ROOT

if __name__ == "__main__":
    from .likelihood import Caller
    folder = Path(sys.argv[1])
    if not folder.is_absolute():
        raise SystemExit("Give the absolute path of the folder")
    d = Caller.load(ROOT / "results/rna_review/profiles.npz")(matrix(folder))
    d["score"] = graded(d.n, d.margin, d.veto)
    assert ((d.score > C["hard"]) == d.blood).all()
    d[["cell_id", "score", "blood"]].to_csv(sys.argv[2], index=False)
    print(f"{len(d)} cells, {int(d.blood.sum())} blood endothelial -> {sys.argv[2]}")

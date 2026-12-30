"""Blood-only Method A on a 1 µm grid. See README.md for the historical comparator."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import label
from shapely.geometry import Polygon

from .geometry import GeometryConfig, reconstruct_lineage_geometry, repair_polygon


def predict(cells, nuclei, shape, origin=(0., 0.), gap=4., support=None):
    """Use ordered (cell ID, polygon) pairs and non-endothelial nucleus polygons in µm."""
    if not np.isfinite(gap) or gap <= 0 or not np.isfinite(origin).all():
        raise ValueError("Expected a positive gap and finite image origin")
    if len(shape) != 2 or min(shape) <= 0 or (support is not None and support.shape != tuple(shape)):
        raise ValueError("Check height, width and support shape")
    r = reconstruct_lineage_geometry(cells, nuclei, shape, *origin,
                                     excluded_mask=None if support is None else ~support.astype(bool),
                                     cfg=GeometryConfig(gap_limit_um=gap))
    wall, raw, lumen = r["wall_repaired"], r["wall_raw"], r["lumen"]
    instance, _ = label(wall | lumen, np.ones((3, 3), bool))
    return dict(wall=wall, cell_evidence=raw, inferred=wall & ~raw, lumen=lumen,
                instance=instance, x0_um=origin[0], y0_um=origin[1], pixel_um=1., gap_um=gap)


# Steele atlas classes used by the historical geometry pipeline.
BLOOD_LABELS = frozenset({"VE1_Art", "VE2", "VE3_Ven", "VE3_Ven_APLN+", "VE4_Cap"})


def cell_sets(calls):
    """Return wall candidates and cells whose nuclei can block a bridge, for one section."""
    if "cell_id" not in calls or calls.cell_id.isna().any() or calls.cell_id.duplicated().any():
        raise ValueError("Need one nonmissing cell_id per call in this section")
    if "blood" in calls:
        if not calls.blood.isin([True, False]).all():
            raise ValueError("Expected a boolean blood flag")
        positive = calls.blood.astype(bool)
        other = ~positive
    elif "lvl5_annotation" in calls:
        labels = calls.lvl5_annotation.astype("string").str.strip()
        positive = labels.isin(BLOOD_LABELS)
        # The atlas excluded LE from both the blood set and non-endothelial obstacles.
        other = ~positive & labels.ne("LE").fillna(False)
    else:
        raise ValueError("Need either blood flags or Steele lvl5_annotation labels")
    return set(calls.loc[positive, "cell_id"]), set(calls.loc[other, "cell_id"])


def table(path):
    if path.suffix == ".parquet":
        frame = pd.read_parquet(path)
        frame["cell_id"] = frame.cell_id.map(lambda x: x.decode() if isinstance(x, bytes) else str(x), na_action="ignore")
    else:
        frame = pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",", dtype={"cell_id": str})
    if frame.cell_id.isna().any():
        raise ValueError(f"Missing cell IDs in {path}")
    return frame


def polygons(frame):
    keys = ["cell_id", "label_id"] if "label_id" in frame else "cell_id"
    for _, vertices in frame.groupby(keys, sort=False, dropna=False):
        xy = vertices[["vertex_x", "vertex_y"]].to_numpy(float)
        if not np.isfinite(xy).all():
            raise ValueError("Non-finite boundary coordinates")
        if len(xy) >= 3:
            polygon = repair_polygon(Polygon(xy))
            if polygon is not None:
                yield vertices.cell_id.iloc[0], polygon


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cells", "nuclei", "calls", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--shape", type=int, nargs=2, metavar=("HEIGHT", "WIDTH"), required=True)
    p.add_argument("--origin", type=float, nargs=2, metavar=("X", "Y"), default=(0., 0.))
    p.add_argument("--support", type=Path, help="Optional boolean .npy with the same shape")
    p.add_argument("--gap", type=float, choices=[2., 4., 8.], default=4.)
    a = p.parse_args()
    calls = table(a.calls)
    try:
        positive, negative = cell_sets(calls)
    except ValueError as exc:
        p.error(str(exc))
    cells, nuclei = table(a.cells), table(a.nuclei)
    if not calls.cell_id.isin(cells.cell_id).any():
        p.error("No cell ID matches the call table")
    if positive and not cells.cell_id.isin(positive).any():
        p.error("No blood cell ID matches the cell boundaries")
    blood = list(polygons(cells[cells.cell_id.isin(positive)]))
    other = [g for _, g in polygons(nuclei[nuclei.cell_id.isin(negative)])]
    support = np.load(a.support, allow_pickle=False) if a.support else None
    if support is not None and support.dtype != bool:
        p.error("Expected a boolean support array")
    np.savez_compressed(a.out, **predict(blood, other, tuple(a.shape), a.origin, a.gap, support))


if __name__ == "__main__":
    main()

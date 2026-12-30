"""Replay the illustrated Steele profiles from the original registered images and test maps."""
from __future__ import annotations

import argparse
import io
from itertools import groupby
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from method_h_morphology import common as study

from . import prepare_fields as pf
from . import profile_records as pr
from . import wall_records as wr


def check_exclusions(rows, section, x, y):
    """Keep the illustrated squares separate from every private 400 µm review window."""
    boxes = {(float(r["x_um"]), float(r["y_um"])) for r in rows if r["section"] == section}
    wr.require(boxes, f"missing exclusion windows for {section}")
    x, y = x * study.PITCH, y * study.PITCH
    for left, top in boxes:
        wr.require(x + pr.SIDE_UM <= left or x >= left + 400 or
                   y + pr.SIDE_UM <= top or y >= top + 400, "overlap with blinded review")


def maps(semantic, target, layers):
    images = {"target": target.astype(np.uint8) * 255}
    for code, (wall, lumen) in {**layers, "L": (semantic == 2, semantic == 1)}.items():
        rgb = np.zeros((*semantic.shape, 3), dtype=np.uint8)
        if code == "L":
            rgb[semantic == 255] = pf.UNDECIDED
        rgb[wall], rgb[lumen] = pf.WALL, pf.LUMEN
        images[code] = rgb
    return images


def prepare(cache, exclusions):
    root, out = study.ROOT, study.OUT
    manifest = wr.rows(root / wr.MANIFEST)
    archive = pf.steele_bundles()
    folds = study.folds()
    scored = wr.select_sections(out, folds, wr.read(out / "comparison/summary.json"))
    settings = {k: {r["section"]: r["setting"] for r in rows} for k, rows in scored.items()}
    chosen = pr.selected()
    records, images = {}, {}
    wr.require(study.PITCH == .5 and study.LABELS == pr.LABELS.name, "profile grid or labels")
    for s, group in groupby(sorted((s, n, k) for k, (s, n) in chosen.items()), key=lambda r: r[0]):
        fold, = (f for f in folds if s in f["scored_sections"])
        info = study.info(s)
        wr.require(info["section_id"] == s and info["donor_id"] == fold["test"] and study.scored(s), s)
        labels = root / pr.LABELS / s
        with np.load(labels / "instance.npz") as z:
            instance = z["a"]
        with np.load(labels / "semantic.npz") as z:
            semantic = z["a"]
        dapi = np.load(cache / "align" / f"{s}.xenium_dapi.npy", mmap_mode="r")
        lo, hi = np.percentile(dapi[::23, ::23], (5, 99.7))
        gap, tau = int(settings["A"][s]), settings["H"][s]
        a, h = pf.predictions(s, fold["fold"], gap)
        wr.require(semantic.shape == instance.shape == dapi.shape == h.shape[1:] == study.shape(s),
                   s + " alignment")
        for _, number, name in group:
            row = pr.source(root, s, number)
            x, y = pr.origin(row)
            check_exclusions(exclusions, s, x, y)
            w = np.s_[y:y+pr.SIDE, x:x+pr.SIDE]
            target = instance[w] == number
            wr.require(target.shape == (pr.SIDE, pr.SIDE) and row["donor"] == fold["test"] and
                       target.sum() == 4 * row["area_um2"] and
                       (target & (semantic[w] == 1)).sum() == 4 * row["lumen_um2"], name)
            item = {"name": name, **{k: row[k] for k in
                    ("section", "donor", "vessel", "tier", "shape", "area_um2", "lumen_um2")}}
            item.update(axis_ratio=pr.shape(target), x_px=x, y_px=y, x_um=info["x_origin_um"] + x * study.PITCH,
                        y_um=info["y_origin_um"] + y * study.PITCH, gap_um=gap, threshold=tau)
            physical = wr.physical_section(manifest, item, pr.SIDE_UM)
            wr.require(physical["bundle"] == info["xenium_bundle"] and
                       any(d == row["donor"] and sample.startswith(physical["block"] + "-")
                           for d, sample in archive[physical["bundle"]]), name + " Steele skin file list")
            item["physical_section"] = physical["section"]
            records[name] = item
            layers = pf.profile_layers(a, h, x, y, tau, side=pr.SIDE)
            tiles = maps(semantic[w], target, layers)
            level = (dapi[w].astype(np.float32) - lo) / max(hi - lo, 1)
            tiles.update(protein=pf.protein(cache, s, w), dapi=(np.clip(level, 0, 1) ** .7 * 255).astype(np.uint8))
            images[name] = {k: pf.webp(tiles[k], 90 if k in ("protein", "dapi") else 101) for k in pr.PLANES}
        del a, h, semantic, instance
        print(f"Verified {s}", flush=True)

    stream = io.BytesIO()
    with ZipFile(stream, "w") as z:
        for name in chosen:
            for k in pr.PLANES:
                z.writestr(ZipInfo(f"{name}/{k}.webp"), images[name][k])
    return {"profiles.json": pr.index([records[n] for n in chosen]), "profiles.zip": stream.getvalue()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Private registered images root")
    parser.add_argument("--exclusions", type=Path, required=True, help="Private review window locations TSV")
    parser.add_argument("--check", action="store_true", help="Require identical output bytes without writing")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    files = prepare(args.cache, wr.rows(args.exclusions))
    folder = study.ROOT / pr.FOLDER
    if not args.check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = folder / name
        if not args.check:
            path.write_bytes(data)
        wr.require(path.read_bytes() == data, f"profile asset mismatch at {name}")
    digest = pr.digest(study.ROOT)
    print("Steele profile digest", digest)
    if args.check:
        wr.require(digest == pr.DIGEST, "profile digest")


if __name__ == "__main__":
    main()

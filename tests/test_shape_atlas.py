"""Independent checks on the 12 illustrative profiles, without access to private slides."""
import io
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from reporting import profile_records as pr
from reporting import shapes
from reporting import wall_records as wr

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / pr.FOLDER


def test_section_shapes_are_two_examples_per_type_from_held_out_skin():
    out = ROOT / wr.OUT
    folds = wr.read(out / "folds.json")
    scored = wr.select_sections(out, folds, wr.read(out / "comparison/summary.json"))
    gallery = pr.gallery(ROOT, scored)
    assert gallery["tissue"] == "human skin" and gallery["study"] == "Steele et al."
    assert gallery["accession"] == "S-BIAD3788"
    assert gallery["width_px"] == 2 * gallery["side_um"] == 384
    items = gallery["items"]
    kinds = ["round", "oval", "long", "ribbon", "arc", "fork"]
    assert list(shapes.GUIDE) == kinds
    assert {g["preset"] for g in shapes.GUIDE.values() if "preset" in g} == {
        "across", "oblique", "along", "graze"}
    assert len(items) == len({(r["section"], r["vessel"]) for r in items}) == 12
    assert len({r["section"] for r in items}) == len({r["physical_section"] for r in items}) == 8
    assert len({r["donor"] for r in items}) == 6
    assert Counter(r["name"].split("-")[0] for r in items) == {k: 2 for k in kinds}
    for r in items:
        kind = r["name"].split("-")[0]
        assert r["tier"] == "A" and r["donor"] + "-SKI-" in r["section"]
        fold, = (f for f in folds if r["section"] in f["scored_sections"])
        assert r["donor"] == fold["test"] != fold["validation"] and r["donor"] not in fold["train"]
        assert r["gap_um"] == 8 and r["threshold"] in (.3, .4, .5, .6, .7)
        assert (r["lumen_um2"] > 0) == (kind in ["round", "oval", "long"])
        if kind == "round":
            assert r["axis_ratio"] < 1.2
        elif kind in ("oval", "long"):
            assert r["axis_ratio"] > 2
        elif kind == "ribbon":
            assert r["axis_ratio"] > 8


def test_display_masks_are_lossless_and_centered_in_both_views():
    items = wr.read(PROFILE / "profiles.json")["items"]
    assert pr.digest(ROOT) == pr.DIGEST
    wall, lumen = (255, 60, 60), (0, 200, 255)
    with ZipFile(PROFILE / "profiles.zip") as archive:
        assert len(archive.namelist()) == 72
        for r in items:
            name = r["name"]
            planes = {}
            for plane in ("L", "A", "H", "target"):
                with Image.open(io.BytesIO(archive.read(f"{name}/{plane}.webp"))) as image:
                    planes[plane] = np.asarray(image.convert("RGB"))
                assert planes[plane].shape == (384, 384, 3)
            target = planes["target"]
            assert np.all((target == 0) | (target == 255))
            mask = np.all(target == 255, axis=2)
            pixel_count = mask.sum()
            assert .25 * pixel_count == r["area_um2"]
            assert .25 * np.all(planes["L"][mask] == lumen, axis=1).sum() == r["lumen_um2"]
            assert np.all(np.all(planes["L"][mask] == lumen, axis=1) |
                          np.all(planes["L"][mask] == wall, axis=1))
            half = shapes.GUIDE[name.split("-")[0]]["span"]
            assert mask[192-half:192+half, 192-half:192+half].sum() == pixel_count
            coords = np.argwhere(mask)
            singular = np.linalg.svd(coords - coords.mean(axis=0), compute_uv=False)
            assert r["axis_ratio"] == pytest.approx(singular[0]/singular[1], abs=.00051)
            for k in ("A", "H"):
                a = planes[k]
                assert (np.all(a == wall, axis=2) | np.all(a == lumen, axis=2) |
                        np.all(a == 0, axis=2)).all()
    # The first oblique example intentionally retains the empty A prediction.
    with ZipFile(PROFILE / "profiles.zip") as archive, archive.open("oval-1/A.webp") as f:
        assert not np.asarray(Image.open(f).convert("RGB"))[104:280, 104:280].any()

"""Twelve illustrated Steele skin profiles. Recheck the displayed geometry without slides."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pyarrow import parquet

from . import wall_records as wr

FOLDER = Path("outputs/steele_profiles")
SIDE_UM = 192
SIDE = 2 * SIDE_UM  # Registered grid spacing in µm is 0.5 on both axes.
PLANES = ("protein", "dapi", "L", "A", "H", "target")
# Selected by inspecting the protein stain and proxy, before opening the method maps.
# Each key is a teaching label for the 2D outline, never a measured cutting plane.
PICKS = {
    "round": (("BK21-SKI-27-FO1-S11-C1", 187), ("BK27-SKI-27-FO-5-S9-D1", 506)),
    "oval": (("BK27-SKI-27-FO-1-S6-C1", 593), ("BK27-SKI-27-FO-5-S9-D1", 650)),
    "long": (("BK27-SKI-27-FO-1-S6-C1", 614), ("CE3-SKI-28-FO-1-S25-D1", 114)),
    "ribbon": (("BK23-SKI-27-FO-1-S8-B1", 573), ("BK30-SKI-28-FO-1-S14-C2", 680)),
    "arc": (("CE4-SKI-27-FO-1-S25-S29-S32", 1036), ("BK30-SKI-28-FO-1-S14-C2", 1029)),
    "fork": (("BK30-SKI-28-FO-1-S6-B2", 540), ("BK21-SKI-27-FO1-S11-C1", 167)),
}
LABELS = wr.OUT / "labels/v1_reviewed"
DIGEST = "ed92fedf5bb249b27a7b2f41da4d71a16e2ba0ea2ad050285edd73dc638fb870"


def selected():
    return {f"{kind}-{n}": key for kind, pair in PICKS.items() for n, key in enumerate(pair, start=1)}


def inputs(root):
    labels = {root / LABELS / s / "vessels.parquet" for s, _ in selected().values()}
    return [root / FOLDER / "profiles.json", root / FOLDER / "profiles.zip", *sorted(labels)]


def digest(root):
    checksum = hashlib.sha256()
    for f in inputs(root)[:2]:
        checksum.update(hashlib.sha256(f.read_bytes()).digest())
    return checksum.hexdigest()


def source(root, section, number):
    path = root / LABELS / section / "vessels.parquet"
    table = parquet.read_table(path, filters=[("vessel", "=", number)])
    row, = table.to_pylist()
    wr.require(row["section"] == section and row["status"] == "blood" and row["tier"] == "A",
               f"blood profile {section} {number}")
    return row


def origin(row):
    return (row["x0"] + row["w"] // 2 - SIDE // 2, row["y0"] + row["h"] // 2 - SIDE // 2)


def shape(target):
    """Major/minor RMS spread of the filled profile, including any enclosed lumen."""
    y, x = np.where(target)
    small, large = np.linalg.eigvalsh(np.cov([x, y]))
    wr.require(small > 0, "degenerate profile")
    return round(float(np.sqrt(large / small)), 3)


def index(items):
    obj = {"study": "Steele et al.", "accession": wr.ACCESSION, "tissue": "human skin",
           "side_um": SIDE_UM, "width_px": SIDE, "items": items}
    return (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()


def gallery(root, scored):
    folder = root / FOLDER
    wr.require(digest(root) == DIGEST, "profile display changed")
    data = wr.read(folder / "profiles.json")
    items = data["items"]
    picks = selected()
    wr.require(index(items) == (folder / "profiles.json").read_bytes() and
               [r["name"] for r in items] == list(picks), "profile set or dimensions")
    sections = wr.rows(root / wr.MANIFEST)
    settings = {k: {r["section"]: r for r in v} for k, v in scored.items()}
    with ZipFile(folder / "profiles.zip") as archive:
        wr.require(sorted(archive.namelist()) == sorted(f"{n}/{p}.webp" for n in picks for p in PLANES),
                   "profile image names")
        for r in items:
            name = r["name"]
            s, number = picks[name]
            row = source(root, s, number)
            for key in ("section", "donor", "vessel", "area_um2", "lumen_um2", "tier", "shape"):
                wr.require(r[key] == row[key], f"{name} {key}")
            x, y = origin(row)
            wr.require((r["x_px"], r["y_px"]) == (x, y) and
                       wr.physical_section(sections, r, SIDE_UM)["section"] == r["physical_section"],
                       name + " physical section")
            for code, key in (("A", "gap_um"), ("H", "threshold")):
                test = settings[code][s]
                wr.require(test["donor"] == row["donor"] and test["setting"] == r[key],
                           name + " held-out settings")

            def plane(code, name=name):
                with archive.open(f"{name}/{code}.webp") as stream:
                    return np.asarray(Image.open(stream).convert("RGB"))

            mask = plane("target")[:, :, 0] == 255
            lumen = np.all(plane("L") == [0, 200, 255], axis=2)
            wr.require(int(mask.sum()) == 4 * row["area_um2"] and
                       int((mask & lumen).sum()) == 4 * row["lumen_um2"] and
                       r["axis_ratio"] == shape(mask), name + " reference geometry")
            y0, x0 = np.where(mask)
            wr.require((x + x0.min(), y + y0.min(), np.ptp(x0) + 1, np.ptp(y0) + 1) ==
                       (row["x0"], row["y0"], row["w"], row["h"]), name + " profile position")
            r["images"] = {k: wr.webp_data(archive.read(f"{name}/{k}.webp"), (SIDE, SIDE), f"{name} {k}")
                           for k in PLANES}
    return data

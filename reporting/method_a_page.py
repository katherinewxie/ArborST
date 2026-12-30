"""How geometry turns cell calls into a Method A map.

The normal build reruns the live implementation on small, de-identified cutouts
of verified Steele fields. See --help for optional regeneration from private inputs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
from html import escape
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import numpy as np
from PIL import Image
from pyarrow import parquet
from scipy.stats import t
from shapely import Polygon, box, get_parts
from shapely.ops import nearest_points, polylabel

from method_a import geometry, predict

if __package__:
    from . import wall_records as wr
else:
    import wall_records as wr

TITLE = "Method A · Blood vessel geometry"
NAV = {
    "top": "ArborST",
    "geometry": "Geometry",
    "tissue": "Tissue",
    "evidence": "Results",
    "sources": "Sources",
}
SHOTS = ("geometry", "tissue", "evidence")
ASSETS = Path("outputs/steele_geometry")
SKIN = Path("outputs/steele_skin")
SCORES = wr.OUT / "comparison/reference_scores.parquet"
FOLDS = wr.OUT / "folds.json"
VECTORS = "cutouts.json"
GAPS = (2, 4, 8)
METRICS = {
    "wall_dice": "Wall Dice",
    "wall_precision": "Wall precision",
    "wall_recall": "Wall recall",
    "f1": "Profile F1",
}
# Fixed explanatory windows in Xenium µm, each inside one of the 26 released fields.
# Only the illustrations use these locations. The score table uses every scored section.
WINDOWS = {
    "BK27_d1": (3672, 4618, 54, 44),
    "BK27_2": (1619, 3434, 28, 22),
    "BK22_1": (2964, 4952, 52, 44),
    "BK21_1": (3749, 1037, 44, 36),
    "BK51_d1": (606, 3794, 32, 26),
}
CASES = {
    "BK27_d1": "Closing a loop",
    "BK27_2": "Joining two cells",
    "BK22_1": "A nucleus in the way",
    "BK21_1": "Parallel cells",
    "BK51_d1": "Too costly to join",
}
CHANNELS = ("protein", "dapi", "A", "L")


def inputs(root: Path) -> list[Path]:
    return [
        root / ASSETS / VECTORS,
        root / ASSETS / "gap_scores.tsv",
        root / SCORES,
        root / FOLDS,
        root / wr.MANIFEST,
        root / SKIN / "fields.json",
        root / SKIN / "by_donor.tsv",
        *(root / SKIN / (key + ".zip") for key in WINDOWS),
        root / "method_a/geometry.py",
        root / "method_a/predict.py",
    ]


def check(ok, message):
    if not ok:
        raise ValueError(f"Method A page: {message}")


def field_records(root):
    source = wr.read(root / SKIN / "fields.json")
    check(
        source["accession"] == "S-BIAD3788"
        and source["size_um"] == 320
        and source["tissue"] == "human skin"
        and len(source["items"]) == 26,
        "field study or dimensions",
    )
    records = {r["name"]: r for r in source["items"]}
    manifest = wr.rows(root / wr.MANIFEST)
    for name, (x, y, w, h) in WINDOWS.items():
        row = records[name]
        check(wr.physical_section(manifest, row)["section"] == row["physical_section"], name)
        check(
            0 <= x - row["x_um"] <= 320 - w and 0 <= y - row["y_um"] <= 320 - h,
            f"outside released field {name}",
        )
    return records


def nearby(path, ids, bounds, pad):
    """Retain complete boundaries around the padded polygon window."""
    x1, y1, x2, y2 = bounds.buffer(pad + 12).bounds
    frame = predict.table(path)
    hit = frame.vertex_x.between(x1, x2) & frame.vertex_y.between(y1, y2)
    ids = ids & set(frame.loc[hit, "cell_id"])
    return list(predict.polygons(frame[frame.cell_id.isin(ids)]))


def relative(p, x, y):
    return [[u - x, v - y] for u, v in list(p.exterior.coords)[:-1]]


def boundary_cutouts(root, atlas, xenium):
    """Optional private replay. Keep anonymous local display vectors only.

    Tissue support and all nearby obstacles come from the same sample as the A
    masks. Each comparison below uses the current blood-only method. It checks
    the local replay against a larger area and against the original native masks.
    """
    import h5py
    import pandas as pd

    fields = field_records(root)
    with h5py.File(atlas) as f:

        def values(key):
            column = f["obs"][key]
            return pd.Categorical.from_codes(column["codes"][:], column["categories"].asstr()[:])

        calls = pd.DataFrame({k: values(k) for k in ("sample_id", "cell_id", "lvl5_annotation")})

    cutouts = {}
    for name, (x, y, w, h) in WINDOWS.items():
        section = fields[name]["section"]
        folder = root / "data/derived"
        meta = wr.read(folder / "registration" / section / "qc_summary.json")
        check(meta["section_id"] == section and meta["donor_id"] == fields[name]["donor"], name)
        xb, yb = x - meta["x_origin_um"], y - meta["y_origin_um"]
        check(xb.is_integer() and yb.is_integer() and meta["pixel_size_um"] == 1, "section grid")
        i, j = int(yb), int(xb)
        pos, other = predict.cell_sets(calls[calls.sample_id == section])
        bounds = box(x, y, x + w - 1, y + h - 1)
        pad = 24

        bundle = xenium / meta["xenium_bundle"]
        cells = nearby(bundle / "cell_boundaries.parquet", pos, bounds, pad)
        nuclei = [n for _, n in nearby(bundle / "nucleus_boundaries.parquet", other, bounds, pad)]
        selected = [p for _, p in cells if p.intersects(bounds)]
        check(all(bounds.contains(p) for p in selected), f"{name} truncates a cell")
        with np.load(folder / "predictors" / section / "predictors.npz") as z:
            support = z["tissue_mask"][i - pad : i + h + pad, j - pad : j + w + pad].astype(bool)
        window = np.s_[pad : pad + h, pad : pad + w]
        parts = [part for p in nuclei for part in get_parts(p.intersection(bounds)) if part.area > 0]
        check(all(p.geom_type == "Polygon" for p in parts), f"clipped nucleus in {name}")
        sample = {
            "cells": [relative(p, x, y) for p in selected],
            "nuclei": [relative(p, x, y) for p in parts],
            "outside_yx": np.argwhere(~support[window]).tolist(),
        }
        for gap in GAPS:
            large = predict.predict(cells, nuclei, support.shape, (x - pad, y - pad), gap, support)
            local = replay(name, sample, gap)[0]
            path = folder / "geometry_cache" / section / f"ArborST-A_g{gap}" / section / "masks.npz"
            with np.load(path) as masks:
                for key, code in (
                    ("wall", "blood_wall"),
                    ("cell_evidence", "blood_wall_raw"),
                    ("lumen", "blood_lumen"),
                ):
                    check(np.array_equal(local[key], large[key][window]), f"padded {name} {gap} {key}")
                    original = masks[code][i : i + h, j : j + w].astype(bool)
                    check(np.array_equal(local[key], original), f"archived {name} {gap} {key}")
        cutouts[name] = sample
    return (json.dumps(cutouts, allow_nan=False, separators=(",", ":")) + "\n").encode()


def replay(name, sample, gap):
    """Use the public prediction API and independently recover its decision log."""
    w, h = WINDOWS[name][2:]
    cells = [(str(i + 1), Polygon(p)) for i, p in enumerate(sample["cells"])]
    nuclei = [Polygon(p) for p in sample["nuclei"]]
    check(
        all(p.is_valid and box(0, 0, w - 1, h - 1).covers(p) for p in [*nuclei, *(g for _, g in cells)]),
        f"bad local geometry {name}",
    )
    support = np.ones((h, w), dtype=bool)
    for y, x in sample["outside_yx"]:
        support[y, x] = False
    masks = predict.predict(cells, nuclei, (h, w), gap=gap, support=support)
    details = geometry.reconstruct_lineage_geometry(
        cells, nuclei, (h, w), 0, 0, excluded_mask=~support, cfg=geometry.GeometryConfig(gap_limit_um=gap)
    )
    for key, layer in (("wall", "wall_repaired"), ("cell_evidence", "wall_raw"), ("lumen", "lumen")):
        check(np.array_equal(masks[key], details[layer]), f"prediction differs from edge run {name} {gap}")
    return masks, details


def score_export(root):
    """Reduce the archived comparison to the three gap settings for A alone."""
    columns = ["section", "donor", "setting", "tp", "fp", "fn", *METRICS]
    table = parquet.read_table(
        root / SCORES, columns=columns, filters=[("method", "=", "A"), ("role", "=", "test")]
    )
    stream = io.StringIO()
    writer = csv.DictWriter(stream, delimiter="\t", fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(sorted(table.to_pylist(), key=lambda r: (r["donor"], r["section"], r["setting"])))
    return stream.getvalue().encode()


def gap_study(root):
    """Verify training-only gap selection and use donors, never fields, as replicates."""
    check(score_export(root) == (root / ASSETS / "gap_scores.tsv").read_bytes(), "A score table changed")
    records = wr.rows(root / ASSETS / "gap_scores.tsv")
    folds = wr.read(root / FOLDS)
    donors = sorted(f["test"] for f in folds)
    matched = {s: f["test"] for f in folds for s in f["scored_sections"]}
    check(len(records) == 48 and len(matched) == 16 and len(set(donors)) == 9, "study dimensions")
    for r in records:
        r["gap"] = int(float(r["setting"]))
        tp, fp, fn = (int(r[k]) for k in ("tp", "fp", "fn"))
        wr.close(2 * tp / (2 * tp + fp + fn), r["f1"], "profile F1")
        p, q = float(r["wall_precision"]), float(r["wall_recall"])
        wr.close(2 * p * q / (p + q), r["wall_dice"], "wall Dice")
    totals = {}
    for gap in GAPS:
        rows = [r for r in records if r["gap"] == gap]
        check({r["section"]: r["donor"] for r in rows} == matched, "unpaired gap results")
        totals[gap] = {k: sum(int(r[k]) for r in rows) for k in ("tp", "fp", "fn")}
    check(len({r["tp"] + r["fn"] for r in totals.values()}) == 1, "reference count changed")
    published = {r["donor"]: r for r in wr.rows(root / SKIN / "by_donor.tsv") if r["method"] == "A tuned"}
    metrics = {}
    for key, label in METRICS.items():
        values = {}
        for d in donors:
            values[d] = [
                mean(float(r[key]) for r in records if r["donor"] == d and r["gap"] == gap) for gap in GAPS
            ]
            wr.close(values[d][-1], published[d][key], f"reported A, {d}, {key}", 5.1e-6)
        means = [mean(v) for v in zip(*values.values())]
        change = [v[-1] - v[0] for v in values.values()]
        delta = mean(change)
        half = float(t.ppf(0.975, len(change) - 1) * stdev(change) / math.sqrt(len(change)))
        metrics[key] = {
            "label": label,
            "values": values,
            "means": means,
            "delta": delta,
            "lo": delta - half,
            "hi": delta + half,
        }
    for f in folds:
        train = f["train"]
        check(len(train) == 7 and set(train) == set(donors) - {f["test"], f["validation"]}, "fold split")
        scores = {g: round(mean(metrics["f1"]["values"][d][i] for d in train), 6) for i, g in enumerate(GAPS)}
        check(max([4, 2, 8], key=scores.get) == 8, f"training gap for {f['test']}")
    check(all(v[0] < v[1] < v[2] for v in metrics["wall_dice"]["values"].values()), "Dice direction")
    check(totals[8]["tp"] < totals[4]["tp"] and totals[8]["fp"] < totals[4]["fp"], "profile counts")
    return metrics, totals


def mask_path(mask):
    """Exact unit squares centered at the integer sample positions used by Method A."""
    commands = []
    for y, row in enumerate(mask):
        transitions = np.flatnonzero(np.diff(np.pad(row.astype(np.int8), 1))).reshape(-1, 2)
        commands.extend(f"M{a - 0.5:g},{y - 0.5:g}h{b - a}v1h{a - b}Z" for a, b in transitions)
    return "".join(commands)


def points(p):
    return " ".join(f"{x:.4f},{y:.4f}" for x, y in p)


def cell_layers(sample, details, width):
    """Use principal directions from the implementation, with display-length line segments."""
    cells, axes, badges = [], [], []
    for c in details["measured_cells"]:
        p, u, v = c["polygon"], c["cx"], c["cy"]
        cells.append(f'<polygon class="ma-cell" points="{points(p.exterior.coords)}"/>')
        seat = polylabel(p, tolerance=0.05)
        badges.append(
            f'<text x="{seat.x:.3f}" y="{seat.y:.3f}" font-size="{width * 0.051:.3f}">{c["cell_id"]}</text>'
        )
        angle, radius = c["theta_rad"], c["lam1"] ** 0.5
        dx, dy = math.cos(angle) * radius, math.sin(angle) * radius
        axes.append(f'<path class="ma-axis" d="M{u - dx:.3f} {v - dy:.3f}L{u + dx:.3f} {v + dy:.3f}"/>')
    nuclei = "".join(f'<polygon class="ma-nucleus" points="{points(p)}"/>' for p in sample["nuclei"])
    cells = "".join(cells)
    excluded = "".join(
        f'<rect class="ma-excluded" x="{x - 0.5}" y="{y - 0.5}" width="1" height="1"/>'
        for y, x in sample["outside_yx"]
    )
    return {
        "cells": cells,
        "background": excluded + nuclei + cells,
        "axes": "".join(axes),
        "badges": "".join(badges),
    }


def edge_records(run, full):
    """Every non-contact pair in range at 8 µm, including pairs outside a shorter search."""

    def candidates(d):
        return {(e["i"], e["j"]): e for e in d["accepted_edges"] + d["rejected_edges"] if e["d_um"] > 0.5}

    search = candidates(run)
    cells = full["measured_cells"]
    result = []
    for (i, j), edge in candidates(full).items():
        a, b = cells[i], cells[j]
        left, right = nearest_points(a["polygon"], b["polygon"])
        active = search.get((i, j))
        why = active.get("reason", "accepted") if active else "distance"
        check(
            why in ("distance", "accepted", "nuclear_obstruction", "parallel_vessel_bridge", "cost_exceeded"),
            f"unillustrated decision {why}",
        )
        result.append(
            {
                "pair": f"{i + 1}–{j + 1}",
                "gap": edge["d_um"],
                "code": why,
                "blocked": active.get("b_ij") if active else None,
                "cost": active.get("cost") if active else None,
                "ends": [[left.x, left.y], [right.x, right.y]],
                "centers": [[a["cx"], a["cy"]], [b["cx"], b["cy"]]],
            }
        )
    # Show a rejection first when present. Keep pair order unchanged as the limit changes.
    result.sort(
        key=lambda r: (
            r["pair"] not in {f"{e['i'] + 1}–{e['j'] + 1}" for e in full["rejected_edges"]},
            r["gap"],
        )
    )
    return result


def box_reading(patch, label):
    """Report only what is visible on the matched half-micrometer display grid."""
    wall, other_wall = patch[:, :, 0] == 255, label[:, :, 0] == 255
    lumen, other_lumen = patch[:, :, 2] == 255, label[:, :, 2] == 255
    unresolved = (wall & (label[:, :, 0] == 70)).sum()
    if lumen.any():
        common = (lumen & other_lumen).sum()
        return (
            f"Of the {lumen.sum() / 4:g} µm² enclosed by A, {common / lumen.sum():.0%} overlaps the "
            f"lumen on the protein mask. The loop captures only {common / other_lumen.sum():.0%} "
            "of the labeled lumen inside the box."
        )
    if unresolved:
        return (
            f"The protein mask leaves {unresolved / wall.sum():.0%} of A’s wall unresolved. "
            "Gray pixels cannot confirm or contradict a proposed link."
        )
    shared = (wall & other_wall).sum()
    return (
        f"The protein mask supports {shared / wall.sum():.0%} of A’s wall, "
        f"but A covers only {shared / other_wall.sum():.0%} of the wall on the protein mask."
    )


def field_layers(root, row, masks):
    """Check each image against the field index and the current 8 µm cutout."""
    name = row["name"]
    with ZipFile(root / SKIN / f"{name}.zip") as z:
        files = {k: z.read(f"640/{k}.webp") for k in CHANNELS}
    a, label = (np.asarray(Image.open(io.BytesIO(files[k])).convert("RGB")) for k in ("A", "L"))
    x, y, w, h = WINDOWS[name]
    left, top = int((x - row["x_um"]) * 2), int((y - row["y_um"]) * 2)
    patch = a[top : top + h * 2, left : left + w * 2]
    for key, color in (("wall", (255, 60, 60)), ("lumen", (0, 200, 255))):
        expanded = masks[key].repeat(2, axis=0).repeat(2, axis=1)
        check(np.array_equal((patch == color).all(axis=2), expanded), f"registered A {name} {key}")
    pred = (a[:, :, 0] == 255) & (label[:, :, 0] != 70)
    ref = label[:, :, 0] == 255
    wr.close(2 * (pred & ref).sum() / (pred.sum() + ref.sum()), row["A_dice"], f"field Dice {name}")
    images = {k: wr.webp_data(data, (640, 640), name) for k, data in files.items()}
    return images, box_reading(patch, label[top : top + h * 2, left : left + w * 2])


def scenes(root):
    source = [ASSETS / VECTORS, SKIN / "fields.json", *(SKIN / f"{name}.zip" for name in WINDOWS)]
    digest = hashlib.sha256(b"".join(hashlib.sha256((root / f).read_bytes()).digest() for f in source))
    check(
        digest.hexdigest() == "cf4dbb7f98773a090572bb545ec33260ca38d911df20e8430f1531c2660614c8",
        "cutouts or original field images changed",
    )
    fields = field_records(root)
    cutouts = wr.read(root / ASSETS / VECTORS)
    check(list(cutouts) == list(WINDOWS), "unexpected cutout")
    result = {}
    for name, sample in cutouts.items():
        row = fields[name]
        x, y, w, h = WINDOWS[name]
        runs = {gap: replay(name, sample, gap) for gap in GAPS}
        layers = cell_layers(sample, runs[8][1], w)
        states = {}
        for gap, (masks, details) in runs.items():
            keys = ["cell_evidence", "inferred", "lumen"]
            states[gap] = {
                "edges": edge_records(details, runs[8][1]),
                "contacts": sum(e["is_contact"] for e in details["accepted_edges"]),
                "paths": {k: mask_path(masks[k]) for k in keys},
                "areas": {k: int(masks[k].sum()) for k in keys},
                "profiles": int(masks["instance"].max()),
            }
        images, reading = field_layers(root, row, runs[8][0])
        result[name] = {
            "width": w,
            "height": h,
            "x": x - row["x_um"],
            "y": y - row["y_um"],
            "section": row["physical_section"],
            "donor": row["donor"],
            "dice": row["A_dice"],
            "extra": row["A_extra"],
            "missed": row["A_missed"],
            "matched": row["A_matched"],
            "states": states,
            "layers": layers,
            "images": images,
            "observation": reading,
        }
    return result


SOURCES = """
<p>Human skin from <a href="https://doi.org/10.1038/s41591-026-04738-3">Steele et al.</a> ·
<a href="https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788">BioImage Archive S-BIAD3788</a> ·
<a href="../outputs/steele_skin/fields.json">Matched fields</a> ·
<a href="../outputs/steele_geometry/cutouts.json">Local display coordinates</a> ·
<a href="../outputs/steele_geometry/gap_scores.tsv">Method A by section and gap</a> ·
<a href="../outputs/method_h_morphology/folds.json">Donor splits</a></p>
<p><a href="../method_a/geometry.py">Geometry rules</a> ·
<a href="../method_a/predict.py">Blood vessel prediction</a> ·
<a href="../reporting/method_a_page.py">Figure and table generator</a></p>"""


def summary(root: Path) -> str:
    metrics, _ = gap_study(root)
    m = {k: v["means"][-1] for k, v in metrics.items()}
    return f"""<div><p class="eyebrow">Method A · Geometry</p>
    <h1>From cell outlines to vessel walls</h1>
    <p>Which gaps between blood endothelial cells should be bridged?
    Method A uses the cells’ shapes, spacing and nearby nuclei. It keeps the pixels
    it adds separate from the original cell evidence.</p></div>
    <div class="findings"><a href="#geometry">Try three gap limits on real tissue ↓</a>
    <p>Five close-ups from Steele human skin show how one decision can join fragments,
    leave a break or enclose a candidate lumen.</p>
    <p><a href="#evidence">Archived wall Dice &nbsp; {m["wall_dice"]:.3f}</a><br>
    With an 8 µm limit, {m["wall_precision"]:.1%} of mapped wall pixels overlapped the
    protein reference, but A recovered only {m["wall_recall"]:.1%} of the labeled wall.
    These are means over nine held-out donors.</p></div>"""


def choices():
    return "".join(
        f'<option value="{name}">{name.split("_")[0]} · {text}</option>' for name, text in CASES.items()
    )


def walkthrough():
    cfg = geometry.GeometryConfig()
    labels = ", ".join(sorted(predict.BLOOD_LABELS))
    controls = "".join(
        f'<button type="button" data-gap="{g}" aria-pressed="{str(g == 8).lower()}">{g} µm</button>'
        for g in GAPS
    )
    panels = "".join(
        f"""<div class="ma-panel"><h3><b>{i}</b>{title}</h3>
        <svg id="ma-{key}" role="img" aria-label="{title}"></svg>
        <p id="ma-{key}-cap"></p></div>"""
        for i, key, title in [
            (1, "cells", "Start with cell outlines"),
            (2, "tests", "Test each gap"),
            (3, "map", "Draw the profile"),
        ]
    )
    return f"""
    <section id="geometry">
      <p class="eyebrow">Step by step · Blood-only reconstruction</p>
      <h2>Should these cells connect?</h2>
      <p>Start with the three cells in BK27. Switch from 8 to 4 to 2 µm to see the loop open and
      the fragments separate. Then choose a different example to see why a short gap can still fail.</p>
      <figure aria-label="Geometry of selected Steele cells">
        <div class="ma-controls">
          <label>Example <select id="ma-case">{choices()}</select></label>
          <div class="ma-group" role="group" aria-label="Maximum gap">
            <b>Maximum gap</b>{controls}
          </div>
        </div>
        <div class="ma-panels">{panels}</div>
        <div class="ma-legend">
          <span><i class="ma-teal"></i>Cell evidence</span>
          <span><i class="ma-nuc"></i>Other nuclei</span>
          <span><i class="ma-gold"></i>Inferred wall</span>
          <span><i class="ma-blue"></i>Candidate lumen</span>
          <span><b>×</b>Rejected link</span>
          <span><b>┄</b>Beyond limit</span>
        </div>
        <figcaption id="ma-origin"></figcaption>
        <div class="ma-decision">
          <div class="ma-pick"><label for="ma-pair">Inspect a gap</label><select id="ma-pair"></select></div>
          <div aria-live="polite"><strong id="ma-outcome"></strong><p id="ma-reason"></p></div>
        </div>
      </figure>
      <p id="ma-reading"></p>
      <details><summary>What the method reads and what it infers</summary>
        <p>Give A the ordered cell and nucleus boundaries, a blood endothelial call for each cell, the image
        size and the physical origin of a single section. An optional mask identifies usable tissue.
        Coordinates are in µm. The command uses a 1 µm grid with a default gap limit of {cfg.gap_limit_um:g} µm.
        It needs no segmentation network, raw protein image or DAPI intensity values.</p>
        <p>The Steele comparison used five atlas labels for blood endothelial cells ({escape(labels)}).
        The atlas category LE contributes neither blood cells nor nuclear obstacles. When using boolean calls
        instead, all cells marked false can supply nuclear obstacles. Missing or incorrect calls can leave a
        real wall incomplete. <a href="method-h.html">Method H</a> uses a separate RNA classifier.</p>
        <p><code>cell_evidence</code> holds the part supported by selected cell polygons.
        <code>inferred</code> holds additional wall pixels from bridging and local closing.
        <code>wall</code> combines these sources. <code>lumen</code> records enclosed candidate spaces.
        <code>instance</code> labels eight-connected components of wall and lumen together.
        A single connected profile may contain more than one anatomical vessel.</p>
      </details>
      <details><summary>How distance, orientation and obstruction decide a link</summary>
        <p>A repairs invalid outlines and estimates a long axis from each polygon’s boundary vertices.
        With principal variances λ₁ ≥ λ₂, elongation <i>q</i> ≈ (λ₁ − λ₂) / (λ₁ + λ₂).
        A round cell has little directional influence. The pale line in the middle panel joins the selected
        centroids. The dark dashes show the principal axes. The gap itself is the shortest distance
        <i>d</i> between polygon edges.</p>
        <p>Pairs farther apart than the limit <i>g</i> never enter the search. For gaps above 0.5 µm,
        A samples tissue support along the shortest connection and rejects crossings of excluded tissue.
        It measures nuclear obstruction <i>b</i> by summing the overlap of other nuclei with a strip of
        radius {cfg.bridge_half_width_um:g} µm and dividing by strip area, capped at one.
        It skips this calculation at distances of 0.25 µm or less. Obstruction above
        {cfg.max_obstruction_frac:.0%} rules out a link.</p>
        <p>For a gap above 1 µm, A rejects a sideways connection when both cells have <i>q</i> above 0.45
        and each axis has absolute cosine below 0.40 with the line between centers.
        For the remaining pairs, the cost combines distance, alignment and obstruction.</p>
        <p class="ma-formula">Cost = d/g + {cfg.w_theta:g} × q₁q₂ × (1 − |cos(θ₁ − θ₂)|) × s
        + {cfg.w_obstruction:g} × b</p>
        <p>The factor <i>s</i> is 0.5 for gaps up to 1.5 µm or when both axes have absolute cosine above
        0.55 with the line between centers. Otherwise it is 1. Costs above {cfg.max_edge_cost:g} block
        non-contact links. In order of increasing cost, A accepts at most two such bridges per cell.
        Contacts within 0.5 µm can group cells without adding a strip or consuming that allowance.</p>
      </details>
      <details><summary>Why some added pixels remain even without bridges</summary>
        <p>A rasterizes each connected group separately. Within a group of two or more cells it closes small
        holes and notches using a disk of radius 1 µm for the 2 µm limit and 2 µm for larger limits.
        Even cells touching directly can therefore gain inferred pixels. A rejected pair can still connect
        through other cells.</p>
        <p>A second 2 µm closing identifies enclosed spaces. A candidate lumen has area
        {cfg.min_lumen_area_um2:g}–{cfg.max_lumen_area_um2:g} µm² and at most
        {cfg.max_lumen_nuc_occupancy:.0%} occupancy by other nuclei. A nearby wall must support at least 70%
        of the perimeter and at least 9 of 12 angular sectors. This is a geometric inference.
        The image cannot establish flow or an open channel through the tissue.</p>
      </details>
    </section>"""


def tissue():
    panels = "".join(
        f"""<div class="ma-image"><h3>{title}</h3>
        <div class="ma-frame"><img id="ma-img-{key}" alt="{title}">
          <div class="ma-box">{'<svg id="ma-trace" aria-hidden="true"></svg>' if key == "dapi" else ""}</div>
          <span class="ma-bar" aria-hidden="true"></span>
        </div></div>"""
        for key, title in zip(CHANNELS, ("Protein stain", "Xenium DAPI", "Archived A", "Protein mask"))
    )
    return f"""
    <section id="tissue">
      <p class="eyebrow">Same-section comparison · Steele et al.</p>
      <h2>Check each link against the tissue</h2>
      <p>The yellow box marks the geometry example above. The archived map always uses the
      8 µm setting. Changing the gap in the walkthrough leaves this historical comparison intact.</p>
      <figure>
        <div class="ma-controls">
          <label>Example <select id="ma-region">{choices()}</select></label>
          <div class="ma-group" role="group" aria-label="Tissue width">
            <button type="button" aria-pressed="true" data-width="80">80 µm detail</button>
            <button type="button" aria-pressed="false" data-width="320">320 µm field</button>
          </div>
          <label><input type="checkbox" id="ma-outline" checked> Trace cells on DAPI</label>
        </div>
        <div class="ma-images">{panels}</div>
        <div class="ma-legend"><span><i class="ma-red"></i>Blood wall</span>
        <span><i class="ma-sky"></i>Lumen</span><span><i class="ma-grey"></i>Unresolved label</span>
        <span id="ma-span"></span></div>
        <figcaption aria-live="polite"><b>In the yellow box.</b> <span id="ma-box-reading"></span>
          <div id="ma-field"></div></figcaption>
      </figure>
      <p>The stain combines CD31 in red, CD34 in green, collagen IV in blue and smooth muscle actin in red and green.
      Cyan outlines on DAPI mark the cells used by A. The protein mask is an automated, AI-reviewed proxy.
      The stains and the mask offer related views of the same evidence.</p>
      <p><a href="#geometry">Return to this example’s geometry ↑</a> ·
      <a href="index.html#walls">Compare all 26 fields with Method H</a> ·
      <a href="index.html#shapes">Explore rings and long sections</a></p>
      <details><summary>Field selection and pixel checks</summary>
        <p>These five windows illustrate distinct decisions, including challenging cases.
        They come from previously released human skin fields and exclude the blinded review areas.
        They are unsuitable for estimating error rates. Cell numbers are local to each window.</p>
        <p>The report reruns the current blood-only code at all three limits using cropped boundaries and
        tissue support. During preparation, each window matched the corresponding native, archived cell,
        wall and lumen masks at all three limits. Each build checks that the 8 µm wall and lumen also match
        the registered display after expanding 1 µm pixels onto the 0.5 µm evaluation grid.
        Outside these windows the historical and current workflows can differ. The historical study
        resolved overlaps between competing wall classes before scoring and removed profiles smaller than
        22 µm². The current command maps blood only.</p>
      </details>
    </section>"""


def evidence(metrics, counts):
    options = "".join(f'<option value="{k}">{v["label"]}</option>' for k, v in metrics.items())

    def signed(v):
        return f"{v:+.4f}".replace("-", "−")

    rows = "".join(
        f'<tr><th scope="row">{m["label"]}</th>'
        + "".join(f"<td>{v:.3f}</td>" for v in m["means"])
        + f"<td>{signed(m['delta'])}</td><td>{signed(m['lo'])} to {signed(m['hi'])}</td></tr>"
        for m in metrics.values()
    )
    f4, f8 = counts[4], counts[8]
    dice = metrics["wall_dice"]
    return f"""
    <section id="evidence">
      <p class="eyebrow">Archived benchmark · Sensitivity to the gap limit</p>
      <h2>Longer bridges bring a modest gain in wall overlap</h2>
      <p>Across all 16 scored sections, increasing the maximum gap from 2 to 8 µm raised wall Dice in
      every donor. The mean gain was {dice["delta"]:.4f} (paired 95% interval {dice["lo"]:.4f} to
      {dice["hi"]:.4f}). Recall rose while precision fell slightly.</p>
      <figure class="ma-chart">
        <div class="ma-controls">
          <label>Measure <select id="ma-metric">{options}</select></label>
          <div class="ma-legend"><span><i class="ma-line"></i>Each donor</span>
          <span><i class="ma-mean"></i>Mean of nine donors</span></div>
        </div>
        <div id="ma-plot" aria-label="Method A scores by gap setting"></div>
        <figcaption id="ma-summary" aria-live="polite"></figcaption>
      </figure>
      <div class="table-wrap">
        <table><thead><tr><th scope="col">Measure</th><th scope="col">2 µm</th><th scope="col">4 µm</th>
          <th scope="col">8 µm</th><th scope="col">8 minus 2</th>
          <th scope="col">Paired 95% interval</th></tr></thead><tbody>{rows}</tbody></table>
      </div>
      <p><b>Why profile F1 rose.</b> From 4 to 8 µm, pooled extra predictions fell from
      {f4["fp"]:,} to {f8["fp"]:,}, while matches fell from {f4["tp"]:,} to {f8["tp"]:,} of the
      {f8["tp"] + f8["fn"]:,} reference profiles. Fewer unmatched fragments can improve this diagnostic
      even when the method finds no additional profiles.</p>
      <details><summary>How the benchmark selected a gap and quantified uncertainty</summary>
        <p>The archive contains results for three limits on each section. Seven training donors chose
        the gap that maximized their mean profile F1 in each fold. One donor was reserved for validation
        and another for testing. Every fold chose 8 µm. These results describe the stored maps from
        Steele human skin. The command’s default remains 4 µm.</p>
        <p>Wall Dice equals twice the overlap divided by the sum of predicted and reference wall areas.
        Precision divides the overlap by predicted area, recall by reference area.
        Profile F1 pairs connected profiles one to one at intersection over union ≥ 0.50.
        It equals twice the matches divided by twice the matches plus extras and misses.
        Unresolved pixels are excluded. Unmatched predictions mostly outside the scored area are exempt.</p>
        <p>Section scores are averaged per donor and then equally across donors.
        The paired interval uses mean(d) ± t<sub>0.975,8</sub> × SD(d) / √9 for each donor’s
        8 µm minus 2 µm difference <i>d</i>. These descriptive, post hoc intervals use nine donors,
        without multiplicity adjustment. Pooled profile counts illustrate behavior and carry no separate
        inference.</p>
      </details>
      <p class="note"><b>Where review matters.</b> A false bridge can combine adjacent vessels.
      A missing endothelial call can erase a wall segment. Independent readers should trace the walls and
      adjudicate disputed links before interpreting a profile as an anatomical vessel.</p>
    </section>"""


def render(root: Path) -> str:
    page = Path(__file__)
    metrics, counts = gap_study(root)
    data = json.dumps(
        {"scenes": scenes(root), "metrics": metrics}, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return "".join(
        (
            "<style>",
            page.with_suffix(".css").read_text(),
            "</style>",
            walkthrough(),
            tissue(),
            evidence(metrics, counts),
            '<script type="application/json" id="ma-data">',
            data,
            "</script>",
            "<script>",
            page.with_suffix(".js").read_text(),
            "</script>",
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--atlas", type=Path, required=True, help="Processed Steele xenium_atlas_embedded.h5ad"
    )
    parser.add_argument("--xenium", type=Path, required=True, help="Steele Xenium boundary table directory")
    parser.add_argument(
        "--check", action="store_true", help="Verify the tracked local vectors and score rows"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    files = {VECTORS: boundary_cutouts(root, args.atlas, args.xenium), "gap_scores.tsv": score_export(root)}
    for name, data in files.items():
        path = root / ASSETS / name
        if not args.check:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        check(data == path.read_bytes(), f"generated {name} differs")
    print("Verified 5 cutouts, 15 mask replays and 48 A section results.")


if __name__ == "__main__":
    main()

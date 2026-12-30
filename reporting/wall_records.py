"""Recompute the matched A and H comparison from archived section scores.

No inference or access to raw slides is needed. Test scores and fold choices are
read independently from the rounded tables that accompany the HTML release.
"""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from zipfile import ZipFile

import yaml
from PIL import Image
from pyarrow import parquet
from scipy.stats import t

OUT = Path("outputs/method_h_morphology")
CONFIG = Path("method_h_morphology/configs")
RECORDS = (
    "folds.json", "frozen_plan.json", "frozen_amendment1.json", "selection.json",
    "selection_views.json", "reports/geometry.tsv", "reports/score_choice.tsv",
    "comparison/summary.json", "comparison/by_section.tsv", "comparison/by_donor.tsv",
    "comparison/scores.parquet", "comparison/reference_scores.parquet",
    "comparison/posthoc.tsv", "comparison/posthoc.json",
)
# Anchors the verified Steele crop origins, A/H display pyramids, overview and input channels.
FIGURE_SHA256 = "05e4588f9398848823a39f3e1a2a4a6330f723d947a104ca1f1607efd53905ef"
METRICS = {
    "wall_dice": "Wall Dice",
    "wall_precision": "Wall precision",
    "wall_recall": "Wall recall",
    "wall_surface": "Edge agreement at 2 µm",
    "f1": "Profile F1",
    "f1_size0": "Profile F1 below 15 µm",
    "f1_size1": "Profile F1 from 15 to <40 µm",
    "f1_size2": "Profile F1 at 40 µm or larger",
    "split_share": "Split share",
    "merged_share": "Merge share",
}
NAMES = {"A": "A tuned", "H": "H selected"}
SKIN = Path("outputs/steele_skin")
MANIFEST = Path("manifests/physical_sections.tsv")
WIDTHS = (640, 320, 160, 80)
PLANES = ("protein", "dapi", "L", "A", "H", "dA", "dH")
FIELD_KEYS = ("name", "donor", "kind", "box", *(f"{code}_{measure}" for code in "AH"
               for measure in ("dice", "matched", "extra", "missed")))
SIDE_UM = 320
ACCESSION = "S-BIAD3788"


def field_index(items, tile):
    data = {"study": "Steele et al.", "accession": ACCESSION, "tissue": "human skin", "size_um": SIDE_UM,
            "widths_px": WIDTHS, "channel_field": tile, "items": items}
    return (json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8")


def physical_section(manifest, item, size_um=SIDE_UM):
    """Use the entire field, not just its center, to disambiguate multi-piece samples."""
    def contains(row, key):
        p = item[f"{key}_um"]
        return float(row[f"{key}0_um"]) <= p and p + size_um <= float(row[f"{key}1_um"])

    matches = [r for r in manifest if r["verified"] == "True" and r["atlas_sample"] == item["section"]
               and r["donor"] == item["donor"] and r["block"].startswith(item["donor"] + "-SKI-")
               and all(contains(r, key) for key in "xy")]
    require(len(matches) == 1, f"ambiguous or missing Steele skin section for {item['name']}")
    return matches[0]


def score_tables(out):
    """Keep only the two reported settings and relevant blood profile columns in downloads."""
    def encode(source, columns, method=None):
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, delimiter="\t", fieldnames=columns, lineterminator="\n",
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows(out / "comparison" / source):
            if method is None or row[method] in NAMES.values():
                writer.writerow(row)
        return buffer.getvalue().encode("utf-8")

    return {
        "by_section.tsv": encode("by_section.tsv", ["name", "section", "donor", "role", "setting",
            "tp", "fp", "fn", "f1", "wall_dice", "wall_precision", "wall_recall", "wall_surface",
            "split", "touched", "merged", "touching"], "name"),
        "by_donor.tsv": encode("by_donor.tsv", ["method", "donor", *METRICS], "method"),
        "endothelial_coverage.tsv": encode("posthoc.tsv", ["section", "donor", "A_none_found",
            "A_none_n", "H_none_found", "H_none_n"]),
    }


def require(ok, msg):
    if not ok:
        raise ValueError("A/H comparison: " + msg)


def close(a, b, msg, tolerance=1e-10):
    require(math.isclose(float(a), float(b), abs_tol=tolerance, rel_tol=0), f"{msg}: {a} != {b}")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def webp_data(data, size, name):
    with Image.open(io.BytesIO(data)) as image:
        require(image.format == "WEBP" and image.size == size, name)
        image.load()
    return "data:image/webp;base64," + base64.b64encode(data).decode("ascii")


def picture(path, size):
    return webp_data(path.read_bytes(), size, str(path))


def figure_files(root):
    folder, skin = root / OUT / "figures", root / SKIN
    return sorted([folder / "overview.json", folder / "channels.webp",
                   *(folder / f"overview_{k}.webp" for k in "LAH"),
                   skin / "fields.json", *skin.glob("*.zip")])


def figure_digest(root):
    checksum = hashlib.sha256()
    for f in figure_files(root):
        checksum.update(f.relative_to(root).as_posix().encode("ascii") + b"\0")
        checksum.update(hashlib.sha256(f.read_bytes()).digest())
    return checksum.hexdigest()


def field_images(path):
    expected = {f"{width}/{code}.webp" for width in WIDTHS for code in PLANES}
    with ZipFile(path) as z:
        require(sorted(z.namelist()) == sorted(expected), f"incorrect display layers in {path.name}")
        return {str(width): {code: webp_data(z.read(f"{width}/{code}.webp"), (width, width),
                                              f"{path.name} {width} {code}") for code in PLANES}
                for width in WIDTHS}


def gallery(root, donors, sections):
    folder, skin = root / OUT / "figures", root / SKIN
    require(figure_digest(root) == FIGURE_SHA256, "registered field set changed")
    manifest = rows(root / MANIFEST)
    for name, expected in score_tables(root / OUT).items():
        require((skin / name).read_bytes() == expected, f"stale comparison table {name}")
    index = read(skin / "fields.json")
    items = index["items"]
    require((skin / "fields.json").read_bytes() == field_index(items, index["channel_field"]),
            "Steele skin study, dimensions or resolution levels changed")
    require(len(items) == len({r["name"] for r in items}) == 26, "field count or names")
    require(Counter(r["donor"] for r in items if r["kind"] == "random") ==
            Counter({d: 2 for d in donors}), "random fields per donor")
    require(Counter(r["kind"] for r in items if r["kind"] != "random") ==
            Counter({k: 2 for k in ("h_only", "a_only", "missed", "extra")}), "disagreement coverage")
    scored = {r["section"]: r["donor"] for r in sections}
    for r in items:
        require(set(r) == {*FIELD_KEYS, "section", "physical_section", "x_px", "y_px", "x_um", "y_um"},
                "field schema")
        require(scored.get(r["section"]) == r["donor"] and (r["box"] is None) == (r["kind"] == "random"),
                r["name"])
        require(physical_section(manifest, r)["section"] == r["physical_section"],
                f"physical section mismatch for {r['name']}")
        r["images"] = field_images(skin / f"{r['name']}.zip")
    tile = next(r for r in items if r["name"] == index["channel_field"])
    require(tile["donor"] == "BK30" and tile["kind"] == "random", "channel field")
    over = read(folder / "overview.json")
    ordered = sorted(sections, key=lambda r: r["wall_dice"])
    center = ordered[(len(ordered) - 1) // 2]
    require(over["section"] == center["section"] and over["donor"] == center["donor"], "overview section")
    require(any(r["section"] == over["section"] for r in items), "overview skin sample")
    close(center["wall_dice"], over["wall_dice"], "overview Dice", 5.1e-6)
    over["images"] = {k: picture(folder / f"overview_{k}.webp", (1100, 830)) for k in "LAH"}
    return items, over, tile


def verify_folds(root, out, folds, geometry):
    """Check original immutable protocols and keep calibration donors out of testing."""
    frozen = read(out / "frozen_plan.json")["files"]
    fold_digests = [digest for name, digest in frozen.items() if name.endswith("/folds.json")]
    require(fold_digests == [hashlib.sha256((out / "folds.json").read_bytes()).hexdigest()], "fold checksum")
    plans = []
    for name in ("plan", "amendment1"):
        path = CONFIG / f"{name}.yaml"
        record = read(out / f"frozen_{name}.json")["files"]
        require(hashlib.sha256((root / path).read_bytes()).hexdigest() == record[path.as_posix()],
                f"{name} checksum")
        plans.append(yaml.safe_load((root / path).read_text(encoding="utf-8")))
    plan, amendment = plans
    donors = {r["donor"] for r in geometry}
    require(len(geometry) == 23 and len(donors) == len(folds) == 9, "section or donor count")
    require({f["test"] for f in folds} == {f["validation"] for f in folds} == donors,
            "donor rotation")
    require(len(set(plan["calls"]["source_donors"])) == 9 and
            donors.isdisjoint(plan["calls"]["source_donors"]), "classifier training overlap")
    require({r["donor"] for r in geometry if r["scored"] != "True"} == {"BK22"}, "serial sections")
    choice = rows(out / "reports/score_choice.tsv")
    selection, views = read(out / "selection.json"), read(out / "selection_views.json")
    require(len(choice) == len(folds), "score selection audit")
    for f in folds:
        d, v, i = f["test"], f["validation"], str(f["fold"])
        require(d != v and set(f["train"]) == donors - {d, v} and len(f["train"]) == 7,
                f"fold overlap for {d}")
        own = [r for r in geometry if r["donor"] == d]
        require(set(f["test_sections"]) == {r["section"] for r in own} and
                set(f["scored_sections"]) == {r["section"] for r in own if r["scored"] == "True"},
                f"section coverage for {d}")
        scores = selection["validation_wall_dice"][i]
        pick = next(k for k in amendment["selection"]["order"]
                    if max(scores.values()) - scores[k] <= plan["selection"]["tie"])
        require(pick == selection["selected"][i] and pick.startswith("graded"), f"selected model for {d}")
        view = views["validation_wall_dice"][i]
        close(view["2"], scores[pick], f"two-view Dice for {d}")
        require(views["selected"][i] == (8 if view["8"] - view["2"] > plan["selection"]["tie"] else 2),
                f"view selection for {d}")
        repeat = next(r for r in choice if r["test"] == d and r["fold"] == i)
        require(repeat["best"] == "margin_per_transcript" and
                float(repeat["margin_per_transcript"]) > max(float(repeat[k]) for k in ("margin", "margin_per_root")),
                f"score choice for {d}")
    require(plan["grid_um"] == 0.5 and plan["tile_px"] == 512 and plan["training"]["seeds"] == [11, 22, 33],
            "tile or seed settings")
    return plan, selection["selected"], views["selected"]


def select_sections(out, folds, summary):
    """Replay A's tuned gap and H's threshold before reading the matched rows."""
    reference = parquet.read_table(out / "comparison/reference_scores.parquet").to_pylist()
    scores = parquet.read_table(out / "comparison/scores.parquet").to_pylist()
    a = [r for r in reference if r["method"] == "A" and r["role"] == "test"]
    h = [r for r in scores if r["method"] == "selected"]
    sets = {"A": [], "H": []}
    for f in folds:
        d, v = f["test"], f["validation"]

        def gap_score(g, training=f["train"]):
            return round(mean(mean(r["f1"] for r in a if r["donor"] == j and r["setting"] == g)
                              for j in training), 6)

        def threshold_score(tau, validation=v):
            return (round(mean(r["f1"] for r in h if r["donor"] == validation and r["role"] == "validation"
                               and r["setting"] == tau), 6), -abs(tau - 0.5))

        gap = max([4, 2, 8], key=gap_score)
        tau = max([0.3, 0.4, 0.5, 0.6, 0.7], key=threshold_score)
        require(gap == 8 and tau == summary["threshold"][NAMES["H"]][d], f"gap or threshold for {d}")
        for key, source, setting in (("A", a, gap), ("H", h, tau)):
            picked = [r for r in source if r["donor"] == d and r["role"] == "test" and r["setting"] == setting]
            require(sorted(r["section"] for r in picked) == sorted(f["scored_sections"]),
                    f"wrong test sections for {key}, {d}")
            sets[key].extend(picked)
    table = rows(out / "comparison/by_section.tsv")
    require(len(sets["H"]) == 16, "16 matched sections required")
    for k, group in sets.items():
        saved = {r["section"]: r for r in table if r["name"] == NAMES[k]}
        require(set(saved) == {r["section"] for r in group}, f"{k} section keys")
        for r in group:
            s = r["section"]
            require(saved[s]["donor"] == r["donor"] and saved[s]["role"] == "test", f"{k} {s}")
            for m in ("wall_dice", "wall_precision", "wall_recall", "wall_surface", "f1", "setting"):
                close(r[m], saved[s][m], f"{k} {s}, {m}", 5.1e-6)
            close(2 * r["tp"] / (2 * r["tp"] + r["fp"] + r["fn"]), r["f1"], f"{k} {s} F1")
            p, q = r["wall_precision"], r["wall_recall"]
            close(2 * p * q / (p + q), r["wall_dice"], f"{k} {s} wall Dice")
    return sets


def donor_values(sections):
    """Pool counts only for size and contact diagnostics, as in the frozen scorer."""
    def total(k):
        return sum(r[k] for r in sections)
    out = {k: mean(r[k] for r in sections)
           for k in ("wall_dice", "wall_precision", "wall_recall", "wall_surface", "f1")}
    for i in range(3):
        tp = total(f"tp_size{i}")
        out[f"f1_size{i}"] = 2 * tp / (2 * tp + total(f"fp_size{i}") + total(f"fn_size{i}"))
    out["split_share"] = total("split") / total("touched")
    out["merged_share"] = total("merged") / total("touching")
    return out


def performance(out, donors, sections, summary):
    table = rows(out / "comparison/by_donor.tsv")
    values = {}
    for k, source in sections.items():
        saved = {r["donor"]: r for r in table if r["method"] == NAMES[k]}
        values[k] = []
        for d in donors:
            v = donor_values([r for r in source if r["donor"] == d])
            values[k].append(v)
            for m in METRICS:
                close(v[m], saved[d][m], f"{k} {d}, {m}", 5.1e-6)
    metrics = {}
    for m, label in METRICS.items():
        a, h = ([v[m] for v in values[k]] for k in "AH")
        diff = [y - x for x, y in zip(a, h)]
        delta = mean(diff)
        half = t.ppf(0.975, len(diff) - 1) * stdev(diff) / math.sqrt(len(diff))
        # Keep the exact HTML stable across the change to built-in float summation in Python 3.12.
        total = math.fsum(diff)
        leave = [(total - d) / (len(diff) - 1) for d in diff]
        saved = summary["differences"]["H selected - A tuned"][m]
        wins = sum(x > 0 for x in diff)
        require(wins == saved["wins"] and saved["n"] == len(donors), f"{m} signs or n")
        for key, v in (("mean", delta), ("lo", delta - half), ("hi", delta + half)):
            close(v, saved[key], f"{m} {key}")
        for v, w in zip((min(leave), max(leave)), saved["leave_one_out"]):
            close(v, w, f"{m} omission")
        for k, series in (("A", a), ("H", h)):
            close(mean(series), summary["methods"][NAMES[k]][m]["mean"], f"method {k}, {m}")
        metrics[m] = {"label": label, "A": a, "H": h, "avgA": mean(a), "avgH": mean(h), "wins": wins,
                      "delta": delta, "low": float(delta-half), "high": float(delta+half),
                      "loo": [min(leave), max(leave)]}
    require(metrics["wall_dice"]["wins"] == metrics["wall_recall"]["wins"] == len(donors)
            and metrics["wall_precision"]["wins"] == 0, "direction of A/H comparison")
    return metrics


def posthoc(out, donors, sections):
    audit = rows(out / "comparison/posthoc.tsv")
    require(sorted(r["section"] for r in audit) == sorted(r["section"] for r in sections),
            "endothelial coverage sections")
    no_call = {}
    for k in "AH":
        ratios = []
        for d in donors:
            subset = [r for r in audit if r["donor"] == d]
            ratios.append(sum(int(r[f"{k}_none_found"]) for r in subset) /
                          sum(int(r[f"{k}_none_n"]) for r in subset))
        no_call[k] = mean(ratios)
        close(no_call[k], read(out / "comparison/posthoc.json")["recall"][k]["none"], f"{k} post hoc")
    no_call["profiles"] = sum(int(r["H_none_n"]) for r in audit)
    return no_call

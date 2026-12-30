"""Rebuild the Steele field display from private registered sections and held-out maps.

Run as python -B -m reporting.prepare_fields --cache /path/to/registration-cache
with the align/ and protein/ directories from the original image preparation.
Only the same released fields are eligible. A normal HTML build uses the prepared
WebP files and the physical-section manifest and needs no access to these arrays.
"""
from __future__ import annotations

import argparse
import io
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import cv2
import numpy as np

from method_h_morphology import common as study
from method_h_morphology.metrics import MIN_PX, dice, instances, masks, match
from method_h_morphology.raster import channels

from . import wall_records as wr

ROOT, OUT = study.ROOT, study.OUT
OLD = OUT / "figures"
FIELD = wr.WIDTHS[0]
WALL, LUMEN, UNDECIDED = (60, 60, 255), (255, 200, 0), (70, 70, 70)  # OpenCV BGR


def webp(a, quality):
    success, encoded = cv2.imencode(".webp", a, [cv2.IMWRITE_WEBP_QUALITY, quality])
    wr.require(success, "WebP encoding")
    return encoded.tobytes()


def resize(a, width):
    return cv2.resize(a, (width, width), interpolation=cv2.INTER_AREA)


def steele_bundles():
    """Follow the accession's own Xenium file list, including bundles with multiple donors."""
    metadata = ROOT / "data/raw/metadata"
    study_data = wr.read(metadata / f"{wr.ACCESSION}.json")

    def attrs(item):
        return {a["name"]: a.get("value") for a in item["attributes"]}

    sections = study_data["section"]["subsections"]
    wr.require(study_data["accno"] == wr.ACCESSION and any(
        s["type"] == "Author" and attrs(s).get("Name") == "Lloyd Steele" for s in sections
    ), "Steele archive accession and authorship")
    component, = [attrs(s) for s in sections if s["type"] == "Study Component"
                  and attrs(s).get("Name") == "Xenium Spatial Transcriptomics"]
    listing = wr.read(metadata / component["File List"])
    result = {}
    for file in listing:
        bundle, _, relative = file["path"].partition("/")
        if relative != "morphology_focus/morphology_focus_0000.ome.tif":
            continue
        details = attrs(file)
        result[bundle] = list(zip(details["Donor"].split(";"), details["Section"].split(";"), strict=True))
    return result


def locate(cache, folds, fields):
    """Recover omitted crop origins by DAPI template matching. Require exact re-encoding."""
    found = {}
    for fold in folds:
        for section in fold["scored_sections"]:
            dapi = np.load(cache / "align" / f"{section}.xenium_dapi.npy", mmap_mode="r")
            lo, hi = np.percentile(dapi[::23, ::23], (5, 99.7))

            def stain(data, lo=lo, hi=hi):
                level = (data.astype(np.float32) - lo) / max(hi - lo, 1)
                return (np.clip(level, 0, 1) ** .7 * 255).astype(np.uint8)

            small = stain(cv2.resize(dapi, None, fx=.125, fy=.125, interpolation=cv2.INTER_AREA))
            for r in fields:
                if r["donor"] != fold["test"]:
                    continue
                name = r["name"]
                path = OLD / "examples" / f"{name}_dapi.webp"
                target = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                scores = cv2.matchTemplate(small, resize(target, FIELD // 8), cv2.TM_CCOEFF_NORMED)
                _, coarse, _, point = cv2.minMaxLoc(scores)
                if coarse < .7:
                    continue
                # Refine at half-micron spacing, allowing for rounding on the coarse grid.
                left, top = [max(0, p * 8 - 16) for p in point]
                patch = stain(dapi[top:top+FIELD+32, left:left+FIELD+32])
                scores = cv2.matchTemplate(patch, resize(target, FIELD), cv2.TM_CCOEFF_NORMED)
                _, _, _, (dx, dy) = cv2.minMaxLoc(scores)
                crop = cv2.cvtColor(patch[dy:dy+FIELD, dx:dx+FIELD], cv2.COLOR_GRAY2BGR)
                if webp(resize(crop, 480), 72) != path.read_bytes():
                    continue
                wr.require(name not in found, f"ambiguous location for {name}")
                found[name] = (section, left + dx, top + dy, crop)
    wr.require(set(found) == {r["name"] for r in fields}, "cannot recover all original DAPI crops")
    return found


def protein(cache, section, window):
    """Use the recorded channel scales, blur and merge weights of the released stain."""
    scale = wr.read(OUT / "labels" / study.LABELS / section / "meta.json")["scale"]

    def grey(k):
        plane = np.load(cache / "protein" / section / f"{k}.npy", mmap_mode="r")
        v = cv2.GaussianBlur(plane[window].astype(np.float32), (0, 0), .8)
        level = (v - np.percentile(v, 10)) / (scale[k] * 1.2)
        return (np.clip(level, 0, 1) ** .7 * 255).astype(np.uint8).astype(np.float32)

    sma = grey("SMA") * .25
    bgr = np.dstack([grey("COL4") * .9, grey("CD34") * .7 + sma, grey("CD31") + sma])
    return np.clip(bgr, 0, 255).astype(np.uint8)


def predictions(section, fold, gap):
    path = ROOT / "data/derived/geometry_cache" / section / f"ArborST-A_g{gap}" / section / "masks.npz"
    with np.load(path) as z:
        a = (z["blood_wall"] > 0, z["blood_lumen"] > 0)
    path = OUT / "predictions/selected" / f"fold{fold}_test" / f"{section}.npz"
    with np.load(path) as z:
        return a, z["p"]


def profile_layers(a, h, x, y, tau, side=FIELD):
    """Any profile reaching past MIN_PX pixels of padding already passes the area filter."""
    x0, y0 = max(x - MIN_PX, 0), max(y - MIN_PX, 0)
    x1, y1 = min(x + side + MIN_PX, h.shape[2]), min(y + side + MIN_PX, h.shape[1])
    core = np.s_[y-y0:y-y0+side, x-x0:x-x0+side]
    # A is on a 1 µm grid. Duplicate each pixel before filtering on the common grid.
    sy = np.arange(y0, y1) // 2
    sx = np.arange(x0, x1) // 2
    wall, lumen = (plane[np.ix_(sy, sx)] for plane in a)
    keep = instances(wall | lumen, MIN_PX)[0] > 0
    hw, hl, _ = masks(h[:, y0:y1, x0:x1], tau)
    return {"A": ((wall & keep)[core], (lumen & keep)[core]), "H": (hw[core], hl[core])}


def maps(row, sm, own, layers):
    """Recompute each field's wall score and profile counts before drawing any maps."""
    reference = (sm == 1) | (sm == 2)
    ref, _ = instances(reference, 1)
    valid = (sm != 255) & own
    out = {}
    for code, (wall, lumen) in {**layers, "L": (sm == 2, sm == 1)}.items():
        image = np.zeros((*sm.shape, 3), dtype=np.uint8)
        if code == "L":
            image[sm == 255] = UNDECIDED
        image[wall], image[lumen] = WALL, LUMEN
        out[code] = image
        if code == "L":
            continue
        predicted = wall | lumen
        pairs, fp, fn = match(instances(predicted, 1)[0], ref, valid)
        for k, value in (("dice", dice(wall, sm == 2, valid)), ("matched", len(pairs)),
                         ("extra", len(fp)), ("missed", len(fn))):
            wr.close(value, row[f"{code}_{k}"], f"{row['name']} {code} {k}", 1e-12)
        diff = np.zeros_like(image)
        diff[sm == 255] = UNDECIDED
        diff[predicted & reference] = (225, 225, 225)
        diff[predicted & ~reference & (sm != 255)] = (0, 170, 255)
        diff[reference & ~predicted] = (255, 90, 200)
        out["d" + code] = diff
    return out


def bundle(name, images):
    """One deterministic ZIP per field. Only rendered WebPs, no slide or probability arrays."""
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for code in wr.PLANES:
            image = images[code]
            original = OLD / "examples" / f"{name}_{code}.webp"
            wr.require(webp(resize(image, 480), 72) == original.read_bytes(),
                       f"{name} {code} differs from the released field")
            for width in wr.WIDTHS:
                # Above 100 selects lossless WebP. Downsample the original, never a JPEG or WebP.
                quality = 90 if code in ("protein", "dapi") else 101
                data = webp(image if width == FIELD else resize(image, width), quality)
                archive.writestr(ZipInfo(f"{width}/{code}.webp"), data)
    return stream.getvalue()


def verify_channels(section, x, y):
    """Locate the six-channel training illustration against the same registered section."""
    w = np.s_[y:y+512, x:x+512]
    store = study.STORE / section
    cell, nucleus, score, blood = (np.load(store / f"{k}.npy", mmap_mode="r")
                                   for k in ("cell", "nucleus", "graded", "blood"))
    dapi = np.load(study.REFERENCE / "store" / section / "dapi.npy", mmap_mode="r")
    values = channels(cell[w], nucleus[w], score, blood, dapi[w] / np.float32(255))
    sheet = np.full((1032, 1552), 255, dtype=np.uint8)
    for i, v in enumerate(values):
        a, b = (520 * k for k in divmod(i, 3))
        sheet[a:a+512, b:b+512] = np.rint(v.clip(0, 1) * 255).astype(np.uint8)
    return webp(sheet, 82) == (OLD / "channels.webp").read_bytes()


def verify_overview(section, semantic, a, h, tau):
    """Confirm the untouched overview uses the recorded Steele section and A/H maps."""
    over = wr.read(OLD / "overview.json")
    if over["section"] != section:
        return
    wr.close(semantic.shape[1] * study.PITCH, over["width_um"], "overview width")
    scale = 1100 / max(semantic.shape)
    size = tuple(int(n * scale) for n in reversed(semantic.shape))
    dapi = np.load(study.REFERENCE / "store" / section / "dapi.npy", mmap_mode="r")

    def down(array):
        return cv2.resize(array, size, interpolation=cv2.INTER_AREA)

    base = cv2.cvtColor(down(dapi), cv2.COLOR_GRAY2BGR).astype(np.float32) * .55
    # Filter in padded tiles to limit memory on the full section.
    labels = {code: np.zeros(semantic.shape, dtype=np.uint8) for code in "AH"}
    for y in range(0, semantic.shape[0], FIELD):
        for x in range(0, semantic.shape[1], FIELD):
            for code, (wall, lumen) in profile_layers(a, h, x, y, tau).items():
                labels[code][y:y+FIELD, x:x+FIELD] = wall * 2 + lumen
    for code, mask in {"L": semantic, **labels}.items():
        im = base.copy()
        for value, color in ((255, UNDECIDED), (2, WALL), (1, LUMEN)):
            if value == 255 and code != "L":
                continue
            strength = 1 if value == 255 else 2
            alpha = np.minimum(down((mask == value).astype(np.float32)) * strength, 1)[..., None]
            im = im * (1 - alpha) + np.float32(color) * alpha
        wr.require(webp(im.clip(0, 255).astype(np.uint8), 80) == (OLD / f"overview_{code}.webp").read_bytes(),
                   f"overview {code} differs from registered data")


def prepare(cache):
    fields = wr.read(OLD / "examples/index.json")["items"]
    folds = study.folds()
    summary = wr.read(OUT / "comparison/summary.json")
    scored = wr.select_sections(OUT, folds, summary)
    settings = {k: {r["section"]: r["setting"] for r in rows} for k, rows in scored.items()}
    archive = steele_bundles()
    locations = locate(cache, folds, fields)
    by_section = defaultdict(list)
    for r in fields:
        by_section[locations[r["name"]][0]].append(r)
    print(f"Located {len(fields)} fields in {len(by_section)} registered skin samples.", flush=True)
    manifest = wr.rows(ROOT / wr.MANIFEST)
    by_name, files, tile = {}, {}, []
    for s, records in sorted(by_section.items()):
        info = study.info(s)
        fold = next(f for f in folds if s in f["scored_sections"])
        wr.require(info["section_id"] == s and info["donor_id"] == fold["test"] and study.scored(s), s)
        own = np.load(study.REFERENCE / "protein" / s / "own.npy", mmap_mode="r")
        with np.load(OUT / "labels" / study.LABELS / s / "semantic.npz") as z:
            semantic = z["a"]
        a, h = predictions(s, fold["fold"], int(settings["A"][s]))
        wr.require(own.shape == semantic.shape == h.shape[1:] == study.shape(s), s + " alignment")
        verify_overview(s, semantic, a, h, settings["H"][s])
        for r in records:
            name = r["name"]
            _, x, y, dapi = locations[name]
            window = np.s_[y:y+FIELD, x:x+FIELD]
            item = {k: r[k] for k in wr.FIELD_KEYS}
            item.update(section=s, x_um=info["x_origin_um"] + x * study.PITCH,
                        y_um=info["y_origin_um"] + y * study.PITCH, x_px=x, y_px=y)
            physical = wr.physical_section(manifest, item)
            wr.require(physical["bundle"] == info["xenium_bundle"], s + " registration")
            sources = archive[physical["bundle"]]
            wr.require(any(d == r["donor"] and sample.startswith(physical["block"] + "-")
                           for d, sample in sources), f"{name} not in Steele skin file list")
            item["physical_section"] = physical["section"]
            by_name[name] = item
            layers = profile_layers(a, h, x, y, settings["H"][s])
            images = maps(item, semantic[window], own[window], layers)
            images.update(protein=protein(cache, s, window), dapi=dapi)
            files[f"{name}.zip"] = bundle(name, images)
            if r["donor"] == "BK30" and r["kind"] == "random" and verify_channels(s, x, y):
                tile.append(name)
        print(f"Verified {s} · fields checked {len(records)}", flush=True)
        del a, h, semantic
    wr.require(len(tile) == 1, "six-channel illustration provenance")
    items = [by_name[r["name"]] for r in fields]
    files["fields.json"] = wr.field_index(items, tile[0])
    files.update(wr.score_tables(OUT))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True, help="Private registered images root")
    parser.add_argument("--check", action="store_true", help="Compare all output bytes without writing")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    files = prepare(args.cache)
    folder = ROOT / wr.SKIN
    if not args.check:
        folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        path = folder / name
        if not args.check:
            path.write_bytes(data)
        wr.require(path.read_bytes() == data, f"field asset mismatch at {name}")
    digest = wr.figure_digest(ROOT)
    print("Steele skin display digest", digest)
    if args.check:
        wr.require(digest == wr.FIGURE_SHA256, "display digest")


if __name__ == "__main__":
    main()

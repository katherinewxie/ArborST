"""Offline Method H diagram, one inspected fold and the held-out donor results.

The report reads the compact, checked-in trace without importing torch or
accessing private inputs. For a numerical replay in the authorized checkout:

    .venv/bin/python -B -m reporting.method_h_page --check-trace

--write-trace regenerates the display artifact from the original tensors and
the checksum-verified held-out weights. No weights or raw input planes are
embedded. This example forward pass is separate from the scored predictions.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
from collections import Counter
from html import escape
from pathlib import Path
from statistics import median
from zipfile import ZipFile

import numpy as np
import yaml
from PIL import Image

if __package__:
    from . import wall_records as wr
else:
    import wall_records as wr


TITLE = "ArborST · Inside Method H"
NAV = {
    "top": "ArborST",
    "h-network": "Network",
    "h-inputs": "Inputs",
    "h-masks": "Masks",
    "h-training": "Training",
    "sources": "Sources",
}
SHOTS = ("h-network", "h-inputs", "h-training")
SOURCES = """
<p>Steele et al. · Xenium and registered Akoya images of human skin · BioImage Archive S-BIAD3788.
<a href="../outputs/method_h_morphology/reports/geometry.tsv">Section inventory</a> ·
<a href="../outputs/steele_skin/fields.json">Field locations</a> ·
<a href="../outputs/method_h_morphology/folds.json">Donor splits</a> ·
<a href="../outputs/steele_skin/by_donor.tsv">Donor estimates</a></p>
<p><a href="../method_h_morphology/net.py">Network</a> ·
<a href="../method_h_morphology/layers.py">Blocks and losses</a> ·
<a href="../method_h_morphology/calls.py">Cell scores</a> ·
<a href="../method_h_morphology/raster.py">Input channels</a> ·
<a href="../method_h_morphology/train.py">Training</a> ·
<a href="../method_h_morphology/select.py">Selection</a> ·
<a href="../method_h_morphology/predict.py">Inference</a> ·
<a href="../method_h_morphology/metrics.py">Decoding</a> ·
<a href="../reporting/method_h_trace.json">BK30 trace</a> ·
<a href="../reporting/method_h_page.py">Figure and trace generator</a></p>"""

HERE = Path(__file__).resolve().parent
TRACE = Path("reporting/method_h_trace.json")
FIELD = "BK30_1"
FOLD = 4
SEED = 11
VARIANT = "graded_long"
WEIGHTS = wr.OUT / "checkpoints" / VARIANT / f"fold{FOLD}_seed{SEED}.pt"
COLORS = ("#0e1b30", "#1d4059", "#0d747a", "#32ac98", "#a5d795", "#ffea88")
WIDTHS = (24, 48, 96, 192, 256)
CHANNELS = (
    ("blood_cells", "Endothelial cells", "Filled outlines of cells called blood endothelial."),
    ("blood_nuclei", "Their nuclei", "Nuclei belonging to those same endothelial calls."),
    ("cell_rims", "All cell rims", "The inner pixel of each cell boundary, including shared borders."),
    ("nuclei", "All nuclei", "Nuclear masks for every segmented cell, regardless of cell type."),
    ("dapi", "DAPI intensity", "Continuous nuclear fluorescence in the same physical coordinates."),
    ("blood_score", "Endothelial score", "The graded RNA evidence for each cell, painted over its interior."),
)


def inputs(root: Path) -> list[Path]:
    """Inputs for rendering, independent of model checkpoints and registered slides."""
    return [
        *(root / wr.OUT / name for name in (
            "folds.json", "frozen_plan.json", "frozen_amendment1.json", "frozen_models.json",
            "selection.json", "selection_views.json", "reports/geometry.tsv", "reports/score_choice.tsv",
            "comparison/summary.json", "comparison/by_section.tsv", "comparison/by_donor.tsv",
            "comparison/scores.parquet", "comparison/reference_scores.parquet",
            "comparison/curves.json", "figures/channels.webp", "checkpoints/final/threshold.json",
        )),
        *(root / wr.CONFIG / name for name in ("plan.yaml", "amendment1.yaml", "shared.yaml")),
        *(root / "method_h_morphology" / f"{key}.py" for key in
          ("net", "layers", "raster", "calls", "train", "select", "metrics", "predict", "final")),
        root / wr.MANIFEST,
        root / wr.SKIN / "fields.json",
        root / wr.SKIN / f"{FIELD}.zip",
        root / "results/decision.json",
    ]


def _require(test, reason):
    if not test:
        raise ValueError(f"Method H figure — {reason}")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _field(root):
    index = wr.read(root / wr.SKIN / "fields.json")
    _require(index["channel_field"] == FIELD and index["accession"] == wr.ACCESSION
             and index["tissue"] == "human skin", "input provenance")
    field = next(item for item in index["items"] if item["name"] == FIELD)
    physical = wr.physical_section(wr.rows(root / wr.MANIFEST), field)
    _require(field["kind"] == "random" and field["donor"] == "BK30"
             and physical["section"] == field["physical_section"], "wrong tissue")
    return field


def _binding(root):
    field = _field(root)
    files = (
        Path("method_h_morphology/net.py"), Path("method_h_morphology/layers.py"),
        Path("method_h_morphology/raster.py"), wr.OUT / "figures/channels.webp", wr.SKIN / f"{FIELD}.zip",
    )
    return {
        "field": field["name"], "section": field["physical_section"],
        "origin_px": [field["x_px"], field["y_px"]],
        "fold": FOLD, "seed": SEED, "variant": VARIANT,
        "checkpoint_sha256": wr.read(root / wr.OUT / "frozen_models.json")["files"][WEIGHTS.as_posix()],
        "files": {f.as_posix(): _sha(root / f) for f in files},
    }


def _picture(values):
    """One display pixel per feature location, or mean of 2×2 at the finest scale."""
    if values.shape == (512, 512):
        values = values.reshape(256, 2, 256, 2).mean((1, 3))
    indices = np.rint(255 * np.clip(values, 0, 1)).astype(np.uint8)
    rgb = np.array([list(bytes.fromhex(c[1:])) for c in COLORS])
    palette = np.stack([np.interp(np.arange(256), np.linspace(0, 255, len(COLORS)), c)
                        for c in rgb.T], axis=1)
    im = Image.fromarray(indices)
    im.putpalette(np.rint(palette).astype(np.uint8).tobytes())
    buffer = io.BytesIO()
    im.save(buffer, "PNG", compress_level=9)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _capture(root):
    """Optional CPU trace from a real BK30 tile, without fitting or revising any scores."""
    import torch

    from method_h_morphology.net import MethodH
    from method_h_morphology.raster import channels

    torch.set_num_threads(1)
    binding = _binding(root)
    field = _field(root)
    _require(_sha(root / WEIGHTS) == binding["checkpoint_sha256"], "unverified checkpoint")
    z = torch.load(root / WEIGHTS, map_location="cpu", weights_only=True)
    fold = wr.read(root / wr.OUT / "folds.json")[FOLD]
    _require(z["fold"] == fold and fold["test"] == field["donor"] and field["section"] in fold["scored_sections"]
             and z["variant"] == VARIANT and z["seed"] == SEED and z["plan"]["channels"] == [r[0] for r in CHANNELS],
             "fold, configuration or channel order")
    store = root / "runs/cache/method_h_morphology/store" / field["section"]
    dapi = root / "runs/cache/reference/store" / field["section"] / "dapi.npy"
    x, y = binding["origin_px"]
    window = np.s_[y:y+512, x:x+512]
    cell, nuc, score, blood = (np.load(store / f"{k}.npy", mmap_mode="r", allow_pickle=False)
                               for k in ("cell", "nucleus", "graded", "blood"))
    tile = channels(cell[window], nuc[window], score, blood,
                    np.load(dapi, mmap_mode="r", allow_pickle=False)[window] / np.float32(255))
    _require(tile.shape == (6, 512, 512) and 0 <= tile.min() < tile.max() <= 1, "input tile")
    # The archived sheet is a lossy display, never the input to the network.
    with Image.open(root / wr.OUT / "figures/channels.webp") as image:
        sheet = np.asarray(image.convert("L"))
        for i, channel in enumerate(tile):
            top, left = (520 * j for j in divmod(i, 3))
            display = sheet[top:top+512, left:left+512] / 255
            _require(np.mean(np.abs(channel - display)) < .02, f"channel {i + 1} disagrees with BK30")
    model = MethodH()
    model.load_state_dict(z["state"], strict=True)
    model.eval()
    records = {}

    def save(name, incoming, output, params):
        if name == "input":
            plane = output[0, 4]
        elif name == "out":
            plane = output[0, :3].softmax(0)[2]
        else:
            plane = output[0].abs().mean(0)
        a = plane.numpy()
        lo, hi = (0.0, 1.0) if name in ("input", "out") else np.percentile(a, (1, 99.5))
        _require(np.isfinite(a).all() and lo < hi, f"empty activation at {name}")
        records[name] = {
            "input": list(incoming.shape[1:]), "output": list(output.shape[1:]), "params": params,
            "range": [round(float(lo), 7), round(float(hi), 7)], "png": _picture((a-lo)/(hi-lo)),
        }

    def hook(name):
        def capture(module, args, result):
            save(name, args[0], result, sum(p.numel() for p in module.parameters() if p.requires_grad))
        return capture

    x = torch.from_numpy(tile).unsqueeze(0)
    with torch.inference_mode():
        save("input", x, x, 0)
        hooks = []
        for key, module in model.named_modules():
            if key in ("stem", "out", "prot") or (key.startswith(("enc.", "dec.")) and key.count(".") == 1):
                hooks.append(module.register_forward_hook(hook(key)))
        main, proteins = model(x, protein=True)
        for handle in hooks:
            handle.remove()
        _require(torch.equal(main, model(x)) and proteins.shape == (1, 4, 512, 512), "head behavior")
    return {
        "binding": binding, "torch": str(torch.__version__), "input_sha256": hashlib.sha256(tile.tobytes()).hexdigest(),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "blocks": sum(m.__class__.__name__ == "Res" for m in model.modules()), "stages": records,
    }


def _architecture():
    """Independent shape and parameter calculation, including affine batch norms."""
    def residual(a, b):
        # Two bias-free 3×3 convolutions and a 1×1 projection if channels change.
        return 9 * (a*b + b*b) + 4*b + (a*b + 2*b if a != b else 0)

    w = WIDTHS
    first = w[0]
    rows = {
        "input": ([6, 512, 512], [6, 512, 512], 0),
        "stem": ([6, 512, 512], [first, 512, 512], 25*6*first + 2*first + residual(first, first)),
    }
    for i in range(4):
        a, b, n = w[i], w[i+1], 512 >> i
        rows[f"enc.{i}"] = ([a, n, n], [b, n//2, n//2], residual(a, b) + residual(b, b))
    for i in reversed(range(4)):
        a, b, n = w[i], w[i+1], 512 >> i
        rows[f"dec.{i}"] = ([a+b, n, n], [a, n, n], residual(a+b, a))
    for key, planes in (("out", 5), ("prot", 4)):
        rows[key] = ([first, 512, 512], [planes, 512, 512], (first+1)*planes)
    return rows


def _trace(root):
    trace = wr.read(root / TRACE)
    stages = trace["stages"]
    expected = _architecture()
    _require(trace["binding"] == _binding(root), "source changed, review and recapture the trace")
    _require(list(stages) == list(expected) and trace["blocks"] == 13 and
             trace["parameters"] == sum(r[2] for r in expected.values()), "network layout")
    for name, (before, after, params) in expected.items():
        r = stages[name]
        _require((r["input"], r["output"], r["params"]) == (before, after, params), f"shape at {name}")
        _require(0 <= r["range"][0] < r["range"][1], f"range at {name}")
        width = min(after[1], 256)
        with Image.open(io.BytesIO(base64.b64decode(r["png"], validate=True))) as img:
            _require(img.size == (width, width) and img.format == "PNG" and img.mode == "P"
                     and img.getextrema()[1] > img.getextrema()[0], f"response map at {name}")
    return trace


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-trace", action="store_true")
    mode.add_argument("--check-trace", action="store_true")
    args = parser.parse_args()
    root = HERE.parent
    measured = _capture(root)
    if args.write_trace:
        (root / TRACE).write_text(json.dumps(measured, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _require(measured == _trace(root), "trace mismatch, replay with the recorded torch build on CPU")
    print(f"{len(measured['stages'])} stages, {measured['parameters']:,} trainable parameters, "
          f"{measured['blocks']} residual blocks. BK30 trace verified.")


def _examples(root):
    """Unpack only the display planes of the one documented tissue field."""
    with ZipFile(root / wr.SKIN / f"{FIELD}.zip") as z:
        return {
            "sheet": wr.picture(root / wr.OUT / "figures/channels.webp", (1552, 1032)),
            **{name: wr.webp_data(z.read(f"640/{name}.webp"), (640, 640), name) for name in ("H", "L")},
        }


def _fold_records(root):
    """Audit folds, settings, cutoffs and the selected models’ validation histories."""
    out = root / wr.OUT
    cfg = yaml.safe_load((root / wr.CONFIG / "shared.yaml").read_text())
    train = cfg["training"]
    geometry = wr.rows(out / "reports/geometry.tsv")
    folds = wr.read(out / "folds.json")
    donors = [f["test"] for f in folds]
    plan, choices, views = wr.verify_folds(root, out, folds, geometry)
    amendment = yaml.safe_load((root / wr.CONFIG / "amendment1.yaml").read_text())
    frozen = wr.read(out / "frozen_models.json")["files"]
    for name in ("selection.json", "selection_views.json"):
        _require(_sha(out / name) == frozen[(wr.OUT / name).as_posix()], f"unverified {name}")
    _require(plan["channels"] == [c[0] for c in CHANNELS] and train["tile_px"] == plan["tile_px"]
             and cfg["grid_um"] == plan["grid_um"] and train["seeds"] == plan["training"]["seeds"]
             and plan["calls"]["min_counts"] == 10 and amendment["calls"]["graded_tau"] == .2
             and plan["calls"]["hard"] == plan["calls"]["ineligible_cap"] == .5, "input specification")
    _require(train["loss"] == {"ce": 1, "dice": 1, "vessel": 1, "cldice": .2, "dist": .2, "protein": 2}
             and train["class_weight"] == [1, 3, 2] and cfg["evaluation"]["min_area_um2"] == 22
             and train["threshold_grid"] == [.3, .4, .5, .6, .7], "training loss or decoder changed")
    _require(set(views.values()) == {2} and choices[str(FOLD)] == VARIANT
             and Counter(choices.values()) == Counter(graded_long=7, graded=1, graded_calls=1),
             "the held-out configurations changed")
    _require(not wr.read(root / "results/decision.json")["stage_ii_allowed"], "scope of clinical use changed")
    summary_data = wr.read(out / "comparison/summary.json")
    sections = wr.select_sections(out, folds, summary_data)
    metrics = wr.performance(out, donors, sections, summary_data)
    cutoffs = summary_data["threshold"]["H selected"]
    new_cutoff = wr.read(out / "checkpoints/final/threshold.json")["threshold"]
    _require(new_cutoff == median(cutoffs.values()), "final cutoff")
    labels = {"graded_long": "Longer fit", "graded": "Graded score", "graded_calls": "Noisy cell calls"}
    histories = wr.read(out / "comparison/curves.json")
    records = []
    for i, f in enumerate(folds):
        name = choices[str(i)]
        cap = amendment["candidates"][name].get("steps", train["steps"])
        fits = sorted([r for r in histories if r["variant"] == name and r["fold"] == i], key=lambda r: r["seed"])
        _require([r["seed"] for r in fits] == train["seeds"] and f["fold"] == i, "missing selected history")
        series = []
        for r in fits:
            _require(r["test"] == f["test"] and r["step"] == list(range(train["eval_every"], r["step"][-1]+1,
                                                                       train["eval_every"]))
                     and r["step"][-1] <= cap, "training schedule")
            score = []
            for wall, vessel, lumen in zip(r["wall"], r["vessel"], r["lumen"], strict=True):
                _require(0 <= min(wall, vessel, lumen) <= max(wall, vessel, lumen) <= 1, "validation Dice")
                score.append((wall + vessel)/2 + .25*lumen)
            # Curves store five decimals. Each composite has at most 6.25e-6 rounding error.
            first, second = sorted(score, reverse=True)[:2]
            _require(len(score) == len(r["step"]) and first-second > 1.25e-5, "ambiguous checkpoint ranking")
            series.append({k: r[k] for k in ("seed", "step", "wall", "vessel", "lumen")} |
                          {"criterion": score, "best": score.index(first)})
        train_rows = [r for r in geometry if r["donor"] in f["train"]]
        records.append({
            "donor": f["test"], "validation": f["validation"], "train": f["train"],
            "sections": len(f["scored_sections"]), "trainingSections": len(train_rows),
            "trainingCells": sum(int(r["cells"]) for r in train_rows), "threshold": cutoffs[f["test"]],
            "name": labels[name], "histories": series, "testDice": metrics["wall_dice"]["H"][i],
        })
    return cfg, geometry, metrics, records, new_cutoff


def _stage_info(trace):
    """Use the captured widths to explain concatenations in forward order."""
    stages = trace["stages"]
    titles = {"input": "Inputs", "stem": "Stem", "enc.3": "Bottleneck", "out": "Main head", "prot": "Auxiliary"}
    notes = {
        "input": "The network receives all six registered images together. The DAPI plane shown here locates nuclei.",
        "stem": "A 5 × 5 convolution, batch normalization and SiLU mix the six inputs. One residual block preserves the full grid.",
        "out": "A 1 × 1 convolution produces five values per pixel. The image shows the wall probability from the three-class softmax.",
        "prot": "A parallel 1 × 1 convolution predicts four protein intensities during training. Routine prediction skips this branch.",
    }
    for i in range(4):
        enc, dec = f"enc.{i}", f"dec.{i}"
        k, n, _ = stages[enc]["output"]
        if i < 3:
            titles[enc] = f"Encoder {i + 1}"
        msg = ("This is the coarsest representation." if i == 3
               else f"The matching skip carries these {k} channels to decoder {3-i}.")
        notes[enc] = (f"A stride-2 residual block halves each side to {n} pixels. A second block refines "
                      f"the features at this scale. {msg}")
        k, n, _ = stages[dec]["output"]
        merged = stages[dec]["input"][0]
        titles[dec] = f"Decoder {4-i}"
        notes[dec] = (f"Nearest-neighbor upsampling brings {merged-k} channels to {n} × {n}. Adding the {k} "
                      f"skip channels by concatenation gives {merged}. One residual block reduces this to {k}.")
    for key, row in stages.items():
        row["title"], row["note"] = titles[key], notes[key]
        row["legend"] = {"input": "DAPI intensity", "out": "Wall probability",
                         "prot": "Mean absolute output"}.get(key, "Mean absolute activation")
    return stages


def summary(root):
    h = wr.read(root / wr.OUT / "comparison/summary.json")["methods"]["H selected"]["wall_dice"]
    return f"""<div><p class="eyebrow">Method H · Blood vessel reconstruction</p>
      <h1>Inside the residual U-Net</h1>
      <p>How does Method H turn cell shapes, nuclear fluorescence and RNA evidence into a blood vessel wall map?</p></div>
      <div class="findings"><a href="#h-network">Follow one human skin tile through the network ↓</a>
      <p>Four steps reduce a 512 × 512 image to 32 × 32. Four return it to the original grid.
      Shortcuts bring fine detail back at every scale.</p>
      <p><a href="#h-training">Mean wall Dice {h["mean"]:.3f} across {h["n"]} held-out donors</a><br>
      This measures agreement with a registered protein reference. Anatomical identity remains unverified.</p></div>"""


def _diagram(trace, stages):
    # Columns on the two sides share a spatial resolution. The bottom row turns the path upward.
    positions = {
        "input": (0, 0, 36), "out": (43, 0, 27), "prot": (73, 0, 27),
        "enc.3": (30, 85, 40),
    }
    skips = []
    for i in range(4):
        left, right = ("stem" if not i else f"enc.{i-1}"), f"dec.{i}"
        y = 17*(i+1)
        positions[left], positions[right] = (0, y, 36), (64, y, 36)
        width = stages[left]["output"][0]
        skips.append(f'<span class="mh-skip" data-from="{left}" data-to="{right}" style="top:{y+6}%">'
                     f'<span>+{width}</span></span>')
    boxes = []
    for key, item in stages.items():
        x, y, w = positions[key]
        c, h, _ = item["output"]
        active = str(key == "dec.1").lower()
        title = escape(item["title"])
        boxes.append(f"""<button type="button" class="mh-node" data-stage="{key}"
             aria-label="{title}, {c} channels at {h} by {h}" aria-pressed="{active}" aria-controls="mh-inspector"
             style="left:{x}%;top:{y}%;width:{w}%"><b>{title}</b><span>{c} × {h}²</span></button>""")
    vertical = "".join(
        f'<i class="mh-arrow {side}" style="top:{12+17*i}%"></i>'
        for side in ("mh-down", "mh-up") for i in range(4) if i or side == "mh-down"
    )
    params = trace["parameters"]
    return f"""
<section id="h-network">
<p class="eyebrow">01 · Architecture</p>
<h2>How the network keeps fine detail</h2>
<p>Follow the arrows down, across the bottleneck and up. Each box lists channels × grid size.
The dashed skips carry features straight across to the decoder. <strong>Choose a box to see its response.</strong></p>
<figure>
  <div class="mh-layout">
    <div class="mh-diagram" role="group" aria-label="Residual U-Net stages in execution order">
      <div class="mh-branch" aria-hidden="true"></div>
      <div class="mh-fork" aria-hidden="true"></div>
      <div class="mh-bend" aria-hidden="true"></div>
      {vertical}{"".join(skips)}{"".join(boxes)}
    </div>
    <div class="mh-panel" id="mh-inspector">
      <div class="mh-stepper">
        <button type="button" id="mh-prev" aria-label="Previous network stage">←</button>
        <h3 id="mh-stage" aria-live="polite"></h3>
        <button type="button" id="mh-next" aria-label="Next network stage">→</button>
      </div>
      <div class="mh-response">
        <img id="mh-map" width="256" height="256" alt="Selected network response on the BK30 example">
        <div>
          <div id="mh-range"><span></span><i></i><span></span></div>
          <div class="caption" id="mh-units"></div>
        </div>
      </div>
      <div class="mh-stats"><span id="mh-shape"></span><span id="mh-params"></span></div>
      <p id="mh-explanation"></p>
    </div>
  </div>
  <figcaption><b>One forward pass on Steele skin, donor BK30.</b> The same 256 µm square fills every view.
  Yellow indicates larger values. Hidden features use a separate contrast scale at each stage.
  These maps illustrate one network, one view and one tile. The benchmark combines three networks and overlapping tiles.</figcaption>
</figure>
<details id="mh-blocks"><summary>{trace["blocks"]} residual blocks and {params:,} trainable parameters</summary>
  <div class="grid">
    <div><h4>Within a block, add</h4>
      <p>Two 3 × 3 convolutions form the main path. Each has batch normalization and the first also has
      a SiLU activation. If width or resolution changes, a 1 × 1 convolution and batch normalization match
      the shortcut to the main path. Otherwise the shortcut passes the input through unchanged.</p>
      <p class="mh-formula">y = SiLU(F(x) + S(x))</p>
    </div>
    <div><h4>Across the U, concatenate</h4>
      <p>The decoder stacks the upsampled channels and the encoder channels side by side.
      This preserves both sets until a residual block mixes them. For example, the first decoder combines
      256 coarse channels with 192 from the encoder, then reduces 448 to 192.</p>
      <p class="mh-formula">D = Res(concat(upsample(x), skip))</p>
    </div>
  </div>
  <p>The auxiliary branch accounts for {stages["prot"]["params"]} parameters and runs only when requested.
  The inference path uses {params-stages["prot"]["params"]:,} parameters. Counts include trainable batch normalization
  coefficients and exclude running statistics.</p>
  <h4>Reading the response maps</h4>
  <p>The measured example uses the held-out BK30 weights from fold {FOLD}, seed {SEED}, with PyTorch
  {escape(trace["torch"])} on CPU. It uses the upper-left tile of BK30 field 1 in section {trace["binding"]["section"]}.
  For each hidden stage we display the mean absolute value across its output channels and clip colors to the 1st
  and 99.5th percentiles. The auxiliary branch uses the same display rule. DAPI and the main wall probability
  use a fixed range from 0 to 1. At the finest resolution the display averages 2 × 2 pixels.
  A feature response alone cannot identify a vessel or assign a biological role to a channel.</p>
</details>
</section>"""


def _input_view(field):
    buttons = []
    for i, (_, label, _) in enumerate(CHANNELS):
        buttons.append(f'<button type="button" data-channel="{i}" aria-pressed="{str(i==4).lower()}" '
                       f'aria-controls="mh-preview"><canvas width="512" height="512" aria-hidden="true"></canvas>'
                       f'<span>{i+1} · {label}</span></button>')
    return f"""
<section id="h-inputs">
<p class="eyebrow">02 · Input channels</p>
<h2>Six views of one skin field</h2>
<p>Method H receives a 512 × 512 tile at 0.5 µm per pixel. The channels share one coordinate system.
Choose a channel and add the held-out prediction or the protein reference.</p>
<figure>
  <div class="mh-inputs">
    <div>
      <div class="mh-thumbs" role="group" aria-label="Choose input channel">{"".join(buttons)}</div>
      <p id="mh-definition" aria-live="polite"></p>
    </div>
    <div class="mh-example">
      <div class="mh-choose"><label for="mh-overlay">Overlay</label>
        <select id="mh-overlay"><option value="none">Input alone</option>
          <option value="H" selected>Held-out Method H</option><option value="L">Protein reference</option></select>
      </div>
      <div class="mh-square">
        <canvas id="mh-preview" width="512" height="512" aria-label="BK30 input with selected overlay"></canvas>
        <span class="mh-scale">50 µm</span>
      </div>
      <div class="mh-key"><span id="mh-under"></span>
        <span id="mh-wall">Wall</span><span id="mh-lumen">Lumen</span><span id="mh-ignore" hidden>Unscored</span>
      </div>
    </div>
  </div>
  <figcaption><b>Steele et al. · {escape(field["physical_section"])} · BK30 field 1.</b>
    The six thumbnails and the overlay show the same 256 µm crop. The overlay comes from the full section,
    using the ensemble that withheld BK30. Stains measured on the same tissue supplied the reference.</figcaption>
</figure>
<details id="mh-rna"><summary>Where the endothelial signal comes from</summary>
  <p>A separate RNA classifier compares blood endothelium with 15 alternatives. Its nine source donors are
  separate from the nine donors in the mapping study. For each cell, <i>m</i> is the log-likelihood margin
  over the best alternative and <i>n</i> counts assigned classifier transcripts with quality scores of at least 20.</p>
  <p class="mh-formula">Graded score = min(1, n / 10) × sigmoid(m / (0.2 × max(n, 1)))</p>
  <p>Cells with fewer than 10 transcripts or conflicting lineage evidence are capped at 0.5.
  Eligible cells with a positive margin are kept just above the decision boundary if needed.
  A score above 0.5 supplies the first two binary input channels. Channel six retains the graded evidence.
  The score has no probability calibration.</p>
  <p>Raw transcripts enter upstream cell classification. The network itself sees the six images shown above.
  Cell outlines can depend on additional boundary stains, so this study cannot establish performance from DAPI alone.</p>
</details>
</section>"""


def _decode(cfg, cutoff):
    stride = cfg["training"]["stride_px"]
    area = cfg["evaluation"]["min_area_um2"]
    return f"""
<section id="h-masks">
<p class="eyebrow">03 · Outputs</p>
<h2>From pixel scores to blood profiles</h2>
<div class="grid">
  <div>
    <h4>Training uses two heads</h4>
    <p>The main head estimates background, blood lumen and wall with a three-way softmax.
    A fourth channel estimates the entire profile with a sigmoid. The fifth learns distance to the boundary.</p>
    <p>An auxiliary head learns four protein intensity maps. Protein images supply training targets.
    The network needs no protein image at prediction time.</p>
  </div>
  <div>
    <h4>Inference keeps four probabilities</h4>
    <p>At a nominal stride of {stride} pixels, neighboring tiles overlap by {512-stride} pixels.
    A tapered window gives more weight to their centers. The predictor averages class and whole-profile
    probabilities across views, networks and tiles, then records 8-bit values.</p>
    <p class="mh-formula">p<sub>profile</sub> = (p<sub>lumen</sub> + p<sub>wall</sub> + p<sub>whole</sub>) / 2</p>
  </div>
</div>
<p>Keep pixels at or above the chosen cutoff. Group touching pixels, including diagonals, and remove
components smaller than {area} µm² ({int(area/cfg["grid_um"]**2)} pixels).
Within retained profiles, a pixel is lumen if its lumen probability exceeds its wall probability.
The remaining pixels form the wall.</p>
<details id="mh-loss"><summary>Training losses and the model for new sections</summary>
  <p>Weighted cross-entropy uses class weights 1, 3 and 2 for background, lumen and wall.
  The loss also measures overlap of lumen and wall, whole-profile overlap and binary cross-entropy,
  centerline agreement of walls, and errors in distance and protein intensity.</p>
  <p class="mh-formula">Loss = L<sub>class</sub> + L<sub>Dice</sub> + L<sub>whole</sub>
    + 0.2 L<sub>centerline</sub> + 0.2 L<sub>distance</sub> + 2 L<sub>protein</sub></p>
  <p>Undecided pixels contribute no mask or distance loss. The auxiliary loss can use those pixels
  where the protein images have adequate registration.</p>
  <p>The three final networks were refitted on all nine donors using the most frequently chosen configuration.
  Their cutoff of {cutoff:.1f} is the median across validation folds. The standalone predictor defaults to eight
  views, while the held-out study used two. The refit has no separate held-out score.</p>
</details>
</section>"""


def _training(cfg, geometry, metrics, records):
    t = cfg["training"]
    choices = "".join(
        f'<option value="{i}" {"selected" if i==FOLD else ""}>{escape(r["donor"])}</option>'
        for i, r in enumerate(records)
    )
    main, recall, precision, f1 = (metrics[k] for k in ("wall_dice", "wall_recall", "wall_precision", "f1"))
    scored = [r for r in geometry if r["scored"] == "True"]
    return f"""
<section id="h-training">
<p class="eyebrow">04 · Training and evaluation</p>
<h2>Which network saw which donor?</h2>
<p>Steele et al. imaged human skin with Xenium and Akoya. This study used {len(geometry)} registered sections
with {sum(int(r["cells"]) for r in geometry):,} cell records from {len(records)} donors.
{len(scored)} sections contributed to testing. Seven serial BK22 sections were reserved for training when BK22 was in the training group.</p>
<figure>
  <div class="controls">
    <label>Held-out donor <select id="mh-fold">{choices}</select></label>
    <label>Validation measure <select id="mh-metric">
      <option value="wall">Wall Dice</option><option value="lumen">Lumen Dice</option>
      <option value="vessel">Whole-profile Dice</option><option value="criterion">Checkpoint score</option>
    </select></label>
  </div>
  <div class="mh-training-grid">
    <div id="mh-curves" aria-label="Validation history for three independent fits"></div>
    <div class="mh-fold-info" id="mh-split" aria-live="polite"></div>
  </div>
  <figcaption>Each line follows one fit. Diamonds mark the checkpoints retained by the combined score.
  Validation uses soft Dice on {t["val_tiles"]} fixed tiles. Held-out Dice compares the three-network
  ensemble’s wall mask with the reference across whole test sections.</figcaption>
</figure>
<details id="mh-selection"><summary>Optimization, checkpoint selection and possible optimism</summary>
  <p>Each fold uses seven donors to fit the network, one for validation and one for testing.
  Training samples {t["batch"]} tiles per batch and uses AdamW with a nominal learning rate of {t["lr"]},
  weight decay {t["weight_decay"]} and {t["warmup"]} warmup steps. Augmentations include rotations,
  reflection, changes of scale and DAPI intensity, and blur.</p>
  <p>Every {t["eval_every"]} steps, the validation tiles evaluate an exponential moving average of the weights.
  The highest score below determines the saved checkpoint. Training stops after {t["patience"]} evaluations
  without improvement or at the scheduled limit.</p>
  <p class="mh-formula">Checkpoint score = ½ (wall Dice + whole-profile Dice) + ¼ lumen Dice</p>
  <p>At seed 11 the validation sections ranked seven configurations by wall Dice at a fixed 0.5 cutoff.
  The first setting within 0.002 of the best in a fixed order won. All folds chose the graded score.
  Seven selected the longer 4,000-step schedule, one the standard 2,000 steps and one the 2,000-step
  schedule with perturbed cell calls. None gained enough from eight views to replace two.
  Each fold chose a cutoff from 0.3 through 0.7 in 0.1 steps by validation profile F1.</p>
  <p>The graded score formula was chosen after inspecting labels from all nine donors, before test scoring.
  This can introduce optimism. Repeating the comparison within training donors alone favored the same
  formula in all nine folds.</p>
</details>
<h3>What the held-out comparison shows</h3>
<p>Against protein-derived labels, mean wall Dice was <strong>{main["avgH"]:.3f} for H</strong> and
{main["avgA"]:.3f} for A. The paired gain was {main["delta"]:.3f} (95% interval {main["low"]:.3f} to {main["high"]:.3f}).
H recovered more labeled wall (recall {recall["avgH"]:.3f} versus {recall["avgA"]:.3f})
at lower precision ({precision["avgH"]:.3f} versus {precision["avgA"]:.3f}).</p>
<p>These estimates average sections within each donor and give each donor equal weight. The paired interval
uses a t distribution with eight degrees of freedom. H learned from the same labeling process used in the
benchmark. The two methods also differ in how they identify endothelial cells.</p>
<p class="note">Profile F1 of {f1["avgH"]:.3f} for H at 0.5 intersection over union is a protein-proxy diagnostic.
A connected region can join distinct fragments or miss small walls. Independent blinded tracings, verified
negative fields and adjudication are needed before these maps can support patient estimates.</p>
<p><a href="index.html#shapes">Compare A and H on different section shapes</a> ·
<a href="method-a.html#geometry">See how Method A connects cells</a></p>
</section>"""


def render(root: Path) -> str:
    root = Path(root)
    trace = _trace(root)
    stages = _stage_info(trace)
    field = _field(root)
    cfg, geometry, metrics, records, cutoff = _fold_records(root)
    data = {"stages": stages, "images": _examples(root), "channels": [row[1:] for row in CHANNELS],
            "folds": records}
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return "".join((
        "<style>", (root / "reporting/method_h_page.css").read_text(encoding="utf-8"), "</style>",
        _diagram(trace, stages), _input_view(field), _decode(cfg, cutoff), _training(cfg, geometry, metrics, records),
        '<script type="application/json" id="mh-data">', payload, "</script>",
        "<script>", (root / "reporting/method_h_page.js").read_text(encoding="utf-8"), "</script>",
    ))


if __name__ == "__main__":
    _main()

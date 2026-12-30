"""Method A and morphology H. Offline HTML for the shared report builder."""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

from . import profile_records, shapes
from . import wall_records as wr


def inputs(root: Path) -> list[Path]:
    out = root / wr.OUT
    return [
        *(root / "reporting" / name for name in ("walls.py", "wall_records.py", "walls.js",
                                                 "walls.css", "walls_probe.js")),
        *(root / wr.CONFIG / name for name in ("plan.yaml", "amendment1.yaml")),
        *(out / name for name in wr.RECORDS),
        root / wr.MANIFEST,
        *wr.figure_files(root),
        *profile_records.inputs(root),
    ]


def signed(x):
    return f"{x:+.3f}".replace("-", "−")


def interval(v):
    return f"{signed(v['low'])} to {signed(v['high'])}"


def table(headings, body):
    head = "".join(f'<th scope="col">{h}</th>' for h in headings)
    rows = "".join(f'<tr><th scope="row">{r[0]}</th>' + "".join(f"<td>{x}</td>" for x in r[1:]) + "</tr>"
                   for r in body)
    return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'


DISAGREEMENTS = {"h_only": "H alone matches", "a_only": "A alone matches",
                 "missed": "Both miss", "extra": "Unmatched H"}


def field_options(items):
    opts = []
    for random, group in [(True, "Random vessel fields"), (False, "Selected disagreements")]:
        opts.append(f'<optgroup label="{group}">')
        for r in items:
            if (r["kind"] == "random") == random:
                tag = "Field " + r["name"].split("_")[-1] if random else DISAGREEMENTS[r["kind"]]
                # A vessel-rich random field with both isolated and adjacent profiles.
                default = " selected" if r["name"] == "CE4_2" else ""
                opts.append(f'<option value="{r["name"]}"{default}>{r["donor"]} · {tag}</option>')
        opts.append("</optgroup>")
    return "".join(opts)


def field_link(r, text):
    return f'<a href="#w-viewer" data-field="{escape(r["name"])}">{escape(text)}</a>'


def viewer(items, over):
    panes = [
        "Protein stain",
        ('<select id="w-ref" aria-label="Second reference"><option value="dapi">DAPI</option>'
        '<option value="L">Protein mask</option></select>'),
        "Method A", "Method H",
    ]
    panels = "".join(f"""
        <div class="w-pane">
          <div class="w-title">{label}</div>
          <div class="w-window" tabindex="0" role="group" aria-describedby="w-help">
            <div class="w-slide"><img class="w-under" alt="" hidden><img class="w-image" alt=""><i class="w-box" hidden></i></div>
            <i class="w-pointer" hidden></i>
          </div>
          <div class="w-caption" id="w-cap-{i}"></div>
        </div>""" for i, label in enumerate(panes))
    levels = "".join(f'<option value="{w}">{wr.SIDE_UM/w:g} µm/px · {w}²</option>' for w in wr.WIDTHS)
    registered = len({r["section"] for r in items})
    n_donors = len({r["donor"] for r in items})
    n_pieces = len({r["physical_section"] for r in items})
    # Each thumbnail was resized with one common scale, rounded to integer image dimensions.
    locations = [r for r in items if r["section"] == over["section"]]
    wr.require(len(locations) == 2 and all(r["kind"] in DISAGREEMENTS for r in locations), "overview markers")
    markers = "".join(
        f'<a href="#w-viewer" data-field="{r["name"]}" aria-label="Inspect {over["donor"]} region {i}" '
        f'class="w-locator" style="left:{r["x_px"]*50/over["width_um"]:.4f}%;'
        f'margin-top:{r["y_px"]*50/over["width_um"]:.4f}%;width:{wr.SIDE_UM*100/over["width_um"]:.4f}%">'
        f'<b>{i}</b></a>' for i, r in enumerate(locations, 1))
    overview = "".join(f'<figure><h4>{name}</h4><div class="w-context">'
                       f'<img alt="{name} across Steele skin sample {over["donor"]}" '
                       f'width="1100" height="830" src="{over["images"][k]}">{markers}</div></figure>'
                       for k, name in [("L", "Protein mask"), ("A", "Method A"), ("H", "Method H")])
    links = " · ".join(field_link(r, f'Region {i} — {DISAGREEMENTS[r["kind"]]}')
                       for i, r in enumerate(locations, 1))
    return f"""
    <section id="walls">
      <p class="eyebrow">Steele et al. · Human skin</p>
      <h2>Trace the same vessel across four views</h2>
      <p>Compare stain, DAPI and both maps at four resolutions. <a href="#w-whole" id="w-context-link">See a whole {over["donor"]} sample</a>
      or <a href="#shapes">browse rings, long sections and other shapes</a>.</p>
      <figure id="w-viewer" class="w-view" aria-label="Matched Steele skin fields">
        <div class="w-bar">
          <div class="w-control w-picker">
            <label for="w-field">Skin field <span id="w-position"></span></label>
            <div class="w-choose">
              <button type="button" id="w-prev" aria-label="Previous field">‹</button>
              <select id="w-field">{field_options(items)}</select>
              <button type="button" id="w-next" aria-label="Next field">›</button>
            </div>
          </div>
          <div class="w-control w-display">
            <label for="w-view">Map display</label>
            <select id="w-view">
              <option value="dapi">Maps on DAPI</option><option value="protein">Maps on stain</option>
              <option value="masks">Maps alone</option><option value="diff">Profile differences</option>
            </select>
          </div>
          <div class="w-control w-resolution">
            <label for="w-resolution">Resolution</label>
            <select id="w-resolution">{levels}</select>
          </div>
          <div class="w-control w-mag">
            <span id="w-mag-label">Zoom</span>
            <div class="w-zoom" role="group" aria-labelledby="w-mag-label">
              <button type="button" data-z="1" aria-pressed="true">1×</button>
              <button type="button" data-z="2" aria-pressed="false">2×</button>
              <button type="button" data-z="4" aria-pressed="false">4×</button>
            </div>
          </div>
          <button type="button" id="w-expand" aria-controls="w-panes" aria-pressed="false">Larger panels</button>
        </div>
        <div class="w-status"><span id="w-location"></span><span id="w-span" aria-live="polite"></span></div>
        <div id="w-panes" class="w-panes">{panels}</div>
        <div class="w-bottom">
          <span class="w-scale"><i></i><span id="w-length">50 µm</span></span>
          <div id="w-mask-key" class="w-key"><span><i style="--key:#ff3c3c"></i>Blood wall</span>
          <span><i style="--key:#00c8ff"></i>Inferred lumen</span></div>
          <div id="w-diff-key" class="w-key" hidden>
            <span><i style="--key:#e1e1e1"></i>Shared</span><span><i style="--key:#ffaa00"></i>Map only</span>
            <span><i style="--key:#c85aff"></i>Protein mask only</span>
          </div>
          <span id="w-inspect" aria-live="polite"></span>
        </div>
        <figcaption id="w-help">Drag a zoomed panel to pan all four views. Keyboard controls are + and − to zoom, arrows to pan and 0 to reset.
          Scores use the full 320 × 320&nbsp;µm field.</figcaption>
      </figure>
      <details><summary>Resolution, color key and field selection</summary>
        <p>The finest view uses the registered 0.5 µm grid. Method A starts at 1 µm and each pixel spans two grid
        cells per side. H predicts at 0.5 µm. The other views average 2 × 2, 4 × 4 or 8 × 8 grid cells per pixel.
        Fine walls can fade at coarse resolutions. Zoom changes the width of tissue in view.
        At high magnification individual image pixels are shown without smoothing. Neither control
        changes segmentation, staining or the optical resolution of the microscope.</p>
        <p>The Akoya composite shows CD31 in red, CD34 in green, collagen IV in blue and smooth muscle actin in red and green.
        DAPI shows Xenium nuclei. The protein mask comes from the same stain, with gray for unresolved tissue.
        Differences compare the predicted profile, including enclosed space, with this mask. A disagreement can arise
        from a mapping error, registration error or a poor reference label.</p>
        <p>The {len(items)} fields cover {n_pieces} physical sections across {registered} registered skin samples from
        {n_donors} donors in <a href="https://doi.org/10.1038/s41591-026-04738-3">Steele et al.</a>
        Some samples contain several tissue pieces. We matched each field to the original DAPI image,
        confirmed the donor and tissue block in the archive and checked the full crop against the section bounds.
        Two fields per donor were sampled at random with at least 80% decided pixels and 300 µm² of labeled vessel.
        Eight more fields show selected disagreements, two per category. Yellow boxes locate profiles from
        whole-section matching. The examples exclude the blinded review areas.</p>
        <p>Field Dice measures wall overlap on the 0.5 µm evaluation grid. Profile matches require intersection over
        union ≥ 0.50. Counts may change when a crop cuts through a profile. The results below use entire sections.</p>
      </details>
      <details id="w-whole"><summary>Locate two example fields in a whole Steele skin sample</summary>
        <div class="w-overview">{overview}</div>
        <p><b>{links}</b></p>
        <p>Steele sample {escape(over["section"])} spans {over["width_um"]/1000:.2f} mm.
        Select a numbered square to inspect that 320 µm field.
        H wall Dice was {over["wall_dice"]:.3f}, the lower of the two middle section scores.
        Thin profiles are emphasized for display on a dim DAPI background.</p>
      </details>
    </section>"""


def results(metrics, n_profiles, no_call):
    dice = metrics["wall_dice"]
    precision, recall = metrics["wall_precision"], metrics["wall_recall"]
    choices = "".join(f'<option value="{k}">{escape(v["label"])}</option>' for k, v in metrics.items())
    rows = [[escape(v["label"]), f'{v["avgA"]:.3f}', f'{v["avgH"]:.3f}', signed(v["delta"]), interval(v)]
            for v in metrics.values()]
    comparisons = table(["Measure", "A", "H", "H − A", "Paired 95% CI"], rows)
    return f"""
    <section id="performance">
      <p class="eyebrow">Held-out comparison</p>
      <h2>H recovers more of the labeled wall</h2>
      <p>Wall Dice was higher for H in all nine donors. H covered {recall['avgH']:.1%} of the protein-labeled wall,
      compared with {recall['avgA']:.1%} for A. The tradeoff was lower precision. Of the pixels H called wall,
      {precision['avgH']:.1%} overlapped the reference, compared with {precision['avgA']:.1%} for A.</p>
      <figure class="w-chart">
        <div class="w-chartbar">
          <select id="w-metric" aria-label="Performance measure">{choices}</select>
          <div class="w-key"><span><i class="w-a"></i>Method A</span><span><i class="w-h"></i>Method H</span></div>
        </div>
        <div id="w-plot" aria-label="Paired donor scores"></div>
        <div id="w-result" aria-live="polite"></div>
        <figcaption>Each line joins scores for one donor. Hover over a point for its value.
        The 16 scored skin sections contained {n_profiles:,} protein-derived profiles. Each donor counts once.
        Intervals are approximate because the training sets overlap and only nine donors were tested.</figcaption>
      </figure>
      <p>Leaving out each donor in turn gave a mean wall Dice difference of {signed(dice['loo'][0])} to
      {signed(dice['loo'][1])}. H also merged more neighboring profiles than A
      ({metrics['merged_share']['avgH']:.1%} versus {metrics['merged_share']['avgA']:.1%}).
      Treat a continuous outline as a hypothesis about connectivity.</p>
      <div class="note"><b>Where both methods struggle</b>
        <p>In a post hoc check, {no_call["profiles"]:,} labeled profiles had no area overlapping a cell called
        blood endothelial by H’s input classifier. Mean donor recall in this subset was {no_call["A"]:.1%}
        for A and {no_call["H"]:.1%} for H. A blank area on either map can still contain a vessel.</p>
      </div>
      <details id="w-score-table"><summary>All metrics, paired intervals and scoring rules</summary>
        {comparisons}
        <p><b>Wall Dice</b> = 2 |P ∩ R| / (|P| + |R|), where P is the predicted wall and R is the protein mask
        on scorable tissue. Precision divides the intersection by |P| and recall by |R|. Edge agreement counts
        both sets of wall edges within 2 µm of the other.</p>
        <p><b>Profile F1</b> = 2 matches / (2 matches + extras + misses). Profiles are eight-connected wall
        and lumen components of at least 22 µm². Matching is one to one at intersection over union ≥ 0.50.
        Predictions with more than half their area outside scored tissue are exempt if unmatched.
        F1 is a diagnostic for agreement with the protein proxy. Tissue outside the scored region contributes no
        negative labels.</p>
        <p>Each ordinary measure averages section scores within a donor. For size groups and contacts,
        counts are pooled within donor first. Size uses equivalent outer diameter. A contact covers at least 10%
        of the scorable area of a reference profile. Split share counts contacted labels touched by multiple
        predictions. Merge share counts contacting predictions touching multiple labels. Lower is better for these
        two measures.</p>
        <p>For each paired donor difference d, the 95% interval is mean(d) ± t<sub>0.975,8</sub> × SD(d) / √9.
        These descriptive intervals have no multiplicity adjustment. The A and H comparison is descriptive.
        The original qualification criteria remain unchanged.</p>
      </details>
    </section>"""


def methods(root, geometry, folds, plan, picks, views, summary, tile):
    channels = wr.picture(root / wr.OUT / "figures/channels.webp", (1552, 1032))
    scored = [r for r in geometry if r["scored"] == "True"]
    stain = [float(r["stain_outline"]) for r in geometry]
    nx = summary["differences"]["H, outlines from nuclei - H selected"]["wall_dice"]
    data = []
    descriptions = {"graded": "Graded", "graded_calls": "Noisy calls", "graded_long": "Longer fit"}
    for f in folds:
        i, d = str(f["fold"]), f["test"]
        cells = sum(int(r["cells"]) for r in scored if r["donor"] == d)
        data.append([d, len(f["scored_sections"]), f"{cells:,}", f["validation"],
                     descriptions[picks[i]], views[i], f'{summary["threshold"]["H selected"][d]:.1f}'])
    design = table(["Test donor", "Scored sections", "Cells", "Validation donor", "H setting", "Views",
                    "Cutoff"], data)
    profile_donors = ", ".join(plan["calls"]["source_donors"])
    return f"""
    <section id="methods">
      <p class="eyebrow">Training data and design</p>
      <h2>Two ways to draw a blood vessel wall</h2>
      <p><a href="https://doi.org/10.1038/s41591-026-04738-3">Steele et al.</a> measured human skin by Xenium
      spatial transcriptomics and same-section Akoya protein imaging. The study used {len(geometry)} registered
      sections from {len(folds)} donors, with {sum(int(r["cells"]) for r in geometry):,} segmented cell records.
      The {len(scored)} scored sections contained {sum(int(r["cells"]) for r in scored):,} cells.
      Seven serial sections from BK22 were reserved for training when that donor was in the training set.</p>
      <div class="grid">
        <div><h3><a href="method-a.html">Method A · Geometry →</a></h3>
          <p>In this comparison, A used blood endothelial cells identified by the Steele atlas. A starts with their cell polygons, then
          tests short gaps using cell orientation, competing tissue and intervening nuclei. An accepted link adds
          a narrow bridge. A bridge is inferred tissue even when both endpoints have strong evidence.</p>
          <p>There are no network weights to fit. For this comparison, each training set chose a maximum gap of
          8 µm from 2, 4 and 8 µm by mean profile F1. The archived 1 µm maps were expanded to the common
          0.5 µm grid for scoring.</p>
          <p><a href="method-a.html#geometry">Step through the geometry rules</a></p>
        </div>
        <div><h3><a href="method-h.html">Method H · Morphology →</a></h3>
          <p>A residual U-Net learns from six images of cells and nuclei. A separate RNA classifier supplies
          one endothelial score per cell. The network receives these scores along with shape and DAPI information.
          Protein stains supply training targets and are withheld during inference.</p>
          <p>Each fold fits on seven donors, uses one for validation and holds out one for testing.
          The validation donor determines the setting, stopping point and threshold. Three independent network
          fits contribute to each held-out prediction.</p>
          <p><a href="method-h.html#h-network">Inspect the network layer by layer</a></p>
        </div>
      </div>
      <figure class="w-inputs"><img src="{channels}" width="1552" height="1032"
        alt="Six input rasters from Steele skin section {tile['physical_section']}">
        <figcaption><b>Method H inputs from Steele skin section {tile['physical_section']}.</b>
        This 256 µm tile is the upper left of {field_link(tile, "BK30 field 1")}. Top row from left, endothelial cell shapes,
        their nuclei and the rims of all cells. Bottom row, all nuclei, DAPI and the graded endothelial score.
        Each input contains 512 × 512 pixels.</figcaption>
      </figure>
      <details id="w-folds"><summary>Donor split, endothelial score and model selection</summary>
        {design}
        <p>All donors other than the test and validation donors trained that fold. The separate classifier
        used nine other donors ({profile_donors}). It compares transcript likelihood under a blood endothelial
        profile with the best of 15 alternatives. With n quality-filtered transcripts and log-likelihood
        difference m, the graded score is min(1, n/10) × sigmoid(m / (0.2 × max(n, 1))).
        Fewer than 10 transcripts or conflicting lymphatic evidence caps the score at 0.5. A positive call
        requires a score above 0.5.</p>
        <p>The score formula was chosen after inspecting labels from all nine evaluation donors,
        before test scoring. This may inflate the estimates. Repeating that choice within the training
        donors alone favored the same formula in all nine folds. Each validation donor selected a setting by
        wall Dice and then a cutoff by profile F1. The final model refit on all donors has no separate test score.</p>
        <p>Across sections, {min(stain):.1%} to {max(stain):.1%} of cell outlines used boundary or interior stains.
        Expanding nuclei by 5 µm instead, with the same cell calls and no retraining,
        changed H wall Dice by {signed(nx['mean'])} (95% CI {signed(nx['lo'])} to {signed(nx['hi'])}).
        Performance with DAPI alone or in another tissue requires separate evaluation.</p>
      </details>
      <h3>What the reference can establish</h3>
      <p>A used five atlas cell labels (VE1_Art, VE2, VE3_Ven, VE3_Ven_APLN+ and VE4_Cap). H used its own
      upstream RNA classifier. The comparison measures the combined effect of cell identification and mapping.</p>
      <p>Registered CD31, CD34, collagen IV and smooth muscle actin helped define provisional blood wall labels.
      Automated rules and AI review produced the reference. H learned from the same labeling process, which
      can favor H in this comparison. Neither wall overlap nor a profile match establishes vessel identity,
      a patent lumen or continuity across sections.</p>
      <p><b>Next step.</b> Obtain independent, blinded wall tracings and verified negative fields, with repeat
      readings and adjudication. Review missed small profiles and apparent merges before drawing conclusions
      about individual vessels. The proxy scores do not authorize clinical estimates.</p>
      <details id="w-sources"><summary>Data, implementations and recorded results</summary>
        <ul>
          <li><a href="https://www.ebi.ac.uk/biostudies/bioimages/studies/S-BIAD3788">Steele archive S-BIAD3788</a>
            · <a href="../{wr.OUT}/reports/geometry.tsv">Section inventory</a>
            · <a href="../{wr.OUT}/folds.json">Donor folds</a></li>
          <li><a href="../method_a/predict.py">Method A inference</a>
            · <a href="../method_h_morphology/predict.py">Method H inference</a>
            · <a href="../reporting/prepare_fields.py">Field reconstruction</a></li>
          <li><a href="../{wr.SKIN}/by_section.tsv">Section scores</a>
            · <a href="../{wr.SKIN}/by_donor.tsv">Donor scores</a>
            · <a href="../{wr.SKIN}/endothelial_coverage.tsv">Endothelial coverage</a></li>
          <li><a href="../{wr.SKIN}/fields.json">Steele field locations and scores</a>
            · <a href="../reporting/wall_records.py">Score verification</a>
            · <a href="../reporting/walls.py">Report generation</a></li>
        </ul>
        <p>The tables contain the matched settings “A tuned” and “H selected”. Each location gives the upper-left
        corner in Xenium coordinates (µm) and on the registered grid (pixels). Some registered samples include
        multiple tissue pieces. The physical section ID identifies the piece containing that field.</p>
      </details>
    </section>"""


def render(root: Path) -> str:
    root = Path(root)
    out, reporting = root / wr.OUT, root / "reporting"
    folds = wr.read(out / "folds.json")
    donors = [f["test"] for f in folds]
    geometry = wr.rows(out / "reports/geometry.tsv")
    plan, picks, views = wr.verify_folds(root, out, folds, geometry)
    summary = wr.read(out / "comparison/summary.json")
    sections = wr.select_sections(out, folds, summary)
    metrics = wr.performance(out, donors, sections, summary)
    items, over, tile = wr.gallery(root, donors, sections["H"])
    n_profiles = sum(int(r["tp"] + r["fn"]) for r in sections["H"])
    no_call = wr.posthoc(out, donors, sections["H"])
    payload = json.dumps({"donors": donors, "metrics": metrics, "fields": items, "sideUm": wr.SIDE_UM,
                          "widths": wr.WIDTHS, "accession": wr.ACCESSION, "tissue": "human skin"},
                         separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return "".join((
        "<style>", (reporting / "walls.css").read_text(encoding="utf-8"), "</style>",
        viewer(items, over),
        shapes.render(root, sections),
        results(metrics, n_profiles, no_call),
        methods(root, geometry, folds, plan, picks, views, summary, tile),
        '<script type="application/json" id="w-data">', payload, "</script>",
        "<script>", (reporting / "walls.js").read_text(encoding="utf-8"), "</script>",
    ))

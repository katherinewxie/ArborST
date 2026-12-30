"""A visual atlas of observed profiles and a separate model of a cut through a hollow tube."""
from __future__ import annotations

import json
from pathlib import Path

from . import profile_records as pr
from . import wall_records as wr

# Captions refer to the visible tissue and held-out masks. The angle presets are independent models.
GUIDE = {
    "round": {
        "title": "Round ring", "span": 64, "preset": "across",
        "text": "A crosswise cut through a hollow tube gives a ring. Look for a continuous wall around a dark center.",
        "notes": [
            "A leaves a break at the upper left. H encloses the center but joins the wall to a neighbor on the left.",
            "The stain surrounds a dark core. A marks the core as wall, while H leaves an opening inside the wall.",
        ]},
    "oval": {
        "title": "Oval ring", "span": 88, "preset": "oblique",
        "text": "An oblique cut can stretch a ring into an ellipse. Flattening of the vessel can also produce an oval.",
        "notes": [
            "The stain traces a diagonal oval. A has no prediction in the detail view and H captures only two fragments.",
            "The narrow opening runs left to right. A traces part of the rim and H encloses a small central space.",
        ]},
    "long": {
        "title": "Long section", "span": 156, "preset": "along",
        "text": "A cut running along a vessel can expose two walls around a long central space. Follow both edges as they bend.",
        "notes": [
            "A picks up short pieces above and below the bend. H follows more of the central space but leaves a break on the left.",
            "The paired edges swing up to the right. H fills across neighboring profiles at the margins. A breaks the lower edge into pieces.",
        ]},
    "ribbon": {
        "title": "Thin ribbon", "span": 156, "preset": "graze",
        "text": "A lengthwise cut near the outside of the tube can graze only its wall. A collapsed lumen can give a similar strip.",
        "notes": [
            "A narrow vertical strip widens toward the base. Both maps interrupt the fine upper portion.",
            "The strip runs almost horizontally. A leaves several gaps and H connects more of its right side. Neither draws a lumen here.",
        ]},
    "arc": {
        "title": "Open arc", "span": 172,
        "text": "A curved wall can leave the section and reappear. A gap can also come from weak stain or incomplete segmentation.",
        "notes": [
            "A splits the C-shaped arc into shorter pieces. H follows most of its bend, with a gap near the upper end.",
            "The arch remains open below in the stain. H draws a thick continuous arch. A leaves a gap near its crown.",
        ]},
    "fork": {
        "title": "Apparent fork", "span": 156,
        "text": "The stain has several arms. A true branch and two closely apposed profiles can be difficult to separate in one plane.",
        "notes": [
            "Trace the descending arm from the junction. Both maps draw the fork and leave a break in the arm to the right.",
            "A separates the left arm from the center. H connects it. There is no independent 3D trace to settle the junction.",
        ]},
}


def tube(root):
    diagram = (root / "reporting/cut_diagram.html.in").read_text()
    return f"""
    <div id="cut-plane">
      <p class="eyebrow">Geometry illustration · Idealized straight tube</p>
      <h3>What changes when the cutting plane turns?</h3>
      <p>Start with a transverse cut. Turn the plane until it runs along the tube, then move it toward
      the outer wall. A lengthwise section can show two walls or just one strip.</p>
      <figure class="s-model">
        <div class="s-presets" role="group" aria-label="Try a cutting plane">
          <button data-cut="across" aria-pressed="false">Transverse</button>
          <button data-cut="oblique" aria-pressed="true">Oblique</button>
          <button data-cut="along" aria-pressed="false">Longitudinal</button>
          <button data-cut="graze" aria-pressed="false">Grazing</button>
        </div>
        <div class="s-model-body">
          <div class="s-diagrams">{diagram}</div>
          <div class="s-sliders">
            <label for="s-angle">Tilt from transverse <output id="s-degrees" for="s-angle"></output></label>
            <input id="s-angle" type="range" min="0" max="90" value="60">
            <label for="s-offset">Offset at center <output id="s-shift" for="s-offset"></output></label>
            <input id="s-offset" type="range" min="0" max="95" step="5" value="0">
            <div id="s-outcome" aria-live="polite"></div>
          </div>
        </div>
        <figcaption>Illustration only. The teal plane intersects a tube with a red wall and blue lumen.
        The section view looks straight at that plane. Offset is a fraction of the outer radius.
        <a id="s-compare" href="#shapes">Return to the skin examples ↑</a></figcaption>
      </figure>
      <details><summary>How the section is drawn and why the cut angle is uncertain</summary>
        <p>The model uses an infinitesimally thin plane through an ideal circular cylinder of outer radius
        1 and inner radius 0.64. The angle θ is between the tube axis and the plane normal. In coordinates
        (u, v) on the plane, the squared distance to the axis is <b>ρ² = (u cos θ + d)² + v²</b>, with
        offset d at u = 0. Points inside radius 0.64 lie in the lumen. The shell from 0.64 to 1 is wall.
        A centered oblique cut has a major to minor axis ratio of 1 / cos θ. At 90° the boundaries run in
        parallel. Only the portion inside the shown window is drawn.</p>
        <p>Real vessels bend, branch and deform. A finite section, neighboring tissue and staining gaps can all
        change the outline. The model explains possible appearances. We did not infer a cutting angle or the
        patency of a lumen from these images. See
        <a href="https://vmicro.iusm.iu.edu/hs_vm/docs/stn9.htm">Indiana University’s guide to sectioning tubes</a>
        and <a href="https://digitalhistology.org/histology-basics/tissue-preparation/tissue-5/">Digital Histology on planes of section</a>.</p>
      </details>
    </div>"""


def render(root: Path, scored) -> str:
    data = pr.gallery(root, scored)
    wr.require(list(GUIDE) == list(pr.PICKS), "shape categories")
    items = data["items"]
    for r in items:
        kind = r["name"].split("-")[0]
        # Both examples in each group must fit in the detail view, including the full proxy.
        row = pr.source(root, r["section"], r["vessel"])
        wr.require(max(row["w"], row["h"]) < 2 * GUIDE[kind]["span"], "clipped detail")
    donors = len({r["donor"] for r in items})
    samples = len({r["section"] for r in items})
    tabs = "".join(f'<button type="button" data-shape="{key}" aria-pressed="false">'
                   f'<canvas aria-hidden="true"></canvas><span>{g["title"]}</span></button>'
                   for key, g in GUIDE.items())
    selector = ('<select id="s-stain" aria-label="Tissue image"><option value="protein">Protein stain</option>'
                '<option value="dapi">DAPI</option></select>')
    panels = "".join(f'<div class="s-pane"><div>{title}</div><canvas id="s-pane-{i}" role="img"></canvas></div>'
                     for i, title in enumerate((selector, "Protein mask", "Method A", "Method H")))
    payload = json.dumps({**data, "guide": GUIDE}, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return f"""
    <style>{(root / 'reporting/shapes.css').read_text()}</style>
    <section id="shapes">
      <p class="eyebrow">Steele et al. · Human skin · Section shapes</p>
      <h2>From round rings to long sections</h2>
      <p>Choose a shape to compare two examples. The outline suggests how a vessel may have been cut.
      <a href="#cut-plane">Try different cutting planes</a> to see how a single tube can give several outlines.</p>
      <div id="s-gallery" role="group" aria-label="Profile shape">{tabs}</div>
      <div class="s-tools">
        <div class="s-options" role="group" aria-label="Skin example">
          <button type="button" data-case="0" aria-pressed="true">Example 1</button>
          <button type="button" data-case="1" aria-pressed="false">Example 2</button>
        </div>
        <label class="s-focus"><input type="checkbox" id="s-outline"> Outline profile</label>
        <select id="s-width" aria-label="Tissue width">
          <option value="detail">Detail</option><option value="full">Fixed · {pr.SIDE_UM} µm</option>
        </select>
      </div>
      <figure id="s-view">
        <div id="s-panes">{panels}</div>
        <div class="w-bottom">
          <span class="w-scale"><i id="s-bar"></i><span id="s-length"></span></span>
          <span class="w-key"><span><i style="--key:#ff3c3c"></i>Wall</span>
          <span><i style="--key:#00c8ff"></i>Inferred lumen</span>
          <span><i style="--key:#777"></i>Unresolved</span></span>
          <span id="s-location"></span>
        </div>
        <figcaption aria-live="polite">
          <div><strong id="s-caption"></strong> <span id="s-meaning"></span> <a id="s-cut" href="#cut-plane"></a></div>
          <div><strong>Compare the maps.</strong> <span id="s-note"></span></div>
        </figcaption>
      </figure>
      <details id="s-info"><summary>Profile measurements, selection and source images</summary>
        <p id="s-metrics"></p>
        <p>We selected {len(items)} tier A protein profiles visually from {samples} registered samples across
        {donors} Steele donors. We looked at the stain and protein mask before comparing either prediction.
        The shape names describe the visible section and are independent of the reference labels.
        These illustrations can overlap fields in the viewer. They add no cases to the evaluation
        and do not estimate shape frequencies or performance by shape.</p>
        <p>The yellow outline follows the outside of the selected protein profile, including its enclosed space.
        Other profiles in the square remain visible. The axis ratio compares the largest and smallest standard
        deviations of the profile’s pixel coordinates. It describes elongation, even for non-elliptical shapes.
        All views share the same 0.5 µm grid. Method A’s 1 µm pixels occupy two grid cells per side.
        Select a fixed width to compare sizes across shapes. Stain colors follow the
        <a href="#w-viewer">field viewer</a>.</p>
        <p><a href="../{pr.FOLDER}/profiles.json">Profile locations and measurements</a> ·
        <a href="../reporting/prepare_profiles.py">Image reconstruction</a> ·
        <a href="../reporting/profile_records.py">Section and shape checks</a></p>
      </details>
{tube(root)}
      <script type="application/json" id="s-data">{payload}</script>
      <script>{(root / 'reporting/shapes.js').read_text()}</script>
    </section>"""

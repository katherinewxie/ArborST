"""Presentation and evidence sources for the methods report."""
import json

from . import walls

TITLE = "ArborST · Mapping blood vessel walls"
NAV = {"top": "ArborST", "walls": "Fields", "shapes": "Shapes", "performance": "Results",
       "methods": "Study", "sources": "Sources"}
render = walls.render
inputs = walls.inputs
PROBES = ("walls", "shapes")
SHOTS = ("walls", "w-panes", "shapes", "s-view", "cut-plane", "performance", "methods")


def summary(root):
    data = json.loads((root / "outputs/method_h_morphology/comparison/summary.json").read_text())
    a = data["methods"]["A tuned"]["wall_dice"]
    h = data["methods"]["H selected"]["wall_dice"]
    change = data["differences"]["H selected - A tuned"]["wall_dice"]
    return f"""<div><p class="eyebrow">Stage I · Steele et al. · Human skin</p>
    <h1>Mapping blood vessel walls</h1>
    <p>How well do <a href="method-a.html">Method A</a> and <a href="method-h.html">Method H</a>
    recover blood vessel walls from spatial transcriptomics?</p></div>
    <div class="findings"><a href="#performance">Wall Dice &nbsp; {a['mean']:.3f} for A &nbsp;·&nbsp; {h['mean']:.3f} for H</a>
    <p>H recovered more of the protein-derived wall at lower precision. The mean gain across {h['n']} held-out donors was {change['mean']:.3f}
    (95% interval {change['lo']:.3f} to {change['hi']:.3f}).</p>
    <p><a href="#walls">Compare fields&nbsp;↓</a> &nbsp;·&nbsp; <a href="#shapes">Browse shapes&nbsp;↓</a><br>
    A 2D profile alone cannot establish which fragments belong to a single vessel.</p></div>"""


SOURCES = """<p>Method A uses the geometry implementation from <code>neon</code>. Morphology H and the matched comparison come from <code>3D</code>.
The display uses the same registered Steele skin fields and held-out predictions as the recorded comparison.
See the <a href="../provenance/README.md">historical verification notes</a> and <a href="../provenance/replayed_sections.txt">mask replay log</a>.</p>
<p><a href="../method_a/geometry.py">Geometry rules</a> · <a href="../method_h_morphology/compare.py">Mask replay</a> ·
<a href="../method_h_morphology/train.py">Training code</a> ·
<a href="method-h.html#h-training">Training settings and learning curves</a></p>"""

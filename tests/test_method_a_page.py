"""Verify the geometry page against the released Steele display and score archive."""

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

from reporting import method_a_page as page

ROOT = Path(__file__).resolve().parents[1]


class Fragments(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        fields = dict(attrs)
        if "id" in fields:
            self.ids.append(fields["id"])
        if "href" in fields:
            self.links.append(fields["href"])


@pytest.fixture(scope="module")
def rendered():
    return page.summary(ROOT) + page.render(ROOT) + page.SOURCES


def test_self_contained_geometry_page(rendered):
    assert all(p.is_file() for p in page.inputs(ROOT))
    fragments = Fragments()
    fragments.feed(rendered)
    assert len(fragments.ids) == len(set(fragments.ids))
    assert set(page.SHOTS) == set(page.NAV) - {"top", "sources"} <= set(fragments.ids)
    assert set(re.findall(r"\bMethod ([A-Z])\b", rendered)) == {"A", "H"}
    for link in fragments.links:
        if link.startswith("#"):
            assert link[1:] in fragments.ids
        elif link.startswith("../"):
            assert (ROOT / "reports" / link).is_file()
            assert "/comparison/" not in link and "/examples/" not in link
        else:
            assert link in {"method-h.html", "index.html#walls", "index.html#shapes"} or link.startswith(
                "https://"
            )


def test_geometry_steps_and_mapped_pixels(rendered):
    payload = json.loads(rendered.split('id="ma-data">', 1)[1].split("</script>", 1)[0])
    scenes = payload["scenes"]
    assert len(scenes) == 5 and list(scenes) == list(page.WINDOWS)
    cases = scenes["BK27_d1"]["states"]
    assert [r["profiles"] for r in cases.values()] == [3, 2, 1]
    assert [r["areas"]["inferred"] for r in cases.values()] == [0, 14, 45]
    assert [r["areas"]["lumen"] for r in cases.values()] == [0, 0, 139]
    assert "21%" in scenes["BK27_d1"]["observation"]
    assert "100% of A’s wall unresolved" in scenes["BK27_2"]["observation"]
    assert scenes["BK21_1"]["states"]["4"]["edges"][0]["code"] == "parallel_vessel_bridge"
    assert scenes["BK22_1"]["states"]["8"]["edges"][0]["blocked"] > 0.55
    assert scenes["BK51_d1"]["states"]["8"]["edges"][0]["cost"] > 1.25
    for item in scenes.values():
        assert set(item["images"]) == set(page.CHANNELS)
        assert all(uri.startswith("data:image/webp;base64,") for uri in item["images"].values())
        assert len({r["areas"]["cell_evidence"] for r in item["states"].values()}) == 1
        for g, run in item["states"].items():
            for edge in run["edges"]:
                assert (edge["gap"] > int(g)) == (edge["code"] == "distance")
            for key, path in run["paths"].items():
                # Each horizontal SVG run encloses a row of adjacent unit pixels.
                assert sum(map(int, re.findall(r"h(\d+)v1", path))) == run["areas"][key]


def test_donor_comparison_is_separate_from_illustrations():
    metrics, totals = page.gap_study(ROOT)
    assert len(metrics["wall_dice"]["values"]) == 9
    assert metrics["wall_dice"]["means"] == pytest.approx([0.550842, 0.557533, 0.564291], abs=1e-6)
    assert metrics["wall_dice"]["lo"] > 0 and metrics["wall_precision"]["hi"] < 0
    assert totals[4] == {"tp": 1365, "fp": 4385, "fn": 3357}
    assert totals[8] == {"tp": 1363, "fp": 3674, "fn": 3359}

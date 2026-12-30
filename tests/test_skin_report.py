"""Checks of the redistributable display data, independent of the private image cache."""
import json
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from reporting import wall_records as wr

ROOT = Path(__file__).resolve().parents[1]
SKIN = ROOT / wr.SKIN


def test_skin_fields_have_unique_source_sections():
    data = wr.read(SKIN / "fields.json")
    assert data["study"] == "Steele et al." and data["tissue"] == "human skin"
    assert data["accession"] == "S-BIAD3788"
    assert len(data["items"]) == 26
    manifest = wr.rows(ROOT / wr.MANIFEST)
    test_donors = {s: f["test"] for f in wr.read(ROOT / wr.OUT / "folds.json") for s in f["scored_sections"]}
    for r in data["items"]:
        assert test_donors[r["section"]] == r["donor"]
        assert wr.physical_section(manifest, r)["section"] == r["physical_section"]
    # Reject a wrong donor, a crop straddling the edge and an ambiguous assignment.
    field = data["items"][0]
    source = wr.physical_section(manifest, field)
    with pytest.raises(ValueError, match="Steele skin"):
        wr.physical_section(manifest, {**field, "donor": "unlisted"})
    with pytest.raises(ValueError, match="Steele skin"):
        wr.physical_section(manifest, {**field, "x_um": float(source["x1_um"]) - 300})
    with pytest.raises(ValueError, match="Steele skin"):
        wr.physical_section([source, source], field)


def test_maps_retain_spatial_coverage_at_every_resolution():
    """At coarse levels each channel represents coverage in the same physical square."""
    data = wr.read(SKIN / "fields.json")
    assert data["size_um"] == 320 and data["widths_px"] == [640, 320, 160, 80]
    layers = {"protein", "dapi", "L", "A", "H", "dA", "dH"}
    for field in data["items"]:
        with ZipFile(SKIN / (field["name"] + ".zip")) as z:
            assert sorted(z.namelist()) == sorted(f"{w}/{k}.webp" for k in layers for w in data["widths_px"])
            for code in layers - {"protein", "dapi"}:
                with z.open(f"640/{code}.webp") as stream:
                    full = np.asarray(Image.open(stream).convert("RGB"), dtype=np.int16)
                assert full.shape == (640, 640, 3)
                for width in (320, 160, 80):
                    factor = 640 // width
                    expected = full.reshape(width, factor, width, factor, 3).mean(axis=(1, 3))
                    with z.open(f"{width}/{code}.webp") as stream:
                        shown = np.asarray(Image.open(stream).convert("RGB"))
                    assert np.max(np.abs(shown - expected)) <= .5001, (field["name"], code, width)


def test_downloads_and_current_report_are_limited_to_a_and_h():
    assert wr.figure_digest(ROOT) == wr.FIGURE_SHA256
    for name, data in wr.score_tables(ROOT / wr.OUT).items():
        assert (SKIN / name).read_bytes() == data
    for name, column, count in [("by_donor", "method", 18), ("by_section", "name", 32)]:
        rows = wr.rows(SKIN / f"{name}.tsv")
        assert len(rows) == count and {r[column] for r in rows} == {"A tuned", "H selected"}
    page = (ROOT / "reports/index.html").read_text()
    assert set(re.findall(r"\bMethod ([A-Z])\b", page)) == {"A", "H"}
    payload = json.loads(page.split('id="w-data">', 1)[1].split("</script>", 1)[0])
    expected = wr.read(SKIN / "fields.json")["items"]
    assert len(payload["fields"]) == 26
    for field, record in zip(payload["fields"], expected, strict=True):
        images = field.pop("images")
        assert field == record
        assert set(images) == {"640", "320", "160", "80"}
        assert all(set(layers) == set(wr.PLANES) for layers in images.values())
    links = set(wr.read(ROOT / "runs/illustrated/report.json")["links"])
    assert not any("/comparison/" in link or "/examples/" in link for link in links)

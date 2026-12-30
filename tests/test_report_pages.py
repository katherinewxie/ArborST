"""Cross-page links, verified bytes and privacy boundaries for the complete offline release."""
import hashlib
import json
import re
from pathlib import Path

import pytest

from reporting import build, serve

ROOT = Path(__file__).resolve().parents[1]


def parse(text):
    doc = build.Links()
    doc.feed(text)
    doc.close()
    return doc


def test_check_links_uses_only_candidate_html():
    doc = parse('<a href="method-h.html#h-network">H</a>')
    assert doc.check({"method-h.html": parse('<section id="h-network"></section>')}) == set()
    with pytest.raises(ValueError, match="Missing anchor"):
        doc.check({"method-h.html": parse('<section id="other"></section>')})
    with pytest.raises(ValueError, match="Invalid link"):
        doc.check({})
    with pytest.raises(ValueError, match="Non-embedded"):
        parse('<img src="https://example.org/slide.png">')


def test_report_files_and_receipts():
    def record(name):
        return json.loads((ROOT / "runs/illustrated" / f"{name}.json").read_text())

    manifest, audit, preview = (record(k) for k in ("report", "browser", "loopback"))
    names = {"index.html", "method-a.html", "method-h.html"}
    assert set(manifest["pages"]) == set(audit["pages"]) == names
    assert audit["file_navigation"] == build.TOUR
    assert len({(a.split("#")[0], b.split("#")[0]) for a, b in zip(build.TOUR, build.TOUR[1:])}) == 6
    pages = {}
    for name in names:
        page = (ROOT / "reports" / name).read_bytes()
        checksum = hashlib.sha256(page).hexdigest()
        assert len(page) == manifest["pages"][name]["bytes"]
        assert checksum == manifest["pages"][name]["sha256"] == audit["pages"][name]["sha256"]
        assert checksum == preview["pages"]["/reports/" + name]
        text = page.decode()
        assert set(re.findall(r"\bMethod ([A-Z])\b", text)) == {"A", "H"}
        assert "method_g" not in text.lower() and "/runs/cache/" not in text
        doc = parse(text)
        assert names <= doc.targets
        assert f'href="{name}" aria-current="page"' in text
        pages[name] = doc
        _, module = build.PAGES[name]
        for result in audit["pages"][name]["viewports"]:
            assert result["errors"] == [] and result["resourceRequests"] == 0
            assert result["navigation"] == ["#" + anchor for anchor in module.NAV]
            assert result["plots"]
    links = set().union(*(doc.check(pages) for doc in pages.values()))
    assert sorted(p.relative_to(ROOT).as_posix() for p in links) == manifest["links"]
    assert not any(s in p for p in manifest["links"] for s in ("/cache/", "/comparison/", "/examples/", ".zip"))
    assert set(serve.routes()) == {"/" + path for path in manifest["links"]} | set(preview["pages"])
    for result in audit["pages"]["index.html"]["viewports"]:
        gallery = result["interactions"]["shapes"]
        assert gallery["profiles"] == 12 and gallery["images"] == 72 and gallery["views"] == 48

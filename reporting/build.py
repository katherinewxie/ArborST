"""Build self-contained pages, test all the candidates and promote them together."""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Direct script execution, including Slurm jobs, needs the local Method A implementation.
if not __package__:
    sys.path.insert(0, str(ROOT))

from reporting import browser_check as browser
from reporting import method_a_page, method_h_page, study

PAGES = {
    "index.html": ("Overview", study),
    "method-a.html": ("Method A", method_a_page),
    "method-h.html": ("Method H", method_h_page),
}
REPORTS = ROOT / "reports"
RUN = ROOT / "runs/illustrated"
SHOTS = ROOT / "runs/cache/illustrated/browser"
PLOTLY = HERE / "vendor/plotly-basic-2.35.2.min.js"
SIZES = (*browser.SIZES, (768, 1024))
TOUR = ["index.html", "method-a.html#geometry", "method-h.html", "index.html#shapes",
        "method-h.html#h-network", "method-a.html", "index.html#walls"]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = set()
        self.targets = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            if a["id"] in self.ids:
                raise ValueError(f"Duplicate id {a['id']}")
            self.ids.add(a["id"])
        if tag == "a" and a.get("href"):
            self.targets.add(a["href"])
        if tag in {"iframe", "link", "object", "embed"} or ("src" in a and not a["src"].startswith("data:")):
            raise ValueError(f"Non-embedded resource in {tag}")

    def check(self, pages):
        """Validate HTML links against this build, never against the last report on disk."""
        paths = set()
        for href in self.targets:
            u = urlsplit(href)
            if u.scheme == "https" and u.hostname:
                continue
            if u.scheme or u.netloc or u.query:
                raise ValueError(f"Invalid link {href}")
            if not u.path or u.path in pages:
                target = pages[u.path] if u.path else self
                if u.fragment and unquote(u.fragment) not in target.ids:
                    raise ValueError(f"Missing anchor {href}")
                continue
            p = (REPORTS / unquote(u.path)).resolve()
            if u.fragment or not p.is_relative_to(ROOT) or p.suffix == ".html" or not p.is_file():
                raise ValueError(f"Invalid link {href}")
            paths.add(p)
        return paths


def page(filename):
    _, module = PAGES[filename]
    tabs = "".join(f'<a href="{f}"' + (' aria-current="page"' if filename == f else '') + f'>{label}</a>'
                   for f, (label, _) in PAGES.items())
    nav = "".join(f'<a href="#{k}">{text}</a>' for k, text in module.NAV.items() if k != "top")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob:; font-src data:; object-src 'none'; base-uri 'none'; form-action 'none'">
<title>{html.escape(module.TITLE)}</title>
<style>{(HERE/'theme.css').read_text()}</style>
<script>{PLOTLY.read_text()}</script></head>
<body id="top"><nav aria-label="ArborST reports"><div class="nav-inner">
<a href="#top" class="nav-brand">ArborST</a>
<div class="nav-pages">{tabs}</div><div class="nav-sections">{nav}</div></div></nav>
<header><div class="inner">{module.summary(ROOT)}</div></header>
<main>{module.render(ROOT)}</main>
<footer id="sources"><div class="inner"><h3>Sources and reproducibility</h3>
{module.SOURCES}
<p><a href="../README.md">Repository guide</a> · <a href="../provenance/sources.json">Source revisions</a> ·
<a href="../reporting/build.py">HTML generator</a> · <a href="../reporting/README.md">Verification guide</a></p>
<p>All figures and controls work offline. Source links use files in the checkout. External references need a connection.</p>
<details><summary>Plotly.js 2.35.2 license</summary><p>{html.escape((HERE/'vendor/LICENSE.plotly').read_text())}</p></details>
</div></footer></body></html>"""


def render():
    if browser.sha(PLOTLY) != "138c2e81014b979dc00867a93da55b7605a17495ee78dd7afb433b7f021dfcfa":
        raise ValueError("Plotly source changed")
    files = {p for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    documents, data, pages = {}, {}, {}
    for filename, (_, module) in PAGES.items():
        result = page(filename)
        doc = Links()
        doc.feed(result)
        doc.close()
        for key in module.SHOTS:
            if key not in doc.ids:
                raise ValueError(f"Missing screenshot target {filename}#{key}")
        files.update(module.inputs(ROOT))
        documents[filename] = doc
        data[filename] = result.encode()
        pages[filename] = {"title": module.TITLE, "sha256": hashlib.sha256(data[filename]).hexdigest(),
                           "bytes": len(data[filename])}
    links = set().union(*(doc.check(documents) for doc in documents.values()))
    files.update(links)
    info = dict(**pages["index.html"], pages=pages,
                links=sorted(p.relative_to(ROOT).as_posix() for p in links),
                inputs={p.relative_to(ROOT).as_posix(): browser.sha(p) for p in sorted(files)})
    return data, info


def shots(filename):
    prefix = "" if filename == "index.html" else Path(filename).stem + "-"
    for size in browser.SIZES:
        for key in ("top", *PAGES[filename][1].SHOTS):
            yield f"{size[0]}-{prefix}{key}.png", key, size


def check(info, require_images):
    if json.loads((RUN / "report.json").read_text()) != info:
        raise ValueError("Report or input digest mismatch")
    audit = json.loads((RUN / "browser.json").read_text())
    if audit["sha256"] != info["sha256"] or browser.sha(RUN / "browser.json") != info["browser_sha256"]:
        raise ValueError("Browser record mismatch")
    if audit["file_navigation"] != TOUR:
        raise ValueError("Incomplete offline navigation")
    for filename, page_info in info["pages"].items():
        receipt = audit["pages"][filename]
        if browser.sha(REPORTS / filename) != page_info["sha256"] or receipt["sha256"] != page_info["sha256"]:
            raise ValueError(f"Page or browser receipt mismatch for {filename}")
        if [v["viewport"] for v in receipt["viewports"]] != [list(size) for size in SIZES] or any(
                v["errors"] or v["resourceRequests"] or v["pages"] != list(PAGES) for v in receipt["viewports"]):
            raise ValueError(f"Incomplete browser checks for {filename}")
        for name, _, size in shots(filename):
            item = audit["screenshots"][name]
            if list(size) != item["size"] or (require_images and browser.sha(SHOTS / name) != item["sha256"]):
                raise ValueError(f"Screenshot mismatch {name}")


def probe_for(filename):
    module = PAGES[filename][1]
    scripts = []
    for name in getattr(module, "PROBES", (module.__name__.split(".")[-1],)):
        body = (HERE / f"{name}_probe.js").read_text()
        scripts.append(f"report.interactions.{name}=await (async()=>{{\n{body}\n}})();")
    return ((HERE / "check.js").read_text().replace("__STUDIES__", "\n".join(scripts))
            .replace("__PAGES__", json.dumps(list(PAGES))).replace("__PAGE__", json.dumps(filename)))


def review(exe, info, folder):
    audit = {
        "sha256": info["sha256"], "firefox": subprocess.check_output([exe, "--version"], text=True).strip(),
        "pages": {}, "screenshots": {}, "retries": [],
    }
    for filename in PAGES:
        probe = probe_for(filename)
        candidate = folder / filename
        results = []
        for size in SIZES:
            label = f"{filename} {size[0]}"
            result = browser.capture(audit["retries"], label, exe, candidate, size, 200, None, "", probe)
            print(label, result, flush=True)
            if result["errors"] or result.get("viewport") != list(size) or result.get("resourceRequests") != 0:
                raise RuntimeError(f"Browser validation failed for {label}")
            results.append(result)
        audit["pages"][filename] = {"sha256": info["pages"][filename]["sha256"], "viewports": results}
    audit["viewports"] = audit["pages"]["index.html"]["viewports"]
    js = (HERE / "navigation_probe.js").read_text().replace("__TOUR__", json.dumps(TOUR))
    result = browser.capture(audit["retries"], "navigation", exe, folder / TOUR[0], browser.SIZES[0],
                             120, None, "", {name: js for name in PAGES})
    if result.get("visited") != TOUR:
        raise RuntimeError(f"Offline navigation failed: {result}")
    audit["file_navigation"] = result["visited"]
    print("Offline navigation", result["visited"], flush=True)
    for filename in PAGES:
        for name, key, size in shots(filename):
            audit["screenshots"][name] = browser.capture(
                audit["retries"], name, exe, folder / filename, size, 120, folder / name, "#" + key)
            print("Captured", name, flush=True)
    return audit


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    Path(tmp.name).replace(path)


def encoded(d):
    return (json.dumps(d, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode()


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--check", action="store_true", help="recompute all pages and check existing receipts")
    args.add_argument("--screenshots", action="store_true", help="also require private screenshot files with --check")
    options = args.parse_args()
    data, info = render()
    if not options.check:
        executable = shutil.which(os.environ.get("FIREFOX", "firefox"))
        if not executable:
            raise RuntimeError("Firefox required")
        with tempfile.TemporaryDirectory(dir=browser.scratch(executable), prefix="vessel-report-") as folder:
            folder = Path(folder)
            for name, content in data.items():
                (folder / name).write_bytes(content)
            audit = review(executable, info, folder)
            for name, spec in info["pages"].items():
                if browser.sha(folder / name) != spec["sha256"]:
                    raise RuntimeError(f"Candidate changed during verification: {name}")
            for name, digest in info["inputs"].items():
                if browser.sha(ROOT / name) != digest:
                    raise RuntimeError(f"Input changed during verification: {name}")
            for name in audit["screenshots"]:
                write(SHOTS / name, (folder / name).read_bytes())
            write(RUN / "browser.json", encoded(audit))
            info["browser_sha256"] = browser.sha(RUN / "browser.json")
            write(RUN / "report.json", encoded(info))
            for name in reversed(data):
                write(REPORTS / name, data[name])
    else:
        info["browser_sha256"] = browser.sha(RUN / "browser.json")
    check(info, options.screenshots or not options.check)
    for name, spec in info["pages"].items():
        print(REPORTS / name, spec["sha256"])
    print(len(info["inputs"]), "verified inputs,", len(info["links"]), "local sources")


if __name__ == "__main__":
    main()

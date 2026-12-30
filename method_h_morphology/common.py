"""Shared training settings, tissue metadata and the amended Method H plan."""
import json
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SHARED = yaml.safe_load((ROOT / "method_h_morphology/configs/shared.yaml").read_text())
P = {k: (ROOT / v if not v.startswith("/") else Path(v)) for k, v in SHARED["paths"].items()}
REFERENCE = ROOT / "runs/cache/reference"
PITCH = SHARED["grid_um"]


def info(s):
    return json.loads((P["registration"] / s / "qc_summary.json").read_text())


def sections():
    return [p.name for p in sorted(P["registration"].iterdir()) if p.name not in SHARED["excluded"]]


def donor(s):
    return info(s)["donor_id"]


def scored(s):
    """The published paired sections. The seven serial BK22 sections are training material only."""
    return bool(info(s)["is_published_17_validation"]) and s not in SHARED["excluded"]


def shape(s):
    q = info(s)
    return int(round(q["height_um"] / PITCH)), int(round(q["width_um"] / PITCH))


def commit():
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


HERE = Path(__file__).resolve().parent
PLAN = yaml.safe_load((HERE / "configs/plan.yaml").read_text())
AMENDMENT = yaml.safe_load((HERE / "configs/amendment1.yaml").read_text())
for _k in ("calls", "selection", "evaluation"):  # these keep the entries the amendment does not name
    PLAN[_k] |= AMENDMENT[_k]
PLAN["candidates"], PLAN["ablation_base"] = AMENDMENT["candidates"], AMENDMENT["ablation_base"]
OUT = ROOT / "outputs/method_h_morphology"
CACHE = ROOT / "runs/cache/method_h_morphology"
STORE = CACHE / "store"
CHANNELS = PLAN["channels"]
T = SHARED["training"]  # optimiser, losses, sampling, stopping and tiling are inherited
LABELS = T["labels"]


def folds():
    return json.loads((OUT / "folds.json").read_text())

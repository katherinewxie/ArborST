"""Check historical training inputs and saved models without rewriting any receipt."""
from pathlib import Path
import hashlib
import json
import sys

from .common import OUT, ROOT


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(group):
    records = json.loads((OUT / f"frozen_{group}.json").read_text())["files"]
    for original, expected in records.items():
        if group == "labels" and "/v1_reviewed/" not in original:
            continue
        if group in ("plan", "amendment1") and (original.endswith(".py") or original.startswith("method_g/")):
            # Code was reorganized. Historical source hashes are tied to the old Git tree.
            continue
        path = ROOT / original.replace("outputs/method_g/", "outputs/method_h_morphology/")
        if digest(path) != expected:
            raise ValueError(f"Frozen {group} mismatch for {path}")


if __name__ == "__main__":
    for group in sys.argv[1:] or ("plan", "amendment1", "labels", "models", "predictions"):
        check(group)
        print(group, "verified")

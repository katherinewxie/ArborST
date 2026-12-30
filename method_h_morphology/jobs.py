"""The complete job list in order, and a runner that waits for what a job needs.

python -m method_h_morphology.jobs list          one job per line
python -m method_h_morphology.jobs run JOB...    used by slurm.sbatch for unfinished work
"""
import json
import subprocess
import sys
import time

from .common import OUT, PLAN, ROOT, folds

ORDER, ABL = PLAN["selection"]["order"], list(PLAN["ablations"])
CPU = str(ROOT / "method_h_morphology/run.sh")


def jobs():
    n = range(len(folds()))
    out = [f"fit {v} {i} 11" for v in ORDER for i in n]
    out += [f"screen {v} {i}" for v in ORDER for i in n] + ["select"] + [f"views {i}" for i in n] + ["select views"]
    out += [f"fit selected {i} {k}" for k in (22, 33) for i in n]
    out += [f"fit base {i} {k}" for k in (22, 33) for i in n] + [f"fit {v} {i} 11" for v in ABL for i in n]
    out += [f"final {k}" for k in (11, 22, 33)]
    out += [f"predict {v} {i}" for v in ["base", "selected", *ABL] for i in n] + [f"expansion {i}" for i in n]
    return out


def need(*paths):
    while not all((OUT / p).exists() for p in paths):
        time.sleep(15)


def py(module, *a):
    subprocess.run([sys.executable, "-m", f"method_h_morphology.{module}", *map(str, a)], check=True, cwd=ROOT)


def run(j):
    kind, *a = j
    chosen = lambda i: json.loads((OUT / "selection.json").read_text())["selected"][str(i)]
    ck = lambda v, i, ks: [f"checkpoints/{v}/fold{i}_seed{k}.pt" for k in ks]
    if kind == "fit":
        v, i, k = a
        if v == "selected":
            need("selection.json")
            v = chosen(i)
        py("train", "run", v, i, k)  # base was already fitted with every seed: skipped
    elif kind == "screen":
        need(*ck(*a, [11]))
        py("predict", "oof", *a, 11, f"screen_{a[0]}")
    elif kind == "views":
        need("selection.json")
        py("predict", "oof", "selected", *a, 11, "views8", "validation")
    elif kind == "select" and a:
        need(*[f"predictions/views8/fold{f['fold']}_validation/{s}.npz" for f in folds() for g in folds() if g["test"] == f["validation"] for s in g["scored_sections"]])
        subprocess.run([CPU, "select", "views"], check=True, cwd=ROOT)
    elif kind == "select":
        need(*[f"predictions/screen_{v}/fold{f['fold']}_{r}/{s}.npz" for v in ORDER for f in folds() for r, dn in (("validation", f["validation"]),)
               for g in folds() if g["test"] == dn for s in g["scored_sections"]])
        subprocess.run([CPU, "select"], check=True, cwd=ROOT)
    elif kind == "final":
        need("selection.json")
        py("final", *a)
    elif kind == "predict":
        v, i = a
        if v == "selected":
            need("selection.json", "selection_views.json")
            need(*ck(chosen(i), i, (11, 22, 33)))
        seeds = (11, 22, 33) if v in ("base", "selected") else (11,)
        if v != "selected":
            need(*ck(v, i, seeds))
        py("predict", "oof", v, i, ",".join(map(str, seeds)))
    elif kind == "expansion":
        need("selection.json", "selection_views.json")
        need(*ck(chosen(a[0]), a[0], (11, 22, 33)))
        py("predict", "expansion", a[0])


if __name__ == "__main__":
    if sys.argv[1] == "list":
        print("\n".join(jobs()))
    else:
        run(sys.argv[2:])

"""Method H (morphology): added error measures, the reference reproduction, the frozen plan and the thresholds."""
import json

import numpy as np
import pandas as pd
import pytest

from method_h_morphology.metrics import MIN_PX as MIN
from method_h_morphology import compare, freeze
from method_h_morphology.common import OUT, PLAN, folds, scored, sections


def scene():
    sem = np.zeros((200, 300), np.uint8)
    sem[20:60, 20:60] = sem[20:60, 100:140] = sem[120:160, 20:60] = 2
    ref = np.zeros(sem.shape, np.int32)
    ref[20:60, 20:60], ref[20:60, 100:140], ref[120:160, 20:60] = 1, 2, 3
    return dict(semantic=sem, inst=ref, valid=np.ones(sem.shape, bool))


def test_split_merge_and_wall_measures():
    r, none = scene(), np.zeros((200, 300), bool)
    split = none.copy()
    split[20:60, 20:36] = split[20:60, 44:60] = True                 # vessel 1 in two pieces
    o = compare.extra(r, split, none)
    assert (o["labelled"], o["touched"], o["split"], o["merged"]) == (3, 1, 1, 0)
    assert o["wall_precision"] == 1 and o["wall_recall"] == pytest.approx(32 * 40 / (3 * 1600))
    joined = none.copy()
    joined[20:60, 20:140] = True                                     # vessels 1 and 2 joined
    o = compare.extra(r, joined, none)
    assert (o["touched"], o["split"], o["touching"], o["merged"]) == (2, 0, 1, 1)
    speck = none.copy()
    speck[20:32, 20:32] = True                                       # 9 % of vessel 1: below the contact limit
    assert speck.sum() >= MIN and compare.extra(r, speck, none)["touched"] == 0


def test_undecided_tissue_is_left_out():
    r, none = scene(), np.zeros((200, 300), bool)
    r["semantic"][120:160, 20:60], r["valid"][120:160, 20:60] = 255, False
    w = none.copy()
    w[120:160, 20:60] = True
    o = compare.extra(r, w, none)
    assert o["labelled"] == 2 and o["touched"] == 0 and o["wall_precision"] == 0


def test_sixteen_scored_sections_match_the_folds():
    if not (OUT.parents[1] / "data/derived/registration").exists():
        pytest.skip("Local registration cache required")
    ss = [s for s in sections() if scored(s)]
    assert len(ss) == 16 and sorted(ss) == sorted(s for f in folds() for s in f["scored_sections"])
    assert [s for s in ss if s.startswith("BK22")] == ["BK22-SKI-27-FO-2-S7-A1"]


def test_threshold_comes_from_the_validation_donor():
    f = folds()
    v = pd.DataFrame([dict(method="base", donor=k["validation"], setting=t, f1=.5 - abs(t - (.3 if i % 2 else .6))) for i, k in enumerate(f) for t in (.3, .4, .5, .6, .7)])
    got = compare.threshold(v)["base"]
    assert [got[k["test"]] for k in f] == [.3 if i % 2 else .6 for i in range(9)]


def test_frozen_settings_and_inputs():
    for group in ("plan", "amendment1"):
        records = json.loads((OUT / f"frozen_{group}.json").read_text())["files"]
        for original in ("method_h_morphology/configs/plan.yaml", "method_h_morphology/configs/amendment1.yaml",
                         "results/rna_review/profiles.npz", "outputs/method_g/folds.json"):
            if original in records:
                p = freeze.ROOT / original.replace("outputs/method_g/", "outputs/method_h_morphology/")
                assert records[original] == freeze.digest(p)


def test_amendment_came_before_every_test_score():
    path = OUT / "frozen_predictions.json"
    if not path.exists():
        pytest.skip("not predicted yet")
    t = [json.loads((OUT / f"frozen_{k}.json").read_text())["frozen_utc"] for k in ("plan", "amendment1", "predictions")]
    assert t == sorted(t)


def test_selection_follows_the_rule():
    path = OUT / "selection.json"
    if not path.exists():
        pytest.skip("selection not made yet")
    from method_h_morphology.select import choose
    q = json.loads(path.read_text())
    assert q["selected"] == {k: choose(v) for k, v in q["validation_wall_dice"].items()} and q["tie"] == PLAN["selection"]["tie"]

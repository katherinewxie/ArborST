import numpy as np
import pytest
from shapely.geometry import box
from method_a.predict import predict


def test_gap():
    cells = [("a", box(3, 4, 14, 8)), ("b", box(19, 4, 29, 8))]
    small = predict(cells, [], (35, 35), gap=4)
    wide = predict(cells, [], (35, 35), gap=8)
    assert small["instance"].max() == 2
    assert wide["instance"].max() == 1
    assert wide["inferred"][6, 16] and not wide["cell_evidence"][6, 16]
    assert predict(cells, [box(14, 3, 19, 9)], (35, 35), gap=8)["instance"].max() == 2


def test_parallel():
    cells = [("a", box(10, 5, 40, 8)), ("b", box(10, 11, 40, 14))]
    assert predict(cells, [], (50, 50), gap=8)["instance"].max() == 2


def test_support_and_empty():
    support = np.ones((30, 30), bool)
    support[:, 12:16] = False
    cells = [("a", box(4, 5, 11, 9)), ("b", box(16, 5, 22, 9))]
    r = predict(cells, [], support.shape, gap=8, support=support)
    assert not r["wall"][~support].any() and r["instance"].max() == 2
    assert not predict([], [], (30, 30))["wall"].any()
    with pytest.raises(ValueError):
        predict([], [], (20, 30), support=support)


def test_steele_and_external_calls():
    import pandas as pd
    from method_a.predict import cell_sets
    labels = ["VE1_Art", "VE2", "VE3_Ven", "VE3_Ven_APLN+", " VE4_Cap ", "LE", "T", "Pericyte1"]
    frame = pd.DataFrame({"cell_id": list("abcdefgh"), "lvl5_annotation": labels})
    assert cell_sets(frame) == (set("abcde"), set("gh"))
    flags = pd.DataFrame({"cell_id": ["1", "2"], "blood": [True, False]})
    assert cell_sets(flags) == ({"1"}, {"2"})
    for invalid in (flags.assign(blood=["True", "False"]), flags.assign(cell_id="1"),
                    flags.drop(columns=["blood"]), flags.assign(cell_id=["1", None])):
        with pytest.raises(ValueError):
            cell_sets(invalid)

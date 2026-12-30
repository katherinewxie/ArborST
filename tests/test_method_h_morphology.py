"""Method H (morphology): channels, membership, scores, fold isolation, augmentation, stitching and inference files.

The CPU environment runs the raster and rule tests, the PyTorch environment runs everything (see method_h_morphology/README.md).
"""
import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from method_h_morphology import calls, raster
from method_h_morphology.common import CHANNELS, PLAN, folds

ROOT = Path(__file__).resolve().parents[1]


def box(cid, x0, y0, x1, y1, lab):
    return pd.DataFrame(dict(cell_id=cid, vertex_x=[x0, x1, x1, x0, x0], vertex_y=[y0, y0, y1, y1, y0], label_id=lab))


def scene(pitch=0.5):
    """Cells a (blood) and b touch; c is blood without a nucleus; d is uncertain with two nuclei. Coordinates start at (100, 200) um."""
    o = np.array([100.0, 200.0])
    cells = pd.concat([box("a", 104.75, 204.75, 109.75, 209.75, 1), box("b", 109.75, 204.75, 114.75, 209.75, 2), box("c", 119.75, 204.75, 124.75, 209.75, 3), box("d", 104.75, 219.75, 114.75, 224.75, 4)])
    nuclei = pd.concat([box("a", 106.25, 206.25, 108.25, 208.25, 1), box("b", 111.25, 206.25, 113.25, 208.25, 2), box("d", 105.75, 220.75, 107.75, 222.75, 3), box("d", 110.75, 220.75, 112.75, 222.75, 4)])
    index, score, blood = pd.Index(list("abcd")), np.float32([.9, .1, .8, .4]), np.array([True, False, True, False])
    cell, info = raster.owners(raster.rings(cells), index, score, (64, 64), o, pitch)
    nuc, _ = raster.owners(raster.rings(nuclei), index, score, (64, 64), o, pitch)
    return cell, nuc, score, blood, info


def test_channel_order_and_values():
    assert CHANNELS == ["blood_cells", "blood_nuclei", "cell_rims", "nuclei", "dapi", "blood_score"]
    cell, nuc, score, blood, _ = scene()
    dapi = np.full((64, 64), .3, np.float32)
    x = raster.channels(cell, nuc, score, blood, dapi)
    assert x.shape == (6, 64, 64)
    assert np.array_equal(x[0] > 0, np.isin(cell, [1, 3]))
    assert np.array_equal(x[1] > 0, nuc == 1)                       # c has no nucleus, and none is invented
    assert np.array_equal(x[3] > 0, nuc > 0) and len(np.unique(nuc)) == 4
    assert (x[4] == np.float32(.3)).all()
    assert set(np.unique(x[5])) == {np.float32(k) for k in (0, .9, .1, .8, .4)}  # below-threshold cells keep their value
    assert np.array_equal(x[5] > .5, x[0] > 0)


def test_pixels_are_where_the_polygon_is():
    cell, *_ = scene()
    r, c = np.nonzero(cell == 1)                                     # 104.75 to 109.75 um -> centres 105.0 to 109.5 um
    assert (r.min(), r.max(), c.min(), c.max()) == (10, 19, 10, 19)


def test_touching_cells_keep_both_borders_and_stay_unbridged():
    cell, *_ = scene()
    e = raster.rims(cell)
    assert e[15, 19] and e[15, 20] and cell[15, 19] == 1 and cell[15, 20] == 2
    assert not e[15, 12] and e[10, 12]                               # one pixel wide
    assert not cell[:, 30:39].any()                                  # the gap between b and c stays empty


def test_overlap_goes_to_the_higher_score_and_ties_to_the_first():
    d = raster.rings(pd.concat([box("p", 0, 0, 10, 10, 1), box("q", 5, 0, 15, 10, 2)]))
    own = lambda s: raster.owners(d, pd.Index(["p", "q"]), np.float32(s), (40, 40), np.zeros(2), .5)[0][5, 15]
    assert (own([.2, .7]), own([.7, .2]), own([.5, .5])) == (2, 1, 1)


def test_rasterizer_matches_reference_on_random_polygons():
    draw = pytest.importorskip("skimage.draw")
    rng = np.random.default_rng(0)
    for _ in range(50):
        t = np.sort(rng.uniform(0, 2 * np.pi, 12))
        xy = 30 + np.c_[np.cos(t), np.sin(t)] * rng.uniform(5, 25, 12)[:, None] + .013
        a, b = np.zeros((64, 64), bool), np.zeros((64, 64), bool)
        a[raster.fill(xy)] = True
        b[draw.polygon(xy[:, 1], xy[:, 0], (64, 64))] = True
        assert np.array_equal(a, b)


def test_bad_outlines_and_unknown_cells_are_counted():
    d = raster.rings(pd.concat([box("p", 0, 0, 5, 5, 1), box("zz", 6, 6, 9, 9, 2), pd.DataFrame(dict(cell_id="q", vertex_x=[1, 2], vertex_y=[1, 2], label_id=3))]))
    m, c = raster.owners(d, pd.Index(["p", "q"]), np.float32([.5, .6]), (30, 30), np.zeros(2), .5)
    assert c["unknown_id"] == 1 and c["empty"] == 1 and set(np.unique(m)) == {0, 1}


def test_score_agrees_with_the_call_and_stays_below_half_otherwise():
    n, m, v = np.array([0, 5, 10, 200, 50, 10, 300]), np.array([0, 9., 1e-9, 60, -4, 0, 40]), np.array([0, 0, 0, 0, 0, 0, 1], bool)
    s = calls.score(n, m, v)
    assert np.array_equal(s > .5, (n >= 10) & (m > 0) & ~v)
    assert s[0] == 0 and s[3] > .99 and 0 < s[4] < .5 and s[5] == .5 and s[6] == .5
    k = calls.score(np.full(50, 100), np.linspace(-20, 20, 50), np.zeros(50, bool))
    assert (np.diff(k) > 0).all()


def test_graded_score_keeps_every_call_and_spreads_the_rest():
    n, m, v = np.array([0, 5, 10, 200, 100, 100, 300]), np.array([0, 9., 1e-9, 60, -25, -63, 40]), np.array([0, 0, 0, 0, 0, 0, 1], bool)
    s, g = calls.score(n, m, v), calls.graded(n, m, v)
    assert np.array_equal(g > .5, s > .5) and g[0] == 0
    assert s[4] < .001 and .2 < g[4] < .25 and g[5] < .05            # a wall-like cell is no longer the same as any other cell


def test_classifier_and_folds_share_no_donor():
    test = {f["test"] for f in folds()}
    assert len(test) == 9 and not test & set(PLAN["calls"]["source_donors"])
    for f in folds():
        assert f["test"] not in f["train"] + [f["validation"]] and f["validation"] not in f["train"]


def test_selection_prefers_base_within_the_tie():
    from method_h_morphology.select import choose
    d = dict(base=.780, graded=.7815, graded_calls=.781, graded_outline=.77, graded_small=.779, graded_combined=.77, graded_long=.7)
    assert choose(d) == "base"
    assert choose(d | dict(graded=.785, graded_long=.786)) == "graded"
    assert choose(d | dict(graded_long=.79)) == "graded_long"


def test_model_code_opens_no_transcripts_and_no_other_stain():
    for k in ("raster", "net", "train", "predict"):
        t = (ROOT / f"method_h_morphology/{k}.py").read_text()
        code = "\n".join(ast.unparse(n) for n in ast.parse(t).body if not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)))
        for word in ("transcripts", "tx.npy", "genes.json", "morphology_focus_000", "geometry_cache", "ArborST-A", "expert_"):
            assert word not in code, (k, word)


# ---- PyTorch environment -------------------------------------------------------------------------------------------

def fake(TR, H=900, W=1000, seed=0):
    """One synthetic section with dense square cells, and targets derived from the inputs."""
    import torch
    rng = np.random.default_rng(seed)
    cell, nuc, k = np.zeros((H, W), np.int32), np.zeros((H, W), np.int32), 0
    for y in range(0, H - 24, 24):
        for x in range(0, W - 24, 24):
            k += 1
            cell[y + 1:y + 23, x + 1:x + 23], nuc[y + 8:y + 16, x + 8:x + 16] = k, k
    score = np.r_[0, rng.random(k)].astype(np.float32)
    blood = score > .5
    sem = np.where(blood[cell], 2, 0).astype(np.uint8)
    r = dict(dapi=((nuc > 0) * 200 + 20).astype(np.uint8), cell=cell, nucleus=nuc, donor="d", score=torch.from_numpy(score), graded=torch.from_numpy(score * .9 + .05), blood=torch.from_numpy(blood), sem=sem, weight=np.full((H, W), 200, np.uint8),
             dist=np.zeros((H, W), np.uint8), protein=np.zeros((4, H // 2, W // 2), np.uint8), pok=np.ones((H // 2, W // 2), np.uint8))
    data = object.__new__(TR.Data)
    data.s, data.allowed = {"s": r}, {"d"}
    return data


@pytest.fixture
def TR():
    pytest.importorskip("torch")
    from method_h_morphology import train
    return train


def test_gpu_channels_equal_the_reference(TR):
    data = fake(TR)
    r, N = data.s["s"], TR.N
    x = data.batch([("s", 100 + (N - 1) / 2, 60 + (N - 1) / 2)], protein=False)["x"][0].cpu().numpy()
    cut = lambda k: r[k][60:60 + N, 100:100 + N]
    ref = raster.channels(cut("cell"), cut("nucleus"), r["score"].numpy()[1:], r["blood"].numpy()[1:], cut("dapi") / np.float32(255))
    maps = [0, 1, 2, 3, 5]
    assert np.array_equal(x[maps], ref[maps])
    assert np.allclose(x[4], ref[4], atol=1e-4)                      # bilinear rounding


def test_augmentation_moves_inputs_and_targets_together(TR):
    data = fake(TR)
    b = data.batch([("s", 500, 450)] * 4, np.random.default_rng(3))
    x, sem = b["x"], b["sem"]
    ok = sem != 255
    assert ((x[:, 0] > 0) == (sem == 2))[ok].float().mean() == 1     # targets were made from channel 0
    assert set(x[:, :4].unique().tolist()) <= {0.0, 1.0}
    assert (x[:, 1] <= x[:, 3]).all()


def test_perturbed_calls_stay_coherent_and_leave_targets_alone(TR):
    data, aug = fake(TR), PLAN["candidates"]["graded_combined"]
    it = [("s", 500, 450)] * 3
    a, b = data.batch(it, np.random.default_rng(5)), data.batch(it, np.random.default_rng(5), aug=aug)
    x = b["x"]
    assert ((x[:, 5] > .5) == (x[:, 0] > 0)).all()                    # call and score change together
    assert (x[:, 1] <= x[:, 3]).all()
    assert (a["sem"][0] == b["sem"][0]).all() and (a["x"][0, 3] == x[0, 3]).all()  # targets and nuclei are not perturbed
    assert (a["x"][0, 0] != x[0, 0]).any()


def test_other_donors_cannot_be_read(TR):
    data = fake(TR)
    data.restrict(["someone else"])
    with pytest.raises(PermissionError):
        data.batch([("s", 300, 300)])


def test_output_shapes_and_zeroed_channels(TR):
    import torch
    from method_h_morphology.net import MethodH
    net = MethodH()
    o, p = net(torch.zeros(1, 6, 128, 128), True)
    assert o.shape == (1, 5, 128, 128) and p.shape == (1, 4, 128, 128) and net.stem[0].in_channels == 6
    x = fake(TR).batch([("s", 400, 400)], zero=TR.settings("no_context")[1])["x"][0]
    assert not x[2].any() and not x[3].any() and x[0].any() and x[5].any()


def test_overlapping_tiles_are_stitched_without_seams(TR):
    import torch
    from method_h_morphology import predict

    class Echo(torch.nn.Module):  # answers from channel 0 alone, so the stitched map must equal the mask
        def forward(self, x, protein=False):
            w = x[:, 0]
            return torch.stack([-20 * w + 10, w * 0 - 20, 20 * w - 10, 20 * w - 10, w * 0], 1)

    data = fake(TR)
    p = predict.section([Echo().to(TR.DEV)], data, "s", spread=True)
    assert np.array_equal(predict.section([Echo().to(TR.DEV)], data, "s", spread=True, views=8), p)  # every rotation is undone
    ref = data.s["s"]["blood"].numpy()[data.s["s"]["cell"]]
    assert p.shape == (5, 900, 1000) and np.array_equal(p[2] > 127, ref) and p[4].max() == 0
    H, W = 900, 1000
    seen = np.zeros((H, W), bool)
    for y, x in predict.positions(H, W, 384):
        seen[y:y + TR.N, x:x + TR.N] = True
    assert seen.all()


def test_nuclear_expansion_stops_at_neighbours(TR):
    from method_h_morphology.predict import expand
    n = np.zeros((100, 100), np.int32)
    n[40:50, 20:30], n[40:50, 36:46] = 1, 2
    e = expand(n, 5.0, 64)
    assert e[45, 32] == 1 and e[45, 33] == 2 and e[45, 11] == 1 and e[45, 9] == 0
    assert np.array_equal(e, expand(n, 5.0, 4096))


def test_standalone_prediction_needs_only_its_inputs(TR, tmp_path):
    """Run in a fresh process with an open() log: no labels, protein, transcripts or training store may be touched."""
    import torch
    from method_h_morphology.net import MethodH
    torch.save(dict(state=MethodH().state_dict(), plan=PLAN), tmp_path / "w.pt")
    np.save(tmp_path / "dapi.npy", np.random.default_rng(0).integers(0, 900, (700, 700)).astype(np.uint16))
    cells = pd.concat([box(f"c{i}", 10 + 12 * i, 20, 20 + 12 * i, 30, i) for i in range(10)])
    cells.to_parquet(tmp_path / "cells.parquet"), cells.to_parquet(tmp_path / "nuclei.parquet")
    pd.DataFrame(dict(cell_id=[f"c{i}" for i in range(10)], score=np.linspace(0, 1, 10), blood=np.linspace(0, 1, 10) > .5)).to_csv(tmp_path / "calls.csv", index=False)
    code = f"""
import sys
log = open({str(tmp_path / 'opened.txt')!r}, 'w')
sys.addaudithook(lambda e, a: log.write(str(a[0]) + chr(10)) if e == 'open' else None)
import runpy
sys.argv = ['predict', 'bundle', '--dapi', 'dapi.npy', '--um', '0.5', '--cells', 'cells.parquet', '--nuclei', 'nuclei.parquet', '--calls', 'calls.csv', '--weights', 'w.pt', '--threshold', '0.0', '--x0', '5', '--out', 'o.npz']
runpy.run_module('method_h_morphology.predict', run_name='__main__')
log.flush()
"""
    subprocess.run([sys.executable, "-c", code], cwd=tmp_path, check=True, env=os.environ | {"PYTHONPATH": str(ROOT)})
    opened = (tmp_path / "opened.txt").read_text()
    for bad in ("outputs/", "runs/cache", "data/raw", "lasot_external", "transcripts"):
        assert bad not in opened, bad
    with np.load(tmp_path / "o.npz") as z:
        assert z["wall"].shape == (700, 700) and float(z["x0_um"]) == 5 and {"wall_probability", "instance", "disagreement"} <= set(z.files)
    assert {"profile", "x_um", "y_um", "disagreement"} <= set(pd.read_csv(tmp_path / "o.profiles.tsv", sep="\t"))


def test_small_field_keeps_resolution_and_boolean_calls(TR, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from method_h_morphology import predict
    image = np.arange(96 * 128, dtype=np.uint16).reshape(96, 128)
    np.save(tmp_path / "dapi.npy", image)
    a = SimpleNamespace(dapi=str(tmp_path / "dapi.npy"), um=0.5, x0=0., y0=0.,
                        cells=tmp_path / "cells.parquet", nuclei=tmp_path / "cells.parquet",
                        calls=tmp_path / "calls.csv", out=tmp_path / "result.npz",
                        weights=["unused"], threshold=0.5, views=2)
    box("001", 2, 3, 10, 12, 1).to_parquet(a.cells)
    a.calls.write_text("cell_id,score,blood\n001,0.3,unknown\n")
    with pytest.raises(ValueError, match="blood"):
        predict.read_new(a)
    a.calls.write_text("cell_id,score,blood\n001,0.3,False\n")
    record = predict.read_new(a)
    assert record["dapi"].shape == image.shape
    assert record["cell"][6, 4] == 1 and not record["blood"][1]
    def examine(nets, data, name, **kwargs):
        dapi = data.s[name]["dapi"]
        assert dapi.shape == (TR.N, TR.N)
        assert np.array_equal(dapi[:96, :128], record["dapi"])
        assert not dapi[96:].any() and not dapi[:, 128:].any()
        return np.zeros((5, TR.N, TR.N), np.uint8)
    monkeypatch.setattr(predict, "load", lambda _: [])
    monkeypatch.setattr(predict, "section", examine)
    predict.bundle(a)
    with np.load(a.out) as data:
        assert data["wall"].shape == image.shape
    a.um = -1
    with pytest.raises(ValueError, match="pixel size"):
        predict.read_new(a)

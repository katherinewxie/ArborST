"""Check the standalone Method H diagrams without donor arrays or model weights."""

import json
from pathlib import Path

import pytest

from reporting import method_h_page as page
from reporting import wall_records as wr

ROOT = Path(__file__).resolve().parents[1]


def test_trace_and_validation_match_held_out_records():
    assert all(p.is_file() and "cache" not in p.parts and p.suffix != ".pt" for p in page.inputs(ROOT))
    trace = page._trace(ROOT)
    binding = trace["binding"]
    assert binding["field"] == "BK30_1" and binding["section"] == "R68084C1"
    assert (trace["blocks"], trace["parameters"]) == (13, 5_495_377)
    assert len({s["png"] for s in trace["stages"].values()}) == 12

    html = page.render(ROOT)
    data = json.loads(html.split('id="mh-data">', 1)[1].split("</script>", 1)[0])
    assert "/cache/" not in html and ".pt" not in html and "/comparison/" not in html
    assert len(data["channels"]) == 6 and set(data["images"]) == {"sheet", "H", "L"}
    folds = data["folds"]
    assert len(folds) == 9 and sum(f["sections"] for f in folds) == 16
    assert folds[binding["fold"]]["donor"] == "BK30"
    assert folds[binding["fold"]]["validation"] == "BK39"
    rows = wr.rows(ROOT / wr.SKIN / "by_donor.tsv")
    dice = {r["donor"]: float(r["wall_dice"]) for r in rows if r["method"] == "H selected"}
    for f in folds:
        assert set(f["train"]) == set(dice) - {f["validation"], f["donor"]}
        assert f["testDice"] == pytest.approx(dice[f["donor"]], abs=5.1e-6)
        assert [r["seed"] for r in f["histories"]] == [11, 22, 33]
        for r in f["histories"]:
            scores = [
                0.5 * (w + v) + 0.25 * l for w, v, l in zip(r["wall"], r["vessel"], r["lumen"], strict=True)
            ]
            assert r["criterion"] == scores and r["best"] == scores.index(max(scores))


def test_trace_rejects_wrong_source_or_stage(monkeypatch):
    trace = wr.read(ROOT / page.TRACE)
    read = wr.read
    monkeypatch.setattr(wr, "read", lambda p: trace if p == ROOT / page.TRACE else read(p))
    trace["stages"]["dec.3"]["input"][0] -= 1
    with pytest.raises(ValueError, match="shape at dec.3"):
        page._trace(ROOT)
    trace["binding"]["seed"] = 22
    with pytest.raises(ValueError, match="source changed"):
        page._trace(ROOT)


def test_trace_shapes_and_counts_match_actual_model():
    """Meta tensors run both forward paths without allocating full feature maps."""
    torch = pytest.importorskip("torch")
    from method_h_morphology.layers import Res
    from method_h_morphology.net import MethodH

    trace = page._trace(ROOT)
    stages = trace["stages"]
    order = []

    def capture(key):
        def check(module, args, output):
            assert list(args[0].shape[1:]) == stages[key]["input"]
            assert list(output.shape[1:]) == stages[key]["output"]
            assert sum(p.numel() for p in module.parameters() if p.requires_grad) == stages[key]["params"]
            order.append(key)

        return check

    with torch.device("meta"), torch.inference_mode():
        model = MethodH().eval()
        assert sum(isinstance(m, Res) for m in model.modules()) == trace["blocks"]
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == trace["parameters"]
        for name, module in model.named_modules():
            if name in stages:
                module.register_forward_hook(capture(name))
        tile = torch.empty(1, 6, 512, 512)
        model(tile, protein=True)
        assert order == list(stages)[1:]
        order.clear()
        model(tile)
        assert order == list(stages)[1:-1] and "prot" not in order

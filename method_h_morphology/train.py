"""Leave-one-donor-out training on one GPU. The frozen plan fixes folds, targets, losses and stopping.

python -m method_h_morphology.train overfit SECTION          five-tile sanity check
python -m method_h_morphology.train run base 0-8 11,22,33    fit; finished fits are skipped, interrupted ones resume
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .layers import loss_fn

from .common import CACHE, REFERENCE, LABELS, OUT, PITCH, PLAN, STORE, T, commit, donor, folds, sections
from .net import MethodH

DEV = "cuda" if torch.cuda.is_available() else "cpu"
N = T["tile_px"]


def settings(variant):
    """(settings, zeroed channels) of a candidate or an ablation."""
    if variant in PLAN["ablations"]:
        return PLAN["candidates"][PLAN["ablation_base"]], PLAN["ablations"][variant]
    return PLAN["candidates"][variant], []


def rims(cell):
    """As raster.rims, for a batch or single tile on the GPU."""
    e = torch.zeros_like(cell, dtype=torch.bool)
    v, h = cell[..., 1:, :] != cell[..., :-1, :], cell[..., 1:] != cell[..., :-1]
    e[..., 1:, :] |= v
    e[..., :-1, :] |= v
    e[..., 1:] |= h
    e[..., :-1] |= h
    return e & (cell > 0)


def perturb_calls(score, blood, a, rng):
    """One coherent change per cell: channels 0, 1 and 5 all follow from the returned score and call."""
    n = len(score)
    g = torch.Generator(score.device).manual_seed(int(rng.integers(1 << 31)))
    r = lambda: torch.rand(n, device=score.device, generator=g)
    s = torch.special.logit(score.float(), eps=1e-6) + a["logit_sd"] * torch.randn(n, device=score.device, generator=g)
    s = torch.sigmoid(s) * (score > 0)  # a cell without evidence stays without evidence
    s = torch.where(blood, s.clamp_min(0.5001), s.clamp_max(0.5))  # noise alone never flips a call
    miss = blood & (r() < rng.uniform(0, a["miss"]))
    spurious = ~blood & (r() < rng.uniform(0, a["spurious"]))
    s = torch.where(miss, 0.5 * r(), torch.where(spurious, 0.5 + 0.5 * r(), s))
    s[0] = 0
    return s, s > PLAN["calls"]["hard"]


class Data:
    """Memory-mapped sections; only crops go to the GPU. Reading a donor outside the current fold raises."""

    def __init__(self, targets=True, only=None):
        self.s, self.allowed = {}, None
        for s in only or sections():
            d, g = STORE / s, REFERENCE / "store" / s
            m = lambda p: np.load(p, mmap_mode="r")
            r = dict(dapi=m(g / "dapi.npy"), cell=m(d / "cell.npy"), nucleus=m(d / "nucleus.npy"), donor=donor(s),
                     **{k: torch.from_numpy(np.r_[0, np.load(d / f"{k}.npy")].astype(np.float32)) for k in ("score", "graded")}, blood=torch.from_numpy(np.r_[False, np.load(d / "blood.npy")]))
            if targets:
                r |= dict(sem=m(g / f"semantic_{LABELS}.npy"), weight=m(g / f"weight_{LABELS}.npy"), dist=m(g / f"dist_{LABELS}.npy"), protein=m(g / "protein.npy"), pok=m(g / "protein_ok.npy"))
                v = pd.read_parquet(OUT / "labels" / LABELS / s / "vessels.parquet")
                c = v[["x_um", "y_um"]].to_numpy() / PITCH
                use = ((v.status == "blood") & v.tier.isin(["A", "B"])).to_numpy()
                size = np.digitize(v.outer_diameter_um, [15, 40])
                r["vessel"] = [c[use & (size == k)] for k in range(3)]
                r["lymph"] = c[(v.status == "lymphatic").to_numpy()]
                r["look"] = c[v.status.isin(["immune", "cd31_only"]).to_numpy()]
                r["tissue"] = np.argwhere(r["sem"][::32, ::32] != 255)[:, ::-1] * 32
            self.s[s] = r

    def restrict(self, donors):
        self.allowed = set(donors)

    def get(self, s):
        r = self.s[s]
        if self.allowed is None or r["donor"] not in self.allowed:
            raise PermissionError(f"{s} ({r['donor']}) is outside this fold's donors {self.allowed}")
        return r

    def batch(self, items, rng=None, protein=True, zero=(), aug=None):
        """items: (section, cx, cy). Returns x [B, 6, N, N] and targets. One affine map serves inputs and targets."""
        a, aug = T["augment"], aug or {}
        out = {k: [] for k in ("x", "sem", "weight", "dist", "protein", "pok")}
        base = (torch.arange(N, device=DEV) - (N - 1) / 2).float()
        yy, xx = torch.meshgrid(base, base, indexing="ij")
        for s, cx, cy in items:
            r = self.get(s)
            H, W = r["dapi"].shape
            th, sc, fl = (0.0, 1.0, 1) if rng is None else (rng.uniform(0, 2 * np.pi), 1 + rng.uniform(-a["scale"], a["scale"]), rng.choice([-1, 1]))
            c, n = np.cos(th) * sc, np.sin(th) * sc
            M = np.array([[c * fl, -n], [n * fl, c]])  # output offset -> source offset
            x, y = cx + M[0, 0] * xx + M[0, 1] * yy, cy + M[1, 0] * xx + M[1, 1] * yy
            x0, x1, y0, y1 = max(int(x.min()) - 8, 0), min(int(x.max()) + 9, W), max(int(y.min()) - 8, 0), min(int(y.max()) + 9, H)
            if x1 - x0 < 8 or y1 - y0 < 8:
                x0, x1, y0, y1 = 0, 8, 0, 8
            x0, y0, x1, y1 = x0 // 2 * 2, y0 // 2 * 2, min((x1 + 1) // 2 * 2, W // 2 * 2), min((y1 + 1) // 2 * 2, H // 2 * 2)
            to_grid = lambda x, y: torch.stack([(2 * (x - x0) + 1) / (x1 - x0) - 1, (2 * (y - y0) + 1) / (y1 - y0) - 1], -1)[None]
            grid = to_grid(x, y)
            cut = lambda k: torch.from_numpy(np.array(r[k][..., y0:y1, x0:x1])).to(DEV, non_blocking=True)
            half = lambda k: torch.from_numpy(np.array(r[k][..., y0 // 2:y1 // 2, x0 // 2:x1 // 2])).to(DEV, non_blocking=True)
            near = lambda v, pad, g=grid: F.grid_sample((v.float() - pad)[None, None], g, mode="nearest", align_corners=False)[0, 0] + pad
            lin = lambda t: F.grid_sample(t.float()[None], grid, mode="bilinear", align_corners=False)[0] / 255
            d = lin(cut("dapi")[None])[0]
            if rng is not None:
                d = (d * (1 + rng.uniform(-a["gain"], a["gain"])) + rng.uniform(-.05, .05)).clamp(0, 1.5)
                if rng.random() < a["blur"]:
                    d = F.avg_pool2d(d[None, None], 3, 1, 1)[0, 0]
            # cell numbers stay below 2^24, so float sampling of the index maps is exact
            g, thin = grid, False
            if rng is not None and "warp_um" in aug:
                k = max(int(N * PITCH / aug["warp_scale_um"]), 2)
                f = torch.from_numpy(rng.standard_normal((1, 2, k, k)).astype(np.float32)).to(DEV)
                f = F.interpolate(f, size=(N, N), mode="bicubic", align_corners=False)[0]
                f = f / f.std().clamp_min(1e-6) * aug["warp_um"] / PITCH
                g, thin = to_grid(x + f[0], y + f[1]), rng.random() < aug["shrink"]
            cell, nuc = near(cut("cell"), 0, g).long(), near(cut("nucleus"), 0).long()
            if thin:
                cell = torch.where(rims(cell), 0, cell)
            score, blood = r[aug.get("score", "score")].to(DEV), r["blood"].to(DEV)
            if rng is not None and "miss" in aug:
                score, blood = perturb_calls(score, blood, aug, rng)
            v = torch.stack([blood[cell].float(), blood[nuc].float(), rims(cell).float(), (nuc > 0).float(), d, score[cell]])
            for k in zero:
                v[k] = 0
            out["x"].append(v)
            if "sem" in r:
                out["sem"].append(near(cut("sem"), 255)), out["weight"].append(near(cut("weight"), 0) / 200), out["dist"].append(near(cut("dist"), 0) / 8 / 20)
                if protein:
                    out["protein"].append(lin(half("protein"))), out["pok"].append(near(half("pok"), 0))
        return {k: torch.stack(v) for k, v in out.items() if v}


def draw(data, donors, rng, n, size=None):
    """Sample tiles from the registered reference. `size` replaces its equal thirds over small, medium and large vessels."""
    p, out = T["sample"], []
    while len(out) < n:
        d = donors[rng.integers(len(donors))]
        ss = [s for s in data.s if data.s[s]["donor"] == d]
        r = data.get(s := ss[rng.integers(len(ss))])
        k = rng.choice(list(p), p=list(p.values()))
        q = (rng.integers(3) if size is None else rng.choice(3, p=size)) if k == "vessel" else 0
        pool = r["vessel"][q] if k == "vessel" else r["lymph"] if k == "lymphatic" else r["look"] if k == "lookalike" else r["tissue"]
        if len(pool):
            c = pool[rng.integers(len(pool))]
            j = rng.uniform(-N * .35, N * .35, 2)
            out.append((s, float(c[0] + j[0]), float(c[1] + j[1])))
    return out


@torch.no_grad()
def evaluate(net, data, items, zero, aug=None):
    """Soft Dice of lumen, wall and vessel on the fixed validation tiles."""
    net.eval()
    i, s = torch.zeros(3, device=DEV), torch.zeros(3, device=DEV)
    for k in range(0, len(items), 12):
        b = data.batch(items[k:k + 12], protein=False, zero=zero, aug=aug)
        with torch.autocast("cuda", torch.float16):
            o = net(b["x"])
        o = o.float()
        w, p = (b["sem"] != 255).float() * b["weight"], o[:, :3].softmax(1)
        for j, (a, t) in enumerate([(p[:, 1], b["sem"] == 1), (p[:, 2], b["sem"] == 2), (o[:, 3].sigmoid(), (b["sem"] > 0) & (b["sem"] < 3))]):
            i[j] += (w * a * t).sum()
            s[j] += (w * (a + t.float())).sum()
    net.train()
    return (2 * i / s.clamp_min(1)).tolist()


def fit(data, f, seed, variant, steps=None, items=None, resume=None, stop_at=None, log=print):
    """`resume` is a file holding the full training state after each evaluation; `stop_at` ends early to test restarts."""
    aug, zero = settings(variant)
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, f["fold"]])
    new = lambda: MethodH().to(DEV, memory_format=torch.channels_last)
    net, ema = new(), new()
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), T["lr"], weight_decay=T["weight_decay"], fused=True)
    scaler = torch.amp.GradScaler("cuda")
    steps = steps or aug.get("steps", T["steps"])
    lr = lambda i: min((i + 1) / T["warmup"], 0.5 * (1 + np.cos(np.pi * min(i / steps, 1))) + 0.01)
    data.restrict([f["validation"]])
    vi = draw(data, [f["validation"]], np.random.default_rng([99, f["fold"]]), T["val_tiles"]) if items is None else items
    best, stale, hist, state, first, spent, t0 = -1, 0, [], None, 0, 0.0, time.time()
    if resume and resume.exists():
        z = torch.load(resume, map_location=DEV, weights_only=False)
        net.load_state_dict(z["net"]), ema.load_state_dict(z["ema"]), opt.load_state_dict(z["opt"]), scaler.load_state_dict(z["scaler"])
        rng.bit_generator.state = z["rng"]
        best, stale, hist, state, first, spent = (z[k] for k in ("best", "stale", "hist", "state", "step", "spent"))
        log(f"resumed at step {first}", flush=True)
    for i in range(first, steps):
        if stale >= T["patience"]:
            break
        data.restrict(f["train"])
        for g in opt.param_groups:
            g["lr"] = T["lr"] * lr(i)
        b = data.batch(draw(data, f["train"], rng, T["batch"], aug.get("size_weights")) if items is None else items, rng if items is None else None, zero=zero, aug=aug)
        with torch.autocast("cuda", torch.float16):
            o, p = net(b["x"], True)
        loss, parts = loss_fn(o, p, b["sem"], b["weight"], b["dist"], b["protein"], b["pok"] > 0, T)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        with torch.no_grad():
            m = min(T["ema"], (i + 1) / (i + 10))
            for a, z in zip(ema.state_dict().values(), net.state_dict().values()):
                a.lerp_(z, 1 - m) if a.is_floating_point() else a.copy_(z)
        if (i + 1) % T["eval_every"] == 0 or i + 1 == steps:
            data.restrict([f["validation"]] if items is None else f["train"])
            d = evaluate(ema, data, vi, zero, aug)
            sec = spent + time.time() - t0
            hist.append(dict(step=i + 1, loss=float(loss.detach()), lumen=d[0], wall=d[1], vessel=d[2], seconds=sec, **{"loss_" + k: float(v) for k, v in parts.items()}))
            log(f"{variant} fold {f['fold']} {f['test']} seed {seed} step {i + 1} loss {hist[-1]['loss']:.3f} val lumen {d[0]:.3f} wall {d[1]:.3f} vessel {d[2]:.3f} {sec:.0f}s", flush=True)
            q = (d[1] + d[2]) / 2 + 0.25 * d[0]
            if q > best:
                best, stale, state = q, 0, {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}
            else:
                stale += 1
            if resume:
                torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(), rng=rng.bit_generator.state,
                                best=best, stale=stale, hist=hist, state=state, step=i + 1, spent=sec), resume.with_suffix(".tmp"))
                resume.with_suffix(".tmp").rename(resume)
            if stop_at and i + 1 >= stop_at:
                return state, hist
    return state, hist


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    F_ = folds()
    if sys.argv[1] == "overfit":
        s = sys.argv[2]
        data = Data(only=[s])
        data.restrict([donor(s)])
        items = draw(data, [donor(s)], np.random.default_rng(1), 5)
        fit(data, dict(F_[0], train=[donor(s)], validation=donor(s)), 0, "base", 600, items)
        raise SystemExit
    variant, which, seeds = sys.argv[2], sys.argv[3], [int(k) for k in sys.argv[4].split(",")]
    a, z = [int(k) for k in (which.split("-") * 2)[:2]]
    data = Data()
    for seed in seeds:
        for f in F_[a:z + 1]:
            dst = OUT / "checkpoints" / variant / f"fold{f['fold']}_seed{seed}.pt"
            if dst.exists():
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = CACHE / "resume" / f"{variant}_{f['fold']}_{seed}.pt"
            tmp.parent.mkdir(parents=True, exist_ok=True)
            st, h = fit(data, f, seed, variant, resume=tmp)
            torch.save(dict(state=st, history=h, fold=f, seed=seed, variant=variant, plan=PLAN, training=T, commit=commit()), dst.with_suffix(".tmp"))
            dst.with_suffix(".tmp").rename(dst)
            tmp.unlink()

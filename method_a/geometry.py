"""ArborST-A deterministic geometry reconstruction.

Strictly uses Xenium cell polygons, endothelial lineage calls, and non-endothelial
nuclear locations in physical micrometers. Uses NO learned segmentation and NO protein values.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from scipy.ndimage import binary_closing, binary_dilation, binary_fill_holes, find_objects, label as cc_label
from shapely import make_valid
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import nearest_points
from shapely.strtree import STRtree
from skimage.draw import polygon as draw_polygon
from skimage.morphology import disk



@dataclass
class GeometryConfig:
    gap_limit_um: float = 4.0
    w_theta: float = 0.6
    w_obstruction: float = 1.2
    max_edge_cost: float = 1.25
    max_obstruction_frac: float = 0.55
    bridge_half_width_um: float = 1.25
    closing_radius_um: int = 2
    min_lumen_area_um2: float = 12.0
    max_lumen_area_um2: float = 8000.0
    min_lumen_angular_cov: float = 0.75
    max_lumen_nuc_occupancy: float = 0.25
    pixel_size_um: float = 1.0


def repair_polygon(poly: Polygon) -> Polygon | None:
    """Transparently repair invalid/self-intersecting cell polygons."""
    if poly is None or poly.is_empty:
        return None
    g = poly if poly.is_valid else make_valid(poly)
    if g.is_empty:
        return None
    if isinstance(g, MultiPolygon):
        g = max(g.geoms, key=lambda p: p.area)
    if not isinstance(g, Polygon):
        polys = [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon) and p.area > 0]
        if not polys:
            return None
        g = max(polys, key=lambda p: p.area)
    return g if g.area > 1e-4 else None


def measure_cell_polygon(cell_id: str, poly: Polygon) -> dict[str, Any] | None:
    """Compute area, centroid, principal moments, orientation theta, aspect ratio, solidity, and q."""
    g = repair_polygon(poly)
    if g is None:
        return None
    coords = np.asarray(g.exterior.coords, dtype=np.float64)[:-1]
    if len(coords) < 3:
        return None
    cx, cy = float(g.centroid.x), float(g.centroid.y)
    # Sample boundary densely for stable principal moments regardless of vertex count
    pts = coords - np.array([cx, cy])
    cov = np.cov(pts.T) if len(pts) >= 3 else np.eye(2)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    lam1 = float(max(eigvals[idx[0]], 1e-8))
    lam2 = float(max(eigvals[idx[1]], 1e-8))
    v1 = eigvecs[:, idx[0]]
    theta = float(math.atan2(v1[1], v1[0])) % math.pi
    q = float((lam1 - lam2) / (lam1 + lam2 + 1e-8))
    aspect = float(math.sqrt(lam1 / (lam2 + 1e-8)))
    hull_area = float(g.convex_hull.area)
    solidity = float(g.area / hull_area) if hull_area > 1e-8 else 1.0
    return {
        "cell_id": str(cell_id),
        "polygon": g,
        "cx": cx,
        "cy": cy,
        "area_um2": float(g.area),
        "perimeter_um": float(g.length),
        "lam1": lam1,
        "lam2": lam2,
        "theta_rad": theta,
        "aspect_ratio": aspect,
        "solidity": solidity,
        "q": q,
    }


def rasterize_polygons(
    polygons: list[Polygon],
    shape_hw: tuple[int, int],
    x_origin_um: float,
    y_origin_um: float,
    pixel_size_um: float = 1.0,
) -> np.ndarray:
    """Rasterize shapely polygons onto a 2D physical grid."""
    H, W = shape_hw
    mask = np.zeros((H, W), dtype=bool)
    for g in polygons:
        if g is None or g.is_empty:
            continue
        geoms = list(g.geoms) if isinstance(g, MultiPolygon) else [g]
        for p in geoms:
            if not isinstance(p, Polygon) or p.is_empty:
                continue
            coords = np.asarray(p.exterior.coords, dtype=np.float64)
            cols = (coords[:, 0] - x_origin_um) / pixel_size_um
            rows = (coords[:, 1] - y_origin_um) / pixel_size_um
            rr, cc = draw_polygon(rows, cols, shape=(H, W))
            mask[rr, cc] = True
    return mask


def build_local_adjacency(
    cells: list[dict[str, Any]],
    other_nuclei_polys: list[Polygon],
    excluded_mask: np.ndarray | None,
    x_origin_um: float,
    y_origin_um: float,
    cfg: GeometryConfig,
    *,
    other_nuclei_tree: STRtree | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Construct local adjacency graph for one endothelial lineage with explicit rejection logging."""
    n = len(cells)
    if n < 2:
        return [], []
    polys = [c["polygon"] for c in cells]
    tree = STRtree(polys)
    nuc_tree = other_nuclei_tree if other_nuclei_tree is not None else (STRtree(other_nuclei_polys) if other_nuclei_polys else None)

    candidates: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    H, W = excluded_mask.shape if excluded_mask is not None else (0, 0)

    for i in range(n):
        ci = cells[i]
        pi = ci["polygon"]
        buf = pi.buffer(cfg.gap_limit_um)
        for j in tree.query(buf):
            j = int(j)
            if j <= i:
                continue
            cj = cells[j]
            pj = cj["polygon"]
            d_ij = float(pi.distance(pj))
            if d_ij > cfg.gap_limit_um:
                continue

            pt_i, pt_j = nearest_points(pi, pj)
            seg = LineString([pt_i, pt_j])
            strip = seg.buffer(cfg.bridge_half_width_um) if d_ij > 1e-3 else pt_i.buffer(cfg.bridge_half_width_um)

            # 1. Check excluded tissue / hole crossing along connecting segment
            if excluded_mask is not None and d_ij > 0.5:
                n_steps = max(3, int(math.ceil(d_ij / max(0.5, cfg.pixel_size_um * 0.5))))
                ts = np.linspace(0.0, 1.0, n_steps)
                xs = pt_i.x + ts * (pt_j.x - pt_i.x)
                ys = pt_i.y + ts * (pt_j.y - pt_i.y)
                cols = np.clip(np.round((xs - x_origin_um) / cfg.pixel_size_um).astype(int), 0, W - 1)
                rows = np.clip(np.round((ys - y_origin_um) / cfg.pixel_size_um).astype(int), 0, H - 1)
                if excluded_mask[rows, cols].any():
                    rejected.append({"i": i, "j": j, "d_um": d_ij, "reason": "excluded_tissue"})
                    continue

            # 2. Nuclear obstruction b_ij
            b_ij = 0.0
            if nuc_tree is not None and strip.area > 1e-6 and d_ij > 0.25:
                hit_idxs = nuc_tree.query(strip)
                inter_area = 0.0
                for h in hit_idxs:
                    inter_area += strip.intersection(other_nuclei_polys[int(h)]).area
                b_ij = float(min(1.0, inter_area / strip.area))
            if b_ij > cfg.max_obstruction_frac:
                rejected.append({"i": i, "j": j, "d_um": d_ij, "b_ij": b_ij, "reason": "nuclear_obstruction"})
                continue

            # 3. Prevent merging two parallel elongated ribbons across their perpendicular gap
            chord_dx = cj["cx"] - ci["cx"]
            chord_dy = cj["cy"] - ci["cy"]
            chord_ang = float(math.atan2(chord_dy, chord_dx)) % math.pi
            align_i_chord = abs(math.cos(ci["theta_rad"] - chord_ang))
            align_j_chord = abs(math.cos(cj["theta_rad"] - chord_ang))
            if (
                d_ij > 1.0
                and ci["q"] > 0.45 and cj["q"] > 0.45
                and align_i_chord < 0.40 and align_j_chord < 0.40
            ):
                rejected.append({"i": i, "j": j, "d_um": d_ij, "b_ij": b_ij, "reason": "parallel_vessel_bridge"})
                continue

            # 4. Proposal edge cost with curved-ring tangent allowance
            d_theta = abs(math.cos(ci["theta_rad"] - cj["theta_rad"]))
            orient_pen = ci["q"] * cj["q"] * (1.0 - d_theta)
            # Tangent support along curved rings: if chord roughly bisects tangent angles, reduce penalty
            if d_ij <= 1.5 or (align_i_chord > 0.55 and align_j_chord > 0.55):
                orient_pen *= 0.5
            cost = (d_ij / max(cfg.gap_limit_um, 1e-6)) + cfg.w_theta * orient_pen + cfg.w_obstruction * b_ij
            if cost > cfg.max_edge_cost and d_ij > 0.5:
                rejected.append({"i": i, "j": j, "d_um": d_ij, "b_ij": b_ij, "cost": cost, "reason": "cost_exceeded"})
                continue

            candidates.append({
                "i": i,
                "j": j,
                "cell_i": ci["cell_id"],
                "cell_j": cj["cell_id"],
                "d_um": d_ij,
                "b_ij": b_ij,
                "cost": float(cost),
                "strip": strip,
                "is_contact": d_ij <= 0.5,
            })

    # Greedy degree cap for non-contact bridges (max 2 bridges per cell) to prevent weak-link chains
    candidates.sort(key=lambda e: e["cost"])
    bridge_deg = np.zeros(n, dtype=int)
    accepted: list[dict[str, Any]] = []
    for e in candidates:
        if e["is_contact"]:
            accepted.append(e)
        else:
            if bridge_deg[e["i"]] < 2 and bridge_deg[e["j"]] < 2:
                bridge_deg[e["i"]] += 1
                bridge_deg[e["j"]] += 1
                accepted.append(e)
            else:
                rejected.append({"i": e["i"], "j": e["j"], "d_um": e["d_um"], "cost": e["cost"], "reason": "bridge_degree_cap"})
    return accepted, rejected


def _detect_geometric_lumens(
    wall_mask: np.ndarray,
    other_nuclei_mask: np.ndarray,
    excluded_mask: np.ndarray | None,
    cfg: GeometryConfig,
) -> np.ndarray:
    """Detect candidate lumens strictly inside angularly supported wall loops without nuclear crowding."""
    if not wall_mask.any():
        return np.zeros_like(wall_mask, dtype=bool)
    px_area = cfg.pixel_size_um * cfg.pixel_size_um
    r_close = max(1, int(round(cfg.closing_radius_um / cfg.pixel_size_um)))
    closed = binary_closing(wall_mask, structure=disk(r_close))
    filled = binary_fill_holes(closed)
    holes = filled & (~closed)
    if excluded_mask is not None:
        holes = holes & (~excluded_mask)
    if not holes.any():
        return np.zeros_like(wall_mask, dtype=bool)

    lbl, n = cc_label(holes)
    lumen = np.zeros_like(wall_mask, dtype=bool)
    wall_dil = binary_dilation(wall_mask, structure=disk(max(1, int(round(2.0 / cfg.pixel_size_um)))))
    H, W = wall_mask.shape
    d1 = disk(1)

    for i, sl in enumerate(find_objects(lbl), start=1):
        if sl is None:
            continue
        r0, r1 = max(0, sl[0].start - 1), min(H, sl[0].stop + 1)
        c0, c1 = max(0, sl[1].start - 1), min(W, sl[1].stop + 1)
        comp = lbl[r0:r1, c0:c1] == i
        n_px = int(comp.sum())
        area_um2 = float(n_px) * px_area
        if area_um2 < cfg.min_lumen_area_um2 or area_um2 > cfg.max_lumen_area_um2:
            continue
        nuc_occ = float((comp & other_nuclei_mask[r0:r1, c0:c1]).sum()) / max(1.0, float(n_px))
        if nuc_occ > cfg.max_lumen_nuc_occupancy:
            continue
        ys, xs = np.nonzero(comp)
        cy, cx = float(ys.mean()), float(xs.mean())
        perim = binary_dilation(comp, structure=d1) & (~comp)
        sup_perim = perim & wall_dil[r0:r1, c0:c1]
        if not sup_perim.any():
            continue
        py, px = np.nonzero(sup_perim)
        angles = (np.arctan2(py - cy, px - cx) + np.pi) / (2.0 * np.pi)
        bins = np.clip((angles * 12).astype(int), 0, 11)
        ang_cov = len(np.unique(bins)) / 12.0
        perim_cov = float(sup_perim.sum()) / max(1.0, float(perim.sum()))
        if ang_cov >= cfg.min_lumen_angular_cov and perim_cov >= 0.70:
            lumen[r0:r1, c0:c1] |= comp
    return lumen


def reconstruct_lineage_geometry(
    lineage_cells: list[tuple[str, Polygon]],
    other_nuclei_polys: list[Polygon],
    shape_hw: tuple[int, int],
    x_origin_um: float,
    y_origin_um: float,
    *,
    excluded_mask: np.ndarray | None = None,
    cfg: GeometryConfig | None = None,
    other_nuclei_mask: np.ndarray | None = None,
    other_nuclei_tree: STRtree | None = None,
) -> dict[str, Any]:
    """Run ArborST-A deterministic geometry for a single endothelial lineage."""
    cfg = cfg or GeometryConfig()
    measured = [m for cid, p in lineage_cells if (m := measure_cell_polygon(cid, p)) is not None]
    if not measured:
        empty = np.zeros(shape_hw, dtype=bool)
        return {
            "wall_raw": empty,
            "wall_repaired": empty,
            "lumen": empty,
            "accepted_edges": [],
            "rejected_edges": [],
            "measured_cells": [],
        }

    accepted, rejected = build_local_adjacency(
        measured, other_nuclei_polys, excluded_mask, x_origin_um, y_origin_um, cfg,
        other_nuclei_tree=other_nuclei_tree,
    )
    poly_list = [m["polygon"] for m in measured]
    wall_raw = rasterize_polygons(poly_list, shape_hw, x_origin_um, y_origin_um, cfg.pixel_size_um)
    if excluded_mask is not None:
        wall_raw = wall_raw & (~excluded_mask)

    # Group cells into connected components of the accepted adjacency graph so morphological
    # gap closing ONLY operates within a single supported component and NEVER merges distinct
    # vessels whose connecting edges were rejected (e.g. parallel ribbons).
    n_cells = len(measured)
    parent = list(range(n_cells))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in accepted:
        ri, rj = _find(e["i"]), _find(e["j"])
        if ri != rj:
            parent[rj] = ri

    comp_cells: dict[int, list[int]] = {}
    for idx in range(n_cells):
        comp_cells.setdefault(_find(idx), []).append(idx)
    comp_bridges: dict[int, list[Polygon]] = {}
    for e in accepted:
        if not e["is_contact"]:
            comp_bridges.setdefault(_find(e["i"]), []).append(e["strip"])

    H, W = shape_hw
    r_close = max(1, int(round(min(cfg.closing_radius_um, cfg.gap_limit_um * 0.5) / cfg.pixel_size_um)))
    struct = disk(r_close) if r_close >= 1 else None
    wall_repaired = np.zeros(shape_hw, dtype=bool)
    pad = r_close + 2

    for root, idxs in comp_cells.items():
        c_polys = [measured[i]["polygon"] for i in idxs] + comp_bridges.get(root, [])
        # Tight local bounding box for fast per-component rasterization + closing
        xs_min = min(p.bounds[0] for p in c_polys)
        ys_min = min(p.bounds[1] for p in c_polys)
        xs_max = max(p.bounds[2] for p in c_polys)
        ys_max = max(p.bounds[3] for p in c_polys)
        c0 = max(0, int(math.floor((xs_min - x_origin_um) / cfg.pixel_size_um)) - pad)
        r0 = max(0, int(math.floor((ys_min - y_origin_um) / cfg.pixel_size_um)) - pad)
        c1 = min(W, int(math.ceil((xs_max - x_origin_um) / cfg.pixel_size_um)) + pad + 1)
        r1 = min(H, int(math.ceil((ys_max - y_origin_um) / cfg.pixel_size_um)) + pad + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        sub = rasterize_polygons(
            c_polys, (r1 - r0, c1 - c0),
            x_origin_um + c0 * cfg.pixel_size_um,
            y_origin_um + r0 * cfg.pixel_size_um,
            cfg.pixel_size_um,
        )
        if struct is not None and len(idxs) >= 2:
            sub = binary_closing(sub, structure=struct)
        wall_repaired[r0:r1, c0:c1] |= sub

    if excluded_mask is not None:
        wall_repaired = wall_repaired & (~excluded_mask)

    other_nuc_mask = (
        other_nuclei_mask
        if other_nuclei_mask is not None
        else (rasterize_polygons(other_nuclei_polys, shape_hw, x_origin_um, y_origin_um, cfg.pixel_size_um) if other_nuclei_polys else np.zeros(shape_hw, dtype=bool))
    )
    lumen = _detect_geometric_lumens(wall_repaired, other_nuc_mask, excluded_mask, cfg)
    # Never fill interior lumen into the wall class!
    wall_repaired = wall_repaired & (~lumen)
    wall_raw = wall_raw & (~lumen)

    return {
        "wall_raw": wall_raw,
        "wall_repaired": wall_repaired,
        "lumen": lumen,
        "accepted_edges": accepted,
        "rejected_edges": rejected,
        "measured_cells": measured,
    }

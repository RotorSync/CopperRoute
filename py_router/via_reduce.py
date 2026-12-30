"""via_reduce.py -- Pro-PCB post-route via-economy helpers.

Provides clean, DRC/connectivity/cycle-gated via-reduction building blocks
consumed by `pcb_modification.eliminate_redundant_layer_hops`:
  1. `net_cycle_rank` & `copper_component_count`: exact physical single-net
     topology graph (splitting T-junctions/crossings, modeling SMD + TH pad
     contacts, restricting vias to `via_copper_layers`, and never collapsing a
     nonzero segment's own endpoints) used as strict cycle-rank and retained-
     copper-connectivity guards.
  2. `generate_ujog_candidates`: axis-aligned AND diagonal/general octolinear
     U-jog detours around obstacles for 2-terminal layer-hop collapses.
  3. `route_multiterminal_hop`: Prim-MST local single-layer A* candidate builder
     for 3-to-4-terminal hops (e.g. 2 vias + 1 TH pad or 3-via T-branches).
  4. `absorb_th_pad_via_leaves`: eliminates redundant single-via leaf branches
     to plated through-hole pads even when the rest of the net branches on L_src,
     strictly vetoing destination pours.
  5. `consolidate_close_same_net_vias`: safely merges pairs of close same-net
     vias (<= 3.2 mm) spanning the same two layers with exact clearance, full
     copper-component connectivity, layer-cost, pour, via-support, and cycle
     guards, returning exact B.Cu length deltas.
"""
from __future__ import annotations

import math
try:
    import grid_router as _gr_vr_mod
    _rust_fast_net_components = getattr(_gr_vr_mod, 'fast_net_components_rs', None)
    _rust_topo_split_layer_segs = getattr(_gr_vr_mod, 'topology_split_layer_segs_rs', None)
    _rust_topo_cluster_endpoints = getattr(_gr_vr_mod, 'topology_cluster_endpoints_rs', None)
except Exception:
    _rust_fast_net_components = None
    _rust_topo_split_layer_segs = None
    _rust_topo_cluster_endpoints = None
from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from kicad_parser import Segment


def _seg_len(s: Segment) -> float:
    return math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)


def _seg_seg_intersection_t(
    ax: float, ay: float, bx: float, by: float,
    cx: float, cy: float, dx: float, dy: float,
) -> Optional[Tuple[float, float]]:
    """Return (t, u) in [0, 1] if proper/touching non-collinear intersection."""
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return None
    qpx, qpy = cx - ax, cy - ay
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    if -1e-6 <= t <= 1.0 + 1e-6 and -1e-6 <= u <= 1.0 + 1e-6:
        return (min(1.0, max(0.0, t)), min(1.0, max(0.0, u)))
    return None


def _safe_via_support_counts(vias, segs, pads, copper_layers, via_support_parts_fn) -> Dict[int, int]:
    """Compute `{id(v): support_layer_count}` via Rust-backed batching for concrete
    Via/Segment inputs, with exact sequential fallback for proxies/exceptions (Codex M2/M3)."""
    if not vias:
        return {}
    from kicad_parser import Via as _VRViaCls, Segment as _VRSegCls
    if (all(type(vv) is _VRViaCls for vv in vias)
            and all(type(ss) is _VRSegCls for ss in segs)):
        try:
            from check_weird import via_support_parts_batch as _vr_vsp_batch
            return {
                id(vv): len(set(fx) | set(bs.values()))
                for vv, (_, fx, bs) in zip(vias, _vr_vsp_batch(vias, segs, pads, [], copper_layers))
            }
        except Exception:
            pass
    out = {}
    for vv in vias:
        _, fx, bs = via_support_parts_fn(vv, segs, pads, [], copper_layers)
        out[id(vv)] = len(set(fx) | set(bs.values()))
    return out


def _safe_via_support_guard(vias, base_sup, segs, pads, copper_layers, via_support_parts_fn) -> bool:
    """Return True iff every via with `base_sup >= 1` keeps >= min(b_s, 2) support
    layers, preserving exact sequential short-circuit & proxy parity (Codex M2/M3)."""
    req_vias = [vv for vv in vias if base_sup.get(id(vv), 0) >= 1]
    if not req_vias:
        return True
    from kicad_parser import Via as _VRViaCls, Segment as _VRSegCls
    if (all(type(vv) is _VRViaCls for vv in req_vias)
            and all(type(ss) is _VRSegCls for ss in segs)):
        try:
            from check_weird import via_support_parts_batch as _vr_vsp_batch
            for vv, (_sp, _fx, _bs) in zip(
                req_vias, _vr_vsp_batch(req_vias, segs, pads, [], copper_layers)
            ):
                b_s = base_sup.get(id(vv), 0)
                if len(set(_fx) | set(_bs.values())) < min(b_s, 2):
                    return False
            return True
        except Exception:
            pass
    for vv in req_vias:
        b_s = base_sup.get(id(vv), 0)
        _sp, _fx, _bs = via_support_parts_fn(vv, segs, pads, [], copper_layers)
        if len(set(_fx) | set(_bs.values())) < min(b_s, 2):
            return False
    return True


def _pad_conservative_radius(pad, cap_a=None, cap_b=None, cap_r: Optional[float] = None) -> float:
    """Conservative bounding radius around (pad.global_x, pad.global_y) covering
    rotated rectangle, offset, custom/trapezoid/padstack copper polygons, and drill capsule."""
    from kicad_parser import pad_copper_polygons as _pcr_polys, pad_drill_capsule as _pcr_cap
    gx = float(pad.global_x)
    gy = float(pad.global_y)
    sx = float(getattr(pad, "size_x", 0.0) or 0.0) * 0.5
    sy = float(getattr(pad, "size_y", 0.0) or 0.0) * 0.5
    off_r = math.hypot(
        float(getattr(pad, "offset_x", 0.0) or 0.0),
        float(getattr(pad, "offset_y", 0.0) or 0.0),
    )
    pr = math.hypot(sx, sy) + off_r
    if cap_r is None:
        dr = float(getattr(pad, "drill", 0.0) or 0.0)
        if dr > 0.0:
            cap_a, cap_b, cap_r = _pcr_cap(pad)
        else:
            cap_r = 0.0
    if cap_r and cap_r > 0.0 and cap_a is not None and cap_b is not None:
        d_a = math.hypot(cap_a[0] - gx, cap_a[1] - gy) + cap_r
        d_b = math.hypot(cap_b[0] - gx, cap_b[1] - gy) + cap_r
        if d_a > pr:
            pr = d_a
        if d_b > pr:
            pr = d_b
    for poly in (_pcr_polys(pad) or ()):
        for pt in poly:
            d_pt = math.hypot(pt[0] - gx, pt[1] - gy)
            if d_pt > pr:
                pr = d_pt
    return pr + 0.05


def _build_net_topology(
    segs: Sequence[Segment],
    vias: Sequence,
    pads: Sequence,
    copper_layers: Sequence[str],
    tol: float = 0.05,
) -> Tuple[int, int]:
    """Compute exact (cycle_rank, copper_components) for a single net's physical copper.

    - Splits segments at interior T-junctions and same-layer crossings so U-shaped
      traces landing on unsplit trunks are accurately detected as cycles.
    - Never collapses a nonzero segment's own two endpoints into a self-loop.
    - Models all pad contacts (SMD and plated TH) on their flashed copper layers.
    - Restricts vias strictly to `via_copper_layers(v, copper_layers)`.
    """
    from geometry_utils import (
        point_to_segment_distance,
        segment_to_segment_distance as _pb_s2s,
        via_copper_layers,
    )
    from check_drc import point_to_pad_distance, pad_copper_layers, segment_pad_gap
    from kicad_parser import pad_is_plated_through, pad_drill_capsule as _pb_drill_cap
    from connectivity import (
        pad_unflashed_layers as _bnt_unfl,
        copper_reaches_pad_hole as _bnt_hole_ok,
    )

    active_segs = [s for s in segs if _seg_len(s) > 1e-6]
    if not active_segs:
        return 0, 0

    by_layer: Dict[str, List[Segment]] = defaultdict(list)
    for s in active_segs:
        by_layer[s.layer].append(s)

    # Precompute pad layer/drill/bbox metadata ONCE per call
    pad_meta = []
    for pad in pads:
        if getattr(pad, "pad_type", "") == "np_thru_hole":
            continue
        _p_unfl = _bnt_unfl(pad, copper_layers)
        _p_fl = set(pad_copper_layers(pad, copper_layers)) - _p_unfl
        is_th = pad_is_plated_through(pad)
        dr_r = (getattr(pad, "drill", 0.0) or 0.0) * 0.5
        if not _p_fl and not (is_th and dr_r > 0.0):
            continue
        if is_th and dr_r > 0.0:
            cap_a, cap_b, cap_r = _pb_drill_cap(pad)
        else:
            cap_a = cap_b = (pad.global_x, pad.global_y)
            cap_r = 0.0
        pr = _pad_conservative_radius(pad, cap_a, cap_b, cap_r)
        pad_meta.append((pad, pad.global_x, pad.global_y, _p_unfl, _p_fl, is_th, dr_r, cap_a, cap_b, cap_r, pr))

    # 1. Split each segment at interior T-junctions, same-layer crossings, and via/pad hits
    #    so every physical junction is an explicit graph vertex.
    sub_segs: List[Tuple[float, float, float, float, str, float]] = []
    via_layer_cache: Dict[int, Set[str]] = {}
    via_info: List[Tuple[object, float, float, float, Set[str]]] = []
    for v in vias:
        vls = set(via_copper_layers(v, copper_layers))
        via_layer_cache[id(v)] = vls
        vr = (getattr(v, "size", 0.6) or 0.6) * 0.5
        via_info.append((v, v.x, v.y, vr, vls))

    _SPLIT_CELL = 3.0
    _INV_SPLIT_CELL = 1.0 / _SPLIT_CELL

    for layer, lsegs in by_layer.items():
        n = len(lsegs)
        # Wave 63: Native Rust segment-pair T-junction + crossing + via splits
        splits = None
        seg_geom = None
        seg_buckets = None
        if _rust_topo_split_layer_segs is not None and type(tol) in (int, float):
            _rs_segs = []
            _rs_ok = True
            for si in lsegs:
                _sx0, _sy0, _sx1, _sy1 = si.start_x, si.start_y, si.end_x, si.end_y
                _hi = (si.width or 0.0) * 0.5
                if (type(_sx0) in (int, float) and type(_sy0) in (int, float)
                        and type(_sx1) in (int, float) and type(_sy1) in (int, float)
                        and type(_hi) in (int, float)):
                    _rs_segs.append((float(_sx0), float(_sy0), float(_sx1), float(_sy1), float(_hi)))
                else:
                    _rs_ok = False
                    break
            if _rs_ok:
                _rs_vias = []
                for _v, vx, vy, vr, vls in via_info:
                    if layer not in vls:
                        continue
                    if type(vx) in (int, float) and type(vy) in (int, float) and type(vr) in (int, float):
                        _rs_vias.append((float(vx), float(vy), float(vr)))
                    else:
                        _rs_ok = False
                        break
            if _rs_ok:
                splits = _rust_topo_split_layer_segs(_rs_segs, _rs_vias, float(tol))

        if splits is None:
            splits = [[0.0, 1.0] for _ in range(n)]
            seg_geom = []
            seg_buckets = defaultdict(list)
            for i, si in enumerate(lsegs):
                sx0, sy0, sx1, sy1 = si.start_x, si.start_y, si.end_x, si.end_y
                dxi, dyi = sx1 - sx0, sy1 - sy0
                L2i = dxi * dxi + dyi * dyi
                hi = (si.width or 0.0) * 0.5
                minx = sx0 if sx0 <= sx1 else sx1
                maxx = sx1 if sx0 <= sx1 else sx0
                miny = sy0 if sy0 <= sy1 else sy1
                maxy = sy1 if sy0 <= sy1 else sy0
                seg_geom.append((sx0, sy0, sx1, sy1, dxi, dyi, L2i, hi, minx, maxx, miny, maxy))
                if L2i >= 1e-12:
                    exp = hi + tol
                    gx0 = int(math.floor((minx - exp) * _INV_SPLIT_CELL))
                    gx1 = int(math.floor((maxx + exp) * _INV_SPLIT_CELL))
                    gy0 = int(math.floor((miny - exp) * _INV_SPLIT_CELL))
                    gy1 = int(math.floor((maxy + exp) * _INV_SPLIT_CELL))
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            seg_buckets[(gx, gy)].append(i)

            cand_pairs: Set[Tuple[int, int]] = set()
            for bucket in seg_buckets.values():
                nb = len(bucket)
                if nb < 2:
                    continue
                for bi in range(nb):
                    ii = bucket[bi]
                    for bj in range(bi + 1, nb):
                        jj = bucket[bj]
                        if ii < jj:
                            cand_pairs.add((ii, jj))
                        elif jj < ii:
                            cand_pairs.add((jj, ii))

            for i, j in sorted(cand_pairs):
                sx0, sy0, sx1, sy1, dxi, dyi, L2i, hi, minxi, maxxi, minyi, maxyi = seg_geom[i]
                tx0, ty0, tx1, ty1, dxj, dyj, L2j, hj, minxj, maxxj, minyj, maxyj = seg_geom[j]
                pad_m = hi + hj + tol
                if maxxi + pad_m < minxj or maxxj + pad_m < minxi or maxyi + pad_m < minyj or maxyj + pad_m < minyi:
                    continue
                thr_i = tol if tol >= hi + 0.02 else hi + 0.02
                for px, py in ((tx0, ty0), (tx1, ty1)):
                    t = ((px - sx0) * dxi + (py - sy0) * dyi) / L2i
                    if 1e-4 < t < 1.0 - 1e-4:
                        rx = px - (sx0 + t * dxi)
                        ry = py - (sy0 + t * dyi)
                        if math.hypot(rx, ry) <= thr_i:
                            splits[i].append(t)
                thr_j = tol if tol >= hj + 0.02 else hj + 0.02
                for px, py in ((sx0, sy0), (sx1, sy1)):
                    u = ((px - tx0) * dxj + (py - ty0) * dyj) / L2j
                    if 1e-4 < u < 1.0 - 1e-4:
                        rx = px - (tx0 + u * dxj)
                        ry = py - (ty0 + u * dyj)
                        if math.hypot(rx, ry) <= thr_j:
                            splits[j].append(u)
                hit = _seg_seg_intersection_t(sx0, sy0, sx1, sy1, tx0, ty0, tx1, ty1)
                if hit is not None:
                    ti, uj = hit
                    if 1e-4 < ti < 1.0 - 1e-4:
                        splits[i].append(ti)
                    if 1e-4 < uj < 1.0 - 1e-4:
                        splits[j].append(uj)

            for _v, vx, vy, vr, vls in via_info:
                if layer not in vls:
                    continue
                q = vr + tol + 0.05
                gx0 = int(math.floor((vx - q) * _INV_SPLIT_CELL))
                gx1 = int(math.floor((vx + q) * _INV_SPLIT_CELL))
                gy0 = int(math.floor((vy - q) * _INV_SPLIT_CELL))
                gy1 = int(math.floor((vy + q) * _INV_SPLIT_CELL))
                seen_s: Set[int] = set()
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        for i in seg_buckets.get((gx, gy), ()):
                            if i in seen_s:
                                continue
                            seen_s.add(i)
                            sx0, sy0, _sx1, _sy1, dxi, dyi, L2i, hi, minxi, maxxi, minyi, maxyi = seg_geom[i]
                            r = vr + hi + tol
                            if vx < minxi - r or vx > maxxi + r or vy < minyi - r or vy > maxyi + r:
                                continue
                            t = ((vx - sx0) * dxi + (vy - sy0) * dyi) / L2i
                            if 1e-4 < t < 1.0 - 1e-4:
                                rx = vx - (sx0 + t * dxi)
                                ry = vy - (sy0 + t * dyi)
                                if math.hypot(rx, ry) <= r:
                                    splits[i].append(t)

        _layer_pads_split = [
            pm for pm in pad_meta
            if (layer in pm[4]) or (layer in pm[3]) or (pm[5] and pm[6] > 0.0)
        ]
        if _layer_pads_split and seg_buckets is None:
            seg_geom = []
            seg_buckets = defaultdict(list)
            for i, si in enumerate(lsegs):
                sx0, sy0, sx1, sy1 = si.start_x, si.start_y, si.end_x, si.end_y
                dxi, dyi = sx1 - sx0, sy1 - sy0
                L2i = dxi * dxi + dyi * dyi
                hi = (si.width or 0.0) * 0.5
                minx = sx0 if sx0 <= sx1 else sx1
                maxx = sx1 if sx0 <= sx1 else sx0
                miny = sy0 if sy0 <= sy1 else sy1
                maxy = sy1 if sy0 <= sy1 else sy0
                seg_geom.append((sx0, sy0, sx1, sy1, dxi, dyi, L2i, hi, minx, maxx, miny, maxy))
                if L2i >= 1e-12:
                    exp = hi + tol
                    gx0 = int(math.floor((minx - exp) * _INV_SPLIT_CELL))
                    gx1 = int(math.floor((maxx + exp) * _INV_SPLIT_CELL))
                    gy0 = int(math.floor((miny - exp) * _INV_SPLIT_CELL))
                    gy1 = int(math.floor((maxy + exp) * _INV_SPLIT_CELL))
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            seg_buckets[(gx, gy)].append(i)
        for pad, px, py, _p_unfl, _p_fl, is_th, dr_r, _ca, _cb, _cr, pr in _layer_pads_split:
            _on_flashed = layer in _p_fl
            gx0 = int(math.floor((px - pr) * _INV_SPLIT_CELL))
            gx1 = int(math.floor((px + pr) * _INV_SPLIT_CELL))
            gy0 = int(math.floor((py - pr) * _INV_SPLIT_CELL))
            gy1 = int(math.floor((py + pr) * _INV_SPLIT_CELL))
            seen_p: Set[int] = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for i in seg_buckets.get((gx, gy), ()):
                        if i in seen_p:
                            continue
                        seen_p.add(i)
                        sx0, sy0, _sx1, _sy1, dxi, dyi, L2i, hi, minxi, maxxi, minyi, maxyi = seg_geom[i]
                        r_box = pr + hi
                        if px < minxi - r_box or px > maxxi + r_box or py < minyi - r_box or py > maxyi + r_box:
                            continue
                        t = ((px - sx0) * dxi + (py - sy0) * dyi) / L2i
                        if 1e-4 < t < 1.0 - 1e-4:
                            qx, qy = sx0 + t * dxi, sy0 + t * dyi
                            if _on_flashed:
                                if point_to_pad_distance(qx, qy, pad) <= hi + 1e-4:
                                    splits[i].append(t)
                            elif _bnt_hole_ok(qx, qy, hi + 1e-4, pad):
                                splits[i].append(t)

        for i, si in enumerate(lsegs):
            ts = sorted(splits[i])
            dedup_t = [ts[0]]
            for t in ts[1:]:
                if t - dedup_t[-1] > 1e-4:
                    dedup_t.append(t)
            if dedup_t[-1] < 1.0 - 1e-4:
                dedup_t.append(1.0)
            else:
                dedup_t[-1] = 1.0
            dxi, dyi = si.end_x - si.start_x, si.end_y - si.start_y
            for k in range(len(dedup_t) - 1):
                t0, t1 = dedup_t[k], dedup_t[k + 1]
                x0, y0 = si.start_x + t0 * dxi, si.start_y + t0 * dyi
                x1, y1 = si.start_x + t1 * dxi, si.start_y + t1 * dyi
                if math.hypot(x1 - x0, y1 - y0) > 1e-6:
                    sub_segs.append((x0, y0, x1, y1, layer, si.width or 0.2))

    if not sub_segs:
        return 0, 0

    # 2. Cluster physically touching endpoints per layer (including copper half-widths)
    #    WITHOUT collapsing a sub-segment's own two endpoints into a self-loop
    #    (Codex R1 #4 & R2 #4).
    n_ep = 2 * len(sub_segs)
    ep_xy_l: List[Tuple[float, float, str, float]] = []
    max_hw = 0.1
    for x0, y0, x1, y1, layer, w in sub_segs:
        hw = (w or 0.2) * 0.5
        if hw > max_hw:
            max_hw = hw
        ep_xy_l.append((x0, y0, layer, hw))
        ep_xy_l.append((x1, y1, layer, hw))

    # Wave 63: Native Rust Pass 2a + Pass 2b endpoint clustering
    _ep_rs = None
    if _rust_topo_cluster_endpoints is not None and type(tol) in (int, float):
        _lyr_to_id = {}
        _rs_ex = []
        _rs_ey = []
        _rs_el = []
        _rs_ehw = []
        _rs_sl = []
        _rs_ok2 = True
        for x0, y0, x1, y1, layer, w in sub_segs:
            if not (type(x0) in (int, float) and type(y0) in (int, float)
                    and type(x1) in (int, float) and type(y1) in (int, float)
                    and (w is None or type(w) in (int, float))):
                _rs_ok2 = False
                break
            _lid = _lyr_to_id.get(layer)
            if _lid is None:
                _lid = len(_lyr_to_id)
                _lyr_to_id[layer] = _lid
            _hw = (w or 0.2) * 0.5
            if type(_hw) is not float:
                _rs_ok2 = False
                break
            _rs_ex.append(float(x0)); _rs_ex.append(float(x1))
            _rs_ey.append(float(y0)); _rs_ey.append(float(y1))
            _rs_el.append(_lid); _rs_el.append(_lid)
            _rs_ehw.append(_hw); _rs_ehw.append(_hw)
            _rs_sl.append(math.hypot(x1 - x0, y1 - y0))
        if _rs_ok2:
            _ep_rs = _rust_topo_cluster_endpoints(_rs_ex, _rs_ey, _rs_el, _rs_ehw, _rs_sl, float(tol))

    if _ep_rs is not None:
        ep_par = _ep_rs
        def _ep_find(x: int) -> int:
            return ep_par[x]
    else:
        ep_par = list(range(n_ep))

        def _ep_find(x: int) -> int:
            while ep_par[x] != x:
                ep_par[x] = ep_par[ep_par[x]]
                x = ep_par[x]
            return x

        def _ep_union(a: int, b: int) -> None:
            ra, rb = _ep_find(a), _ep_find(b)
            if ra != rb:
                ep_par[ra] = rb

        cell = max(tol * 2.0, max_hw * 2.0 + tol, 0.25)
        inv_cell = 1.0 / cell
        buckets: Dict[Tuple[str, int, int], List[int]] = defaultdict(list)
        for idx, (px, py, pl, _hw) in enumerate(ep_xy_l):
            buckets[(pl, int(math.floor(px * inv_cell)), int(math.floor(py * inv_cell)))].append(idx)

        for idx, (px, py, pl, _hwi) in enumerate(ep_xy_l):
            seg_i = idx // 2
            bx, by = int(math.floor(px * inv_cell)), int(math.floor(py * inv_cell))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in buckets.get((pl, bx + dx, by + dy), ()):
                        if j <= idx or (j // 2) == seg_i:
                            continue
                        qx, qy, _, _hwj = ep_xy_l[j]
                        if math.hypot(px - qx, py - qy) <= tol:
                            ra, rb = _ep_find(idx), _ep_find(j)
                            if ra == rb:
                                continue
                            if _ep_find(idx ^ 1) == rb or _ep_find(j ^ 1) == ra:
                                continue
                            _ep_union(ra, rb)

        p2a_rep = [_ep_find(k) for k in range(n_ep)]
        exact_adj: Dict[int, List[Tuple[int, float]]] = defaultdict(list)
        for _si, (_sx0, _sy0, _sx1, _sy1, _sl, _sw) in enumerate(sub_segs):
            _u = p2a_rep[2 * _si]
            _v = p2a_rep[2 * _si + 1]
            if _u != _v:
                _slen = math.hypot(_sx1 - _sx0, _sy1 - _sy0)
                exact_adj[_u].append((_v, _slen))
                exact_adj[_v].append((_u, _slen))

        def _close_in_exact_graph(u0: int, v0: int, max_path_len: float) -> bool:
            if u0 == v0:
                return True
            if u0 not in exact_adj or v0 not in exact_adj:
                return False
            best_d = {u0: 0.0}
            stack = [(0.0, u0)]
            pops = 0
            while stack and pops < 32:
                d_cur, cur = stack.pop()
                pops += 1
                if d_cur > best_d.get(cur, 1e18) + 1e-9:
                    continue
                for nb, w_e in exact_adj.get(cur, ()):
                    nd = d_cur + w_e
                    if nd > max_path_len + 1e-6:
                        continue
                    if nb == v0:
                        return True
                    if nd + 1e-6 < best_d.get(nb, 1e18):
                        best_d[nb] = nd
                        stack.append((nd, nb))
            return False

        for idx, (px, py, pl, hwi) in enumerate(ep_xy_l):
            seg_i = idx // 2
            bx, by = int(math.floor(px * inv_cell)), int(math.floor(py * inv_cell))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for j in buckets.get((pl, bx + dx, by + dy), ()):
                        if j <= idx or (j // 2) == seg_i:
                            continue
                        qx, qy, _, hwj = ep_xy_l[j]
                        touch_r = max(tol, hwi + hwj)
                        d_ij = math.hypot(px - qx, py - qy)
                        if tol < d_ij <= touch_r:
                            ra, rb = _ep_find(idx), _ep_find(j)
                            if ra == rb:
                                continue
                            if _ep_find(idx ^ 1) == rb or _ep_find(j ^ 1) == ra:
                                continue
                            if _close_in_exact_graph(p2a_rep[idx], p2a_rep[j], max(touch_r * 2.6, 0.35)):
                                continue
                            _ep_union(ra, rb)

    root_to_v: Dict[int, int] = {}
    _C_CELL = 2.0
    _INV_C_CELL = 1.0 / _C_CELL
    v_grid: Dict[Tuple[str, int, int], List[Tuple[int, float, float, float]]] = defaultdict(list)
    max_hw_by_layer: Dict[str, float] = {}
    for idx in range(n_ep):
        r = _ep_find(idx)
        if r not in root_to_v:
            root_to_v[r] = len(root_to_v)
        vid = root_to_v[r]
        px, py, pl, hw = ep_xy_l[idx]
        v_grid[(pl, int(math.floor(px * _INV_C_CELL)), int(math.floor(py * _INV_C_CELL)))].append((vid, px, py, hw))
        if hw > max_hw_by_layer.get(pl, 0.0):
            max_hw_by_layer[pl] = hw

    edges: List[Tuple[int, int]] = []
    sub_grid: Dict[Tuple[str, int, int], List[Tuple[int, int, int, float, float, float, float, float]]] = defaultdict(list)
    for i, (x0, y0, x1, y1, layer, w) in enumerate(sub_segs):
        u = root_to_v[_ep_find(2 * i)]
        v = root_to_v[_ep_find(2 * i + 1)]
        if u != v:
            edges.append((u, v))
        hw = (w or 0.2) * 0.5
        exp = hw + tol + 0.05
        gx0 = int(math.floor((min(x0, x1) - exp) * _INV_C_CELL))
        gx1 = int(math.floor((max(x0, x1) + exp) * _INV_C_CELL))
        gy0 = int(math.floor((min(y0, y1) - exp) * _INV_C_CELL))
        gy1 = int(math.floor((max(y0, y1) + exp) * _INV_C_CELL))
        rec = (i, u, v, x0, y0, x1, y1, hw)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                sub_grid[(layer, gx, gy)].append(rec)

    def _star_bridge(vids: Set[int]) -> None:
        if len(vids) < 2:
            return
        ordered = sorted(vids)
        hub = ordered[0]
        for other in ordered[1:]:
            edges.append((hub, other))

    # 3. Via bridges strictly on via_copper_layers(v, copper_layers) including
    #    trace half-width for physical copper overlap (Codex R2 P1 #2).
    for _v, vx, vy, vr, v_layers in via_info:
        hit_v: Set[int] = set()
        for layer in v_layers:
            mhw = max_hw_by_layer.get(layer)
            if mhw is None:
                continue
            qv = vr + mhw + tol + 0.02
            gx0 = int(math.floor((vx - qv) * _INV_C_CELL))
            gx1 = int(math.floor((vx + qv) * _INV_C_CELL))
            gy0 = int(math.floor((vy - qv) * _INV_C_CELL))
            gy1 = int(math.floor((vy + qv) * _INV_C_CELL))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for vid, px, py, hw in v_grid.get((layer, gx, gy), ()):
                        if vid in hit_v:
                            continue
                        r = vr + hw + tol
                        if math.hypot(px - vx, py - vy) <= r:
                            hit_v.add(vid)
            qs = vr + 0.02
            sgx0 = int(math.floor((vx - qs) * _INV_C_CELL))
            sgx1 = int(math.floor((vx + qs) * _INV_C_CELL))
            sgy0 = int(math.floor((vy - qs) * _INV_C_CELL))
            sgy1 = int(math.floor((vy + qs) * _INV_C_CELL))
            seen_sub: Set[int] = set()
            cand_subs = []
            for gx in range(sgx0, sgx1 + 1):
                for gy in range(sgy0, sgy1 + 1):
                    for _entry_s in sub_grid.get((layer, gx, gy), ()):
                        si_idx = _entry_s[0]
                        if si_idx not in seen_sub:
                            seen_sub.add(si_idx)
                            cand_subs.append(_entry_s)
            if len(cand_subs) > 1:
                cand_subs.sort(key=lambda e: e[0])
            for si_idx, u_id, v_id, x0, y0, x1, y1, hw in cand_subs:
                if u_id in hit_v or v_id in hit_v:
                    continue
                if point_to_segment_distance(vx, vy, x0, y0, x1, y1) <= vr + hw + tol:
                    hit_v.add(u_id)
        _star_bridge(hit_v)

    # 4. Pad contacts (BOTH SMD and plated TH) on all flashed layers including trace half-width
    for pad, px_c, py_c, _p_unfl, p_layers, is_th, dr_r, _cap_a, _cap_b, _cap_r, pr in pad_meta:
        if is_th:
            hit_all: Set[int] = set()
            for layer in copper_layers:
                mhw = max_hw_by_layer.get(layer)
                if mhw is None:
                    continue
                _is_fl = layer in p_layers
                if not _is_fl and _cap_r <= 0.0:
                    continue
                qp = pr + mhw + 0.02
                gx0 = int(math.floor((px_c - qp) * _INV_C_CELL))
                gx1 = int(math.floor((px_c + qp) * _INV_C_CELL))
                gy0 = int(math.floor((py_c - qp) * _INV_C_CELL))
                gy1 = int(math.floor((py_c + qp) * _INV_C_CELL))
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        for vid, px, py, hw in v_grid.get((layer, gx, gy), ()):
                            if vid in hit_all:
                                continue
                            if abs(px - px_c) > pr + hw + 0.02 or abs(py - py_c) > pr + hw + 0.02:
                                continue
                            if _is_fl:
                                if point_to_pad_distance(px, py, pad) <= hw + 1e-4:
                                    hit_all.add(vid)
                            elif _bnt_hole_ok(px, py, hw + 1e-4, pad):
                                hit_all.add(vid)
                sgx0 = int(math.floor((px_c - pr) * _INV_C_CELL))
                sgx1 = int(math.floor((px_c + pr) * _INV_C_CELL))
                sgy0 = int(math.floor((py_c - pr) * _INV_C_CELL))
                sgy1 = int(math.floor((py_c + pr) * _INV_C_CELL))
                seen_sub: Set[int] = set()
                cand_subs = []
                for gx in range(sgx0, sgx1 + 1):
                    for gy in range(sgy0, sgy1 + 1):
                        for _entry_s in sub_grid.get((layer, gx, gy), ()):
                            si_idx = _entry_s[0]
                            if si_idx not in seen_sub:
                                seen_sub.add(si_idx)
                                cand_subs.append(_entry_s)
                if len(cand_subs) > 1:
                    cand_subs.sort(key=lambda e: e[0])
                for si_idx, u_id, v_id, x0, y0, x1, y1, hw in cand_subs:
                    if u_id in hit_all or v_id in hit_all:
                        continue
                    if _is_fl:
                        if segment_pad_gap(x0, y0, x1, y1, pad) <= hw + 1e-4:
                            hit_all.add(u_id)
                    elif _pb_s2s(x0, y0, x1, y1, _cap_a[0], _cap_a[1], _cap_b[0], _cap_b[1]) <= _cap_r + hw + 1e-4:
                        hit_all.add(u_id)
            _star_bridge(hit_all)
        else:
            for layer in p_layers:
                mhw = max_hw_by_layer.get(layer)
                if mhw is None:
                    continue
                hit_l: Set[int] = set()
                qp = pr + mhw + 0.02
                gx0 = int(math.floor((px_c - qp) * _INV_C_CELL))
                gx1 = int(math.floor((px_c + qp) * _INV_C_CELL))
                gy0 = int(math.floor((py_c - qp) * _INV_C_CELL))
                gy1 = int(math.floor((py_c + qp) * _INV_C_CELL))
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        for vid, px, py, hw in v_grid.get((layer, gx, gy), ()):
                            if vid in hit_l:
                                continue
                            if abs(px - px_c) > pr + hw + 0.02 or abs(py - py_c) > pr + hw + 0.02:
                                continue
                            if point_to_pad_distance(px, py, pad) <= hw + 1e-4:
                                hit_l.add(vid)
                sgx0 = int(math.floor((px_c - pr) * _INV_C_CELL))
                sgx1 = int(math.floor((px_c + pr) * _INV_C_CELL))
                sgy0 = int(math.floor((py_c - pr) * _INV_C_CELL))
                sgy1 = int(math.floor((py_c + pr) * _INV_C_CELL))
                seen_sub: Set[int] = set()
                cand_subs = []
                for gx in range(sgx0, sgx1 + 1):
                    for gy in range(sgy0, sgy1 + 1):
                        for _entry_s in sub_grid.get((layer, gx, gy), ()):
                            si_idx = _entry_s[0]
                            if si_idx not in seen_sub:
                                seen_sub.add(si_idx)
                                cand_subs.append(_entry_s)
                if len(cand_subs) > 1:
                    cand_subs.sort(key=lambda e: e[0])
                for si_idx, u_id, v_id, x0, y0, x1, y1, hw in cand_subs:
                    if u_id in hit_l or v_id in hit_l:
                        continue
                    if segment_pad_gap(x0, y0, x1, y1, pad) <= hw + 1e-4:
                        hit_l.add(u_id)
                _star_bridge(hit_l)

    n_v = len(root_to_v)
    if n_v == 0:
        return 0, 0
    par = list(range(n_v))

    def _find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    comps = n_v
    for u, v in edges:
        ru, rv = _find(u), _find(v)
        if ru != rv:
            par[ru] = rv
            comps -= 1

    cycle_rank = max(0, len(edges) - n_v + comps)
    return cycle_rank, comps

def net_cycle_rank(
    segs: Sequence[Segment],
    vias: Sequence,
    pads: Sequence,
    copper_layers: Sequence[str],
    tol: float = 0.05,
) -> int:
    """Exact physical cyclomatic rank (E - V + C) for a single net."""
    rank, _comps = _build_net_topology(segs, vias, pads, copper_layers, tol=tol)
    return rank


def copper_component_count(
    segs: Sequence[Segment],
    vias: Sequence,
    pads: Sequence,
    copper_layers: Sequence[str],
    tol: float = 0.05,
) -> int:
    """Exact connected-component count across ALL surviving copper of a net."""
    _rank, comps = _build_net_topology(segs, vias, pads, copper_layers, tol=tol)
    return comps


def generate_ujog_candidates(
    ptA: Tuple[float, float],
    ptB: Tuple[float, float],
    width: float,
    layer: str,
    net_id: int,
    pts_to_segs_fn: Callable,
    octolinear_bends_fn: Callable,
) -> List[List[Segment]]:
    """Build axis-aligned and general/diagonal octolinear U-jog detour candidates."""
    out: List[List[Segment]] = []
    dx = ptB[0] - ptA[0]
    dy = ptB[1] - ptA[1]
    span = math.hypot(dx, dy)
    if span < 0.3:
        return out

    if abs(dx) < 1e-4 or abs(dy) < 1e-4:
        for off in (0.4, -0.4, 0.8, -0.8, 1.2, -1.2, 1.8, -1.8):
            if abs(dy) < 1e-4 and abs(dx) > abs(off) * 2.1:
                sgn = 1.0 if dx > 0 else -1.0
                m1 = (round(ptA[0] + sgn * abs(off), 4), round(ptA[1] + off, 4))
                m2 = (round(ptB[0] - sgn * abs(off), 4), round(ptB[1] + off, 4))
                c = pts_to_segs_fn([ptA, m1, m2, ptB], width, layer, net_id)
                if c:
                    out.append(c)
            elif abs(dx) < 1e-4 and abs(dy) > abs(off) * 2.1:
                sgn = 1.0 if dy > 0 else -1.0
                m1 = (round(ptA[0] + off, 4), round(ptA[1] + sgn * abs(off), 4))
                m2 = (round(ptB[0] + off, 4), round(ptB[1] - sgn * abs(off), 4))
                c = pts_to_segs_fn([ptA, m1, m2, ptB], width, layer, net_id)
                if c:
                    out.append(c)
        return out

    if span >= 0.6:
        nx = -dy / span
        ny = dx / span
        mx0 = 0.5 * (ptA[0] + ptB[0])
        my0 = 0.5 * (ptA[1] + ptB[1])
        for off in (0.5, -0.5, 1.0, -1.0, 1.6, -1.6):
            if abs(off) > span * 0.75:
                continue
            mid = (round(mx0 + nx * off, 4), round(my0 + ny * off, 4))
            b1 = octolinear_bends_fn(ptA, mid)
            b2 = octolinear_bends_fn(mid, ptB)
            if b1 and b2:
                pts = [ptA] + b1[0] + [mid] + b2[0] + [ptB]
                c = pts_to_segs_fn(pts, width, layer, net_id)
                if c:
                    out.append(c)
    return out


def route_multiterminal_hop(
    anchor_pts: Sequence[Tuple[float, float]],
    L_src: str,
    L_dst: str,
    net_id: int,
    width: float,
    old_len: float,
    local_route_fn: Callable,
    octolinear_bends_fn: Callable,
    pts_to_segs_fn: Callable,
    clears_fn: Callable,
    src_poured: Optional[bool] = None,
    dst_poured: Optional[bool] = None,
) -> Optional[List[Segment]]:
    """Route a small 3-to-4-terminal hop onto L_dst via Prim MST + local A*."""
    n = len(anchor_pts)
    if n < 3 or n > 4 or old_len > 18.0:
        return None

    pts: List[Tuple[float, float]] = []
    for p in anchor_pts:
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.05 for q in pts):
            pts.append(p)
    if len(pts) < 2:
        return None

    in_tree = {0}
    mst_edges: List[Tuple[int, int, float]] = []
    while len(in_tree) < len(pts):
        best = None
        for u in in_tree:
            for v in range(len(pts)):
                if v in in_tree:
                    continue
                d = math.hypot(pts[u][0] - pts[v][0], pts[u][1] - pts[v][1])
                if best is None or d < best[2]:
                    best = (u, v, d)
        if best is None:
            return None
        in_tree.add(best[1])
        mst_edges.append(best)

    combined: List[Segment] = []
    for u, v, d in mst_edges:
        ptA, ptB = pts[u], pts[v]
        edge_segs = None
        for mids in octolinear_bends_fn(ptA, ptB):
            c = pts_to_segs_fn([ptA] + mids + [ptB], width, L_dst, net_id)
            if c and all(clears_fn(s.start_x, s.start_y, s.end_x, s.end_y, L_dst, net_id, s.width) for s in c):
                edge_segs = c
                break
        if edge_segs is None:
            edge_segs = local_route_fn(
                ptA, ptB, L_src, L_dst, net_id, width, max(d, old_len * 0.6),
                src_poured=src_poured, dst_poured=dst_poured,
            )
        if not edge_segs:
            return None
        combined.extend(edge_segs)
    return combined or None


def absorb_th_pad_via_leaves(
    pcb_data,
    *,
    scope_net_ids: Optional[Set[int]],
    zoned_nets: Set[int],
    skip_set: Set[int],
    copper_layers: List[str],
    allowed_set: Set[str],
    keep_input_copper: bool,
    routed_seg_ids: Set[int],
    routed_via_ids: Set[int],
    board_seg_to_wl: Dict[int, int],
    board_via_to_wl: Dict[int, int],
    removed_routed_seg_ids: Set[int],
    removed_routed_via_ids: Set[int],
    orig_segs_to_remove: List[Segment],
    orig_vias_to_remove: List,
    added_all: List[Segment],
    tol: float,
    locked_fn: Callable,
    clears_fn: Callable,
    same_net_clean_fn: Callable,
    cost_accepts_fn: Callable,
    segs_overlap_pour_fn: Callable,
    pt_in_pour_fn: Callable,
    pour_polys_by_layer: Dict,
    local_route_fn: Callable,
    octolinear_bends_fn: Callable,
    pts_to_segs_fn: Callable,
    soft_joint_pairs_fn: Callable,
    dangling_end_count_fn: Callable,
    via_support_ok_fn: Callable,
    invalidate_caches_fn: Callable,
    layer_width_fn: Optional[Callable] = None,
    max_passes: int = 3,
    max_chain_segs: int = 28,
    max_chain_len_mm: float = 60.0,
) -> Tuple[int, int, Set[int], float]:
    """Eliminate single-via leaf branches to plated TH pads on branched nets.

    Strictly forbids cutting into any destination pour polygon (Codex Finding #1)
    and honors caller `max_passes` budget (Codex Finding #8).
    """
    if max_passes <= 0:
        return 0, 0, set(), 0.0

    from geometry_utils import point_to_segment_distance
    from kicad_parser import pad_is_plated_through
    from check_drc import point_to_pad_distance
    from net_queries import expand_pad_layers
    from check_connected import check_net_connectivity
    from check_weird import via_support_parts

    hops_done = 0
    vias_done = 0
    nets_changed: Set[int] = set()
    saved_bcu_mm = 0.0

    segs_by_net: Dict[int, List[Segment]] = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)
    vias_by_net: Dict[int, List] = defaultdict(list)
    for v in pcb_data.vias:
        if scope_net_ids is None or v.net_id in scope_net_ids:
            vias_by_net[v.net_id].append(v)

    for net_id in sorted(vias_by_net):
        if net_id == 0 or net_id in zoned_nets or net_id in skip_set:
            continue
        net_vias = list(vias_by_net[net_id])
        net_segs = list(segs_by_net.get(net_id, []))
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        if not net_vias or not net_segs or len(net_pads) < 2:
            continue

        th_pads = [
            p for p in net_pads
            if getattr(p, "pad_type", "") != "np_thru_hole" and pad_is_plated_through(p)
        ]
        if not th_pads:
            continue
        th_pad_ids = {id(tp) for tp in th_pads}
        _abs_pad_ls = {
            id(p): set(expand_pad_layers(getattr(p, "layers", None) or (), copper_layers))
            for p in net_pads
            if getattr(p, "pad_type", "") != "np_thru_hole"
        }
        _abs_pad_rad = {
            id(p): _pad_conservative_radius(p)
            for p in net_pads
            if getattr(p, "pad_type", "") != "np_thru_hole"
        }

        for _attempt in range(min(len(net_vias), max_passes)):
            changed_this = False
            by_layer: Dict[str, List[Segment]] = defaultdict(list)
            _abs_use_grid = len(net_segs) > 24
            _abs_sgrid: Dict[Tuple[int, int], List[Tuple[int, Segment]]] = defaultdict(list)
            _abs_long_segs: List[Tuple[int, Segment]] = []
            _abs_max_hw = 0.0
            for _ord_a, s in enumerate(net_segs):
                by_layer[s.layer].append(s)
                if _abs_use_grid:
                    hw = (s.width or 0.0) * 0.5
                    if hw > _abs_max_hw:
                        _abs_max_hw = hw
                    sx0 = (s.start_x if s.start_x <= s.end_x else s.end_x) - hw
                    sx1 = (s.end_x if s.start_x <= s.end_x else s.start_x) + hw
                    sy0 = (s.start_y if s.start_y <= s.end_y else s.end_y) - hw
                    sy1 = (s.end_y if s.start_y <= s.end_y else s.start_y) + hw
                    gx0 = int(math.floor(sx0 * 0.5))
                    gx1 = int(math.floor(sx1 * 0.5))
                    gy0 = int(math.floor(sy0 * 0.5))
                    gy1 = int(math.floor(sy1 * 0.5))
                    if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                        _abs_long_segs.append((_ord_a, s))
                    else:
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                _abs_sgrid[(gx, gy)].append((_ord_a, s))

            for v in list(net_vias):
                if locked_fn(v) or (keep_input_copper and id(v) not in routed_via_ids):
                    continue
                vr = (getattr(v, "size", 0.6) or 0.6) / 2.0
                touched_layers: Set[str] = set()
                vx, vy = v.x, v.y
                if _abs_use_grid:
                    _qr = vr + _abs_max_hw + tol
                    _seen_s: Set[int] = set()
                    _cand_ord: List[Tuple[int, Segment]] = []
                    for gx in range(int(math.floor((vx - _qr) * 0.5)), int(math.floor((vx + _qr) * 0.5)) + 1):
                        for gy in range(int(math.floor((vy - _qr) * 0.5)), int(math.floor((vy + _qr) * 0.5)) + 1):
                            for _oa, s in _abs_sgrid.get((gx, gy), ()):
                                sid = id(s)
                                if sid not in _seen_s:
                                    _seen_s.add(sid)
                                    _cand_ord.append((_oa, s))
                    for _oa, s in _abs_long_segs:
                        sid = id(s)
                        if sid not in _seen_s:
                            _seen_s.add(sid)
                            _cand_ord.append((_oa, s))
                    _cand_ord.sort(key=lambda it: it[0])
                    _cand_segs = [s for _oa, s in _cand_ord]
                else:
                    _cand_segs = net_segs
                for s in _cand_segs:
                    r_sv = vr + (s.width or 0.0) * 0.5 + tol
                    if (vx < (s.start_x if s.start_x <= s.end_x else s.end_x) - r_sv
                            or vx > (s.end_x if s.start_x <= s.end_x else s.start_x) + r_sv
                            or vy < (s.start_y if s.start_y <= s.end_y else s.end_y) - r_sv
                            or vy > (s.end_y if s.start_y <= s.end_y else s.start_y) + r_sv):
                        continue
                    if point_to_segment_distance(vx, vy, s.start_x, s.start_y, s.end_x, s.end_y) <= r_sv:
                        touched_layers.add(s.layer)
                for p in net_pads:
                    pid_p = id(p)
                    if pid_p in th_pad_ids or pid_p not in _abs_pad_ls:
                        continue
                    pr_p = _abs_pad_rad.get(pid_p, 1.0) + vr + tol
                    if abs(vx - p.global_x) > pr_p or abs(vy - p.global_y) > pr_p:
                        continue
                    if point_to_pad_distance(vx, vy, p) <= vr + tol:
                        touched_layers.update(_abs_pad_ls[pid_p])
                if len(touched_layers) != 2:
                    continue
                la, lb = sorted(touched_layers)
                for L_src, L_dst in ((la, lb), (lb, la)):
                    if L_src not in allowed_set or L_dst not in allowed_set:
                        continue
                    l_segs = by_layer.get(L_src, [])
                    inc = [
                        s for s in l_segs
                        if point_to_segment_distance(
                            v.x, v.y, s.start_x, s.start_y, s.end_x, s.end_y
                        ) <= vr + (s.width or 0.0) / 2.0 + tol
                    ]
                    if len(inc) != 1:
                        continue
                    s0 = inc[0]
                    if getattr(s0, "graphic", False) or locked_fn(s0) or (
                        keep_input_copper and id(s0) not in routed_seg_ids
                    ):
                        continue
                    d_s = math.hypot(s0.start_x - v.x, s0.start_y - v.y)
                    d_e = math.hypot(s0.end_x - v.x, s0.end_y - v.y)
                    if min(d_s, d_e) > vr + (s0.width or 0.0) / 2.0 + tol:
                        continue
                    cur_pt = (s0.end_x, s0.end_y) if d_s <= d_e else (s0.start_x, s0.start_y)
                    chain = [s0]
                    chain_ids = {id(s0)}
                    chain_len = _seg_len(s0)
                    target_pad = None

                    while len(chain) <= max_chain_segs and chain_len <= max_chain_len_mm:
                        hit_th = None
                        chw = (chain[-1].width or 0.2) * 0.5 + tol
                        for tp in th_pads:
                            if L_dst not in _abs_pad_ls.get(id(tp), ()):
                                continue
                            pr_tp = _abs_pad_rad.get(id(tp), 1.0) + chw
                            if abs(cur_pt[0] - tp.global_x) > pr_tp or abs(cur_pt[1] - tp.global_y) > pr_tp:
                                continue
                            if point_to_pad_distance(cur_pt[0], cur_pt[1], tp) <= chw:
                                hit_th = tp
                                break
                        if hit_th is not None:
                            target_pad = hit_th
                            break
                        hit_other = False
                        for p in net_pads:
                            pid_p = id(p)
                            if pid_p in th_pad_ids:
                                continue
                            if L_src in _abs_pad_ls.get(pid_p, ()):
                                pr_p = _abs_pad_rad.get(pid_p, 1.0) + chw
                                if abs(cur_pt[0] - p.global_x) > pr_p or abs(cur_pt[1] - p.global_y) > pr_p:
                                    continue
                                if point_to_pad_distance(cur_pt[0], cur_pt[1], p) <= chw:
                                    hit_other = True
                                    break
                        if hit_other:
                            break
                        for ov in net_vias:
                            if ov is v:
                                continue
                            ovr = (getattr(ov, "size", 0.6) or 0.6) / 2.0
                            if math.hypot(cur_pt[0] - ov.x, cur_pt[1] - ov.y) <= ovr + tol:
                                hit_other = True
                                break
                        if hit_other:
                            break
                        nxt = []
                        for cs in l_segs:
                            if id(cs) in chain_ids:
                                continue
                            if (math.hypot(cs.start_x - cur_pt[0], cs.start_y - cur_pt[1]) <= tol
                                    or math.hypot(cs.end_x - cur_pt[0], cs.end_y - cur_pt[1]) <= tol):
                                nxt.append(cs)
                        if len(nxt) != 1:
                            break
                        ns = nxt[0]
                        if getattr(ns, "graphic", False) or locked_fn(ns) or (
                            keep_input_copper and id(ns) not in routed_seg_ids
                        ):
                            break
                        chain.append(ns)
                        chain_ids.add(id(ns))
                        chain_len += _seg_len(ns)
                        if math.hypot(ns.start_x - cur_pt[0], ns.start_y - cur_pt[1]) <= tol:
                            cur_pt = (ns.end_x, ns.end_y)
                        else:
                            cur_pt = (ns.start_x, ns.start_y)

                    if target_pad is None or chain_len > max_chain_len_mm:
                        continue

                    src_poured = segs_overlap_pour_fn(chain, L_src)
                    anc_in_dst_pour = (
                        bool(pour_polys_by_layer.get(L_dst))
                        and (pt_in_pour_fn(v.x, v.y, L_dst)
                             or pt_in_pour_fn(target_pad.global_x, target_pad.global_y, L_dst))
                    )
                    if anc_in_dst_pour:
                        continue
                    if not cost_accepts_fn(
                        L_src, L_dst, 0.0, chain_len, 1,
                        src_poured=src_poured, dst_poured=False,
                    ):
                        continue

                    dst_segs = by_layer.get(L_dst, [])
                    ptA = (v.x, v.y)
                    exact_hit = False
                    near_eps = []
                    for ds in dst_segs:
                        for ep in ((ds.start_x, ds.start_y), (ds.end_x, ds.end_y)):
                            d_ep = math.hypot(ep[0] - v.x, ep[1] - v.y)
                            if d_ep <= tol:
                                exact_hit = True
                            elif d_ep <= vr + (ds.width or 0.0) / 2.0 + tol:
                                near_eps.append((d_ep, ep))
                    if not exact_hit and near_eps:
                        near_eps.sort(key=lambda t: t[0])
                        ptA = near_eps[0][1]
                    ptB = (target_pad.global_x, target_pad.global_y)
                    max_w = max((s.width for s in chain), default=0.2)
                    if layer_width_fn is not None:
                        _rw = layer_width_fn(net_id, L_dst, max_w)
                        if _rw is None or _rw <= 0.0:
                            continue
                        max_w = float(_rw)

                    cands: List[List[Segment]] = []
                    for mids in octolinear_bends_fn(ptA, ptB):
                        c = pts_to_segs_fn([ptA] + mids + [ptB], max_w, L_dst, net_id)
                        if c:
                            cands.append(c)
                    cands.extend(generate_ujog_candidates(
                        ptA, ptB, max_w, L_dst, net_id, pts_to_segs_fn, octolinear_bends_fn,
                    ))
                    cands.sort(key=lambda c: (sum(_seg_len(x) for x in c), len(c)))

                    base_conn = None
                    base_soft = None
                    base_dangles = None
                    base_sup = None
                    base_cyc = None
                    base_cu_comps = None
                    anchor_pts = [ptA, ptB]

                    def _accept(cand: List[Segment]) -> bool:
                        nonlocal base_conn, base_soft, base_dangles, base_sup, base_cyc, base_cu_comps
                        cand_len = sum(_seg_len(x) for x in cand)
                        # Strictly never cut into a destination pour (Codex Finding #1)
                        if segs_overlap_pour_fn(cand, L_dst):
                            return False
                        if not cost_accepts_fn(
                            L_src, L_dst, cand_len, chain_len, 1,
                            src_poured=src_poured, dst_poured=False,
                        ):
                            return False
                        if not all(clears_fn(x.start_x, x.start_y, x.end_x, x.end_y,
                                             x.layer, net_id, x.width) for x in cand):
                            return False
                        if not same_net_clean_fn(cand, dst_segs, anchor_pts):
                            return False
                        if base_conn is None:
                            base_conn = check_net_connectivity(
                                net_id, net_segs, net_vias, net_pads, unflashed_hole_only=True)
                            if base_conn.get("connected") is False:
                                return False
                            base_soft = soft_joint_pairs_fn(net_segs, net_vias, net_pads)
                            base_dangles = dangling_end_count_fn(net_segs, net_vias, net_pads)
                            base_cyc, base_cu_comps = _build_net_topology(
                                net_segs, net_vias, net_pads, copper_layers, tol)
                            _other_vias = [vv for vv in net_vias if vv is not v]
                            base_sup = _safe_via_support_counts(
                                _other_vias, net_segs, net_pads, copper_layers, via_support_parts
                            )

                        trial_segs = [s for s in net_segs if id(s) not in chain_ids] + cand
                        trial_vias = [vv for vv in net_vias if vv is not v]
                        after_conn = check_net_connectivity(
                            net_id, trial_segs, trial_vias, net_pads, unflashed_hole_only=True)
                        if not (after_conn.get("connected")
                                and (after_conn.get("num_components") or 1) <= (base_conn.get("num_components") or 1)
                                and len(after_conn.get("disconnected_pads") or []) <= len(base_conn.get("disconnected_pads") or [])):
                            return False
                        if soft_joint_pairs_fn(trial_segs, trial_vias, net_pads) - base_soft:
                            return False
                        if dangling_end_count_fn(trial_segs, trial_vias, net_pads) > base_dangles:
                            return False
                        if not via_support_ok_fn(trial_segs, trial_vias, net_pads, base_sup):
                            return False
                        after_cyc, after_cu_comps = _build_net_topology(
                            trial_segs, trial_vias, net_pads, copper_layers, tol)
                        if after_cyc > base_cyc or after_cu_comps > base_cu_comps:
                            return False
                        return True

                    chosen = None
                    for cand in cands:
                        if _accept(cand):
                            chosen = cand
                            break
                        if base_conn is not None and base_conn.get("connected") is False:
                            break
                    if chosen is None and not (base_conn is not None and base_conn.get("connected") is False):
                        astar = local_route_fn(
                            ptA, ptB, L_src, L_dst, net_id, max_w, chain_len,
                            src_poured=src_poured, dst_poured=False,
                        )
                        if astar and _accept(astar):
                            chosen = astar

                    if chosen is not None:
                        for s in chain:
                            if id(s) in routed_seg_ids:
                                removed_routed_seg_ids.add(id(s))
                                _wl = board_seg_to_wl.get(id(s))
                                if _wl is not None:
                                    removed_routed_seg_ids.add(_wl)
                            else:
                                orig_segs_to_remove.append(s)
                        if id(v) in routed_via_ids:
                            removed_routed_via_ids.add(id(v))
                            _wlv = board_via_to_wl.get(id(v))
                            if _wlv is not None:
                                removed_routed_via_ids.add(_wlv)
                        else:
                            orig_vias_to_remove.append(v)
                        for ns in chosen:
                            routed_seg_ids.add(id(ns))
                            board_seg_to_wl[id(ns)] = id(ns)
                        added_all.extend(chosen)

                        pcb_data.segments = [s for s in pcb_data.segments if id(s) not in chain_ids]
                        pcb_data.segments.extend(chosen)
                        pcb_data.vias = [vv for vv in pcb_data.vias if vv is not v]
                        invalidate_caches_fn()

                        net_segs = [s for s in net_segs if id(s) not in chain_ids] + chosen
                        net_vias = [vv for vv in net_vias if vv is not v]
                        hops_done += 1
                        vias_done += 1
                        nets_changed.add(net_id)
                        if L_src == "B.Cu":
                            saved_bcu_mm += chain_len
                        elif L_dst == "B.Cu":
                            saved_bcu_mm -= sum(_seg_len(x) for x in chosen)
                        changed_this = True
                        break
                if changed_this:
                    break
            if not changed_this:
                break

    return hops_done, vias_done, nets_changed, saved_bcu_mm


def consolidate_close_same_net_vias(
    pcb_data,
    *,
    scope_net_ids: Optional[Set[int]],
    zoned_nets: Set[int],
    skip_set: Set[int],
    copper_layers: List[str],
    allowed_set: Set[str],
    keep_input_copper: bool,
    routed_seg_ids: Set[int],
    routed_via_ids: Set[int],
    board_seg_to_wl: Dict[int, int],
    board_via_to_wl: Dict[int, int],
    removed_routed_seg_ids: Set[int],
    removed_routed_via_ids: Set[int],
    orig_segs_to_remove: List[Segment],
    orig_vias_to_remove: List,
    added_all: List[Segment],
    tol: float,
    locked_fn: Callable,
    clears_fn: Callable,
    same_net_clean_fn: Callable,
    segs_overlap_pour_fn: Callable,
    local_route_fn: Callable,
    octolinear_bends_fn: Callable,
    pts_to_segs_fn: Callable,
    soft_joint_pairs_fn: Callable,
    dangling_end_count_fn: Callable,
    via_support_ok_fn: Callable,
    invalidate_caches_fn: Callable,
    layer_cost_map: Optional[Dict[str, float]] = None,
    pour_polys_by_layer: Optional[Dict] = None,
    layer_width_fn: Optional[Callable] = None,
    via_cost_mm: float = 22.5,
    max_passes: int = 3,
    max_pair_dist_mm: float = 7.5,
) -> Tuple[int, int, Set[int], float]:
    """Safely consolidate pairs of close same-net vias (<= max_pair_dist_mm).

    Enforces:
      - Full copper-component preservation (never isolates padless rings/branches;
        Codex Finding #2).
      - Layer-cost discipline: never shifts 1-via copper onto a higher-cost layer
        and checks full weighted cost delta (Codex Finding #7).
      - Caller `max_passes` budget (Codex Finding #8).
      - Accurate `saved_bcu_mm` return value.
    """
    if max_passes <= 0:
        return 0, 0, set(), 0.0

    from geometry_utils import point_to_segment_distance
    from kicad_parser import pad_is_plated_through
    from check_drc import point_to_pad_distance
    from net_queries import expand_pad_layers
    from check_connected import check_net_connectivity
    from check_weird import via_support_parts

    lc_map = layer_cost_map or {}
    _con_th_2l = _is_th_rich_unpoured_2l(pcb_data, copper_layers, pour_polys_by_layer or {}, lc_map)
    merges_done = 0
    vias_done = 0
    nets_changed: Set[int] = set()
    saved_bcu_mm = 0.0

    segs_by_net: Dict[int, List[Segment]] = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)
    vias_by_net: Dict[int, List] = defaultdict(list)
    for v in pcb_data.vias:
        if scope_net_ids is None or v.net_id in scope_net_ids:
            vias_by_net[v.net_id].append(v)

    for net_id in sorted(vias_by_net):
        if net_id == 0 or net_id in zoned_nets or net_id in skip_set:
            continue
        net_vias = list(vias_by_net[net_id])
        if len(net_vias) < 2:
            continue
        net_segs = list(segs_by_net.get(net_id, []))
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        if not net_segs or len(net_pads) < 2:
            continue
        _con_pad_ls = {
            id(p): set(expand_pad_layers(getattr(p, "layers", None) or (), copper_layers))
            for p in net_pads
            if getattr(p, "pad_type", "") != "np_thru_hole"
        }
        _con_smd_pads = [
            p for p in net_pads
            if getattr(p, "pad_type", "") != "np_thru_hole" and not pad_is_plated_through(p)
        ]
        _con_pad_rad = {id(p): _pad_conservative_radius(p) for p in _con_smd_pads}

        for _round in range(min(len(net_vias), max_passes)):
            changed_this = False
            by_layer: Dict[str, List[Segment]] = defaultdict(list)
            for s in net_segs:
                by_layer[s.layer].append(s)

            from geometry_utils import via_copper_layers as _via_cu_layers
            _via_span_map = {
                id(v): set(_via_cu_layers(v, copper_layers))
                for v in net_vias
            }
            _con_use_sgrid = len(net_segs) > 24
            _con_sgrid: Dict[Tuple[int, int], List[Segment]] = defaultdict(list)
            _con_long_segs: List[Segment] = []
            _con_max_hw = 0.0
            if _con_use_sgrid:
                for s in net_segs:
                    hw = (s.width or 0.0) * 0.5
                    if hw > _con_max_hw:
                        _con_max_hw = hw
                    sx0 = (s.start_x if s.start_x <= s.end_x else s.end_x) - hw
                    sx1 = (s.end_x if s.start_x <= s.end_x else s.start_x) + hw
                    sy0 = (s.start_y if s.start_y <= s.end_y else s.end_y) - hw
                    sy1 = (s.end_y if s.start_y <= s.end_y else s.start_y) + hw
                    gx0 = int(math.floor(sx0 * 0.5))
                    gx1 = int(math.floor(sx1 * 0.5))
                    gy0 = int(math.floor(sy0 * 0.5))
                    gy1 = int(math.floor(sy1 * 0.5))
                    if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                        _con_long_segs.append(s)
                    else:
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                _con_sgrid[(gx, gy)].append(s)

            via_layers: Dict[int, Tuple[str, ...]] = {}
            via_widths: Dict[Tuple[int, str], float] = {}
            for v in net_vias:
                vr = (getattr(v, "size", 0.6) or 0.6) / 2.0
                vspan = _via_span_map[id(v)]
                ls: Set[str] = set()
                vx, vy = v.x, v.y
                if _con_use_sgrid:
                    _qr = vr + _con_max_hw + tol
                    _seen_cs: Set[int] = set()
                    _cand_cs = []
                    for gx in range(int(math.floor((vx - _qr) * 0.5)), int(math.floor((vx + _qr) * 0.5)) + 1):
                        for gy in range(int(math.floor((vy - _qr) * 0.5)), int(math.floor((vy + _qr) * 0.5)) + 1):
                            for s in _con_sgrid.get((gx, gy), ()):
                                sid = id(s)
                                if sid not in _seen_cs:
                                    _seen_cs.add(sid)
                                    _cand_cs.append(s)
                    for s in _con_long_segs:
                        sid = id(s)
                        if sid not in _seen_cs:
                            _seen_cs.add(sid)
                            _cand_cs.append(s)
                else:
                    _cand_cs = net_segs
                for s in _cand_cs:
                    if s.layer not in vspan:
                        continue
                    r_sv = vr + (s.width or 0.0) * 0.5 + tol
                    if (vx < (s.start_x if s.start_x <= s.end_x else s.end_x) - r_sv
                            or vx > (s.end_x if s.start_x <= s.end_x else s.start_x) + r_sv
                            or vy < (s.start_y if s.start_y <= s.end_y else s.end_y) - r_sv
                            or vy > (s.end_y if s.start_y <= s.end_y else s.start_y) + r_sv):
                        continue
                    if point_to_segment_distance(vx, vy, s.start_x, s.start_y, s.end_x, s.end_y) <= r_sv:
                        ls.add(s.layer)
                        key = (id(v), s.layer)
                        via_widths[key] = max(via_widths.get(key, 0.0), s.width or 0.2)
                for p in _con_smd_pads:
                    pr_p = _con_pad_rad.get(id(p), 1.0) + vr + tol
                    if abs(vx - p.global_x) > pr_p or abs(vy - p.global_y) > pr_p:
                        continue
                    if point_to_pad_distance(vx, vy, p) <= vr + tol:
                        ls.update(_con_pad_ls.get(id(p), ()) & vspan)
                via_layers[id(v)] = tuple(sorted(ls))

            # Spatial radius query for candidate via pairs (replaces V*(V-1)/2 scan, preserving exact (dist, i, j) order)
            _elig_vias = []
            for i, va in enumerate(net_vias):
                la = via_layers.get(id(va), ())
                if len(la) >= 2 and not any(L not in allowed_set for L in la):
                    _elig_vias.append((i, va, la))
            _pairs_idx: List[Tuple[float, int, int, object, object]] = []
            if len(_elig_vias) > 16 and max_pair_dist_mm > 0.0:
                _vcell = max(max_pair_dist_mm, 1.0)
                _inv_vc = 1.0 / _vcell
                _vgrid_c: Dict[Tuple[int, int], List[Tuple[int, object, Tuple[str, ...]]]] = defaultdict(list)
                for item in _elig_vias:
                    va = item[1]
                    _vgrid_c[(int(math.floor(va.x * _inv_vc)), int(math.floor(va.y * _inv_vc)))].append(item)
                for i, va, la in _elig_vias:
                    cx = int(math.floor(va.x * _inv_vc))
                    cy = int(math.floor(va.y * _inv_vc))
                    # +/-2 cell neighborhood prevents floating-point reciprocal floor
                    # drift from skipping inclusive-limit pairs (d == max_pair_dist_mm).
                    for dx in (-2, -1, 0, 1, 2):
                        for dy in (-2, -1, 0, 1, 2):
                            for j, vb, lb in _vgrid_c.get((cx + dx, cy + dy), ()):
                                if j <= i:
                                    continue
                                if abs(va.x - vb.x) > max_pair_dist_mm or abs(va.y - vb.y) > max_pair_dist_mm:
                                    continue
                                same_exact = (la == lb and len(la) == 2)
                                _union_ab = set(la) | set(lb)
                                cross_ok = (
                                    not same_exact
                                    and len(set(la) & set(lb)) >= 1
                                    and len(_union_ab) <= 3
                                    and (_union_ab.issubset(_via_span_map[id(va)])
                                         or _union_ab.issubset(_via_span_map[id(vb)]))
                                )
                                if not (same_exact or cross_ok):
                                    continue
                                d = math.hypot(va.x - vb.x, va.y - vb.y)
                                if 0.05 < d <= max_pair_dist_mm:
                                    _pairs_idx.append((d, i, j, va, vb))
            else:
                for ei in range(len(_elig_vias)):
                    i, va, la = _elig_vias[ei]
                    for ej in range(ei + 1, len(_elig_vias)):
                        j, vb, lb = _elig_vias[ej]
                        same_exact = (la == lb and len(la) == 2)
                        _union_ab = set(la) | set(lb)
                        cross_ok = (
                            not same_exact
                            and len(set(la) & set(lb)) >= 1
                            and len(_union_ab) <= 3
                            and (_union_ab.issubset(_via_span_map[id(va)])
                                 or _union_ab.issubset(_via_span_map[id(vb)]))
                        )
                        if not (same_exact or cross_ok):
                            continue
                        d = math.hypot(va.x - vb.x, va.y - vb.y)
                        if 0.05 < d <= max_pair_dist_mm:
                            _pairs_idx.append((d, i, j, va, vb))
            _pairs_idx.sort(key=lambda t: (t[0], t[1], t[2]))
            pairs: List[Tuple[float, object, object]] = [(d, va, vb) for d, _i, _j, va, vb in _pairs_idx]

            base_conn = None
            base_soft = None
            base_dangles = None
            base_cyc = None
            base_cu_comps = None
            base_sup_round: Dict[int, int] = {}
            _con_base_graph = None
            _con_seg_idx_map: Dict[int, int] = {}
            _con_via_idx_map: Dict[int, int] = {}
            _con_cu_layer_refs: Dict[str, int] = {}
            _con_removal_memo: Dict[Tuple[int, frozenset], bool] = {}
            _con_bare_drop_conn: Dict[int, bool] = {}
            from check_connected import analyze_conn_excluding as _con_analyze_excl
            for d_pair, va, vb in pairs:
                drop_order = []
                for v_drop, v_keep in ((vb, va), (va, vb)):
                    if locked_fn(v_drop) or (keep_input_copper and id(v_drop) not in routed_via_ids):
                        continue
                    # Surviving via must physically span all layers contacted by both vias
                    if not (set(via_layers[id(v_drop)]) | set(via_layers[id(v_keep)])).issubset(_via_span_map[id(v_keep)]):
                        continue
                    drop_order.append((v_drop, v_keep))
                if not drop_order:
                    continue

                if base_conn is None:
                    base_conn = check_net_connectivity(
                        net_id, net_segs, net_vias, net_pads,
                        unflashed_hole_only=True, return_graph=True)
                    if base_conn.get("connected") is False:
                        break
                    _bg = base_conn.get("graph")
                    if _bg and _bg.get("complete_edges") and _bg.get("via_point_ids") is not None:
                        _con_base_graph = _bg
                        _con_seg_idx_map = {id(_s_i): _idx_i for _idx_i, _s_i in enumerate(net_segs)}
                        _con_via_idx_map = {id(_v_i): _idx_i for _idx_i, _v_i in enumerate(net_vias)}
                        _con_cu_layer_refs = defaultdict(int)
                        for _s_i in net_segs:
                            if _s_i.layer.endswith(".Cu"):
                                _con_cu_layer_refs[_s_i.layer] += 1
                        for _v_i in net_vias:
                            for _vl_i in (getattr(_v_i, "layers", None) or ()):
                                if _vl_i.endswith(".Cu"):
                                    _con_cu_layer_refs[_vl_i] += 1
                        for _p_i in net_pads:
                            for _pl_i in (getattr(_p_i, "layers", None) or ()):
                                if _pl_i.endswith(".Cu") and not _pl_i.startswith("*"):
                                    _con_cu_layer_refs[_pl_i] += 1
                    base_soft = soft_joint_pairs_fn(net_segs, net_vias, net_pads)
                    base_dangles = dangling_end_count_fn(net_segs, net_vias, net_pads)
                    base_cyc, base_cu_comps = _build_net_topology(
                        net_segs, net_vias, net_pads, copper_layers, tol)
                    from check_weird import via_support_parts_batch as _vsp_batch_vr
                    base_sup_round = {
                        id(_vv_r): len(set(_fx_r) | set(_bs_r.values()))
                        for _vv_r, (_, _fx_r, _bs_r) in zip(
                            net_vias, _vsp_batch_vr(net_vias, net_segs, net_pads, [], copper_layers)
                        )
                    }

                _layers_union = sorted(set(via_layers[id(va)]) | set(via_layers[id(vb)]))
                c_min_ab = min(float(lc_map.get(L, 1.0)) for L in _layers_union)
                _pours = pour_polys_by_layer or {}
                _pair_bridge_cache: Dict[Tuple[str, int, int], Optional[List[Segment]]] = {}

                for v_drop, v_keep in drop_order:
                    trial_vias = [vv for vv in net_vias if vv is not v_drop]
                    base_sup = {id(vv): base_sup_round.get(id(vv), 0) for vv in trial_vias}

                    def _bridge_on_layer(L: str) -> Optional[List[Segment]]:
                        _pck = (L, id(v_drop), id(v_keep))
                        if _pck in _pair_bridge_cache:
                            return _pair_bridge_cache[_pck]
                        ptA = (v_drop.x, v_drop.y)
                        ptB = (v_keep.x, v_keep.y)
                        w = max(
                            via_widths.get((id(v_drop), L), 0.2),
                            via_widths.get((id(v_keep), L), 0.2),
                        )
                        if layer_width_fn is not None:
                            _rw = layer_width_fn(net_id, L, w)
                            if _rw is None or _rw <= 0.0:
                                _pair_bridge_cache[_pck] = None
                                return None
                            w = float(_rw)
                        l_segs = by_layer.get(L, [])
                        cands_l: List[List[Segment]] = []
                        for mids in octolinear_bends_fn(ptA, ptB):
                            c = pts_to_segs_fn([ptA] + mids + [ptB], w, L, net_id)
                            if c:
                                cands_l.append(c)
                        cands_l.sort(key=lambda c: (sum(_seg_len(x) for x in c), len(c)))
                        for c in cands_l:
                            if sum(_seg_len(x) for x in c) > max_pair_dist_mm * 1.45 + 0.8:
                                continue
                            if segs_overlap_pour_fn(c, L):
                                continue
                            if (all(clears_fn(x.start_x, x.start_y, x.end_x, x.end_y, L, net_id, x.width) for x in c)
                                    and same_net_clean_fn(c, l_segs, [ptA, ptB])):
                                _pair_bridge_cache[_pck] = c
                                return c
                        astar = local_route_fn(ptA, ptB, L, L, net_id, w, d_pair)
                        if astar and sum(_seg_len(x) for x in astar) <= max_pair_dist_mm * 1.45 + 0.8:
                            if not segs_overlap_pour_fn(astar, L):
                                if (all(clears_fn(x.start_x, x.start_y, x.end_x, x.end_y, L, net_id, x.width) for x in astar)
                                        and same_net_clean_fn(astar, l_segs, [ptA, ptB])):
                                    _pair_bridge_cache[_pck] = astar
                                    return astar
                        _pair_bridge_cache[_pck] = None
                        return None

                    def _removable_direct_link(L: str) -> List[Segment]:
                        vr_d = (getattr(v_drop, "size", 0.6) or 0.6) / 2.0
                        vr_k = (getattr(v_keep, "size", 0.6) or 0.6) / 2.0
                        l_segs = by_layer.get(L, [])
                        _vx_d, _vy_d = v_drop.x, v_drop.y
                        inc_d = []
                        for s in l_segs:
                            _r_d = vr_d + (s.width or 0.0) * 0.5 + tol
                            if (_vx_d < (s.start_x if s.start_x < s.end_x else s.end_x) - _r_d
                                    or _vx_d > (s.end_x if s.start_x < s.end_x else s.start_x) + _r_d
                                    or _vy_d < (s.start_y if s.start_y < s.end_y else s.end_y) - _r_d
                                    or _vy_d > (s.end_y if s.start_y < s.end_y else s.start_y) + _r_d):
                                continue
                            if point_to_segment_distance(
                                _vx_d, _vy_d, s.start_x, s.start_y, s.end_x, s.end_y
                            ) <= _r_d:
                                inc_d.append(s)
                                if len(inc_d) > 1:
                                    return []
                        if len(inc_d) != 1:
                            return []
                        s0 = inc_d[0]
                        if getattr(s0, "graphic", False) or locked_fn(s0) or (
                            keep_input_copper and id(s0) not in routed_seg_ids
                        ):
                            return []
                        if point_to_segment_distance(
                            v_keep.x, v_keep.y, s0.start_x, s0.start_y, s0.end_x, s0.end_y
                        ) <= vr_k + (s0.width or 0.0) / 2.0 + tol:
                            return [s0]
                        # Walk a degree-2 non-branching multi-segment link (up to 10 segs, Codex #2)
                        ds = math.hypot(s0.start_x - v_drop.x, s0.start_y - v_drop.y)
                        de = math.hypot(s0.end_x - v_drop.x, s0.end_y - v_drop.y)
                        if min(ds, de) > vr_d + (s0.width or 0.0) / 2.0 + tol + 0.05:
                            return []
                        cur_pt = (s0.end_x, s0.end_y) if ds <= de else (s0.start_x, s0.start_y)
                        chain = [s0]
                        chain_ids = {id(s0)}
                        for _step in range(9):
                            # Abort if interior touches any same-net pad or another via
                            hw_c = (chain[-1].width or 0.0) / 2.0
                            _cpx, _cpy = cur_pt
                            _pm_c = hw_c + tol
                            for p in net_pads:
                                if L not in _con_pad_ls.get(id(p), ()):
                                    continue
                                _pr_c = _pad_conservative_radius(p) + _pm_c
                                if abs(_cpx - p.global_x) > _pr_c or abs(_cpy - p.global_y) > _pr_c:
                                    continue
                                if point_to_pad_distance(_cpx, _cpy, p) <= _pm_c:
                                    return []
                            for ov in net_vias:
                                if ov is v_drop or ov is v_keep or L not in _via_span_map.get(id(ov), ()):
                                    continue
                                _ovr_c = (getattr(ov, "size", 0.6) or 0.6) * 0.5 + _pm_c
                                if abs(_cpx - ov.x) <= _ovr_c and abs(_cpy - ov.y) <= _ovr_c and math.hypot(_cpx - ov.x, _cpy - ov.y) <= _ovr_c:
                                    return []
                            nxt = []
                            for cs in l_segs:
                                if id(cs) in chain_ids:
                                    continue
                                if ((abs(cs.start_x - _cpx) <= tol and abs(cs.start_y - _cpy) <= tol
                                     and math.hypot(cs.start_x - _cpx, cs.start_y - _cpy) <= tol)
                                        or (abs(cs.end_x - _cpx) <= tol and abs(cs.end_y - _cpy) <= tol
                                            and math.hypot(cs.end_x - _cpx, cs.end_y - _cpy) <= tol)):
                                    nxt.append(cs)
                                    if len(nxt) > 1:
                                        return []
                            if len(nxt) != 1:
                                return []
                            ns = nxt[0]
                            if getattr(ns, "graphic", False) or locked_fn(ns) or (
                                keep_input_copper and id(ns) not in routed_seg_ids
                            ):
                                return []
                            chain.append(ns)
                            chain_ids.add(id(ns))
                            if point_to_segment_distance(
                                v_keep.x, v_keep.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y
                            ) <= vr_k + (ns.width or 0.0) / 2.0 + tol:
                                return chain
                            if math.hypot(ns.start_x - cur_pt[0], ns.start_y - cur_pt[1]) <= tol:
                                cur_pt = (ns.end_x, ns.end_y)
                            else:
                                cur_pt = (ns.start_x, ns.start_y)
                        return []

                    def _cost_gate_trial(extra_segs: List[Segment], drop_segs: Sequence[Segment]) -> bool:
                        """Respect one-via higher-cost veto and weighted net cost (Codex Finding #7)."""
                        if not extra_segs:
                            return True
                        net_len_by_l: Dict[str, float] = defaultdict(float)
                        w_delta = 0.0
                        for s in extra_segs:
                            le = _seg_len(s)
                            net_len_by_l[s.layer] += le
                            w_delta += le * float(lc_map.get(s.layer, 1.0))
                        for s in drop_segs:
                            le = _seg_len(s)
                            net_len_by_l[s.layer] -= le
                            w_delta -= le * float(lc_map.get(s.layer, 1.0))
                        # Strictly veto higher-cost layers except on TH-rich unpoured 2L boards
                        # with mild default B.Cu cost (<= 3.5x), preserving Codex R1 #2/#7 invariants.
                        _th_2l = _con_th_2l
                        for L, delta_l in net_len_by_l.items():
                            c_L = float(lc_map.get(L, 1.0))
                            if delta_l > 1e-4 and c_L > c_min_ab + 1e-9:
                                if not (_th_2l and L == "B.Cu" and c_L <= 3.5 + 1e-9 and not _pours.get(L)):
                                    return False
                        # On 2L boards WITH a B.Cu pour, never shift F.Cu->B.Cu
                        if len(copper_layers) == 2 and _pours.get("B.Cu") and net_len_by_l.get("B.Cu", 0.0) > 1e-4:
                            return False
                        # Must be strictly net-cheaper against the 1 saved via
                        if w_delta > max(0.0, via_cost_mm) * 0.80 + 1e-6:
                            return False
                        return True

                    def _test_trial(extra_segs: List[Segment], drop_segs: Sequence[Segment] = ()) -> bool:
                        _is_removal_only = not extra_segs
                        _rem_key = None
                        if _is_removal_only:
                            _rem_key = (id(v_drop), frozenset(id(s) for s in drop_segs))
                            _cached_res = _con_removal_memo.get(_rem_key)
                            if _cached_res is not None:
                                return _cached_res
                            # Dropping extra segments without adding any copper can never
                            # restore pad connectivity if dropping v_drop alone broke it.
                            if drop_segs and _con_bare_drop_conn.get(id(v_drop)) is False:
                                _con_removal_memo[_rem_key] = False
                                return False
                        if not _cost_gate_trial(extra_segs, drop_segs):
                            if _rem_key is not None:
                                _con_removal_memo[_rem_key] = False
                            return False
                        drop_ids = {id(s) for s in drop_segs}
                        trial_segs = None
                        after_conn = None
                        if _is_removal_only and _con_base_graph is not None and id(v_drop) in _con_via_idx_map:
                            # Exact layer-set preservation check for analyze_conn_excluding:
                            # removing v_drop and drop_segs must not empty any copper layer.
                            _drop_l_cnt: Dict[str, int] = defaultdict(int)
                            for _vl_d in (getattr(v_drop, "layers", None) or ()):
                                if _vl_d.endswith(".Cu"):
                                    _drop_l_cnt[_vl_d] += 1
                            _all_s_mapped = True
                            _excl_s_idx = []
                            for _ds_i in drop_segs:
                                _si = _con_seg_idx_map.get(id(_ds_i))
                                if _si is None:
                                    _all_s_mapped = False
                                    break
                                _excl_s_idx.append(_si)
                                if _ds_i.layer.endswith(".Cu"):
                                    _drop_l_cnt[_ds_i.layer] += 1
                            if _all_s_mapped and all(
                                _con_cu_layer_refs.get(_l_k, 0) > _l_c
                                for _l_k, _l_c in _drop_l_cnt.items()
                            ):
                                after_conn = _con_analyze_excl(
                                    _con_base_graph,
                                    excluded_seg_indices=_excl_s_idx,
                                    excluded_via_indices=(_con_via_idx_map[id(v_drop)],),
                                )
                        if after_conn is None:
                            trial_segs = [s for s in net_segs if id(s) not in drop_ids] + extra_segs
                            after_conn = check_net_connectivity(
                                net_id, trial_segs, trial_vias, net_pads, unflashed_hole_only=True)
                        _conn_ok = bool(
                            after_conn.get("connected")
                            and (after_conn.get("num_components") or 1) <= (base_conn.get("num_components") or 1)
                            and len(after_conn.get("disconnected_pads") or []) <= len(base_conn.get("disconnected_pads") or [])
                        )
                        if _is_removal_only and not drop_segs:
                            _con_bare_drop_conn[id(v_drop)] = _conn_ok
                        if not _conn_ok:
                            if _rem_key is not None:
                                _con_removal_memo[_rem_key] = False
                            return False
                        if trial_segs is None:
                            trial_segs = [s for s in net_segs if id(s) not in drop_ids]
                        if soft_joint_pairs_fn(trial_segs, trial_vias, net_pads) - base_soft:
                            if _rem_key is not None:
                                _con_removal_memo[_rem_key] = False
                            return False
                        if dangling_end_count_fn(trial_segs, trial_vias, net_pads) > base_dangles:
                            if _rem_key is not None:
                                _con_removal_memo[_rem_key] = False
                            return False
                        if not via_support_ok_fn(trial_segs, trial_vias, net_pads, base_sup):
                            if _rem_key is not None:
                                _con_removal_memo[_rem_key] = False
                            return False
                        after_cyc, after_cu_comps = _build_net_topology(
                            trial_segs, trial_vias, net_pads, copper_layers, tol)
                        # Never increase cycle rank AND never disconnect retained copper
                        # (including padless branches / closed loops -- Codex Finding #2).
                        if after_cyc > base_cyc or after_cu_comps > base_cu_comps:
                            if _rem_key is not None:
                                _con_removal_memo[_rem_key] = False
                            return False
                        if _rem_key is not None:
                            _con_removal_memo[_rem_key] = True
                        return True

                    chosen_extra: Optional[List[Segment]] = None
                    chosen_drop: List[Segment] = []
                    drop_layers = sorted(
                        via_layers[id(v_drop)],
                        key=lambda L: (float(lc_map.get(L, 1.0)), L),
                    )
                    if _test_trial([]):
                        chosen_extra = []
                    else:
                        # Lazily compute direct links per layer and skip removal-only link
                        # trials whenever dropping v_drop alone already broke pad connectivity.
                        _links_cache: Dict[str, List[Segment]] = {}
                        def _get_link(L_q: str) -> List[Segment]:
                            res_l = _links_cache.get(L_q)
                            if res_l is None:
                                res_l = _removable_direct_link(L_q)
                                _links_cache[L_q] = res_l
                            return res_l

                        if _con_bare_drop_conn.get(id(v_drop)) is not False:
                            for L in drop_layers:
                                _lnk = _get_link(L)
                                if _lnk and _test_trial([], _lnk):
                                    chosen_extra, chosen_drop = [], _lnk
                                    break
                        if chosen_extra is None:
                            bridges: Dict[str, Optional[List[Segment]]] = {}
                            # Try single-layer bridges (cheapest layer first), skipping
                            # layers statically vetoed by _cost_gate_trial before running 2D A*.
                            for L in drop_layers:
                                _c_L_pre = float(lc_map.get(L, 1.0))
                                if _c_L_pre > c_min_ab + 1e-9 and not (_con_th_2l and L == "B.Cu" and _c_L_pre <= 3.5 + 1e-9 and not _pours.get(L)):
                                    bridges[L] = None
                                    continue
                                if len(copper_layers) == 2 and _pours.get("B.Cu") and L == "B.Cu":
                                    bridges[L] = None
                                    continue
                                br = _bridge_on_layer(L)
                                bridges[L] = br
                                if br is None:
                                    continue
                                if _test_trial(br):
                                    chosen_extra = br
                                    break
                                for L2 in drop_layers:
                                    if L2 != L:
                                        _lnk2 = _get_link(L2)
                                        if _lnk2 and _test_trial(br, _lnk2):
                                            chosen_extra, chosen_drop = br, _lnk2
                                            break
                                if chosen_extra is not None:
                                    break
                            # Fallback: pair of bridges on two layers
                            if chosen_extra is None and len(drop_layers) >= 2:
                                for idx1 in range(len(drop_layers)):
                                    for idx2 in range(idx1 + 1, len(drop_layers)):
                                        b1 = bridges.get(drop_layers[idx1])
                                        b2 = bridges.get(drop_layers[idx2])
                                        if b1 is not None and b2 is not None and _test_trial(b1 + b2):
                                            chosen_extra = b1 + b2
                                            break
                                    if chosen_extra is not None:
                                        break

                    if chosen_extra is not None:
                        drop_ids = {id(s) for s in chosen_drop}
                        for ds in chosen_drop:
                            if id(ds) in routed_seg_ids:
                                removed_routed_seg_ids.add(id(ds))
                                _wls = board_seg_to_wl.get(id(ds))
                                if _wls is not None:
                                    removed_routed_seg_ids.add(_wls)
                            else:
                                orig_segs_to_remove.append(ds)
                            if ds.layer == "B.Cu":
                                saved_bcu_mm += _seg_len(ds)
                        if id(v_drop) in routed_via_ids:
                            removed_routed_via_ids.add(id(v_drop))
                            _wlv = board_via_to_wl.get(id(v_drop))
                            if _wlv is not None:
                                removed_routed_via_ids.add(_wlv)
                        else:
                            orig_vias_to_remove.append(v_drop)
                        for ns in chosen_extra:
                            routed_seg_ids.add(id(ns))
                            board_seg_to_wl[id(ns)] = id(ns)
                            if ns.layer == "B.Cu":
                                saved_bcu_mm -= _seg_len(ns)
                        added_all.extend(chosen_extra)

                        if drop_ids:
                            pcb_data.segments = [s for s in pcb_data.segments if id(s) not in drop_ids]
                        pcb_data.segments.extend(chosen_extra)
                        pcb_data.vias = [vv for vv in pcb_data.vias if vv is not v_drop]
                        invalidate_caches_fn()

                        net_segs = [s for s in net_segs if id(s) not in drop_ids] + chosen_extra
                        net_vias = trial_vias
                        merges_done += 1
                        vias_done += 1
                        nets_changed.add(net_id)
                        changed_this = True
                        break
                if changed_this:
                    break
            if not changed_this:
                break

    return merges_done, vias_done, nets_changed, saved_bcu_mm


def flatten_via_branches(
    pcb_data,
    *,
    scope_net_ids: Optional[Set[int]],
    zoned_nets: Set[int],
    skip_set: Set[int],
    copper_layers: List[str],
    allowed_set: Set[str],
    keep_input_copper: bool,
    routed_seg_ids: Set[int],
    routed_via_ids: Set[int],
    board_seg_to_wl: Dict[int, int],
    board_via_to_wl: Dict[int, int],
    removed_routed_seg_ids: Set[int],
    removed_routed_via_ids: Set[int],
    orig_segs_to_remove: List[Segment],
    orig_vias_to_remove: List,
    added_all: List[Segment],
    tol: float,
    locked_fn: Callable,
    clears_fn: Callable,
    same_net_clean_fn: Callable,
    segs_overlap_pour_fn: Callable,
    pt_in_pour_fn: Callable,
    pour_polys_by_layer: Dict,
    local_route_fn: Callable,
    octolinear_bends_fn: Callable,
    pts_to_segs_fn: Callable,
    soft_joint_pairs_fn: Callable,
    dangling_end_count_fn: Callable,
    via_support_ok_fn: Callable,
    invalidate_caches_fn: Callable,
    layer_cost_map: Optional[Dict[str, float]] = None,
    layer_width_fn: Optional[Callable] = None,
    via_cost_mm: float = 22.5,
    max_passes: int = 4,
    max_span_mm: float = 75.0,
    search_clearance: Optional[float] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    board_edge_clearance: float = 0.0,
    obs_config: Optional[object] = None,
    steiner_phase: Optional[int] = None,
) -> Tuple[int, int, Set[int], float]:
    """Flatten multi-segment via-bearing branches directly onto a single layer.

    Unlike single-component hop collapse (which must pass through the exact XY
    coordinates of every bounding via), this pass traces maximal non-branching
    chains containing 1..k consecutive droppable vias between two terminal
    anchors (TH pads, SMD pads, or branch junctions) and attempts a direct
    0-via single-layer route between the terminal anchors on every compatible
    unpoured copper layer, bypassing the intermediate vias completely.

    Every accepted replacement is gated on:
      - Exact clearance kernel (`clears_fn`),
      - Exact destination pour polygon veto (`segs_overlap_pour_fn`),
      - Exact weighted cost improvement against saved vias (respecting high
        layer_costs > 3.5x and poured 2L B.Cu),
      - Same-net non-crossing (`same_net_clean_fn`),
      - Exact connectivity (`check_net_connectivity(unflashed_hole_only=True)`),
      - No new soft joints, dangles, worsened via support, cycles, or isolated
        retained copper components (`_build_net_topology`).
    """
    if max_passes <= 0:
        return 0, 0, set(), 0.0

    from geometry_utils import point_to_segment_distance, via_copper_layers
    from kicad_parser import pad_is_plated_through
    from check_drc import point_to_pad_distance
    from net_queries import expand_pad_layers
    from check_connected import check_net_connectivity
    from check_weird import via_support_parts

    lc_map = layer_cost_map or {}
    pours = pour_polys_by_layer or {}
    th_rich_2l = _is_th_rich_unpoured_2l(pcb_data, copper_layers, pours, lc_map)
    branches_done = 0
    vias_done = 0
    nets_changed: Set[int] = set()
    saved_bcu_mm = 0.0

    # Pre-pass: prune redundant vias (THT-pad-bridged or parallel mesh vias, Codex #1)
    _pr_h, _pr_v, _pr_nets, _pr_bcu = _prune_redundant_vias(
        pcb_data,
        scope_net_ids=scope_net_ids,
        zoned_nets=zoned_nets,
        skip_set=skip_set,
        copper_layers=copper_layers,
        keep_input_copper=keep_input_copper,
        routed_seg_ids=routed_seg_ids,
        routed_via_ids=routed_via_ids,
        board_seg_to_wl=board_seg_to_wl,
        board_via_to_wl=board_via_to_wl,
        removed_routed_seg_ids=removed_routed_seg_ids,
        removed_routed_via_ids=removed_routed_via_ids,
        orig_segs_to_remove=orig_segs_to_remove,
        orig_vias_to_remove=orig_vias_to_remove,
        tol=tol,
        locked_fn=locked_fn,
        soft_joint_pairs_fn=soft_joint_pairs_fn,
        dangling_end_count_fn=dangling_end_count_fn,
        via_support_ok_fn=via_support_ok_fn,
        invalidate_caches_fn=invalidate_caches_fn,
    )
    branches_done += _pr_h
    vias_done += _pr_v
    nets_changed.update(_pr_nets)
    saved_bcu_mm += _pr_bcu

    segs_by_net: Dict[int, List[Segment]] = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)
    vias_by_net: Dict[int, List] = defaultdict(list)
    for v in pcb_data.vias:
        if scope_net_ids is None or v.net_id in scope_net_ids:
            vias_by_net[v.net_id].append(v)

    def _modifiable_seg(s: Segment) -> bool:
        return not (
            getattr(s, "graphic", False)
            or locked_fn(s)
            or (keep_input_copper and id(s) not in routed_seg_ids)
        )

    def _droppable_via(v) -> bool:
        return not (
            locked_fn(v)
            or (keep_input_copper and id(v) not in routed_via_ids)
        )

    for net_id in sorted(vias_by_net):
        if net_id == 0 or net_id in zoned_nets or net_id in skip_set:
            continue
        net_vias = list(vias_by_net[net_id])
        net_segs = list(segs_by_net.get(net_id, []))
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        if not net_vias or not net_segs or len(net_pads) < 2:
            continue

        pad_layers_map: Dict[int, Set[str]] = {}
        for p in net_pads:
            if getattr(p, "pad_type", "") == "np_thru_hole":
                continue
            pad_layers_map[id(p)] = set(
                expand_pad_layers(getattr(p, "layers", None) or (), copper_layers)
            ) & allowed_set

        _fl_pad_meta = [
            (p, p.global_x, p.global_y, _pad_conservative_radius(p), pad_layers_map.get(id(p)))
            for p in net_pads
            if getattr(p, "pad_type", "") != "np_thru_hole"
        ]
        for _pass in range(min(len(net_vias) + 2, max_passes)):
            changed_this = False
            by_layer: Dict[str, List[Segment]] = defaultdict(list)
            _fl_use_sgrid = len(net_segs) > 24
            _fl_sgrid: Dict[Tuple[str, int, int], List[Tuple[int, Segment]]] = defaultdict(list)
            _fl_all_sgrid: Dict[Tuple[int, int], List[Tuple[int, Segment]]] = defaultdict(list)
            _fl_long_sgrid: Dict[str, List[Tuple[int, Segment]]] = defaultdict(list)
            _fl_all_long: List[Tuple[int, Segment]] = []
            _fl_max_hw = 0.0
            for _ord_fl, s in enumerate(net_segs):
                by_layer[s.layer].append(s)
                if _fl_use_sgrid:
                    hw = (s.width or 0.0) * 0.5
                    if hw > _fl_max_hw:
                        _fl_max_hw = hw
                    sx0 = (s.start_x if s.start_x <= s.end_x else s.end_x) - hw
                    sx1 = (s.end_x if s.start_x <= s.end_x else s.start_x) + hw
                    sy0 = (s.start_y if s.start_y <= s.end_y else s.end_y) - hw
                    sy1 = (s.end_y if s.start_y <= s.end_y else s.start_y) + hw
                    gx0 = int(math.floor(sx0 * 0.5))
                    gx1 = int(math.floor(sx1 * 0.5))
                    gy0 = int(math.floor(sy0 * 0.5))
                    gy1 = int(math.floor(sy1 * 0.5))
                    _item_fl = (_ord_fl, s)
                    if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                        _fl_long_sgrid[s.layer].append(_item_fl)
                        _fl_all_long.append(_item_fl)
                    else:
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                _fl_sgrid[(s.layer, gx, gy)].append(_item_fl)
                                _fl_all_sgrid[(gx, gy)].append(_item_fl)

            def _pads_at(x: float, y: float, L: str, hw: float):
                hits = []
                lim = hw + tol
                for p, px, py, pr, pl in _fl_pad_meta:
                    if not pl or L not in pl:
                        continue
                    if abs(x - px) > pr + lim or abs(y - py) > pr + lim:
                        continue
                    if point_to_pad_distance(x, y, p) <= lim:
                        hits.append(p)
                return hits

            def _segs_at_pt(x: float, y: float, L: str, exclude_ids: Set[int], radius: float = tol):
                if _fl_use_sgrid:
                    _qr = radius + _fl_max_hw
                    _seen_f: Set[int] = set()
                    _hits_ord: List[Tuple[int, Segment]] = []
                    for gx in range(int(math.floor((x - _qr) * 0.5)), int(math.floor((x + _qr) * 0.5)) + 1):
                        for gy in range(int(math.floor((y - _qr) * 0.5)), int(math.floor((y + _qr) * 0.5)) + 1):
                            for _ord_s, s in _fl_sgrid.get((L, gx, gy), ()):
                                sid = id(s)
                                if sid in exclude_ids or sid in _seen_f:
                                    continue
                                _seen_f.add(sid)
                                hw = (s.width or 0.0) * 0.5
                                lim = radius + hw
                                if (x < (s.start_x if s.start_x <= s.end_x else s.end_x) - lim
                                        or x > (s.end_x if s.start_x <= s.end_x else s.start_x) + lim
                                        or y < (s.start_y if s.start_y <= s.end_y else s.end_y) - lim
                                        or y > (s.end_y if s.start_y <= s.end_y else s.start_y) + lim):
                                    continue
                                if point_to_segment_distance(
                                    x, y, s.start_x, s.start_y, s.end_x, s.end_y
                                ) <= lim:
                                    _hits_ord.append((_ord_s, s))
                    for _ord_s, s in _fl_long_sgrid.get(L, ()):
                        sid = id(s)
                        if sid in exclude_ids or sid in _seen_f:
                            continue
                        _seen_f.add(sid)
                        hw = (s.width or 0.0) * 0.5
                        lim = radius + hw
                        if (x < (s.start_x if s.start_x <= s.end_x else s.end_x) - lim
                                or x > (s.end_x if s.start_x <= s.end_x else s.start_x) + lim
                                or y < (s.start_y if s.start_y <= s.end_y else s.end_y) - lim
                                or y > (s.end_y if s.start_y <= s.end_y else s.start_y) + lim):
                            continue
                        if point_to_segment_distance(
                            x, y, s.start_x, s.start_y, s.end_x, s.end_y
                        ) <= lim:
                            _hits_ord.append((_ord_s, s))
                    _hits_ord.sort(key=lambda item: item[0])
                    return [s for _o, s in _hits_ord]
                hits = []
                for s in by_layer.get(L, ()):
                    if id(s) in exclude_ids:
                        continue
                    hw = (s.width or 0.0) / 2.0
                    if point_to_segment_distance(
                        x, y, s.start_x, s.start_y, s.end_x, s.end_y
                    ) <= radius + hw:
                        hits.append(s)
                return hits

            seen_branch_keys: Set[Tuple[frozenset, frozenset]] = set()
            branches = []

            for seed_v in list(net_vias):
                if not _droppable_via(seed_v):
                    continue
                vr0 = (getattr(seed_v, "size", 0.6) or 0.6) / 2.0
                svx, svy = seed_v.x, seed_v.y
                if any(
                    abs(svx - px) <= pr + vr0 + tol
                    and abs(svy - py) <= pr + vr0 + tol
                    and point_to_pad_distance(svx, svy, p) <= vr0 + tol
                    for p, px, py, pr, _pl in _fl_pad_meta
                ):
                    continue
                if _fl_use_sgrid:
                    _qr0 = vr0 + _fl_max_hw + tol
                    _seen0: Set[int] = set()
                    _cand0_ord: List[Tuple[int, Segment]] = []
                    for gx in range(int(math.floor((svx - _qr0) * 0.5)), int(math.floor((svx + _qr0) * 0.5)) + 1):
                        for gy in range(int(math.floor((svy - _qr0) * 0.5)), int(math.floor((svy + _qr0) * 0.5)) + 1):
                            for _ord_s, s in _fl_all_sgrid.get((gx, gy), ()):
                                sid = id(s)
                                if sid not in _seen0:
                                    _seen0.add(sid)
                                    _cand0_ord.append((_ord_s, s))
                    for _ord_s, s in _fl_all_long:
                        sid = id(s)
                        if sid not in _seen0:
                            _seen0.add(sid)
                            _cand0_ord.append((_ord_s, s))
                    _cand0_ord.sort(key=lambda item: item[0])
                    _cand0 = [s for _o, s in _cand0_ord]
                else:
                    _cand0 = net_segs
                inc0 = [
                    s for s in _cand0
                    if point_to_segment_distance(
                        svx, svy, s.start_x, s.start_y, s.end_x, s.end_y
                    ) <= vr0 + (s.width or 0.0) / 2.0 + tol
                ]
                inc_by_l: Dict[str, List[Segment]] = defaultdict(list)
                for s in inc0:
                    inc_by_l[s.layer].append(s)
                if len(inc_by_l) != 2:
                    continue
                # Support both degree-2 chains (1 seg on each layer) and T-junction vias
                # where one side has 1 modifiable seg and the other is a multi-seg trunk
                is_deg2 = (len(inc0) == 2 and _modifiable_seg(inc0[0]) and _modifiable_seg(inc0[1]))
                if not is_deg2:
                    one_sides = [
                        (L_s, ls[0], [oL for oL in inc_by_l if oL != L_s][0])
                        for L_s, ls in inc_by_l.items()
                        if len(ls) == 1 and _modifiable_seg(ls[0])
                    ]
                    if not one_sides:
                        continue
                    for _L_s, _s_side, _L_trunk in one_sides:
                        chain_segs = []
                        chain_seg_ids = set()
                        chain_vias = [seed_v]
                        chain_via_ids = {id(seed_v)}
                        abort_branch = False

                        def _walk_t_side(first_seg: Segment, start_via):
                            nonlocal abort_branch
                            cur_seg = first_seg
                            prev_x, prev_y = start_via.x, start_via.y
                            steps = 0
                            while steps < 40:
                                steps += 1
                                if id(cur_seg) in chain_seg_ids or not _modifiable_seg(cur_seg):
                                    abort_branch = True
                                    return None
                                ds = math.hypot(cur_seg.start_x - prev_x, cur_seg.start_y - prev_y)
                                de = math.hypot(cur_seg.end_x - prev_x, cur_seg.end_y - prev_y)
                                vr_prev = (getattr(start_via, "size", 0.6) or 0.6) / 2.0 if steps == 1 else tol
                                if min(ds, de) > vr_prev + (cur_seg.width or 0.0) / 2.0 + tol + 0.05:
                                    return ((prev_x, prev_y), {cur_seg.layer}, False)
                                nx, ny = (cur_seg.end_x, cur_seg.end_y) if ds <= de else (cur_seg.start_x, cur_seg.start_y)
                                chain_segs.append(cur_seg)
                                chain_seg_ids.add(id(cur_seg))
                                L_cur = cur_seg.layer
                                hw_cur = (cur_seg.width or 0.0) / 2.0
                                for other_s in by_layer.get(L_cur, ()):
                                    if id(other_s) in chain_seg_ids:
                                        continue
                                    for opx, opy in ((other_s.start_x, other_s.start_y), (other_s.end_x, other_s.end_y)):
                                        if (math.hypot(opx - prev_x, opy - prev_y) <= tol + hw_cur + 0.05
                                                or math.hypot(opx - nx, opy - ny) <= tol + hw_cur + 0.05):
                                            continue
                                        if point_to_segment_distance(
                                            opx, opy, cur_seg.start_x, cur_seg.start_y,
                                            cur_seg.end_x, cur_seg.end_y
                                        ) <= hw_cur + (other_s.width or 0.0) / 2.0 + tol:
                                            abort_branch = True
                                            return None
                                for other_v in net_vias:
                                    if id(other_v) in chain_via_ids:
                                        continue
                                    ovr = (getattr(other_v, "size", 0.6) or 0.6) / 2.0
                                    if (math.hypot(other_v.x - prev_x, other_v.y - prev_y) <= ovr + hw_cur + tol + 0.05
                                            or math.hypot(other_v.x - nx, other_v.y - ny) <= ovr + hw_cur + tol + 0.05):
                                        continue
                                    if point_to_segment_distance(
                                        other_v.x, other_v.y, cur_seg.start_x, cur_seg.start_y,
                                        cur_seg.end_x, cur_seg.end_y
                                    ) <= ovr + hw_cur + tol:
                                        abort_branch = True
                                        return None
                                hit_pads = _pads_at(nx, ny, L_cur, hw_cur)
                                if hit_pads:
                                    p = hit_pads[0]
                                    p_ls = set(pad_layers_map.get(id(p), ()))
                                    anchor_pt = (p.global_x, p.global_y) if pad_is_plated_through(p) else (nx, ny)
                                    return (anchor_pt, p_ls, True)
                                hit_vias = [
                                    v for v in net_vias
                                    if id(v) not in chain_via_ids
                                    and math.hypot(v.x - nx, v.y - ny) <= (getattr(v, "size", 0.6) or 0.6) / 2.0 + hw_cur + tol
                                ]
                                if hit_vias:
                                    nv = hit_vias[0]
                                    nvr = (getattr(nv, "size", 0.6) or 0.6) / 2.0
                                    nv_pads = [
                                        p for p in net_pads
                                        if getattr(p, "pad_type", "") != "np_thru_hole"
                                        and point_to_pad_distance(nv.x, nv.y, p) <= nvr + tol
                                    ]
                                    nv_other_segs = [
                                        s for s in net_segs
                                        if id(s) not in chain_seg_ids
                                        and point_to_segment_distance(
                                            nv.x, nv.y, s.start_x, s.start_y, s.end_x, s.end_y
                                        ) <= nvr + (s.width or 0.0) / 2.0 + tol
                                    ]
                                    if (not nv_pads and _droppable_via(nv)
                                            and len(nv_other_segs) == 1
                                            and nv_other_segs[0].layer != L_cur
                                            and _modifiable_seg(nv_other_segs[0])):
                                        chain_vias.append(nv)
                                        chain_via_ids.add(id(nv))
                                        cur_seg = nv_other_segs[0]
                                        prev_x, prev_y = nv.x, nv.y
                                        start_via = nv
                                        continue
                                    nv_ls = set(via_copper_layers(nv, copper_layers)) & allowed_set
                                    return ((nv.x, nv.y), nv_ls, False)
                                next_segs = _segs_at_pt(nx, ny, L_cur, chain_seg_ids, radius=tol)
                                if len(next_segs) == 1 and _modifiable_seg(next_segs[0]):
                                    ns0 = next_segs[0]
                                    if min(
                                        math.hypot(ns0.start_x - nx, ns0.start_y - ny),
                                        math.hypot(ns0.end_x - nx, ns0.end_y - ny),
                                    ) <= tol + hw_cur + (ns0.width or 0.0) / 2.0:
                                        cur_seg = ns0
                                        prev_x, prev_y = nx, ny
                                        continue
                                return ((nx, ny), {L_cur}, False)
                            return None

                        endT = _walk_t_side(_s_side, seed_v)
                        if not abort_branch and endT is not None and chain_segs and chain_vias:
                            posA = (seed_v.x, seed_v.y)
                            posB, layersB, _ = endT
                            if (_L_trunk in layersB and _L_trunk in allowed_set
                                    and math.hypot(posA[0] - posB[0], posA[1] - posB[1]) >= 0.15):
                                bkey = (frozenset(chain_seg_ids), frozenset(chain_via_ids))
                                if bkey not in seen_branch_keys:
                                    seen_branch_keys.add(bkey)
                                    branches.append((len(chain_vias), chain_segs, chain_vias, posA, posB, [_L_trunk]))
                    continue

                chain_segs: List[Segment] = []
                chain_seg_ids: Set[int] = set()
                chain_vias: List = [seed_v]
                chain_via_ids: Set[int] = {id(seed_v)}
                abort_branch = False

                def _walk_side(first_seg: Segment, start_via):
                    nonlocal abort_branch
                    cur_seg = first_seg
                    prev_x, prev_y = start_via.x, start_via.y
                    steps = 0
                    while steps < 40:
                        steps += 1
                        if id(cur_seg) in chain_seg_ids or not _modifiable_seg(cur_seg):
                            abort_branch = True
                            return None
                        ds = math.hypot(cur_seg.start_x - prev_x, cur_seg.start_y - prev_y)
                        de = math.hypot(cur_seg.end_x - prev_x, cur_seg.end_y - prev_y)
                        vr_prev = (getattr(start_via, "size", 0.6) or 0.6) / 2.0 if steps == 1 else tol
                        if min(ds, de) > vr_prev + (cur_seg.width or 0.0) / 2.0 + tol + 0.05:
                            return ((prev_x, prev_y), {cur_seg.layer}, False)
                        if ds <= de:
                            nx, ny = cur_seg.end_x, cur_seg.end_y
                        else:
                            nx, ny = cur_seg.start_x, cur_seg.start_y

                        chain_segs.append(cur_seg)
                        chain_seg_ids.add(id(cur_seg))
                        L_cur = cur_seg.layer
                        hw_cur = (cur_seg.width or 0.0) / 2.0

                        for other_s in by_layer.get(L_cur, ()):
                            if id(other_s) in chain_seg_ids:
                                continue
                            for opx, opy in ((other_s.start_x, other_s.start_y), (other_s.end_x, other_s.end_y)):
                                if (math.hypot(opx - prev_x, opy - prev_y) <= tol + hw_cur + 0.05
                                        or math.hypot(opx - nx, opy - ny) <= tol + hw_cur + 0.05):
                                    continue
                                if point_to_segment_distance(
                                    opx, opy, cur_seg.start_x, cur_seg.start_y,
                                    cur_seg.end_x, cur_seg.end_y
                                ) <= hw_cur + (other_s.width or 0.0) / 2.0 + tol:
                                    abort_branch = True
                                    return None

                        # Reject removing cur_seg if any other net via sits along its interior
                        # (Codex R1 P1 #3: prevents orphaning a retained via mid-segment).
                        for other_v in net_vias:
                            if id(other_v) in chain_via_ids:
                                continue
                            ovr = (getattr(other_v, "size", 0.6) or 0.6) / 2.0
                            if (math.hypot(other_v.x - prev_x, other_v.y - prev_y) <= ovr + hw_cur + tol + 0.05
                                    or math.hypot(other_v.x - nx, other_v.y - ny) <= ovr + hw_cur + tol + 0.05):
                                continue
                            if point_to_segment_distance(
                                other_v.x, other_v.y, cur_seg.start_x, cur_seg.start_y,
                                cur_seg.end_x, cur_seg.end_y
                            ) <= ovr + hw_cur + tol:
                                abort_branch = True
                                return None

                        hit_pads = _pads_at(nx, ny, L_cur, hw_cur)
                        if hit_pads:
                            p = hit_pads[0]
                            p_ls = set(pad_layers_map.get(id(p), ()))
                            anchor_pt = (p.global_x, p.global_y) if pad_is_plated_through(p) else (nx, ny)
                            return (anchor_pt, p_ls, True)

                        hit_vias = [
                            v for v in net_vias
                            if id(v) not in chain_via_ids
                            and math.hypot(v.x - nx, v.y - ny) <= (getattr(v, "size", 0.6) or 0.6) / 2.0 + hw_cur + tol
                        ]
                        if hit_vias:
                            nv = hit_vias[0]
                            nvr = (getattr(nv, "size", 0.6) or 0.6) / 2.0
                            nv_pads = [
                                p for p in net_pads
                                if getattr(p, "pad_type", "") != "np_thru_hole"
                                and point_to_pad_distance(nv.x, nv.y, p) <= nvr + tol
                            ]
                            nv_other_segs = [
                                s for s in net_segs
                                if id(s) not in chain_seg_ids
                                and point_to_segment_distance(
                                    nv.x, nv.y, s.start_x, s.start_y, s.end_x, s.end_y
                                ) <= nvr + (s.width or 0.0) / 2.0 + tol
                            ]
                            if (not nv_pads and _droppable_via(nv)
                                    and len(nv_other_segs) == 1
                                    and nv_other_segs[0].layer != L_cur
                                    and _modifiable_seg(nv_other_segs[0])):
                                chain_vias.append(nv)
                                chain_via_ids.add(id(nv))
                                cur_seg = nv_other_segs[0]
                                prev_x, prev_y = nv.x, nv.y
                                start_via = nv
                                continue
                            nv_ls = set(via_copper_layers(nv, copper_layers)) & allowed_set
                            return ((nv.x, nv.y), nv_ls, False)

                        next_segs = _segs_at_pt(nx, ny, L_cur, chain_seg_ids, radius=tol)
                        if len(next_segs) == 1 and _modifiable_seg(next_segs[0]):
                            ns0 = next_segs[0]
                            if min(
                                math.hypot(ns0.start_x - nx, ns0.start_y - ny),
                                math.hypot(ns0.end_x - nx, ns0.end_y - ny),
                            ) <= tol + hw_cur + (ns0.width or 0.0) / 2.0:
                                cur_seg = ns0
                                prev_x, prev_y = nx, ny
                                continue
                        return ((nx, ny), {L_cur}, False)
                    return None

                endA = _walk_side(inc0[0], seed_v)
                if abort_branch or endA is None:
                    continue
                endB = _walk_side(inc0[1], seed_v)
                if abort_branch or endB is None:
                    continue
                if not chain_segs or not chain_vias:
                    continue
                posA, layersA, _ = endA
                posB, layersB, _ = endB
                if math.hypot(posA[0] - posB[0], posA[1] - posB[1]) < 0.15:
                    continue
                common_L = sorted(
                    (layersA & layersB) & allowed_set,
                    key=lambda L: (float(lc_map.get(L, 1.0)), L),
                )
                if not common_L:
                    continue
                bkey = (frozenset(chain_seg_ids), frozenset(chain_via_ids))
                if bkey not in seen_branch_keys:
                    seen_branch_keys.add(bkey)
                    branches.append((len(chain_vias), chain_segs, chain_vias, posA, posB, common_L))

            branches.sort(key=lambda t: (-t[0], sum(_seg_len(s) for s in t[1])))

            base_conn = None
            base_soft = None
            base_dangles = None
            base_cyc = None
            base_cu_comps = None

            for n_v, chain_segs, chain_vias, posA, posB, common_L in branches:
                span = math.hypot(posB[0] - posA[0], posB[1] - posA[1])
                if span > max_span_mm:
                    continue
                old_len = sum(_seg_len(s) for s in chain_segs)
                old_wcost = sum(_seg_len(s) * float(lc_map.get(s.layer, 1.0)) for s in chain_segs)
                min_src_cost = min(float(lc_map.get(s.layer, 1.0)) for s in chain_segs)
                max_w = max((s.width for s in chain_segs), default=0.2)
                chain_seg_ids = {id(s) for s in chain_segs}
                chain_via_ids = {id(v) for v in chain_vias}

                chosen = None

                anchor_pad_ids = {
                    id(p) for p in net_pads
                    if getattr(p, "pad_type", "") != "np_thru_hole"
                    and (point_to_pad_distance(posA[0], posA[1], p) <= max_w / 2.0 + tol + 0.08
                         or point_to_pad_distance(posB[0], posB[1], p) <= max_w / 2.0 + tol + 0.08)
                }

                for L_dst in common_L:
                    c_dst = float(lc_map.get(L_dst, 1.0))
                    # Codex R1 P2 #5: apply whole-layer pour veto when moving onto a
                    # strictly higher-cost layer, plus steep (>3.5x) and 2L poured B.Cu vetoes.
                    if c_dst > min_src_cost + 1e-9:
                        if c_dst > 3.5 + 1e-9 or bool(pours.get(L_dst)):
                            continue
                    if pours.get(L_dst) and (pt_in_pour_fn(posA[0], posA[1], L_dst) or pt_in_pour_fn(posB[0], posB[1], L_dst)):
                        continue
                    if len(copper_layers) == 2 and L_dst == "B.Cu" and pours.get("B.Cu"):
                        continue

                    # Codex R1 P1 #4: resolve legal destination-layer track width
                    dst_w = max_w
                    if layer_width_fn is not None:
                        resolved_w = layer_width_fn(net_id, L_dst, max_w)
                        if resolved_w is None or resolved_w <= 0.0:
                            continue
                        dst_w = float(resolved_w)

                    dst_rem_segs = [s for s in by_layer.get(L_dst, ()) if id(s) not in chain_seg_ids]
                    non_anchor_dst_pads = [
                        p for p in net_pads
                        if id(p) not in anchor_pad_ids
                        and L_dst in pad_layers_map.get(id(p), ())
                    ]

                    from check_drc import segment_pad_gap as _seg_pad_gap
                    from kicad_parser import pad_copper_polygons as _vr_pcp

                    _non_anchor_dst_bboxes = []
                    for _np in non_anchor_dst_pads:
                        _polys = _vr_pcp(_np)
                        if _polys:
                            _xs = [pt[0] for poly in _polys for pt in poly]
                            _ys = [pt[1] for poly in _polys for pt in poly]
                            if _xs and _ys:
                                _non_anchor_dst_bboxes.append((_np, min(_xs), min(_ys), max(_xs), max(_ys)))
                                continue
                        _r_pad = 0.5 * math.hypot(_np.size_x, _np.size_y) + 0.05
                        _non_anchor_dst_bboxes.append((
                            _np, _np.global_x - _r_pad, _np.global_y - _r_pad,
                            _np.global_x + _r_pad, _np.global_y + _r_pad,
                        ))

                    def _cand_hits_non_anchor_pad(cand: List[Segment]) -> bool:
                        """Codex R2 P1 #2: exact pad-shape gap check against non-anchor same-net pads."""
                        for x in cand:
                            hwx = (x.width or 0.0) / 2.0
                            lim = hwx + tol
                            sx, sy, ex, ey = x.start_x, x.start_y, x.end_x, x.end_y
                            x0 = (sx if sx < ex else ex) - lim
                            x1 = (ex if sx < ex else sx) + lim
                            y0 = (sy if sy < ey else ey) - lim
                            y1 = (ey if sy < ey else sy) + lim
                            for p, px0, py0, px1, py1 in _non_anchor_dst_bboxes:
                                if x1 < px0 or x0 > px1 or y1 < py0 or y0 > py1:
                                    continue
                                if _seg_pad_gap(sx, sy, ex, ey, p) <= lim:
                                    return True
                        return False

                    def _accept_cand(cand: List[Segment]) -> bool:
                        nonlocal base_conn, base_soft, base_dangles, base_cyc, base_cu_comps
                        if not cand:
                            return False
                        cand_len = sum(_seg_len(x) for x in cand)
                        max_allowed = max(old_len * 1.55 + 6.0, span * 1.65 + 6.0, 12.0)
                        if cand_len > max_allowed:
                            return False
                        c_dst_eff = 1.15 if (th_rich_2l and L_dst == "B.Cu" and not pours.get("B.Cu")) else c_dst
                        old_w_eff = old_len if (th_rich_2l and L_dst == "B.Cu" and not pours.get("B.Cu")) else old_wcost
                        if cand_len * c_dst_eff - old_w_eff > n_v * max(0.0, via_cost_mm) * 0.90 + 1e-6:
                            return False
                        if segs_overlap_pour_fn(cand, L_dst):
                            return False
                        if _cand_hits_non_anchor_pad(cand):
                            return False
                        if not all(
                            clears_fn(x.start_x, x.start_y, x.end_x, x.end_y, L_dst, net_id, x.width)
                            for x in cand
                        ):
                            return False
                        if not same_net_clean_fn(cand, dst_rem_segs, [posA, posB]):
                            return False

                        if base_conn is None:
                            base_conn = check_net_connectivity(
                                net_id, net_segs, net_vias, net_pads, unflashed_hole_only=True)
                            if base_conn.get("connected") is False:
                                return False
                            base_soft = soft_joint_pairs_fn(net_segs, net_vias, net_pads)
                            base_dangles = dangling_end_count_fn(net_segs, net_vias, net_pads)
                            base_cyc, base_cu_comps = _build_net_topology(
                                net_segs, net_vias, net_pads, copper_layers, tol)

                        trial_segs = [s for s in net_segs if id(s) not in chain_seg_ids] + cand
                        trial_vias = [v for v in net_vias if id(v) not in chain_via_ids]
                        base_sup = _safe_via_support_counts(
                            trial_vias, net_segs, net_pads, copper_layers, via_support_parts
                        )

                        after_conn = check_net_connectivity(
                            net_id, trial_segs, trial_vias, net_pads, unflashed_hole_only=True)
                        if not (after_conn.get("connected")
                                and (after_conn.get("num_components") or 1) <= (base_conn.get("num_components") or 1)
                                and len(after_conn.get("disconnected_pads") or []) <= len(base_conn.get("disconnected_pads") or [])):
                            return False
                        if soft_joint_pairs_fn(trial_segs, trial_vias, net_pads) - base_soft:
                            return False
                        if dangling_end_count_fn(trial_segs, trial_vias, net_pads) > base_dangles:
                            return False
                        if not via_support_ok_fn(trial_segs, trial_vias, net_pads, base_sup):
                            return False
                        # Codex R1 P1 #3: strictly guard ALL retained vias including single-supported (b==1)
                        if not _safe_via_support_guard(
                            trial_vias, base_sup, trial_segs, net_pads, copper_layers, via_support_parts
                        ):
                            return False
                        after_cyc, after_cu_comps = _build_net_topology(
                            trial_segs, trial_vias, net_pads, copper_layers, tol)
                        if after_cyc > base_cyc or after_cu_comps > base_cu_comps:
                            return False
                        return True

                    cands: List[List[Segment]] = []
                    for mids in octolinear_bends_fn(posA, posB):
                        cs = pts_to_segs_fn([posA] + mids + [posB], dst_w, L_dst, net_id)
                        if cs:
                            cands.append(cs)
                    cands.extend(generate_ujog_candidates(
                        posA, posB, dst_w, L_dst, net_id, pts_to_segs_fn, octolinear_bends_fn
                    ))
                    cands.sort(key=lambda c: (sum(_seg_len(x) for x in c), len(c)))
                    for c in cands:
                        if _accept_cand(c):
                            chosen = c
                            break
                        if base_conn is not None and base_conn.get("connected") is False:
                            break
                    if chosen is not None:
                        break
                    if base_conn is not None and base_conn.get("connected") is False:
                        break

                    astar_c = local_route_fn(
                        posA, posB, L_dst, L_dst, net_id, dst_w, max(old_len, span),
                        src_poured=False, dst_poured=False,
                    )
                    if astar_c and _accept_cand(astar_c):
                        chosen = astar_c
                        break

                if chosen is None:
                    continue

                for s in chain_segs:
                    if id(s) in routed_seg_ids:
                        removed_routed_seg_ids.add(id(s))
                        _wls = board_seg_to_wl.get(id(s))
                        if _wls is not None:
                            removed_routed_seg_ids.add(_wls)
                    else:
                        orig_segs_to_remove.append(s)
                    if s.layer == "B.Cu":
                        saved_bcu_mm += _seg_len(s)
                for v in chain_vias:
                    if id(v) in routed_via_ids:
                        removed_routed_via_ids.add(id(v))
                        _wlv = board_via_to_wl.get(id(v))
                        if _wlv is not None:
                            removed_routed_via_ids.add(_wlv)
                    else:
                        orig_vias_to_remove.append(v)
                for ns in chosen:
                    routed_seg_ids.add(id(ns))
                    board_seg_to_wl[id(ns)] = id(ns)
                    if ns.layer == "B.Cu":
                        saved_bcu_mm -= _seg_len(ns)
                added_all.extend(chosen)

                pcb_data.segments = [s for s in pcb_data.segments if id(s) not in chain_seg_ids]
                pcb_data.segments.extend(chosen)
                pcb_data.vias = [v for v in pcb_data.vias if id(v) not in chain_via_ids]
                invalidate_caches_fn()

                net_segs = [s for s in net_segs if id(s) not in chain_seg_ids] + chosen
                net_vias = [v for v in net_vias if id(v) not in chain_via_ids]
                branches_done += 1
                vias_done += len(chain_vias)
                nets_changed.add(net_id)
                changed_this = True
                break

            if not changed_this:
                break

    # Post-pass: pure 0-new-via Rust single-layer Steiner bridge-cut & whole-net flattening
    _st_rounds = min(max_passes, 2 if (steiner_phase is not None and steiner_phase >= 1) else 3)
    _st_budget = 1.8 if (steiner_phase is not None and steiner_phase >= 1) else 3.5
    _st_h, _st_v, _st_nets, _st_bcu = _steiner_zero_via_bridge_cut(
        pcb_data,
        scope_net_ids=scope_net_ids,
        zoned_nets=zoned_nets,
        skip_set=skip_set,
        copper_layers=copper_layers,
        allowed_set=allowed_set,
        keep_input_copper=keep_input_copper,
        routed_seg_ids=routed_seg_ids,
        routed_via_ids=routed_via_ids,
        board_seg_to_wl=board_seg_to_wl,
        board_via_to_wl=board_via_to_wl,
        removed_routed_seg_ids=removed_routed_seg_ids,
        removed_routed_via_ids=removed_routed_via_ids,
        orig_segs_to_remove=orig_segs_to_remove,
        orig_vias_to_remove=orig_vias_to_remove,
        added_all=added_all,
        tol=tol,
        locked_fn=locked_fn,
        clears_fn=clears_fn,
        same_net_clean_fn=same_net_clean_fn,
        segs_overlap_pour_fn=segs_overlap_pour_fn,
        pt_in_pour_fn=pt_in_pour_fn,
        pour_polys_by_layer=pours,
        soft_joint_pairs_fn=soft_joint_pairs_fn,
        dangling_end_count_fn=dangling_end_count_fn,
        via_support_ok_fn=via_support_ok_fn,
        invalidate_caches_fn=invalidate_caches_fn,
        layer_cost_map=lc_map,
        layer_width_fn=layer_width_fn,
        via_cost_mm=via_cost_mm,
        max_rounds=_st_rounds,
        time_budget_s=_st_budget,
        search_clearance=search_clearance,
        net_clearances=net_clearances,
        board_edge_clearance=board_edge_clearance,
        obs_config=obs_config,
    )
    branches_done += _st_h
    vias_done += _st_v
    nets_changed.update(_st_nets)
    saved_bcu_mm += _st_bcu

    return branches_done, vias_done, nets_changed, saved_bcu_mm


# ---------------------------------------------------------------------------
# Wave 8A: Redundant via pruning + Pure 0-new-via Steiner bridge-cut flattening
# ---------------------------------------------------------------------------

def _is_th_rich_unpoured_2l(
    pcb_data,
    copper_layers: Sequence[str],
    pours: Dict,
    lc_map: Dict[str, float],
) -> bool:
    """True on unpoured 2L boards with mild default B.Cu cost (<=3.5x) and >=35% TH pads."""
    if len(copper_layers) != 2 or bool(pours.get("B.Cu")):
        return False
    c_b = float(lc_map.get("B.Cu", 1.0))
    if c_b < 0.0 or c_b > 3.5 + 1e-9:
        return False
    from kicad_parser import pad_is_plated_through
    n_th = 0
    n_smd = 0
    for nid, plist in (getattr(pcb_data, "pads_by_net", None) or {}).items():
        if not nid:
            continue
        for pd in plist:
            if getattr(pd, "pad_type", "") == "np_thru_hole":
                continue
            if pad_is_plated_through(pd):
                n_th += 1
            else:
                n_smd += 1
    tot = n_th + n_smd
    return n_th >= 4 and tot > 0 and (float(n_th) / float(tot)) >= 0.08


def _infer_search_clearance(pcb_data) -> float:
    """Estimate search clearance for Rust obstacle map (clears_fn still enforces exact DRC)."""
    cand_clrs: List[float] = []
    try:
        import clearance_ledger as _cl_mod
        _lm = _cl_mod.get_min()
        if isinstance(_lm, (int, float)) and 0.05 <= float(_lm) <= 0.5:
            cand_clrs.append(float(_lm))
    except Exception:
        pass
    bi = getattr(pcb_data, "board_info", None)
    mcu = getattr(bi, "min_clearance_used", None) if bi is not None else None
    if isinstance(mcu, (int, float)) and 0.05 <= float(mcu) <= 0.5:
        cand_clrs.append(float(mcu))
    if cand_clrs:
        return max(0.08, min(0.30, min(cand_clrs)))
    sp = getattr(pcb_data, "source_path", None)
    if isinstance(sp, str) and sp.endswith(".kicad_pcb"):
        import json
        import os
        pro_path = sp[:-len(".kicad_pcb")] + ".kicad_pro"
        if os.path.isfile(pro_path):
            try:
                pro = json.load(open(pro_path))
                classes = (pro.get("net_settings") or {}).get("classes") or []
                if classes:
                    c0 = classes[0].get("clearance")
                    if isinstance(c0, (int, float)) and 0.05 <= float(c0) <= 0.5:
                        return max(0.08, min(0.30, float(c0)))
            except Exception:
                pass
    return 0.15


_FNC_DEPS = None


def _get_fnc_deps():
    global _FNC_DEPS
    if _FNC_DEPS is None:
        from geometry_utils import (
            point_to_segment_distance,
            via_copper_layers,
            segment_to_segment_distance,
        )
        from check_drc import pad_copper_layers, point_to_pad_distance, segment_pad_gap
        from connectivity import pad_unflashed_layers, copper_reaches_pad_hole
        from kicad_parser import pad_is_plated_through, pad_drill_capsule
        _FNC_DEPS = (
            point_to_segment_distance,
            via_copper_layers,
            segment_to_segment_distance,
            pad_copper_layers,
            point_to_pad_distance,
            segment_pad_gap,
            pad_unflashed_layers,
            copper_reaches_pad_hole,
            pad_is_plated_through,
            pad_drill_capsule,
        )
    return _FNC_DEPS


def _fast_net_components(
    segs: Sequence[Segment],
    vias: Sequence,
    pads: Sequence,
    copper_layers: Sequence[str],
    tol: float,
) -> Tuple[List[Tuple[List, List[Segment], List]], int]:
    """O(n) spatial-bucket union-find over a single net's (pads, segs, vias).

    Returns (pad_bearing_components, padless_component_count).
    """
    (
        point_to_segment_distance,
        via_copper_layers,
        _fnc_s2s,
        pad_copper_layers,
        point_to_pad_distance,
        segment_pad_gap,
        _fnc_unfl,
        _fnc_hole_ok,
        _fnc_is_th,
        _fnc_drill_cap,
    ) = _get_fnc_deps()

    active_pads = [p for p in pads if getattr(p, "pad_type", "") != "np_thru_hole"]
    np_ = len(active_pads)
    ns = len(segs)
    nv = len(vias)
    tot = np_ + ns + nv
    if tot == 0:
        return [], 0
    if _rust_fast_net_components is not None and len(copper_layers) <= 64 and not any(
        getattr(p, "polygons", None) or getattr(p, "trapezoid_layer_specs", None)
        or getattr(p, "trapezoid_polygons", None)
        or getattr(p, "shape", "") in ("custom", "trapezoid")
        for p in active_pads
    ):
        _lkey = tuple(copper_layers)
        _lmap = {L: i for i, L in enumerate(_lkey)}
        _lmap_get = _lmap.get
        _r_segs = [
            (s.start_x, s.start_y, s.end_x, s.end_y, (s.width or 0.2) * 0.5, _lmap_get(s.layer, 63))
            for s in segs
        ]
        _r_vias = []
        for v in vias:
            _vc = getattr(v, "_fnc_via_cache", None)
            _vsz = (getattr(v, "size", 0.6) or 0.6) * 0.5
            _vly = getattr(v, "layers", None)
            if _vc is not None and _vc[0] == _lkey and _vc[1] == _vly:
                vm = _vc[2]
            else:
                vm = 0
                for L in via_copper_layers(v, copper_layers):
                    li = _lmap_get(L)
                    if li is not None:
                        vm |= (1 << li)
                try:
                    v._fnc_via_cache = (_lkey, _vly, vm)
                except Exception:
                    pass
            _r_vias.append((v.x, v.y, _vsz, vm))
        _r_pads = []
        for pd in active_pads:
            _pc = getattr(pd, "_fnc_pad_cache", None)
            _ppos = (pd.global_x, pd.global_y, pd.size_x, pd.size_y)
            if _pc is not None and _pc[0] == _lkey and _pc[1] == _ppos:
                _r_pads.append(_pc[2])
                continue
            _unfl = _fnc_unfl(pd, copper_layers)
            pls = set(pad_copper_layers(pd, copper_layers)) - _unfl
            fm = 0
            for L in pls:
                li = _lmap_get(L)
                if li is not None:
                    fm |= (1 << li)
            is_th_p = _fnc_is_th(pd)
            dr_r = (getattr(pd, "drill", 0.0) or 0.0) * 0.5
            if is_th_p and dr_r > 0.0:
                _ca, _cb, _cr = _fnc_drill_cap(pd)
            else:
                _ca = _cb = (pd.global_x, pd.global_y)
                _cr = 0.0
            pr = _pad_conservative_radius(pd, _ca, _cb, _cr) + 0.30
            sh = getattr(pd, "shape", "rect")
            sc = 1 if sh == "circle" else (2 if sh == "oval" else (3 if sh == "roundrect" else 0))
            _packed = (
                (pd.global_x, pd.global_y, float(pd.size_x), float(pd.size_y), sc,
                 float(getattr(pd, "roundrect_rratio", 0.0) or 0.0),
                 float(getattr(pd, "rect_rotation", 0.0) or 0.0), float(pr)),
                (fm, bool(is_th_p), float(_ca[0]), float(_ca[1]), float(_cb[0]), float(_cb[1]), float(_cr)),
            )
            try:
                pd._fnc_pad_cache = (_lkey, _ppos, _packed)
            except Exception:
                pass
            _r_pads.append(_packed)
        p_roots, s_roots, v_roots = _rust_fast_net_components(_r_segs, _r_vias, _r_pads, float(tol))
        comps_r: Dict[int, Tuple[List, List[Segment], List]] = {}
        for pd, r in zip(active_pads, p_roots):
            c = comps_r.get(r)
            if c is None:
                comps_r[r] = ([pd], [], [])
            else:
                c[0].append(pd)
        padless_r = set()
        for s, r in zip(segs, s_roots):
            c = comps_r.get(r)
            if c is not None:
                c[1].append(s)
            else:
                padless_r.add(r)
        for v, r in zip(vias, v_roots):
            c = comps_r.get(r)
            if c is not None:
                c[2].append(v)
            else:
                padless_r.add(r)
        return list(comps_r.values()), len(padless_r)

    par = list(range(tot))

    def _find(x: int) -> int:
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            par[ra] = rb

    cell = 2.0
    inv_cell = 0.5
    seg_grid: Dict[Tuple[str, int, int], List[int]] = defaultdict(list)
    seg_boxes: List[Tuple[float, float, float, float, float]] = []
    for i, s in enumerate(segs):
        hw_s = (s.width or 0.2) * 0.5
        hw = hw_s + tol + 0.05
        sx0, sx1 = (s.start_x, s.end_x) if s.start_x <= s.end_x else (s.end_x, s.start_x)
        sy0, sy1 = (s.start_y, s.end_y) if s.start_y <= s.end_y else (s.end_y, s.start_y)
        seg_boxes.append((sx0, sx1, sy0, sy1, hw_s))
        gx0 = int(math.floor((sx0 - hw) * inv_cell))
        gx1 = int(math.floor((sx1 + hw) * inv_cell))
        gy0 = int(math.floor((sy0 - hw) * inv_cell))
        gy1 = int(math.floor((sy1 + hw) * inv_cell))
        sl = s.layer
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                seg_grid[(sl, gx, gy)].append(i)

    # 1. Segment-segment contacts on same layer
    for i, si in enumerate(segs):
        hwi = seg_boxes[i][4]
        sl = si.layer
        for px, py in ((si.start_x, si.start_y), (si.end_x, si.end_y)):
            bx, by = int(math.floor(px * inv_cell)), int(math.floor(py * inv_cell))
            for j in seg_grid.get((sl, bx, by), ()):
                if j == i or _find(np_ + i) == _find(np_ + j):
                    continue
                bx0, bx1, by0, by1, hwj = seg_boxes[j]
                r = hwi + hwj + tol
                if px < bx0 - r or px > bx1 + r or py < by0 - r or py > by1 + r:
                    continue
                sj = segs[j]
                if point_to_segment_distance(px, py, sj.start_x, sj.start_y, sj.end_x, sj.end_y) <= r:
                    _union(np_ + i, np_ + j)

    # Precompute pad metadata once + spatial grid for via-pad contacts
    pad_meta = []
    _use_fnc_pgrid = np_ > 16
    _fnc_pgrid: Dict[Tuple[int, int], List[Tuple]] = defaultdict(list)
    for p_i, pd in enumerate(active_pads):
        _unfl = _fnc_unfl(pd, copper_layers)
        pls = set(pad_copper_layers(pd, copper_layers)) - _unfl
        is_th_p = _fnc_is_th(pd)
        dr_r = (getattr(pd, "drill", 0.0) or 0.0) * 0.5
        if is_th_p and dr_r > 0.0:
            _ca, _cb, _cr = _fnc_drill_cap(pd)
        else:
            _ca = _cb = (pd.global_x, pd.global_y)
            _cr = 0.0
        pr = _pad_conservative_radius(pd, _ca, _cb, _cr) + 0.30
        ent = (p_i, pd, pd.global_x, pd.global_y, pls, is_th_p, dr_r, _ca, _cb, _cr, pr)
        pad_meta.append(ent)
        if _use_fnc_pgrid:
            for gx in range(int(math.floor((pd.global_x - pr) * inv_cell)), int(math.floor((pd.global_x + pr) * inv_cell)) + 1):
                for gy in range(int(math.floor((pd.global_y - pr) * inv_cell)), int(math.floor((pd.global_y + pr) * inv_cell)) + 1):
                    _fnc_pgrid[(gx, gy)].append(ent)

    # 2. Via-segment and via-pad contacts restricted to via_copper_layers & flashed/hole-only pad layers (B4a)
    for k, v in enumerate(vias):
        v_ls = set(via_copper_layers(v, copper_layers))
        vr = (getattr(v, "size", 0.6) or 0.6) * 0.5
        vx, vy = v.x, v.y
        bx, by = int(math.floor(vx * inv_cell)), int(math.floor(vy * inv_cell))
        vk_idx = np_ + ns + k
        for L in v_ls:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for i in seg_grid.get((L, bx + dx, by + dy), ()):
                        if _find(vk_idx) == _find(np_ + i):
                            continue
                        bx0, bx1, by0, by1, hw_s = seg_boxes[i]
                        r = vr + hw_s + tol
                        if vx < bx0 - r or vx > bx1 + r or vy < by0 - r or vy > by1 + r:
                            continue
                        s = segs[i]
                        if point_to_segment_distance(vx, vy, s.start_x, s.start_y, s.end_x, s.end_y) <= r:
                            _union(vk_idx, np_ + i)
        if _use_fnc_pgrid:
            _seen_vp: Set[int] = set()
            _p_iter = []
            for gx in range(int(math.floor((vx - vr) * inv_cell)), int(math.floor((vx + vr) * inv_cell)) + 1):
                for gy in range(int(math.floor((vy - vr) * inv_cell)), int(math.floor((vy + vr) * inv_cell)) + 1):
                    for ent in _fnc_pgrid.get((gx, gy), ()):
                        if ent[0] not in _seen_vp:
                            _seen_vp.add(ent[0])
                            _p_iter.append(ent)
        else:
            _p_iter = pad_meta
        for p_i, pd, pdx, pdy, pls, is_th_p, dr_r, _ca, _cb, _cr, pr in _p_iter:
            if abs(vx - pdx) > pr + vr or abs(vy - pdy) > pr + vr:
                continue
            if v_ls & pls:
                if point_to_pad_distance(vx, vy, pd) <= vr + 1e-4:
                    _union(vk_idx, p_i)
            elif is_th_p and dr_r > 0.0:
                if _fnc_hole_ok(vx, vy, vr + 1e-4, pd):
                    _union(vk_idx, p_i)

    # 3. Pad-segment physical copper contacts (<= hw + 1e-4 flashed; drill capsule on unflashed TH)
    for p_i, pd, pdx, pdy, pls, is_th_p, dr_r, _ca, _cb, _cr, pr in pad_meta:
        if not pls and not (is_th_p and _cr > 0.0):
            continue
        gx0 = int(math.floor((pdx - pr) * inv_cell))
        gx1 = int(math.floor((pdx + pr) * inv_cell))
        gy0 = int(math.floor((pdy - pr) * inv_cell))
        gy1 = int(math.floor((pdy + pr) * inv_cell))
        scan_ls = copper_layers if (is_th_p and _cr > 0.0) else pls
        for L in scan_ls:
            is_fl = L in pls
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for i in seg_grid.get((L, gx, gy), ()):
                        if _find(p_i) == _find(np_ + i):
                            continue
                        bx0, bx1, by0, by1, hw = seg_boxes[i]
                        if pdx < bx0 - pr - hw or pdx > bx1 + pr + hw or pdy < by0 - pr - hw or pdy > by1 + pr + hw:
                            continue
                        s = segs[i]
                        if is_fl:
                            if segment_pad_gap(s.start_x, s.start_y, s.end_x, s.end_y, pd) <= hw + 1e-4:
                                _union(p_i, np_ + i)
                        elif _fnc_s2s(
                            s.start_x, s.start_y, s.end_x, s.end_y,
                            _ca[0], _ca[1], _cb[0], _cb[1],
                        ) <= _cr + hw + 1e-4:
                            _union(p_i, np_ + i)

    comps: Dict[int, Tuple[List, List[Segment], List]] = {}
    for p_i, pd in enumerate(active_pads):
        r = _find(p_i)
        comps.setdefault(r, ([], [], []))[0].append(pd)
    for i, s in enumerate(segs):
        r = _find(np_ + i)
        comps.setdefault(r, ([], [], []))[1].append(s)
    for k, v in enumerate(vias):
        r = _find(np_ + ns + k)
        comps.setdefault(r, ([], [], []))[2].append(v)

    pad_comps = [c for c in comps.values() if c[0]]
    padless_cnt = sum(1 for c in comps.values() if not c[0])
    return pad_comps, padless_cnt

def _prune_redundant_vias(
    pcb_data,
    *,
    scope_net_ids: Optional[Set[int]],
    zoned_nets: Set[int],
    skip_set: Set[int],
    copper_layers: List[str],
    keep_input_copper: bool,
    routed_seg_ids: Set[int],
    routed_via_ids: Set[int],
    board_seg_to_wl: Dict[int, int],
    board_via_to_wl: Dict[int, int],
    removed_routed_seg_ids: Set[int],
    removed_routed_via_ids: Set[int],
    orig_segs_to_remove: List[Segment],
    orig_vias_to_remove: List,
    tol: float,
    locked_fn: Callable,
    soft_joint_pairs_fn: Callable,
    dangling_end_count_fn: Callable,
    via_support_ok_fn: Callable,
    invalidate_caches_fn: Callable,
    target_net_ids: Optional[Set[int]] = None,
) -> Tuple[int, int, Set[int], float]:
    """Delete redundant vias (THT-bridged or parallel mesh vias) with strict topology & connectivity gates."""
    from geometry_utils import point_to_segment_distance
    from kicad_parser import pad_is_plated_through
    from check_drc import point_to_pad_distance, pad_copper_layers
    from check_connected import check_net_connectivity
    from check_weird import via_support_parts

    pruned_ops = 0
    vias_done = 0
    nets_changed: Set[int] = set()
    saved_bcu_mm = 0.0

    segs_by_net: Dict[int, List[Segment]] = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)
    vias_by_net: Dict[int, List] = defaultdict(list)
    for v in pcb_data.vias:
        if scope_net_ids is None or v.net_id in scope_net_ids:
            vias_by_net[v.net_id].append(v)

    def _modifiable_seg(s: Segment) -> bool:
        return not (
            getattr(s, "graphic", False)
            or locked_fn(s)
            or (keep_input_copper and id(s) not in routed_seg_ids)
        )

    def _droppable_via(v) -> bool:
        return not (
            locked_fn(v)
            or (keep_input_copper and id(v) not in routed_via_ids)
        )

    iter_nets = sorted(vias_by_net) if target_net_ids is None else sorted(set(vias_by_net) & target_net_ids)
    for net_id in iter_nets:
        if net_id == 0 or net_id in zoned_nets or net_id in skip_set:
            continue
        net_vias = list(vias_by_net[net_id])
        net_segs = list(segs_by_net.get(net_id, []))
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        if not net_vias or len(net_pads) < 2:
            continue
        has_th = any(
            getattr(p, "pad_type", "") != "np_thru_hole" and pad_is_plated_through(p)
            for p in net_pads
        )
        if len(net_vias) < 2 and not has_th:
            continue

        for _round in range(len(net_vias)):
            changed = False
            base_pcomps, base_padless = _fast_net_components(
                net_segs, net_vias, net_pads, copper_layers, tol
            )
            if len(base_pcomps) != 1:
                break
            base_conn = None
            base_soft = None
            base_dangles = None
            base_cyc = None
            base_cu_comps = None

            for v in list(net_vias):
                if not _droppable_via(v):
                    continue
                trial_vias = [vv for vv in net_vias if vv is not v]

                # Candidate drop sets: (1) zero-seg deletion, (2) trim 1-leg padless stub on v
                drop_cands: List[List[Segment]] = [[]]
                from geometry_utils import via_copper_layers as _prv_vcu
                v_cu_ls = set(_prv_vcu(v, copper_layers))
                vr = (getattr(v, "size", 0.6) or 0.6) / 2.0
                inc_by_l: Dict[str, List[Segment]] = defaultdict(list)
                for s in net_segs:
                    if s.layer not in v_cu_ls:
                        continue
                    if point_to_segment_distance(
                        v.x, v.y, s.start_x, s.start_y, s.end_x, s.end_y
                    ) <= vr + (s.width or 0.0) / 2.0 + tol:
                        inc_by_l[s.layer].append(s)
                for L_s, ls in inc_by_l.items():
                    if len(ls) == 1 and _modifiable_seg(ls[0]):
                        stub = [ls[0]]
                        stub_ids = {id(ls[0])}
                        px, py = v.x, v.y
                        cur_s = ls[0]
                        valid_stub = True
                        for _st in range(6):
                            ds = math.hypot(cur_s.start_x - px, cur_s.start_y - py)
                            de = math.hypot(cur_s.end_x - px, cur_s.end_y - py)
                            nx, ny = (cur_s.end_x, cur_s.end_y) if ds <= de else (cur_s.start_x, cur_s.start_y)
                            hw = (cur_s.width or 0.2) / 2.0
                            if any(
                                getattr(p, "pad_type", "") != "np_thru_hole"
                                and L_s in pad_copper_layers(p, copper_layers)
                                and point_to_pad_distance(nx, ny, p) <= hw + tol
                                for p in net_pads
                            ):
                                valid_stub = False
                                break
                            if any(
                                ov is not v
                                and math.hypot(ov.x - nx, ov.y - ny) <= (getattr(ov, "size", 0.6) or 0.6) / 2.0 + hw + tol
                                for ov in net_vias
                            ):
                                valid_stub = False
                                break
                            nxt = [
                                cs for cs in net_segs
                                if cs.layer == L_s and id(cs) not in stub_ids
                                and (math.hypot(cs.start_x - nx, cs.start_y - ny) <= tol
                                     or math.hypot(cs.end_x - nx, cs.end_y - ny) <= tol)
                            ]
                            if len(nxt) == 0:
                                break
                            if len(nxt) == 1 and _modifiable_seg(nxt[0]):
                                stub.append(nxt[0])
                                stub_ids.add(id(nxt[0]))
                                cur_s = nxt[0]
                                px, py = nx, ny
                                continue
                            break
                        if valid_stub and stub:
                            drop_cands.append(stub)

                chosen_drop: Optional[List[Segment]] = None
                for drop_segs in drop_cands:
                    drop_ids = {id(s) for s in drop_segs}
                    trial_segs = [s for s in net_segs if id(s) not in drop_ids]
                    t_pcomps, t_padless = _fast_net_components(
                        trial_segs, trial_vias, net_pads, copper_layers, tol
                    )
                    if len(t_pcomps) != 1 or t_padless > base_padless:
                        continue
                    if base_conn is None:
                        base_conn = check_net_connectivity(
                            net_id, net_segs, net_vias, net_pads, unflashed_hole_only=True
                        )
                        if base_conn.get("connected") is False:
                            break
                        base_soft = soft_joint_pairs_fn(net_segs, net_vias, net_pads)
                        base_dangles = dangling_end_count_fn(net_segs, net_vias, net_pads)
                        base_cyc, base_cu_comps = _build_net_topology(
                            net_segs, net_vias, net_pads, copper_layers, tol
                        )

                    after_conn = check_net_connectivity(
                        net_id, trial_segs, trial_vias, net_pads, unflashed_hole_only=True
                    )
                    if not (after_conn.get("connected")
                            and (after_conn.get("num_components") or 1) <= (base_conn.get("num_components") or 1)
                            and len(after_conn.get("disconnected_pads") or []) <= len(base_conn.get("disconnected_pads") or [])):
                        continue
                    if soft_joint_pairs_fn(trial_segs, trial_vias, net_pads) - base_soft:
                        continue
                    if dangling_end_count_fn(trial_segs, trial_vias, net_pads) > base_dangles:
                        continue
                    base_sup = _safe_via_support_counts(
                        trial_vias, net_segs, net_pads, copper_layers, via_support_parts
                    )
                    if not via_support_ok_fn(trial_segs, trial_vias, net_pads, base_sup):
                        continue
                    sup_lost = not _safe_via_support_guard(
                        trial_vias, base_sup, trial_segs, net_pads, copper_layers, via_support_parts
                    )
                    if sup_lost:
                        continue
                    after_cyc, after_cu_comps = _build_net_topology(
                        trial_segs, trial_vias, net_pads, copper_layers, tol
                    )
                    if after_cyc > base_cyc or after_cu_comps > base_cu_comps:
                        continue
                    chosen_drop = drop_segs
                    break

                if base_conn is not None and base_conn.get("connected") is False:
                    break
                if chosen_drop is not None:
                    drop_ids = {id(s) for s in chosen_drop}
                    for ds in chosen_drop:
                        if id(ds) in routed_seg_ids:
                            removed_routed_seg_ids.add(id(ds))
                            _wls = board_seg_to_wl.get(id(ds))
                            if _wls is not None:
                                removed_routed_seg_ids.add(_wls)
                        else:
                            orig_segs_to_remove.append(ds)
                        if ds.layer == "B.Cu":
                            saved_bcu_mm += _seg_len(ds)
                    if id(v) in routed_via_ids:
                        removed_routed_via_ids.add(id(v))
                        _wlv = board_via_to_wl.get(id(v))
                        if _wlv is not None:
                            removed_routed_via_ids.add(_wlv)
                    else:
                        orig_vias_to_remove.append(v)

                    if drop_ids:
                        pcb_data.segments = [s for s in pcb_data.segments if id(s) not in drop_ids]
                    pcb_data.vias = [vv for vv in pcb_data.vias if vv is not v]
                    invalidate_caches_fn()

                    net_segs = [s for s in net_segs if id(s) not in drop_ids]
                    net_vias = trial_vias
                    pruned_ops += 1
                    vias_done += 1
                    nets_changed.add(net_id)
                    changed = True
                    break
            if not changed:
                break

    return pruned_ops, vias_done, nets_changed, saved_bcu_mm


def _path_to_snapped_segs(
    path: Sequence[Tuple[int, int, int]],
    coord,
    layer_name: str,
    width: float,
    net_id: int,
    exact_src: Tuple[float, float],
    exact_dst: Tuple[float, float],
    clears_fn: Callable,
) -> Optional[List[Segment]]:
    """Convert single-layer grid path to collinear-merged Segments snapped cleanly to exact endpoints."""
    if not path or len(path) < 2:
        return None
    pts: List[Tuple[float, float]] = [coord.to_float(path[0][0], path[0][1])]
    cur_start = path[0]
    for idx in range(1, len(path) - 1):
        p_cur = path[idx]
        p_nxt = path[idx + 1]
        dx1 = p_cur[0] - cur_start[0]
        dy1 = p_cur[1] - cur_start[1]
        dx2 = p_nxt[0] - p_cur[0]
        dy2 = p_nxt[1] - p_cur[1]
        if dx1 * dy2 != dy1 * dx2:
            pts.append(coord.to_float(p_cur[0], p_cur[1]))
            cur_start = p_cur
    pts.append(coord.to_float(path[-1][0], path[-1][1]))

    def _build_segs(plist: List[Tuple[float, float]]) -> List[Segment]:
        clean: List[Tuple[float, float]] = []
        for pt in plist:
            if not clean or math.hypot(pt[0] - clean[-1][0], pt[1] - clean[-1][1]) > 1e-4:
                clean.append(pt)
        if len(clean) < 2:
            return []
        merged = [clean[0]]
        for k in range(1, len(clean) - 1):
            ax, ay = merged[-1]
            bx, by = clean[k]
            cx, cy = clean[k + 1]
            v1x, v1y = bx - ax, by - ay
            v2x, v2y = cx - bx, cy - by
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 > 1e-6 and l2 > 1e-6:
                cross = abs(v1x * v2y - v1y * v2x) / (l1 * l2)
                dot = (v1x * v2x + v1y * v2y) / (l1 * l2)
                if cross < 1e-4 and dot > 0.0:
                    continue
            merged.append(clean[k])
        merged.append(clean[-1])
        out: List[Segment] = []
        for k in range(len(merged) - 1):
            x0, y0 = merged[k]
            x1, y1 = merged[k + 1]
            if math.hypot(x1 - x0, y1 - y0) > 1e-5:
                out.append(Segment(
                    start_x=round(x0, 4), start_y=round(y0, 4),
                    end_x=round(x1, 4), end_y=round(y1, 4),
                    width=width, layer=layer_name, net_id=net_id,
                ))
        return out

    # Option 1: Direct endpoint replacement (avoids short micro-stubs if clear)
    direct_pts = list(pts)
    if math.hypot(exact_src[0] - direct_pts[0][0], exact_src[1] - direct_pts[0][1]) <= 0.18:
        direct_pts[0] = exact_src
    else:
        direct_pts = [exact_src] + direct_pts
    if math.hypot(exact_dst[0] - direct_pts[-1][0], exact_dst[1] - direct_pts[-1][1]) <= 0.18:
        direct_pts[-1] = exact_dst
    else:
        direct_pts = direct_pts + [exact_dst]
    cand1 = _build_segs(direct_pts)
    if cand1 and all(
        clears_fn(s.start_x, s.start_y, s.end_x, s.end_y, layer_name, net_id, s.width)
        for s in cand1
    ):
        return cand1

    # Option 2: Explicit snap legs to grid endpoints
    cand2 = _build_segs([exact_src] + pts + [exact_dst])
    if cand2 and all(
        clears_fn(s.start_x, s.start_y, s.end_x, s.end_y, layer_name, net_id, s.width)
        for s in cand2
    ):
        return cand2
    return None


def _steiner_zero_via_bridge_cut(
    pcb_data,
    *,
    scope_net_ids: Optional[Set[int]],
    zoned_nets: Set[int],
    skip_set: Set[int],
    copper_layers: List[str],
    allowed_set: Set[str],
    keep_input_copper: bool,
    routed_seg_ids: Set[int],
    routed_via_ids: Set[int],
    board_seg_to_wl: Dict[int, int],
    board_via_to_wl: Dict[int, int],
    removed_routed_seg_ids: Set[int],
    removed_routed_via_ids: Set[int],
    orig_segs_to_remove: List[Segment],
    orig_vias_to_remove: List,
    added_all: List[Segment],
    tol: float,
    locked_fn: Callable,
    clears_fn: Callable,
    same_net_clean_fn: Callable,
    segs_overlap_pour_fn: Callable,
    pt_in_pour_fn: Callable,
    pour_polys_by_layer: Dict,
    soft_joint_pairs_fn: Callable,
    dangling_end_count_fn: Callable,
    via_support_ok_fn: Callable,
    invalidate_caches_fn: Callable,
    layer_cost_map: Dict[str, float],
    layer_width_fn: Optional[Callable] = None,
    via_cost_mm: float = 22.5,
    max_rounds: int = 3,
    time_budget_s: float = 3.5,
    search_clearance: Optional[float] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    board_edge_clearance: float = 0.0,
    obs_config: Optional[object] = None,
) -> Tuple[int, int, Set[int], float]:
    """Pure 0-new-via Rust single-layer Steiner bridge-cut & whole-net via elimination."""
    if max_rounds <= 0 or len(copper_layers) < 2 or len(copper_layers) > 4:
        return 0, 0, set(), 0.0

    try:
        import obstacle_map as _om
        import routing_defaults as _rdef_st
        from grid_router import GridRouter, GridObstacleMap as _StGridOM
        from routing_config import GridRouteConfig, GridCoord
    except Exception:
        return 0, 0, set(), 0.0

    import time as _time
    import numpy as _np_sn
    from geometry_utils import point_to_segment_distance, via_copper_layers
    from check_drc import point_to_pad_distance, segment_pad_gap, pad_copper_layers
    from check_connected import check_net_connectivity
    from check_weird import via_support_parts

    # Deterministic virtual clock (solo-equivalent seconds from Rust A* iters +
    # obstacle-map builds) so parallel runs (-j 8) produce identical copper
    # instead of truncating mid-net under CPU contention. Wall-clock fuse still
    # guards pathological boards.
    _WORK_UNITS_PER_S = 2_200_000.0
    _work_units = [0.0]
    _wall_fuse = _time.monotonic() + (
        max(25.0, float(time_budget_s) * 5.0) if float(time_budget_s) > 0.0 else 0.0
    )

    def _vnow() -> float:
        if _time.monotonic() >= _wall_fuse:
            return float(time_budget_s) + 1.0
        return _work_units[0] / _WORK_UNITS_PER_S

    deadline = float(time_budget_s)
    lc_map = layer_cost_map or {}
    pours = pour_polys_by_layer or {}
    th_rich_2l = _is_th_rich_unpoured_2l(pcb_data, copper_layers, pours, lc_map)
    search_clr = (
        float(search_clearance)
        if (search_clearance is not None and float(search_clearance) > 0.0)
        else _infer_search_clearance(pcb_data)
    )
    nc_map = net_clearances or {}
    layer_to_idx = {L: i for i, L in enumerate(copper_layers)}
    bi_st = getattr(pcb_data, "board_info", None)
    bnds_st = getattr(bi_st, "board_bounds", None) if bi_st is not None else None
    b_area_st = (
        abs(float(bnds_st[2]) - float(bnds_st[0])) * abs(float(bnds_st[3]) - float(bnds_st[1]))
        if (bnds_st is not None and len(bnds_st) == 4)
        else 5000.0
    )
    gstep = 0.05 if (b_area_st <= 2200.0 and search_clr <= 0.20) else 0.1
    coord = GridCoord(gstep)
    _sl_routers: Dict[int, object] = {}

    def _layer_eligible(L_dst: str, min_src_cost: float) -> bool:
        if L_dst not in allowed_set or L_dst not in layer_to_idx:
            return False
        c_dst = float(lc_map.get(L_dst, 1.0))
        if c_dst < 0.0:
            return False
        if c_dst > min_src_cost + 1e-9:
            if c_dst > 3.5 + 1e-9 or bool(pours.get(L_dst)):
                return False
        if len(copper_layers) == 2 and L_dst == "B.Cu" and bool(pours.get("B.Cu")):
            return False
        return True

    def _modifiable_seg(s: Segment) -> bool:
        return not (
            getattr(s, "graphic", False)
            or locked_fn(s)
            or (keep_input_copper and id(s) not in routed_seg_ids)
        )

    def _droppable_via(v) -> bool:
        return not (
            locked_fn(v)
            or (keep_input_copper and id(v) not in routed_via_ids)
        )

    ops_done = 0
    vias_done = 0
    nets_changed: Set[int] = set()
    saved_bcu_mm = 0.0

    # Incremental per-(tw, net_sclr) obstacle template cache using Rust
    # merge_blocked_from / subtract_counts: serves every net in ~0.06ms (even on
    # boards with footprint graphic copper like tigard/watchy where obstacle_map's
    # built-in template bails out!) and updates incrementally on commits.
    _has_441_pad = False
    for _ps441 in (getattr(pcb_data, "pads_by_net", None) or {}).values():
        for _p441 in _ps441:
            _dr441 = float(getattr(_p441, "drill", 0.0) or 0.0)
            if _dr441 > 0.0 and getattr(_p441, "pad_type", "") != "np_thru_hole":
                if max(float(getattr(_p441, "size_x", 0.0) or 0.0), float(getattr(_p441, "size_y", 0.0) or 0.0)) < _dr441:
                    _has_441_pad = True
                    break
        if _has_441_pad:
            break

    # Exclude nets that own net-tagged filled graphics (#1181) from the candidate
    # group so their canonical filled interior is stamped in _tpl_base for foreign
    # nets and routed via single-net build_base_obstacle_map for themselves.
    _filled_graphic_nids: Set[int] = set()
    try:
        from check_drc import filled_graphic_shapes as _st_filled_shapes
        for _fsh in (_st_filled_shapes(pcb_data) or ()):
            _fnid = int(getattr(_fsh, "net_id", 0) or 0)
            if _fnid > 0:
                _filled_graphic_nids.add(_fnid)
    except Exception:
        _filled_graphic_nids = set()

    # Check net-tie corridors BEFORE excluding any candidate group (mirrors
    # obstacle_map.py:386 so paired net-tie partners never miss tie lifting).
    _has_net_ties = False
    try:
        _tie_probe_cfg = GridRouteConfig(
            layers=list(copper_layers),
            layer_costs=[max(1.0, float(lc_map.get(L, 1.0))) for L in copper_layers],
            track_width=0.2,
            clearance=search_clr,
            net_clearances=dict(nc_map),
            board_edge_clearance=max(float(board_edge_clearance or 0.0), search_clr),
            via_size=0.5,
            via_drill=0.3,
            grid_step=gstep,
        )
        if _om._compute_net_tie_corridors(pcb_data, _tie_probe_cfg, coord):
            _has_net_ties = True
    except Exception:
        _has_net_ties = True

    _tpl_eligible_board = (
        hasattr(_StGridOM, "merge_blocked_from")
        and hasattr(_StGridOM, "subtract_counts")
        and not _has_441_pad
        and not _has_net_ties
        and not getattr(pcb_data, "sense_branches", None)
        and not (obs_config is not None and (
            getattr(obs_config, "pour_barriers", None)
            or getattr(obs_config, "net_via_sizes", None)
            or getattr(getattr(obs_config, "rules", None), "rules", None)
        ))
    )
    # key: (float(tw), float(net_sclr)) -> {'tpl': GridObstacleMap, 'net_oms': {nid: GridObstacleMap},
    #                                       'own_lift': dict, 'own_vlift': dict, 'ncfg': GridRouteConfig}
    _st_tpl_cache: Dict[Tuple[float, float], Dict] = {}
    _st_tpl_disabled = [False]
    _st_diag_margin = float(getattr(_rdef_st, "DIAGONAL_MARGIN", 0.25))

    def _st_add_vias_no_h2h(nom, vias_list, ncfg_m) -> None:
        # Stamp via copper (track + via-via) without re-stamping static drill
        # _via_h2h_cells that build_base_obstacle_map already placed in _tpl_base.
        _n_lay = len(ncfg_m.layers)
        for _vv in vias_list:
            _vsize = _vv.size if hasattr(_vv, "size") and _vv.size > 0 else ncfg_m.via_size
            _vclr = ncfg_m.obstacle_clearance(getattr(_vv, "net_id", 0))
            _vt_exp = _om._via_track_expansion_per_layer(_vsize, ncfg_m, coord, _vclr, 0.0)
            _vv_mm = _vsize / 2.0 + ncfg_m.via_size / 2.0 + ncfg_m.stack_clearance(_vclr)
            _vv_exp = max(1.0, _vv_mm * coord.inv_step)
            _om._add_via_obstacle(
                nom, _vv, coord, _n_lay, _vt_exp, _vv_exp,
                _st_diag_margin, routing_layers=ncfg_m.layers,
            )

    def _st_build_net_om(nid_m: int, ncfg_m) -> object:
        nom = _StGridOM(len(copper_layers))
        _om.add_net_pads_as_obstacles(nom, pcb_data, nid_m, ncfg_m)
        ns_m = [s for s in pcb_data.segments if s.net_id == nid_m]
        if ns_m:
            _om.add_segments_list_as_obstacles(nom, ns_m, ncfg_m)
        nv_m = [v for v in pcb_data.vias if v.net_id == nid_m]
        if nv_m:
            _st_add_vias_no_h2h(nom, nv_m, ncfg_m)
        return nom

    def _st_tpl_on_commit(committed_nid: int, removed_vias=()) -> None:
        if not _st_tpl_cache:
            return
        for _tk in list(_st_tpl_cache.keys()):
            _ent = _st_tpl_cache[_tk]
            _noms = _ent["net_oms"]
            if committed_nid in _noms:
                try:
                    _old_nom = _noms[committed_nid]
                    _new_nom = _st_build_net_om(committed_nid, _ent["ncfg"])
                    _ent["tpl"].subtract_counts(_old_nom)
                    _ent["tpl"].merge_blocked_from(_new_nom)
                    for _rv in removed_vias:
                        _h2h_rv = _om._via_h2h_cells(_rv, _ent["ncfg"], coord)
                        if _h2h_rv is not None:
                            _ent["tpl"].remove_blocked_vias_batch(_h2h_rv)
                    _noms[committed_nid] = _new_nom
                except Exception:
                    _st_tpl_cache.pop(_tk, None)
            else:
                _st_tpl_cache.pop(_tk, None)

    for _outer in range(max_rounds):
        if _vnow() >= deadline:
            break
        outer_changed = False

        segs_by_net_st: Dict[int, List[Segment]] = defaultdict(list)
        for _sg_st in pcb_data.segments:
            if scope_net_ids is None or _sg_st.net_id in scope_net_ids:
                segs_by_net_st[_sg_st.net_id].append(_sg_st)
        vias_by_net: Dict[int, List] = defaultdict(list)
        for v in pcb_data.vias:
            if scope_net_ids is None or v.net_id in scope_net_ids:
                vias_by_net[v.net_id].append(v)

        cand_nets = sorted(
            [
                (len(vs), nid)
                for nid, vs in vias_by_net.items()
                if nid > 0 and nid not in zoned_nets and nid not in skip_set
            ],
            key=lambda t: (-t[0], t[1]),
        )

        n_cand_nets = len(cand_nets)
        _cand_nids_by_clr: Dict[float, List[int]] = defaultdict(list)
        for _cnv, _cnid in cand_nets:
            if _cnid in _filled_graphic_nids:
                continue
            _c_sclr = float(max(search_clr, float(nc_map.get(_cnid, search_clr) or search_clr)))
            _cand_nids_by_clr[_c_sclr].append(_cnid)
        for _net_idx, (_init_nv, net_id) in enumerate(cand_nets):
            now_t = _vnow()
            if now_t >= deadline:
                break
            rem_nets = max(1, n_cand_nets - _net_idx)
            net_slice = max(0.35, min(1.5, ((deadline - now_t) / float(rem_nets)) * 2.8))
            net_deadline = min(deadline, now_t + net_slice)
            net_pads = [
                p for p in (pcb_data.pads_by_net.get(net_id, ()) or ())
                if getattr(p, "pad_type", "") != "np_thru_hole"
            ]
            if len(net_pads) < 2:
                continue

            net_sclr = float(max(search_clr, float(nc_map.get(net_id, search_clr) or search_clr)))
            _init_n_segs = segs_by_net_st.get(net_id) or []
            _init_n_vias = vias_by_net.get(net_id) or []
            if not _init_n_vias or not _init_n_segs or not any(_droppable_via(v) for v in _init_n_vias):
                continue

            obs_by_tw: Dict[float, object] = {}

            _SENTINEL = object()
            _MUTATED_PCB_ATTRS = (
                "_net_tie_lift",
                "_net_tie_price",
                "_graphic_own_pad_lift",
                "_graphic_own_pad_via_lift",
            )

            def _get_obs(tw: float):
                k_tw = float(tw)
                if k_tw in obs_by_tw:
                    return obs_by_tw[k_tw]
                _h2h = float(getattr(obs_config, "hole_to_hole_clearance", 0.2) or 0.2) if obs_config is not None else 0.2
                _bga_z = list(getattr(obs_config, "bga_exclusion_zones", None) or []) if obs_config is not None else []
                _rules_o = getattr(obs_config, "rules", None) if obs_config is not None else None
                ncfg = GridRouteConfig(
                    layers=list(copper_layers),
                    layer_costs=[max(1.0, float(lc_map.get(L, 1.0))) for L in copper_layers],
                    track_width=k_tw,
                    clearance=net_sclr,
                    net_clearances=dict(nc_map),
                    board_edge_clearance=max(float(board_edge_clearance or 0.0), net_sclr),
                    hole_to_hole_clearance=_h2h,
                    bga_exclusion_zones=_bga_z,
                    via_size=0.5,
                    via_drill=0.3,
                    via_cost=250,
                    grid_step=gstep,
                    max_iterations=20000,
                    direction_preference_cost=0,
                )
                if _rules_o is not None:
                    ncfg.rules = _rules_o
                # Do NOT mutate pcb_data.segments/vias before build_base_obstacle_map:
                # build_base_obstacle_map(pcb_data, ncfg, [net_id], net_clearances=nc_map)
                # already excludes net_id's copper on both template & fallback paths.
                saved_attrs = {a: getattr(pcb_data, a, _SENTINEL) for a in _MUTATED_PCB_ATTRS}
                built = None
                _grp_nids = _cand_nids_by_clr.get(net_sclr, ())
                _use_tpl = (
                    _tpl_eligible_board
                    and not _st_tpl_disabled[0]
                    and len(_grp_nids) >= 3
                    and net_id in _grp_nids
                )
                try:
                    if _use_tpl:
                        _tkey = (k_tw, net_sclr)
                        try:
                            _ent = _st_tpl_cache.get(_tkey)
                            if _ent is None:
                                _tpl_base = _om.build_base_obstacle_map(
                                    pcb_data, ncfg, list(_grp_nids), net_clearances=nc_map
                                )
                                if getattr(pcb_data, "_net_tie_lift", None):
                                    _st_tpl_disabled[0] = True
                                    _use_tpl = False
                                elif _tpl_base is not None:
                                    _own_l = dict(getattr(pcb_data, "_graphic_own_pad_lift", None) or {})
                                    _own_vl = dict(getattr(pcb_data, "_graphic_own_pad_via_lift", None) or {})
                                    _grp_set = set(_grp_nids)
                                    _by_s_g: Dict[int, List] = defaultdict(list)
                                    for _sg_g in pcb_data.segments:
                                        if _sg_g.net_id in _grp_set:
                                            _by_s_g[_sg_g.net_id].append(_sg_g)
                                    _by_v_g: Dict[int, List] = defaultdict(list)
                                    for _vg_g in pcb_data.vias:
                                        if _vg_g.net_id in _grp_set:
                                            _by_v_g[_vg_g.net_id].append(_vg_g)
                                    _noms_g: Dict[int, object] = {}
                                    for _gnid in _grp_nids:
                                        _nom = _StGridOM(len(copper_layers))
                                        _om.add_net_pads_as_obstacles(_nom, pcb_data, _gnid, ncfg)
                                        if _by_s_g.get(_gnid):
                                            _om.add_segments_list_as_obstacles(_nom, _by_s_g[_gnid], ncfg)
                                        if _by_v_g.get(_gnid):
                                            _st_add_vias_no_h2h(_nom, _by_v_g[_gnid], ncfg)
                                        _tpl_base.merge_blocked_from(_nom)
                                        _noms_g[_gnid] = _nom
                                    _ent = {
                                        "tpl": _tpl_base,
                                        "net_oms": _noms_g,
                                        "own_lift": _own_l,
                                        "own_vlift": _own_vl,
                                        "ncfg": ncfg,
                                    }
                                    if len(_st_tpl_cache) >= 6:
                                        _st_tpl_cache.pop(next(iter(_st_tpl_cache)))
                                    _st_tpl_cache[_tkey] = _ent
                            if _use_tpl and _ent is not None and net_id in _ent["net_oms"]:
                                built = _ent["tpl"].clone()
                                built.subtract_counts(_ent["net_oms"][net_id])
                                _op_cells = _ent["own_lift"].get(net_id)
                                _op_vias = _ent["own_vlift"].get(net_id)
                                if _op_cells is not None and len(_op_cells):
                                    built.remove_blocked_cell_spans_batch(_op_cells)
                                if _op_vias is not None and len(_op_vias):
                                    built.remove_blocked_via_spans_batch(_op_vias)
                        except Exception:
                            _st_tpl_cache.pop(_tkey, None)
                            _st_tpl_disabled[0] = True
                            built = None
                    if built is None:
                        built = _om.build_base_obstacle_map(
                            pcb_data, ncfg, [net_id], net_clearances=nc_map
                        )
                        if built is not None:
                            _op_cells = (getattr(pcb_data, "_graphic_own_pad_lift", None) or {}).get(net_id)
                            _op_vias = (getattr(pcb_data, "_graphic_own_pad_via_lift", None) or {}).get(net_id)
                            if _op_cells is not None and len(_op_cells):
                                built.remove_blocked_cell_spans_batch(_op_cells)
                            if _op_vias is not None and len(_op_vias):
                                built.remove_blocked_via_spans_batch(_op_vias)
                except Exception:
                    built = None
                finally:
                    for _ak, _av in saved_attrs.items():
                        if _av is _SENTINEL:
                            if hasattr(pcb_data, _ak):
                                try:
                                    delattr(pcb_data, _ak)
                                except Exception:
                                    pass
                        else:
                            setattr(pcb_data, _ak, _av)
                _work_units[0] += 25000.0
                obs_by_tw[k_tw] = built
                return built

            for _net_round in range(16):
                if _vnow() >= net_deadline:
                    break
                net_segs = list(segs_by_net_st.get(net_id) or ())
                net_vias = list(vias_by_net.get(net_id) or ())
                if not net_vias or not net_segs:
                    break
                if not any(_droppable_via(v) for v in net_vias):
                    break

                pad_layers_map = {
                    id(p): set(pad_copper_layers(p, copper_layers)) & allowed_set
                    for p in net_pads
                }

                base_conn = None
                base_soft = None
                base_dangles = None
                base_cyc = None
                base_cu_comps = None
                base_pcomps_sets = None
                base_padless = None
                base_via_sup_cache = None

                # Round-local exact clearance memo (cleared on commit)
                _clears_cache: Dict[Tuple[float, float, float, float, str, int, float], bool] = {}

                def _clears_m(x1: float, y1: float, x2: float, y2: float, layer_q: str, nid_q: int, w_q: float) -> bool:
                    ck = (x1, y1, x2, y2, layer_q, nid_q, w_q)
                    res_c = _clears_cache.get(ck)
                    if res_c is None:
                        res_c = bool(clears_fn(x1, y1, x2, y2, layer_q, nid_q, w_q))
                        _clears_cache[ck] = res_c
                    return res_c

                def _ensure_baseline() -> bool:
                    nonlocal base_conn, base_soft, base_dangles, base_cyc, base_cu_comps
                    nonlocal base_pcomps_sets, base_padless, base_via_sup_cache
                    if base_conn is None:
                        base_conn = check_net_connectivity(
                            net_id, net_segs, net_vias, net_pads, unflashed_hole_only=True
                        )
                        if base_conn.get("connected") is False:
                            return False
                        base_soft = soft_joint_pairs_fn(net_segs, net_vias, net_pads)
                        base_dangles = dangling_end_count_fn(net_segs, net_vias, net_pads)
                        base_cyc, base_cu_comps = _build_net_topology(
                            net_segs, net_vias, net_pads, copper_layers, tol
                        )
                        _b_pc, base_padless = _fast_net_components(
                            net_segs, net_vias, net_pads, copper_layers, tol
                        )
                        base_pcomps_sets = [frozenset(id(p) for p in pc[0]) for pc in _b_pc]
                        base_via_sup_cache = _safe_via_support_counts(
                            net_vias, net_segs, net_pads, copper_layers, via_support_parts
                        )
                    return base_conn.get("connected") is not False

                def _resolve_cut_widths(
                    L_dst: str,
                    ref_segs: Sequence[Segment],
                    extra_ref_segs: Optional[Sequence[Segment]] = None,
                ) -> List[float]:
                    max_w = max((s.width for s in ref_segs if s.width and s.width > 0.0), default=0.2)
                    pool = extra_ref_segs if extra_ref_segs else ref_segs
                    min_w = min((s.width for s in pool if s.width and s.width > 0.0), default=max_w)
                    if layer_width_fn is None:
                        return [max_w, min_w] if (min_w < max_w - 0.02 and min_w >= 0.10) else [max_w]
                    w_dst_floor = layer_width_fn(net_id, L_dst, 0.0)
                    if w_dst_floor is None:
                        return []
                    w_dst_f = max(0.0, float(w_dst_floor))
                    # Codex Blocker 3: NEVER emit any candidate width below the legal destination floor w_dst_f.
                    cand_ws = [max(max_w, w_dst_f)]
                    if min_w < max_w - 0.02 and min_w >= max(0.10, w_dst_f - 1e-6):
                        w_min_c = max(min_w, w_dst_f)
                        if abs(w_min_c - cand_ws[0]) > 1e-4:
                            cand_ws.append(w_min_c)
                    return cand_ws

                def _resolve_cut_width(L_dst: str, ref_segs: Sequence[Segment]) -> Optional[float]:
                    ws_c = _resolve_cut_widths(L_dst, ref_segs)
                    return ws_c[0] if ws_c else None

                def _trim_dangles_and_dead_vias(
                    base_rem_segs: List[Segment],
                    base_rem_vias: List,
                    cand_segs_in: List[Segment],
                    lifted_segs_in: Sequence[Segment],
                    lifted_vias_in: Sequence,
                ) -> Tuple[Set[int], Set[int]]:
                    """Iteratively identify newly-dangling modifiable stubs and newly-unsupported
                    droppable vias seeded ONLY from contacts lost by this cut (Codex Major 2)."""
                    extra_s: Set[int] = set()
                    extra_v: Set[int] = set()
                    cur_rem_s = list(base_rem_segs)
                    cur_rem_v = list(base_rem_vias)
                    lost_pts: List[Tuple[str, float, float, float]] = []
                    for ls_o in lifted_segs_in:
                        hr = (ls_o.width or 0.2) / 2.0 + tol + 0.05
                        lost_pts.append((ls_o.layer, ls_o.start_x, ls_o.start_y, hr))
                        lost_pts.append((ls_o.layer, ls_o.end_x, ls_o.end_y, hr))
                    for lv_o in lifted_vias_in:
                        vr_l = (getattr(lv_o, "size", 0.6) or 0.6) / 2.0 + tol + 0.05
                        for Lv in via_copper_layers(lv_o, copper_layers):
                            lost_pts.append((Lv, lv_o.x, lv_o.y, vr_l))

                    def _near_lost(layer_q: str, qx: float, qy: float, qr: float) -> bool:
                        for ll, lx, ly, lr in lost_pts:
                            if ll == layer_q and math.hypot(qx - lx, qy - ly) <= qr + lr:
                                return True
                        return False

                    for _step in range(10):
                        changed_t = False
                        all_s = cur_rem_s + cand_segs_in
                        for vv in list(cur_rem_v):
                            if not _droppable_via(vv):
                                continue
                            vv_r = (getattr(vv, "size", 0.6) or 0.6) / 2.0
                            vv_ls = via_copper_layers(vv, copper_layers)
                            if not any(_near_lost(Lv, vv.x, vv.y, vv_r) for Lv in vv_ls):
                                continue
                            _, _fx, _bs = via_support_parts(vv, all_s, net_pads, [], copper_layers)
                            if len(set(_fx) | set(_bs.values())) < 2:
                                _, _ofx, _obs = via_support_parts(vv, net_segs, net_pads, [], copper_layers)
                                if len(set(_ofx) | set(_obs.values())) >= 2:
                                    extra_v.add(id(vv))
                                    cur_rem_v = [x for x in cur_rem_v if id(x) != id(vv)]
                                    for Lv in vv_ls:
                                        lost_pts.append((Lv, vv.x, vv.y, vv_r + tol + 0.05))
                                    changed_t = True
                        for s in list(cur_rem_s):
                            if not _modifiable_seg(s):
                                continue
                            hw = (s.width or 0.2) / 2.0
                            is_dangling_end = False
                            for px, py in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
                                if not _near_lost(s.layer, px, py, hw):
                                    continue
                                if any(
                                    s.layer in pad_layers_map.get(id(pd), ())
                                    and point_to_pad_distance(px, py, pd) <= hw + 1e-4
                                    for pd in net_pads
                                ):
                                    continue
                                if any(
                                    s.layer in via_copper_layers(vv, copper_layers)
                                    and math.hypot(px - vv.x, py - vv.y) <= (getattr(vv, "size", 0.6) or 0.6) / 2.0 + hw + tol
                                    for vv in cur_rem_v
                                ):
                                    continue
                                if any(
                                    os is not s and os.layer == s.layer
                                    and point_to_segment_distance(px, py, os.start_x, os.start_y, os.end_x, os.end_y) <= hw + (os.width or 0.2) / 2.0 + tol
                                    for os in all_s
                                ):
                                    continue
                                is_dangling_end = True
                                break
                            if is_dangling_end:
                                extra_s.add(id(s))
                                cur_rem_s = [x for x in cur_rem_s if id(x) != id(s)]
                                lost_pts.append((s.layer, s.start_x, s.start_y, hw + tol + 0.05))
                                lost_pts.append((s.layer, s.end_x, s.end_y, hw + tol + 0.05))
                                changed_t = True
                        if not changed_t:
                            break
                    return extra_s, extra_v

                def _verify_and_commit(
                    lift_seg_ids: Set[int],
                    lift_via_ids: Set[int],
                    cand_segs: List[Segment],
                    anchor_pts_by_layer: Dict[str, List[Tuple[float, float]]],
                    n_v_saved: int,
                    old_len: float,
                    old_wcost: float,
                ) -> bool:
                    nonlocal ops_done, vias_done, saved_bcu_mm, outer_changed
                    if n_v_saved <= 0:
                        return False

                    # Auto-trim any newly-dangling modifiable stubs & newly-dead droppable vias
                    base_rem_s = [s for s in net_segs if id(s) not in lift_seg_ids]
                    base_rem_v = [v for v in net_vias if id(v) not in lift_via_ids]
                    lifted_s_objs = [s for s in net_segs if id(s) in lift_seg_ids]
                    lifted_v_objs = [v for v in net_vias if id(v) in lift_via_ids]
                    extra_s, extra_v = _trim_dangles_and_dead_vias(
                        base_rem_s, base_rem_v, cand_segs, lifted_s_objs, lifted_v_objs
                    )
                    eff_lift_s = lift_seg_ids | extra_s
                    eff_lift_v = lift_via_ids | extra_v
                    eff_n_v = len(eff_lift_v)
                    eff_old_len = sum(_seg_len(s) for s in net_segs if id(s) in eff_lift_s)
                    eff_old_wc = sum(_seg_len(s) * float(lc_map.get(s.layer, 1.0)) for s in net_segs if id(s) in eff_lift_s)

                    cand_len = sum(_seg_len(x) for x in cand_segs)
                    cand_wcost = 0.0
                    for x in cand_segs:
                        cx_c = float(lc_map.get(x.layer, 1.0))
                        if th_rich_2l and x.layer == "B.Cu" and not pours.get("B.Cu"):
                            cx_c = 1.15
                        cand_wcost += _seg_len(x) * cx_c
                    eff_old_w = eff_old_len if (th_rich_2l and not pours.get("B.Cu")) else eff_old_wc
                    _has_steep = any(float(c) > 3.5 + 1e-9 for c in lc_map.values())
                    if (bool(pours) or _has_steep) and eff_n_v == 1:
                        _max_detour = max(eff_old_len * 1.55 + 5.0, 14.0)
                    elif eff_n_v == 1:
                        _max_detour = max(eff_old_len * 2.2 + 18.0, eff_old_len + 22.0, 28.0)
                    else:
                        _max_detour = max(eff_old_len * 2.5 + 24.0, eff_old_len + eff_n_v * 30.0, 42.0)
                    if cand_len > _max_detour:
                        return False
                    if cand_wcost - eff_old_w > eff_n_v * max(0.0, via_cost_mm) * 1.45 + 1e-6:
                        return False
                    # On non-TH-rich boards (e.g. SMD-dominant 2L with asymmetric [1, 3]),
                    # never net-increase copper on a strictly higher-cost layer for 1-via moves
                    # (or any steep >3.5x / poured layer); allow 2+-via unpoured collapses.
                    if not th_rich_2l and eff_n_v < 2:
                        min_al_c = min((float(lc_map.get(L, 1.0)) for L in allowed_set), default=1.0)
                        delta_by_l: Dict[str, float] = defaultdict(float)
                        for x in cand_segs:
                            delta_by_l[x.layer] += _seg_len(x)
                        for s in net_segs:
                            if id(s) in eff_lift_s:
                                delta_by_l[s.layer] -= _seg_len(s)
                        for L_d, dl in delta_by_l.items():
                            if dl > 1e-4 and float(lc_map.get(L_d, 1.0)) > min_al_c + 1e-9:
                                return False

                    lift_seg_ids = eff_lift_s
                    lift_via_ids = eff_lift_v
                    n_v_saved = eff_n_v
                    rem_segs = [s for s in net_segs if id(s) not in lift_seg_ids]
                    rem_vias = [v for v in net_vias if id(v) not in lift_via_ids]
                    cand_by_l: Dict[str, List[Segment]] = defaultdict(list)
                    for x in cand_segs:
                        cand_by_l[x.layer].append(x)
                    for L_c, c_list in cand_by_l.items():
                        if segs_overlap_pour_fn(c_list, L_c):
                            return False
                        if not all(
                            _clears_m(x.start_x, x.start_y, x.end_x, x.end_y, L_c, net_id, x.width)
                            for x in c_list
                        ):
                            return False
                        anc_pts = anchor_pts_by_layer.get(L_c, [])
                        rem_l = [s for s in rem_segs if s.layer == L_c]
                        if not same_net_clean_fn(c_list, rem_l, anc_pts):
                            return False
                        anc_pad_ids = {
                            id(p) for p in net_pads
                            if L_c in pad_layers_map.get(id(p), ())
                            and any(
                                point_to_pad_distance(ap[0], ap[1], p) <= (c_list[0].width or 0.2) / 2.0 + tol + 0.08
                                for ap in anc_pts
                            )
                        }
                        for x in c_list:
                            hwx = (x.width or 0.2) / 2.0
                            for p in net_pads:
                                if id(p) in anc_pad_ids or L_c not in pad_layers_map.get(id(p), ()):
                                    continue
                                if segment_pad_gap(x.start_x, x.start_y, x.end_x, x.end_y, p) <= hwx + tol:
                                    return False

                    if not _ensure_baseline():
                        return False

                    trial_segs = rem_segs + cand_segs
                    trial_vias = rem_vias

                    after_conn = check_net_connectivity(
                        net_id, trial_segs, trial_vias, net_pads, unflashed_hole_only=True
                    )
                    if not (after_conn.get("connected")
                            and (after_conn.get("num_components") or 1) <= (base_conn.get("num_components") or 1)
                            and len(after_conn.get("disconnected_pads") or []) <= len(base_conn.get("disconnected_pads") or [])):
                        return False
                    if soft_joint_pairs_fn(trial_segs, trial_vias, net_pads) - base_soft:
                        return False
                    if dangling_end_count_fn(trial_segs, trial_vias, net_pads) > base_dangles:
                        return False
                    base_sup = {id(vv): base_via_sup_cache.get(id(vv), 0) for vv in trial_vias}
                    if not via_support_ok_fn(trial_segs, trial_vias, net_pads, base_sup):
                        return False
                    if not _safe_via_support_guard(
                        trial_vias, base_sup, trial_segs, net_pads, copper_layers, via_support_parts
                    ):
                        return False
                    # Codex Blocker 4: verify every formerly physically-connected pad retains
                    # physical copper attachment in a single component (no 0.4mm nominal credit).
                    _t_pc, _t_pl = _fast_net_components(trial_segs, trial_vias, net_pads, copper_layers, tol)
                    if _t_pl > base_padless:
                        return False
                    _t_sets = [frozenset(id(p) for p in pc[0]) for pc in _t_pc]
                    if not all(any(bs <= ts for ts in _t_sets) for bs in base_pcomps_sets):
                        return False
                    after_cyc, after_cu_comps = _build_net_topology(
                        trial_segs, trial_vias, net_pads, copper_layers, tol
                    )
                    # Codex Major 3: fresh whole-net replacement (rem_segs empty) must have 0 cycles.
                    if not rem_segs and after_cyc > 0:
                        return False
                    if after_cyc > base_cyc or after_cu_comps > base_cu_comps:
                        return False

                    for s in net_segs:
                        if id(s) not in lift_seg_ids:
                            continue
                        if id(s) in routed_seg_ids:
                            removed_routed_seg_ids.add(id(s))
                            _wls = board_seg_to_wl.get(id(s))
                            if _wls is not None:
                                removed_routed_seg_ids.add(_wls)
                        else:
                            orig_segs_to_remove.append(s)
                        if s.layer == "B.Cu":
                            saved_bcu_mm += _seg_len(s)
                    for v in net_vias:
                        if id(v) not in lift_via_ids:
                            continue
                        if id(v) in routed_via_ids:
                            removed_routed_via_ids.add(id(v))
                            _wlv = board_via_to_wl.get(id(v))
                            if _wlv is not None:
                                removed_routed_via_ids.add(_wlv)
                        else:
                            orig_vias_to_remove.append(v)
                    for ns in cand_segs:
                        routed_seg_ids.add(id(ns))
                        board_seg_to_wl[id(ns)] = id(ns)
                        if ns.layer == "B.Cu":
                            saved_bcu_mm -= _seg_len(ns)
                    added_all.extend(cand_segs)

                    _removed_vias_list = [v for v in net_vias if id(v) in lift_via_ids]
                    pcb_data.segments = [s for s in pcb_data.segments if id(s) not in lift_seg_ids]
                    pcb_data.segments.extend(cand_segs)
                    pcb_data.vias = [v for v in pcb_data.vias if id(v) not in lift_via_ids]
                    segs_by_net_st[net_id] = [s for s in segs_by_net_st.get(net_id, ()) if id(s) not in lift_seg_ids] + list(cand_segs)
                    vias_by_net[net_id] = [v for v in vias_by_net.get(net_id, ()) if id(v) not in lift_via_ids]
                    invalidate_caches_fn()
                    _clears_cache.clear()
                    obs_by_tw.clear()
                    _st_tpl_on_commit(net_id, _removed_vias_list)

                    ops_done += 1
                    vias_done += n_v_saved
                    nets_changed.add(net_id)
                    outer_changed = True
                    return True

                def _route_single_layer_taps(
                    L_dst: str,
                    dst_w: float,
                    src_map: Dict[Tuple[int, int, int], Tuple[float, float]],
                    dst_map: Dict[Tuple[int, int, int], Tuple[float, float]],
                    max_iters: int = 12000,
                    avoid_same_net_segs: Optional[Sequence[Segment]] = None,
                ) -> Optional[Tuple[List[Segment], Tuple[float, float], Tuple[float, float]]]:
                    if not src_map or not dst_map or _vnow() >= deadline:
                        return None
                    li = layer_to_idx[L_dst]
                    s_list = list(src_map.keys())
                    d_list = list(dst_map.keys())
                    s_set = set(s_list)
                    d_set = set(d_list)
                    overlap = s_set & d_set
                    if overlap:
                        ov_g = min(overlap)
                        pA = src_map[ov_g]
                        pB = dst_map[ov_g]
                        if math.hypot(pA[0] - pB[0], pA[1] - pB[1]) > 1e-4:
                            seg = Segment(round(pA[0], 4), round(pA[1], 4), round(pB[0], 4), round(pB[1], 4), dst_w, L_dst, net_id)
                            if _clears_m(seg.start_x, seg.start_y, seg.end_x, seg.end_y, L_dst, net_id, dst_w):
                                return [seg], pA, pB
                        return None
                    obs = _get_obs(dst_w)
                    if obs is None:
                        return None

                    # Codex L5: resolve/construct per-layer GridRouter BEFORE
                    # adding temporary obstacles so constructor failures cannot
                    # bypass finally cleanup.
                    r0 = _sl_routers.get(li)
                    if r0 is None:
                        sl_costs = [1000 if j == li else -1000 for j in range(len(copper_layers))]
                        r0 = GridRouter(
                            via_cost=100000,
                            h_weight=1.6,
                            turn_cost=600,
                            via_proximity_cost=0,
                            layer_costs=sl_costs,
                            direction_preference_cost=0,
                        )
                        _sl_routers[li] = r0

                    sn_block_arr = None
                    if avoid_same_net_segs:
                        sn_pts = set()
                        terminal_halo = {
                            (c[0] + dx_h, c[1] + dy_h)
                            for c in (s_list + d_list)
                            for dx_h in (-2, -1, 0, 1, 2)
                            for dy_h in (-2, -1, 0, 1, 2)
                        }
                        for seg_sn in avoid_same_net_segs:
                            if seg_sn.layer != L_dst:
                                continue
                            slen_sn = _seg_len(seg_sn)
                            n_st = max(1, int(math.ceil(slen_sn / gstep)))
                            sx_sn, sy_sn = seg_sn.start_x, seg_sn.start_y
                            dx_sn = seg_sn.end_x - sx_sn
                            dy_sn = seg_sn.end_y - sy_sn
                            inv_n_st = 1.0 / float(n_st)
                            for k_st in range(n_st + 1):
                                t_st = float(k_st) * inv_n_st
                                gx_s, gy_s = coord.to_grid(
                                    sx_sn + t_st * dx_sn,
                                    sy_sn + t_st * dy_sn,
                                )
                                if (gx_s, gy_s) in terminal_halo:
                                    continue
                                sn_pts.add((gx_s, gy_s, li))
                        if sn_pts:
                            sn_block_arr = _np_sn.asarray(list(sn_pts), dtype=_np_sn.int32)

                    try:
                        if sn_block_arr is not None:
                            obs.add_blocked_cells_batch(sn_block_arr)
                        obs.set_source_target_cells_batch(s_list + d_list)
                        if hasattr(r0, "route_path_only"):
                            path, _iters = r0.route_path_only(obs, s_list, d_list, max_iters)
                        else:
                            path, _iters, _ = r0.route_with_frontier(obs, s_list, d_list, max_iters)
                        _work_units[0] += 3000.0 + float(_iters)
                    finally:
                        obs.clear_source_target_cells()
                        if sn_block_arr is not None:
                            obs.remove_blocked_cells_batch(sn_block_arr)
                    if not path or len(path) < 2:
                        return None
                    i_start = 0
                    for idx, pt in enumerate(path):
                        if pt in s_set:
                            i_start = idx
                        elif pt in d_set:
                            break
                    i_end = len(path) - 1
                    for idx in range(i_start + 1, len(path)):
                        if path[idx] in d_set:
                            i_end = idx
                            break
                    trimmed = path[i_start:i_end + 1]
                    if len(trimmed) < 2 or trimmed[0] not in src_map or trimmed[-1] not in dst_map:
                        return None
                    exact_s = src_map[trimmed[0]]
                    exact_d = dst_map[trimmed[-1]]
                    segs = _path_to_snapped_segs(
                        trimmed, coord, L_dst, dst_w, net_id, exact_s, exact_d, _clears_m
                    )
                    if not segs:
                        return None
                    return segs, exact_s, exact_d

                def _comp_taps_map(comp) -> Dict[str, Dict[Tuple[int, int, int], Tuple[float, float]]]:
                    cpads, csegs, cvias = comp
                    out: Dict[str, Dict[Tuple[int, int, int], Tuple[float, float]]] = defaultdict(dict)
                    for pd in cpads:
                        gx, gy = coord.to_grid(pd.global_x, pd.global_y)
                        for L in pad_layers_map.get(id(pd), ()):
                            if L in layer_to_idx:
                                out[L][(gx, gy, layer_to_idx[L])] = (pd.global_x, pd.global_y)
                    for s in csegs:
                        if s.layer not in layer_to_idx:
                            continue
                        li = layer_to_idx[s.layer]
                        g0 = coord.to_grid(s.start_x, s.start_y)
                        g1 = coord.to_grid(s.end_x, s.end_y)
                        out[s.layer].setdefault((g0[0], g0[1], li), (s.start_x, s.start_y))
                        out[s.layer].setdefault((g1[0], g1[1], li), (s.end_x, s.end_y))
                        slen = _seg_len(s)
                        if slen >= 1.2:
                            steps = min(20, max(2, int(slen / 1.5)))
                            for k in range(1, steps):
                                t = float(k) / float(steps)
                                mx = s.start_x + t * (s.end_x - s.start_x)
                                my = s.start_y + t * (s.end_y - s.start_y)
                                gm = coord.to_grid(mx, my)
                                out[s.layer].setdefault((gm[0], gm[1], li), (mx, my))
                    for vv in cvias:
                        gx, gy = coord.to_grid(vv.x, vv.y)
                        for L in via_copper_layers(vv, copper_layers):
                            if L in layer_to_idx and L in allowed_set:
                                out[L].setdefault((gx, gy, layer_to_idx[L]), (vv.x, vv.y))
                    return out

                changed_net = False

                # --- Strategy A: Whole-net 0-via single-layer MST (2..22 pads, all modifiable) ---
                if (len(net_pads) <= 22
                        and all(_modifiable_seg(s) for s in net_segs)
                        and all(_droppable_via(v) for v in net_vias)):
                    shared_ls = set(allowed_set)
                    for pd in net_pads:
                        shared_ls &= pad_layers_map.get(id(pd), set())
                    min_src_c = min((float(lc_map.get(s.layer, 1.0)) for s in net_segs), default=1.0)
                    elig_ls = sorted(
                        [L for L in shared_ls if _layer_eligible(L, min_src_c)],
                        key=lambda L: (float(lc_map.get(L, 1.0)), L),
                    )
                    old_net_len = sum(_seg_len(s) for s in net_segs)
                    old_net_wc = sum(_seg_len(s) * float(lc_map.get(s.layer, 1.0)) for s in net_segs)
                    for L_try in elig_ls:
                        if changed_net or _vnow() >= net_deadline:
                            break
                        if pours.get(L_try) and any(pt_in_pour_fn(p.global_x, p.global_y, L_try) for p in net_pads):
                            continue
                        for dst_w in _resolve_cut_widths(L_try, net_segs, net_segs):
                            if dst_w <= 0.0 or _vnow() >= net_deadline:
                                continue
                            li = layer_to_idx[L_try]
                            routed_p = {0}
                            unrouted_p = set(range(1, len(net_pads)))
                            t_segs: List[Segment] = []
                            t_ancs: List[Tuple[float, float]] = [(net_pads[0].global_x, net_pads[0].global_y)]
                            g0 = coord.to_grid(net_pads[0].global_x, net_pads[0].global_y)
                            t_map: Dict[Tuple[int, int, int], Tuple[float, float]] = {
                                (g0[0], g0[1], li): (net_pads[0].global_x, net_pads[0].global_y)
                            }
                            ok_all = True
                            while unrouted_p:
                                u = min(
                                    unrouted_p,
                                    key=lambda x: min(
                                        math.hypot(net_pads[x].global_x - net_pads[r].global_x,
                                                   net_pads[x].global_y - net_pads[r].global_y)
                                        for r in routed_p
                                    ),
                                )
                                pu = net_pads[u]
                                gu = coord.to_grid(pu.global_x, pu.global_y)
                                s_map = {(gu[0], gu[1], li): (pu.global_x, pu.global_y)}
                                res_e = None
                                for _av_a in (None, t_segs):
                                    if _av_a is not None and not t_segs:
                                        continue
                                    _cand_a = _route_single_layer_taps(
                                        L_try, dst_w, s_map, t_map, max_iters=18000,
                                        avoid_same_net_segs=_av_a,
                                    )
                                    if _cand_a is None:
                                        continue
                                    if not t_segs or same_net_clean_fn(_cand_a[0], t_segs, [_cand_a[1], _cand_a[2]]):
                                        res_e = _cand_a
                                        break
                                if res_e is None:
                                    ok_all = False
                                    break
                                es, ep_s, ep_d = res_e
                                t_segs.extend(es)
                                t_ancs.extend([ep_s, ep_d])
                                routed_p.add(u)
                                unrouted_p.remove(u)
                                t_map[(gu[0], gu[1], li)] = (pu.global_x, pu.global_y)
                                for s in es:
                                    gs0 = coord.to_grid(s.start_x, s.start_y)
                                    gs1 = coord.to_grid(s.end_x, s.end_y)
                                    t_map.setdefault((gs0[0], gs0[1], li), (s.start_x, s.start_y))
                                    t_map.setdefault((gs1[0], gs1[1], li), (s.end_x, s.end_y))
                            if ok_all and t_segs:
                                if _verify_and_commit(
                                    {id(s) for s in net_segs},
                                    {id(v) for v in net_vias},
                                    t_segs,
                                    {L_try: t_ancs},
                                    len(net_vias),
                                    old_net_len,
                                    old_net_wc,
                                ):
                                    changed_net = True
                                    break
                if changed_net:
                    continue

                # --- Strategy D: Whole-net 0-via-first / existing-via-only multi-layer Prim Steiner MST ---
                # Strictly 0 new vias: only reuses existing droppable vias from net_vias (plus plated TH pads).
                if (len(net_vias) >= 2
                        and 2 <= len(net_pads) <= 22
                        and all(_modifiable_seg(s) for s in net_segs)
                        and all(_droppable_via(v) for v in net_vias)
                        and _vnow() < net_deadline):
                    min_src_c_d = min((float(lc_map.get(s.layer, 1.0)) for s in net_segs), default=1.0)
                    elig_all_d = sorted(
                        [L for L in allowed_set if _layer_eligible(L, min_src_c_d)],
                        key=lambda L: (float(lc_map.get(L, 1.0)), L),
                    )
                    if elig_all_d:
                        old_net_len_d = sum(_seg_len(s) for s in net_segs)
                        old_net_wc_d = sum(_seg_len(s) * float(lc_map.get(s.layer, 1.0)) for s in net_segs)
                        sd_deadline = min(net_deadline, _vnow() + 0.85)
                        # Pick root pad with most compatible eligible layers (prefer TH pad)
                        root_i = max(
                            range(len(net_pads)),
                            key=lambda idx: (
                                len(pad_layers_map.get(id(net_pads[idx]), set()) & set(elig_all_d)),
                                -idx,
                            ),
                        )
                        routed_d = {root_i}
                        unrouted_d = set(range(len(net_pads))) - routed_d
                        t_segs_d: List[Segment] = []
                        t_ancs_d: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
                        t_map_d: Dict[str, Dict[Tuple[int, int, int], Tuple[float, float]]] = defaultdict(dict)
                        used_via_ids_d: Set[int] = set()
                        p0_d = net_pads[root_i]
                        g0_d = coord.to_grid(p0_d.global_x, p0_d.global_y)
                        for L_r in elig_all_d:
                            if L_r in pad_layers_map.get(id(p0_d), ()):
                                t_map_d[L_r][(g0_d[0], g0_d[1], layer_to_idx[L_r])] = (p0_d.global_x, p0_d.global_y)
                                t_ancs_d[L_r].append((p0_d.global_x, p0_d.global_y))

                        def _add_segs_to_tmap(segs_add: List[Segment], L_a: str) -> None:
                            li_a = layer_to_idx[L_a]
                            for sg_a in segs_add:
                                g_a0 = coord.to_grid(sg_a.start_x, sg_a.start_y)
                                g_a1 = coord.to_grid(sg_a.end_x, sg_a.end_y)
                                t_map_d[L_a].setdefault((g_a0[0], g_a0[1], li_a), (sg_a.start_x, sg_a.start_y))
                                t_map_d[L_a].setdefault((g_a1[0], g_a1[1], li_a), (sg_a.end_x, sg_a.end_y))
                                sl_a = _seg_len(sg_a)
                                if sl_a >= 1.5:
                                    n_sub = min(12, max(2, int(sl_a / 1.5)))
                                    for ks in range(1, n_sub):
                                        ts = float(ks) / float(n_sub)
                                        mx = sg_a.start_x + ts * (sg_a.end_x - sg_a.start_x)
                                        my = sg_a.start_y + ts * (sg_a.end_y - sg_a.start_y)
                                        gm = coord.to_grid(mx, my)
                                        t_map_d[L_a].setdefault((gm[0], gm[1], li_a), (mx, my))

                        def _try_edge_0v(pu_d, u_ls_d) -> bool:
                            gu_d = coord.to_grid(pu_d.global_x, pu_d.global_y)
                            for L_e in elig_all_d:
                                if L_e not in u_ls_d or not t_map_d.get(L_e):
                                    continue
                                if pours.get(L_e) and pt_in_pour_fn(pu_d.global_x, pu_d.global_y, L_e):
                                    continue
                                li_e = layer_to_idx[L_e]
                                s_map_e = {(gu_d[0], gu_d[1], li_e): (pu_d.global_x, pu_d.global_y)}
                                existing_l = [sg for sg in t_segs_d if sg.layer == L_e]
                                for dst_w in _resolve_cut_widths(L_e, net_segs, net_segs):
                                    if dst_w <= 0.0 or _vnow() >= sd_deadline:
                                        continue
                                    for av_segs in (None, existing_l):
                                        if av_segs is not None and not existing_l:
                                            continue
                                        r_e = _route_single_layer_taps(
                                            L_e, dst_w, s_map_e, t_map_d[L_e],
                                            max_iters=14000, avoid_same_net_segs=av_segs,
                                        )
                                        if r_e is None:
                                            continue
                                        es_e, eps_e, epd_e = r_e
                                        if segs_overlap_pour_fn(es_e, L_e):
                                            continue
                                        if existing_l and not same_net_clean_fn(es_e, existing_l, [eps_e, epd_e]):
                                            continue
                                        t_segs_d.extend(es_e)
                                        t_ancs_d[L_e].extend([eps_e, epd_e])
                                        _add_segs_to_tmap(es_e, L_e)
                                        for L_pu in u_ls_d:
                                            if L_pu in elig_all_d:
                                                t_map_d[L_pu][(gu_d[0], gu_d[1], layer_to_idx[L_pu])] = (pu_d.global_x, pu_d.global_y)
                                        return True
                            return False

                        def _try_edge_1exv(pu_d, u_ls_d) -> bool:
                            if len(used_via_ids_d) + 1 >= len(net_vias):
                                return False
                            gu_d = coord.to_grid(pu_d.global_x, pu_d.global_y)
                            # Rank unused existing vias by distance to pu_d + nearest routed pad
                            unused_vs = [vv for vv in net_vias if id(vv) not in used_via_ids_d]
                            unused_vs.sort(
                                key=lambda vv: (
                                    math.hypot(vv.x - pu_d.global_x, vv.y - pu_d.global_y)
                                    + min(
                                        math.hypot(vv.x - net_pads[r].global_x, vv.y - net_pads[r].global_y)
                                        for r in routed_d
                                    )
                                )
                            )
                            for vv in unused_vs[:6]:
                                if _vnow() >= sd_deadline:
                                    break
                                v_ls = set(via_copper_layers(vv, copper_layers)) & set(elig_all_d)
                                if len(v_ls) < 2:
                                    continue
                                gvk = coord.to_grid(vv.x, vv.y)
                                for L0 in elig_all_d:
                                    if L0 not in u_ls_d or L0 not in v_ls or _vnow() >= sd_deadline:
                                        continue
                                    ws0 = _resolve_cut_widths(L0, net_segs, net_segs)
                                    if not ws0:
                                        continue
                                    li0 = layer_to_idx[L0]
                                    s0_map = {(gu_d[0], gu_d[1], li0): (pu_d.global_x, pu_d.global_y)}
                                    vk0_map = {(gvk[0], gvk[1], li0): (vv.x, vv.y)}
                                    ex_l0 = [sg for sg in t_segs_d if sg.layer == L0]
                                    r0_v = None
                                    for w0 in ws0:
                                        if w0 <= 0.0:
                                            continue
                                        cand0 = _route_single_layer_taps(L0, w0, s0_map, vk0_map, max_iters=8000)
                                        if cand0 is not None and not segs_overlap_pour_fn(cand0[0], L0):
                                            if not ex_l0 or same_net_clean_fn(cand0[0], ex_l0, [cand0[1], cand0[2]]):
                                                r0_v = cand0
                                                break
                                    if r0_v is None:
                                        continue
                                    for L1 in elig_all_d:
                                        if L1 == L0 or L1 not in v_ls or not t_map_d.get(L1) or _vnow() >= sd_deadline:
                                            continue
                                        ws1 = _resolve_cut_widths(L1, net_segs, net_segs)
                                        if not ws1:
                                            continue
                                        li1 = layer_to_idx[L1]
                                        vk1_map = {(gvk[0], gvk[1], li1): (vv.x, vv.y)}
                                        ex_l1 = [sg for sg in t_segs_d if sg.layer == L1]
                                        r1_v = None
                                        for w1 in ws1:
                                            if w1 <= 0.0:
                                                continue
                                            cand1 = _route_single_layer_taps(L1, w1, vk1_map, t_map_d[L1], max_iters=8000)
                                            if cand1 is not None and not segs_overlap_pour_fn(cand1[0], L1):
                                                if not ex_l1 or same_net_clean_fn(cand1[0], ex_l1, [cand1[1], cand1[2]]):
                                                    r1_v = cand1
                                                    break
                                        if r1_v is None:
                                            continue
                                        es0_v, ep0s, ep0d = r0_v
                                        es1_v, ep1s, ep1d = r1_v
                                        t_segs_d.extend(es0_v)
                                        t_segs_d.extend(es1_v)
                                        t_ancs_d[L0].extend([ep0s, ep0d])
                                        t_ancs_d[L1].extend([ep1s, ep1d])
                                        _add_segs_to_tmap(es0_v, L0)
                                        _add_segs_to_tmap(es1_v, L1)
                                        used_via_ids_d.add(id(vv))
                                        for Lv in v_ls:
                                            t_map_d[Lv].setdefault((gvk[0], gvk[1], layer_to_idx[Lv]), (vv.x, vv.y))
                                        for L_pu in u_ls_d:
                                            if L_pu in elig_all_d:
                                                t_map_d[L_pu][(gu_d[0], gu_d[1], layer_to_idx[L_pu])] = (pu_d.global_x, pu_d.global_y)
                                        return True
                            return False

                        ok_d = True
                        while unrouted_d and _vnow() < sd_deadline:
                            u_d = min(
                                unrouted_d,
                                key=lambda x: min(
                                    math.hypot(net_pads[x].global_x - net_pads[r].global_x,
                                               net_pads[x].global_y - net_pads[r].global_y)
                                    for r in routed_d
                                ),
                            )
                            pu_d = net_pads[u_d]
                            u_ls_d = pad_layers_map.get(id(pu_d), set()) & set(elig_all_d)
                            if not u_ls_d:
                                ok_d = False
                                break
                            if _try_edge_0v(pu_d, u_ls_d) or _try_edge_1exv(pu_d, u_ls_d):
                                routed_d.add(u_d)
                                unrouted_d.remove(u_d)
                            else:
                                ok_d = False
                                break
                        if ok_d and not unrouted_d and t_segs_d and len(used_via_ids_d) < len(net_vias):
                            drop_v_d = {id(v) for v in net_vias if id(v) not in used_via_ids_d}
                            if _verify_and_commit(
                                {id(s) for s in net_segs},
                                drop_v_d,
                                t_segs_d,
                                dict(t_ancs_d),
                                len(drop_v_d),
                                old_net_len_d,
                                old_net_wc_d,
                            ):
                                changed_net = True
                if changed_net:
                    continue

                # --- Strategy B & C: Bridge-cut Steiner 0-via reconnect + Keep-1-via reduction ---
                cuts: List[Tuple[int, Set[int], Set[int]]] = []
                seen_cut_keys: Set[Tuple[frozenset, frozenset]] = set()

                def _add_cut(ls_set: Set[int], lv_set: Set[int]) -> None:
                    if not lv_set or not ls_set:
                        return
                    key = (frozenset(ls_set), frozenset(lv_set))
                    if key not in seen_cut_keys:
                        seen_cut_keys.add(key)
                        cuts.append((len(lv_set), ls_set, lv_set))

                # Precompute per-round ordered adjacency caches for _walk_cut (exact order preserved)
                _wc_segs_by_l: Dict[str, List[Segment]] = defaultdict(list)
                for _s_wc in net_segs:
                    _wc_segs_by_l[_s_wc.layer].append(_s_wc)
                _wc_pads_by_l: Dict[str, List[Tuple[object, bool, float]]] = defaultdict(list)
                for _pd_wc in net_pads:
                    _is_poly_wc = getattr(_pd_wc, "polygons", None) is not None
                    _pr_wc = max(_pd_wc.size_x, _pd_wc.size_y) * 0.75 + tol + 0.05
                    for _pl_wc in pad_layers_map.get(id(_pd_wc), ()):
                        _wc_pads_by_l[_pl_wc].append((_pd_wc, _is_poly_wc, _pr_wc))
                _wc_via_span: Dict[int, Set[str]] = {}
                _wc_via_r: Dict[int, float] = {}
                _wc_vias_by_l: Dict[str, List[Tuple[object, float]]] = defaultdict(list)
                for _ov_wc in net_vias:
                    _osp_wc = set(via_copper_layers(_ov_wc, copper_layers))
                    _or_wc = (getattr(_ov_wc, "size", 0.6) or 0.6) * 0.5
                    _wc_via_span[id(_ov_wc)] = _osp_wc
                    _wc_via_r[id(_ov_wc)] = _or_wc
                    for _vl_wc in _osp_wc:
                        _wc_vias_by_l[_vl_wc].append((_ov_wc, _or_wc))
                _wc_via_inc_cache: Dict[int, List[Segment]] = {}
                _wc_ep_pad_hit: Dict[Tuple[int, int], bool] = {}
                _wc_ep_vias: Dict[Tuple[int, int], List[object]] = {}
                _wc_ep_neighbors: Dict[Tuple[int, int], List[Segment]] = {}

                def _wc_get_via_inc(ov_obj) -> List[Segment]:
                    _oid = id(ov_obj)
                    _res = _wc_via_inc_cache.get(_oid)
                    if _res is not None:
                        return _res
                    _osp = _wc_via_span[_oid]
                    _or = _wc_via_r[_oid]
                    _vx, _vy = ov_obj.x, ov_obj.y
                    _res = []
                    for _s_o in net_segs:
                        if _s_o.layer not in _osp:
                            continue
                        _lim = _or + (_s_o.width or 0.0) * 0.5 + tol
                        if (_vx < (_s_o.start_x if _s_o.start_x < _s_o.end_x else _s_o.end_x) - _lim
                                or _vx > (_s_o.end_x if _s_o.start_x < _s_o.end_x else _s_o.start_x) + _lim
                                or _vy < (_s_o.start_y if _s_o.start_y < _s_o.end_y else _s_o.end_y) - _lim
                                or _vy > (_s_o.end_y if _s_o.start_y < _s_o.end_y else _s_o.start_y) + _lim):
                            continue
                        if point_to_segment_distance(
                            _vx, _vy, _s_o.start_x, _s_o.start_y, _s_o.end_x, _s_o.end_y
                        ) <= _lim:
                            _res.append(_s_o)
                    _wc_via_inc_cache[_oid] = _res
                    return _res

                def _walk_cut(start_s: Segment, from_x: float, from_y: float,
                              ls_set: Set[int], lv_set: Set[int], max_v: int = 99) -> None:
                    cur_s = start_s
                    px, py = from_x, from_y
                    for _ in range(36):
                        _csid = id(cur_s)
                        if _csid in ls_set or not _modifiable_seg(cur_s):
                            break
                        ls_set.add(_csid)
                        ds = math.hypot(cur_s.start_x - px, cur_s.start_y - py)
                        de = math.hypot(cur_s.end_x - px, cur_s.end_y - py)
                        if ds <= de:
                            nx, ny = cur_s.end_x, cur_s.end_y
                            _eidx = 1
                        else:
                            nx, ny = cur_s.start_x, cur_s.start_y
                            _eidx = 0
                        _ekey = (_csid, _eidx)
                        hw = (cur_s.width or 0.2) * 0.5
                        _hit_pad = _wc_ep_pad_hit.get(_ekey)
                        if _hit_pad is None:
                            _hit_pad = False
                            for pd, _is_poly_p, _pr_p in _wc_pads_by_l.get(cur_s.layer, ()):
                                if (_is_poly_p
                                        or (abs(nx - pd.global_x) <= _pr_p + hw
                                            and abs(ny - pd.global_y) <= _pr_p + hw)):
                                    if point_to_pad_distance(nx, ny, pd) <= hw + tol:
                                        _hit_pad = True
                                        break
                            _wc_ep_pad_hit[_ekey] = _hit_pad
                        if _hit_pad:
                            break
                        _ep_vs = _wc_ep_vias.get(_ekey)
                        if _ep_vs is None:
                            _ep_vs = []
                            for ov, _or_v in _wc_vias_by_l.get(cur_s.layer, ()):
                                _vlim = _or_v + hw + tol
                                if abs(ov.x - nx) <= _vlim and abs(ov.y - ny) <= _vlim and math.hypot(ov.x - nx, ov.y - ny) <= _vlim:
                                    _ep_vs.append(ov)
                            _wc_ep_vias[_ekey] = _ep_vs
                        ov = None
                        for _cand_ov in _ep_vs:
                            if id(_cand_ov) not in lv_set:
                                ov = _cand_ov
                                break
                        if ov is not None:
                            if len(lv_set) >= max_v or not _droppable_via(ov):
                                break
                            ov_inc = [s for s in _wc_get_via_inc(ov) if id(s) not in ls_set]
                            if len(ov_inc) == 1 and _modifiable_seg(ov_inc[0]):
                                lv_set.add(id(ov))
                                cur_s = ov_inc[0]
                                px, py = ov.x, ov.y
                                continue
                            break
                        _ep_nbs = _wc_ep_neighbors.get(_ekey)
                        if _ep_nbs is None:
                            _ep_nbs = []
                            for s in _wc_segs_by_l.get(cur_s.layer, ()):
                                if id(s) == _csid:
                                    continue
                                if ((abs(s.start_x - nx) <= tol and abs(s.start_y - ny) <= tol
                                     and math.hypot(s.start_x - nx, s.start_y - ny) <= tol)
                                        or (abs(s.end_x - nx) <= tol and abs(s.end_y - ny) <= tol
                                            and math.hypot(s.end_x - nx, s.end_y - ny) <= tol)):
                                    _ep_nbs.append(s)
                            _wc_ep_neighbors[_ekey] = _ep_nbs
                        ns_l = [s for s in _ep_nbs if id(s) not in ls_set]
                        if len(ns_l) == 1 and _modifiable_seg(ns_l[0]):
                            cur_s = ns_l[0]
                            px, py = nx, ny
                            continue
                        break

                for v in net_vias:
                    if not _droppable_via(v):
                        continue
                    inc_by_l: Dict[str, List[Segment]] = defaultdict(list)
                    for s in _wc_get_via_inc(v):
                        inc_by_l[s.layer].append(s)

                    ls_full: Set[int] = set()
                    lv_full: Set[int] = {id(v)}
                    for _L, ls in inc_by_l.items():
                        if len(ls) == 1:
                            _walk_cut(ls[0], v.x, v.y, ls_full, lv_full)
                    _add_cut(ls_full, lv_full)
                    if len(lv_full) > 2:
                        ls2: Set[int] = set()
                        lv2: Set[int] = {id(v)}
                        for _L, ls in inc_by_l.items():
                            if len(ls) == 1:
                                _walk_cut(ls[0], v.x, v.y, ls2, lv2, max_v=2)
                        _add_cut(ls2, lv2)
                    for _L, ls in inc_by_l.items():
                        if len(ls) == 1:
                            ls1: Set[int] = set()
                            lv1: Set[int] = {id(v)}
                            _walk_cut(ls[0], v.x, v.y, ls1, lv1)
                            _add_cut(ls1, lv1)
                            if len(lv1) > 1:
                                ls1b: Set[int] = set()
                                lv1b: Set[int] = {id(v)}
                                _walk_cut(ls[0], v.x, v.y, ls1b, lv1b, max_v=1)
                                _add_cut(ls1b, lv1b)
                    # T-junction / 3-way via cut: lift ALL single-hop branches off v so 3-comp MST can reconnect
                    if any(len(ls) >= 2 for ls in inc_by_l.values()):
                        ls_all: Set[int] = set()
                        lv_all: Set[int] = {id(v)}
                        for _L, ls in inc_by_l.items():
                            for s_inc in ls:
                                if _modifiable_seg(s_inc):
                                    _walk_cut(s_inc, v.x, v.y, ls_all, lv_all, max_v=2)
                        _add_cut(ls_all, lv_all)

                # Pad-leaf via cuts: walk from each pad through 1..3 droppable vias up to a junction/pad
                for pd in net_pads:
                    p_ls = pad_layers_map.get(id(pd), ())
                    _pd_is_poly = bool(getattr(pd, "polygons", None))
                    _pd_r = max(pd.size_x, pd.size_y) * 0.75 + tol + 0.5
                    _pdx, _pdy = pd.global_x, pd.global_y
                    inc_p = []
                    for s in net_segs:
                        if s.layer not in p_ls or not _modifiable_seg(s):
                            continue
                        _shw = (s.width or 0.2) * 0.5
                        if not _pd_is_poly:
                            _mr = _pd_r + _shw
                            if (max(s.start_x, s.end_x) < _pdx - _mr or min(s.start_x, s.end_x) > _pdx + _mr
                                    or max(s.start_y, s.end_y) < _pdy - _mr or min(s.start_y, s.end_y) > _pdy + _mr):
                                continue
                        if (point_to_pad_distance(s.start_x, s.start_y, pd) <= _shw + tol + 0.02
                                or point_to_pad_distance(s.end_x, s.end_y, pd) <= _shw + tol + 0.02):
                            inc_p.append(s)
                    if len(inc_p) == 1:
                        ls_p: Set[int] = set()
                        lv_p: Set[int] = set()
                        _walk_cut(inc_p[0], pd.global_x, pd.global_y, ls_p, lv_p, max_v=3)
                        if lv_p:
                            _add_cut(ls_p, lv_p)

                cuts.sort(key=lambda t: (-t[0], -len(t[1])))
                base_pcomps_net, base_padless_net = _fast_net_components(
                    net_segs, net_vias, net_pads, copper_layers, tol
                )
                if len(base_pcomps_net) != 1:
                    break

                seen_partitions: Set[Tuple] = set()
                strat_c_tries = 0
                strat_bm_tries = 0
                for n_lv, lift_s, lift_v in cuts[:40]:
                    if _vnow() >= net_deadline:
                        break
                    rem_segs = [s for s in net_segs if id(s) not in lift_s]
                    rem_vias = [v for v in net_vias if id(v) not in lift_v]
                    pcomps, padless_c = _fast_net_components(
                        rem_segs, rem_vias, net_pads, copper_layers, tol
                    )
                    if padless_c > base_padless_net:
                        continue
                    if len(pcomps) == 1:
                        lifted_segs_1 = [s for s in net_segs if id(s) in lift_s]
                        old_len_1 = sum(_seg_len(s) for s in lifted_segs_1)
                        old_wc_1 = sum(_seg_len(s) * float(lc_map.get(s.layer, 1.0)) for s in lifted_segs_1)
                        if _verify_and_commit(lift_s, lift_v, [], {}, n_lv, old_len_1, old_wc_1):
                            changed_net = True
                            break
                        continue
                    if len(pcomps) < 2 or len(pcomps) > 4:
                        continue
                    part_key = tuple(sorted(
                        (frozenset(id(p) for p in pc[0]) for pc in pcomps),
                        key=lambda fs: (len(fs), min(fs)),
                    ))
                    if part_key in seen_partitions:
                        continue
                    seen_partitions.add(part_key)

                    lifted_segs = [s for s in net_segs if id(s) in lift_s]
                    lifted_vias = [v for v in net_vias if id(v) in lift_v]
                    old_len = sum(_seg_len(s) for s in lifted_segs)
                    old_wc = sum(_seg_len(s) * float(lc_map.get(s.layer, 1.0)) for s in lifted_segs)
                    min_src_c = min((float(lc_map.get(s.layer, 1.0)) for s in lifted_segs), default=1.0)

                    if len(pcomps) > 2:
                        if (len(copper_layers) > 2 and n_lv < 2) or strat_bm_tries >= 20:
                            continue
                        strat_bm_tries += 1
                        # Strategy B-Multi: 3..4 component 0-via Prim MST across eligible common layers
                        comp_taps = [_comp_taps_map(pc) for pc in pcomps]
                        merged_taps: Dict[str, Dict[Tuple[int, int, int], Tuple[float, float]]] = defaultdict(dict)
                        for L_m, mp_m in comp_taps[0].items():
                            merged_taps[L_m].update(mp_m)
                        rem_idx = list(range(1, len(pcomps)))
                        m_segs: List[Segment] = []
                        m_ancs: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
                        ok_m = True
                        while rem_idx and ok_m and _vnow() < net_deadline:
                            step_ok = False
                            for ri in list(rem_idx):
                                ct = comp_taps[ri]
                                c_ls = sorted(
                                    [L for L in (set(merged_taps) & set(ct)) if _layer_eligible(L, min_src_c)],
                                    key=lambda L: (float(lc_map.get(L, 1.0)), L),
                                )
                                for L_dst in c_ls:
                                    for dst_w in _resolve_cut_widths(L_dst, lifted_segs, net_segs):
                                        if dst_w <= 0.0 or _vnow() >= net_deadline:
                                            continue
                                        r_m = _route_single_layer_taps(
                                            L_dst, dst_w, merged_taps[L_dst], ct[L_dst], max_iters=14000,
                                        )
                                        if r_m is not None:
                                            cs_m, ep0_m, ep1_m = r_m
                                            m_segs.extend(cs_m)
                                            m_ancs[L_dst].extend([ep0_m, ep1_m])
                                            for L_add, mp_add in ct.items():
                                                merged_taps[L_add].update(mp_add)
                                            li_m = layer_to_idx[L_dst]
                                            for sg_m in cs_m:
                                                g0m = coord.to_grid(sg_m.start_x, sg_m.start_y)
                                                g1m = coord.to_grid(sg_m.end_x, sg_m.end_y)
                                                merged_taps[L_dst].setdefault((g0m[0], g0m[1], li_m), (sg_m.start_x, sg_m.start_y))
                                                merged_taps[L_dst].setdefault((g1m[0], g1m[1], li_m), (sg_m.end_x, sg_m.end_y))
                                            rem_idx.remove(ri)
                                            step_ok = True
                                            break
                                    if step_ok:
                                        break
                                if step_ok:
                                    break
                            if not step_ok:
                                ok_m = False
                        if ok_m and not rem_idx and m_segs:
                            if _verify_and_commit(
                                lift_s, lift_v, m_segs, dict(m_ancs),
                                n_lv, old_len, old_wc
                            ):
                                changed_net = True
                                break
                        continue

                    taps0 = _comp_taps_map(pcomps[0])
                    taps1 = _comp_taps_map(pcomps[1])
                    common_ls = sorted(
                        [L for L in (set(taps0) & set(taps1)) if _layer_eligible(L, min_src_c)],
                        key=lambda L: (float(lc_map.get(L, 1.0)), L),
                    )

                    # Strategy B: 0-via single-layer Steiner reconnect (with same-net obstacle retry)
                    for L_dst in common_ls:
                        for dst_w in _resolve_cut_widths(L_dst, lifted_segs, net_segs):
                            if dst_w <= 0.0 or _vnow() >= net_deadline:
                                continue
                            res0 = _route_single_layer_taps(
                                L_dst, dst_w, taps0[L_dst], taps1[L_dst], max_iters=22000,
                            )
                            if res0 is not None:
                                c_segs, ep_s, ep_d = res0
                                if _verify_and_commit(
                                    lift_s, lift_v, c_segs, {L_dst: [ep_s, ep_d]},
                                    n_lv, old_len, old_wc
                                ):
                                    changed_net = True
                                    break
                                # If rejected (e.g. grazed same-net copper on L_dst), retry once avoiding rem_segs
                                if _vnow() < net_deadline:
                                    res1 = _route_single_layer_taps(
                                        L_dst, dst_w, taps0[L_dst], taps1[L_dst], max_iters=14000,
                                        avoid_same_net_segs=rem_segs,
                                    )
                                    if res1 is not None:
                                        c_segs1, ep_s1, ep_d1 = res1
                                        if _verify_and_commit(
                                            lift_s, lift_v, c_segs1, {L_dst: [ep_s1, ep_d1]},
                                            n_lv, old_len, old_wc
                                        ):
                                            changed_net = True
                                            break
                        if changed_net:
                            break
                    if changed_net:
                        break

                    # Strategy C: Keep-1-existing-via reduction (m >= 2 -> 1 existing via, 0 new vias!)
                    if n_lv >= 2 and strat_c_tries < 14 and _vnow() < net_deadline:
                        strat_c_tries += 1
                        elig_0 = sorted(
                            [L for L in taps0 if _layer_eligible(L, min_src_c)],
                            key=lambda L: (float(lc_map.get(L, 1.0)), L),
                        )
                        elig_1 = sorted(
                            [L for L in taps1 if _layer_eligible(L, min_src_c)],
                            key=lambda L: (float(lc_map.get(L, 1.0)), L),
                        )
                        keep_cands = list(lifted_vias[:4])
                        for v_keep in keep_cands:
                            if changed_net or _vnow() >= net_deadline:
                                break
                            vk_ls = set(via_copper_layers(v_keep, copper_layers)) & allowed_set
                            gvk = coord.to_grid(v_keep.x, v_keep.y)
                            for L0 in elig_0:
                                if L0 not in vk_ls or changed_net or _vnow() >= net_deadline:
                                    continue
                                ws0 = _resolve_cut_widths(L0, lifted_segs, net_segs)
                                if not ws0:
                                    continue
                                vk_map0 = {(gvk[0], gvk[1], layer_to_idx[L0]): (v_keep.x, v_keep.y)}
                                r_a = None
                                for w0 in ws0:
                                    if w0 <= 0.0:
                                        continue
                                    r_a = _route_single_layer_taps(L0, w0, taps0[L0], vk_map0, max_iters=14000)
                                    if r_a is not None:
                                        break
                                if r_a is None:
                                    continue
                                segs_a, ep_a0, ep_a1 = r_a
                                for L1 in elig_1:
                                    if L1 == L0 or L1 not in vk_ls or _vnow() >= net_deadline:
                                        continue
                                    ws1 = _resolve_cut_widths(L1, lifted_segs, net_segs)
                                    if not ws1:
                                        continue
                                    vk_map1 = {(gvk[0], gvk[1], layer_to_idx[L1]): (v_keep.x, v_keep.y)}
                                    r_b = None
                                    for w1 in ws1:
                                        if w1 <= 0.0:
                                            continue
                                        r_b = _route_single_layer_taps(L1, w1, vk_map1, taps1[L1], max_iters=14000)
                                        if r_b is not None:
                                            break
                                    if r_b is None:
                                        continue
                                    segs_b, ep_b0, ep_b1 = r_b
                                    drop_v_sub = lift_v - {id(v_keep)}
                                    if _verify_and_commit(
                                        lift_s, drop_v_sub, segs_a + segs_b,
                                        {L0: [ep_a0, ep_a1], L1: [ep_b0, ep_b1]},
                                        len(drop_v_sub), old_len, old_wc
                                    ):
                                        changed_net = True
                                        break
                    if changed_net:
                        break

                if not changed_net:
                    break
                _pre_prune_vias = [v for v in pcb_data.vias if v.net_id == net_id]
                _p_h, _p_v, _p_n, _p_b = _prune_redundant_vias(
                    pcb_data,
                    scope_net_ids=scope_net_ids,
                    zoned_nets=zoned_nets,
                    skip_set=skip_set,
                    copper_layers=copper_layers,
                    keep_input_copper=keep_input_copper,
                    routed_seg_ids=routed_seg_ids,
                    routed_via_ids=routed_via_ids,
                    board_seg_to_wl=board_seg_to_wl,
                    board_via_to_wl=board_via_to_wl,
                    removed_routed_seg_ids=removed_routed_seg_ids,
                    removed_routed_via_ids=removed_routed_via_ids,
                    orig_segs_to_remove=orig_segs_to_remove,
                    orig_vias_to_remove=orig_vias_to_remove,
                    tol=tol,
                    locked_fn=locked_fn,
                    soft_joint_pairs_fn=soft_joint_pairs_fn,
                    dangling_end_count_fn=dangling_end_count_fn,
                    via_support_ok_fn=via_support_ok_fn,
                    invalidate_caches_fn=invalidate_caches_fn,
                    target_net_ids={net_id},
                )
                ops_done += _p_h
                vias_done += _p_v
                nets_changed.update(_p_n)
                saved_bcu_mm += _p_b
                if _p_v > 0:
                    outer_changed = True
                    segs_by_net_st[net_id] = [s for s in pcb_data.segments if s.net_id == net_id]
                    vias_by_net[net_id] = [v for v in pcb_data.vias if v.net_id == net_id]
                    _post_prune_vids = {id(v) for v in vias_by_net[net_id]}
                    _pruned_vias = [v for v in _pre_prune_vias if id(v) not in _post_prune_vids]
                    obs_by_tw.clear()
                    _st_tpl_on_commit(net_id, _pruned_vias)

        if not outer_changed:
            break

    return ops_done, vias_done, nets_changed, saved_bcu_mm

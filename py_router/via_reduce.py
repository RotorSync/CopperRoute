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
        via_copper_layers,
    )
    from check_drc import point_to_pad_distance, pad_copper_layers
    from kicad_parser import pad_is_plated_through

    active_segs = [s for s in segs if _seg_len(s) > 1e-6]
    if not active_segs:
        return 0, 0

    by_layer: Dict[str, List[Segment]] = defaultdict(list)
    for s in active_segs:
        by_layer[s.layer].append(s)

    # 1. Split each segment at interior T-junctions, same-layer crossings, and via hits
    #    so every physical junction is an explicit graph vertex.
    sub_segs: List[Tuple[float, float, float, float, str, float]] = []
    via_layer_cache: Dict[int, Set[str]] = {}
    for v in vias:
        via_layer_cache[id(v)] = set(via_copper_layers(v, copper_layers))

    for layer, lsegs in by_layer.items():
        n = len(lsegs)
        splits: List[List[float]] = [[0.0, 1.0] for _ in range(n)]
        # Endpoint-on-interior T-junctions & crossings
        for i in range(n):
            si = lsegs[i]
            dxi, dyi = si.end_x - si.start_x, si.end_y - si.start_y
            L2i = dxi * dxi + dyi * dyi
            if L2i < 1e-12:
                continue
            hi = (si.width or 0.0) / 2.0
            for j in range(i + 1, n):
                sj = lsegs[j]
                dxj, dyj = sj.end_x - sj.start_x, sj.end_y - sj.start_y
                L2j = dxj * dxj + dyj * dyj
                if L2j < 1e-12:
                    continue
                hj = (sj.width or 0.0) / 2.0
                # Fast bbox reject
                pad_m = hi + hj + tol
                if (max(si.start_x, si.end_x) + pad_m < min(sj.start_x, sj.end_x)
                        or max(sj.start_x, sj.end_x) + pad_m < min(si.start_x, si.end_x)
                        or max(si.start_y, si.end_y) + pad_m < min(sj.start_y, sj.end_y)
                        or max(sj.start_y, sj.end_y) + pad_m < min(si.start_y, si.end_y)):
                    continue
                # Check endpoints of sj landing on interior of si
                for px, py in ((sj.start_x, sj.start_y), (sj.end_x, sj.end_y)):
                    t = ((px - si.start_x) * dxi + (py - si.start_y) * dyi) / L2i
                    if 1e-4 < t < 1.0 - 1e-4:
                        qx, qy = si.start_x + t * dxi, si.start_y + t * dyi
                        if math.hypot(px - qx, py - qy) <= max(tol, hi + 0.02):
                            splits[i].append(t)
                # Check endpoints of si landing on interior of sj
                for px, py in ((si.start_x, si.start_y), (si.end_x, si.end_y)):
                    u = ((px - sj.start_x) * dxj + (py - sj.start_y) * dyj) / L2j
                    if 1e-4 < u < 1.0 - 1e-4:
                        qx, qy = sj.start_x + u * dxj, sj.start_y + u * dyj
                        if math.hypot(px - qx, py - qy) <= max(tol, hj + 0.02):
                            splits[j].append(u)
                # Check proper segment-segment crossing
                hit = _seg_seg_intersection_t(
                    si.start_x, si.start_y, si.end_x, si.end_y,
                    sj.start_x, sj.start_y, sj.end_x, sj.end_y,
                )
                if hit is not None:
                    ti, uj = hit
                    if 1e-4 < ti < 1.0 - 1e-4:
                        splits[i].append(ti)
                    if 1e-4 < uj < 1.0 - 1e-4:
                        splits[j].append(uj)
            # Split at any via landing on interior of si on this layer
            for v in vias:
                if layer not in via_layer_cache[id(v)]:
                    continue
                vr = (getattr(v, "size", 0.6) or 0.6) / 2.0
                t = ((v.x - si.start_x) * dxi + (v.y - si.start_y) * dyi) / L2i
                if 1e-4 < t < 1.0 - 1e-4:
                    qx, qy = si.start_x + t * dxi, si.start_y + t * dyi
                    if math.hypot(v.x - qx, v.y - qy) <= vr + hi + tol:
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
        hw = (w or 0.2) / 2.0
        if hw > max_hw:
            max_hw = hw
        ep_xy_l.append((x0, y0, layer, hw))
        ep_xy_l.append((x1, y1, layer, hw))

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
    buckets: Dict[Tuple[str, int, int], List[int]] = defaultdict(list)
    for idx, (px, py, pl, _hw) in enumerate(ep_xy_l):
        buckets[(pl, int(math.floor(px / cell)), int(math.floor(py / cell)))].append(idx)

    for idx, (px, py, pl, hwi) in enumerate(ep_xy_l):
        seg_i = idx // 2
        bx, by = int(math.floor(px / cell)), int(math.floor(py / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for j in buckets.get((pl, bx + dx, by + dy), ()):
                    if j <= idx or (j // 2) == seg_i:
                        continue
                    qx, qy, _, hwj = ep_xy_l[j]
                    touch_r = max(tol, hwi + hwj)
                    if math.hypot(px - qx, py - qy) <= touch_r:
                        ra, rb = _ep_find(idx), _ep_find(j)
                        if ra == rb:
                            continue
                        if _ep_find(idx ^ 1) == rb or _ep_find(j ^ 1) == ra:
                            continue
                        _ep_union(ra, rb)

    root_to_v: Dict[int, int] = {}
    # Keep ALL member endpoints per layer so via/pad copper-width contact checks
    # exact per-segment half-width even when a cluster merges endpoints.
    v_by_layer: Dict[str, List[Tuple[int, float, float, float]]] = defaultdict(list)
    for idx in range(n_ep):
        r = _ep_find(idx)
        if r not in root_to_v:
            root_to_v[r] = len(root_to_v)
        vid = root_to_v[r]
        px, py, pl, hw = ep_xy_l[idx]
        v_by_layer[pl].append((vid, px, py, hw))

    edges: List[Tuple[int, int]] = []
    for i in range(len(sub_segs)):
        u = root_to_v[_ep_find(2 * i)]
        v = root_to_v[_ep_find(2 * i + 1)]
        if u != v:
            edges.append((u, v))

    def _star_bridge(vids: Set[int]) -> None:
        if len(vids) < 2:
            return
        ordered = sorted(vids)
        hub = ordered[0]
        for other in ordered[1:]:
            edges.append((hub, other))

    # 3. Via bridges strictly on via_copper_layers(v, copper_layers) including
    #    trace half-width for physical copper overlap (Codex R2 P1 #2).
    sub_by_layer: Dict[str, List[Tuple[int, int, float, float, float, float, float]]] = defaultdict(list)
    for i, (x0, y0, x1, y1, layer, w) in enumerate(sub_segs):
        sub_by_layer[layer].append((
            root_to_v[_ep_find(2 * i)],
            root_to_v[_ep_find(2 * i + 1)],
            x0, y0, x1, y1, (w or 0.2) / 2.0,
        ))

    for v in vias:
        v_layers = via_layer_cache[id(v)]
        vr = (getattr(v, "size", 0.6) or 0.6) / 2.0
        hit_v: Set[int] = set()
        for layer in v_layers:
            for vid, px, py, hw in v_by_layer.get(layer, ()):
                if math.hypot(px - v.x, py - v.y) <= vr + hw + tol:
                    hit_v.add(vid)
            for u_id, v_id, x0, y0, x1, y1, hw in sub_by_layer.get(layer, ()):
                if (u_id not in hit_v and v_id not in hit_v
                        and point_to_segment_distance(v.x, v.y, x0, y0, x1, y1) <= vr + hw + tol):
                    hit_v.add(u_id)
        _star_bridge(hit_v)

    # 4. Pad contacts (BOTH SMD and plated TH) on all flashed layers including trace half-width
    for pad in pads:
        if getattr(pad, "pad_type", "") == "np_thru_hole":
            continue
        p_layers = pad_copper_layers(pad, copper_layers)
        if not p_layers:
            continue
        is_th = pad_is_plated_through(pad)
        if is_th:
            hit_all: Set[int] = set()
            for layer in p_layers:
                for vid, px, py, hw in v_by_layer.get(layer, ()):
                    if point_to_pad_distance(px, py, pad) <= hw + tol + 0.02:
                        hit_all.add(vid)
            _star_bridge(hit_all)
        else:
            for layer in p_layers:
                hit_l: Set[int] = set()
                for vid, px, py, hw in v_by_layer.get(layer, ()):
                    if point_to_pad_distance(px, py, pad) <= hw + tol + 0.02:
                        hit_l.add(vid)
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
    max_chain_segs: int = 12,
    max_chain_len_mm: float = 24.0,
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

        for _attempt in range(min(len(net_vias), max_passes)):
            changed_this = False
            by_layer: Dict[str, List[Segment]] = defaultdict(list)
            for s in net_segs:
                by_layer[s.layer].append(s)

            for v in list(net_vias):
                if locked_fn(v) or (keep_input_copper and id(v) not in routed_via_ids):
                    continue
                vr = (getattr(v, "size", 0.6) or 0.6) / 2.0
                touched_layers: Set[str] = set()
                for s in net_segs:
                    if point_to_segment_distance(
                        v.x, v.y, s.start_x, s.start_y, s.end_x, s.end_y
                    ) <= vr + (s.width or 0.0) / 2.0 + tol:
                        touched_layers.add(s.layer)
                for p in net_pads:
                    if getattr(p, "pad_type", "") == "np_thru_hole" or pad_is_plated_through(p):
                        continue
                    if point_to_pad_distance(v.x, v.y, p) <= vr + tol:
                        for L in expand_pad_layers(getattr(p, "layers", None) or (), copper_layers):
                            touched_layers.add(L)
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
                        for tp in th_pads:
                            p_ls = expand_pad_layers(getattr(tp, "layers", None) or (), copper_layers)
                            if L_dst not in p_ls:
                                continue
                            if point_to_pad_distance(cur_pt[0], cur_pt[1], tp) <= (chain[-1].width or 0.2) / 2.0 + tol:
                                hit_th = tp
                                break
                        if hit_th is not None:
                            target_pad = hit_th
                            break
                        hit_other = False
                        for p in net_pads:
                            if p in th_pads or getattr(p, "pad_type", "") == "np_thru_hole":
                                continue
                            if L_src in expand_pad_layers(getattr(p, "layers", None) or (), copper_layers):
                                if point_to_pad_distance(cur_pt[0], cur_pt[1], p) <= (chain[-1].width or 0.2) / 2.0 + tol:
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
                            base_sup = {}
                            for vv in net_vias:
                                if vv is v:
                                    continue
                                _, fx, bs = via_support_parts(
                                    vv, net_segs, net_pads, [], copper_layers)
                                base_sup[id(vv)] = len(set(fx) | set(bs.values()))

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
    via_cost_mm: float = 22.5,
    max_passes: int = 3,
    max_pair_dist_mm: float = 5.5,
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
            via_layers: Dict[int, Tuple[str, ...]] = {}
            via_widths: Dict[Tuple[int, str], float] = {}
            for v in net_vias:
                vr = (getattr(v, "size", 0.6) or 0.6) / 2.0
                vspan = _via_span_map[id(v)]
                ls: Set[str] = set()
                for s in net_segs:
                    if s.layer not in vspan:
                        continue
                    if point_to_segment_distance(
                        v.x, v.y, s.start_x, s.start_y, s.end_x, s.end_y
                    ) <= vr + (s.width or 0.0) / 2.0 + tol:
                        ls.add(s.layer)
                        key = (id(v), s.layer)
                        via_widths[key] = max(via_widths.get(key, 0.0), s.width or 0.2)
                for p in net_pads:
                    if getattr(p, "pad_type", "") == "np_thru_hole" or pad_is_plated_through(p):
                        continue
                    if point_to_pad_distance(v.x, v.y, p) <= vr + tol:
                        for L in expand_pad_layers(getattr(p, "layers", None) or (), copper_layers):
                            if L in vspan:
                                ls.add(L)
                via_layers[id(v)] = tuple(sorted(ls))
            pairs: List[Tuple[float, object, object]] = []
            for i in range(len(net_vias)):
                va = net_vias[i]
                la = via_layers.get(id(va), ())
                if len(la) < 2 or any(L not in allowed_set for L in la):
                    continue
                for j in range(i + 1, len(net_vias)):
                    vb = net_vias[j]
                    lb = via_layers.get(id(vb), ())
                    if len(lb) < 2 or any(L not in allowed_set for L in lb):
                        continue
                    same_exact = (la == lb and len(la) == 2)
                    # Cross-layer through-via merge (e.g. 4L (F.Cu,In1) + (F.Cu,In2)):
                    # valid only when the kept via physically spans every layer touched by both.
                    # Asymmetric cross-layer merge (Codex R1 P2 #9): valid if at
                    # least one of the two vias physically spans the union of both
                    # vias' contacted layers; exact drop_order enforces v_keep's span.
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
                        pairs.append((d, va, vb))
            pairs.sort(key=lambda t: t[0])

            base_conn = None
            base_soft = None
            base_dangles = None
            base_cyc = None
            base_cu_comps = None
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
                        net_id, net_segs, net_vias, net_pads, unflashed_hole_only=True)
                    if base_conn.get("connected") is False:
                        break
                    base_soft = soft_joint_pairs_fn(net_segs, net_vias, net_pads)
                    base_dangles = dangling_end_count_fn(net_segs, net_vias, net_pads)
                    base_cyc, base_cu_comps = _build_net_topology(
                        net_segs, net_vias, net_pads, copper_layers, tol)

                _layers_union = sorted(set(via_layers[id(va)]) | set(via_layers[id(vb)]))
                c_min_ab = min(float(lc_map.get(L, 1.0)) for L in _layers_union)
                _pours = pour_polys_by_layer or {}

                for v_drop, v_keep in drop_order:
                    trial_vias = [vv for vv in net_vias if vv is not v_drop]
                    base_sup = {}
                    for vv in trial_vias:
                        _, fx, bs = via_support_parts(
                            vv, net_segs, net_pads, [], copper_layers)
                        base_sup[id(vv)] = len(set(fx) | set(bs.values()))

                    def _bridge_on_layer(L: str) -> Optional[List[Segment]]:
                        ptA = (v_drop.x, v_drop.y)
                        ptB = (v_keep.x, v_keep.y)
                        w = max(
                            via_widths.get((id(v_drop), L), 0.2),
                            via_widths.get((id(v_keep), L), 0.2),
                        )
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
                                return c
                        astar = local_route_fn(ptA, ptB, L, L, net_id, w, d_pair)
                        if astar and sum(_seg_len(x) for x in astar) <= max_pair_dist_mm * 1.45 + 0.8:
                            if not segs_overlap_pour_fn(astar, L):
                                if (all(clears_fn(x.start_x, x.start_y, x.end_x, x.end_y, L, net_id, x.width) for x in astar)
                                        and same_net_clean_fn(astar, l_segs, [ptA, ptB])):
                                    return astar
                        return None

                    def _removable_direct_link(L: str) -> List[Segment]:
                        vr_d = (getattr(v_drop, "size", 0.6) or 0.6) / 2.0
                        vr_k = (getattr(v_keep, "size", 0.6) or 0.6) / 2.0
                        inc_d = [
                            s for s in by_layer.get(L, [])
                            if point_to_segment_distance(
                                v_drop.x, v_drop.y, s.start_x, s.start_y, s.end_x, s.end_y
                            ) <= vr_d + (s.width or 0.0) / 2.0 + tol
                        ]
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
                        # Never push net new copper onto a strictly higher-cost layer
                        # (preserves Codex R1 #2/#7 invariants on [1, 3] and [1, 10000]).
                        for L, delta_l in net_len_by_l.items():
                            if delta_l > 1e-4 and float(lc_map.get(L, 1.0)) > c_min_ab + 1e-9:
                                return False
                        # On 2L equal-cost boards WITH a B.Cu pour, never shift F.Cu->B.Cu
                        if len(copper_layers) == 2 and _pours.get("B.Cu") and net_len_by_l.get("B.Cu", 0.0) > 1e-4 and net_len_by_l.get("F.Cu", 0.0) < -1e-4:
                            return False
                        # Must be strictly net-cheaper against the 1 saved via
                        if w_delta > max(0.0, via_cost_mm) * 0.65 + 1e-6:
                            return False
                        return True

                    def _test_trial(extra_segs: List[Segment], drop_segs: Sequence[Segment] = ()) -> bool:
                        if not _cost_gate_trial(extra_segs, drop_segs):
                            return False
                        drop_ids = {id(s) for s in drop_segs}
                        trial_segs = [s for s in net_segs if id(s) not in drop_ids] + extra_segs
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
                        # Never increase cycle rank AND never disconnect retained copper
                        # (including padless branches / closed loops -- Codex Finding #2).
                        if after_cyc > base_cyc or after_cu_comps > base_cu_comps:
                            return False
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
                        # Try dropping a single direct link between v_drop and v_keep
                        links = {L: _removable_direct_link(L) for L in drop_layers}
                        for L in drop_layers:
                            if links[L] and _test_trial([], links[L]):
                                chosen_extra, chosen_drop = [], links[L]
                                break
                        if chosen_extra is None:
                            bridges: Dict[str, Optional[List[Segment]]] = {}
                            # Try single-layer bridges (cheapest layer first)
                            for L in drop_layers:
                                br = _bridge_on_layer(L)
                                bridges[L] = br
                                if br is None:
                                    continue
                                if _test_trial(br):
                                    chosen_extra = br
                                    break
                                for L2 in drop_layers:
                                    if L2 != L and links[L2] and _test_trial(br, links[L2]):
                                        chosen_extra, chosen_drop = br, links[L2]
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
    max_span_mm: float = 42.0,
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
    branches_done = 0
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

        for _pass in range(min(len(net_vias) + 2, max_passes)):
            changed_this = False
            by_layer: Dict[str, List[Segment]] = defaultdict(list)
            for s in net_segs:
                by_layer[s.layer].append(s)

            def _pads_at(x: float, y: float, L: str, hw: float):
                hits = []
                for p in net_pads:
                    pl = pad_layers_map.get(id(p))
                    if not pl or L not in pl:
                        continue
                    if point_to_pad_distance(x, y, p) <= hw + tol:
                        hits.append(p)
                return hits

            def _segs_at_pt(x: float, y: float, L: str, exclude_ids: Set[int], radius: float = tol):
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

            visited_vias: Set[int] = set()
            branches = []

            for seed_v in list(net_vias):
                if id(seed_v) in visited_vias or not _droppable_via(seed_v):
                    continue
                vr0 = (getattr(seed_v, "size", 0.6) or 0.6) / 2.0
                if any(
                    point_to_pad_distance(seed_v.x, seed_v.y, p) <= vr0 + tol
                    for p in net_pads
                    if getattr(p, "pad_type", "") != "np_thru_hole"
                ):
                    continue
                inc0 = [
                    s for s in net_segs
                    if point_to_segment_distance(
                        seed_v.x, seed_v.y, s.start_x, s.start_y, s.end_x, s.end_y
                    ) <= vr0 + (s.width or 0.0) / 2.0 + tol
                ]
                if len(inc0) != 2 or inc0[0].layer == inc0[1].layer:
                    continue
                if not (_modifiable_seg(inc0[0]) and _modifiable_seg(inc0[1])):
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
                for v in chain_vias:
                    visited_vias.add(id(v))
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

                    def _cand_hits_non_anchor_pad(cand: List[Segment]) -> bool:
                        """Codex R2 P1 #2: exact pad-shape gap check against non-anchor same-net pads."""
                        for x in cand:
                            hwx = (x.width or 0.0) / 2.0
                            for p in non_anchor_dst_pads:
                                if _seg_pad_gap(
                                    x.start_x, x.start_y, x.end_x, x.end_y, p
                                ) <= hwx + tol:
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
                        if cand_len * c_dst - old_wcost > n_v * max(0.0, via_cost_mm) * 0.85 + 1e-6:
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
                        base_sup = {}
                        for vv in trial_vias:
                            _, fx, bs = via_support_parts(
                                vv, net_segs, net_pads, [], copper_layers)
                            base_sup[id(vv)] = len(set(fx) | set(bs.values()))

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
                        for vv in trial_vias:
                            b_s = base_sup.get(id(vv), 0)
                            if b_s >= 1:
                                _sp, _fx, _bs = via_support_parts(
                                    vv, trial_segs, net_pads, [], copper_layers)
                                _a_s = len(set(_fx) | set(_bs.values()))
                                if _a_s < min(b_s, 2):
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

    return branches_done, vias_done, nets_changed, saved_bcu_mm

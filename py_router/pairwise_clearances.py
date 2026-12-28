"""Pairwise .kicad_dru clearance rules (galvanic isolation moats, HV domains).

KiCad designs express isolation moats and cross-domain clearances in `.kicad_dru`
as two-sided clearance rules, e.g.:

    (rule "CAN isolation moat >= 2.30mm all layers"
      (condition "(A.NetName == 'CAN_5V_ISO' || ...) && (B.NetName != 'CAN_5V_ISO' && ...)")
      (constraint clearance (min 2.3mm)))

The router's shared obstacle map only inflates obstacles by per-netclass clearance
(`max(class_a, class_b)`), so cross-domain moat clearances were previously ignored
during routing and plane finalize.

This module extracts factorizable two-sided clearance rules from `DesignRules` in
O(N) time, caches per-domain obstacle halos (tracks, vias, pads, and zones), and
stamps them around A* searches whenever a bound net routes. On boards with no
pairwise clearance rules it is a complete no-op (single `getattr` check).
"""
from __future__ import annotations

import contextlib
from dataclasses import replace
from typing import Dict, FrozenSet, Iterable, List, Optional, Set, Tuple

import numpy as np


def _ast_sides(node) -> Tuple[bool, bool]:
    """Return (uses_A, uses_B) for a design_rules condition AST node."""
    if not isinstance(node, tuple) or not node:
        return False, False
    tag = node[0]
    if tag in ('prop', 'call', 'area'):
        side = node[1]
        return (side in ('A', 'AB'), side in ('B', 'AB'))
    ua = ub = False
    for child in node[1:]:
        ca, cb = _ast_sides(child)
        ua = ua or ca
        ub = ub or cb
    return ua, ub


def _split_or_branches(node) -> List[object]:
    """Flatten top-level ('or', left, right) disjuncts (handles symmetric
    KiCad idioms like '(A_iso && B_gnd) || (B_iso && A_gnd)'; Issue #12)."""
    if isinstance(node, tuple) and len(node) == 3 and node[0] == 'or':
        return _split_or_branches(node[1]) + _split_or_branches(node[2])
    return [node]


def _split_and_conjuncts(node) -> List[object]:
    """Flatten top-level ('and', left, right) conjuncts."""
    if isinstance(node, tuple) and len(node) == 3 and node[0] == 'and':
        return _split_and_conjuncts(node[1]) + _split_and_conjuncts(node[2])
    return [node]


def _make_and(nodes: List[object]):
    if not nodes:
        return None
    cur = nodes[0]
    for nxt in nodes[1:]:
        cur = ('and', cur, nxt)
    return cur


def derive_pairwise_clearances(rules, pcb_data) -> List[dict]:
    """Derive symmetric pairwise net-group clearance rules from `rules`.

    Returns a list of dicts:
        {
            'rule': str,
            'clearance': float,       # mm
            'layers': frozenset[str],
            'group_a': frozenset[int],
            'group_b': frozenset[int],
        }
    """
    if rules is None or pcb_data is None:
        return []
    from design_rules import Unsupported, _eval
    copper = list(getattr(pcb_data.board_info, 'copper_layers', None)
                  or getattr(rules, 'copper_layers', None) or [])
    if not copper:
        return []
    nids = sorted(nid for nid, n in pcb_data.nets.items() if nid and getattr(n, 'name', ''))
    if len(nids) < 2:
        return []

    out: List[dict] = []
    for rule in getattr(rules, 'rules', None) or ():
        if getattr(rule, 'severity', None) == 'ignore':
            continue
        if getattr(rule, 'unsupported', None) or getattr(rule, 'coupled', False):
            continue
        if getattr(rule, 'keep_apart', False):
            continue
        clr_c = (rule.constraints or {}).get('clearance')
        if not clr_c:
            continue
        req_clr = clr_c.get('min')
        if req_clr is None or req_clr <= 0.0:
            continue
        ast = getattr(rule, 'condition', None)
        if ast is None:
            continue
        ua, ub = _ast_sides(ast)
        if not (ua or ub):
            continue
        rule_layers = rule.layers_for(copper)
        rule_layers = list(copper) if rule_layers is None else list(rule_layers)
        if not rule_layers:
            continue
        bmin = (getattr(rules, 'board_min', None) or {}).get('min_clearance') or 0.0
        if req_clr <= bmin + 1e-6:
            continue
        sample_layer = rule_layers[0]
        branches = _split_or_branches(ast)
        # Every branch must be cleanly factorable into A-only / B-only conjuncts
        # so we never partially honour a rule with an unmodelled branch.
        branch_pairs: List[Tuple[FrozenSet[int], FrozenSet[int]]] = []
        all_branches_ok = True
        for br in branches:
            conjuncts = _split_and_conjuncts(br)
            a_parts, b_parts, g_parts, mixed = [], [], [], False
            for c in conjuncts:
                ca, cb = _ast_sides(c)
                if ca and cb:
                    mixed = True
                    break
                elif ca:
                    a_parts.append(c)
                elif cb:
                    b_parts.append(c)
                else:
                    g_parts.append(c)
            if mixed or (not a_parts and not b_parts):
                all_branches_ok = False
                break
            pred_a = _make_and(g_parts + a_parts) if a_parts else None
            pred_b = _make_and(g_parts + b_parts) if b_parts else None
            try:
                group_a: Set[int] = set()
                group_b: Set[int] = set()
                for nid in nids:
                    item_a = rules.item_for_net(nid, 'track', sample_layer)
                    item_b = rules.item_for_net(nid, 'track', sample_layer)
                    if pred_a is None or bool(_eval(pred_a, item_a, None, sample_layer)):
                        group_a.add(nid)
                    if pred_b is None or bool(_eval(pred_b, None, item_b, sample_layer)):
                        group_b.add(nid)
            except (Unsupported, Exception):
                all_branches_ok = False
                break
            if not group_a or not group_b:
                continue
            if len(group_a) == len(nids) and len(group_b) == len(nids):
                all_branches_ok = False
                break
            ga_f, gb_f = frozenset(group_a), frozenset(group_b)
            # Deduplicate symmetric mirrors ((A, B) == (B, A))
            canon = (ga_f, gb_f) if (len(ga_f), sorted(ga_f)) <= (len(gb_f), sorted(gb_f)) else (gb_f, ga_f)
            if canon not in branch_pairs:
                branch_pairs.append(canon)
        if not all_branches_ok or not branch_pairs:
            continue
        rl_f = frozenset(rule_layers)
        for ga_f, gb_f in branch_pairs:
            out.append({
                'rule': rule.name,
                'clearance': float(req_clr),
                'layers': rl_f,
                'group_a': ga_f,
                'group_b': gb_f,
            })
        if not getattr(rule, 'honoured', None):
            tot_a = len(set().union(*(p[0] for p in branch_pairs)))
            tot_b = len(set().union(*(p[1] for p in branch_pairs)))
            rule.honoured = (
                f"honoured as pairwise moat clearance ({req_clr:g}mm between "
                f"{tot_a} and {tot_b} net(s))"
            )
    return out


def attach(pcb_data, moats: Optional[List[dict]]) -> None:
    """Attach derived pairwise clearance rules to pcb_data (and clear cache)."""
    if pcb_data is None:
        return
    pcb_data._pairwise_clearances = list(moats) if moats else []
    pcb_data._pairwise_clearance_cells = {}


def pair_min_clearance(pcb_data, nid_a: int, nid_b: int,
                       layer: Optional[str] = None) -> float:
    """Return the strictest pairwise moat clearance (mm) between nid_a and nid_b
    on `layer` (or across all layers if layer is None), or 0.0 if none applies."""
    if not nid_a or not nid_b or nid_a == nid_b:
        return 0.0
    moats = getattr(pcb_data, '_pairwise_clearances', None)
    if not moats:
        return 0.0
    best = 0.0
    for m in moats:
        if layer is not None and layer not in m['layers']:
            continue
        ga, gb = m['group_a'], m['group_b']
        if (nid_a in ga and nid_b in gb) or (nid_a in gb and nid_b in ga):
            c = m['clearance']
            if c > best:
                best = c
    return best


def _other_requirements(pcb_data, net_ids: Iterable[int],
                        base_clearance: float,
                        layers: Iterable[str]) -> List[Tuple[FrozenSet[int], float, FrozenSet[str]]]:
    """Return list of (other_nids, req_clearance, active_layers) for net_ids."""
    moats = getattr(pcb_data, '_pairwise_clearances', None)
    if not moats:
        return []
    nset = {nid for nid in net_ids if nid}
    if not nset:
        return []
    layer_set = frozenset(layers)
    # Merge requirements by (other_group, active_layers) keeping max clearance.
    by_key: Dict[Tuple[FrozenSet[int], FrozenSet[str]], float] = {}
    for m in moats:
        req = m['clearance']
        if req <= base_clearance + 1e-6:
            continue
        active_layers = m['layers'] & layer_set
        if not active_layers:
            continue
        ga, gb = m['group_a'], m['group_b']
        others: Set[int] = set()
        if nset & ga:
            others |= (gb - nset)
        if nset & gb:
            others |= (ga - nset)
        if not others:
            continue
        key = (frozenset(others), active_layers)
        if req > by_key.get(key, 0.0):
            by_key[key] = req
    return [(k[0], v, k[1]) for k, v in by_key.items()]


def _disk_offsets(radius_cells: int) -> Tuple[np.ndarray, np.ndarray]:
    if radius_cells <= 0:
        return np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)
    r = int(radius_cells)
    g = np.arange(-r, r + 1, dtype=np.int32)
    dx, dy = np.meshgrid(g, g, indexing='xy')
    mask = (dx * dx + dy * dy) <= (r * r)
    return dx[mask].astype(np.int32), dy[mask].astype(np.int32)


def _shell_of_mask(mask2d: np.ndarray, wall_cells: int = 4) -> np.ndarray:
    """Keep only the boundary shell (depth `wall_cells`) of a 2D boolean mask.

    Any 8-connected A* path starting outside the blocked region cannot cross a
    wall of thickness >= 2 cells, so keeping a 4-cell shell reduces stamped cell
    counts by 10-30x on large isolation moats while remaining 100% impenetrable.
    For small regions (<= 40_000 True cells), keep the full mask as-is.
    """
    if int(mask2d.sum()) <= 40_000:
        return mask2d
    # Erode by `wall_cells` using fast 1D separable sliding-AND along rows then cols
    # (no scipy dependency in hot loop; exact Chebyshev erosion of radius wall_cells).
    eroded = mask2d
    for _ in range(wall_cells):
        # 3x3 erosion: cell stays True iff it and all 8 neighbors are True
        if eroded.shape[0] < 3 or eroded.shape[1] < 3:
            return mask2d
        h = np.zeros_like(eroded)
        h[:, 1:-1] = eroded[:, :-2] & eroded[:, 1:-1] & eroded[:, 2:]
        v = np.zeros_like(eroded)
        v[1:-1, :] = h[:-2, :] & h[1:-1, :] & h[2:, :]
        eroded = v
        if not eroded.any():
            return mask2d
    return mask2d & (~eroded)


def _rasterize_domain_halo(
    pcb_data, other_nids: FrozenSet[int], req_clr: float,
    active_layers: FrozenSet[str], config,
    all_layers: List[str],
    *, tracks: bool = True, vias: bool = True,
    extra_clearance: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute (track_cells (N,3), via_cells (M,2)) to block around all copper
    (pads, zones, segments, vias) of `other_nids` at clearance `req_clr`.

    Uses a 2D boolean board-grid canvas (zero np.unique overhead) and extracts a
    sealed multi-cell boundary shell on huge masks so per-net stamp/unstamp stays
    sub-millisecond even for 6mm galvanic isolation moats.
    """
    from routing_config import GridCoord
    from routing_utils import build_layer_map
    from obstacle_map import _rasterize_polygon_box, _box_masked_cells, GRID_TIE_EPS
    from kicad_parser import pad_is_plated_through

    coord = GridCoord(config.grid_step)
    step = config.grid_step
    layer_map = build_layer_map(all_layers)
    active_idxs = [layer_map[l] for l in all_layers if l in active_layers]
    if not active_idxs:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)

    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    t_half = config.track_width / 2.0 + extra_clearance
    v_half = config.via_size / 2.0 + extra_clearance
    t_clear = req_clr + t_half
    v_clear = req_clr + v_half

    # Gather geometry of other_nids first so we size the 2D canvas tightly!
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    o_pads = []
    for nid in other_nids:
        for pad in pads_by_net.get(nid, ()):
            if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                continue
            pr = max(pad.size_x or 0.0, pad.size_y or 0.0) * 0.5
            is_th = pad_is_plated_through(pad)
            if is_th:
                p_idxs = active_idxs
            else:
                p_idxs = [layer_map[l] for l in (pad.layers or ())
                          if l in layer_map and l in active_layers]
                if not p_idxs and any(l == '*.Cu' for l in (pad.layers or ())):
                    p_idxs = active_idxs
            if p_idxs or is_th:
                o_pads.append((pad.global_x, pad.global_y, pr, p_idxs, is_th))

    o_zones = []
    for z in (getattr(pcb_data, 'zones', None) or ()):
        if getattr(z, 'net_id', None) not in other_nids:
            continue
        poly = getattr(z, 'polygon', None) or ()
        if len(poly) < 3:
            continue
        zlayer = getattr(z, 'layer', '')
        z_layers = [zlayer] if zlayer else list(getattr(z, 'layers', None) or ())
        z_on_rule = any(zl in active_layers or zl == '*.Cu' for zl in z_layers)
        z_track_idxs = [layer_map[zl] for zl in z_layers if zl in layer_map and zl in active_layers]
        if z_track_idxs or (vias and z_on_rule):
            o_zones.append((poly, z_track_idxs, z_on_rule))

    o_segs = []
    for s in (getattr(pcb_data, 'segments', None) or ()):
        if s.net_id not in other_nids or s.layer not in active_layers:
            continue
        li = layer_map.get(s.layer)
        o_segs.append((s.start_x, s.start_y, s.end_x, s.end_y, (s.width or 0.0) * 0.5, li))

    o_vias = []
    for v in (getattr(pcb_data, 'vias', None) or ()):
        if v.net_id not in other_nids:
            continue
        o_vias.append((v.x, v.y, (v.size or 0.0) * 0.5))

    if not (o_pads or o_zones or o_segs or o_vias):
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)

    # Tight bounding box around all geometry of other_nids + max halo radius
    max_r = max(t_clear, v_clear) + step
    xs_b, ys_b = [], []
    for x, y, pr, _, _ in o_pads:
        xs_b.extend((x - pr - max_r, x + pr + max_r))
        ys_b.extend((y - pr - max_r, y + pr + max_r))
    for poly, _, _ in o_zones:
        pxs = [pt[0] for pt in poly]
        pys = [pt[1] for pt in poly]
        xs_b.extend((min(pxs) - max_r, max(pxs) + max_r))
        ys_b.extend((min(pys) - max_r, max(pys) + max_r))
    for x1, y1, x2, y2, sw, _ in o_segs:
        xs_b.extend((min(x1, x2) - sw - max_r, max(x1, x2) + sw + max_r))
        ys_b.extend((min(y1, y2) - sw - max_r, max(y1, y2) + sw + max_r))
    for vx, vy, vr in o_vias:
        xs_b.extend((vx - vr - max_r, vx + vr + max_r))
        ys_b.extend((vy - vr - max_r, vy + vr + max_r))

    bx0, bx1 = min(xs_b), max(xs_b)
    by0, by1 = min(ys_b), max(ys_b)
    if clip is not None:
        bx0 = max(bx0, clip[0]); bx1 = min(bx1, clip[2])
        by0 = max(by0, clip[1]); by1 = min(by1, clip[3])
    if bx0 > bx1 or by0 > by1:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)

    gx0, gy0 = coord.to_grid(bx0, by0)
    gx1, gy1 = coord.to_grid(bx1, by1)
    nx = gx1 - gx0 + 1
    ny = gy1 - gy0 + 1
    if nx <= 0 or ny <= 0:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)

    try:
        from grid_router import paint_domain_halo_rs as _paint_halo_rs
    except Exception:
        _paint_halo_rs = None

    if _paint_halo_rs is not None:
        t_circles: Dict[int, list] = {li: [] for li in active_idxs} if tracks else {}
        t_capsules: Dict[int, list] = {li: [] for li in active_idxs} if tracks else {}
        v_circles: list = []
        v_capsules: list = []

        for px, py, pr, p_idxs, is_th in o_pads:
            if tracks and p_idxs:
                tr = pr + t_clear
                for li in p_idxs:
                    t_circles[li].append((px, py, tr))
            if vias and (is_th or p_idxs):
                v_circles.append((px, py, pr + v_clear))

        for x1, y1, x2, y2, sw, li in o_segs:
            if tracks and li is not None:
                t_capsules[li].append((x1, y1, x2, y2, sw + t_clear))
            if vias:
                v_capsules.append((x1, y1, x2, y2, sw + v_clear))

        for vx, vy, vr in o_vias:
            if tracks:
                tr = vr + t_clear
                for li in active_idxs:
                    t_circles[li].append((vx, vy, tr))
            if vias:
                v_circles.append((vx, vy, vr + v_clear))

        t_masks = {}
        if tracks:
            for li in active_idxs:
                if t_circles[li] or t_capsules[li]:
                    t_masks[li] = _paint_halo_rs(
                        ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                        t_circles[li], t_capsules[li])
                else:
                    t_masks[li] = np.zeros((ny, nx), dtype=bool)
        if vias:
            if v_circles or v_capsules:
                v_mask = _paint_halo_rs(
                    ny, nx, gx0, gy0, bx0, by0, bx1, by1, step,
                    v_circles, v_capsules)
            else:
                v_mask = np.zeros((ny, nx), dtype=bool)
        else:
            v_mask = None
    else:
        t_masks = {li: np.zeros((ny, nx), dtype=bool) for li in active_idxs} if tracks else {}
        v_mask = np.zeros((ny, nx), dtype=bool) if vias else None
        disk_cache: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def _get_disk(r_cells: int):
            hit = disk_cache.get(r_cells)
            if hit is None:
                hit = disk_cache[r_cells] = _disk_offsets(r_cells)
            return hit

        def _paint_circle(cx: float, cy: float, r_mm: float, layer_ids: List[int], for_via: bool):
            gx, gy = coord.to_grid(cx, cy)
            rc = int(np.ceil(r_mm / step))
            if gx + rc < gx0 or gx - rc > gx1 or gy + rc < gy0 or gy - rc > gy1:
                return
            dx, dy = _get_disk(rc)
            lx = (gx - gx0) + dx
            ly = (gy - gy0) + dy
            sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
            if not sel.any():
                return
            lx, ly = lx[sel], ly[sel]
            if for_via:
                v_mask[ly, lx] = True
            else:
                for li in layer_ids:
                    t_masks[li][ly, lx] = True

        def _paint_capsule(x1: float, y1: float, x2: float, y2: float, r_mm: float,
                           layer_ids: List[int], for_via: bool):
            sx0 = max(bx0, min(x1, x2) - r_mm)
            sx1 = min(bx1, max(x1, x2) + r_mm)
            sy0 = max(by0, min(y1, y2) - r_mm)
            sy1 = min(by1, max(y1, y2) + r_mm)
            if sx0 > sx1 or sy0 > sy1:
                return
            cg0, rg0 = coord.to_grid(sx0, sy0)
            cg1, rg1 = coord.to_grid(sx1, sy1)
            cg0 = max(cg0, gx0); cg1 = min(cg1, gx1)
            rg0 = max(rg0, gy0); rg1 = min(rg1, gy1)
            if cg1 < cg0 or rg1 < rg0:
                return
            xs1d = np.arange(cg0, cg1 + 1, dtype=np.int32)
            ys1d = np.arange(rg0, rg1 + 1, dtype=np.int32)
            gxx, gyy = np.meshgrid(xs1d, ys1d, indexing='xy')
            fx = gxx.astype(np.float64) * step
            fy = gyy.astype(np.float64) * step
            vx, vy = x2 - x1, y2 - y1
            len2 = vx * vx + vy * vy
            if len2 > 1e-12:
                t = np.clip(((fx - x1) * vx + (fy - y1) * vy) / len2, 0.0, 1.0)
                px = x1 + t * vx
                py = y1 + t * vy
            else:
                px, py = x1, y1
            m = ((fx - px) ** 2 + (fy - py) ** 2) <= (r_mm + 1e-6) ** 2
            if not m.any():
                return
            rslice = slice(rg0 - gy0, rg1 - gy0 + 1)
            cslice = slice(cg0 - gx0, cg1 - gx0 + 1)
            if for_via:
                v_mask[rslice, cslice] |= m
            else:
                for li in layer_ids:
                    t_masks[li][rslice, cslice] |= m

        for px, py, pr, p_idxs, is_th in o_pads:
            if tracks and p_idxs:
                _paint_circle(px, py, pr + t_clear, p_idxs, False)
            if vias and (is_th or p_idxs):
                _paint_circle(px, py, pr + v_clear, [], True)

        for x1, y1, x2, y2, sw, li in o_segs:
            if tracks and li is not None:
                _paint_capsule(x1, y1, x2, y2, sw + t_clear, [li], False)
            if vias:
                _paint_capsule(x1, y1, x2, y2, sw + v_clear, [], True)

        for vx, vy, vr in o_vias:
            if tracks:
                _paint_circle(vx, vy, vr + t_clear, active_idxs, False)
            if vias:
                _paint_circle(vx, vy, vr + v_clear, [], True)

    for poly, z_track_idxs, z_on_rule in o_zones:
        margin = max(t_clear, v_clear) + step
        zgx, zgy, znx, zny, z_in, z_ed = _rasterize_polygon_box(
            poly, coord, margin, clip_bounds=(bx0, by0, bx1, by1))
        if z_in is None:
            continue
        if tracks and z_track_idxs:
            zm_t = z_in | (z_ed < t_clear - GRID_TIE_EPS)
            if zm_t.any():
                zx, zy = _box_masked_cells(zgx, zgy, znx, zm_t)
                lx = zx - gx0; ly = zy - gy0
                sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
                lx, ly = lx[sel], ly[sel]
                for li in z_track_idxs:
                    t_masks[li][ly, lx] = True
        if vias and z_on_rule:
            zm_v = z_in | (z_ed < v_clear - GRID_TIE_EPS)
            if zm_v.any():
                zx, zy = _box_masked_cells(zgx, zgy, znx, zm_v)
                lx = zx - gx0; ly = zy - gy0
                sel = (lx >= 0) & (lx < nx) & (ly >= 0) & (ly < ny)
                v_mask[ly[sel], lx[sel]] = True

    # Extract sealed boundary shell (O(perimeter) cells on large moats, full on small)
    t_parts = []
    for li, m2d in t_masks.items():
        if not m2d.any():
            continue
        sh = _shell_of_mask(m2d, wall_cells=5)
        ry, rx = np.nonzero(sh)
        pts = np.empty((len(rx), 3), dtype=np.int32)
        pts[:, 0] = rx.astype(np.int32) + gx0
        pts[:, 1] = ry.astype(np.int32) + gy0
        pts[:, 2] = li
        t_parts.append(pts)
    t_arr = np.vstack(t_parts) if t_parts else np.empty((0, 3), dtype=np.int32)

    if v_mask is not None and v_mask.any():
        # For vias, block the FULL mask (not just shell), or wait: an A* path
        # starting outside cannot reach inside the track shell anyway, and full
        # via mask guarantees no via drop / teleport can ever land inside a moat!
        ry, rx = np.nonzero(v_mask)
        v_arr = np.empty((len(rx), 2), dtype=np.int32)
        v_arr[:, 0] = rx.astype(np.int32) + gx0
        v_arr[:, 1] = ry.astype(np.int32) + gy0
    else:
        v_arr = np.empty((0, 2), dtype=np.int32)
    return t_arr, v_arr


def _domain_copper_sig(pcb_data, other_nids: FrozenSet[int]) -> Tuple[int, int]:
    ns = sum(1 for s in (getattr(pcb_data, 'segments', None) or ()) if s.net_id in other_nids)
    nv = sum(1 for v in (getattr(pcb_data, 'vias', None) or ()) if v.net_id in other_nids)
    return (ns, nv)


def _cells_for(pcb_data, net_ids: Iterable[int], config,
               all_layers: Optional[List[str]] = None,
               *, tracks: bool = True, vias: bool = True,
               extra_clearance: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
    if not getattr(pcb_data, '_pairwise_clearances', None):
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    layers = list(all_layers) if all_layers is not None else list(config.layers)
    cu_layers = list(getattr(pcb_data.board_info, 'copper_layers', None) or layers)
    reqs = _other_requirements(pcb_data, net_ids, config.clearance, set(layers) | set(cu_layers))
    if not reqs:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)

    cache: Dict = pcb_data.__dict__.setdefault('_pairwise_clearance_cells', {})
    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    # Cache key for the MERGED requirement set (shared across all primary nets!)
    req_sigs = tuple(sorted(
        (other_nids, round(req_clr, 5), active_layers, _domain_copper_sig(pcb_data, other_nids))
        for other_nids, req_clr, active_layers in reqs
    ))
    merged_key = ('merged', req_sigs, tuple(layers), config.grid_step, config.track_width,
                  config.via_size, round(extra_clearance, 5), tracks, vias, clip)
    merged_hit = cache.get(merged_key)
    if merged_hit is not None:
        return merged_hit

    t_all, v_all = [], []
    for other_nids, req_clr, active_layers, sig in req_sigs:
        key = ('single', other_nids, req_clr, active_layers, tuple(layers),
               config.grid_step, config.track_width, config.via_size,
               round(extra_clearance, 5), tracks, vias, clip, sig)
        hit = cache.get(key)
        if hit is None:
            for k in [k for k in cache if k[0] == 'single' and k[1] == other_nids and k[2] == req_clr and k[-1] != sig]:
                cache.pop(k, None)
            hit = _rasterize_domain_halo(
                pcb_data, other_nids, req_clr, active_layers, config, layers,
                tracks=tracks, vias=vias, extra_clearance=extra_clearance)
            cache[key] = hit
        if len(hit[0]):
            t_all.append(hit[0])
        if len(hit[1]):
            v_all.append(hit[1])

    # Avoid slow np.unique on huge merged arrays: Rust GridObstacleMap uses refcounts,
    # so stamping/unstamping the exact same concatenated array balances identically!
    t_out = np.vstack(t_all) if len(t_all) > 1 else (t_all[0] if t_all else np.empty((0, 3), dtype=np.int32))
    v_out = np.vstack(v_all) if len(v_all) > 1 else (v_all[0] if v_all else np.empty((0, 2), dtype=np.int32))
    # Evict stale merged entries so cache stays bounded
    if len(cache) > 64:
        for k in [k for k in cache if k[0] == 'merged']:
            cache.pop(k, None)
    cache[merged_key] = (t_out, v_out)
    return t_out, v_out


@contextlib.contextmanager
def stamp(obstacles, pcb_data, net_ids: Iterable[int], config,
          extra_clearance: float = 0.0):
    """Temporarily block pairwise isolation-moat halos around foreign-domain
    copper while any net in `net_ids` routes, then remove on exit."""
    if obstacles is None or not getattr(pcb_data, '_pairwise_clearances', None):
        yield
        return
    cells, vias = _cells_for(pcb_data, net_ids, config,
                             extra_clearance=extra_clearance)
    if not len(cells) and not len(vias):
        yield
        return
    from obstacle_map import _rung_small_armed
    small = _rung_small_armed() and hasattr(obstacles, 'add_blocked_vias_small_batch')
    if len(cells):
        obstacles.add_blocked_cells_batch(cells)
    if len(vias):
        obstacles.add_blocked_vias_batch(vias)
        if small:
            obstacles.add_blocked_vias_small_batch(vias)
    try:
        yield
    finally:
        if len(cells):
            obstacles.remove_blocked_cells_batch(cells)
        if len(vias):
            obstacles.remove_blocked_vias_batch(vias)
            if small:
                obstacles.remove_blocked_vias_small_batch(vias)


def stamp_plane_obstacles(obstacles, pcb_data, config, net_id: int,
                          layers: List[str], *,
                          tracks: bool = True, vias: bool = True,
                          track_width: Optional[float] = None) -> None:
    """Permanently stamp pairwise isolation-moat halos into a per-net plane
    obstacle map."""
    if obstacles is None or not getattr(pcb_data, '_pairwise_clearances', None):
        return
    cfg = config
    if track_width is not None and track_width != getattr(config, 'track_width', None):
        cfg = replace(config, track_width=track_width)
    cells, vias_arr = _cells_for(pcb_data, (net_id,), cfg, all_layers=list(layers),
                                 tracks=tracks, vias=vias)
    if len(cells):
        obstacles.add_blocked_cells_batch(cells)
    if len(vias_arr):
        obstacles.add_blocked_vias_batch(vias_arr)

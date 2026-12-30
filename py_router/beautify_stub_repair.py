"""Beautification pass 3: stub repair (Class B pad/via center re-embed +
gap-pair completion + safe spur trim).

PHASE-1 taxonomy (see carrier_lab/stub_pass_findings.md):

  Class A -- dead-end traces rooted at anchors on BROKEN single-chain nets.
      NOT handled here.
  Class B -- off-center landings INSIDE own-net pad/via copper (>0.015 mm from
      center): metric_stubs reports these as stubs because score.py checks
      endpoint-to-center coincidence (<=0.02 mm). Fixed by re-embedding the
      incoming segment (or 2-segment approach) cleanly to the exact pad/via
      center using a direct collinear extension OR a 1-elbow octolinear path
      whose elbow lies STRICTLY OUTSIDE the pad outline / via barrel (so
      StrictRemovalModel never strips it back out as an in-pad/in-via wiggle!).
  Near-miss -- two dangling endpoints of the SAME net+layer facing each other
      within GAP mm: completed with a minimal octolinear connector.
  Spur -- a dangling chain whose junction is a BRANCH point or a FREE isolated
      fragment: trimmed back to the junction without creating a new dangle.

Every removal/addition is gated per-net on check_net_connectivity equal-or-
better, and every added segment on the exact clearance kernels (foreign pad/
seg/via/hole + keepout + edge + earlier additions in this pass) at the routed
clearance -- so connectivity never degrades and DRC never increases. Skips
protected/impedance/locked/readonly segments.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import List, Optional, Tuple

from kicad_parser import Segment, is_immutable_copper, pad_is_plated_through
from net_queries import expand_pad_layers

_TOL = 1e-3
_STUB_TOL = 0.02  # matches quality/score.py metric_stubs & check_connected.points_match


def _point_in_polygon(x: float, y: float, poly) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _pt_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def _dangling_endpoints_layered(pcb_data, tol: float = _STUB_TOL, scope_net_ids=None):
    """Per-(net_id, layer) dangling segment endpoints: endpoints connecting to no
    other same-net copper ON THE SAME LAYER (segment endpoint / pad center /
    layer-spanning via center / same-net T-junction within ``tol``) and not
    inside a same-net+layer zone. Returns list of (x, y, seg, net_id, layer)."""
    from geometry_utils import via_copper_layers, PARTIAL_VIA_TYPES as _BSR_PARTIAL_VT
    from kicad_parser import Via as _BSR_ViaCls
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    cell = max(0.04, 2.0 * tol)
    _floor = math.floor
    _hypot = math.hypot
    grid = defaultdict(list)

    _scope = set(scope_net_ids) if scope_net_ids is not None else None
    segs_by_net_layer = defaultdict(list)
    for s in pcb_data.segments:
        nid_s = s.net_id
        if _scope is not None and nid_s not in _scope:
            continue
        lyr_s = s.layer
        sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
        grid[(nid_s, lyr_s, int(_floor(sx / cell)), int(_floor(sy / cell)))].append((sx, sy))
        grid[(nid_s, lyr_s, int(_floor(ex / cell)), int(_floor(ey / cell)))].append((ex, ey))
        segs_by_net_layer[(nid_s, lyr_s)].append(s)

    _pl_memo = {}
    for nid, pads in pcb_data.pads_by_net.items():
        if _scope is not None and nid not in _scope:
            continue
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            if pad_is_plated_through(p):
                p_layers = cu_layers
            else:
                _raw_pl = getattr(p, 'layers', None) or ()
                _pl_k = tuple(_raw_pl)
                p_layers = _pl_memo.get(_pl_k)
                if p_layers is None:
                    # Codex L1: pass materialized tuple so one-shot iterables are not exhausted
                    p_layers = expand_pad_layers(_pl_k, cu_layers)
                    _pl_memo[_pl_k] = p_layers
            if p_layers:
                # Codex L2: only quantize pad coordinates when the pad actually lands on copper
                px_p, py_p = p.global_x, p.global_y
                gx_p, gy_p = int(_floor(px_p / cell)), int(_floor(py_p / cell))
                for pl in p_layers:
                    grid[(nid, pl, gx_p, gy_p)].append((px_p, py_p))
    for v in pcb_data.vias:
        if _scope is not None and v.net_id not in _scope:
            continue
        if type(v) is _BSR_ViaCls and getattr(v, 'via_type', 'through') not in _BSR_PARTIAL_VT:
            v_ls = cu_layers
        else:
            v_ls = via_copper_layers(v, cu_layers)
        if v_ls:
            # Codex L2: only quantize via coordinates when the via spans a copper layer
            vx_v, vy_v = v.x, v.y
            gx_v, gy_v = int(_floor(vx_v / cell)), int(_floor(vy_v / cell))
            nid_v = v.net_id
            for vl in v_ls:
                grid[(nid_v, vl, gx_v, gy_v)].append((vx_v, vy_v))

    # Wave 67: Build per-(net_id, layer) T-junction segment grids LAZILY only
    # when an endpoint actually has < 2 nearby points in `grid` (skips ~95%+
    # of whole-board tgrid construction on clean routed boards).
    tcell = 2.0
    _nl_tindex_cache = {}

    def _get_nl_tindex(net_id, layer):
        nl_k = (net_id, layer)
        ti = _nl_tindex_cache.get(nl_k)
        if ti is not None:
            return ti
        tg = defaultdict(list)
        tl = []
        for s in segs_by_net_layer.get(nl_k, ()):
            gx0 = int(_floor((min(s.start_x, s.end_x) - tol) / tcell))
            gx1 = int(_floor((max(s.start_x, s.end_x) + tol) / tcell))
            gy0 = int(_floor((min(s.start_y, s.end_y) - tol) / tcell))
            gy1 = int(_floor((max(s.start_y, s.end_y) + tol) / tcell))
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                tl.append(s)
            else:
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        tg[(gx, gy)].append(s)
        ti = (tg, tl)
        _nl_tindex_cache[nl_k] = ti
        return ti

    _grid_get = grid.get
    _NB_OFFSETS = ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    def count_near(px, py, net_id, layer):
        c = 0
        kx = int(_floor(px / cell))
        ky = int(_floor(py / cell))
        for dx, dy in _NB_OFFSETS:
            bkt = _grid_get((net_id, layer, kx + dx, ky + dy))
            if not bkt:
                continue
            for (qx, qy) in bkt:
                adx = px - qx
                if adx < -tol or adx > tol:
                    continue
                ady = py - qy
                if ady < -tol or ady > tol:
                    continue
                if _hypot(adx, ady) <= tol:
                    c += 1
                    if c >= 2:
                        return c
        tg, tl = _get_nl_tindex(net_id, layer)
        tkx, tky = int(_floor(px / tcell)), int(_floor(py / tcell))
        for o in tg.get((tkx, tky), ()):
            if (_hypot(px - o.start_x, py - o.start_y) <= tol
                    or _hypot(px - o.end_x, py - o.end_y) <= tol):
                continue
            if _pt_seg_dist(px, py, o.start_x, o.start_y, o.end_x, o.end_y) <= tol:
                c += 1
                if c >= 2:
                    return c
        for o in tl:
            if (_hypot(px - o.start_x, py - o.start_y) <= tol
                    or _hypot(px - o.end_x, py - o.end_y) <= tol):
                continue
            if _pt_seg_dist(px, py, o.start_x, o.start_y, o.end_x, o.end_y) <= tol:
                c += 1
                if c >= 2:
                    return c
        return c

    zone_index = defaultdict(list)
    for z in pcb_data.zones:
        if z.net_id == 0 or (_scope is not None and z.net_id not in _scope):
            continue
        zone_index[(z.net_id, z.layer)].append(z.polygon)

    def in_same_net_zone(px, py, net_id, layer):
        for poly in zone_index.get((net_id, layer), []):
            if _point_in_polygon(px, py, poly):
                return True
        return False

    out = []
    seen = set()
    for s in pcb_data.segments:
        if _scope is not None and s.net_id not in _scope:
            continue
        for ep in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            key = (s.net_id, s.layer, round(ep[0], 4), round(ep[1], 4))
            if key in seen:
                continue
            seen.add(key)
            if count_near(ep[0], ep[1], s.net_id, s.layer) < 2 and not in_same_net_zone(ep[0], ep[1], s.net_id, s.layer):
                out.append((ep[0], ep[1], s, s.net_id, s.layer))
    return out


def _dangling_endpoints(pcb_data, tol: float = _STUB_TOL):
    """Backward-compatible wrapper returning (x, y) tuples."""
    return [(x, y) for (x, y, _s, _nid, _l) in _dangling_endpoints_layered(pcb_data, tol=tol)]


def _build_seg_index(pcb_data):
    """Spatial hash of segment endpoints -> list of segments touching them."""
    cell = 0.04
    index = defaultdict(list)

    def gkey(px, py):
        return (int(math.floor(px / cell)), int(math.floor(py / cell)))

    for s in pcb_data.segments:
        for ep in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            index[gkey(*ep)].append(s)
    return index, cell


def _owner_of(pcb_data, x, y, seg_index=None, cell=0.04):
    if seg_index is not None:
        kx = int(math.floor(x / cell))
        ky = int(math.floor(y / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for s in seg_index.get((kx + dx, ky + dy), ()):
                    if (math.hypot(s.start_x - x, s.start_y - y) <= _TOL
                            or math.hypot(s.end_x - x, s.end_y - y) <= _TOL):
                        return s
        return None
    for s in pcb_data.segments:
        if (math.hypot(s.start_x - x, s.start_y - y) <= _TOL
                or math.hypot(s.end_x - x, s.end_y - y) <= _TOL):
            return s
    return None


_BSR_EXPAND_CACHE = {}


def _expand_pad_layers_fast(raw_layers, copper_layers):
    key = (tuple(raw_layers or ()), tuple(copper_layers or ('F.Cu', 'B.Cu')))
    hit = _BSR_EXPAND_CACHE.get(key)
    if hit is not None:
        return hit
    res = frozenset(expand_pad_layers(key[0], list(key[1])))
    if len(_BSR_EXPAND_CACHE) >= 2048:
        _BSR_EXPAND_CACHE.clear()
    _BSR_EXPAND_CACHE[key] = res
    return res


_BSR_DRC_HELPERS = [None]


def _get_bsr_drc_helpers():
    h = _BSR_DRC_HELPERS[0]
    if h is None:
        from check_drc import point_to_pad_distance as _ptp, pad_copper_polygons as _pcp
        from connectivity import pad_unflashed_layers as _pul
        h = (_ptp, _pcp, _pul)
        _BSR_DRC_HELPERS[0] = h
    return h


def _in_pad(p, x, y, w=0.0, layer=None, copper_layers=None):
    point_to_pad_distance, _bsr_pcp, _ip_unf = _get_bsr_drc_helpers()
    if getattr(p, 'pad_type', '') == 'np_thru_hole':
        return False
    _cu = copper_layers or ('F.Cu', 'B.Cu')
    if layer is not None and pad_is_plated_through(p):
        if layer in _ip_unf(p, _cu):
            from kicad_parser import pad_drill_capsule as _ip_cap
            from geometry_utils import point_to_segment_distance as _ip_p2s
            _c0, _c1, _cr = _ip_cap(p)
            return max(0.0, _ip_p2s(x, y, _c0[0], _c0[1], _c1[0], _c1[1]) - _cr) <= (w / 2.0) + 0.02
    # Fast bbox reject before layer expansion & exact pad distance (skip if polygon/offset drill)
    lim = (w * 0.5) + 0.03
    if not _bsr_pcp(p, layer=layer) and getattr(p, 'hole_x', None) is None and not (getattr(p, 'drill_w', 0.0) or getattr(p, 'drill_h', 0.0)):
        max_h = max(getattr(p, 'size_x', 0.0) or 0.0, getattr(p, 'size_y', 0.0) or 0.0) * 0.72 + lim
        if abs(x - p.global_x) > max_h or abs(y - p.global_y) > max_h:
            return False
    if layer is not None and not pad_is_plated_through(p):
        p_layers = _expand_pad_layers_fast(getattr(p, 'layers', None), _cu)
        if layer not in p_layers:
            return False
    return point_to_pad_distance(x, y, p, layer=layer) <= (w / 2.0) + 0.02


def _in_own_pad_or_via(pcb_data, x, y, nid, w=0.0, layer=None, copper_layers=None):
    from geometry_utils import via_copper_layers
    cu = copper_layers or list(getattr(getattr(pcb_data, 'board_info', None),
                                       'copper_layers', None) or ['F.Cu', 'B.Cu'])
    for p in pcb_data.pads_by_net.get(nid, []):
        if _in_pad(p, x, y, w=w, layer=layer, copper_layers=cu):
            return True
    for v in pcb_data.vias:
        if v.net_id != nid:
            continue
        if layer is not None and layer not in via_copper_layers(v, cu):
            continue
        vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
        if math.hypot(x - v.x, y - v.y) <= vr + (w / 2.0) + 0.02:
            return True
    return False


def _nbrs_at(segs, x, y, nid, layer, tol=_TOL):
    out = []
    for s in segs:
        if s.net_id != nid or s.layer != layer:
            continue
        if (math.hypot(s.start_x - x, s.start_y - y) <= tol
                or math.hypot(s.end_x - x, s.end_y - y) <= tol):
            out.append(s)
    return out


def _other_end(s, x, y):
    if math.hypot(s.start_x - x, s.start_y - y) <= _TOL:
        return (s.end_x, s.end_y)
    return (s.start_x, s.start_y)


def _anchored_at(pcb_data, x, y, nid, tol=_STUB_TOL, layer=None, seg_w=0.0, copper_layers=None, vias_nid=None):
    """True when (x, y) is anchored on a layer-valid same-net pad or via copper."""
    from check_drc import point_to_pad_distance
    from geometry_utils import via_copper_layers
    cu = copper_layers or list(getattr(getattr(pcb_data, 'board_info', None),
                                       'copper_layers', None) or ['F.Cu', 'B.Cu'])
    hw = (seg_w or 0.0) / 2.0
    reach_tol = hw + tol
    _, _bsr_pcp_a, _ = _get_bsr_drc_helpers()
    for p in pcb_data.pads_by_net.get(nid, []):
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        if not _bsr_pcp_a(p):
            max_h = max(getattr(p, 'size_x', 0.0) or 0.0, getattr(p, 'size_y', 0.0) or 0.0) * 0.72 + reach_tol + 0.01
            if abs(p.global_x - x) > max_h or abs(p.global_y - y) > max_h:
                continue
        if layer is not None and not pad_is_plated_through(p):
            if layer not in _expand_pad_layers_fast(getattr(p, 'layers', None), cu):
                continue
        if math.hypot(p.global_x - x, p.global_y - y) <= tol:
            return True
        if point_to_pad_distance(x, y, p) <= reach_tol:
            return True
    _viter = pcb_data.vias if vias_nid is None else vias_nid
    for v in _viter:
        if vias_nid is None and v.net_id != nid:
            continue
        vr = (getattr(v, 'size', 0.6) or 0.6) * 0.5
        lim_v = vr + reach_tol
        if abs(v.x - x) > lim_v or abs(v.y - y) > lim_v:
            continue
        if layer is not None and layer not in via_copper_layers(v, cu):
            continue
        if math.hypot(v.x - x, v.y - y) <= lim_v:
            return True
    return False


def _walk_chain(pcb_data, x, y, seg_index=None, cell=0.04, readonly_seg_ids=None,
                owner=None, net_id=None, layer=None, copper_layers=None):
    """Walk inward from a dangling endpoint through degree-2 chain on a single
    (net_id, layer) to the first junction. Returns (chain_segments_ordered_free_end_first,
    junction_type) where junction_type is 'anchor' | 'branch' | 'free' | 'protected' | 'no_owner'."""
    segs = pcb_data.segments
    if owner is None:
        owner = _owner_of(pcb_data, x, y, seg_index=seg_index, cell=cell)
        if owner is None:
            return [], 'no_owner'
    nid = owner.net_id if net_id is None else net_id
    layer = owner.layer if layer is None else layer
    if owner.net_id != nid or owner.layer != layer:
        return [], 'no_owner'
    cur = (x, y)
    visited = set()
    chain = []
    def _nbrs_indexed(px, py):
        if seg_index is not None:
            kx = int(math.floor(px / cell))
            ky = int(math.floor(py / cell))
            out = []
            seen_ids = set()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for sg in seg_index.get((kx + dx, ky + dy), ()):
                        oid = id(sg)
                        if oid in seen_ids or sg.net_id != nid or sg.layer != layer:
                            continue
                        if (math.hypot(sg.start_x - px, sg.start_y - py) <= _TOL
                                or math.hypot(sg.end_x - px, sg.end_y - py) <= _TOL):
                            seen_ids.add(oid)
                            out.append(sg)
            return out
        return _nbrs_at(segs, px, py, nid, layer)

    while True:
        nbrs = [s for s in _nbrs_indexed(*cur) if id(s) not in visited]
        if not nbrs:
            return chain, 'free'
        s = nbrs[0]
        if (getattr(s, 'graphic', False) or is_immutable_copper(s)
                or (readonly_seg_ids is not None and id(s) in readonly_seg_ids)):
            return chain, 'protected'
        visited.add(id(s))
        ox, oy = _other_end(s, *cur)
        chain.append(s)
        cur = (ox, oy)
        if _anchored_at(pcb_data, *cur, nid, layer=layer, seg_w=(s.width or 0.2),
                        copper_layers=copper_layers):
            return chain, 'anchor'
        deg = len(_nbrs_indexed(*cur))
        if deg >= 3:
            return chain, 'branch'
        if deg <= 1:
            return chain, 'free'


def _octolinear_path(A, B):
    """Minimal octolinear path points from A to B (axis-aligned or single 45)."""
    ax, ay = A
    bx, by = B
    dx = bx - ax
    dy = by - ay
    adx = abs(dx)
    ady = abs(dy)
    sx = 1.0 if dx >= 0 else -1.0
    sy = 1.0 if dy >= 0 else -1.0
    pts = [A]
    if adx < 1e-9 or ady < 1e-9 or abs(adx - ady) < 1e-6:
        pts.append(B)
        return pts
    if adx >= ady:
        pts.append((round(ax + sx * ady, 4), round(by, 4)))
    else:
        pts.append((round(bx, 4), round(ay + sy * adx, 4)))
    pts.append(B)
    return pts


def _is_octolinear_dir(dx: float, dy: float, tol_deg: float = 0.8) -> bool:
    if math.hypot(dx, dy) < 1e-9:
        return False
    ang = math.degrees(math.atan2(dy, dx)) % 45.0
    return min(ang, 45.0 - ang) <= tol_deg


def _pad_entry_angles(pad):
    from beautify import _pad_entry_info
    return _pad_entry_info(pad)


def _angle_between(a1, a2):
    d = abs(a1 - a2) % 180.0
    return 180.0 - d if d > 90.0 else d


def _same_net_clean_segs(cand_segs, other_same_net_layer_segs, anchor_a, anchor_c):
    from beautify import _same_net_segments_clean
    if cand_segs and len(other_same_net_layer_segs) > 16:
        cx0 = min(min(s.start_x, s.end_x) for s in cand_segs)
        cx1 = max(max(s.start_x, s.end_x) for s in cand_segs)
        cy0 = min(min(s.start_y, s.end_y) for s in cand_segs)
        cy1 = max(max(s.start_y, s.end_y) for s in cand_segs)
        chw = max((s.width or 0.25) for s in cand_segs) * 0.5 + 0.05
        near = []
        for s in other_same_net_layer_segs:
            shw = (s.width or 0.25) * 0.5 + chw
            if (max(s.start_x, s.end_x) + shw < cx0
                    or min(s.start_x, s.end_x) - shw > cx1
                    or max(s.start_y, s.end_y) + shw < cy0
                    or min(s.start_y, s.end_y) - shw > cy1):
                continue
            near.append(s)
        other_same_net_layer_segs = near
    return _same_net_segments_clean(cand_segs, other_same_net_layer_segs, (anchor_a, anchor_c), tol=0.025)


def _local_splice_preserves_connectivity(rem_list, add_segs, layer,
                                         other_layer_segs, pads_nid, vias_nid,
                                         zones_nid, cu_layers, pad_bbox_fn=None):
    """Fast exact sufficient condition proving replacing ``rem_list`` with
    ``add_segs`` on ``layer`` cannot degrade net connectivity (0 calls to
    full-net ``check_net_connectivity``).

    Soundness proof:
      - Requires no zones on the net (zones can bridge arbitrary copper).
      - Requires ``add_segs`` to form a single connected component via shared
        endpoints (<= 1e-4 mm) on ``layer``.
      - Collects every same-net segment (on ``layer``), pad (on ``layer``), and
        via (spanning ``layer``) whose copper comes within a conservative loose
        tolerance of any segment in ``rem_list``.
      - Verifies every such neighbor strictly touches at least one segment in
        ``add_segs`` under the exact contact rules of ``check_connected``.
      - Since every neighbor of ``rem_list`` still connects into the single
        connected subgraph ``add_segs``, the component partition of all other
        net elements is equal or coarser: num_components and disconnected_pads
        can never increase. Returns False (fall back to exact cnc()) whenever
        any precondition is not met.
    """
    if not rem_list or not add_segs:
        return False
    if zones_nid:
        from kicad_parser import pour_zones as _ls_pour_zones
        if any(getattr(z, "layer", None) in (None, layer) for z in _ls_pour_zones(zones_nid)):
            return False
    # Verify all add_segs are on layer and form 1 connected component by endpoints
    n_add = len(add_segs)
    for ns in add_segs:
        if getattr(ns, "layer", None) != layer:
            return False
    if n_add > 1:
        vis = [False] * n_add
        vis[0] = True
        stack = [0]
        while stack:
            ci = stack.pop()
            sc = add_segs[ci]
            c_pts = ((sc.start_x, sc.start_y), (sc.end_x, sc.end_y))
            for ji in range(n_add):
                if vis[ji]:
                    continue
                sj = add_segs[ji]
                if (min(
                        math.hypot(c_pts[0][0] - sj.start_x, c_pts[0][1] - sj.start_y),
                        math.hypot(c_pts[0][0] - sj.end_x, c_pts[0][1] - sj.end_y),
                        math.hypot(c_pts[1][0] - sj.start_x, c_pts[1][1] - sj.start_y),
                        math.hypot(c_pts[1][0] - sj.end_x, c_pts[1][1] - sj.end_y),
                    ) <= 1e-4):
                    vis[ji] = True
                    stack.append(ji)
        if not all(vis):
            return False

    from pcb_modification import _seg_seg_min_dist as _ls_ss_d
    from check_connected import track_reaches_pad as _ls_trp
    from beautify import _seg_pad_edge_dist_exact
    from check_drc import segment_pad_gap as _ls_seg_pad_gap
    from geometry_utils import via_copper_layers as _ls_vcl

    rx0 = min(min(s.start_x, s.end_x) for s in rem_list)
    rx1 = max(max(s.start_x, s.end_x) for s in rem_list)
    ry0 = min(min(s.start_y, s.end_y) for s in rem_list)
    ry1 = max(max(s.start_y, s.end_y) for s in rem_list)
    rhw_max = max((s.width or 0.25) for s in rem_list) * 0.5
    # check_connected defaults to tolerance=0.10mm for L-inf points_match and
    # point_on_segment; pad all loose broadphase filters past sqrt(2)*0.10mm.
    _CC_TOL = 0.10
    loose_pad = max(rhw_max, _CC_TOL) + 0.06

    # 1) Same-layer other segments loosely near rem_list
    for s in other_layer_segs:
        shw = (s.width or 0.25) * 0.5
        sp = max(shw + rhw_max, _CC_TOL * 1.5) + 0.05
        if (max(s.start_x, s.end_x) + sp < rx0
                or min(s.start_x, s.end_x) - sp > rx1
                or max(s.start_y, s.end_y) + sp < ry0
                or min(s.start_y, s.end_y) - sp > ry1):
            continue
        touched_rem = False
        for rs in rem_list:
            r_tol = max((rs.width or 0.25) * 0.5 + shw, _CC_TOL * 1.45) + 0.01
            if _ls_ss_d(s.start_x, s.start_y, s.end_x, s.end_y,
                        rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= r_tol:
                touched_rem = True
                break
        if not touched_rem:
            continue
        # Strict check: copper-cap overlap / crossing (strictly tighter than check_connected)
        if not any(_ls_ss_d(s.start_x, s.start_y, s.end_x, s.end_y,
                            ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                   <= max(shw + (ns.width or 0.25) * 0.5 - 1e-4, 1e-4)
                   for ns in add_segs):
            return False

    # 2) Same-net pads on layer loosely near rem_list
    # Must include check_connected's axis-wise points_match(pad_center, seg_endpoint,
    # max(pad_size/4, seg_width/4, 0.10)) rule as well as copper overlap!
    for p in pads_nid:
        if getattr(p, "pad_type", "") == "np_thru_hole":
            continue
        if pad_bbox_fn is not None:
            px0, py0, px1, py1 = pad_bbox_fn(p)
        else:
            px0, py0, px1, py1 = _pad_bbox_pad_repair(p)
        _pgx, _pgy = p.global_x, p.global_y
        # Include pad center in bbox in case a custom pad's copper polygon is offset from (global_x, global_y)
        if _pgx < px0:
            px0 = _pgx
        if _pgx > px1:
            px1 = _pgx
        if _pgy < py0:
            py0 = _pgy
        if _pgy > py1:
            py1 = _pgy
        _p_pt_tol = max(max(getattr(p, "size_x", 0.0) or 0.0,
                            getattr(p, "size_y", 0.0) or 0.0) * 0.25,
                        rhw_max * 0.5, _CC_TOL) + 0.01
        _p_loose = max(loose_pad, _p_pt_tol)
        if (px1 + _p_loose < rx0 or px0 - _p_loose > rx1
                or py1 + _p_loose < ry0 or py0 - _p_loose > ry1):
            continue
        if not (pad_is_plated_through(p)
                or layer in expand_pad_layers(getattr(p, "layers", None) or (), cu_layers)):
            continue
        touched_rem = False
        for rs in rem_list:
            _rs_hw = (rs.width or 0.25) * 0.5
            if _ls_seg_pad_gap(rs.start_x, rs.start_y, rs.end_x, rs.end_y, p) <= max(_rs_hw, _CC_TOL) + 0.02:
                touched_rem = True
                break
            if _seg_pad_edge_dist_exact(rs, p, copper_layers=cu_layers) <= max(_rs_hw, _CC_TOL) + 0.02:
                touched_rem = True
                break
            # Cover BOTH endpoint proximity AND segment body passing through pad center
            # (check_connected point_on_segment credits pad center on segment body even for offset custom pads)
            if _pt_seg_dist(_pgx, _pgy, rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= max(_rs_hw, _p_pt_tol * 1.45) + 0.01:
                touched_rem = True
                break
        if not touched_rem:
            continue
        if not any(_seg_pad_edge_dist_exact(ns, p, copper_layers=cu_layers, fail_closed_contact=True)
                   <= (ns.width or 0.25) * 0.5 - 1e-4 for ns in add_segs):
            return False

    # 3) Same-net vias spanning layer loosely near rem_list
    for v in vias_nid:
        vr = (getattr(v, "size", 0.6) or 0.6) * 0.5
        vp = max(vr + rhw_max, _CC_TOL * 1.5) + 0.05
        if (v.x + vp < rx0 or v.x - vp > rx1
                or v.y + vp < ry0 or v.y - vp > ry1):
            continue
        if layer not in _ls_vcl(v, cu_layers):
            continue
        touched_rem = False
        for rs in rem_list:
            _v_tol = max(vr + (rs.width or 0.25) * 0.5, _CC_TOL * 1.45) + 0.01
            if _pt_seg_dist(v.x, v.y, rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= _v_tol:
                touched_rem = True
                break
        if not touched_rem:
            continue
        # Strict check: via barrel + track half-width (strictly tighter than check_connected)
        if not any(_pt_seg_dist(v.x, v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                   <= max(vr + (ns.width or 0.25) * 0.5 - 1e-4, vr - 1e-4, 1e-4)
                   for ns in add_segs):
            return False

    return True


def _pad_bbox_pad_repair(p):
    """Exact conservative global bbox (minx, miny, maxx, maxy) of pad ``p``."""
    cx = float(getattr(p, 'global_x', 0.0) or 0.0)
    cy = float(getattr(p, 'global_y', 0.0) or 0.0)
    hx = abs(float(getattr(p, 'size_x', 0.0) or 0.0)) * 0.5
    hy = abs(float(getattr(p, 'size_y', 0.0) or 0.0)) * 0.5
    rot = float(getattr(p, 'rect_rotation', 0.0) or 0.0)
    if rot:
        rad = math.radians(rot)
        c = abs(math.cos(rad))
        s = abs(math.sin(rad))
        ex = hx * c + hy * s
        ey = hx * s + hy * c
    else:
        ex, ey = hx, hy
    minx, maxx = cx - ex, cx + ex
    miny, maxy = cy - ey, cy + ey
    from check_drc import pad_copper_polygons as _bsr_pcp_bb
    polys = _bsr_pcp_bb(p)
    if polys:
        for poly in polys:
            if not poly:
                continue
            for pt in poly:
                if isinstance(pt, (tuple, list)) and len(pt) >= 2:
                    px, py = float(pt[0]), float(pt[1])
                    if px < minx:
                        minx = px
                    if px > maxx:
                        maxx = px
                    if py < miny:
                        miny = py
                    if py > maxy:
                        maxy = py
    if pad_is_plated_through(p):
        from kicad_parser import pad_drill_capsule as _bsr_pdc_bb
        _dp1, _dp2, _dr = _bsr_pdc_bb(p)
        if _dr > 0.0:
            _cx0 = min(_dp1[0], _dp2[0]) - _dr
            _cx1 = max(_dp1[0], _dp2[0]) + _dr
            _cy0 = min(_dp1[1], _dp2[1]) - _dr
            _cy1 = max(_dp1[1], _dp2[1]) + _dr
            if _cx0 < minx: minx = _cx0
            if _cx1 > maxx: maxx = _cx1
            if _cy0 < miny: miny = _cy0
            if _cy1 > maxy: maxy = _cy1
    return (minx, miny, maxx, maxy)


def _sanitize_cu_pads_for_vsp(pads_nid, cu_layers):
    from copy import copy as _copy
    _cu_set = set(cu_layers or ('F.Cu', 'B.Cu'))
    _cu_pads = []
    for _p in (pads_nid or ()):
        _pls = getattr(_p, 'layers', None) or ()
        if not pad_is_plated_through(_p) and any('*' in L and L != '*.Cu' for L in _pls):
            _pc = _copy(_p)
            _pc.layers = [L for L in _pls if L in _cu_set or L == '*.Cu']
            _cu_pads.append(_pc)
        else:
            _cu_pads.append(_p)
    return _cu_pads


def _build_via_support_cache(vias_nid, net_segs_cur, pads_nid, zones_nid, cu_layers):
    """Precompute per-via (via, radius, span, fixed_layers, by_seg_id, before_sup)
    for O(1) exact incremental via-support preservation checks.

    Uses a lightweight spatial grid over net_segs_cur so large nets (e.g. GND
    with 800+ segments and 150+ vias) filter to local segments per via in O(1)
    while staying 100% mathematically identical to passing all net_segs_cur."""
    from check_weird import via_support_parts as _vsp
    if not vias_nid:
        return []
    _cu_pads = _sanitize_cu_pads_for_vsp(pads_nid, cu_layers)
    zlist = zones_nid or []
    out = []
    if len(net_segs_cur) > 32 and len(vias_nid) > 2:
        scell = 2.0
        sgrid = defaultdict(list)
        long_recs = []
        for s in net_segs_cur:
            hw = (s.width or 0.0) * 0.5
            sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
            x0, x1 = (sx, ex) if sx < ex else (ex, sx)
            y0, y1 = (sy, ey) if sy < ey else (ey, sy)
            gx0 = int(math.floor((x0 - hw) / scell))
            gx1 = int(math.floor((x1 + hw) / scell))
            gy0 = int(math.floor((y0 - hw) / scell))
            gy1 = int(math.floor((y1 + hw) / scell))
            rec = (s, x0 - hw, y0 - hw, x1 + hw, y1 + hw)
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                long_recs.append(rec)
            else:
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        sgrid[(gx, gy)].append(rec)
        for v in vias_nid:
            r = (getattr(v, 'size', 0.6) or 0.6) * 0.5
            vx, vy = v.x, v.y
            rad_q = r + 0.02
            gx0 = int(math.floor((vx - rad_q) / scell))
            gx1 = int(math.floor((vx + rad_q) / scell))
            gy0 = int(math.floor((vy - rad_q) / scell))
            gy1 = int(math.floor((vy + rad_q) / scell))
            local_segs = []
            seen = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for s, x0, y0, x1, y1 in sgrid.get((gx, gy), ()):
                        oid = id(s)
                        if oid in seen:
                            continue
                        if vx < x0 - rad_q or vx > x1 + rad_q or vy < y0 - rad_q or vy > y1 + rad_q:
                            continue
                        seen.add(oid)
                        local_segs.append(s)
            for s, x0, y0, x1, y1 in long_recs:
                if vx < x0 - rad_q or vx > x1 + rad_q or vy < y0 - rad_q or vy > y1 + rad_q:
                    continue
                local_segs.append(s)
            span, fixed, by_seg = _vsp(v, local_segs, _cu_pads, zlist, cu_layers)
            by_seg_id = {id(local_segs[idx]): ly for idx, ly in by_seg.items()}
            before_sup = fixed | set(by_seg_id.values())
            out.append((v, r, span, fixed, by_seg_id, before_sup))
    else:
        for v in vias_nid:
            r = (getattr(v, 'size', 0.6) or 0.6) * 0.5
            span, fixed, by_seg = _vsp(v, net_segs_cur, _cu_pads, zlist, cu_layers)
            by_seg_id = {id(net_segs_cur[idx]): ly for idx, ly in by_seg.items()}
            before_sup = fixed | set(by_seg_id.values())
            out.append((v, r, span, fixed, by_seg_id, before_sup))
    return out


def _via_support_preserved_fast(vias_nid, net_segs_cur, pads_nid, zones_nid,
                                cu_layers, rem_segs, add_segs):
    """Exact targeted via-support preservation check for a single local splice.

    A via can ONLY lose copper-layer support if at least one segment in
    ``rem_segs`` currently reaches its barrel on a layer in its span. Skipping
    all untouched vias avoids O(|vias| * |net_segs|) scans on 95%+ of splices
    while remaining 100% mathematically equivalent to full cache evaluation."""
    if not vias_nid or not rem_segs:
        return True
    from check_weird import via_support_parts as _vsp
    from geometry_utils import via_copper_layers as _vcl
    from pcb_modification import _pt_seg_dist as _auth_pt_seg_dist

    # Precompute conservative bounding boxes of removed segments
    rem_info = []
    rx0_all = float('inf')
    ry0_all = float('inf')
    rx1_all = float('-inf')
    ry1_all = float('-inf')
    for rs in rem_segs:
        hw = (rs.width or 0.0) * 0.5
        sx, sy, ex, ey = rs.start_x, rs.start_y, rs.end_x, rs.end_y
        x0 = (sx if sx < ex else ex) - hw
        x1 = (ex if sx < ex else sx) + hw
        y0 = (sy if sy < ey else ey) - hw
        y1 = (ey if sy < ey else sy) + hw
        if x0 < rx0_all: rx0_all = x0
        if x1 > rx1_all: rx1_all = x1
        if y0 < ry0_all: ry0_all = y0
        if y1 > ry1_all: ry1_all = y1
        rem_info.append((rs.layer, x0, y0, x1, y1))

    # Nominate candidate vias solely by conservative AABB + layer span (Codex Blocker 3);
    # authoritative via_support_parts decides exact support with zero projection divergence.
    touched_vias = []
    for v in vias_nid:
        r = (getattr(v, 'size', 0.6) or 0.6) * 0.5
        vx, vy = v.x, v.y
        if vx < rx0_all - r - 0.01 or vx > rx1_all + r + 0.01 or vy < ry0_all - r - 0.01 or vy > ry1_all + r + 0.01:
            continue
        span = None
        for rl, x0, y0, x1, y1 in rem_info:
            if vx < x0 - r - 0.01 or vx > x1 + r + 0.01 or vy < y0 - r - 0.01 or vy > y1 + r + 0.01:
                continue
            if span is None:
                span = set(_vcl(v, cu_layers))
            if rl in span:
                touched_vias.append((v, r))
                break
    if not touched_vias:
        return True

    rem_id_set = {id(rs) for rs in rem_segs}
    _cu_pads = _sanitize_cu_pads_for_vsp(pads_nid, cu_layers)
    zlist = zones_nid or []
    for v, r in touched_vias:
        vx, vy = v.x, v.y
        rad_q = r + 0.02
        local_segs = []
        for s in net_segs_cur:
            hw = (s.width or 0.0) * 0.5
            sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
            lim = hw + rad_q
            if vx < (sx if sx < ex else ex) - lim or vx > (ex if sx < ex else sx) + lim:
                continue
            if vy < (sy if sy < ey else ey) - lim or vy > (ey if sy < ey else sy) + lim:
                continue
            local_segs.append(s)
        span, fixed, by_seg = _vsp(v, local_segs, _cu_pads, zlist, cu_layers)
        by_seg_id = {id(local_segs[idx]): ly for idx, ly in by_seg.items()}
        if not by_seg_id:
            continue
        before_sup = fixed | set(by_seg_id.values())
        sup_a = set(fixed)
        for sid, ly in by_seg_id.items():
            if sid not in rem_id_set:
                sup_a.add(ly)
        if before_sup <= sup_a:
            continue
        for ns in add_segs:
            if ns.layer not in span:
                continue
            if _auth_pt_seg_dist(vx, vy, ns.start_x, ns.start_y,
                                 ns.end_x, ns.end_y) < r + ns.width / 2.0 - 1e-6:
                sup_a.add(ns.layer)
        if not (before_sup <= sup_a):
            return False
    return True


try:
    from grid_router import cleanup_cyclomatic as _rust_fast_net_cyclomatic
except Exception:
    _rust_fast_net_cyclomatic = None


def _run_rust_net_cyclomatic(segs, vias, pads, tol: float) -> int:
    lmap = {}
    nxt = 0
    r_segs = []
    for s in segs:
        ly = s.layer
        li = lmap.get(ly)
        if li is None:
            li = nxt
            lmap[ly] = li
            nxt += 1
        r_segs.append((s.start_x, s.start_y, s.end_x, s.end_y, li))
    vth = []
    if vias:
        for v in vias:
            vr = (v.size if v.size else 0.6) * 0.25
            vth.append((v.x, v.y, vr if vr > tol else tol))
    if pads:
        for p in pads:
            if getattr(p, 'pad_type', '') != 'np_thru_hole' and (getattr(p, 'drill', 0.0) or 0.0) > 0:
                _sx_p = getattr(p, 'size_x', 0.0) or 0.0
                _sy_p = getattr(p, 'size_y', 0.0) or 0.0
                pr = (_sx_p if _sx_p > _sy_p else _sy_p) * 0.25
                vth.append((p.global_x, p.global_y, pr if pr > tol else tol))
    return int(_rust_fast_net_cyclomatic(r_segs, vth, float(tol)))


def _fast_net_cyclomatic(segs, vias, pads, tol: float = 0.02) -> int:
    """Spatially-indexed exact twin of py_tools/check_cycles.py::net_cyclomatic()[0].

    Returns the exact same cyclomatic number (E - V + C) without O(N^2) endpoint
    or O(N_segs * N_reps) T-junction scans."""
    n_segs = len(segs)
    if not n_segs:
        return 0
    if _rust_fast_net_cyclomatic is not None:
        return _run_rust_net_cyclomatic(segs, vias, pads, tol)
    _floor = math.floor
    _hypot = math.hypot

    n = 2 * n_segs
    Px = [0.0] * n
    Py = [0.0] * n
    Pl = [None] * n
    seg_lens = [0.0] * n_segs
    seg_dx = [0.0] * n_segs
    seg_dy = [0.0] * n_segs
    seg_l2 = [0.0] * n_segs
    ep_cell = 0.04 if (2.0 * tol) < 0.04 else (2.0 * tol)
    inv_ep_cell = 1.0 / ep_cell
    ep_grid = {}
    ep_grid_get = ep_grid.get

    for si, s in enumerate(segs):
        sx = s.start_x
        sy = s.start_y
        ex = s.end_x
        ey = s.end_y
        ly = s.layer
        i = si << 1
        j = i | 1
        Px[i] = sx; Py[i] = sy; Pl[i] = ly
        Px[j] = ex; Py[j] = ey; Pl[j] = ly
        dx = ex - sx
        dy = ey - sy
        seg_dx[si] = dx
        seg_dy[si] = dy
        l2 = dx * dx + dy * dy
        seg_l2[si] = l2
        seg_lens[si] = math.sqrt(l2) if l2 > 0.0 else 0.0
        k1 = (ly, int(_floor(sx * inv_ep_cell)), int(_floor(sy * inv_ep_cell)))
        b1 = ep_grid_get(k1)
        if b1 is None:
            ep_grid[k1] = [(i, sx, sy)]
        else:
            b1.append((i, sx, sy))
        k2 = (ly, int(_floor(ex * inv_ep_cell)), int(_floor(ey * inv_ep_cell)))
        b2 = ep_grid_get(k2)
        if b2 is None:
            ep_grid[k2] = [(j, ex, ey)]
        else:
            b2.append((j, ex, ey))

    parent = list(range(n))

    def find(x):
        p = parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    # Half-neighborhood cell scan: visits every unordered pair within tol exactly once
    tol_sq = tol * tol
    near_pairs = []
    near_append = near_pairs.append
    for (la, gx, gy), bkt in ep_grid.items():
        blen = len(bkt)
        if blen > 1:
            for idx1 in range(blen - 1):
                a, xa, ya = bkt[idx1]
                for idx2 in range(idx1 + 1, blen):
                    b, xb, yb = bkt[idx2]
                    dx = xb - xa
                    if dx < 0.0:
                        dx = -dx
                    if dx >= tol:
                        continue
                    dy = yb - ya
                    if dy < 0.0:
                        dy = -dy
                    if dy >= tol:
                        continue
                    d = math.hypot(dx, dy)
                    if d <= 1e-4:
                        if (a ^ 1) != b or seg_lens[a >> 1] <= 1e-6:
                            ra, rb = find(a), find(b)
                            if ra != rb:
                                parent[ra] = rb
                    else:
                        if a < b:
                            near_append((d, a, b))
                        else:
                            near_append((d, b, a))
        for dgx, dgy in ((1, 0), (-1, 1), (0, 1), (1, 1)):
            nbkt = ep_grid_get((la, gx + dgx, gy + dgy))
            if not nbkt:
                continue
            for a, xa, ya in bkt:
                for b, xb, yb in nbkt:
                    dx = xb - xa
                    if dx < 0.0:
                        dx = -dx
                    if dx >= tol:
                        continue
                    dy = yb - ya
                    if dy < 0.0:
                        dy = -dy
                    if dy >= tol:
                        continue
                    d = math.hypot(dx, dy)
                    if d <= 1e-4:
                        if (a ^ 1) != b or seg_lens[a >> 1] <= 1e-6:
                            ra, rb = find(a), find(b)
                            if ra != rb:
                                parent[ra] = rb
                    else:
                        if a < b:
                            near_append((d, a, b))
                        else:
                            near_append((d, b, a))

    if near_pairs:
        near_pairs.sort()
        comp_adj = defaultdict(set)
        for si, L in enumerate(seg_lens):
            if L <= 1e-6:
                continue
            ru, rv = find(si << 1), find((si << 1) | 1)
            if ru != rv:
                comp_adj[ru].add(rv)
                comp_adj[rv].add(ru)
        for _d, a, b in near_pairs:
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            adj_a = comp_adj.get(ra)
            if adj_a and rb in adj_a:
                continue
            adj_b = comp_adj.get(rb)
            if (len(adj_a) if adj_a else 0) < (len(adj_b) if adj_b else 0):
                small, big = ra, rb
            else:
                small, big = rb, ra
            parent[small] = big
            s_nbrs = comp_adj.pop(small, None)
            if s_nbrs:
                b_nbrs = comp_adj[big]
                for nb in s_nbrs:
                    if nb == big:
                        continue
                    nb_set = comp_adj.get(nb)
                    if nb_set is not None:
                        nb_set.discard(small)
                        nb_set.add(big)
                    b_nbrs.add(nb)
                b_nbrs.discard(small)
                b_nbrs.discard(big)

    has_th = False
    if pads:
        for _p in pads:
            if getattr(_p, 'pad_type', '') != 'np_thru_hole' and getattr(_p, 'drill', 0) and _p.drill > 0:
                has_th = True
                break
    if vias or has_th:
        inv_pcell = 0.5  # pcell = 2.0
        pt_grid = {}
        pt_grid_get = pt_grid.get
        for i in range(n):
            k = (int(_floor(Px[i] * inv_pcell)), int(_floor(Py[i] * inv_pcell)))
            b = pt_grid_get(k)
            if b is None:
                pt_grid[k] = [i]
            else:
                b.append(i)

        def join_near(cx, cy, reach):
            reach_sq = reach * reach
            gx0 = int(_floor((cx - reach) * inv_pcell))
            gx1 = int(_floor((cx + reach) * inv_pcell))
            gy0 = int(_floor((cy - reach) * inv_pcell))
            gy1 = int(_floor((cy + reach) * inv_pcell))
            r0 = -1
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bkt = pt_grid_get((gx, gy))
                    if not bkt:
                        continue
                    for idx_p in bkt:
                        dx = Px[idx_p] - cx
                        dy = Py[idx_p] - cy
                        if dx * dx + dy * dy < reach_sq:
                            if r0 < 0:
                                r0 = find(idx_p)
                            else:
                                rk = find(idx_p)
                                if rk != r0:
                                    parent[rk] = r0

        for v in (vias or ()):
            vr = (getattr(v, 'size', 0.6) or 0.6) * 0.25
            join_near(v.x, v.y, vr if vr > tol else tol)
        if has_th:
            for p in pads:
                if getattr(p, 'pad_type', '') == 'np_thru_hole':
                    continue
                if getattr(p, 'drill', 0) and p.drill > 0:
                    pr = (p.size_x if p.size_x > p.size_y else p.size_y) * 0.25
                    join_near(p.global_x, p.global_y, pr if pr > tol else tol)

    reps = {}
    rep_layers = {}
    ep_roots = [0] * n
    for i in range(n):
        r = find(i)
        ep_roots[i] = r
        if r not in reps:
            reps[r] = (Px[i], Py[i])
            rep_layers[r] = {Pl[i]}
        else:
            rep_layers[r].add(Pl[i])

    rep_grid = {}
    rep_grid_get = rep_grid.get
    rep_by_layer = {}
    for r, (cx, cy) in reps.items():
        rgx = int(_floor(cx))
        rgy = int(_floor(cy))
        item = (r, cx, cy)
        for rl in rep_layers[r]:
            gk = (rl, rgx, rgy)
            gb = rep_grid_get(gk)
            if gb is None:
                rep_grid[gk] = [item]
            else:
                gb.append(item)
            lb = rep_by_layer.get(rl)
            if lb is None:
                rep_by_layer[rl] = [item]
            else:
                lb.append(item)

    extra_splits = {}
    for si, s in enumerate(segs):
        L = seg_lens[si]
        if L <= 1e-6:
            continue
        i2 = si << 1
        ra = ep_roots[i2]
        rb = ep_roots[i2 | 1]
        layer_reps = rep_by_layer.get(s.layer)
        if not layer_reps:
            continue
        seg_tol = tol if tol < 0.45 * L else 0.45 * L
        seg_tol_sq = seg_tol * seg_tol
        end_tol = seg_tol if seg_tol > 1e-4 else 1e-4
        end_tol_sq = end_tol * end_tol
        sx = s.start_x
        sy = s.start_y
        ex = s.end_x
        ey = s.end_y
        dx = seg_dx[si]
        dy = seg_dy[si]
        inv_l2 = 1.0 / seg_l2[si]
        sminx = (sx if sx < ex else ex) - seg_tol
        smaxx = (ex if sx < ex else sx) + seg_tol
        sminy = (sy if sy < ey else ey) - seg_tol
        smaxy = (ey if sy < ey else sy) + seg_tol
        gx0 = int(_floor(sminx))
        gx1 = int(_floor(smaxx))
        gy0 = int(_floor(sminy))
        gy1 = int(_floor(smaxy))
        n_cells = (gx1 - gx0 + 1) * (gy1 - gy0 + 1)
        sp_set = None
        from check_connected import point_on_segment as _fc_pos, points_match as _fc_pm
        if n_cells > len(layer_reps):
            for (r, cx, cy) in layer_reps:
                if r == ra or r == rb:
                    continue
                if cx < sminx or cx > smaxx or cy < sminy or cy > smaxy:
                    continue
                if (_fc_pos(cx, cy, sx, sy, ex, ey, seg_tol)
                        and not _fc_pm(cx, cy, sx, sy, end_tol)
                        and not _fc_pm(cx, cy, ex, ey, end_tol)):
                    if sp_set is None:
                        sp_set = set()
                        extra_splits[si] = sp_set
                    sp_set.add(r)
        else:
            lyr_s = s.layer
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bkt = rep_grid_get((lyr_s, gx, gy))
                    if not bkt:
                        continue
                    for (r, cx, cy) in bkt:
                        if r == ra or r == rb:
                            continue
                        if cx < sminx or cx > smaxx or cy < sminy or cy > smaxy:
                            continue
                        if (_fc_pos(cx, cy, sx, sy, ex, ey, seg_tol)
                                and not _fc_pm(cx, cy, sx, sy, end_tol)
                                and not _fc_pm(cx, cy, ex, ey, end_tol)):
                            if sp_set is None:
                                sp_set = set()
                                extra_splits[si] = sp_set
                            sp_set.add(r)

    roots = list(reps.keys())
    V = len(roots)
    ridx = {r: k for k, r in enumerate(roots)}
    cpar = list(range(V))

    def cfind(x):
        p = cpar
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    extra_e = 0
    for si in range(n_segs):
        i2 = si << 1
        u = cfind(ridx[ep_roots[i2]])
        v = cfind(ridx[ep_roots[i2 | 1]])
        if u != v:
            cpar[u] = v
            u = v
        sp = extra_splits.get(si)
        if sp:
            extra_e += len(sp)
            for r in sp:
                w_r = cfind(ridx[r])
                if u != w_r:
                    cpar[w_r] = u

    E = n_segs + extra_e
    C = len({cfind(k) for k in range(V)})
    return E - V + C


def _pour_trial_views(pcb_data, nid, zones_nid, rem_id_set, add_list, ncache,
                      base_segs_override=None, need_base=True):
    """Return (base_pcb, trial_pcb) for a same-net trial of ``nid`` on poured nets.

    Preserves multi-priority pour isolation while eliminating redundant full-board
    ZoneFillModel rebuilds (Wave 81 / GitHub #52 + Codex audit fixes H2/M1-M5):
      - Tracks exact board copper, zone, netclass, and hole-clearance signatures;
        invalidating stale ``conn``/``conn_sf``/``_cv``/``_higher_pour_info`` and
        forcing ``need_base=True`` whenever external mutations occur.
      - Pre-warms real (non-isolated) ``pcb_data`` models once with ``register=False``
        (zero global registry side effects; exception-guarded for minimal test boards).
      - Computes exact transitive higher-priority pour bounding boxes per layer
        (via ``_zone_foreign_bounds``); segments strictly outside every transitive
        higher-priority pour's expanded bbox (and not net-0 / foreign / graphic /
        ring / numeric-subclass) reuse ``_cv`` in O(1).
      - Tracks ``_cv_hp_sig`` over ``base_segs_override`` so direct callers mutating
        higher-pour overrides without resetting ``ncache`` never see stale ``_cv``.
    """
    from kicad_parser import pour_zones as _pv_pour_zones
    pours = _pv_pour_zones(zones_nid)
    if not pours or pcb_data is None:
        return pcb_data, pcb_data
    import env_knobs as _pv_env
    from plane_fill_model import (
        CopperView as _pv_CopperView,
        _higher_pours as _pv_higher,
        _zone_foreign_bounds as _pv_zfb,
        _cached_model as _pv_cached_model,
        _pin_pfm_copper_grid as _pv_pin_grid,
        kicad_fill_hole_clearance as _pv_hole_clr,
        _NC_ATTR as _PV_NC_ATTR,
        _zone_sig as _pv_zone_sig,
        _PFM_FAST_PADS_DIGEST as _PV_FAST_PADS_DIGEST,
        _CACHE_ATTR as _PV_CACHE_ATTR,
        _shallow_copy_model as _pv_shallow_copy,
    )
    _pcb_sig = (
        id(pcb_data.segments), len(pcb_data.segments),
        id(pcb_data.vias), len(pcb_data.vias),
        getattr(pcb_data, '_copper_epoch', 0),
        getattr(pcb_data, '_copper_trust_gen', 0),
    )
    _nc_cur = getattr(pcb_data, _PV_NC_ATTR, None)
    _zones_all = getattr(pcb_data, 'zones', None) or ()
    _pbn_cur = getattr(pcb_data, 'pads_by_net', None)
    _pdig_cur = None
    if _PV_FAST_PADS_DIGEST is not None and _pbn_cur is not None:
        try:
            _pdig_cur = _PV_FAST_PADS_DIGEST(_pbn_cur)
        except Exception:
            _pdig_cur = None
    _rules_sig = (
        tuple((id(z), _pv_zone_sig(z)) for z in _zones_all),
        tuple(sorted(_nc_cur.items())) if _nc_cur else (),
        _pv_env.NO_FILL_NETCLASS,
        _pv_hole_clr(pcb_data),
        _pdig_cur,
    )
    if ncache is not None:
        _pcb_changed = (ncache.get('_pv_pcb_sig') != _pcb_sig)
        _rules_changed = (ncache.get('_pv_rules_sig') != _rules_sig)
        if _pcb_changed or _rules_changed:
            ncache.pop('_cv', None)
            ncache.pop('_cv_hp_sig', None)
            ncache.pop('_prev_trial_view', None)
            ncache.pop('_last_trial_view', None)
            ncache.pop('_other_segs_cache', None)
            ncache.pop('_warmed_base', None)
            # M2: invalidate cached connectivity baseline on board/rule change
            # and force base_v allocation so caller recomputes exact `before`.
            if '_pv_pcb_sig' in ncache or '_pv_rules_sig' in ncache:
                ncache.pop('conn', None)
                ncache.pop('conn_sf', None)
                need_base = True
            ncache['_pv_pcb_sig'] = _pcb_sig
        if _rules_changed:
            ncache.pop('_higher_pour_info', None)
            ncache.pop('_higher_pour_layers', None)
            ncache.pop('_has_higher_pour', None)
            ncache['_pv_rules_sig'] = _rules_sig

    # Pre-warm a private isolated CopperView anchored on pcb_data (`_pv_warm_view`)
    # so cross-layer and cross-pass trials share built models via O(1) shallow copy
    # WITHOUT mutating `pcb_data._plane_fill_models` (test_wt10 R3 B1) or global
    # `lookup_zone_model` registry (Codex M5).
    _warm_parent = pcb_data
    if (not getattr(pcb_data, '_isolated_fill', False)
            and getattr(pcb_data, 'board_info', None) is not None):
        _wv = getattr(pcb_data, '_pv_warm_view', None)
        _wv_sig = (_pcb_sig, _rules_sig)
        if _wv is None or getattr(_wv, '_pv_warm_sig', None) != _wv_sig:
            _wv_new = _pv_CopperView(pcb_data, pcb_data.segments, pcb_data.vias)
            _wv_new._foreign_seg_arr_trust = True
            _wv_new._copper_trust_gen = 1
            _wv_new._pv_warm_sig = _wv_sig
            # Carry forward previously warmed zone models into the new snapshot view
            # via isolated shallow copies (preserving _foreign_fast_sig & _signature;
            # _cached_model validates exact signatures before any reuse).
            if _wv is not None:
                _old_c = getattr(_wv, _PV_CACHE_ATTR, None)
                if _old_c:
                    _new_c = getattr(_wv_new, _PV_CACHE_ATTR)
                    for _ck, _cm in _old_c.items():
                        _cz = getattr(_cm, '_zone', None)
                        if _cz is not None and getattr(_cm, 'ok', False):
                            _sc = _pv_shallow_copy(_cm, _cz, getattr(_cm, '_signature', None))
                            _ffs = getattr(_cm, '_foreign_fast_sig', None)
                            if _ffs is not None:
                                _sc._foreign_fast_sig = _ffs
                            _new_c[_ck] = _sc
            try:
                with _pv_pin_grid(_wv_new):
                    for _wz in pours:
                        _pv_cached_model(_wv_new, _wz, register=False)
            except Exception:
                pass
            try:
                pcb_data._pv_warm_view = _wv_new
            except Exception:
                pass
            _wv = _wv_new
        elif ncache is None or not ncache.get('_warmed_base'):
            try:
                with _pv_pin_grid(_wv):
                    for _wz in pours:
                        _pv_cached_model(_wv, _wz, register=False)
            except Exception:
                pass
        if ncache is not None:
            ncache['_warmed_base'] = True
        _warm_parent = _wv

    hp_info = ncache.get('_higher_pour_info') if ncache is not None else None
    hp_layers = ncache.get('_higher_pour_layers') if ncache is not None else None
    if hp_info is None:
        hp_info = {}
        for _z in pours:
            _direct = _pv_higher(pcb_data, _z)
            if not _direct:
                continue
            _lyr = _z.layer
            _seen_o = {}
            _pend = list(_direct)
            while _pend:
                _o = _pend.pop()
                if id(_o) in _seen_o or getattr(_o, 'teardrop', False):
                    continue
                _seen_o[id(_o)] = _o
                _pend.extend(_pv_higher(pcb_data, _o))
            if not _seen_o:
                continue
            if hp_info.get(_lyr) == 'always':
                continue
            _boxes = list(hp_info.get(_lyr, ()))
            _always = False
            for _o in _seen_o.values():
                # 3-tier same-net higher pour (nid prio 0 < foreign prio 1 < nid prio 2):
                # same-net segments can anchor _o's kept_fill, so stay conservative.
                if _o.net_id == nid:
                    _always = True
                    break
                _zfb = _pv_zfb(pcb_data, _o)
                if _zfb is None:
                    _always = True
                    break
                _bx0, _by0, _bx1, _by1, _bm = _zfb
                _pad = _bm + 1e-6
                _boxes.append((_bx0 - _pad, _by0 - _pad, _bx1 + _pad, _by1 + _pad))
            hp_info[_lyr] = 'always' if _always else tuple(_boxes)
        hp_layers = frozenset(hp_info.keys())
        if ncache is not None:
            ncache['_higher_pour_info'] = hp_info
            ncache['_higher_pour_layers'] = hp_layers
            ncache['_has_higher_pour'] = bool(hp_layers)

    def _is_exact_num(v):
        t = type(v)
        return t is float or t is int

    def _seg_touches_hp(seg):
        _spec = hp_info.get(seg.layer)
        if _spec is None:
            return False
        if _spec == 'always':
            return True
        if (getattr(seg, 'graphic', False)
                or getattr(seg, 'graphic_filled', False)
                or getattr(seg, 'graphic_ring', None) is not None
                or getattr(seg, 'graphic_circle', None) is not None):
            return True
        sx, sy, ex, ey, sw = seg.start_x, seg.start_y, seg.end_x, seg.end_y, seg.width
        if not (_is_exact_num(sx) and _is_exact_num(sy) and _is_exact_num(ex) and _is_exact_num(ey)
                and (sw is None or _is_exact_num(sw))):
            return True
        _sr = max(0.0, (sw or 0.0) * 0.5)
        _x0 = (sx if sx <= ex else ex) - _sr
        _x1 = (ex if sx <= ex else sx) + _sr
        _y0 = (sy if sy <= ey else ey) - _sr
        _y1 = (ey if sy <= ey else sy) + _sr
        if not (math.isfinite(_x0) and math.isfinite(_x1)
                and math.isfinite(_y0) and math.isfinite(_y1)):
            return True
        for _fx0, _fy0, _fx1, _fy1 in _spec:
            if _x1 >= _fx0 and _x0 <= _fx1 and _y1 >= _fy0 and _y0 <= _fy1:
                return True
        return False

    # M4: net-0 zones treat even net-0 copper as foreign, and any foreign segment
    # in rem_id_set / add_list invalidates same-net shared-view invariance.
    touches_higher = (not nid)
    src_segs = base_segs_override if base_segs_override is not None else pcb_data.segments
    if not touches_higher and rem_id_set:
        for seg in src_segs:
            if id(seg) in rem_id_set:
                if seg.net_id != nid or (hp_info and _seg_touches_hp(seg)):
                    touches_higher = True
                    break
    if not touches_higher and add_list:
        for seg in add_list:
            if seg.net_id != nid or (hp_info and _seg_touches_hp(seg)):
                touches_higher = True
                break

    def _get_other_segs():
        if ncache is not None:
            _os = ncache.get('_other_segs_cache')
            if _os is not None:
                return _os
        _os = [s for s in pcb_data.segments if s.net_id != nid]
        if ncache is not None:
            ncache['_other_segs_cache'] = _os
        return _os

    def _mk_view(parent, segs_v, *, immutable=False):
        v = _pv_CopperView(parent, segs_v, pcb_data.vias)
        v._foreign_seg_arr_trust = True
        v._copper_trust_gen = 1
        if immutable:
            v._pfm_immutable_view = True
        return v

    _parent_view = (ncache.get('_prev_trial_view') if ncache is not None else None) or _warm_parent

    if touches_higher:
        if ncache is not None:
            ncache['_last_trial_used_cv'] = False
        if base_segs_override is not None:
            other_segs = _get_other_segs()
            base_v = _mk_view(_parent_view, other_segs + list(base_segs_override)) if need_base else None
            trial_net = [s for s in base_segs_override if id(s) not in rem_id_set]
            if add_list:
                trial_net.extend(add_list)
            trial_v = _mk_view(_parent_view, other_segs + trial_net)
        else:
            base_v = _mk_view(_parent_view, pcb_data.segments) if need_base else None
            trial_segs = [s for s in pcb_data.segments if id(s) not in rem_id_set]
            if add_list:
                trial_segs.extend(add_list)
            trial_v = _mk_view(_parent_view, trial_segs)
        if ncache is not None:
            ncache['_last_trial_view'] = trial_v
        return base_v, trial_v

    # M3b: If base_segs_override is supplied on a board with higher-priority pours,
    # verify that its higher-pour-touching segments match what _cv was built with.
    _cur_hp_sig = None
    if base_segs_override is not None and hp_info:
        _cur_hp_sig = tuple(
            (id(s), s.layer, s.start_x, s.start_y, s.end_x, s.end_y, s.width, s.net_id)
            for s in base_segs_override
            if _seg_touches_hp(s)
        )
        if ncache is not None and ncache.get('_cv') is not None and ncache.get('_cv_hp_sig') != _cur_hp_sig:
            ncache.pop('_cv', None)
            ncache.pop('_cv_hp_sig', None)

    cv = ncache.get('_cv') if ncache is not None else None
    if cv is None:
        # H3: if base_segs_override was mutated by an earlier replay edit on an
        # hp_layer, construct _cv from the current override rather than stale pcb_data.segments.
        if base_segs_override is not None and hp_layers:
            other_segs = _get_other_segs()
            cv = _mk_view(_parent_view, other_segs + list(base_segs_override), immutable=True)
        else:
            cv = _mk_view(_parent_view, pcb_data.segments, immutable=True)
        if ncache is not None:
            ncache['_cv'] = cv
            if _cur_hp_sig is not None:
                ncache['_cv_hp_sig'] = _cur_hp_sig
    if ncache is not None:
        ncache['_last_trial_used_cv'] = True
    return cv, cv

def _via_support_preserved(via_cache, rem_id_set, add_segs):
    """Return True iff replacing ``rem_id_set`` with ``add_segs`` keeps every
    via's supported copper-layer set a superset of its prior support (exact)."""
    for (v, r, span, fixed, by_seg_id, before_sup) in via_cache:
        if not by_seg_id:
            continue
        lost_any = False
        for rid in rem_id_set:
            if rid in by_seg_id:
                lost_any = True
                break
        if not lost_any:
            continue
        sup_a = set(fixed)
        for sid, ly in by_seg_id.items():
            if sid not in rem_id_set:
                sup_a.add(ly)
        if before_sup <= sup_a:
            continue
        vx, vy = v.x, v.y
        for ns in add_segs:
            if ns.layer not in span:
                continue
            if _pt_seg_dist(vx, vy, ns.start_x, ns.start_y,
                            ns.end_x, ns.end_y) < r + ns.width / 2.0 - 1e-6:
                sup_a.add(ns.layer)
        if not (before_sup <= sup_a):
            return False
    return True


def beautify_stub_repair(pcb_data,
                         config=None,
                         scope_net_ids=None,
                         skip_net_ids=None,
                         gap=0.15,
                         max_extend=0.05,
                         readonly_seg_ids=None,
                         phase1_only=False,
                         strict_check=False,
                         spatial_adapter=None,
                         conservative=False):
    """PASS 3 -- stub repair: Class B pad/via center re-embed + gap-pair
    completion + safe spur trim.

    Returns (removed_segments, added_segments). Conservative: every removal is
    gated per-net on check_net_connectivity equal-or-better; every addition on
    the exact clearance kernels (foreign pad/seg/via/hole + keepout + edge +
    earlier additions in this pass).
    """
    if scope_net_ids is not None and not isinstance(scope_net_ids, (set, frozenset)):
        scope_net_ids = set(scope_net_ids)
    from check_drc import point_to_pad_distance
    from check_connected import check_net_connectivity as cnc
    from beautify_jog import (_octolinear_intermediates, _pt_to_polyline_dist)
    from beautify import _sense_net_ids, _clears_extra_foreign_exact
    from geometry_utils import via_copper_layers
    from clearance_batch import (SpatialClearanceAdapter,
                                 IncrementalForeignSegCache,
                                 make_fast_exact_segment_clearance_checker)

    from beautify import _resolve_beautify_tiers as _bsr_resolve_tiers
    nom_clr, eff_clr, has_descended_clr, _nc, _nc_eff, bec = _bsr_resolve_tiers(config)
    clr = nom_clr
    _tc = (getattr(config, 'track_clearances', None) or None) if config else None
    sense_nets = _sense_net_ids(pcb_data)
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    extra_foreign = defaultdict(list)
    from check_drc import filled_graphic_shapes as _bsr_fg_shapes
    from geometry_utils import segment_to_segment_distance as _bsr_s2s
    _unnetted_fg_by_layer = defaultdict(list)
    for _sh in _bsr_fg_shapes(pcb_data):
        _unnetted_fg_by_layer[_sh.layer].append(_sh)

    def _seg_hits_filled_shape(_ns, _sh, margin):
        gx0, gy0, gx1, gy1 = _sh._bbox
        sx0 = min(_ns.start_x, _ns.end_x) - margin
        sy0 = min(_ns.start_y, _ns.end_y) - margin
        sx1 = max(_ns.start_x, _ns.end_x) + margin
        sy1 = max(_ns.start_y, _ns.end_y) + margin
        if sx0 > gx1 or sx1 < gx0 or sy0 > gy1 or sy1 < gy0:
            return False
        if _sh.contains(_ns.start_x, _ns.start_y) or _sh.contains(_ns.end_x, _ns.end_y):
            return True
        ring = _sh.ring
        n_r = len(ring)
        for _ri in range(n_r):
            ax, ay = ring[_ri]
            bx, by = ring[(_ri + 1) % n_r]
            if _bsr_s2s(_ns.start_x, _ns.start_y, _ns.end_x, _ns.end_y,
                        ax, ay, bx, by) < margin:
                return True
        return False

    from beautify import (_fg_degrades_foreign_shapes as _bsr_fg_degrades_foreign,
                          _clamp_config_layer_floor as _bsr_clamp_cfg)
    config = _bsr_clamp_cfg(config, nom_clr)
    def _increases_unnetted_graphic_hits(layer, old_segs_list, new_segs_list, pad_margin,
                                         nid=None, net_clearances=None):
        shapes = _unnetted_fg_by_layer.get(layer)
        if not shapes:
            return False
        _nid = nid if nid is not None else (new_segs_list[0].net_id if new_segs_list else 0)
        return _bsr_fg_degrades_foreign(
            shapes, _nid, old_segs_list, new_segs_list, pad_margin,
            net_clearances=net_clearances, config=config, layer=layer)

    import os as _os_bsr, sys as _sys_bsr
    _pt_dir_bsr = _os_bsr.path.join(
        _os_bsr.path.dirname(_os_bsr.path.dirname(_os_bsr.path.abspath(__file__))), 'py_tools')
    if _pt_dir_bsr not in _sys_bsr.path:
        _sys_bsr.path.append(_pt_dir_bsr)
    from check_cycles import net_cyclomatic as _bsr_net_cyclomatic

    def _is_prot(s):
        return (getattr(s, 'graphic', False) or is_immutable_copper(s)
                or (readonly_seg_ids is not None and id(s) in readonly_seg_ids))

    saved_segs = pcb_data.segments
    cur_segs = list(saved_segs)

    removed = []
    added = []
    nets_changed = set()
    replaced_ids = set()
    added_ids = set()
    rem_ids = set()
    _clears_holder = [None, None]  # [0]: nom_clr, [1]: eff_clr (descended fallback)

    _owned_adapter = spatial_adapter is None
    if _owned_adapter:
        spatial_adapter = SpatialClearanceAdapter(
            pcb_data,
            net_clearances=_nc,
            track_clearances=_tc,
            base_clearance=nom_clr,
            board_edge_clearance=bec,
            config=config,
        )
    else:
        spatial_adapter.sync_from_pcb(pcb_data)

    _trust_prev = getattr(pcb_data, '_foreign_seg_arr_trust', False)
    _inc_seg_cache = None
    _net_before_cache = {}
    _segs_by_net = defaultdict(list)
    for _s in cur_segs:
        _segs_by_net[_s.net_id].append(_s)
    _vias_by_net = defaultdict(list)
    for _v in pcb_data.vias:
        _vias_by_net[_v.net_id].append(_v)
    _zones_by_net = defaultdict(list)
    for _z in pcb_data.zones:
        _zones_by_net[_z.net_id].append(_z)
    _pad_bbox_cache = {}

    def _get_pad_bbox(p):
        pid = id(p)
        b = _pad_bbox_cache.get(pid)
        if b is None:
            b = _pad_bbox_pad_repair(p)
            _pad_bbox_cache[pid] = b
        return b

    def _apply_live_splice(rem_list, add_list, affected_nid=None):
        _np_ok = False
        if _inc_seg_cache is not None:
            _inc_seg_cache.apply_splice(rem_list, add_list)
            _np_ok = True
        else:
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if spatial_adapter is not None and spatial_adapter.available:
            spatial_adapter.apply_splice(rem_list, add_list, numpy_synced=_np_ok)
        rset = {id(s) for s in rem_list}
        if affected_nid is not None:
            if rset:
                _segs_by_net[affected_nid] = [s for s in _segs_by_net[affected_nid] if id(s) not in rset]
            if add_list:
                _segs_by_net[affected_nid].extend(add_list)
            _net_before_cache.pop(affected_nid, None)
            for _oc in _net_before_cache.values():
                _oc.pop('conn', None)
                _oc.pop('conn_sf', None)
                _oc.pop('_cv', None)
                _oc.pop('_prev_trial_view', None)
                _oc.pop('_last_trial_view', None)
                _oc.pop('_other_segs_cache', None)
        else:
            touched = set()
            for s in rem_list:
                touched.add(s.net_id)
            for s in add_list:
                touched.add(s.net_id)
            for tn in touched:
                if rset:
                    _segs_by_net[tn] = [s for s in _segs_by_net[tn] if id(s) not in rset]
                _net_before_cache.pop(tn, None)
            for s in add_list:
                _segs_by_net[s.net_id].append(s)
            for _oc in _net_before_cache.values():
                _oc.pop('conn', None)
                _oc.pop('conn_sf', None)
                _oc.pop('_cv', None)
                _oc.pop('_prev_trial_view', None)
                _oc.pop('_last_trial_view', None)
                _oc.pop('_other_segs_cache', None)

    def clears(nid, x1, y1, x2, y2, layer, w, use_descended=False):
        try:
            idx_c = 1 if (use_descended and has_descended_clr) else 0
            c_val = eff_clr if idx_c == 1 else nom_clr
            _nc_use = _nc_eff if idx_c == 1 else _nc
            if _clears_holder[idx_c] is None:
                _clears_holder[idx_c] = make_fast_exact_segment_clearance_checker(
                    pcb_data, clearance=c_val, net_clearances=_nc_use,
                    board_edge_clearance=bec, config=config,
                    spatial_adapter=spatial_adapter)
            if not _clears_holder[idx_c](x1, y1, x2, y2, layer, nid, w):
                return False
            # All live additions are already spliced into pcb_data.segments &
            # spatial_adapter; query extra_foreign when track_clearances is active
            # OR in sampled mode (KICAD_SEG_DIST_EXACT=0, Codex R2 P2 #2).
            import single_ended_routing as _ser_bsr
            if (_tc or getattr(pcb_data, '_pairwise_clearances', None) or not getattr(_ser_bsr, '_SEG_DIST_EXACT', True)) and extra_foreign.get(layer):
                if not _clears_extra_foreign_exact(
                        extra_foreign, layer, nid, x1, y1, x2, y2, w, c_val,
                        net_clearances=_nc_use, config=config, pcb_data=pcb_data):
                    return False
            return True
        except Exception:
            return False

    _aborted = True
    try:
      pcb_data.segments = cur_segs
      if hasattr(pcb_data, '_foreign_seg_arr_cache'):
          pcb_data._foreign_seg_arr_cache = None
      pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
      pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
      pcb_data._foreign_seg_arr_trust = True
      _inc_seg_cache = IncrementalForeignSegCache(pcb_data)

      # ---- Phase 1: Class B off-center pad/via landing repair -> exact center ----
      # Respect max_extend <= 0 (caller explicitly disabled Phase 1 extension/re-embed).
      # Run up to 2 passes so a single segment whose BOTH ends land off-center on
      # two pads gets both ends centered cleanly.
      done = set()
      def _find_doomed_anchor_wiggles():
          """Detect writable in-pad / in-via terminal wiggle segments whose one end
          is centered at a pad/via (degree 1) and whose OTHER end E also sits strictly
          inside the SAME pad/via (degree 2, connected to incoming segment o) --
          StrictRemovalModel in _late_strict_collapse1063 will delete the wiggle and
          expose E as an off-center stub unless Phase 1 re-embeds [wiggle, o] now!"""
          wiggles = []
          by_nl = defaultdict(list)
          ep_deg = defaultdict(int)
          for s in cur_segs:
              by_nl[(s.net_id, s.layer)].append(s)
              ep_deg[(s.net_id, s.layer, round(s.start_x, 3), round(s.start_y, 3))] += 1
              ep_deg[(s.net_id, s.layer, round(s.end_x, 3), round(s.end_y, 3))] += 1
          vias_by_n = defaultdict(list)
          for v in pcb_data.vias:
              vias_by_n[v.net_id].append(v)
          for (nid_w, lyr_w), lsegs in by_nl.items():
              if (skip_net_ids and nid_w in skip_net_ids) or nid_w in sense_nets:
                  continue
              if scope_net_ids is not None and nid_w not in scope_net_ids:
                  continue
              pads_w = pcb_data.pads_by_net.get(nid_w, [])
              vias_w = [v for v in vias_by_n.get(nid_w, ()) if lyr_w in via_copper_layers(v, cu_layers)]
              if not pads_w and not vias_w:
                  continue
              for ws in lsegs:
                  if id(ws) in replaced_ids or _is_prot(ws):
                      continue
                  ww = ws.width if ws.width > 0 else 0.25
                  if math.hypot(ws.end_x - ws.start_x, ws.end_y - ws.start_y) <= 0.015:
                      continue
                  for (cx, cy, ex, ey) in (
                      (ws.start_x, ws.start_y, ws.end_x, ws.end_y),
                      (ws.end_x, ws.end_y, ws.start_x, ws.start_y),
                  ):
                      if ep_deg[(nid_w, lyr_w, round(cx, 3), round(cy, 3))] != 1:
                          continue
                      if ep_deg[(nid_w, lyr_w, round(ex, 3), round(ey, 3))] != 2:
                          continue
                      same_anchor = False
                      for p in pads_w:
                          if math.hypot(cx - p.global_x, cy - p.global_y) <= 0.02:
                              if _in_pad(p, ex, ey, w=ww, layer=lyr_w, copper_layers=cu_layers):
                                  same_anchor = True
                                  break
                      if not same_anchor:
                          for v in vias_w:
                              if math.hypot(cx - v.x, cy - v.y) <= 0.02:
                                  if math.hypot(ex - v.x, ey - v.y) <= (v.size or 0.6) / 2.0 + ww / 2.0 + 0.01:
                                      same_anchor = True
                                      break
                      if not same_anchor:
                          continue
                      nbrs = [
                          ns for ns in lsegs
                          if ns is not ws and id(ns) not in replaced_ids
                          and (math.hypot(ns.start_x - ex, ns.start_y - ey) <= 0.005
                               or math.hypot(ns.end_x - ex, ns.end_y - ey) <= 0.005)
                      ]
                      if len(nbrs) != 1:
                          continue
                      inc = nbrs[0]
                      if _is_prot(inc) or abs((inc.width or 0.25) - ww) > 1e-4:
                          continue
                      wiggles.append((ex, ey, inc, nid_w, lyr_w, ws))
                      break
          return wiggles

      from kicad_parser import pour_zones as _bsr_pour_zones
      from pcb_modification import (_soft_joint_pairs as _bsr_soft_joint_pairs,
                                    _seg_seg_min_dist as _bsr_ss_min_d)
      from check_weird import StrictRemovalModel as _BSRStrictModel
      _ro_set_p1 = frozenset(readonly_seg_ids) if readonly_seg_ids else frozenset()
      import os as _bsr_os, time as _bsr_time
      _bsr_t0 = _bsr_time.monotonic()
      _bsr_env_b = _bsr_os.environ.get('KICAD_BEAUTIFY_STUB_BUDGET_S')
      _bsr_budget_s = float(_bsr_env_b) if _bsr_env_b is not None else 20.0
      _bsr_deadline = (_bsr_t0 + _bsr_budget_s) if _bsr_budget_s > 0 else None
      _bsr_net_t = defaultdict(float)
      _bsr_net_budget_s = min(8.0, _bsr_budget_s * 0.5) if _bsr_budget_s > 0 else 0.0
      _p1_nl_anchor_cache = {}
      _p1_acell = 2.0

      def _get_p1_nl_anchors(nid_q, lyr_q):
          nk = (nid_q, lyr_q)
          ent = _p1_nl_anchor_cache.get(nk)
          if ent is not None:
              return ent
          _vn = _vias_by_net.get(nid_q, ())
          _pn = pcb_data.pads_by_net.get(nid_q, ())
          _lv = [v for v in _vn if lyr_q in via_copper_layers(v, cu_layers)]
          _lp = [p for p in _pn
                 if getattr(p, 'pad_type', '') != 'np_thru_hole'
                 and (pad_is_plated_through(p)
                      or lyr_q in _expand_pad_layers_fast(getattr(p, 'layers', None), cu_layers))]
          _lp_bb = [(_op, _get_pad_bbox(_op)) for _op in _lp]
          _pgrid = None
          _plarge = None
          _vgrid = None
          _vmax_r = 0.0
          _vlarge = None
          if len(_lp_bb) > 16:
              _pgrid = defaultdict(list)
              _plarge = []
              for _pi_idx, _pe in enumerate(_lp_bb):
                  _bx0, _by0, _bx1, _by1 = _pe[1]
                  _pe_i = (_pi_idx, _pe[0], _pe[1])
                  if not (math.isfinite(_bx0) and math.isfinite(_bx1)
                          and math.isfinite(_by0) and math.isfinite(_by1)):
                      _plarge.append(_pe_i)
                      continue
                  _gx0, _gx1 = int(math.floor(_bx0 / _p1_acell)), int(math.floor(_bx1 / _p1_acell))
                  _gy0, _gy1 = int(math.floor(_by0 / _p1_acell)), int(math.floor(_by1 / _p1_acell))
                  if (_gx1 - _gx0 + 1) * (_gy1 - _gy0 + 1) > 32:
                      _plarge.append(_pe_i)
                  else:
                      for _gx in range(_gx0, _gx1 + 1):
                          for _gy in range(_gy0, _gy1 + 1):
                              _pgrid[(_gx, _gy)].append(_pe_i)
          if len(_lv) > 16:
              _vgrid = defaultdict(list)
              _vlarge = []
              for _vi_idx, _vv in enumerate(_lv):
                  _vr_def = (getattr(_vv, 'size', 0.6) or 0.6) * 0.5
                  _vr_raw = _vv.size / 2.0
                  _vr_max = _vr_def if _vr_def >= _vr_raw else _vr_raw
                  if math.isfinite(_vr_max) and _vr_max > _vmax_r:
                      _vmax_r = _vr_max
                  if not (math.isfinite(_vv.x) and math.isfinite(_vv.y) and math.isfinite(_vr_max)):
                      _vlarge.append((_vi_idx, _vv, _vr_raw, _vr_def))
                  else:
                      _vgrid[(int(math.floor(_vv.x / _p1_acell)), int(math.floor(_vv.y / _p1_acell)))].append((_vi_idx, _vv, _vr_raw, _vr_def))
          ent = (_lv, _lp, _lp_bb, _pgrid, _plarge, _vgrid, _vlarge, _vmax_r)
          _p1_nl_anchor_cache[nk] = ent
          return ent

      _n_p1_passes = 3 if max_extend > 0.0 else 0
      for _p1_pass in range(_n_p1_passes):
       if _bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline:
           break
       dang_p1 = [(x, y, o, nid, layer, None) for (x, y, o, nid, layer) in _dangling_endpoints_layered(pcb_data, scope_net_ids=scope_net_ids)]
       if _p1_pass == 0:
           dang_p1.extend(_find_doomed_anchor_wiggles())
       _p1_progress = False
       _prev_stub_nid = None
       _prev_stub_t0 = None
       for (x, y, o, nid, layer, _wiggle_seg) in dang_p1:
        _now_bsr = _bsr_time.monotonic()
        if _prev_stub_nid is not None and _prev_stub_t0 is not None:
            _bsr_net_t[_prev_stub_nid] += (_now_bsr - _prev_stub_t0)
            _prev_stub_nid = None
            _prev_stub_t0 = None
        if _bsr_deadline is not None:
            if _now_bsr > _bsr_deadline:
                break
            if _bsr_net_budget_s > 0 and _bsr_net_t[nid] >= _bsr_net_budget_s:
                continue
        _prev_stub_nid = nid
        _prev_stub_t0 = _now_bsr
        key = (nid, layer, round(x, 4), round(y, 4))
        if key in done:
            continue
        if o is None or id(o) in replaced_ids or _is_prot(o):
            continue
        if _wiggle_seg is not None and (id(_wiggle_seg) in replaced_ids or _is_prot(_wiggle_seg)):
            continue
        if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets:
            continue
        if scope_net_ids is not None and nid not in scope_net_ids:
            continue
        w = o.width if o.width > 0 else 0.25

        fx, fy = (o.end_x, o.end_y) if math.hypot(o.start_x - x, o.start_y - y) <= _TOL else (o.start_x, o.start_y)
        _o_len = math.hypot(fx - x, fy - y)

        # Find NEAREST containing same-net pad or layer-valid via (Wave 8D: do not
        # pick a distant pad at the other end F when a closer via/pad contains (x, y)).
        _nl_vias, _nl_pads, _nl_pads_bb, _nl_pgrid, _nl_plarge, _nl_vgrid, _nl_vlarge, _nl_vmax_r = _get_p1_nl_anchors(nid, layer)
        _cand_anchors = []
        _xy_fin = math.isfinite(x) and math.isfinite(y) and math.isfinite(w)
        if _nl_pgrid is not None and _xy_fin:
            _pm_c = w * 0.5 + 0.05
            _seen_pc = set()
            for _gx in range(int(math.floor((x - _pm_c) / _p1_acell)), int(math.floor((x + _pm_c) / _p1_acell)) + 1):
                for _gy in range(int(math.floor((y - _pm_c) / _p1_acell)), int(math.floor((y + _pm_c) / _p1_acell)) + 1):
                    for _pi_idx, p, _pbb in _nl_pgrid.get((_gx, _gy), ()):
                        if _pi_idx in _seen_pc:
                            continue
                        _seen_pc.add(_pi_idx)
                        if _in_pad(p, x, y, w=w, layer=layer, copper_layers=cu_layers):
                            _dp = math.hypot(x - p.global_x, y - p.global_y)
                            _at_f = (_o_len > 0.05 and math.hypot(fx - p.global_x, fy - p.global_y) <= 0.02)
                            _cand_anchors.append((1 if _at_f else 0, _dp, 0, _pi_idx, p, None))
            for _pi_idx, p, _pbb in (_nl_plarge or ()):
                if _pi_idx in _seen_pc:
                    continue
                _seen_pc.add(_pi_idx)
                if _in_pad(p, x, y, w=w, layer=layer, copper_layers=cu_layers):
                    _dp = math.hypot(x - p.global_x, y - p.global_y)
                    _at_f = (_o_len > 0.05 and math.hypot(fx - p.global_x, fy - p.global_y) <= 0.02)
                    _cand_anchors.append((1 if _at_f else 0, _dp, 0, _pi_idx, p, None))
        else:
            for _pi_idx, p in enumerate(_nl_pads):
                if _in_pad(p, x, y, w=w, layer=layer, copper_layers=cu_layers):
                    _dp = math.hypot(x - p.global_x, y - p.global_y)
                    _at_f = (_o_len > 0.05 and math.hypot(fx - p.global_x, fy - p.global_y) <= 0.02)
                    _cand_anchors.append((1 if _at_f else 0, _dp, 0, _pi_idx, p, None))
        if _nl_vgrid is not None and _xy_fin:
            _vm_c = _nl_vmax_r + w * 0.5 + 0.03
            for _gx in range(int(math.floor((x - _vm_c) / _p1_acell)), int(math.floor((x + _vm_c) / _p1_acell)) + 1):
                for _gy in range(int(math.floor((y - _vm_c) / _p1_acell)), int(math.floor((y + _vm_c) / _p1_acell)) + 1):
                    for _vi_idx, v, _vr_raw, _vr_def in _nl_vgrid.get((_gx, _gy), ()):
                        if math.hypot(x - v.x, y - v.y) <= _vr_raw + w / 2.0 + 0.02:
                            _dv = math.hypot(x - v.x, y - v.y)
                            _at_f = (_o_len > 0.05 and math.hypot(fx - v.x, fy - v.y) <= 0.02)
                            _cand_anchors.append((1 if _at_f else 0, _dv, 1, _vi_idx, None, v))
            for _vi_idx, v, _vr_raw, _vr_def in (_nl_vlarge or ()):
                if math.hypot(x - v.x, y - v.y) <= _vr_raw + w / 2.0 + 0.02:
                    _dv = math.hypot(x - v.x, y - v.y)
                    _at_f = (_o_len > 0.05 and math.hypot(fx - v.x, fy - v.y) <= 0.02)
                    _cand_anchors.append((1 if _at_f else 0, _dv, 1, _vi_idx, None, v))
        else:
            for _vi_idx, v in enumerate(_nl_vias):
                if math.hypot(x - v.x, y - v.y) <= v.size / 2.0 + w / 2.0 + 0.02:
                    _dv = math.hypot(x - v.x, y - v.y)
                    _at_f = (_o_len > 0.05 and math.hypot(fx - v.x, fy - v.y) <= 0.02)
                    _cand_anchors.append((1 if _at_f else 0, _dv, 1, _vi_idx, None, v))
        if not _cand_anchors:
            continue
        _cand_anchors.sort(key=lambda t: (t[0], t[1], t[2], t[3]))
        tgt_pad = _cand_anchors[0][4]
        tgt_via = _cand_anchors[0][5]

        _tgt_pad_unflashed = False
        if tgt_pad is not None:
            from connectivity import pad_unflashed_layers as _bsr_tgt_unf
            if pad_is_plated_through(tgt_pad) and layer in _bsr_tgt_unf(tgt_pad, cu_layers):
                _tgt_pad_unflashed = True
                from kicad_parser import pad_drill_capsule as _bsr_tgt_cap
                _tc0, _tc1, _tcr = _bsr_tgt_cap(tgt_pad)
                tx_, ty_ = 0.5 * (_tc0[0] + _tc1[0]), 0.5 * (_tc0[1] + _tc1[1])
            else:
                tx_, ty_ = tgt_pad.global_x, tgt_pad.global_y
        else:
            tx_, ty_ = tgt_via.x, tgt_via.y
        if math.hypot(x - tx_, y - ty_) <= 0.008:
            continue  # already centered within score.py's 0.02mm tolerance

        def _pt_outside_tgt(px, py):
            if tgt_pad is not None:
                return point_to_pad_distance(px, py, tgt_pad) > 0.02
            return math.hypot(px - tgt_via.x, py - tgt_via.y) > tgt_via.size / 2.0 + 0.02
        net_segs_cur = _segs_by_net[nid]
        layer_segs_cur = [s for s in net_segs_cur if s.layer == layer]
        vias_nid = _vias_by_net.get(nid, ())
        pads_nid = pcb_data.pads_by_net.get(nid, [])
        zones_nid = _zones_by_net.get(nid) or None
        layer_vias_other = _nl_vias if tgt_via is None else [v for v in _nl_vias if v is not tgt_via]
        layer_pads_other = _nl_pads if tgt_pad is None else [p for p in _nl_pads if p is not tgt_pad]
        layer_pads_other_bb = _nl_pads_bb if tgt_pad is None else [pe for pe in _nl_pads_bb if pe[0] is not tgt_pad]
        # Layer-exact distance from (qx, qy) to pad's actual copper on `layer`
        # (Codex R2 Blocker 2: honors real flash rules via connectivity.pad_unflashed_layers,
        # slot/offset drill capsules via kicad_parser.pad_drill_capsule, per-layer polygons,
        # and fails closed on geometry_approximations / unsupported shapes).
        from check_drc import pad_copper_polygons as _bsr_pcp_lyr, _point_to_polys_distance as _bsr_p2polys
        from connectivity import pad_unflashed_layers as _bsr_unflashed
        from kicad_parser import pad_drill_capsule as _bsr_drill_cap
        from pcb_modification import _pt_seg as _bsr_pt_seg_auth

        def _pad_is_flashed_on_layer(p_obj):
            _exp_p = _expand_pad_layers_fast(getattr(p_obj, 'layers', None), cu_layers)
            if layer not in _exp_p:
                return False
            if layer in _bsr_unflashed(p_obj, _exp_p):
                return False
            return True

        def _pt_pad_dist_on_layer(qx_, qy_, p_obj):
            if getattr(p_obj, 'pad_type', '') == 'np_thru_hole':
                return float('inf')
            if not _pad_is_flashed_on_layer(p_obj):
                if pad_is_plated_through(p_obj):
                    _dp1, _dp2, _dr = _bsr_drill_cap(p_obj)
                    if _dr > 0.0:
                        return max(0.0, _bsr_pt_seg_auth(qx_, qy_, _dp1[0], _dp1[1], _dp2[0], _dp2[1]) - _dr)
                return float('inf')
            if getattr(p_obj, 'geometry_approximations', None):
                return float('inf')
            _p_polys = _bsr_pcp_lyr(p_obj, layer=layer)
            if _p_polys:
                return _bsr_p2polys(qx_, qy_, _p_polys)
            if getattr(p_obj, 'shape', '') in ('custom', 'trapezoid'):
                return float('inf')
            return point_to_pad_distance(qx_, qy_, p_obj, layer=layer)

        # Physically-overlapping same-layer co-located via<->pad at target:
        # already electrically joined to tgt copper on `layer` (no separate copper island).
        _coloc_vias_at_tgt = set()
        _coloc_pads_at_tgt = set()
        if tgt_pad is not None:
            for _cv in layer_vias_other:
                _cvr = (getattr(_cv, 'size', 0.6) or 0.6) / 2.0
                if _pt_pad_dist_on_layer(_cv.x, _cv.y, tgt_pad) <= _cvr - 1e-4:
                    _coloc_vias_at_tgt.add(id(_cv))
            for (_cp, (_cbx0, _cby0, _cbx1, _cby1)) in layer_pads_other_bb:
                if math.hypot(_cp.global_x - tgt_pad.global_x, _cp.global_y - tgt_pad.global_y) <= 0.02:
                    if _pt_pad_dist_on_layer(tgt_pad.global_x, tgt_pad.global_y, _cp) <= 1e-4:
                        _coloc_pads_at_tgt.add(id(_cp))
        elif tgt_via is not None:
            _tvr_c = (getattr(tgt_via, 'size', 0.6) or 0.6) / 2.0
            for (_cp, (_cbx0, _cby0, _cbx1, _cby1)) in layer_pads_other_bb:
                if (tgt_via.x < _cbx0 - _tvr_c or tgt_via.x > _cbx1 + _tvr_c
                        or tgt_via.y < _cby0 - _tvr_c or tgt_via.y > _cby1 + _tvr_c):
                    continue
                if _pt_pad_dist_on_layer(tgt_via.x, tgt_via.y, _cp) <= _tvr_c - 1e-4:
                    _coloc_pads_at_tgt.add(id(_cp))

        def _pt_outside_all_anchors(px, py):
            if not _pt_outside_tgt(px, py):
                return False
            _pxy_fin = math.isfinite(px) and math.isfinite(py)
            if _nl_pgrid is not None and _pxy_fin:
                for _gx in range(int(math.floor((px - 0.025) / _p1_acell)), int(math.floor((px + 0.025) / _p1_acell)) + 1):
                    for _gy in range(int(math.floor((py - 0.025) / _p1_acell)), int(math.floor((py + 0.025) / _p1_acell)) + 1):
                        for (_pi_o, _op, (bx0, by0, bx1, by1)) in _nl_pgrid.get((_gx, _gy), ()):
                            if _op is tgt_pad:
                                continue
                            if px < bx0 - 0.021 or px > bx1 + 0.021 or py < by0 - 0.021 or py > by1 + 0.021:
                                continue
                            if point_to_pad_distance(px, py, _op) <= 0.02:
                                return False
                for (_pi_o, _op, (bx0, by0, bx1, by1)) in (_nl_plarge or ()):
                    if _op is tgt_pad:
                        continue
                    if px < bx0 - 0.021 or px > bx1 + 0.021 or py < by0 - 0.021 or py > by1 + 0.021:
                        continue
                    if point_to_pad_distance(px, py, _op) <= 0.02:
                        return False
            else:
                for (_op, (bx0, by0, bx1, by1)) in layer_pads_other_bb:
                    if px < bx0 - 0.021 or px > bx1 + 0.021 or py < by0 - 0.021 or py > by1 + 0.021:
                        continue
                    if point_to_pad_distance(px, py, _op) <= 0.02:
                        return False
            if _nl_vgrid is not None and _pxy_fin:
                _vm_o = _nl_vmax_r + 0.025
                for _gx in range(int(math.floor((px - _vm_o) / _p1_acell)), int(math.floor((px + _vm_o) / _p1_acell)) + 1):
                    for _gy in range(int(math.floor((py - _vm_o) / _p1_acell)), int(math.floor((py + _vm_o) / _p1_acell)) + 1):
                        for _vi_o, _ov, _vr_raw_o, _vr_ov0 in _nl_vgrid.get((_gx, _gy), ()):
                            if _ov is tgt_via:
                                continue
                            _vr_ov = _vr_ov0 + 0.02
                            if abs(px - _ov.x) > _vr_ov or abs(py - _ov.y) > _vr_ov:
                                continue
                            if math.hypot(px - _ov.x, py - _ov.y) <= _vr_ov:
                                return False
                for _vi_o, _ov, _vr_raw_o, _vr_ov0 in (_nl_vlarge or ()):
                    if _ov is tgt_via:
                        continue
                    _vr_ov = _vr_ov0 + 0.02
                    if abs(px - _ov.x) > _vr_ov or abs(py - _ov.y) > _vr_ov:
                        continue
                    if math.hypot(px - _ov.x, py - _ov.y) <= _vr_ov:
                        return False
            else:
                for _ov in layer_vias_other:
                    _vr_ov = (getattr(_ov, 'size', 0.6) or 0.6) / 2.0 + 0.02
                    if abs(px - _ov.x) > _vr_ov or abs(py - _ov.y) > _vr_ov:
                        continue
                    if math.hypot(px - _ov.x, py - _ov.y) <= _vr_ov:
                        return False
            return True

        # Build 1-segment ([o], F) and up to 3-segment walkback when F is a
        # simple degree-2 non-anchor joint (handles short terminal legs whose
        # F sits inside or too close to the pad/via to place an outside elbow).
        _w_prefix = [_wiggle_seg] if _wiggle_seg is not None else []
        attempts = [(_w_prefix + [o], (fx, fy), [(fx, fy), (x, y)])]
        _w_chain = _w_prefix + [o]
        _w_pts = [(x, y), (fx, fy)]
        _w_cur = (fx, fy)
        for _w_step in range(4):
            if _anchored_at(pcb_data, _w_cur[0], _w_cur[1], nid, layer=layer, seg_w=w,
                            copper_layers=cu_layers, vias_nid=vias_nid):
                break
            _w_ids = {id(s) for s in _w_chain}
            _nbrs = [s for s in layer_segs_cur
                     if id(s) not in _w_ids and (
                         math.hypot(s.start_x - _w_cur[0], s.start_y - _w_cur[1]) <= 0.005
                         or math.hypot(s.end_x - _w_cur[0], s.end_y - _w_cur[1]) <= 0.005)]
            if len(_nbrs) != 1:
                break
            _nxt = _nbrs[0]
            if (_is_prot(_nxt) or id(_nxt) in replaced_ids
                    or abs((_nxt.width or 0.25) - w) > 1e-4):
                break
            _w_chain.append(_nxt)
            if math.hypot(_nxt.start_x - _w_cur[0], _nxt.start_y - _w_cur[1]) <= 0.005:
                _w_cur = (_nxt.end_x, _nxt.end_y)
            else:
                _w_cur = (_nxt.start_x, _nxt.start_y)
            _w_pts.append(_w_cur)
            attempts.append((list(_w_chain), _w_cur, list(reversed(_w_pts))))

        from beautify import _seg_pad_edge_dist_exact
        from geometry_utils import segment_to_segment_closest_points as _bsr_seg_closest
        chosen_rem = None
        chosen_add = None
        _chosen_after_cyc = None
        _chosen_after_conn = None
        _best_attempt_key = None
        _ncache = _net_before_cache.setdefault(nid, {})

        for rem_list, anchor_A, orig_poly in attempts:
            ax, ay = anchor_A
            _only_direct_c2c = False
            if not _pt_outside_tgt(ax, ay):
                if len(rem_list) == 1 and _wiggle_seg is None:
                    # Allow isolated 1-seg anchor-to-anchor direct centering even when
                    # anchor_A is on/at a distinct pad/via whose center touches tgt_pad
                    # (e.g. via placed right at elongated pad edge), provided centers
                    # are >= 0.02mm apart and no other track attaches at anchor_A.
                    _only_direct_c2c = True
                else:
                    continue
            rem_local_ids = {id(r) for r in rem_list}
            # Full contact inventory along the ENTIRE removed chain (Codex #4, G):
            # 1) Body-to-body same-layer track contacts. NEVER exempt contact near
            # the MOVED endpoint (x, y); exempt ONLY strict physical contact at the
            # preserved endpoint anchor_A and verify replacement keeps that contact.
            other_layer_segs = [s for s in layer_segs_cur if id(s) not in rem_local_ids]
            rem_bboxes = [
                (min(rs.start_x, rs.end_x), min(rs.start_y, rs.end_y),
                 max(rs.start_x, rs.end_x), max(rs.start_y, rs.end_y),
                 (rs.width or w) / 2.0 + 0.011)
                for rs in rem_list
            ]
            c_minx = min(b[0] - b[4] for b in rem_bboxes)
            c_miny = min(b[1] - b[4] for b in rem_bboxes)
            c_maxx = max(b[2] + b[4] for b in rem_bboxes)
            c_maxy = max(b[3] + b[4] for b in rem_bboxes)
            def _in_tgt_copper(px_, py_):
                if tgt_pad is not None:
                    return _pt_pad_dist_on_layer(px_, py_, tgt_pad) <= 0.02
                return math.hypot(px_ - tgt_via.x, py_ - tgt_via.y) <= (tgt_via.size or 0.6) / 2.0 + 0.02

            has_t = False
            _branches_at_A = []
            _body_contacts = []
            _intra_tgt_segs = set()
            for osg in other_layer_segs:
                ow_h = (osg.width or w) / 2.0
                ox0 = osg.start_x if osg.start_x < osg.end_x else osg.end_x
                ox1 = osg.end_x if osg.start_x < osg.end_x else osg.start_x
                oy0 = osg.start_y if osg.start_y < osg.end_y else osg.end_y
                oy1 = osg.end_y if osg.start_y < osg.end_y else osg.start_y
                if ox1 + ow_h < c_minx or ox0 - ow_h > c_maxx or oy1 + ow_h < c_miny or oy0 - ow_h > c_maxy:
                    continue
                _touched_chain = False
                _touched_body = False
                _osg_has_t = False
                _osg_intra_tgt = False
                for _idx_r, rs in enumerate(rem_list):
                    rx0, ry0, rx1, ry1, rpad = rem_bboxes[_idx_r]
                    if ox1 + ow_h < rx0 - rpad or ox0 - ow_h > rx1 + rpad or oy1 + ow_h < ry0 - rpad or oy0 - ow_h > ry1 + rpad:
                        continue
                    d_or, _po, _pr = _bsr_seg_closest(osg, rs)
                    if d_or <= ow_h + (rs.width or w) / 2.0 - 1e-4:
                        _touched_chain = True
                        at_end_A = (_idx_r == len(rem_list) - 1
                                    and _pt_seg_dist(ax, ay, osg.start_x, osg.start_y, osg.end_x, osg.end_y)
                                    <= ow_h + (rs.width or w) / 2.0 - 1e-4)
                        if not at_end_A:
                            # Two same-net traces co-landing on the same target pad/via are already
                            # electrically joined by that pad/via's copper (not an external T-branch).
                            _po_on_tgt = _in_tgt_copper(_po[0], _po[1]) or (
                                (not conservative)
                                and tgt_pad is not None
                                and not _tgt_pad_unflashed
                                and not _is_prot(osg)
                                and _pt_pad_dist_on_layer(_po[0], _po[1], tgt_pad) <= ow_h - 0.05
                            )
                            if _idx_r == 0 and _po_on_tgt and _in_tgt_copper(_pr[0], _pr[1]):
                                _osg_intra_tgt = True
                            else:
                                _osg_has_t = True
                                has_t = True
                                if d_or <= ow_h + (rs.width or w) / 2.0 - 1e-4:
                                    _touched_body = True
                if _osg_intra_tgt and not _osg_has_t:
                    _intra_tgt_segs.add(id(osg))
                if _touched_body:
                    _body_contacts.append(osg)
                elif _touched_chain and not _osg_has_t and not _osg_intra_tgt:
                    _branches_at_A.append(osg)
            _collinear_only = False
            if has_t:
                # Allow ONLY pure forward collinear extension of a single segment
                # (F -> E -> C on the exact same line), since F -> C is a geometric
                # superset of F -> E and preserves every existing touch along F -> E.
                if len(rem_list) == 1:
                    _dxo = x - ax
                    _dyo = y - ay
                    _Lo = math.hypot(_dxo, _dyo)
                    _dxc = tx_ - ax
                    _dyc = ty_ - ay
                    _Lc = math.hypot(_dxc, _dyc)
                    if _Lo > 1e-6 and _Lc > _Lo + 1e-4:
                        _cross_c = abs(_dxo * _dyc - _dyo * _dxc) / _Lo
                        _dot_c = (_dxo * _dxc + _dyo * _dyc) / (_Lo * _Lc)
                        if _cross_c <= 1e-4 and _dot_c > 0.9999:
                            _collinear_only = True
                if not _collinear_only:
                    continue

            # 2) Same-layer via & pad copper contacts along removed chain (Codex #4, #5)
            # Permit an existing endpoint-cap/barrel attachment ONLY at the preserved end anchor_A.
            _chain_anchor_blocked = False
            _vias_at_A = set()
            _vias_near_A_orig_d = {}
            for _v in layer_vias_other:
                _vr = (getattr(_v, 'size', 0.6) or 0.6) / 2.0
                _d_vA = math.hypot(_v.x - ax, _v.y - ay)
                _at_A = _d_vA <= _vr + w / 2.0 - 1e-4
                _near_A = (not _at_A) and (_d_vA <= _vr + w / 2.0 + 0.025)
                if _at_A:
                    _vias_at_A.add(id(_v))
                elif _near_A:
                    _vias_near_A_orig_d[id(_v)] = _d_vA
                _v_coloc_tgt = id(_v) in _coloc_vias_at_tgt
                _term_max_idx = 1 if _wiggle_seg is not None else 0
                for _idx_r, rs in enumerate(rem_list):
                    if (_at_A or _near_A) and _idx_r == len(rem_list) - 1:
                        continue
                    if _v_coloc_tgt and _idx_r <= _term_max_idx:
                        continue
                    if _pt_seg_dist(_v.x, _v.y, rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= _vr + (rs.width or w) / 2.0 + 0.025:
                        _chain_anchor_blocked = True
                        break
                if _chain_anchor_blocked:
                    break
            if _chain_anchor_blocked:
                continue

            _pads_at_A = set()
            _pads_near_A_orig_d = {}
            for (_p, (pbx0, pby0, pbx1, pby1)) in layer_pads_other_bb:
                _pad_m = w / 2.0 + 0.03
                if (pbx1 < c_minx - _pad_m or pbx0 > c_maxx + _pad_m
                        or pby1 < c_miny - _pad_m or pby0 > c_maxy + _pad_m):
                    continue
                _d_pA = (point_to_pad_distance(ax, ay, _p)
                         if (ax >= pbx0 - _pad_m and ax <= pbx1 + _pad_m
                             and ay >= pby0 - _pad_m and ay <= pby1 + _pad_m)
                         else 1e9)
                _at_A = _d_pA <= w / 2.0 - 1e-4
                _near_A = (not _at_A) and (_d_pA <= w / 2.0 + 0.025)
                if _at_A:
                    _pads_at_A.add(id(_p))
                elif _near_A:
                    _pads_near_A_orig_d[id(_p)] = _d_pA
                _p_coloc_tgt = id(_p) in _coloc_pads_at_tgt
                _term_max_idx_p = 1 if _wiggle_seg is not None else 0
                for _idx_r, rs in enumerate(rem_list):
                    if (_at_A or _near_A) and _idx_r == len(rem_list) - 1:
                        continue
                    if _p_coloc_tgt and _idx_r <= _term_max_idx_p:
                        continue
                    rx0, ry0, rx1, ry1, _ = rem_bboxes[_idx_r]
                    _rm = (rs.width or w) / 2.0 + 0.026
                    if pbx1 < rx0 - _rm or pbx0 > rx1 + _rm or pby1 < ry0 - _rm or pby0 > ry1 + _rm:
                        continue
                    if _seg_pad_edge_dist_exact(rs, _p) <= (rs.width or w) / 2.0 + 0.025:
                        _chain_anchor_blocked = True
                        break
                if _chain_anchor_blocked:
                    break
            if _chain_anchor_blocked:
                continue

            # Generate candidate paths from anchor_A -> (tx_, ty_)
            # Never degrade a clean perpendicular pad entry into an acute/side entry.
            # Match quality/geometry.py:379 near-square predicate (aspect < 1.2):
            # near-square pads have no preferred entry direction so 0-bend 45° wins (Codex #18).
            is_noncircle_pad = (tgt_pad is not None and getattr(tgt_pad, 'shape', '') != 'circle')
            is_square_pad = (
                is_noncircle_pad
                and min(tgt_pad.size_x, tgt_pad.size_y) > 0
                and max(tgt_pad.size_x, tgt_pad.size_y) < 1.2 * min(tgt_pad.size_x, tgt_pad.size_y)
            )
            long_axis, face_normal = _pad_entry_angles(tgt_pad) if is_noncircle_pad else (0.0, 90.0)
            def _is_good_entry(ang_deg):
                if not is_noncircle_pad or is_square_pad:
                    return True
                return _angle_between(ang_deg, face_normal) <= 30.0
            def _real_entry_dir(poly_A_to_C):
                # Mirror quality/score.py::_pad_entry_direction (min_len=0.30 mm):
                # walk outward from the pad center C -> ... -> A and take the first
                # segment >= 0.30 mm, falling back to the longest segment.
                best_l = -1.0
                best_ang = face_normal
                for idx_p in range(len(poly_A_to_C) - 1, 0, -1):
                    p_in = poly_A_to_C[idx_p]
                    p_out = poly_A_to_C[idx_p - 1]
                    ldx = p_out[0] - p_in[0]
                    ldy = p_out[1] - p_in[1]
                    ll = math.hypot(ldx, ldy)
                    if ll >= 0.30:
                        return math.degrees(math.atan2(ldy, ldx)) % 180.0
                    if ll > best_l:
                        best_l = ll
                        if ll > 1e-9:
                            best_ang = math.degrees(math.atan2(ldy, ldx)) % 180.0
                return best_ang

            dx_orig = x - fx
            dy_orig = y - fy
            L_orig = math.hypot(dx_orig, dy_orig)
            # Check real entry leg on original path (including continuing leg beyond anchor_A if short)
            orig_dir = _real_entry_dir(orig_poly)
            orig_good = _is_good_entry(orig_dir)

            cand_paths = []
            dx_ac = tx_ - ax
            dy_ac = ty_ - ay
            L_ac = math.hypot(dx_ac, dy_ac)
            if L_ac >= 0.02:
                # 1. Direct collinear/octolinear extension A -> C (0 extra bends!)
                cross = (abs(dx_orig * (ty_ - fy) - dy_orig * (tx_ - fx)) / L_orig
                         if L_orig > 1e-9 else 1e9)
                is_collinear_1seg = (len(rem_list) == 1 and cross <= min(0.015, max_extend))
                if _is_octolinear_dir(dx_ac, dy_ac, tol_deg=0.8) or is_collinear_1seg:
                    edir1 = _real_entry_dir([(ax, ay), (tx_, ty_)])
                    c_good1 = _is_good_entry(edir1)
                    if c_good1 or not orig_good:
                        cand_paths.append((0 if c_good1 else 1, 0, 0.0, L_ac, [(ax, ay), (tx_, ty_)]))

            # 2. 1-elbow octolinear paths A -> B -> C with B strictly OUTSIDE all same-layer pads/vias
            elbow_pts = []
            for inter in _octolinear_intermediates((ax, ay), (tx_, ty_)):
                if len(inter) == 1:
                    elbow_pts.append(inter[0])
            # Also include clean 90-deg axis elbows for pads (often enters perpendicularly)
            if tgt_pad is not None:
                elbow_pts.append((ax, ty_))
                elbow_pts.append((tx_, ay))

            seen_b = set()
            max_allowed_dev = max(0.8, (max(tgt_pad.size_x, tgt_pad.size_y) if tgt_pad is not None else tgt_via.size) + 0.35)
            for (bx, by) in elbow_pts:
                bkey = (round(bx, 4), round(by, 4))
                if bkey in seen_b:
                    continue
                seen_b.add(bkey)
                if not _pt_outside_all_anchors(bx, by):
                    continue
                l1 = math.hypot(bx - ax, by - ay)
                l2 = math.hypot(tx_ - bx, ty_ - by)
                if l1 < 0.02 or l2 < 0.02:
                    continue
                dev = _pt_to_polyline_dist(bx, by, orig_poly)
                _lim_1b = max_allowed_dev
                if (not conservative) and (not cand_paths) and tgt_pad is not None and len(rem_list) == 1:
                    _lim_1b = max(max_allowed_dev, min(2.5, 0.60 * L_ac))
                if dev > _lim_1b:
                    continue
                c_pts = [(ax, ay), (bx, by), (tx_, ty_)]
                edir = _real_entry_dir(c_pts)
                c_good = _is_good_entry(edir)
                if orig_good and not c_good:
                    continue
                cand_paths.append((0 if c_good else 1, 1, round(dev, 4), l1 + l2, c_pts))

            # 3. 2-elbow midpoint octolinear doglegs A -> M1 -> M2 -> C:
            # Places BOTH elbows in the open channel strictly outside all pads/vias
            # (solves pad-to-pad & via-to-pad spans where 1-elbow corners fall inside anchors).
            adx_ac = abs(dx_ac)
            ady_ac = abs(dy_ac)
            if adx_ac > 0.015 and ady_ac > 0.015 and abs(adx_ac - ady_ac) > 0.04:
                sx_ac = 1.0 if dx_ac >= 0.0 else -1.0
                sy_ac = 1.0 if dy_ac >= 0.0 else -1.0
                for frac in (0.5, 0.35, 0.65, 0.25, 0.75):
                    if adx_ac > ady_ac:
                        straight = adx_ac - ady_ac
                        m1 = (ax + sx_ac * frac * straight, ay)
                        m2 = (m1[0] + sx_ac * ady_ac, ty_)
                    else:
                        straight = ady_ac - adx_ac
                        m1 = (ax, ay + sy_ac * frac * straight)
                        m2 = (tx_, m1[1] + sy_ac * adx_ac)
                    if not (_pt_outside_all_anchors(m1[0], m1[1]) and _pt_outside_all_anchors(m2[0], m2[1])):
                        continue
                    l1 = math.hypot(m1[0] - ax, m1[1] - ay)
                    l2 = math.hypot(m2[0] - m1[0], m2[1] - m1[1])
                    l3 = math.hypot(tx_ - m2[0], ty_ - m2[1])
                    if l1 < 0.02 or l2 < 0.02 or l3 < 0.02:
                        continue
                    dev = max(_pt_to_polyline_dist(m1[0], m1[1], orig_poly),
                              _pt_to_polyline_dist(m2[0], m2[1], orig_poly))
                    if dev > max_allowed_dev:
                        continue
                    c_pts = [(ax, ay), m1, m2, (tx_, ty_)]
                    edir = _real_entry_dir(c_pts)
                    c_good = _is_good_entry(edir)
                    if orig_good and not c_good:
                        continue
                    cand_paths.append((0 if c_good else 1, 2, round(dev, 4), l1 + l2 + l3, c_pts))

            # 3b. Cardinal standoff exit points S_C strictly outside tgt_pad/tgt_via:
            # Handles diagonal approaches into large pads/vias where straight-45-straight
            # has insufficient straight travel to keep an elbow outside the pad/via radius.
            if not _collinear_only:
                if tgt_pad is not None:
                    _hx_s = (tgt_pad.size_x or 0.0) / 2.0 + 0.06
                    _hy_s = (tgt_pad.size_y or 0.0) / 2.0 + 0.06
                    _standoffs = [
                        (tx_ + _hx_s, ty_), (tx_ - _hx_s, ty_),
                        (tx_, ty_ + _hy_s), (tx_, ty_ - _hy_s),
                    ]
                else:
                    _vr_s = (getattr(tgt_via, 'size', 0.6) or 0.6) / 2.0 + 0.06
                    _d45 = _vr_s * 0.70710678
                    _standoffs = [
                        (tx_ + _vr_s, ty_), (tx_ - _vr_s, ty_),
                        (tx_, ty_ + _vr_s), (tx_, ty_ - _vr_s),
                        (tx_ + _d45, ty_ + _d45), (tx_ + _d45, ty_ - _d45),
                        (tx_ - _d45, ty_ + _d45), (tx_ - _d45, ty_ - _d45),
                    ]
                # Keep standoffs generally toward anchor_A (never looping behind target)
                for (scx, scy) in _standoffs:
                    if ((scx - tx_) * (ax - tx_) + (scy - ty_) * (ay - ty_)) <= 0.0:
                        continue
                    if not _pt_outside_all_anchors(scx, scy):
                        continue
                    _s_dev = _pt_to_polyline_dist(scx, scy, orig_poly)
                    if _s_dev > max_allowed_dev:
                        continue
                    _ls_c = math.hypot(tx_ - scx, ty_ - scy)
                    if _ls_c < 0.02:
                        continue
                    # Direct A -> S_C -> C if A -> S_C is octolinear
                    _dsx, _dsy = scx - ax, scy - ay
                    if math.hypot(_dsx, _dsy) >= 0.02 and _is_octolinear_dir(_dsx, _dsy, tol_deg=0.8):
                        _sp = [(ax, ay), (scx, scy), (tx_, ty_)]
                        _eg = _is_good_entry(_real_entry_dir(_sp))
                        if not (orig_good and not _eg):
                            cand_paths.append((0 if _eg else 1, 1, round(_s_dev, 4),
                                               math.hypot(_dsx, _dsy) + _ls_c, _sp))
                    # 1-elbow A -> M1 -> S_C -> C (3 segs)
                    for _inter in _octolinear_intermediates((ax, ay), (scx, scy)):
                        if len(_inter) != 1:
                            continue
                        _mx, _my = _inter[0]
                        if not _pt_outside_all_anchors(_mx, _my):
                            continue
                        _l1s = math.hypot(_mx - ax, _my - ay)
                        _l2s = math.hypot(scx - _mx, scy - _my)
                        if _l1s < 0.02 or _l2s < 0.02:
                            continue
                        _m_dev = max(_s_dev, _pt_to_polyline_dist(_mx, _my, orig_poly))
                        if _m_dev > max_allowed_dev:
                            continue
                        _sp2 = [(ax, ay), (_mx, _my), (scx, scy), (tx_, ty_)]
                        _eg2 = _is_good_entry(_real_entry_dir(_sp2))
                        if not (orig_good and not _eg2):
                            cand_paths.append((0 if _eg2 else 1, 2, round(_m_dev, 4),
                                               _l1s + _l2s + _ls_c, _sp2))

            # 4. Dual-off-center single-segment centering: when rem_list is a single
            # segment whose OTHER end anchor_A is ALSO a degree-1 dangling endpoint
            # inside another same-net pad/via (e.g. pad-to-pad bus bridge where BOTH
            # ends stopped slightly off-center), try centering BOTH ends simultaneously
            # from src_center -> ... -> tgt_center with all elbows outside all anchors.
            if not _collinear_only and len(rem_list) == len(_w_prefix) + 1 and not _branches_at_A:
                _src_pad = None
                _src_via = None
                if len(_pads_at_A) == 1 and not _vias_at_A:
                    _sp_id = next(iter(_pads_at_A))
                    for _p in layer_pads_other:
                        if id(_p) == _sp_id and _in_pad(_p, ax, ay, w=w, layer=layer, copper_layers=cu_layers):
                            _src_pad = _p
                            break
                elif len(_vias_at_A) == 1 and not _pads_at_A:
                    _sv_id = next(iter(_vias_at_A))
                    for _v in layer_vias_other:
                        if id(_v) == _sv_id and math.hypot(ax - _v.x, ay - _v.y) <= (_v.size or 0.6) / 2.0 + w / 2.0 + 0.02:
                            _src_via = _v
                            break
                if _src_pad is not None or _src_via is not None:
                    sx0, sy0 = ((_src_pad.global_x, _src_pad.global_y)
                                if _src_pad is not None else (_src_via.x, _src_via.y))
                    if math.hypot(ax - sx0, ay - sy0) > 0.015 and _pt_outside_tgt(sx0, sy0):
                        ddx = tx_ - sx0
                        ddy = ty_ - sy0
                        L_dd = math.hypot(ddx, ddy)
                        dual_cands = []
                        if L_dd >= 0.02 and _is_octolinear_dir(ddx, ddy, tol_deg=0.8):
                            dual_cands.append((0, [(sx0, sy0), (tx_, ty_)]))
                        for inter in _octolinear_intermediates((sx0, sy0), (tx_, ty_)):
                            if len(inter) == 1:
                                bx, by = inter[0]
                                if _pt_outside_all_anchors(bx, by):
                                    dual_cands.append((1, [(sx0, sy0), (bx, by), (tx_, ty_)]))
                        addx, addy = abs(ddx), abs(ddy)
                        if addx > 0.015 and addy > 0.015 and abs(addx - addy) > 0.04:
                            sdx_ = 1.0 if ddx >= 0.0 else -1.0
                            sdy_ = 1.0 if ddy >= 0.0 else -1.0
                            for frac in (0.5, 0.35, 0.65):
                                if addx > addy:
                                    st_ = addx - addy
                                    dm1 = (sx0 + sdx_ * frac * st_, sy0)
                                    dm2 = (dm1[0] + sdx_ * addy, ty_)
                                else:
                                    st_ = addy - addx
                                    dm1 = (sx0, sy0 + sdy_ * frac * st_)
                                    dm2 = (tx_, dm1[1] + sdy_ * addx)
                                if _pt_outside_all_anchors(dm1[0], dm1[1]) and _pt_outside_all_anchors(dm2[0], dm2[1]):
                                    dual_cands.append((2, [(sx0, sy0), dm1, dm2, (tx_, ty_)]))
                        for d_bends, d_pts in dual_cands:
                            d_lens = [math.hypot(d_pts[q + 1][0] - d_pts[q][0], d_pts[q + 1][1] - d_pts[q][1])
                                      for q in range(len(d_pts) - 1)]
                            if any(ll < 0.02 for ll in d_lens):
                                continue
                            d_dev = max((_pt_to_polyline_dist(pt[0], pt[1], orig_poly) for pt in d_pts[1:-1]), default=0.0)
                            if d_dev > max_allowed_dev:
                                continue
                            d_edir = _real_entry_dir(d_pts)
                            d_good = _is_good_entry(d_edir)
                            if orig_good and not d_good:
                                continue
                            cand_paths.append((0 if d_good else 1, d_bends, round(d_dev, 4), sum(d_lens), d_pts))

            if _only_direct_c2c:
                cand_paths = []
            # 4. Simultaneous both-end centering & isolated short center-to-center bridge
            # for isolated 1-segment bridges whose other end F is on a distinct pad or via
            # (e.g. tigard J5.3<->J5.5, /AD0, watchy RES/EN/DN/D2-A).
            if (len(rem_list) == 1 and not _collinear_only and not _branches_at_A
                    and not _body_contacts and _wiggle_seg is None):
                _f_other_cnt = sum(
                    1 for _s2 in other_layer_segs
                    if math.hypot(_s2.start_x - ax, _s2.start_y - ay) <= 0.015
                    or math.hypot(_s2.end_x - ax, _s2.end_y - ay) <= 0.015
                )
                if _f_other_cnt == 0:
                    _a_cands = []
                    for _op, _ in layer_pads_other_bb:
                        if _pt_pad_dist_on_layer(ax, ay, _op) <= w / 2.0 + 0.02:
                            _da = math.hypot(ax - _op.global_x, ay - _op.global_y)
                            _a_cands.append((_da, _op.global_x, _op.global_y, _op))
                    for _ov in layer_vias_other:
                        _ovr = (getattr(_ov, 'size', 0.6) or 0.6) / 2.0
                        _da = math.hypot(ax - _ov.x, ay - _ov.y)
                        if _da <= _ovr + w / 2.0 + 0.02:
                            _a_cands.append((_da, _ov.x, _ov.y, None))
                    if _a_cands:
                        _a_cands.sort(key=lambda t: t[0])
                        _da_src, _acx, _acy, _src_pad_b = _a_cands[0]
                        _bdx, _bdy = tx_ - _acx, ty_ - _acy
                        _bL = math.hypot(_bdx, _bdy)
                        def _src_pad_entry_ok(_cand_poly_a_to_c):
                            if _src_pad_b is None or getattr(_src_pad_b, 'shape', '') == 'circle':
                                return True
                            _ssx = getattr(_src_pad_b, 'size_x', 0.0) or 0.0
                            _ssy = getattr(_src_pad_b, 'size_y', 0.0) or 0.0
                            if min(_ssx, _ssy) <= 0.0 or max(_ssx, _ssy) < 1.2 * min(_ssx, _ssy):
                                return True
                            _, _sfn = _pad_entry_angles(_src_pad_b)
                            _o_dir_s = math.degrees(math.atan2(y - ay, x - ax)) % 180.0
                            if _angle_between(_o_dir_s, _sfn) > 30.0:
                                return True
                            _c_dir_s = _real_entry_dir(list(reversed(_cand_poly_a_to_c)))
                            return _angle_between(_c_dir_s, _sfn) <= 30.0
                        if _bL >= 0.02:
                            if _is_octolinear_dir(_bdx, _bdy, tol_deg=0.8):
                                _bp = [(_acx, _acy), (tx_, ty_)]
                                _bg = _is_good_entry(_real_entry_dir(_bp))
                                if (not (orig_good and not _bg)) and _src_pad_entry_ok(_bp):
                                    cand_paths.append((0 if _bg else 1, 0, round(_da_src, 4), _bL, _bp))
                            elif _bL <= 2.2:
                                # Direct isolated center-to-center bridge fallback: 1 segment
                                # with degree-1 at both anchors creates ZERO interior joints
                                # (0 bends, 0 off-angle joints, 0 stubs). Ranked AFTER all
                                # octolinear candidates (ce=5) so octolinear always wins if legal.
                                _bp = [(_acx, _acy), (tx_, ty_)]
                                _bg = _is_good_entry(_real_entry_dir(_bp))
                                if (not (orig_good and not _bg)) and _src_pad_entry_ok(_bp):
                                    cand_paths.append((0 if _bg else 1, 5, round(_da_src, 4), _bL, _bp))
                        if _bL >= 0.02 and not _only_direct_c2c and _da_src > 0.015:
                            for _bi in _octolinear_intermediates((_acx, _acy), (tx_, ty_)):
                                if len(_bi) == 1:
                                    _bm = _bi[0]
                                    if _pt_outside_all_anchors(_bm[0], _bm[1]):
                                        _bl1 = math.hypot(_bm[0] - _acx, _bm[1] - _acy)
                                        _bl2 = math.hypot(tx_ - _bm[0], ty_ - _bm[1])
                                        if _bl1 >= 0.02 and _bl2 >= 0.02:
                                            _bp = [(_acx, _acy), _bm, (tx_, ty_)]
                                            _bg = _is_good_entry(_real_entry_dir(_bp))
                                            if not (orig_good and not _bg):
                                                cand_paths.append((0 if _bg else 1, 1, round(_pt_to_polyline_dist(_bm[0], _bm[1], orig_poly), 4), _bl1 + _bl2, _bp))
                            # Midpoint 2-elbow bridge A_center -> M1 -> M2 -> C
                            _badx, _bady = abs(_bdx), abs(_bdy)
                            if _badx > 0.015 and _bady > 0.015 and abs(_badx - _bady) > 0.02:
                                _bsx = 1.0 if _bdx >= 0.0 else -1.0
                                _bsy = 1.0 if _bdy >= 0.0 else -1.0
                                for _bf in (0.5, 0.35, 0.65):
                                    if _badx > _bady:
                                        _bst = _badx - _bady
                                        _bm1 = (_acx + _bsx * _bf * _bst, _acy)
                                        _bm2 = (_bm1[0] + _bsx * _bady, ty_)
                                    else:
                                        _bst = _bady - _badx
                                        _bm1 = (_acx, _acy + _bsy * _bf * _bst)
                                        _bm2 = (tx_, _bm1[1] + _bsy * _badx)
                                    if _pt_outside_all_anchors(_bm1[0], _bm1[1]) and _pt_outside_all_anchors(_bm2[0], _bm2[1]):
                                        _bl1 = math.hypot(_bm1[0] - _acx, _bm1[1] - _acy)
                                        _bl2 = math.hypot(_bm2[0] - _bm1[0], _bm2[1] - _bm1[1])
                                        _bl3 = math.hypot(tx_ - _bm2[0], ty_ - _bm2[1])
                                        if _bl1 >= 0.02 and _bl2 >= 0.02 and _bl3 >= 0.02:
                                            _bp = [(_acx, _acy), _bm1, _bm2, (tx_, ty_)]
                                            _bg = _is_good_entry(_real_entry_dir(_bp))
                                            if not (orig_good and not _bg):
                                                _bdev = max(_pt_to_polyline_dist(_bm1[0], _bm1[1], orig_poly),
                                                            _pt_to_polyline_dist(_bm2[0], _bm2[1], orig_poly))
                                                if _bdev <= max_allowed_dev:
                                                    cand_paths.append((0 if _bg else 1, 2, round(_bdev, 4), _bl1 + _bl2 + _bl3, _bp))

            if _collinear_only:
                cand_paths = [c for c in cand_paths if c[1] == 0]
            elif _coloc_vias_at_tgt or _coloc_pads_at_tgt:
                # For co-located overlapping via<->pad stubs, allow 0-bend, 1-bend,
                # or direct isolated 1-seg center-to-center (ce=5), skipping 2-elbow doglegs.
                cand_paths = [c for c in cand_paths if c[1] <= 1 or c[1] == 5]

            # Anti-hook preference (Wave 8D): penalize candidates with sharp >100 deg switchbacks
            def _has_sharp_hook(c_pts):
                for _hi in range(1, len(c_pts) - 1):
                    _vx1 = c_pts[_hi][0] - c_pts[_hi - 1][0]
                    _vy1 = c_pts[_hi][1] - c_pts[_hi - 1][1]
                    _vx2 = c_pts[_hi + 1][0] - c_pts[_hi][0]
                    _vy2 = c_pts[_hi + 1][1] - c_pts[_hi][1]
                    _l1h = math.hypot(_vx1, _vy1)
                    _l2h = math.hypot(_vx2, _vy2)
                    if _l1h > 1e-6 and _l2h > 1e-6:
                        _cos = (_vx1 * _vx2 + _vy1 * _vy2) / (_l1h * _l2h)
                        if _cos < -0.17:  # turn angle > ~100 deg (e.g. 135 deg hook)
                            return True
                return False

            cand_paths.sort(key=lambda c: (
                1 if _has_sharp_hook(c[4]) else 0,
                c[0], c[1], c[2], c[3]
            ))

            before_conn = None
            _clr_tiers = (False, True) if has_descended_clr else (False,)
            _attempt_found = False
            for _use_desc in _clr_tiers:
              for (_kind, _ce, _dev, _tot, pts) in cand_paths:
                if _bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline:
                    break
                nsegs = []
                ok = True
                for q in range(len(pts) - 1):
                    px0, py0 = pts[q]
                    px1, py1 = pts[q + 1]
                    if math.hypot(px1 - px0, py1 - py0) < 1e-4:
                        ok = False
                        break
                    if not clears(nid, px0, py0, px1, py1, layer, w, use_descended=_use_desc):
                        ok = False
                        break
                    nsegs.append(Segment(start_x=px0, start_y=py0,
                                         end_x=px1, end_y=py1,
                                         width=w, layer=layer, net_id=nid))
                if not ok or not nsegs:
                    continue
                _eff_anchor_A = pts[0]
                if (_collinear_only and len(nsegs) == 1
                        and math.hypot(_eff_anchor_A[0] - ax, _eff_anchor_A[1] - ay) <= 1e-6):
                    from pcb_modification import _seg_seg_min_dist as _bsr_bc_d
                    _bc_lost = False
                    _ns0 = nsegs[0]
                    for _bc in _body_contacts:
                        if _bsr_bc_d(_bc.start_x, _bc.start_y, _bc.end_x, _bc.end_y,
                                     _ns0.start_x, _ns0.start_y, _ns0.end_x, _ns0.end_y) > (_bc.width or w) / 2.0 + w / 2.0 - 1e-4:
                            _bc_lost = True
                            break
                    if _bc_lost:
                        continue
                    _tail_seg = Segment(start_x=x, start_y=y, end_x=tx_, end_y=ty_,
                                        width=w, layer=layer, net_id=nid)
                    if not _same_net_clean_segs([_tail_seg], other_layer_segs, (x, y), (tx_, ty_)):
                        continue
                else:
                    _check_other = ([s for s in other_layer_segs if id(s) not in _intra_tgt_segs]
                                    if _intra_tgt_segs else other_layer_segs)
                    if not _same_net_clean_segs(nsegs, _check_other, _eff_anchor_A, (tx_, ty_)):
                        continue
                    if _intra_tgt_segs:
                        # Clip candidate copper to the region strictly OUTSIDE tgt_pad/tgt_via and
                        # reject ANY positive-width capsule overlap with co-landing segments (Codex R1 P1 #11).
                        def _disk_inside_tgt(px_, py_, rad_):
                            if tgt_pad is not None:
                                for (ox_, oy_) in ((0.0, 0.0), (rad_, 0.0), (-rad_, 0.0), (0.0, rad_), (0.0, -rad_),
                                                   (rad_ * 0.7071, rad_ * 0.7071), (-rad_ * 0.7071, rad_ * 0.7071),
                                                   (rad_ * 0.7071, -rad_ * 0.7071), (-rad_ * 0.7071, -rad_ * 0.7071)):
                                    if point_to_pad_distance(px_ + ox_, py_ + oy_, tgt_pad) > 0.0:
                                        return False
                                return True
                            return math.hypot(px_ - tgt_via.x, py_ - tgt_via.y) + rad_ <= (tgt_via.size or 0.6) / 2.0

                        _co_bad = False
                        for _cs in nsegs:
                            _csw = (_cs.width or w) / 2.0
                            _cdx = _cs.end_x - _cs.start_x
                            _cdy = _cs.end_y - _cs.start_y
                            _clen = math.hypot(_cdx, _cdy)
                            if _clen < 1e-6:
                                continue
                            _n_sub = max(12, int(_clen / 0.025) + 1)
                            for _osg in other_layer_segs:
                                if id(_osg) not in _intra_tgt_segs:
                                    continue
                                _osw = (_osg.width or w) / 2.0
                                _r_ov_co = _csw + _osw
                                # Quick bbox reject
                                if _bsr_ss_min_d(_cs.start_x, _cs.start_y, _cs.end_x, _cs.end_y,
                                                 _osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y) >= _r_ov_co - 1e-5:
                                    continue
                                # If _cs and _osg share the exact target center vertex (tx_, ty_),
                                # they form a legal clean vertex at the pad/via center; reject only
                                # hairpin double-backs (<35 deg) or overlap away from the vertex collar.
                                _cs_at_C = (math.hypot(_cs.end_x - tx_, _cs.end_y - ty_) <= 0.02
                                            or math.hypot(_cs.start_x - tx_, _cs.start_y - ty_) <= 0.02)
                                _osg_at_C = (math.hypot(_osg.start_x - tx_, _osg.start_y - ty_) <= 0.02
                                             or math.hypot(_osg.end_x - tx_, _osg.end_y - ty_) <= 0.02)
                                if _cs_at_C and _osg_at_C:
                                    _co_x, _co_y = (_cs.start_x, _cs.start_y) if math.hypot(_cs.end_x - tx_, _cs.end_y - ty_) <= 0.02 else (_cs.end_x, _cs.end_y)
                                    _oo_x, _oo_y = (_osg.end_x, _osg.end_y) if math.hypot(_osg.start_x - tx_, _osg.start_y - ty_) <= 0.02 else (_osg.start_x, _osg.start_y)
                                    _lc1 = math.hypot(_co_x - tx_, _co_y - ty_)
                                    _lo1 = math.hypot(_oo_x - tx_, _oo_y - ty_)
                                    if _lc1 > 1e-6 and _lo1 > 1e-6:
                                        _cos_v = ((_co_x - tx_) * (_oo_x - tx_) + (_co_y - ty_) * (_oo_y - ty_)) / (_lc1 * _lo1)
                                        if _cos_v > 0.82:  # < ~35 deg hairpin overlap
                                            _co_bad = True
                                            break
                                    for _si in range(_n_sub + 1):
                                        _t = _si / float(_n_sub)
                                        _sx = _cs.start_x + _t * _cdx
                                        _sy = _cs.start_y + _t * _cdy
                                        if math.hypot(_sx - tx_, _sy - ty_) <= _r_ov_co + 0.02:
                                            continue
                                        if _pt_seg_dist(_sx, _sy, _osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y) < _r_ov_co - 1e-5:
                                            if not _disk_inside_tgt(_sx, _sy, _csw):
                                                _co_bad = True
                                                break
                                else:
                                    for _si in range(_n_sub + 1):
                                        _t = _si / float(_n_sub)
                                        _sx = _cs.start_x + _t * _cdx
                                        _sy = _cs.start_y + _t * _cdy
                                        if _pt_seg_dist(_sx, _sy, _osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y) < _r_ov_co - 1e-5:
                                            _in_c = (point_to_pad_distance(_sx, _sy, tgt_pad) <= 0.02
                                                     if tgt_pad is not None
                                                     else math.hypot(_sx - tgt_via.x, _sy - tgt_via.y) <= (tgt_via.size or 0.6) / 2.0 + 0.02)
                                            if not _in_c:
                                                _co_bad = True
                                                break
                                if _co_bad:
                                    break
                            if _co_bad:
                                break
                        if _co_bad:
                            continue
                # Swept-anchor cycle guard: never sweep across an unrelated same-net via/pad,
                # and preserve any existing endpoint-cap/barrel contact at anchor_A (Codex #4, #5).
                _sw_hit = False
                for _v in layer_vias_other:
                    _vr = (getattr(_v, 'size', 0.6) or 0.6) / 2.0
                    if id(_v) in _vias_at_A:
                        if _pt_seg_dist(_v.x, _v.y, nsegs[0].start_x, nsegs[0].start_y,
                                        nsegs[0].end_x, nsegs[0].end_y) > _vr + w / 2.0 - 1e-4:
                            _sw_hit = True
                            break
                        for ns in nsegs[1:]:
                            d_b = math.hypot(_v.x - ns.start_x, _v.y - ns.start_y)
                            d_ns = _pt_seg_dist(_v.x, _v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                            if d_ns < d_b and d_ns <= _vr + w / 2.0 + 0.025:
                                _sw_hit = True
                                break
                        if _sw_hit:
                            break
                    elif id(_v) in _vias_near_A_orig_d:
                        _orig_dv = _vias_near_A_orig_d[id(_v)]
                        if _pt_seg_dist(_v.x, _v.y, nsegs[0].start_x, nsegs[0].start_y,
                                        nsegs[0].end_x, nsegs[0].end_y) < _orig_dv - 1e-4:
                            _sw_hit = True
                            break
                        if any(_pt_seg_dist(_v.x, _v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                               <= _vr + w / 2.0 + 0.025 for ns in nsegs[1:]):
                            _sw_hit = True
                            break
                    elif id(_v) in _coloc_vias_at_tgt:
                        if any(_pt_seg_dist(_v.x, _v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                               <= _vr + w / 2.0 + 0.025 for ns in nsegs[:-1]):
                            _sw_hit = True
                            break
                    else:
                        if any(_pt_seg_dist(_v.x, _v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                               <= _vr + w / 2.0 + 0.025 for ns in nsegs):
                            _sw_hit = True
                            break
                if not _sw_hit and tgt_pad is not None:
                    if not any(_seg_pad_edge_dist_exact(ns, tgt_pad, copper_layers=cu_layers, fail_closed_contact=True)
                               <= (ns.width or w) * 0.5 - 1e-4 for ns in nsegs):
                        _sw_hit = True
                if not _sw_hit:
                    _ns_m = w / 2.0 + 0.026
                    _ns_x0 = min(min(ns.start_x, ns.end_x) for ns in nsegs) - _ns_m
                    _ns_x1 = max(max(ns.start_x, ns.end_x) for ns in nsegs) + _ns_m
                    _ns_y0 = min(min(ns.start_y, ns.end_y) for ns in nsegs) - _ns_m
                    _ns_y1 = max(max(ns.start_y, ns.end_y) for ns in nsegs) + _ns_m
                    for (_p, (pbx0, pby0, pbx1, pby1)) in layer_pads_other_bb:
                        _is_at_A = id(_p) in _pads_at_A
                        if not _is_at_A and (pbx1 < _ns_x0 or pbx0 > _ns_x1 or pby1 < _ns_y0 or pby0 > _ns_y1):
                            continue
                        if _is_at_A:
                            if _seg_pad_edge_dist_exact(nsegs[0], _p, copper_layers=cu_layers, fail_closed_contact=True) > w / 2.0 - 1e-4:
                                _sw_hit = True
                                break
                            for ns in nsegs[1:]:
                                d_b = point_to_pad_distance(ns.start_x, ns.start_y, _p)
                                d_ns = _seg_pad_edge_dist_exact(ns, _p)
                                if d_ns < d_b and d_ns <= w / 2.0 + 0.025:
                                    _sw_hit = True
                                    break
                            if _sw_hit:
                                break
                        elif id(_p) in _pads_near_A_orig_d:
                            _orig_dp = _pads_near_A_orig_d[id(_p)]
                            if _seg_pad_edge_dist_exact(nsegs[0], _p) < _orig_dp - 1e-4:
                                _sw_hit = True
                                break
                            if any(_seg_pad_edge_dist_exact(ns, _p) <= w / 2.0 + 0.025 for ns in nsegs[1:]):
                                _sw_hit = True
                                break
                        elif id(_p) in _coloc_pads_at_tgt:
                            if any(_seg_pad_edge_dist_exact(ns, _p) <= w / 2.0 + 0.025 for ns in nsegs[:-1]):
                                _sw_hit = True
                                break
                        else:
                            if any(_seg_pad_edge_dist_exact(ns, _p) <= w / 2.0 + 0.025 for ns in nsegs):
                                _sw_hit = True
                                break
                if not _sw_hit and _branches_at_A:
                    from pcb_modification import _seg_seg_min_dist as _bsr_ss_d
                    for _br in _branches_at_A:
                        _bw_h = (_br.width or w) / 2.0
                        if not any(_bsr_ss_d(_br.start_x, _br.start_y, _br.end_x, _br.end_y,
                                             ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                                   <= _bw_h + (ns.width or w) / 2.0 - 1e-4 for ns in nsegs):
                            _sw_hit = True
                            break
                if _sw_hit:
                    continue
                # Order pure boolean gates cheapest-first (exact same conjunction):
                # 1) Unnetted filled graphic hit count (O(1))
                if _increases_unnetted_graphic_hits(layer, rem_list, nsegs, eff_clr if _use_desc else nom_clr, nid=nid, net_clearances=(_nc_eff if _use_desc else _nc)):
                    continue
                # 2) Targeted via-support grade preservation (only checks vias touched by rem_list)
                if vias_nid:
                    if not _via_support_preserved_fast(
                            vias_nid, net_segs_cur, pads_nid, zones_nid, cu_layers, rem_list, nsegs):
                        continue
                trial_net_segs = [s for s in net_segs_cur if id(s) not in rem_local_ids] + nsegs
                # 3) Soft-joint non-increase (when strict_check=True)
                from kicad_parser import pour_zones as _bsr_pour_zones
                _do_strict = bool(strict_check and len(pads_nid) >= 2 and not _bsr_pour_zones(zones_nid))
                if _do_strict:
                    from pcb_modification import StrictRemovalModel, _soft_joint_pairs
                    _ro_set = frozenset(readonly_seg_ids) if readonly_seg_ids else frozenset()
                    before_soft_pairs = _ncache.get('soft')
                    if before_soft_pairs is None:
                        before_soft_pairs = _soft_joint_pairs(net_segs_cur, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {}))
                        _ncache['soft'] = before_soft_pairs
                    if _soft_joint_pairs(trial_net_segs, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {})) - before_soft_pairs:
                        continue
                if _bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline:
                    break
                # 4) Cycle count non-increase (exact spatial twin of check_cycles.net_cyclomatic)
                before_cyc = _ncache.get('cyc')
                if before_cyc is None:
                    before_cyc = _fast_net_cyclomatic(net_segs_cur, vias_nid, pads_nid)
                    _ncache['cyc'] = before_cyc
                after_cyc = _fast_net_cyclomatic(trial_net_segs, vias_nid, pads_nid)
                if after_cyc > before_cyc:
                    continue
                # 5) Per-net connectivity gate (exact local proof fast path, cnc() fallback)
                after_conn = None
                if not _local_splice_preserves_connectivity(
                        rem_list, nsegs, layer, other_layer_segs,
                        pads_nid, vias_nid, zones_nid, cu_layers,
                        pad_bbox_fn=_get_pad_bbox):
                    _bsr_base_pcb, _bsr_trial_pcb = _pour_trial_views(
                        pcb_data, nid, zones_nid, rem_local_ids, nsegs, _ncache,
                        need_base=(_ncache.get('conn') is None))
                    before_conn = _ncache.get('conn')
                    if before_conn is None:
                        before_conn = cnc(nid, net_segs_cur, vias_nid, pads_nid, zones_nid, pcb_data=_bsr_base_pcb)
                        _ncache['conn'] = before_conn
                    after_conn = cnc(nid, trial_net_segs, vias_nid, pads_nid, zones_nid, pcb_data=_bsr_trial_pcb)
                    bd = len(before_conn.get('disconnected_pads') or [])
                    ad = len(after_conn.get('disconnected_pads') or [])
                    bc = before_conn.get('num_components') or 1
                    ac = after_conn.get('num_components') or 1
                    if ad > bd or ac > bc or (before_conn.get('connected') and not after_conn.get('connected')):
                        continue
                # 6) Post-collapse strict contract gate (most expensive — run last)
                if _do_strict:
                    _wf = float(getattr(config, 'min_track_width', 0.0) or 0.0) if config else 0.0
                    _m_after = StrictRemovalModel(nid, trial_net_segs, vias_nid, pads_nid,
                                                  copper_layers=cu_layers,
                                                  readonly_ids=_ro_set,
                                                  web_floor=_wf)
                    if not _m_after.valid:
                        continue
                    _new_ids = {id(ns) for ns in nsegs}
                    _new_idxs = [idx_s for idx_s, s_t in enumerate(trial_net_segs) if id(s_t) in _new_ids]
                    if any(_m_after.trial(frozenset(), frozenset(), (idx_s,))[0] for idx_s in _new_idxs):
                        continue
                    before_strict_n = _ncache.get('strict_n')
                    if before_strict_n is None:
                        _m_before = StrictRemovalModel(nid, net_segs_cur, vias_nid, pads_nid,
                                                       copper_layers=cu_layers,
                                                       readonly_ids=_ro_set,
                                                       web_floor=_wf)
                        if not _m_before.valid:
                            continue
                        before_strict_n = len(_m_before.greedy()[0])
                        _ncache['strict_n'] = before_strict_n
                    if len(_m_after.greedy()[0]) > before_strict_n:
                        continue
                _att_key = (1 if _has_sharp_hook(pts) else 0, _kind, len(nsegs) - len(rem_list), len(nsegs), round(_dev, 4))
                if _best_attempt_key is None or _att_key < _best_attempt_key:
                    chosen_rem = rem_list
                    chosen_add = nsegs
                    _chosen_after_cyc = after_cyc
                    _chosen_after_conn = after_conn
                    _best_attempt_key = _att_key
                _attempt_found = True
                break
              if _attempt_found:
                  break

            if _best_attempt_key is not None and _best_attempt_key[0] == 0 and _best_attempt_key[1] == 0 and _best_attempt_key[2] <= 0:
                break

        # Phase 1b: Local tail-split re-embed for longer segments (L >= 0.35mm).
        # When full-leg F -> C re-embedding failed (foreign clearance along a long
        # trunk, mid-span via/pad/T-branch contact on F -> P_split, or same-net
        # clutter near F), keep the trunk prefix F -> P_split strictly unchanged
        # and re-embed ONLY the short final approach P_split -> (B ->) C into the
        # target pad/via center.
        _ts_tiny_octo = (
            math.hypot(x - tx_, y - ty_) <= 0.035
            and _is_octolinear_dir(tx_ - fx, ty_ - fy, tol_deg=0.8)
        )
        _ts_has_mid_via = False
        _ts_mid_via_ds = []
        if _o_len >= 0.35 and not _is_prot(o):
            _ts_ux0 = (x - fx) / _o_len
            _ts_uy0 = (y - fy) / _o_len
            for _ov in layer_vias_other:
                if id(_ov) in _coloc_vias_at_tgt:
                    continue
                _vr = (getattr(_ov, 'size', 0.6) or 0.6) / 2.0
                if _pt_seg_dist(_ov.x, _ov.y, fx, fy, x, y) <= _vr + w / 2.0 + 0.025:
                    _ts_has_mid_via = True
                    _dv = (x - _ov.x) * _ts_ux0 + (y - _ov.y) * _ts_uy0
                    if 0.04 <= _dv <= _o_len - 0.05:
                        _ts_mid_via_ds.append(_dv)
        if (not conservative and chosen_rem is None and _wiggle_seg is None and _o_len >= 0.35
                and not _is_prot(o) and _pt_outside_tgt(fx, fy)
                and (not _ts_tiny_octo or _ts_has_mid_via)):
            _ts_ux = (x - fx) / _o_len
            _ts_uy = (y - fy) / _o_len
            _ts_tgt_unmodeled = (
                tgt_pad is not None
                and _pad_is_flashed_on_layer(tgt_pad)
                and (bool(getattr(tgt_pad, 'geometry_approximations', None))
                     or (getattr(tgt_pad, 'shape', '') in ('custom', 'trapezoid')
                         and not _bsr_pcp_lyr(tgt_pad, layer=layer)))
            )
            def _pt_outside_tgt_env(px_, py_):
                # Strictly outside layer-exact target copper by w/2 + 0.02 so neither P_split nor
                # an intermediate elbow overlaps target copper (prevents StrictRemovalModel
                # from later stripping the final leg into a dangling stub). Fail-closed on
                # approximated/unmodeled custom pads.
                if tgt_pad is not None:
                    if _ts_tgt_unmodeled:
                        return False
                    return _pt_pad_dist_on_layer(px_, py_, tgt_pad) > w * 0.5 + 0.02
                return math.hypot(px_ - tgt_via.x, py_ - tgt_via.y) > (tgt_via.size or 0.6) * 0.5 + w * 0.5 + 0.02

            # Exact distance along o from E back to first point strictly outside tgt copper envelope
            _d_exit = 0.0
            while _d_exit < _o_len - 0.05:
                if _pt_outside_tgt_env(x - _ts_ux * _d_exit, y - _ts_uy * _d_exit):
                    break
                _d_exit += 0.04
            # Build candidate split distances (back from E toward F)
            _ts_backs = []
            # 0) Mid-span via projection (allows clean 0-bend/1-bend exit from via)
            for _dv in _ts_mid_via_ds:
                if _dv >= _d_exit + 0.04:
                    _ts_backs.append(_dv)
            # 1) Exact 45-deg / perpendicular intercept on o's line with C=(tx_,ty_)
            _ts_proj = (tx_ - fx) * _ts_ux + (ty_ - fy) * _ts_uy
            _ts_perp = abs((tx_ - fx) * (-_ts_uy) + (ty_ - fy) * _ts_ux)
            if _ts_perp > 0.015:
                for _d_int in (_o_len - (_ts_proj - _ts_perp),
                               _o_len - (_ts_proj - _ts_perp - 0.15),
                               _o_len - (_ts_proj - _ts_perp - 0.35)):
                    if max(0.04, _d_exit) <= _d_int <= _o_len - 0.05:
                        _ts_backs.append(_d_int)
            # 2) Standoffs measured from exact _d_exit outside tgt copper along o
            for _off in (0.04, 0.12, 0.24, 0.42, 0.70, 1.05):
                _db = _d_exit + _off
                if 0.04 <= _db <= _o_len - 0.05:
                    _ts_backs.append(_db)
            # Deduplicate close split distances
            _ts_backs_u = []
            for _db in _ts_backs:
                if not any(abs(_db - _u) < 0.03 for _u in _ts_backs_u):
                    _ts_backs_u.append(_db)

            _ts_other_ls = [s for s in layer_segs_cur if id(s) != id(o)]
            _ts_is_ncp = (tgt_pad is not None and getattr(tgt_pad, 'shape', '') != 'circle')
            _ts_is_sq = (
                _ts_is_ncp
                and min(tgt_pad.size_x, tgt_pad.size_y) > 0
                and max(tgt_pad.size_x, tgt_pad.size_y) < 1.2 * min(tgt_pad.size_x, tgt_pad.size_y)
            )
            _ts_la, _ts_fn = _pad_entry_angles(tgt_pad) if _ts_is_ncp else (0.0, 90.0)
            def _ts_good_entry(ang_deg):
                if not _ts_is_ncp or _ts_is_sq:
                    return True
                return _angle_between(ang_deg, _ts_fn) <= 30.0
            def _ts_real_dir(poly_pts):
                best_l = -1.0
                best_a = _ts_fn
                for idx_p in range(len(poly_pts) - 1, 0, -1):
                    p_in = poly_pts[idx_p]
                    p_out = poly_pts[idx_p - 1]
                    ll = math.hypot(p_out[0] - p_in[0], p_out[1] - p_in[1])
                    if ll >= 0.30:
                        return math.degrees(math.atan2(p_out[1] - p_in[1], p_out[0] - p_in[0])) % 180.0
                    if ll > best_l:
                        best_l = ll
                        if ll > 1e-9:
                            best_a = math.degrees(math.atan2(p_out[1] - p_in[1], p_out[0] - p_in[0])) % 180.0
                return best_a
            _ts_orig_good = _ts_good_entry(_ts_real_dir([(fx, fy), (x, y)]))
            _ts_max_dev = max(0.8, (max(tgt_pad.size_x, tgt_pad.size_y) if tgt_pad is not None else tgt_via.size) + 0.35)
            _ts_rem_ids = {id(o)}
            _ts_clr_tiers = (False, True) if has_descended_clr else (False,)
            _ts_do_strict = bool(strict_check and len(pads_nid) >= 2 and not _bsr_pour_zones(zones_nid))
            _ts_ro_set = frozenset(readonly_seg_ids) if readonly_seg_ids else frozenset()

            def _ts_in_tgt(px_, py_):
                if tgt_pad is not None:
                    return _pt_pad_dist_on_layer(px_, py_, tgt_pad) <= 0.02
                return math.hypot(px_ - tgt_via.x, py_ - tgt_via.y) <= (tgt_via.size or 0.6) / 2.0 + 0.02

            def _ts_disk_in_tgt(px_, py_, rad_):
                if tgt_pad is not None:
                    for (ox_, oy_) in ((0.0, 0.0), (rad_, 0.0), (-rad_, 0.0), (0.0, rad_), (0.0, -rad_),
                                       (rad_ * 0.7071, rad_ * 0.7071), (-rad_ * 0.7071, rad_ * 0.7071),
                                       (rad_ * 0.7071, -rad_ * 0.7071), (-rad_ * 0.7071, -rad_ * 0.7071)):
                        if _pt_pad_dist_on_layer(px_ + ox_, py_ + oy_, tgt_pad) > 0.0:
                            return False
                    return True
                return math.hypot(px_ - tgt_via.x, py_ - tgt_via.y) + rad_ <= (tgt_via.size or 0.6) / 2.0

            _ts_found = False
            for _db in _ts_backs_u:
                if _bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline:
                    break
                psx = x - _ts_ux * _db
                psy = y - _ts_uy * _db
                if not _pt_outside_tgt_env(psx, psy) or not _pt_outside_all_anchors(psx, psy):
                    continue
                _ts_prefix = Segment(start_x=fx, start_y=fy, end_x=psx, end_y=psy,
                                     width=w, layer=layer, net_id=nid)
                _ts_tail_orig = Segment(start_x=psx, start_y=psy, end_x=x, end_y=y,
                                        width=w, layer=layer, net_id=nid)
                # Verify NO unrelated via, pad, or external track contacts the removed tail [P_split .. E]
                # (contacts strictly on the preserved prefix [F .. P_split] stay untouched!).
                _tail_blocked = False
                for _ov in layer_vias_other:
                    if id(_ov) in _coloc_vias_at_tgt:
                        continue
                    _vr = (getattr(_ov, 'size', 0.6) or 0.6) / 2.0
                    if _pt_seg_dist(_ov.x, _ov.y, psx, psy, x, y) <= _vr + w / 2.0 + 0.025:
                        # Exempt only if contact is strictly on the preserved prefix [F .. P_split]
                        if _pt_seg_dist(_ov.x, _ov.y, fx, fy, psx, psy) > _vr + w / 2.0 - 1e-4:
                            _tail_blocked = True
                            break
                        if math.hypot(_ov.x - psx, _ov.y - psy) <= _vr + w / 2.0 + 0.025:
                            _tail_blocked = True
                            break
                if _tail_blocked:
                    continue
                _tx0 = min(psx, x) - w * 0.5 - 0.03
                _tx1 = max(psx, x) + w * 0.5 + 0.03
                _ty0 = min(psy, y) - w * 0.5 - 0.03
                _ty1 = max(psy, y) + w * 0.5 + 0.03
                for (_op, (pbx0, pby0, pbx1, pby1)) in layer_pads_other_bb:
                    if id(_op) in _coloc_pads_at_tgt:
                        continue
                    if pbx1 < _tx0 or pbx0 > _tx1 or pby1 < _ty0 or pby0 > _ty1:
                        continue
                    if _seg_pad_edge_dist_exact(_ts_tail_orig, _op, copper_layers=cu_layers) <= w / 2.0 + 0.025:
                        _tail_blocked = True
                        break
                if _tail_blocked:
                    continue
                _ts_intra_ids = set()
                for _osg in _ts_other_ls:
                    _owh = (_osg.width or w) / 2.0
                    _ox0 = _osg.start_x if _osg.start_x < _osg.end_x else _osg.end_x
                    _ox1 = _osg.end_x if _osg.start_x < _osg.end_x else _osg.start_x
                    _oy0 = _osg.start_y if _osg.start_y < _osg.end_y else _osg.end_y
                    _oy1 = _osg.end_y if _osg.start_y < _osg.end_y else _osg.start_y
                    if _ox1 + _owh < _tx0 or _ox0 - _owh > _tx1 or _oy1 + _owh < _ty0 or _oy0 - _owh > _ty1:
                        continue
                    _d_ot, _po, _pt = _bsr_seg_closest(_osg, _ts_tail_orig)
                    if _d_ot <= _owh + w / 2.0 - 1e-4:
                        if _ts_in_tgt(_po[0], _po[1]) and _ts_in_tgt(_pt[0], _pt[1]):
                            _ts_intra_ids.add(id(_osg))
                        else:
                            _tail_blocked = True
                            break
                if _tail_blocked:
                    continue

                # Build clean octolinear tail candidates P_split -> (B ->) C
                _ts_cands = []
                _tdx = tx_ - psx
                _tdy = ty_ - psy
                _tL = math.hypot(_tdx, _tdy)
                if _tL >= 0.02 and _is_octolinear_dir(_tdx, _tdy, tol_deg=0.8):
                    _tp = [(psx, psy), (tx_, ty_)]
                    _tg = _ts_good_entry(_ts_real_dir([(fx, fy), (psx, psy), (tx_, ty_)]))
                    if not (_ts_orig_good and not _tg):
                        _ts_cands.append((0 if _tg else 1, 0, _tL, _tp))
                _t_elbows = [it[0] for it in _octolinear_intermediates((psx, psy), (tx_, ty_)) if len(it) == 1]
                if tgt_pad is not None:
                    _t_elbows.append((psx, ty_))
                    _t_elbows.append((tx_, psy))
                _t_seen = set()
                for (bx, by) in _t_elbows:
                    bk = (round(bx, 4), round(by, 4))
                    if bk in _t_seen:
                        continue
                    _t_seen.add(bk)
                    if not _pt_outside_tgt_env(bx, by) or not _pt_outside_all_anchors(bx, by):
                        continue
                    _l1 = math.hypot(bx - psx, by - psy)
                    _l2 = math.hypot(tx_ - bx, ty_ - by)
                    if _l1 < 0.05 or _l2 < 0.05:
                        continue
                    if not (_is_octolinear_dir(bx - psx, by - psy, tol_deg=0.8)
                            and _is_octolinear_dir(tx_ - bx, ty_ - by, tol_deg=0.8)):
                        continue
                    if _pt_to_polyline_dist(bx, by, [(psx, psy), (x, y)]) > _ts_max_dev:
                        continue
                    _tp = [(psx, psy), (bx, by), (tx_, ty_)]
                    _tg = _ts_good_entry(_ts_real_dir([(fx, fy), (psx, psy), (bx, by), (tx_, ty_)]))
                    if _ts_orig_good and not _tg:
                        continue
                    _ts_cands.append((0 if _tg else 1, 1, _l1 + _l2, _tp))
                if not _ts_cands:
                    continue
                # Prefer clean face-normal pad entry (c[0]) first, then fewer bends (c[1]), then length
                _ts_cands.sort(key=lambda c: (c[0], c[1], c[2]))
                _ts_check_other = ([s for s in _ts_other_ls if id(s) not in _ts_intra_ids]
                                   if _ts_intra_ids else _ts_other_ls)

                for _use_desc in _ts_clr_tiers:
                    if not clears(nid, fx, fy, psx, psy, layer, w, use_descended=_use_desc):
                        continue
                    for (_tk, _tb, _tlen, _tpts) in _ts_cands:
                        _tail_segs = []
                        _t_ok = True
                        # Reject sharp >100 deg hooks at P_split or interior elbow
                        _full_pts = [(fx, fy)] + _tpts
                        for _hi in range(1, len(_full_pts) - 1):
                            _vx1 = _full_pts[_hi][0] - _full_pts[_hi - 1][0]
                            _vy1 = _full_pts[_hi][1] - _full_pts[_hi - 1][1]
                            _vx2 = _full_pts[_hi + 1][0] - _full_pts[_hi][0]
                            _vy2 = _full_pts[_hi + 1][1] - _full_pts[_hi][1]
                            _lh1 = math.hypot(_vx1, _vy1)
                            _lh2 = math.hypot(_vx2, _vy2)
                            if _lh1 > 1e-6 and _lh2 > 1e-6 and (_vx1 * _vx2 + _vy1 * _vy2) / (_lh1 * _lh2) < -0.17:
                                _t_ok = False
                                break
                        if not _t_ok:
                            continue
                        for _qi in range(len(_tpts) - 1):
                            _px0, _py0 = _tpts[_qi]
                            _px1, _py1 = _tpts[_qi + 1]
                            if math.hypot(_px1 - _px0, _py1 - _py0) < 1e-4:
                                _t_ok = False
                                break
                            if not clears(nid, _px0, _py0, _px1, _py1, layer, w, use_descended=_use_desc):
                                _t_ok = False
                                break
                            _tail_segs.append(Segment(start_x=_px0, start_y=_py0,
                                                      end_x=_px1, end_y=_py1,
                                                      width=w, layer=layer, net_id=nid))
                        if not _t_ok or not _tail_segs:
                            continue
                        if not _same_net_clean_segs(_tail_segs, _ts_check_other, (psx, psy), (tx_, ty_)):
                            continue
                        # Verify intra-target co-landing non-overlap strictly outside tgt
                        if _ts_intra_ids:
                            _co_bad = False
                            for _cs in _tail_segs:
                                _csw = (_cs.width or w) / 2.0
                                _clen = math.hypot(_cs.end_x - _cs.start_x, _cs.end_y - _cs.start_y)
                                if _clen < 1e-6:
                                    continue
                                _n_sub = max(12, int(_clen / 0.025) + 1)
                                for _osg in _ts_other_ls:
                                    if id(_osg) not in _ts_intra_ids:
                                        continue
                                    _osw = (_osg.width or w) / 2.0
                                    for _si in range(_n_sub + 1):
                                        _ft = _si / float(_n_sub)
                                        _spx = _cs.start_x + _ft * (_cs.end_x - _cs.start_x)
                                        _spy = _cs.start_y + _ft * (_cs.end_y - _cs.start_y)
                                        if _ts_disk_in_tgt(_spx, _spy, _csw):
                                            continue
                                        if _pt_seg_dist(_spx, _spy, _osg.start_x, _osg.start_y,
                                                        _osg.end_x, _osg.end_y) <= _csw + _osw + 0.01:
                                            _co_bad = True
                                            break
                                    if _co_bad:
                                        break
                                if _co_bad:
                                    break
                            if _co_bad:
                                continue
                        # Verify tail_segs do not sweep unrelated same-net vias/pads and reach tgt_pad
                        _ts_sw = False
                        for _ov in layer_vias_other:
                            _vr = (getattr(_ov, 'size', 0.6) or 0.6) / 2.0
                            if id(_ov) in _coloc_vias_at_tgt:
                                if any(_pt_seg_dist(_ov.x, _ov.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y) <= _vr + w / 2.0 + 0.025 for ns in _tail_segs[:-1]):
                                    _ts_sw = True; break
                            else:
                                if any(_pt_seg_dist(_ov.x, _ov.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y) <= _vr + w / 2.0 + 0.025 for ns in _tail_segs):
                                    _ts_sw = True; break
                        if not _ts_sw and tgt_pad is not None:
                            if not any(_seg_pad_edge_dist_exact(ns, tgt_pad, copper_layers=cu_layers, fail_closed_contact=True) <= w * 0.5 - 1e-4 for ns in _tail_segs):
                                _ts_sw = True
                        if not _ts_sw:
                            for (_op, (pbx0, pby0, pbx1, pby1)) in layer_pads_other_bb:
                                _chks = _tail_segs[:-1] if id(_op) in _coloc_pads_at_tgt else _tail_segs
                                if any(_seg_pad_edge_dist_exact(ns, _op, copper_layers=cu_layers) <= w / 2.0 + 0.025 for ns in _chks):
                                    _ts_sw = True; break
                        if _ts_sw:
                            continue
                        _full_nsegs = [_ts_prefix] + _tail_segs
                        if _increases_unnetted_graphic_hits(layer, [o], _full_nsegs, eff_clr if _use_desc else nom_clr, nid=nid, net_clearances=(_nc_eff if _use_desc else _nc)):
                            continue
                        if vias_nid and not _via_support_preserved_fast(
                                vias_nid, net_segs_cur, pads_nid, zones_nid, cu_layers, [o], _full_nsegs):
                            continue
                        _trial_ts = [s for s in net_segs_cur if id(s) != id(o)] + _full_nsegs
                        if _ts_do_strict:
                            _bs_p = _ncache.get('soft')
                            if _bs_p is None:
                                _bs_p = _bsr_soft_joint_pairs(net_segs_cur, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {}))
                                _ncache['soft'] = _bs_p
                            if _bsr_soft_joint_pairs(_trial_ts, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {})) - _bs_p:
                                continue
                        _b_cyc = _ncache.get('cyc')
                        if _b_cyc is None:
                            _b_cyc = _fast_net_cyclomatic(net_segs_cur, vias_nid, pads_nid)
                            _ncache['cyc'] = _b_cyc
                        _a_cyc = _fast_net_cyclomatic(_trial_ts, vias_nid, pads_nid)
                        if _a_cyc > _b_cyc:
                            continue
                        _a_conn = None
                        if not _local_splice_preserves_connectivity(
                                [o], _full_nsegs, layer, _ts_other_ls,
                                pads_nid, vias_nid, zones_nid, cu_layers,
                                pad_bbox_fn=_get_pad_bbox):
                            _ts_bp, _ts_tp = _pour_trial_views(
                                pcb_data, nid, zones_nid, _ts_rem_ids, _full_nsegs, _ncache,
                                need_base=(_ncache.get('conn') is None))
                            _bc_ts = _ncache.get('conn')
                            if _bc_ts is None:
                                _bc_ts = cnc(nid, net_segs_cur, vias_nid, pads_nid, zones_nid, pcb_data=_ts_bp)
                                _ncache['conn'] = _bc_ts
                            _a_conn = cnc(nid, _trial_ts, vias_nid, pads_nid, zones_nid, pcb_data=_ts_tp)
                            if (len(_a_conn.get('disconnected_pads') or []) > len(_bc_ts.get('disconnected_pads') or [])
                                    or (_a_conn.get('num_components') or 1) > (_bc_ts.get('num_components') or 1)
                                    or (_bc_ts.get('connected') and not _a_conn.get('connected'))):
                                continue
                        if _ts_do_strict:
                            _wf = float(getattr(config, 'min_track_width', 0.0) or 0.0) if config else 0.0
                            _ma = _BSRStrictModel(nid, _trial_ts, vias_nid, pads_nid,
                                                  copper_layers=cu_layers, readonly_ids=_ts_ro_set, web_floor=_wf)
                            if not _ma.valid:
                                continue
                            _nids = {id(ns) for ns in _full_nsegs}
                            _nidxs = [ii for ii, st in enumerate(_trial_ts) if id(st) in _nids]
                            if any(_ma.trial(frozenset(), frozenset(), (ii,))[0] for ii in _nidxs):
                                continue
                            _bsn = _ncache.get('strict_n')
                            if _bsn is None:
                                _mb = _BSRStrictModel(nid, net_segs_cur, vias_nid, pads_nid,
                                                      copper_layers=cu_layers, readonly_ids=_ts_ro_set, web_floor=_wf)
                                if not _mb.valid:
                                    continue
                                _bsn = len(_mb.greedy()[0])
                                _ncache['strict_n'] = _bsn
                            if len(_ma.greedy()[0]) > _bsn:
                                continue
                        chosen_rem = [o]
                        chosen_add = _full_nsegs
                        _chosen_after_cyc = _a_cyc
                        _chosen_after_conn = _a_conn
                        _ts_found = True
                        break
                    if _ts_found:
                        break
                if _ts_found:
                    break

        # Fallback: pure in-pad/in-via dead-end spur strictly contained inside tgt_pad/tgt_via
        # (Codex R1 P1 #4, #5, P2 #2). Never detach any touching external/readonly segment!
        _coloc_vias_list = ([v for v in layer_vias_other if id(v) in _coloc_vias_at_tgt]
                            if _coloc_vias_at_tgt else ())
        _coloc_pads_list = ([p for p in layer_pads_other if id(p) in _coloc_pads_at_tgt]
                            if _coloc_pads_at_tgt else ())

        # Codex Blocker 1 & 2: EXACT analytical Minkowski-erosion containment proof.
        # Every candidate shape is a verified convex flashed copper shape on `layer`
        # (via disk or circle/oval/rect/roundrect pad with no custom/trapezoid polys).
        # A segment capsule seg(P0, P1) (+) Disk(r) is provably contained in:
        #   - single convex A  iff Disk(P0, r) c A and Disk(P1, r) c A; OR
        #   - convex union A u B iff exists M on seg(P0, P1) with
        #     Disk(P0, r) c A, Disk(M, r) c A, Disk(M, r) c B, Disk(P1, r) c B.
        # Because both sub-capsules lie wholly in their respective convex shapes,
        # zero copper can ever exit A u B (concave-pinch spurs are provably rejected).
        from check_drc import point_to_rect_distance as _bsr_p2rect, _into_pad_frame as _bsr_into_pf

        def _disk_in_convex_pad_exact(px_, py_, rad_, p_obj):
            if getattr(p_obj, 'pad_type', '') == 'np_thru_hole':
                return False
            if not _pad_is_flashed_on_layer(p_obj):
                return False
            if getattr(p_obj, 'geometry_approximations', None):
                return False
            if _bsr_pcp_lyr(p_obj, layer=layer):
                return False
            _shp = getattr(p_obj, 'shape', '')
            if _shp not in ('circle', 'oval', 'rect', 'roundrect'):
                return False
            _sx = float(getattr(p_obj, 'size_x', 0.0) or 0.0)
            _sy = float(getattr(p_obj, 'size_y', 0.0) or 0.0)
            _hx_e = _sx * 0.5 - rad_
            _hy_e = _sy * 0.5 - rad_
            if _hx_e < 0.0 or _hy_e < 0.0:
                return False
            if _shp in ('circle', 'oval'):
                _cr = min(_sx, _sy) * 0.5
            elif _shp == 'roundrect':
                _cr = float(getattr(p_obj, 'roundrect_rratio', 0.25) or 0.0) * min(_sx, _sy)
            else:
                _cr = 0.0
            _cr_e = max(0.0, _cr - rad_)
            _lx, _ly = px_, py_
            _rr = getattr(p_obj, 'rect_rotation', 0.0) or 0.0
            if _rr:
                _rad_r = math.radians(_rr)
                _lx, _ly = _bsr_into_pf(px_, py_, p_obj, math.cos(_rad_r), math.sin(_rad_r))
            return _bsr_p2rect(_lx, _ly, p_obj.global_x, p_obj.global_y, _hx_e, _hy_e, _cr_e) <= 0.0

        def _disk_in_via_exact(px_, py_, rad_, v_obj):
            return math.hypot(px_ - v_obj.x, py_ - v_obj.y) + rad_ <= (getattr(v_obj, 'size', 0.6) or 0.6) * 0.5

        def _seg_capsule_provably_buried():
            _r_cap = w * 0.5
            _shapes = []
            if tgt_pad is not None:
                _shapes.append(('P', tgt_pad))
            elif tgt_via is not None:
                _shapes.append(('V', tgt_via))
            for _cv in _coloc_vias_list:
                _shapes.append(('V', _cv))
            for _cp in _coloc_pads_list:
                _shapes.append(('P', _cp))

            def _in_s(sh, qx_, qy_):
                if sh[0] == 'V':
                    return _disk_in_via_exact(qx_, qy_, _r_cap, sh[1])
                return _disk_in_convex_pad_exact(qx_, qy_, _r_cap, sh[1])

            _s0 = [sh for sh in _shapes if _in_s(sh, x, y)]
            if not _s0:
                return False
            _s1 = [sh for sh in _shapes if _in_s(sh, fx, fy)]
            if not _s1:
                return False
            # 1. Single convex shape contains both endpoints => entire capsule inside it
            _s0_ids = {id(sh[1]) for sh in _s0}
            if any(id(sh[1]) in _s0_ids for sh in _s1):
                return True
            # 2. Exact two-convex-shape split proof: find M on seg(P0, P1) with Disk(M, r) c A n B
            for _t_sp in (0.5, 0.25, 0.75, 0.125, 0.375, 0.625, 0.875):
                _mx = x + _t_sp * (fx - x)
                _my = y + _t_sp * (fy - y)
                if any(_in_s(sh, _mx, _my) for sh in _s0) and any(_in_s(sh, _mx, _my) for sh in _s1):
                    return True
            return False

        if (chosen_rem is None and _wiggle_seg is None
                and _seg_capsule_provably_buried()):
            _spur_rem = [o]
            _spur_rem_ids = {id(o)}
            _spur_ok = True
            # Verify every same-layer segment physically touching `o` ALSO physically touches
            # tgt_pad/tgt_via (or its overlapping co-located anchor) directly.
            for _osg in layer_segs_cur:
                if _osg is o:
                    continue
                _owh = (_osg.width or w) / 2.0
                if _bsr_ss_min_d(_osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y,
                                 o.start_x, o.start_y, o.end_x, o.end_y) <= _owh + w / 2.0 + 0.01:
                    _osg_touches_tgt = False
                    if tgt_pad is not None:
                        if _seg_pad_edge_dist_exact(_osg, tgt_pad, copper_layers=cu_layers, fail_closed_contact=True) <= _owh - 1e-4:
                            _osg_touches_tgt = True
                    else:
                        if _pt_seg_dist(tgt_via.x, tgt_via.y,
                                        _osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y) <= (tgt_via.size or 0.6) / 2.0 + _owh - 1e-4:
                            _osg_touches_tgt = True
                    if not _osg_touches_tgt:
                        for _cv in _coloc_vias_list:
                            if _pt_seg_dist(_cv.x, _cv.y,
                                            _osg.start_x, _osg.start_y, _osg.end_x, _osg.end_y) <= (getattr(_cv, 'size', 0.6) or 0.6) / 2.0 + _owh - 1e-4:
                                _osg_touches_tgt = True
                                break
                    if not _osg_touches_tgt:
                        for _cp in _coloc_pads_list:
                            if _seg_pad_edge_dist_exact(_osg, _cp, copper_layers=cu_layers, fail_closed_contact=True) <= _owh - 1e-4:
                                _osg_touches_tgt = True
                                break
                    if not _osg_touches_tgt:
                        _spur_ok = False
                        break
            if _spur_ok and vias_nid:
                _spur_rem_list = [s for s in net_segs_cur if id(s) in _spur_rem_ids]
                if not _via_support_preserved_fast(
                        vias_nid, net_segs_cur, pads_nid, zones_nid, cu_layers, _spur_rem_list, ()):
                    _spur_ok = False
            if _spur_ok:
                _trial_sp = [s for s in net_segs_cur if id(s) not in _spur_rem_ids]
                _has_pour_sp = bool(_bsr_pour_zones(zones_nid or ()))
                _before_soft_sp = _ncache.get('soft')
                if _before_soft_sp is None:
                    _before_soft_sp = _bsr_soft_joint_pairs(net_segs_cur, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {}))
                    _ncache['soft'] = _before_soft_sp
                if _bsr_soft_joint_pairs(_trial_sp, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {})) - _before_soft_sp:
                    _spur_ok = False
                if _spur_ok and not _has_pour_sp:
                    _before_cyc_sp = _ncache.get('rank')
                    if _before_cyc_sp is None:
                        _before_cyc_sp = _net_cycle_rank(net_segs_cur, vias_nid, pads_nid, copper_layers=cu_layers)
                        _ncache['rank'] = _before_cyc_sp
                    if _net_cycle_rank(_trial_sp, vias_nid, pads_nid, copper_layers=cu_layers) > _before_cyc_sp:
                        _spur_ok = False
                if _spur_ok:
                    # Check BOTH pad components and strict-fragment copper components
                    _sp_base_pcb, _sp_trial_pcb = _pour_trial_views(
                        pcb_data, nid, zones_nid, _spur_rem_ids, (), _ncache,
                        need_base=(_ncache.get('conn_sf') is None))
                    _bc_sp = _ncache.get('conn_sf')
                    if _bc_sp is None:
                        _bc_sp = cnc(nid, net_segs_cur, vias_nid, pads_nid, zones_nid,
                                     pcb_data=_sp_base_pcb, strict_fragments=True)
                        _ncache['conn_sf'] = _bc_sp
                    _ac_sp = cnc(nid, _trial_sp, vias_nid, pads_nid, zones_nid,
                                 pcb_data=_sp_trial_pcb, strict_fragments=True)
                    if (len(_ac_sp.get('disconnected_pads') or []) > len(_bc_sp.get('disconnected_pads') or [])
                            or (_ac_sp.get('num_components') or 1) > (_bc_sp.get('num_components') or 1)
                            or (_bc_sp.get('connected') and not _ac_sp.get('connected'))):
                        _spur_ok = False
                if _spur_ok and strict_check and len(pads_nid) >= 2 and not _has_pour_sp:
                    _wf_sp = float(getattr(config, 'min_track_width', 0.0) or 0.0) if config else 0.0
                    _mb_sp = _BSRStrictModel(nid, net_segs_cur, vias_nid, pads_nid,
                                             copper_layers=cu_layers,
                                             readonly_ids=_ro_set_p1, web_floor=_wf_sp)
                    _o_idx = next((ii for ii, ss in enumerate(net_segs_cur) if ss is o), None)
                    if not _mb_sp.valid or _o_idx is None or not _mb_sp.trial(frozenset(), frozenset(), (_o_idx,))[0]:
                        _spur_ok = False
            if _spur_ok:
                chosen_rem = _spur_rem
                chosen_add = []

        if chosen_rem is not None and chosen_add is not None:
            # Skip geometric no-op commits (already at optimal geometry — never churn or degrade!)
            if len(chosen_add) == len(chosen_rem):
                _old_sig = sorted((min((round(s.start_x, 4), round(s.start_y, 4)), (round(s.end_x, 4), round(s.end_y, 4))),
                                   max((round(s.start_x, 4), round(s.start_y, 4)), (round(s.end_x, 4), round(s.end_y, 4))),
                                   round(s.width or 0.0, 4)) for s in chosen_rem)
                _new_sig = sorted((min((round(s.start_x, 4), round(s.start_y, 4)), (round(s.end_x, 4), round(s.end_y, 4))),
                                   max((round(s.start_x, 4), round(s.start_y, 4)), (round(s.end_x, 4), round(s.end_y, 4))),
                                   round(s.width or 0.0, 4)) for s in chosen_add)
                if _old_sig == _new_sig:
                    done.add(key)
                    continue
            rem_local_ids = {id(r) for r in chosen_rem}
            removed.extend(chosen_rem)
            added.extend(chosen_add)
            replaced_ids |= rem_local_ids
            rem_ids |= rem_local_ids
            # Purge superseded first-pass additions from extra_foreign (Codex #19)
            if extra_foreign.get(layer):
                extra_foreign[layer] = [s for s in extra_foreign[layer] if id(s) not in rem_local_ids]
            for ns in chosen_add:
                added_ids.add(id(ns))
                extra_foreign[ns.layer].append(ns)
            cur_segs = [s for s in cur_segs if id(s) not in rem_local_ids] + chosen_add
            pcb_data.segments = cur_segs
            _apply_live_splice(chosen_rem, chosen_add, affected_nid=nid)
            if _chosen_after_cyc is not None or _chosen_after_conn is not None:
                _nc_post = _net_before_cache.setdefault(nid, {})
                if _chosen_after_cyc is not None:
                    _nc_post['cyc'] = _chosen_after_cyc
                if _chosen_after_conn is not None:
                    _nc_post['conn'] = _chosen_after_conn
            nets_changed.add(nid)
            done.add(key)
            done.add((nid, layer, round(tx_, 4), round(ty_, 4)))
            _p1_progress = True
       if _prev_stub_nid is not None and _prev_stub_t0 is not None:
           _bsr_net_t[_prev_stub_nid] += (_bsr_time.monotonic() - _prev_stub_t0)
       if not _p1_progress:
           break

      # ---- Post-Phase-1 post-collapse jog polish (Wave 8D) ----
      # Runs when phase1_only=True (right after late strict collapse) across
      # in-scope nets to consolidate newly-exposed degree-2 staircases and
      # stub-repair transitions, with strict cycle/soft-joint/StrictRemovalModel
      # verification, cross-net clearance re-validation, and atomic rollback-safe commit.
      if (phase1_only and strict_check and max_extend > 0.0
              and (_bsr_deadline is None or _bsr_time.monotonic() < _bsr_deadline)):
          from beautify_jog import beautify_jog_consolidation as _p1_jog_fn
          from pcb_modification import bump_copper_epoch as _bsr_bump_ep
          _jp_scope = (set(scope_net_ids) if scope_net_ids is not None
                       else set(pcb_data.pads_by_net.keys()))
          if skip_net_ids:
              _jp_scope -= set(skip_net_ids)
          _jp_scope -= set(sense_nets)
          _ro_set_jp = frozenset(readonly_seg_ids) if readonly_seg_ids else frozenset()
          _wf_jp = float(getattr(config, 'min_track_width', 0.0) or 0.0) if config else 0.0

          def _jp_check_net(_jnid, _nr, _na):
              _nr_ids = {id(s) for s in _nr}
              _cur_n = _segs_by_net[_jnid]
              _v_n = _vias_by_net.get(_jnid, ())
              _p_n = pcb_data.pads_by_net.get(_jnid, [])
              _z_n = _zones_by_net.get(_jnid) or None
              _trial_n = [s for s in _cur_n if id(s) not in _nr_ids] + _na
              if _fast_net_cyclomatic(_trial_n, _v_n, _p_n) > _fast_net_cyclomatic(_cur_n, _v_n, _p_n):
                  return False
              if len(_p_n) >= 2 and not _bsr_pour_zones(_z_n):
                  if _bsr_soft_joint_pairs(_trial_n, _v_n, _p_n) - _bsr_soft_joint_pairs(_cur_n, _v_n, _p_n):
                      return False
                  _mb_j = _BSRStrictModel(_jnid, _cur_n, _v_n, _p_n,
                                          copper_layers=cu_layers,
                                          readonly_ids=_ro_set_jp, web_floor=_wf_jp)
                  _ma_j = _BSRStrictModel(_jnid, _trial_n, _v_n, _p_n,
                                          copper_layers=cu_layers,
                                          readonly_ids=_ro_set_jp, web_floor=_wf_jp)
                  if not _ma_j.valid:
                      return False
                  if _ma_j.valid:
                      _new_j_ids = {id(ns) for ns in _na}
                      _new_j_idxs = [idx_s for idx_s, s_t in enumerate(_trial_n) if id(s_t) in _new_j_ids]
                      if any(_ma_j.trial(frozenset(), frozenset(), (idx_s,))[0] for idx_s in _new_j_idxs):
                          return False
                      if _mb_j.valid and len(_ma_j.greedy()[0]) > len(_mb_j.greedy()[0]):
                          return False
              return True

          for _jp_round in range(4):
              if not _jp_scope:
                  break
              _rem_budget = None
              if _bsr_deadline is not None:
                  _rem_budget = _bsr_deadline - _bsr_time.monotonic()
                  if _rem_budget <= 0.05:
                      break
              _j_rem, _j_add = _p1_jog_fn(
                  pcb_data, config=config,
                  scope_net_ids=_jp_scope,
                  skip_net_ids=skip_net_ids,
                  readonly_seg_ids=readonly_seg_ids,
                  spatial_adapter=spatial_adapter,
                  max_time_s=_rem_budget,
                  conservative=conservative,
              )
              if not (_j_rem and _j_add):
                  break
              _j_rem_by_n = defaultdict(list)
              _j_add_by_n = defaultdict(list)
              for _s in _j_rem:
                  _j_rem_by_n[_s.net_id].append(_s)
              for _s in _j_add:
                  _j_add_by_n[_s.net_id].append(_s)
              _cand_nids = sorted(set(_j_rem_by_n.keys()) | set(_j_add_by_n.keys()))
              _ok_nids = []
              _bad_nids = []
              for _jnid in _cand_nids:
                  _nr = _j_rem_by_n.get(_jnid, [])
                  _na = _j_add_by_n.get(_jnid, [])
                  if not _nr or not _na:
                      continue
                  if _jp_check_net(_jnid, _nr, _na):
                      _ok_nids.append(_jnid)
                  else:
                      _bad_nids.append(_jnid)
              if _bad_nids and _jp_round < 3 and _ok_nids:
                  # Re-run on accepted subset so clearances are verified
                  # against the un-moved copper of rejected nets.
                  _jp_scope = set(_ok_nids)
                  continue
              if _bad_nids or not _ok_nids:
                  break
              # Stage and commit the complete cross-net batch atomically;
              # roll back all lists and caches if any splice fails.
              _batch_rem = [s for _jnid in _ok_nids for s in _j_rem_by_n[_jnid]]
              _batch_add = [s for _jnid in _ok_nids for s in _j_add_by_n[_jnid]]
              _batch_rem_ids = {id(s) for s in _batch_rem}
              _snap_cur = cur_segs
              _snap_pcb = pcb_data.segments
              _snap_by_n = {_jnid: list(_segs_by_net[_jnid]) for _jnid in _ok_nids}
              _snap_rem_len = len(removed)
              _snap_add_len = len(added)
              _snap_repl = set(replaced_ids)
              _snap_rids = set(rem_ids)
              _snap_aids = set(added_ids)
              try:
                  cur_segs = [s for s in cur_segs if id(s) not in _batch_rem_ids] + _batch_add
                  pcb_data.segments = cur_segs
                  _bsr_bump_ep(pcb_data)
                  for _jnid in _ok_nids:
                      _apply_live_splice(_j_rem_by_n[_jnid], _j_add_by_n[_jnid], affected_nid=_jnid)
                  removed.extend(_batch_rem)
                  added.extend(_batch_add)
                  replaced_ids |= _batch_rem_ids
                  rem_ids |= _batch_rem_ids
                  for _ns in _batch_add:
                      added_ids.add(id(_ns))
              except Exception:
                  cur_segs = _snap_cur
                  pcb_data.segments = _snap_pcb
                  _bsr_bump_ep(pcb_data)
                  for _jnid, _old_l in _snap_by_n.items():
                      _segs_by_net[_jnid] = _old_l
                  del removed[_snap_rem_len:]
                  del added[_snap_add_len:]
                  replaced_ids.clear(); replaced_ids.update(_snap_repl)
                  rem_ids.clear(); rem_ids.update(_snap_rids)
                  added_ids.clear(); added_ids.update(_snap_aids)
                  if spatial_adapter is not None:
                      spatial_adapter.sync_from_pcb(pcb_data, force=True)
              break

      # ---- Phase 2: gap-pair completion (same-net+layer dangling pairs) ----
      if phase1_only or (_bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline):
          dang_p2 = []
      else:
          dang_p2 = _dangling_endpoints_layered(pcb_data, scope_net_ids=scope_net_ids)
      # Reject same-owner and alternate-path-connected pairs using KRT's full
      # multi-layer physical connectivity graph (segment interiors, mid-span pads,
      # vias, pad-via, zone fill model; zero additive air slack; per-net cache
      # invalidation across all layers -- Codex #11, #12).
      from check_connected import UnionFind as _CCUnionFind

      from pcb_modification import _seg_seg_min_dist as _p2_ss_dist

      def _net_graph_entry(nid_q):
        nsegs = [s for s in cur_segs if s.net_id == nid_q]
        nvias = [v for v in pcb_data.vias if v.net_id == nid_q]
        npads = pcb_data.pads_by_net.get(nid_q, [])
        nzones = [z for z in pcb_data.zones if z.net_id == nid_q]
        res = cnc(nid_q, nsegs, nvias, npads, nzones,
                  tolerance=1e-4, return_graph=True,
                  pcb_data=pcb_data, strict_fragments=True)
        g = res.get('graph') or {}
        edges = list(g.get('edges') or ())
        seg_idx = {id(s): idx_s for idx_s, s in enumerate(nsegs)}
        by_layer = defaultdict(list)
        for s in nsegs:
            by_layer[s.layer].append(s)
        # O(N) spatial-hashed physical (>0) copper overlap augmentation so sub-0.050mm
        # overlaps (e.g. 0.005mm via overlap or 0.010mm B.Cu overlap) connect into the
        # REAL graph nodes (including g['via_point_ids']) without quadratic blowup (Codex I).
        phys_edges = []
        cell_sz = 1.0
        for l_nm, l_list in by_layer.items():
            sgrid = defaultdict(list)
            slarge = []
            for s in l_list:
                hw = (s.width or 0.2) / 2.0 + 0.05
                gx0 = int(math.floor((min(s.start_x, s.end_x) - hw) / cell_sz))
                gx1 = int(math.floor((max(s.start_x, s.end_x) + hw) / cell_sz))
                gy0 = int(math.floor((min(s.start_y, s.end_y) - hw) / cell_sz))
                gy1 = int(math.floor((max(s.start_y, s.end_y) + hw) / cell_sz))
                if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                    slarge.append(s)
                else:
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            sgrid[(gx, gy)].append(s)
            seen_pairs = set()
            for bucket in sgrid.values():
                bn = len(bucket)
                if bn < 2:
                    continue
                for a_i in range(bn):
                    sa = bucket[a_i]
                    ia = seg_idx[id(sa)]
                    wa = (sa.width or 0.2) / 2.0
                    for b_i in range(a_i + 1, bn):
                        sb = bucket[b_i]
                        ib = seg_idx[id(sb)]
                        pk = (ia, ib) if ia < ib else (ib, ia)
                        if pk in seen_pairs:
                            continue
                        seen_pairs.add(pk)
                        wb = (sb.width or 0.2) / 2.0
                        if _p2_ss_dist(sa.start_x, sa.start_y, sa.end_x, sa.end_y,
                                       sb.start_x, sb.start_y, sb.end_x, sb.end_y) < wa + wb:
                            phys_edges.append((2 * ia, 2 * ib))
            if slarge:
                for sa in slarge:
                    ia = seg_idx[id(sa)]
                    wa = (sa.width or 0.2) / 2.0
                    ax0 = min(sa.start_x, sa.end_x) - wa
                    ax1 = max(sa.start_x, sa.end_x) + wa
                    ay0 = min(sa.start_y, sa.end_y) - wa
                    ay1 = max(sa.start_y, sa.end_y) + wa
                    for sb in l_list:
                        ib = seg_idx[id(sb)]
                        if ia == ib:
                            continue
                        pk = (ia, ib) if ia < ib else (ib, ia)
                        if pk in seen_pairs:
                            continue
                        seen_pairs.add(pk)
                        wb = (sb.width or 0.2) / 2.0
                        if (max(sb.start_x, sb.end_x) + wb < ax0
                                or min(sb.start_x, sb.end_x) - wb > ax1
                                or max(sb.start_y, sb.end_y) + wb < ay0
                                or min(sb.start_y, sb.end_y) - wb > ay1):
                            continue
                        if _p2_ss_dist(sa.start_x, sa.start_y, sa.end_x, sa.end_y,
                                       sb.start_x, sb.start_y, sb.end_x, sb.end_y) < wa + wb:
                            phys_edges.append((2 * ia, 2 * ib))
        # Via barrel physical overlap (>0) wired directly into g's REAL via_point_ids (Codex I)!
        via_pt_ids = g.get('via_point_ids') or {}
        via_fallback_base = 2 * len(nsegs) + 1000000
        # Build spatial lookup per layer for via queries too
        v_sgrids = {}
        v_slarge = {}
        if nvias:
            for l_nm, l_list in by_layer.items():
                sg = defaultdict(list)
                sl = []
                for s in l_list:
                    hw = (s.width or 0.2) / 2.0 + 0.5
                    gx0 = int(math.floor((min(s.start_x, s.end_x) - hw) / cell_sz))
                    gx1 = int(math.floor((max(s.start_x, s.end_x) + hw) / cell_sz))
                    gy0 = int(math.floor((min(s.start_y, s.end_y) - hw) / cell_sz))
                    gy1 = int(math.floor((max(s.start_y, s.end_y) + hw) / cell_sz))
                    if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                        sl.append(s)
                    else:
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                sg[(gx, gy)].append(s)
                v_sgrids[l_nm] = sg
                if sl:
                    v_slarge[l_nm] = sl
        for v_i, v in enumerate(nvias):
            v_ls = set(via_copper_layers(v, cu_layers))
            vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
            vp_list = via_pt_ids.get(v_i)
            v_node = vp_list[0] if vp_list else (via_fallback_base + v_i)
            gx0 = int(math.floor((v.x - vr - 0.5) / cell_sz))
            gx1 = int(math.floor((v.x + vr + 0.5) / cell_sz))
            gy0 = int(math.floor((v.y - vr - 0.5) / cell_sz))
            gy1 = int(math.floor((v.y + vr + 0.5) / cell_sz))
            seen_s = set()
            for l_nm in v_ls:
                sg = v_sgrids.get(l_nm)
                if sg:
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            for s in sg.get((gx, gy), ()):
                                idx_s = seg_idx[id(s)]
                                if idx_s in seen_s:
                                    continue
                                seen_s.add(idx_s)
                                if _pt_seg_dist(v.x, v.y, s.start_x, s.start_y, s.end_x, s.end_y) < vr + (s.width or 0.2) / 2.0:
                                    phys_edges.append((v_node, 2 * idx_s))
                for s in v_slarge.get(l_nm, ()):
                    idx_s = seg_idx[id(s)]
                    if idx_s in seen_s:
                        continue
                    seen_s.add(idx_s)
                    if _pt_seg_dist(v.x, v.y, s.start_x, s.start_y, s.end_x, s.end_y) < vr + (s.width or 0.2) / 2.0:
                        phys_edges.append((v_node, 2 * idx_s))
        return seg_idx, edges + phys_edges, by_layer

      def _tip_point_id(seg_idx, seg, tx, ty):
        idx_s = seg_idx.get(id(seg))
        if idx_s is None:
            return None
        ds = math.hypot(seg.start_x - tx, seg.start_y - ty)
        de = math.hypot(seg.end_x - tx, seg.end_y - ty)
        return (2 * idx_s) if ds <= de else (2 * idx_s + 1)

      def _has_alternate_path(seg_idx, edges, o1, x1, y1, o2, x2, y2):
        i1 = seg_idx.get(id(o1))
        i2 = seg_idx.get(id(o2))
        if i1 is None or i2 is None or i1 == i2:
            return True
        # First check whether o1 and o2 already meet directly away from the
        # intended near-gap tips (e.g. shared far-end joint or body crossing -- Codex I).
        from geometry_utils import segments_intersect as _p2_si
        f1x, f1y = _other_end(o1, x1, y1)
        f2x, f2y = _other_end(o2, x2, y2)
        r_sum = ((o1.width or 0.2) + (o2.width or 0.2)) / 2.0
        if (_p2_si(o1.start_x, o1.start_y, o1.end_x, o1.end_y,
                   o2.start_x, o2.start_y, o2.end_x, o2.end_y)
                or _pt_seg_dist(f1x, f1y, o2.start_x, o2.start_y, o2.end_x, o2.end_y) < r_sum
                or _pt_seg_dist(f2x, f2y, o1.start_x, o1.start_y, o1.end_x, o1.end_y) < r_sum):
            return True
        p1_set = (2 * i1, 2 * i1 + 1)
        p2_set = (2 * i2, 2 * i2 + 1)
        uf = _CCUnionFind()
        for a, b in edges:
            # Exclude direct edges between the intended near-gap pair (o1, o2)
            # so cap overlap across the gap does not mask a real gap, while any
            # alternate path (vias/layers/mid-span pads/T/zones/0.010mm overlap) connects them.
            if (a in p1_set and b in p2_set) or (a in p2_set and b in p1_set):
                continue
            uf.union(a, b)
        return uf.find(2 * i1) == uf.find(2 * i2)

      done = set()
      ep_owner = {}
      for (x, y, o, nid, layer) in dang_p2:
        if o is not None:
            ep_owner[(nid, layer, round(x, 4), round(y, 4))] = (o, x, y, nid, layer)
      eps_list = list(ep_owner.keys())
      _tip_cell = max(gap, 0.2)
      _tip_grid = defaultdict(list)
      for _ti, _tk in enumerate(eps_list):
          _to, _tx, _ty, _tn, _tl = ep_owner[_tk]
          _tip_grid[(_tn, _tl, int(math.floor(_tx / _tip_cell)), int(math.floor(_ty / _tip_cell)))].append(_ti)
      used = set()
      net_graph_cache = {}
      for i in range(len(eps_list)):
        if _bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline:
            break
        k1 = eps_list[i]
        if k1 in used or k1 in done:
            continue
        o1, x1, y1, nid1, layer1 = ep_owner[k1]
        if id(o1) in rem_ids:
            continue
        if (skip_net_ids and nid1 in skip_net_ids) or nid1 in sense_nets:
            continue
        if scope_net_ids is not None and nid1 not in scope_net_ids:
            continue
        w1 = o1.width if o1.width > 0 else 0.25
        best = None
        best_d = gap + 1.0
        lsegs_cur = None
        _gx1 = int(math.floor(x1 / _tip_cell))
        _gy1 = int(math.floor(y1 / _tip_cell))
        for _dx in (-1, 0, 1):
          for _dy in (-1, 0, 1):
            for j in _tip_grid.get((nid1, layer1, _gx1 + _dx, _gy1 + _dy), ()):
              if j <= i:
                  continue
              k2 = eps_list[j]
              if k2 in used or k2 in done:
                  continue
              o2, x2, y2, nid2, layer2 = ep_owner[k2]
              if id(o2) in rem_ids or o2 is o1:
                  continue
              d = math.hypot(x1 - x2, y1 - y2)
              if d >= best_d or d > gap or d <= _TOL + 5e-4:
                  continue
              if nid1 not in net_graph_cache:
                  net_graph_cache[nid1] = _net_graph_entry(nid1)
              seg_idx, edges, by_layer_cur = net_graph_cache[nid1]
              lsegs_cur = by_layer_cur.get(layer1, ())
              if _has_alternate_path(seg_idx, edges, o1, x1, y1, o2, x2, y2):
                  continue
              best_d = d
              best = (k2, o2, x2, y2)
        if best is None or best_d > gap or best_d <= _TOL + 5e-4:
            continue
        k2, o2, x2, y2 = best
        pts = _octolinear_path((x1, y1), (x2, y2))
        ok = True
        newsegs = []
        for q in range(len(pts) - 1):
            ns = Segment(start_x=pts[q][0], start_y=pts[q][1],
                         end_x=pts[q + 1][0], end_y=pts[q + 1][1],
                         width=w1, layer=layer1, net_id=nid1)
            if not clears(nid1,
                          pts[q][0], pts[q][1], pts[q + 1][0], pts[q + 1][1],
                          layer1, w1):
                ok = False
                break
            newsegs.append(ns)
        if ok and newsegs and _same_net_clean_segs(newsegs, lsegs_cur, (x1, y1), (x2, y2)):
            added.extend(newsegs)
            for ns in newsegs:
                added_ids.add(id(ns))
                extra_foreign[ns.layer].append(ns)
            cur_segs = cur_segs + newsegs
            pcb_data.segments = cur_segs
            _apply_live_splice((), newsegs, affected_nid=nid1)
            # Invalidate the ENTIRE net across ALL layers (Codex #12)
            net_graph_cache.pop(nid1, None)
            nets_changed.add(nid1)
            used.add(k1)
            used.add(k2)
            done.add(k1)
            done.add(k2)

      # ---- Phase 3: safe spur trim (branch/free chains only) ----
      _p3_skip = phase1_only or (_bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline)
      seg_index, seg_cell = (None, None) if _p3_skip else _build_seg_index(pcb_data)
      dang_p3 = [] if _p3_skip else _dangling_endpoints_layered(pcb_data, scope_net_ids=scope_net_ids)
      done = set()
      for (x, y, o, nid, layer) in dang_p3:
        if _bsr_deadline is not None and _bsr_time.monotonic() > _bsr_deadline:
            break
        key = (nid, layer, round(x, 4), round(y, 4))
        if key in done:
            continue
        if o is None or id(o) in rem_ids or id(o) in added_ids or _is_prot(o):
            continue
        if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets:
            continue
        if scope_net_ids is not None and nid not in scope_net_ids:
            continue
        # Never trim a chain whose starting endpoint physically lands on layer-valid
        # pad or via copper (Codex #5).
        if _anchored_at(pcb_data, x, y, nid, layer=layer, seg_w=(o.width or 0.2),
                        copper_layers=cu_layers):
            continue
        chain, jtype = _walk_chain(pcb_data, x, y, seg_index=seg_index, cell=seg_cell,
                                   readonly_seg_ids=readonly_seg_ids,
                                   owner=o, net_id=nid, layer=layer,
                                   copper_layers=cu_layers)
        if not chain or jtype in ('no_owner', 'protected'):
            continue
        safe = (jtype == 'branch' or jtype == 'free')
        if not safe:
            continue
        rem_ids_local = {id(c) for c in chain if not _is_prot(c)}
        rem_ids_local = {i for i in rem_ids_local if i not in rem_ids and i not in added_ids}
        if not rem_ids_local:
            continue
        kept = [s for s in cur_segs if id(s) not in rem_ids_local]
        vv = _vias_by_net.get(nid, ())
        pp = pcb_data.pads_by_net.get(nid, [])
        zz = _zones_by_net.get(nid, ())
        net_before_segs = _segs_by_net[nid]
        net_after_segs = [s for s in net_before_segs if id(s) not in rem_ids_local]
        # Reject trimming any chain whose body touches a kept same-layer track away
        # from the single branch junction (or ANY kept track when jtype == 'free'),
        # or touches any layer-valid pad/via copper (Codex J).
        from beautify import _seg_pad_edge_dist_exact as _p3_pad_dist
        from geometry_utils import segment_to_segment_closest_points as _p3_seg_closest
        # Determine the chain's far junction coordinate (for jtype == 'branch')
        _c_cur = (x, y)
        for _cs in chain:
            _c_cur = _other_end(_cs, *_c_cur)
        _jpt = _c_cur if jtype == 'branch' else None
        _p3_body_hit = False
        from pcb_modification import _seg_seg_min_dist as _p3_ss_d
        _kept_on_layer = [s for s in net_after_segs if s.layer == layer]
        for _ks in _kept_on_layer:
            _kw = (_ks.width or 0.2) / 2.0
            for _idx_c, _rs in enumerate(chain):
                _dkr, _pk, _pr = _p3_seg_closest(_ks, _rs)
                if _dkr <= _kw + (_rs.width or 0.2) / 2.0 + 0.01:
                    # Only allow contact at the branch junction _jpt IF _ks physically
                    # contacts _jpt AND still physically contacts at least one OTHER kept
                    # segment after removing chain (Codex J).
                    if (_jpt is not None and _idx_c == len(chain) - 1
                            and _pt_seg_dist(_jpt[0], _jpt[1], _ks.start_x, _ks.start_y, _ks.end_x, _ks.end_y) <= _kw + (_rs.width or 0.2) / 2.0 - 1e-4):
                        continue
                    _p3_body_hit = True
                    break
            if _p3_body_hit:
                break
        # Complete copper-component non-increase check on this layer (Codex J):
        # never allow trimming chain to split ANY remaining copper sub-network (even padless or multi-track!).
        if not _p3_body_hit and _kept_on_layer:
            _bef_on_layer = [s for s in net_before_segs if s.layer == layer]
            def _layer_copper_comps(seg_list):
                n_l = len(seg_list)
                par_l = list(range(n_l))
                def _fl(u):
                    while par_l[u] != u:
                        par_l[u] = par_l[par_l[u]]
                        u = par_l[u]
                    return u
                # Spatial-hashed union of physically overlapping segments on this layer
                lg = defaultdict(list)
                lg_large = []
                for idx_l, sl in enumerate(seg_list):
                    hw = (sl.width or 0.2) / 2.0 + 0.05
                    gx0 = int(math.floor((min(sl.start_x, sl.end_x) - hw) / 1.0))
                    gx1 = int(math.floor((max(sl.start_x, sl.end_x) + hw) / 1.0))
                    gy0 = int(math.floor((min(sl.start_y, sl.end_y) - hw) / 1.0))
                    gy1 = int(math.floor((max(sl.start_y, sl.end_y) + hw) / 1.0))
                    if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                        lg_large.append(idx_l)
                    else:
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                lg[(gx, gy)].append(idx_l)
                for bkt in lg.values():
                    bn = len(bkt)
                    for ai in range(bn):
                        u = bkt[ai]
                        su = seg_list[u]
                        wu = (su.width or 0.2) / 2.0
                        for bi in range(ai + 1, bn):
                            v_i = bkt[bi]
                            ru, rv = _fl(u), _fl(v_i)
                            if ru == rv:
                                continue
                            sv = seg_list[v_i]
                            if _p3_ss_d(su.start_x, su.start_y, su.end_x, su.end_y,
                                        sv.start_x, sv.start_y, sv.end_x, sv.end_y) < wu + (sv.width or 0.2) / 2.0:
                                par_l[ru] = rv
                for u in lg_large:
                    su = seg_list[u]
                    wu = (su.width or 0.2) / 2.0
                    ux0 = min(su.start_x, su.end_x) - wu
                    ux1 = max(su.start_x, su.end_x) + wu
                    uy0 = min(su.start_y, su.end_y) - wu
                    uy1 = max(su.start_y, su.end_y) + wu
                    for v_i in range(n_l):
                        if u == v_i:
                            continue
                        ru, rv = _fl(u), _fl(v_i)
                        if ru == rv:
                            continue
                        sv = seg_list[v_i]
                        wv = (sv.width or 0.2) / 2.0
                        if (max(sv.start_x, sv.end_x) + wv < ux0
                                or min(sv.start_x, sv.end_x) - wv > ux1
                                or max(sv.start_y, sv.end_y) + wv < uy0
                                or min(sv.start_y, sv.end_y) - wv > uy1):
                            continue
                        if _p3_ss_d(su.start_x, su.start_y, su.end_x, su.end_y,
                                    sv.start_x, sv.start_y, sv.end_x, sv.end_y) < wu + wv:
                            par_l[ru] = rv
                return len({_fl(u) for u in range(n_l)})
            if _layer_copper_comps(_kept_on_layer) > _layer_copper_comps(_bef_on_layer):
                _p3_body_hit = True
        if not _p3_body_hit:
            for _v in vv:
                if layer not in via_copper_layers(_v, cu_layers):
                    continue
                _vr = (getattr(_v, 'size', 0.6) or 0.6) / 2.0
                if any(_pt_seg_dist(_v.x, _v.y, _rs.start_x, _rs.start_y, _rs.end_x, _rs.end_y)
                       <= _vr + (_rs.width or 0.2) / 2.0 + 0.01 for _rs in chain):
                    _p3_body_hit = True
                    break
        if not _p3_body_hit:
            _c_pad_m = max(((getattr(_rs, 'width', 0.2) or 0.2) / 2.0 for _rs in chain), default=0.1) + 0.011
            _cx0 = min(min(_rs.start_x, _rs.end_x) for _rs in chain) - _c_pad_m
            _cx1 = max(max(_rs.start_x, _rs.end_x) for _rs in chain) + _c_pad_m
            _cy0 = min(min(_rs.start_y, _rs.end_y) for _rs in chain) - _c_pad_m
            _cy1 = max(max(_rs.start_y, _rs.end_y) for _rs in chain) + _c_pad_m
            for _p in pp:
                if getattr(_p, 'pad_type', '') == 'np_thru_hole':
                    continue
                if not pad_is_plated_through(_p):
                    if layer not in expand_pad_layers(getattr(_p, 'layers', None) or (), cu_layers):
                        continue
                pbx0, pby0, pbx1, pby1 = _get_pad_bbox(_p)
                if pbx1 < _cx0 or pbx0 > _cx1 or pby1 < _cy0 or pby0 > _cy1:
                    continue
                if any(_p3_pad_dist(_rs, _p) <= (_rs.width or 0.2) / 2.0 + 0.01 for _rs in chain):
                    _p3_body_hit = True
                    break
        if _p3_body_hit:
            continue
        # Reject any trim that worsens via layer support (Codex #5)
        if vv:
            _nc3 = _net_before_cache.setdefault(nid, {})
            _vsup3 = _nc3.get('via_sup')
            if _vsup3 is None:
                _vsup3 = _build_via_support_cache(vv, net_before_segs, pp, zz, cu_layers)
                _nc3['via_sup'] = _vsup3
            if not _via_support_preserved(_vsup3, rem_ids_local, ()):
                continue
        _nc3 = _net_before_cache.setdefault(nid, {})
        before = _nc3.get('conn')
        if before is None:
            before = cnc(nid, net_before_segs, vv, pp, zz or None, pcb_data=pcb_data)
            _nc3['conn'] = before
        after = cnc(nid, net_after_segs, vv, pp, zz or None, pcb_data=pcb_data)
        bd = len(before.get('disconnected_pads') or [])
        ad = len(after.get('disconnected_pads') or [])
        bc = before.get('num_components') or 1
        ac = after.get('num_components') or 1
        if ad > bd or ac > bc or (before.get('connected') and not after.get('connected')):
            continue
        rem_chain_segs = [s for s in cur_segs if id(s) in rem_ids_local]
        removed.extend(rem_chain_segs)
        nets_changed.add(nid)
        done.add(key)
        cur_segs = kept
        rem_ids |= rem_ids_local
        pcb_data.segments = cur_segs
        _apply_live_splice(rem_chain_segs, (), affected_nid=nid)
        _r_set_p3 = {id(s) for s in rem_chain_segs}
        for _rs in rem_chain_segs:
            for _ex, _ey in ((_rs.start_x, _rs.start_y), (_rs.end_x, _rs.end_y)):
                _gk = (int(math.floor(_ex / seg_cell)), int(math.floor(_ey / seg_cell)))
                _bkt = seg_index.get(_gk)
                if _bkt:
                    seg_index[_gk] = [_sg for _sg in _bkt if id(_sg) not in _r_set_p3]
      _aborted = False
    finally:
        # Deduplicate removals & ensure nothing both added and removed stays in removed
        seen_r = set()
        removed_dedup = []
        for s in removed:
            if id(s) not in seen_r and id(s) not in added_ids:
                seen_r.add(id(s))
                removed_dedup.append(s)
        added_dedup = [s for s in added if id(s) not in rem_ids]
        from pcb_modification import bump_copper_epoch as _bsr_bump_ep_fin
        pcb_data.segments = saved_segs
        _bsr_bump_ep_fin(pcb_data)
        pcb_data._foreign_seg_arr_trust = _trust_prev
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if not _owned_adapter and spatial_adapter is not None:
            if _aborted:
                spatial_adapter.sync_from_pcb(pcb_data, force=True)
            elif spatial_adapter.available and (added_dedup or removed_dedup):
                spatial_adapter.apply_splice(added_dedup, removed_dedup)

    return removed_dedup, added_dedup




def _ray_seg_intersection(ax: float, ay: float, bx: float, by: float,
                          hx1: float, hy1: float, hx2: float, hy2: float,
                          max_ext: float):
    """Extend segment A->B forward from B along its exact ray (no retraction!);
    return (qx, qy, t_host, ext_dist) if it hits host segment H interior
    (0 < t_host < 1) within max_ext, else None."""
    dx = bx - ax
    dy = by - ay
    Lb = math.hypot(dx, dy)
    if Lb < 1e-9:
        return None
    ux, uy = dx / Lb, dy / Lb
    hdx = hx2 - hx1
    hdy = hy2 - hy1
    denom = ux * hdy - uy * hdx
    if abs(denom) < 1e-7:
        return None
    rx = hx1 - bx
    ry = hy1 - by
    s_ext = (rx * hdy - ry * hdx) / denom
    t_host = (rx * uy - ry * ux) / denom
    # Disallow retraction (s_ext < -1e-4) so moving B can never drop contact with
    # a via/pad/branch near B (Codex R1 P1 #2).
    if -1e-4 <= s_ext <= max_ext and 0.0 < t_host < 1.0:
        qx = bx + s_ext * ux
        qy = by + s_ext * uy
        return qx, qy, t_host, abs(s_ext)
    return None


try:
    from grid_router import fast_net_cycle_rank as _rust_net_cycle_rank
except ImportError:
    _rust_net_cycle_rank = None


def _net_cycle_rank(segs, vias, pads, tol: float = _STUB_TOL, copper_layers=None) -> int:
    """Exact cleanup rank. Unlike _fast_net_cyclomatic, include SMD contacts."""
    if not segs:
        return 0
    if _rust_net_cycle_rank is None:
        return _net_cycle_rank_python(segs, vias, pads, tol, copper_layers)

    from connectivity import pad_unflashed_layers
    from geometry_utils import via_copper_layers
    from kicad_parser import pad_copper_polygons, pad_drill_capsule

    cu = list(copper_layers) if copper_layers else sorted({s.layer for s in segs})
    ids = {layer: i for i, layer in enumerate(cu)}
    packed_pads = []
    special = {}
    shapes = {'rect': 0, 'circle': 1, 'oval': 2, 'roundrect': 3}
    for p in pads or ():
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        shape = shapes.get(getattr(p, 'shape', None))
        if shape is None or pad_copper_polygons(p):
            # Includes per-layer trapezoids on otherwise analytic padstacks.
            special[len(packed_pads)] = p
            shape = 4
        layers = _expand_pad_layers_fast(getattr(p, 'layers', None), cu)
        drill = None
        if pad_is_plated_through(p):
            layers = layers.difference(pad_unflashed_layers(p, layers))
            drill = pad_drill_capsule(p)
        packed_pads.append(((p.global_x, p.global_y), (p.size_x, p.size_y), shape,
                            getattr(p, 'roundrect_rratio', 0.0) or 0.0,
                            getattr(p, 'rect_rotation', 0.0) or 0.0,
                            _pad_bbox_pad_repair(p),
                            [ids.setdefault(l, len(ids)) for l in layers], drill))

    packed_vias = [((v.x, v.y), (getattr(v, 'size', 0.6) or 0.6) * 0.5 + tol,
                    [ids[l] for l in via_copper_layers(v, cu)]) for v in vias or ()]
    packed_segs = [((s.start_x, s.start_y), (s.end_x, s.end_y),
                    ids.setdefault(s.layer, len(ids)), (s.width or 0.0) * 0.5)
                   for s in segs]
    # Keep mixed nets on the fast path. Rust only calls back for bbox hits
    # on polygon-backed pads, preserving KiCad's per-layer polygon choices.
    if special:
        from check_drc import point_to_pad_distance
        from beautify import _seg_pad_edge_dist_exact

        def special_distance(pad_index, seg_index, point):
            pad, seg = special[pad_index], segs[seg_index]
            if point is None:
                return _seg_pad_edge_dist_exact(seg, pad, copper_layers=cu)
            return point_to_pad_distance(*point, pad, layer=seg.layer)
    else:
        special_distance = None
    return _rust_net_cycle_rank(packed_segs, packed_vias, packed_pads, tol, special_distance)


def _net_cycle_rank_python(segs, vias, pads, tol: float = _STUB_TOL, copper_layers=None) -> int:
    """Compute independent cycle count (E - V + C) for one net's copper matching
    check_cycles.net_cyclomatic (endpoint clusters + via/TH-pad joins + interior
    T-junctions) without importing py_tools."""
    n_segs = len(segs)
    if not n_segs:
        return 0

    _floor = math.floor

    n = 2 * n_segs
    Px = [0.0] * n
    Py = [0.0] * n
    Pl = [None] * n
    seg_lens = [0.0] * n_segs
    seg_dx = [0.0] * n_segs
    seg_dy = [0.0] * n_segs
    seg_l2 = [0.0] * n_segs
    ep_cell = 0.04 if (2.0 * tol) < 0.04 else (2.0 * tol)
    inv_ep_cell = 1.0 / ep_cell
    ep_grid = {}
    ep_grid_get = ep_grid.get

    for si, s in enumerate(segs):
        sx = s.start_x; sy = s.start_y
        ex = s.end_x; ey = s.end_y
        ly = s.layer
        i = si << 1; j = i | 1
        Px[i] = sx; Py[i] = sy; Pl[i] = ly
        Px[j] = ex; Py[j] = ey; Pl[j] = ly
        dx = ex - sx; dy = ey - sy
        seg_dx[si] = dx; seg_dy[si] = dy
        l2 = dx * dx + dy * dy
        seg_l2[si] = l2
        seg_lens[si] = math.sqrt(l2) if l2 > 0.0 else 0.0
        k1 = (ly, int(_floor(sx * inv_ep_cell)), int(_floor(sy * inv_ep_cell)))
        b1 = ep_grid_get(k1)
        if b1 is None:
            ep_grid[k1] = [(i, sx, sy)]
        else:
            b1.append((i, sx, sy))
        k2 = (ly, int(_floor(ex * inv_ep_cell)), int(_floor(ey * inv_ep_cell)))
        b2 = ep_grid_get(k2)
        if b2 is None:
            ep_grid[k2] = [(j, ex, ey)]
        else:
            b2.append((j, ex, ey))

    parent = list(range(n))

    def find(x):
        p = parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    tol_sq = tol * tol
    near_pairs = []
    near_append = near_pairs.append
    for (la, gx, gy), bkt in ep_grid.items():
        blen = len(bkt)
        if blen > 1:
            for idx1 in range(blen - 1):
                a, xa, ya = bkt[idx1]
                for idx2 in range(idx1 + 1, blen):
                    b, xb, yb = bkt[idx2]
                    dx = xb - xa
                    if dx < 0.0: dx = -dx
                    if dx >= tol: continue
                    dy = yb - ya
                    if dy < 0.0: dy = -dy
                    if dy >= tol: continue
                    d = math.hypot(dx, dy)
                    if d <= 1e-4:
                        if (a ^ 1) != b or seg_lens[a >> 1] <= 1e-6:
                            ra, rb = find(a), find(b)
                            if ra != rb:
                                parent[ra] = rb
                    else:
                        near_append((d, a, b) if a < b else (d, b, a))
        for dgx, dgy in ((1, 0), (-1, 1), (0, 1), (1, 1)):
            nbkt = ep_grid_get((la, gx + dgx, gy + dgy))
            if not nbkt:
                continue
            for a, xa, ya in bkt:
                for b, xb, yb in nbkt:
                    dx = xb - xa
                    if dx < 0.0: dx = -dx
                    if dx >= tol: continue
                    dy = yb - ya
                    if dy < 0.0: dy = -dy
                    if dy >= tol: continue
                    d = math.hypot(dx, dy)
                    if d <= 1e-4:
                        if (a ^ 1) != b or seg_lens[a >> 1] <= 1e-6:
                            ra, rb = find(a), find(b)
                            if ra != rb:
                                parent[ra] = rb
                    else:
                        near_append((d, a, b) if a < b else (d, b, a))

    if near_pairs:
        near_pairs.sort()
        comp_adj = defaultdict(set)
        for si, L in enumerate(seg_lens):
            if L <= 1e-6:
                continue
            ru, rv = find(si << 1), find((si << 1) | 1)
            if ru != rv:
                comp_adj[ru].add(rv)
                comp_adj[rv].add(ru)
        for _d, a, b in near_pairs:
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            adj_a = comp_adj.get(ra)
            if adj_a and rb in adj_a:
                continue
            adj_b = comp_adj.get(rb)
            if (len(adj_a) if adj_a else 0) < (len(adj_b) if adj_b else 0):
                small, big = ra, rb
            else:
                small, big = rb, ra
            parent[small] = big
            s_nbrs = comp_adj.pop(small, None)
            if s_nbrs:
                b_nbrs = comp_adj[big]
                for nb in s_nbrs:
                    if nb == big:
                        continue
                    nb_set = comp_adj.get(nb)
                    if nb_set is not None:
                        nb_set.discard(small)
                        nb_set.add(big)
                    b_nbrs.add(nb)
                b_nbrs.discard(small)
                b_nbrs.discard(big)

    # Spatial grid (2.0 mm cells) for exact via/pad endpoint & segment lookup
    inv_pcell = 0.5  # pcell = 2.0
    pt_grid_all = {}
    pt_grid_by_l = {}
    for i in range(n):
        gx = int(_floor(Px[i] * inv_pcell))
        gy = int(_floor(Py[i] * inv_pcell))
        ka = (gx, gy)
        ba = pt_grid_all.get(ka)
        if ba is None:
            pt_grid_all[ka] = [i]
        else:
            ba.append(i)
        kl = (Pl[i], gx, gy)
        bl = pt_grid_by_l.get(kl)
        if bl is None:
            pt_grid_by_l[kl] = [i]
        else:
            bl.append(i)

    seg_grid_by_l = None
    large_segs_by_l = None
    has_smd_pads = any(
        getattr(p, 'pad_type', '') != 'np_thru_hole' and not pad_is_plated_through(p)
        for p in (pads or ())
    )
    if has_smd_pads:
        seg_grid_by_l = {}
        large_segs_by_l = {}
        for idx_s, s in enumerate(segs):
            hw = (s.width or 0.0) * 0.5 + tol
            sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
            gx0 = int(_floor(((sx if sx < ex else ex) - hw) * inv_pcell))
            gx1 = int(_floor(((ex if sx < ex else sx) + hw) * inv_pcell))
            gy0 = int(_floor(((sy if sy < ey else ey) - hw) * inv_pcell))
            gy1 = int(_floor(((ey if sy < ey else sy) + hw) * inv_pcell))
            lyr_s = s.layer
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                lb = large_segs_by_l.get(lyr_s)
                if lb is None:
                    large_segs_by_l[lyr_s] = [idx_s]
                else:
                    lb.append(idx_s)
            else:
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        gk = (lyr_s, gx, gy)
                        gb = seg_grid_by_l.get(gk)
                        if gb is None:
                            seg_grid_by_l[gk] = [idx_s]
                        else:
                            gb.append(idx_s)

    from geometry_utils import via_copper_layers as _ncr_via_layers
    cu_layers = list(copper_layers) if copper_layers else sorted({Pl[i] for i in range(n)}) or ['F.Cu', 'B.Cu']
    for v in (vias or ()):
        vr = (getattr(v, 'size', 0.6) or 0.6) * 0.5 + tol
        vr_sq = vr * vr
        v_lyrs = set(_ncr_via_layers(v, cu_layers))
        gx0 = int(_floor((v.x - vr) * inv_pcell))
        gx1 = int(_floor((v.x + vr) * inv_pcell))
        gy0 = int(_floor((v.y - vr) * inv_pcell))
        gy1 = int(_floor((v.y + vr) * inv_pcell))
        r0 = -1
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bkt = pt_grid_all.get((gx, gy))
                if not bkt:
                    continue
                for idx_p in bkt:
                    if Pl[idx_p] in v_lyrs:
                        dx = Px[idx_p] - v.x
                        dy = Py[idx_p] - v.y
                        if dx * dx + dy * dy <= vr_sq:
                            if r0 < 0:
                                r0 = find(idx_p)
                            else:
                                rk = find(idx_p)
                                if rk != r0:
                                    parent[rk] = r0

    from check_drc import point_to_pad_distance as _ncr_pt_pad
    from beautify import _seg_pad_edge_dist_exact as _ncr_seg_pad
    max_seg_hw = max(((s.width or 0.0) * 0.5 for s in segs), default=0.0) + tol
    for p in (pads or ()):
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        pbx0, pby0, pbx1, pby1 = _pad_bbox_pad_repair(p)
        if pad_is_plated_through(p):
            from connectivity import pad_unflashed_layers as _ncr_unflashed
            from kicad_parser import pad_drill_capsule as _ncr_drill_cap
            _exp_th = _expand_pad_layers_fast(getattr(p, 'layers', None), cu_layers)
            _unfl_th = _ncr_unflashed(p, _exp_th)
            _dp1, _dp2, _dr = _ncr_drill_cap(p)
            gx0 = int(_floor((pbx0 - tol) * inv_pcell))
            gx1 = int(_floor((pbx1 + tol) * inv_pcell))
            gy0 = int(_floor((pby0 - tol) * inv_pcell))
            gy1 = int(_floor((pby1 + tol) * inv_pcell))
            r0 = -1
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bkt = pt_grid_all.get((gx, gy))
                    if not bkt:
                        continue
                    for idx_p in bkt:
                        px, py = Px[idx_p], Py[idx_p]
                        if px < pbx0 - tol or px > pbx1 + tol or py < pby0 - tol or py > pby1 + tol:
                            continue
                        _pl_ep = Pl[idx_p]
                        if _pl_ep not in _exp_th or _pl_ep in _unfl_th:
                            if _dr <= 0.0:
                                continue
                            _d_hit = max(0.0, _pt_seg_dist(px, py, _dp1[0], _dp1[1], _dp2[0], _dp2[1]) - _dr) <= tol
                        else:
                            _d_hit = _ncr_pt_pad(px, py, p, layer=_pl_ep) <= tol
                        if _d_hit:
                            if r0 < 0:
                                r0 = find(idx_p)
                            else:
                                rk = find(idx_p)
                                if rk != r0:
                                    parent[rk] = r0
        else:
            p_lyrs = _expand_pad_layers_fast(getattr(p, 'layers', None), cu_layers)
            if not p_lyrs:
                continue
            gx0_p = int(_floor((pbx0 - tol) * inv_pcell))
            gx1_p = int(_floor((pbx1 + tol) * inv_pcell))
            gy0_p = int(_floor((pby0 - tol) * inv_pcell))
            gy1_p = int(_floor((pby1 + tol) * inv_pcell))
            gx0_s = int(_floor((pbx0 - max_seg_hw) * inv_pcell))
            gx1_s = int(_floor((pbx1 + max_seg_hw) * inv_pcell))
            gy0_s = int(_floor((pby0 - max_seg_hw) * inv_pcell))
            gy1_s = int(_floor((pby1 + max_seg_hw) * inv_pcell))
            for pl in p_lyrs:
                r0 = -1
                for gx in range(gx0_p, gx1_p + 1):
                    for gy in range(gy0_p, gy1_p + 1):
                        bkt = pt_grid_by_l.get((pl, gx, gy))
                        if not bkt:
                            continue
                        for idx_p in bkt:
                            px, py = Px[idx_p], Py[idx_p]
                            if px < pbx0 - tol or px > pbx1 + tol or py < pby0 - tol or py > pby1 + tol:
                                continue
                            if _ncr_pt_pad(px, py, p, layer=pl) <= tol:
                                if r0 < 0:
                                    r0 = find(idx_p)
                                else:
                                    rk = find(idx_p)
                                    if rk != r0:
                                        parent[rk] = r0
                seen_s = set()
                for gx in range(gx0_s, gx1_s + 1):
                    for gy in range(gy0_s, gy1_s + 1):
                        sbkt = seg_grid_by_l.get((pl, gx, gy))
                        if not sbkt:
                            continue
                        for idx_s in sbkt:
                            if idx_s in seen_s:
                                continue
                            seen_s.add(idx_s)
                            s = segs[idx_s]
                            hw_t = (s.width or 0.0) * 0.5 + tol
                            sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
                            if ((ex if sx < ex else sx) < pbx0 - hw_t
                                    or (sx if sx < ex else ex) > pbx1 + hw_t
                                    or (ey if sy < ey else sy) < pby0 - hw_t
                                    or (sy if sy < ey else ey) > pby1 + hw_t):
                                continue
                            if _ncr_seg_pad(s, p, copper_layers=cu_layers) <= hw_t:
                                ep0 = idx_s << 1
                                if r0 < 0:
                                    r0 = find(ep0)
                                else:
                                    rk = find(ep0)
                                    if rk != r0:
                                        parent[rk] = r0
                for idx_s in large_segs_by_l.get(pl, ()):
                    if idx_s in seen_s:
                        continue
                    seen_s.add(idx_s)
                    s = segs[idx_s]
                    hw_t = (s.width or 0.0) * 0.5 + tol
                    sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
                    if ((ex if sx < ex else sx) < pbx0 - hw_t
                            or (sx if sx < ex else ex) > pbx1 + hw_t
                            or (ey if sy < ey else sy) < pby0 - hw_t
                            or (sy if sy < ey else ey) > pby1 + hw_t):
                        continue
                    if _ncr_seg_pad(s, p, copper_layers=cu_layers) <= hw_t:
                        ep0 = idx_s << 1
                        if r0 < 0:
                            r0 = find(ep0)
                        else:
                            rk = find(ep0)
                            if rk != r0:
                                parent[rk] = r0

    reps = {}
    rep_layers = {}
    ep_roots = [0] * n
    for i in range(n):
        r = find(i)
        ep_roots[i] = r
        if r not in reps:
            reps[r] = (Px[i], Py[i])
            rep_layers[r] = {Pl[i]}
        else:
            rep_layers[r].add(Pl[i])

    rep_grid = {}
    rep_grid_get = rep_grid.get
    rep_by_layer = {}
    for r, (cx, cy) in reps.items():
        rgx = int(_floor(cx))
        rgy = int(_floor(cy))
        item = (r, cx, cy)
        for rl in rep_layers[r]:
            gk = (rl, rgx, rgy)
            gb = rep_grid_get(gk)
            if gb is None:
                rep_grid[gk] = [item]
            else:
                gb.append(item)
            lb = rep_by_layer.get(rl)
            if lb is None:
                rep_by_layer[rl] = [item]
            else:
                lb.append(item)

    roots = list(reps.keys())
    V = len(roots)
    ridx = {r: k for k, r in enumerate(roots)}
    gpar = list(range(V))

    def gfind(x):
        p = gpar
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    edge_count = 0
    for idx_s, s in enumerate(segs):
        l2 = seg_l2[idx_s]
        if l2 <= 1e-12:
            continue
        i2 = idx_s << 1
        ra = ep_roots[i2]
        rb = ep_roots[i2 | 1]
        dx = seg_dx[idx_s]
        dy = seg_dy[idx_s]
        inv_l2 = 1.0 / l2
        sx = s.start_x; sy = s.start_y
        ex = s.end_x; ey = s.end_y
        sminx = (sx if sx < ex else ex) - tol
        smaxx = (ex if sx < ex else sx) + tol
        sminy = (sy if sy < ey else ey) - tol
        smaxy = (ey if sy < ey else sy) + tol
        gx0 = int(_floor(sminx))
        gx1 = int(_floor(smaxx))
        gy0 = int(_floor(sminy))
        gy1 = int(_floor(smaxy))
        interior = None
        layer_reps = rep_by_layer.get(s.layer)
        if layer_reps:
            from check_connected import point_on_segment as _rk_pos, points_match as _rk_pm
            _rk_slen = math.hypot(dx, dy)
            _rk_seg_tol = min(tol, 0.45 * _rk_slen) if _rk_slen > 1e-6 else tol
            _rk_end_tol = _rk_seg_tol if _rk_seg_tol > 1e-4 else 1e-4
            if _rk_slen > 1e-6:
                if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > len(layer_reps):
                    for (r, cx, cy) in layer_reps:
                        if r == ra or r == rb:
                            continue
                        if cx < sminx or cx > smaxx or cy < sminy or cy > smaxy:
                            continue
                        if (_rk_pos(cx, cy, sx, sy, ex, ey, _rk_seg_tol)
                                and not _rk_pm(cx, cy, sx, sy, _rk_end_tol)
                                and not _rk_pm(cx, cy, ex, ey, _rk_end_tol)):
                            t = ((cx - sx) * dx + (cy - sy) * dy) * inv_l2
                            if t < 0.0:
                                t = 0.0
                            elif t > 1.0:
                                t = 1.0
                            if interior is None:
                                interior = [(t, r)]
                            else:
                                interior.append((t, r))
                else:
                    lyr_s = s.layer
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            bkt = rep_grid_get((lyr_s, gx, gy))
                            if not bkt:
                                continue
                            for (r, cx, cy) in bkt:
                                if r == ra or r == rb:
                                    continue
                                if cx < sminx or cx > smaxx or cy < sminy or cy > smaxy:
                                    continue
                                if (_rk_pos(cx, cy, sx, sy, ex, ey, _rk_seg_tol)
                                        and not _rk_pm(cx, cy, sx, sy, _rk_end_tol)
                                        and not _rk_pm(cx, cy, ex, ey, _rk_end_tol)):
                                    t = ((cx - sx) * dx + (cy - sy) * dy) * inv_l2
                                    if t < 0.0:
                                        t = 0.0
                                    elif t > 1.0:
                                        t = 1.0
                                    if interior is None:
                                        interior = [(t, r)]
                                    else:
                                        interior.append((t, r))
        if not interior:
            edge_count += 1
            ru, rv = gfind(ridx[ra]), gfind(ridx[rb])
            if ru != rv:
                gpar[ru] = rv
        else:
            edge_count += len(interior) + 1
            u = gfind(ridx[ra])
            for _, r in interior:
                w_r = gfind(ridx[r])
                if u != w_r:
                    gpar[w_r] = u
            v = gfind(ridx[rb])
            if u != v:
                gpar[v] = u

    comps = len({gfind(k) for k in range(V)})
    val = edge_count - V + comps
    return val if val > 0 else 0


def _dangling_ep_only_layered(pcb_data, tol: float = _STUB_TOL, scope_net_ids=None):
    """Endpoints with NO other coincident segment endpoint, pad center, or via center
    on the same (net_id, layer) within ``tol`` and not inside a same-net+layer zone.
    Unlike ``_dangling_endpoints_layered``, this intentionally INCLUDES T-junctions
    landing on another same-net segment interior so host splitting can turn them into
    proper 3-way nodes for KiCad and quality/score.py."""
    from geometry_utils import via_copper_layers, PARTIAL_VIA_TYPES as _DEP_PARTIAL_VT
    from kicad_parser import Via as _DEP_ViaCls
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    cell = max(0.04, 2.0 * tol)
    _floor = math.floor
    _hypot = math.hypot
    _scope = set(scope_net_ids) if scope_net_ids is not None else None
    grid = defaultdict(list)

    for s in pcb_data.segments:
        nid_s = s.net_id
        if _scope is not None and nid_s not in _scope:
            continue
        lyr_s = s.layer
        sx, sy, ex, ey = s.start_x, s.start_y, s.end_x, s.end_y
        grid[(nid_s, lyr_s, int(_floor(sx / cell)), int(_floor(sy / cell)))].append((sx, sy))
        grid[(nid_s, lyr_s, int(_floor(ex / cell)), int(_floor(ey / cell)))].append((ex, ey))
    _pl_memo = {}
    for nid, pads in pcb_data.pads_by_net.items():
        if _scope is not None and nid not in _scope:
            continue
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            if pad_is_plated_through(p):
                p_layers = cu_layers
            else:
                _pl_k = tuple(getattr(p, 'layers', None) or ())
                p_layers = _pl_memo.get(_pl_k)
                if p_layers is None:
                    p_layers = expand_pad_layers(_pl_k, cu_layers)
                    _pl_memo[_pl_k] = p_layers
            if p_layers:
                px_p, py_p = p.global_x, p.global_y
                gx_p, gy_p = int(_floor(px_p / cell)), int(_floor(py_p / cell))
                for pl in p_layers:
                    grid[(nid, pl, gx_p, gy_p)].append((px_p, py_p))
    for v in pcb_data.vias:
        nid_v = v.net_id
        if _scope is not None and nid_v not in _scope:
            continue
        if type(v) is _DEP_ViaCls and getattr(v, 'via_type', 'through') not in _DEP_PARTIAL_VT:
            v_ls = cu_layers
        else:
            v_ls = via_copper_layers(v, cu_layers)
        if v_ls:
            vx_v, vy_v = v.x, v.y
            gx_v, gy_v = int(_floor(vx_v / cell)), int(_floor(vy_v / cell))
            for vl in v_ls:
                grid[(nid_v, vl, gx_v, gy_v)].append((vx_v, vy_v))

    zone_index = defaultdict(list)
    for z in pcb_data.zones:
        if z.net_id == 0 or (_scope is not None and z.net_id not in _scope):
            continue
        zone_index[(z.net_id, z.layer)].append(z.polygon)

    def count_ep(px, py, nid, layer):
        c = 0
        kx, ky = int(_floor(px / cell)), int(_floor(py / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (qx, qy) in grid.get((nid, layer, kx + dx, ky + dy), ()):
                    if _hypot(px - qx, py - qy) <= tol:
                        c += 1
                        if c >= 2:
                            return c
        return c

    def in_zone(px, py, nid, layer):
        return any(_point_in_polygon(px, py, poly) for poly in zone_index.get((nid, layer), ()))

    out = []
    seen = set()
    for s in pcb_data.segments:
        if _scope is not None and s.net_id not in _scope:
            continue
        for ep in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            key = (s.net_id, s.layer, round(ep[0], 4), round(ep[1], 4))
            if key in seen:
                continue
            seen.add(key)
            if count_ep(ep[0], ep[1], s.net_id, s.layer) < 2 and not in_zone(ep[0], ep[1], s.net_id, s.layer):
                out.append((ep[0], ep[1], s, s.net_id, s.layer))
    return out


def beautify_t_junction_split(pcb_data,
                              config=None,
                              scope_net_ids=None,
                              skip_net_ids=None,
                              readonly_seg_ids=None,
                              strict_check=False,
                              spatial_adapter=None,
                              max_time_s=None,
                              conservative=False):
    """Exact-clearance-gated T-junction host splitting with immediate per-edit
    trial commits so successive edits always validate against the live board
    (preventing cross-net shorts, stale host/branch races, via drops, and
    loop closures — Codex R1 P1 #1/#2/#3/#10, P2 #1).

    Returns (removed_segments, added_segments) without persistently mutating
    ``pcb_data.segments`` (caller applies atomically via ``_apply_beautify_step``).
    """
    import time as _tj_time
    _tj_deadline = (_tj_time.monotonic() + float(max_time_s)) if (max_time_s is not None and max_time_s > 0.0) else None
    _tj_timed_out = False
    from check_connected import check_net_connectivity as cnc
    from beautify import _sense_net_ids, _clears_extra_foreign_exact
    from pcb_modification import (
        _soft_joint_pairs,
        StrictRemovalModel,
    )
    from clearance_batch import (
        SpatialClearanceAdapter,
        IncrementalForeignSegCache,
        make_fast_exact_segment_clearance_checker,
    )
    from kicad_parser import pour_zones as _pour_zones
    from geometry_utils import via_copper_layers

    from beautify import (_resolve_beautify_tiers as _tj_resolve_tiers,
                          _clamp_config_layer_floor as _tj_clamp_cfg)
    nom_clr, eff_clr, has_desc, _nc, _nc_eff_tj, bec = _tj_resolve_tiers(config)
    config = _tj_clamp_cfg(config, nom_clr)
    _tc = (getattr(config, 'track_clearances', None) or None) if config else None
    sense_nets = _sense_net_ids(pcb_data)
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )

    def _is_prot(s):
        return (getattr(s, 'graphic', False) or is_immutable_copper(s)
                or (readonly_seg_ids is not None and id(s) in readonly_seg_ids))

    saved_segs = pcb_data.segments
    cur_segs = list(saved_segs)
    extra_foreign = defaultdict(list)
    _clears_holder = [None, None]

    _owned_adapter = spatial_adapter is None
    if _owned_adapter:
        spatial_adapter = SpatialClearanceAdapter(
            pcb_data,
            net_clearances=_nc,
            track_clearances=_tc,
            base_clearance=nom_clr,
            board_edge_clearance=bec,
            config=config,
        )
    else:
        spatial_adapter.sync_from_pcb(pcb_data)

    _trust_prev = getattr(pcb_data, '_foreign_seg_arr_trust', False)
    _inc_seg_cache = None
    _net_before_cache = {}
    _segs_by_net = defaultdict(list)
    for _s in cur_segs:
        _segs_by_net[_s.net_id].append(_s)
    _vias_by_net = defaultdict(list)
    for _v in pcb_data.vias:
        _vias_by_net[_v.net_id].append(_v)
    _zones_by_net = defaultdict(list)
    for _z in pcb_data.zones:
        _zones_by_net[_z.net_id].append(_z)
    from check_drc import filled_graphic_shapes as _tj_fg_shapes
    from beautify import _fg_degrades_foreign_shapes as _tj_fg_degrades
    _tj_fg_by_layer = defaultdict(list)
    for _sh in _tj_fg_shapes(pcb_data):
        _tj_fg_by_layer[_sh.layer].append(_sh)

    def clears(nid, x1, y1, x2, y2, layer, w, use_descended=False):
        try:
            idx_c = 1 if (use_descended and has_desc) else 0
            c_val = eff_clr if idx_c == 1 else nom_clr
            if _clears_holder[idx_c] is None:
                _clears_holder[idx_c] = make_fast_exact_segment_clearance_checker(
                    pcb_data, clearance=c_val, net_clearances=_nc,
                    board_edge_clearance=bec, config=config,
                    spatial_adapter=spatial_adapter)
            if not _clears_holder[idx_c](x1, y1, x2, y2, layer, nid, w):
                return False
            import single_ended_routing as _ser_tj
            if (_tc or getattr(pcb_data, '_pairwise_clearances', None) or not getattr(_ser_tj, '_SEG_DIST_EXACT', True)) and extra_foreign.get(layer):
                if not _clears_extra_foreign_exact(
                        extra_foreign, layer, nid, x1, y1, x2, y2, w, c_val,
                        net_clearances=_nc, config=config, pcb_data=pcb_data):
                    return False
            return True
        except Exception:
            return False

    removed = []
    added = []
    rem_ids = set()
    added_ids = set()

    def _commit_edit(rem_list, add_list, segs_by_nl):
        nonlocal cur_segs
        rset = {id(s) for s in rem_list}
        touched_nets = set()
        for s in rem_list:
            removed.append(s)
            rem_ids.add(id(s))
            touched_nets.add(s.net_id)
            nl = segs_by_nl.get((s.net_id, s.layer))
            if nl is not None:
                segs_by_nl[(s.net_id, s.layer)] = [x for x in nl if id(x) not in rset]
            ef = extra_foreign.get(s.layer)
            if ef:
                extra_foreign[s.layer] = [x for x in ef if id(x) not in rset]
        for ns in add_list:
            added.append(ns)
            added_ids.add(id(ns))
            touched_nets.add(ns.net_id)
            segs_by_nl[(ns.net_id, ns.layer)].append(ns)
            extra_foreign[ns.layer].append(ns)
        cur_segs = [s for s in cur_segs if id(s) not in rset] + list(add_list)
        pcb_data.segments = cur_segs
        from pcb_modification import bump_copper_epoch as _tj_bump_ep
        _tj_bump_ep(pcb_data)
        _add_sig = tuple(id(ns) for ns in add_list)
        for tn in touched_nets:
            _segs_by_net[tn] = [x for x in _segs_by_net[tn] if id(x) not in rset]
            _prev_nc = _net_before_cache.pop(tn, None)
            if _prev_nc is not None:
                _ps = _prev_nc.get('_pending_strict')
                if _ps is not None and _ps[0] == _add_sig:
                    _net_before_cache[tn] = {'strict': _ps[1]}
        for _oc in _net_before_cache.values():
            _oc.pop('conn', None)
            _oc.pop('conn_sf', None)
            _oc.pop('_cv', None)
            _oc.pop('_prev_trial_view', None)
            _oc.pop('_last_trial_view', None)
            _oc.pop('_other_segs_cache', None)
        for ns in add_list:
            _segs_by_net[ns.net_id].append(ns)
        _np_ok = False
        if _inc_seg_cache is not None:
            _inc_seg_cache.apply_splice(rem_list, add_list)
            _np_ok = True
        else:
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if spatial_adapter is not None and spatial_adapter.available:
            spatial_adapter.apply_splice(rem_list, add_list, numpy_synced=_np_ok)

    def _validate_moved_edit(nid, layer, bseg, h, nb, h1, h2, segs_by_nl,
                             already_phys_touch=False):
        """Full trial validation for any edit that moves a branch endpoint:
        exact clearance (nominal first, descended fallback), same-net clean,
        connectivity, via support, cycle-rank non-increase, soft-joint non-increase,
        and StrictRemovalModel (when strict_check=True)."""
        bw = nb.width if nb.width > 0 else 0.25
        _tiers = (False, True) if has_desc else (False,)
        if not any(clears(nid, nb.start_x, nb.start_y, nb.end_x, nb.end_y,
                          layer, bw, use_descended=ud) for ud in _tiers):
            return False
        other_ls = [s for s in segs_by_nl[(nid, layer)] if s is not bseg and s is not h]
        if _tj_fg_by_layer.get(layer):
            _tj_c = eff_clr if has_desc else nom_clr
            _tj_nc = _nc_eff_tj if has_desc else _nc
            if _tj_fg_degrades(_tj_fg_by_layer[layer], nid, [bseg, h], [nb, h1, h2],
                               _tj_c, net_clearances=_tj_nc, config=config, layer=layer):
                return False
        if not _same_net_clean_segs([nb], other_ls, (nb.start_x, nb.start_y), (nb.end_x, nb.end_y)):
            return False
        net_segs_cur = _segs_by_net[nid]
        vias_nid = _vias_by_net.get(nid, ())
        pads_nid = pcb_data.pads_by_net.get(nid, [])
        zones_nid = _zones_by_net.get(nid) or None
        _ncache = _net_before_cache.setdefault(nid, {})
        rem_pair = {id(bseg), id(h)}
        add_triple = (nb, h1, h2)
        # 1) Targeted via layer support (only checks vias touched by (bseg, h))
        if vias_nid:
            if not _via_support_preserved_fast(
                    vias_nid, net_segs_cur, pads_nid, zones_nid, cu_layers, (bseg, h), add_triple):
                return False
        trial_net = [s for s in net_segs_cur if s is not bseg and s is not h] + [h1, h2, nb]
        # 2) Never introduce a new soft joint
        before_soft = _ncache.get('soft')
        if before_soft is None:
            before_soft = _soft_joint_pairs(net_segs_cur, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {}))
            _ncache['soft'] = before_soft
        if _soft_joint_pairs(trial_net, vias_nid, pads_nid, _pv_cache=_ncache.setdefault('_sjp_pv', {})) - before_soft:
            return False
        # 3) Never close an open loop / increase cycle count (Codex R1 P1 #3)
        _has_pour = bool(_pour_zones(zones_nid))
        if not conservative:
            before_cyc = _ncache.get('cyc')
            if before_cyc is None:
                before_cyc = _fast_net_cyclomatic(net_segs_cur, vias_nid, pads_nid)
                _ncache['cyc'] = before_cyc
            if _fast_net_cyclomatic(trial_net, vias_nid, pads_nid) > before_cyc:
                return False
        if not _has_pour and (conservative or not already_phys_touch):
            before_rank = _ncache.get('rank')
            if before_rank is None:
                before_rank = _net_cycle_rank(net_segs_cur, vias_nid, pads_nid, copper_layers=cu_layers)
                _ncache['rank'] = before_rank
            if _net_cycle_rank(trial_net, vias_nid, pads_nid, copper_layers=cu_layers) > before_rank:
                return False
        # 4) Connectivity must not degrade (local proof fast path, cnc() fallback)
        if not _local_splice_preserves_connectivity(
                (bseg, h), add_triple, layer, other_ls,
                pads_nid, vias_nid, zones_nid, cu_layers):
            _tj_base_pcb, _tj_trial_pcb = _pour_trial_views(
                pcb_data, nid, zones_nid, rem_pair, add_triple, _ncache,
                need_base=(_ncache.get('conn') is None))
            b_conn = _ncache.get('conn')
            if b_conn is None:
                b_conn = cnc(nid, net_segs_cur, vias_nid, pads_nid, zones_nid, pcb_data=_tj_base_pcb)
                _ncache['conn'] = b_conn
            a_conn = cnc(nid, trial_net, vias_nid, pads_nid, zones_nid, pcb_data=_tj_trial_pcb)
            if (len(a_conn.get('disconnected_pads') or []) > len(b_conn.get('disconnected_pads') or [])
                    or (a_conn.get('num_components') or 1) > (b_conn.get('num_components') or 1)
                    or (b_conn.get('connected') and not a_conn.get('connected'))):
                return False
        # 5) StrictRemovalModel check when requested (most expensive — run last)
        _after_strict_val = None
        if strict_check and len(pads_nid) >= 2 and not _has_pour:
            _ro_set = frozenset(readonly_seg_ids) if readonly_seg_ids else frozenset()
            _wf = float(getattr(config, 'min_track_width', 0.0) or 0.0) if config else 0.0
            _ma = StrictRemovalModel(nid, trial_net, vias_nid, pads_nid,
                                     copper_layers=cu_layers, readonly_ids=_ro_set, web_floor=_wf)
            if not _ma.valid:
                return False
            _nids_new = {id(nb), id(h1), id(h2)}
            _nidxs = [ii for ii, ss in enumerate(trial_net) if id(ss) in _nids_new]
            if any(_ma.trial(frozenset(), frozenset(), (ii,))[0] for ii in _nidxs):
                return False
            before_strict = _ncache.get('strict')
            if before_strict is None:
                _mb = StrictRemovalModel(nid, net_segs_cur, vias_nid, pads_nid,
                                         copper_layers=cu_layers, readonly_ids=_ro_set, web_floor=_wf)
                if not _mb.valid:
                    return False
                before_strict = (True, len(_mb.greedy()[0]))
                _ncache['strict'] = before_strict
            _a_greedy = len(_ma.greedy()[0])
            if _a_greedy > before_strict[1]:
                return False
            _after_strict_val = (True, _a_greedy)
        _ncache['_pending_strict'] = ((id(h1), id(h2), id(nb)), _after_strict_val) if _after_strict_val is not None else None
        return True

    _aborted_tj = True
    try:
        pcb_data.segments = cur_segs
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        pcb_data._foreign_seg_arr_trust = True
        _inc_seg_cache = IncrementalForeignSegCache(pcb_data)

        segs_by_nl = defaultdict(list)
        for s in cur_segs:
            segs_by_nl[(s.net_id, s.layer)].append(s)

        # Up to 2 passes so newly split sub-hosts or chained T-junctions settle cleanly
        for _pass in range(2):
            if _tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline:
                _tj_timed_out = True
                break
            progress = False
            dangling = _dangling_ep_only_layered(pcb_data, tol=_STUB_TOL, scope_net_ids=scope_net_ids)
            for (x, y, bseg, nid, layer) in dangling:
                if _tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline:
                    _tj_timed_out = True
                    break
                if bseg is None or id(bseg) in rem_ids:
                    continue
                if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets:
                    continue
                if scope_net_ids is not None and nid not in scope_net_ids:
                    continue
                b_prot = _is_prot(bseg)
                bw = bseg.width if bseg.width > 0 else 0.25
                bx_other, by_other = (
                    (bseg.end_x, bseg.end_y)
                    if math.hypot(bseg.start_x - x, bseg.start_y - y) <= _TOL
                    else (bseg.start_x, bseg.start_y)
                )
                if math.hypot(bx_other - x, by_other - y) < 1e-4:
                    continue

                best_exact = None
                best_near = None
                for h in segs_by_nl.get((nid, layer), ()):
                    if h is bseg or id(h) in rem_ids or _is_prot(h):
                        continue
                    hw = h.width if h.width > 0 else 0.25
                    max_cap = (bw + hw) * 0.5 + 0.05
                    _h_gap = max_cap if max_cap >= 0.020 else 0.020
                    _hsx = h.start_x; _hex = h.end_x
                    if x < (_hsx if _hsx < _hex else _hex) - _h_gap or x > (_hex if _hsx < _hex else _hsx) + _h_gap:
                        continue
                    _hsy = h.start_y; _hey = h.end_y
                    if y < (_hsy if _hsy < _hey else _hey) - _h_gap or y > (_hey if _hsy < _hey else _hsy) + _h_gap:
                        continue
                    hdx = _hex - _hsx
                    hdy = _hey - _hsy
                    hL2 = hdx * hdx + hdy * hdy
                    if hL2 < 0.04 * 0.04:
                        continue
                    t = ((x - _hsx) * hdx + (y - _hsy) * hdy) / hL2
                    if t <= 0.0 or t >= 1.0:
                        continue
                    px = _hsx + t * hdx
                    py = _hsy + t * hdy
                    d = math.hypot(x - px, y - py)
                    d1 = math.hypot(px - _hsx, py - _hsy)
                    d2 = math.hypot(_hex - px, _hey - py)
                    if d <= 0.020 and d1 >= 0.02 and d2 >= 0.02:
                        if best_exact is None or d < best_exact[0]:
                            best_exact = (d, h, t, px, py)
                        continue
                    if not b_prot and d <= max_cap:
                        ray = _ray_seg_intersection(bx_other, by_other, x, y,
                                                    h.start_x, h.start_y, h.end_x, h.end_y,
                                                    max_ext=max_cap)
                        if ray is not None:
                            qx, qy, t_h, ext_d = ray
                            rd1 = math.hypot(qx - h.start_x, qy - h.start_y)
                            rd2 = math.hypot(h.end_x - qx, h.end_y - qy)
                            if rd1 >= 0.02 and rd2 >= 0.02:
                                if best_near is None or ext_d < best_near[0]:
                                    best_near = (ext_d, h, t_h, qx, qy)

                if best_exact is not None:
                    d, h, _t, px, py = best_exact
                    # Case 1: Branch endpoint is already strictly coincident with host (<= 0.005mm):
                    # Pure collinear split of host H at (px, py) moves zero copper and keeps branch untouched.
                    if d <= 0.005:
                        h1 = Segment(start_x=h.start_x, start_y=h.start_y, end_x=px, end_y=py,
                                     width=h.width, layer=h.layer, net_id=h.net_id)
                        h2 = Segment(start_x=px, start_y=py, end_x=h.end_x, end_y=h.end_y,
                                     width=h.width, layer=h.layer, net_id=h.net_id)
                        if _tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline:
                            _tj_timed_out = True
                            break
                        _commit_edit([h], [h1, h2], segs_by_nl)
                        progress = True
                        continue
                    # Case 2: 0.005 < d <= 0.020 and writable branch -> ray-extend (or <=0.035mm
                    # overshoot trim when no pad/via/branch is lost) to H with FULL trial checks!
                    if not b_prot:
                        ray = _ray_seg_intersection(bx_other, by_other, x, y,
                                                    h.start_x, h.start_y, h.end_x, h.end_y,
                                                    max_ext=0.05)
                        _is_retract = False
                        if ray is None and not conservative:
                            # Check tiny <=0.035mm overshoot retraction along bseg onto h
                            _bdx = x - bx_other
                            _bdy = y - by_other
                            _bL = math.hypot(_bdx, _bdy)
                            if _bL >= 0.06:
                                _bux, _buy = _bdx / _bL, _bdy / _bL
                                _hdx = h.end_x - h.start_x
                                _hdy = h.end_y - h.start_y
                                _den = _bux * _hdy - _buy * _hdx
                                if abs(_den) >= 1e-7:
                                    _rx = h.start_x - x
                                    _ry = h.start_y - y
                                    _se = (_rx * _hdy - _ry * _hdx) / _den
                                    _th = (_rx * _buy - _ry * _bux) / _den
                                    if -0.035 <= _se < -1e-4 and 0.0 < _th < 1.0:
                                        _qx = x + _se * _bux
                                        _qy = y + _se * _buy
                                        if math.hypot(_qx - bx_other, _qy - by_other) >= 0.02:
                                            ray = (_qx, _qy, _th, abs(_se))
                                            _is_retract = True
                        if ray is not None:
                            qx, qy, _th, _ed = ray
                            rd1 = math.hypot(qx - h.start_x, qy - h.start_y)
                            rd2 = math.hypot(h.end_x - qx, h.end_y - qy)
                            if rd1 >= 0.02 and rd2 >= 0.02:
                                # If retracting an overshoot tip [Q..E], verify no unrelated pad/via/track
                                # touched ANY part of the retracted segment [Q..E] without preserving
                                # physical contact on kept nb (Codex R1 #4).
                                nb = Segment(start_x=bx_other, start_y=by_other,
                                             end_x=qx, end_y=qy, width=bw, layer=layer, net_id=nid)
                                _retract_ok = True
                                if _is_retract:
                                    from beautify import _seg_pad_edge_dist_exact as _tj_sp_exact
                                    from geometry_utils import segment_to_segment_distance as _tj_s2s
                                    _retract_tip = Segment(start_x=qx, start_y=qy, end_x=x, end_y=y,
                                                           width=bw, layer=layer, net_id=nid)
                                    for _ov in _vias_by_net.get(nid, ()):
                                        if layer in via_copper_layers(_ov, cu_layers):
                                            _vr = (getattr(_ov, 'size', 0.6) or 0.6) / 2.0
                                            if _pt_seg_dist(_ov.x, _ov.y, qx, qy, x, y) <= _vr + bw / 2.0 + 0.02:
                                                if _pt_seg_dist(_ov.x, _ov.y, bx_other, by_other, qx, qy) > _vr + bw / 2.0 - 1e-4:
                                                    _retract_ok = False; break
                                    if _retract_ok:
                                        for _op in pcb_data.pads_by_net.get(nid, ()):
                                            if getattr(_op, 'pad_type', '') == 'np_thru_hole':
                                                continue
                                            if _tj_sp_exact(_retract_tip, _op, copper_layers=cu_layers) <= bw / 2.0 + 0.02:
                                                if _tj_sp_exact(nb, _op, copper_layers=cu_layers, fail_closed_contact=True) > bw / 2.0 - 1e-4:
                                                    _retract_ok = False; break
                                    if _retract_ok:
                                        for _os in segs_by_nl.get((nid, layer), ()):
                                            if _os is bseg or _os is h or id(_os) in rem_ids:
                                                continue
                                            _owh = (_os.width or bw) / 2.0
                                            if _tj_s2s(qx, qy, x, y, _os.start_x, _os.start_y, _os.end_x, _os.end_y) <= _owh + bw / 2.0 + 0.02:
                                                if _tj_s2s(bx_other, by_other, qx, qy, _os.start_x, _os.start_y, _os.end_x, _os.end_y) > _owh + bw / 2.0 - 1e-4:
                                                    _retract_ok = False; break
                                if _retract_ok:
                                    h1 = Segment(start_x=h.start_x, start_y=h.start_y, end_x=qx, end_y=qy,
                                                 width=h.width, layer=h.layer, net_id=h.net_id)
                                    h2 = Segment(start_x=qx, start_y=qy, end_x=h.end_x, end_y=h.end_y,
                                                 width=h.width, layer=h.layer, net_id=h.net_id)
                                    _phys_touch = (d <= 0.025 and d < (h.width or 0.25) * 0.5 - 1e-4)
                                    _v_ok = _validate_moved_edit(nid, layer, bseg, h, nb, h1, h2, segs_by_nl,
                                                                 already_phys_touch=_phys_touch)
                                    if _tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline:
                                        _tj_timed_out = True
                                        break
                                    if _v_ok:
                                        _commit_edit([h, bseg], [h1, h2, nb], segs_by_nl)
                                        progress = True
                                        continue
                    continue

                if best_near is not None and not b_prot:
                    _ext_d, h, _t_h, qx, qy = best_near
                    nb = Segment(start_x=bx_other, start_y=by_other,
                                 end_x=qx, end_y=qy, width=bw, layer=layer, net_id=nid)
                    h1 = Segment(start_x=h.start_x, start_y=h.start_y, end_x=qx, end_y=qy,
                                 width=h.width, layer=h.layer, net_id=h.net_id)
                    h2 = Segment(start_x=qx, start_y=qy, end_x=h.end_x, end_y=h.end_y,
                                 width=h.width, layer=h.layer, net_id=h.net_id)
                    _v_ok2 = _validate_moved_edit(nid, layer, bseg, h, nb, h1, h2, segs_by_nl)
                    if _tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline:
                        _tj_timed_out = True
                        break
                    if _v_ok2:
                        _commit_edit([h, bseg], [h1, h2, nb], segs_by_nl)
                        progress = True
            if _tj_timed_out or not progress:
                break
        if _tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline:
            _tj_timed_out = True
        if not _tj_timed_out:
            _aborted_tj = False

    finally:
        seen_r = set()
        removed_dedup = []
        for s in removed:
            if id(s) not in seen_r and id(s) not in added_ids:
                seen_r.add(id(s))
                removed_dedup.append(s)
        added_dedup = [s for s in added if id(s) not in rem_ids]
        pcb_data.segments = saved_segs
        if removed or added:
            from pcb_modification import bump_copper_epoch as _tj_bump_ep_fin
            _tj_bump_ep_fin(pcb_data)
        pcb_data._foreign_seg_arr_trust = _trust_prev
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if not _tj_timed_out and _tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline:
            _tj_timed_out = True
            _aborted_tj = True
        if not _owned_adapter and spatial_adapter is not None:
            if _aborted_tj:
                spatial_adapter.sync_from_pcb(pcb_data, force=True)
            elif spatial_adapter.available and (added_dedup or removed_dedup):
                spatial_adapter.apply_splice(added_dedup, removed_dedup)

    if _tj_timed_out or (_tj_deadline is not None and _tj_time.monotonic() >= _tj_deadline):
        return [], []
    return removed_dedup, added_dedup

def run_beautify_stub_repair(pcb_data,
                             scope_net_ids=None,
                             skip_net_ids=None,
                             config=None,
                             gap=0.15,
                             max_extend=0.05,
                             readonly_seg_ids=None,
                             spatial_adapter=None):
    """Convenience wrapper matching run_beautify's signature shape."""
    return beautify_stub_repair(pcb_data,
                                config=config,
                                scope_net_ids=scope_net_ids,
                                skip_net_ids=skip_net_ids,
                                gap=gap,
                                max_extend=max_extend,
                                readonly_seg_ids=readonly_seg_ids,
                                spatial_adapter=spatial_adapter)

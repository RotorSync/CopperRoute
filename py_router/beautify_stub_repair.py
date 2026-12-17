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


def _dangling_endpoints_layered(pcb_data, tol: float = _STUB_TOL):
    """Per-(net_id, layer) dangling segment endpoints: endpoints connecting to no
    other same-net copper ON THE SAME LAYER (segment endpoint / pad center /
    layer-spanning via center / same-net T-junction within ``tol``) and not
    inside a same-net+layer zone. Returns list of (x, y, seg, net_id, layer)."""
    from geometry_utils import via_copper_layers
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    cell = max(0.04, 2.0 * tol)
    grid = defaultdict(list)

    def gkey(nid, layer, px, py):
        return (nid, layer, int(math.floor(px / cell)), int(math.floor(py / cell)))

    def add_pt(nid, layer, px, py):
        grid[gkey(nid, layer, px, py)].append((px, py))

    segs_by_net_layer = defaultdict(list)
    for s in pcb_data.segments:
        add_pt(s.net_id, s.layer, s.start_x, s.start_y)
        add_pt(s.net_id, s.layer, s.end_x, s.end_y)
        segs_by_net_layer[(s.net_id, s.layer)].append(s)
    for nid, pads in pcb_data.pads_by_net.items():
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            if pad_is_plated_through(p):
                p_layers = cu_layers
            else:
                p_layers = expand_pad_layers(getattr(p, 'layers', None) or (), cu_layers)
            for pl in p_layers:
                add_pt(nid, pl, p.global_x, p.global_y)
    for v in pcb_data.vias:
        for vl in via_copper_layers(v, cu_layers):
            add_pt(v.net_id, vl, v.x, v.y)

    tcell = 2.0
    tgrid = defaultdict(list)
    for (nid, layer), segs in segs_by_net_layer.items():
        for s in segs:
            gx0 = int(math.floor((min(s.start_x, s.end_x) - tol) / tcell))
            gx1 = int(math.floor((max(s.start_x, s.end_x) + tol) / tcell))
            gy0 = int(math.floor((min(s.start_y, s.end_y) - tol) / tcell))
            gy1 = int(math.floor((max(s.start_y, s.end_y) + tol) / tcell))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    tgrid[(nid, layer, gx, gy)].append(s)

    def count_near(px, py, net_id, layer):
        c = 0
        kx = int(math.floor(px / cell))
        ky = int(math.floor(py / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (qx, qy) in grid.get((net_id, layer, kx + dx, ky + dy), ()):
                    if math.hypot(px - qx, py - qy) <= tol:
                        c += 1
                        if c >= 2:
                            return c
        tkx, tky = int(math.floor(px / tcell)), int(math.floor(py / tcell))
        for o in tgrid.get((net_id, layer, tkx, tky), ()):
            if (math.hypot(px - o.start_x, py - o.start_y) <= tol
                    or math.hypot(px - o.end_x, py - o.end_y) <= tol):
                continue
            if _pt_seg_dist(px, py, o.start_x, o.start_y, o.end_x, o.end_y) <= tol:
                c += 1
                if c >= 2:
                    return c
        return c

    zone_index = defaultdict(list)
    for z in pcb_data.zones:
        if z.net_id == 0:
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


def _in_pad(p, x, y, w=0.0, layer=None, copper_layers=None):
    from check_drc import point_to_pad_distance
    if getattr(p, 'pad_type', '') == 'np_thru_hole':
        return False
    if layer is not None and not pad_is_plated_through(p):
        p_layers = expand_pad_layers(getattr(p, 'layers', None) or (), copper_layers or ['F.Cu', 'B.Cu'])
        if layer not in p_layers:
            return False
    return point_to_pad_distance(x, y, p) <= (w / 2.0) + 0.02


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


def _anchored_at(pcb_data, x, y, nid, tol=_STUB_TOL, layer=None, seg_w=0.0, copper_layers=None):
    """True when (x, y) is anchored on a layer-valid same-net pad or via copper."""
    from check_drc import point_to_pad_distance
    from geometry_utils import via_copper_layers
    cu = copper_layers or list(getattr(getattr(pcb_data, 'board_info', None),
                                       'copper_layers', None) or ['F.Cu', 'B.Cu'])
    hw = (seg_w or 0.0) / 2.0
    for p in pcb_data.pads_by_net.get(nid, []):
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        if layer is not None and not pad_is_plated_through(p):
            if layer not in expand_pad_layers(getattr(p, 'layers', None) or (), cu):
                continue
        if math.hypot(p.global_x - x, p.global_y - y) <= tol:
            return True
        if point_to_pad_distance(x, y, p) <= hw + tol:
            return True
    for v in pcb_data.vias:
        if v.net_id != nid:
            continue
        if layer is not None and layer not in via_copper_layers(v, cu):
            continue
        vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
        if math.hypot(v.x - x, v.y - y) <= vr + hw + tol:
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
    while True:
        nbrs = [s for s in _nbrs_at(segs, *cur, nid, layer) if id(s) not in visited]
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
        deg = len(_nbrs_at(segs, *cur, nid, layer))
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
    return _same_net_segments_clean(cand_segs, other_same_net_layer_segs, (anchor_a, anchor_c), tol=0.025)


def beautify_stub_repair(pcb_data,
                         config=None,
                         scope_net_ids=None,
                         skip_net_ids=None,
                         gap=0.15,
                         max_extend=0.05,
                         readonly_seg_ids=None,
                         phase1_only=False,
                         strict_check=False):
    """PASS 3 -- stub repair: Class B pad/via center re-embed + gap-pair
    completion + safe spur trim.

    Returns (removed_segments, added_segments). Conservative: every removal is
    gated per-net on check_net_connectivity equal-or-better; every addition on
    the exact clearance kernels (foreign pad/seg/via/hole + keepout + edge +
    earlier additions in this pass).
    """
    from check_drc import point_to_pad_distance
    from check_connected import check_net_connectivity as cnc
    from beautify_jog import (_octolinear_intermediates, _pt_to_polyline_dist)
    from beautify import _sense_net_ids, _clears_extra_foreign_exact
    from geometry_utils import via_copper_layers
    from pcb_modification import _make_exact_segment_clearance_checker

    clr = getattr(config, 'clearance', 0.1) if config else 0.1
    bec = getattr(config, 'board_edge_clearance', 0.0) or 0.0
    _nc = (getattr(config, 'net_clearances', None) or None) if config else None
    sense_nets = _sense_net_ids(pcb_data)
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    extra_foreign = defaultdict(list)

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
    _clears_holder = [None]

    def _refresh_cache():
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        _clears_holder[0] = None

    def clears(nid, x1, y1, x2, y2, layer, w):
        try:
            if _clears_holder[0] is None:
                _clears_holder[0] = _make_exact_segment_clearance_checker(
                    pcb_data, clearance=clr, net_clearances=_nc,
                    board_edge_clearance=bec, config=config)
            if not _clears_holder[0](x1, y1, x2, y2, layer, nid, w):
                return False
            if not _clears_extra_foreign_exact(
                    extra_foreign, layer, nid, x1, y1, x2, y2, w, clr,
                    net_clearances=_nc, config=config):
                return False
            return True
        except Exception:
            return False

    try:
      pcb_data.segments = cur_segs
      _refresh_cache()

      # ---- Phase 1: Class B off-center pad/via landing repair -> exact center ----
      # Respect max_extend <= 0 (caller explicitly disabled Phase 1 extension/re-embed).
      # Run up to 2 passes so a single segment whose BOTH ends land off-center on
      # two pads gets both ends centered cleanly.
      done = set()
      _n_p1_passes = 2 if max_extend > 0.0 else 0
      for _p1_pass in range(_n_p1_passes):
       dang_p1 = _dangling_endpoints_layered(pcb_data)
       _p1_progress = False
       for (x, y, o, nid, layer) in dang_p1:
        key = (nid, layer, round(x, 4), round(y, 4))
        if key in done:
            continue
        if o is None or id(o) in replaced_ids or _is_prot(o):
            continue
        if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets:
            continue
        if scope_net_ids is not None and nid not in scope_net_ids:
            continue
        w = o.width if o.width > 0 else 0.25

        # Find containing same-net pad or layer-valid via (Codex #8)
        tgt_pad = None
        tgt_via = None
        for p in pcb_data.pads_by_net.get(nid, []):
            if _in_pad(p, x, y, w=w, layer=layer, copper_layers=cu_layers):
                tgt_pad = p
                break
        if tgt_pad is None:
            for v in pcb_data.vias:
                if (v.net_id == nid and layer in via_copper_layers(v, cu_layers)
                        and math.hypot(x - v.x, y - v.y) <= v.size / 2.0 + w / 2.0 + 0.02):
                    tgt_via = v
                    break
        if tgt_pad is None and tgt_via is None:
            continue

        tx_, ty_ = (tgt_pad.global_x, tgt_pad.global_y) if tgt_pad is not None else (tgt_via.x, tgt_via.y)
        if math.hypot(x - tx_, y - ty_) <= 0.015:
            continue  # already centered within score.py's 0.02mm tolerance

        def _pt_outside_tgt(px, py):
            if tgt_pad is not None:
                return point_to_pad_distance(px, py, tgt_pad) > 0.02
            return math.hypot(px - tgt_via.x, py - tgt_via.y) > tgt_via.size / 2.0 + 0.02

        fx, fy = (o.end_x, o.end_y) if math.hypot(o.start_x - x, o.start_y - y) <= _TOL else (o.start_x, o.start_y)
        net_segs_cur = [s for s in cur_segs if s.net_id == nid]
        layer_segs_cur = [s for s in net_segs_cur if s.layer == layer]
        vias_nid = [v for v in pcb_data.vias if v.net_id == nid]
        pads_nid = pcb_data.pads_by_net.get(nid, [])
        zones_nid = [z for z in pcb_data.zones if z.net_id == nid] or None
        layer_vias_other = [v for v in vias_nid
                            if v is not tgt_via and layer in via_copper_layers(v, cu_layers)]
        layer_pads_other = [p for p in pads_nid
                            if p is not tgt_pad and getattr(p, 'pad_type', '') != 'np_thru_hole'
                            and (pad_is_plated_through(p)
                                 or layer in expand_pad_layers(getattr(p, 'layers', None) or (), cu_layers))]

        def _pt_outside_all_anchors(px, py):
            if not _pt_outside_tgt(px, py):
                return False
            for _op in layer_pads_other:
                if point_to_pad_distance(px, py, _op) <= 0.02:
                    return False
            for _ov in layer_vias_other:
                if math.hypot(px - _ov.x, py - _ov.y) <= (getattr(_ov, 'size', 0.6) or 0.6) / 2.0 + 0.02:
                    return False
            return True

        # Build 1-segment ([o], F) and up to 3-segment walkback when F is a
        # simple degree-2 non-anchor joint (handles short terminal legs whose
        # F sits inside or too close to the pad/via to place an outside elbow).
        attempts = [([o], (fx, fy), [(fx, fy), (x, y)])]
        _w_chain = [o]
        _w_pts = [(x, y), (fx, fy)]
        _w_cur = (fx, fy)
        for _w_step in range(2):
            if _anchored_at(pcb_data, _w_cur[0], _w_cur[1], nid, layer=layer, seg_w=w,
                            copper_layers=cu_layers):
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
        from check_weird import via_support_parts as _via_support_parts
        chosen_rem = None
        chosen_add = None
        before_via_sup = None
        before_strict_n = None
        before_soft_pairs = None

        for rem_list, anchor_A, orig_poly in attempts:
            ax, ay = anchor_A
            if not _pt_outside_tgt(ax, ay):
                continue
            rem_local_ids = {id(r) for r in rem_list}
            # Full contact inventory along the ENTIRE removed chain (Codex #4, G):
            # 1) Body-to-body same-layer track contacts. NEVER exempt contact near
            # the MOVED endpoint (x, y); exempt ONLY strict physical contact at the
            # preserved endpoint anchor_A and verify replacement keeps that contact.
            other_layer_segs = [s for s in layer_segs_cur if id(s) not in rem_local_ids]
            has_t = False
            _branches_at_A = []
            for osg in other_layer_segs:
                ow_h = (osg.width or w) / 2.0
                _touched_chain = False
                for _idx_r, rs in enumerate(rem_list):
                    d_or, _po, _pr = _bsr_seg_closest(osg, rs)
                    if d_or <= ow_h + (rs.width or w) / 2.0 + 0.01:
                        _touched_chain = True
                        at_end_A = (_idx_r == len(rem_list) - 1
                                    and _pt_seg_dist(ax, ay, osg.start_x, osg.start_y, osg.end_x, osg.end_y)
                                    <= ow_h + (rs.width or w) / 2.0 - 1e-4)
                        if not at_end_A:
                            has_t = True
                            break
                if has_t:
                    break
                if _touched_chain:
                    _branches_at_A.append(osg)
            if has_t:
                continue

            # 2) Same-layer via & pad copper contacts along removed chain (Codex #4, #5)
            # Permit an existing endpoint-cap/barrel attachment ONLY at the preserved end anchor_A.
            _chain_anchor_blocked = False
            _vias_at_A = set()
            for _v in layer_vias_other:
                _vr = (getattr(_v, 'size', 0.6) or 0.6) / 2.0
                _at_A = math.hypot(_v.x - ax, _v.y - ay) <= _vr + w / 2.0 + 0.01
                if _at_A:
                    _vias_at_A.add(id(_v))
                for _idx_r, rs in enumerate(rem_list):
                    if _at_A and _idx_r == len(rem_list) - 1:
                        continue
                    if _pt_seg_dist(_v.x, _v.y, rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= _vr + (rs.width or w) / 2.0 + 0.025:
                        _chain_anchor_blocked = True
                        break
                if _chain_anchor_blocked:
                    break
            if _chain_anchor_blocked:
                continue

            _pads_at_A = set()
            for _p in layer_pads_other:
                _at_A = point_to_pad_distance(ax, ay, _p) <= w / 2.0 - 1e-4
                if _at_A:
                    _pads_at_A.add(id(_p))
                for _idx_r, rs in enumerate(rem_list):
                    if _at_A and _idx_r == len(rem_list) - 1:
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
                if dev > max_allowed_dev:
                    continue
                c_pts = [(ax, ay), (bx, by), (tx_, ty_)]
                edir = _real_entry_dir(c_pts)
                c_good = _is_good_entry(edir)
                if orig_good and not c_good:
                    continue
                cand_paths.append((0 if c_good else 1, 1, round(dev, 4), l1 + l2, c_pts))

            cand_paths.sort(key=lambda c: (c[0], c[1], c[2], c[3]))

            before_conn = None
            for (_kind, _ce, _dev, _tot, pts) in cand_paths:
                nsegs = []
                ok = True
                for q in range(len(pts) - 1):
                    px0, py0 = pts[q]
                    px1, py1 = pts[q + 1]
                    if math.hypot(px1 - px0, py1 - py0) < 1e-4:
                        ok = False
                        break
                    if not clears(nid, px0, py0, px1, py1, layer, w):
                        ok = False
                        break
                    nsegs.append(Segment(start_x=px0, start_y=py0,
                                         end_x=px1, end_y=py1,
                                         width=w, layer=layer, net_id=nid))
                if not ok or not nsegs:
                    continue
                if not _same_net_clean_segs(nsegs, other_layer_segs, anchor_A, (tx_, ty_)):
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
                    else:
                        if any(_pt_seg_dist(_v.x, _v.y, ns.start_x, ns.start_y, ns.end_x, ns.end_y)
                               <= _vr + w / 2.0 + 0.025 for ns in nsegs):
                            _sw_hit = True
                            break
                if not _sw_hit:
                    for _p in layer_pads_other:
                        if id(_p) in _pads_at_A:
                            if _seg_pad_edge_dist_exact(nsegs[0], _p) > w / 2.0 - 1e-4:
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
                # Per-net connectivity gate
                if before_conn is None:
                    before_conn = cnc(nid, net_segs_cur, vias_nid, pads_nid, zones_nid, pcb_data=pcb_data)
                trial_net_segs = [s for s in net_segs_cur if id(s) not in rem_local_ids] + nsegs
                after_conn = cnc(nid, trial_net_segs, vias_nid, pads_nid, zones_nid, pcb_data=pcb_data)
                bd = len(before_conn.get('disconnected_pads') or [])
                ad = len(after_conn.get('disconnected_pads') or [])
                bc = before_conn.get('num_components') or 1
                ac = after_conn.get('num_components') or 1
                if ad > bd or ac > bc or (before_conn.get('connected') and not after_conn.get('connected')):
                    continue
                # Via-support grade preservation (Codex #4): never drop any supported layer on any via
                if vias_nid:
                    if before_via_sup is None:
                        before_via_sup = []
                        for _v in vias_nid:
                            _sp, _fx, _bs = _via_support_parts(_v, net_segs_cur, pads_nid, zones_nid or [], cu_layers)
                            before_via_sup.append(_fx | set(_bs.values()))
                    _via_worse = False
                    for _vi, _v in enumerate(vias_nid):
                        _sp, _fx, _bs = _via_support_parts(_v, trial_net_segs, pads_nid, zones_nid or [], cu_layers)
                        _sup_a = _fx | set(_bs.values())
                        if not (before_via_sup[_vi] <= _sup_a):
                            _via_worse = True
                            break
                    if _via_worse:
                        continue
                # Post-collapse strict contract gate (Codex #6): when strict_check=True,
                # verify replacement introduces no newly strictly-removable copper or new soft joints.
                from kicad_parser import pour_zones as _bsr_pour_zones
                if strict_check and len(pads_nid) >= 2 and not _bsr_pour_zones(zones_nid):
                    from pcb_modification import StrictRemovalModel, _soft_joint_pairs
                    _ro_set = frozenset(readonly_seg_ids) if readonly_seg_ids else frozenset()
                    if before_soft_pairs is None:
                        before_soft_pairs = _soft_joint_pairs(net_segs_cur, vias_nid, pads_nid)
                    if _soft_joint_pairs(trial_net_segs, vias_nid, pads_nid) - before_soft_pairs:
                        continue
                    _wf = float(getattr(config, 'min_track_width', 0.0) or 0.0) if config else 0.0
                    _m_after = StrictRemovalModel(nid, trial_net_segs, vias_nid, pads_nid,
                                                  copper_layers=cu_layers,
                                                  readonly_ids=_ro_set,
                                                  web_floor=_wf)
                    if _m_after.valid:
                        _new_ids = {id(ns) for ns in nsegs}
                        _new_idxs = [idx_s for idx_s, s_t in enumerate(trial_net_segs) if id(s_t) in _new_ids]
                        if any(_m_after.trial(frozenset(), frozenset(), (idx_s,))[0] for idx_s in _new_idxs):
                            continue
                        if before_strict_n is None:
                            _m_before = StrictRemovalModel(nid, net_segs_cur, vias_nid, pads_nid,
                                                           copper_layers=cu_layers,
                                                           readonly_ids=_ro_set,
                                                           web_floor=_wf)
                            before_strict_n = len(_m_before.greedy()[0]) if _m_before.valid else 0
                        if len(_m_after.greedy()[0]) > before_strict_n:
                            continue
                chosen_rem = rem_list
                chosen_add = nsegs
                break

            if chosen_rem is not None:
                break

        if chosen_rem is not None and chosen_add is not None:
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
            _refresh_cache()
            nets_changed.add(nid)
            done.add(key)
            done.add((nid, layer, round(tx_, 4), round(ty_, 4)))
            _p1_progress = True
       if not _p1_progress:
           break

      # ---- Phase 2: gap-pair completion (same-net+layer dangling pairs) ----
      if phase1_only:
          dang_p2 = []
      else:
          dang_p2 = _dangling_endpoints_layered(pcb_data)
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
            for s in l_list:
                hw = (s.width or 0.2) / 2.0 + 0.05
                gx0 = int(math.floor((min(s.start_x, s.end_x) - hw) / cell_sz))
                gx1 = int(math.floor((max(s.start_x, s.end_x) + hw) / cell_sz))
                gy0 = int(math.floor((min(s.start_y, s.end_y) - hw) / cell_sz))
                gy1 = int(math.floor((max(s.start_y, s.end_y) + hw) / cell_sz))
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
        # Via barrel physical overlap (>0) wired directly into g's REAL via_point_ids (Codex I)!
        via_pt_ids = g.get('via_point_ids') or {}
        via_fallback_base = 2 * len(nsegs) + 1000000
        # Build spatial lookup per layer for via queries too
        v_sgrids = {}
        if nvias:
            for l_nm, l_list in by_layer.items():
                sg = defaultdict(list)
                for s in l_list:
                    hw = (s.width or 0.2) / 2.0 + 0.5
                    gx0 = int(math.floor((min(s.start_x, s.end_x) - hw) / cell_sz))
                    gx1 = int(math.floor((max(s.start_x, s.end_x) + hw) / cell_sz))
                    gy0 = int(math.floor((min(s.start_y, s.end_y) - hw) / cell_sz))
                    gy1 = int(math.floor((max(s.start_y, s.end_y) + hw) / cell_sz))
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            sg[(gx, gy)].append(s)
                v_sgrids[l_nm] = sg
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
                if not sg:
                    continue
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        for s in sg.get((gx, gy), ()):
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
            _refresh_cache()
            # Invalidate the ENTIRE net across ALL layers (Codex #12)
            net_graph_cache.pop(nid1, None)
            nets_changed.add(nid1)
            used.add(k1)
            used.add(k2)
            done.add(k1)
            done.add(k2)

      # ---- Phase 3: safe spur trim (branch/free chains only) ----
      seg_index, seg_cell = _build_seg_index(pcb_data)
      dang_p3 = [] if phase1_only else _dangling_endpoints_layered(pcb_data)
      done = set()
      for (x, y, o, nid, layer) in dang_p3:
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
        vv = [v for v in pcb_data.vias if v.net_id == nid]
        pp = pcb_data.pads_by_net.get(nid, [])
        zz = [z for z in pcb_data.zones if z.net_id == nid]
        net_before_segs = [s for s in cur_segs if s.net_id == nid]
        net_after_segs = [s for s in kept if s.net_id == nid]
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
                for idx_l, sl in enumerate(seg_list):
                    hw = (sl.width or 0.2) / 2.0 + 0.05
                    for gx in range(int(math.floor((min(sl.start_x, sl.end_x) - hw) / 1.0)),
                                    int(math.floor((max(sl.start_x, sl.end_x) + hw) / 1.0)) + 1):
                        for gy in range(int(math.floor((min(sl.start_y, sl.end_y) - hw) / 1.0)),
                                        int(math.floor((max(sl.start_y, sl.end_y) + hw) / 1.0)) + 1):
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
            for _p in pp:
                if getattr(_p, 'pad_type', '') == 'np_thru_hole':
                    continue
                if not pad_is_plated_through(_p):
                    if layer not in expand_pad_layers(getattr(_p, 'layers', None) or (), cu_layers):
                        continue
                if any(_p3_pad_dist(_rs, _p) <= (_rs.width or 0.2) / 2.0 + 0.01 for _rs in chain):
                    _p3_body_hit = True
                    break
        if _p3_body_hit:
            continue
        # Reject any trim that worsens via layer support (Codex #5)
        if vv:
            from check_weird import via_support_parts as _p3_via_sup
            _p3_via_worse = False
            for _v in vv:
                _sp_b, _fx_b, _bs_b = _p3_via_sup(_v, net_before_segs, pp, zz, cu_layers)
                _sp_a, _fx_a, _bs_a = _p3_via_sup(_v, net_after_segs, pp, zz, cu_layers)
                if not ((_fx_b | set(_bs_b.values())) <= (_fx_a | set(_bs_a.values()))):
                    _p3_via_worse = True
                    break
            if _p3_via_worse:
                continue
        before = cnc(nid, net_before_segs, vv, pp, zz or None, pcb_data=pcb_data)
        after = cnc(nid, net_after_segs, vv, pp, zz or None, pcb_data=pcb_data)
        bd = len(before.get('disconnected_pads') or [])
        ad = len(after.get('disconnected_pads') or [])
        bc = before.get('num_components') or 1
        ac = after.get('num_components') or 1
        if ad > bd or ac > bc or (before.get('connected') and not after.get('connected')):
            continue
        removed.extend([s for s in cur_segs if id(s) in rem_ids_local])
        nets_changed.add(nid)
        done.add(key)
        cur_segs = kept
        rem_ids |= rem_ids_local
        pcb_data.segments = cur_segs
        _refresh_cache()
        seg_index, seg_cell = _build_seg_index(pcb_data)
    finally:
        pcb_data.segments = saved_segs
        _refresh_cache()

    # Deduplicate removals & ensure nothing both added and removed stays in removed
    seen_r = set()
    removed_dedup = []
    for s in removed:
        if id(s) not in seen_r and id(s) not in added_ids:
            seen_r.add(id(s))
            removed_dedup.append(s)
    added_dedup = [s for s in added if id(s) not in rem_ids]
    return removed_dedup, added_dedup


def run_beautify_stub_repair(pcb_data,
                             scope_net_ids=None,
                             skip_net_ids=None,
                             config=None,
                             gap=0.15,
                             max_extend=0.05,
                             readonly_seg_ids=None):
    """Convenience wrapper matching run_beautify's signature shape."""
    return beautify_stub_repair(pcb_data,
                                config=config,
                                scope_net_ids=scope_net_ids,
                                skip_net_ids=skip_net_ids,
                                gap=gap,
                                max_extend=max_extend,
                                readonly_seg_ids=readonly_seg_ids)

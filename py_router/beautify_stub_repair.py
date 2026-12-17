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
    for p in pcb_data.pads_by_net.get(nid, []):
        if _in_pad(p, x, y, w=w, layer=layer, copper_layers=copper_layers):
            return True
    for v in pcb_data.vias:
        if v.net_id == nid and math.hypot(x - v.x, y - v.y) <= v.size / 2.0 + w / 2.0 + 0.02:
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


def _anchored_at(pcb_data, x, y, nid, tol=_STUB_TOL):
    for p in pcb_data.pads_by_net.get(nid, []):
        if math.hypot(p.global_x - x, p.global_y - y) <= tol:
            return True
    for v in pcb_data.vias:
        if v.net_id == nid and math.hypot(v.x - x, v.y - y) <= tol:
            return True
    return False


def _walk_chain(pcb_data, x, y, seg_index=None, cell=0.04, readonly_seg_ids=None):
    """Walk inward from a dangling endpoint through degree-2 chain to the first
    junction. Returns (chain_segments_ordered_free_end_first, junction_type)
    where junction_type is 'anchor' | 'branch' | 'free' | 'protected' | 'no_owner'."""
    segs = pcb_data.segments
    owner = _owner_of(pcb_data, x, y, seg_index=seg_index, cell=cell)
    if owner is None:
        return [], 'no_owner'
    nid, layer = owner.net_id, owner.layer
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
        if _anchored_at(pcb_data, *cur, nid):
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
                         readonly_seg_ids=None):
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
      dang_p1 = _dangling_endpoints_layered(pcb_data) if max_extend > 0.0 else []
      done = set()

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

        # Build 1-segment ([o], F) and optional 2-segment walkback ([o, o2], G)
        # when F is a simple degree-2 non-anchor joint (handles short legs whose
        # F itself sits inside/too close to the pad or via).
        attempts = [([o], (fx, fy), [(fx, fy), (x, y)])]
        if not _anchored_at(pcb_data, fx, fy, nid):
            f_nbrs = [s for s in layer_segs_cur
                      if s is not o and (math.hypot(s.start_x - fx, s.start_y - fy) <= 0.005
                                         or math.hypot(s.end_x - fx, s.end_y - fy) <= 0.005)]
            if len(f_nbrs) == 1:
                o2 = f_nbrs[0]
                if (not _is_prot(o2) and id(o2) not in replaced_ids
                        and abs((o2.width or 0.25) - w) <= 1e-4):
                    gx, gy = ((o2.end_x, o2.end_y)
                              if math.hypot(o2.start_x - fx, o2.start_y - fy) <= 0.005
                              else (o2.start_x, o2.start_y))
                    attempts.append(([o, o2], (gx, gy), [(gx, gy), (fx, fy), (x, y)]))

        chosen_rem = None
        chosen_add = None

        for rem_list, anchor_A, orig_poly in attempts:
            ax, ay = anchor_A
            if not _pt_outside_tgt(ax, ay):
                continue
            rem_local_ids = {id(r) for r in rem_list}
            # Never replace segments carrying an interior same-net T-junction
            other_layer_segs = [s for s in layer_segs_cur if id(s) not in rem_local_ids]
            has_t = False
            for osg in other_layer_segs:
                for ep_x, ep_y in ((osg.start_x, osg.start_y), (osg.end_x, osg.end_y)):
                    if (math.hypot(ep_x - ax, ep_y - ay) <= 0.025
                            or math.hypot(ep_x - x, ep_y - y) <= 0.025):
                        continue
                    if any(_pt_seg_dist(ep_x, ep_y, rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= 0.025
                           for rs in rem_list):
                        has_t = True
                        break
                if has_t:
                    break
            if has_t:
                continue

            # Generate candidate paths from anchor_A -> (tx_, ty_)
            # Never degrade a clean perpendicular pad entry into an acute/side entry.
            is_noncircle_pad = (tgt_pad is not None and getattr(tgt_pad, 'shape', '') != 'circle')
            long_axis, face_normal = _pad_entry_angles(tgt_pad) if is_noncircle_pad else (0.0, 90.0)
            dx_orig = x - fx
            dy_orig = y - fy
            L_orig = math.hypot(dx_orig, dy_orig)
            orig_dir = math.degrees(math.atan2(dy_orig, dx_orig)) % 180.0 if L_orig > 1e-9 else face_normal
            orig_good = (not is_noncircle_pad) or (_angle_between(orig_dir, face_normal) <= 30.0)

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
                    edir1 = math.degrees(math.atan2(dy_ac, dx_ac)) % 180.0
                    c_good1 = (not is_noncircle_pad) or (_angle_between(edir1, face_normal) <= 30.0)
                    if c_good1 or not orig_good:
                        cand_paths.append((0 if c_good1 else 1, 0, 0.0, L_ac, [(ax, ay), (tx_, ty_)]))

            # 2. 1-elbow octolinear paths A -> B -> C with B strictly OUTSIDE pad/via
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
                if not _pt_outside_tgt(bx, by):
                    continue
                l1 = math.hypot(bx - ax, by - ay)
                l2 = math.hypot(tx_ - bx, ty_ - by)
                if l1 < 0.02 or l2 < 0.02:
                    continue
                dev = _pt_to_polyline_dist(bx, by, orig_poly)
                if dev > max_allowed_dev:
                    continue
                edir = math.degrees(math.atan2(ty_ - by, tx_ - bx)) % 180.0
                c_good = (not is_noncircle_pad) or (_angle_between(edir, face_normal) <= 30.0)
                if orig_good and not c_good:
                    continue
                cand_paths.append((0 if c_good else 1, 1, round(dev, 4), l1 + l2,
                                   [(ax, ay), (bx, by), (tx_, ty_)]))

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
            for ns in chosen_add:
                added_ids.add(id(ns))
                extra_foreign[ns.layer].append(ns)
            cur_segs = [s for s in cur_segs if id(s) not in rem_local_ids] + chosen_add
            pcb_data.segments = cur_segs
            _refresh_cache()
            nets_changed.add(nid)
            done.add(key)
            done.add((nid, layer, round(tx_, 4), round(ty_, 4)))

      # ---- Phase 2: gap-pair completion (same-net+layer dangling pairs) ----
      # Reject same-owner and same-connected-component pairs so we never duplicate
      # a short segment or close a U-loop (Codex #6).
      def _layer_comp_map(nid_q, layer_q):
        lsegs = [s for s in cur_segs if s.net_id == nid_q and s.layer == layer_q]
        par = {id(s): id(s) for s in lsegs}
        def _f(u):
            while par[u] != u:
                par[u] = par[par[u]]
                u = par[u]
            return u
        def _u(a, b):
            ra, rb = _f(a), _f(b)
            if ra != rb:
                par[ra] = rb
        ep_map = defaultdict(list)
        for s in lsegs:
            ep_map[(round(s.start_x, 2), round(s.start_y, 2))].append(id(s))
            ep_map[(round(s.end_x, 2), round(s.end_y, 2))].append(id(s))
        for ids in ep_map.values():
            for idx_k in range(1, len(ids)):
                _u(ids[0], ids[idx_k])
        return {id(s): _f(id(s)) for s in lsegs}, lsegs

      dang_p2 = _dangling_endpoints_layered(pcb_data)
      done = set()
      ep_owner = {}
      for (x, y, o, nid, layer) in dang_p2:
        if o is not None:
            ep_owner[(nid, layer, round(x, 4), round(y, 4))] = (o, x, y, nid, layer)
      eps_list = list(ep_owner.keys())
      used = set()
      comp_cache = {}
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
        if (nid1, layer1) not in comp_cache:
            comp_cache[(nid1, layer1)] = _layer_comp_map(nid1, layer1)
        cmap, lsegs_cur = comp_cache[(nid1, layer1)]
        w1 = o1.width if o1.width > 0 else 0.25
        best = None
        best_d = gap + 1.0
        for j in range(i + 1, len(eps_list)):
            k2 = eps_list[j]
            if k2 in used or k2 in done:
                continue
            o2, x2, y2, nid2, layer2 = ep_owner[k2]
            if id(o2) in rem_ids or nid2 != nid1 or layer2 != layer1:
                continue
            if o2 is o1 or cmap.get(id(o1)) == cmap.get(id(o2)):
                continue
            d = math.hypot(x1 - x2, y1 - y2)
            if d < best_d:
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
            comp_cache.pop((nid1, layer1), None)
            nets_changed.add(nid1)
            used.add(k1)
            used.add(k2)
            done.add(k1)
            done.add(k2)

      # ---- Phase 3: safe spur trim (branch/free chains only) ----
      seg_index, seg_cell = _build_seg_index(pcb_data)
      dang_p3 = _dangling_endpoints_layered(pcb_data)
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
        chain, jtype = _walk_chain(pcb_data, x, y, seg_index=seg_index, cell=seg_cell,
                                   readonly_seg_ids=readonly_seg_ids)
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
        before = cnc(nid,
                     [s for s in cur_segs if s.net_id == nid],
                     vv, pp,
                     zz or None,
                     pcb_data=pcb_data)
        after = cnc(nid,
                    [s for s in kept if s.net_id == nid],
                    vv, pp,
                    zz or None,
                    pcb_data=pcb_data)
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

"""Beautification pass 1: professional hand-routing look (stubs + pad entry).

Two conservative post-route passes that make routed output look professionally
hand-routed without changing connectivity or adding DRC violations:

  PASS A -- stub cleanup: find truly-dangling segment endpoints (reaching no
      pad, via, same-net segment junction, or same-net+layer zone -- mirroring
      quality/score.py's zone-aware stubs definition) and trim the dangling
      copper back to the last real junction (an anchor: pad/via/zone, or a
      branch point with another continuing branch). Removing genuinely dangling
      copper must not change connectivity -- each net's removal is gated on
      check_net_connectivity before/after.

  PASS B -- pad-entry normalization: where a trace's final approach enters a
      pad at an acute or odd angle, re-bend the last segment(s) so the entry is
      near-perpendicular to the pad edge (or along the pad's major axis), ONLY
      when the new geometry passes the existing exact clearance kernels at the
      routed clearance; constrained cases are skipped rather than forced.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import List, Optional, Tuple

from kicad_parser import Segment

# Coincidence tolerance matching quality/score.py's metric_stubs (1e-3 mm).
_STUB_TOL = 1e-3


def _point_in_polygon(x: float, y: float, poly) -> bool:
    """Ray-casting point-in-polygon test (same as quality/score.py)."""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and \
           (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i
    return inside


def _trim_layer_dangles(segs, vias, pads, zones, layer, readonly_seg_ids=None):
    from kicad_parser import is_immutable_copper
    """Return segments on ``layer`` whose dangling copper should be trimmed.
    Mirrors quality/score.py's metric_stubs definition exactly: an endpoint is
    dangling if it connects to no other copper (segment endpoint / pad / via)
    within tolerance AND is not inside a same-net+layer zone. For each dangling
    endpoint we walk inward along its chain and trim back to the last real
    junction -- an anchor (pad/via/zone) or a branch point with another
    continuing branch (degree >= 3). A degree-2 node is just a continuation.
    """
    if not segs: return []
    cell = _STUB_TOL
    grid = defaultdict(list)
    for i, s in enumerate(segs):
        grid[(int(s.start_x // cell), int(s.start_y // cell))].append((i, True))
        grid[(int(s.end_x // cell), int(s.end_y // cell))].append((i, False))
    def _nearby(x, y):
        cx = int(x // cell); cy = int(y // cell)
        out = []
        for gx in range(cx - 1, cx + 2):
            for gy in range(cy - 1, cy + 2):
                for (i, st) in grid.get((gx, gy), []):
                    s = segs[i]
                    px = s.start_x if st else s.end_x; py = s.start_y if st else s.end_y
                    if math.hypot(px - x, py - y) <= _STUB_TOL: out.append((i, st))
        return out
    anchored_pts = [(v.x, v.y) for v in vias]
    for p in pads: anchored_pts.append((getattr(p, 'global_x', getattr(p, 'x', 0.0)), getattr(p, 'global_y', getattr(p, 'y', 0.0))))
    zone_polys = [z.polygon for z in zones if z.layer == layer]
    def _anchored(x, y):
        for (ax, ay) in anchored_pts:
            if math.hypot(ax - x, ay - y) <= _STUB_TOL: return True
        for poly in zone_polys:
            if _point_in_polygon(x, y, poly): return True
        return False
    degree = defaultdict(int)
    for i, s in enumerate(segs):
        for (x, y) in ((s.start_x, s.start_y), (s.end_x, s.end_y)): degree[(round(x / cell), round(y / cell))] += 1
    def _deg(x, y): return degree.get((round(x / cell), round(y / cell)), 0)
    def _near_pad(x, y):
        # within pad reach of any pad on this net -> leave copper alone so the
        # pad_entry metric (keyed on the closest segment endpoint) is untouched.
        for p in pads:
            reach = max(getattr(p, 'size_x', 0) or 0, getattr(p, 'size_y', 0) or 0) * 1.5 + 0.5
            if math.hypot(getattr(p, 'global_x', getattr(p, 'x', 0.0)) - x,
                          getattr(p, 'global_y', getattr(p, 'y', 0.0)) - y) <= reach:
                return True
        return False
    remove_ids = set()
    seen_endpoints = set()
    for i, s in enumerate(segs):
        for st in (True, False):
            x = s.start_x if st else s.end_x; y = s.start_y if st else s.end_y
            key = (round(x / cell), round(y / cell))
            if key in seen_endpoints: continue
            seen_endpoints.add(key)
            nb = _nearby(x, y)
            if len(nb) >= 2: continue  # connects another segment -> not dangling
            if _anchored(x, y): continue  # anchored -> not dangling
            cur_i = i; cur_st = st  # dangling endpoint; walk inward
            while True:
                cs = segs[cur_i]
                if (getattr(cs, 'graphic', False) or is_immutable_copper(cs)
                        or (readonly_seg_ids is not None and id(cs) in readonly_seg_ids)):
                    break
                ox = cs.end_x if cur_st else cs.start_x; oy = cs.end_y if cur_st else cs.start_y
                # Never strip copper that lands on / reaches a pad -- that would
                # disturb the pad_entry metric (which keys on the segment whose
                # endpoint is closest to each pad center).
                if _near_pad(ox, oy): break
                if _anchored(ox, oy): remove_ids.add(id(cs)); break
                dg = _deg(ox, oy)
                if dg >= 3: remove_ids.add(id(cs)); break  # branch point with another continuing branch
                if dg <= 1: remove_ids.add(id(cs)); break  # isolated fragment / other dangling end
                others = [n for n in _nearby(ox, oy) if n[0] != cur_i]
                if not others: remove_ids.add(id(cs)); break
                remove_ids.add(id(cs))
                nxt_i, nxt_st = others[0]
                cur_i = nxt_i; cur_st = nxt_st
    return [s for s in segs if id(s) in remove_ids]


def beautify_stub_cleanup(pcb_data, scope_net_ids=None, skip_net_ids=None,
                          readonly_seg_ids=None):
    """PASS A -- trim genuinely-dangling copper back to the last real junction.
    Returns (removed_segments, nets_changed). Each net's removals are gated on
    check_net_connectivity before/after so connectivity never degrades.
    """
    from check_connected import check_net_connectivity
    by_net = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids: by_net[s.net_id].append(s)
    removed_all = []
    nets_changed = 0
    for net_id, net_segs in by_net.items():
        if skip_net_ids and net_id in skip_net_ids: continue
        vias = [v for v in pcb_data.vias if v.net_id == net_id]
        pads = pcb_data.pads_by_net.get(net_id, [])
        zones = [z for z in pcb_data.zones if z.net_id == net_id]
        by_layer = defaultdict(list)
        for s in net_segs: by_layer[s.layer].append(s)
        layer_removed = []
        for layer, segs in by_layer.items():
            layer_removed.extend(_trim_layer_dangles(segs, vias, pads, zones, layer,
                                                     readonly_seg_ids=readonly_seg_ids))
        if not layer_removed: continue
        rem_ids = {id(s) for s in layer_removed}
        kept_segs = [s for s in net_segs if id(s) not in rem_ids]
        if not kept_segs:
            continue  # never strip a net down to zero segments (would unroute it)
        before = check_net_connectivity(net_id, net_segs, vias, pads, zones or None, pcb_data=pcb_data)
        after = check_net_connectivity(net_id, kept_segs, vias, pads, zones or None, pcb_data=pcb_data)
        b_disc = len(before.get('disconnected_pads') or [])
        a_disc = len(after.get('disconnected_pads') or [])
        b_comp = before.get('num_components') or 1; a_comp = after.get('num_components') or 1
        if a_disc > b_disc or a_comp > b_comp or (before.get('connected') and not after.get('connected')): continue
        removed_all.extend(layer_removed)
        nets_changed += 1
    return removed_all, nets_changed


def _pad_entry_info(pad):
    """Return (long_axis_dir, face_normal_dir) in degrees [0,180) for a pad.
    Uses ``rect_rotation`` on already-normalized ``size_x``/``size_y`` (kicad_parser
    already swaps dimensions for 90-deg pads and puts residual global tilt in
    ``rect_rotation``)."""
    rot = getattr(pad, 'rect_rotation', 0.0) or 0.0
    sx = getattr(pad, 'size_x', 0.0) or 0.0
    sy = getattr(pad, 'size_y', 0.0) or 0.0
    long_axis = (rot + (90.0 if sy > sx else 0.0)) % 180.0
    face_normal = (long_axis + 90.0) % 180.0
    return long_axis, face_normal


def _sense_net_ids(pcb_data):
    """Return net IDs carrying protected Kelvin sense copper (#1279)."""
    from pcb_modification import _sense_copper
    out = set()
    for s in getattr(pcb_data, 'segments', ()) or ():
        if _sense_copper(s):
            out.add(s.net_id)
    for nid, pads in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
        if any(_sense_copper(p) for p in pads):
            out.add(nid)
    return out


def _clears_extra_foreign_exact(extra_foreign, layer, net_id, x1, y1, x2, y2, w,
                                clr, net_clearances=None, config=None):
    """Exact clearance against segments added earlier in the same pass, honoring
    pairwise netclasses, per-layer .kicad_dru clearance, and track_clearances."""
    if not extra_foreign:
        return True
    fsegs = extra_foreign.get(layer)
    if not fsegs:
        return True
    from geometry_utils import segments_intersect
    from pcb_modification import _seg_seg_min_dist
    eff = max(clr, net_clearances.get(net_id, clr)) if net_clearances else clr
    tc_map = getattr(config, 'track_clearances', None) if config is not None else None
    if tc_map:
        eff = max(eff, tc_map.get(net_id, 0.0))
    has_lc = config is not None and hasattr(config, 'layer_clearance')
    if has_lc:
        eff = config.layer_clearance(layer, eff)
    qminx = x1 if x1 < x2 else x2
    qmaxx = x2 if x1 < x2 else x1
    qminy = y1 if y1 < y2 else y2
    qmaxy = y2 if y1 < y2 else y1
    hw = w * 0.5
    for osg in fsegs:
        if osg.net_id == net_id:
            continue
        f_clr = max(eff, net_clearances.get(osg.net_id, clr) if net_clearances else clr)
        if tc_map:
            f_clr = max(f_clr, tc_map.get(osg.net_id, 0.0))
        if has_lc:
            f_clr = config.layer_clearance(layer, f_clr)
        req = f_clr + hw + (osg.width or 0.2) * 0.5
        ox1, oy1, ox2, oy2 = osg.start_x, osg.start_y, osg.end_x, osg.end_y
        if ((ox1 if ox1 > ox2 else ox2) < qminx - req
                or (ox1 if ox1 < ox2 else ox2) > qmaxx + req
                or (oy1 if oy1 > oy2 else oy2) < qminy - req
                or (oy1 if oy1 < oy2 else oy2) > qmaxy + req):
            continue
        if (segments_intersect(x1, y1, x2, y2, ox1, oy1, ox2, oy2)
                or _seg_seg_min_dist(x1, y1, x2, y2, ox1, oy1, ox2, oy2) < req - 1e-4):
            return False
    return True


def _seg_to_aabb_dist(ax, ay, bx, by, cx, cy, hx, hy):
    """Exact analytical minimum distance from segment (ax,ay)-(bx,by) to axis-aligned
    box [cx-hx, cx+hx] x [cy-hy, cy+hy] (0.0 if intersecting or inside)."""
    from pcb_modification import _pt_seg
    min_x, max_x = cx - hx, cx + hx
    min_y, max_y = cy - hy, cy + hy
    dx, dy = bx - ax, by - ay
    t0, t1 = 0.0, 1.0
    for p, q in ((-dx, ax - min_x), (dx, max_x - ax),
                 (-dy, ay - min_y), (dy, max_y - ay)):
        if abs(p) < 1e-12:
            if q < 0.0:
                t0 = 2.0
                break
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    t0 = 2.0
                    break
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    t0 = 2.0
                    break
                if r < t1:
                    t1 = r
    if t0 <= t1:
        return 0.0
    def _pt_box(px, py):
        ex = max(0.0, abs(px - cx) - hx)
        ey = max(0.0, abs(py - cy) - hy)
        return math.hypot(ex, ey)
    best = min(_pt_box(ax, ay), _pt_box(bx, by))
    for kx, ky in ((min_x, min_y), (min_x, max_y), (max_x, min_y), (max_x, max_y)):
        d = _pt_seg(kx, ky, ax, ay, bx, by)
        if d < best:
            best = d
    return best


def _seg_pad_edge_dist_exact(seg, pad):
    """Exact analytical minimum edge distance from segment centerline to pad copper outline."""
    from check_drc import _into_pad_frame, _point_in_poly
    from pcb_modification import _pt_seg, _seg_seg_min_dist
    ax, ay, bx, by = seg.start_x, seg.start_y, seg.end_x, seg.end_y
    polys = getattr(pad, 'polygons', None)
    if polys:
        best = float('inf')
        for poly in polys:
            if not poly:
                continue
            if _point_in_poly(ax, ay, poly) or _point_in_poly(bx, by, poly):
                return 0.0
            n = len(poly)
            for k in range(n):
                x1, y1 = poly[k]
                x2, y2 = poly[(k + 1) % n]
                d = _seg_seg_min_dist(ax, ay, bx, by, x1, y1, x2, y2)
                if d <= 0.0:
                    return 0.0
                if d < best:
                    best = d
        return best
    shape = getattr(pad, 'shape', '')
    sx = float(getattr(pad, 'size_x', 0.0) or 0.0)
    sy = float(getattr(pad, 'size_y', 0.0) or 0.0)
    if shape == 'circle':
        r = min(sx, sy) / 2.0
        return max(0.0, _pt_seg(pad.global_x, pad.global_y, ax, ay, bx, by) - r)
    if getattr(pad, 'rect_rotation', 0):
        rad = math.radians(pad.rect_rotation)
        c_r, s_r = math.cos(rad), math.sin(rad)
        ax, ay = _into_pad_frame(ax, ay, pad, c_r, s_r)
        bx, by = _into_pad_frame(bx, by, pad, c_r, s_r)
    if shape == 'oval':
        r = min(sx, sy) / 2.0
        if sx >= sy:
            h = (sx - sy) / 2.0
            d_sp = _seg_seg_min_dist(ax, ay, bx, by,
                                     pad.global_x - h, pad.global_y,
                                     pad.global_x + h, pad.global_y)
        else:
            h = (sy - sx) / 2.0
            d_sp = _seg_seg_min_dist(ax, ay, bx, by,
                                     pad.global_x, pad.global_y - h,
                                     pad.global_x, pad.global_y + h)
        return max(0.0, d_sp - r)
    if shape == 'roundrect':
        rr = float(getattr(pad, 'roundrect_rratio', 0.0) or 0.0)
        cr = min(rr * min(sx, sy), sx / 2.0, sy / 2.0)
        ihx = max(0.0, sx / 2.0 - cr)
        ihy = max(0.0, sy / 2.0 - cr)
        return max(0.0, _seg_to_aabb_dist(ax, ay, bx, by, pad.global_x, pad.global_y, ihx, ihy) - cr)
    return _seg_to_aabb_dist(ax, ay, bx, by, pad.global_x, pad.global_y, sx / 2.0, sy / 2.0)


def _same_net_segments_clean(cand_segs, other_layer_segs, allowed_anchors, tol=0.025):
    """Verify candidate segments neither cross nor positively overlap any other
    same-net segment on the same layer; contact is permitted ONLY at a single
    authorized shared endpoint where the two segments diverge cleanly (>= 15 deg)."""
    if not other_layer_segs:
        return True
    from geometry_utils import segment_to_segment_closest_points
    from pcb_modification import _pt_seg
    cos_min_div = math.cos(math.radians(15.0))  # 0.9659
    sin_collinear = math.sin(math.radians(15.0))
    interior_eps = 1e-12
    for cs in cand_segs:
        ax, ay, bx, by = cs.start_x, cs.start_y, cs.end_x, cs.end_y
        cdx, cdy = bx - ax, by - ay
        cs_len = math.hypot(cdx, cdy)
        if cs_len < 1e-9:
            return False
        cux, cuy = cdx / cs_len, cdy / cs_len
        cs_auth_a = any(math.hypot(ax - px, ay - py) <= tol for (px, py) in allowed_anchors)
        cs_auth_b = any(math.hypot(bx - px, by - py) <= tol for (px, py) in allowed_anchors)
        for osg in other_layer_segs:
            d, _p_cs, _p_osg = segment_to_segment_closest_points(cs, osg)
            if d > tol:
                continue
            ox1, oy1, ox2, oy2 = osg.start_x, osg.start_y, osg.end_x, osg.end_y
            odx, ody = ox2 - ox1, oy2 - oy1
            o_len = math.hypot(odx, ody)

            # 1. Classify centerline intersection FIRST (Codex #9):
            # reject positive-length collinear overlap and proper interior crossings
            # even when a nearby endpoint pair sits within `tol`.
            if o_len > 1e-9:
                oux, ouy = odx / o_len, ody / o_len
                cross_u = cux * ouy - cuy * oux
                if abs(cross_u) <= sin_collinear:
                    t1 = (ox1 - ax) * cux + (oy1 - ay) * cuy
                    t2 = (ox2 - ax) * cux + (oy2 - ay) * cuy
                    ov_lo = max(0.0, min(t1, t2))
                    ov_hi = min(cs_len, max(t1, t2))
                    if ov_hi - ov_lo > 1e-9:
                        return False
                else:
                    denom = cdx * ody - cdy * odx
                    if abs(denom) > 1e-12:
                        rx, ry = ox1 - ax, oy1 - ay
                        s_par = (rx * ody - ry * odx) / denom
                        t_par = (rx * cdy - ry * cdx) / denom
                        if -1e-9 <= s_par <= 1.0 + 1e-9 and -1e-9 <= t_par <= 1.0 + 1e-9:
                            s_dist_end = min(max(0.0, s_par), max(0.0, 1.0 - s_par)) * cs_len
                            t_dist_end = min(max(0.0, t_par), max(0.0, 1.0 - t_par)) * o_len
                            if s_dist_end > interior_eps or t_dist_end > interior_eps:
                                return False

            # 2. Require a bijection-free authorized shared endpoint (Codex #10):
            # scale duplicate endpoint tolerance to min segment length so two opposite
            # <=0.025mm legs sharing one endpoint are never misclassified as duplicates.
            d_a1 = math.hypot(ax - ox1, ay - oy1)
            d_a2 = math.hypot(ax - ox2, ay - oy2)
            d_b1 = math.hypot(bx - ox1, by - oy1)
            d_b2 = math.hypot(bx - ox2, by - oy2)
            dup_tol = min(tol, 0.25 * min(cs_len, o_len)) if o_len > 1e-9 else tol
            if (d_a1 <= dup_tol and d_b2 <= dup_tol) or (d_a2 <= dup_tol and d_b1 <= dup_tol):
                return False

            shared_pairs = []
            if cs_auth_a:
                if d_a1 <= tol:
                    shared_pairs.append((d_a1, 'a', '1'))
                if d_a2 <= tol:
                    shared_pairs.append((d_a2, 'a', '2'))
            if cs_auth_b:
                if d_b1 <= tol:
                    shared_pairs.append((d_b1, 'b', '1'))
                if d_b2 <= tol:
                    shared_pairs.append((d_b2, 'b', '2'))
            if not shared_pairs:
                return False

            # Prefer the exact / closest shared endpoint (order-independent)
            shared_pairs.sort(key=lambda item: item[0])
            _sd, cs_end, o_end = shared_pairs[0]
            if cs_end == 'a':
                ux, uy = cux, cuy
                other_x, other_y = bx, by
            else:
                ux, uy = -cux, -cuy
                other_x, other_y = ax, ay
            if o_len > 1e-9:
                if o_end == '1':
                    vx, vy = odx / o_len, ody / o_len
                    o_far_x, o_far_y = ox2, oy2
                else:
                    vx, vy = -odx / o_len, -ody / o_len
                    o_far_x, o_far_y = ox1, oy1
                if ux * vx + uy * vy > cos_min_div:
                    return False
                if cs_len > 2.0 * tol and _pt_seg(other_x, other_y, ox1, oy1, ox2, oy2) <= tol:
                    return False
                if o_len > 2.0 * tol and _pt_seg(o_far_x, o_far_y, ax, ay, bx, by) <= tol:
                    return False
    return True


def _angle_between(a1, a2):
    d = abs(a1 - a2) % 180.0
    if d > 90.0:
        d = 180.0 - d
    return d


def _seg_clears(pcb_data, net_id, x1, y1, x2, y2, layer, w,
                clearance, net_clearances=None, config=None):
    """Exact clearance check for a candidate segment against foreign copper,
    mirroring single_ended_routing's clears() kernels.

    ``net_clearances`` (#436 / R2-2): honors BOTH the moving net's own netclass
    clearance (plus per-layer .kicad_dru clearance when ``config`` is passed)
    AND every foreign object's netclass clearance (pairwise max)."""
    from single_ended_routing import (_seg_foreign_pad_dist,
                                      _seg_foreign_seg_dist,
                                      _seg_foreign_via_dist,
                                      _seg_foreign_hole_dist,
                                      _scan_window)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    eff = max(clearance, net_clearances.get(net_id, clearance)) if net_clearances else clearance
    if config is not None and hasattr(config, 'layer_clearance'):
        eff = config.layer_clearance(layer, eff)
    npth_clr = max(eff, NPTH_TO_TRACK_CLEARANCE)
    win = _scan_window(pcb_data, eff + w / 2.0)
    pd = _seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                               base_clearance=eff,
                               net_clearances=net_clearances,
                               window=win)
    if pd < eff + w / 2.0 - 1e-4:
        return False
    sd = _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                               net_clearances=net_clearances,
                               base_clearance=eff,
                               window=win)
    if sd < eff + w / 2.0 - 1e-4:
        return False
    vd = _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                               net_clearances=net_clearances,
                               base_clearance=eff,
                               window=win)
    if vd < eff + w / 2.0 - 1e-4:
        return False
    hd = _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                                window=_scan_window(pcb_data, npth_clr + w / 2.0))
    if hd < npth_clr + w / 2.0 - 1e-4:
        return False
    return True


def _try_rebend(pcb_data, net_id, s, pad, clears_fn=None, extra_foreign=None,
                same_net_segs=None, chain_segs=None, outer_F=None, pad_E=None, config=None,
                other_pads=None, preserved_pads=None, other_vias=None, preserved_branches=None):
    """Try to re-bend entry segment (or short quantization-stub chain) so it
    enters pad perpendicular to its edge or cleanly along its major axis.

    Solves the bend distance ``t`` analytically along the pad face normal
    ``B = E + t*n`` so ``F -> B`` is strictly octolinear even for arbitrary
    off-grid pad coordinates (previously a fixed 0.05mm grid with 1e-6 equality
    missed almost every off-grid pad; #193 #5a). Also prefers elbows ``B``
    outside the pad outline so StrictRemovalModel never strips ``B -> E``.
    Returns (removed_seg_list, added_seg_list) or None if no clean bend."""
    import math as _m
    from check_drc import point_to_pad_distance
    rem_chain = list(chain_segs) if chain_segs else [s]
    rem_set = {id(x) for x in rem_chain}
    if pad_E is not None and outer_F is not None:
        E = pad_E
        F = outer_F
    else:
        # E = endpoint closest to pad center; F = other end
        d_start = _m.hypot(s.start_x - pad.global_x, s.start_y - pad.global_y)
        d_end = _m.hypot(s.end_x - pad.global_x, s.end_y - pad.global_y)
        if d_start <= d_end:
            E = (s.start_x, s.start_y); F = (s.end_x, s.end_y)
        else:
            E = (s.end_x, s.end_y); F = (s.start_x, s.start_y)
    ex, ey = E; fx, fy = F
    seg_len = _m.hypot(fx - ex, fy - ey)
    if seg_len < 0.05:
        return None
    w = s.width if s.width > 0 else 0.2
    layer = s.layer
    long_axis, face_normal = _pad_entry_info(pad)
    # face normal unit vector
    ang = _m.radians(face_normal)
    nx = _m.cos(ang); ny = _m.sin(ang)
    # Solve analytically for t where B = E + t*n makes F -> B octolinear:
    #   dx == 0, dy == 0, dx == dy, or dx == -dy
    # where dx = (ex + t*nx) - fx = t*nx - ux, dy = (ey + t*ny) - fy = t*ny - uy.
    ux = fx - ex
    uy = fy - ey
    raw_ts = []
    if abs(nx) > 1e-9:
        raw_ts.append(ux / nx)
    if abs(ny) > 1e-9:
        raw_ts.append(uy / ny)
    if abs(nx - ny) > 1e-9:
        raw_ts.append((ux - uy) / (nx - ny))
    if abs(nx + ny) > 1e-9:
        raw_ts.append((ux + uy) / (nx + ny))

    t_max = min(max(0.5, seg_len), 2.5)
    len_cap = seg_len * 1.45 + 0.15
    proj_f = ux * nx + uy * ny
    candidates = []
    seen_t = []
    for t in raw_ts:
        if abs(t) < 0.02 or abs(t) > t_max:
            continue
        if any(abs(t - st) < 1e-5 for st in seen_t):
            continue
        seen_t.append(t)
        bx = ex + t * nx
        by = ey + t * ny
        len1 = _m.hypot(bx - fx, by - fy)
        len2 = _m.hypot(bx - ex, by - ey)
        if len1 < 0.02 or len2 < 0.02:
            continue
        tot = len1 + len2
        if tot > len_cap:
            continue
        # Verify F->B is octolinear (guards rotated non-axis pads where an
        # analytical root could still land cleanly)
        dx = bx - fx
        dy = by - fy
        if not (abs(dx) < 1e-5 or abs(dy) < 1e-5 or abs(abs(dx) - abs(dy)) < 1e-5):
            continue
        # Require elbow strictly outside pad copper so StrictRemovalModel never
        # strips B->E back out as an in-pad wiggle (Codex #11).
        if point_to_pad_distance(bx, by, pad) <= 0.02:
            continue
        same_side = 0 if (t * proj_f > 0.0) else 1
        candidates.append((0, same_side, tot, abs(t), bx, by))

    candidates.sort(key=lambda c: (c[0], c[1], c[2], c[3]))
    clr = getattr(pcb_data, '_beautify_clr', 0.1)
    nc = getattr(pcb_data, '_beautify_nc', None)

    def _clear_seg(x1, y1, x2, y2):
        if clears_fn is not None:
            if not clears_fn(x1, y1, x2, y2, layer, net_id, w):
                return False
        else:
            if not _seg_clears(pcb_data, net_id, x1, y1, x2, y2, layer, w, clr, nc):
                return False
        if extra_foreign:
            if not _clears_extra_foreign_exact(
                    extra_foreign, layer, net_id, x1, y1, x2, y2, w,
                    clr, net_clearances=nc, config=config):
                return False
        return True

    other_layer = [osg for osg in (same_net_segs or ())
                   if id(osg) not in rem_set and osg.layer == layer]
    anchors = ((fx, fy), (ex, ey))

    # If collapsing a quantization-stub chain and F -> E is itself a clean
    # octolinear straight entry along face_normal or long_axis, prefer 1 segment!
    if len(rem_chain) > 1:
        _dx0, _dy0 = ex - fx, ey - fy
        _is_octo = (abs(_dx0) < 1e-4 or abs(_dy0) < 1e-4
                    or abs(abs(_dx0) - abs(_dy0)) < 1e-4)
        if _is_octo:
            _dir0 = _m.degrees(_m.atan2(_dy0, _dx0)) % 180.0
            if (_angle_between(_dir0, face_normal) <= 30.0
                    or _angle_between(_dir0, long_axis) <= 15.0):
                _c0 = [Segment(start_x=fx, start_y=fy, end_x=ex, end_y=ey,
                               width=w, layer=layer, net_id=net_id)]
                _c0_pres = {id(p) for p in (preserved_pads or ())}
                _c0_ok = (_seg_pad_edge_dist_exact(_c0[0], pad) <= (w or 0.2) / 2.0 - 1e-4)
                if _c0_ok and preserved_branches:
                    from pcb_modification import _seg_seg_min_dist as _ss_c0
                    for pb in preserved_branches:
                        if _ss_c0(pb.start_x, pb.start_y, pb.end_x, pb.end_y, fx, fy, ex, ey) > (pb.width or 0.2) / 2.0 + (w or 0.2) / 2.0 - 1e-4:
                            _c0_ok = False; break
                if _c0_ok and other_pads:
                    for op in other_pads:
                        if id(op) in _c0_pres:
                            if _seg_pad_edge_dist_exact(_c0[0], op) > (w or 0.2) / 2.0 - 1e-4:
                                _c0_ok = False; break
                        else:
                            if _seg_pad_edge_dist_exact(_c0[0], op) <= (w or 0.2) / 2.0 + 0.025:
                                _c0_ok = False; break
                if _c0_ok and other_vias:
                    from pcb_modification import _pt_seg as _pt_seg_c0
                    for ov in other_vias:
                        vr = (getattr(ov, 'size', 0.6) or 0.6) / 2.0
                        if (_m.hypot(ov.x - fx, ov.y - fy) <= vr + w / 2.0 + 0.01
                                or _m.hypot(ov.x - ex, ov.y - ey) <= vr + w / 2.0 + 0.01):
                            continue
                        if _pt_seg_c0(ov.x, ov.y, fx, fy, ex, ey) <= vr + w / 2.0 + 0.025:
                            _c0_ok = False; break
                if _c0_ok and _same_net_segments_clean(_c0, other_layer, anchors) and _clear_seg(fx, fy, ex, ey):
                    return rem_chain, _c0

    for (_bout, _side, _tot, _at, bx, by) in candidates:
        seg1 = Segment(start_x=fx, start_y=fy, end_x=bx, end_y=by,
                       width=w, layer=layer, net_id=net_id)
        seg2 = Segment(start_x=bx, start_y=by, end_x=ex, end_y=ey,
                       width=w, layer=layer, net_id=net_id)
        _pres_ids = {id(p) for p in (preserved_pads or ())}
        def _cand_anchors_ok(c_segs):
            from pcb_modification import _pt_seg, _seg_seg_min_dist
            # Target pad must keep physical copper contact with the replacement (Codex F)
            if _seg_pad_edge_dist_exact(c_segs[-1], pad) > (c_segs[-1].width or 0.2) / 2.0 - 1e-4:
                return False
            if preserved_branches:
                for pb in preserved_branches:
                    pw_h = (pb.width or 0.2) / 2.0
                    if not any(_seg_seg_min_dist(pb.start_x, pb.start_y, pb.end_x, pb.end_y,
                                                 cs.start_x, cs.start_y, cs.end_x, cs.end_y)
                               <= pw_h + (cs.width or 0.2) / 2.0 - 1e-4 for cs in c_segs):
                        return False
            if other_pads:
                for op in other_pads:
                    if id(op) in _pres_ids:
                        if _seg_pad_edge_dist_exact(c_segs[0], op) > (c_segs[0].width or 0.2) / 2.0 - 1e-4:
                            return False
                        for cs in c_segs[1:]:
                            d_b = point_to_pad_distance(cs.start_x, cs.start_y, op)
                            d_cs = _seg_pad_edge_dist_exact(cs, op)
                            if d_cs < d_b and d_cs <= (cs.width or 0.2) / 2.0 + 0.025:
                                return False
                    else:
                        if any(_seg_pad_edge_dist_exact(cs, op) <= (cs.width or 0.2) / 2.0 + 0.025
                               for cs in c_segs):
                            return False
            if other_vias:
                for ov in other_vias:
                    vr = (getattr(ov, 'size', 0.6) or 0.6) / 2.0
                    at_f = _m.hypot(ov.x - fx, ov.y - fy) <= vr + w / 2.0 + 0.01
                    at_e = _m.hypot(ov.x - ex, ov.y - ey) <= vr + w / 2.0 + 0.01
                    if at_f or at_e:
                        non_inc = [cs for idx_c, cs in enumerate(c_segs)
                                   if not ((at_f and idx_c == 0) or (at_e and idx_c == len(c_segs) - 1))]
                        if any(_pt_seg(ov.x, ov.y, cs.start_x, cs.start_y, cs.end_x, cs.end_y)
                               <= vr + (cs.width or 0.2) / 2.0 + 0.025 for cs in non_inc):
                            return False
                    else:
                        if any(_pt_seg(ov.x, ov.y, cs.start_x, cs.start_y, cs.end_x, cs.end_y)
                               <= vr + (cs.width or 0.2) / 2.0 + 0.025 for cs in c_segs):
                            return False
            return True
        if not _same_net_segments_clean([seg1, seg2], other_layer, anchors):
            continue
        if not _cand_anchors_ok([seg1, seg2]):
            continue
        if not _clear_seg(fx, fy, bx, by):
            continue
        if not _clear_seg(bx, by, ex, ey):
            continue
        return rem_chain, [seg1, seg2]
    return None


def beautify_pad_entry(pcb_data, config=None, scope_net_ids=None,
                       skip_net_ids=None, readonly_seg_ids=None,
                       spatial_adapter=None):
    """PASS B -- normalize acute/odd-angle pad entries by re-bending the last
    segment so the entry is near-perpendicular to the pad edge (or along its
    major axis), only when the new geometry passes the exact clearance kernels.
    Returns (removed_segments, added_segments)."""
    import math as _m
    from kicad_parser import is_immutable_copper
    from clearance_batch import make_fast_exact_segment_clearance_checker
    clr = getattr(config, 'clearance', 0.1) if config else 0.1
    nc = (getattr(config, 'net_clearances', None) or None) if config else None
    bec = (getattr(config, 'board_edge_clearance', 0.0) or 0.0) if config else 0.0
    pcb_data._beautify_clr = clr
    # #436: the per-net netclass map, so a re-bend is graded at the PAIRWISE
    # clearance (max of the two nets' classes), not the global one.
    pcb_data._beautify_nc = nc
    clears_fn = make_fast_exact_segment_clearance_checker(
        pcb_data, clearance=clr, net_clearances=nc,
        board_edge_clearance=bec, config=config,
        spatial_adapter=spatial_adapter)
    extra_foreign = defaultdict(list)
    orig_seg_ids = {id(s) for s in pcb_data.segments}
    sense_nets = _sense_net_ids(pcb_data)
    removed = []
    added = []
    nets_changed = set()
    for nid in list(pcb_data.pads_by_net.keys()):
        if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets: continue
        if scope_net_ids is not None and nid not in scope_net_ids: continue
        pads = pcb_data.pads_by_net.get(nid, [])
        segs = [s for s in pcb_data.segments if s.net_id == nid]
        if not segs: continue
        for pad in pads:
            shape = getattr(pad,'shape','')
            if shape == 'circle': continue
            from check_drc import point_to_pad_distance
            from kicad_parser import pad_is_plated_through
            p_layers = list(getattr(pad, 'layers', None) or ())
            p_any_cu = pad_is_plated_through(pad) or any('*' in L for L in p_layers)
            # find entry segment on pad's copper layer (endpoint closest to pad center)
            best=None; best_d=1e9
            for s in segs:
                if getattr(s, 'graphic', False) or is_immutable_copper(s):
                    continue
                if readonly_seg_ids and id(s) in readonly_seg_ids:
                    continue
                if not p_any_cu and p_layers and s.layer not in p_layers:
                    continue
                for (px,py) in ((s.start_x,s.start_y),(s.end_x,s.end_y)):
                    d=_m.hypot(px-pad.global_x,py-pad.global_y)
                    if d<best_d: best_d=d; best=s
            if best is None: continue
            # compute entry endpoint E (on pad) and far endpoint F
            d_start=_m.hypot(best.start_x-pad.global_x,best.start_y-pad.global_y)
            d_end=_m.hypot(best.end_x-pad.global_x,best.end_y-pad.global_y)
            if d_start<=d_end:
                E=(best.start_x,best.start_y);F=(best.end_x,best.end_y)
            else:
                E=(best.end_x,best.end_y);F=(best.start_x,best.start_y)
            # Endpoint E must physically contact this pad (Codex F -- prevents
            # moving a grazing body away from the pad when E itself is outside copper).
            if point_to_pad_distance(E[0], E[1], pad) > (best.width or 0.2) / 2.0 - 1e-4:
                continue
            # Walk past <0.15mm quantization micro-stubs at the pad so we grade
            # and straighten the REAL entry leg (mirroring score.py::_pad_entry_direction)
            # and eliminate off-angle quantization micro-stubs.
            vias_nid = [v for v in pcb_data.vias if v.net_id == nid]
            stub_chain = [best]
            cur_F = F
            cur_seg = best
            for _step in range(2):
                if _m.hypot(cur_seg.end_x - cur_seg.start_x,
                            cur_seg.end_y - cur_seg.start_y) >= 0.15:
                    break
                # Stop if cur_F is anchored on a via or another pad
                if any(_m.hypot(v.x - cur_F[0], v.y - cur_F[1]) <= 0.02 for v in vias_nid):
                    break
                if any(p2 is not pad and _m.hypot(p2.global_x - cur_F[0], p2.global_y - cur_F[1]) <= 0.02
                       for p2 in pads):
                    break
                chain_ids = {id(x) for x in stub_chain}
                nbrs = []
                for osg in segs:
                    if id(osg) in chain_ids or osg.layer != best.layer:
                        continue
                    if (_m.hypot(osg.start_x - cur_F[0], osg.start_y - cur_F[1]) <= 0.005
                            or _m.hypot(osg.end_x - cur_F[0], osg.end_y - cur_F[1]) <= 0.005):
                        nbrs.append(osg)
                if len(nbrs) != 1:
                    break
                nxt = nbrs[0]
                if (getattr(nxt, 'graphic', False) or is_immutable_copper(nxt)
                        or (readonly_seg_ids and id(nxt) in readonly_seg_ids)
                        or abs((nxt.width or 0.2) - (best.width or 0.2)) > 1e-4):
                    break
                stub_chain.append(nxt)
                if _m.hypot(nxt.start_x - cur_F[0], nxt.start_y - cur_F[1]) <= 0.005:
                    cur_F = (nxt.end_x, nxt.end_y)
                else:
                    cur_F = (nxt.start_x, nxt.start_y)
                cur_seg = nxt

            # Never re-bend a chain that carries an interior same-net branch contact;
            # use full body-to-body copper overlap (Codex F) and verify preserved terminal contacts.
            from pcb_modification import _pt_seg
            from geometry_utils import (
                point_to_segment_distance as _be_pt_seg_d,
                segment_to_segment_closest_points as _be_seg_closest,
                via_copper_layers as _pe_via_layers,
            )
            from net_queries import expand_pad_layers as _pe_expand_layers
            _pe_cu_layers = list(getattr(getattr(pcb_data, 'board_info', None),
                                         'copper_layers', None) or ['F.Cu', 'B.Cu'])
            chain_id_set = {id(x) for x in stub_chain}
            has_t = False
            _preserved_branches = []
            for osg in segs:
                if id(osg) in chain_id_set or osg.layer != best.layer:
                    continue
                ow_h = (osg.width or 0.2) / 2.0
                bw_h = (best.width or 0.2) / 2.0
                rw_h = (stub_chain[-1].width or 0.2) / 2.0
                touches_chain = False
                for _idx_c, cs in enumerate(stub_chain):
                    d_oc, _po, _pc = _be_seg_closest(osg, cs)
                    if d_oc <= ow_h + (cs.width or 0.2) / 2.0 + 0.01:
                        touches_chain = True
                        # Allow ONLY physical contact at preserved terminals E (on stub_chain[0])
                        # or cur_F (on stub_chain[-1]); any other contact is an interior branch.
                        at_E = (_idx_c == 0 and _pt_seg(E[0], E[1], osg.start_x, osg.start_y, osg.end_x, osg.end_y) <= ow_h + bw_h - 1e-4)
                        at_F = (_idx_c == len(stub_chain) - 1 and _pt_seg(cur_F[0], cur_F[1], osg.start_x, osg.start_y, osg.end_x, osg.end_y) <= ow_h + rw_h - 1e-4)
                        if not (at_E or at_F):
                            has_t = True
                            break
                if has_t:
                    break
                if touches_chain:
                    _preserved_branches.append(osg)
            if has_t:
                continue
            # Filter vias by actual copper layer BEFORE removed-path check (Codex P2 #15)
            _layer_other_vias = [v for v in vias_nid
                                 if best.layer in _pe_via_layers(v, _pe_cu_layers)]
            _body_hit = False
            for v in _layer_other_vias:
                vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
                if (_m.hypot(v.x - E[0], v.y - E[1]) <= 0.025
                        or _m.hypot(v.x - cur_F[0], v.y - cur_F[1]) <= 0.025):
                    continue
                if any(_be_pt_seg_d(v.x, v.y, cs.start_x, cs.start_y, cs.end_x, cs.end_y)
                       <= vr + (cs.width or 0.2) / 2.0 + 0.02 for cs in stub_chain):
                    _body_hit = True
                    break
            _layer_other_pads = []
            _preserved_pads = []
            if not _body_hit:
                real_leg_w = (stub_chain[-1].width or 0.2)
                for p2 in pads:
                    if p2 is pad:
                        continue
                    if getattr(p2, 'pad_type', '') == 'np_thru_hole':
                        continue
                    if not pad_is_plated_through(p2):
                        if best.layer not in _pe_expand_layers(getattr(p2, 'layers', None) or (), _pe_cu_layers):
                            continue
                    _layer_other_pads.append(p2)
                    # Allow p2 ONLY if the preserved outer endpoint cap physically overlaps p2
                    # on this layer (no +0.02 slack) and no non-final segment touches p2 (Codex #3).
                    if any(_seg_pad_edge_dist_exact(cs, p2) <= (cs.width or 0.2) / 2.0 + 0.02
                           for cs in stub_chain):
                        if point_to_pad_distance(cur_F[0], cur_F[1], p2) > real_leg_w / 2.0 - 1e-4:
                            _body_hit = True
                            break
                        if any(_seg_pad_edge_dist_exact(cs, p2) <= (cs.width or 0.2) / 2.0 + 0.02
                               for cs in stub_chain[:-1]):
                            _body_hit = True
                            break
                        _preserved_pads.append(p2)
            if _body_hit:
                continue

            # Measure entry angle on the REAL entry leg (last segment in stub_chain)
            real_leg = stub_chain[-1]
            # Direction pointing from cur_F toward E along real_leg
            if _m.hypot(real_leg.end_x - cur_F[0], real_leg.end_y - cur_F[1]) <= 0.005:
                leg_near = (real_leg.start_x, real_leg.start_y)
            else:
                leg_near = (real_leg.end_x, real_leg.end_y)
            entry_dir = _m.degrees(_m.atan2(leg_near[1] - cur_F[1],
                                            leg_near[0] - cur_F[0])) % 180.0
            long_axis, face_normal = _pad_entry_info(pad)
            bad_angle = (_angle_between(entry_dir, face_normal) > 30.0
                         and _angle_between(entry_dir, long_axis) > 15.0)
            # Also fix off-angle <0.15mm quantization stubs even if real_leg is straight
            has_off_angle_stub = False
            if len(stub_chain) > 1:
                stub_dir = _m.degrees(_m.atan2(E[1] - F[1], E[0] - F[0])) % 180.0
                if min(abs((stub_dir % 45.0)), abs(45.0 - (stub_dir % 45.0))) > 1.0:
                    has_off_angle_stub = True
            if not bad_angle and not has_off_angle_stub:
                continue  # already clean orthogonal/axial entry with no off-angle stub

            res = _try_rebend(pcb_data, nid, best, pad,
                              clears_fn=clears_fn, extra_foreign=extra_foreign,
                              same_net_segs=segs,
                              chain_segs=stub_chain, outer_F=cur_F, pad_E=E,
                              config=config,
                              other_pads=_layer_other_pads,
                              preserved_pads=_preserved_pads,
                              other_vias=_layer_other_vias,
                              preserved_branches=_preserved_branches)
            if res is None: continue
            r_segs,a_segs=res
            # Connectivity is preserved BY CONSTRUCTION: the re-bend replaces
            # segment F->E with F->B->E, keeping both endpoints F and E attached
            # to exactly what they were attached to before. No connectivity gate
            # needed (and it would dominate runtime on dense boards).
            removed.extend(r_segs); added.extend(a_segs)
            for asg in a_segs:
                extra_foreign[asg.layer].append(asg)
            nets_changed.add(nid)
            # update segs list so subsequent pads on this net see new copper
            r_ids={id(x) for x in r_segs}
            segs=[x for x in segs if id(x) not in r_ids]+a_segs
    try:
        del pcb_data._beautify_clr
        pcb_data.__dict__.pop('_beautify_nc', None)
    except AttributeError:
        pass
    # Cancel transient additions that were later replaced by another pad on the same net (Codex #2)
    all_rem_ids = {id(s) for s in removed}
    net_removed = []
    seen_rem = set()
    for s in removed:
        if id(s) in orig_seg_ids and id(s) not in seen_rem:
            seen_rem.add(id(s))
            net_removed.append(s)
    net_added = [s for s in added if id(s) not in all_rem_ids]
    return net_removed, net_added




def beautify_channel_center(pcb_data, config=None, scope_net_ids=None,
                            skip_net_ids=None, readonly_seg_ids=None,
                            spatial_adapter=None):
    """PASS C -- Pro-PCB channel centering.

    Slides straight octolinear interior runs (>= 1.0 mm) orthogonally away from
    hugging one obstacle clearance wall toward the open channel midline by
    extending/shortening their two flanking 45/90-degree segments along their
    existing directions (3-segment U/Z slide: ZERO new segments, ZERO new bends,
    ZERO off-angle joints, verbatim outer endpoints).

    Every move is gated on exact clearance (foreign pads/segs/vias/holes,
    keepouts, board edge, pairwise netclasses, per-layer .kicad_dru, plus
    earlier moves in this pass) and strict same-net non-overlap/non-crossing,
    so it introduces zero DRC violations and zero opens.
    Returns (removed_segments, added_segments).
    """
    from kicad_parser import is_immutable_copper
    from clearance_batch import make_fast_exact_segment_clearance_checker
    from pcb_modification import (_seg_seg_min_dist, _pt_seg)
    from geometry_utils import (segments_intersect, via_copper_layers,
                                point_to_segment_distance as _cc_pt_seg_d)
    from check_drc import (segment_to_rect_distance as _cc_seg_rect_d,
                           _into_pad_frame as _cc_into_pad_frame,
                           point_to_pad_distance as _cc_pt_pad_d)
    from kicad_parser import pad_is_plated_through as _cc_pad_th
    from net_queries import expand_pad_layers as _cc_expand_layers
    from beautify_jog import _chain_segments

    clr = getattr(config, 'clearance', 0.1) if config else 0.1
    nc = (getattr(config, 'net_clearances', None) or None) if config else None
    bec = (getattr(config, 'board_edge_clearance', 0.0) or 0.0) if config else 0.0
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    sense_nets = _sense_net_ids(pcb_data)

    clears_fn = make_fast_exact_segment_clearance_checker(
        pcb_data, clearance=clr, net_clearances=nc,
        board_edge_clearance=bec, config=config,
        spatial_adapter=spatial_adapter)

    # Spatial obstacle grid per layer (segments + layer-accurate vias)
    _ocell = 2.0
    _max_ch_dist = 4.0
    layer_obs_grid = defaultdict(lambda: defaultdict(list))
    dead_seg_ids = set()

    layers_present = {s.layer for s in pcb_data.segments}
    for s in pcb_data.segments:
        g = layer_obs_grid[s.layer]
        hw = (s.width or 0.2) / 2.0
        gx0 = int(math.floor((min(s.start_x, s.end_x) - hw) / _ocell))
        gx1 = int(math.floor((max(s.start_x, s.end_x) + hw) / _ocell))
        gy0 = int(math.floor((min(s.start_y, s.end_y) - hw) / _ocell))
        gy1 = int(math.floor((max(s.start_y, s.end_y) + hw) / _ocell))
        item = ('seg', s.start_x, s.start_y, s.end_x, s.end_y, id(s), hw)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                g[(gx, gy)].append(item)
    for v in pcb_data.vias:
        vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
        v_layers = set(via_copper_layers(v, cu_layers)) & layers_present
        gx0 = int(math.floor((v.x - vr) / _ocell))
        gx1 = int(math.floor((v.x + vr) / _ocell))
        gy0 = int(math.floor((v.y - vr) / _ocell))
        gy1 = int(math.floor((v.y + vr) / _ocell))
        item = ('via', v.x, v.y, vr, -1)
        for layer in v_layers:
            g = layer_obs_grid[layer]
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    g[(gx, gy)].append(item)

    def _side_clearances(px, py, nx, ny, layer, exclude_ids):
        """Return (d_pos, d_neg) perpendicular clearance to nearest obstacle on
        +n and -n sides of (px, py) within _max_ch_dist, or None if open."""
        g = layer_obs_grid[layer]
        r_cells = int(math.ceil(_max_ch_dist / _ocell))
        cx0 = int(math.floor(px / _ocell))
        cy0 = int(math.floor(py / _ocell))
        d_pos = None
        d_neg = None
        seen_obs = set()
        for gx in range(cx0 - r_cells, cx0 + r_cells + 1):
            for gy in range(cy0 - r_cells, cy0 + r_cells + 1):
                for item in g.get((gx, gy), ()):
                    kind = item[0]
                    if kind == 'seg':
                        oid = item[5]
                        if oid in exclude_ids or oid in dead_seg_ids or oid in seen_obs:
                            continue
                        seen_obs.add(oid)
                        ax, ay, bx, by, hw = item[1], item[2], item[3], item[4], item[6]
                        dx, dy = bx - ax, by - ay
                        L2 = dx * dx + dy * dy
                        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
                        qx, qy = ax + t * dx, ay + t * dy
                        vx, vy = qx - px, qy - py
                        d = math.hypot(vx, vy)
                        if d > _max_ch_dist or d < 1e-6:
                            continue
                        proj = vx * nx + vy * ny
                        # Only count obstacles that actually lie laterally to the run
                        if abs(proj) < 0.35 * d:
                            continue
                        eff_d = max(0.0, d - hw)
                        if proj > 0:
                            if d_pos is None or eff_d < d_pos:
                                d_pos = eff_d
                        else:
                            if d_neg is None or eff_d < d_neg:
                                d_neg = eff_d
                    else:
                        vx_c, vy_c, vr = item[1], item[2], item[3]
                        vkey = ('v', vx_c, vy_c)
                        if vkey in seen_obs:
                            continue
                        seen_obs.add(vkey)
                        vx, vy = vx_c - px, vy_c - py
                        d = math.hypot(vx, vy)
                        if d > _max_ch_dist or d < 1e-6:
                            continue
                        proj = vx * nx + vy * ny
                        if abs(proj) < 0.35 * d:
                            continue
                        eff_d = max(0.0, d - vr)
                        if proj > 0:
                            if d_pos is None or eff_d < d_pos:
                                d_pos = eff_d
                        else:
                            if d_neg is None or eff_d < d_neg:
                                d_neg = eff_d
        return d_pos, d_neg

    def _run_asymmetry(ax, ay, bx, by, nx, ny, layer, exclude_ids):
        L = math.hypot(bx - ax, by - ay)
        n_s = max(3, min(7, int(L / 1.0) + 1))
        pos_list = []
        neg_list = []
        for k in range(n_s):
            t = 0.15 + 0.70 * (k / max(1, n_s - 1))
            px = ax + t * (bx - ax)
            py = ay + t * (by - ay)
            dp, dn = _side_clearances(px, py, nx, ny, layer, exclude_ids)
            if dp is not None:
                pos_list.append(dp)
            if dn is not None:
                neg_list.append(dn)
        if not pos_list or not neg_list:
            return None, None, None
        dp_min = min(pos_list)
        dn_min = min(neg_list)
        denom = dp_min + dn_min
        if denom < 1e-6:
            return None, None, None
        return abs(dp_min - dn_min) / denom, dp_min, dn_min

    def _is_prot(s):
        return (getattr(s, 'graphic', False) or is_immutable_copper(s)
                or (readonly_seg_ids is not None and id(s) in readonly_seg_ids))

    extra_foreign = defaultdict(list)

    def _clears_all(nid, x1, y1, x2, y2, layer, w):
        if not clears_fn(x1, y1, x2, y2, layer, nid, w):
            return False
        return _clears_extra_foreign_exact(
            extra_foreign, layer, nid, x1, y1, x2, y2, w,
            clr, net_clearances=nc, config=config)

    def _same_net_ok_3(new_segs, other_segs, p0, p3):
        return _same_net_segments_clean(new_segs, other_segs, (p0, p3), tol=0.025)

    def _seg_pad_dist_cc(seg, pad):
        if getattr(pad, 'polygons', None):
            n_s = max(2, int(math.hypot(seg.end_x - seg.start_x, seg.end_y - seg.start_y) / 0.1) + 1)
            return min(_cc_pt_pad_d(seg.start_x + (seg.end_x - seg.start_x) * k / n_s,
                                    seg.start_y + (seg.end_y - seg.start_y) * k / n_s, pad)
                       for k in range(n_s + 1))
        if pad.shape in ('circle', 'oval'):
            cr = min(pad.size_x, pad.size_y) / 2.0
        elif pad.shape == 'roundrect':
            cr = pad.roundrect_rratio * min(pad.size_x, pad.size_y)
        else:
            cr = 0.0
        ax, ay, bx, by = seg.start_x, seg.start_y, seg.end_x, seg.end_y
        if getattr(pad, 'rect_rotation', 0):
            rad = math.radians(pad.rect_rotation)
            c_r, s_r = math.cos(rad), math.sin(rad)
            ax, ay = _cc_into_pad_frame(ax, ay, pad, c_r, s_r)
            bx, by = _cc_into_pad_frame(bx, by, pad, c_r, s_r)
        return _cc_seg_rect_d(ax, ay, bx, by, pad.global_x, pad.global_y,
                              pad.size_x / 2.0, pad.size_y / 2.0, cr)[0]

    by_net_layer = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            by_net_layer[(s.net_id, s.layer)].append(s)

    removed = []
    added = []

    for (nid, layer), segs in sorted(by_net_layer.items()):
        if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets:
            continue
        mod_segs = [s for s in segs if not _is_prot(s)]
        if len(mod_segs) < 3:
            continue
        vias_nid = [v for v in pcb_data.vias if v.net_id == nid]
        pads_nid = pcb_data.pads_by_net.get(nid, [])
        # Build anchor / branch / protected endpoint sets
        inc = defaultdict(int)
        prot_pts = set()
        for s in segs:
            inc[(round(s.start_x, 3), round(s.start_y, 3))] += 1
            inc[(round(s.end_x, 3), round(s.end_y, 3))] += 1
            if _is_prot(s):
                prot_pts.add((round(s.start_x, 3), round(s.start_y, 3)))
                prot_pts.add((round(s.end_x, 3), round(s.end_y, 3)))
        pinned_pts = {k for k, v in inc.items() if v > 2} | prot_pts
        for v in vias_nid:
            pinned_pts.add((round(v.x, 3), round(v.y, 3)))
        pad_circles = []
        for p in pads_nid:
            px, py = getattr(p, 'global_x', 0.0), getattr(p, 'global_y', 0.0)
            pinned_pts.add((round(px, 3), round(py, 3)))
            reach = max(getattr(p, 'size_x', 0.0) or 0.0,
                        getattr(p, 'size_y', 0.0) or 0.0) * 0.75 + 0.25
            pad_circles.append((px, py, reach))

        def _is_pinned_pt(pt):
            key = (round(pt[0], 3), round(pt[1], 3))
            if key in pinned_pts:
                return True
            for (px, py, reach) in pad_circles:
                if math.hypot(pt[0] - px, pt[1] - py) <= reach:
                    return True
            for v in vias_nid:
                if math.hypot(pt[0] - v.x, pt[1] - v.y) <= (v.size or 0.6) / 2.0 + 0.1:
                    return True
            return False

        cur_layer_segs = list(segs)

        for poly, chain_segs in _chain_segments(mod_segs):
            m = len(chain_segs)
            if m < 3:
                continue
            i = 1
            while i < m - 1:
                s_prev = chain_segs[i - 1]
                s_mid = chain_segs[i]
                s_next = chain_segs[i + 1]
                p0, p1, p2, p3 = poly[i - 1], poly[i], poly[i + 1], poly[i + 2]
                w = s_mid.width if s_mid.width > 0 else 0.2
                # Must share uniform width across the 3-segment window
                if (abs((s_prev.width or w) - w) > 1e-4
                        or abs((s_next.width or w) - w) > 1e-4):
                    i += 1
                    continue
                L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if L < 1.0:
                    i += 1
                    continue
                # Must be strictly octolinear (0/45/90/135)
                ang = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0])) % 45.0
                if min(ang, 45.0 - ang) > 1.0:
                    i += 1
                    continue
                if _is_pinned_pt(p1) or _is_pinned_pt(p2):
                    i += 1
                    continue
                ux, uy = (p2[0] - p1[0]) / L, (p2[1] - p1[1]) / L
                nx, ny = -uy, ux
                d_prev = (p1[0] - p0[0], p1[1] - p0[1])
                d_next = (p3[0] - p2[0], p3[1] - p2[1])
                l_prev = math.hypot(*d_prev)
                l_next = math.hypot(*d_next)
                if l_prev < 0.15 or l_next < 0.15:
                    i += 1
                    continue
                dot_p = d_prev[0] * nx + d_prev[1] * ny
                dot_n = d_next[0] * nx + d_next[1] * ny
                if abs(dot_p) < 0.5 * l_prev or abs(dot_n) < 0.5 * l_next:
                    i += 1
                    continue

                # Check no interior T-junction, body crossing, same-net via barrel,
                # or same-net pad outline contacts ANY of the 3 moving segments (Codex #5).
                tri_segs = (s_prev, s_mid, s_next)
                tri_ids = {id(s_prev), id(s_mid), id(s_next)}
                other_layer_segs = [osg for osg in cur_layer_segs if id(osg) not in tri_ids]
                has_contact = False
                for v in vias_nid:
                    if layer not in via_copper_layers(v, cu_layers):
                        continue
                    vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
                    if (math.hypot(v.x - p0[0], v.y - p0[1]) <= 0.025
                            or math.hypot(v.x - p3[0], v.y - p3[1]) <= 0.025):
                        continue
                    if any(_cc_pt_seg_d(v.x, v.y, rs.start_x, rs.start_y, rs.end_x, rs.end_y)
                           <= vr + w / 2.0 + 0.02 for rs in tri_segs):
                        has_contact = True
                        break
                if not has_contact:
                    for pad in pads_nid:
                        if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                            continue
                        if not _cc_pad_th(pad):
                            if layer not in _cc_expand_layers(getattr(pad, 'layers', None) or (), cu_layers):
                                continue
                        if _seg_pad_dist_cc(s_mid, pad) <= w / 2.0 + 0.02:
                            has_contact = True
                            break
                        if (_cc_pt_pad_d(p0[0], p0[1], pad) > w / 2.0 + 0.02
                                and _seg_pad_dist_cc(s_prev, pad) <= w / 2.0 + 0.02):
                            has_contact = True
                            break
                        if (_cc_pt_pad_d(p3[0], p3[1], pad) > w / 2.0 + 0.02
                                and _seg_pad_dist_cc(s_next, pad) <= w / 2.0 + 0.02):
                            has_contact = True
                            break
                if not has_contact:
                    for osg in other_layer_segs:
                        ow = osg.width or 0.2
                        cr = (w + ow) / 2.0 + 0.02
                        for rs in tri_segs:
                            if _seg_seg_min_dist(rs.start_x, rs.start_y, rs.end_x, rs.end_y,
                                                 osg.start_x, osg.start_y, osg.end_x, osg.end_y) <= cr:
                                at_p0 = (math.hypot(osg.start_x - p0[0], osg.start_y - p0[1]) <= 0.025
                                         or math.hypot(osg.end_x - p0[0], osg.end_y - p0[1]) <= 0.025)
                                at_p3 = (math.hypot(osg.start_x - p3[0], osg.start_y - p3[1]) <= 0.025
                                         or math.hypot(osg.end_x - p3[0], osg.end_y - p3[1]) <= 0.025)
                                if rs is s_mid or not (at_p0 or at_p3):
                                    has_contact = True
                                    break
                        if has_contact:
                            break
                if has_contact:
                    i += 1
                    continue

                # Measure current channel asymmetry along s_mid
                cur_asym, dp, dn = _run_asymmetry(p1[0], p1[1], p2[0], p2[1],
                                                  nx, ny, layer, tri_ids)
                if cur_asym is None or cur_asym <= 0.22 or abs(dp - dn) <= 0.14:
                    i += 1
                    continue

                ideal_delta = max(-1.5, min(1.5, 0.5 * (dp - dn)))
                moved = False
                for frac in (1.0, 0.75, 0.5, 0.25):
                    delta = round(ideal_delta * frac / 0.025) * 0.025
                    if abs(delta) < 0.05:
                        continue
                    t1 = delta / dot_p
                    t2 = delta / dot_n
                    if 1.0 + t1 <= 0.0 or 1.0 - t2 <= 0.0:
                        continue
                    np1 = (p1[0] + t1 * d_prev[0], p1[1] + t1 * d_prev[1])
                    np2 = (p2[0] + t2 * d_next[0], p2[1] + t2 * d_next[1])
                    if (math.hypot(np1[0] - p0[0], np1[1] - p0[1]) < 0.15
                            or math.hypot(p3[0] - np2[0], p3[1] - np2[1]) < 0.15):
                        continue
                    n_dx, n_dy = np2[0] - np1[0], np2[1] - np1[1]
                    if n_dx * ux + n_dy * uy < 0.30:
                        continue
                    new_asym, _, _ = _run_asymmetry(np1[0], np1[1], np2[0], np2[1],
                                                    nx, ny, layer, tri_ids)
                    if new_asym is None or new_asym >= cur_asym - 0.05:
                        continue
                    if not (_clears_all(nid, p0[0], p0[1], np1[0], np1[1], layer, w)
                            and _clears_all(nid, np1[0], np1[1], np2[0], np2[1], layer, w)
                            and _clears_all(nid, np2[0], np2[1], p3[0], p3[1], layer, w)):
                        continue
                    cand_segs = [
                        Segment(start_x=p0[0], start_y=p0[1], end_x=np1[0], end_y=np1[1],
                                width=w, layer=layer, net_id=nid),
                        Segment(start_x=np1[0], start_y=np1[1], end_x=np2[0], end_y=np2[1],
                                width=w, layer=layer, net_id=nid),
                        Segment(start_x=np2[0], start_y=np2[1], end_x=p3[0], end_y=p3[1],
                                width=w, layer=layer, net_id=nid),
                    ]
                    if not _same_net_ok_3(cand_segs, other_layer_segs, p0, p3):
                        continue
                    removed.extend([s_prev, s_mid, s_next])
                    dead_seg_ids |= tri_ids
                    added.extend(cand_segs)
                    for ns in cand_segs:
                        extra_foreign[layer].append(ns)
                        # Add shifted segments to obstacle grid for later nets
                        g = layer_obs_grid[layer]
                        hw = w / 2.0
                        gx0 = int(math.floor((min(ns.start_x, ns.end_x) - hw) / _ocell))
                        gx1 = int(math.floor((max(ns.start_x, ns.end_x) + hw) / _ocell))
                        gy0 = int(math.floor((min(ns.start_y, ns.end_y) - hw) / _ocell))
                        gy1 = int(math.floor((max(ns.start_y, ns.end_y) + hw) / _ocell))
                        item = ('seg', ns.start_x, ns.start_y, ns.end_x, ns.end_y, id(ns), hw)
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                g[(gx, gy)].append(item)
                    cur_layer_segs = other_layer_segs + cand_segs
                    moved = True
                    break
                # Skip past the modified flanking segment so we never double-edit it
                i += 3 if moved else 1

    return removed, added


def run_beautify(pcb_data, scope_net_ids=None, skip_net_ids=None, config=None,
                 stub=True, pad_entry=True):
    """Run both beautification passes; returns (removed_segments, added_segments)."""
    removed = []
    added = []
    if stub:
        r1, _n1 = beautify_stub_cleanup(pcb_data, scope_net_ids=scope_net_ids, skip_net_ids=skip_net_ids)
        removed.extend(r1)
    if pad_entry:
        r2a, r2b = beautify_pad_entry(pcb_data, config=config, scope_net_ids=scope_net_ids, skip_net_ids=skip_net_ids)
        removed.extend(r2a); added.extend(r2b)
    return removed, added

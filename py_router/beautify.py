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
try:
    from grid_router import seg_pad_edge_dist_analytic as _rust_seg_pad_edge_dist_analytic
except Exception:
    _rust_seg_pad_edge_dist_analytic = None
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


def _resolve_beautify_tiers(config):
    """Return (nom_clr, eff_clr, has_desc, nc_nom, nc_eff, bec) honoring binding
    board_min_clearance (Codex R1 P1 #9, R2 P1 #6) and preserving explicitly
    assigned non-Default netclasses when resolving descended Default clearances."""
    from pcb_modification import _resolve_descended_clearance
    raw_nom = float(getattr(config, 'clearance', 0.1) if config else 0.1)
    bec = float((getattr(config, 'board_edge_clearance', 0.0) or 0.0) if config else 0.0)
    bmin = 0.0
    if config is not None:
        _rules = getattr(config, 'rules', None)
        if _rules is not None:
            _bm = getattr(_rules, 'board_min', None) or {}
            bmin = max(bmin, float(_bm.get('min_clearance', 0.0) or 0.0))
        bmin = max(bmin, float(getattr(config, 'board_min_clearance', 0.0) or 0.0))
    nom_clr = max(raw_nom, bmin)
    eff_clr = max(_resolve_descended_clearance(raw_nom, config), bmin)
    has_desc = (eff_clr < nom_clr - 1e-6)
    nc_raw = (getattr(config, 'net_clearances', None) or None) if config else None
    nc_nom = ({k: max(float(v), bmin) for k, v in nc_raw.items()} if nc_raw else None)
    # #530 / Wave 6 integration fix: config.net_clearances contains ONLY nets
    # assigned to NON-Default netclasses (Default-class nets are absent and fall
    # back to clearance=eff_clr). fix_project_for_output lowers ONLY the Default
    # netclass in .kicad_pro, so EVERY entry in nc_nom (even one whose clearance
    # happens to equal raw_nom, e.g. guide_W0.4/guide_W0.254) MUST stay at its
    # declared class clearance in nc_eff!
    nc_eff = nc_nom
    return nom_clr, eff_clr, has_desc, nc_nom, nc_eff, bec


def _fg_shape_stroke_half(sh):
    sw = float(getattr(sh, 'stroke_width', 0.0) or 0.0)
    for m in (getattr(sh, 'members', None) or ()):
        sw = max(sw, float(getattr(m, 'stroke_width', getattr(m, 'width', 0.0)) or 0.0))
    return sw / 2.0


def _fg_seg_shape_dist(seg, sh):
    """Exact signed edge-to-edge clearance from segment copper to a filled graphic shape.
    Positive = clear; negative = penetration depth (deeper inside polygon -> more negative;
    Codex R2 P1 #10). Includes stroke width on both circles and polygons."""
    from geometry_utils import (point_to_segment_distance as _fg_p2s,
                                segment_to_segment_distance as _fg_s2s)
    sw = (getattr(seg, 'width', 0.2) or 0.2) / 2.0
    stroke_half = _fg_shape_stroke_half(sh)
    circ = getattr(sh, 'circle', None)
    if circ is not None:
        cx, cy, rad = circ[0], circ[1], circ[2]
        d_c = _fg_p2s(cx, cy, seg.start_x, seg.start_y, seg.end_x, seg.end_y)
        return d_c - (rad + stroke_half) - sw
    ring = sh.ring
    nr = len(ring)
    if nr < 2:
        return float('inf')

    def _pt_edge_dist(px, py):
        bd = float('inf')
        for ri in range(nr):
            ax, ay = ring[ri]
            bx, by = ring[(ri + 1) % nr]
            d = _fg_p2s(px, py, ax, ay, bx, by)
            if d < bd:
                bd = d
        return bd

    # Sample along segment to distinguish shallow corner graze vs deep interior penetration
    seg_len = math.hypot(seg.end_x - seg.start_x, seg.end_y - seg.start_y)
    n_s = max(2, min(16, int(seg_len / 0.15) + 1))
    inside_depths = []
    for k in range(n_s + 1):
        t = k / float(n_s)
        px = seg.start_x + t * (seg.end_x - seg.start_x)
        py = seg.start_y + t * (seg.end_y - seg.start_y)
        if sh.contains(px, py):
            inside_depths.append(_pt_edge_dist(px, py))
    if inside_depths:
        return -(max(inside_depths) + stroke_half + sw)

    best = float('inf')
    for ri in range(nr):
        ax, ay = ring[ri]
        bx, by = ring[(ri + 1) % nr]
        d = _fg_s2s(seg.start_x, seg.start_y, seg.end_x, seg.end_y, ax, ay, bx, by)
        if d < best:
            best = d
            if best <= 0.0:
                break
    return best - stroke_half - sw


def _fg_degrades_any_shape(shapes, old_segs, new_segs, req_clr):
    """Per-shape unnetted filled-graphic guard (Codex R1 P1 #12, R2 P1 #10):
    reject if any individual foreign shape gets a new violation (< req_clr)
    or deeper penetration (min_dist_new < min_dist_old - 1e-5)."""
    if not shapes or not new_segs:
        return False
    max_hw = max(((s.width or 0.2) / 2.0 for s in new_segs), default=0.1)
    pad_m = req_clr + max_hw + 0.5
    nx0 = min(min(s.start_x, s.end_x) for s in new_segs) - pad_m
    nx1 = max(max(s.start_x, s.end_x) for s in new_segs) + pad_m
    ny0 = min(min(s.start_y, s.end_y) for s in new_segs) - pad_m
    ny1 = max(max(s.start_y, s.end_y) for s in new_segs) + pad_m
    for sh in shapes:
        gx0, gy0, gx1, gy1 = sh._bbox
        if nx0 > gx1 or nx1 < gx0 or ny0 > gy1 or ny1 < gy0:
            continue
        d_new = min(_fg_seg_shape_dist(s, sh) for s in new_segs)
        if d_new >= req_clr - 1e-6:
            continue
        d_old = (min(_fg_seg_shape_dist(s, sh) for s in old_segs)
                 if old_segs else float('inf'))
        if d_new < d_old - 1e-5:
            return True
    return False


def _fg_degrades_foreign_shapes(shapes, nid, old_segs, new_segs, base_clr,
                                net_clearances=None, config=None, layer=None):
    """Unified pair-aware filled-copper guard for all beautify splices
    (Wave 8D / Codex P1 #1): checks every filled graphic shape on `layer`
    whose `sh.net_id != nid` (both unnetted art and other-net filled polygons)
    using pair-aware required clearance."""
    if not shapes or not new_segs:
        return False
    nc = net_clearances or {}
    c_nid = max(base_clr, float(nc.get(nid, base_clr) or base_clr))
    if config is not None and layer is not None and hasattr(config, 'layer_clearance'):
        c_nid = max(c_nid, float(config.layer_clearance(layer, c_nid) or c_nid))
    max_hw = max(((s.width or 0.2) / 2.0 for s in new_segs), default=0.1)
    seg_x0 = min(min(s.start_x, s.end_x) for s in new_segs)
    seg_x1 = max(max(s.start_x, s.end_x) for s in new_segs)
    seg_y0 = min(min(s.start_y, s.end_y) for s in new_segs)
    seg_y1 = max(max(s.start_y, s.end_y) for s in new_segs)
    for sh in shapes:
        if sh.net_id == nid:
            continue
        req = max(c_nid, float(nc.get(sh.net_id, c_nid) or c_nid))
        if config is not None and hasattr(config, 'pair_clearance'):
            try:
                _pc = config.pair_clearance(nid, sh.net_id, layer=layer)
                if _pc is not None:
                    req = max(req, float(_pc))
            except Exception:
                pass
        if config is not None and layer is not None and hasattr(config, 'layer_clearance'):
            req = max(req, float(config.layer_clearance(layer, req) or req))
        sh_pad = req + max_hw + _fg_shape_stroke_half(sh) + 0.05
        gx0, gy0, gx1, gy1 = sh._bbox
        if seg_x0 - sh_pad > gx1 or seg_x1 + sh_pad < gx0 or seg_y0 - sh_pad > gy1 or seg_y1 + sh_pad < gy0:
            continue
        d_new = min(_fg_seg_shape_dist(s, sh) for s in new_segs)
        if d_new >= req - 1e-6:
            continue
        d_old = (min(_fg_seg_shape_dist(s, sh) for s in old_segs)
                 if old_segs else float('inf'))
        if d_new < d_old - 1e-5:
            return True
    return False


def _sync_adapter_and_caches(pcb_data, spatial_adapter):
    """Always sync supplied adapter (even if Rust backend unavailable) and clear
    stale fallback caches on entry (Codex R2 P1 #1)."""
    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
        pcb_data._foreign_seg_arr_cache = None
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    if spatial_adapter is not None:
        spatial_adapter.sync_from_pcb(pcb_data)


def _clamp_config_layer_floor(config, nom_clr):
    """Wrap config.layer_clearance so a lower layer rule never undercuts
    binding board_min_clearance (Codex R2 P1 #6)."""
    if config is None or not hasattr(config, 'layer_clearance'):
        return config
    bmin = 0.0
    _rules = getattr(config, 'rules', None)
    if _rules is not None:
        _bm = getattr(_rules, 'board_min', None) or {}
        bmin = max(bmin, float(_bm.get('min_clearance', 0.0) or 0.0))
    bmin = max(bmin, float(getattr(config, 'board_min_clearance', 0.0) or 0.0))
    if bmin <= 0.0:
        return config
    class _ClampedConfig:
        def __getattr__(self, name):
            return getattr(config, name)
        def layer_clearance(self, layer, base):
            return max(config.layer_clearance(layer, base), bmin)
    return _ClampedConfig()


def _seg_touches_poly(seg, poly, margin=0.0):
    """True if segment capsule (expanded by margin) intersects or lies inside polygon."""
    if not poly or len(poly) < 3:
        return False
    from geometry_utils import segment_to_segment_distance as _sp_s2s
    if _point_in_polygon(seg.start_x, seg.start_y, poly) or _point_in_polygon(seg.end_x, seg.end_y, poly):
        return True
    nr = len(poly)
    for ri in range(nr):
        ax, ay = poly[ri]
        bx, by = poly[(ri + 1) % nr]
        if _sp_s2s(seg.start_x, seg.start_y, seg.end_x, seg.end_y, ax, ay, bx, by) <= margin + 1e-6:
            return True
    return False


def _clears_extra_foreign_exact(extra_foreign, layer, net_id, x1, y1, x2, y2, w,
                                clr, net_clearances=None, config=None, pcb_data=None):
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
    _has_pw = bool(pcb_data is not None and getattr(pcb_data, '_pairwise_clearances', None))
    if _has_pw:
        from pairwise_clearances import pair_min_clearance as _ef_pw_min
    hw = w * 0.5
    for osg in fsegs:
        if osg.net_id == net_id:
            continue
        f_clr = max(eff, net_clearances.get(osg.net_id, clr) if net_clearances else clr)
        if tc_map:
            f_clr = max(f_clr, tc_map.get(osg.net_id, 0.0))
        if has_lc:
            f_clr = config.layer_clearance(layer, f_clr)
        if _has_pw:
            _p_val = _ef_pw_min(pcb_data, net_id, osg.net_id, layer)
            if _p_val > f_clr:
                f_clr = _p_val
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


_SPED_DEPS = None
_SPED_EXP_CACHE = {}


def _get_sped_deps():
    global _SPED_DEPS
    if _SPED_DEPS is None:
        from check_drc import _into_pad_frame, _point_in_poly, pad_copper_polygons
        from connectivity import pad_unflashed_layers
        from kicad_parser import pad_is_plated_through, pad_drill_capsule
        from net_queries import expand_pad_layers
        from pcb_modification import _pt_seg, _seg_seg_min_dist
        _SPED_DEPS = (
            _into_pad_frame, _point_in_poly, pad_copper_polygons,
            pad_unflashed_layers, pad_is_plated_through, pad_drill_capsule,
            expand_pad_layers, _pt_seg, _seg_seg_min_dist,
        )
    return _SPED_DEPS


def _seg_pad_edge_dist_exact(seg, pad, copper_layers=None, fail_closed_contact=False):
    """Exact analytical minimum edge distance from segment centerline to pad copper on seg.layer.

    Honors per-layer pad_copper_polygons, real KiCad flash rules (connectivity.pad_unflashed_layers),
    and slot/offset drill capsules (kicad_parser.pad_drill_capsule) on unflashed TH layers.
    When fail_closed_contact=True (used to prove physical contact), approximated/unsupported
    padstack shapes without exact layer polygons return inf (fail closed)."""
    if getattr(pad, 'pad_type', '') == 'np_thru_hole':
        return float('inf')
    (_into_pad_frame, _point_in_poly, pad_copper_polygons,
     pad_unflashed_layers, pad_is_plated_through, pad_drill_capsule,
     expand_pad_layers, _pt_seg, _seg_seg_min_dist) = _get_sped_deps()
    ax, ay, bx, by = seg.start_x, seg.start_y, seg.end_x, seg.end_y
    lyr = getattr(seg, 'layer', None)
    if lyr is not None:
        cu_t = tuple(copper_layers) if copper_layers else ('F.Cu', 'B.Cu')
        if lyr not in cu_t:
            cu_t = cu_t + (lyr,)
        raw_l = getattr(pad, 'layers', None)
        raw_t = tuple(raw_l) if raw_l else ()
        ck = (raw_t, cu_t)
        exp_lyrs = _SPED_EXP_CACHE.get(ck)
        if exp_lyrs is None:
            exp_lyrs = frozenset(expand_pad_layers(raw_t, list(cu_t)))
            if len(_SPED_EXP_CACHE) >= 2048:
                _SPED_EXP_CACHE.clear()
            _SPED_EXP_CACHE[ck] = exp_lyrs
        if lyr not in exp_lyrs:
            if pad_is_plated_through(pad):
                p1_d, p2_d, r_d = pad_drill_capsule(pad)
                if r_d > 0.0:
                    return max(0.0, _seg_seg_min_dist(ax, ay, bx, by, p1_d[0], p1_d[1], p2_d[0], p2_d[1]) - r_d)
            return float('inf')
        # Fast-path: default keep_all / non-TH pads never have unflashed layers
        if getattr(pad, 'unconnected_layer_mode', 'keep_all') != 'keep_all' or getattr(pad, 'pad_type', '') == 'thru_hole':
            unflashed = pad_unflashed_layers(pad, exp_lyrs)
            if lyr in unflashed:
                if pad_is_plated_through(pad):
                    p1_d, p2_d, r_d = pad_drill_capsule(pad)
                    if r_d > 0.0:
                        return max(0.0, _seg_seg_min_dist(ax, ay, bx, by, p1_d[0], p1_d[1], p2_d[0], p2_d[1]) - r_d)
                return float('inf')
    if fail_closed_contact and getattr(pad, 'geometry_approximations', None):
        return float('inf')
    shape = getattr(pad, 'shape', '')
    polys = pad_copper_polygons(pad, layer=lyr)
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
    if fail_closed_contact and (getattr(pad, 'geometry_approximations', None)
                                or shape in ('custom', 'trapezoid')):
        return float('inf')
    sx = float(getattr(pad, 'size_x', 0.0) or 0.0)
    sy = float(getattr(pad, 'size_y', 0.0) or 0.0)
    if _rust_seg_pad_edge_dist_analytic is not None:
        _sc = 1 if shape == 'circle' else (2 if shape == 'oval' else (3 if shape == 'roundrect' else 0))
        return _rust_seg_pad_edge_dist_analytic(
            ax, ay, bx, by, pad.global_x, pad.global_y, sx, sy, _sc,
            float(getattr(pad, 'roundrect_rratio', 0.0) or 0.0),
            float(getattr(pad, 'rect_rotation', 0.0) or 0.0),
        )
    if shape == 'circle':
        r = (sx if sx < sy else sy) * 0.5
        d_c = _pt_seg(pad.global_x, pad.global_y, ax, ay, bx, by) - r
        return d_c if d_c > 0.0 else 0.0
    rot_r = getattr(pad, 'rect_rotation', 0)
    if rot_r:
        rad = math.radians(rot_r)
        c_r, s_r = math.cos(rad), math.sin(rad)
        ax, ay = _into_pad_frame(ax, ay, pad, c_r, s_r)
        bx, by = _into_pad_frame(bx, by, pad, c_r, s_r)
    if shape == 'oval':
        r = (sx if sx < sy else sy) * 0.5
        if sx >= sy:
            h = (sx - sy) * 0.5
            d_sp = _seg_seg_min_dist(ax, ay, bx, by,
                                     pad.global_x - h, pad.global_y,
                                     pad.global_x + h, pad.global_y)
        else:
            h = (sy - sx) * 0.5
            d_sp = _seg_seg_min_dist(ax, ay, bx, by,
                                     pad.global_x, pad.global_y - h,
                                     pad.global_x, pad.global_y + h)
        d_o = d_sp - r
        return d_o if d_o > 0.0 else 0.0
    if shape == 'roundrect':
        rr = float(getattr(pad, 'roundrect_rratio', 0.0) or 0.0)
        ms = sx if sx < sy else sy
        cr = rr * ms
        hx = sx * 0.5
        hy = sy * 0.5
        if cr > hx: cr = hx
        if cr > hy: cr = hy
        ihx = hx - cr if hx > cr else 0.0
        ihy = hy - cr if hy > cr else 0.0
        d_rr = _seg_to_aabb_dist(ax, ay, bx, by, pad.global_x, pad.global_y, ihx, ihy) - cr
        return d_rr if d_rr > 0.0 else 0.0
    return _seg_to_aabb_dist(ax, ay, bx, by, pad.global_x, pad.global_y, sx * 0.5, sy * 0.5)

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
        _cs_hw = (getattr(cs, 'width', 0.2) or 0.2) * 0.5
        cs_x0, cs_x1 = (ax, bx) if ax <= bx else (bx, ax)
        cs_y0, cs_y1 = (ay, by) if ay <= by else (by, ay)
        for osg in other_layer_segs:
            _osg_hw = (getattr(osg, 'width', 0.2) or 0.2) * 0.5
            _hw_sum = _cs_hw + _osg_hw
            _lim = tol if tol > (_hw_sum + 0.005) else (_hw_sum + 0.005)
            ox1, oy1, ox2, oy2 = osg.start_x, osg.start_y, osg.end_x, osg.end_y
            if ((ox1 if ox1 > ox2 else ox2) + _lim < cs_x0
                    or (ox1 if ox1 < ox2 else ox2) - _lim > cs_x1
                    or (oy1 if oy1 > oy2 else oy2) + _lim < cs_y0
                    or (oy1 if oy1 < oy2 else oy2) - _lim > cs_y1):
                continue
            d, _p_cs, _p_osg = segment_to_segment_closest_points(cs, osg)
            if d > _lim:
                continue
            if d > tol:
                # Centerlines > tol apart, yet physical copper widths overlap/graze:
                # allow ONLY near an authorized shared anchor where segments diverge
                # cleanly without overlapping along their run away from the anchor.
                _near_auth = any(
                    math.hypot(_p_cs[0] - px, _p_cs[1] - py) <= _hw_sum + tol
                    and math.hypot(_p_osg[0] - px, _p_osg[1] - py) <= _hw_sum + tol
                    for (px, py) in allowed_anchors
                )
                if not _near_auth:
                    return False
                _ox1, _oy1, _ox2, _oy2 = osg.start_x, osg.start_y, osg.end_x, osg.end_y
                for _tf in (0.0, 0.25, 0.5, 0.75, 1.0):
                    _qx = ax + _tf * cdx
                    _qy = ay + _tf * cdy
                    if any(math.hypot(_qx - px, _qy - py) <= _hw_sum + tol for (px, py) in allowed_anchors):
                        continue
                    if _pt_seg(_qx, _qy, _ox1, _oy1, _ox2, _oy2) <= _hw_sum + 0.005:
                        return False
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


def _corpus_net_bend_stats(segs, tol=0.02):
    """Exact twin of corpus_qscore.py's per-net (bends, length_mm) count."""
    pos = defaultdict(list)
    length = 0.0
    for i, s in enumerate(segs):
        length += math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        pos[(round(s.start_x / tol), round(s.start_y / tol))].append((i, True))
        pos[(round(s.end_x / tol), round(s.end_y / tol))].append((i, False))
    bends = 0
    for es in pos.values():
        if len(es) != 2:
            continue
        (i1, s1), (i2, s2) = es
        if i1 == i2:
            continue
        a, b = segs[i1], segs[i2]
        v1 = (a.start_x - a.end_x, a.start_y - a.end_y) if s1 else (a.end_x - a.start_x, a.end_y - a.start_y)
        v2 = (b.start_x - b.end_x, b.start_y - b.end_y) if s2 else (b.end_x - b.start_x, b.end_y - b.start_y)
        if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 1e-9:
            continue
        bends += 1
    return bends, length


def _try_rebend(pcb_data, net_id, s, pad, clears_fn=None, extra_foreign=None,
                same_net_segs=None, chain_segs=None, outer_F=None, pad_E=None, config=None,
                other_pads=None, preserved_pads=None, other_vias=None, preserved_branches=None,
                local_split_ok_fn=None, cand_ok_fn=None):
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
        short_leg = 0 if len2 >= 0.30 else 1
        candidates.append((short_leg, same_side, tot, abs(t), bx, by))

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
                    clr, net_clearances=nc, config=config, pcb_data=pcb_data):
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
                _c0_cu = copper_layers if 'copper_layers' in locals() else None
                _c0_ok = (_seg_pad_edge_dist_exact(_c0[0], pad, copper_layers=_c0_cu, fail_closed_contact=True) <= (w or 0.2) / 2.0 - 1e-4)
                if _c0_ok and preserved_branches:
                    from pcb_modification import _seg_seg_min_dist as _ss_c0
                    for pb in preserved_branches:
                        if _ss_c0(pb.start_x, pb.start_y, pb.end_x, pb.end_y, fx, fy, ex, ey) > (pb.width or 0.2) / 2.0 + (w or 0.2) / 2.0 - 1e-4:
                            _c0_ok = False; break
                if _c0_ok and other_pads:
                    for op in other_pads:
                        if id(op) in _c0_pres:
                            if _seg_pad_edge_dist_exact(_c0[0], op, copper_layers=_c0_cu, fail_closed_contact=True) > (w or 0.2) / 2.0 - 1e-4:
                                _c0_ok = False; break
                        else:
                            if _seg_pad_edge_dist_exact(_c0[0], op, copper_layers=_c0_cu) <= (w or 0.2) / 2.0 + 0.025:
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

    _pres_ids = {id(p) for p in (preserved_pads or ())}
    def _cand_anchors_ok(c_segs):
        from pcb_modification import _pt_seg, _seg_seg_min_dist
        _ca_cu = copper_layers if 'copper_layers' in locals() else None
        # Target pad must keep physical copper contact with the replacement (Codex F)
        if _seg_pad_edge_dist_exact(c_segs[-1], pad, copper_layers=_ca_cu, fail_closed_contact=True) > (c_segs[-1].width or 0.2) / 2.0 - 1e-4:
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
                    if _seg_pad_edge_dist_exact(c_segs[0], op, copper_layers=_ca_cu, fail_closed_contact=True) > (c_segs[0].width or 0.2) / 2.0 - 1e-4:
                        return False
                    for cs in c_segs[1:]:
                        d_b = point_to_pad_distance(cs.start_x, cs.start_y, op)
                        d_cs = _seg_pad_edge_dist_exact(cs, op, copper_layers=_ca_cu)
                        if d_cs < d_b and d_cs <= (cs.width or 0.2) / 2.0 + 0.025:
                            return False
                else:
                    if any(_seg_pad_edge_dist_exact(cs, op, copper_layers=_ca_cu) <= (cs.width or 0.2) / 2.0 + 0.025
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

    for (_bout, _side, _tot, _at, bx, by) in candidates:
        seg1 = Segment(start_x=fx, start_y=fy, end_x=bx, end_y=by,
                       width=w, layer=layer, net_id=net_id)
        seg2 = Segment(start_x=bx, start_y=by, end_x=ex, end_y=ey,
                       width=w, layer=layer, net_id=net_id)
        if not _same_net_segments_clean([seg1, seg2], other_layer, anchors):
            continue
        if not _cand_anchors_ok([seg1, seg2]):
            continue
        if cand_ok_fn is not None and not cand_ok_fn(rem_chain, [seg1, seg2]):
            continue
        if not _clear_seg(fx, fy, bx, by):
            continue
        if not _clear_seg(bx, by, ex, ey):
            continue
        return rem_chain, [seg1, seg2]

    # Local-split landing (F -> P -> B -> E) for long acute segments where
    # a single-bend solution from F exceeds t_max (e.g. a long 45-deg trunk
    # landing cleanly on an oblong/rectangular pad after jog consolidation).
    _sx_p = getattr(pad, 'size_x', 0.0) or 0.0
    _sy_p = getattr(pad, 'size_y', 0.0) or 0.0
    if (len(rem_chain) == 1 and seg_len > 0.65
            and getattr(pad, 'shape', '') != 'circle'
            and min(_sx_p, _sy_p) > 0.0
            and max(_sx_p, _sy_p) / min(_sx_p, _sy_p) >= 1.2):
        _t_base = max(0.32, min(_sx_p, _sy_p) / 2.0 + 0.08)
        _dux, _duy = ux / seg_len, uy / seg_len
        _sgn_order = (1.0, -1.0) if proj_f >= 0.0 else (-1.0, 1.0)
        _split_cands = []
        for _t_st in (_t_base, _t_base + 0.25):
            for _sgn in _sgn_order:
                _bx = ex + _sgn * _t_st * nx
                _by = ey + _sgn * _t_st * ny
                if point_to_pad_distance(_bx, _by, pad) <= 0.02:
                    continue
                _vx = _bx - ex
                _vy = _by - ey
                _raw_s = []
                if abs(_dux) > 1e-9:
                    _raw_s.append(_vx / _dux)
                if abs(_duy) > 1e-9:
                    _raw_s.append(_vy / _duy)
                if abs(_dux - _duy) > 1e-9:
                    _raw_s.append((_vx - _vy) / (_dux - _duy))
                if abs(_dux + _duy) > 1e-9:
                    _raw_s.append((_vx + _vy) / (_dux + _duy))
                _seen_s = []
                for _sv in _raw_s:
                    if _sv < 0.15 or _sv > min(seg_len - 0.15, 2.5):
                        continue
                    if any(abs(_sv - _os) < 1e-5 for _os in _seen_s):
                        continue
                    _seen_s.append(_sv)
                    _px = ex + _sv * _dux
                    _py = ey + _sv * _duy
                    if point_to_pad_distance(_px, _py, pad) <= 0.02:
                        continue
                    _dx_pb = _bx - _px
                    _dy_pb = _by - _py
                    _l_pb = _m.hypot(_dx_pb, _dy_pb)
                    if _l_pb < 0.05:
                        continue
                    if not (abs(_dx_pb) < 1e-5 or abs(_dy_pb) < 1e-5
                            or abs(abs(_dx_pb) - abs(_dy_pb)) < 1e-5):
                        continue
                    _l_fp = _m.hypot(_px - fx, _py - fy)
                    _l_be = _m.hypot(ex - _bx, ey - _by)
                    if _l_fp < 0.05 or _l_be < 0.30:
                        continue
                    if _l_fp + _l_pb + _l_be > seg_len + 1.0:
                        continue
                    # Reject sharp >100 deg hooks at P or B
                    _cos_p = ((_px - fx) * _dx_pb + (_py - fy) * _dy_pb) / (_l_fp * _l_pb)
                    _cos_b = (_dx_pb * (ex - _bx) + _dy_pb * (ey - _by)) / (_l_pb * _l_be)
                    if _cos_p < -0.17 or _cos_b < -0.17:
                        continue
                    _same_s = 0 if (_sgn * proj_f > 0.0) else 1
                    _split_cands.append((_same_s, _l_fp + _l_pb + _l_be, _px, _py, _bx, _by))
        _split_cands.sort(key=lambda c: (c[0], c[1]))
        for (_ss_s, _tot_s, _px, _py, _bx, _by) in _split_cands:
            _s1 = Segment(start_x=fx, start_y=fy, end_x=_px, end_y=_py,
                          width=w, layer=layer, net_id=net_id)
            _s2 = Segment(start_x=_px, start_y=_py, end_x=_bx, end_y=_by,
                          width=w, layer=layer, net_id=net_id)
            _s3 = Segment(start_x=_bx, start_y=_by, end_x=ex, end_y=ey,
                          width=w, layer=layer, net_id=net_id)
            if not _same_net_segments_clean([_s1, _s2, _s3], other_layer, anchors):
                continue
            if not _cand_anchors_ok([_s1, _s2, _s3]):
                continue
            if local_split_ok_fn is not None and not local_split_ok_fn(rem_chain, [_s1, _s2, _s3]):
                continue
            if not (_clear_seg(fx, fy, _px, _py)
                    and _clear_seg(_px, _py, _bx, _by)
                    and _clear_seg(_bx, _by, ex, ey)):
                continue
            return rem_chain, [_s1, _s2, _s3]
    return None


def beautify_pad_entry(pcb_data, config=None, scope_net_ids=None,
                       skip_net_ids=None, readonly_seg_ids=None,
                       spatial_adapter=None, conservative=False):
    """PASS B -- normalize acute/odd-angle pad entries by re-bending the last
    segment so the entry is near-perpendicular to the pad edge (or along its
    major axis), only when the new geometry passes the exact clearance kernels.
    Returns (removed_segments, added_segments)."""
    import math as _m
    from kicad_parser import is_immutable_copper
    from clearance_batch import make_fast_exact_segment_clearance_checker
    from check_drc import filled_graphic_shapes as _bpe_fg_shapes
    clr, eff_clr, has_desc, nc, nc_eff, bec = _resolve_beautify_tiers(config)
    pcb_data._beautify_clr = clr
    pcb_data._beautify_nc = nc
    config_eff = _clamp_config_layer_floor(config, clr)
    _sync_adapter_and_caches(pcb_data, spatial_adapter)
    clears_fn_nom = make_fast_exact_segment_clearance_checker(
        pcb_data, clearance=clr, net_clearances=nc,
        board_edge_clearance=bec, config=config_eff,
        spatial_adapter=spatial_adapter)
    clears_fn_eff_holder = [None]
    _bpe_fg_by_l = defaultdict(list)
    for _sh in _bpe_fg_shapes(pcb_data):
        _bpe_fg_by_l[_sh.layer].append(_sh)
    clears_fn = clears_fn_nom
    extra_foreign = defaultdict(list)
    orig_seg_ids = {id(s) for s in pcb_data.segments}
    sense_nets = _sense_net_ids(pcb_data)
    removed = []
    added = []
    nets_changed = set()
    from check_drc import point_to_pad_distance
    from kicad_parser import pad_is_plated_through
    from net_queries import expand_pad_layers as _bpe_expand_layers
    from beautify_stub_repair import _expand_pad_layers_fast as _bpe_expand_fast
    _bpe_cu_all = list(getattr(getattr(pcb_data, 'board_info', None),
                               'copper_layers', None) or ['F.Cu', 'B.Cu'])
    _bpe_cu_set = frozenset(_bpe_cu_all)
    _bpe_segs_by_net = defaultdict(list)
    for _s in pcb_data.segments:
        _bpe_segs_by_net[_s.net_id].append(_s)
    # Board-wide bend-density baseline (matches corpus_qscore.py) to veto
    # optional 1->3 local-split pad landings that would worsen bends/m on real
    # multi-bend boards while preserving 1-seg/bend-free synthetic shaping.
    _bpe_net_bl = {}
    _bpe_total_b = 0
    _bpe_total_l = 0.0
    for _bnid, _bsegs in _bpe_segs_by_net.items():
        _nb, _nl = _corpus_net_bend_stats(_bsegs)
        _bpe_net_bl[_bnid] = (_nb, _nl)
        _bpe_total_b += _nb
        _bpe_total_l += _nl
    _bpe_vias_by_net = defaultdict(list)
    for _v in pcb_data.vias:
        _bpe_vias_by_net[_v.net_id].append(_v)
    _bpe_zones_by_net = defaultdict(list)
    for _z in (pcb_data.zones or ()):
        _bpe_zones_by_net[_z.net_id].append(_z)
    saved_bpe_segs = pcb_data.segments
    live_bpe_segs = list(saved_bpe_segs)
    _bpe_mutated = False
    try:
      for nid in list(pcb_data.pads_by_net.keys()):
        if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets: continue
        if scope_net_ids is not None and nid not in scope_net_ids: continue
        pads = pcb_data.pads_by_net.get(nid, [])
        segs = list(_bpe_segs_by_net.get(nid, ()))
        if not segs: continue
        live_seg_ids_n = {id(x) for x in segs}
        # Precompute per-pad copper layers and approximate bboxes once per net
        _pad_cu_layers = {}
        _pad_max_r = {}
        for _p in pads:
            if getattr(_p, 'pad_type', '') == 'np_thru_hole':
                _pad_cu_layers[id(_p)] = frozenset()
                continue
            _pl = (_bpe_cu_set if pad_is_plated_through(_p)
                   else _bpe_expand_fast(getattr(_p, 'layers', None), _bpe_cu_all))
            _pad_cu_layers[id(_p)] = _pl
            from check_drc import pad_copper_polygons as _bpe_pcp
            if _bpe_pcp(_p):
                _pad_max_r[id(_p)] = float('inf')
            else:
                _pad_max_r[id(_p)] = max(getattr(_p, 'size_x', 0.0) or 0.0,
                                         getattr(_p, 'size_y', 0.0) or 0.0) * 0.72 + 0.05
        for pad in pads:
            shape = getattr(pad,'shape','')
            if shape == 'circle': continue
            p_layers_cu = _pad_cu_layers.get(id(pad), frozenset())
            if not p_layers_cu:
                continue
            # find entry segment per copper layer on this pad (handles both F.Cu & B.Cu on THT pads)
            best_by_layer = {}
            pgx, pgy = pad.global_x, pad.global_y
            for s in segs:
                if getattr(s, 'graphic', False) or is_immutable_copper(s):
                    continue
                if readonly_seg_ids and id(s) in readonly_seg_ids:
                    continue
                if s.layer not in p_layers_cu:
                    continue
                d1 = _m.hypot(s.start_x - pgx, s.start_y - pgy)
                d2 = _m.hypot(s.end_x - pgx, s.end_y - pgy)
                d = d1 if d1 <= d2 else d2
                cur_b = best_by_layer.get(s.layer)
                if cur_b is None or d < cur_b[0]:
                    best_by_layer[s.layer] = (d, s)
            if not best_by_layer: continue
            for _blyr in sorted(best_by_layer.keys()):
                best = best_by_layer[_blyr][1]
                if id(best) not in live_seg_ids_n:
                    continue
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
                vias_nid = _bpe_vias_by_net.get(nid, ())
                stub_chain = [best]
                cur_F = F
                cur_seg = best
                for _step in range(2):
                    if _m.hypot(cur_seg.end_x - cur_seg.start_x,
                                cur_seg.end_y - cur_seg.start_y) >= 0.30:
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
                bw_h = (best.width or 0.2) * 0.5
                rw_h = (stub_chain[-1].width or 0.2) * 0.5
                _sc_bbs = []
                _sc_x0 = _sc_y0 = float('inf')
                _sc_x1 = _sc_y1 = float('-inf')
                _sc_max_hw = 0.0
                for cs in stub_chain:
                    _chw = (cs.width or 0.2) * 0.5
                    if _chw > _sc_max_hw: _sc_max_hw = _chw
                    _cx0, _cx1 = (cs.start_x, cs.end_x) if cs.start_x <= cs.end_x else (cs.end_x, cs.start_x)
                    _cy0, _cy1 = (cs.start_y, cs.end_y) if cs.start_y <= cs.end_y else (cs.end_y, cs.start_y)
                    if _cx0 < _sc_x0: _sc_x0 = _cx0
                    if _cx1 > _sc_x1: _sc_x1 = _cx1
                    if _cy0 < _sc_y0: _sc_y0 = _cy0
                    if _cy1 > _sc_y1: _sc_y1 = _cy1
                    _sc_bbs.append((cs, _cx0, _cy0, _cx1, _cy1, _chw))
                for osg in segs:
                    if id(osg) in chain_id_set or osg.layer != best.layer:
                        continue
                    ow_h = (osg.width or 0.2) * 0.5
                    _ox0, _ox1 = (osg.start_x, osg.end_x) if osg.start_x <= osg.end_x else (osg.end_x, osg.start_x)
                    _oy0, _oy1 = (osg.start_y, osg.end_y) if osg.start_y <= osg.end_y else (osg.end_y, osg.start_y)
                    _pad_o = ow_h + _sc_max_hw + 0.015
                    if _ox1 + _pad_o < _sc_x0 or _ox0 - _pad_o > _sc_x1 or _oy1 + _pad_o < _sc_y0 or _oy0 - _pad_o > _sc_y1:
                        continue
                    touches_chain = False
                    for _idx_c, (cs, _cx0, _cy0, _cx1, _cy1, _chw) in enumerate(_sc_bbs):
                        _thr_oc = ow_h + _chw + 0.01
                        if _ox1 + _thr_oc < _cx0 or _ox0 - _thr_oc > _cx1 or _oy1 + _thr_oc < _cy0 or _oy0 - _thr_oc > _cy1:
                            continue
                        d_oc, _po, _pc = _be_seg_closest(osg, cs)
                        if d_oc <= _thr_oc:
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
                        if best.layer not in _pad_cu_layers.get(id(p2), frozenset()):
                            continue
                        _layer_other_pads.append(p2)
                        _pr2 = _pad_max_r.get(id(p2), float('inf'))
                        if _pr2 != float('inf'):
                            _lim_p2 = _pr2 + _sc_max_hw + 0.025
                            if (p2.global_x + _lim_p2 < _sc_x0 or p2.global_x - _lim_p2 > _sc_x1
                                    or p2.global_y + _lim_p2 < _sc_y0 or p2.global_y - _lim_p2 > _sc_y1):
                                continue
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
                _psx = getattr(pad, 'size_x', 0.0) or 0.0
                _psy = getattr(pad, 'size_y', 0.0) or 0.0
                _is_circular_oval = (
                    min(_psx, _psy) > 0.0
                    and max(_psx, _psy) < 1.2 * min(_psx, _psy)
                )
                _circ_oval_no_add_bends = False
                if _is_circular_oval and not conservative:
                    # Equal-axis ovals are geometrically circles (no corners):
                    # straighten genuinely off-angle entries unconditionally, and allow
                    # 45-deg rebends only when they add ZERO net bends (collinear merge).
                    _rem45 = entry_dir % 45.0
                    if min(_rem45, 45.0 - _rem45) > 1.0:
                        bad_angle = True
                    else:
                        bad_angle = (_angle_between(entry_dir, face_normal) > 30.0
                                     and _angle_between(entry_dir, long_axis) > 15.0)
                        _circ_oval_no_add_bends = bad_angle
                else:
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

                _use_cfn = clears_fn_nom
                _tier_c = clr
                def _ls_ok(_r_c, _a_c):
                    if _bpe_total_b <= 0 or _bpe_total_l <= 1e-6:
                        return True
                    _old_b, _old_l = _bpe_net_bl.get(nid, (0, 0.0))
                    _rc_ids = {id(x) for x in _r_c}
                    _trial_s = [x for x in segs if id(x) not in _rc_ids] + _a_c
                    _new_b, _new_l = _corpus_net_bend_stats(_trial_s)
                    _db = _new_b - _old_b
                    _dl = _new_l - _old_l
                    return (_bpe_total_b + _db) * _bpe_total_l <= _bpe_total_b * (_bpe_total_l + _dl)

                _cand_ok = None
                if _circ_oval_no_add_bends and not has_off_angle_stub:
                    def _cand_ok(_r_c, _a_c):
                        _ob_co, _ = _bpe_net_bl.get(nid, (0, 0.0))
                        _rc_co = {id(x) for x in _r_c}
                        _nb_co, _ = _corpus_net_bend_stats([x for x in segs if id(x) not in _rc_co] + _a_c)
                        return _nb_co < _ob_co

                res = _try_rebend(pcb_data, nid, best, pad,
                                  clears_fn=_use_cfn, extra_foreign=extra_foreign,
                                  same_net_segs=segs,
                                  chain_segs=stub_chain, outer_F=cur_F, pad_E=E,
                                  config=config,
                                  other_pads=_layer_other_pads,
                                  preserved_pads=_preserved_pads,
                                  other_vias=_layer_other_vias,
                                  preserved_branches=_preserved_branches,
                                  local_split_ok_fn=_ls_ok,
                                  cand_ok_fn=_cand_ok)
                if res is None and has_desc:
                    if any(not clears_fn_nom(cs.start_x, cs.start_y, cs.end_x, cs.end_y,
                                             cs.layer, nid, cs.width or 0.2)
                           for cs in stub_chain):
                        if clears_fn_eff_holder[0] is None:
                            clears_fn_eff_holder[0] = make_fast_exact_segment_clearance_checker(
                                pcb_data, clearance=eff_clr, net_clearances=nc_eff,
                                board_edge_clearance=bec, config=config,
                                spatial_adapter=spatial_adapter)
                        pcb_data._beautify_clr = eff_clr
                        pcb_data._beautify_nc = nc_eff
                        res = _try_rebend(pcb_data, nid, best, pad,
                                          clears_fn=clears_fn_eff_holder[0],
                                          extra_foreign=extra_foreign,
                                          same_net_segs=segs,
                                          chain_segs=stub_chain, outer_F=cur_F, pad_E=E,
                                          config=config,
                                          other_pads=_layer_other_pads,
                                          preserved_pads=_preserved_pads,
                                          other_vias=_layer_other_vias,
                                          preserved_branches=_preserved_branches,
                                          local_split_ok_fn=_ls_ok,
                                          cand_ok_fn=_cand_ok)
                        pcb_data._beautify_clr = clr
                        pcb_data._beautify_nc = nc
                        _tier_c = eff_clr
                if res is not None and _bpe_fg_by_l.get(best.layer):
                    _nc_t = nc_eff if _tier_c == eff_clr else nc
                    if _fg_degrades_foreign_shapes(
                            _bpe_fg_by_l[best.layer], nid, res[0], res[1],
                            _tier_c, net_clearances=_nc_t, config=config, layer=best.layer):
                        res = None
                if res is None: continue
                r_segs,a_segs=res
                r_ids = {id(x) for x in r_segs}
                # When a same-net pour/zone exists on this layer, verify moving the
                # body does not disconnect a pour island (Blocker 4).
                _net_zones_l = _bpe_zones_by_net.get(nid, ())
                if any(z.layer == best.layer for z in _net_zones_l):
                    from check_connected import check_net_connectivity as _bpe_cnc
                    _v_nid_bpe = _bpe_vias_by_net.get(nid, ())
                    _bc = _bpe_cnc(nid, segs, _v_nid_bpe, pads, _net_zones_l, pcb_data=pcb_data)
                    _trial_bpe = [x for x in segs if id(x) not in r_ids] + a_segs
                    _ac = _bpe_cnc(nid, _trial_bpe, _v_nid_bpe, pads, _net_zones_l, pcb_data=pcb_data)
                    if (len(_ac.get('disconnected_pads') or []) > len(_bc.get('disconnected_pads') or [])
                            or (_ac.get('num_components') or 1) > (_bc.get('num_components') or 1)
                            or (_bc.get('connected') and not _ac.get('connected'))):
                        continue
                from pcb_modification import bump_copper_epoch as _bpe_bump_ep
                removed.extend(r_segs); added.extend(a_segs)
                nets_changed.add(nid)
                segs = [x for x in segs if id(x) not in r_ids] + a_segs
                live_seg_ids_n = (live_seg_ids_n - r_ids) | {id(x) for x in a_segs}
                _ob, _ol = _bpe_net_bl.get(nid, (0, 0.0))
                _nb, _nl = _corpus_net_bend_stats(segs)
                _bpe_net_bl[nid] = (_nb, _nl)
                _bpe_total_b += (_nb - _ob)
                _bpe_total_l += (_nl - _ol)
                # Live-splice accepted delta so subsequent legs/nets see exact live copper (Codex R2 P1 #7)
                live_bpe_segs = [x for x in live_bpe_segs if id(x) not in r_ids] + a_segs
                pcb_data.segments = live_bpe_segs
                _bpe_mutated = True
                _bpe_bump_ep(pcb_data)
                if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                    pcb_data._foreign_seg_arr_cache = None
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                if spatial_adapter is not None and spatial_adapter.available:
                    spatial_adapter.apply_splice(r_segs, a_segs)
                else:
                    clears_fn_nom = make_fast_exact_segment_clearance_checker(
                        pcb_data, clearance=clr, net_clearances=nc,
                        board_edge_clearance=bec, config=config_eff,
                        spatial_adapter=spatial_adapter)
                    clears_fn_eff_holder[0] = None
    finally:
        if _bpe_mutated:
            from pcb_modification import bump_copper_epoch as _bpe_bump_ep
            pcb_data.segments = saved_bpe_segs
            _bpe_bump_ep(pcb_data)
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if spatial_adapter is not None:
                spatial_adapter.sync_from_pcb(pcb_data, force=True)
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
                            spatial_adapter=None, conservative=False):
    """PASS C -- Pro-PCB channel centering & parallel bundle spreading.

    Slides straight octolinear interior runs (>= 0.65 mm) orthogonally away from
    hugging one obstacle clearance wall toward the open channel midline by
    extending/shortening their two flanking 45/90-degree segments along their
    existing directions (3-segment U/Z slide: ZERO new segments, ZERO new bends,
    ZERO off-angle joints, verbatim outer endpoints).

    Runs 2 Gauss-Seidel passes with live obstacle-grid + SpatialClearanceAdapter
    splicing so bunched multi-track parallel bundles spread evenly across
    available channel space. Every move is gated on exact clearance (clamped
    board minimum, pairwise netclasses, per-layer .kicad_dru, live spliced
    copper, per-shape unnetted filled graphics), exact via-support preservation,
    capsule-width same-net non-overlap, and same-net pour/pad connectivity.
    Returns (removed_segments, added_segments).
    """
    from kicad_parser import is_immutable_copper, pour_zones
    from clearance_batch import make_fast_exact_segment_clearance_checker
    from pcb_modification import _seg_seg_min_dist
    from geometry_utils import (via_copper_layers,
                                point_to_segment_distance as _cc_pt_seg_d)
    from check_drc import (segment_to_rect_distance as _cc_seg_rect_d,
                           _into_pad_frame as _cc_into_pad_frame,
                           point_to_pad_distance as _cc_pt_pad_d,
                           filled_graphic_shapes as _cc_fg_shapes)
    from check_connected import check_net_connectivity as _cc_cnc
    from kicad_parser import pad_is_plated_through as _cc_pad_th
    from net_queries import expand_pad_layers as _cc_expand_layers
    from beautify_jog import _chain_segments
    from beautify_stub_repair import (_via_support_preserved_fast,
                                      _expand_pad_layers_fast,
                                      _fast_net_cyclomatic,
                                      _net_cycle_rank)

    clr, eff_clr, has_desc, nc, nc_eff, bec = _resolve_beautify_tiers(config)
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    sense_nets = _sense_net_ids(pcb_data)

    config = _clamp_config_layer_floor(config, clr)
    _local_cc_adapter = False
    if spatial_adapter is None and len(getattr(pcb_data, 'segments', ())) >= 100:
        from clearance_batch import SpatialClearanceAdapter as _CC_SCA
        _sa_try = _CC_SCA(
            pcb_data, net_clearances=nc, base_clearance=clr,
            board_edge_clearance=bec,
            track_clearances=(getattr(config, 'track_clearances', None) or None) if config else None,
            config=config)
        if _sa_try.available:
            spatial_adapter = _sa_try
            _local_cc_adapter = True
    _sync_adapter_and_caches(pcb_data, spatial_adapter)

    clears_fn_nom = make_fast_exact_segment_clearance_checker(
        pcb_data, clearance=clr, net_clearances=nc,
        board_edge_clearance=bec, config=config,
        spatial_adapter=spatial_adapter)
    clears_fn_eff_holder = [None]

    def _rebuild_checkers():
        nonlocal clears_fn_nom
        clears_fn_nom = make_fast_exact_segment_clearance_checker(
            pcb_data, clearance=clr, net_clearances=nc,
            board_edge_clearance=bec, config=config,
            spatial_adapter=spatial_adapter)
        clears_fn_eff_holder[0] = None

    def _clears_tier(nid, x1, y1, x2, y2, layer, w_s, use_desc=False):
        if not use_desc:
            return clears_fn_nom(x1, y1, x2, y2, layer, nid, w_s)
        fn = clears_fn_eff_holder[0]
        if fn is None:
            fn = make_fast_exact_segment_clearance_checker(
                pcb_data, clearance=eff_clr, net_clearances=nc_eff,
                board_edge_clearance=bec, config=config,
                spatial_adapter=spatial_adapter)
            clears_fn_eff_holder[0] = fn
        return fn(x1, y1, x2, y2, layer, nid, w_s)

    _cc_fg_by_l = defaultdict(list)
    for _sh in _cc_fg_shapes(pcb_data):
        _cc_fg_by_l[_sh.layer].append(_sh)

    # Spatial obstacle grid per layer (segments + layer-accurate vias)
    _ocell = 2.0
    _max_ch_dist = 5.0
    layer_obs_grid = defaultdict(lambda: defaultdict(list))
    dead_seg_ids = set()

    layers_present = {s.layer for s in pcb_data.segments}
    orig_seg_ids = {id(s) for s in pcb_data.segments}

    _inv_ocell = 1.0 / _ocell
    _r_cells = int(math.ceil(_max_ch_dist / _ocell))
    _max_ch_dist_sq = _max_ch_dist * _max_ch_dist

    def _grid_add_seg(s):
        g = layer_obs_grid[s.layer]
        hw = (s.width or 0.2) * 0.5
        ax, ay, bx, by = s.start_x, s.start_y, s.end_x, s.end_y
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        inv_l2 = (1.0 / L2) if L2 >= 1e-12 else 0.0
        x0, x1 = (ax, bx) if ax <= bx else (bx, ax)
        y0, y1 = (ay, by) if ay <= by else (by, ay)
        gx0 = int(math.floor((x0 - hw) * _inv_ocell))
        gx1 = int(math.floor((x1 + hw) * _inv_ocell))
        gy0 = int(math.floor((y0 - hw) * _inv_ocell))
        gy1 = int(math.floor((y1 + hw) * _inv_ocell))
        item = (0, ax, ay, dx, dy, inv_l2, id(s), hw, x0, y0, x1, y1)
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                g[(gx, gy)].append(item)

    _all_native_f64 = True
    for s in pcb_data.segments:
        if _all_native_f64 and not (
            type(s.start_x) is float and type(s.start_y) is float
            and type(s.end_x) is float and type(s.end_y) is float
            and type(s.width) in (int, float)
        ):
            _all_native_f64 = False
        _grid_add_seg(s)
    for _vi, v in enumerate(pcb_data.vias):
        vr = (getattr(v, 'size', 0.6) or 0.6) * 0.5
        if _all_native_f64 and not (
            type(v.x) is float and type(v.y) is float and type(vr) is float
        ):
            _all_native_f64 = False
        v_layers = set(via_copper_layers(v, cu_layers)) & layers_present
        gx0 = int(math.floor((v.x - vr) * _inv_ocell))
        gx1 = int(math.floor((v.x + vr) * _inv_ocell))
        gy0 = int(math.floor((v.y - vr) * _inv_ocell))
        gy1 = int(math.floor((v.y + vr) * _inv_ocell))
        item = (1, v.x, v.y, vr, -(_vi + 1))
        for layer in v_layers:
            g = layer_obs_grid[layer]
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    g[(gx, gy)].append(item)

    try:
        from routing_utils import _kernels as _get_k_cc
        _kmod_cc = _get_k_cc()
        _CorridorObsFast = (
            getattr(_kmod_cc, 'CorridorObsFast', None)
            if (_kmod_cc is not None and _all_native_f64) else None
        )
    except Exception:
        _CorridorObsFast = None

    def _collect_corridor_obs(ax, ay, bx, by, layer, exclude_ids, pad_r):
        g = layer_obs_grid[layer]
        g_get = g.get
        x0 = (ax if ax < bx else bx) - pad_r
        x1 = (bx if ax < bx else ax) + pad_r
        y0 = (ay if ay < by else by) - pad_r
        y1 = (by if ay < by else ay) + pad_r
        gx0 = int(math.floor(x0 * _inv_ocell))
        gx1 = int(math.floor(x1 * _inv_ocell))
        gy0 = int(math.floor(y0 * _inv_ocell))
        gy1 = int(math.floor(y1 * _inv_ocell))
        seen_obs = set()
        if _CorridorObsFast is not None and _all_native_f64:
            r_segs = []
            r_vias = []
            r_segs_append = r_segs.append
            r_vias_append = r_vias.append
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    bkt = g_get((gx, gy))
                    if not bkt:
                        continue
                    for item in bkt:
                        if item[0] == 0:
                            oid = item[6]
                            if oid in exclude_ids or oid in dead_seg_ids or oid in seen_obs:
                                continue
                            seen_obs.add(oid)
                            if item[10] < x0 or item[8] > x1 or item[11] < y0 or item[9] > y1:
                                continue
                            r_segs_append((item[1], item[2], item[3], item[4], item[5],
                                           item[7], item[8], item[9], item[10], item[11]))
                        else:
                            vkey = item[4]
                            if vkey in seen_obs:
                                continue
                            seen_obs.add(vkey)
                            vx_i, vy_i, vr_i = item[1], item[2], item[3]
                            if vx_i + vr_i < x0 or vx_i - vr_i > x1 or vy_i + vr_i < y0 or vy_i - vr_i > y1:
                                continue
                            r_vias_append((vx_i, vy_i, vr_i))
            if not r_segs and not r_vias:
                return ()
            return _CorridorObsFast(r_segs, r_vias)
        out = []
        out_append = out.append
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bkt = g_get((gx, gy))
                if not bkt:
                    continue
                for item in bkt:
                    if item[0] == 0:
                        oid = item[6]
                        if oid in exclude_ids or oid in dead_seg_ids or oid in seen_obs:
                            continue
                        seen_obs.add(oid)
                        if item[10] < x0 or item[8] > x1 or item[11] < y0 or item[9] > y1:
                            continue
                        out_append(item)
                    else:
                        vkey = item[4]
                        if vkey in seen_obs:
                            continue
                        seen_obs.add(vkey)
                        vx_i, vy_i, vr_i = item[1], item[2], item[3]
                        if vx_i + vr_i < x0 or vx_i - vr_i > x1 or vy_i + vr_i < y0 or vy_i - vr_i > y1:
                            continue
                        out_append(item)
        return out

    def _side_clearances_obs(px, py, nx, ny, corridor_obs):
        d_pos = None
        d_neg = None
        px_lo = px - _max_ch_dist
        px_hi = px + _max_ch_dist
        py_lo = py - _max_ch_dist
        py_hi = py + _max_ch_dist
        sqrt = math.sqrt
        for item in corridor_obs:
            if item[0] == 0:
                if item[10] < px_lo or item[8] > px_hi or item[11] < py_lo or item[9] > py_hi:
                    continue
                ax, ay, dx, dy, inv_l2 = item[1], item[2], item[3], item[4], item[5]
                if inv_l2 == 0.0:
                    vx = ax - px; vy = ay - py
                else:
                    t = ((px - ax) * dx + (py - ay) * dy) * inv_l2
                    if t <= 0.0:
                        vx = ax - px; vy = ay - py
                    elif t >= 1.0:
                        vx = ax + dx - px; vy = ay + dy - py
                    else:
                        vx = ax + t * dx - px; vy = ay + t * dy - py
                d2 = vx * vx + vy * vy
                if d2 > _max_ch_dist_sq or d2 < 1e-12:
                    continue
                proj = vx * nx + vy * ny
                if proj * proj < 0.1225 * d2:
                    continue
                d = sqrt(d2)
                eff_d = d - item[7]
                if eff_d < 0.0: eff_d = 0.0
                if proj > 0.0:
                    if d_pos is None or eff_d < d_pos:
                        d_pos = eff_d
                else:
                    if d_neg is None or eff_d < d_neg:
                        d_neg = eff_d
            else:
                vx = item[1] - px
                vy = item[2] - py
                d2 = vx * vx + vy * vy
                if d2 > _max_ch_dist_sq or d2 < 1e-12:
                    continue
                proj = vx * nx + vy * ny
                if proj * proj < 0.1225 * d2:
                    continue
                d = sqrt(d2)
                eff_d = d - item[3]
                if eff_d < 0.0: eff_d = 0.0
                if proj > 0.0:
                    if d_pos is None or eff_d < d_pos:
                        d_pos = eff_d
                else:
                    if d_neg is None or eff_d < d_neg:
                        d_neg = eff_d
        return d_pos, d_neg

    def _run_asymmetry(ax, ay, bx, by, nx, ny, layer, exclude_ids, corridor_obs=None):
        """Paired per-sample channel asymmetry mirroring quality/score.py:530,
        returning (mean_paired_asym, mean_pos, mean_neg)."""
        L = math.hypot(bx - ax, by - ay)
        n_s = max(3, min(7, int(L / 1.0) + 1))
        if corridor_obs is None:
            corridor_obs = _collect_corridor_obs(ax, ay, bx, by, layer, exclude_ids, _max_ch_dist)
        if not corridor_obs:
            return None, None, None
        paired_asyms = []
        paired_diffs = []
        pos_list = []
        neg_list = []
        if (_CorridorObsFast is not None and type(corridor_obs) is _CorridorObsFast
                and type(ax) is float and type(ay) is float
                and type(bx) is float and type(by) is float
                and type(nx) is float and type(ny) is float):
            samples = corridor_obs.eval_run_samples(ax, ay, bx, by, nx, ny, n_s, _max_ch_dist)
            for dp, dn in samples:
                if dp is not None:
                    pos_list.append(dp)
                if dn is not None:
                    neg_list.append(dn)
                if dp is not None and dn is not None:
                    denom = dp + dn
                    if denom >= 1e-6:
                        paired_asyms.append(abs(dp - dn) / denom)
                        paired_diffs.append(dp - dn)
        else:
            for k in range(n_s):
                t = 0.15 + 0.70 * (k / max(1, n_s - 1))
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                dp, dn = _side_clearances_obs(px, py, nx, ny, corridor_obs)
                if dp is not None:
                    pos_list.append(dp)
                if dn is not None:
                    neg_list.append(dn)
                if dp is not None and dn is not None:
                    denom = dp + dn
                    if denom >= 1e-6:
                        paired_asyms.append(abs(dp - dn) / denom)
                        paired_diffs.append(dp - dn)
        if paired_asyms:
            mean_asym = sum(paired_asyms) / len(paired_asyms)
            # Use median/mean paired shift direction bounded by min clearance envelope
            mean_diff = sum(paired_diffs) / len(paired_diffs)
            dp_min = min(pos_list)
            dn_min = min(neg_list)
            # Clamp shift so we never push the tightest bottleneck past center
            if mean_diff > 0.0:
                eff_diff = min(mean_diff, dp_min)
            else:
                eff_diff = max(mean_diff, -dn_min)
            return mean_asym, eff_diff, abs(eff_diff)
        if not pos_list or not neg_list:
            return None, None, None
        dp_min = min(pos_list)
        dn_min = min(neg_list)
        denom = dp_min + dn_min
        if denom < 1e-6:
            return None, None, None
        return abs(dp_min - dn_min) / denom, (dp_min - dn_min), abs(dp_min - dn_min)

    def _is_prot(s):
        return (getattr(s, 'graphic', False) or is_immutable_copper(s)
                or (readonly_seg_ids is not None and id(s) in readonly_seg_ids))

    def _same_net_ok_3(new_segs, other_segs, p0, p3, w_prev, w_next):
        if not _same_net_segments_clean(new_segs, other_segs, (p0, p3), tol=0.025):
            return False
        # Exact half-width capsule check against all retained same-net copper (Codex R1 P1 #3):
        # permit copper overlap ONLY inside a pre-existing terminal collar at p0/p3.
        _ns_bbs = [
            (ns,
             ns.start_x if ns.start_x <= ns.end_x else ns.end_x,
             ns.start_y if ns.start_y <= ns.end_y else ns.end_y,
             ns.end_x if ns.start_x <= ns.end_x else ns.start_x,
             ns.end_y if ns.start_y <= ns.end_y else ns.start_y,
             (ns.width or 0.2) * 0.5)
            for ns in new_segs
        ]
        _ns_x0 = min(b[1] for b in _ns_bbs)
        _ns_y0 = min(b[2] for b in _ns_bbs)
        _ns_x1 = max(b[3] for b in _ns_bbs)
        _ns_y1 = max(b[4] for b in _ns_bbs)
        _ns_max_hw = max(b[5] for b in _ns_bbs)
        for osg in other_segs:
            ow = (osg.width or 0.2) * 0.5
            ox0, ox1 = (osg.start_x, osg.end_x) if osg.start_x <= osg.end_x else (osg.end_x, osg.start_x)
            oy0, oy1 = (osg.start_y, osg.end_y) if osg.start_y <= osg.end_y else (osg.end_y, osg.start_y)
            _pad_o = ow + _ns_max_hw + 0.01
            if ox1 + _pad_o < _ns_x0 or ox0 - _pad_o > _ns_x1 or oy1 + _pad_o < _ns_y0 or oy0 - _pad_o > _ns_y1:
                continue
            at_p0 = (_cc_pt_seg_d(p0[0], p0[1], osg.start_x, osg.start_y, osg.end_x, osg.end_y)
                     <= ow + w_prev * 0.5 - 1e-4)
            at_p3 = (_cc_pt_seg_d(p3[0], p3[1], osg.start_x, osg.start_y, osg.end_x, osg.end_y)
                     <= ow + w_next * 0.5 - 1e-4)
            for idx_n, (ns, nx0, ny0, nx1, ny1, nw) in enumerate(_ns_bbs):
                r_ov = ow + nw
                if ox1 + r_ov < nx0 or ox0 - r_ov > nx1 or oy1 + r_ov < ny0 or oy0 - r_ov > ny1:
                    continue
                if _seg_seg_min_dist(osg.start_x, osg.start_y, osg.end_x, osg.end_y,
                                     ns.start_x, ns.start_y, ns.end_x, ns.end_y) >= r_ov - 1e-5:
                    continue
                if not ((at_p0 and idx_n == 0) or (at_p3 and idx_n == 2)):
                    return False
                dx_n = ns.end_x - ns.start_x
                dy_n = ns.end_y - ns.start_y
                ln_n = math.hypot(dx_n, dy_n)
                if ln_n > 1e-6:
                    t_lo = min(1.0, (r_ov + 0.02) / ln_n) if (at_p0 and idx_n == 0) else 0.0
                    t_hi = max(0.0, 1.0 - (r_ov + 0.02) / ln_n) if (at_p3 and idx_n == 2) else 1.0
                    if t_lo < t_hi:
                        tx0, ty0 = ns.start_x + t_lo * dx_n, ns.start_y + t_lo * dy_n
                        tx1, ty1 = ns.start_x + t_hi * dx_n, ns.start_y + t_hi * dy_n
                        if _seg_seg_min_dist(osg.start_x, osg.start_y, osg.end_x, osg.end_y,
                                             tx0, ty0, tx1, ty1) < r_ov - 1e-5:
                            return False
        return True

    _mod_seg_pad_d = _seg_pad_edge_dist_exact
    def _cc_seg_pad_d(seg, pad):
        return _mod_seg_pad_d(seg, pad, copper_layers=cu_layers)
    def _cc_pt_pad_on_layer(qx, qy, pad, lyr):
        return _mod_seg_pad_d(
            Segment(start_x=qx, start_y=qy, end_x=qx, end_y=qy, width=0.0, layer=lyr, net_id=0),
            pad, copper_layers=cu_layers, fail_closed_contact=True,
        )

    by_net_layer = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            by_net_layer[(s.net_id, s.layer)].append(s)

    live_by_nl = {k: list(v) for k, v in by_net_layer.items()}
    removed_all = []
    added_all = []
    saved_pcb_segs = pcb_data.segments
    live_pcb_segs = list(saved_pcb_segs)
    _mutated_pcb = False

    def _live_splice_cc(rem_list, add_list):
        nonlocal live_pcb_segs, _mutated_pcb
        r_ids = {id(s) for s in rem_list}
        live_pcb_segs = [s for s in live_pcb_segs if id(s) not in r_ids]
        live_pcb_segs.extend(add_list)
        from pcb_modification import bump_copper_epoch as _cc_bump_ep
        pcb_data.segments = live_pcb_segs
        _mutated_pcb = True
        _cc_bump_ep(pcb_data)
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if spatial_adapter is not None and spatial_adapter.available:
            spatial_adapter.apply_splice(rem_list, add_list)
        else:
            _rebuild_checkers()

    # Pre-index zones, vias, and live segments by net (eliminates O(S) rescans per candidate)
    zones_by_net = defaultdict(list)
    for z in getattr(pcb_data, 'zones', ()) or ():
        zones_by_net[z.net_id].append(z)
    vias_by_net_cc = defaultdict(list)
    for _v in pcb_data.vias:
        vias_by_net_cc[_v.net_id].append(_v)
    live_by_net_cc = defaultdict(list)
    for _s in live_pcb_segs:
        live_by_net_cc[_s.net_id].append(_s)
    _cc_topo_cache = {}

    try:
      for _cc_pass in range(2):
        pass_moved = 0
        for (nid, layer) in sorted(live_by_nl.keys()):
            if (skip_net_ids and nid in skip_net_ids) or nid in sense_nets:
                continue
            segs = live_by_nl[(nid, layer)]
            mod_segs = [s for s in segs if not _is_prot(s)]
            if len(mod_segs) < 3:
                continue
            vias_nid = vias_by_net_cc.get(nid, [])
            pads_nid = pcb_data.pads_by_net.get(nid, [])
            zones_nid = zones_by_net.get(nid) or ()
            _has_pour_nid = bool(pour_zones(zones_nid))
            pour_on_layer = [z for z in pour_zones(zones_nid) if z.layer == layer]
            # Pre-filter layer-valid pads with approximate bbox once per (nid, layer)
            _pads_layer_cc = []
            for _p in pads_nid:
                if getattr(_p, 'pad_type', '') == 'np_thru_hole':
                    continue
                if not _cc_pad_th(_p) and layer not in _expand_pad_layers_fast(getattr(_p, 'layers', None), cu_layers):
                    continue
                from check_drc import pad_copper_polygons as _cc_pcp
                from kicad_parser import pad_drill_capsule as _cc_drill_cap
                if _cc_pcp(_p, layer=layer):
                    _pr = float('inf')
                else:
                    _pr = max(getattr(_p, 'size_x', 0.0) or 0.0, getattr(_p, 'size_y', 0.0) or 0.0) * 0.72 + 0.05
                    if _cc_pad_th(_p):
                        _dp1, _dp2, _dr = _cc_drill_cap(_p)
                        if _dr > 0.0:
                            _dcap_r = max(
                                math.hypot(_dp1[0] - _p.global_x, _dp1[1] - _p.global_y),
                                math.hypot(_dp2[0] - _p.global_x, _dp2[1] - _p.global_y),
                            ) + _dr + 0.05
                            if _dcap_r > _pr:
                                _pr = _dcap_r
                _pads_layer_cc.append((_p, _p.global_x, _p.global_y, _pr))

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
                    w_prev = s_prev.width if s_prev.width > 0 else 0.2
                    w_mid = s_mid.width if s_mid.width > 0 else 0.2
                    w_next = s_next.width if s_next.width > 0 else 0.2
                    w = max(w_prev, w_mid, w_next)
                    L = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    if L < (0.65 if conservative else 0.60):
                        i += 1
                        continue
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
                    lp = math.hypot(d_prev[0], d_prev[1])
                    ln = math.hypot(d_next[0], d_next[1])
                    if lp < 0.15 or ln < 0.15:
                        i += 1
                        continue
                    ang_p = math.degrees(math.atan2(d_prev[1], d_prev[0])) % 45.0
                    ang_n = math.degrees(math.atan2(d_next[1], d_next[0])) % 45.0
                    if min(ang_p, 45.0 - ang_p) > 1.0 or min(ang_n, 45.0 - ang_n) > 1.0:
                        i += 1
                        continue
                    dot_p = d_prev[0] * nx + d_prev[1] * ny
                    dot_n = d_next[0] * nx + d_next[1] * ny
                    if abs(dot_p) < 0.15 * lp or abs(dot_n) < 0.15 * ln:
                        i += 1
                        continue

                    tri_ids = {id(s_prev), id(s_mid), id(s_next)}
                    other_layer_segs = [s for s in cur_layer_segs if id(s) not in tri_ids]
                    has_contact = False
                    for _v in vias_nid:
                        if layer not in via_copper_layers(_v, cu_layers):
                            continue
                        _vr = (getattr(_v, 'size', 0.6) or 0.6) / 2.0
                        # Strict physical contact only (no +0.01 slack -- Codex R1 P1 #2)
                        at_p0 = math.hypot(_v.x - p0[0], _v.y - p0[1]) <= _vr + w_prev / 2.0 - 1e-4
                        at_p3 = math.hypot(_v.x - p3[0], _v.y - p3[1]) <= _vr + w_next / 2.0 - 1e-4
                        for rs in (s_prev, s_mid, s_next):
                            if (at_p0 and rs is s_prev) or (at_p3 and rs is s_next):
                                continue
                            if _cc_pt_seg_d(_v.x, _v.y, rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= _vr + (rs.width or w) / 2.0 + 0.025:
                                has_contact = True
                                break
                        if has_contact:
                            break
                    _tri_x0 = min(p0[0], p1[0], p2[0], p3[0]) - w * 0.5 - 0.03
                    _tri_x1 = max(p0[0], p1[0], p2[0], p3[0]) + w * 0.5 + 0.03
                    _tri_y0 = min(p0[1], p1[1], p2[1], p3[1]) - w * 0.5 - 0.03
                    _tri_y1 = max(p0[1], p1[1], p2[1], p3[1]) + w * 0.5 + 0.03
                    if not has_contact and _pads_layer_cc:
                        for _p, _pgx, _pgy, _pr in _pads_layer_cc:
                            if _pgx + _pr < _tri_x0 or _pgx - _pr > _tri_x1 or _pgy + _pr < _tri_y0 or _pgy - _pr > _tri_y1:
                                continue
                            at_p0 = _cc_pt_pad_on_layer(p0[0], p0[1], _p, layer) <= w_prev / 2.0 - 1e-4
                            at_p3 = _cc_pt_pad_on_layer(p3[0], p3[1], _p, layer) <= w_next / 2.0 - 1e-4
                            for rs in (s_prev, s_mid, s_next):
                                if (at_p0 and rs is s_prev) or (at_p3 and rs is s_next):
                                    continue
                                if _seg_pad_edge_dist_exact(rs, _p, copper_layers=cu_layers) <= (rs.width or w) / 2.0 + 0.025:
                                    has_contact = True
                                    break
                            if has_contact:
                                break
                    if not has_contact:
                        for osg in other_layer_segs:
                            ow = (osg.width or w) * 0.5
                            ox0 = osg.start_x if osg.start_x < osg.end_x else osg.end_x
                            ox1 = osg.end_x if osg.start_x < osg.end_x else osg.start_x
                            if ox1 + ow < _tri_x0 or ox0 - ow > _tri_x1:
                                continue
                            oy0 = osg.start_y if osg.start_y < osg.end_y else osg.end_y
                            oy1 = osg.end_y if osg.start_y < osg.end_y else osg.start_y
                            if oy1 + ow < _tri_y0 or oy0 - ow > _tri_y1:
                                continue
                            for rs in (s_prev, s_mid, s_next):
                                if _seg_seg_min_dist(osg.start_x, osg.start_y, osg.end_x, osg.end_y,
                                                     rs.start_x, rs.start_y, rs.end_x, rs.end_y) <= ow + (rs.width or w) * 0.5 + 0.01:
                                    at_p0 = (rs is s_prev and (
                                        math.hypot(osg.start_x - p0[0], osg.start_y - p0[1]) <= 0.025
                                        or math.hypot(osg.end_x - p0[0], osg.end_y - p0[1]) <= 0.025))
                                    at_p3 = (rs is s_next and (
                                        math.hypot(osg.start_x - p3[0], osg.start_y - p3[1]) <= 0.025
                                        or math.hypot(osg.end_x - p3[0], osg.end_y - p3[1]) <= 0.025))
                                    if rs is s_mid or not (at_p0 or at_p3):
                                        has_contact = True
                                        break
                            if has_contact:
                                break
                    if not has_contact and pour_on_layer:
                        for _pz in pour_on_layer:
                            if any(_seg_touches_poly(rs, _pz.polygon, (rs.width or w) / 2.0) for rs in (s_prev, s_mid, s_next)):
                                has_contact = True
                                break
                    if has_contact:
                        i += 1
                        continue

                    _corr_obs = _collect_corridor_obs(
                        p1[0], p1[1], p2[0], p2[1], layer, tri_ids, _max_ch_dist + 1.55)
                    cur_asym, _diff_pn, _abs_diff = _run_asymmetry(
                        p1[0], p1[1], p2[0], p2[1], nx, ny, layer, tri_ids, corridor_obs=_corr_obs)
                    if cur_asym is None or cur_asym <= (0.12 if conservative else 0.10) or _abs_diff <= (0.06 if conservative else 0.05):
                        i += 1
                        continue

                    orig_tri = [s_prev, s_mid, s_next]
                    _tiers = [False]
                    if has_desc:
                        if any(not _clears_tier(nid, rs.start_x, rs.start_y, rs.end_x, rs.end_y,
                                                layer, rs.width or w, use_desc=False)
                               for rs in orig_tri):
                            _tiers.append(True)

                    ideal_delta = max(-1.5, min(1.5, 0.5 * _diff_pn))
                    moved = False
                    # Exhaust ALL nominal shift fractions before trying descended tier (Codex R1 P2 #1)
                    for _ud in _tiers:
                        _c_t = eff_clr if _ud else clr
                        _nc_t = nc_eff if _ud else nc
                        _req_fg = max(_c_t, (_nc_t.get(nid, _c_t) if _nc_t else _c_t))
                        if config is not None and hasattr(config, 'layer_clearance'):
                            _req_fg = max(_req_fg, config.layer_clearance(layer, _req_fg))
                        for frac in (1.0, 0.75, 0.5, 0.35, 0.2):
                            delta = round(ideal_delta * frac / 0.025) * 0.025
                            if abs(delta) < 0.025:
                                continue
                            t1 = delta / dot_p
                            t2 = delta / dot_n
                            if 1.0 + t1 <= 0.0 or 1.0 - t2 <= 0.0:
                                continue
                            np1 = (p1[0] + t1 * d_prev[0], p1[1] + t1 * d_prev[1])
                            np2 = (p2[0] + t2 * d_next[0], p2[1] + t2 * d_next[1])
                            _min_lp = min(0.24, lp)
                            _min_ln = min(0.24, ln)
                            if (math.hypot(np1[0] - p0[0], np1[1] - p0[1]) < max(0.12, _min_lp)
                                    or math.hypot(p3[0] - np2[0], p3[1] - np2[1]) < max(0.12, _min_ln)):
                                continue
                            n_dx, n_dy = np2[0] - np1[0], np2[1] - np1[1]
                            if n_dx * ux + n_dy * uy < 0.25:
                                continue
                            new_asym, _, _ = _run_asymmetry(np1[0], np1[1], np2[0], np2[1],
                                                            nx, ny, layer, tri_ids, corridor_obs=_corr_obs)
                            if new_asym is None or new_asym >= cur_asym - (0.025 if conservative else 0.020):
                                continue
                            cand_segs = [
                                Segment(start_x=p0[0], start_y=p0[1], end_x=np1[0], end_y=np1[1],
                                        width=w_prev, layer=layer, net_id=nid),
                                Segment(start_x=np1[0], start_y=np1[1], end_x=np2[0], end_y=np2[1],
                                        width=w_mid, layer=layer, net_id=nid),
                                Segment(start_x=np2[0], start_y=np2[1], end_x=p3[0], end_y=p3[1],
                                        width=w_next, layer=layer, net_id=nid),
                            ]
                            if not all(_clears_tier(nid, cs.start_x, cs.start_y, cs.end_x, cs.end_y,
                                                    layer, cs.width, use_desc=_ud)
                                       for cs in cand_segs):
                                continue
                            if _cc_fg_by_l.get(layer):
                                if _fg_degrades_foreign_shapes(
                                        _cc_fg_by_l[layer], nid, orig_tri, cand_segs,
                                        _c_t, net_clearances=_nc_t, config=config, layer=layer):
                                    continue
                            if not _same_net_ok_3(cand_segs, other_layer_segs, p0, p3, w_prev, w_next):
                                continue
                            # Verify new elbows don't sweep across unrelated same-net vias/pads
                            _sweep_bad = False
                            for _v in vias_nid:
                                if layer not in via_copper_layers(_v, cu_layers):
                                    continue
                                _vr = (getattr(_v, 'size', 0.6) or 0.6) / 2.0
                                at_p0 = math.hypot(_v.x - p0[0], _v.y - p0[1]) <= _vr + w_prev / 2.0 - 1e-4
                                at_p3 = math.hypot(_v.x - p3[0], _v.y - p3[1]) <= _vr + w_next / 2.0 - 1e-4
                                for _ci, cs in enumerate(cand_segs):
                                    if (at_p0 and _ci == 0) or (at_p3 and _ci == 2):
                                        continue
                                    if _cc_pt_seg_d(_v.x, _v.y, cs.start_x, cs.start_y, cs.end_x, cs.end_y) <= _vr + cs.width / 2.0 + 0.025:
                                        _sweep_bad = True
                                        break
                                if _sweep_bad:
                                    break
                            if not _sweep_bad and _pads_layer_cc:
                                _c_x0 = min(min(cs.start_x, cs.end_x) for cs in cand_segs)
                                _c_x1 = max(max(cs.start_x, cs.end_x) for cs in cand_segs)
                                _c_y0 = min(min(cs.start_y, cs.end_y) for cs in cand_segs)
                                _c_y1 = max(max(cs.start_y, cs.end_y) for cs in cand_segs)
                                _c_hw = max(cs.width for cs in cand_segs) * 0.5 + 0.03
                                for _p, _pgx, _pgy, _pr in _pads_layer_cc:
                                    if _pr != float('inf'):
                                        _lim_p = _pr + _c_hw
                                        if (_pgx + _lim_p < _c_x0 or _pgx - _lim_p > _c_x1
                                                or _pgy + _lim_p < _c_y0 or _pgy - _lim_p > _c_y1):
                                            continue
                                    at_p0 = _cc_pt_pad_on_layer(p0[0], p0[1], _p, layer) <= w_prev * 0.5 - 1e-4
                                    at_p3 = _cc_pt_pad_on_layer(p3[0], p3[1], _p, layer) <= w_next * 0.5 - 1e-4
                                    for _ci, cs in enumerate(cand_segs):
                                        if (at_p0 and _ci == 0) or (at_p3 and _ci == 2):
                                            continue
                                        if _cc_seg_pad_d(cs, _p) <= cs.width * 0.5 + 0.025:
                                            _sweep_bad = True
                                            break
                                    if _sweep_bad:
                                        break
                            if _sweep_bad:
                                continue
                            _net_all_cc = live_by_net_cc.get(nid, ())
                            # Exact targeted via-support preservation (Codex R1 P1 #2)
                            if vias_nid:
                                if not _via_support_preserved_fast(
                                        vias_nid, _net_all_cc, pads_nid, zones_nid or None,
                                        cu_layers, orig_tri, cand_segs):
                                    continue
                            # Cycle-rank non-increase (ALL nets via cyclomatic, non-pour via SMD-aware rank)
                            _trial_cc = [s for s in _net_all_cc if id(s) not in tri_ids] + cand_segs
                            _tc = _cc_topo_cache.setdefault(nid, {})
                            _b_cyc = _tc.get('cyc')
                            if _b_cyc is None:
                                _b_cyc = _fast_net_cyclomatic(_net_all_cc, vias_nid, pads_nid)
                                _tc['cyc'] = _b_cyc
                            _a_cyc = _fast_net_cyclomatic(_trial_cc, vias_nid, pads_nid)
                            if _a_cyc > _b_cyc:
                                continue
                            _a_rank = None
                            if not _has_pour_nid:
                                _b_rank = _tc.get('rank')
                                if _b_rank is None:
                                    _b_rank = _net_cycle_rank(_net_all_cc, vias_nid, pads_nid, copper_layers=cu_layers)
                                    _tc['rank'] = _b_rank
                                _a_rank = _net_cycle_rank(_trial_cc, vias_nid, pads_nid, copper_layers=cu_layers)
                                if _a_rank > _b_rank:
                                    continue
                            # Same-net pour-zone connectivity guard (Codex R1 P1 #1)
                            _a_conn = None
                            if pour_on_layer:
                                from beautify_stub_repair import _pour_trial_views as _cc_pour_views
                                _base_pcb_cc, _trial_pcb_cc = _cc_pour_views(
                                    pcb_data, nid, zones_nid, tri_ids, cand_segs, _tc,
                                    need_base=(_tc.get('conn') is None))
                                b_c = _tc.get('conn')
                                if b_c is None:
                                    b_c = _cc_cnc(nid, _net_all_cc, vias_nid, pads_nid, zones_nid, pcb_data=_base_pcb_cc)
                                    _tc['conn'] = b_c
                                _a_conn = _cc_cnc(nid, _trial_cc, vias_nid, pads_nid, zones_nid, pcb_data=_trial_pcb_cc)
                                if (len(_a_conn.get('disconnected_pads') or []) > len(b_c.get('disconnected_pads') or [])
                                        or (_a_conn.get('num_components') or 1) > (b_c.get('num_components') or 1)
                                        or (b_c.get('connected') and not _a_conn.get('connected'))):
                                    continue

                            removed_all.extend(orig_tri)
                            dead_seg_ids |= tri_ids
                            added_all.extend(cand_segs)
                            for ns in cand_segs:
                                _grid_add_seg(ns)
                            live_by_net_cc[nid] = _trial_cc
                            _tc['cyc'] = _a_cyc
                            if _a_rank is not None:
                                _tc['rank'] = _a_rank
                            else:
                                _tc.pop('rank', None)
                            _live_splice_cc(orig_tri, cand_segs)
                            # Foreign copper movement can change pour-zone connectivity on OTHER nets
                            # (Codex Blocker 4): invalidate all cached 'conn' entries on every splice.
                            for _other_tc in _cc_topo_cache.values():
                                _other_tc.pop('conn', None)
                                _other_tc.pop('_cv', None)
                                _other_tc.pop('_prev_trial_view', None)
                                _other_tc.pop('_last_trial_view', None)
                                _other_tc.pop('_other_segs_cache', None)
                            cur_layer_segs = other_layer_segs + cand_segs
                            moved = True
                            pass_moved += 1
                            break
                        if moved:
                            break
                    i += 3 if moved else 1

            live_by_nl[(nid, layer)] = cur_layer_segs
        if pass_moved == 0:
            break
    finally:
        if _mutated_pcb:
            from pcb_modification import bump_copper_epoch as _cc_bump_ep
            pcb_data.segments = saved_pcb_segs
            _cc_bump_ep(pcb_data)
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if spatial_adapter is not None and not _local_cc_adapter:
                spatial_adapter.sync_from_pcb(pcb_data, force=True)

    all_rem_ids = {id(s) for s in removed_all}
    net_removed = []
    seen_rem = set()
    for s in removed_all:
        if id(s) in orig_seg_ids and id(s) not in seen_rem:
            seen_rem.add(id(s))
            net_removed.append(s)
    net_added = [s for s in added_all if id(s) not in all_rem_ids]
    return net_removed, net_added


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

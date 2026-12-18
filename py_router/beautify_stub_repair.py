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

    from pcb_modification import _resolve_descended_clearance
    nom_clr = getattr(config, 'clearance', 0.1) if config else 0.1
    eff_clr = _resolve_descended_clearance(nom_clr, config)
    clr = nom_clr
    has_descended_clr = (eff_clr < nom_clr - 1e-6)
    bec = getattr(config, 'board_edge_clearance', 0.0) or 0.0
    _nc = (getattr(config, 'net_clearances', None) or None) if config else None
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
        if _sh.net_id == 0:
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

    def _increases_unnetted_graphic_hits(layer, old_segs_list, new_segs_list, pad_margin):
        shapes = _unnetted_fg_by_layer.get(layer)
        if not shapes:
            return False
        def _hit_count(slist):
            cnt = 0
            for _s in slist:
                m = pad_margin + (_s.width or 0.2) / 2.0
                for _sh in shapes:
                    if _seg_hits_filled_shape(_s, _sh, m):
                        cnt += 1
            return cnt
        return _hit_count(new_segs_list) > _hit_count(old_segs_list)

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

    def _refresh_cache():
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        _clears_holder[0] = None
        _clears_holder[1] = None

    def clears(nid, x1, y1, x2, y2, layer, w, use_descended=False):
        try:
            idx_c = 1 if (use_descended and has_descended_clr) else 0
            c_val = eff_clr if idx_c == 1 else nom_clr
            if _clears_holder[idx_c] is None:
                _clears_holder[idx_c] = _make_exact_segment_clearance_checker(
                    pcb_data, clearance=c_val, net_clearances=_nc,
                    board_edge_clearance=bec, config=config)
            if not _clears_holder[idx_c](x1, y1, x2, y2, layer, nid, w):
                return False
            if not _clears_extra_foreign_exact(
                    extra_foreign, layer, nid, x1, y1, x2, y2, w, c_val,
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

      _n_p1_passes = 2 if max_extend > 0.0 else 0
      for _p1_pass in range(_n_p1_passes):
       dang_p1 = [(x, y, o, nid, layer, None) for (x, y, o, nid, layer) in _dangling_endpoints_layered(pcb_data)]
       if _p1_pass == 0:
           dang_p1.extend(_find_doomed_anchor_wiggles())
       _p1_progress = False
       for (x, y, o, nid, layer, _wiggle_seg) in dang_p1:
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
        _w_prefix = [_wiggle_seg] if _wiggle_seg is not None else []
        attempts = [(_w_prefix + [o], (fx, fy), [(fx, fy), (x, y)])]
        _w_chain = _w_prefix + [o]
        _w_pts = [(x, y), (fx, fy)]
        _w_cur = (fx, fy)
        for _w_step in range(4):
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
        before_cyc = None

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
            _body_contacts = []
            for osg in other_layer_segs:
                ow_h = (osg.width or w) / 2.0
                _touched_chain = False
                _touched_body = False
                for _idx_r, rs in enumerate(rem_list):
                    d_or, _po, _pr = _bsr_seg_closest(osg, rs)
                    if d_or <= ow_h + (rs.width or w) / 2.0 + 0.01:
                        _touched_chain = True
                        at_end_A = (_idx_r == len(rem_list) - 1
                                    and _pt_seg_dist(ax, ay, osg.start_x, osg.start_y, osg.end_x, osg.end_y)
                                    <= ow_h + (rs.width or w) / 2.0 - 1e-4)
                        if not at_end_A:
                            has_t = True
                            if d_or <= ow_h + (rs.width or w) / 2.0 - 1e-4:
                                _touched_body = True
                if _touched_body:
                    _body_contacts.append(osg)
                elif _touched_chain and not has_t:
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
                    # 1-elbow A -> M1 -> S_C -> C with M1 strictly outside all anchors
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

            if _collinear_only:
                cand_paths = [c for c in cand_paths if c[1] == 0]
            cand_paths.sort(key=lambda c: (c[0], c[1], c[2], c[3]))

            before_conn = None
            _clr_tiers = (False, True) if has_descended_clr else (False,)
            for _use_desc in _clr_tiers:
              for (_kind, _ce, _dev, _tot, pts) in cand_paths:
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
                    if not _same_net_clean_segs(nsegs, other_layer_segs, _eff_anchor_A, (tx_, ty_)):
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
                if _increases_unnetted_graphic_hits(layer, rem_list, nsegs, nom_clr + 0.02):
                    continue
                if before_cyc is None:
                    before_cyc = _bsr_net_cyclomatic(net_segs_cur, vias_nid, pads_nid)[0]
                if _bsr_net_cyclomatic(trial_net_segs, vias_nid, pads_nid)[0] > before_cyc:
                    continue
                chosen_rem = rem_list
                chosen_add = nsegs
                break
              if chosen_rem is not None:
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


def _net_cycle_rank(segs, vias, pads, tol: float = _STUB_TOL, copper_layers=None) -> int:
    """Compute independent cycle count (E - V + C) for one net's copper matching
    check_cycles.net_cyclomatic (endpoint clusters + via/TH-pad joins + interior
    T-junctions) without importing py_tools."""
    if not segs:
        return 0
    from check_connected import point_on_segment, points_match

    P = []
    seg_ep = []
    for s in segs:
        i = len(P)
        P.append((s.start_x, s.start_y, s.layer))
        j = len(P)
        P.append((s.end_x, s.end_y, s.layer))
        seg_ep.append((i, j))
    n = len(P)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    seg_lens = [math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) for s in segs]
    near_pairs = []
    for a in range(n):
        xa, ya, la = P[a]
        for b in range(a + 1, n):
            if P[b][2] != la:
                continue
            dx = abs(P[b][0] - xa)
            dy = abs(P[b][1] - ya)
            if dx >= tol or dy >= tol:
                continue
            d = math.hypot(dx, dy)
            if d <= 1e-4:
                if (a ^ 1) != b or seg_lens[a >> 1] <= 1e-6:
                    union(a, b)
            else:
                near_pairs.append((d, a, b))
    if near_pairs:
        near_pairs.sort()
        nz_segs = [(i, 2 * i, 2 * i + 1) for i, L in enumerate(seg_lens) if L > 1e-6]
        for _d, a, b in near_pairs:
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            collapses = False
            for _si, u, v in nz_segs:
                ru, rv = find(u), find(v)
                if (ru == ra and rv == rb) or (ru == rb and rv == ra):
                    collapses = True
                    break
            if not collapses:
                union(ra, rb)

    def join_near(cx, cy, reach):
        near = [i for i in range(n) if math.hypot(P[i][0] - cx, P[i][1] - cy) < reach]
        for k in near[1:]:
            union(near[0], k)

    for v in (vias or ()):
        join_near(v.x, v.y, max((getattr(v, 'size', 0.6) or 0.6) / 4.0, tol))
    from check_drc import point_to_pad_distance as _ncr_pt_pad
    _ncr_cu = list(copper_layers or ['F.Cu', 'B.Cu'])
    for p in (pads or ()):
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        if pad_is_plated_through(p):
            reach = max(max(p.size_x, p.size_y) / 4.0, tol)
            near = [
                i for i in range(n)
                if (math.hypot(P[i][0] - p.global_x, P[i][1] - p.global_y) < reach
                    or _ncr_pt_pad(P[i][0], P[i][1], p) <= tol)
            ]
            for k in near[1:]:
                union(near[0], k)
        else:
            p_layers = set(expand_pad_layers(getattr(p, 'layers', None) or (), _ncr_cu))
            if not p_layers:
                continue
            from beautify import _seg_pad_edge_dist_exact as _ncr_seg_pad
            by_l = defaultdict(list)
            for i in range(n):
                if P[i][2] in p_layers and _ncr_pt_pad(P[i][0], P[i][1], p) <= tol:
                    by_l[P[i][2]].append(i)
            for idx_s, s in enumerate(segs):
                if s.layer in p_layers:
                    if _ncr_seg_pad(s, p) <= (s.width or 0.0) / 2.0 + tol:
                        by_l[s.layer].append(seg_ep[idx_s][0])
            for idxs in by_l.values():
                for k in idxs[1:]:
                    union(idxs[0], k)

    reps = {}
    rep_layers = defaultdict(set)
    for i in range(n):
        r = find(i)
        reps.setdefault(r, (P[i][0], P[i][1]))
        rep_layers[r].add(P[i][2])
    rep_items = list(reps.items())

    edges = []
    for idx_s, s in enumerate(segs):
        ra, rb = find(seg_ep[idx_s][0]), find(seg_ep[idx_s][1])
        dx = s.end_x - s.start_x
        dy = s.end_y - s.start_y
        l2 = dx * dx + dy * dy
        if l2 <= 1e-12:
            continue
        interior = []
        for r, (cx, cy) in rep_items:
            if r == ra or r == rb or s.layer not in rep_layers[r]:
                continue
            if (point_on_segment(cx, cy, s.start_x, s.start_y, s.end_x, s.end_y, tol)
                    and not points_match(cx, cy, s.start_x, s.start_y, tol)
                    and not points_match(cx, cy, s.end_x, s.end_y, tol)):
                t = ((cx - s.start_x) * dx + (cy - s.start_y) * dy) / l2
                if 0.0 < t < 1.0:
                    interior.append((t, r))
        if not interior:
            edges.append((ra, rb))
        else:
            interior.sort()
            chain = [ra] + [r for _, r in interior] + [rb]
            for k in range(len(chain) - 1):
                edges.append((chain[k], chain[k + 1]))

    gpar = {r: r for r in reps}

    def gfind(x):
        while gpar[x] != x:
            gpar[x] = gpar[gpar[x]]
            x = gpar[x]
        return x

    for u, v in edges:
        ru, rv = gfind(u), gfind(v)
        if ru != rv:
            gpar[ru] = rv
    comps = len({gfind(r) for r in reps})
    return max(0, len(edges) - len(reps) + comps)


def _dangling_ep_only_layered(pcb_data, tol: float = _STUB_TOL):
    """Endpoints with NO other coincident segment endpoint, pad center, or via center
    on the same (net_id, layer) within ``tol`` and not inside a same-net+layer zone.
    Unlike ``_dangling_endpoints_layered``, this intentionally INCLUDES T-junctions
    landing on another same-net segment interior so host splitting can turn them into
    proper 3-way nodes for KiCad and quality/score.py."""
    from geometry_utils import via_copper_layers
    cu_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or ['F.Cu', 'B.Cu']
    )
    cell = max(0.04, 2.0 * tol)
    grid = defaultdict(list)

    def add_pt(nid, layer, px, py):
        grid[(nid, layer, int(math.floor(px / cell)), int(math.floor(py / cell)))].append((px, py))

    for s in pcb_data.segments:
        add_pt(s.net_id, s.layer, s.start_x, s.start_y)
        add_pt(s.net_id, s.layer, s.end_x, s.end_y)
    for nid, pads in pcb_data.pads_by_net.items():
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            p_layers = cu_layers if pad_is_plated_through(p) else expand_pad_layers(
                getattr(p, 'layers', None) or (), cu_layers)
            for pl in p_layers:
                add_pt(nid, pl, p.global_x, p.global_y)
    for v in pcb_data.vias:
        for vl in via_copper_layers(v, cu_layers):
            add_pt(v.net_id, vl, v.x, v.y)

    zone_index = defaultdict(list)
    for z in pcb_data.zones:
        if z.net_id == 0:
            continue
        zone_index[(z.net_id, z.layer)].append(z.polygon)

    def count_ep(px, py, nid, layer):
        c = 0
        kx, ky = int(math.floor(px / cell)), int(math.floor(py / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for (qx, qy) in grid.get((nid, layer, kx + dx, ky + dy), ()):
                    if math.hypot(px - qx, py - qy) <= tol:
                        c += 1
                        if c >= 2:
                            return c
        return c

    def in_zone(px, py, nid, layer):
        return any(_point_in_polygon(px, py, poly) for poly in zone_index.get((nid, layer), ()))

    out = []
    seen = set()
    for s in pcb_data.segments:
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
                              strict_check=False):
    """Exact-clearance-gated T-junction host splitting with immediate per-edit
    trial commits so successive edits always validate against the live board
    (preventing cross-net shorts, stale host/branch races, via drops, and
    loop closures — Codex R1 P1 #1/#2/#3/#10, P2 #1).

    Returns (removed_segments, added_segments) without persistently mutating
    ``pcb_data.segments`` (caller applies atomically via ``_apply_beautify_step``).
    """
    from check_connected import check_net_connectivity as cnc
    from beautify import _sense_net_ids, _clears_extra_foreign_exact
    from pcb_modification import (
        _make_exact_segment_clearance_checker,
        _soft_joint_pairs,
        StrictRemovalModel,
    )
    from check_weird import via_support_parts as _via_support_parts
    from kicad_parser import pour_zones as _pour_zones

    from pcb_modification import _resolve_descended_clearance
    nom_clr = getattr(config, 'clearance', 0.1) if config else 0.1
    eff_clr = _resolve_descended_clearance(nom_clr, config)
    has_desc = (eff_clr < nom_clr - 1e-6)
    bec = getattr(config, 'board_edge_clearance', 0.0) or 0.0
    _nc = (getattr(config, 'net_clearances', None) or None) if config else None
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

    def _refresh_cache():
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        _clears_holder[0] = None
        _clears_holder[1] = None

    def clears(nid, x1, y1, x2, y2, layer, w, use_descended=False):
        try:
            idx_c = 1 if (use_descended and has_desc) else 0
            c_val = eff_clr if idx_c == 1 else nom_clr
            if _clears_holder[idx_c] is None:
                _clears_holder[idx_c] = _make_exact_segment_clearance_checker(
                    pcb_data, clearance=c_val, net_clearances=_nc,
                    board_edge_clearance=bec, config=config)
            if not _clears_holder[idx_c](x1, y1, x2, y2, layer, nid, w):
                return False
            if not _clears_extra_foreign_exact(
                    extra_foreign, layer, nid, x1, y1, x2, y2, w, c_val,
                    net_clearances=_nc, config=config):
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
        for s in rem_list:
            removed.append(s)
            rem_ids.add(id(s))
            nl = segs_by_nl.get((s.net_id, s.layer))
            if nl is not None:
                segs_by_nl[(s.net_id, s.layer)] = [x for x in nl if id(x) not in rset]
            ef = extra_foreign.get(s.layer)
            if ef:
                extra_foreign[s.layer] = [x for x in ef if id(x) not in rset]
        for ns in add_list:
            added.append(ns)
            added_ids.add(id(ns))
            segs_by_nl[(ns.net_id, ns.layer)].append(ns)
            extra_foreign[ns.layer].append(ns)
        cur_segs = [s for s in cur_segs if id(s) not in rset] + list(add_list)
        pcb_data.segments = cur_segs
        _refresh_cache()

    def _validate_moved_edit(nid, layer, bseg, h, nb, h1, h2, segs_by_nl):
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
        if not _same_net_clean_segs([nb], other_ls, (nb.start_x, nb.start_y), (nb.end_x, nb.end_y)):
            return False
        net_segs_cur = [s for s in cur_segs if s.net_id == nid]
        vias_nid = [v for v in pcb_data.vias if v.net_id == nid]
        pads_nid = pcb_data.pads_by_net.get(nid, [])
        zones_nid = [z for z in pcb_data.zones if z.net_id == nid] or None
        trial_net = [s for s in net_segs_cur if s is not bseg and s is not h] + [nb, h1, h2]
        # Connectivity must not degrade
        b_conn = cnc(nid, net_segs_cur, vias_nid, pads_nid, zones_nid, pcb_data=pcb_data)
        a_conn = cnc(nid, trial_net, vias_nid, pads_nid, zones_nid, pcb_data=pcb_data)
        if (len(a_conn.get('disconnected_pads') or []) > len(b_conn.get('disconnected_pads') or [])
                or (a_conn.get('num_components') or 1) > (b_conn.get('num_components') or 1)
                or (b_conn.get('connected') and not a_conn.get('connected'))):
            return False
        # Via layer support must not degrade
        if vias_nid:
            for _v in vias_nid:
                _, _fx_b, _bs_b = _via_support_parts(_v, net_segs_cur, pads_nid, zones_nid or [], cu_layers)
                _, _fx_a, _bs_a = _via_support_parts(_v, trial_net, pads_nid, zones_nid or [], cu_layers)
                if not ((_fx_b | set(_bs_b.values())) <= (_fx_a | set(_bs_a.values()))):
                    return False
        # Never close an open loop / increase cycle rank (Codex R1 P1 #3)
        if not _pour_zones(zones_nid):
            if _net_cycle_rank(trial_net, vias_nid, pads_nid, copper_layers=cu_layers) > _net_cycle_rank(net_segs_cur, vias_nid, pads_nid, copper_layers=cu_layers):
                return False
        # Never introduce a new soft joint
        if _soft_joint_pairs(trial_net, vias_nid, pads_nid) - _soft_joint_pairs(net_segs_cur, vias_nid, pads_nid):
            return False
        # StrictRemovalModel check when requested
        if strict_check and len(pads_nid) >= 2 and not _pour_zones(zones_nid):
            _ro_set = frozenset(readonly_seg_ids) if readonly_seg_ids else frozenset()
            _wf = float(getattr(config, 'min_track_width', 0.0) or 0.0) if config else 0.0
            _mb = StrictRemovalModel(nid, net_segs_cur, vias_nid, pads_nid,
                                     copper_layers=cu_layers, readonly_ids=_ro_set, web_floor=_wf)
            _ma = StrictRemovalModel(nid, trial_net, vias_nid, pads_nid,
                                     copper_layers=cu_layers, readonly_ids=_ro_set, web_floor=_wf)
            if _ma.valid:
                _nids_new = {id(nb), id(h1), id(h2)}
                _nidxs = [ii for ii, ss in enumerate(trial_net) if id(ss) in _nids_new]
                if any(_ma.trial(frozenset(), frozenset(), (ii,))[0] for ii in _nidxs):
                    return False
                if _mb.valid and len(_ma.greedy()[0]) > len(_mb.greedy()[0]):
                    return False
        return True

    try:
        pcb_data.segments = cur_segs
        _refresh_cache()

        segs_by_nl = defaultdict(list)
        for s in cur_segs:
            segs_by_nl[(s.net_id, s.layer)].append(s)

        # Up to 2 passes so newly split sub-hosts or chained T-junctions settle cleanly
        for _pass in range(2):
            progress = False
            dangling = _dangling_ep_only_layered(pcb_data, tol=_STUB_TOL)
            for (x, y, bseg, nid, layer) in dangling:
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
                for h in list(segs_by_nl.get((nid, layer), ())):
                    if h is bseg or id(h) in rem_ids or _is_prot(h):
                        continue
                    hdx = h.end_x - h.start_x
                    hdy = h.end_y - h.start_y
                    hL2 = hdx * hdx + hdy * hdy
                    if hL2 < 0.04 * 0.04:
                        continue
                    t = ((x - h.start_x) * hdx + (y - h.start_y) * hdy) / hL2
                    if t <= 0.0 or t >= 1.0:
                        continue
                    px = h.start_x + t * hdx
                    py = h.start_y + t * hdy
                    d = math.hypot(x - px, y - py)
                    d1 = math.hypot(px - h.start_x, py - h.start_y)
                    d2 = math.hypot(h.end_x - px, h.end_y - py)
                    if d <= 0.020 and d1 >= 0.02 and d2 >= 0.02:
                        if best_exact is None or d < best_exact[0]:
                            best_exact = (d, h, t, px, py)
                        continue
                    hw = h.width if h.width > 0 else 0.25
                    max_cap = (bw + hw) / 2.0 + 0.05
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
                        _commit_edit([h], [h1, h2], segs_by_nl)
                        progress = True
                        continue
                    # Case 2: 0.005 < d <= 0.020 and writable branch -> ray-extend to H with FULL trial checks!
                    if not b_prot:
                        ray = _ray_seg_intersection(bx_other, by_other, x, y,
                                                    h.start_x, h.start_y, h.end_x, h.end_y,
                                                    max_ext=0.05)
                        if ray is not None:
                            qx, qy, _th, _ed = ray
                            rd1 = math.hypot(qx - h.start_x, qy - h.start_y)
                            rd2 = math.hypot(h.end_x - qx, h.end_y - qy)
                            if rd1 >= 0.02 and rd2 >= 0.02:
                                nb = Segment(start_x=bx_other, start_y=by_other,
                                             end_x=qx, end_y=qy, width=bw, layer=layer, net_id=nid)
                                h1 = Segment(start_x=h.start_x, start_y=h.start_y, end_x=qx, end_y=qy,
                                             width=h.width, layer=h.layer, net_id=h.net_id)
                                h2 = Segment(start_x=qx, start_y=qy, end_x=h.end_x, end_y=h.end_y,
                                             width=h.width, layer=h.layer, net_id=h.net_id)
                                if _validate_moved_edit(nid, layer, bseg, h, nb, h1, h2, segs_by_nl):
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
                    if _validate_moved_edit(nid, layer, bseg, h, nb, h1, h2, segs_by_nl):
                        _commit_edit([h, bseg], [h1, h2, nb], segs_by_nl)
                        progress = True
            if not progress:
                break

    finally:
        pcb_data.segments = saved_segs
        _refresh_cache()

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

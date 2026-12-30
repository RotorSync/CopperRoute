"""
Single-pad plane tap placement with fine-pitch parameter escalation.

Shared by repair_planes.py (per-pad repair pass, issue #99 -- run in-run by
route.py's #562 plane finalize) and the route-side rungs (#189 via-in-pad
unblock, net_rescue, phase-3 inflight copper). route_planes.py's fine-pitch
tap retry (#104) was deleted with the tap loop (#562); only
clamp_tap_via_to_edge is still imported there.

A "tap" is a stitching via near a pad plus an optional short trace from the
via to the pad on the pad's layer. The default route_planes parameters
(grid 0.1mm, clearance 0.25mm, track 0.3mm) cannot thread between the pads
of 0.4-0.65mm pitch QFN/LQFP parts; the proven fine parameters from the
castor_pollux stress run (grid 0.05mm, clearance 0.15mm, track <= 0.15mm)
recover those pads. The fine retry is scoped to a single pad: obstacle maps
are built on a small window around the pad so a fine grid stays cheap even
on large boards.
"""
from __future__ import annotations

import copy
import heapq
import math
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from routing_config import fast_replace_config as replace
from typing import List, Dict, Optional, Tuple, Set

from kicad_parser import PCBData, Pad, Via, Segment, pad_is_plated_through
from net_queries import expand_pad_layers as _expand_pad_layers
from routing_config import GridRouteConfig, GridCoord
from routing_utils import point_in_pad_rect, pad_rect_halfspan
from geometry_utils import closest_point_on_segment
from plane_obstacle_builder import (
    build_via_obstacle_map,
    build_routing_obstacle_map,
    _smd_pad_reaches_layer,
)

# Fine-pitch detection thresholds and fine-tap escalation parameters are
# centralized in routing_defaults (issues #104/#226).
from routing_defaults import (
    FINE_PITCH_NEIGHBOR_DIST,
    FINE_PITCH_MIN_PAD_DIM,
    FINE_TAP_GRID_STEP,
    FINE_TAP_CLEARANCE_STEPS,
    FINE_TAP_SEARCH_RADIUS,
)
from list_nets import fab_floors

_DIST_TOL = 1e-3                  # mm - tolerance so exactly-0.65mm pitch qualifies

# Window half-size margin beyond the via search radius
_WINDOW_MARGIN = 3.0              # mm
_ITEM_MARGIN = 2.0                # mm - include items slightly outside the window


def pad_is_fine_pitch(pad: Pad, pcb_data: PCBData) -> bool:
    """Return True if a pad qualifies for the fine-parameter tap retry.

    A pad is fine-pitch when a neighboring pad of the same component is
    within FINE_PITCH_NEIGHBOR_DIST (center-to-center), or the pad's
    smaller dimension is below FINE_PITCH_MIN_PAD_DIM.
    """
    if min(pad.size_x, pad.size_y) < FINE_PITCH_MIN_PAD_DIM:
        return True
    footprint = pcb_data.footprints.get(pad.component_ref)
    if footprint is None:
        return False
    for other in footprint.pads:
        if other.pad_number == pad.pad_number:
            continue
        d = math.hypot(other.global_x - pad.global_x,
                       other.global_y - pad.global_y)
        if 0.0 < d <= FINE_PITCH_NEIGHBOR_DIST + _DIST_TOL:
            return True
    return False


def note_clearance_used(pcb_data: PCBData, clearance: float, net_id=None,
                        requested=None, site=None) -> None:
    """Record that a routing step used ``clearance`` mm of copper clearance, so
    the board's running minimum (``board_info.min_clearance_used``) tracks the
    tightest clearance any step actually routed to. Downstream the routers fold
    this into the .kicad_pro DRC floor and JSON_SUMMARY so check_drc grades at
    the true routed clearance rather than the looser nominal one.

    A DESCENT site also passes the net, the clearance it was asked for and its
    own name (#1160): the descent is then a ``clearance`` row in
    JSON_SUMMARY design_rules like every other narrowing, which is how the
    writeback tells a Default class lowered by a rescue from one lowered by
    the step's own request."""
    if clearance is None or clearance <= 0:
        return
    if net_id is not None and requested is not None:
        from fab_tiers import note_narrowing
        _net = (getattr(pcb_data, 'nets', None) or {}).get(net_id)
        note_narrowing(net_id, 'clearance', requested, clearance,
                       site or 'clearance descent',
                       net_name=getattr(_net, 'name', None))
    bi = pcb_data.board_info
    cur = getattr(bi, 'min_clearance_used', None)
    if cur is None or clearance < cur:
        bi.min_clearance_used = clearance
    # Bridge engine -> main (main holds a different PCBData): see clearance_ledger.
    import clearance_ledger
    clearance_ledger.record(clearance)


def _cap_move_within_pad(x0: float, y0: float, x1: float, y1: float,
                         pad: Pad) -> Tuple[float, float]:
    """Farthest point on the segment (x0,y0)->(x1,y1) still inside the pad
    copper. (x0,y0) is assumed in-pad; returns (x1,y1) when it too is in-pad,
    otherwise the in-pad boundary point (binary search)."""
    if point_in_pad_rect(x1, y1, pad, 1e-6):
        return x1, y1
    lo, hi = 0.0, 1.0
    for _ in range(24):
        mid = (lo + hi) / 2.0
        mx, my = x0 + (x1 - x0) * mid, y0 + (y1 - y0) * mid
        if point_in_pad_rect(mx, my, pad, 1e-6):
            lo = mid
        else:
            hi = mid
    return x0 + (x1 - x0) * lo, y0 + (y1 - y0) * lo


def clamp_tap_via_to_edge(via_pos: Tuple[float, float], pad: Pad,
                          pcb_data: PCBData, config: GridRouteConfig,
                          via_size: float) -> Tuple[Tuple[float, float], bool]:
    """Nudge an in-pad tap via toward the board interior so its copper clears
    the project's min_copper_edge_clearance (``config.board_edge_clearance``),
    capped to stay inside the pad copper so the via-in-pad connection holds.

    The grid-resolution board-edge keep-out in the via obstacle map blocks via
    CELLS, but a via-in-pad is placed at the pad's true (off-grid) centre, which
    can sit a fraction of a grid step closer to the edge than the blocked band
    and slip a #338-style copper_edge_clearance violation past the map. This
    float-exact clamp closes that gap, measuring against the REAL Edge.Cuts
    outline (the same geometry check_drc / the KiCad oracle use).

    Returns ``(new_pos, moved)``. Inert (returns ``via_pos, False``) when the
    project records no edge rule (``board_edge_clearance<=0``), when the via is
    not inside the pad (grid-aligned via sites already clear at the map's
    resolution), or when the via already clears the edge. For a pad whose OWN
    copper is inside the band (the board's own design, mirroring the #338
    in-band-pad reach exemption) it moves the via as far interior as the pad
    allows -- best effort -- and never fails the tap.
    """
    edge_clr = config.board_edge_clearance
    if not edge_clr or edge_clr <= 0:
        return via_pos, False
    # Only in-pad vias reach here off-grid; grid-aligned via sites clear the
    # map's edge band by construction, so leave them untouched.
    if not point_in_pad_rect(via_pos[0], via_pos[1], pad, 1e-6):
        return via_pos, False

    from check_drc import (board_edge_geometry, _point_to_rings_distance,
                           _point_on_board)
    bi = pcb_data.board_info
    required = edge_clr + via_size / 2.0
    rings, outer, cutouts = board_edge_geometry(bi)
    bb = getattr(bi, 'board_bounds', None)

    def edist(x: float, y: float) -> float:
        """Signed distance to the board edge: + inside, - off-board/in-cutout."""
        if rings:
            d = _point_to_rings_distance(x, y, rings)
            return d if _point_on_board(x, y, outer, cutouts) else -d
        if bb:
            return min(x - bb[0], bb[2] - x, y - bb[1], bb[3] - y)
        return float('inf')

    vx, vy = via_pos
    if edist(vx, vy) >= required:
        return via_pos, False

    # Walk along the gradient of the edge-distance field (toward the interior),
    # capping each step to stay inside the pad. Numeric gradient handles
    # rectangular and polygonal outlines uniformly; iterate so a corner (two
    # nearby edges) converges.
    h = 1e-3
    for _ in range(6):
        d0 = edist(vx, vy)
        if d0 >= required:
            break
        gx = (edist(vx + h, vy) - edist(vx - h, vy)) / (2.0 * h)
        gy = (edist(vx, vy + h) - edist(vx, vy - h)) / (2.0 * h)
        glen = math.hypot(gx, gy)
        if glen < 1e-9:
            break
        step = required - d0
        cx = vx + gx / glen * step
        cy = vy + gy / glen * step
        cx, cy = _cap_move_within_pad(vx, vy, cx, cy, pad)
        if abs(cx - vx) < 1e-9 and abs(cy - vy) < 1e-9:
            break  # pad boundary reached -- in-band pad, best effort
        vx, vy = cx, cy

    moved = abs(vx - via_pos[0]) > 1e-9 or abs(vy - via_pos[1]) > 1e-9
    return (vx, vy), moved


def _tap_via_site_legal(via_pos: Tuple[float, float], via_size: float,
                        via_drill: float, net_id: int,
                        pcb_data: PCBData, config: GridRouteConfig,
                        check_copper: bool = False,
                        pad: Optional[Pad] = None,
                        zone_filter=None,
                        board_pcb: Optional[PCBData] = None) -> bool:
    """Final physical legality gate for a tap via site after board-edge clamping.

    1. When ``config.board_edge_clearance > 0``, verifies the final signed edge
       distance against the real board outline is >= ``edge_clr + via_size / 2 - 1e-4``
       (honoring check_drc's #448 via-in-edge-pad exemption when the via sits
       inside ``pad`` and its ring is no closer to the edge than ``pad`` itself).
    2. When ``check_copper`` is True (i.e. clamping moved the via away from the
       obstacle-map-verified coordinate), re-verifies zone containment, keepouts,
       copper clearance against foreign segments (including foreign graphics),
       vias, and pads (priced on each pad's own copper layers), and
       net-independent drill hole-to-hole spacing against all existing drills.
    """
    vx, vy = via_pos
    edge_pcb = board_pcb if board_pcb is not None else pcb_data
    edge_clr = getattr(config, 'board_edge_clearance', 0.0) or 0.0
    if edge_clr > 0:
        from check_drc import (board_edge_geometry, _point_to_rings_distance,
                               _point_on_board)
        bi = edge_pcb.board_info
        required = edge_clr + via_size / 2.0
        rings, outer, cutouts = board_edge_geometry(bi)
        bb = getattr(bi, 'parent_board_bounds', None) or getattr(bi, 'board_bounds', None)

        def _ed(px, py):
            if rings:
                d = _point_to_rings_distance(px, py, rings)
                return d if _point_on_board(px, py, outer, cutouts) else -d
            if bb:
                return min(px - bb[0], bb[2] - px, py - bb[1], bb[3] - py)
            return float('inf')

        ed = _ed(vx, vy)
        if ed < required - 1e-4:
            # Mirror check_drc #448 via-in-edge-pad exemption: an on-board via
            # landing inside `pad` whose ring stays no closer to the outline than
            # `pad`'s own copper adds no new edge exposure.
            exempt = False
            if (ed >= 0.0 and pad is not None
                    and point_in_pad_rect(vx, vy, pad, 1e-6)):
                hx = max(pad.size_x, 0.0) * 0.5
                hy = max(pad.size_y, 0.0) * 0.5
                ang = math.radians(getattr(pad, 'rotation', 0.0) or 0.0)
                ca, sa = math.cos(ang), math.sin(ang)
                pad_edge_d = min(
                    _ed(pad.global_x + lx * ca - ly * sa,
                        pad.global_y + lx * sa + ly * ca)
                    for (lx, ly) in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
                )
                via_ring_d = ed - via_size / 2.0
                if pad_edge_d < edge_clr and via_ring_d >= pad_edge_d - 1e-6:
                    exempt = True
            if not exempt:
                return False

    if not check_copper:
        return True

    if zone_filter is not None and not zone_filter(vx, vy):
        return False

    from geometry_utils import point_to_segment_distance
    from check_drc import (point_to_pad_distance, _pad_has_no_copper,
                           graphic_own_pad_nets)

    vr = via_size / 2.0
    h2h = getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0
    eps = 1e-4

    # Keepout / rule-area / mask-artwork via check on moved coordinate (GitHub #3)
    from check_connected import point_in_polygon
    from mask_artwork import routing_keepouts as _rk_ppt
    for ko in _rk_ppt(edge_pcb):
        if isinstance(ko, dict):
            if ko.get('vias_allowed', True):
                continue
            poly = ko.get('polygon')
            holes = [h for h in (ko.get('holes') or ()) if len(h) >= 3]
            _ko_clr = ko.get('clearance')
            _need_ko = (float(_ko_clr) if _ko_clr is not None else config.clearance) + vr - eps
        else:
            if not getattr(ko, 'no_vias', True):
                continue
            poly = getattr(ko, 'polygon', None) or (ko if isinstance(ko, (list, tuple)) else None)
            holes = []
            _need_ko = vr - eps
        if poly and len(poly) >= 3:
            if point_in_polygon(vx, vy, poly) and not any(point_in_polygon(vx, vy, h) for h in holes):
                return False
            if _need_ko > 0.0:
                for _ring in [poly] + holes:
                    _rn = len(_ring)
                    for _ri in range(_rn):
                        _rx1, _ry1 = _ring[_ri]
                        _rx2, _ry2 = _ring[(_ri + 1) % _rn]
                        if point_to_segment_distance(vx, vy, _rx1, _ry1, _rx2, _ry2) < _need_ko:
                            return False
    if getattr(config, 'keepout_enabled', False):
        _u_need = vr + max(0.0, float(getattr(config, 'clearance', 0.0) or 0.0)) - eps
        for u_zone in getattr(edge_pcb, 'keepout_zones', None) or ():
            u_poly = getattr(u_zone, 'points', None)
            if u_poly is None and isinstance(u_zone, (list, tuple)):
                u_poly = u_zone
            if u_poly and len(u_poly) >= 3:
                if point_in_polygon(vx, vy, u_poly):
                    return False
                _un = len(u_poly)
                for _ui in range(_un):
                    _ux1, _uy1 = u_poly[_ui]
                    _ux2, _uy2 = u_poly[(_ui + 1) % _un]
                    if point_to_segment_distance(vx, vy, _ux1, _uy1, _ux2, _uy2) < _u_need:
                        return False
    from net_keepouts import via_violates_net_keepouts as _nk_via_bad
    if _nk_via_bad(edge_pcb, net_id, vx, vy, via_size):
        return False
    # Wave 16B: enforce NPTH copper-to-via hole clearance + pad.local_clearance
    from obstacle_map import resolve_hole_clearance as _ppt_res_hclr
    _ppt_hclr = float(_ppt_res_hclr(edge_pcb, config) or 0.0)
    if _ppt_hclr > 0.0 or any(
        getattr(_np, 'pad_type', '') == 'np_thru_hole' and (getattr(_np, 'local_clearance', 0.0) or 0.0) > 0.0
        for _nps in (getattr(pcb_data, 'pads_by_net', None) or {}).values() for _np in _nps
    ):
        from kicad_parser import pad_drill_capsule as _ppt_dcap
        for _nps in (getattr(pcb_data, 'pads_by_net', None) or {}).values():
            for _np in _nps:
                if getattr(_np, 'pad_type', '') != 'np_thru_hole':
                    continue
                if not ((_np.drill or 0) > 0 or (getattr(_np, 'drill_w', 0) or 0) > 0 or (getattr(_np, 'drill_h', 0) or 0) > 0):
                    continue
                (_ax, _ay), (_bx, _by), _hr = _ppt_dcap(_np)
                if _hr <= 0.0:
                    continue
                _need_npth = vr + _hr + max(
                    float(getattr(config, 'clearance', 0.0) or 0.0) if _ppt_hclr > 0.0 else 0.0,
                    _ppt_hclr,
                    float(getattr(_np, 'local_clearance', 0.0) or 0.0),
                )
                if point_to_segment_distance(vx, vy, _ax, _ay, _bx, _by) < _need_npth - eps:
                    return False

    # Foreign segments (including foreign graphic copper, respecting own-pad lift)
    own_gfx = graphic_own_pad_nets(pcb_data)
    for seg in pcb_data.segments:
        if seg.net_id == net_id:
            continue
        if not seg.layer.endswith('.Cu'):
            continue
        if getattr(seg, 'graphic', False) and net_id in own_gfx.get(id(seg), ()):
            continue
        _obs_sc = config.obstacle_clearance(seg.net_id)
        if hasattr(config, 'pair_clearance'):
            _obs_sc = max(_obs_sc, config.pair_clearance(net_id, seg.net_id, seg.layer, kind='layer'))
        clr = config.layer_clearance(seg.layer, _obs_sc)
        if getattr(edge_pcb, '_pairwise_clearances', None):
            from pairwise_clearances import pair_min_clearance as _pw_clr
            clr = max(clr, _pw_clr(edge_pcb, net_id, seg.net_id, seg.layer))
        need = vr + seg.width / 2.0 + clr - eps
        if point_to_segment_distance(vx, vy, seg.start_x, seg.start_y,
                                     seg.end_x, seg.end_y) < need:
            return False

    # All vias: copper clearance (foreign) + drill hole-to-hole (all nets)
    for v in pcb_data.vias:
        d = math.hypot(vx - v.x, vy - v.y)
        if v.net_id != net_id:
            _obs_vc = config.stack_clearance(config.obstacle_clearance(v.net_id))
            if hasattr(config, 'pair_clearance'):
                _obs_vc = max(_obs_vc, config.pair_clearance(net_id, v.net_id, kind='stack'))
            clr = _obs_vc
            if getattr(edge_pcb, '_pairwise_clearances', None):
                from pairwise_clearances import pair_min_clearance as _pw_clr
                clr = max(clr, _pw_clr(edge_pcb, net_id, v.net_id, None))
            need_cu = vr + (v.size or 0.0) / 2.0 + clr - eps
            if d < need_cu:
                return False
        if h2h > 0 and via_drill > 0 and (getattr(v, 'drill', 0.0) or 0.0) > 0:
            if d > 1e-6 or v.net_id != net_id:
                need_h = via_drill / 2.0 + v.drill / 2.0 + h2h - eps
                if d < need_h:
                    return False

    # Foreign pads (priced on each pad's actual copper layers) + drill hole-to-hole
    all_cu = list(getattr(edge_pcb.board_info, 'copper_layers', None) or config.layers)
    for pnid, plist in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
        for p in plist:
            p_drill = getattr(p, 'drill', 0.0) or 0.0
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                if h2h > 0 and via_drill > 0 and p_drill > 0:
                    if math.hypot(vx - p.global_x, vy - p.global_y) < via_drill / 2.0 + p_drill / 2.0 + h2h - eps:
                        return False
                continue
            if pnid == net_id:
                if h2h > 0 and via_drill > 0 and p_drill > 0:
                    d_p = math.hypot(vx - p.global_x, vy - p.global_y)
                    if d_p > 1e-6 and d_p < via_drill / 2.0 + p_drill / 2.0 + h2h - eps:
                        return False
                _snpc_l = getattr(config, 'same_net_pad_clearance', -1.0)
                if (_snpc_l is not None and _snpc_l > 0 and not p_drill
                        and not _pad_has_no_copper(p)):
                    if point_to_pad_distance(vx, vy, p) < vr + _snpc_l - eps:
                        return False
                continue
            if _pad_has_no_copper(p):
                continue
            p_lyrs = [l for l in (getattr(p, 'layers', None) or ()) if l in all_cu]
            obs_c = config.obstacle_clearance(pnid)
            if '*.Cu' in (getattr(p, 'layers', None) or ()) or not p_lyrs:
                clr = config.stack_clearance(obs_c)
                if hasattr(config, 'pair_clearance'):
                    clr = max(clr, config.pair_clearance(net_id, pnid, kind='stack'))
                if getattr(edge_pcb, '_pairwise_clearances', None):
                    from pairwise_clearances import pair_min_clearance as _pw_clr
                    clr = max(clr, _pw_clr(edge_pcb, net_id, pnid, None))
            else:
                clr = max(config.layer_clearance(l, obs_c) for l in p_lyrs)
                if hasattr(config, 'pair_clearance'):
                    clr = max(clr, max(config.pair_clearance(net_id, pnid, l, kind='layer') for l in p_lyrs))
                if getattr(edge_pcb, '_pairwise_clearances', None):
                    from pairwise_clearances import pair_min_clearance as _pw_clr
                    clr = max(clr, max(_pw_clr(edge_pcb, net_id, pnid, l) for l in p_lyrs))
            clr = config.pad_override_clearance(clr, p)
            if point_to_pad_distance(vx, vy, p) < vr + clr - eps:
                return False
            if h2h > 0 and via_drill > 0 and p_drill > 0:
                if math.hypot(vx - p.global_x, vy - p.global_y) < via_drill / 2.0 + p_drill / 2.0 + h2h - eps:
                    return False

    return True


def _clearance_ladder(nominal: float, fab_floor: float, n_steps: int) -> List[float]:
    """Descending clearances from just below ``nominal`` down to ``fab_floor``
    (inclusive) in ``n_steps`` even steps. If ``nominal`` is already at/below the
    fab floor, the single ``min(nominal, fab_floor)`` value is returned. Replaces
    the old hard-coded 0.15 mm jump: the floor is the manufacturing limit, and the
    caller stops at the first clearance that routes so the loosest one wins (#226)."""
    floor = min(nominal, fab_floor)
    if nominal <= floor or n_steps < 1:
        return [round(floor, 4)]
    step = (nominal - floor) / n_steps
    return [round(nominal - step * i, 4) for i in range(1, n_steps + 1)]


def fab_floor_clearance_track(pcb_data: PCBData):
    """(clearance, track_width) manufacturing floor for this board's layer count."""
    n_layers = len(pcb_data.board_info.copper_layers) or 2
    floors = fab_floors(n_layers)
    return floors['clearance'], floors['track_width']


def fine_tap_configs(config: GridRouteConfig, pad: Pad, pcb_data: PCBData):
    """Yield progressively tighter tap configs for a fine-pitch pad: a finer grid
    and a narrowed track (floored at the fab track minimum), with the clearance
    stepped DOWN from the caller's value toward the fab clearance floor for the
    board's layer count. Never coarser/wider than the caller already uses. The via
    is NOT shrunk here -- the caller chooses the via, so fab-capability via gating
    lives in one place. Replaces the single hard-coded fine-parameter jump (#226)."""
    fab_clear, fab_track = fab_floor_clearance_track(pcb_data)
    fine_grid = min(config.grid_step, FINE_TAP_GRID_STEP)
    from fab_tiers import may_narrow, note_narrowing
    if not may_narrow():
        # --escalation off: the finer grid is the only retry; width and
        # clearance stay exactly what the caller asked for.
        yield replace(config, grid_step=fine_grid)
        return
    # Narrow the tap track to fit between fine-pitch pads, never below the fab
    # floor (raised to the board's own minimum under --escalation board).
    fab_track = config.track_floor(getattr(pad, 'net_id', 0) or 0, None, fab_track)  # #530
    # #530: the tap's clearance may step down only to the tapped net's own
    # floors (its class clearance for a non-Default net, .kicad_dru rules).
    try:
        fab_clear = max(fab_clear, config.rule_floors(getattr(pad, 'net_id', 0) or 0)
                        .get('clearance', 0.0))
    except Exception:                                          # noqa: BLE001
        pass
    fine_track = max(fab_track, min(min(pad.size_x, pad.size_y), config.track_width))
    # #1033: the requested width is the NET's (a power net asked for its
    # --power-nets-widths), not the call's signal width -- measured against
    # track_width, a 0.3 power tap delivered at 0.127 recorded nothing.
    _tap_net = getattr(pad, 'net_id', 0) or 0
    try:
        _req_w = max(config.track_width,
                     config.get_net_track_width(_tap_net, config.layers[0]))
    except Exception:                                          # noqa: BLE001
        _req_w = config.track_width
    note_narrowing(getattr(pad, 'net_id', None), 'track_width', _req_w,
                   fine_track, 'fine-pitch tap')
    for clearance in _clearance_ladder(config.clearance, fab_clear, FINE_TAP_CLEARANCE_STEPS):
        yield replace(config, grid_step=fine_grid, clearance=clearance,
                      track_width=fine_track)


def _segment_overlaps_window(seg: Segment, min_x: float, min_y: float,
                             max_x: float, max_y: float) -> bool:
    r = seg.width / 2
    return not (max(seg.start_x, seg.end_x) + r < min_x or
                min(seg.start_x, seg.end_x) - r > max_x or
                max(seg.start_y, seg.end_y) + r < min_y or
                min(seg.start_y, seg.end_y) - r > max_y)


def _polygon_overlaps_window(points, min_x, min_y, max_x, max_y) -> bool:
    if not points:
        return False
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return not (max(xs) < min_x or min(xs) > max_x or
                max(ys) < min_y or min(ys) > max_y)


# --- Spatial index for make_local_window (speedup 3) ---------------------------
# make_local_window filters every board segment/via/pad to a small window around
# one pad. Doing that as an O(all-board) scan per call is fine once, but the
# plane-repair sweep and the via-in-pad escape call it for many pads; a coarse
# bucket index makes each window query O(window) instead of O(board). The index
# is cached on pcb_data and rebuilt when indexed geometry or board order
# changes. Stable art buckets survive edits to routed tracks and vias.
_TAP_INDEX_CELL = 8.0  # mm bucket size


def _filled_ring_bbox(seg):
    """The bounding box of the FILLED shape `seg` traces (`graphic_ring`,
    #1181), or None for any other segment."""
    ring = getattr(seg, 'graphic_ring', None)
    if not ring or len(ring) < 3:
        return None
    xs = [p[0] for p in ring]
    ys = [p[1] for p in ring]
    return (min(xs), min(ys), max(xs), max(ys))


def _cells_for_bbox(min_x, min_y, max_x, max_y):
    cell = _TAP_INDEX_CELL
    cx0, cy0 = int(math.floor(min_x / cell)), int(math.floor(min_y / cell))
    cx1, cy1 = int(math.floor(max_x / cell)), int(math.floor(max_y / cell))
    for cx in range(cx0, cx1 + 1):
        for cy in range(cy0, cy1 + 1):
            yield (cx, cy)


def _seg_index_cells(s):
    """The index cells segment `s` is filed under."""
    r = s.width / 2
    bb = (min(s.start_x, s.end_x) - r, min(s.start_y, s.end_y) - r,
          max(s.start_x, s.end_x) + r, max(s.start_y, s.end_y) + r)
    ring_bb = _filled_ring_bbox(s)
    if ring_bb is not None:
        # #1545: a filled shape's edge is found by every window its
        # interior reaches (see make_local_window).
        bb = (min(bb[0], ring_bb[0]), min(bb[1], ring_bb[1]),
              max(bb[2], ring_bb[2]), max(bb[3], ring_bb[3]))
    return _cells_for_bbox(*bb)


def _seg_index_key(s):
    # The immutable ring tuple can be shared by every edge of the graphic.
    return (id(s), s.start_x, s.start_y, s.end_x, s.end_y, s.width,
            getattr(s, 'graphic', False), getattr(s, 'graphic_ring', None))


def _tap_art_buckets(pcb_data: PCBData, art):
    """The cell -> segments map of the board's copper ART (`art`, its graphic
    segments in board order): input graphics no pass moves or edits (#337),
    so it is built once and kept while the same objects stand in the same
    order. A board with tens of thousands of art segments (a strip-array
    detector board: 89k, 7,564 filled shapes) rebuilt them all at every copper
    change: 236 rebuilds, 616 s of one route step."""
    key = tuple(map(_seg_index_key, art))
    memo = getattr(pcb_data, '_tap_art_index', None)
    if memo is not None and memo[0] == key:
        return memo[1]
    art_b: Dict[Tuple[int, int], list] = {}
    for s in art:
        for k in _seg_index_cells(s):
            art_b.setdefault(k, []).append(s)
    # the memo holds the segments, so their ids cannot be reused while it lives
    pcb_data._tap_art_index = (key, art_b, art)
    return art_b


class _SplitSegBuckets:
    """A cell -> segments map kept as two -- the art's (`_tap_art_buckets`)
    and every other segment's -- and read as one: a cell's list is both maps'
    rows merged in board list order, which is exactly the list one map built
    over every segment held."""
    __slots__ = ('art', 'rest', 'segs', '_pos', '_merged')

    def __init__(self, art, rest, segs):
        self.art, self.rest, self.segs = art, rest, segs
        self._pos = None
        self._merged = {}

    def get(self, k, default=()):
        m = self._merged.get(k)
        if m is not None:
            return m
        a, b = self.art.get(k), self.rest.get(k)
        if not a and not b:
            return default
        if not b:
            m = a
        elif not a:
            m = b
        else:
            if self._pos is None:
                self._pos = {id(s): i for i, s in enumerate(self.segs)}
            pos = self._pos
            m = list(heapq.merge(a, b, key=lambda s: pos[id(s)]))
        self._merged[k] = m
        return m


def _build_tap_spatial_index(pcb_data: PCBData):
    via_b: Dict[Tuple[int, int], list] = {}
    pad_b: Dict[Tuple[int, int], list] = {}
    segs = pcb_data.segments
    _rs_bkt = (_rust_build_tap_seg_buckets(segs, _TAP_INDEX_CELL)
               if _rust_build_tap_seg_buckets is not None else None)
    if _rs_bkt is not None:
        art, rest_b = _rs_bkt
    else:
        art = [s for s in segs if getattr(s, 'graphic', False)]
        rest_b: Dict[Tuple[int, int], list] = {}
        for s in segs:
            if getattr(s, 'graphic', False):
                continue
            for k in _seg_index_cells(s):
                rest_b.setdefault(k, []).append(s)
    seg_b = (_SplitSegBuckets(_tap_art_buckets(pcb_data, art), rest_b, segs)
             if art else rest_b)
    for v in pcb_data.vias:
        r = v.size
        for k in _cells_for_bbox(v.x - r, v.y - r, v.x + r, v.y + r):
            via_b.setdefault(k, []).append(v)
    for nid, pads in pcb_data.pads_by_net.items():
        for p in pads:
            entry = (nid, p)  # ONE tuple per pad, shared across its cells, so
            hw = max(p.size_x, p.size_y)  # _query_bucket's id()-dedup works
            for k in _cells_for_bbox(p.global_x - hw, p.global_y - hw,
                                     p.global_x + hw, p.global_y + hw):
                pad_b.setdefault(k, []).append(entry)
    return seg_b, via_b, pad_b


try:
    from grid_router import fast_tap_spatial_digest as _rust_tap_spatial_digest
    from grid_router import fast_tap_spatial_digest_parts as _rust_tap_spatial_digest_parts
    from grid_router import fast_tap_window_items_digest as _rust_tap_window_items_digest
    from grid_router import fast_window_value_digest as _rust_window_value_digest
    from grid_router import build_tap_seg_buckets_rs as _rust_build_tap_seg_buckets
    try:
        _rust_tap_window_items_digest([], Pad, 2, True)
        _RUST_WIN_DIGEST_HAS_NESTED = True
    except TypeError:
        _RUST_WIN_DIGEST_HAS_NESTED = False
except ImportError:
    _rust_tap_spatial_digest = None
    _rust_tap_spatial_digest_parts = None
    _rust_tap_window_items_digest = None
    _rust_window_value_digest = None
    _rust_build_tap_seg_buckets = None
    _RUST_WIN_DIGEST_HAS_NESTED = False


def _tap_spatial_index(pcb_data: PCBData):
    # #803: equal counts after a rip/restore can hide different copper.
    # In-place moves also change bucket membership. Only fields used to
    # locate the item belong here; the map key covers the stamping rules.
    segs = pcb_data.segments
    vias = pcb_data.vias
    pbn = pcb_data.pads_by_net
    parts = None
    sig = None
    if _rust_tap_spatial_digest_parts is not None:
        parts = _rust_tap_spatial_digest_parts(segs, vias, pbn)
        if parts is not None:
            sig = parts
    elif _rust_tap_spatial_digest is not None:
        sig = _rust_tap_spatial_digest(segs, vias, pbn)
    if sig is None:
        sig = (tuple(map(_seg_index_key, segs)),
               tuple((id(v), v.x, v.y, v.size) for v in vias),
               tuple((nid, id(p), p.global_x, p.global_y, p.size_x, p.size_y)
                     for nid, pads in pbn.items() for p in pads))
    cached = getattr(pcb_data, '_tap_spatial_index_cache', None)
    if cached is not None and cached[0] == sig:
        return cached[1]

    # Single-pass copy-on-write incremental update when Rust digest verifies
    # prefix invariance. Never mutates previously cached dicts or bucket lists
    # in place so savepoint rollbacks restore an untainted prior snapshot.
    if parts is not None and cached is not None and len(cached) == 3:
        prev_seg_b, prev_via_b, prev_pad_b = cached[1]
        prev_n_segs, prev_seg_sig, prev_n_vias, prev_via_sig, prev_pad_sig = cached[2]
        cur_seg_sig, cur_via_sig, cur_pad_sig = parts

        if cur_pad_sig == prev_pad_sig:
            pad_b = prev_pad_b
        else:
            pad_b = {}
            for nid, pads in pbn.items():
                for p in pads:
                    entry = (nid, p)
                    hw = max(p.size_x, p.size_y)
                    for k in _cells_for_bbox(p.global_x - hw, p.global_y - hw,
                                             p.global_x + hw, p.global_y + hw):
                        pad_b.setdefault(k, []).append(entry)

        if cur_via_sig == prev_via_sig:
            via_b = prev_via_b
        else:
            _vpre = (_rust_tap_spatial_digest_parts((), vias[:prev_n_vias], {})
                     if len(vias) >= prev_n_vias else None)
            if _vpre is not None and _vpre[1] == prev_via_sig:
                via_b = dict(prev_via_b)
                _touched_v = set()
                for v in vias[prev_n_vias:]:
                    r = v.size
                    for k in _cells_for_bbox(v.x - r, v.y - r, v.x + r, v.y + r):
                        if k not in _touched_v:
                            prev_list = via_b.get(k)
                            via_b[k] = list(prev_list) if prev_list is not None else []
                            _touched_v.add(k)
                        via_b[k].append(v)
            else:
                via_b = {}
                for v in vias:
                    r = v.size
                    for k in _cells_for_bbox(v.x - r, v.y - r, v.x + r, v.y + r):
                        via_b.setdefault(k, []).append(v)

        if cur_seg_sig == prev_seg_sig:
            seg_b = prev_seg_b
        else:
            _spre = (
                _rust_tap_spatial_digest_parts(segs[:prev_n_segs], (), {})
                if (isinstance(prev_seg_b, (dict, _SplitSegBuckets))
                    and len(segs) >= prev_n_segs
                    and not any(getattr(s, 'graphic', False) for s in segs[prev_n_segs:]))
                else None
            )
            if _spre is not None and _spre[0] == prev_seg_sig:
                if isinstance(prev_seg_b, _SplitSegBuckets):
                    rest_b = dict(prev_seg_b.rest)
                    _touched_s = set()
                    for s in segs[prev_n_segs:]:
                        for k in _seg_index_cells(s):
                            if k not in _touched_s:
                                prev_list = rest_b.get(k)
                                rest_b[k] = list(prev_list) if prev_list is not None else []
                                _touched_s.add(k)
                            rest_b[k].append(s)
                    seg_b = _SplitSegBuckets(prev_seg_b.art, rest_b, segs)
                else:
                    seg_b = dict(prev_seg_b)
                    _touched_s = set()
                    for s in segs[prev_n_segs:]:
                        for k in _seg_index_cells(s):
                            if k not in _touched_s:
                                prev_list = seg_b.get(k)
                                seg_b[k] = list(prev_list) if prev_list is not None else []
                                _touched_s.add(k)
                            seg_b[k].append(s)
            else:
                _rs_bkt = (_rust_build_tap_seg_buckets(segs, _TAP_INDEX_CELL)
                           if _rust_build_tap_seg_buckets is not None else None)
                if _rs_bkt is not None:
                    art, rest_b = _rs_bkt
                else:
                    art = [s for s in segs if getattr(s, 'graphic', False)]
                    rest_b = {}
                    for s in segs:
                        if getattr(s, 'graphic', False):
                            continue
                        for k in _seg_index_cells(s):
                            rest_b.setdefault(k, []).append(s)
                seg_b = (_SplitSegBuckets(_tap_art_buckets(pcb_data, art), rest_b, segs)
                         if art else rest_b)

        idx = (seg_b, via_b, pad_b)
        pcb_data._tap_spatial_index_cache = (
            sig, idx,
            (len(segs), cur_seg_sig, len(vias), cur_via_sig, cur_pad_sig),
        )
        return idx

    idx = _build_tap_spatial_index(pcb_data)
    if parts is not None:
        pcb_data._tap_spatial_index_cache = (
            sig, idx,
            (len(segs), parts[0], len(vias), parts[1], parts[2]),
        )
    else:
        pcb_data._tap_spatial_index_cache = (sig, idx)
    return idx


def _query_bucket(bucket, min_x, min_y, max_x, max_y):
    seen = set()
    out = []
    for k in _cells_for_bbox(min_x, min_y, max_x, max_y):
        for item in bucket.get(k, ()):
            i = id(item)
            if i not in seen:
                seen.add(i)
                out.append(item)
    return out


def make_local_window(pcb_data: PCBData, cx: float, cy: float,
                      half_size: float, half_y: Optional[float] = None,
                      _spatial_idx=None) -> PCBData:
    """Build a shallow PCBData copy restricted to a rectangle (square when half_y is omitted).

    Used so per-pad obstacle maps (especially at fine grid steps) only pay for
    geometry near the pad instead of the whole board. The window's bounds are
    installed as board_bounds, so the obstacle builders treat the window edge
    as a board edge - callers must keep the via search radius comfortably
    inside half_size.
    """
    bb = pcb_data.board_info.board_bounds
    if half_y is None:
        half_y = half_size
    min_x, min_y = cx - half_size, cy - half_y
    max_x, max_y = cx + half_size, cy + half_y
    if bb:
        min_x = max(min_x, bb[0])
        min_y = max(min_y, bb[1])
        max_x = min(max_x, bb[2])
        max_y = min(max_y, bb[3])

    m = _ITEM_MARGIN
    wmin_x, wmin_y, wmax_x, wmax_y = min_x - m, min_y - m, max_x + m, max_y + m

    def in_window(x: float, y: float, reach: float = 0.0) -> bool:
        return (wmin_x - reach <= x <= wmax_x + reach and
                wmin_y - reach <= y <= wmax_y + reach)

    # Query the cached spatial index for candidates whose bbox overlaps the
    # window, then apply the same precise filters (speedup 3). Falls back to the
    # full board only via the index, which is built from the full board, so the
    # result is identical to the old O(board) scan.
    seg_b, via_b, pad_b = _spatial_idx if _spatial_idx is not None else _tap_spatial_index(pcb_data)
    # Wave 61: Ensure parent's _pob_pad_geom_cache exists BEFORE shallow copy so
    # all ephemeral local windows share the validated static pad-geometry cache
    # instead of each window creating and discarding a cold dict (0% hit rate).
    _pdict = getattr(pcb_data, '__dict__', None)
    if isinstance(_pdict, dict) and not isinstance(_pdict.get('_pob_pad_geom_cache'), dict):
        from plane_obstacle_builder import _pob_pad_cache_enabled
        if _pob_pad_cache_enabled():
            try:
                pcb_data._pob_pad_geom_cache = {}
            except Exception:
                pass
    local = copy.copy(pcb_data)
    local._plane_fill_models = {}
    local._isolated_fill = True
    local.vias = [v for v in _query_bucket(via_b, wmin_x, wmin_y, wmax_x, wmax_y)
                  if in_window(v.x, v.y, v.size)]
    # A FILLED shape the window reaches comes whole (#1545): its interior is
    # copper (#1181), and the obstacle builders find a shape by its perimeter
    # segments, which can all lie outside a window inside the shape.
    _ring_hit: Dict[tuple, bool] = {}

    def _keep(s):
        r = s.width * 0.5
        sx, ex = s.start_x, s.end_x
        sy, ey = s.start_y, s.end_y
        if not ((sx if sx > ex else ex) + r < wmin_x or
                (sx if sx < ex else ex) - r > wmax_x or
                (sy if sy > ey else ey) + r < wmin_y or
                (sy if sy < ey else ey) - r > wmax_y):
            return True
        ring = getattr(s, 'graphic_ring', None)
        if not ring or len(ring) < 3:
            return False
        hit = _ring_hit.get(ring)
        if hit is None:
            hit = _ring_hit[ring] = _polygon_overlaps_window(
                ring, wmin_x, wmin_y, wmax_x, wmax_y)
        return hit
    local.segments = [s for s in _query_bucket(seg_b, wmin_x, wmin_y, wmax_x, wmax_y)
                      if _keep(s)]
    pads_by_net: Dict[int, List[Pad]] = {}
    for nid, p in _query_bucket(pad_b, wmin_x, wmin_y, wmax_x, wmax_y):
        if in_window(p.global_x, p.global_y, max(p.size_x, p.size_y)):
            pads_by_net.setdefault(nid, []).append(p)
    local.pads_by_net = pads_by_net
    # #665: a shallow copy SHARES the parent's derived-geometry caches; the
    # window rebinds pads/segments/vias/board_info, so any cache the window
    # rebuilds must live on ITS OWN attribute or it poisons the parent (the
    # pad-array cache did exactly that -- 24 through-pad DRC violations).
    # The pad/seg/via caches are signature-versioned now; drop the rest of
    # the geometry-derived caches so the window rebuilds them locally.
    # `_foreign_seg_arr_trust` rides along, though it is not a cache but a
    # CALLER's promise (smooth_octolinear_chains) that it drops the seg cache
    # itself at every splice of its own. The window is a DIFFERENT object with
    # rebound segments, so it inherits no such promise and must re-earn the
    # #803 digest.
    for _cattr in ('_foreign_pad_arr_cache', '_foreign_seg_arr_cache',
                   '_foreign_seg_arr_trust',
                   '_foreign_via_arr_cache', '_foreign_hole_cap_cache',
                   '_edge_grid_cache', '_edge_mask_cache',
                   '_cutout_mask_cache', '_tap_spatial_index_cache', '_tap_art_index',
                   '_net_tie_lift', '_attach_pts_memo', '_tap_map_cache',
                   # the keep-outs' cells: the window's are clipped to it, so
                   # kept on the board they stayed there after the window
                   '_net_keepout_cells', '_net_keepout_spans', '_net_keepout_unions',
                   '_pairwise_clearance_cells', '_pairwise_clearance_spans',
                   '_pairwise_static_geom', '_pairwise_static_masks',
                   '_pairwise_dyn_masks', '_pairwise_baked_masks',
                   '_pairwise_mask_span_memo', '_pairwise_max_clip_area',
                   '_pfm_copper_grid_cache', '_pfm_digest_pin', '_moat_domain_grids', '_domain_sig_trust_cache', '_copper_trust_gen', '_tap_bi_elem_memo', '_net_keepout_bboxes',
                   '_wt4_ref_plane_meta', '_wt4_ref_static_voids', '_wt4_ref_static_voids_pf',
                   '_wt4_ref_pours_meta', '_wt4_ref_seg_runs_cache', '_wt4_ref_seg_gruns_cache',
                   '_wt4_ref_dyn_sig_cache', '_wt4_ref_dyn_poured_cache',
                   '_wt4_ref_dyn_sig_pf_cache', '_wt4_ref_dyn_poured_pf_cache',
                   '_wt4_ref_dyn_sig_bcache', '_wt4_ref_dyn_poured_bcache',
                   '_prc_pad_grid_cache',
                   '_si_net_pf_cache', '_si_bucket_pf_cache', '_si_union_pf_cache', '_si_last_full_union_pf', '_si_own_pad_exempt_cache', '_thermal_spoke_guard_cache', '_thermal_via_collar_index_cache', '_thermal_pad_spoke_index_cache', '_thermal_copper_spatial_index_cache', '_thermal_pads_spatial_cache', '_thermal_iso_base_cache', '_thermal_geom_frozen',
                   '_paste_net_index', '_paste_shape_index', '_paste_own_pad_lift',
                   '_paste_ap_id_to_nets', '_paste_parent_window', '_paste_net_index_parent'):  # Wave 61: keep _pob_pad_geom_cache shared (per-pad live-validated)
        if _cattr in local.__dict__:
            del local.__dict__[_cattr]

    # Wave 83B: Record immediate parent provenance lazily (Codex M1-C: never skip
    # an intermediate local window that may have been modified). When
    # apertures_by_net(local) runs on an untouched child window, it copies the
    # parent's validated index instead of re-scanning all board apertures.
    _orig_lgsig = tuple(id(_sg) for _sg in local.segments if getattr(_sg, 'graphic', False))
    _p_hit = getattr(pcb_data, '_paste_net_index', None)
    _orig_pgsig = None
    if (_p_hit is not None and len(_p_hit) >= 4
            and _p_hit[0][1] is getattr(pcb_data, 'segments', None)
            and len(pcb_data.segments) == _p_hit[1][2]):
        _orig_pgsig = _p_hit[3]
    local._paste_parent_window = (
        pcb_data,
        getattr(local, 'paste_apertures', None),
        getattr(local, 'footprints', None),
        _orig_lgsig,
        _orig_pgsig,
        getattr(pcb_data, '_paste_assoc_rev', 0),
    )

    board_info = copy.copy(pcb_data.board_info)
    board_info.board_bounds = (min_x, min_y, max_x, max_y)
    # Real board bounds: a window side strictly inside them is synthetic, and
    # on a polygonal board (whose outline the window keeps) the track edge
    # band fences exactly those sides (_add_board_edge_track_obstacles).
    board_info.parent_board_bounds = (getattr(pcb_data.board_info,
                                              'parent_board_bounds', None)
                                      or bb)
    # A rectangular board's outline is no longer rectangular W.R.T. the window's
    # clamped bounds, so the edge-blocking rectangularity test would send the
    # WINDOW build down the polygon path while the whole-board map uses the
    # integer rect band. At a row EXACTLY at the edge clearance the two paths
    # break the float tie differently (one-cell disagreement), making window
    # maps inconsistent with the shared map (TAP_MAP_VERIFY, #309 hunt). Drop
    # the outline from the window copy for genuinely rectangular boards so both
    # builds use the same rect-band semantics; polygonal boards keep the
    # outline and use the polygon path in both builds.
    from plane_obstacle_builder import _is_rectangular_outline
    if (bb and pcb_data.board_info.board_outline
            and len(getattr(pcb_data.board_info, 'board_outlines', None) or []) <= 1
            and _is_rectangular_outline(pcb_data.board_info.board_outline, bb)):
        board_info.board_outline = []
        board_info.board_outlines = []
    board_info.board_cutouts = [
        c for c in pcb_data.board_info.board_cutouts
        if _polygon_overlaps_window(c, wmin_x, wmin_y, wmax_x, wmax_y)
    ]
    keepouts = getattr(pcb_data.board_info, 'keepouts', None)
    if keepouts:
        board_info.keepouts = [
            k for k in keepouts
            if _polygon_overlaps_window(k.get('polygon') or [],
                                        wmin_x, wmin_y, wmax_x, wmax_y)
        ]
    board_info.mask_keepouts = getattr(pcb_data.board_info, 'mask_keepouts', None)
    from mask_artwork import board_mask_artwork as _bma_ppt
    _ma_all = _bma_ppt(pcb_data)
    board_info.mask_artwork = [
        k for k in _ma_all
        if _polygon_overlaps_window(k.get('polygon') or [],
                                    wmin_x, wmin_y, wmax_x, wmax_y)
    ]
    local.board_info = board_info
    local._parent_pcb_data = pcb_data
    local._window_orig_seg_len = len(local.segments)
    local._window_orig_via_len = len(local.vias)
    local._window_seg_list_id = id(local.segments)
    local._window_via_list_id = id(local.vias)
    local._window_seg_ids = tuple(id(s) for s in local.segments)
    local._window_via_ids = tuple(id(v) for v in local.vias)
    local._window_pads_net_id = id(local.pads_by_net)
    local._window_zones_id = id(getattr(local, 'zones', None))
    local._window_parent_epoch = getattr(pcb_data, '_copper_epoch', 0)
    if getattr(pcb_data, 'keepout_zones', None):
        local.keepout_zones = [
            z for z in pcb_data.keepout_zones
            if _polygon_overlaps_window(z.points, wmin_x, wmin_y, wmax_x, wmax_y)
        ]
    return local


# Tap window-map memo. try_tap_pad builds a via map and a routing map for a
# window around every pad it tries, and the ladder (escalation steps, retries,
# rounds over pending pads) rebuilds the same window with the same inputs again
# and again: on watchy ~75% of the window builds repeat an earlier identical
# input. The memo keys a build on everything the builders read from the
# window -- copper values, pad identity and placement, board_info, the other
# window attributes -- plus config, net and arguments, and hands back a clone
# of the stored map, so callers may mutate the result (corridor ghosts do).
# KRT_TAP_MAP_CACHE sets the number of maps kept (0 disables the memo).
_TAP_MAP_CACHE_ENV_SET = 'KRT_TAP_MAP_CACHE' in os.environ
_TAP_MAP_CACHE_SIZE = int(os.environ.get('KRT_TAP_MAP_CACHE', '96'))


_SEG_FIELD_COUNT = 22
_VIA_FIELD_COUNT = 13
_PAD_PUBLIC_FIELD_COUNT = 40


_SCALAR_EXACT_TYPES = frozenset((int, float, str, bool, bytes, type(None)))


def _window_value(value):
    """Immutable snapshot of map inputs, excluding derived object caches."""
    t = type(value)
    if t in _SCALAR_EXACT_TYPES:
        return value
    if t is tuple:
        if not value:
            return ()
        _st = _SCALAR_EXACT_TYPES
        _v0 = value[0]
        _t0 = type(_v0)
        if _t0 in _st:
            if all(type(x) in _st for x in value):
                return value
        elif _t0 is tuple and len(_v0) == 2 and type(_v0[0]) in _st and type(_v0[1]) in _st:
            if all(type(x) is tuple and len(x) == 2 and type(x[0]) in _st and type(x[1]) in _st for x in value):
                return value
        return tuple(_window_value(v) for v in value)
    if t is list:
        if not value:
            return ()
        _st = _SCALAR_EXACT_TYPES
        _v0 = value[0]
        _t0 = type(_v0)
        if _t0 in _st:
            if all(type(x) in _st for x in value):
                return tuple(value)
        elif _t0 is tuple and len(_v0) == 2 and type(_v0[0]) in _st and type(_v0[1]) in _st:
            if all(type(x) is tuple and len(x) == 2 and type(x[0]) in _st and type(x[1]) in _st for x in value):
                return tuple(value)
        elif _t0 is list and len(_v0) == 2 and type(_v0[0]) in _st and type(_v0[1]) in _st:
            if all(type(x) is list and len(x) == 2 and type(x[0]) in _st and type(x[1]) in _st for x in value):
                return tuple((x[0], x[1]) for x in value)
        return tuple(_window_value(v) for v in value)
    if isinstance(value, (int, float, str, bytes)) or callable(value):
        return value
    if t is Segment:
        if len(value.__dict__) == _SEG_FIELD_COUNT:
            gc = value.graphic_circle
            return (Segment, (
                value.start_x, value.start_y, value.end_x, value.end_y,
                value.width, value.layer, value.net_id, value.uuid,
                value.start_x_str, value.start_y_str, value.end_x_str, value.end_y_str,
                value.graphic, value.owner_ref, value.locked, value.drawn_width,
                value.graphic_kind,
                gc if gc is None else _window_value(gc),
                value.graphic_filled, value.graphic_ring,
                value.sense, value.held_by,
            ))
    elif t is Via:
        if len(value.__dict__) == _VIA_FIELD_COUNT:
            ta = value.tenting_attrs
            return (Via, (
                value.x, value.y, value.size, value.drill,
                tuple(value.layers) if value.layers is not None else None,
                value.net_id, value.uuid, value.free, value.locked,
                ta if ta is None else _window_value(ta),
                value.sense, value.held_by, value.via_type,
            ))
    elif t is Pad:
        d = value.__dict__
        n = len(d)
        if (n == _PAD_PUBLIC_FIELD_COUNT + 1 and '_trapezoid_unrot_bbox' in d) or (
                n == _PAD_PUBLIC_FIELD_COUNT and '_trapezoid_unrot_bbox' not in d):
            polys = value.polygons
            gapprox = value.geometry_approximations
            asize = value.anchor_size
            rdelta = value.rect_delta
            tls = value.trapezoid_layer_specs
            tpolys = value.trapezoid_polygons
            return (Pad, (
                value.component_ref, value.pad_number,
                value.global_x, value.global_y, value.local_x, value.local_y,
                value.size_x, value.size_y, value.shape,
                tuple(value.layers) if value.layers is not None else None,
                value.net_id, value.net_name, value.rotation, value.pinfunction,
                value.drill, value.drill_w, value.hole_x, value.hole_y, value.drill_h,
                value.pintype, value.pad_type, value.roundrect_rratio, value.rect_rotation,
                value.local_clearance,
                polys if polys is None else _window_value(polys),
                value.castellated,
                gapprox if gapprox is None else _window_value(gapprox),
                value.paste_margin, value.paste_margin_ratio,
                asize if asize is None else _window_value(asize),
                value.unconnected_layer_mode, value.die_length, value.die_delay,
                value.sense,
                rdelta if rdelta is None else _window_value(rdelta),
                tls if tls is None else _window_value(tls),
                tpolys if tpolys is None else _window_value(tpolys),
                value.thermal_gap, value.thermal_bridge_width, value.thermal_bridge_angle,
                ('_trapezoid_unrot_bbox' in d, _window_value(d.get('_trapezoid_unrot_bbox'))),
            ))
    if isinstance(value, dict):
        if not value:
            return ()
        if type(value) is dict:
            _st = _SCALAR_EXACT_TYPES
            _v0 = next(iter(value.values()))
            _tv0 = type(_v0)
            if _tv0 in _st:
                if all(type(v) in _st for v in value.values()):
                    return tuple(value.items())
            elif _tv0 is tuple and len(_v0) == 2 and type(_v0[0]) in _st and type(_v0[1]) in _st:
                if all(type(v) is tuple and len(v) == 2 and type(v[0]) in _st and type(v[1]) in _st
                       for v in value.values()):
                    return tuple(value.items())
        return tuple((k, _window_value(v)) for k, v in value.items())
    if isinstance(value, (list, tuple)):
        return tuple(_window_value(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_window_value(v) for v in value)
    if hasattr(value, '__dict__'):
        # All edges of an input graphic share its immutable ring. Keep that
        # tuple once instead of copying every vertex into every edge's key.
        fields = tuple((k, v if k == 'graphic_ring' else _window_value(v))
                       for k, v in vars(value).items() if not k.startswith('_'))
        if '_trapezoid_unrot_bbox' in value.__dict__:
            fields = fields + (('_trapezoid_unrot_bbox',
                                _window_value(value.__dict__['_trapezoid_unrot_bbox'])),)
        return t, fields
    return value


_WVD_FAST_TAG = object()
_WVD_PY_TAG = object()


def _window_key(value):
    """Fast hashable structural cache key equivalent to `_window_value(value)`.
    Uses private module sentinel tags so fast digests and Python fallbacks live
    in disjoint unforgeable namespaces (no forged-container collision possible),
    and pins encountered class objects in the key for GC safety."""
    if _rust_window_value_digest is not None:
        d = _rust_window_value_digest(value)
        if d is not None:
            return (_WVD_FAST_TAG, d[0], tuple(d[1]))
    return (_WVD_PY_TAG, _window_value(value))


def _tap_window_key(local: PCBData, parent: PCBData):
    """Capture copper membership and values before either builder runs.

    Filled footprint graphics consult all their owner's pads, including pads
    outside the window. Pin the objects used as identity keys until eviction.
    """
    refs = []
    _fast_items = _rust_tap_window_items_digest

    def copper(items, exp_type=None, kind=255):
        refs.extend(items)
        if _fast_items is not None and exp_type is not None and items:
            if _RUST_WIN_DIGEST_HAS_NESTED:
                d = _fast_items(items, exp_type, kind, True)
            else:
                d = _fast_items(items, exp_type, kind)
            if d is not None:
                return d
        return tuple((id(item), _window_key(item)) for item in items)

    owners = {s.owner_ref for s in local.segments if getattr(s, 'owner_ref', None)}
    footprints = getattr(local, 'footprints', None) or {}
    owned = tuple((ref, copper(footprints[ref].pads, Pad, 2),
                   _window_key(getattr(footprints[ref], 'net_tie_groups', None)))
                  for ref in sorted(owners) if ref in footprints)
    pads = tuple((net, copper(items, Pad, 2)) for net, items in local.pads_by_net.items())
    # Fast path for board_info: make_local_window copies parent.board_info and
    # only filters keepouts/cutouts/mask_artwork + updates board_bounds, leaving
    # the underlying polygon dicts/lists untouched. Memoize per-container snapshots
    # on parent._tap_bi_elem_memo (pinned by object identity + len) so 3,000+
    # local windows do not recursively re-walk 15 keepout polygons (30M calls!).
    _bi_memo = parent.__dict__.get('_tap_bi_elem_memo')
    if _bi_memo is None:
        _bi_memo = parent.__dict__['_tap_bi_elem_memo'] = {}
    elif len(_bi_memo) > 2048:
        _bi_memo.clear()

    _p_epoch = getattr(parent, '_copper_epoch', 0)

    def _pts_sig(pts):
        if not pts:
            return ()
        return tuple((float(q[0]), float(q[1])) for q in pts)

    def _elem_content_sig(elem):
        if isinstance(elem, dict):
            poly = elem.get('polygon') or ()
            holes = elem.get('holes') or ()
            polys = elem.get('polygons') or ()
            layers = elem.get('layers')
            if isinstance(layers, set):
                layers_sig = tuple(sorted(layers))
            elif isinstance(layers, (list, tuple)):
                layers_sig = tuple(layers)
            else:
                layers_sig = layers
            known_keys = {
                'polygon', 'holes', 'polygons', 'layers', 'tracks_allowed',
                'vias_allowed', 'clearance', 'keep_in', 'copper_pour_allowed',
                '_rust_poly_cache', '_bbox_cache',
            }
            extras = tuple(
                (ek2, _window_key(elem[ek2]))
                for ek2 in sorted(elem.keys())
                if ek2 not in known_keys
            )
            return (
                len(elem),
                tuple(sorted(elem.keys())),
                _pts_sig(poly),
                tuple(_pts_sig(h) for h in holes),
                tuple(
                    (_pts_sig(p), tuple(_pts_sig(h) for h in (hs or ())))
                    for p, hs in polys
                ),
                layers_sig,
                elem.get('tracks_allowed'),
                elem.get('vias_allowed'),
                elem.get('clearance'),
                elem.get('keep_in'),
                elem.get('copper_pour_allowed'),
                extras,
            )
        if isinstance(elem, (list, tuple)):
            if elem and isinstance(elem[0], (list, tuple)):
                return tuple(_elem_content_sig(e) for e in elem)
            return tuple(elem)
        return None

    def _fast_bi_field(k, v):
        if k in ('keepouts', 'mask_artwork', 'mask_keepouts', 'board_cutouts',
                 'board_outline', 'board_outlines'):
            if not v:
                return ()
            if isinstance(v, list):
                out = []
                for elem in v:
                    csig = _elem_content_sig(elem)
                    ek = (_p_epoch, k, id(elem), csig)
                    eh = _bi_memo.get(ek)
                    if eh is not None and eh[0] is elem:
                        out.append(eh[1])
                    else:
                        ev = _window_key(elem)
                        _bi_memo[ek] = (elem, ev)
                        out.append(ev)
                return tuple(out)
        return _window_key(v)

    _lbi = local.board_info
    _lbi_fields = tuple(
        (k, _fast_bi_field(k, v))
        for k, v in vars(_lbi).items()
        if not k.startswith('_')
    )
    _lbi_snap = (type(_lbi), _lbi_fields)
    key = (copper(local.segments, Segment, 0), copper(local.vias, Via, 1), pads, owned,
           _lbi_snap, _window_key(getattr(local, 'keepout_zones', None)),
           _window_key(getattr(local, 'sense_branches', None)))
    return key, refs


def _memo_window_build(parent: PCBData, builder, wkey, local: PCBData, config,
                       net_id: int, *args, _write_cache: bool = True, **kwargs):
    """builder(local, config, net_id, *args, **kwargs), memoized on the parent
    board by the window key from _tap_window_key. Returns a fresh clone."""
    if _TAP_MAP_CACHE_SIZE <= 0 or wkey is None:
        return builder(local, config, net_id, *args, **kwargs)
    cache = parent.__dict__.get('_tap_map_cache')
    if cache is None:
        cache = parent.__dict__['_tap_map_cache'] = OrderedDict()
    from obstacle_map import paste_keepout_apertures, resolve_hole_clearance
    import routing_defaults as defaults
    # The paste association can depend on pads beyond this window. Snapshot
    # its resolved openings only for the build that actually stamps them.
    paste = ()
    if builder is build_via_obstacle_map:
        clearance = kwargs.get('same_net_pad_clearance', args[1] if len(args) > 1 else -1)
        if clearance is None or clearance < 0:
            clearance = getattr(config, 'same_net_pad_clearance', None)
        if clearance is not None and clearance > 0:
            paste = _window_key(paste_keepout_apertures(local, net_id))
    # Include attached net_keepouts / pairwise_clearances / zones in key so
    # post-hoc attachments cannot hit stale cached maps (Codex HIGH #3).
    _nk = getattr(local, '_net_keepouts', None) or getattr(parent, '_net_keepouts', None)
    _pw = getattr(local, '_pairwise_clearances', None) or getattr(parent, '_pairwise_clearances', None)
    _zs = getattr(local, 'zones', None)
    _nk_k = _window_key(_nk) if _nk else None
    _pw_k = _window_key(_pw) if _pw else None
    _zs_k = _window_key(_zs) if _zs else None
    _cfg_for_key = config
    if (builder is build_routing_obstacle_map
            and type(config) is GridRouteConfig
            and not _nk
            and not getattr(local, 'sense_branches', None)
            and not getattr(parent, 'sense_branches', None)):
        # Normalize via-only fields in the routing-map cache key ONLY when:
        #  - no native rule areas / mask artwork keepouts (`routing_keepouts`),
        #  - no `_net_keepouts` (keep-in wall depends on `config.via_size`, Codex H1),
        #  - no `sense_branches` (zero-size branch vias fall back to `config.via_size`, Codex M1),
        #  - no dynamically attached extra attributes on `config` (Codex L1).
        _cfg_fields = getattr(GridRouteConfig, '__dataclass_fields__', None)
        if _cfg_fields is not None and set(vars(config).keys()).issubset(_cfg_fields):
            from mask_artwork import routing_keepouts as _rk_memo
            if not _rk_memo(local):
                _cfg_for_key = replace(config, via_size=0.0, via_drill=0.0, hole_to_hole_clearance=0.0)
    key = (builder, wkey[0], _window_key(_cfg_for_key), net_id, args,
           tuple(sorted(kwargs.items())), paste, resolve_hole_clearance(local, config),
           defaults.NPTH_TO_TRACK_CLEARANCE, defaults.DIAGONAL_MARGIN,
           _nk_k, _pw_k, _zs_k)
    _eff_tap_cap = _TAP_MAP_CACHE_SIZE
    if not _TAP_MAP_CACHE_ENV_SET:
        _pbb_tc = getattr(getattr(parent, 'board_info', None), 'board_bounds', None)
        if _pbb_tc and len(_pbb_tc) >= 4:
            try:
                _area_tc = abs(float(_pbb_tc[2]) - float(_pbb_tc[0])) * abs(float(_pbb_tc[3]) - float(_pbb_tc[1]))
                if math.isfinite(_area_tc) and _area_tc > 20_000.0:
                    _eff_tap_cap = min(_TAP_MAP_CACHE_SIZE, 24)
            except (TypeError, ValueError):
                pass
    hit = cache.get(key)
    if hit is not None:
        cache.move_to_end(key)
        while len(cache) > _eff_tap_cap:
            cache.popitem(last=False)
        return hit[0].clone()
    if _write_cache and _eff_tap_cap > 0:
        while len(cache) >= _eff_tap_cap:
            cache.popitem(last=False)
    m = builder(local, config, net_id, *args, **kwargs)
    if _write_cache and _eff_tap_cap > 0:
        cache[key] = (m.clone(), wkey[1])
        while len(cache) > _eff_tap_cap:
            cache.popitem(last=False)
    return m


# --- In-flight copper registry (issue #310) ------------------------------------
# Phase-3 tap rip-up retries stamp their tap copper into the WORKING obstacle
# map while the ripped victims re-route, and only commit it to pcb_data
# afterwards (phase3_routing). During that window the copper is invisible to
# anything that rebuilds obstacles from pcb_data - in particular the #189
# via-in-pad unblock, whose local via map let a fab-floor via drill straight
# through a pending foreign track (snapdragon ETH_ISOLATEB via on PCIE1_WAKE_N
# In2.Cu, #308/#310). Producers push the pending copper here for the window's
# duration; try_tap_pad callers merge it via extra_vias/extra_segments so via
# placement sees the same copper the A* does.

def push_inflight_copper(pcb_data: PCBData, segments, vias):
    """Register copper that is stamped in the working obstacle map but not yet
    in pcb_data. Returns a token for pop_inflight_copper. Nestable (rip-up
    cascades push their own windows)."""
    entry = (list(segments), list(vias))
    stack = getattr(pcb_data, '_inflight_copper', None)
    if stack is None:
        stack = []
        pcb_data._inflight_copper = stack
    stack.append(entry)
    return entry


def pop_inflight_copper(pcb_data: PCBData, entry) -> None:
    """Unregister a push_inflight_copper window (copper was committed to
    pcb_data or removed from the obstacle map)."""
    stack = getattr(pcb_data, '_inflight_copper', None)
    if not stack:
        return
    for i in range(len(stack) - 1, -1, -1):
        if stack[i] is entry:
            del stack[i]
            return


def inflight_copper_dicts(pcb_data: PCBData):
    """All currently in-flight copper as (extra_vias, extra_segments) dict
    lists in try_tap_pad's format; (None, None) when no window is open."""
    stack = getattr(pcb_data, '_inflight_copper', None)
    if not stack:
        return None, None
    extra_vias, extra_segments = [], []
    for segments, vias in stack:
        for v in vias:
            extra_vias.append({'x': v.x, 'y': v.y, 'size': v.size,
                               'drill': v.drill, 'layers': list(v.layers),
                               'net_id': v.net_id,
                               'via_type': getattr(v, 'via_type', 'through')})
        for s in segments:
            extra_segments.append({'start': (s.start_x, s.start_y),
                                   'end': (s.end_x, s.end_y),
                                   'width': s.width, 'layer': s.layer,
                                   'net_id': s.net_id})
    return (extra_vias or None), (extra_segments or None)


# --- Cross-pad via-obstacle-map reuse (issue #263) -----------------------------
# In a plane-repair net-pass every tapped pad excludes the SAME plane net, so
# build_via_obstacle_map yields an identical map for every pad at a given
# parameter set (only other-net copper blocks vias, and the grid is absolute).
# Rebuilding a ~15k-segment window map per pad (~0.29s x hundreds of taps on
# daisho) dominated the repair pass; instead build the map ONCE on the whole
# board per parameter set and reuse it across pads, applying copper changes
# incrementally. Query results are identical: within the via search radius the
# window map and the whole-board map block the same cells (the window pulls in
# every item whose keep-out can reach the search area, and the window-edge band
# sits beyond the search radius) -- asserted per tap under TAP_MAP_VERIFY=1.
_TAP_MAP_VERIFY = os.environ.get('TAP_MAP_VERIFY') == '1'


class SharedViaMaps:
    """Whole-board via-placement obstacle maps shared across the pads of one
    plane-net repair pass, keyed by the config fields the via map depends on.

    Correctness invariants:
    - Maps are refcounted (issue #208): every incremental add/remove must stamp
      the exact cell multiset build_via_obstacle_map stamps for that copper.
      Both notify paths delegate to obstacle_cache.precompute_via_placement_
      obstacles, the builder's verified mirror (tests/test_plane_via_map_sync.py).
    - Callers must notify every pcb_data copper change while an instance is
      live: note_pass_copper after appending a tap's via/segments, and
      note_net_ripped BEFORE a net's copper is removed (it reads the copper)
      followed by resync() after. get() drops all cached maps if the copper
      counts changed without a notify (correct, just slower).

    A key's whole-board map (~0.7s build) is only built once the key has been
    requested _REUSE_THRESHOLD times -- rarely-used fine-escalation configs
    stay on the cheaper per-pad window build. _MAX_MAPS bounds memory (a
    whole-board map at grid 0.05 is tens of MB); least-recently-used maps are
    evicted and rebuilt on demand.
    """

    _REUSE_THRESHOLD = 3
    _MAX_MAPS = 6
    # Grids exceeding 8M cells (e.g. 0.05mm fine escalation on 250x175mm = 17.5M cells)
    # are >1,000x larger than a per-pad local window (~14k cells, <1ms via spatial index);
    # skip whole-board builds to avoid 100+ MB RSS spikes and Belady LRU thrashing (Wave 77).
    _MAX_WHOLE_BOARD_CELLS = 8_000_000.0

    def __init__(self, pcb_data: PCBData, exclude_net_id: int):
        self.pcb_data = pcb_data
        self.exclude_net_id = exclude_net_id
        # key -> [config, same_net_pad_clearance, map, last_use_tick]
        self._maps: Dict[Tuple, list] = {}
        self._use_counts: Dict[Tuple, int] = {}
        self._tick = 0
        self._seg_count = len(pcb_data.segments)
        self._via_count = len(pcb_data.vias)
        self._hard_corridor = (
            os.environ.get('KICAD_PLANE_RIP_SOFTBLOCK', '').strip().lower() == 'hard'
        )

    @staticmethod
    def _key(config: GridRouteConfig, same_net_pad_clearance: float) -> Tuple:
        lc = (tuple(sorted((config.layer_clearances or {}).items()))
              if getattr(config, 'layer_clearances', None) else ())
        nc = (tuple(sorted((config.net_clearances or {}).items()))
              if getattr(config, 'net_clearances', None) else ())
        tc = (tuple(sorted((config.track_clearances or {}).items()))
              if getattr(config, 'track_clearances', None) else ())
        ncf = getattr(config, 'net_clearance_floor', None)
        hc = getattr(config, 'hole_clearance', None)
        if same_net_pad_clearance is None or same_net_pad_clearance < 0:
            _cfg_snpc = getattr(config, 'same_net_pad_clearance', -1.0)
            eff_snpc = -1.0 if _cfg_snpc is None else float(_cfg_snpc)
        else:
            eff_snpc = float(same_net_pad_clearance)
        return (config.grid_step, config.clearance, config.via_size,
                config.via_drill, config.hole_to_hole_clearance,
                config.board_edge_clearance, eff_snpc,
                lc, nc, tc, ncf, hc)

    def get(self, config: GridRouteConfig, same_net_pad_clearance: float = -1.0):
        """Whole-board via map for this config, or None when the caller should
        build its own per-pad window map (key below the reuse threshold)."""
        if (len(self.pcb_data.segments) != self._seg_count or
                len(self.pcb_data.vias) != self._via_count):
            # Copper changed without a notify -- cached maps are stale. Drop
            # them all rather than risk querying a wrong map, and clamp historical
            # LFU counts to _REUSE_THRESHOLD so prior hot keys cannot starve new
            # configs while still permitting immediate rebuild (Codex L1).
            self._maps.clear()
            for _uk in list(self._use_counts.keys()):
                if self._use_counts[_uk] > self._REUSE_THRESHOLD:
                    self._use_counts[_uk] = self._REUSE_THRESHOLD
            self.resync()
        self._tick += 1
        key = self._key(config, same_net_pad_clearance)
        eff_max = self._effective_max_maps(config)
        entry = self._maps.get(key)
        if entry is not None:
            entry[3] = self._tick
            self._use_counts[key] = self._use_counts.get(key, 0) + 1
            m_hit = entry[2]
            if eff_max <= 0:
                self._maps.clear()
            else:
                while len(self._maps) > eff_max:
                    lru = min(
                        (k for k in self._maps if k != key),
                        key=lambda k: (self._use_counts.get(k, 0), self._maps[k][3]),
                    )
                    del self._maps[lru]
            return m_hit
        n = self._use_counts.get(key, 0) + 1
        self._use_counts[key] = n
        if n < self._REUSE_THRESHOLD:
            return None
        if (not self._hard_corridor
                and self._board_grid_cells(config) > self._MAX_WHOLE_BOARD_CELLS):
            return None
        if eff_max <= 0:
            self._maps.clear()
        else:
            # Wave 77 LFU anti-thrash admission: when the cache is full, only
            # evict the coldest resident if the incoming key is strictly hotter
            # (prevents N > eff_max escalation rungs from Belady-thrashing
            # whole-board maps on every failing pad; disabled in hard corridor mode
            # where resident maps carry intentional ripped-copper reservations, Codex M5).
            if not self._hard_corridor and len(self._maps) >= eff_max:
                coldest = min(
                    self._maps,
                    key=lambda k: (self._use_counts.get(k, 0), self._maps[k][3]),
                )
                if n <= self._use_counts.get(coldest, 0):
                    return None
            while len(self._maps) >= eff_max:
                lru = min(
                    self._maps,
                    key=lambda k: (self._use_counts.get(k, 0), self._maps[k][3]),
                )
                del self._maps[lru]
        m = build_via_obstacle_map(self.pcb_data, config, self.exclude_net_id,
                                   verbose=False,
                                   same_net_pad_clearance=same_net_pad_clearance)
        if eff_max > 0:
            self._maps[key] = [config, same_net_pad_clearance, m, self._tick]
        return m

    def _board_grid_cells(self, config: GridRouteConfig) -> float:
        bb = getattr(getattr(self.pcb_data, 'board_info', None), 'board_bounds', None)
        if bb and len(bb) >= 4:
            try:
                gs = float(getattr(config, 'grid_step', 0.1) or 0.1)
                dx = abs(float(bb[2]) - float(bb[0]))
                dy = abs(float(bb[3]) - float(bb[1]))
                if gs > 0.0 and math.isfinite(gs) and math.isfinite(dx) and math.isfinite(dy):
                    return (dx / gs) * (dy / gs)
            except (TypeError, ValueError):
                pass
        return 0.0

    def _effective_max_maps(self, config: GridRouteConfig) -> int:
        """Cap whole-board SharedViaMaps to 2 on >2M-cell grids (GitHub #45)."""
        if self._board_grid_cells(config) > 2_000_000.0:
            return min(self._MAX_MAPS, 2)
        return self._MAX_MAPS

    def clear(self) -> None:
        """Explicitly release all cached whole-board via obstacle maps."""
        self._maps.clear()
        self._use_counts.clear()

    def resync(self):
        """Record the current pcb_data copper counts as the notified state."""
        self._seg_count = len(self.pcb_data.segments)
        self._via_count = len(self.pcb_data.vias)

    # TAP_MAP_VERIFY: number of note_pass_copper (add-side) updates that get the
    # expensive full-map divergence check. The add path stamps the same
    # single-via multiset every time, so a handful of checks covers it; rips
    # (the #208-risk remove path) are ALWAYS checked via verify_maps_full().
    _VERIFY_ADD_BUDGET = 5

    def verify_maps_full(self):
        """TAP_MAP_VERIFY=1: assert each cached map's blocked-status agrees
        EVERYWHERE with a fresh whole-board rebuild from the current pcb_data.

        The per-tap check in try_tap_pad only covers cells that tap queries; a
        refcount desync from an incremental add/remove (issue #208 risk class)
        could hide where no later tap happens to look. This sweeps the whole
        board, so a count driven to zero early (wrongly unblocked) or a stale
        leftover (wrongly blocked) is caught at the update that caused it."""
        bb = self.pcb_data.board_info.board_bounds
        if not bb:
            return
        for key, (config, snpc, m, _t) in self._maps.items():
            fresh = build_via_obstacle_map(self.pcb_data, config,
                                           self.exclude_net_id, verbose=False,
                                           same_net_pad_clearance=snpc)
            coord = GridCoord(config.grid_step)
            cx, cy = coord.to_grid((bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2)
            r = int(max(bb[2] - bb[0], bb[3] - bb[1]) / config.grid_step / 2) + 50
            a = m.open_via_cells_within(cx, cy, r)
            b = fresh.open_via_cells_within(cx, cy, r)
            assert a == b, (
                f"TAP_MAP_VERIFY: shared via map diverged from a fresh rebuild "
                f"after an incremental update (key={key}, {len(a)} vs {len(b)} "
                f"open cells)")

    def _stamp_cells(self, segments, vias, config) -> "np.ndarray":
        """Via-map cell multiset build_via_obstacle_map stamps for these items,
        via the #208-verified builder mirror. Items may span several nets."""
        from obstacle_cache import precompute_via_placement_obstacles
        import numpy as np

        class _Shim:
            pass

        shim = _Shim()
        shim.segments = [s for s in segments if s.net_id != self.exclude_net_id]
        shim.vias = list(vias)
        chunks = []
        for nid in ({s.net_id for s in shim.segments} | {v.net_id for v in shim.vias}):
            # #543: exclude_net_id so the plane net's OWN tap vias price at the
            # run clearance and foreign copper at its class, like the builder.
            d = precompute_via_placement_obstacles(
                shim, nid, config, [], exclude_net_id=self.exclude_net_id)
            if len(d.blocked_vias):
                chunks.append(d.blocked_vias)
        if not chunks:
            return np.empty((0, 2), dtype=np.int32)
        return np.concatenate(chunks)

    def note_pass_copper(self, new_vias, new_segments=()):
        """Stamp copper just appended to pcb_data into every cached map.

        New vias block via placement regardless of net; segments only when on a
        foreign net (the excluded plane net's own segments never enter the via
        map, and in this pass new segments are always the plane net's)."""
        for entry in self._maps.values():
            cells = self._stamp_cells(new_segments, new_vias, entry[0])
            if len(cells):
                entry[2].add_blocked_vias_batch(cells)
        self.resync()
        if _TAP_MAP_VERIFY and self._VERIFY_ADD_BUDGET > 0:
            self._VERIFY_ADD_BUDGET -= 1  # instance attr shadows the class default
            self.verify_maps_full()

    def note_net_ripped(self, rip_net_id: int):
        """Remove a ripped net's stamps from every cached map. Must run BEFORE
        the net's copper is removed from pcb_data (the stamps are computed from
        it); call resync() after the removal."""
        from obstacle_cache import precompute_via_placement_obstacles
        for entry in self._maps.values():
            d = precompute_via_placement_obstacles(
                self.pcb_data, rip_net_id, entry[0], [],
                exclude_net_id=self.exclude_net_id)  # #543
            if len(d.blocked_vias):
                entry[2].remove_blocked_vias_batch(d.blocked_vias)

    def note_net_restored(self, net_id: int):
        """Inverse of note_net_ripped for a failed rip-up that put the net's
        copper back (#329). Must run AFTER the copper is restored to pcb_data
        (the stamps are computed from it); calls resync() itself."""
        from obstacle_cache import precompute_via_placement_obstacles
        for entry in self._maps.values():
            d = precompute_via_placement_obstacles(
                self.pcb_data, net_id, entry[0], [],
                exclude_net_id=self.exclude_net_id)  # #543
            if len(d.blocked_vias):
                entry[2].add_blocked_vias_batch(d.blocked_vias)
        self.resync()
        if _TAP_MAP_VERIFY:
            self.verify_maps_full()


def _verify_shared_via_map(shared_obs, local, config, net_id,
                           same_net_pad_clearance, pad, max_search_radius,
                           full_pcb_data=None):
    """TAP_MAP_VERIFY=1: assert the shared whole-board map answers this tap's
    queries exactly like a freshly built per-pad window map (the pre-#263
    behavior). find_via_position reads only is_via_blocked(pad centre) and
    open_via_cells_within(centre, radius); the open list covers every other
    cell it can look at, so list equality proves the tap sees identical maps
    (the Rust query is a deterministic stable sort over a fixed scan order)."""
    ref = build_via_obstacle_map(local, config, net_id, verbose=False,
                                 same_net_pad_clearance=same_net_pad_clearance)
    coord = GridCoord(config.grid_step)
    gx, gy = coord.to_grid(pad.global_x, pad.global_y)
    assert shared_obs.is_via_blocked(gx, gy) == ref.is_via_blocked(gx, gy), \
        f"TAP_MAP_VERIFY: pad-centre blocked mismatch at {pad.component_ref}.{pad.pad_number}"
    radius = coord.to_grid_dist(max_search_radius)
    a = shared_obs.open_via_cells_within(gx, gy, radius)
    b = ref.open_via_cells_within(gx, gy, radius)
    if a != b:
        sa, sb = set(a), set(b)
        only_shared = sorted(sa - sb)   # open in shared, blocked in window
        only_window = sorted(sb - sa)   # open in window, blocked in shared
        print(f"TAP_MAP_VERIFY divergence at {pad.component_ref}.{pad.pad_number} "
              f"pad=({pad.global_x:.3f},{pad.global_y:.3f}) radius={radius} cells:")
        for label, cells in (("open-in-SHARED-only (shared missing a block)", only_shared),
                             ("open-in-WINDOW-only (window missing a block)", only_window)):
            print(f"  {label}: {len(cells)}")
            for cgx, cgy in cells[:10]:
                print(f"    grid ({cgx},{cgy}) = mm ({cgx * coord.grid_step:.3f},"
                      f"{cgy * coord.grid_step:.3f})")
        dump = os.environ.get("TAP_MAP_VERIFY_DUMP")
        if dump:
            with open(dump, "w") as fh:
                for tag, cells in (("shared_only", only_shared), ("window_only", only_window)):
                    for cgx, cgy in cells:
                        fh.write(f"{tag} {cgx} {cgy}\n")
            # Diagnose: does a fresh WHOLE-BOARD build block these cells?
            if full_pcb_data is not None:
                fresh_full = build_via_obstacle_map(full_pcb_data, config, net_id,
                                                    verbose=False,
                                                    same_net_pad_clearance=same_net_pad_clearance)
                sample = (only_shared or only_window)[:5]
                for cgx, cgy in sample:
                    print(f"    cell ({cgx},{cgy}): shared={shared_obs.is_via_blocked(cgx, cgy)} "
                          f"window={ref.is_via_blocked(cgx, cgy)} "
                          f"fresh_whole_board={fresh_full.is_via_blocked(cgx, cgy)}")
                print(f"    local board_bounds={local.board_info.board_bounds} "
                      f"real={full_pcb_data.board_info.board_bounds} "
                      f"edge_clr={config.board_edge_clearance} clr={config.clearance} "
                      f"grid={config.grid_step} via={config.via_size}")
    assert a == b, (
        f"TAP_MAP_VERIFY: open-via-cell mismatch at {pad.component_ref}."
        f"{pad.pad_number} (shared {len(a)} vs window {len(b)} cells)")


@dataclass
class TapResult:
    """Result of a single-pad tap attempt."""
    success: bool
    via: Optional[Dict] = None          # New via dict, or None if an existing via was reused
    segments: List[Dict] = field(default_factory=list)
    reused_via_pos: Optional[Tuple[float, float]] = None
    params_label: str = ""              # 'default' or 'fine'
    clearance_used: float = 0.0         # copper clearance this tap was routed at
    # Failure diagnostics for rip-up (repair_planes --rip-blocker-nets):
    via_blocked: bool = False           # True if NO via position could be found
    blocked_cells: List = field(default_factory=list)  # frontier from a failed via->pad route


def _try_distant_pad_trace(pad, pad_layer, net_id, local, routing_obs, config,
                           route_multi_fn, radius: float, plane_oracle=None):
    """Last-resort connection: route a trace from `pad` to the nearest same-net
    via or same-net pad reachable on `pad_layer`, like a human routing a USB
    connector's GND pin to its adjacent shield pad. Used when no via can be
    placed in/near the pad (e.g. a tiny B.Cu connector pin amid congestion) and
    no same-net via is within the close-reuse radius.

    Returns a successful TapResult, a failure TapResult carrying the blocked
    frontier (so the caller can rip the blocker and retry), or None if there is
    no same-net target within `radius` (then the caller reports via_blocked)."""
    if not pad_layer:
        return None
    px, py = pad.global_x, pad.global_y
    cands: List[Tuple[float, Tuple[float, float]]] = []
    for v in local.vias:
        if v.net_id == net_id:
            # T6 island guard: only target vias the oracle ties to the MAIN
            # plane component -- a floating same-net via would "connect" the
            # pad to nothing (mutual-floating-strap false success).
            if plane_oracle is not None and not plane_oracle.via_on_plane(v.x, v.y):
                continue
            d = math.hypot(v.x - px, v.y - py)
            if 1e-6 < d <= radius:
                cands.append((d, (v.x, v.y)))
    for opad in local.pads_by_net.get(net_id, []):
        if (opad.component_ref == pad.component_ref
                and opad.pad_number == pad.pad_number):
            continue
        reachable = (pad_layer in opad.layers
                     or any(l.startswith('*') for l in opad.layers)
                     or pad_is_plated_through(opad))  # any-layer / plated barrel (#328)
        if not reachable:
            continue
        # T6 island guard: a same-net pad is only a valid target when it is
        # itself on the main plane (a fellow floating pad would just bond two
        # disconnected pads and report success for both).
        if plane_oracle is not None and not plane_oracle.pad_on_plane(opad):
            continue
        d = math.hypot(opad.global_x - px, opad.global_y - py)
        if 1e-6 < d <= radius:
            cands.append((d, (opad.global_x, opad.global_y)))
    if not cands:
        return None
    # One multi-source A* over ALL candidates (issue #259) instead of one A* per
    # candidate: the router routes the pad to whichever same-net target is
    # shortest-routable, and a genuinely boxed-in pad is proven unreachable in a
    # single frontier exhaustion (whose blocked cells drive the rip-up retry).
    positions = [pos for _d, pos in cands]
    rr, pos = route_multi_fn(positions, pad, pad_layer, net_id, routing_obs, config,
                             verbose=False, return_blocked_cells=True)
    if rr.success and rr.segments:
        return TapResult(success=True, via=None, segments=rr.segments,
                         reused_via_pos=pos)
    return TapResult(success=False, blocked_cells=rr.blocked_cells or [])


def _pad_has_same_net_copper(opad, net_id, local, tol: float = 0.2) -> bool:
    """True if a same-net via or segment endpoint sits on `opad` -- i.e. the pad has
    already been escaped/routed, a cheap proxy for "connected to the plane" (the
    authoritative graph check is in find_unconnected_plane_pads; this stays local)."""
    ox, oy = opad.global_x, opad.global_y
    for v in local.vias:
        if v.net_id == net_id and abs(v.x - ox) < tol and abs(v.y - oy) < tol:
            return True
    for s in local.segments:
        if s.net_id == net_id and (
                (abs(s.start_x - ox) < tol and abs(s.start_y - oy) < tol) or
                (abs(s.end_x - ox) < tol and abs(s.end_y - oy) < tol)):
            return True
    return False


def _try_trace_to_plane_connected(pad, pad_layer, net_id, local, routing_obs, config,
                                  route_multi_fn, radius: float, plane_oracle=None):
    """Issue #180: before dropping a NEW via, connect the pad by a trace to the
    nearest EXISTING same-net copper within `radius`:
      - a same-net via (spans to the plane layer) or through-hole pad -- always
        plane-connected; or
      - a same-net SMD pad that has already been escaped (same-net via/segment on
        it), e.g. an adjacent BGA ball -- ottercast U1.N4 GND connects to its
        neighbour ball U1.L4 this way.
    Such copper already reaches the plane, so a new via would be redundant -- and a
    redundant via can box in a neighbouring foreign pad (castor_pollux U11 -12V).

    Unlike step-1 close-via reuse (radius via_size*2.5 ~1.25mm), this reaches the
    full distant-trace radius so a slightly-farther existing target is preferred
    over a brand-new via. Returns a successful TapResult (via=None) or None."""
    if not pad_layer or radius <= 0:
        return None
    px, py = pad.global_x, pad.global_y
    cands: List[Tuple[float, Tuple[float, float]]] = []
    for v in local.vias:
        if v.net_id == net_id:
            # T6 island guard: "always plane-connected" only holds for a via
            # the oracle ties to the MAIN plane component; a floating same-net
            # via (another tap's island strap, a stale input via) is not a
            # plane connection at all.
            if plane_oracle is not None and not plane_oracle.via_on_plane(v.x, v.y):
                continue
            d = math.hypot(v.x - px, v.y - py)
            if 1e-6 < d <= radius:
                cands.append((d, (v.x, v.y)))
    for opad in local.pads_by_net.get(net_id, []):
        if opad.component_ref == pad.component_ref and opad.pad_number == pad.pad_number:
            continue
        # Through-hole same-net pads are always plane-connected. An SMD same-net pad
        # is a valid target only if it is already escaped (has same-net copper on
        # it) -- a bare ball would itself be unconnected and tracing to it would
        # just bond two floating pads -- AND it lies on the tap's OWN layer: a
        # same-layer trace cannot join an SMD pad on the opposite side without a via,
        # so tracing to a cross-layer pad's (x,y) lands the tap on a floating island,
        # not the plane (glasgow +3V3: an F.Cu U27.1 tap traced to B.Cu C69.1,
        # leaving orphaned F.Cu copper that grazed a signal track). Mirrors the
        # layer-reachability guard in _try_distant_pad_trace.
        same_layer = (pad_layer in opad.layers
                      or any(l.startswith('*') for l in opad.layers))
        if pad_is_plated_through(opad) or (same_layer and _pad_has_same_net_copper(opad, net_id, local)):
            # T6 island guard: the "already escaped" proxy above only proves
            # the pad has copper ON it, not that the copper reaches the plane
            # -- and even a plated through-hole can float (outside every zone
            # outline). Require the oracle's main-component membership.
            if plane_oracle is not None and not plane_oracle.pad_on_plane(opad):
                continue
            d = math.hypot(opad.global_x - px, opad.global_y - py)
            if 1e-6 < d <= radius:
                cands.append((d, (opad.global_x, opad.global_y)))
    if not cands:
        return None
    # One multi-source A* over all existing-copper candidates (issue #259): route
    # the pad to whichever same-net copper is shortest-routable, building the trace
    # directly from the winning path.
    positions = [pos for _d, pos in cands]
    segs, pos = route_multi_fn(positions, pad, pad_layer, net_id, routing_obs,
                               config, verbose=False)
    if segs:  # non-empty trace: the pad now reaches the existing plane copper
        return TapResult(success=True, via=None, segments=segs, reused_via_pos=pos)
    return None


def _same_net_copper_targets(pad, pad_layer, net_id, local, pcb_data, config,
                             radius: float,
                             plane_oracle=None) -> List[Tuple[float, float]]:
    """Target (x, y) points on ``pad_layer`` for a last-resort plane-pad track
    (issue #373): the nearest point on each same-net SEGMENT within ``radius``,
    plus points stepping out from the pad that sit on REAL same-net zone FILL --
    validated by the island-join fill test (``_real_fill_point``) so the track
    lands on genuine pour copper, not a modelled-but-absent fill gap. Nearest
    targets first; capped so the single multi-source A* stays cheap."""
    px, py = pad.global_x, pad.global_y
    targets: List[Tuple[float, Tuple[float, float]]] = []

    # 1. Same-net segment copper on the pad's own layer.
    for s in local.segments:
        if s.net_id != net_id or s.layer != pad_layer:
            continue
        # T6 island guard: a floating same-net segment (another pad's island
        # strap) is not plane copper -- tracking to it just bonds two
        # disconnected pads. Only main-component segments are targets.
        if plane_oracle is not None and not plane_oracle.segment_on_plane(s):
            continue
        cx, cy = closest_point_on_segment(px, py, s.start_x, s.start_y,
                                          s.end_x, s.end_y)
        d = math.hypot(cx - px, cy - py)
        if 1e-6 < d <= radius:
            targets.append((d, (cx, cy)))

    # 2. Same-net pour on the pad's layer: step outward in rings and keep the
    #    first ring's points that provably sit on real fill. The pad is boxed
    #    out of the pour by its clearance cutout; a short track across that gap
    #    onto the fill connects it (the human plane-pad fix). A disconnected
    #    zone fragment's outline is skipped when an oracle is provided (T6).
    zone_polys = [z.polygon for z in (getattr(pcb_data, 'zones', None) or [])
                  if z.net_id == net_id and z.layer == pad_layer
                  and getattr(z, 'polygon', None)
                  and (plane_oracle is None or plane_oracle.zone_on_plane(z))]
    if zone_polys:
        from plane_region_connector import _real_fill_point
        from plane_fill_model import _pin_pfm_copper_grid
        track_half = config.track_width / 2
        pad_reach = max(pad.size_x, pad.size_y) / 2
        step = max(config.grid_step, 0.1)
        _t_clr = (config.pair_clearance(net_id, net_id, pad_layer, kind='layer')
                  if hasattr(config, 'pair_clearance')
                  else config.layer_clearance(pad_layer, config.clearance))
        r = pad_reach + _t_clr + track_half
        with _pin_pfm_copper_grid(pcb_data):
            while r <= radius:
                ring = []
                for k in range(16):
                    ang = 2 * math.pi * k / 16
                    tx, ty = px + r * math.cos(ang), py + r * math.sin(ang)
                    if _real_fill_point((tx, ty), net_id, pcb_data, zone_polys,
                                        pad_layer, track_half, npth_track_half=track_half):
                        ring.append((math.hypot(tx - px, ty - py), (tx, ty)))
                if ring:                       # nearest fill ring found -- stop here
                    targets.extend(ring)
                    break
                r += step

    targets.sort(key=lambda t: t[0])
    return [pos for _d, pos in targets[:24]]


def _try_trace_to_same_net_copper(pad, pad_layer, net_id, local, routing_obs,
                                  config, route_multi_fn, pcb_data, radius: float,
                                  plane_oracle=None):
    """Last-resort plane-pad connection (issue #373): when no via can tie the
    pad to the plane, route a plain track from the pad to the nearest same-net
    copper (segment) or its own pour fill on the pad's layer, using the existing
    pad-tap multi-source A*. Returns a successful TapResult (via=None) or None."""
    if not pad_layer or radius <= 0:
        return None
    positions = _same_net_copper_targets(pad, pad_layer, net_id, local, pcb_data,
                                         config, radius, plane_oracle=plane_oracle)
    if not positions:
        return None
    segs, pos = route_multi_fn(positions, pad, pad_layer, net_id, routing_obs,
                               config, verbose=False)
    if segs:
        return TapResult(success=True, via=None, segments=segs, reused_via_pos=pos)
    return None


def _site_reaches_other_layer(pos, pad_layer, zones) -> bool:
    """Does a through via at `pos` meet this net's pour on any layer OTHER
    than the pad's own (#1179)? By zone outline, the credit the grader and
    the oracle give a via there. `zones` are the net's own zones."""
    from check_connected import point_in_polygon
    for z in zones:
        if (getattr(z, 'layer', None) != pad_layer
                and point_in_polygon(pos[0], pos[1], z.polygon)):
            return True
    return False


def try_tap_pad(
    pad: Pad,
    pad_layer: Optional[str],
    net_id: int,
    pcb_data: PCBData,
    config: GridRouteConfig,
    max_search_radius: float,
    via_size: float,
    via_drill: float,
    same_net_pad_clearance: Optional[float] = None,
    pending_pads: Optional[List[Dict]] = None,
    extra_vias: Optional[List[Dict]] = None,
    extra_segments: Optional[List[Dict]] = None,
    verbose: bool = False,
    routing_clearance_cushion: bool = False,
    distant_trace_radius: float = 0.0,
    disable_reuse: bool = False,
    shared_via_maps: Optional[SharedViaMaps] = None,
    pour_trace_only: bool = False,
    plane_oracle=None,
    corridor_ghosts=None,
    ghost_exclude_ids=(),
    plane_tap: bool = False,
    _spatial_idx=None,
    _local_cache=None,
    _monotone_probe=None,
    _cache_via_map: bool = True,
) -> TapResult:
    """Attempt to connect one pad to the plane with the given parameters.

    ``plane_tap`` (#1179): the tap exists to reach the PLANE, so a via whose
    site meets the net's pour on no layer but the pad's own is dropped (see
    the end of this function). Escape callers -- the single-ended last-resort
    via, the plan's escapes, the fanout rescue -- leave it False: their via is
    a layer change the router routes on next, useful with no pour at all.

    ``corridor_ghosts`` (#517 arm 2): a plane_corridor_ghosts.CorridorGhosts
    registry of vacated ripped-net corridors. In soft mode its cost stamps are
    merged into this tap's trace-routing map and its clear-site predicate is
    passed to find_via_position as a SOFT preference. ``ghost_exclude_ids``
    names nets ripped for THIS tap's own transaction -- the rip exists so this
    tap can use the corridor, so their ghosts must not repel it.

    ``disable_reuse`` skips the "route a trace to existing same-net copper
    instead of dropping a via" shortcuts (steps 1 and 1b) and goes straight to
    placing a NEW via. The caller uses it to force a real via when a prior
    reuse-tap reported success but the pad turned out not to actually reach the
    plane (a stale/ripped or not-itself-plane-connected reuse target).

    ``plane_oracle`` (plane_component_oracle.PlaneComponentOracle, T6): when
    provided, every reuse/trace TARGET must belong to the net's MAIN plane
    component (floating islands/straps are rejected), new vias are constrained
    to MAIN zone outlines, and a would-be success that the oracle cannot tie to
    the main component is returned as an honest failure instead.

    Builds via-placement and routing obstacle maps on a local window around
    the pad (cheap even at fine grid steps), then tries:
      1. routing a trace to a close same-net via (reuse),
      2. placing a new via (pad center / in-pad / spiral search) and routing
         a trace to the pad if the via is off-center.

    extra_vias/extra_segments are dicts for copper placed earlier in this
    session that is not yet part of pcb_data.

    Returns a TapResult; on success the caller is responsible for adding
    result.via / result.segments to its output lists and to pcb_data.
    """
    if same_net_pad_clearance is None:
        _cfg_snpc = getattr(config, 'same_net_pad_clearance', -1.0)
        same_net_pad_clearance = -1.0 if _cfg_snpc is None else float(_cfg_snpc)
    # Imported lazily: route_planes imports this module at top level.
    from route_planes import (find_via_position, route_via_to_pad,
                              route_multi_source_to_pad)

    def _gate(res: TapResult) -> TapResult:
        """T6 oracle-strict terminal rung: a success the oracle cannot tie to
        the main plane component becomes an honest failure (the caller falls
        through its ladder / reports the pad failed)."""
        if plane_oracle is not None and res.success and not plane_oracle.verify_tap(res):
            return TapResult(success=False)
        return res

    if max_search_radius > 0:
        _max_clr_s = max(
            [
                config.clearance,
                getattr(config, 'net_clearance_floor', 0.0) or 0.0,
                getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0,
                getattr(config, 'hole_clearance', 0.0) or 0.0,
            ]
            + list((getattr(config, 'net_clearances', None) or {}).values())
            + list((getattr(config, 'layer_clearances', None) or {}).values())
            + list((getattr(config, 'track_clearances', None) or {}).values())
        )
        # Codex H2: expand local window beyond default _WINDOW_MARGIN (3mm) when
        # HV/net/layer clearances could allow foreign copper outside 3mm to block
        # candidates inside max_search_radius. Identical to _WINDOW_MARGIN on normal boards.
        _eff_win_margin = max(_WINDOW_MARGIN, _max_clr_s + via_size + 1.0)
        half_size = max_search_radius + _eff_win_margin
    else:
        # Via-IN-pad only (no spiral): the window need only cover the pad plus a
        # via's clearance halo -- any foreign copper farther than that can't block
        # a via placed inside the pad. Sizing it to the pad instead of the fixed
        # 3mm spiral margin shrinks the Rust obstacle-map build ~8x at grid 0.05
        # (#189 via-in-pad unblock). Conservative: full via diameter + clearance +
        # a couple grid cells of slack, and make_local_window still pulls in items
        # within its _ITEM_MARGIN beyond the window, so no near obstacle is missed.
        _max_clr_w = max(
            [config.clearance]
            + list((getattr(config, 'net_clearances', None) or {}).values())
            + list((getattr(config, 'layer_clearances', None) or {}).values())
        )
        half_size = (max(pad.size_x, pad.size_y) / 2 + via_size
                     + _max_clr_w + 2 * config.grid_step)
    _lc_key = half_size if _local_cache is not None else None
    _lc_hit = _local_cache.get(_lc_key) if _lc_key is not None else None
    if _lc_hit is not None:
        local, _wkey_box = _lc_hit
    else:
        local = make_local_window(pcb_data, pad.global_x, pad.global_y, half_size, _spatial_idx=_spatial_idx)

        if extra_vias:
            for v in extra_vias:
                if abs(v['x'] - pad.global_x) <= half_size + _ITEM_MARGIN and \
                   abs(v['y'] - pad.global_y) <= half_size + _ITEM_MARGIN:
                    local.vias.append(Via(x=v['x'], y=v['y'], size=v['size'],
                                          drill=v['drill'], layers=v['layers'],
                                          net_id=v['net_id']))
        if extra_segments:
            for s in extra_segments:
                seg = Segment(start_x=s['start'][0], start_y=s['start'][1],
                              end_x=s['end'][0], end_y=s['end'][1],
                              width=s['width'], layer=s['layer'],
                              net_id=s['net_id'])
                bbx = (pad.global_x - half_size - _ITEM_MARGIN,
                       pad.global_y - half_size - _ITEM_MARGIN,
                       pad.global_x + half_size + _ITEM_MARGIN,
                       pad.global_y + half_size + _ITEM_MARGIN)
                if _segment_overlaps_window(seg, *bbx):
                    local.segments.append(seg)

        _wkey_box = [False, None]
        if _lc_key is not None:
            _local_cache[_lc_key] = (local, _wkey_box)

    def _get_wkey():
        if not _wkey_box[0]:
            _wkey_box[1] = _tap_window_key(local, pcb_data) if _TAP_MAP_CACHE_SIZE > 0 else None
            _wkey_box[0] = True
        return _wkey_box[1]

    # Cross-pad via-map reuse (#263): use the pass-shared whole-board map when
    # available. Equivalent to the per-pad window map for every cell this tap
    # can query (see SharedViaMaps); the window path is kept for callers with
    # session-local extra copper (not in pcb_data, so not in the shared map)
    # and for the tiny via-in-pad-only window (max_search_radius == 0), whose
    # window-edge band sits close enough to the pad to matter.
    obstacles = None
    if (not pour_trace_only and shared_via_maps is not None and max_search_radius > 0
            and shared_via_maps.exclude_net_id == net_id
            and not extra_vias and not extra_segments):
        obstacles = shared_via_maps.get(config, same_net_pad_clearance)
        if obstacles is not None and _TAP_MAP_VERIFY:
            _verify_shared_via_map(obstacles, local, config, net_id,
                                   same_net_pad_clearance, pad, max_search_radius,
                                   full_pcb_data=pcb_data)
    _allow_cache_write = (_monotone_probe is None)
    if obstacles is None and not pour_trace_only:
        if _cache_via_map:
            obstacles = _memo_window_build(
                pcb_data, build_via_obstacle_map, _get_wkey(), local, config, net_id,
                _write_cache=_allow_cache_write,
                verbose=False, same_net_pad_clearance=same_net_pad_clearance)
        else:
            obstacles = build_via_obstacle_map(
                local, config, net_id,
                verbose=False, same_net_pad_clearance=same_net_pad_clearance)
    routing_obs = None
    _routing_obs_built = False

    def _get_routing_obs():
        nonlocal routing_obs, _routing_obs_built
        if _routing_obs_built:
            return routing_obs
        _routing_obs_built = True
        if not pad_layer:
            return None
        # Optional half-grid clearance cushion: build_routing_obstacle_map
        # blocks cells by center distance, so routed traces can end up a
        # fraction of a grid step (~0.015mm at 0.05 grid) closer to other
        # copper than the configured clearance. Used for the fine-parameter
        # retry, where the clearance is checked with zero margin.
        routing_config = config
        if routing_clearance_cushion:
            _cush = config.grid_step / 2
            _rc_kw = {'clearance': config.clearance + _cush}
            if getattr(config, 'net_clearance_floor', None) is not None:
                # Never inflate an already-higher whole-board net_clearance_floor
                # above its value during fine-tap clearance descent (wiggleport
                # regression), and never lower it below its declared floor
                # (coldfire_4L early VIP cascade).
                _rc_kw['net_clearance_floor'] = max(
                    config.net_clearance_floor,
                    config.clearance + _cush,
                )
            if getattr(config, 'net_clearances', None):
                _rc_kw['net_clearances'] = {
                    k: v + _cush for k, v in config.net_clearances.items()
                }
            if getattr(config, 'layer_clearances', None):
                _rc_kw['layer_clearances'] = {
                    k: v + _cush for k, v in config.layer_clearances.items()
                }
            if getattr(config, 'track_clearances', None):
                _rc_kw['track_clearances'] = {
                    k: v + _cush for k, v in config.track_clearances.items()
                }
            routing_config = replace(config, **_rc_kw)
        ro = _memo_window_build(
            pcb_data, build_routing_obstacle_map, _get_wkey(), local, routing_config,
            net_id, pad_layer, _write_cache=_allow_cache_write,
            skip_pad_blocking=False, verbose=False)
        if corridor_ghosts is not None:
            # #517 arm 2: steer this tap's trace away from OTHER rips'
            # vacated corridors (single-layer map: this layer is index 0).
            corridor_ghosts.merge_into_routing_map(
                ro, routing_config, {pad_layer: 0},
                exclude_net_ids=ghost_exclude_ids)
        if plane_tap and pad_layer not in ('F.Cu', 'B.Cu'):
            # GitHub #39: steer inner-layer plane tap traces away from foreign
            # thermal-relieved PTH pad spoke collars.
            try:
                from plane_fragility import stamp_foreign_thermal_spoke_guards
                stamp_foreign_thermal_spoke_guards(
                    ro, local, routing_config, {net_id}, [pad_layer],
                    track_width=routing_config.track_width, cost_mult=2.0,
                )
            except Exception:
                pass
        routing_obs = ro
        return ro

    coord = GridCoord(config.grid_step)

    # #373 last resort: the via ladder is exhausted; route a plain track from the
    # pad to the nearest same-net copper / own pour on the pad's layer, reusing
    # the multi-source A* and this window's routing map. No via placement.
    if pour_trace_only:
        ro = _get_routing_obs()
        if not (pad_layer and ro is not None):
            return TapResult(success=False)
        r = _try_trace_to_same_net_copper(
            pad, pad_layer, net_id, local, ro, config,
            route_multi_source_to_pad, pcb_data,
            distant_trace_radius or max_search_radius,
            plane_oracle=plane_oracle)
        return _gate(r) if r is not None else TapResult(success=False)

    # 1. Try reusing a close same-net via (mirrors route_planes' close-via path)
    close_radius = via_size * 2.5
    best = None
    for v in local.vias:
        if v.net_id != net_id:
            continue
        # T6 island guard: never reuse a via the oracle says is FLOATING (not
        # in the main plane component) -- that is the mutual-floating-strap
        # false success: the trace lands, the tap reports success, and the pad
        # stays disconnected from the plane.
        if plane_oracle is not None and not plane_oracle.via_on_plane(v.x, v.y):
            continue
        d2 = (v.x - pad.global_x) ** 2 + (v.y - pad.global_y) ** 2
        if d2 <= close_radius * close_radius and (best is None or d2 < best[0]):
            best = (d2, (v.x, v.y))
    if best is not None and pad_layer and not disable_reuse:
        ro = _get_routing_obs()
        segs = route_via_to_pad(best[1], pad, pad_layer, net_id,
                                ro, config, verbose=False)
        if segs:  # non-empty trace: actually connects the pad to the via
            r = _gate(TapResult(success=True, via=None, segments=segs,
                                reused_via_pos=best[1]))
            if r.success:
                return r
            # oracle rejected the reuse target: fall through the ladder

    # 1b. Before placing a NEW via, prefer a trace to an existing same-net via /
    # through-hole pad within the distant-trace radius -- that copper already
    # reaches the plane, so a new via would be redundant and can box a neighbouring
    # foreign pad (issue #180, castor_pollux U11). Gated on distant_trace_radius>0
    # (the rip-blocker plane repair), same as the distant-trace fallback below.
    if pad_layer and distant_trace_radius > 0 and not disable_reuse:
        ro = _get_routing_obs()
        r = _try_trace_to_plane_connected(
            pad, pad_layer, net_id, local, ro, config,
            route_multi_source_to_pad, distant_trace_radius,
            plane_oracle=plane_oracle)
        if r is not None:
            r = _gate(r)
            if r.success:
                return r
            # oracle rejected the trace target: fall through to via placement

    _net_zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
                  if z.net_id == net_id and getattr(z, 'polygon', None)
                  and len(z.polygon) >= 3]

    # 2. Place a new via near the pad. When the net has zone outline(s), the
    # via must land INSIDE one of them (issue #287, neptune): on a Voronoi-
    # shared plane layer a via in the gap between cells touches no fill --
    # DRC-clean but electrically floating -- while the tap reports success.
    # Nets without zones (pure trace/via repair) are unconstrained as before.
    zone_filter = None
    _net_zone_polys = [z.polygon for z in _net_zones]
    if plane_oracle is not None and not plane_oracle.inert:
        # T6: constrain new vias to the MAIN plane component's zone outlines --
        # a via inside a floating zone fragment's outline taps the island, not
        # the plane. Falls back to all outlines when no zone has credited
        # copper yet (nothing provably main; don't brick via placement).
        _main_polys = plane_oracle.main_zone_polygons()
        if _main_polys:
            _net_zone_polys = _main_polys
    if _net_zone_polys:
        from check_connected import point_in_polygon as _zf_pip_ref
        # Wave 77 (Codex M3/M4/L6): Validate all vertices are finite 2D coordinates
        # within safe range (<1e12) before indexing/batching; fall back to exact
        # scalar `point_in_polygon` otherwise.
        _zf_safe = True
        _zf_indexed = []
        _zf_raw_polys = []
        for _poly in _net_zone_polys:
            _pn = len(_poly)
            if _pn < 3:
                continue
            _xs = []
            _ys = []
            for _pt in _poly:
                if len(_pt) != 2:
                    _zf_safe = False
                    break
                _vx, _vy = _pt[0], _pt[1]
                if not (math.isfinite(_vx) and math.isfinite(_vy)
                        and abs(_vx) < 1e12 and abs(_vy) < 1e12):
                    _zf_safe = False
                    break
                _xs.append(_vx)
                _ys.append(_vy)
            if not _zf_safe:
                break
            _edges = []
            _xj, _yj = _poly[-1]
            for _xi, _yi in _poly:
                if _yi != _yj:
                    _edges.append((_xi, _yi, _xj - _xi, _yj - _yi, _yj))
                _xj, _yj = _xi, _yi
            if _edges:
                _bx0, _bx1 = min(_xs), max(_xs)
                _by0, _by1 = min(_ys), max(_ys)
                _eps = max(1e-9, max(abs(_bx0), abs(_bx1), abs(_by0), abs(_by1)) * 1e-12)
                _zf_indexed.append((
                    _bx0 - _eps, _bx1 + _eps,
                    _by0 - _eps, _by1 + _eps,
                    _bx1, _eps,
                    tuple(_edges),
                ))
                _zf_raw_polys.append(_poly)
        if not _zf_safe:
            def zone_filter(x, y, _raw=_net_zone_polys, _pip=_zf_pip_ref):
                return any(_pip(x, y, _p) for _p in _raw)
        elif _zf_indexed:
            _zf_tuple = tuple(_zf_indexed)

            def zone_filter(x, y, _polys=_zf_tuple, _isf=math.isfinite):
                _fin = _isf(x) and _isf(y)
                for _x0, _x1, _y0, _y1, _bx1, _eps, _edges in _polys:
                    if _fin and (x < _x0 or x > _x1 or y < _y0 or y > _y1):
                        continue
                    inside = False
                    for _xi, _yi, _dx, _dy, _yj in _edges:
                        if ((_yi > y) != (_yj > y)) and (x < _dx * (y - _yi) / _dy + _xi):
                            inside = not inside
                    if inside:
                        return True
                return False

            from check_connected import _RUST_PIPM as _ZF_RUST_PIPM
            if _ZF_RUST_PIPM is not None:
                import numpy as _np_zf
                _zf_np_polys = [
                    (_np_zf.ascontiguousarray(_p, dtype=_np_zf.float64), _idx[4], _idx[5])
                    for _p, _idx in zip(_zf_raw_polys, _zf_tuple)
                ]

                def _zf_batch_mask(xs, ys, _rpip=_ZF_RUST_PIPM, _nps=_zf_np_polys,
                                   _np=_np_zf, _scalar=zone_filter):
                    if not xs.flags.c_contiguous or xs.dtype != _np.float64:
                        xs = _np.ascontiguousarray(xs, dtype=_np.float64)
                    if not ys.flags.c_contiguous or ys.dtype != _np.float64:
                        ys = _np.ascontiguousarray(ys, dtype=_np.float64)
                    mask = _rpip(xs, ys, _nps[0][0])
                    if len(_nps) > 1:
                        for _pa, _bx1, _eps in _nps[1:]:
                            if mask.all():
                                break
                            mask |= _rpip(xs, ys, _pa)
                    # Codex M3: points within 1-ULP/eps of any polygon's exact max_x
                    # can round above max_x during scalar intersection while Rust's
                    # unpadded `px > max_x` skips them. Re-evaluate only those rare
                    # boundary points with exact scalar `zone_filter` for 100% parity.
                    if not mask.all():
                        _bnd = (~mask) & False
                        for _pa, _bx1, _eps in _nps:
                            _bnd |= (~mask) & (xs >= (_bx1 - _eps)) & (xs <= (_bx1 + _eps))
                        if _bnd.any():
                            for _bi in _np.flatnonzero(_bnd).tolist():
                                if _scalar(float(xs[_bi]), float(ys[_bi])):
                                    mask[_bi] = True
                    return mask

                zone_filter._batch_mask = _zf_batch_mask
        else:
            def zone_filter(x, y):
                return False

    ghost_pref = None
    if corridor_ghosts is not None:
        # #517 arm 2: soft preference for via sites OUTSIDE vacated ripped
        # corridors (never excludes -- find_via_position's contract).
        _gx_ids = ghost_exclude_ids

        def _ghost_only(x, y):
            return corridor_ghosts.via_site_clear(x, y, via_size,
                                                  exclude_net_ids=_gx_ids)
        ghost_pref = _ghost_only
    if plane_tap and os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') != '0':
        # GitHub #39, #44: soft preference for plane-tap through-vias OUTSIDE
        # foreign inner-layer thermal-relieved PTH pad collars (never hard-blocks).
        # Pre-fetch the collar index ONCE per try_tap_pad call instead of
        # rebuilding `_thermal_geom_sig` on every candidate via site (#44).
        from plane_fragility import (
            get_thermal_via_collar_index as _get_ts_idx,
            thermal_spoke_via_site_clear as _ts_clear,
        )
        _ts_idx = _get_ts_idx(pcb_data)
        if _ts_idx[1]:
            _prev_pref = ghost_pref
            if _prev_pref is not None:
                def ghost_pref(x, y, _p=_prev_pref, _pcb=pcb_data, _vs=via_size, _nid=net_id, _idx=_ts_idx):
                    return _p(x, y) and _ts_clear(_pcb, x, y, _vs, _nid, _collar_index=_idx)
            else:
                def ghost_pref(x, y, _pcb=pcb_data, _vs=via_size, _nid=net_id, _idx=_ts_idx):
                    return _ts_clear(_pcb, x, y, _vs, _nid, _collar_index=_idx)

    # Lazy routing_obs gate: avoid building the expensive routing obstacle map
    # when either (a) no unblocked via cell exists anywhere inside the search
    # box, or (b) the pad center itself is an immediate preferred via-in-pad win
    # (find_via_position returns pad center without touching routing_obs).
    _pad_gx, _pad_gy = coord.to_grid(pad.global_x, pad.global_y)
    _phw, _phh = pad_rect_halfspan(pad)
    _search_mr = max(
        coord.to_grid_dist(max_search_radius),
        max(1, coord.to_grid_dist(_phw)),
        max(1, coord.to_grid_dist(_phh)),
    )
    _has_rect_fn = getattr(obstacles, 'has_unblocked_via_in_rect', None)
    _inpad_hit = None
    _inpad_fb = None
    _skip_find = False
    if _has_rect_fn is not None and not _has_rect_fn(
            _pad_gx - _search_mr, _pad_gy - _search_mr,
            _pad_gx + _search_mr, _pad_gy + _search_mr):
        _skip_find = True
    else:
        # Mirror find_via_position's in-pad checks (pad center + off-center pad ring)
        # BEFORE constructing the expensive routing obstacle map.
        if not obstacles.is_via_blocked(_pad_gx, _pad_gy):
            if zone_filter is None or zone_filter(pad.global_x, pad.global_y):
                if ghost_pref is None or ghost_pref(pad.global_x, pad.global_y):
                    _inpad_hit = (pad.global_x, pad.global_y)
                else:
                    _inpad_fb = (pad.global_x, pad.global_y)
        if _inpad_hit is None:
            _phw_g = max(1, coord.to_grid_dist(_phw))
            _phh_g = max(1, coord.to_grid_dist(_phh))
            # Wave 48: Rust rect pre-check + exact O(R^2) 4-edge ring walk (mirrors
            # find_via_position, replacing O(R^3) triple loop with 6.7M abs() calls).
            _has_inpad_open = (
                _has_rect_fn(_pad_gx - _phw_g, _pad_gy - _phh_g,
                             _pad_gx + _phw_g, _pad_gy + _phh_g)
                if _has_rect_fn is not None else True
            )
            if _has_inpad_open:
                _rot = bool(getattr(pad, 'rect_rotation', 0.0))
                _step_ip = coord.grid_step
                _max_rr = _phw_g if _phw_g >= _phh_g else _phh_g
                _found_pref = False
                for _rr in range(1, _max_rr + 1):
                    _dx_lo = -_rr if _rr <= _phw_g else -_phw_g
                    _dx_hi = _rr if _rr <= _phw_g else _phw_g
                    _dy_lo = -_rr if _rr <= _phh_g else -_phh_g
                    _dy_hi = _rr if _rr <= _phh_g else _phh_g
                    _edge_dys = []
                    if _dy_lo <= -_rr <= _dy_hi:
                        _edge_dys.append(-_rr)
                    if _dy_lo <= _rr <= _dy_hi:
                        _edge_dys.append(_rr)
                    _full_dys = range(_dy_lo, _dy_hi + 1)
                    for _dx in range(_dx_lo, _dx_hi + 1):
                        _dys = _full_dys if (_dx == -_rr or _dx == _rr) else _edge_dys
                        _gx = _pad_gx + _dx
                        _bx = _gx * _step_ip
                        for _dy in _dys:
                            _gy = _pad_gy + _dy
                            if obstacles.is_via_blocked(_gx, _gy):
                                continue
                            _by = _gy * _step_ip
                            if _rot and not point_in_pad_rect(_bx, _by, pad):
                                continue
                            if zone_filter is not None and not zone_filter(_bx, _by):
                                continue
                            if ghost_pref is None or ghost_pref(_bx, _by):
                                _inpad_hit = (_bx, _by)
                                _found_pref = True
                                break
                            if _inpad_fb is None:
                                _inpad_fb = (_bx, _by)
                        if _found_pref:
                            break
                    if _found_pref:
                        break
        if _inpad_hit is None and max_search_radius > 0:
            # If no unblocked external via cell passes zone_filter within max_search_radius,
            # find_via_position returns _inpad_fb without ever touching routing_obs.
            _mr_g = coord.to_grid_dist(max_search_radius)
            if zone_filter is None and hasattr(obstacles, 'has_unblocked_via_in_rect_excl_center'):
                if not obstacles.has_unblocked_via_in_rect_excl_center(_pad_gx, _pad_gy, _mr_g):
                    _inpad_hit = _inpad_fb
                    _skip_find = True
            elif zone_filter is not None and hasattr(obstacles, 'open_via_cells_within_np'):
                _, _oc_np = obstacles.open_via_cells_within_np(_pad_gx, _pad_gy, _mr_g, None, 0, None, 0, 0)
                if not len(_oc_np):
                    _inpad_hit = _inpad_fb
                    _skip_find = True
                else:
                    _any_z = False
                    _gs_c = coord.grid_step
                    _n_oc = len(_oc_np)
                    _head_n = 64 if _n_oc > 64 else _n_oc
                    for _ogx, _ogy in _oc_np[:_head_n].tolist():
                        if zone_filter(_ogx * _gs_c, _ogy * _gs_c):
                            _any_z = True
                            break
                    if not _any_z and _n_oc > _head_n:
                        _zbm = getattr(zone_filter, '_batch_mask', None)
                        if _zbm is not None:
                            import numpy as _np_oc
                            _rest = _oc_np[_head_n:]
                            _any_z = bool(_zbm(_rest[:, 0].astype(_np_oc.float64) * _gs_c,
                                               _rest[:, 1].astype(_np_oc.float64) * _gs_c).any())
                        else:
                            for _off in range(_head_n, _n_oc, 64):
                                for _ogx, _ogy in _oc_np[_off:_off + 64].tolist():
                                    if zone_filter(_ogx * _gs_c, _ogy * _gs_c):
                                        _any_z = True
                                        break
                                if _any_z:
                                    break
                    if not _any_z:
                        _inpad_hit = _inpad_fb
                        _skip_find = True
            elif hasattr(obstacles, 'open_via_cells_within'):
                _open_c = obstacles.open_via_cells_within(_pad_gx, _pad_gy, _mr_g)
                if not _open_c:
                    _inpad_hit = _inpad_fb
                    _skip_find = True
                elif zone_filter is not None:
                    _any_z = False
                    _gs_c = coord.grid_step
                    for _ogx, _ogy in _open_c:
                        if zone_filter(_ogx * _gs_c, _ogy * _gs_c):
                            _any_z = True
                            break
                    if not _any_z:
                        _inpad_hit = _inpad_fb
                        _skip_find = True

    _find_sealed = [False]
    if _inpad_hit is not None or _skip_find:
        via_pos = _inpad_hit
        if via_pos is None and _skip_find:
            _find_sealed[0] = True
    else:
        _ro_for_find = _get_routing_obs() if (pad_layer and max_search_radius > 0) else routing_obs
        via_pos = find_via_position(
            pad, obstacles, coord, max_search_radius,
            routing_obstacles=_ro_for_find,
            config=config,
            pad_layer=pad_layer,
            net_id=net_id,
            verbose=verbose,
            failed_route_positions=None,
            pending_pads=pending_pads,
            position_filter=zone_filter,
            position_preference=ghost_pref,
            _sealed_out=_find_sealed if _monotone_probe is not None else None,
        )
    if via_pos is None:
        # No via site anywhere in the search radius. Before giving up, try
        # connecting to a nearby same-net pad/via with a trace (the human's
        # connector-pin-to-shield-pad strategy) - this is the only way a tiny
        # pad amid congestion can connect, and its blocked frontier lets a
        # rip-up caller free the path.
        if distant_trace_radius > 0:
            r = _try_distant_pad_trace(pad, pad_layer, net_id, local, _get_routing_obs(),
                                       config, route_multi_source_to_pad, distant_trace_radius,
                                       plane_oracle=plane_oracle)
            if r is not None:
                gated = _gate(r)
                if gated.success or not r.success:
                    # A success, or the helper's own failure (keeps its
                    # blocked_cells diagnostics for rip-up callers).
                    return gated
                # oracle rejected a false success: report blocked placement
        # No via site anywhere in the search radius - via placement is blocked.
        if (_monotone_probe is not None and _find_sealed[0]
                and (disable_reuse or best is None)
                and distant_trace_radius <= 0 and not pour_trace_only):
            # Codex HIGH #1: override_pad_hole_track_cells activates when
            # local_clearance > base_clearance, so lowering clearance can ADD
            # a blocking hole annulus on a drilled pad with local_clearance > 0.
            _has_override_hole = any(
                (getattr(_p, 'drill', 0) or 0) > 0
                and (getattr(_p, 'local_clearance', 0.0) or 0.0) > 0.0
                for _plist in local.pads_by_net.values()
                for _p in _plist
            )
            if not _has_override_hole:
                _monotone_probe[0] = True
        return TapResult(success=False, via_blocked=True)

    # Board-edge clamp: a via-in-pad placed at the pad's true (off-grid) centre
    # can sit sub-grid closer to the edge than the obstacle map's grid keep-out
    # blocks; pull it interior to honor min_copper_edge_clearance (inert when
    # the project sets no edge rule / the via already clears). See
    # clamp_tap_via_to_edge. Reject if clamping still cannot clear the edge
    # rule OR if moving the via pushed it into foreign copper / drill spacing.
    via_pos, _edge_moved = clamp_tap_via_to_edge(
        via_pos, pad, pcb_data, config, via_size)
    _vgx, _vgy = coord.to_grid(via_pos[0], via_pos[1])
    _vfx, _vfy = coord.to_float(_vgx, _vgy)
    _off_grid = (abs(via_pos[0] - _vfx) > 1e-6
                 or abs(via_pos[1] - _vfy) > 1e-6)
    if not _tap_via_site_legal(via_pos, via_size, via_drill, net_id,
                               local, config, check_copper=(_edge_moved or _off_grid),
                               pad=pad, zone_filter=zone_filter,
                               board_pcb=pcb_data):
        return TapResult(success=False, via_blocked=True)

    segments: List[Dict] = []
    # A via landing inside the pad's own copper connects it directly (via-in-pad)
    # -- no trace needed. find_via_position may return an off-centre but still
    # in-pad position when the exact centre is blocked (issue #99).
    in_pad = point_in_pad_rect(via_pos[0], via_pos[1], pad, 1e-6)
    if pad_layer and not in_pad:
        # The via landed OUTSIDE the pad copper, so a via->pad trace IS needed --
        # but _needs_trace_map can be False (e.g. find_via_position returns an
        # in-bbox ring spot that point_in_pad_rect rejects on a rotated/non-rect
        # pad), leaving routing_obs None. Build it lazily here instead of
        # dereferencing None in route_via_to_pad.
        if routing_obs is None:
            routing_obs = _memo_window_build(
                pcb_data, build_routing_obstacle_map, _get_wkey(), local, config,
                net_id, pad_layer, _write_cache=_allow_cache_write,
                skip_pad_blocking=False, verbose=False)
            if plane_tap and pad_layer not in ('F.Cu', 'B.Cu'):
                try:
                    from plane_fragility import stamp_foreign_thermal_spoke_guards
                    stamp_foreign_thermal_spoke_guards(
                        routing_obs, local, config, {net_id}, [pad_layer],
                        track_width=config.track_width, cost_mult=2.0,
                    )
                except Exception:
                    pass
        # Capture the search frontier on failure so a caller doing rip-up can
        # identify which net is blocking the via->pad trace (route_disconnected_
        # planes --rip-blocker-nets).
        route_result = route_via_to_pad(via_pos, pad, pad_layer, net_id,
                                        routing_obs, config, verbose=False,
                                        return_blocked_cells=True)
        if not route_result.success:
            return TapResult(success=False, blocked_cells=route_result.blocked_cells or [])
        segments = route_result.segments

    # #1179: a via joins layers, so one whose site meets this net's copper on
    # the pad's layer ONLY joins nothing. That is a net poured on the pad's own
    # layer and on no other layer here: sonde_xilinx's GND is a B.Cu pour, and
    # its B.Cu pads J1.20/J1.25 (fill contact pinched) were tapped with a B.Cu
    # trace to a through via inside the B.Cu pour -- `via_dangling` x2 in
    # KiCad, a 1.65 mm disc of F.Cu routing space and a drill each, while the
    # trace's end, inside the pour, is the whole connection. Ship the trace
    # alone, its end recorded so the oracle still proves it lands on the main
    # fill. A via landed IN the pad there reaches nothing the pad does not, so
    # it is no tap at all: fail honestly and let the ladder go on.
    if plane_tap and pad_layer and _net_zones and not _site_reaches_other_layer(
            via_pos, pad_layer, _net_zones):
        if not segments:
            return TapResult(success=False)
        return _gate(TapResult(success=True, via=None, segments=segments,
                               reused_via_pos=via_pos))

    via = {'x': via_pos[0], 'y': via_pos[1], 'size': via_size,
           'drill': via_drill, 'layers': ['F.Cu', 'B.Cu'], 'net_id': net_id}
    best_res = _gate(TapResult(success=True, via=via, segments=segments))

    # GitHub #46: if this plane tap via/trace would starve or isolate a foreign
    # inner-layer thermal-relieved PTH pad (e.g. PS_ISO1.2 or J_OLED.2), try up
    # to 2 alternate via sites avoiding the offending position before accepting.
    if (best_res.success and plane_tap and not _skip_find
            and os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') != '0'):
        from types import SimpleNamespace as _TapThNS
        from plane_fragility import (
            find_starved_foreign_thermals_by_route as _tap_find_st,
            thermal_geom_frozen as _tap_tgf,
        )

        def _tap_thermal_endangered(tr):
            c_segs = [
                _TapThNS(
                    start_x=sg['start'][0], start_y=sg['start'][1],
                    end_x=sg['end'][0], end_y=sg['end'][1],
                    width=sg['width'], layer=sg['layer'], net_id=sg['net_id'],
                )
                for sg in (tr.segments or ())
            ]
            c_vias = (
                [_TapThNS(
                    x=tr.via['x'], y=tr.via['y'], size=tr.via['size'],
                    drill=tr.via['drill'], layers=tr.via.get('layers', ['F.Cu', 'B.Cu']),
                    net_id=tr.via['net_id'],
                )]
                if tr.via is not None else []
            )
            return _tap_find_st(pcb_data, c_segs, c_vias, {net_id}, check_isolated_islands=True)

        def _tap_dmg_rank(elist):
            return (
                sum(1 for e in elist if e.get('after_spokes', 0) == 0),
                len(elist),
                sum(max(0, e.get('before_spokes', 0) - e.get('after_spokes', 0)) for e in elist),
            )

        with _tap_tgf(pcb_data):
            end0 = _tap_thermal_endangered(best_res)
            if end0:
                best_rank = _tap_dmg_rank(end0)
                rejected_cells = set()
                cur_vpos = via_pos
                _ro_alt = _get_routing_obs() if (pad_layer and max_search_radius > 0) else routing_obs
                for _ttry in range(2):
                    rgx, rgy = coord.to_grid(cur_vpos[0], cur_vpos[1])
                    # Pass the rejected center cell; find_via_position applies
                    # its standard 2*via_size skip disk around each entry (M4).
                    rejected_cells.add((rgx, rgy))
                    alt_vpos = find_via_position(
                        pad, obstacles, coord, max_search_radius,
                        routing_obstacles=_ro_alt,
                        config=config,
                        pad_layer=pad_layer,
                        net_id=net_id,
                        verbose=verbose,
                        failed_route_positions=rejected_cells,
                        pending_pads=pending_pads,
                        position_filter=zone_filter,
                        position_preference=ghost_pref,
                    )
                    if alt_vpos is None:
                        break
                    alt_vpos, _alt_em = clamp_tap_via_to_edge(
                        alt_vpos, pad, pcb_data, config, via_size)
                    _agx, _agy = coord.to_grid(alt_vpos[0], alt_vpos[1])
                    _afx, _afy = coord.to_float(_agx, _agy)
                    _alt_off = (abs(alt_vpos[0] - _afx) > 1e-6
                                or abs(alt_vpos[1] - _afy) > 1e-6)
                    if not _tap_via_site_legal(
                        alt_vpos, via_size, via_drill, net_id,
                        local, config, check_copper=(_alt_em or _alt_off),
                        pad=pad, zone_filter=zone_filter, board_pcb=pcb_data,
                    ):
                        cur_vpos = alt_vpos
                        continue
                    alt_segs = []
                    alt_in_pad = point_in_pad_rect(alt_vpos[0], alt_vpos[1], pad, 1e-6)
                    if pad_layer and not alt_in_pad:
                        _ro_use = _get_routing_obs()
                        alt_rr = route_via_to_pad(
                            alt_vpos, pad, pad_layer, net_id,
                            _ro_use, config, verbose=False, return_blocked_cells=True,
                        )
                        if not alt_rr.success:
                            cur_vpos = alt_vpos
                            continue
                        alt_segs = alt_rr.segments
                    # Mirror #1179 trace-only rule for alternate sites (Codex M5)
                    if pad_layer and _net_zones and not _site_reaches_other_layer(
                            alt_vpos, pad_layer, _net_zones):
                        if not alt_segs:
                            cur_vpos = alt_vpos
                            continue
                        alt_res = _gate(TapResult(
                            success=True, via=None, segments=alt_segs,
                            reused_via_pos=alt_vpos,
                        ))
                    else:
                        alt_via = {'x': alt_vpos[0], 'y': alt_vpos[1], 'size': via_size,
                                   'drill': via_drill, 'layers': ['F.Cu', 'B.Cu'], 'net_id': net_id}
                        alt_res = _gate(TapResult(success=True, via=alt_via, segments=alt_segs))
                    if not alt_res.success:
                        cur_vpos = alt_vpos
                        continue
                    alt_end = _tap_thermal_endangered(alt_res)
                    alt_rank = _tap_dmg_rank(alt_end)
                    if alt_rank < best_rank:
                        best_res, best_rank = alt_res, alt_rank
                    if not alt_end:
                        break
                    cur_vpos = alt_vpos
    return best_res


def tap_pad_with_escalation(
    pad: Pad,
    pad_layer: Optional[str],
    net_id: int,
    pcb_data: PCBData,
    config: GridRouteConfig,
    max_search_radius: float,
    via_size: float,
    via_drill: float,
    same_net_pad_clearance: Optional[float] = None,
    pending_pads: Optional[List[Dict]] = None,
    extra_vias: Optional[List[Dict]] = None,
    extra_segments: Optional[List[Dict]] = None,
    verbose: bool = False,
    try_default: bool = True,
    fine_for_all: bool = False,
    distant_trace_radius: float = 0.0,
    disable_reuse: bool = False,
    shared_via_maps: Optional[SharedViaMaps] = None,
    pour_trace_only: bool = False,
    plane_oracle=None,
    corridor_ghosts=None,
    ghost_exclude_ids=(),
    plane_tap: bool = False,
    _attempted_configs_out: Optional[List] = None,
    _spatial_idx=None,
    _local_cache=None,
    _cache_via_map: bool = True,
) -> TapResult:
    """Tap a pad, escalating to scoped fine parameters for fine-pitch pads.

    Escalation (issue #104): try the caller's parameters first (skippable via
    try_default=False when they are already known to fail); if that fails and
    the pad is fine-pitch, retry with grid 0.05 / clearance 0.15 /
    track = min(pad min dimension, 0.15) and a smaller via search radius.

    fine_for_all=True drops the fine-pitch gate and escalates every failed
    pad (used by the repair_planes repair pass, where only a
    handful of last-resort pads remain and small pads in congested
    fine-pitch neighborhoods also benefit from the fine parameters).
    """
    from plane_fragility import thermal_geom_frozen as _thermal_geom_frozen
    with _thermal_geom_frozen(pcb_data):
        return _tap_pad_with_escalation_inner(
            pad, pad_layer, net_id, pcb_data, config, max_search_radius,
            via_size, via_drill,
            same_net_pad_clearance=same_net_pad_clearance,
            pending_pads=pending_pads,
            extra_vias=extra_vias,
            extra_segments=extra_segments,
            verbose=verbose,
            try_default=try_default,
            fine_for_all=fine_for_all,
            distant_trace_radius=distant_trace_radius,
            disable_reuse=disable_reuse,
            shared_via_maps=shared_via_maps,
            pour_trace_only=pour_trace_only,
            plane_oracle=plane_oracle,
            corridor_ghosts=corridor_ghosts,
            ghost_exclude_ids=ghost_exclude_ids,
            plane_tap=plane_tap,
            _attempted_configs_out=_attempted_configs_out,
            _spatial_idx=_spatial_idx,
            _local_cache=_local_cache,
            _cache_via_map=_cache_via_map,
        )


def _tap_pad_with_escalation_inner(
    pad: Pad,
    pad_layer: Optional[str],
    net_id: int,
    pcb_data: PCBData,
    config: GridRouteConfig,
    max_search_radius: float,
    via_size: float,
    via_drill: float,
    same_net_pad_clearance: Optional[float] = None,
    pending_pads: Optional[List[Dict]] = None,
    extra_vias: Optional[List[Dict]] = None,
    extra_segments: Optional[List[Dict]] = None,
    verbose: bool = False,
    try_default: bool = True,
    fine_for_all: bool = False,
    distant_trace_radius: float = 0.0,
    disable_reuse: bool = False,
    shared_via_maps: Optional[SharedViaMaps] = None,
    pour_trace_only: bool = False,
    plane_oracle=None,
    corridor_ghosts=None,
    ghost_exclude_ids=(),
    plane_tap: bool = False,
    _attempted_configs_out: Optional[List] = None,
    _spatial_idx=None,
    _local_cache=None,
    _cache_via_map: bool = True,
) -> TapResult:
    last_failure = TapResult(success=False)
    # Validated once across this mutation-free ladder (callers commit TapResult
    # after return; handle is local and never escapes this call).
    if same_net_pad_clearance is None:
        _cfg_snpc = getattr(config, 'same_net_pad_clearance', -1.0)
        same_net_pad_clearance = -1.0 if _cfg_snpc is None else float(_cfg_snpc)
    _ladder_sidx = _spatial_idx if _spatial_idx is not None else _tap_spatial_index(pcb_data)
    if try_default:
        if _attempted_configs_out is not None:
            _attempted_configs_out.append(config)
        result = try_tap_pad(
            pad, pad_layer, net_id, pcb_data, config, max_search_radius,
            via_size, via_drill, same_net_pad_clearance,
            pending_pads, extra_vias, extra_segments, verbose,
            distant_trace_radius=distant_trace_radius, disable_reuse=disable_reuse,
            shared_via_maps=shared_via_maps, pour_trace_only=pour_trace_only,
            plane_oracle=plane_oracle, corridor_ghosts=corridor_ghosts,
            ghost_exclude_ids=ghost_exclude_ids, plane_tap=plane_tap,
            _spatial_idx=_ladder_sidx, _local_cache=_local_cache, _cache_via_map=_cache_via_map)
        if result.success:
            result.params_label = 'default'
            result.clearance_used = config.clearance
            note_clearance_used(pcb_data, config.clearance)
            return result
        last_failure = result

    if fine_for_all or pad_is_fine_pitch(pad, pcb_data):
        # Step the clearance down toward the fab floor (finer grid + narrower
        # track), trying each rung until one routes so the LOOSEST working
        # clearance wins (#226). The fine pass searches for a NEW via site at a
        # thin trace / fine grid; keep its NEW-via search capped
        # (FINE_TAP_SEARCH_RADIUS) rather than the full max_search_radius: placing
        # a brand-new via far from the pad at fine width is disruptive (it
        # butterflies neighbouring plane pads -- measured on castor_pollux).
        # Reaching a far EXISTING via is handled separately and safely by
        # distant_trace_radius (= max_search_radius); see try_tap_pad step 1b.
        #
        # Shrink the tap via to fit INSIDE a fine-pitch pad (via-in-pad),
        # borrowing the underpad-fanout clamp (#360). A default 0.5 mm via cannot
        # drop into a 0.4 mm-pitch WLCSP ball: its ring grazes the neighbour balls
        # so no via site exists however fine the grid (the 6-pad completion
        # ceiling on rp2350_fpga_eensy). Clamping the via to the pad's smallest
        # dimension -- down to the fab via floor, escalating standard→advanced
        # (0.25/0.15) with the SAME warning the fanout emits, and honouring an
        # explicit --fab-tier / --fab-overrides pin -- lets the fine pass place a
        # via-in-pad tap where a full via never fit. clamp_via_to_pad is a no-op
        # ('fits') for pads a full via already fits, so normal taps are unchanged.
        # Shrink BOTH the emitted via (scalar args) AND config.via_size, which
        # find_via_position / build_via_obstacle_map use for the placement halo.
        from bga_fanout.geometry import clamp_via_to_pad
        from list_nets import escalation_rungs, warn_fab_escalation
        fine_via_size, fine_via_drill = via_size, via_drill
        n_layers = len(pcb_data.board_info.copper_layers) or 2
        # escalation_rungs: empty under --escalation off (the via then stays
        # at the caller's size), raised to the board's minimums under board.
        cvs, cvd, vstatus, vrung = clamp_via_to_pad(
            via_size, via_drill, pad,
            escalation_rungs(n_layers, extra_floors=config.rule_floors(
                getattr(pad, 'net_id', 0) or 0)))
        # Only adopt the clamp when it genuinely produces a SMALLER via than the
        # caller's -- a pad the caller's via already fits ('fits'), or a pad so
        # small the clamp can't shrink below the fab floor it's already at, leaves
        # the via unchanged and must not emit a misleading escalation warning.
        _warn_escalated_tap = False
        if cvs < via_size - 1e-9:
            fine_via_size, fine_via_drill = cvs, cvd
            if vrung > 0:
                _warn_escalated_tap = True
        via_config = replace(config, via_size=fine_via_size, via_drill=fine_via_drill)
        _fine_local_cache = _local_cache if _local_cache is not None else {}
        _fine_cfgs = list(fine_tap_configs(via_config, pad, pcb_data))
        _fine_search_r = min(max_search_radius, FINE_TAP_SEARCH_RADIUS)

        def _finalize_fine_ok(fine_config, result):
            if _warn_escalated_tap and result.via is not None:
                warn_fab_escalation(f"plane tap {pad.component_ref}.{pad.pad_number}")
            _shrunk_any = (
                fine_config.track_width < config.track_width - 1e-9
                or fine_config.clearance < config.clearance - 1e-9
                or fine_via_size < via_size - 1e-9
                or fine_via_drill < via_drill - 1e-9
            )
            result.params_label = 'fine' if _shrunk_any else 'fine grid'
            result.clearance_used = fine_config.clearance
            note_clearance_used(pcb_data, fine_config.clearance,
                                net_id=getattr(pad, 'net_id', None),
                                requested=config.clearance,
                                site='fine-pitch plane tap')
            return result

        # Wave 55 monotone tightest-rung fail-fast certificate:
        # All rungs in _fine_cfgs share identical (grid_step, track_width, via_size,
        # via_drill) and the exact same local window when _fine_search_r > 0, differing
        # ONLY by strictly decreasing clearance. If the tightest/most-permissive rung
        # (_fine_cfgs[-1]) returns a provably monotone sealed failure (no open via site
        # OR pad proven disconnected on layer 0 from all unbinned open via sites), no
        # looser rung can succeed (skipping m-1 redundant map builds + A* searches).
        # Otherwise, we still evaluate _fine_cfgs[:-1] in exact loosest-first order
        # and reuse _fine_cfgs[-1]'s cached TapResult if none of them succeed.
        _tight_res = None
        _tight_narrowed = ()
        _tight_fab_tier = ()
        _can_probe_tight = (
            len(_fine_cfgs) >= 2
            and _fine_search_r > 0.0
            and not pour_trace_only
            and distant_trace_radius <= 0.0
            and plane_oracle is None
            and corridor_ghosts is None
            and not pending_pads
            and shared_via_maps is None
            and not verbose
            # Codex HIGH #2: pairwise clearance moats activate when required_clr > base_clr,
            # so lowering clearance can introduce new obstacles (non-monotone).
            and not getattr(pcb_data, '_pairwise_clearances', None)
            and all(
                c.grid_step == _fine_cfgs[-1].grid_step
                and c.track_width == _fine_cfgs[-1].track_width
                and c.via_size == _fine_cfgs[-1].via_size
                and c.via_drill == _fine_cfgs[-1].via_drill
                and c.clearance >= _fine_cfgs[-1].clearance
                for c in _fine_cfgs[:-1]
            )
        )
        if _can_probe_tight:
            from fab_tiers import _LEDGER as _FT_LEDGER
            _probe_sealed = [False]
            _tight_cfg = _fine_cfgs[-1]
            _ft_n0 = len(_FT_LEDGER['narrowed'])
            _ft_t0 = len(_FT_LEDGER['fab_tier'])
            try:
                _tight_res = try_tap_pad(
                    pad, pad_layer, net_id, pcb_data, _tight_cfg,
                    _fine_search_r,
                    fine_via_size, fine_via_drill, same_net_pad_clearance,
                    pending_pads, extra_vias, extra_segments, verbose,
                    routing_clearance_cushion=True,
                    distant_trace_radius=distant_trace_radius, disable_reuse=disable_reuse,
                    shared_via_maps=shared_via_maps, pour_trace_only=pour_trace_only,
                    plane_oracle=plane_oracle, corridor_ghosts=corridor_ghosts,
                    ghost_exclude_ids=ghost_exclude_ids, plane_tap=plane_tap,
                    _spatial_idx=_ladder_sidx, _local_cache=_fine_local_cache, _cache_via_map=_cache_via_map,
                    _monotone_probe=_probe_sealed)
            finally:
                # Codex MEDIUM #5: transactionally isolate narrowing records emitted
                # during the speculative probe so discarded probes never double-count.
                _tight_narrowed = _FT_LEDGER['narrowed'][_ft_n0:]
                _tight_fab_tier = _FT_LEDGER['fab_tier'][_ft_t0:]
                del _FT_LEDGER['narrowed'][_ft_n0:]
                del _FT_LEDGER['fab_tier'][_ft_t0:]
            if not _tight_res.success and _probe_sealed[0]:
                if _tight_narrowed:
                    _FT_LEDGER['narrowed'].extend(_tight_narrowed)
                if _tight_fab_tier:
                    _FT_LEDGER['fab_tier'].extend(_tight_fab_tier)
                if _attempted_configs_out is not None:
                    _attempted_configs_out.extend(_fine_cfgs)
                return _tight_res

        _loop_cfgs = _fine_cfgs[:-1] if _tight_res is not None else _fine_cfgs
        for fine_config in _loop_cfgs:
            if _attempted_configs_out is not None:
                _attempted_configs_out.append(fine_config)
            result = try_tap_pad(
                pad, pad_layer, net_id, pcb_data, fine_config,
                _fine_search_r,
                fine_via_size, fine_via_drill, same_net_pad_clearance,
                pending_pads, extra_vias, extra_segments, verbose,
                routing_clearance_cushion=True,
                distant_trace_radius=distant_trace_radius, disable_reuse=disable_reuse,
                shared_via_maps=shared_via_maps, pour_trace_only=pour_trace_only,
                plane_oracle=plane_oracle, corridor_ghosts=corridor_ghosts,
                ghost_exclude_ids=ghost_exclude_ids, plane_tap=plane_tap,
                _spatial_idx=_ladder_sidx, _local_cache=_fine_local_cache, _cache_via_map=_cache_via_map)
            if result.success:
                return _finalize_fine_ok(fine_config, result)
            last_failure = result

        if _tight_res is not None:
            from fab_tiers import _LEDGER as _FT_LEDGER
            if _tight_narrowed:
                _FT_LEDGER['narrowed'].extend(_tight_narrowed)
            if _tight_fab_tier:
                _FT_LEDGER['fab_tier'].extend(_tight_fab_tier)
            _tight_cfg = _fine_cfgs[-1]
            if _attempted_configs_out is not None:
                _attempted_configs_out.append(_tight_cfg)
            if _tight_res.success:
                return _finalize_fine_ok(_tight_cfg, _tight_res)
            last_failure = _tight_res

    # Return the last failure so a rip-up caller sees its via_blocked /
    # blocked_cells diagnostics.
    return last_failure


def find_unconnected_plane_pads(
    pcb_data: PCBData,
    net_id: int,
    zone_layers: Set[str],
) -> List[Tuple[Pad, str]]:
    """Find pads of a plane net with no connection to the plane (issue #99).

    A pad is considered connected when any of these geometric conditions hold:
    - it is a through-hole pad (the zone fill connects it on the plane layer),
    - it sits on a zone layer (or '*.Cu'), so the fill reaches it directly,
    - existing same-net copper (segments/vias/through-hole pads, including
      vias landed inside the pad's own copper) gives it an electrical path
      to a zone layer.

    Zone-fill islands are NOT considered here - the island repair pass in
    repair_planes handles those.

    Returns list of (pad, pad_layer) for pads needing repair.
    """
    # A pad clearly outside the Edge.Cuts outline can never reach the plane and
    # a repair trace toward it (or between two off-board same-net pads) ships as
    # board-edge DRC (issue #291, framework_dock: 170 off-board GND segments) --
    # skip it instead of "repairing" it.
    from check_drc import make_off_board_test
    off_board = make_off_board_test(pcb_data.board_info)
    skipped_off_board = 0

    unconnected: List[Tuple[Pad, str]] = []
    for pad in pcb_data.pads_by_net.get(net_id, []):
        if off_board is not None and off_board(pad.global_x, pad.global_y):
            skipped_off_board += 1
            continue
        if pad.sense:
            continue    # #1279: a sense pad joins its net at the join pad only
        if pad_is_plated_through(pad):
            continue
        # #1046: the shared token expansion, so an F&B.Cu pad is seen.
        if any(zl in _expand_pad_layers(pad.layers, [zl]) for zl in zone_layers):
            continue
        pad_layer = None
        for layer in pad.layers:
            if layer.endswith('.Cu') and not layer.startswith('*'):
                pad_layer = layer
                break
        if pad_layer is None:
            continue
        if any(_smd_pad_reaches_layer(pad, zl, net_id, pcb_data)
               for zl in zone_layers):
            continue
        unconnected.append((pad, pad_layer))

    # Validator-parity second opinion: the geometric test above credits a pad
    # whose via merely REACHES a zone layer -- but a via landing in a pinched
    # fill island (the ottercast dogbone class: pour physically cannot thread
    # to the barrel) is NOT plane-connected, and the island repair pass's
    # coarse raster cannot see a 0.2mm ring either, so those balls shipped
    # open at fab with no repair attempted. The fill-component-aware
    # connectivity check (check_net_connectivity + plane_fill_model) grades
    # exactly like KiCad; any pad it reports disconnected joins the repair
    # list. Additive only -- it never removes a geometrically-found pad.
    try:
        from check_connected import check_net_connectivity
        _segs = [s for s in pcb_data.segments if s.net_id == net_id]
        _vias = [v for v in pcb_data.vias if v.net_id == net_id]
        _pads = pcb_data.pads_by_net.get(net_id, [])
        _zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
                  if z.net_id == net_id]
        if _zones:
            _res = check_net_connectivity(net_id, _segs, _vias, _pads, _zones,
                                          tolerance=0.02, pcb_data=pcb_data)
            # #513 item 8 (idempotency): the geometric walk above is exact-
            # endpoint / zone-LAYER-goal based, so it re-flags a pad whose
            # existing repair web reaches the plane through a T-junction or
            # through copper the walk cannot chain -- and each rerun then laid
            # ANOTHER identical repair web on an already-connected pad
            # (peaksat: 8 GND pads re-repaired per pass on a board the
            # authoritative grader calls fully connected). The fill-aware
            # grader is the SAME check that later declares the net complete:
            # a pad it does not report disconnected needs no repair. Prune.
            _dis_keys = {(round(_d[0], 3), round(_d[1], 3))
                         for _d in (_res.get('disconnected_pads') or [])}
            _keep = [(p, l) for (p, l) in unconnected
                     if (round(p.global_x, 3), round(p.global_y, 3))
                     in _dis_keys]
            _skipped = len(unconnected) - len(_keep)
            if _skipped:
                print(f"    {_skipped} geometrically-flagged pad(s) are "
                      f"already plane-connected per the fill-aware grader "
                      f"-- skipped (idempotent rerun, #513 item 8)")
            unconnected = _keep
            _have = {(round(p.global_x, 3), round(p.global_y, 3))
                     for p, _l in unconnected}
            for _dp in (_res.get('disconnected_pads') or []):
                # entries are (x, y, layer, component_ref) tuples
                _dx_, _dy_ = _dp[0], _dp[1]
                _key = (round(_dx_, 3), round(_dy_, 3))
                if _key in _have:
                    continue
                _pad = next((p for p in _pads
                             if abs(p.global_x - _dx_) < 1e-3
                             and abs(p.global_y - _dy_) < 1e-3), None)
                if _pad is None or pad_is_plated_through(_pad):
                    continue
                if off_board is not None and off_board(_pad.global_x, _pad.global_y):
                    continue
                _pl = next((l for l in _pad.layers
                            if l.endswith('.Cu') and not l.startswith('*')),
                           None)
                if _pl is None:
                    continue
                print(f"    fill-model: pad {_pad.component_ref}.{_pad.pad_number} "
                      f"reaches only a pinched fill island -- queued for repair")
                unconnected.append((_pad, _pl))
                _have.add(_key)
    except Exception as _e:
        print(f"    (fill-model pad check skipped: {_e})")
    if skipped_off_board:
        print(f"  Skipped {skipped_off_board} pad(s) OUTSIDE the board outline "
              f"(unreachable, no repair copper drawn, #291)")
    return unconnected

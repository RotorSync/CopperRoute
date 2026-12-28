"""Unified clearance, NPTH, pairwise-moat, and rule-area keepout legality core.

Single source of truth shared across obstacle_map, plane_obstacle_builder,
plane_region_connector, plane_pad_tap, and pcb_modification so copper clearance,
pairwise .kicad_dru moats, NPTH copper-to-hole floors, and native/user/net
rule-area keepouts never drift out of sync between engines (Wave 16 Track 16B).
"""
from __future__ import annotations

import math
from typing import Optional


def effective_pair_clearance(
    config,
    pcb_data,
    net_a: Optional[int],
    net_b: int,
    layer: Optional[str] = None,
    *,
    kind: str = 'layer',
    base: Optional[float] = None,
    pad=None,
    other_pad=None,
) -> float:
    """Single verdict clearance (mm) between net_a and net_b:
    netclasses + .kicad_dru layer/track/coupled rules + pairwise moats + pad override."""
    if config is None:
        c = float(base or 0.0)
    elif kind == 'stack':
        obs = config.obstacle_clearance(net_b) if base is None else max(float(base), config.obstacle_clearance(net_b))
        c = config.stack_clearance(obs)
        if net_a is not None and hasattr(config, 'pair_clearance'):
            c = max(c, config.pair_clearance(net_a, net_b, kind='stack'))
    elif kind == 'track':
        obs = config.obstacle_clearance(net_b) if base is None else max(float(base), config.obstacle_clearance(net_b))
        c_l = config.layer_clearance(layer, obs) if layer is not None else obs
        c = config.track_obstacle_clearance(net_b, c_l)
        if net_a is not None and hasattr(config, 'pair_clearance'):
            c = max(c, config.pair_clearance(net_a, net_b, layer, kind='track'))
    else:
        obs = config.obstacle_clearance(net_b) if base is None else max(float(base), config.obstacle_clearance(net_b))
        c = config.layer_clearance(layer, obs) if layer is not None else obs
        if net_a is not None and hasattr(config, 'pair_clearance'):
            c = max(c, config.pair_clearance(net_a, net_b, layer, kind='layer'))

    if pcb_data is not None and net_a is not None and getattr(pcb_data, '_pairwise_clearances', None):
        from pairwise_clearances import pair_min_clearance
        c = max(c, pair_min_clearance(pcb_data, net_a, net_b, None if kind == 'stack' else layer))

    if pad is not None:
        if config is not None and hasattr(config, 'pad_override_clearance'):
            c = config.pad_override_clearance(c, pad, other_pad)
        else:
            c = max(c, float(getattr(pad, 'local_clearance', 0.0) or 0.0))
            if other_pad is not None:
                c = max(c, float(getattr(other_pad, 'local_clearance', 0.0) or 0.0))
    return float(c)


def effective_npth_clearance(
    config,
    pcb_data,
    *,
    clearance: Optional[float] = None,
    floor_with_fab: bool = True,
    pad=None,
) -> float:
    """Single copper-to-NPTH-hole floor (mm):
    max(clearance, fab NPTH floor if enabled, resolve_hole_clearance, pad.local_clearance)."""
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from obstacle_map import resolve_hole_clearance

    c = float(clearance) if clearance is not None else float(getattr(config, 'clearance', 0.0) or 0.0)
    if floor_with_fab:
        c = max(c, float(NPTH_TO_TRACK_CLEARANCE))
    if pcb_data is not None and config is not None:
        c = max(c, float(resolve_hole_clearance(pcb_data, config) or 0.0))
    if pad is not None:
        c = max(c, float(getattr(pad, 'local_clearance', 0.0) or 0.0))
    return c


def segment_violates_pairwise_moats(
    pcb_data,
    net_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    layer: str,
    width: float,
    eps: float = 1e-4,
) -> bool:
    """True if segment (x1,y1)-(x2,y2) on `layer` violates any attached
    `pcb_data._pairwise_clearances` moat against foreign segments, vias, or pads.
    O(1) no-op when no pairwise moats exist on `pcb_data`."""
    moats = getattr(pcb_data, '_pairwise_clearances', None)
    if not moats or not net_id:
        return False
    # Collect opposing net -> required moat clearance on `layer`
    req_by_other = {}
    for m in moats:
        if layer not in m['layers']:
            continue
        ga, gb, clr = m['group_a'], m['group_b'], float(m['clearance'])
        if net_id in ga:
            for onid in gb:
                if onid != net_id and clr > req_by_other.get(onid, 0.0):
                    req_by_other[onid] = clr
        if net_id in gb:
            for onid in ga:
                if onid != net_id and clr > req_by_other.get(onid, 0.0):
                    req_by_other[onid] = clr
    if not req_by_other:
        return False

    from geometry_utils import point_to_segment_distance, segment_to_segment_distance
    from check_drc import segment_pad_gap

    hw = width * 0.5
    max_clr = max(req_by_other.values())
    bx0, bx1 = (x1, x2) if x1 <= x2 else (x2, x1)
    by0, by1 = (y1, y2) if y1 <= y2 else (y2, y1)

    for s in getattr(pcb_data, 'segments', None) or ():
        if s.layer != layer:
            continue
        mclr = req_by_other.get(s.net_id)
        if mclr is None:
            continue
        need = hw + (s.width or 0.0) * 0.5 + mclr
        if (max(s.start_x, s.end_x) < bx0 - need or min(s.start_x, s.end_x) > bx1 + need
                or max(s.start_y, s.end_y) < by0 - need or min(s.start_y, s.end_y) > by1 + need):
            continue
        if segment_to_segment_distance(x1, y1, x2, y2, s.start_x, s.start_y, s.end_x, s.end_y) < need - eps:
            return True

    for v in getattr(pcb_data, 'vias', None) or ():
        mclr = req_by_other.get(v.net_id)
        if mclr is None:
            continue
        need = hw + (v.size or 0.0) * 0.5 + mclr
        if v.x < bx0 - need or v.x > bx1 + need or v.y < by0 - need or v.y > by1 + need:
            continue
        if point_to_segment_distance(v.x, v.y, x1, y1, x2, y2) < need - eps:
            return True

    pbn = getattr(pcb_data, 'pads_by_net', None) or {}
    for onid, mclr in req_by_other.items():
        pads = pbn.get(onid)
        if not pads:
            continue
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            pls = getattr(p, 'layers', ()) or ()
            if '*.Cu' not in pls and layer not in pls and not (getattr(p, 'drill', 0.0) or 0.0):
                continue
            pr = max(getattr(p, 'size_x', 0.0) or 0.0, getattr(p, 'size_y', 0.0) or 0.0) * 0.75
            need = hw + mclr
            if (p.global_x + pr < bx0 - need or p.global_x - pr > bx1 + need
                    or p.global_y + pr < by0 - need or p.global_y - pr > by1 + need):
                continue
            if segment_pad_gap(x1, y1, x2, y2, p) < need - eps:
                return True
    return False


def _ko_layer_matches(klayers, layer: str) -> bool:
    if not klayers:
        return True
    if layer in klayers or "*.Cu" in klayers:
        return True
    if layer in ("F.Cu", "B.Cu") and ("F&B.Cu" in klayers or "F&B" in klayers):
        return True
    return False


def segment_violates_rule_area_keepouts(
    pcb_data,
    config,
    net_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    layer: str,
    width: float,
    eps: float = 1e-4,
) -> bool:
    """True if track segment (x1,y1)-(x2,y2) on `layer` enters or clears inside
    any native/mask routing keepout, user keepout_zone, or net-filtered keepout."""
    from check_connected import point_in_polygon
    from geometry_utils import segment_to_segment_distance
    from mask_artwork import routing_keepouts
    from net_keepouts import (
        binds as _nk_binds,
        _on_layer as _nk_on_layer,
        segment_violates_keep_in as _nk_keep_in,
    )

    hw = width * 0.5
    eff_clr = max(0.0, effective_pair_clearance(config, pcb_data, net_id, net_id, layer=layer))
    base_margin = hw + eff_clr
    bx0, bx1 = (x1, x2) if x1 <= x2 else (x2, x1)
    by0, by1 = (y1, y2) if y1 <= y2 else (y2, y1)
    mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5

    def _seg_hits_poly(poly, holes, margin):
        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        if max(xs) + margin < bx0 or min(xs) - margin > bx1 or max(ys) + margin < by0 or min(ys) - margin > by1:
            return False
        for px, py in ((x1, y1), (x2, y2), (mx, my)):
            if point_in_polygon(px, py, poly) and not any(point_in_polygon(px, py, h) for h in holes):
                return True
        for ring in [poly] + holes:
            n = len(ring)
            for i in range(n):
                rx1, ry1 = ring[i]
                rx2, ry2 = ring[(i + 1) % n]
                if segment_to_segment_distance(x1, y1, x2, y2, rx1, ry1, rx2, ry2) < margin - eps:
                    return True
        return False

    for ko in routing_keepouts(pcb_data):
        if isinstance(ko, dict):
            if ko.get("tracks_allowed", True):
                continue
            if not _ko_layer_matches(ko.get("layers"), layer):
                continue
            poly = ko.get("polygon")
            if not poly or len(poly) < 3:
                continue
            holes = [h for h in (ko.get("holes") or ()) if len(h) >= 3]
            _ko_clr = ko.get("clearance")
            margin = (hw + float(_ko_clr)) if _ko_clr is not None else base_margin
            if _seg_hits_poly(poly, holes, margin):
                return True
        else:
            if not getattr(ko, "no_tracks", True):
                continue
            if not _ko_layer_matches(getattr(ko, "layers", None), layer):
                continue
            poly = getattr(ko, "polygon", None) or (ko if isinstance(ko, (list, tuple)) else None)
            if poly and len(poly) >= 3 and _seg_hits_poly(poly, [], base_margin):
                return True

    if getattr(config, "keepout_enabled", False):
        for u_zone in getattr(pcb_data, "keepout_zones", None) or ():
            u_poly = getattr(u_zone, "points", None)
            if u_poly is None and isinstance(u_zone, (list, tuple)):
                u_poly = u_zone
            if u_poly and len(u_poly) >= 3 and _seg_hits_poly(u_poly, [], base_margin):
                return True

    _nks = getattr(pcb_data, "_net_keepouts", None) or ()
    if _nks and net_id:
        _nobj = (getattr(pcb_data, "nets", None) or {}).get(net_id)
        _nname = getattr(_nobj, "name", "") if _nobj is not None else ""
        for nko in _nks:
            if not _nk_binds(nko, _nname):
                continue
            if not _nk_on_layer(nko.get("layers"), layer):
                continue
            if nko.get("keep_in"):
                if _nk_keep_in(x1, y1, x2, y2, width, nko):
                    return True
                continue
            if nko.get("tracks_allowed", False):
                continue
            _ko_clr = nko.get("clearance")
            margin = (hw + float(_ko_clr)) if _ko_clr is not None else base_margin
            poly_list = nko.get("polygons")
            if poly_list:
                for poly, holes in poly_list:
                    if poly and len(poly) >= 3 and _seg_hits_poly(poly, [h for h in (holes or ()) if len(h) >= 3], margin):
                        return True
            else:
                poly = nko.get("polygon")
                if not poly or len(poly) < 3:
                    continue
                holes = [h for h in (nko.get("holes") or ()) if len(h) >= 3]
                if _seg_hits_poly(poly, holes, margin):
                    return True
    return False

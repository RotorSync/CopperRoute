"""return_via_stitcher.py -- Exact-clearance-gated post-route GND return-via stitcher.

Identifies uncovered signal layer-transition vias using `return_vias.ReturnViaModel`
and places DRC-safe, electrically connected GND/reference stitching vias nearby.

Safety guarantees:
  * Exact analytical clearance against all foreign segments, pads (SMD/PTH/NPTH/
    roundrect/oval/custom), vias, drill hole-to-hole spacing, board outline /
    cutouts / NPTH slots, native / net-filtered / user keepouts, and mechanical
    mounting-hole screw-head rings -- using per-layer pair clearances, foreign
    netclass rules, and clearance-aware scan windows (`_scan_window`).
  * Per-return-net via dimensions (`config.net_via(rnid)` + class/board floors)
    and per-layer tie-stub widths (`config.get_net_track_width(rnid, layer)`).
  * Transform-normalized board view used consistently for via checks, anchor
    selection, and tie-stub validation; accepted copper appended to live board.
  * Reference pour / net connectivity gate: never drops a floating / disconnected
    via! A candidate is accepted only if it connects directly to:
      1. A poured reference plane of its own ground domain (verified via
         `reference_plane.FillReader`, invalidated after cross-domain additions
         on split-ground boards so earlier stitches never stale-cache fills), OR
      2. An existing track segment of its own ground domain whose connected
         component reaches a real copper pad or pour of that domain, OR
      3. An exact-clearance-verified short leaf tie stub (<= 1.6 mm) to a
         connected copper anchor (segment/via/pad) of its own ground domain
         (when `allow_tie_stub=True`).
  * Purely additive: never deletes or mutates existing segments/vias (respects
    `keep_input_copper`).
  * Idempotent: re-calling skips any signal via already covered within `distance_mm`.
  * Gated on `KICAD_AUTO_RETURN_VIAS` (default ON '1'; set '0' to opt out).
"""
from __future__ import annotations

import math
import os
import uuid
from typing import Any, Dict, List, Optional, Set, Tuple

from kicad_parser import Segment, Via, pad_drill_capsule, pour_zones


_DEFAULT_DISTANCE_MM = 2.0
_SAFETY_MM = 0.025
_MAX_TIE_STUB_MM = 1.6


def auto_return_vias_enabled() -> bool:
    """True unless KICAD_AUTO_RETURN_VIAS explicitly disables stitching."""
    return (os.environ.get("KICAD_AUTO_RETURN_VIAS", "1").strip().lower()
            not in ("0", "false", "off", "no"))


def _rules_board_min(rules, key: str) -> float:
    if rules is None:
        return 0.0
    bm = getattr(rules, "board_min", None)
    if isinstance(bm, dict):
        v = bm.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return float(v)
    elif callable(bm):
        try:
            v = bm(key)
            if isinstance(v, (int, float)) and v > 0:
                return float(v)
        except Exception:
            pass
    v = getattr(rules, key, None)
    if isinstance(v, (int, float)) and v > 0:
        return float(v)
    return 0.0


def _board_safe_via_dims(pcb_data, config,
                         rnid: Optional[int],
                         via_size: Optional[float],
                         via_drill: Optional[float]) -> Tuple[float, float]:
    """Compute DRC-safe (via_size, via_drill) for `rnid`: uses per-net via sizing
    when configured (even when smaller than the global default), floored strictly
    against board/rule minimums."""
    base_vs = float(getattr(config, "via_size", 0.6) or 0.6)
    base_vd = float(getattr(config, "via_drill", 0.3) or 0.3)

    rules = getattr(config, "rules", None)
    binfo = getattr(pcb_data, "board_info", None)

    net_vs = None
    net_vd = None
    if rnid is not None and hasattr(config, "net_via") and rnid in (getattr(config, "net_via_sizes", None) or {}):
        try:
            nv = config.net_via(rnid)
            if nv is not None and len(nv) >= 2:
                if nv[0] and nv[0] > 0:
                    net_vs = float(nv[0])
                if nv[1] and nv[1] > 0:
                    net_vd = float(nv[1])
        except Exception:
            pass
    if rnid is not None and rules is not None and hasattr(rules, "class_value"):
        try:
            if net_vs is None:
                cv_d = rules.class_value(rnid, "via_diameter")
                if isinstance(cv_d, (int, float)) and cv_d > 0:
                    net_vs = float(cv_d)
            if net_vd is None:
                cv_h = rules.class_value(rnid, "via_drill")
                if isinstance(cv_h, (int, float)) and cv_h > 0:
                    net_vd = float(cv_h)
        except Exception:
            pass

    v_size = float(via_size) if via_size is not None else (net_vs if net_vs is not None else base_vs)
    v_drill = float(via_drill) if via_drill is not None else (net_vd if net_vd is not None else base_vd)

    min_vd = max(_rules_board_min(rules, "min_via_diameter"),
                 _rules_board_min(binfo, "via_min_size"))
    min_vh = max(_rules_board_min(rules, "min_via_drill"),
                 _rules_board_min(rules, "min_through_hole_diameter"),
                 _rules_board_min(binfo, "via_min_drill"))
    min_ann = max(_rules_board_min(rules, "min_via_annular_width"),
                  _rules_board_min(binfo, "via_min_annulus"))
    if rnid is not None and hasattr(config, "rule_floors"):
        try:
            rf = config.rule_floors(rnid) or {}
            if rf.get("via_diameter", 0.0) > 0:
                min_vd = max(min_vd, float(rf["via_diameter"]))
            if rf.get("via_drill", 0.0) > 0:
                min_vh = max(min_vh, float(rf["via_drill"]))
            if rf.get("annular", 0.0) > 0:
                min_ann = max(min_ann, float(rf["annular"]))
        except Exception:
            pass

    if min_vh > 0:
        v_drill = max(v_drill, min_vh)
    if min_vd > 0:
        v_size = max(v_size, min_vd)
    if min_ann > 0:
        v_size = max(v_size, v_drill + 2.0 * min_ann)
    else:
        v_size = max(v_size, v_drill + 0.10)
    return round(v_size, 4), round(v_drill, 4)


def _board_min_track_width(pcb_data, config,
                           net_id: Optional[int] = None,
                           layer: Optional[str] = None) -> float:
    """Resolve tie-stub track width for `(net_id, layer)`, preserving narrower
    per-net/per-layer widths while honoring board `min_track_width`."""
    w = float(getattr(config, "track_width", 0.2) or 0.2)
    rules = getattr(config, "rules", None)
    net_w = None
    if net_id is not None and hasattr(config, "get_net_track_width"):
        try:
            tw = config.get_net_track_width(net_id, layer if layer is not None else "")
            if isinstance(tw, (int, float)) and tw > 0:
                net_w = float(tw)
        except TypeError:
            try:
                tw = config.get_net_track_width(net_id)
                if isinstance(tw, (int, float)) and tw > 0:
                    net_w = float(tw)
            except Exception:
                pass
        except Exception:
            pass
    if net_w is None and net_id is not None and rules is not None and hasattr(rules, "class_value"):
        try:
            cv = rules.class_value(net_id, "track_width")
            if isinstance(cv, (int, float)) and cv > 0:
                net_w = float(cv)
        except Exception:
            pass
    if net_w is not None:
        w = net_w
    board_min_w = _rules_board_min(rules, "min_track_width")
    if net_id is not None and hasattr(config, "rule_floors"):
        try:
            rf = config.rule_floors(net_id, layer) or {}
            if rf.get("track_width", 0.0) > 0:
                board_min_w = max(board_min_w, float(rf["track_width"]))
        except Exception:
            pass
    if board_min_w > 0:
        w = max(w, board_min_w)
    return round(w, 4)


def _point_to_seg_closest(px: float, py: float,
                          x1: float, y1: float,
                          x2: float, y2: float) -> Tuple[float, float, float]:
    """Return (dist, closest_x, closest_y) from (px, py) to segment (x1, y1)-(x2, y2)."""
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 1e-18:
        return math.hypot(px - x1, py - y1), x1, y1
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    cx = x1 + t * dx
    cy = y1 + t * dy
    return math.hypot(px - cx, py - cy), cx, cy


def _point_to_capsule_dist(px: float, py: float,
                           p1: Tuple[float, float],
                           p2: Tuple[float, float],
                           rad: float) -> float:
    d, _, _ = _point_to_seg_closest(px, py, p1[0], p1[1], p2[0], p2[1])
    return d - rad


def _snap_mm(val: float, step: float = 0.05) -> float:
    return round(round(val / step) * step, 4)


def _keepout_forbids_via_at(pcb_data, config, net_id: int,
                            vx: float, vy: float,
                            req_margin: float) -> bool:
    """True if (vx, vy) violates any board/net/user keepout that forbids vias."""
    from check_connected import point_in_polygon
    from geometry_utils import point_to_segment_distance
    from net_keepouts import binds as _nk_binds

    binfo = getattr(pcb_data, "board_info", None)
    net_obj = getattr(pcb_data, "nets", {}).get(net_id)
    net_name = getattr(net_obj, "name", "") if net_obj is not None else ""

    ko_entries = []
    for ko in (getattr(binfo, "keepouts", None) or ()):
        if ko.get("vias_allowed", True):
            continue
        poly = ko.get("polygon") or ()
        if len(poly) >= 3:
            holes = [h for h in (ko.get("holes") or ()) if len(h) >= 3]
            ko_entries.append((poly, holes, None))
    for ko in (getattr(pcb_data, "_net_keepouts", None) or ()):
        if ko.get("vias_allowed", True):
            continue
        poly = ko.get("polygon") or ()
        if len(poly) >= 3:
            holes = [h for h in (ko.get("holes") or ()) if len(h) >= 3]
            ko_entries.append((poly, holes, ko))
    if getattr(config, "keepout_enabled", False):
        for kz in (getattr(pcb_data, "keepout_zones", None) or ()):
            if not getattr(kz, "no_vias", True):
                continue
            poly = getattr(kz, "polygon", None) or getattr(kz, "points", None) or ()
            if len(poly) >= 3:
                holes = [h for h in (getattr(kz, "holes", None) or ()) if len(h) >= 3]
                ko_entries.append((poly, holes, None))

    for poly, holes, nko in ko_entries:
        if nko is not None and not (net_name and _nk_binds(nko, net_name)):
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        if (vx < min(xs) - req_margin or vx > max(xs) + req_margin
                or vy < min(ys) - req_margin or vy > max(ys) + req_margin):
            continue
        if point_in_polygon(vx, vy, poly) and not any(point_in_polygon(vx, vy, h) for h in holes):
            return True
        for ring in [poly] + holes:
            n = len(ring)
            for i in range(n):
                x1, y1 = ring[i]
                x2, y2 = ring[(i + 1) % n]
                if point_to_segment_distance(vx, vy, x1, y1, x2, y2) < req_margin:
                    return True
    return False


def _pour_connected_at(reader, pour_layers_for_net: List[str],
                       return_net_id: int,
                       return_net_name: str,
                       vx: float, vy: float, r_cu: float) -> bool:
    """True if KiCad's fill model (`FillReader`) confirms poured copper of
    `return_net_id` (`return_net_name`) covers `(vx, vy)` and its copper ring on >= 1 layer."""
    if reader is None or not pour_layers_for_net:
        return False
    accepted = {return_net_id}
    if return_net_name:
        accepted.add(return_net_name)
    xs = [vx, vx + r_cu, vx - r_cu, vx, vx]
    ys = [vy, vy, vy, vy + r_cu, vy - r_cu]
    for layer in pour_layers_for_net:
        try:
            vals = reader.nets_at(layer, xs, ys)
        except Exception:
            continue
        if vals and vals[0] in accepted and sum(1 for v in vals[1:] if v in accepted) >= 3:
            return True
    return False


def _connected_anchor_sets(norm_pcb, rnid: int, layers: List[str],
                           pour_layers: List[str],
                           fill_reader=None,
                           rnid_name: str = "") -> Tuple[Set[int], Set[int], List]:
    """Return `(connected_seg_ids, connected_via_ids, real_pads)` for `rnid`.

    Only segments and vias whose electrical component reaches at least one real
    copper pad of `rnid` (or poured copper of `rnid`) qualify as return anchors.
    Prevents anchoring a return via onto an isolated floating GND segment/via!
    """
    from check_drc import pad_copper_layers, point_to_pad_distance

    layer_set = set(layers)
    real_pads = []
    for pad in (norm_pcb.pads_by_net.get(rnid, []) or ()):
        if getattr(pad, "pad_type", "") == "np_thru_hole":
            continue
        pl = [l for l in pad_copper_layers(pad, layers) if l in layer_set]
        if pl:
            real_pads.append((pad, set(pl)))

    segs = [s for s in norm_pcb.segments
            if s.net_id == rnid and not getattr(s, "graphic", False) and s.layer in layer_set]
    vias = [v for v in norm_pcb.vias if v.net_id == rnid]

    if not real_pads and not pour_layers:
        return set(), set(), []

    # Build lightweight union-find / BFS over (segments, vias) seeded by pads & pours
    n_s = len(segs)
    n_v = len(vias)
    visited_s = [False] * n_s
    visited_v = [False] * n_v
    queue: List[Tuple[str, int]] = []

    def _via_span_layers(via) -> Set[str]:
        vls = [l for l in (getattr(via, "layers", None) or ()) if l in layer_set]
        if len(vls) < 2:
            return set(layers)
        i0 = layers.index(vls[0])
        i1 = layers.index(vls[-1])
        lo, hi = (i0, i1) if i0 <= i1 else (i1, i0)
        return set(layers[lo:hi + 1])

    via_layers = [_via_span_layers(v) for v in vias]
    tol = 1e-4  # exact physical contact (0.1 um), never bridge gapped copper!

    # Seed segments & vias touching any real pad (on a SHARED copper layer!)
    for pad, pl_set in real_pads:
        pr = math.hypot(float(getattr(pad, "size_x", 0.0) or 0.0) / 2.0,
                        float(getattr(pad, "size_y", 0.0) or 0.0) / 2.0) + 0.05
        for i, s in enumerate(segs):
            if visited_s[i] or s.layer not in pl_set:
                continue
            d, cx, cy = _point_to_seg_closest(pad.global_x, pad.global_y,
                                              s.start_x, s.start_y, s.end_x, s.end_y)
            if d <= pr + (s.width or 0.0) / 2.0 + tol:
                if point_to_pad_distance(cx, cy, pad) <= (s.width or 0.0) / 2.0 + tol:
                    visited_s[i] = True
                    queue.append(("s", i))
        for j, v in enumerate(vias):
            if visited_v[j] or not (via_layers[j] & pl_set):
                continue
            if point_to_pad_distance(v.x, v.y, pad) <= v.size / 2.0 + tol:
                visited_v[j] = True
                queue.append(("v", j))

    # Seed segments & vias touching a pour zone of rnid (respecting via layer span!)
    if pour_layers and fill_reader is not None:
        accepted = {rnid}
        if rnid_name:
            accepted.add(rnid_name)
        for pl in pour_layers:
            for i, s in enumerate(segs):
                if visited_s[i] or s.layer != pl:
                    continue
                try:
                    vals = fill_reader.nets_at(pl, [s.start_x, s.end_x], [s.start_y, s.end_y])
                    if any(val in accepted for val in vals):
                        visited_s[i] = True
                        queue.append(("s", i))
                except Exception:
                    pass
            for j, v in enumerate(vias):
                if visited_v[j] or pl not in via_layers[j]:
                    continue
                try:
                    vals = fill_reader.nets_at(pl, [v.x], [v.y])
                    if vals and vals[0] in accepted:
                        visited_v[j] = True
                        queue.append(("v", j))
                except Exception:
                    pass

    # BFS propagation through physically touching segments & vias on shared layers
    while queue:
        kind, idx = queue.pop()
        if kind == "s":
            sa = segs[idx]
            haw = (sa.width or 0.0) / 2.0
            for i, sb in enumerate(segs):
                if visited_s[i] or sb.layer != sa.layer:
                    continue
                req = haw + (sb.width or 0.0) / 2.0 + tol
                if (min(sa.start_x, sa.end_x) > max(sb.start_x, sb.end_x) + req
                        or max(sa.start_x, sa.end_x) < min(sb.start_x, sb.end_x) - req
                        or min(sa.start_y, sa.end_y) > max(sb.start_y, sb.end_y) + req
                        or max(sa.start_y, sa.end_y) < min(sb.start_y, sb.end_y) - req):
                    continue
                from geometry_utils import segments_intersect as _si_conn
                d1, _, _ = _point_to_seg_closest(sa.start_x, sa.start_y, sb.start_x, sb.start_y, sb.end_x, sb.end_y)
                d2, _, _ = _point_to_seg_closest(sa.end_x, sa.end_y, sb.start_x, sb.start_y, sb.end_x, sb.end_y)
                d3, _, _ = _point_to_seg_closest(sb.start_x, sb.start_y, sa.start_x, sa.start_y, sa.end_x, sa.end_y)
                d4, _, _ = _point_to_seg_closest(sb.end_x, sb.end_y, sa.start_x, sa.start_y, sa.end_x, sa.end_y)
                if min(d1, d2, d3, d4) <= req or _si_conn(sa.start_x, sa.start_y, sa.end_x, sa.end_y, sb.start_x, sb.start_y, sb.end_x, sb.end_y):
                    visited_s[i] = True
                    queue.append(("s", i))
            for j, v in enumerate(vias):
                if visited_v[j] or sa.layer not in via_layers[j]:
                    continue
                d, _, _ = _point_to_seg_closest(v.x, v.y, sa.start_x, sa.start_y, sa.end_x, sa.end_y)
                if d <= v.size / 2.0 + haw + tol:
                    visited_v[j] = True
                    queue.append(("v", j))
        else:
            va = vias[idx]
            va_ls = via_layers[idx]
            for i, sb in enumerate(segs):
                if visited_s[i] or sb.layer not in va_ls:
                    continue
                d, _, _ = _point_to_seg_closest(va.x, va.y, sb.start_x, sb.start_y, sb.end_x, sb.end_y)
                if d <= va.size / 2.0 + (sb.width or 0.0) / 2.0 + tol:
                    visited_s[i] = True
                    queue.append(("s", i))
            for j, vb in enumerate(vias):
                if visited_v[j] or not (va_ls & via_layers[j]):
                    continue
                if math.hypot(va.x - vb.x, va.y - vb.y) <= (va.size + vb.size) / 2.0 + tol:
                    visited_v[j] = True
                    queue.append(("v", j))

    conn_s = {id(segs[i]) for i in range(n_s) if visited_s[i]}
    conn_v = {id(vias[j]) for j in range(n_v) if visited_v[j]}
    return conn_s, conn_v, real_pads


def _nearest_gnd_anchor(norm_pcb, return_net_id: int,
                        vx: float, vy: float,
                        layers: List[str],
                        max_dist: float,
                        conn_seg_ids: Set[int],
                        conn_via_ids: Set[int],
                        real_pads: List) -> Optional[Tuple[float, float, str, float]]:
    """Find nearest electrically connected copper point of `return_net_id` within `max_dist` mm."""
    layer_set = set(layers)
    best = None  # (dist, ax, ay, layer)
    # 1. Connected segments of return_net_id
    for s in norm_pcb.segments:
        if s.net_id != return_net_id or id(s) not in conn_seg_ids or s.layer not in layer_set:
            continue
        if (min(s.start_x, s.end_x) > vx + max_dist or max(s.start_x, s.end_x) < vx - max_dist
                or min(s.start_y, s.end_y) > vy + max_dist or max(s.start_y, s.end_y) < vy - max_dist):
            continue
        d, cx, cy = _point_to_seg_closest(vx, vy, s.start_x, s.start_y, s.end_x, s.end_y)
        if d <= max_dist and (best is None or d < best[0]):
            best = (d, cx, cy, s.layer)

    # 2. Connected vias of return_net_id (respect actual blind/buried layer span!)
    all_cu = list(getattr(getattr(norm_pcb, "board_info", None), "copper_layers", None) or layers)
    for v in norm_pcb.vias:
        if v.net_id != return_net_id or id(v) not in conn_via_ids:
            continue
        d = math.hypot(v.x - vx, v.y - vy)
        if d <= max_dist and (best is None or d < best[0]):
            raw_vls = [l for l in (getattr(v, "layers", None) or ()) if l in all_cu]
            if len(raw_vls) >= 2:
                i0, i1 = all_cu.index(raw_vls[0]), all_cu.index(raw_vls[-1])
                lo, hi = (i0, i1) if i0 <= i1 else (i1, i0)
                span_ls = all_cu[lo:hi + 1]
            else:
                span_ls = list(all_cu)
            v_layers = [l for l in span_ls if l in layer_set]
            if not v_layers:
                continue
            best = (d, v.x, v.y, v_layers[-1])

    # 3. Real copper pads (SMD or PTH) of return_net_id (transform-normalized!)
    for pad, pl_set in real_pads:
        d = math.hypot(pad.global_x - vx, pad.global_y - vy)
        if d <= max_dist and (best is None or d < best[0]):
            pl = [l for l in layers if l in pl_set]
            if pl:
                best = (d, pad.global_x, pad.global_y, pl[-1])

    if best is None:
        return None
    return best[1], best[2], best[3], best[0]


def _tie_stub_creates_cycle_or_crossing(norm_pcb, return_net_id: int,
                                        vx: float, vy: float,
                                        ax: float, ay: float,
                                        layer: str) -> bool:
    """True if segment (vx, vy)-(ax, ay) intersects/touches another same-net
    segment on `layer` away from the anchor `(ax, ay)` (which could form a cycle)."""
    from geometry_utils import segments_intersect, point_to_segment_distance
    for s in norm_pcb.segments:
        if s.net_id != return_net_id or s.layer != layer or getattr(s, "graphic", False):
            continue
        if point_to_segment_distance(ax, ay, s.start_x, s.start_y, s.end_x, s.end_y) <= 0.02:
            continue
        if segments_intersect(vx, vy, ax, ay, s.start_x, s.start_y, s.end_x, s.end_y):
            return True
    return False


def stitch_return_vias(
    pcb_data,
    config,
    results=None,
    *,
    gnd_net_name: Optional[str] = None,
    distance_mm: Optional[float] = None,
    via_size: Optional[float] = None,
    via_drill: Optional[float] = None,
    respect_keep_input_copper: bool = True,
    allow_tie_stub: bool = True,
    poured_only: bool = False,
    enabled: Optional[bool] = None,
    verbose: bool = False,
    time_budget_s: Optional[float] = 15.0,
) -> Dict[str, Any]:
    """Place exact-clearance-gated GND return stitching vias near uncovered signal vias."""
    _ = respect_keep_input_copper  # stitcher is strictly additive; never mutates existing copper
    if enabled is None:
        enabled = auto_return_vias_enabled()
    if not enabled or pcb_data is None or config is None:
        return {
            "placed": 0, "skipped": 0,
            "uncovered_before": 0, "uncovered_after": 0,
            "vias": [], "segments": [],
        }

    dist_max = float(distance_mm if distance_mm is not None else _DEFAULT_DISTANCE_MM)
    if not math.isfinite(dist_max) or dist_max <= 0.0:
        raise ValueError("distance_mm must be a finite positive number")

    from dataclasses import replace as _dc_replace
    from return_vias import ReturnViaModel
    from mounting_holes import (
        mounting_holes as _find_mh,
        reach as _mh_reach,
        _normalized_pcb_for_transforms,
    )
    from check_drc import (
        board_edge_geometry,
        _point_on_board,
        _segment_to_rings_distance,
        npth_slot_capsules,
        segment_to_npth_slots_distance,
        point_to_pad_distance,
        pad_copper_layers,
    )
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from obstacle_map import resolve_hole_clearance
    from single_ended_routing import (
        _pair_floor,
        _scan_window,
        _seg_foreign_seg_dist,
        _exact_seg_clear_pro,
    )

    norm_pcb = _normalized_pcb_for_transforms(pcb_data)
    model = ReturnViaModel(norm_pcb, gnd_net_name=gnd_net_name)
    if not model.found:
        return {
            "placed": 0, "skipped": 0,
            "uncovered_before": 0, "uncovered_after": 0,
            "vias": [], "segments": [],
        }

    sig_vias = model.signal_vias()
    if not sig_vias:
        return {
            "placed": 0, "skipped": 0,
            "uncovered_before": 0, "uncovered_after": 0,
            "vias": [], "segments": [],
        }

    uncovered_vias = [v for v in sig_vias if model.nearest_return(v) > dist_max]
    uncovered_before = len(uncovered_vias)
    if uncovered_before == 0:
        return {
            "placed": 0, "skipped": 0,
            "uncovered_before": 0, "uncovered_after": 0,
            "vias": [], "segments": [],
        }

    copper_layers = list(
        getattr(getattr(norm_pcb, "board_info", None), "copper_layers", None)
        or getattr(config, "layers", None)
        or ["F.Cu", "B.Cu"]
    )
    if len(copper_layers) < 2:
        return {
            "placed": 0, "skipped": uncovered_before,
            "uncovered_before": uncovered_before, "uncovered_after": uncovered_before,
            "vias": [], "segments": [],
        }
    via_layer_pair = [copper_layers[0], copper_layers[-1]]

    # Pour zones by return net ID + invalidatable FillReader (handles split-ground boards!)
    pours_by_net: Dict[int, List[str]] = {}
    for z in pour_zones(getattr(norm_pcb, "zones", None)):
        if z.net_id and z.layer in copper_layers:
            pours_by_net.setdefault(z.net_id, [])
            if z.layer not in pours_by_net[z.net_id]:
                pours_by_net[z.net_id].append(z.layer)

    fill_reader_box = [None]
    multi_domain = len(model.ground_ids) > 1

    def _get_fill_reader():
        if not pours_by_net:
            return None
        if fill_reader_box[0] is None:
            try:
                from reference_plane import FillReader
                if hasattr(norm_pcb, "_plane_fill_models"):
                    norm_pcb._plane_fill_models = {}
                fill_reader_box[0] = FillReader(norm_pcb)
            except Exception:
                fill_reader_box[0] = None
        return fill_reader_box[0]

    def _invalidate_fill_reader():
        fill_reader_box[0] = None
        if hasattr(norm_pcb, "_plane_fill_models"):
            try:
                norm_pcb._plane_fill_models = {}
            except Exception:
                pass

    binfo = getattr(norm_pcb, "board_info", None)
    edge_rings, outer_poly, cutouts = board_edge_geometry(binfo)
    board_bounds = getattr(binfo, "board_bounds", None)
    slots = npth_slot_capsules(norm_pcb)
    m_holes = _find_mh(norm_pcb)
    rules_obj = getattr(config, "rules", None)
    h2h_base = float(getattr(config, "hole_to_hole_clearance", 0.0) or 0.0)
    r_h2h = _rules_board_min(rules_obj, "min_hole_to_hole")
    if r_h2h > 0:
        h2h_base = max(h2h_base, r_h2h)
    h2h_clr = max(h2h_base, 0.20)
    npth_hole_clr = max(
        float(getattr(config, "clearance", 0.2) or 0.2),
        float(NPTH_TO_TRACK_CLEARANCE),
        float(resolve_hole_clearance(norm_pcb, config)),
    )

    # Merge config.net_clearances with board netclass clearances from config.rules
    eff_net_clearances: Dict[int, float] = dict(getattr(config, "net_clearances", None) or {})
    board_min_clr = _rules_board_min(rules_obj, "min_clearance")
    if rules_obj is not None and hasattr(rules_obj, "class_value"):
        for _nid_c in (getattr(norm_pcb, "nets", None) or {}):
            try:
                _cv = rules_obj.class_value(_nid_c, "clearance")
                if isinstance(_cv, (int, float)) and _cv > 0:
                    eff_net_clearances[_nid_c] = max(float(_cv), eff_net_clearances.get(_nid_c, 0.0))
            except Exception:
                pass
    eff_base_clr = max(float(getattr(config, "clearance", 0.2) or 0.2), board_min_clr)
    eff_cfg = _dc_replace(
        config,
        clearance=eff_base_clr,
        net_clearances=eff_net_clearances,
    )

    # Pre-extract all pads and drilled pad capsules from transform-normalized PCB
    all_pads_info = []
    for _nid, _plist in (norm_pcb.pads_by_net or {}).items():
        for pad in _plist:
            pl = pad_copper_layers(pad, copper_layers)
            is_npth = getattr(pad, "pad_type", "") == "np_thru_hole"
            drill_val = float(getattr(pad, "drill", 0.0) or 0.0)
            cap = pad_drill_capsule(pad) if drill_val > 0 else None
            # Actual copper + drill half-extent (handles rotated/offset/polygon pads conservatively)
            hx = getattr(pad, "hole_x", None)
            hy = getattr(pad, "hole_y", None)
            hole_off = math.hypot((hx - pad.global_x) if hx is not None else 0.0,
                                  (hy - pad.global_y) if hy is not None else 0.0)
            poly_r = 0.0
            for poly in (getattr(pad, "polygons", None) or ()):
                for pt in poly:
                    poly_r = max(poly_r, math.hypot(pt[0] - pad.global_x, pt[1] - pad.global_y))
            pr = max(
                math.hypot(float(getattr(pad, "size_x", 0.0) or 0.0) / 2.0,
                           float(getattr(pad, "size_y", 0.0) or 0.0) / 2.0),
                drill_val / 2.0 + hole_off,
                poly_r,
            )
            local_clr = float(getattr(pad, "local_clearance", 0.0) or 0.0)
            all_pads_info.append((pad, pad.net_id, pl, is_npth, cap, pr, local_clr))

    return_pts: Dict[int, List[Tuple[float, float]]] = {
        nid: list(pts) for nid, pts in model.existing_by_net.items()
    }
    all_vias = list(pcb_data.vias)

    # Per-rnid cached via dimensions & anchor connectivity sets
    via_dims_cache: Dict[int, Tuple[float, float]] = {}
    anchor_cache: Dict[int, Tuple[Set[int], Set[int], List]] = {}

    def _dims_for(rnid: int) -> Tuple[float, float]:
        if rnid not in via_dims_cache:
            via_dims_cache[rnid] = _board_safe_via_dims(norm_pcb, eff_cfg, rnid, via_size, via_drill)
        return via_dims_cache[rnid]

    def _anchors_for(rnid: int) -> Tuple[Set[int], Set[int], List]:
        if rnid not in anchor_cache:
            nobj = getattr(norm_pcb, "nets", {}).get(rnid)
            nname = getattr(nobj, "name", "") if nobj is not None else ""
            anchor_cache[rnid] = _connected_anchor_sets(
                norm_pcb, rnid, copper_layers, pours_by_net.get(rnid, []),
                fill_reader=_get_fill_reader() if pours_by_net.get(rnid) else None,
                rnid_name=nname,
            )
        return anchor_cache[rnid]

    _pair_clr_cache: Dict[Tuple[int, int, Optional[str]], float] = {}
    _pair_clr_all_layers_cache: Dict[Tuple[int, int], float] = {}
    _pad_pclr_cache: Dict[Tuple[int, int], float] = {}

    def _pair_clearance_for(rnid: int, other_nid: int, layer: Optional[str] = None) -> float:
        ck = (rnid, other_nid, layer)
        cached = _pair_clr_cache.get(ck)
        if cached is not None:
            return cached
        base_clr, ncl = _pair_floor(eff_cfg, rnid, layer)
        other_c = ncl.get(other_nid, base_clr) if ncl else base_clr
        c = max(base_clr, other_c)
        if hasattr(eff_cfg, "pair_clearance"):
            try:
                pc = eff_cfg.pair_clearance(rnid, other_nid, layer=layer)
                if isinstance(pc, (int, float)) and pc > c:
                    c = float(pc)
            except TypeError:
                try:
                    pc = eff_cfg.pair_clearance(rnid, other_nid)
                    if isinstance(pc, (int, float)) and pc > c:
                        c = float(pc)
                except Exception:
                    pass
            except Exception:
                pass
        _pair_clr_cache[ck] = c
        return c

    def _pair_clearance_all_layers(rnid: int, other_nid: int) -> float:
        ck = (rnid, other_nid)
        cached = _pair_clr_all_layers_cache.get(ck)
        if cached is not None:
            return cached
        c = max(_pair_clearance_for(rnid, other_nid, L) for L in copper_layers)
        _pair_clr_all_layers_cache[ck] = c
        return c

    # Routable layers for tie stubs (respects negative forbidden layer_costs!)
    _cfg_layers = list(getattr(eff_cfg, "layers", None) or copper_layers)
    _cfg_lcosts = eff_cfg.get_layer_costs() if hasattr(eff_cfg, "get_layer_costs") else [1000] * len(_cfg_layers)
    tie_layers = [
        l for i, l in enumerate(_cfg_layers)
        if l in copper_layers and (i >= len(_cfg_lcosts) or _cfg_lcosts[i] >= 0)
    ]

    # Pre-index config.pour_barriers (protected foreign fill islands, #1260)
    pour_barriers = list(getattr(eff_cfg, "pour_barriers", None) or ())
    _name_to_nid = {n.name: nid for nid, n in (getattr(norm_pcb, "nets", None) or {}).items() if getattr(n, "name", None)}

    def _pour_barrier_hit_point(px: float, py: float, rnid: int, radius: float,
                                only_layer: Optional[str] = None) -> bool:
        from check_connected import point_in_polygon as _pip_pb
        from geometry_utils import point_to_segment_distance as _p2s_pb
        for b in pour_barriers:
            blayer = b.get("layer")
            if only_layer is not None and blayer != only_layer:
                continue
            if blayer not in copper_layers:
                continue
            bnid = _name_to_nid.get(b.get("net"))
            if bnid is not None and bnid == rnid:
                continue
            polys = list(b.get("polygons") or ())
            if not polys and b.get("polygon"):
                polys = [b.get("polygon")]
            if not polys:
                continue
            holes = [h for h in (b.get("holes") or ()) if len(h) >= 3]
            pclr = _pair_clearance_for(rnid, bnid, blayer) if bnid is not None else eff_base_clr
            req = max(pclr, float(b.get("clearance") or 0.0)) + radius + _SAFETY_MM
            for poly in polys:
                if len(poly) < 3:
                    continue
                xs = [pt[0] for pt in poly]
                ys = [pt[1] for pt in poly]
                if px < min(xs) - req or px > max(xs) + req or py < min(ys) - req or py > max(ys) + req:
                    continue
                if _pip_pb(px, py, poly) and not any(_pip_pb(px, py, h) for h in holes):
                    return True
                for ring in [poly] + holes:
                    n_r = len(ring)
                    for k_r in range(n_r):
                        x1, y1 = ring[k_r]
                        x2, y2 = ring[(k_r + 1) % n_r]
                        if _p2s_pb(px, py, x1, y1, x2, y2) < req:
                            return True
        return False

    def _pour_barrier_hit_seg(x1: float, y1: float, x2: float, y2: float,
                              layer: str, rnid: int, half_w: float) -> bool:
        if not pour_barriers:
            return False
        seg_l = math.hypot(x2 - x1, y2 - y1)
        n_s = max(2, int(math.ceil(seg_l / 0.15)))
        for k in range(n_s + 1):
            t = k / n_s
            if _pour_barrier_hit_point(x1 + t * (x2 - x1), y1 + t * (y2 - y1),
                                       rnid, half_w, only_layer=layer):
                return True
        return False

    def _via_candidate_clear(vx: float, vy: float, rnid: int,
                             r_cu: float, r_drill: float) -> bool:
        base_clr, _ = _pair_floor(eff_cfg, rnid, None)
        tcl = getattr(eff_cfg, "track_clearances", None) or None

        # 1. Board outline / cutouts / NPTH slots
        edge_clr = max(
            base_clr,
            float(getattr(eff_cfg, "board_edge_clearance", 0.0) or 0.0),
            _rules_board_min(rules_obj, "min_copper_edge_clearance"),
        )
        edge_req = edge_clr + r_cu + _SAFETY_MM
        if outer_poly:
            if not _point_on_board(vx, vy, outer_poly, cutouts):
                return False
        elif board_bounds and len(board_bounds) == 4:
            bx0, by0, bx1, by1 = board_bounds
            if not (bx0 + edge_req <= vx <= bx1 - edge_req
                    and by0 + edge_req <= vy <= by1 - edge_req):
                return False
        if edge_rings and _segment_to_rings_distance(vx, vy, vx, vy, edge_rings) < edge_req:
            return False
        if slots and segment_to_npth_slots_distance(slots, vx, vy, vx, vy) < edge_req:
            return False

        # 2. Mounting-hole screw-head rings
        for mh in m_holes:
            if rnid in mh.nets:
                continue
            if math.hypot(vx - mh.x, vy - mh.y) < _mh_reach(mh.drill) + r_cu + _SAFETY_MM:
                return False

        # 3. Keepout zones forbidding vias
        if _keepout_forbids_via_at(norm_pcb, eff_cfg, rnid, vx, vy, base_clr + r_cu + _SAFETY_MM):
            return False

        # 4. Existing + newly placed vias (foreign AND same-net, per-layer max clearance)
        for ov in all_vias:
            dx = vx - ov.x
            dy = vy - ov.y
            d2 = dx * dx + dy * dy
            if ov.net_id == rnid:
                req = max(ov.size / 2.0 + r_cu + 0.05,
                          ov.drill / 2.0 + r_drill + h2h_clr) + _SAFETY_MM
            else:
                pclr = _pair_clearance_all_layers(rnid, ov.net_id)
                req = max(ov.size / 2.0 + r_cu + pclr,
                          ov.drill / 2.0 + r_drill + h2h_clr) + _SAFETY_MM
            if d2 < req * req:
                return False

        # 5. All pads (per-layer pair clearance, clearance-aware bounding check, drills)
        for _pidx, (pad, pnid, pl, is_npth, cap, pr, local_clr) in enumerate(all_pads_info):
            _pk = (rnid, _pidx)
            pclr_pad = _pad_pclr_cache.get(_pk)
            if pclr_pad is None:
                if pl and pnid != rnid:
                    pclr_pad = max(
                        max(_pair_clearance_for(rnid, pnid, L) for L in pl),
                        local_clr,
                    )
                else:
                    pclr_pad = max(base_clr, local_clr)
                _pad_pclr_cache[_pk] = pclr_pad
            max_r = pr + r_cu + max(pclr_pad, npth_hole_clr, h2h_clr) + 0.5
            if abs(vx - pad.global_x) > max_r or abs(vy - pad.global_y) > max_r:
                continue
            if cap is not None:
                p1, p2, crad = cap
                cdist = _point_to_capsule_dist(vx, vy, p1, p2, crad)
                # Exposed plated drill: plated pad whose copper is smaller than its drill!
                cu_half = min(float(getattr(pad, "size_x", 0.0) or 0.0),
                              float(getattr(pad, "size_y", 0.0) or 0.0)) / 2.0
                exposed_drill = is_npth or (not pl) or (cu_half < crad - 1e-4)
                if exposed_drill:
                    hole_cu_req = max(npth_hole_clr if is_npth else pclr_pad, local_clr) + r_cu
                    hole_dr_req = max(h2h_clr, local_clr if is_npth else 0.0) + r_drill
                    if cdist < max(hole_cu_req, hole_dr_req) + _SAFETY_MM:
                        return False
                else:
                    if cdist < h2h_clr + r_drill + _SAFETY_MM:
                        return False
            if pl:
                pdist = point_to_pad_distance(vx, vy, pad)
                if pnid == rnid:
                    if pdist < r_cu + 0.05:
                        return False
                else:
                    if pdist < pclr_pad + r_cu + _SAFETY_MM:
                        return False

        # 6. Foreign copper segments on EVERY copper layer (via-to-track: do NOT apply
        # track-to-track-only `track_clearances`!)
        for layer in copper_layers:
            l_base, l_ncl = _pair_floor(eff_cfg, rnid, layer)
            l_req = l_base + r_cu + _SAFETY_MM
            win = _scan_window(norm_pcb, l_req + 0.05, net_clearances=l_ncl, track_clearances=None)
            if _seg_foreign_seg_dist(norm_pcb, rnid, vx, vy, vx, vy, layer,
                                     base_clearance=l_base,
                                     net_clearances=l_ncl,
                                     track_clearances=None,
                                     window=win, exact=True) < l_req:
                return False

        # 7. Protected foreign pour barriers (`config.pour_barriers`, #1260)
        if pour_barriers:
            if _pour_barrier_hit_point(vx, vy, rnid, r_cu):
                return False

        return True

    def _on_track_candidates(sig_x: float, sig_y: float, rnid: int,
                             conn_seg_ids: Set[int],
                             min_d: float, max_d: float) -> List[Tuple[float, float]]:
        """Sample candidate positions directly on CONNECTED `rnid` tracks within [min_d, max_d]."""
        cands = []
        for s in norm_pcb.segments:
            if s.net_id != rnid or id(s) not in conn_seg_ids:
                continue
            if (min(s.start_x, s.end_x) > sig_x + max_d or max(s.start_x, s.end_x) < sig_x - max_d
                    or min(s.start_y, s.end_y) > sig_y + max_d or max(s.start_y, s.end_y) < sig_y - max_d):
                continue
            seg_len = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
            n_samp = max(2, int(math.ceil(seg_len / 0.25)))
            for k in range(n_samp + 1):
                t = k / n_samp
                qx = round(s.start_x + t * (s.end_x - s.start_x), 4)
                qy = round(s.start_y + t * (s.end_y - s.start_y), 4)
                d = math.hypot(qx - sig_x, qy - sig_y)
                if min_d <= d <= max_d:
                    cands.append((d, qx, qy))
        cands.sort(key=lambda item: item[0])
        out = []
        for _d, qx, qy in cands:
            if all((qx - ox) ** 2 + (qy - oy) ** 2 > 0.04 for ox, oy in out):
                out.append((qx, qy))
        return out

    def _radial_candidates(sig_x: float, sig_y: float,
                           min_d: float, max_d: float) -> List[Tuple[float, float]]:
        cands = []
        seen = set()
        r = min_d + 0.05
        while r <= max_d - 0.02 + 1e-9:
            for k in range(16):
                ang = 2.0 * math.pi * k / 16.0
                qx = _snap_mm(sig_x + r * math.cos(ang), 0.05)
                qy = _snap_mm(sig_y + r * math.sin(ang), 0.05)
                d = math.hypot(qx - sig_x, qy - sig_y)
                if d < min_d or d > max_d:
                    continue
                key = (qx, qy)
                if key not in seen:
                    seen.add(key)
                    cands.append((qx, qy))
            r += 0.20
        return cands

    import time as _rv_time
    _rv_deadline = (_rv_time.monotonic() + float(time_budget_s)) if (time_budget_s is not None and time_budget_s > 0) else None

    # Pre-index foreign pour zones by net_id + bbox for pour-split protection:
    # punching a through-hole GND via through a foreign power pour (e.g. VCC on
    # F.Cu of a 2L board or an inner power plane) must NEVER split that pour.
    from kicad_parser import pour_zones as _rv_pour_zones
    from check_connected import check_net_connectivity as _rv_check_conn
    _all_pours = list(_rv_pour_zones(getattr(norm_pcb, "zones", None) or ()))
    _pour_layers_by_net: Dict[int, set] = {}
    _pour_bboxes_by_net: Dict[int, List[Tuple[float, float, float, float]]] = {}
    for _pz in _all_pours:
        _pnid = getattr(_pz, "net_id", 0) or 0
        if _pnid <= 0:
            continue
        _pour_layers_by_net.setdefault(_pnid, set()).add(getattr(_pz, "layer", ""))
        _pts = getattr(_pz, "polygon", None) or ()
        if _pts:
            _pxs = [pt[0] for pt in _pts]
            _pys = [pt[1] for pt in _pts]
            _pour_bboxes_by_net.setdefault(_pnid, []).append((min(_pxs), min(_pys), max(_pxs), max(_pys)))
    _foreign_pour_baseline: Dict[int, Tuple[int, int]] = {}

    def _inval_foreign_pour_caches(_zlist):
        try:
            delattr(pcb_data, "_plane_fill_models")
        except AttributeError:
            pass
        try:
            delattr(norm_pcb, "_plane_fill_models")
        except AttributeError:
            pass
        try:
            import plane_fill_model as _pfm_fp
            _by_z = getattr(_pfm_fp, "_MODELS_BY_ZONE_ID", None)
            if isinstance(_by_z, dict):
                for _zz in _zlist:
                    _by_z.pop(id(_zz), None)
        except Exception:
            pass

    def _foreign_pour_conn(_fnid: int) -> Tuple[int, int]:
        _fsegs = [sg for sg in pcb_data.segments if sg.net_id == _fnid]
        _fvias = [vv for vv in pcb_data.vias if vv.net_id == _fnid]
        _fpads = (getattr(pcb_data, "pads_by_net", None) or {}).get(_fnid, ())
        _fzones = [zz for zz in _all_pours if zz.net_id == _fnid]
        _inval_foreign_pour_caches(_fzones)
        _res = _rv_check_conn(_fnid, _fsegs, _fvias, _fpads, _fzones, pcb_data=pcb_data)
        return (len(_res.get("disconnected_pads") or ()),
                int(_res.get("num_components", 0) or 0))

    def _would_split_foreign_pour(vx: float, vy: float, rnid: int, v_size: float, v_drill: float,
                                  via_layer_pair: List[str], tie_seg: Optional[Segment] = None) -> bool:
        _hit_fnids = []
        for _fnid, _bboxes in _pour_bboxes_by_net.items():
            if _fnid == rnid:
                continue
            for _bx0, _by0, _bx1, _by1 in _bboxes:
                if _bx0 - v_size <= vx <= _bx1 + v_size and _by0 - v_size <= vy <= _by1 + v_size:
                    _hit_fnids.append(_fnid)
                    break
                if tie_seg is not None:
                    _tm = (tie_seg.width or 0.2) + v_size
                    if (min(tie_seg.start_x, tie_seg.end_x) - _tm <= _bx1
                            and max(tie_seg.start_x, tie_seg.end_x) + _tm >= _bx0
                            and min(tie_seg.start_y, tie_seg.end_y) - _tm <= _by1
                            and max(tie_seg.start_y, tie_seg.end_y) + _tm >= _by0):
                        _hit_fnids.append(_fnid)
                        break
        if not _hit_fnids:
            return False
        for _fnid in _hit_fnids:
            if _fnid not in _foreign_pour_baseline:
                _foreign_pour_baseline[_fnid] = _foreign_pour_conn(_fnid)
        _probe_via = Via(x=vx, y=vy, size=v_size, drill=v_drill,
                         layers=list(via_layer_pair), net_id=rnid)
        pcb_data.vias.append(_probe_via)
        if tie_seg is not None:
            pcb_data.segments.append(tie_seg)
        try:
            for _fnid in _hit_fnids:
                _b_disc, _b_comp = _foreign_pour_baseline[_fnid]
                _a_disc, _a_comp = _foreign_pour_conn(_fnid)
                if _a_disc > _b_disc or _a_comp > _b_comp:
                    return True
            return False
        finally:
            pcb_data.vias.pop()
            if tie_seg is not None:
                pcb_data.segments.pop()
            _inval_foreign_pour_caches(_all_pours)

    uncovered_vias.sort(key=lambda v: (v.net_id, round(v.x, 4), round(v.y, 4)))

    placed_vias: List[Via] = []
    placed_segs: List[Segment] = []
    by_rnid_vias: Dict[int, List[Via]] = {}
    by_rnid_segs: Dict[int, List[Segment]] = {}
    skipped = 0

    for sv in uncovered_vias:
        if _rv_deadline is not None and _rv_time.monotonic() > _rv_deadline:
            break
        rnid = model.return_net_for(sv)
        if rnid is None:
            skipped += 1
            continue

        rpts = return_pts.setdefault(rnid, [])
        if any(math.hypot(sv.x - rx, sv.y - ry) <= dist_max - 1e-6 for rx, ry in rpts):
            continue

        pour_layers = pours_by_net.get(rnid, [])
        if poured_only and not pour_layers:
            skipped += 1
            continue
        # On a 2-layer board where rnid has a pour on ONLY one layer and the
        # opposite layer carries a foreign pour (e.g. VCC on F.Cu, GND on B.Cu),
        # punching a through-hole GND via stitches no second GND plane and only
        # perforates the opposite power plane.
        if (len(copper_layers) == 2 and len(pour_layers) == 1
                and any(_fnid != rnid and (set(_fls) - set(pour_layers))
                        for _fnid, _fls in _pour_layers_by_net.items())):
            skipped += 1
            continue

        conn_s, conn_v, real_pads = _anchors_for(rnid)
        if not pour_layers and not conn_s and not conn_v and not real_pads:
            skipped += 1
            continue

        v_size, v_drill = _dims_for(rnid)
        r_cu = v_size / 2.0
        r_drill = v_drill / 2.0

        pclr_sv = max(_pair_clearance_for(rnid, sv.net_id, L) for L in copper_layers)
        min_d = max(sv.size / 2.0 + r_cu + pclr_sv,
                    sv.drill / 2.0 + r_drill + h2h_clr) + _SAFETY_MM
        if min_d > dist_max:
            skipped += 1
            continue

        chosen: Optional[Tuple[float, float, Optional[Segment]]] = None
        _rnobj = getattr(norm_pcb, "nets", {}).get(rnid)
        _rnname = getattr(_rnobj, "name", "") if _rnobj is not None else ""

        # Strategy 1: Pour-zone connected (verified by FillReader)
        if pour_layers:
            fr = _get_fill_reader()
            if fr is not None:
                for qx, qy in _radial_candidates(sv.x, sv.y, min_d, dist_max):
                    if not _via_candidate_clear(qx, qy, rnid, r_cu, r_drill):
                        continue
                    if _pour_connected_at(fr, pour_layers, rnid, _rnname, qx, qy, r_cu):
                        chosen = (qx, qy, None)
                        break

        from geometry_utils import point_to_segment_distance as _p2sd_cyc
        def _via_creates_nonpoured_cycle(vx: float, vy: float) -> bool:
            if pour_layers:
                return False
            touched_layers = set()
            for sg in getattr(norm_pcb, "segments", None) or ():
                if sg.net_id != rnid or getattr(sg, "graphic", False):
                    continue
                sw = (sg.width or 0.2) / 2.0
                r_hit = r_cu + sw + 0.02
                d_a = math.hypot(vx - sg.start_x, vy - sg.start_y)
                d_b = math.hypot(vx - sg.end_x, vy - sg.end_y)
                # Both endpoints inside the new via barrel turns sg into a self-loop
                if d_a <= r_hit and d_b <= r_hit:
                    return True
                # Touching same-net tracks on >1 layer closes a layer-to-layer loop
                if min(d_a, d_b) <= r_hit or _p2sd_cyc(
                        vx, vy, sg.start_x, sg.start_y, sg.end_x, sg.end_y) <= r_hit:
                    touched_layers.add(sg.layer)
                    if len(touched_layers) > 1:
                        return True
            return False

        # Strategy 2: Additive via directly on a CONNECTED same-net GND segment
        if chosen is None and not poured_only and conn_s:
            for qx, qy in _on_track_candidates(sv.x, sv.y, rnid, conn_s, min_d, dist_max):
                if _via_creates_nonpoured_cycle(qx, qy):
                    continue
                if _via_candidate_clear(qx, qy, rnid, r_cu, r_drill):
                    chosen = (qx, qy, None)
                    break

        # Strategy 3: Clear radial candidate + exact-clearance-verified short leaf tie stub
        if chosen is None and allow_tie_stub and not poured_only and (conn_s or conn_v or real_pads):
            tie_cfg = _dc_replace(
                eff_cfg,
                clearance=eff_base_clr + _SAFETY_MM,
            )
            for qx, qy in _radial_candidates(sv.x, sv.y, min_d, dist_max):
                if _via_creates_nonpoured_cycle(qx, qy):
                    continue
                if not _via_candidate_clear(qx, qy, rnid, r_cu, r_drill):
                    continue
                if not tie_layers:
                    break
                anchor = _nearest_gnd_anchor(
                    norm_pcb, rnid, qx, qy, tie_layers, _MAX_TIE_STUB_MM,
                    conn_s, conn_v, real_pads,
                )
                if anchor is None:
                    continue
                ax, ay, tlayer, tdist = anchor
                if tdist < 0.02:
                    chosen = (qx, qy, None)
                    break
                if _tie_stub_creates_cycle_or_crossing(norm_pcb, rnid, qx, qy, ax, ay, tlayer):
                    continue
                tie_w = _board_min_track_width(norm_pcb, eff_cfg, rnid, tlayer)
                if (not _pour_barrier_hit_seg(qx, qy, ax, ay, tlayer, rnid, tie_w / 2.0)
                        and _exact_seg_clear_pro(norm_pcb, rnid, qx, qy, ax, ay, tlayer, tie_w, tie_cfg)):
                    tie_seg = Segment(
                        start_x=qx, start_y=qy, end_x=ax, end_y=ay,
                        width=tie_w, layer=tlayer, net_id=rnid,
                    )
                    chosen = (qx, qy, tie_seg)
                    break

        if chosen is None:
            skipped += 1
            continue

        vx, vy, tie_seg = chosen
        if _would_split_foreign_pour(vx, vy, rnid, v_size, v_drill, via_layer_pair, tie_seg=tie_seg):
            skipped += 1
            continue
        new_via = Via(
            x=vx, y=vy, size=v_size, drill=v_drill,
            layers=list(via_layer_pair), net_id=rnid,
            uuid=str(uuid.uuid4()),
        )
        pcb_data.vias.append(new_via)
        all_vias.append(new_via)
        rpts.append((vx, vy))
        placed_vias.append(new_via)
        by_rnid_vias.setdefault(rnid, []).append(new_via)
        conn_v.add(id(new_via))

        if tie_seg is not None:
            pcb_data.segments.append(tie_seg)
            placed_segs.append(tie_seg)
            by_rnid_segs.setdefault(rnid, []).append(tie_seg)
            conn_s.add(id(tie_seg))

        # On split-ground boards, an added via/tie in domain A can narrow a neck
        # feeding domain B's pour -- invalidate FillReader so subsequent checks
        # evaluate against the live copper!
        if multi_domain and pours_by_net:
            _invalidate_fill_reader()
            anchor_cache.clear()

    if results is not None and placed_vias:
        for rnid in sorted(by_rnid_vias):
            results.append({
                "net_id": rnid,
                "new_segments": list(by_rnid_segs.get(rnid, [])),
                "new_vias": list(by_rnid_vias[rnid]),
                "return_via_stitch": True,
            })

    uncovered_after = sum(
        1 for sv in sig_vias
        if not any(
            math.hypot(sv.x - rx, sv.y - ry) <= dist_max - 1e-6
            for rx, ry in return_pts.get(model.return_net_for(sv), ())
        )
    )

    if verbose and placed_vias:
        print(f"Return-via stitcher: placed {len(placed_vias)} GND via(s) "
              f"(+{len(placed_segs)} tie stub(s)); uncovered {uncovered_before} -> {uncovered_after}")

    return {
        "placed": len(placed_vias),
        "skipped": skipped,
        "uncovered_before": uncovered_before,
        "uncovered_after": uncovered_after,
        "vias": placed_vias,
        "segments": placed_segs,
    }

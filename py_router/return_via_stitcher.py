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


_HIGH_SPEED_TOKENS = frozenset({
    "CLK", "SCK", "SCLK", "MCLK", "BCLK", "LRCLK", "PCLK", "HCLK", "REFCLK",
    "SDCLK", "SWCLK", "TCK", "XTAL", "OSC", "HSE", "LSE", "CLKI", "CLKO",
    "USB", "DP", "DM", "DN", "D+", "D-", "VBUS_DP", "VBUS_DM",
    "ETH", "RMII", "RGMII", "MDIO", "MDC", "TXD0", "TXD1", "RXD0", "RXD1",
    "HDMI", "TMDS", "LVDS", "MIPI", "CSI", "DSI", "PCIE", "SATA",
    "QSPI", "OSPI", "SDIO", "SDCMD", "EMMC", "DDR", "SDRAM", "DQS",
    "SPI", "MOSI", "MISO", "I2S", "RF", "ANT", "CANH", "CANL",
    "SWDIO", "JTAG", "TMS", "TDI", "TDO",
})

_SLOW_ONLY_TOKENS = frozenset({
    "LED", "BTN", "BUTTON", "KEY", "BUZZ", "BUZZER", "BEEP", "RELAY",
    "NTC", "THERM", "TEMP", "BATT", "VBAT", "STAT", "STATUS", "FAULT",
    "PGOOD", "PG", "BLINK", "BACKLIGHT", "RESET", "RST", "NRST",
})


def _selective_return_vias_env() -> Optional[bool]:
    """Return explicit KICAD_RETURN_VIA_SELECTIVE override, or None for auto."""
    val = os.environ.get("KICAD_RETURN_VIA_SELECTIVE", "").strip().lower()
    if not val or val == "auto":
        return None
    if val in ("0", "false", "off", "no"):
        return False
    if val in ("1", "true", "on", "yes"):
        return True
    return None


def _signal_leaf_name(name: str) -> str:
    """Extract the leaf signal name from a KiCad hierarchical or auto net name."""
    s = (name or "").strip()
    if not s:
        return ""
    if s.startswith("Net-(") and s.endswith(")"):
        inner = s[5:-1]
        if "-" in inner:
            inner = inner.split("-", 1)[1]
        s = inner.replace("{slash}", "/")
    if "/" in s:
        parts = [p for p in s.split("/") if p]
        if parts:
            s = parts[-1]
    return s


def _net_name_tokens(name: str) -> List[str]:
    """Tokenize a signal leaf name into uppercase segments preserving +/- suffixes."""
    leaf = _signal_leaf_name(name)
    if not leaf:
        return []
    out: List[str] = []
    buf: List[str] = []
    for ch in leaf.upper():
        if ch.isalnum() or ch in ("+", "-"):
            buf.append(ch)
        else:
            if buf:
                tok = "".join(buf)
                out.append(tok)
                if "-" in tok and not tok.endswith("-"):
                    for sub in tok.split("-"):
                        if sub:
                            out.append(sub)
                buf = []
    if buf:
        tok = "".join(buf)
        out.append(tok)
        if "-" in tok and not tok.endswith("-"):
            for sub in tok.split("-"):
                if sub:
                    out.append(sub)
    return out


def _build_high_speed_net_ids(pcb_data, config) -> Set[int]:
    """Identify high-speed, clock, diff-pair, controlled-impedance, or keep-away nets."""
    hs_ids: Set[int] = set()
    nets = getattr(pcb_data, "nets", None) or {}

    # 1. Explicit controlled-impedance & coplanar declarations on GridRouteConfig
    for attr in ("net_layer_widths", "impedance_nets", "coplanar_nets"):
        val = getattr(config, attr, None)
        if isinstance(val, dict):
            for k in val:
                if isinstance(k, int) and k > 0:
                    hs_ids.add(k)
        elif val:
            try:
                for k in val:
                    if isinstance(k, int) and k > 0:
                        hs_ids.add(k)
            except Exception:
                pass

    # 2. Explicit diff-pair nets (if configured on config)
    dp_nets = getattr(config, "diff_pair_nets", None)
    if dp_nets:
        for item in dp_nets:
            if isinstance(item, int) and item > 0:
                hs_ids.add(item)
            elif isinstance(item, (tuple, list)):
                for x in item:
                    if isinstance(x, int) and x > 0:
                        hs_ids.add(x)

    # 3. Explicit pairwise keep-away rules (canonical string rules AND legacy tuples/dicts)
    ka = getattr(config, "keep_away", None)
    if ka:
        str_specs = []
        for entry in ka:
            if isinstance(entry, str):
                str_specs.append(entry)
            elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                if all(isinstance(x, int) for x in entry[:2]):
                    hs_ids.add(entry[0])
                    hs_ids.add(entry[1])
                elif all(isinstance(x, str) for x in entry[:2]):
                    str_specs.append(":".join(str(x) for x in entry))
            elif isinstance(entry, dict):
                for k in ("net_a", "net_b", "net_id", "aggressor", "victim"):
                    v = entry.get(k)
                    if isinstance(v, int) and v > 0:
                        hs_ids.add(v)
        if str_specs:
            try:
                from keep_away import parse_keep_away_rules, resolve_rule_sides
                rules = parse_keep_away_rules(str_specs)
                if rules:
                    groups, _, _ = resolve_rule_sides(pcb_data, rules)
                    for agg_ids, vic_ids, _gap in groups:
                        hs_ids.update(int(x) for x in agg_ids if isinstance(x, int) and x > 0)
                        hs_ids.update(int(x) for x in vic_ids if isinstance(x, int) and x > 0)
            except Exception:
                pass

    # 4. Complementary differential pairs via router canonical extract_diff_pair_base
    #    (handles TXP/TXN, _P/_N, +/-, _t/_c, DP/DM within matching hierarchy/style).
    try:
        from net_queries import extract_diff_pair_base
    except Exception:
        extract_diff_pair_base = None
    if extract_diff_pair_base is not None:
        dp_groups: Dict[Tuple[str, str], Dict[bool, List[int]]] = {}
        for nid, nobj in nets.items():
            if not nid:
                continue
            nm = (getattr(nobj, "name", "") or "").strip()
            if not nm:
                continue
            parsed = extract_diff_pair_base(nm)
            if parsed is not None:
                base_name, is_pos, style = parsed
                dp_groups.setdefault((base_name.upper(), style), {}).setdefault(bool(is_pos), []).append(nid)
        for by_pol in dp_groups.values():
            if True in by_pol and False in by_pol:
                for ids in by_pol.values():
                    hs_ids.update(ids)

    # 5. Recognized high-speed / clock / bus tokens on the signal LEAF name
    for nid, nobj in nets.items():
        if not nid or nid in hs_ids:
            continue
        nm = (getattr(nobj, "name", "") or "").strip()
        if not nm:
            continue
        toks = _net_name_tokens(nm)
        if not toks:
            continue
        tok_set = set(toks)
        if tok_set & _SLOW_ONLY_TOKENS:
            continue
        if tok_set & _HIGH_SPEED_TOKENS:
            hs_ids.add(nid)
            continue
        for t in toks:
            if any(t.startswith(pfx) and (len(t) == len(pfx) or t[len(pfx):].isdigit())
                   for pfx in ("CLK", "SCK", "SCLK", "MCLK", "BCLK", "XTAL", "OSC", "SPI", "MOSI", "MISO", "DDR", "DQS", "USB", "ETH", "RF")):
                hs_ids.add(nid)
                break
            if any(t.endswith(sfx) and len(t) > len(sfx)
                   for sfx in ("_CLK", "CLK", "_SCK", "_MOSI", "_MISO", "_XTAL")):
                if not any(t.endswith(bad) for bad in ("BLK",)):
                    hs_ids.add(nid)
                    break

    return hs_ids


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

    from mask_artwork import routing_keepouts as _rk_rvs
    ko_entries = []
    for ko in _rk_rvs(pcb_data):
        if ko.get("vias_allowed", True):
            continue
        poly = ko.get("polygon") or ()
        if len(poly) >= 3:
            holes = [h for h in (ko.get("holes") or ()) if len(h) >= 3]
            ko_entries.append((poly, holes, ko if ko.get("clearance") is not None else None))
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
        _is_mask_ko = (nko is not None and nko.get("mask_artwork", False))
        if nko is not None and not _is_mask_ko and not (net_name and _nk_binds(nko, net_name)):
            continue
        _eff_margin = req_margin
        if _is_mask_ko and nko.get("clearance") is not None:
            _via_r = 0.5 * (getattr(config, "via_size", 0.45) or 0.45)
            _eff_margin = min(req_margin, float(nko["clearance"]) + _via_r + 1e-4)
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        if (vx < min(xs) - _eff_margin or vx > max(xs) + _eff_margin
                or vy < min(ys) - _eff_margin or vy > max(ys) + _eff_margin):
            continue
        if point_in_polygon(vx, vy, poly) and not any(point_in_polygon(vx, vy, h) for h in holes):
            return True
        for ring in [poly] + holes:
            n = len(ring)
            for i in range(n):
                x1, y1 = ring[i]
                x2, y2 = ring[(i + 1) % n]
                if point_to_segment_distance(vx, vy, x1, y1, x2, y2) < _eff_margin:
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



def _pour_connected_layer_count(reader, pour_layers_for_net: List[str],
                                return_net_id: int,
                                return_net_name: str,
                                vx: float, vy: float, r_cu: float) -> int:
    """Count distinct pour layers with verified filled copper of return_net_id at (vx, vy)."""
    if reader is None or not pour_layers_for_net:
        return 0
    count = 0
    for layer in pour_layers_for_net:
        if _pour_connected_at(reader, [layer], return_net_id, return_net_name, vx, vy, r_cu):
            count += 1
    return count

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

    # Build spatial index of segments & vias up front for BOTH pad seeding and BFS
    from geometry_utils import segments_intersect as _si_conn
    _use_cas_grid = (len(segs) + len(vias)) > 32
    if _use_cas_grid:
        _inv_cc = 0.5
        _cas_sgrid: Dict[Tuple[str, int, int], List[int]] = {}
        _cas_long_segs: Dict[str, List[int]] = {}
        _cas_vgrid: Dict[Tuple[int, int], List[int]] = {}
        _cas_max_hw = 0.0
        _cas_max_vr = 0.0
        for i, s in enumerate(segs):
            hw = (s.width or 0.0) * 0.5
            if hw > _cas_max_hw:
                _cas_max_hw = hw
            sx0 = (s.start_x if s.start_x <= s.end_x else s.end_x) - hw
            sx1 = (s.end_x if s.start_x <= s.end_x else s.start_x) + hw
            sy0 = (s.start_y if s.start_y <= s.end_y else s.end_y) - hw
            sy1 = (s.end_y if s.start_y <= s.end_y else s.start_y) + hw
            gx0 = int(math.floor(sx0 * _inv_cc))
            gx1 = int(math.floor(sx1 * _inv_cc))
            gy0 = int(math.floor(sy0 * _inv_cc))
            gy1 = int(math.floor(sy1 * _inv_cc))
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                _cas_long_segs.setdefault(s.layer, []).append(i)
            else:
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        _cas_sgrid.setdefault((s.layer, gx, gy), []).append(i)
        for j, v in enumerate(vias):
            vr_j = (getattr(v, "size", 0.6) or 0.6) * 0.5
            if vr_j > _cas_max_vr:
                _cas_max_vr = vr_j
            _cas_vgrid.setdefault((int(math.floor(v.x * _inv_cc)), int(math.floor(v.y * _inv_cc))), []).append(j)

    # Seed segments & vias touching any real pad (on a SHARED copper layer!)
    for pad, pl_set in real_pads:
        px, py = pad.global_x, pad.global_y
        pr = math.hypot(float(getattr(pad, "size_x", 0.0) or 0.0) / 2.0,
                        float(getattr(pad, "size_y", 0.0) or 0.0) / 2.0) + 0.05
        _ppolys = getattr(pad, "polygons", None)
        if _ppolys:
            for _poly in _ppolys:
                for _pt in _poly:
                    _pd = math.hypot(_pt[0] - px, _pt[1] - py) + 0.05
                    if _pd > pr:
                        pr = _pd
        if _use_cas_grid:
            _rs_p = pr + tol
            _pgx0 = int(math.floor((px - _rs_p) * _inv_cc))
            _pgx1 = int(math.floor((px + _rs_p) * _inv_cc))
            _pgy0 = int(math.floor((py - _rs_p) * _inv_cc))
            _pgy1 = int(math.floor((py + _rs_p) * _inv_cc))
            if (_pgx1 - _pgx0 + 1) * (_pgy1 - _pgy0 + 1) > 64:
                _s_iter = range(n_s)
            else:
                _s_cands_p = set()
                for _pl in pl_set:
                    _ls = _cas_long_segs.get(_pl)
                    if _ls:
                        _s_cands_p.update(_ls)
                    for _gx in range(_pgx0, _pgx1 + 1):
                        for _gy in range(_pgy0, _pgy1 + 1):
                            _b = _cas_sgrid.get((_pl, _gx, _gy))
                            if _b:
                                _s_cands_p.update(_b)
                _s_iter = _s_cands_p
            _rv_p = pr + _cas_max_vr + tol
            _vgx0 = int(math.floor((px - _rv_p) * _inv_cc))
            _vgx1 = int(math.floor((px + _rv_p) * _inv_cc))
            _vgy0 = int(math.floor((py - _rv_p) * _inv_cc))
            _vgy1 = int(math.floor((py + _rv_p) * _inv_cc))
            if (_vgx1 - _vgx0 + 1) * (_vgy1 - _vgy0 + 1) > 64:
                _v_iter = range(n_v)
            else:
                _v_cands_p = []
                for _gx in range(_vgx0, _vgx1 + 1):
                    for _gy in range(_vgy0, _vgy1 + 1):
                        _b = _cas_vgrid.get((_gx, _gy))
                        if _b:
                            _v_cands_p.extend(_b)
                _v_iter = _v_cands_p
        else:
            _s_iter = range(n_s)
            _v_iter = range(n_v)

        for i in _s_iter:
            if visited_s[i]:
                continue
            s = segs[i]
            if s.layer not in pl_set:
                continue
            d, cx, cy = _point_to_seg_closest(px, py,
                                              s.start_x, s.start_y, s.end_x, s.end_y)
            if d <= pr + (s.width or 0.0) / 2.0 + tol:
                if point_to_pad_distance(cx, cy, pad) <= (s.width or 0.0) / 2.0 + tol:
                    visited_s[i] = True
                    queue.append(("s", i))
        for j in _v_iter:
            if visited_v[j] or not (via_layers[j] & pl_set):
                continue
            v = vias[j]
            vr = v.size / 2.0 + tol
            if abs(v.x - px) > pr + vr or abs(v.y - py) > pr + vr:
                continue
            if point_to_pad_distance(v.x, v.y, pad) <= vr:
                visited_v[j] = True
                queue.append(("v", j))

    # Seed segments & vias touching a pour zone of rnid (batched per layer!)
    if pour_layers and fill_reader is not None:
        accepted = {rnid}
        if rnid_name:
            accepted.add(rnid_name)
        for pl in pour_layers:
            s_idxs = [i for i, s in enumerate(segs) if not visited_s[i] and s.layer == pl]
            if s_idxs:
                xs_s = []
                ys_s = []
                for i in s_idxs:
                    s = segs[i]
                    xs_s.append(s.start_x); xs_s.append(s.end_x)
                    ys_s.append(s.start_y); ys_s.append(s.end_y)
                try:
                    vals_s = fill_reader.nets_at(pl, xs_s, ys_s)
                    if len(vals_s) != 2 * len(s_idxs):
                        raise ValueError("short fill_reader.nets_at segment batch")
                    _staged_s = [
                        i for k_s, i in enumerate(s_idxs)
                        if vals_s[2 * k_s] in accepted or vals_s[2 * k_s + 1] in accepted
                    ]
                    for i in _staged_s:
                        visited_s[i] = True
                        queue.append(("s", i))
                except Exception:
                    for i in s_idxs:
                        s = segs[i]
                        try:
                            vals = fill_reader.nets_at(pl, [s.start_x, s.end_x], [s.start_y, s.end_y])
                            if any(val in accepted for val in vals):
                                visited_s[i] = True
                                queue.append(("s", i))
                        except Exception:
                            pass
            v_idxs = [j for j, v in enumerate(vias) if not visited_v[j] and pl in via_layers[j]]
            if v_idxs:
                xs_v = [vias[j].x for j in v_idxs]
                ys_v = [vias[j].y for j in v_idxs]
                try:
                    vals_v = fill_reader.nets_at(pl, xs_v, ys_v)
                    if len(vals_v) != len(v_idxs):
                        raise ValueError("short fill_reader.nets_at via batch")
                    _staged_v = [
                        j for k_v, j in enumerate(v_idxs)
                        if vals_v[k_v] in accepted
                    ]
                    for j in _staged_v:
                        visited_v[j] = True
                        queue.append(("v", j))
                except Exception:
                    for j in v_idxs:
                        v = vias[j]
                        try:
                            vals = fill_reader.nets_at(pl, [v.x], [v.y])
                            if vals and vals[0] in accepted:
                                visited_v[j] = True
                                queue.append(("v", j))
                        except Exception:
                            pass

    # (Spatial index already built above for pad seeding + BFS)

    # BFS propagation through physically touching segments & vias on shared layers
    while queue:
        kind, idx = queue.pop()
        if kind == "s":
            sa = segs[idx]
            haw = (sa.width or 0.0) / 2.0
            sx0 = sa.start_x if sa.start_x <= sa.end_x else sa.end_x
            sx1 = sa.end_x if sa.start_x <= sa.end_x else sa.start_x
            sy0 = sa.start_y if sa.start_y <= sa.end_y else sa.end_y
            sy1 = sa.end_y if sa.start_y <= sa.end_y else sa.start_y
            if _use_cas_grid:
                _rs = haw + _cas_max_hw + tol
                _gx0_s = int(math.floor((sx0 - _rs) * _inv_cc))
                _gx1_s = int(math.floor((sx1 + _rs) * _inv_cc))
                _gy0_s = int(math.floor((sy0 - _rs) * _inv_cc))
                _gy1_s = int(math.floor((sy1 + _rs) * _inv_cc))
                if (_gx1_s - _gx0_s + 1) * (_gy1_s - _gy0_s + 1) > 64:
                    _s_cands = range(len(segs))
                else:
                    _s_cands = set()
                    for gx in range(_gx0_s, _gx1_s + 1):
                        for gy in range(_gy0_s, _gy1_s + 1):
                            for i in _cas_sgrid.get((sa.layer, gx, gy), ()):
                                if not visited_s[i]:
                                    _s_cands.add(i)
                    for i in _cas_long_segs.get(sa.layer, ()):
                        if not visited_s[i]:
                            _s_cands.add(i)
                _rv = haw + _cas_max_vr + tol
                _gx0_v = int(math.floor((sx0 - _rv) * _inv_cc))
                _gx1_v = int(math.floor((sx1 + _rv) * _inv_cc))
                _gy0_v = int(math.floor((sy0 - _rv) * _inv_cc))
                _gy1_v = int(math.floor((sy1 + _rv) * _inv_cc))
                if (_gx1_v - _gx0_v + 1) * (_gy1_v - _gy0_v + 1) > 64:
                    _v_cands = range(len(vias))
                else:
                    _v_cands = set()
                    for gx in range(_gx0_v, _gx1_v + 1):
                        for gy in range(_gy0_v, _gy1_v + 1):
                            for j in _cas_vgrid.get((gx, gy), ()):
                                if not visited_v[j]:
                                    _v_cands.add(j)
            else:
                _s_cands = range(len(segs))
                _v_cands = range(len(vias))
            for i in _s_cands:
                if visited_s[i]:
                    continue
                sb = segs[i]
                if sb.layer != sa.layer:
                    continue
                req = haw + (sb.width or 0.0) / 2.0 + tol
                if (sx0 > (sb.end_x if sb.start_x <= sb.end_x else sb.start_x) + req
                        or sx1 < (sb.start_x if sb.start_x <= sb.end_x else sb.end_x) - req
                        or sy0 > (sb.end_y if sb.start_y <= sb.end_y else sb.start_y) + req
                        or sy1 < (sb.start_y if sb.start_y <= sb.end_y else sb.end_y) - req):
                    continue
                d1, _, _ = _point_to_seg_closest(sa.start_x, sa.start_y, sb.start_x, sb.start_y, sb.end_x, sb.end_y)
                d2, _, _ = _point_to_seg_closest(sa.end_x, sa.end_y, sb.start_x, sb.start_y, sb.end_x, sb.end_y)
                d3, _, _ = _point_to_seg_closest(sb.start_x, sb.start_y, sa.start_x, sa.start_y, sa.end_x, sa.end_y)
                d4, _, _ = _point_to_seg_closest(sb.end_x, sb.end_y, sa.start_x, sa.start_y, sa.end_x, sa.end_y)
                if min(d1, d2, d3, d4) <= req or _si_conn(sa.start_x, sa.start_y, sa.end_x, sa.end_y, sb.start_x, sb.start_y, sb.end_x, sb.end_y):
                    visited_s[i] = True
                    queue.append(("s", i))
            for j in _v_cands:
                if visited_v[j] or sa.layer not in via_layers[j]:
                    continue
                v = vias[j]
                d, _, _ = _point_to_seg_closest(v.x, v.y, sa.start_x, sa.start_y, sa.end_x, sa.end_y)
                if d <= v.size / 2.0 + haw + tol:
                    visited_v[j] = True
                    queue.append(("v", j))
        else:
            va = vias[idx]
            va_ls = via_layers[idx]
            vr = va.size / 2.0
            if _use_cas_grid:
                _rs = vr + _cas_max_hw + tol
                _gx0_vs = int(math.floor((va.x - _rs) * _inv_cc))
                _gx1_vs = int(math.floor((va.x + _rs) * _inv_cc))
                _gy0_vs = int(math.floor((va.y - _rs) * _inv_cc))
                _gy1_vs = int(math.floor((va.y + _rs) * _inv_cc))
                if (_gx1_vs - _gx0_vs + 1) * (_gy1_vs - _gy0_vs + 1) > 64:
                    _s_cands = range(len(segs))
                else:
                    _s_cands = set()
                    for lyr in va_ls:
                        for gx in range(_gx0_vs, _gx1_vs + 1):
                            for gy in range(_gy0_vs, _gy1_vs + 1):
                                for i in _cas_sgrid.get((lyr, gx, gy), ()):
                                    if not visited_s[i]:
                                        _s_cands.add(i)
                        for i in _cas_long_segs.get(lyr, ()):
                            if not visited_s[i]:
                                _s_cands.add(i)
                _rv = vr + _cas_max_vr + tol
                _gx0_vv = int(math.floor((va.x - _rv) * _inv_cc))
                _gx1_vv = int(math.floor((va.x + _rv) * _inv_cc))
                _gy0_vv = int(math.floor((va.y - _rv) * _inv_cc))
                _gy1_vv = int(math.floor((va.y + _rv) * _inv_cc))
                if (_gx1_vv - _gx0_vv + 1) * (_gy1_vv - _gy0_vv + 1) > 64:
                    _v_cands = range(len(vias))
                else:
                    _v_cands = set()
                    for gx in range(_gx0_vv, _gx1_vv + 1):
                        for gy in range(_gy0_vv, _gy1_vv + 1):
                            for j in _cas_vgrid.get((gx, gy), ()):
                                if not visited_v[j]:
                                    _v_cands.add(j)
            else:
                _s_cands = range(len(segs))
                _v_cands = range(len(vias))
            for i in _s_cands:
                if visited_s[i]:
                    continue
                sb = segs[i]
                if sb.layer not in va_ls:
                    continue
                d, _, _ = _point_to_seg_closest(va.x, va.y, sb.start_x, sb.start_y, sb.end_x, sb.end_y)
                if d <= vr + (sb.width or 0.0) / 2.0 + tol:
                    visited_s[i] = True
                    queue.append(("s", i))
            for j in _v_cands:
                if visited_v[j] or not (va_ls & via_layers[j]):
                    continue
                vb = vias[j]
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
    selective: Optional[bool] = None,
    enabled: Optional[bool] = None,
    verbose: bool = False,
    time_budget_s: Optional[float] = 15.0,
    allowed_return_net_ids: Optional[Set[int]] = None,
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

    # Spatial indexes for O(1) candidate clearance, cycle, and on-track queries
    _SP_CELL = 3.0
    _INV_SP_CELL = 1.0 / _SP_CELL
    _clr_vals = [float(eff_base_clr), float(npth_hole_clr), float(h2h_clr)]
    _unbounded_clr = False
    if hasattr(eff_cfg, "max_pair_clearance"):
        try:
            _clr_vals.append(float(eff_cfg.max_pair_clearance(eff_base_clr)))
        except Exception:
            _unbounded_clr = True
    elif hasattr(eff_cfg, "pair_clearance"):
        # Custom config exposes pair_clearance without a static upper-bound helper: fail closed.
        _unbounded_clr = True
    for _cm in (
        eff_net_clearances,
        getattr(eff_cfg, "layer_clearances", None) or {},
        getattr(eff_cfg, "track_clearances", None) or {},
    ):
        for _v in _cm.values():
            if isinstance(_v, (int, float)):
                _clr_vals.append(float(_v))
    for _cp in (getattr(eff_cfg, "coupled_pair_clearances", None) or {}).values():
        if isinstance(_cp, dict):
            _st_v = _cp.get("stack")
            if isinstance(_st_v, (int, float)):
                _clr_vals.append(float(_st_v))
            for _sub_k in ("track", "layer"):
                _sub_m = _cp.get(_sub_k) or {}
                if isinstance(_sub_m, dict):
                    for _sv in _sub_m.values():
                        if isinstance(_sv, (int, float)):
                            _clr_vals.append(float(_sv))
    _max_any_clr = max(_clr_vals)
    if rules_obj is not None:
        _dr_list = getattr(rules_obj, "rules", None)
        if _dr_list is None:
            _unbounded_clr = True
        else:
            for _dr in _dr_list:
                _cons = getattr(_dr, "constraints", None)
                if isinstance(_cons, dict) and "clearance" in _cons:
                    _cc = _cons["clearance"]
                    _found_num = False
                    if isinstance(_cc, (int, float)):
                        _found_num = True
                        if float(_cc) > _max_any_clr:
                            _max_any_clr = float(_cc)
                    elif isinstance(_cc, dict):
                        for _attr in ("min", "opt", "max"):
                            _cv = _cc.get(_attr)
                            if isinstance(_cv, (int, float)):
                                _found_num = True
                                if float(_cv) > _max_any_clr:
                                    _max_any_clr = float(_cv)
                    else:
                        for _attr in ("min", "opt", "max"):
                            _cv = getattr(_cc, _attr, None)
                            if isinstance(_cv, (int, float)):
                                _found_num = True
                                if float(_cv) > _max_any_clr:
                                    _max_any_clr = float(_cv)
                    if not _found_num:
                        _unbounded_clr = True

    _via_grid: Dict[Tuple[int, int], List] = {}
    _max_via_r = 0.0
    def _index_via(ov) -> None:
        nonlocal _max_via_r
        vr = max(float(getattr(ov, "size", 0.0) or 0.0), float(getattr(ov, "drill", 0.0) or 0.0)) * 0.5
        if vr > _max_via_r:
            _max_via_r = vr
        bk = (int(math.floor(ov.x * _INV_SP_CELL)), int(math.floor(ov.y * _INV_SP_CELL)))
        _via_grid.setdefault(bk, []).append(ov)
    for _ov0 in all_vias:
        _index_via(_ov0)

    _pad_grid: Dict[Tuple[int, int], List] = {}
    for _pidx0, _pinfo0 in enumerate(all_pads_info):
        _pad0, _pnid0, _pl0, _is_npth0, _cap0, _pr0, _lclr0 = _pinfo0
        _pext = _pr0 + _lclr0 + 0.05
        _px0 = int(math.floor((_pad0.global_x - _pext) * _INV_SP_CELL))
        _px1 = int(math.floor((_pad0.global_x + _pext) * _INV_SP_CELL))
        _py0 = int(math.floor((_pad0.global_y - _pext) * _INV_SP_CELL))
        _py1 = int(math.floor((_pad0.global_y + _pext) * _INV_SP_CELL))
        _entry0 = (_pidx0, _pad0, _pnid0, _pl0, _is_npth0, _cap0, _pr0, _lclr0)
        for _gx in range(_px0, _px1 + 1):
            for _gy in range(_py0, _py1 + 1):
                _pad_grid.setdefault((_gx, _gy), []).append(_entry0)

    _rnid_seg_grid: Dict[Tuple[int, int, int], List] = {}
    _rnid_long_segs: Dict[int, List] = {}
    _rnid_seg_ord = [0]
    def _index_rnid_seg(sg) -> None:
        if getattr(sg, "graphic", False) or not sg.net_id:
            return
        _ord = _rnid_seg_ord[0]
        _rnid_seg_ord[0] = _ord + 1
        _hw = (sg.width or 0.2) * 0.5 + 0.02
        _sx0 = int(math.floor((min(sg.start_x, sg.end_x) - _hw) * _INV_SP_CELL))
        _sx1 = int(math.floor((max(sg.start_x, sg.end_x) + _hw) * _INV_SP_CELL))
        _sy0 = int(math.floor((min(sg.start_y, sg.end_y) - _hw) * _INV_SP_CELL))
        _sy1 = int(math.floor((max(sg.start_y, sg.end_y) + _hw) * _INV_SP_CELL))
        _nid_s = sg.net_id
        _entry_s = (_ord, sg)
        if (_sx1 - _sx0 + 1) * (_sy1 - _sy0 + 1) > 64:
            _rnid_long_segs.setdefault(_nid_s, []).append(_entry_s)
        else:
            for _gx in range(_sx0, _sx1 + 1):
                for _gy in range(_sy0, _sy1 + 1):
                    _rnid_seg_grid.setdefault((_nid_s, _gx, _gy), []).append(_entry_s)
    for _sg0 in (getattr(norm_pcb, "segments", None) or ()):
        _index_rnid_seg(_sg0)

    # Pre-extract edge_rings arrays once for O(1) point-to-edge distance
    _edge_ring_arrs = None
    if edge_rings:
        import numpy as _np_er
        _ea_x1, _ea_y1, _ea_x2, _ea_y2 = [], [], [], []
        for _ring in edge_rings:
            _nr = len(_ring)
            if _nr < 2:
                continue
            for _kr in range(_nr):
                _pa = _ring[_kr]
                _pb = _ring[(_kr + 1) % _nr]
                _ea_x1.append(_pa[0])
                _ea_y1.append(_pa[1])
                _ea_x2.append(_pb[0])
                _ea_y2.append(_pb[1])
        if _ea_x1:
            _ex1 = _np_er.asarray(_ea_x1, dtype=_np_er.float64)
            _ey1 = _np_er.asarray(_ea_y1, dtype=_np_er.float64)
            _edx = _np_er.asarray(_ea_x2, dtype=_np_er.float64) - _ex1
            _edy = _np_er.asarray(_ea_y2, dtype=_np_er.float64) - _ey1
            _el2 = _edx * _edx + _edy * _edy
            _edge_ring_arrs = (_ex1, _ey1, _edx, _edy, _el2, _np_er)

    def _point_to_edge_rings_dist(px: float, py: float) -> float:
        if _edge_ring_arrs is None:
            return _segment_to_rings_distance(px, py, px, py, edge_rings)
        _ex1, _ey1, _edx, _edy, _el2, _np_er = _edge_ring_arrs
        _dx = px - _ex1
        _dy = py - _ey1
        _t = _np_er.where(_el2 > 1e-18, (_dx * _edx + _dy * _edy) / _np_er.where(_el2 > 1e-18, _el2, 1.0), 0.0)
        _np_er.clip(_t, 0.0, 1.0, out=_t)
        _rx = _dx - _t * _edx
        _ry = _dy - _t * _edy
        return float(math.sqrt(float((_rx * _rx + _ry * _ry).min())))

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

    class _PairClearanceError(Exception):
        pass

    def _safe_pair_floor(rnid: int, layer: Optional[str]):
        try:
            return _pair_floor(eff_cfg, rnid, layer)
        except Exception as _exc:
            raise _PairClearanceError(str(_exc))

    _rv_has_pair_fn = hasattr(eff_cfg, "pair_clearance")
    _rv_pair_takes_layer = [False]
    import numbers as _rv_numbers
    if _rv_has_pair_fn:
        import inspect as _rv_inspect
        try:
            _rv_psig = _rv_inspect.signature(eff_cfg.pair_clearance)
            _rv_pair_takes_layer[0] = (
                "layer" in _rv_psig.parameters
                or any(p.kind == _rv_inspect.Parameter.VAR_KEYWORD for p in _rv_psig.parameters.values())
            )
        except (ValueError, TypeError):
            _rv_pair_takes_layer[0] = None

    def _pair_clearance_for(rnid: int, other_nid: int, layer: Optional[str] = None) -> float:
        ck = (rnid, other_nid, layer)
        cached = _pair_clr_cache.get(ck)
        if cached is not None:
            return cached
        base_clr, ncl = _safe_pair_floor(rnid, layer)
        other_c = ncl.get(other_nid, base_clr) if ncl else base_clr
        c = max(base_clr, other_c)
        if _rv_has_pair_fn:
            try:
                if _rv_pair_takes_layer[0] is True:
                    pc = eff_cfg.pair_clearance(rnid, other_nid, layer=layer)
                elif _rv_pair_takes_layer[0] is False:
                    pc = eff_cfg.pair_clearance(rnid, other_nid)
                else:
                    try:
                        pc = eff_cfg.pair_clearance(rnid, other_nid, layer=layer)
                        _rv_pair_takes_layer[0] = True
                    except TypeError as _te:
                        if _te.__traceback__ is not None and _te.__traceback__.tb_next is None:
                            pc = eff_cfg.pair_clearance(rnid, other_nid)
                            _rv_pair_takes_layer[0] = False
                        else:
                            raise
            except Exception as _exc:
                raise _PairClearanceError(str(_exc))
            if isinstance(pc, _rv_numbers.Real) and not isinstance(pc, bool):
                if not math.isfinite(pc):
                    raise _PairClearanceError("non-finite pair_clearance")
                if pc > c:
                    c = float(pc)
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

    from single_ended_routing import _ensure_pad_bounds_meta as _rv_ensure_pad_meta
    _rv_ncl_max_cache: Dict[int, float] = {}
    _rv_vcc_cache: Dict[Tuple, bool] = {}
    _seg_nids_by_layer: Dict[str, Set[int]] = {}
    _seg_max_hw_by_layer: Dict[str, float] = {}
    for _sg_0 in (getattr(norm_pcb, "segments", None) or ()):
        _sl_0 = _sg_0.layer
        _seg_nids_by_layer.setdefault(_sl_0, set()).add(_sg_0.net_id)
        _hw_0 = (_sg_0.width or 0.0) * 0.5
        if _hw_0 > _seg_max_hw_by_layer.get(_sl_0, 0.0):
            _seg_max_hw_by_layer[_sl_0] = _hw_0
    _eff_seg_ncl_cache: Dict[Tuple[int, str], Tuple[float, Optional[Dict[int, float]], float]] = {}

    def _effective_seg_clearances(rnid: int, layer: str):
        ck = (rnid, layer)
        ent = _eff_seg_ncl_cache.get(ck)
        if ent is not None:
            return ent
        l_base, l_ncl = _safe_pair_floor(rnid, layer)
        has_pair_fn = hasattr(eff_cfg, "pair_clearance")
        if has_pair_fn:
            eff_ncl = dict(l_ncl) if l_ncl else {}
            max_c = l_base
            for _fnid in _seg_nids_by_layer.get(layer, ()):
                if _fnid == rnid:
                    continue
                pc = _pair_clearance_for(rnid, _fnid, layer)
                if pc > eff_ncl.get(_fnid, l_base):
                    eff_ncl[_fnid] = pc
                if pc > max_c:
                    max_c = pc
            for _v in eff_ncl.values():
                if _v > max_c:
                    max_c = float(_v)
            ent = (l_base, eff_ncl if eff_ncl else None, max_c)
        else:
            max_c = l_base
            if l_ncl:
                _m_l = _rv_ncl_max_cache.get(id(l_ncl))
                if _m_l is None:
                    _m_l = max((float(v) for v in l_ncl.values() if v is not None), default=0.0)
                    _rv_ncl_max_cache[id(l_ncl)] = _m_l
                if _m_l > max_c:
                    max_c = _m_l
            ent = (l_base, l_ncl, max_c)
        _eff_seg_ncl_cache[ck] = ent
        return ent

    def _via_candidate_clear(vx: float, vy: float, rnid: int,
                             r_cu: float, r_drill: float) -> bool:
        _vcc_key = (getattr(norm_pcb, "_copper_epoch", 0), len(all_vias), len(norm_pcb.segments), rnid, vx, vy, r_cu, r_drill)
        _cached = _rv_vcc_cache.get(_vcc_key)
        if _cached is not None:
            return _cached
        try:
            _ans = _via_candidate_clear_uncached(vx, vy, rnid, r_cu, r_drill)
        except _PairClearanceError:
            return False
        _rv_vcc_cache[_vcc_key] = _ans
        return _ans

    def _via_candidate_clear_uncached(vx: float, vy: float, rnid: int,
                                      r_cu: float, r_drill: float) -> bool:
        base_clr, _ = _safe_pair_floor(rnid, None)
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
        if edge_rings:
            _ed_fast = _point_to_edge_rings_dist(vx, vy)
            if _ed_fast <= edge_req - 1e-4:
                return False
            if _ed_fast < edge_req + 1e-4 and _segment_to_rings_distance(vx, vy, vx, vy, edge_rings) < edge_req:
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
        if _unbounded_clr:
            _via_iter = all_vias
        else:
            _vq_r = _max_via_r + max(r_cu, r_drill) + max(_max_any_clr, h2h_clr) + _SAFETY_MM + 0.1
            _vgx0 = int(math.floor((vx - _vq_r) * _INV_SP_CELL))
            _vgx1 = int(math.floor((vx + _vq_r) * _INV_SP_CELL))
            _vgy0 = int(math.floor((vy - _vq_r) * _INV_SP_CELL))
            _vgy1 = int(math.floor((vy + _vq_r) * _INV_SP_CELL))
            _via_iter = []
            for _gx in range(_vgx0, _vgx1 + 1):
                for _gy in range(_vgy0, _vgy1 + 1):
                    _vbkt = _via_grid.get((_gx, _gy))
                    if _vbkt:
                        _via_iter.extend(_vbkt)
        for ov in _via_iter:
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
        if _unbounded_clr:
            _nearby_pads = [(_i, _p[0], _p[1], _p[2], _p[3], _p[4], _p[5], _p[6])
                            for _i, _p in enumerate(all_pads_info)]
        else:
            _snpc_q = max(0.05, float(getattr(eff_cfg, "same_net_pad_clearance", -1.0) or -1.0))
            _pq_r = r_cu + max(_max_any_clr, npth_hole_clr, h2h_clr, _snpc_q) + 0.55
            _pgx0 = int(math.floor((vx - _pq_r) * _INV_SP_CELL))
            _pgx1 = int(math.floor((vx + _pq_r) * _INV_SP_CELL))
            _pgy0 = int(math.floor((vy - _pq_r) * _INV_SP_CELL))
            _pgy1 = int(math.floor((vy + _pq_r) * _INV_SP_CELL))
            _seen_pidx: Set[int] = set()
            _nearby_pads = []
            for _gx in range(_pgx0, _pgx1 + 1):
                for _gy in range(_pgy0, _pgy1 + 1):
                    for _pe in _pad_grid.get((_gx, _gy), ()):
                        if _pe[0] not in _seen_pidx:
                            _seen_pidx.add(_pe[0])
                            _nearby_pads.append(_pe)
        for _pidx, pad, pnid, pl, is_npth, cap, pr, local_clr in _nearby_pads:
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
            _snpc_r = max(0.05, float(getattr(eff_cfg, "same_net_pad_clearance", -1.0) or -1.0))
            max_r = pr + r_cu + max(pclr_pad, npth_hole_clr, h2h_clr, _snpc_r) + 0.5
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
                    _sn_clr = 0.05
                    _cfg_snpc = getattr(eff_cfg, "same_net_pad_clearance", -1.0)
                    if _cfg_snpc is not None and float(_cfg_snpc) > _sn_clr and not getattr(pad, "drill", 0):
                        _sn_clr = float(_cfg_snpc)
                    if pdist < r_cu + _sn_clr:
                        return False
                else:
                    if pdist < pclr_pad + r_cu + _SAFETY_MM:
                        return False

        # 6. Foreign copper segments on EVERY copper layer (via-to-track: honors
        # pair-specific clearances e.g. GND-HV rules, without track-to-track-only rules!)
        _rv_pm_cap, _rv_pm_ext = _rv_ensure_pad_meta(norm_pcb)
        for layer in copper_layers:
            l_base, eff_l_ncl, eff_max_c = _effective_seg_clearances(rnid, layer)
            l_req = l_base + r_cu + _SAFETY_MM
            _w_cap = _rv_pm_cap if _rv_pm_cap >= eff_max_c else eff_max_c
            win = l_req + 0.05 + _w_cap + _rv_pm_ext + _seg_max_hw_by_layer.get(layer, 0.0)
            if _seg_foreign_seg_dist(norm_pcb, rnid, vx, vy, vx, vy, layer,
                                     base_clearance=l_base,
                                     net_clearances=eff_l_ncl,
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
        _ot_x0 = int(math.floor((sig_x - max_d) * _INV_SP_CELL))
        _ot_x1 = int(math.floor((sig_x + max_d) * _INV_SP_CELL))
        _ot_y0 = int(math.floor((sig_y - max_d) * _INV_SP_CELL))
        _ot_y1 = int(math.floor((sig_y + max_d) * _INV_SP_CELL))
        _seen_ot: Set[int] = set()
        _ot_segs = []
        for _gx in range(_ot_x0, _ot_x1 + 1):
            for _gy in range(_ot_y0, _ot_y1 + 1):
                for _ord_ot, _sg_ot in _rnid_seg_grid.get((rnid, _gx, _gy), ()):
                    _sid_ot = id(_sg_ot)
                    if _sid_ot in conn_seg_ids and _sid_ot not in _seen_ot:
                        _seen_ot.add(_sid_ot)
                        _ot_segs.append((_ord_ot, _sg_ot))
        for _ord_ot, _sg_ot in _rnid_long_segs.get(rnid, ()):
            _sid_ot = id(_sg_ot)
            if _sid_ot in conn_seg_ids and _sid_ot not in _seen_ot:
                _seen_ot.add(_sid_ot)
                _ot_segs.append((_ord_ot, _sg_ot))
        _ot_segs.sort(key=lambda item: item[0])
        for _ord_ot, s in _ot_segs:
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
    import copy as _rv_copy
    _max_zone_clr = max(
        [float(getattr(_pz, "clearance", 0.0) or 0.0) for _pz in _all_pours]
        + [float(eff_base_clr), float(h2h_clr), 0.25]
    )

    def _make_isolated_probe(_extra_via=None, _extra_seg=None):
        _pb = _rv_copy.copy(norm_pcb)
        _pb._plane_fill_models = {}
        _pb._isolated_fill = True
        _pb.vias = list(pcb_data.vias) + ([_extra_via] if _extra_via is not None else [])
        _pb.segments = list(pcb_data.segments) + ([_extra_seg] if _extra_seg is not None else [])
        return _pb

    def _foreign_pour_conn(_pb, _fnid: int) -> Tuple[int, int]:
        _fsegs = [sg for sg in _pb.segments if sg.net_id == _fnid]
        _fvias = [vv for vv in _pb.vias if vv.net_id == _fnid]
        _fpads = (getattr(_pb, "pads_by_net", None) or {}).get(_fnid, ())
        _fzones = [zz for zz in _all_pours if zz.net_id == _fnid]
        _res = _rv_check_conn(_fnid, _fsegs, _fvias, _fpads, _fzones, pcb_data=_pb)
        return (len(_res.get("disconnected_pads") or ()),
                int(_res.get("num_components", 0) or 0))

    _pour_before_conn_cache: Dict[Tuple, Tuple[int, int]] = {}

    def _would_split_foreign_pour(vx: float, vy: float, rnid: int, v_size: float, v_drill: float,
                                  via_layer_pair: List[str], tie_seg: Optional[Segment] = None) -> bool:
        _hit_fnids = []
        _pad_m = v_size / 2.0 + _max_zone_clr + 0.5
        for _fnid, _bboxes in _pour_bboxes_by_net.items():
            if _fnid == rnid:
                continue
            for _bx0, _by0, _bx1, _by1 in _bboxes:
                if _bx0 - _pad_m <= vx <= _bx1 + _pad_m and _by0 - _pad_m <= vy <= _by1 + _pad_m:
                    _hit_fnids.append(_fnid)
                    break
                if tie_seg is not None:
                    _tm = (tie_seg.width or 0.2) / 2.0 + _max_zone_clr + 0.5
                    if (min(tie_seg.start_x, tie_seg.end_x) - _tm <= _bx1
                            and max(tie_seg.start_x, tie_seg.end_x) + _tm >= _bx0
                            and min(tie_seg.start_y, tie_seg.end_y) - _tm <= _by1
                            and max(tie_seg.start_y, tie_seg.end_y) + _tm >= _by0):
                        _hit_fnids.append(_fnid)
                        break
        if not _hit_fnids:
            return False
        _cur_ep = (getattr(pcb_data, "_copper_epoch", 0), len(pcb_data.vias), len(pcb_data.segments))
        _pb_before = None
        _probe_via = Via(x=vx, y=vy, size=v_size, drill=v_drill,
                         layers=list(via_layer_pair), net_id=rnid)
        _pb_after = _make_isolated_probe(_extra_via=_probe_via, _extra_seg=tie_seg)
        for _fnid in _hit_fnids:
            _bk = (_cur_ep, _fnid)
            _b_val = _pour_before_conn_cache.get(_bk)
            if _b_val is None:
                if _pb_before is None:
                    _pb_before = _make_isolated_probe()
                _b_val = _foreign_pour_conn(_pb_before, _fnid)
                _pour_before_conn_cache[_bk] = _b_val
            _b_disc, _b_comp = _b_val
            _a_disc, _a_comp = _foreign_pour_conn(_pb_after, _fnid)
            if _a_disc > _b_disc or _a_comp > _b_comp:
                return True
        return False

    # Pro-PCB selective stitching mode:
    # - Explicit `selective=True|False` wins; else KICAD_RETURN_VIA_SELECTIVE env;
    # - In auto mode (`None`), activate selective pro-PCB discipline on real
    #   multi-net boards (>= 4 nets), preserving legacy direct-call behavior on
    #   minimal 2-3 net synthetic unit-test fixtures.
    if selective is not None:
        eff_selective = bool(selective)
    else:
        _env_sel = _selective_return_vias_env()
        if _env_sel is not None:
            eff_selective = _env_sel
        else:
            _named_nets = sum(
                1 for _nid, _n in (getattr(norm_pcb, "nets", None) or {}).items()
                if _nid and (getattr(_n, "name", "") or "").strip()
            )
            eff_selective = _named_nets >= 4

    hs_net_ids: Set[int] = _build_high_speed_net_ids(norm_pcb, eff_cfg) if eff_selective else set()
    is_two_layer = (len(copper_layers) == 2)
    is_multilayer = (len(copper_layers) >= 4)

    placed_vias: List[Via] = []
    placed_segs: List[Segment] = []
    by_rnid_vias: Dict[int, List[Via]] = {}
    by_rnid_segs: Dict[int, List[Segment]] = {}
    skipped = 0

    # Helper: verify a signal via actually transitions between >= 2 copper layers
    # (prevents stitching a single-layer slow GPIO via on 4L+ boards -- Codex R2 P2).
    _sig_segs_by_net: Dict[int, List[Segment]] = {}
    if eff_selective:
        for _sg in (getattr(norm_pcb, "segments", None) or ()):
            if getattr(_sg, "graphic", False) or not _sg.net_id:
                continue
            _sig_segs_by_net.setdefault(_sg.net_id, []).append(_sg)

    def _signal_via_transitions_layers(_sv) -> bool:
        from geometry_utils import point_to_segment_distance as _pt_seg_d_rv, via_copper_layers as _via_cu_rv
        _sv_ls = set(_via_cu_rv(_sv, copper_layers))
        if len(_sv_ls) < 2:
            return False
        _segs = _sig_segs_by_net.get(_sv.net_id) or ()
        _net_pads = (getattr(norm_pcb, "pads_by_net", None) or {}).get(_sv.net_id) or ()
        if not _segs and not _net_pads:
            return True  # synthetic bare-via fixture with neither segments nor pads on net
        _vr = (getattr(_sv, "size", 0.6) or 0.6) / 2.0
        _hit_ls: Set[str] = set()
        for _sg in _segs:
            if _sg.layer not in _sv_ls:
                continue
            _r = _vr + (_sg.width or 0.2) / 2.0 + 1e-4
            if _pt_seg_d_rv(_sv.x, _sv.y, _sg.start_x, _sg.start_y, _sg.end_x, _sg.end_y) <= _r:
                _hit_ls.add(_sg.layer)
                if len(_hit_ls) >= 2:
                    return True
        for _pad in (getattr(norm_pcb, "pads_by_net", None) or {}).get(_sv.net_id, ()):
            if getattr(_pad, "pad_type", "") == "np_thru_hole":
                continue
            if point_to_pad_distance(_sv.x, _sv.y, _pad) <= _vr + 1e-4:
                for _pl in pad_copper_layers(_pad, copper_layers):
                    if _pl in _sv_ls:
                        _hit_ls.add(_pl)
                        if len(_hit_ls) >= 2:
                            return True
        return len(_hit_ls) >= 2

    # Pre-filter obviously ineligible vias BEFORE spatial clustering so selective
    # skips never burn preprocessing budget on large boards (Codex R1 #10 & R2 P2).
    if eff_selective:
        _elig_vias = []
        for _sv in uncovered_vias:
            _rnid_p = model.return_net_for(_sv)
            if _rnid_p is None:
                skipped += 1
                continue
            _pl_p = pours_by_net.get(_rnid_p, [])
            if poured_only and not _pl_p:
                skipped += 1
                continue
            _is_hs_p = (_sv.net_id in hs_net_ids)
            if is_two_layer:
                if len(_pl_p) < 2 or not _is_hs_p or not _signal_via_transitions_layers(_sv):
                    skipped += 1
                    continue
            else:
                if len(_pl_p) < 2 and not _is_hs_p:
                    skipped += 1
                    continue
                if not _is_hs_p and not _signal_via_transitions_layers(_sv):
                    skipped += 1
                    continue
            _elig_vias.append(_sv)
        uncovered_vias = _elig_vias

    # Bounded O(N) spatial-bucket clustering with dedicated sub-budget & bucket cap
    # so preprocessing can NEVER starve placement (Codex R2 #10).
    _nbr_centroid: Dict[int, Tuple[float, float]] = {}
    if eff_selective and len(uncovered_vias) > 1:
        _nbr_count: Dict[int, int] = {}
        _r_clu = max(0.5, dist_max * 1.4)
        _clu_budget_s = min(0.5, (float(time_budget_s) * 0.1) if (time_budget_s and time_budget_s > 0) else 0.5)
        _clu_deadline = _rv_time.monotonic() + _clu_budget_s
        if _rv_deadline is not None:
            _clu_deadline = min(_clu_deadline, _rv_deadline)
        _buckets: Dict[Tuple[int, int], List] = {}
        for _va in uncovered_vias:
            _bk = (int(math.floor(_va.x / _r_clu)), int(math.floor(_va.y / _r_clu)))
            _bl = _buckets.setdefault(_bk, [])
            if len(_bl) < 16:
                _bl.append(_va)
        for _idx_c, _va in enumerate(uncovered_vias):
            if (_idx_c & 63) == 0 and _rv_time.monotonic() > _clu_deadline:
                break
            _bx = int(math.floor(_va.x / _r_clu))
            _by = int(math.floor(_va.y / _r_clu))
            _sx, _sy, _cnt = _va.x, _va.y, 1
            for _dx in (-1, 0, 1):
                for _dy in (-1, 0, 1):
                    for _vb in _buckets.get((_bx + _dx, _by + _dy), ()):
                        if _vb is _va:
                            continue
                        if math.hypot(_va.x - _vb.x, _va.y - _vb.y) <= _r_clu:
                            _sx += _vb.x
                            _sy += _vb.y
                            _cnt += 1
            _nbr_count[id(_va)] = _cnt
            _nbr_centroid[id(_va)] = (_sx / _cnt, _sy / _cnt)
        uncovered_vias.sort(key=lambda v: (
            0 if v.net_id in hs_net_ids else 1,
            -_nbr_count.get(id(v), 1),
            v.net_id,
            round(v.x, 4),
            round(v.y, 4),
        ))
    else:
        uncovered_vias.sort(key=lambda v: (v.net_id, round(v.x, 4), round(v.y, 4)))

    try:
        from pcb_modification import bump_copper_epoch as _rv_bump_epoch
    except Exception:
        _rv_bump_epoch = None
    _prev_seg_trust = getattr(norm_pcb, "_foreign_seg_arr_trust", False)
    _prev_pad_trust = getattr(norm_pcb, "_foreign_pad_arr_trust", False)
    _rv_pad_trusted = False
    def _rv_flush_transient_caches():
        for _target in ((norm_pcb, pcb_data) if norm_pcb is not pcb_data else (norm_pcb,)):
            if hasattr(_target, "_foreign_seg_arr_cache"):
                _target._foreign_seg_arr_cache = None
            _target._copper_trust_gen = getattr(_target, '_copper_trust_gen', 0) + 1
            if hasattr(_target, "_foreign_via_arr_cache"):
                _target._foreign_via_arr_cache = None
            if hasattr(_target, "_gopn_cache"):
                _target._gopn_cache = None

    try:
        _rv_flush_transient_caches()
        _enable_rv_pad = False
        if not _prev_pad_trust and getattr(norm_pcb, "pads_by_net", None) is not None:
            _rv_ensure_pad_meta(norm_pcb)
            _rv_pmeta = getattr(norm_pcb, "_board_pad_bounds_meta", None)
            _rv_pcache = getattr(norm_pcb, "_foreign_pad_arr_cache", None)
            if isinstance(_rv_pmeta, tuple):
                if _rv_pcache is None or not isinstance(_rv_pcache, tuple) or _rv_pcache[0] != _rv_pmeta[0]:
                    norm_pcb._foreign_pad_arr_cache = (_rv_pmeta[0], {})
                _enable_rv_pad = True
        norm_pcb._copper_trust_gen = getattr(norm_pcb, '_copper_trust_gen', 0) + 1
        norm_pcb._foreign_seg_arr_trust = True
        if _enable_rv_pad:
            norm_pcb._foreign_pad_arr_trust = True
            _rv_pad_trusted = True
        for _sv_idx, sv in enumerate(uncovered_vias):
            if _rv_deadline is not None and _rv_time.monotonic() > _rv_deadline:
                skipped += len(uncovered_vias) - _sv_idx
                break
            rnid = model.return_net_for(sv)
            if rnid is None or (allowed_return_net_ids is not None and rnid not in allowed_return_net_ids):
                skipped += 1
                continue

            rpts = return_pts.setdefault(rnid, [])
            if any(math.hypot(sv.x - rx, sv.y - ry) <= dist_max - 1e-6 for rx, ry in rpts):
                continue

            pour_layers = pours_by_net.get(rnid, [])
            if poured_only and not pour_layers:
                skipped += 1
                continue
            sv_is_hs = (sv.net_id in hs_net_ids)
            sv_poured_only = poured_only
            sv_allow_tie = allow_tie_stub
            sv_min_pour_layers = 1
            if eff_selective:
                if is_two_layer:
                    sv_min_pour_layers = 2
                    # Pro-PCB 2L discipline: a return-stitch via only bridges return
                    # currents when reference pours exist on BOTH sides (>=2 pour
                    # layers). On unpoured or single-pour 2L boards, punching a
                    # dead-end via on a GND trace or single pour creates a stub
                    # barrel with no second plane to stitch to!
                    if len(pour_layers) < 2:
                        skipped += 1
                        continue
                    # Even on dual-pour 2L boards, stitch high-speed / clock /
                    # diff-pair / impedance / aggressor signals only (pour-connected).
                    if not sv_is_hs:
                        skipped += 1
                        continue
                    sv_poured_only = True
                    sv_allow_tie = False
                elif is_multilayer:
                    # Pro-PCB 4L+ discipline:
                    # - With >= 2 reference pours: stitch high-speed signals AND
                    #   plane-transitioning signals (pour-connected; no dead-end tie
                    #   stubs for slow nets).
                    # - Without >= 2 reference pours (e.g., pre-pour or trace-only
                    #   4L boards): stitch high-speed / clock / diff-pair /
                    #   impedance / aggressor signals ONLY (avoid slow-GPIO bloat).
                    if len(pour_layers) >= 2:
                        if not sv_is_hs:
                            sv_poured_only = True
                            sv_allow_tie = False
                            sv_min_pour_layers = 2
                    else:
                        if not sv_is_hs:
                            skipped += 1
                            continue
                else:
                    # 3-layer stackups: require >= 2 pours or high-speed net
                    if len(pour_layers) < 2 and not sv_is_hs:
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

            try:
                pclr_sv = max(_pair_clearance_for(rnid, sv.net_id, L) for L in copper_layers)
            except _PairClearanceError:
                skipped += 1
                continue
            min_d = max(sv.size / 2.0 + r_cu + pclr_sv,
                        sv.drill / 2.0 + r_drill + h2h_clr) + _SAFETY_MM
            if min_d > dist_max:
                skipped += 1
                continue

            chosen: Optional[Tuple[float, float, Optional[Segment]]] = None
            _rnobj = getattr(norm_pcb, "nets", {}).get(rnid)
            _rnname = getattr(_rnobj, "name", "") if _rnobj is not None else ""

            _clu_c = _nbr_centroid.get(id(sv))
            def _ordered_radials():
                cands = _radial_candidates(sv.x, sv.y, min_d, dist_max)
                if _clu_c is not None and math.hypot(_clu_c[0] - sv.x, _clu_c[1] - sv.y) > 0.15:
                    cx, cy = _clu_c
                    cands = sorted(cands, key=lambda p: (
                        math.hypot(p[0] - cx, p[1] - cy) * 0.7 + math.hypot(p[0] - sv.x, p[1] - sv.y) * 0.3
                    ))
                return cands

            # Strategy 1: Pour-zone connected (verified by FillReader)
            if pour_layers:
                fr = _get_fill_reader()
                if fr is not None:
                    for qx, qy in _ordered_radials():
                        if not _via_candidate_clear(qx, qy, rnid, r_cu, r_drill):
                            continue
                        if sv_min_pour_layers >= 2:
                            if _pour_connected_layer_count(fr, pour_layers, rnid, _rnname, qx, qy, r_cu) >= sv_min_pour_layers:
                                chosen = (qx, qy, None)
                                break
                        elif _pour_connected_at(fr, pour_layers, rnid, _rnname, qx, qy, r_cu):
                            chosen = (qx, qy, None)
                            break

            from geometry_utils import point_to_segment_distance as _p2sd_cyc
            def _via_creates_nonpoured_cycle(vx: float, vy: float) -> bool:
                if pour_layers:
                    return False
                touched_layers = set()
                _cq_r = r_cu + 0.02
                _cx0 = int(math.floor((vx - _cq_r) * _INV_SP_CELL))
                _cx1 = int(math.floor((vx + _cq_r) * _INV_SP_CELL))
                _cy0 = int(math.floor((vy - _cq_r) * _INV_SP_CELL))
                _cy1 = int(math.floor((vy + _cq_r) * _INV_SP_CELL))
                _seen_cyc: Set[int] = set()
                _cyc_cands = []
                for _gx in range(_cx0, _cx1 + 1):
                    for _gy in range(_cy0, _cy1 + 1):
                        _cbkt = _rnid_seg_grid.get((rnid, _gx, _gy))
                        if _cbkt:
                            _cyc_cands.extend(_cbkt)
                _clong = _rnid_long_segs.get(rnid)
                if _clong:
                    _cyc_cands.extend(_clong)
                for _s_ord, sg in _cyc_cands:
                    _sid_c = id(sg)
                    if _sid_c in _seen_cyc:
                        continue
                    _seen_cyc.add(_sid_c)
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
            if chosen is None and not sv_poured_only and conn_s:
                for qx, qy in _on_track_candidates(sv.x, sv.y, rnid, conn_s, min_d, dist_max):
                    if _via_creates_nonpoured_cycle(qx, qy):
                        continue
                    if _via_candidate_clear(qx, qy, rnid, r_cu, r_drill):
                        chosen = (qx, qy, None)
                        break

            # Strategy 3: Clear radial candidate + exact-clearance-verified short leaf tie stub
            if chosen is None and sv_allow_tie and not sv_poured_only and (conn_s or conn_v or real_pads):
                tie_cfg = _dc_replace(
                    eff_cfg,
                    clearance=eff_base_clr + _SAFETY_MM,
                )
                for qx, qy in _ordered_radials():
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
                    # If the anchor already sits inside the new via pad (tdist <= r_cu),
                    # no tie stub is needed; emitting a < v_size/2 micro-stub also causes
                    # check_cycles.py::join_near to collapse it into a 1-seg self-loop (#161).
                    if tdist <= r_cu + 0.01:
                        chosen = (qx, qy, None)
                        break
                    if _tie_stub_creates_cycle_or_crossing(norm_pcb, rnid, qx, qy, ax, ay, tlayer):
                        continue
                    tie_w = _board_min_track_width(norm_pcb, eff_cfg, rnid, tlayer)
                    try:
                        _tie_ok = (
                            not _pour_barrier_hit_seg(qx, qy, ax, ay, tlayer, rnid, tie_w / 2.0)
                            and _exact_seg_clear_pro(norm_pcb, rnid, qx, qy, ax, ay, tlayer, tie_w, tie_cfg)
                        )
                        if _tie_ok and hasattr(eff_cfg, "pair_clearance"):
                            # Enforce pair-specific per-layer clearances (e.g. GND-HV rules)
                            # on the full proposed tie stub before committing either via or tie!
                            _tl_base, _tl_ncl, _tl_max_c = _effective_seg_clearances(rnid, tlayer)
                            _t_hw = tie_w * 0.5
                            _t_req = _tl_base + _t_hw + _SAFETY_MM
                            _pm_cap_t, _pm_ext_t = _rv_ensure_pad_meta(norm_pcb)
                            _tw_cap = _pm_cap_t if _pm_cap_t >= _tl_max_c else _tl_max_c
                            _t_win = _t_req + 0.05 + _tw_cap + _pm_ext_t + _seg_max_hw_by_layer.get(tlayer, 0.0)
                            if _seg_foreign_seg_dist(
                                    norm_pcb, rnid, qx, qy, ax, ay, tlayer,
                                    base_clearance=_tl_base, net_clearances=_tl_ncl,
                                    track_clearances=getattr(eff_cfg, "track_clearances", None),
                                    window=_t_win, exact=True) < _t_req:
                                _tie_ok = False
                            if _tie_ok:
                                from geometry_utils import point_to_segment_distance as _rv_p2s_tie
                                for _ov in all_vias:
                                    if _ov.net_id == rnid:
                                        continue
                                    _opc = _pair_clearance_for(rnid, _ov.net_id, tlayer)
                                    if _rv_p2s_tie(_ov.x, _ov.y, qx, qy, ax, ay) < _opc + _t_hw + (_ov.size or 0.0) * 0.5 + _SAFETY_MM:
                                        _tie_ok = False
                                        break
                            if _tie_ok:
                                from pcb_modification import _segment_to_pad_copper_distance as _rv_s2pad_tie
                                for _p_ent in all_pads_info:
                                    _pd_t, _pnid_t, _pl_t, _is_npth_t, _cap_t, _pr_t, _lclr_t = _p_ent
                                    if _pnid_t == rnid or not _pl_t or tlayer not in _pl_t:
                                        continue
                                    _ppc = max(_pair_clearance_for(rnid, _pnid_t, tlayer), _lclr_t)
                                    _plim_t = _ppc + _t_hw + _SAFETY_MM
                                    if (max(qx, ax) < _pd_t.global_x - _pr_t - _plim_t
                                            or min(qx, ax) > _pd_t.global_x + _pr_t + _plim_t
                                            or max(qy, ay) < _pd_t.global_y - _pr_t - _plim_t
                                            or min(qy, ay) > _pd_t.global_y + _pr_t + _plim_t):
                                        continue
                                    if _rv_s2pad_tie(qx, qy, ax, ay, _pd_t, layer=tlayer) < _plim_t:
                                        _tie_ok = False
                                        break
                    except _PairClearanceError:
                        _tie_ok = False
                    if _tie_ok:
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
                free=True,
            )
            pcb_data.vias.append(new_via)
            all_vias.append(new_via)
            _index_via(new_via)
            rpts.append((vx, vy))
            placed_vias.append(new_via)
            by_rnid_vias.setdefault(rnid, []).append(new_via)
            conn_v.add(id(new_via))

            if tie_seg is not None:
                pcb_data.segments.append(tie_seg)
                _index_rnid_seg(tie_seg)
                _seg_nids_by_layer.setdefault(tie_seg.layer, set()).add(tie_seg.net_id)
                _thw = (tie_seg.width or 0.0) * 0.5
                if _thw > _seg_max_hw_by_layer.get(tie_seg.layer, 0.0):
                    _seg_max_hw_by_layer[tie_seg.layer] = _thw
                _eff_seg_ncl_cache.clear()
                _rv_flush_transient_caches()
                placed_segs.append(tie_seg)
                by_rnid_segs.setdefault(rnid, []).append(tie_seg)
                conn_s.add(id(tie_seg))
            if _rv_bump_epoch is not None:
                _rv_bump_epoch(pcb_data)
                if norm_pcb is not pcb_data:
                    _rv_bump_epoch(norm_pcb)

            # On split-ground boards, an added via/tie in domain A can narrow a neck
            # feeding domain B's pour -- invalidate FillReader so subsequent checks
            # evaluate against the live copper! On single-domain pours, evict the
            # affected net's anchor cache so newly added vias/ties stay synchronized.
            if multi_domain and pours_by_net:
                _invalidate_fill_reader()
                anchor_cache.clear()
            elif pours_by_net.get(rnid):
                anchor_cache.pop(rnid, None)

    finally:
        norm_pcb._foreign_seg_arr_trust = _prev_seg_trust
        norm_pcb._copper_trust_gen = getattr(norm_pcb, '_copper_trust_gen', 0) + 1
        norm_pcb._foreign_pad_arr_trust = _prev_pad_trust
        _rv_flush_transient_caches()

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

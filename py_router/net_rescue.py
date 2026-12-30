"""Last-chance per-net fine-parameter rescue pass (issues #331 / #371).

Runs at the very end of batch_route, after the main loop, the rip-up ladder,
the reroute loop, Phase 3 tap completion and the #134 recovery have all had
their shot. Any net still failed outright (no result) or partially connected
(failed pads) gets a SCOPED retry at finer parameters:

  rung 0   - the run's own width/clearance at a finer grid (pure grid-
             resolution failures route cleanly here: rp2350_fpga_eensy
             /T8F49I2X/R failed at 0.05 and routed at 0.025 unchanged)
  rung 1.. - fab-floor track width with the clearance stepped down from
             nominal toward the fab floor (#371: the neck-down ladder was
             power-net-only; a below-layer-width retry gains nothing on the
             shared obstacle map because its inflation is baked at the layer
             width, so the neck-down needs this rebuilt scoped map anyway)
             A power net keeps its requested width on these rungs and is
             necked to the fab-floor width only where that width is blocked
             (#1033), as the main router does.

Design constraints (#331/#371 review):
  - Local joins route through free space and must reduce the pad-bearing
    component count. A second pass tries ordinary misses in fit windows
    and may exchange eligible copper routed this run. Those changes ship
    together only if the target closes and donors and pours are preserved.
  - Scoped, never board-global: a fresh obstacle map is built on a small
    window around the remaining GAP (the #329/#134 partial restores mean
    the gap is usually a short missing link, not the whole net).
    Board-global 0.025 is ~9M cells/layer and would exhaust memory. The
    compute limits (grid, window margin, cell budget, max attempts) are
    the RESCUE_* constants in routing_defaults. Gap LENGTH is deliberately
    unbounded (#516): the cell budget is what bounds compute — a longer
    gap gets a coarser grid, not a bigger search. A WIDE net's rung is
    bounded the same way (RESCUE_MAX_MARGIN_CELLS, _bound_rung_margin): its
    width rides the search as a track margin whose cost grows with its
    square, so a rung whose margin is too wide gets a coarser grid -- never
    coarser than the run's own.
  - Always on, no flags: lives inside batch_route so the CLI and the GUI
    plugin share it (CLAUDE.md parity rule). Set KICAD_NET_RESCUE=0 to
    disable for A/B debugging.
  - Every below-nominal clearance actually routed is recorded in the
    clearance ledger, so check_drc grades at the true floor (#226).
"""

import env_knobs
import contextlib
import copy
import math
import os
import collections as _c
import time
from contextvars import ContextVar
from dataclasses import replace
from typing import Dict, List, Optional, Tuple

import routing_defaults as defaults
from geometry_utils import UnionFind
from routing_state import record_net_event
from terminal_colors import RED, GREEN, YELLOW, RESET
from keep_away import stamp_keep_away   # #1146


# ---------------------------------------------------------------------------
# NOTE: the PCBData annotations below are STRINGS on purpose. net_rescue does
# not import PCBData at module level (it imports Segment/Via lazily INSIDE a
# function to avoid an import cycle), and Python evaluates annotations at `def`
# time before 3.14. So a bare `pcb_data: PCBData` here raises NameError the
# moment this module is imported under KiCad's bundled python -- 3.9.13, where
# annotations are eager -- while passing silently on the CLI's 3.14, where
# PEP 649 makes them lazy. That asymmetry took GUI signal routing to ZERO copper
# while the CLI stayed perfect (#805 parity regression, f2100875).
#
# #666 would-short guard helpers, ported verbatim from bus622-take2's
# bus_terminal.py (c3725b31). That module does not exist on main, and the guard
# below is the portable half of that commit -- its other half (an unyield
# refcount leak) lives in bus_terminal and has no counterpart here; the SAME
# bug class on main was fixed separately in single_ended_loop._stub_swap_rescue.
#
# Ported rather than re-expressed with main's _seg_foreign_*_dist helpers: those
# are POINT-based for pads, so rebuilding the leg check on them would change the
# guard's semantics. Verbatim keeps the behaviour the branch measured.
def _pt_seg_d(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((px - x1) * dx
                                               + (py - y1) * dy) / L2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _seg_seg_d(x1, y1, x2, y2, u1, v1, u2, v2):
    """Segment-segment distance, 0 when they properly intersect.
    Endpoint distances alone are BLIND to a crossing (two legs crossed
    mid-span with every endpoint 0.5mm clear -- shipped an F.Cu short,
    h1_8 SA10xSDQ5)."""
    d1x, d1y = x2 - x1, y2 - y1
    d2x, d2y = u2 - u1, v2 - v1
    denom = d1x * d2y - d1y * d2x
    if abs(denom) > 1e-12:
        t = ((u1 - x1) * d2y - (v1 - y1) * d2x) / denom
        s = ((u1 - x1) * d1y - (v1 - y1) * d1x) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= s <= 1.0:
            return 0.0
    return min(_pt_seg_d(u1, v1, x1, y1, x2, y2),
               _pt_seg_d(u2, v2, x1, y1, x2, y2),
               _pt_seg_d(x1, y1, u1, v1, u2, v2),
               _pt_seg_d(x2, y2, u1, v1, u2, v2))


def _leg_clear(pcb_data: "PCBData", pts: List[Tuple[float, float]],
               layer: str, width: float, clearance: float,
               net_id: int, config=None) -> bool:
    """Exact clearance check of the leg polyline against real geometry --
    the fanout _seg_conflict pattern, standalone over pcb_data. Foreign
    pads (their true shape radius for circles, circumscribed for rects),
    foreign same-layer segments, and all via barrels are checked; own-net
    copper and pads are exempt (the leg lands ON the own ball).

    With a `config`, each foreign item is priced at the clearance check_drc
    grades the pair at on `layer` (#1136: `config.pair_clearance` /
    `pad_pair_clearance_before_override`), starting from `clearance`; without
    one, at `clearance`."""
    hw = width / 2.0
    if config is None or config.pair_clearance_inert():
        def _pad_c(p):
            return clearance

        def _cu_c(other_net, kind):
            return clearance
    else:
        def _pad_c(p):
            return config.pad_pair_clearance_before_override(
                p, net_id, layer, base=clearance)

        def _cu_c(other_net, kind):
            return config.pair_clearance(net_id, other_net, layer, kind=kind,
                                         base=clearance)
    for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
        for fp in pcb_data.footprints.values():
            for p in fp.pads:
                if p.net_id == net_id:
                    continue
                if getattr(p, 'drill', 0):
                    r = max(p.size_x, p.size_y) / 2.0
                elif layer in p.layers:
                    if p.shape == 'circle':
                        r = p.size_x / 2.0
                    else:
                        r = math.hypot(p.size_x, p.size_y) / 2.0
                else:
                    continue
                if _pt_seg_d(p.global_x, p.global_y, x1, y1, x2, y2) \
                        < r + hw + _pad_c(p) - 1e-6:
                    return False
        for s in pcb_data.segments:
            if s.net_id == net_id or s.layer != layer:
                continue
            if _seg_seg_d(x1, y1, x2, y2, s.start_x, s.start_y,
                          s.end_x, s.end_y) \
                    < s.width / 2.0 + hw + _cu_c(s.net_id, 'track') - 1e-6:
                return False
        for v in pcb_data.vias:
            if v.net_id == net_id:
                continue
            if _pt_seg_d(v.x, v.y, x1, y1, x2, y2) \
                    < v.size / 2.0 + hw + _cu_c(v.net_id, 'layer') - 1e-6:
                return False
    return True


def _via_site_clear(pcb_data: "PCBData", x: float, y: float, config,
                    net_id: int) -> bool:
    """Exact via-landing check for a planned dive pocket: the via's
    copper pad must clear foreign copper on BOTH outer layers, and its
    drill must keep hole-to-hole distance from every foreign drill
    (vias and thru/NPTH pads). Own-net copper is exempt (the dive
    starts on the own ball's jog). Each foreign item's copper is priced
    at the clearance check_drc grades the pair at (#1136): the stack
    against a via, the track's layer against a track, the copper the two
    share against a pad; `config.clearance` on a board that declares no
    class and no .kicad_dru rule."""
    vr = (getattr(config, 'via_size', 0.6) or 0.6) / 2.0
    vd = (getattr(config, 'via_drill', 0.3) or 0.3) / 2.0
    h2h = getattr(config, 'hole_to_hole_clearance', 0.2) or 0.2
    clr = config.clearance
    _inert = config.pair_clearance_inert()
    for v in pcb_data.vias:
        d = math.hypot(x - v.x, y - v.y)
        if v.net_id != net_id:
            if d < vr + v.size / 2.0 + config.pair_clearance(
                    net_id, v.net_id, kind='stack'):
                return False
        # #671: the DRILL check is NOT net-aware. Copper clearance is exempt
        # between same-net items -- two barrels of one net may touch -- but a
        # hole-to-hole minimum is a mechanical fab rule and applies to every
        # pair of drills on the board. _via_drill_exclusion_radius states the
        # same rule in single_ended_routing: "same-net vias may touch copper but
        # not drills". Skipping same-net vias here let a rescue via land inside
        # hole-to-hole of its OWN net's barrel, which KiCad flags.
        if d < vd + (v.drill or 0.0) / 2.0 + h2h:
            return False
    for fp in pcb_data.footprints.values():
        for p in fp.pads:
            # Drill hole-to-hole first: same rule as the vias above, so an
            # own-net THT pad's hole constrains this via too (#671).
            if p.drill and p.drill > 0:
                hx = p.hole_x if p.hole_x is not None else p.global_x
                hy = p.hole_y if p.hole_y is not None else p.global_y
                if math.hypot(x - hx, y - hy) < vd + p.drill / 2.0 + h2h:
                    return False
            if p.net_id == net_id:
                continue
            if p.pad_type == 'np_thru_hole':
                continue
            dx = max(abs(x - p.global_x) - p.size_x / 2.0, 0.0)
            dy = max(abs(y - p.global_y) - p.size_y / 2.0, 0.0)
            if math.hypot(dx, dy) < vr + (
                    clr if _inert else
                    config.pad_pair_clearance_before_override(p, net_id)):
                return False
    for s in pcb_data.segments:
        if s.net_id == net_id:
            continue
        vx, vy = s.end_x - s.start_x, s.end_y - s.start_y
        L2 = vx * vx + vy * vy
        t = 0.0 if L2 < 1e-12 else max(
            0.0, min(1.0, ((x - s.start_x) * vx
                           + (y - s.start_y) * vy) / L2))
        d = math.hypot(x - (s.start_x + t * vx),
                       y - (s.start_y + t * vy))
        if d < vr + s.width / 2.0 + config.pair_clearance(
                net_id, s.net_id, s.layer):
            return False
    return True


def _drills_too_close(vias, hole_to_hole: float) -> bool:
    """True if any two of `vias` sit inside the drill hole-to-hole minimum
    of each other (#1070). Net-blind like the rule: every pair of holes."""
    h2h = hole_to_hole or 0.0
    if h2h <= 0:
        return False
    for i in range(len(vias)):
        a = vias[i]
        for b in vias[i + 1:]:
            if (math.hypot(a.x - b.x, a.y - b.y)
                    < ((a.drill or 0.0) + (b.drill or 0.0)) / 2.0 + h2h):
                return True
    return False


def escape_has_routable_layer(pad, config) -> bool:
    """Whether a #666 escape for `pad` could join two layers this run routes.

    An escape lays its dogbone trace on the pad's own layer and a via whose
    only purpose is ANOTHER layer. A run restricted by --layers carries the
    board's other copper layers in `config.layers` at FORBIDDEN cost (< 0):
    they block, and a through via may span them, but nothing is routed on
    them. So when the pad's layer is forbidden, or is the only routable
    layer, an escape can only lay copper whose purpose is a forbidden layer:
    the via reaches no routed copper, and the failed net it was laid for
    ships it (#1260: `--layers F.Cu` left a via-in-pad down to B.Cu on each
    of SIG's pads). A through via between two routable layers that happens
    to span a forbidden one is still allowed."""
    from net_queries import expand_pad_layers
    routable = {l for l, c in zip(config.layers, config.get_layer_costs())
                if c >= 0}
    own = set(expand_pad_layers(pad.layers or [], list(config.layers)))
    return bool(own & routable) and bool(routable - own)


def _withdraw_unused_escapes(pcb_data, net_id, tap_results, config, log=print):
    """The #666 escape vias a now-connected net did not use, taken back out.

    An escape is laid BEFORE the gap routes, so they can start from a via
    with every layer; when the route that closed the net reached the pad on
    the pad's own layer instead, the escape via joins nothing across layers
    -- KiCad's via_dangling: its net's copper (tracks, pads, zones, its own
    dogbone trace included) reaches it on at most one layer -- and no cleanup
    pass removes it: the sweeps prune dead-end SEGMENTS and the vias those
    free, and a via in its pad has no segment of its own. Only the VIA goes
    here; a dogbone trace it leaves dead-ended is an ordinary dead end, which
    the post-route sweep prunes on a complete net. While the net is still
    open every escape is kept on purpose (the terrain later passes start
    from), so this runs only once the net is whole, and a via whose removal
    would split the net again stays."""
    from pcb_modification import _via_support_layers, bump_copper_epoch
    kept = []
    for r in tap_results:
        segs = [x for x in pcb_data.segments if x.net_id == net_id]
        pads = pcb_data.pads_by_net.get(net_id, [])
        zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
                 if z.net_id == net_id]
        dangling = {id(v) for v in r.get('new_vias', [])
                    if len(_via_support_layers(v, segs, pads, zones,
                                               config.layers)) <= 1}
        if not dangling:
            kept.append(r)
            continue
        before = list(pcb_data.vias)
        pcb_data.vias[:] = [v for v in before if id(v) not in dangling]
        bump_copper_epoch(pcb_data)
        if _net_component_info(pcb_data, net_id)[0] > 1:
            pcb_data.vias[:] = before                   # it was needed
            bump_copper_epoch(pcb_data)
            kept.append(r)
            continue
        log(f"    bare-ball escape via withdrawn: it joins nothing across "
              f"layers ({len(dangling)} via(s)) (#666)")
        r = dict(r, new_vias=[v for v in r.get('new_vias', [])
                              if id(v) not in dangling])
        if r['new_segments'] or r['new_vias']:
            kept.append(r)
    return kept


def _rescue_pt_seg_d(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    L2 = dx * dx + dy * dy
    t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((px - x1) * dx
                                               + (py - y1) * dy) / L2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _rescue_seg_seg_d(x1, y1, x2, y2, u1, v1, u2, v2):
    """Segment-segment distance, 0 when they properly intersect.
    Endpoint distances alone are BLIND to a crossing (two legs crossed
    mid-span with every endpoint 0.5mm clear -- shipped an F.Cu short)."""
    d1x, d1y = x2 - x1, y2 - y1
    d2x, d2y = u2 - u1, v2 - v1
    denom = d1x * d2y - d1y * d2x
    if abs(denom) > 1e-12:
        t = ((u1 - x1) * d2y - (v1 - y1) * d2x) / denom
        s = ((u1 - x1) * d1y - (v1 - y1) * d1x) / denom
        if 0.0 <= t <= 1.0 and 0.0 <= s <= 1.0:
            return 0.0
    return min(_rescue_pt_seg_d(u1, v1, x1, y1, x2, y2),
               _rescue_pt_seg_d(u2, v2, x1, y1, x2, y2),
               _rescue_pt_seg_d(x1, y1, u1, v1, u2, v2),
               _rescue_pt_seg_d(x2, y2, u1, v1, u2, v2))


def _rescue_escape_clear(pcb_data, segs, vias, config, net_id):
    """Would-short guard (#468 doctrine, rescue-escape edition):
    generate_bga_fanout's conflict model covers balls/teeth/passives,
    NOT this run's routed tracks -- at rescue time the board is ROUTED,
    and an unchecked escape ships a short (measured glasgow_revC:
    /FLAGB's U30.K5 fanout-rescue escape crossed /CLKREF's F.Cu diagonal
    at (79.412,94.412), 5 overlaps + 1 crossing DRC). Exact-check every
    emitted seg and via against foreign copper; decline the escape like
    any other no-escape outcome rather than ship it."""
    hw = config.track_width / 2.0
    for s in segs:
        for pad_net, pads in (getattr(pcb_data, 'pads_by_net', None)
                              or {}).items():
            if pad_net == net_id:
                continue
            for p in pads:
                if getattr(p, 'drill', 0):
                    r = max(p.size_x, p.size_y) / 2.0
                elif s.layer in p.layers:
                    r = (p.size_x / 2.0 if p.shape == 'circle'
                         else math.hypot(p.size_x, p.size_y) / 2.0)
                else:
                    continue
                if _rescue_pt_seg_d(p.global_x, p.global_y,
                                    s.start_x, s.start_y,
                                    s.end_x, s.end_y) \
                        < r + hw + config.clearance - 1e-6:
                    return 'seg-pad'
        for o in pcb_data.segments:
            if o.net_id == net_id or o.layer != s.layer:
                continue
            if _rescue_seg_seg_d(s.start_x, s.start_y, s.end_x, s.end_y,
                                 o.start_x, o.start_y,
                                 o.end_x, o.end_y) \
                    < o.width / 2.0 + hw + config.clearance - 1e-6:
                return 'seg-seg'
        for v in pcb_data.vias:
            if v.net_id == net_id:
                continue
            if _rescue_pt_seg_d(v.x, v.y, s.start_x, s.start_y,
                                s.end_x, s.end_y) \
                    < v.size / 2.0 + hw + config.clearance - 1e-6:
                return 'seg-via'
    vr = config.via_size / 2.0
    vd = config.via_drill / 2.0
    h2h = getattr(config, 'hole_to_hole_clearance', 0.2) or 0.2
    for v in vias:
        for o in pcb_data.vias:
            if o.net_id == net_id:
                continue
            d = math.hypot(v.x - o.x, v.y - o.y)
            if d < vr + o.size / 2.0 + config.clearance:
                return 'via-via'
            if d < vd + o.drill / 2.0 + h2h:
                return 'via-h2h'
        for fp in pcb_data.footprints.values():
            for p in fp.pads:
                if p.net_id == net_id:
                    continue
                if p.drill and p.drill > 0:
                    hx = p.hole_x if p.hole_x is not None else p.global_x
                    hy = p.hole_y if p.hole_y is not None else p.global_y
                    if math.hypot(v.x - hx, v.y - hy) < vd + p.drill / 2.0 + h2h:
                        return 'via-h2h-pad'
                if p.pad_type == 'np_thru_hole':
                    continue
                dx = max(abs(v.x - p.global_x) - p.size_x / 2.0, 0.0)
                dy = max(abs(v.y - p.global_y) - p.size_y / 2.0, 0.0)
                if math.hypot(dx, dy) < vr + config.clearance:
                    return 'via-pad'
        for o in pcb_data.segments:
            if o.net_id == net_id:
                continue
            if _rescue_pt_seg_d(v.x, v.y, o.start_x, o.start_y,
                                o.end_x, o.end_y) \
                    < vr + o.width / 2.0 + config.clearance:
                return 'via-seg'
    return None


def _net_copper_buckets(pcb_data):
    """Epoch- and identity-keyed per-net copper buckets for fast _net_component_info."""
    segs = pcb_data.segments
    vias = pcb_data.vias
    zones = getattr(pcb_data, 'zones', None) or ()
    key = (
        getattr(pcb_data, '_copper_epoch', 0),
        id(segs), len(segs),
        id(segs[0]) if segs else 0,
        id(segs[len(segs) >> 1]) if segs else 0,
        id(segs[-1]) if segs else 0,
        id(vias), len(vias),
        id(vias[0]) if vias else 0,
        id(vias[len(vias) >> 1]) if vias else 0,
        id(vias[-1]) if vias else 0,
        id(zones), len(zones),
    )
    cached = getattr(pcb_data, '_nr_copper_buckets', None)
    if cached is not None and cached[0] == key:
        return cached[1], cached[2], cached[3]
    by_s = {}
    for s in segs:
        by_s.setdefault(s.net_id, []).append(s)
    by_v = {}
    for v in vias:
        by_v.setdefault(v.net_id, []).append(v)
    by_z = {}
    for z in zones:
        by_z.setdefault(z.net_id, []).append(z)
    try:
        pcb_data._nr_copper_buckets = (key, by_s, by_v, by_z)
    except Exception:
        pass
    return by_s, by_v, by_z


def _net_component_info(pcb_data, net_id):
    """Connected components of a net's pads+copper on the REAL board.

    Uses the authoritative overlap-aware connectivity graph (cap overlap,
    T-junctions, zones, via-in-pad all count - the same definition the final
    grading uses, #317). Returns (num_pad_components, comp_points, comp_pads):
      comp_points: {component id -> [(x, y), ...]} pad centers plus that
                   component's segment endpoints (candidate join points)
      comp_pads:   {component id -> [Pad, ...]}
    Copper-only islands (no pad) are not counted as components; a pad that
    cannot be tied to any copper gets its own unique (negative) component.
    """
    from check_connected import check_net_connectivity

    _by_s, _by_v, _by_z = _net_copper_buckets(pcb_data)
    net_segments = _by_s.get(net_id, [])
    net_vias = _by_v.get(net_id, [])
    net_zones = _by_z.get(net_id, [])
    net_pads = pcb_data.pads_by_net.get(net_id, [])

    res = check_net_connectivity(net_id, net_segments, net_vias, net_pads,
                                 net_zones, return_graph=True,
                                 pcb_data=pcb_data)
    graph = res.get('graph') or {}
    uf = UnionFind()
    for a, b in graph.get('edges', []):
        uf.union(a, b)

    pad_repr = graph.get('pad_index_repr', {})
    comp_points: Dict[int, List[Tuple[float, float]]] = {}
    comp_pads: Dict[int, list] = {}
    next_unique = -1
    for idx, pad in enumerate(net_pads):
        rep = pad_repr.get(idx)
        if rep is not None:
            cid = uf.find(rep)
        else:
            cid = next_unique
            next_unique -= 1
        # #1279: a sense pad is never a join point (its branch joins the
        # net at the join pad only); it still counts toward its component.
        pts = comp_points.setdefault(cid, [])
        if not pad.sense:
            pts.append((pad.global_x, pad.global_y))
        comp_pads.setdefault(cid, []).append(pad)
    # Segment endpoints of PAD-bearing components are join points too (the
    # gap usually ends at a stub tip, not at the far pad - bitaxe RST_N's
    # remaining gap was 0.25mm off the pad while the trunk crossed the board).
    for si, seg in enumerate(net_segments):
        cid = uf.find(2 * si)  # segment i's endpoints are point ids 2i/2i+1
        if cid in comp_pads and not seg.sense:
            comp_points[cid].append((seg.start_x, seg.start_y))
            comp_points[cid].append((seg.end_x, seg.end_y))
    # #545 F11: the components' VIAS are join points too (graph-authoritative
    # membership, so via-in-pad-only islands and mid-track stitching vias
    # count). Without them _closest_pair measured pad-to-pad / endpoint-to-
    # endpoint only, overstating the true copper gap -- which inflates `half`
    # in _attempt_edge and makes _choose_grid pick a COARSER rescue grid,
    # the opposite of what a tight rescue wants. Vias only, per #545 scope
    # (no zone join points).
    for vidx, vpid in (graph.get('via_index_repr') or {}).items():
        cid = uf.find(vpid)
        if cid in comp_pads:
            try:
                _v = net_vias[vidx]
            except (IndexError, TypeError):
                continue
            if not _v.sense:
                comp_points[cid].append((_v.x, _v.y))
    return len(comp_pads), comp_points, comp_pads


import contextvars as _contextvars
_RECONCILE_DEADLINE: _contextvars.ContextVar = _contextvars.ContextVar(
    '_reconcile_deadline', default=None
)


def _padless_copper_ids(pcb_data, net_id):
    """Return (frozenset(seg_ids), frozenset(via_ids)) of copper detached from all pads/zones."""
    from check_connected import check_net_connectivity

    _by_s, _by_v, _by_z = _net_copper_buckets(pcb_data)
    net_segments = _by_s.get(net_id, [])
    net_vias = _by_v.get(net_id, [])
    net_zones = _by_z.get(net_id, [])
    if not net_segments and not net_vias:
        return frozenset(), frozenset()
    net_pads = pcb_data.pads_by_net.get(net_id, [])
    res = check_net_connectivity(net_id, net_segments, net_vias, net_pads,
                                 net_zones, return_graph=True,
                                 pcb_data=pcb_data)
    graph = res.get('graph') or {}
    uf = UnionFind()
    for a, b in graph.get('edges', []) or ():
        uf.union(a, b)
    live = (
        {uf.find(rep) for rep in (graph.get('pad_index_repr') or {}).values()}
        | {uf.find(rep) for rep in (graph.get('zone_index_repr') or {}).values()}
    )
    padless_s = set()
    for si, seg in enumerate(net_segments):
        if getattr(seg, 'graphic', False):
            continue
        if uf.find(2 * si) not in live:
            padless_s.add(id(seg))
    via_repr = graph.get('via_index_repr') or {}
    padless_v = set()
    for vi, v in enumerate(net_vias):
        rep = via_repr.get(vi)
        if rep is None or uf.find(rep) not in live:
            padless_v.add(id(v))
    return frozenset(padless_s), frozenset(padless_v)


def _reconcile_remaining_s():
    """Remaining monotonic seconds on _RECONCILE_DEADLINE, or None if unset."""
    _dl = _RECONCILE_DEADLINE.get()
    if _dl is None:
        return None
    return max(0.0, float(_dl) - time.monotonic())


def _main_component(comp_pads):
    """Deterministic 'biggest' component: most pads, ties by smallest id."""
    return sorted(comp_pads.items(), key=lambda kv: (-len(kv[1]), kv[0]))[0][0]


def _sampled(points, cap=300):
    if len(points) <= cap:
        return points
    step = len(points) // cap + 1
    return points[::step]


def _closest_pair(points_a, points_b):
    """(dist, ax, ay, bx, by) of the closest pair, or None.

    Sweep item 10 (#625 follow-up): the 300x300 scalar hypot double loop ran
    per rescue attempt pass (~1-3 s per shattered net). A squared-distance
    broadcast NOMINATES the minimal pairs (math.hypot rounds up to ~1 ULP
    apart from sqrt(dx*dx+dy*dy)); the winners are recomputed with hypot in
    the loop's row-major order, preserving the strict first-minimum
    tie-break -- returns byte-identical."""
    sa = _sampled(points_a)
    sb = _sampled(points_b)
    if not sa or not sb:
        return None
    import numpy as np
    A = np.asarray(sa, dtype=np.float64)
    B = np.asarray(sb, dtype=np.float64)
    dx = A[:, 0][:, None] - B[:, 0][None, :]
    dy = A[:, 1][:, None] - B[:, 1][None, :]
    d2 = dx * dx + dy * dy
    m = d2.min()
    cand = np.nonzero((d2 <= m + 8 * np.spacing(m)).ravel())[0]
    nb = len(sb)
    best = None
    for k in cand:
        ax, ay = sa[k // nb]
        bx, by = sb[k % nb]
        d = math.hypot(ax - bx, ay - by)
        if best is None or d < best[0]:
            best = (d, ax, ay, bx, by)
    return best


def _pad_groups(comp_pads_dict):
    return [
        frozenset((p.component_ref, p.pad_number,
                   round(p.global_x, 4), round(p.global_y, 4))
                  for p in plist)
        for plist in (comp_pads_dict or {}).values() if plist
    ]


def _groups_preserved(before_groups, after_groups):
    return all(any(g <= ag for ag in after_groups) for g in before_groups)


def _rescue_gaps(points, pads):
    """Closest eligible component pair first, with the pad groups a join must unite.

    For 2 components this is identical to (main, other). For 3+ components on
    multi-island rails/buses, also considers closest non-main island pairs so a
    tight 0.5mm bridge between two neighboring islands is attempted before a
    25mm cross-board hop to `main` (Codex Audit 3 #5).
    """
    main = _main_component(pads)
    cids = sorted(pads.keys(), key=lambda c: (-len(pads[c]), c))
    gaps = []
    if len(cids) <= 2:
        for cid in cids:
            if cid != main:
                gap = _closest_pair(points[main], points[cid])
                if gap is not None:
                    gaps.append((gap, main, cid))
    else:
        # Always include (main, cid) pairs, plus all-pairs among top 16 components
        _seen_p = set()
        for cid in cids:
            if cid != main:
                gap = _closest_pair(points[main], points[cid])
                if gap is not None:
                    gaps.append((gap, main, cid))
                    _seen_p.add((min(main, cid), max(main, cid)))
        _pair_cids = cids[:16]
        for _i in range(len(_pair_cids)):
            _c1 = _pair_cids[_i]
            for _j in range(_i + 1, len(_pair_cids)):
                _c2 = _pair_cids[_j]
                # Never pair two bare single-pad islands (e.g. two boxed-in BGA
                # balls): require at least one side to be a multi-pad island.
                if len(pads[_c1]) <= 1 and len(pads[_c2]) <= 1:
                    continue
                _pk = (min(_c1, _c2), max(_c1, _c2))
                if _pk in _seen_p:
                    continue
                _seen_p.add(_pk)
                gap = _closest_pair(points[_c1], points[_c2])
                if gap is not None:
                    gaps.append((gap, _c1, _c2))
    for gap, c_a, c_b in sorted(gaps, key=lambda item: (item[0][0], 0 if item[1] == main else 1, item[2])):
        # Smaller component supplies island_points (for anchor-split targeting)
        _small = c_b if len(pads[c_b]) <= len(pads[c_a]) else c_a
        island_points = {(round(x, 3), round(y, 3)) for x, y in points[_small]}
        island_points.update((round(p.global_x, 3), round(p.global_y, 3)) for p in pads[_small])
        groups = _pad_groups({c_a: pads[c_a], c_b: pads[c_b]})
        yield tuple(gap[1:]), gap, island_points, groups[0] | groups[1]


def _scope_config_net_vias(cfg, net_id: int):
    """Restrict cfg.net_via_sizes to only ``net_id`` for single-net rescue.

    build_base_obstacle_map stamps a full recursive via-legality rung map for
    every distinct entry in config.net_via_sizes (#530). During single-net
    rescue, foreign nets' via sizes are never queried by ``net_id``, so
    retaining them rebuilds unused obstacle maps on every rescue rung.
    """
    nvs = getattr(cfg, 'net_via_sizes', None)
    if not nvs:
        return cfg
    scoped = {net_id: nvs[net_id]} if net_id in nvs else {}
    if len(scoped) == len(nvs):
        return cfg
    return replace(cfg, net_via_sizes=scoped)


def _point_in_ring(px: float, py: float, ring) -> bool:
    """Standard even-odd point-in-polygon test for a 2D ring."""
    inside = False
    n = len(ring)
    if n < 3:
        return False
    x1, y1 = ring[n - 1]
    for i in range(n):
        x2, y2 = ring[i]
        if ((y1 > py) != (y2 > py)) and (px < (x2 - x1) * (py - y1) / (y2 - y1) + x1):
            inside = not inside
        x1, y1 = x2, y2
    return inside


def _window_is_strictly_interior(pcb_data, window, pad: float) -> bool:
    """Exact sufficient test: True iff the expanded window [wx0-pad, wy0-pad,
    wx1+pad, wy1+pad] lies strictly inside the board outline and disjoint from
    every cutout and inner milled contour.

    When True, zero real board-edge / cutout obstacle cells can exist inside
    the fenced window [wx0, wy0, wx1, wy1], so build_base_obstacle_map can
    skip polygon-outline edge rasterization and per-pad edge-band ray-casting.
    """
    wbi = getattr(window, 'board_info', None)
    pbi = getattr(pcb_data, 'board_info', None)
    wbb = getattr(wbi, 'board_bounds', None) if wbi is not None else None
    if not wbb or pbi is None:
        return False
    wx0, wy0, wx1, wy1 = wbb
    pad = max(float(pad), 0.0)
    ex0, ey0, ex1, ey1 = wx0 - pad, wy0 - pad, wx1 + pad, wy1 + pad

    def _ring_bbox_overlaps(ring) -> bool:
        if not ring or len(ring) < 3:
            return True  # conservative
        rx0 = min(pt[0] for pt in ring)
        rx1 = max(pt[0] for pt in ring)
        ry0 = min(pt[1] for pt in ring)
        ry1 = max(pt[1] for pt in ring)
        return not (rx1 < ex0 or rx0 > ex1 or ry1 < ey0 or ry0 > ey1)

    for cutout in (getattr(pbi, 'board_cutouts', None) or ()):
        if _ring_bbox_overlaps(cutout):
            return False
    for contour in (getattr(pbi, 'board_edge_contours', None) or ()):
        if _ring_bbox_overlaps(contour):
            return False

    outlines = [o for o in (getattr(pbi, 'board_outlines', None) or ()) if len(o) >= 3]
    if not outlines:
        bo = getattr(pbi, 'board_outline', None)
        if bo and len(bo) >= 3:
            outlines = [bo]

    if outlines:
        # Check no outline edge bbox intersects the expanded window rectangle.
        # By Jordan Curve Theorem, if no boundary point lies in [ex0,ex1]x[ey0,ey1]
        # and one corner lies strictly inside an outer ring, the entire expanded
        # window lies strictly inside that ring at distance >= pad from all edges.
        for ring in outlines:
            n = len(ring)
            x1, y1 = ring[n - 1]
            for i in range(n):
                x2, y2 = ring[i]
                if not (max(x1, x2) < ex0 or min(x1, x2) > ex1
                        or max(y1, y2) < ey0 or min(y1, y2) > ey1):
                    return False
                x1, y1 = x2, y2
        return any(_point_in_ring(wx0, wy0, ring) for ring in outlines)

    pbb = getattr(pbi, 'board_bounds', None)
    if not pbb:
        return False
    return (ex0 > pbb[0] and ey0 > pbb[1] and ex1 < pbb[2] and ey1 < pbb[3])


def _interior_map_board(window, pad: float):
    """Shallow copy of ``window`` with outline polygons cleared and bounds
    expanded by ``pad`` so ``add_board_edge_obstacles`` places its rectangular
    border strictly outside the fenced window without polygon ray-casting."""
    import copy as _nr_copy
    mb = _nr_copy.copy(window)
    bi = _nr_copy.copy(window.board_info)
    wx0, wy0, wx1, wy1 = window.board_info.board_bounds
    bi.board_bounds = (wx0 - pad, wy0 - pad, wx1 + pad, wy1 + pad)
    bi.board_outlines = []
    bi.board_outline = None
    bi.board_cutouts = []
    bi.board_edge_contours = []
    mb.board_info = bi
    mb._skip_rect_edge_band = True
    mb._skip_single_net_template = True
    return mb


def _pristine_rescue_map(board, parent_pcb, cfg, net_id, net_clearances,
                         scope_key):
    """Per-board LRU of PRISTINE rescue obstacle maps (2026-08-14 profiling:
    826 of one orangecrab step's 830 base-map builds came from the rescue /
    terminal-escalation ladders rebuilding the same windows and rungs across
    rescue rounds and reconcile laps -- ~40% of the step's wall).

    Key = (net_id, scope, rung geometry, copper epoch). The epoch bumps at
    the two copper choke points (add/remove_route_to_pcb_data), so any
    commit or rip anywhere invalidates conservatively -- and the reconcile
    laps forward the SAME pcb_data object into the nested batch, so the
    cache survives lap boundaries. Both a HIT and a fresh build return
    clone_fresh() of the pristine map: per-attempt mutations (window fence,
    free-via seeding, same-net guards, router residue) never touch the
    cached copy, so cached-vs-built behavior is identical by construction.
    net_clearances stays OUT of the key deliberately: within one board's
    run (laps included) it is value-identical for a given net/rung -- the
    rung derivation drops only the rescued net's own entry, and net_id is
    in the key. Bounded LRU (escalation maps are board-global at fine
    grids); build cfg fields beyond the rung-varying five are constant
    within a pass by construction (_rescue_rungs / the escalation ladder
    vary exactly grid/clearance/track/via geometry).

    The clone it returns carries the #908 own-pad lift, applied here. The
    rescue is the one routing path that never reaches
    `prepare_obstacles_inplace` or `build_single_ended_obstacles`, so nothing
    else would take a footprint's own copper back off the pad it was drawn
    around, and the rescue -- the last chance a failed net gets -- would route
    against a sealed pad. The base build used to do it, because this map is
    built for a single net; it no longer lifts for anybody (#977), so the
    lift moved to the map that is actually routed on.
    (The rows are cached WITH the map rather than re-read from `board`: the
    build writes them onto the board object it was given, and a later build on
    another board object -- or another rung's, at a different via size -- would
    answer for the wrong map on a cache hit.)"""
    from collections import OrderedDict
    from obstacle_map import (
        build_base_obstacle_map,
        build_incremental_rescue_window_map,
        sync_pristine_window_map_incremental,
        snapshot_window_copper_maps,
    )

    cfg = _scope_config_net_vias(cfg, net_id)
    if board is not parent_pcb:
        _inc_obs = build_incremental_rescue_window_map(
            parent_pcb, board, cfg, net_id, net_clearances=net_clearances)
        if _inc_obs is not None:
            return _inc_obs
    _is_win_scope = bool(scope_key and scope_key[0] in ('win', 'win_int'))
    cache = getattr(parent_pcb, '_rescue_map_cache', None)
    if cache is None:
        cache = parent_pcb._rescue_map_cache = OrderedDict()
    epoch = getattr(parent_pcb, '_copper_epoch', 0)
    key = (net_id, scope_key, cfg.grid_step, cfg.clearance,
           cfg.track_width, cfg.via_size, cfg.via_drill)
    # Adaptive caps on large boards (>2M cells), enforced on both hits and
    # misses with pre-build eviction (GitHub #42/#45, Codex L1/L2).
    _bb_rm = getattr(getattr(parent_pcb, 'board_info', None), 'board_bounds', None)
    _bcells_rm = 0.0
    if _bb_rm and len(_bb_rm) >= 4:
        try:
            _gs_rm = float(getattr(cfg, 'grid_step', 0.1) or 0.1)
            _dx_rm = abs(float(_bb_rm[2]) - float(_bb_rm[0]))
            _dy_rm = abs(float(_bb_rm[3]) - float(_bb_rm[1]))
            if _gs_rm > 0.0 and math.isfinite(_gs_rm) and math.isfinite(_dx_rm) and math.isfinite(_dy_rm):
                _bcells_rm = (_dx_rm / _gs_rm) * (_dy_rm / _gs_rm)
        except (TypeError, ValueError):
            _bcells_rm = 0.0
    _max_win = 16 if _bcells_rm > 2_000_000.0 else 32
    _max_full = 2 if _bcells_rm > 2_000_000.0 else 4

    def _trim_rescue_cache(win_limit, full_limit, preserve_key=None):
        _nw = sum(1 for _ck in cache if _ck[1] and _ck[1][0] in ('win', 'win_int'))
        _nf = len(cache) - _nw
        if _nw > win_limit:
            for _ck in list(cache.keys()):
                if _ck == preserve_key:
                    continue
                if _ck[1] and _ck[1][0] in ('win', 'win_int'):
                    del cache[_ck]
                    _nw -= 1
                    if _nw <= win_limit:
                        break
        if _nf > full_limit:
            for _ck in list(cache.keys()):
                if _ck == preserve_key:
                    continue
                if not (_ck[1] and _ck[1][0] in ('win', 'win_int')):
                    del cache[_ck]
                    _nf -= 1
                    if _nf <= full_limit:
                        break

    entry = cache.get(key)
    if entry is not None:
        pristine, _op_cells, _op_vias, c_epoch, c_seg_map, c_via_map = entry
        if c_epoch != epoch:
            if c_seg_map is not None and c_via_map is not None:
                _synced = sync_pristine_window_map_incremental(
                    pristine, c_seg_map, c_via_map, board, cfg, net_id,
                    net_clearances=net_clearances,
                    via_rungs_unnormalized=bool(getattr(board, '_skip_single_net_template', False)),
                )
                if _synced is not None:
                    entry = (pristine, _op_cells, _op_vias, epoch, _synced[0], _synced[1])
                    cache[key] = entry
                    cache.move_to_end(key)
                else:
                    del cache[key]
                    entry = None
            else:
                del cache[key]
                entry = None
            if entry is None:
                # Codex L2: release unpacked map/copper references BEFORE
                # build_base_obstacle_map allocates the replacement map.
                pristine = None
                _op_cells = None
                _op_vias = None
                c_seg_map = None
                c_via_map = None
        else:
            cache.move_to_end(key)
        if entry is not None:
            _trim_rescue_cache(_max_win, _max_full, preserve_key=key)
    if entry is None:
        _trim_rescue_cache(
            max(0, _max_win - 1) if _is_win_scope else _max_win,
            max(0, _max_full - 1) if not _is_win_scope else _max_full,
        )
        pristine = build_base_obstacle_map(board, cfg, [net_id],
                                           net_clearances=net_clearances)
        _op_cells = (getattr(board, '_graphic_own_pad_lift', None) or {}).get(net_id)
        _op_vias = (getattr(board, '_graphic_own_pad_via_lift', None) or {}).get(net_id)
        _smap, _vmap = (snapshot_window_copper_maps(board, net_id)
                        if (_op_cells is None and _op_vias is None) else (None, None))
        entry = (pristine, _op_cells, _op_vias, epoch, _smap, _vmap)
        cache[key] = entry
        _trim_rescue_cache(_max_win, _max_full, preserve_key=key)
    pristine, _op_cells, _op_vias, _, _, _ = entry
    obstacles = pristine.clone_fresh()
    # No restore: the clone is this attempt's own map and is discarded with it.
    if _op_cells is not None and len(_op_cells):
        obstacles.remove_blocked_cell_spans_batch(_op_cells)
    if _op_vias is not None and len(_op_vias):
        obstacles.remove_blocked_via_spans_batch(_op_vias)
    return obstacles


def _choose_grid(config, half_size, half_y=None):
    """Finest rescue grid whose window fits the per-layer cell budget.

    May come out COARSER than the run's own grid_step for a very long gap
    (#516): the cell budget, not the gap length, is what bounds rescue
    compute, so the grid keeps doubling until the window fits.
    """
    fine = min(config.grid_step, defaults.RESCUE_GRID_STEP)
    area = 4 * half_size * (half_size if half_y is None else half_y)
    while area > defaults.RESCUE_MAX_WINDOW_CELLS * fine * fine:
        fine *= 2
    return fine


def _via_step_down(config, net_id, **kw):
    """A rung config whose via is a step DOWN for ``net_id``.

    A net with its own #530 via (config.net_via_sizes) is re-pointed at that
    via by route_net_with_obstacles before every search, so a rung that only
    lowered via_size was searched -- and emitted -- at the class via again:
    every step-down repeated the rung above it, map rebuild included. Taking
    the net out of net_via_sizes on the rung makes the step-down reach the
    search, judged at the rung map's rung 0, which is built at this via."""
    nvs = dict(getattr(config, 'net_via_sizes', None) or {})
    nvs.pop(net_id, None)
    return replace(config, net_via_sizes=nvs, **kw)


def _static_pad_escape_clearance_bound(pcb_data, net_id, track_w, via_size,
                                       copper_layers, gap_pads=None):
    """Conservative geometric upper bound on the clearance achievable to exit
    every bare (unconnected) SMD pad of ``net_id`` (optionally restricted to
    ``gap_pads``) against static foreign pads.

    Samples all 4 perimeter edges densely (including midpoints and corners) so
    elongated pads with an open exit between corners and midpoints are never
    falsely pruned, and when ``gap_pads`` is given inspects only pads belonging
    to the current gap so an unrelated tight pad elsewhere on a multipoint net
    cannot prune nominal clearance for an open gap.

    Returns a float upper bound in mm, or ``None`` if no inspected bare SMD pad
    is tightly flanked (so no rung should be pruned). Any rescue rung whose
    clearance strictly exceeds ``bound + 0.015`` is skipped (R2-4).
    """
    from check_drc import point_to_pad_distance
    from kicad_parser import pad_is_plated_through
    from net_queries import expand_pad_layers

    pads_map = getattr(pcb_data, 'pads_by_net', None)
    if not pads_map:
        return None
    pads = list(gap_pads) if gap_pads is not None else pads_map.get(net_id, [])
    if not pads:
        return None
    fps_map = getattr(pcb_data, 'footprints', None)
    if not fps_map:
        return None

    # Build/reuse per-layer pad spatial buckets, validated against live footprint
    # pad membership, coordinates, pad_type, layers, and copper_layers (Codex M1).
    cell = 2.0
    _cu_sig = tuple(copper_layers)
    _grid_sig_ok = True
    _fp_grid_sig_items = []
    for _fp_g in fps_map.values():
        _p_items = []
        for _p_g in _fp_g.pads:
            _raw_pls = getattr(_p_g, 'layers', None)
            if _raw_pls is not None and not isinstance(_raw_pls, (list, tuple, set, frozenset)):
                _grid_sig_ok = False
                break
            _p_items.append((
                id(_p_g),
                getattr(_p_g, 'pad_type', ''),
                _p_g.global_x,
                _p_g.global_y,
                tuple(_raw_pls) if _raw_pls else (),
            ))
        if not _grid_sig_ok:
            break
        _fp_grid_sig_items.append((id(_fp_g), tuple(_p_items)))
    _grid_key = (_cu_sig, id(fps_map), tuple(_fp_grid_sig_items)) if _grid_sig_ok else None
    cache = getattr(pcb_data, '_rescue_pad_grid_cache', None) if _grid_key is not None else None
    if cache is not None and len(cache) == 3 and cache[0] == _grid_key:
        _, cell, by_layer = cache
    else:
        by_layer = {}
        for fp in fps_map.values():
            for p in fp.pads:
                if getattr(p, 'pad_type', '') == 'np_thru_hole':
                    continue
                _raw_pls = getattr(p, 'layers', None) or ()
                pls = expand_pad_layers(_raw_pls, copper_layers)
                if not pls:
                    continue
                gx = int(math.floor(p.global_x / cell))
                gy = int(math.floor(p.global_y / cell))
                for L in pls:
                    by_layer.setdefault(L, {}).setdefault((gx, gy), []).append(p)
        if _grid_key is not None:
            try:
                pcb_data._rescue_pad_grid_cache = (_grid_key, cell, by_layer)
            except (AttributeError, TypeError):
                pass

    net_segs = [s for s in pcb_data.segments if s.net_id == net_id]
    net_vias = [v for v in pcb_data.vias if v.net_id == net_id]
    has_multi_layer = len(copper_layers) >= 2

    tightest = None
    for pad in pads:
        if getattr(pad, 'pad_type', '') == 'np_thru_hole' or pad_is_plated_through(pad):
            continue
        pls = expand_pad_layers(getattr(pad, 'layers', None) or (), copper_layers)
        if len(pls) != 1:
            continue
        L = next(iter(pls))
        reach = max(pad.size_x, pad.size_y) * 0.5 + 0.05
        # If this pad already has same-net copper/via touching it, it's not bare
        if any(math.hypot(v.x - pad.global_x, v.y - pad.global_y) <= reach for v in net_vias):
            continue
        if any(
            s.layer == L and (
                math.hypot(s.start_x - pad.global_x, s.start_y - pad.global_y) <= reach
                or math.hypot(s.end_x - pad.global_x, s.end_y - pad.global_y) <= reach
            )
            for s in net_segs
        ):
            continue

        grid = by_layer.get(L)
        if not grid:
            continue
        cx, cy = pad.global_x, pad.global_y
        pad_ext = max(pad.size_x, pad.size_y) * 0.5
        search_r = max(2.0, pad_ext + 2.0)
        gx0 = int(math.floor((cx - search_r) / cell))
        gx1 = int(math.floor((cx + search_r) / cell))
        gy0 = int(math.floor((cy - search_r) / cell))
        gy1 = int(math.floor((cy + search_r) / cell))
        near_foreign = []
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for fp in grid.get((gx, gy), ()):
                    if fp.net_id == net_id:
                        continue
                    fp_ext = max(fp.size_x, fp.size_y) * 0.5
                    if math.hypot(fp.global_x - cx, fp.global_y - cy) <= search_r + fp_ext:
                        near_foreign.append(fp)
        if len(near_foreign) < 2:
            continue

        # Sample densely along all 4 perimeter edges of the pad's rotated
        # rectangle (always including corners and exact edge midpoints) and add
        # half the edge's sample spacing so the returned value is a true
        # conservative upper bound even on elongated pads.
        hx = max(pad.size_x, 0.05) * 0.5
        hy = max(pad.size_y, 0.05) * 0.5
        sample_step = 0.015
        nx = min(48, max(2, int(math.ceil((2.0 * hx) / sample_step))))
        ny = min(48, max(2, int(math.ceil((2.0 * hy) / sample_step))))
        if nx % 2 == 1:
            nx += 1
        if ny % 2 == 1:
            ny += 1
        half_step_x = (hx / nx)
        half_step_y = (hy / ny)
        ang = math.radians(getattr(pad, 'rotation', 0.0) or 0.0)
        ca, sa = math.cos(ang), math.sin(ang)
        perim_pts = []
        for i in range(nx + 1):
            lx = -hx + (2.0 * hx * i) / nx
            perim_pts.append((lx, hy, half_step_x))
            perim_pts.append((lx, -hy, half_step_x))
        for j in range(1, ny):
            ly = -hy + (2.0 * hy * j) / ny
            perim_pts.append((hx, ly, half_step_y))
            perim_pts.append((-hx, ly, half_step_y))
        # Wave 45: For plain finite analytic foreign pads, sort closest-first and
        # early-abort once a pad caps the sample below `best_exit` (~10x fewer calls).
        # For custom/trapezoid/proxy/non-finite pads, run the exact exhaustive loop
        # (preserving trapezoid LRU cache ordering and NaN min semantics 100%).
        from kicad_parser import Pad as _PadCls
        _isfinite = math.isfinite
        _fast_analytic = (
            _isfinite(cx) and _isfinite(cy) and _isfinite(hx) and _isfinite(hy)
            and _isfinite(ca) and _isfinite(sa)
            and all(
                type(fp) is _PadCls
                and not fp.polygons
                and not fp.trapezoid_layer_specs
                and not fp.trapezoid_polygons
                and isinstance(fp.global_x, (int, float)) and _isfinite(fp.global_x)
                and isinstance(fp.global_y, (int, float)) and _isfinite(fp.global_y)
                and isinstance(fp.size_x, (int, float)) and _isfinite(fp.size_x)
                and isinstance(fp.size_y, (int, float)) and _isfinite(fp.size_y)
                and (not fp.rect_rotation or (isinstance(fp.rect_rotation, (int, float)) and _isfinite(fp.rect_rotation)))
                and (fp.shape != 'roundrect' or (isinstance(fp.roundrect_rratio, (int, float)) and _isfinite(fp.roundrect_rratio)))
                for fp in near_foreign
            )
        )
        half_tw = track_w * 0.5
        best_exit = -1e9
        if _fast_analytic:
            near_foreign.sort(key=lambda fp: (fp.global_x - cx) ** 2 + (fp.global_y - cy) ** 2)
            # Wave 67: Cache per-pad static escape bound keyed by live pad + sorted
            # neighbor geometry + (track_w, via_size, has_multi_layer). Eliminates
            # ~95% of repeated point_to_pad_distance sweeps across rescue attempts
            # while immediately invalidating on any pad/neighbor move or resize.
            _bcache = getattr(pcb_data, '_rescue_pad_bound_cache', None)
            if _bcache is None:
                _bcache = {}
                pcb_data._rescue_pad_bound_cache = _bcache
            _nf_sig = tuple(
                (fp.global_x, fp.global_y, fp.size_x, fp.size_y, fp.shape,
                 fp.rect_rotation or 0.0, fp.roundrect_rratio if fp.shape == 'roundrect' else 0.0)
                for fp in near_foreign
            )
            # Codex L3: preserve exact numeric types (e.g. np.float32 vs Python float)
            # so cache keys never conflate distinct arithmetic types.
            _use_via_b = bool(has_multi_layer and via_size > 0)
            _bkey = (
                cx, cy, hx, hy, ca, sa,
                type(track_w), float(track_w),
                type(via_size) if _use_via_b else float,
                float(via_size) if _use_via_b else 0.0,
                _use_via_b,
                _nf_sig,
            )
            _cached_exit = _bcache.get(_bkey)
            if _cached_exit is not None:
                best_exit = _cached_exit
            else:
                fp0 = near_foreign[0]
                nf_rest = near_foreign[1:]
                for (lx, ly, half_edge_step) in perim_pts:
                    wx = cx + lx * ca - ly * sa
                    wy = cy + lx * sa + ly * ca
                    thresh = best_exit + half_tw - half_edge_step - 1e-9 - 1e-12 * abs(best_exit)
                    d_min = point_to_pad_distance(wx, wy, fp0)
                    if not (d_min < thresh):
                        for fp in nf_rest:
                            d = point_to_pad_distance(wx, wy, fp)
                            if d < thresh:
                                d_min = d
                                break
                            if d < d_min:
                                d_min = d
                    c_here = d_min - half_tw + half_edge_step
                    if c_here > best_exit:
                        best_exit = c_here
                if has_multi_layer and via_size > 0:
                    half_vs = via_size * 0.5
                    for (vlx, vly) in ((0.0, 0.0), (hx * 0.5, 0.0), (-hx * 0.5, 0.0),
                                       (0.0, hy * 0.5), (0.0, -hy * 0.5)):
                        vwx = cx + vlx * ca - vly * sa
                        vwy = cy + vlx * sa + vly * ca
                        thresh_v = best_exit + half_vs - 1e-9 - 1e-12 * abs(best_exit)
                        d_ctr = point_to_pad_distance(vwx, vwy, fp0)
                        if not (d_ctr < thresh_v):
                            for fp in nf_rest:
                                d = point_to_pad_distance(vwx, vwy, fp)
                                if d < thresh_v:
                                    d_ctr = d
                                    break
                                if d < d_ctr:
                                    d_ctr = d
                        v_clr = d_ctr - half_vs
                        if v_clr > best_exit:
                            best_exit = v_clr
                if len(_bcache) >= 4096:
                    _bcache.clear()
                _bcache[_bkey] = best_exit
        else:
            for (lx, ly, half_edge_step) in perim_pts:
                wx = cx + lx * ca - ly * sa
                wy = cy + lx * sa + ly * ca
                d_min = min(point_to_pad_distance(wx, wy, fp) for fp in near_foreign)
                c_here = d_min - half_tw + half_edge_step
                if c_here > best_exit:
                    best_exit = c_here
            if has_multi_layer and via_size > 0:
                half_vs = via_size * 0.5
                for (vlx, vly) in ((0.0, 0.0), (hx * 0.5, 0.0), (-hx * 0.5, 0.0),
                                   (0.0, hy * 0.5), (0.0, -hy * 0.5)):
                    vwx = cx + vlx * ca - vly * sa
                    vwy = cy + vlx * sa + vly * ca
                    d_ctr = min(point_to_pad_distance(vwx, vwy, fp) for fp in near_foreign)
                    v_clr = d_ctr - half_vs
                    if v_clr > best_exit:
                        best_exit = v_clr
        if tightest is None or best_exit < tightest:
            tightest = best_exit
    return tightest


# Speculative searches disclose an advanced rung only when its copper ships.
_speculative_rescue = ContextVar('speculative_rescue', default=False)


def _rescue_rungs(config, fine_grid, pcb_data, net_id, gap_pads=None, fast_ladder: bool = False):
    """The scoped retry ladder for one net (see module docstring)."""
    from plane_pad_tap import _clearance_ladder, fab_floor_clearance_track

    config = _scope_config_net_vias(config, net_id)

    # Rescue runs at ITS OWN budget, not the step's: the windowed scope
    # bounds the search spatially, and min()-ing with a 200k step default
    # throttled the fine-grid rungs into false negatives (SDC0_CMD's
    # human-obvious path needs ~1.4M cumulative iterations at 0.025 --
    # found instantly once uncapped; 'no route' at 200k for years of runs).
    # When the caller explicitly sets a tighter dynamic_iter_ceiling (e.g.
    # blocker-rip rescue's 300k cap), honor it for BOTH base and extension.
    max_iters = max(config.max_iterations, defaults.RESCUE_MAX_ITERATIONS)
    _rescue_ceil = min(env_knobs.DYNAMIC_ITERATIONS_CEILING, int(max_iters * 1.5))
    _caller_ceil = getattr(config, 'dynamic_iter_ceiling', None)
    if _caller_ceil is not None and _caller_ceil > 0:
        _rescue_ceil = min(_rescue_ceil, int(_caller_ceil))
        max_iters = min(max_iters, _rescue_ceil)
    copper_layers = list(getattr(pcb_data.board_info, 'copper_layers', None) or config.layers)
    rungs = []
    # Rung 0: nominal geometry at the finer grid only. Skipped when the run
    # already routes at (or below) the rescue grid - identical to what failed.
    if fine_grid < config.grid_step - 1e-9:
        rungs.append(replace(config, grid_step=fine_grid,
                             max_iterations=max_iters,
                             dynamic_iter_ceiling=_rescue_ceil))

    from fab_tiers import may_narrow
    fab_clear, fab_track = fab_floor_clearance_track(pcb_data)
    # #530: the rescue's clearance may step down only to THIS net's own floors
    # -- its class clearance for a non-Default net (KiCad grades it there and
    # the writeback never lowers a non-Default class), plus .kicad_dru rules.
    # core1106_cam: a MIPI_DIFF (0.15) net rescued at 0.10 landed 0.12 from a
    # GND via -> 9 KiCad items graded at the class.
    try:
        fab_clear = max(fab_clear, config.rule_floors(net_id).get('clearance', 0.0))
    except Exception:                                          # noqa: BLE001
        pass
    nominal_w = config.get_net_track_width(net_id, config.layers[0])
    # Floor rule (2026-08-06): min(nominal, fab_track, netclass width) --
    # a class-declared width is designer intent and may sit below the
    # standard fab floor (clamped at the tier floor at load; ecp5 /PF37-
    # routes at its class 0.0762 where 0.0889 is sealed). fab_track is
    # already raised to the board's own minimum under --escalation board.
    rescue_track = min(nominal_w, fab_track,
                       (config.netclass_width_floors or {}).get(
                           net_id, nominal_w))
    # #530: never below the net's own .kicad_dru / Board Setup minimum.
    _rf = config.rule_floors(net_id, config.layers[0]).get('track_width')
    if _rf:
        rescue_track = min(nominal_w, max(rescue_track, _rf))
    # #1033: the rescued net KEEPS its power width, so each rung routes it the
    # way the main router does -- at the requested width where that fits,
    # necked to the rung's floor width (track_width below) only where it
    # must, and widened back wherever the full width clears. Dropping it laid
    # the whole rescued gap at the floor width. Without neck-down
    # (power_tap_neckdown off) a blocked wide attempt has no fallback, so the
    # net then routes at the floor width as before.
    power_widths = dict(config.power_net_widths)
    if not config.power_tap_neckdown:
        power_widths.pop(net_id, None)
    if not may_narrow():
        # --escalation off: the finer grid is the only retry. Width, power
        # width and clearance stay exactly what was asked (#842).
        rescue_track = nominal_w
        power_widths = dict(config.power_net_widths)
        fab_clear = config.clearance
    # On 2-layer boards without copper zones on the secondary layer, the
    # main-loop B.Cu preference penalty (typically [1.0, 3.0]) causes fine-grid
    # rescue A* to burn 300k+ iterations exploring F.Cu dead-ends before trying
    # an open B.Cu escape. Relax layer_costs to uniform [1.0, 1.0] on escalated
    # rescue rungs (keeping plane layers protected on >=3L or zone-backed boards).
    _rescue_layer_costs = config.layer_costs
    if (len(config.layers) == 2
            and config.layer_costs
            and any(c > 1.0 + 1e-6 for c in config.layer_costs)):
        _zone_layers = {getattr(z, 'layer', None)
                        for z in (getattr(pcb_data, 'zones', None) or [])}
        if not (_zone_layers & set(config.layers)):
            # Relax only positive penalties (>1.0); preserve negative forbidden-layer entries verbatim.
            _rescue_layer_costs = [1.0 if c > 1.0 else c for c in config.layer_costs]

    floor_clearance = config.clearance
    if fast_ladder and config.clearance > fab_clear + 1e-6:
        # 2-step generous-first fast ladder: try one polite clearance step
        # (matching rung 1 of the full ladder, e.g. 0.2125mm for 0.25->0.10)
        # before dropping straight to the fab floor. Jumping straight to
        # fab_clear packs early rescued nets tight against unrouted neighbor
        # SMD pads and seals them off on mass-rescue boards (coldfire_4L,
        # wiggleport).
        _full_steps = max(defaults.RESCUE_CLEARANCE_STEPS, 2)
        _gentle_clr = round(
            config.clearance - (config.clearance - fab_clear) / _full_steps, 4)
        _floor_clr = round(min(config.clearance, fab_clear), 4)
        # Only insert the intermediate gentle rung when it provides meaningful
        # breathing room (>= 0.05mm, i.e. >= 2 fine-grid cells) above fab_clear;
        # boards already near the floor (e.g. 0.127->0.10) stay 1-step.
        _clr_seq = ([_gentle_clr, _floor_clr]
                    if _gentle_clr >= _floor_clr + 0.05 - 1e-6 else [_floor_clr])
    else:
        _clr_seq = _clearance_ladder(config.clearance, fab_clear,
                                     defaults.RESCUE_CLEARANCE_STEPS)
    for clearance in _clr_seq:
        floor_clearance = clearance
        rungs.append(replace(config, grid_step=fine_grid, clearance=clearance,
                             track_width=rescue_track, layer_widths={},
                             power_net_widths=power_widths,
                             max_iterations=max_iters,
                             dynamic_iter_ceiling=_rescue_ceil))

    # R2-4: prune mathematically-impossible clearance rungs where a bare SMD
    # pad of `net_id` is flanked by static foreign pads tighter than the rung's
    # clearance (always keeping at least the tightest clearance rung).
    if len(rungs) > 1 and may_narrow():
        _own_via_for_bound = config.net_via(net_id)[0]
        _bound_cache = {}
        pruned = []
        for idx, rg in enumerate(rungs):
            is_last_clr_rung = (idx == len(rungs) - 1)
            if is_last_clr_rung:
                pruned.append(rg)
                continue
            rg_w = min(rg.track_width, nominal_w)
            bk = (round(rg_w, 4), round(_own_via_for_bound, 4))
            if bk not in _bound_cache:
                _bound_cache[bk] = _static_pad_escape_clearance_bound(
                    pcb_data, net_id, rg_w, _own_via_for_bound, copper_layers,
                    gap_pads=gap_pads)
            bnd = _bound_cache[bk]
            if bnd is not None and rg.clearance > bnd + 0.015:
                continue
            pruned.append(rg)
        rungs = pruned

    # Via step-down rungs: the ladder above never shrinks the VIA, so a
    # trivially-closable cross-layer gap stays unroutable when the run's via
    # (e.g. 0.5/0.3) cannot drop inside a dense pin field -- the tail-triage
    # "missing layer transition" class (same-net copper <0.25mm away on
    # another layer, one via finishes the net). Re-try the floor rung with
    # each smaller via from the fab ladder (0.30/0.15 fine rung, then the
    # advanced 0.25/0.15), mirroring the plane-tap escalation. Only rungs
    # strictly smaller than the run's via are added; the escalation warning
    # matches the tap path's.
    from fab_tiers import escalation_rungs, warn_fab_escalation
    n_layers = len(pcb_data.board_info.copper_layers) or 2
    # escalation_rungs: empty under --escalation off, raised to the board's
    # own minimums under board (#857) and to this net's rule minimums (#530).
    _ladder = escalation_rungs(n_layers, extra_floors=config.rule_floors(net_id))
    # Smaller than the via this NET draws (its own #530 via, else the run's).
    _own_via = config.net_via(net_id)[0]
    for floor in _ladder:
        v_dia, v_drill = floor['via_diameter'], floor['via_drill']
        if v_dia >= _own_via - 1e-9:
            continue
        if not _speculative_rescue.get() and v_dia < _ladder[0]['via_diameter'] - 1e-9:
            warn_fab_escalation(f"net rescue net_{net_id}")
        rungs.append(_via_step_down(config, net_id, grid_step=fine_grid,
                                    clearance=floor_clearance,
                                    track_width=rescue_track, layer_widths={},
                                    power_net_widths=power_widths,
                                    layer_costs=_rescue_layer_costs,
                                    via_size=v_dia, via_drill=v_drill,
                                    max_iterations=max_iters,
                                    dynamic_iter_ceiling=_rescue_ceil))
    return [_bound_rung_margin(r, net_id, config.grid_step) for r in rungs]


#: The config fields a via step-down rung changes (upstream 78756b730).
_VIA_GEOMETRY = frozenset(('via_size', 'via_drill', 'net_via_sizes'))


def _repeats_search(searched, cfg, board, net_id) -> bool:
    """True when rung ``cfg`` would search the exact same graph to the same
    answer as the immediately preceding rung (upstream 78756b730).

    On at most one usable layer (single-layer board or ``--layers`` forbidding
    all others), via step-down rungs that differ only in ``_VIA_GEOMETRY``
    cannot alter any legal state when every forbidden-layer seed has an
    unblocked usable-layer twin costing <= 1.0, no net keep-out binds the net,
    no size-less board via exists, and (on multi-layer maps) neither failed
    probe was stuck.
    """
    prev, src, tgt, blocked_rows, result = searched
    if not result or src is None or tgt is None or blocked_rows is None:
        return False
    if result.get('failed') and len(getattr(prev, 'layers', None) or ()) > 1:
        lim = getattr(prev, 'max_probe_iterations', 0) or 0
        if not (lim > 0 and (result.get('iterations_forward') or 0) >= lim
                and (result.get('iterations_backward') or 0) >= lim):
            return False
    costs = list(prev.get_layer_costs())
    usable = [i for i, c in enumerate(costs) if c >= 0]
    if len(usable) > 1:
        return False
    if usable:
        u = usable[0]
        for rows in (src, tgt):
            # Usable-layer twins must themselves be unblocked so no seed-move
            # helper can shift a twin off u while leaving a forbidden-layer
            # via start unblocked.
            on_u = {
                (r[0], r[1]) for r in rows
                if r[2] == u and (r[0], r[1], u) not in blocked_rows
            }
            if any(r[2] != u and ((r[0], r[1]) not in on_u
                                  or (r[0], r[1], r[2]) in blocked_rows)
                   for r in rows):
                return False
        if costs[u] > 1000 and any(r[2] != u for r in list(src) + list(tgt)):
            return False
    from net_keepouts import _binding
    if _binding(board, (net_id,)):
        return False
    if any(not ((getattr(v, 'size', 0) or 0) > 0) for v in (getattr(board, 'vias', None) or ())):
        return False
    a, b = vars(prev), vars(cfg)
    if a.keys() != b.keys():
        return False
    for k, va in a.items():
        if k in _VIA_GEOMETRY:
            continue
        vb = b[k]
        if va is vb:
            continue
        try:
            if not bool(va == vb):
                return False
        except Exception:
            return False
    return True


def _bound_rung_margin(cfg, net_id, run_grid):
    """Coarsen ONE rung's grid until the rescued net's A* track margin fits
    RESCUE_MAX_MARGIN_CELLS, never past the run's own grid.

    A rung routes a wide (power / impedance) net as a track MARGIN over the
    width its map is stamped at, and the router's swept-capsule test scans
    (2*ceil(r)+1)^2 cells per neighbour for a margin of r cells. The margin
    scales with 1/grid, so the fine rescue grid made a wide net's rescue
    hundreds of times slower than its main route (found reviewing #1282:
    splitflap +12V at 2.5 mm over a 0.3 mm stamp is a 63-cell margin at
    0.025 mm -- 149k steps in 340 s; the same gap stamped at 2.5 mm, margin
    0: 40k steps in 0.3 s -- so a run under --escalation off went 8 hours
    without finishing). A rung under the bound is returned unchanged, so
    every narrow net, and a 1 mm rail over the 0.127 mm floor (25 cells,
    watchy VBUS's default-policy rescue), rescues exactly as before; a
    coarser rung's window is smaller in cells, so the cell budget
    _choose_grid enforced still holds."""
    g = cfg.grid_step
    while (max(cfg.track_margins_for_net(net_id), default=0.0)
           > defaults.RESCUE_MAX_MARGIN_CELLS + 1e-9
           and g * 2 <= run_grid + 1e-9):
        g *= 2
        cfg = replace(cfg, grid_step=g)
    return cfg


def _fence_window(obstacles, window, cfg, force: bool = False):
    """Wall the window edge so the A* cannot leave the stamped region.

    build_base_obstacle_map fences rectangular boards itself (the window's
    bounds are its board_bounds, and make_local_window drops a rectangular
    outline so the rect band applies). A POLYGONAL board keeps its outline,
    and the polygon path blocks outside the OUTLINE, not outside the WINDOW -
    an interior window would leave the search open into space whose copper
    was never stamped. Stamp the rect band at the window bounds explicitly.
    When ``force=True`` (e.g. ``_interior_map_board`` expanded the build
    bounds), always stamp the fence at ``window.board_info.board_bounds``.
    """
    bi = window.board_info
    if not force and not (bi.board_outline or (getattr(bi, 'board_outlines', None) or [])):
        return  # rectangular: already fenced by the base build
    from obstacle_map import _add_rectangular_edge_obstacles
    from routing_config import GridCoord

    coord = GridCoord(cfg.grid_step)
    min_x, min_y, max_x, max_y = bi.board_bounds
    edge_clearance = (cfg.board_edge_clearance if cfg.board_edge_clearance > 0
                      else cfg.clearance)
    track_expand = coord.to_grid_dist(edge_clearance + cfg.track_width / 2)
    via_expand = coord.to_grid_dist_safe(edge_clearance + cfg.via_size / 2)
    gmin_x, gmin_y = coord.to_grid(min_x, min_y)
    gmax_x, gmax_y = coord.to_grid(max_x, max_y)
    _add_rectangular_edge_obstacles(obstacles, coord, len(cfg.layers),
                                    gmin_x, gmin_y, gmax_x, gmax_y,
                                    track_expand, via_expand)


def _unrouted_pad_shadow_rows(cfg, pcb_data, net_id, pending_pad_nets, window_bounds,
                              shadow_cost: int = 2500, pad_margin_mm: float = 0.22):
    """Build soft proximity cost rows [layer_idx, gx, gy, cost] beneath still-unrouted
    SMD pads of other pending rescue nets inside window_bounds (R2-1).

    Strictly a soft cost (never blocks a cell), encouraging earlier rescued nets
    to step ~0.25 mm around neighbor fine-pitch SMD pads on inner/back layers
    instead of sealing them off.
    """
    if (not pending_pad_nets or not window_bounds or len(cfg.layers) < 2
            or not env_knobs.RESCUE_PAD_SHADOW):
        return None
    import numpy as np
    from routing_config import GridCoord
    wx0, wy0, wx1, wy1 = window_bounds
    coord = GridCoord(cfg.grid_step)
    layer_indices = {l: idx for idx, l in enumerate(cfg.layers)}
    all_lidxs = list(range(len(cfg.layers)))
    blocks = []
    for pnet in pending_pad_nets:
        if pnet == net_id:
            continue
        for pad in pcb_data.pads_by_net.get(pnet, ()):
            if getattr(pad, 'drill', 0):
                continue
            px, py = pad.global_x, pad.global_y
            if px < wx0 - 0.5 or px > wx1 + 0.5 or py < wy0 - 0.5 or py > wy1 + 0.5:
                continue
            pad_lidxs = {layer_indices[l] for l in (pad.layers or ()) if l in layer_indices}
            other_lidxs = [li for li in all_lidxs if li not in pad_lidxs]
            if not other_lidxs:
                continue
            r = max(pad.size_x, pad.size_y) / 2.0 + pad_margin_mm
            gx0, gy0 = coord.to_grid(max(wx0, px - r), max(wy0, py - r))
            gx1, gy1 = coord.to_grid(min(wx1, px + r), min(wy1, py + r))
            if gx1 < gx0 or gy1 < gy0:
                continue
            # Cap per-pad footprint so huge pads cannot bloat fine grids
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 4000:
                continue
            xs = np.arange(gx0, gx1 + 1, dtype=np.int32)
            ys = np.arange(gy0, gy1 + 1, dtype=np.int32)
            xx, yy = np.meshgrid(xs, ys, indexing='ij')
            xx = xx.ravel()
            yy = yy.ravel()
            n_pts = len(xx)
            for li in other_lidxs:
                arr = np.empty((n_pts, 4), dtype=np.int32)
                arr[:, 0] = li
                arr[:, 1] = xx
                arr[:, 2] = yy
                arr[:, 3] = shadow_cost
                blocks.append(arr)
    if not blocks:
        return None
    return np.concatenate(blocks, axis=0) if len(blocks) > 1 else blocks[0]


def _attempt_edge(pcb_data, net_id, gap, config, net_clearances,
                  strict_endpoints: bool = False, island_points=None,
                  pending_pad_nets=None, deadline=None, cancel_check=None,
                  fit_gap=False, fast_ladder: bool = False,
                  allow_full_board_fallback: bool = False):
    from si_enforce import relax_ref_plane_penalties
    from single_ended_routing import fine_grid_rescue_search
    with relax_ref_plane_penalties(), fine_grid_rescue_search():
        return _attempt_edge_impl(
            pcb_data, net_id, gap, config, net_clearances,
            strict_endpoints=strict_endpoints, island_points=island_points,
            pending_pad_nets=pending_pad_nets, deadline=deadline,
            cancel_check=cancel_check, fit_gap=fit_gap,
            fast_ladder=fast_ladder,
            allow_full_board_fallback=allow_full_board_fallback)


def _attempt_edge_impl(pcb_data, net_id, gap, config, net_clearances,
                       strict_endpoints: bool = False, island_points=None,
                       pending_pad_nets=None, deadline=None, cancel_check=None,
                       fit_gap=False, fast_ladder: bool = False,
                       _window_box=None, _grid_override=None,
                       allow_full_board_fallback: bool = False):
    """Try to route one gap inside a scoped window. Returns (result, cfg_used)
    or (None, None). Routes through free space only - no rip-up.

    strict_endpoints (#570): when the anchor split cannot resolve the gap's
    two sides, FAIL instead of falling back to the window's largest-two
    fragments. The fallback serves the rescue's own gap analysis (its gaps
    come from net-endpoint structure, so the fragments ARE the gap), but a
    caller welding a SPECIFIC pair of points (the oracle's exact-fill strap)
    must not accept a route between two unrelated fragments: ecp5 GND
    'welded' a 0.35mm In1 pinch with a 0.14mm F.Cu segment 7mm away, claimed
    the link fixed every round, and the identical debris re-stacked forever."""
    from obstacle_map import build_base_obstacle_map
    from plane_pad_tap import make_local_window
    from routing_config import GridCoord
    from single_ended_routing import route_net_with_obstacles

    d, ax, ay, bx, by = gap
    if _window_box is not None:
        cx, cy, half, half_y = _window_box
    else:
        cx, cy = (ax + bx) / 2, (ay + by) / 2
        half = max(d / 2 + defaults.RESCUE_WINDOW_MARGIN,
                   defaults.RESCUE_MIN_WINDOW_HALF)
        half_y = half
        if fit_gap:
            half = max(abs(bx - ax) / 2 + defaults.RESCUE_WINDOW_MARGIN,
                       defaults.RESCUE_MIN_WINDOW_HALF)
            half_y = max(abs(by - ay) / 2 + defaults.RESCUE_WINDOW_MARGIN,
                         defaults.RESCUE_MIN_WINDOW_HALF)
            grid = min(config.grid_step, defaults.RESCUE_GRID_STEP)
            budget = defaults.RESCUE_MAX_WINDOW_CELLS * grid * grid / 4
            # Solve (half + extra) * (half_y + extra) <= budget in whole cells.
            if half * half_y < budget:
                extra = (math.sqrt((half - half_y)**2 + 4 * budget) - half - half_y) / 2
                cells = math.floor(extra / grid)
                while (half + (cells + 1)*grid) * (half_y + (cells + 1)*grid) <= budget:
                    cells += 1
                while (half + cells*grid) * (half_y + cells*grid) > budget:
                    cells -= 1
                half += cells * grid
                half_y += cells * grid
    fine_grid = float(_grid_override) if _grid_override is not None else _choose_grid(config, half, half_y)
    window = make_local_window(pcb_data, cx, cy, half, half_y=half_y)

    # BGA exclusion zones are ADVISORY router policy, not DRC geometry -- and
    # the last-resort rescue is exactly where they turn self-defeating: the
    # human-routable SDC0_CMD path skirts U1's top ball row and crosses U7's
    # sparse 0.9mm field on F.Cu, DRC-clean, but every zoned retry frontier-
    # exhausted in ~6k iterations because we walled the only corridor west
    # ourselves. Rescue routes are windowed, connectivity-verified, and
    # DRC-graded afterwards, so drop the zones here (real copper/clearance
    # obstacles still apply in full).
    if config.bga_exclusion_zones:
        config = replace(config, bga_exclusion_zones=[])
    # Restrict static escape-bound pruning to bare pads participating in THIS
    # gap (at either gap endpoint or in island_points) so an unrelated bare pad
    # elsewhere on a multipoint net never prunes nominal clearance here.
    _gap_pads = None
    _all_net_pads = pcb_data.pads_by_net.get(net_id) or []
    if _all_net_pads:
        _gp = []
        for _p in _all_net_pads:
            _pr = max(_p.size_x, _p.size_y) * 0.5 + 0.1
            _on_end = (
                math.hypot(_p.global_x - ax, _p.global_y - ay) <= _pr
                or math.hypot(_p.global_x - bx, _p.global_y - by) <= _pr
            )
            _on_isl = (
                island_points is not None
                and (round(_p.global_x, 3), round(_p.global_y, 3)) in island_points
            )
            if _on_end or _on_isl:
                _gp.append(_p)
        _gap_pads = _gp
    from connectivity import get_net_endpoints_anchor_split
    _anchor_split_memo = {}
    _debug_via = bool(env_knobs.RESCUE_DEBUG_VIA)
    searched = None  # last rung whose search ran and kept nothing (78756b730)
    for cfg in _rescue_rungs(config, fine_grid, pcb_data, net_id, gap_pads=_gap_pads, fast_ladder=fast_ladder):
        if cancel_check and cancel_check():
            return None, None
        if deadline is not None and time.time() > deadline:
            return None, None
        if searched is not None and _repeats_search(searched, cfg, window, net_id):
            continue
        _as_key = (
            cfg.grid_step, tuple(cfg.layers),
            getattr(window, '_copper_epoch', 0),
            len(window.segments), len(window.vias),
        )
        _as_res = _anchor_split_memo.get(_as_key)
        if _as_res is None:
            _as_res = get_net_endpoints_anchor_split(
                window, net_id, cfg, (ax, ay), (bx, by),
                island_points=island_points)
            _anchor_split_memo[_as_key] = _as_res
        src_over, tgt_over, split_err = _as_res
        if split_err:
            if strict_endpoints and not _debug_via:
                # #570 + Wave 82D: no anchors for THIS gap's sides -> skip
                # building/stamping the obstacle map completely!
                continue
            if not strict_endpoints:
                src_over = tgt_over = None
        # Rung 0 keeps the run's exact clearance semantics (incl. per-netclass
        # spacing). The neck-down rungs' whole point is spacing below nominal
        # FOR THE RESCUED NET, so its own map entry is dropped (the builder's
        # routing-side floor maxes over the routed nets, and the rescued net's
        # nominal class value would snap the necked cfg.clearance back up).
        # Foreign obstacles KEEP their per-net class clearance: the builder
        # prices each obstacle at max(cfg.clearance, its own class), so a
        # POWER_HI via stays 0.25-priced even while the rescued net necks down
        # (dropping the whole map under-blocked exactly that cross-class pair).
        at_nominal = cfg.clearance >= config.clearance - 1e-9
        rung_clearances = net_clearances
        if not at_nominal and net_clearances:
            rung_clearances = {k: v for k, v in net_clearances.items() if k != net_id}
        _ec = cfg.board_edge_clearance if cfg.board_edge_clearance > 0 else cfg.clearance
        _edge_pad = _ec + max(cfg.track_width, cfg.via_size) * 0.5 + 2.0 * cfg.grid_step + 0.05
        _used_int_map = _window_is_strictly_interior(pcb_data, window, _edge_pad)
        if _used_int_map:
            _map_win = _interior_map_board(window, _edge_pad)
            _win_scope = ('win_int', cx, cy, half, half_y, round(_edge_pad, 4))
        else:
            _map_win = window
            _win_scope = ('win', cx, cy, half, half_y)
        obstacles = _pristine_rescue_map(_map_win, pcb_data, cfg, net_id,
                                         rung_clearances, _win_scope)
        _fence_window(obstacles, window, cfg, force=_used_int_map)
        # #470: existing same-net vias/through-holes in the window are FREE
        # layer transitions. The rescue map never registered them (unlike the
        # main-loop working map), so a rescue route paid full via cost
        # everywhere, felt no pull toward the net's own barrels, and dropped a
        # fresh via sub-mm from an existing one (USB_D_P's 0.94mm pair).
        # Conversion suppresses the duplicate emit at these cells
        # (get_same_net_through_hole_positions), completing the reuse.
        from routing_context import _add_free_via_positions
        _add_free_via_positions(obstacles, window, [net_id], cfg)
        # Same-net via/drill spacing (the custody-pass h2h bug, cy GND<->GND
        # drill): seeding alone lets the search drop a NEW via 1-2 cells off
        # an existing same-net barrel -- sub-h2h drills, a real KiCad
        # violation (hole clearance is net-blind). Every OTHER seeding site
        # (routing_context prepare paths, diff pairs) pairs the seeding with
        # these guards; rescue was the one that didn't. The seeded free cells
        # still override AT the barrel, so the semantics are "reuse it
        # exactly, or keep your distance" -- reuse itself is unaffected.
        from obstacle_map import (add_same_net_via_clearance,
                                  add_same_net_pad_drill_via_clearance)
        add_same_net_via_clearance(obstacles, window, net_id, cfg)
        add_same_net_pad_drill_via_clearance(obstacles, window, net_id, cfg)
        # #581: the window holds pads by CENTER, so a long pad whose center
        # lies outside but whose copper reaches in is invisible to the
        # window-based stamp above -- the rescue then drops a via inside its
        # keep-out (neo6502 /A15: 0.025-grid rescue via 0.272mm from a 4.25mm
        # BUS pad whose center sat 2.6mm outside). Stamp the same-net pad via
        # keep-out from the FULL board; cells outside the fenced window are
        # unreachable anyway, so the extra stamps are inert.
        from obstacle_map import same_net_pad_via_keepout_cells, _stamp_rungs_at_own_via
        _w581 = None if _debug_via else window.board_info.board_bounds
        _snpc_active = (getattr(cfg, 'same_net_pad_clearance', -1.0) or -1.0) > 0
        if _snpc_active:
            _cells581 = same_net_pad_via_keepout_cells(pcb_data, net_id, cfg, window=_w581)
            if len(_cells581):
                obstacles.add_blocked_vias_batch(_cells581)
            # #1226: and the rungs the net may search at, each at its own via.
            _stamp_rungs_at_own_via(
                obstacles, cfg,
                lambda s, c: s.add_blocked_vias_batch(
                    same_net_pad_via_keepout_cells(pcb_data, net_id, c, window=_w581)),
                populated_only=True)
        # Constrain the route to the window: drop endpoints outside it and keep the
        # source/target overrides from punching the fence, so the A* can never leave
        # the stamped region and cross foreign copper the window never modelled (#396).
        bounds = None
        if window.board_info.board_bounds:
            wcoord = GridCoord(cfg.grid_step)
            _wx0, _wy0, _wx1, _wy1 = window.board_info.board_bounds
            _g0 = wcoord.to_grid(_wx0, _wy0)
            _g1 = wcoord.to_grid(_wx1, _wy1)
            bounds = (_g0[0], _g0[1], _g1[0], _g1[1])
        if env_knobs.RESCUE_DEBUG_VIA:
            # Debug probe: report the window box and whether a named via cell
            # is blocked in THIS rung's map (KICAD_RESCUE_DEBUG_VIA="x,y").
            try:
                from routing_config import GridCoord as _GC
                _dx, _dy = (float(t) for t in
                            env_knobs.RESCUE_DEBUG_VIA.split(','))
                _c = _GC(cfg.grid_step)
                _g = _c.to_grid(_dx, _dy)
                print(f"    RESCUE-DEBUG net={net_id} window="
                      f"{window.board_info.board_bounds} via_size={cfg.via_size} "
                      f"probe=({_dx},{_dy}) blocked={obstacles.is_via_blocked(_g[0], _g[1])} "
                      f"segs_in_window={len(window.segments)}")
            except Exception as _e:
                print(f"    RESCUE-DEBUG failed: {_e}")
        # Aim the route at THIS gap's two islands. The window crop severs
        # copper, and get_net_endpoints' largest-two-groups split then picks
        # two fragments of the same trunk as the route's sides, dropping the
        # island the gap analysis chose (USB_D_P: target set was the far
        # trunk half parked in the fence ring; the BGA ball was never aimed
        # at, so the small-via rungs never even pointed at the pocket).
        if split_err and strict_endpoints:
            # #570: no anchors for THIS gap's sides (reached here only when RESCUE_DEBUG_VIA is set)
            continue
        # #1146: the keep-away band of the whole board's copper, priced only
        # where it reaches the window the rung routes in (the clone is per
        # attempt, so nothing needs clearing). The rung's grid is fine enough
        # that the board-wide band would cost about a minute per stamp.
        _ka_stamped = stamp_keep_away(obstacles, cfg, pcb_data, net_id,
                                      window=window.board_info.board_bounds)
        if pending_pad_nets and not _ka_stamped:
            _sh_rows = _unrouted_pad_shadow_rows(
                cfg, pcb_data, net_id, pending_pad_nets,
                window.board_info.board_bounds)
            if _sh_rows is not None and len(_sh_rows):
                obstacles.set_layer_proximity_batch(_sh_rows)
        try:
            blocked_rows = (
                {(r[0], r[1], r[2]) for r in list(src_over) + list(tgt_over)
                 if obstacles.is_blocked(r[0], r[1], r[2])}
                if src_over is not None and tgt_over is not None else None
            )
        except Exception:
            blocked_rows = None
        # Route conversion can report a terminal neck. Retain those rows with
        # the winning rung until the enclosing far transaction publishes.
        rows = None
        if _speculative_rescue.get():
            from fab_tiers import _LEDGER
            rows = _LEDGER['narrowed']
            start = len(rows)
        try:
            result = route_net_with_obstacles(window, net_id, cfg, obstacles, bounds=bounds,
                                              sources_override=src_over,
                                              targets_override=tgt_over)
        finally:
            if rows is not None:
                narrowing = rows[start:]
                del rows[start:]
        searched = (cfg, src_over, tgt_over, blocked_rows, result)
        if result and not result.get('failed'):
            if _result_escapes_window(result, window, cfg):
                print(f"    rescue rung rejected: route escaped the window "
                      f"bounds (fence leak) net={net_id}")
                continue
            _tie_bad = _tie_band_violations(
                pcb_data, net_id, cfg, result.get('new_segments') or [])
            if _tie_bad:
                _s, _p, _d = _tie_bad[0]
                print(f"    rescue rung rejected: {len(_tie_bad)} segment(s) "
                      f"ride net-tie partner pad "
                      f"{_p.component_ref}.{_p.pad_number} sub-clearance "
                      f"beyond KiCad's waiver (worst {_d:.3f}mm)")
                continue
            if rows is not None and narrowing:
                result['_rescue_narrowing'] = narrowing
            return result, cfg
    # Compact-net starved-pad window fallback: when a gap-centered window fails
    # and clips the board close to another pad/point of this compact net (< margin),
    # expand once to cover the net's pads + breathing room (capped to fine-grid
    # cell budget) so an escape via off a non-gap pad is visible.
    if (_window_box is None and not strict_endpoints and not fast_ladder
            and not fit_gap and not (cancel_check and cancel_check())
            and (deadline is None or time.time() <= deadline)):
        _bb = getattr(getattr(pcb_data, 'board_info', None), 'board_bounds', None)
        _wb = getattr(getattr(window, 'board_info', None), 'board_bounds', None)
        if _bb and _wb and 2 <= len(_all_net_pads) <= 16:
            _bx0, _by0, _bx1, _by1 = _bb
            _wx0, _wy0, _wx1, _wy1 = _wb
            _ix0 = min(ax, bx)
            _ix1 = max(ax, bx)
            _iy0 = min(ay, by)
            _iy1 = max(ay, by)
            for _p in _all_net_pads:
                if _p.global_x < _ix0:
                    _ix0 = _p.global_x
                if _p.global_x > _ix1:
                    _ix1 = _p.global_x
                if _p.global_y < _iy0:
                    _iy0 = _p.global_y
                if _p.global_y > _iy1:
                    _iy1 = _p.global_y
            if island_points:
                for _ptx, _pty in island_points:
                    if _ptx < _ix0:
                        _ix0 = _ptx
                    if _ptx > _ix1:
                        _ix1 = _ptx
                    if _pty < _iy0:
                        _iy0 = _pty
                    if _pty > _iy1:
                        _iy1 = _pty
            _m = defaults.RESCUE_WINDOW_MARGIN
            _starved = (
                (_ix0 - _wx0 < _m and _wx0 > _bx0 + 1e-6)
                or (_wx1 - _ix1 < _m and _wx1 < _bx1 - 1e-6)
                or (_iy0 - _wy0 < _m and _wy0 > _by0 + 1e-6)
                or (_wy1 - _iy1 < _m and _wy1 < _by1 - 1e-6)
            )
            if _starved:
                _pad = defaults.RESCUE_MIN_WINDOW_HALF
                _ex0 = max(_bx0, min(_wx0, _ix0 - _pad))
                _ex1 = min(_bx1, max(_wx1, _ix1 + _pad))
                _ey0 = max(_by0, min(_wy0, _iy0 - _pad))
                _ey1 = min(_by1, max(_wy1, _iy1 + _pad))
                _ehx = (_ex1 - _ex0) * 0.5
                _ehy = (_ey1 - _ey0) * 0.5
                _grid_f = min(config.grid_step, defaults.RESCUE_GRID_STEP)
                _budget_f = defaults.RESCUE_MAX_WINDOW_CELLS * _grid_f * _grid_f * 0.25
                _exp_gc = GridCoord(_choose_grid(config, _ehx, _ehy))
                _old_gc = GridCoord(fine_grid)
                _grid_grew = (
                    _exp_gc.to_grid(_ex0, _ey0) != _old_gc.to_grid(_wx0, _wy0)
                    or _exp_gc.to_grid(_ex1, _ey1) != _old_gc.to_grid(_wx1, _wy1)
                )
                if (0.5 < _ehx <= 18.0 and 0.5 < _ehy <= 18.0
                        and _ehx * _ehy <= _budget_f
                        and _grid_grew):
                    _starved_res, _starved_cfg = _attempt_edge_impl(
                        pcb_data, net_id, gap, config, net_clearances,
                        strict_endpoints=strict_endpoints,
                        island_points=island_points,
                        pending_pad_nets=pending_pad_nets,
                        deadline=deadline, cancel_check=cancel_check,
                        fit_gap=fit_gap, fast_ladder=fast_ladder,
                        _window_box=((_ex0 + _ex1) * 0.5, (_ey0 + _ey1) * 0.5, _ehx, _ehy))
                    if _starved_res is not None:
                        return _starved_res, _starved_cfg
    # Wave 11A: frontier-triggered full-board detour expansion. When a clipped
    # rescue window fails on a compact net whose search was NOT trapped in a
    # local pocket (both probes reached max_probe_iterations, or its blocked
    # frontier actually hit a clipped window boundary), a wide detour around an
    # IC/connector may lie just outside the clipped window (e.g. wiggleport
    # MOD7_PIN3/4/6). Retry ONCE on the full board at max(fine_grid, 0.05mm)
    # when the full-board cell count fits a bounded budget.
    if (allow_full_board_fallback and d >= 20.0
            and _window_box is None and not strict_endpoints and not fit_gap
            and searched is not None
            and not (cancel_check and cancel_check())
            and (deadline is None or time.time() <= deadline)):
        _bb2 = getattr(getattr(pcb_data, 'board_info', None), 'board_bounds', None)
        _wb2 = getattr(getattr(window, 'board_info', None), 'board_bounds', None)
        if _bb2 and _wb2 and 2 <= len(_all_net_pads) <= 16:
            _bx0, _by0, _bx1, _by1 = _bb2
            _wx0, _wy0, _wx1, _wy1 = _wb2
            _clip_x0 = _wx0 > _bx0 + 1e-6
            _clip_x1 = _wx1 < _bx1 - 1e-6
            _clip_y0 = _wy0 > _by0 + 1e-6
            _clip_y1 = _wy1 < _by1 - 1e-6
            if _clip_x0 or _clip_x1 or _clip_y0 or _clip_y1:
                _last_cfg, _, _, _, _last_res = searched
                _probe_lim = int(getattr(_last_cfg, 'max_probe_iterations', 5000) or 5000)
                _ifwd = int((_last_res or {}).get('iterations_forward', 0) or 0)
                _ibwd = int((_last_res or {}).get('iterations_backward', 0) or 0)
                _fwd_ok = _ifwd >= _probe_lim
                _bwd_ok = _ibwd >= _probe_lim
                _hit_clip = (_fwd_ok and _bwd_ok)
                if not _hit_clip:
                    _lg = float(getattr(_last_cfg, 'grid_step', fine_grid) or fine_grid)
                    _tol_mm = max(1.0, 6.0 * _lg)
                    def _hits_clip_edge(_cells):
                        for _bc in (_cells or ()):
                            _bcx = _bc[0] * _lg
                            _bcy = _bc[1] * _lg
                            if ((_clip_x0 and _bcx <= _wx0 + _tol_mm)
                                    or (_clip_x1 and _bcx >= _wx1 - _tol_mm)
                                    or (_clip_y0 and _bcy <= _wy0 + _tol_mm)
                                    or (_clip_y1 and _bcy >= _wy1 - _tol_mm)):
                                return True
                        return False
                    _fwd_bc = (_last_res or {}).get('blocked_cells_forward') or ()
                    _bwd_bc = (_last_res or {}).get('blocked_cells_backward') or ()
                    _leg_bc = (_last_res or {}).get('blocked_cells') or ()
                    # Expanding to full-board only helps if every locally-stopped
                    # direction itself hit a clipped window boundary (not a local pocket).
                    _fwd_edge = _fwd_ok or _hits_clip_edge(_fwd_bc) or _hits_clip_edge(_leg_bc)
                    _bwd_edge = _bwd_ok or _hits_clip_edge(_bwd_bc) or _hits_clip_edge(_leg_bc)
                    _hit_clip = _fwd_edge and _bwd_edge
                if _hit_clip:
                    _fb_grid = min(float(getattr(config, 'grid_step', 0.1) or 0.1),
                                   max(float(fine_grid), 0.05))
                    _fb_w = max(0.0, _bx1 - _bx0)
                    _fb_h = max(0.0, _by1 - _by0)
                    _fb_n_lyrs = max(1, len(getattr(config, 'layers', ()) or ()))
                    if (_fb_grid > 0.0 and _fb_w > 1.0 and _fb_h > 1.0
                            and (_fb_w / _fb_grid) * (_fb_h / _fb_grid) * _fb_n_lyrs <= 10_000_000):
                        _fb_cfg = config
                        if (len(getattr(config, 'layers', ()) or ()) <= 2
                                and not getattr(pcb_data, 'zones', None)
                                and getattr(config, 'via_cost', 50) > 30
                                and d >= 25.0):
                            _fb_cfg = replace(config, via_cost=25)
                        return _attempt_edge_impl(
                            pcb_data, net_id, gap, _fb_cfg, net_clearances,
                            strict_endpoints=strict_endpoints,
                            island_points=island_points,
                            pending_pad_nets=pending_pad_nets,
                            deadline=deadline, cancel_check=cancel_check,
                            fit_gap=fit_gap, fast_ladder=True,
                            _window_box=((_bx0 + _bx1) * 0.5, (_by0 + _by1) * 0.5,
                                         _fb_w * 0.5 + 0.5, _fb_h * 0.5 + 0.5),
                            _grid_override=_fb_grid)
    return None, None


def _tie_band_violations(pcb_data, net_id, cfg, segments):
    """Rescue copper riding a net-tie PARTNER pad's band beyond KiCad's waiver.

    A Kelvin-shunt sense net can only exit its tab through the partner pad's
    copper, and the net-tie corridor legally allows that passage -- but
    KiCad's waiver (DRC_ENGINE::IsNetTieExclusion) is per ITEM: it forgives a
    segment only when its contact with the partner lies on the tied net's OWN
    pad. A rescue approach that then RUNS ALONGSIDE the partner pad
    sub-clearance without touching the own pad ships real violations
    (cynthion R1: kicad-cli clearance 0.011-0.039 actual vs 0.100 +
    shorting_items; the R2/R59 baseline pad-segment DRC is the same class).
    Reuses check_drc's exact geometry AND waiver so this gate matches the
    grader; graded at the RUNG's own clearance, so the accepted neck-to-floor
    residual class (#276) is not re-flagged. Checked against the FULL board
    (the window crop may drop the footprint the waiver needs).

    Returns [(seg, pad, dist)] offenders; empty = clean."""
    try:
        exempt = pcb_data.net_tie_exempt_pad_ids(net_id)
    except Exception:
        return []
    if not exempt:
        return []
    from check_drc import check_pad_segment_overlap, _net_tie_span_waived
    partners = [p for plist in pcb_data.pads_by_net.values() for p in plist
                if id(p) in exempt and p.net_id != net_id]
    if not partners:
        return []
    bad = []
    for seg in segments:
        for pad in partners:
            viol, dist, _pt = check_pad_segment_overlap(
                pad, seg, cfg.clearance, cfg.layers)
            if viol and not _net_tie_span_waived(pcb_data, seg, net_id, pad,
                                                 cfg.clearance):
                bad.append((seg, pad, dist))
    return bad


def _result_escapes_window(result, window, cfg):
    """True when any NEW copper lands outside the rescue window (+1 grid step).

    Belt-and-braces behind the #396 fence: the window obstacle map models
    nothing beyond its bounds, so copper placed out there was routed blind
    (butterstick DQ11: a #338 exemption hole let the A* slip past the fence
    and drop a via on unseen +3V3 copper). Any escape = the rung failed."""
    bb = window.board_info.board_bounds
    if not bb:
        return False
    tol = cfg.grid_step + 1e-6
    x0, y0, x1, y1 = bb[0] - tol, bb[1] - tol, bb[2] + tol, bb[3] + tol

    def _out(x, y):
        return not (x0 <= x <= x1 and y0 <= y <= y1)

    for s in result.get('new_segments', []) or []:
        if _out(s.start_x, s.start_y) or _out(s.end_x, s.end_y):
            return True
    for v in result.get('new_vias', []) or []:
        if _out(v.x, v.y):
            return True
    return False


def _unconnected_pads_info(comp_pads):
    """failed_pads_info rows for every pad outside the main component."""
    main = _main_component(comp_pads)
    out = []
    for cid, pads in sorted(comp_pads.items()):
        if cid == main:
            continue
        for p in pads:
            out.append({'component_ref': p.component_ref,
                        'pad_number': p.pad_number,
                        'x': p.global_x, 'y': p.global_y})
    return out


def _fold_into_result(state, prev, merged):
    """Fold `merged`'s copper into `prev`, the net's AUTHORITATIVE result.

    A separate entry in state.results is dropped by route.py's #87
    superseded-result filter (only routed_results survive), so the copper
    joins `prev`, and a later rip takes it with the rest of the net. But a
    pre-existing net put back by a restore is authoritative through its
    custody registration (`is_existing_route`), which is NOT on the
    write-list: its copper is the input file's, written verbatim. Copper
    folded into it alone was written by nobody, and the orphan pass then
    deleted it from the board (vis_nir_spec: a GND tap retry ripped
    Net-(J11-D--PadA7), the escalation reconnected the restored net, and the
    file shipped it open). That copper also rides an entry of its own,
    `extends` naming `prev`, which the filter keeps while `prev` is the
    net's result.
    """
    segs = list(merged['new_segments'])
    vias = list(merged['new_vias'])
    prev['new_segments'] = list(prev.get('new_segments') or []) + segs
    prev['new_vias'] = list(prev.get('new_vias') or []) + vias
    if (segs or vias) and (
        prev.get('is_existing_route')
        or not any(r is prev for r in state.results)
    ):
        state.results.append({'net_name': merged.get('net_name'),
                              'net_id': merged['net_id'],
                              'new_segments': segs, 'new_vias': vias,
                              'iterations': merged.get('iterations', 0),
                              'extends': prev})


def _find_cap_relocation(pcb_data, fp, extra_avoid_vias, extra_avoid_segs,
                         clearance, max_disp=3.0, config=None):
    """#666/IO_9: nearest legal position for a 2-pad movable passive whose
    pad conflicts with a rescue via -- minimal displacement, rotation kept,
    exact-checked (pads vs all foreign copper incl. the pending escape
    copper, other footprints' pads, and drills). Returns (new_x, new_y) or
    None. The caller ships the cap-conflicting escape ONLY when this
    relocation exists, so the post-write move can never strand the board
    in a known-illegal state.

    With a `config`, a cap pad and another net's item are priced at the
    clearance check_drc grades the pair at (#1136,
    `pad_pair_clearance_before_override`: the track's layer, or the copper
    the two share), starting from `clearance`; without one, at `clearance`.
    A same-net pad keeps `clearance`."""
    import math as _m
    from geometry_utils import point_to_segment_distance as _p2s

    own_ids = {p.net_id for p in fp.pads}
    if config is None or config.pair_clearance_inert():
        def _clr(pad, other_net, layer=None, other_pad=None):
            return clearance
    else:
        _memo = {}

        def _clr(pad, other_net, layer=None, other_pad=None):
            # every candidate position re-asks the same pairs
            k = (id(pad), other_net, layer, id(other_pad))
            v = _memo.get(k)
            if v is None:
                v = _memo[k] = config.pad_pair_clearance_before_override(
                    pad, other_net, layer, other_pad=other_pad,
                    base=clearance)
            return v
    cands = []
    step = 0.1
    r = step
    while r <= max_disp + 1e-9:
        n = max(8, int(2 * _m.pi * r / step))
        for k in range(n):
            th = 2 * _m.pi * k / n
            cands.append((r, fp.x + r * _m.cos(th), fp.y + r * _m.sin(th)))
        r += step
    cands.sort(key=lambda c: c[0])

    # Pre-filter segments, vias, and foreign pads ONCE to the footprint's
    # reachable bounding box (eliminates O(cands * full_board) scans).
    _fp_pad_xs = [p.global_x for p in fp.pads] or [fp.x]
    _fp_pad_ys = [p.global_y for p in fp.pads] or [fp.y]
    _fp_pad_max_h = max((max(p.size_x, p.size_y) * 0.5 for p in fp.pads), default=1.0)
    _max_c_est = config.max_pair_clearance(clearance) if (config is not None and hasattr(config, 'max_pair_clearance')) else clearance
    _max_c_est = max(_max_c_est, 1.0)
    _reach_m = max_disp + _fp_pad_max_h + _max_c_est + 2.0
    _bx0 = min(_fp_pad_xs) - _reach_m
    _bx1 = max(_fp_pad_xs) + _reach_m
    _by0 = min(_fp_pad_ys) - _reach_m
    _by1 = max(_fp_pad_ys) + _reach_m
    _fp_layers = {l for p in fp.pads for l in (p.layers or ())}
    _fp_has_th = any(bool(p.drill and p.drill > 0) for p in fp.pads)

    _all_segs = list(pcb_data.segments)
    if extra_avoid_segs:
        _all_segs.extend(extra_avoid_segs)
    _near_segs = [
        s for s in _all_segs
        if (_fp_has_th or s.layer in _fp_layers)
        and (max(s.start_x, s.end_x) + s.width * 0.5 >= _bx0)
        and (min(s.start_x, s.end_x) - s.width * 0.5 <= _bx1)
        and (max(s.start_y, s.end_y) + s.width * 0.5 >= _by0)
        and (min(s.start_y, s.end_y) - s.width * 0.5 <= _by1)
    ]
    _all_vias = list(pcb_data.vias)
    if extra_avoid_vias:
        _all_vias.extend(extra_avoid_vias)
    _near_vias = [
        v for v in _all_vias
        if (_bx0 - v.size * 0.5 <= v.x <= _bx1 + v.size * 0.5)
        and (_by0 - v.size * 0.5 <= v.y <= _by1 + v.size * 0.5)
    ]
    _near_fp_pads = [
        p2 for fp2 in pcb_data.footprints.values()
        if fp2.reference != fp.reference
        for p2 in fp2.pads
        if (_bx0 - p2.size_x * 0.5 <= p2.global_x <= _bx1 + p2.size_x * 0.5)
        and (_by0 - p2.size_y * 0.5 <= p2.global_y <= _by1 + p2.size_y * 0.5)
    ]

    def _pad_ok(px, py, pad):
        half = max(pad.size_x, pad.size_y) / 2.0
        for s in _near_segs:
            if s.net_id in own_ids and s.net_id == pad.net_id:
                continue
            if s.layer not in pad.layers and not (pad.drill and pad.drill > 0):
                continue
            if _p2s(px, py, s.start_x, s.start_y, s.end_x, s.end_y) \
                    < half + s.width / 2.0 + _clr(pad, s.net_id, s.layer):
                return False
        for v in _near_vias:
            if v.net_id == pad.net_id:
                continue
            if _m.hypot(v.x - px, v.y - py) < \
                    half + v.size / 2.0 + _clr(pad, v.net_id):
                return False
        for p2 in _near_fp_pads:
            if p2.net_id == pad.net_id and p2.net_id != 0 \
                    and not (p2.drill and p2.drill > 0):
                continue
            # Axis-aligned rect-rect gap (a circumscribed-radius test
            # over-blocks the whole under-BGA decap field: two 0.46mm
            # pads at 0.5mm pitch read as grazing when 0.24mm apart).
            _gx = abs(p2.global_x - px) - (p2.size_x + pad.size_x) / 2.0
            _gy = abs(p2.global_y - py) - (p2.size_y + pad.size_y) / 2.0
            # a same-net (through-hole) pad keeps the flat value
            _c2 = (clearance if p2.net_id == pad.net_id and p2.net_id
                   else _clr(pad, p2.net_id, other_pad=p2))
            if _m.hypot(max(_gx, 0.0), max(_gy, 0.0)) < _c2:
                return False
        bb = pcb_data.board_info.board_bounds
        if bb and not (bb[0] + 0.55 <= px <= bb[2] - 0.55
                       and bb[1] + 0.55 <= py <= bb[3] - 0.55):
            return False
        return True

    for _r, nx, ny in cands:
        dx, dy = nx - fp.x, ny - fp.y
        if all(_pad_ok(p.global_x + dx, p.global_y + dy, p) for p in fp.pads):
            return nx, ny
    return None


def _cap_conflicts(pcb_data, fan_vias, net_id, config) -> dict:
    """#666/IO_9: the movable 2-pad passives a rescue escape's vias land on,
    `{reference: footprint}`: every unlocked MOVABLE_PASSIVE_PREFIXES
    footprint with at most two copper pads, one of them another net's pad
    within a via's reach of its centre (the pad's circumscribed radius). The
    pad and the via are priced at the clearance check_drc grades the pair at
    (#1136, `pad_pair_clearance_before_override`); `config.clearance` on a
    board that declares no class and no .kicad_dru rule."""
    from bga_fanout.geometry import MOVABLE_PASSIVE_PREFIXES
    conf = {}
    for v in (fan_vias or []):
        for f2 in pcb_data.footprints.values():
            cu2 = [p for p in f2.pads
                   if any(str(lay).endswith('.Cu') for lay in p.layers)]
            if (getattr(f2, 'locked', False)
                    or not f2.reference.startswith(MOVABLE_PASSIVE_PREFIXES)
                    or len(cu2) > 2):
                continue
            for p2 in cu2:
                d2 = math.hypot(p2.global_x - v['x'], p2.global_y - v['y'])
                if p2.net_id != net_id and d2 < (
                        v['size'] / 2.0 + max(p2.size_x, p2.size_y) / 2.0
                        + config.pad_pair_clearance_before_override(
                            p2, net_id)):
                    conf[f2.reference] = f2
    return conf


def _cap_move_net_names(pcb_data, moves) -> list:
    """Sorted names of the nets of every queued cap move's pads (#666).

    The names the retry recorded when it queued the move win: a move handed
    back from a board parsed separately (the plane finalize without live
    reuse) carries net ids of THAT parse, and names are the same on both."""
    names = set()
    for mv in moves or []:
        if mv.get('net_names'):
            names.update(n for n in mv['net_names'] if n)
            continue
        names.update(pcb_data.nets[n].name for n in (mv.get('net_ids') or [])
                     if n in pcb_data.nets and pcb_data.nets[n].name)
    return sorted(names)


@contextlib.contextmanager
def _caps_at_relocation(pcb_data, moves):
    """#666: the caps of `moves` at their RELOCATED poses for the length of
    the block, then back exactly where they were.

    The would-short guard judges a cap-conflicting escape on the board it
    ships onto. Judged with the cap still on it, the escape's via is a short
    against the very pad the move exists to clear, so it was always declined
    (and its move, queued first, moved the cap with no via to make room for).
    The guard is the stricter judge: `_find_cap_relocation` prices a pad
    against a via or a track by a disc of half its longer side, the guard by
    the pad's rectangle, so a relocation that clears by the disc and grazes
    at a corner is declined here and the cap stays where it is."""
    saved = []
    for mv in moves or []:
        fp = pcb_data.footprints.get(mv['reference'])
        if fp is not None:
            saved.append((fp, fp.x, fp.y,
                          [(p, p.global_x, p.global_y) for p in fp.pads]))
    try:
        mirror_cap_moves(pcb_data, moves)
        yield
    finally:
        for fp, x, y, pads in saved:
            fp.x, fp.y = x, y
            for p, gx, gy in pads:
                p.global_x, p.global_y = gx, gy
        if saved:
            pcb_data._pad_geom_rev = getattr(pcb_data, '_pad_geom_rev', 0) + 1
            for _pa in ('_foreign_hole_cap_cache', '_foreign_pad_arr_cache', '_board_pad_bounds_meta'):
                if hasattr(pcb_data, _pa):
                    setattr(pcb_data, _pa, None)


def mirror_cap_moves(pcb_data, moves) -> list:
    """#666: mirror queued scoped cap moves into `pcb_data` -- the footprint's
    x/y and every pad's global position, by the move's offset. The retry
    queues the cap's OWN rotation, so a translation is the whole move.

    Idempotent: the targets are absolute, so a second call moves nothing.
    That is what lets the GUI mirror at the CLI's sequence point and again
    when its applier moves the live footprint. A footprint that draws the
    board outline (#829) stays where it is, as `write_placed_output` refuses
    to move it. Returns the sorted names of the queued caps' nets: the scope
    of the re-weld."""
    for mv in moves or []:
        fp = pcb_data.footprints.get(mv['reference'])
        if fp is None or getattr(fp, 'owns_board_outline', False):
            continue
        dx = mv['new_x'] - fp.x
        dy = mv['new_y'] - fp.y
        fp.x = mv['new_x']
        fp.y = mv['new_y']
        for p in fp.pads:
            p.global_x += dx
            p.global_y += dy
    if moves:
        pcb_data._pad_geom_rev = getattr(pcb_data, '_pad_geom_rev', 0) + 1
        for _pa in ('_foreign_hole_cap_cache', '_foreign_pad_arr_cache', '_board_pad_bounds_meta'):
            if hasattr(pcb_data, _pa):
                setattr(pcb_data, _pa, None)
    return _cap_move_net_names(pcb_data, moves)


def cap_move_reweld_spec(config, pcb_data, moves) -> dict:
    """#666: the queued cap moves and the re-weld oracle's parameters,
    resolved from THIS run's config.

    route.py's re-weld is built from this on both fronts -- on the written
    file (CLI), or on a staged board in-run (GUI) -- and on the GUI front
    batch_route posts it as `results_data['pending_cap_moves']`, where the
    Route tab's applier moves the live footprint and, for a move the engine
    could not re-weld in-run, runs the staged-save oracle with it
    (`gui_utils.run_kicad_oracle_on_live_board`). One builder, so the
    re-welds cannot be priced differently. Each move gains `net_names`. The
    per-net maps travel by NAME (#1133, #1137): the oracle re-parses its
    board, and the GUI's staged save numbers its nets afresh. The widths are
    the power widths only, as the CLI's re-weld has always passed."""
    from kicad_oracle import oracle_net_widths_by_name
    out = []
    for mv in moves or []:
        m = {k: mv[k] for k in ('reference', 'new_x', 'new_y',
                                'new_rotation', 'net_ids') if k in mv}
        m['net_names'] = _cap_move_net_names(pcb_data, [mv])
        # GUI: where this move's re-weld ran -- 'in-run' (on a staged board
        # at the CLI's sequence point), 'none' (no net to weld), or
        # 'applier' (no staged board: the Route tab re-welds after apply).
        m['reweld'] = mv.get('_666_done') or 'applier'
        out.append(m)
    return {
        'moves': out,
        'nets': _cap_move_net_names(pcb_data, moves),
        'clearance': config.clearance,
        'track_width': config.track_width,
        'via_size': config.via_size,
        'via_drill': config.via_drill,
        'grid_step': config.grid_step,
        'track_via_clearance': config.clearance,
        'hole_to_hole_clearance': config.hole_to_hole_clearance,
        'layer_clearances': dict(config.layer_clearances or {}),
        'layers': list(config.layers or []),
        'layer_costs': (list(config.layer_costs)
                        if getattr(config, 'layer_costs', None) else []),
        'net_widths_by_name': oracle_net_widths_by_name(
            config, pcb_data.nets, fields=('power_net_widths',)),
        'net_clearances_by_name': config.net_clearances_by_name(pcb_data.nets),
        # #1290: the run's resolved edge floor and #581 same-net pad via
        # clearance -- a re-weld is this run's copper like any other.
        'board_edge_clearance': config.board_edge_clearance,
        'same_net_pad_clearance': config.same_net_pad_clearance,
    }


def _save_attribute(undo, obj, name):
    """Journal an attribute, retaining aliases to mutable containers."""
    if name not in vars(obj):
        undo.callback(vars(obj).pop, name, None)
        return
    original = getattr(obj, name)
    undo.callback(setattr, obj, name, original)
    if isinstance(original, list):
        undo.callback(original.__setitem__, slice(None), list(original))
    elif isinstance(original, dict):
        undo.callback(original.update, original.copy())
        undo.callback(original.clear)
    elif isinstance(original, set):
        undo.callback(original.update, original.copy())
        undo.callback(original.clear)


@contextlib.contextmanager
def _copper_savepoint(board):
    """Rollback unless the caller releases the journal after validation."""
    import fab_tiers
    import clearance_ledger
    from kicad_parser import LIVE_COPPER_MEMOS
    with contextlib.ExitStack() as undo:
        for key in ('segments', 'vias', '_unblock_via_sizes', '_copper_epoch',
                    '_via_unblock_failed',
                    '_rescue_map_cache', '_inc_rescue_templates', '_inc_rescue_seen_counts', '_plane_fill_models',
                    '_nr_copper_buckets') + LIVE_COPPER_MEMOS:
            _save_attribute(undo, board, key)
        # Deep-copy nested mutable values in _via_unblock_blame (dict[int, set])
        if '_via_unblock_blame' not in vars(board):
            undo.callback(vars(board).pop, '_via_unblock_blame', None)
        else:
            _vub_orig = getattr(board, '_via_unblock_blame', None)
            undo.callback(setattr, board, '_via_unblock_blame', _vub_orig)
            if _vub_orig is None:
                pass
            elif isinstance(_vub_orig, dict):
                _vub_deep = {
                    k: (set(v) if isinstance(v, set) else list(v) if isinstance(v, list)
                        else dict(v) if isinstance(v, dict) else v)
                    for k, v in _vub_orig.items()
                }
                undo.callback(_vub_orig.update, _vub_deep)
                undo.callback(_vub_orig.clear)
        # Rewinding the epoch must never make a trial map a future cache hit.
        # Isolate mutable derived caches from the checkpoint's objects.
        for key in ('_rescue_map_cache', '_inc_rescue_templates', '_inc_rescue_seen_counts', '_plane_fill_models',
                    '_foreign_seg_arr_cache', '_foreign_via_arr_cache',
                    '_nr_copper_buckets',
                    '_wt4_ref_static_voids_pf',
                    '_wt4_ref_dyn_sig_pf_cache',
                    '_wt4_ref_dyn_poured_pf_cache',
                    '_wt4_ref_dyn_sig_bcache',
                    '_wt4_ref_dyn_poured_bcache',
                    '_prc_pad_grid_cache'):
            vars(board).pop(key, None)
        # Working-map lift records are bound to the outer working_obstacles map;
        # isolate them during speculative builds and restore UNCONDITIONALLY on
        # exit (both commit AND rollback) so committing without rebuilding
        # working_obstacles never leaves pcb_data missing its lift records.
        _lift_attrs = ('_net_tie_lift', '_net_tie_price',
                       '_graphic_own_pad_lift', '_graphic_own_pad_via_lift')
        _saved_lifts = {k: vars(board)[k] for k in _lift_attrs if k in vars(board)}
        for k in _lift_attrs:
            vars(board).pop(k, None)
        _save_attribute(undo, board.board_info, 'min_clearance_used')
        _save_attribute(undo, clearance_ledger, '_min_clearance')
        for rows in fab_tiers._LEDGER.values():
            undo.callback(rows.__delitem__, slice(len(rows), None))
        token = _speculative_rescue.set(True)
        try:
            yield undo
        finally:
            for k in _lift_attrs:
                if k in _saved_lifts:
                    setattr(board, k, _saved_lifts[k])
                else:
                    vars(board).pop(k, None)
            _speculative_rescue.reset(token)


def _lift_trial_copper(board, gone):
    from pcb_modification import bump_copper_epoch
    board.segments[:] = [s for s in board.segments if id(s) not in gone]
    board.vias[:] = [v for v in board.vias if id(v) not in gone]
    # Lifting foreign copper can unblock pads previously memoized as failed
    # in _via_unblock_failed (which is not epoch-keyed).
    if getattr(board, '_via_unblock_failed', None):
        board._via_unblock_failed.clear()
    _blame = getattr(board, '_via_unblock_blame', None) or {}
    if _blame:
        _blame.clear()
    _invalidate_pcb_copper_caches(board)
    bump_copper_epoch(board)


def _exchange_refusal(state, net_id, protected=None):
    """Exchanges have no authority to override protection of either side."""
    import protected_nets
    board, config = state.pcb_data, state.config
    net = board.nets.get(net_id)
    if not net or not net.name or len(board.pads_by_net.get(net_id, ())) < 2:
        return 'no reroutable pad group'
    if protected is None:
        protected = _build_protected_net_ids(state, board, config)
    if (net_id in protected or net_id in (getattr(config, 'bus_member_net_ids', None) or ())
            or net_id in (getattr(state, 'bus_net_to_group', None) or ())):
        return 'protected route'
    result = state.routed_results.get(net_id) or {}
    if (result.get('failed') or result.get('selfgraze') or result.get('is_existing_route')
            or (result.get('extends') or {}).get('is_existing_route')
            or result.get('net_id', net_id) != net_id or result.get('is_diff_pair')
            or result.get('hybrid_escape')):
        return 'protected carrier'
    return (protected_nets.cached_protection_map(board).get(net.name)
            or protected_nets._notes.get(protected_nets.PRO_KEY, {}).get(net.name))


def _exchange_lift(state, net_id, gap):
    from kicad_parser import is_immutable_copper
    board = state.pcb_data
    mark = getattr(board, '_input_copper', None)
    if not mark or mark[0] is None:
        return [], []
    protected = _build_protected_net_ids(state, board, state.config)
    protected.update(o.net_id for copper in (board.segments, board.vias)
                     for o in copper if is_immutable_copper(o))
    if _exchange_refusal(state, net_id, protected):
        return [], []
    # Count claims even from ineligible owners. A stale second carrier cannot
    # confer authority to remove another net's copper.
    claims = {}
    eligible = set()
    for nid, result in state.routed_results.items():
        if not result:
            continue
        if nid != net_id and not _exchange_refusal(state, nid, protected):
            eligible.add(nid)
        for pieces in ('new_segments', 'new_vias'):
            for item in result.get(pieces) or ():
                oid = id(item)
                if claims.setdefault(oid, nid) != nid:
                    claims[oid] = None

    def movable(item):
        return (item.net_id in eligible and claims.get(id(item)) == item.net_id
                and id(item) not in mark[0] and not is_immutable_copper(item)
                and not getattr(item, 'graphic', False))

    _, ax, ay, bx, by = gap
    x0, x1 = min(ax, bx) - 1.5, max(ax, bx) + 1.5
    y0, y1 = min(ay, by) - 1.5, max(ay, by) + 1.5
    segs = [s for s in board.segments if movable(s)
            and max(s.start_x, s.end_x) >= x0 and min(s.start_x, s.end_x) <= x1
            and max(s.start_y, s.end_y) >= y0 and min(s.start_y, s.end_y) <= y1]
    vias = [v for v in board.vias if movable(v) and x0 <= v.x <= x1 and y0 <= v.y <= y1]
    return segs, vias


def _trial_edges_ok(board, edges, config, net_clearances, clearance_margin: float = 0.05):
    allowed = set(config.routable_layers())
    touched = []
    for nid, result, used in edges:
        segs, vias = result['new_segments'], result.get('new_vias') or []
        if (any(s.net_id != nid or s.layer not in allowed for s in segs)
                or any(v.net_id != nid for v in vias)):
            return False
        if vias and not _vias_layers_legal(
                vias, [s for s in board.segments if s.net_id == nid],
                board.pads_by_net[nid], allowed, config.layers):
            return False
        touched.append((nid, segs, vias, used.clearance))
    return _blocker_rip_drc_ok(board, touched, config, net_clearances, clearance_margin=clearance_margin)


def _exchange_gap(state, net_id, gap, island_points, net_clearances,
                  pending_pad_nets=None, cancel_check=None, fast_ladder: bool = False):
    """Leave a verified gap and donor repairs provisional on the outer board."""
    from types import SimpleNamespace
    board, config = state.pcb_data, state.config
    if not env_knobs.RESCUE_BLOCKER_RIP or getattr(config, 'max_rip_up_count', 0) <= 0:
        return None
    lift_s, lift_v = _exchange_lift(state, net_id, gap)
    if not lift_s and not lift_v:
        return None
    num, points, pads = _net_component_info(board, net_id)
    joined = next((group for _, pair, _, group in _rescue_gaps(points, pads)
                   if pair == gap), None)
    if not joined:
        return None
    with _copper_savepoint(board):
        _lift_trial_copper(board, {id(o) for o in lift_s + lift_v})
        result, used = _attempt_edge(board, net_id, gap, config, net_clearances,
                                     strict_endpoints=True, island_points=island_points,
                                     fit_gap=True, pending_pad_nets=pending_pad_nets,
                                     cancel_check=cancel_check, fast_ladder=fast_ladder)
    if result is None:
        return None
    # Price each lifted piece against just the proposed route, with the
    # same exact crossing, layer, drill and clearance tests as final grading.
    def conflicts(item):
        is_track = hasattr(item, 'start_x')
        piece = SimpleNamespace(board_info=board.board_info, pads_by_net={},
                                segments=[item] if is_track else [], vias=[] if is_track else [item])
        touched = [(net_id, result['new_segments'], result.get('new_vias') or [], used.clearance)]
        return not _blocker_rip_drc_ok(piece, touched, config, net_clearances)

    take = [item for item in lift_s + lift_v if conflicts(item)]
    moved = sorted({o.net_id for o in take})
    if not moved or len(moved) > config.max_rip_up_count:
        return None
    before = {nid: _net_component_info(board, nid) for nid in moved}
    with _copper_savepoint(board) as undo:
        _lift_trial_copper(board, {id(o) for o in take})
        _rescue_connect_net(board, net_id, config, net_clearances, trial_edge=result)
        # Commit cleanup can prune a spur. It cannot justify displacing a
        # donor whose piece only conflicted with that discarded geometry.
        if not all(conflicts(item) for item in take):
            return None
        edges = [(net_id, result, used)]
        for nid in moved:
            repairs, cfgs, _ = _rescue_connect_net(
                board, nid, config, net_clearances, cancel_check=cancel_check,
                pending_pad_nets=pending_pad_nets, parts_goal=before[nid][0])
            edges.extend((nid, r, cfg) for r, cfg in zip(repairs, cfgs))
        after, _, pads = _net_component_info(board, net_id)
        if after >= num or not _groups_preserved([joined], _pad_groups(pads)):
            return None
        for nid, (parts, _, groups) in before.items():
            count, _, final = _net_component_info(board, nid)
            if count > parts or not _groups_preserved(_pad_groups(groups), _pad_groups(final)):
                return None
        if (any(_exchange_refusal(state, nid) for nid in [net_id] + moved)
                or not _trial_edges_ok(board, edges, config, net_clearances)):
            return None
        undo.pop_all()
        return edges, take


def _pours_preserved(board, before, net_id):
    """Grade both complete boards. Pour priorities can propagate a local cut."""
    from kicad_parser import pour_zones
    from plane_fill_model import CopperView, get_zone_model
    poured = {z.net_id for z in pour_zones(getattr(board, 'zones', ()))
              if z.net_id != net_id and len(board.pads_by_net.get(z.net_id, ())) >= 2}
    if not poured and not any(z.net_id == net_id for z in getattr(board, 'zones', ()) or ()):
        return True
    after = CopperView(board, board.segments, board.vias)
    try:
        for view in (before, after):
            for z in view.zones:
                if z.net_id in poured or (view is after and z.net_id == net_id):
                    model = get_zone_model(view, z)
                    # The graph falls back to outline credit outside a model's
                    # coverage. Require coverage of the entire credited outline.
                    if model is None or any(model.query_component(x, y) is None
                                            for x, y in z.polygon):
                        return False
        if _net_component_info(after, net_id)[0] != 1:
            return False
        for nid in poured:
            old_count, _, old_pads = _net_component_info(before, nid)
            count, _, pads = _net_component_info(after, nid)
            if count > old_count or not _groups_preserved(_pad_groups(old_pads), _pad_groups(pads)):
                return False
        return True
    except Exception:
        return False


def _publish_far_rescue(state, net_id, edges, taken, local, undo):
    """Publish authoritative results and writer carriers under the obstacle journal."""
    board, config = state.pcb_data, state.config
    ids = [net_id] + sorted({o.net_id for o in taken})
    additions = {nid: [] for nid in ids}
    additions[net_id].extend(local)
    for nid, result, _ in edges:
        additions[nid].append(result)
    final = {nid: _net_component_info(board, nid) for nid in ids}
    prox = _stage_proximity_entries(state, board, config, ids)
    for key in ('results', 'routed_results', 'remaining_net_ids', 'routed_net_ids',
                'track_proximity_cache', 'net_obstacles_cache'):
        _save_attribute(undo, state, key)
    undo.callback(_atomic_refresh_obstacles(
        getattr(state, 'working_obstacles', None), getattr(state, 'net_obstacles_cache', None),
        board, config, ids))

    gone = {id(o) for o in taken}
    changed = []
    for nid in ids:
        results = additions[nid]
        merged = {'net_name': board.nets[nid].name, 'net_id': nid,
                  'new_segments': [s for r in results for s in r['new_segments']],
                  'new_vias': [v for r in results for v in r.get('new_vias') or ()],
                  'iterations': sum(r.get('iterations', 0) for r in results)}
        changed.extend(merged['new_segments'] + merged['new_vias'])
        prev = state.routed_results.get(nid)
        if prev is None:
            state.results.append(merged)
            state.routed_results[nid] = prev = merged
        else:
            # The parent and its extends carriers may alias copper lists.
            # Replace lists on publication, so shallow dict snapshots suffice.
            carriers = [r for r in state.results if r.get('extends') is prev]
            for writer in [prev] + carriers:
                undo.callback(writer.update, writer.copy())
                undo.callback(writer.clear)
                if nid != net_id:
                    for key in ('new_segments', 'new_vias'):
                        writer[key] = [o for o in writer.get(key) or () if id(o) not in gone]
            if any(r is prev for r in state.results) and not prev.get('is_existing_route'):
                state.results[:] = [r for r in state.results if r.get('extends') is not prev]
            _fold_into_result(state, prev, merged)
            prev['iterations'] = (prev.get('iterations') or 0) + merged['iterations']
        if len(board.pads_by_net[nid]) > 2:
            prev['is_multipoint'] = True
        if nid == net_id:
            prev['is_rescue'] = True
        parts, _, pads = final[nid]
        _reconcile_net_bookkeeping(state, board, nid, prev, parts, pads, made_progress=nid == net_id)
    if prox is not None:
        state.track_proximity_cache.update(prox)
    warnings = _note_far_edges(board, config, net_id, edges)
    changed.extend(taken)
    _notify_fragility_change(config, board, [o for o in changed if hasattr(o, 'start_x')],
                             [o for o in changed if hasattr(o, 'x')])
    return warnings


def _note_far_edges(board, config, net_id, edges):
    from fab_tiers import _LEDGER, escalation_rungs, note_narrowing
    from plane_pad_tap import note_clearance_used
    warnings = []
    for nid, result, used in edges:
        _LEDGER['narrowed'].extend(result.get('_rescue_narrowing', ()))
        name = board.nets[nid].name
        if used.clearance < config.clearance - 1e-9:
            note_clearance_used(board, used.clearance, nid, config.clearance, 'net rescue')
        if nid != net_id:
            for seg in result['new_segments']:
                note_narrowing(nid, 'track_width', config.get_net_track_width(nid, seg.layer),
                               seg.width, 'exchange rejoin', net_name=name)
        vias = result.get('new_vias') or []
        if vias:
            diameter = min(v.size for v in vias)
            if nid != net_id:
                note_narrowing(nid, 'via_diameter', config.net_via(nid)[0], diameter,
                               'exchange rejoin', count=len(vias), net_name=name)
            ladder = escalation_rungs(len(board.board_info.copper_layers) or 2,
                                      extra_floors=config.rule_floors(nid))
            if ladder and diameter < min(config.net_via(nid)[0], ladder[0]['via_diameter']) - 1e-9:
                warnings.append(f"net rescue net_{nid}")
    return warnings


def _far_rescue(state, net_id, misses, failed, tries_left, taps, local_edges,
                net_clearances, pending, cancel_check, fast_ladder: bool = False):
    """Finish the target from its ordinary-pass checkpoint or restore it."""
    from plane_fill_model import CopperView
    board, config = state.pcb_data, state.config
    before = CopperView(board, board.segments, board.vias)
    refused = failed - misses
    edges, taken = [], []
    with _copper_savepoint(board) as outer:
        parts, points, pads = _net_component_info(board, net_id)
        while parts > 1:
            if cancel_check and cancel_check():
                return None
            candidate = next((g for g in _rescue_gaps(points, pads) if g[0] not in refused
                              and (g[0] in misses or tries_left > 0)), None)
            if candidate is None:
                return None
            key, gap, island, joined = candidate
            refused.add(key)
            # A newly exposed gap gets its own square-window attempt. Revisiting
            # a known miss spends the rest of its original try.
            windows = (True,) if key in misses else (False, True)
            if key not in misses:
                tries_left -= 1
            for fit in windows:
                with _copper_savepoint(board) as trial:
                    result, used = _attempt_edge(
                        board, net_id, gap, config, net_clearances, island_points=island,
                        fit_gap=fit, strict_endpoints=True, pending_pad_nets=pending,
                        cancel_check=cancel_check, fast_ladder=fast_ladder)
                    if result is None:
                        continue
                    _rescue_connect_net(board, net_id, config, net_clearances, trial_edge=result)
                    count, new_points, new_pads = _net_component_info(board, net_id)
                    if count < parts and _groups_preserved([joined], _pad_groups(new_pads)):
                        parts, points, pads = count, new_points, new_pads
                        edges.append((net_id, result, used))
                        trial.pop_all()
                        break
            else:
                if cancel_check and cancel_check():
                    return None
                exchange = _exchange_gap(state, net_id, gap, island, net_clearances,
                                         pending_pad_nets=pending, cancel_check=cancel_check,
                                         fast_ladder=fast_ladder)
                if exchange:
                    new_edges, displaced = exchange
                    edges.extend(new_edges)
                    taken.extend(displaced)
                    parts, points, pads = _net_component_info(board, net_id)
        if parts != 1 or not edges:
            return None
        messages = []
        kept_taps = _withdraw_unused_escapes(board, net_id, taps, config, log=messages.append)
        if (_net_component_info(board, net_id)[0] != 1 or not _pours_preserved(board, before, net_id)
                or not _trial_edges_ok(board, edges, config, net_clearances)):
            return None
        donors = {o.net_id for o in taken}
        if donors:
            if any(_exchange_refusal(state, nid) for nid in donors | {net_id}):
                return None
            for nid in donors:
                old_count, _, old_pads = _net_component_info(before, nid)
                count, _, final_pads = _net_component_info(board, nid)
                if count > old_count or not _groups_preserved(_pad_groups(old_pads),
                                                              _pad_groups(final_pads)):
                    return None
        if cancel_check and cancel_check():
            return None
        warnings = _publish_far_rescue(state, net_id, edges, taken, kept_taps + local_edges, outer)
        outer.pop_all()
    if warnings:
        from fab_tiers import warn_fab_escalation
        for context in warnings:
            warn_fab_escalation(context)
    trace = getattr(board, '_route_trace', None)
    if trace is not None:
        from pcb_modification import _record_copper_trace
        for nid in {o.net_id for o in taken}:
            segs = [s for s in taken if s.net_id == nid and hasattr(s, 'start_x')]
            vias = [v for v in taken if v.net_id == nid and hasattr(v, 'x')]
            _record_copper_trace(trace, board, segs, vias, {'net_id': nid}, 'rip', False)
        for nid, result, _ in edges:
            _record_copper_trace(trace, board, result['new_segments'], result.get('new_vias') or [],
                                 {'net_id': nid}, 'route', True)
    for message in messages:
        print(message)
    return kept_taps, [(r, cfg) for nid, r, cfg in edges if nid == net_id], taken


def _rescue_forced_oracle_links(state, pcb_data, net_id, net_name, forced_links,
                                config, net_clearances, pending_pad_nets,
                                deadline, cancel_check):
    """Route exact-fill KiCad oracle links at fine rescue geometry when the
    approximate zone model already credits the net as connected (`num0 <= 1`).

    Hardened invariants (Codex Audit 3 #3 + Round 2 review):
      - Resolves both endpoints against pre-trial non-zone physical objects
        (pads, mid-track segments, vias with full physical layer span via
        `via_on_layer`), returning object-identity witnesses (`('pad', idx)`,
        `('seg', id(seg))`, `('via', id(via))`); rejects unresolved endpoints.
      - Routes with `strict_endpoints=True` from pre-trial island witnesses and
        verifies the EXACT SAME two pre-trial physical objects are now in the
        same non-zone component (impossible for new copper to spoof a witness).
      - Validates post-add copper with zero-tolerance `_trial_edges_ok(...,
        clearance_margin=0.0)` (strict segment + via barrel + hole checks),
        7-argument `_make_exact_segment_clearance_checker(..., kicad_epsilon=True)`,
        fail-closed `DesignRules.floor` / `board_info` min track/via floors, and
        affected pour preservation under `_copper_savepoint`.
      - Returns `(edge_results, used_widths, all_resolved, unresolved_links)`.
    """
    from check_connected import check_net_connectivity
    from check_drc import (
        expand_pad_layers, point_to_pad_distance, segment_pad_gap,
        segment_to_segment_distance,
    )
    from connectivity import pad_unflashed_layers
    from geometry_utils import via_on_layer, point_to_segment_distance
    from kicad_parser import Segment as _OLSeg, pad_drill_capsule
    from pcb_modification import (
        add_route_to_pcb_data, bump_copper_epoch,
        _make_exact_segment_clearance_checker,
    )
    from plane_fill_model import CopperView
    from plane_pad_tap import note_clearance_used

    copper_layers = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or getattr(config, 'layers', None) or ('F.Cu', 'B.Cu')
    )

    def _nonzone_components():
        _by_s, _by_v, _ = _net_copper_buckets(pcb_data)
        nsegs = _by_s.get(net_id, [])
        nvias = _by_v.get(net_id, [])
        npads = pcb_data.pads_by_net.get(net_id, [])
        res = check_net_connectivity(net_id, nsegs, nvias, npads, [],
                                     return_graph=True, pcb_data=pcb_data)
        graph = res.get('graph') or {}
        uf = UnionFind()
        for a, b in graph.get('edges', []):
            uf.union(a, b)
        pts_by_c = {}
        obj_to_cid = {}
        segs_by_c = {}
        pad_repr = graph.get('pad_index_repr', {})
        next_u = -1
        for idx, pad in enumerate(npads):
            rep = pad_repr.get(idx)
            cid = uf.find(rep) if rep is not None else next_u
            if rep is None:
                next_u -= 1
            obj_to_cid[('pad', idx)] = cid
            if not pad.sense:
                plys = frozenset(expand_pad_layers(getattr(pad, 'layers', ()), copper_layers))
                pts_by_c.setdefault(cid, []).append((pad.global_x, pad.global_y, plys, ('pad', idx)))
        for si, seg in enumerate(nsegs):
            cid = uf.find(2 * si)
            obj_to_cid[('seg', id(seg))] = cid
            if not seg.sense:
                slys = frozenset((seg.layer,))
                pts_by_c.setdefault(cid, []).append((seg.start_x, seg.start_y, slys, ('seg', id(seg))))
                pts_by_c.setdefault(cid, []).append((seg.end_x, seg.end_y, slys, ('seg', id(seg))))
                segs_by_c.setdefault(cid, []).append((seg, ('seg', id(seg))))
        for vidx, vpid in (graph.get('via_index_repr') or {}).items():
            cid = uf.find(vpid)
            try:
                _v = nvias[vidx]
            except (IndexError, TypeError):
                continue
            obj_to_cid[('via', id(_v))] = cid
            if not _v.sense:
                vlys = frozenset(lyr for lyr in copper_layers if via_on_layer(_v, lyr))
                pts_by_c.setdefault(cid, []).append((_v.x, _v.y, vlys, ('via', id(_v))))
        return pts_by_c, segs_by_c, obj_to_cid

    def _resolve_endpoint(pts_by_c, segs_by_c, ep):
        px, py = float(ep[0]), float(ep[1])
        req_layer = ep[2] if len(ep) > 2 and isinstance(ep[2], str) else None
        best_c, best_d, best_pt, best_obj = None, 1e9, None, None
        for cid, pts in pts_by_c.items():
            for x, y, lset, obj_key in pts:
                if req_layer and lset and req_layer not in lset:
                    continue
                d = math.hypot(x - px, y - py)
                if d < best_d:
                    best_d = d
                    best_c = cid
                    best_pt = (x, y)
                    best_obj = obj_key
        # Also check mid-track segment contact (oracle points can sit mid-segment)
        for cid, slist in segs_by_c.items():
            for seg, obj_key in slist:
                if req_layer and seg.layer != req_layer:
                    continue
                d_raw = point_to_segment_distance(
                    px, py, seg.start_x, seg.start_y, seg.end_x, seg.end_y)
                d_eff = max(0.0, d_raw - 0.5 * (seg.width or 0.0))
                if d_eff < best_d:
                    best_d = d_eff
                    best_c = cid
                    # Project (px, py) onto segment for anchor point
                    dx, dy = seg.end_x - seg.start_x, seg.end_y - seg.start_y
                    l2 = dx * dx + dy * dy
                    t = 0.0 if l2 < 1e-12 else max(0.0, min(1.0, ((px - seg.start_x) * dx + (py - seg.start_y) * dy) / l2))
                    best_pt = (seg.start_x + t * dx, seg.start_y + t * dy)
                    best_obj = obj_key
        return best_c, best_d, best_pt, best_obj

    edge_results = []
    used_widths = []
    unresolved_links = []

    for link in forced_links:
        if cancel_check and cancel_check():
            unresolved_links.append(link)
            continue
        if deadline is not None and time.time() > deadline:
            unresolved_links.append(link)
            continue
        oa, ob = link[0], link[1]
        ax, ay = float(oa[0]), float(oa[1])
        bx, by = float(ob[0]), float(ob[1])
        pts_before, segs_before, _ = _nonzone_components()
        ca, da, wit_pt_a, wit_obj_a = _resolve_endpoint(pts_before, segs_before, oa)
        cb, db, wit_pt_b, wit_obj_b = _resolve_endpoint(pts_before, segs_before, ob)
        if (ca is None or cb is None or wit_obj_a is None or wit_obj_b is None
                or da > 0.35 or db > 0.35):
            unresolved_links.append(link)
            continue
        # Never shortcut an oracle-proven open link via permissive ca == cb:
        # two close pads can satisfy default proximity tolerance while still
        # open in KiCad. Route explicitly between the witness endpoints.
        _same_pre_comp = (ca == cb)
        island_pts = {(round(wit_pt_a[0], 3), round(wit_pt_a[1], 3))}
        if wit_obj_a[0] == 'seg':
            for _sg_w, _ok_w in segs_before.get(ca, ()):
                if _ok_w == wit_obj_a:
                    island_pts.add((round(_sg_w.start_x, 3), round(_sg_w.start_y, 3)))
                    island_pts.add((round(_sg_w.end_x, 3), round(_sg_w.end_y, 3)))
                    break
        if not _same_pre_comp:
            for x, y, _, _ in pts_before.get(ca, ()):
                if math.hypot(x - wit_pt_a[0], y - wit_pt_a[1]) <= 2.0:
                    island_pts.add((round(x, 3), round(y, 3)))
        gap = (math.hypot(wit_pt_a[0] - wit_pt_b[0], wit_pt_a[1] - wit_pt_b[1]),
               wit_pt_a[0], wit_pt_a[1], wit_pt_b[0], wit_pt_b[1])
        if not _same_pre_comp:
            la = [(x, y) for x, y, _, _ in pts_before.get(ca, ()) if math.hypot(x - wit_pt_a[0], y - wit_pt_a[1]) <= 2.0]
            lb = [(x, y) for x, y, _, _ in pts_before.get(cb, ()) if math.hypot(x - wit_pt_b[0], y - wit_pt_b[1]) <= 2.5]
            cp = _closest_pair(la, lb) if (la and lb) else None
            if cp is not None and cp[0] <= gap[0] + 0.5:
                gap = cp

        before_view = CopperView(pcb_data, list(pcb_data.segments), list(pcb_data.vias))
        link_ok = False
        with _copper_savepoint(pcb_data) as undo:
            result, used_cfg = _attempt_edge(
                pcb_data, net_id, gap, config, net_clearances,
                strict_endpoints=True, island_points=island_pts,
                deadline=deadline, cancel_check=cancel_check,
                pending_pad_nets=pending_pad_nets, fit_gap=True)
            if result is None or not result.get('new_segments'):
                unresolved_links.append(link)
                continue
            add_route_to_pcb_data(pcb_data, result, debug_lines=config.debug_lines)
            bump_copper_epoch(pcb_data)
            _invalidate_pcb_copper_caches(pcb_data)

            # Verify the EXACT SAME two pre-trial physical copper objects united
            # (and when permissive proximity already had ca == cb, require the
            # newly emitted segments to physically touch BOTH witness points).
            if _same_pre_comp:
                # Layer-exact physical contact with BOTH original witness objects
                # across a single connected component of newly emitted copper (no air-gap).
                _new_segs_ol = list(result.get('new_segments') or ())
                _new_vias_ol = list(result.get('new_vias') or ())
                _npads_ol = pcb_data.pads_by_net.get(net_id, ())
                _seg_by_id_ol = {id(s): s for s in before_view.segments if s.net_id == net_id}
                _via_by_id_ol = {id(v): v for v in before_view.vias if v.net_id == net_id}

                def _seg_seg_touch(_s1, _s2):
                    if _s1.layer != _s2.layer:
                        return False
                    _t = 0.5 * ((_s1.width or 0.0) + (_s2.width or 0.0)) + 1e-4
                    return segment_to_segment_distance(_s1, _s2) <= _t

                def _via_seg_touch(_v, _s):
                    if not via_on_layer(_v, _s.layer):
                        return False
                    _t = 0.5 * (getattr(_v, 'size', 0.4) or 0.4) + 0.5 * (_s.width or 0.0) + 1e-4
                    return point_to_segment_distance(_v.x, _v.y, _s.start_x, _s.start_y, _s.end_x, _s.end_y) <= _t

                def _via_via_touch(_v1, _v2):
                    _t = 0.5 * ((getattr(_v1, 'size', 0.4) or 0.4) + (getattr(_v2, 'size', 0.4) or 0.4)) + 1e-4
                    return (math.hypot(_v1.x - _v2.x, _v1.y - _v2.y) <= _t
                            and any(via_on_layer(_v1, _cl) and via_on_layer(_v2, _cl) for _cl in copper_layers))

                def _item_touches_witness(_item, _is_via, _wit):
                    _wk, _wv = _wit
                    if _wk == 'pad':
                        _pw = _npads_ol[_wv]
                        _plys = expand_pad_layers(getattr(_pw, 'layers', ()), copper_layers)
                        _unfl = pad_unflashed_layers(_pw, copper_layers)
                        _dc = pad_drill_capsule(_pw) if _unfl else None
                        if _is_via:
                            _vr_i = 0.5 * (getattr(_item, 'size', 0.4) or 0.4)
                            for _pl in _plys:
                                if not via_on_layer(_item, _pl):
                                    continue
                                if _pl in _unfl:
                                    if _dc is not None:
                                        (_c1x, _c1y), (_c2x, _c2y), _dr = _dc
                                        if point_to_segment_distance(_item.x, _item.y, _c1x, _c1y, _c2x, _c2y) <= _dr + _vr_i + 1e-4:
                                            return True
                                elif point_to_pad_distance(_item.x, _item.y, _pw) <= _vr_i + 1e-4:
                                    return True
                            return False
                        if _item.layer not in _plys:
                            return False
                        _hw_i = 0.5 * (_item.width or 0.0)
                        if _item.layer in _unfl:
                            if _dc is None:
                                return False
                            (_c1x, _c1y), (_c2x, _c2y), _dr = _dc
                            _dseg = _OLSeg(start_x=_c1x, start_y=_c1y, end_x=_c2x, end_y=_c2y, width=2.0 * _dr, layer=_item.layer, net_id=net_id)
                            return segment_to_segment_distance(_item, _dseg) <= _dr + _hw_i + 1e-4
                        return segment_pad_gap(_item.start_x, _item.start_y, _item.end_x, _item.end_y, _pw) <= _hw_i + 1e-4
                    if _wk == 'seg':
                        _sw = _seg_by_id_ol.get(_wv)
                        if _sw is None:
                            return False
                        return _via_seg_touch(_item, _sw) if _is_via else _seg_seg_touch(_item, _sw)
                    if _wk == 'via':
                        _vw = _via_by_id_ol.get(_wv)
                        if _vw is None:
                            return False
                        return _via_via_touch(_item, _vw) if _is_via else _via_seg_touch(_vw, _item)
                    return False

                _ns_n = len(_new_segs_ol)
                _uf_ol = UnionFind()
                for _i in range(_ns_n):
                    for _j in range(_i + 1, _ns_n):
                        if _seg_seg_touch(_new_segs_ol[_i], _new_segs_ol[_j]):
                            _uf_ol.union(_i, _j)
                for _vi, _nv in enumerate(_new_vias_ol):
                    _vn = _ns_n + _vi
                    for _i, _ns in enumerate(_new_segs_ol):
                        if _via_seg_touch(_nv, _ns):
                            _uf_ol.union(_vn, _i)
                    for _vj in range(_vi + 1, len(_new_vias_ol)):
                        if _via_via_touch(_nv, _new_vias_ol[_vj]):
                            _uf_ol.union(_vn, _ns_n + _vj)
                _comps_a, _comps_b = set(), set()
                for _i, _ns in enumerate(_new_segs_ol):
                    if _item_touches_witness(_ns, False, wit_obj_a):
                        _comps_a.add(_uf_ol.find(_i))
                    if _item_touches_witness(_ns, False, wit_obj_b):
                        _comps_b.add(_uf_ol.find(_i))
                for _vi, _nv in enumerate(_new_vias_ol):
                    _vn = _ns_n + _vi
                    if _item_touches_witness(_nv, True, wit_obj_a):
                        _comps_a.add(_uf_ol.find(_vn))
                    if _item_touches_witness(_nv, True, wit_obj_b):
                        _comps_b.add(_uf_ol.find(_vn))
                joined_ok = bool(_comps_a & _comps_b)
            else:
                _, _, obj_cid_after = _nonzone_components()
                ca2 = obj_cid_after.get(wit_obj_a)
                cb2 = obj_cid_after.get(wit_obj_b)
                joined_ok = (ca2 is not None and cb2 is not None and ca2 == cb2)

            if joined_ok:
                # Zero-tolerance DRC for BOTH segments and via barrels/holes/pads
                uclr = used_cfg.clearance if used_cfg is not None else config.clearance
                joined_ok = _trial_edges_ok(
                    pcb_data, [(net_id, result, used_cfg or config)],
                    config, net_clearances, clearance_margin=0.0)
            if joined_ok:
                # Fail-closed DesignRules.floor / board_info minimum width & via floors
                _rules_ol = getattr(config, 'rules', None)
                _bi_ol = getattr(pcb_data, 'board_info', None)
                _min_tw_bi = float(getattr(_bi_ol, 'min_track_width', 0.0) or 0.0)
                _min_vd_bi = float(getattr(_bi_ol, 'min_via_diameter', 0.0) or 0.0)
                _min_vdr_bi = float(getattr(_bi_ol, 'min_via_drill', 0.0) or 0.0)
                for _eseg in result.get('new_segments') or ():
                    _wfl = (_rules_ol.floor('track_width', net_id, layer=_eseg.layer)
                            if _rules_ol is not None else None)
                    _req_w = max(float(_wfl) if _wfl is not None else 0.0, _min_tw_bi)
                    if _req_w > 0.0 and _eseg.width + 1e-6 < _req_w:
                        joined_ok = False
                        break
                if joined_ok:
                    for _evia in result.get('new_vias') or ():
                        _vdfl = (_rules_ol.floor('via_diameter', net_id, type='via')
                                 if _rules_ol is not None else None)
                        _vdrfl = (_rules_ol.floor('via_drill', net_id, type='via')
                                  if _rules_ol is not None else None)
                        _req_vd = max(float(_vdfl) if _vdfl is not None else 0.0, _min_vd_bi)
                        _req_vdr = max(float(_vdrfl) if _vdrfl is not None else 0.0, _min_vdr_bi)
                        if (_req_vd > 0.0 and (_evia.size or 0.0) + 1e-6 < _req_vd) or (
                                _req_vdr > 0.0 and (_evia.drill or 0.0) + 1e-6 < _req_vdr):
                            joined_ok = False
                            break
            if joined_ok:
                exact_ok = _make_exact_segment_clearance_checker(
                    pcb_data, clearance=uclr, net_clearances=net_clearances,
                    board_edge_clearance=config.board_edge_clearance, config=config,
                    kicad_epsilon=True)
                for _eseg in result.get('new_segments') or ():
                    if not exact_ok(_eseg.start_x, _eseg.start_y,
                                    _eseg.end_x, _eseg.end_y,
                                    _eseg.layer, net_id, _eseg.width):
                        joined_ok = False
                        break
            if joined_ok and not _pours_preserved(pcb_data, before_view, net_id):
                joined_ok = False

            if not joined_ok:
                unresolved_links.append(link)
                continue

            if used_cfg is not None and used_cfg.clearance < config.clearance - 1e-9:
                note_clearance_used(pcb_data, used_cfg.clearance, net_id=net_id,
                                    requested=config.clearance, site='net rescue')
            undo.pop_all()
            link_ok = True
            edge_results.append(result)
            used_widths.append(used_cfg.track_width if used_cfg else config.track_width)
            print(f"    {GREEN}rescued forced oracle link{RESET}: {net_name} "
                  f"({ax:.2f},{ay:.2f})<->({bx:.2f},{by:.2f}) "
                  f"grid {used_cfg.grid_step:g}, clearance {used_cfg.clearance:g}, "
                  f"track {used_cfg.track_width:g} "
                  f"({len(result.get('new_segments') or [])} segs, "
                  f"{len(result.get('new_vias') or [])} vias)")
        if not link_ok and link not in unresolved_links:
            unresolved_links.append(link)

    all_resolved = (len(unresolved_links) == 0)
    return edge_results, used_widths, all_resolved, unresolved_links


def rescue_failed_nets(state, single_ended_nets, net_clearances=None,
                       progress_callback=None, cancel_check=None,
                       pass_budget_s=None, per_net_budget_s=None):
    """Scoped fine-parameter rescue for every still-failed/partial net.

    Returns a summary dict ({'attempted', 'recovered', 'improved',
    'unchanged', 'pads_reconnected', 'widths', 'time'}) or None when there was
    nothing to rescue (or KICAD_NET_RESCUE=0).

    'widths' is {net: {'requested_mm', 'delivered_mm', and when the rescue emitted width-bearing copper, rescue_* keys describing THIS RESCUE's segments only}} for every net the
    rescue touched -- the width provenance that used to vanish: the ladder
    re-routes at the floor and reports the net `recovered` with
    `failed_single` empty, so a 0.8mm request silently shipping as 0.15mm
    copper was visible only by measuring the board (test-board run 5,
    journal [6]). Consumers: route.py exports this dict verbatim under
    summary['rescue'].

    progress_callback(i, n, "Rescue: <net>") fires per candidate net (#527 --
    this phase can dominate a step's wall clock and used to sit behind one
    static GUI message); cancel_check is honored at net and edge-attempt
    boundaries. Cancellation keeps ordinary joins and withdraws an incomplete
    far-window transaction.
    """
    if not env_knobs.NET_RESCUE:
        return None
    from pcb_modification import add_route_to_pcb_data, remove_route_from_pcb_data
    from plane_pad_tap import note_clearance_used

    pcb_data = state.pcb_data
    config = state.config
    routed_results = state.routed_results

    candidates = []
    for net_name, net_id in sorted(set(single_ended_nets)):
        if net_id not in pcb_data.nets:
            continue
        if len(pcb_data.pads_by_net.get(net_id, [])) < 2:
            continue
        result = routed_results.get(net_id)
        if result is None:
            candidates.append((net_name, net_id, 'failed'))
        elif result.get('failed_pads_info'):
            candidates.append((net_name, net_id, 'partial'))
    if not candidates:
        return None

    print(f"\nPer-net fine-parameter rescue (#331/#371): "
          f"{len(candidates)} candidate net(s)")
    summary = {'attempted': 0, 'recovered': [], 'improved': [],
               'unchanged': [], 'pads_reconnected': 0, 'widths': {},
               'time': 0.0}
    pass_start = time.time()
    _env_total = os.environ.get('KICAD_RESCUE_BUDGET_S')
    _env_net = os.environ.get('KICAD_RESCUE_PER_NET_BUDGET_S')
    try:
        _total_budget_s = float(_env_total) if _env_total is not None else float(
            150.0 if pass_budget_s is None else pass_budget_s)
    except (TypeError, ValueError):
        _total_budget_s = float(150.0 if pass_budget_s is None else pass_budget_s)
    try:
        _per_net_budget_s = float(_env_net) if _env_net is not None else float(
            25.0 if per_net_budget_s is None else per_net_budget_s)
    except (TypeError, ValueError):
        _per_net_budget_s = float(25.0 if per_net_budget_s is None else per_net_budget_s)
    _rec_rem_rf = _reconcile_remaining_s()
    if _rec_rem_rf is not None:
        _total_budget_s = min(_total_budget_s, _rec_rem_rf) if _total_budget_s > 0 else _rec_rem_rf
        _per_net_budget_s = min(_per_net_budget_s, _total_budget_s) if _per_net_budget_s > 0 else _total_budget_s
        if _total_budget_s <= 0.0:
            return summary
    _pass_deadline = (pass_start + _total_budget_s) if _total_budget_s > 0 else None
    _consec_unchanged_nets = 0
    pending_pad_nets = {nid for _, nid, _ in candidates}
    _use_fast_ladder = len(candidates) >= 20
    _copper_layers_r = [
        l for l in (getattr(config, 'layers', None) or ())
        if str(l).endswith('.Cu')
    ]
    _has_zones_r = bool(getattr(pcb_data, 'zones', None))
    if len(candidates) >= 15 and len(_copper_layers_r) <= 2 and not _has_zones_r:
        def _cand_order_key(item):
            _nm, _nid, _k = item
            _ps = pcb_data.pads_by_net.get(_nid) or ()
            if len(_ps) == 2:
                _span = math.hypot(_ps[0].global_x - _ps[1].global_x,
                                   _ps[0].global_y - _ps[1].global_y)
                return (0, round(_span, 2), _nm)
            return (1, len(_ps), _nm)
        candidates.sort(key=_cand_order_key)

    for _cand_idx, (net_name, net_id, kind) in enumerate(candidates):
        pending_pad_nets.discard(net_id)
        if cancel_check and cancel_check():
            print("  Rescue cancelled")
            break
        if _pass_deadline is not None and time.time() > _pass_deadline:
            print(f"  Rescue time budget ({_total_budget_s:.0f}s) reached; stopping rescue pass")
            break
        if (_consec_unchanged_nets >= 8
                and _total_budget_s > 0
                and (time.time() - pass_start) >= min(45.0, _total_budget_s * 0.5)):
            print(f"  Rescue early-stop after {_consec_unchanged_nets} consecutive unchanged net(s) ({time.time() - pass_start:.1f}s)")
            break
        if progress_callback:
            progress_callback(_cand_idx + 1, len(candidates),
                              f"Rescue: {net_name}")
        net_start = time.time()
        _net_deadline = (net_start + _per_net_budget_s) if _per_net_budget_s > 0 else None
        if _pass_deadline is not None:
            _net_deadline = (min(_net_deadline, _pass_deadline)
                             if _net_deadline is not None else _pass_deadline)
        _net_stop = (
            lambda _nd=_net_deadline: (
                bool(cancel_check and cancel_check())
                or (_nd is not None and time.time() > _nd)
            )
        )
        num0, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
        _forced_ol = (getattr(state, 'oracle_links_by_net', None) or {}).get(net_id) or []
        if num0 <= 1:
            if _forced_ol:
                summary['attempted'] += 1
                print(f"  Rescuing {net_name} (exact-fill oracle forced links: {len(_forced_ol)})")
                with _copper_savepoint(pcb_data) as _ol_outer_undo:
                    _ol_edges, _ol_widths, _ol_all_ok, _ol_unres = _rescue_forced_oracle_links(
                        state, pcb_data, net_id, net_name, _forced_ol, config,
                        net_clearances, pending_pad_nets, _net_deadline, cancel_check)
                    # Publish atomically ONLY when every forced link for this net
                    # resolved (partial publication into routed_results would cause
                    # outer lap export to prune remaining unresolved links).
                    if _ol_all_ok:
                        _ol_rb_obs = None
                        if _ol_edges:
                            _ol_rb_obs = _atomic_refresh_obstacles(
                                getattr(state, 'working_obstacles', None),
                                getattr(state, 'net_obstacles_cache', None),
                                pcb_data, config, [net_id])
                            _ol_outer_undo.callback(_ol_rb_obs)
                            _saved_res_ol = list(state.results)
                            _had_rr_ol = net_id in routed_results
                            _prev_rr_snap = copy.copy(routed_results[net_id]) if _had_rr_ol else None
                            _ol_outer_undo.callback(state.results.__setitem__, slice(None), _saved_res_ol)
                            if _had_rr_ol:
                                _orig_rr_obj = routed_results[net_id]
                                _ol_outer_undo.callback(_orig_rr_obj.update, _prev_rr_snap)
                                _ol_outer_undo.callback(_orig_rr_obj.clear)
                            else:
                                _ol_outer_undo.callback(routed_results.pop, net_id, None)
                            merged_ol = {
                                'net_name': net_name,
                                'net_id': net_id,
                                'new_segments': [s for r in _ol_edges for s in (r.get('new_segments') or [])],
                                'new_vias': [v for r in _ol_edges for v in (r.get('new_vias') or [])],
                                'iterations': sum(r.get('iterations', 0) for r in _ol_edges),
                                'is_rescue': True,
                            }
                            _prev_ol = routed_results.get(net_id)
                            if _prev_ol is None:
                                state.results.append(merged_ol)
                                routed_results[net_id] = merged_ol
                            else:
                                _fold_into_result(state, _prev_ol, merged_ol)
                        _ol_res_set = getattr(state, 'oracle_links_resolved', None)
                        if _ol_res_set is None:
                            _ol_res_set = state.oracle_links_resolved = set()
                        _ol_res_set.add(net_id)
                        _ol_fail_set = getattr(state, 'oracle_links_failed', None)
                        if isinstance(_ol_fail_set, set):
                            _ol_fail_set.discard(net_id)
                        if net_id in state.remaining_net_ids:
                            state.remaining_net_ids.remove(net_id)
                        if net_id not in state.routed_net_ids:
                            state.routed_net_ids.append(net_id)
                        summary['recovered'].append(net_name)
                        _consec_unchanged_nets = 0
                        _ol_outer_undo.pop_all()
                    else:
                        _ol_fail_set = getattr(state, 'oracle_links_failed', None)
                        if _ol_fail_set is None:
                            _ol_fail_set = state.oracle_links_failed = set()
                        _ol_fail_set.add(net_id)
                        summary['unchanged'].append(net_name)
            # Checker says connected (zone credit etc.) - nothing else to rescue.
            continue
        summary['attempted'] += 1
        print(f"  Rescuing {net_name} ({kind}, {num0} disconnected parts)")
        _pre_tap_num0 = num0
        _pre_tap_groups0 = _pad_groups(comp_pads)

        # #666 bare-ball escape rung: a stripped or never-fanned SMD ball
        # owns ZERO copper, and no scoped window enters its fenced BGA
        # pocket at nominal geometry -- the recorded signature is 'no
        # rippable blockers found' with a bare pad. Give each such pad a
        # dogbone escape (offset via + pad->via trace; the #589 wave-27
        # escape engine with via-in-pad clamp and fab-ladder rungs) BEFORE
        # gap routing, so the gap route / terminal escalation starts from a
        # via with full layer access instead of a fenced surface pad. The
        # cap-clearance step is deliberately NOT rerun (pre-route only,
        # #666: post-route it strands moved caps' joints, measured 6->13).
        tap_results = []
        if env_knobs.BARE_PAD_ESCAPE:
            from plane_pad_tap import tap_pad_with_escalation
            from kicad_parser import Segment as _Seg, Via as _Via
            try:
                from check_drc import make_off_board_test
                _off_board = make_off_board_test(pcb_data.board_info)
            except Exception:
                _off_board = None
            _tapped = 0
            for _pad in pcb_data.pads_by_net.get(net_id, []):
                if _net_stop():
                    break
                if _tapped >= 4:
                    break
                if _pad.drill and _pad.drill > 0:
                    continue  # a barrel already reaches every layer
                if _off_board is not None and _off_board(_pad.global_x,
                                                        _pad.global_y):
                    # #291: an off-board pad is unreachable by definition --
                    # an escape via drawn for it lands outside the outline
                    # and can only end as board-edge DRC.
                    continue
                _px, _py = _pad.global_x, _pad.global_y
                _reach = max(_pad.size_x, _pad.size_y) / 2.0 + 0.35
                _bare = not any(
                    v.net_id == net_id and abs(v.x - _px) < _reach
                    and abs(v.y - _py) < _reach
                    for v in pcb_data.vias) and not any(
                    s.net_id == net_id
                    and (abs(s.start_x - _px) < _reach
                         and abs(s.start_y - _py) < _reach
                         or abs(s.end_x - _px) < _reach
                         and abs(s.end_y - _py) < _reach)
                    for s in pcb_data.segments)
                if not _bare:
                    continue
                if not escape_has_routable_layer(_pad, config):
                    print(f"    bare-ball escape: {_pad.component_ref}."
                          f"{_pad.pad_number} skipped (no routable layer "
                          f"for its via to reach besides the pad's own; "
                          f"the rest are outside --layers)")
                    continue
                _cu = [l for l in _pad.layers if l.endswith('.Cu')]
                try:
                    _tr = tap_pad_with_escalation(
                        _pad, _cu[0] if _cu else None, net_id, pcb_data,
                        config, max_search_radius=1.5,
                        via_size=config.via_size,
                        via_drill=config.via_drill,
                        same_net_pad_clearance=config.same_net_pad_clearance,
                        verbose=False, fine_for_all=True)
                except Exception:
                    _tr = None
                if not _tr or not _tr.success:
                    # FANOUT-RESCUE rung: on a fine-pitch array where the
                    # fab-floor via cannot fit between balls AT ALL (U3's
                    # 0.5mm pitch busts the half-pitch budget by 3um -- the
                    # RAM_LDM root cause) a plain dogbone tap can never
                    # succeed, and on ROUTED terrain the vialess pad-gap
                    # corridors are consumed too. The full fanout escape
                    # ladder (dogbone + lane-walk + via-in-pad clamp +
                    # surface rescue, net-scoped) is the machinery that
                    # validated 2/2 on exactly this class (#666/#652).
                    _fp = pcb_data.footprints.get(_pad.component_ref)
                    _gsegs, _gvias = [], []
                    # #666: the cap move(s) this escape needs, queued only
                    # once the escape SHIPS (below the would-short guard).
                    _capmv666 = []
                    from kicad_parser import detect_package_type as _dpt
                    if (not _net_stop()
                            and _fp is not None and len(_fp.pads) >= 12
                            and _dpt(_fp) == 'BGA'):
                        try:
                            from bga_fanout import generate_bga_fanout
                            # Post-route: nothing will move a cap off a
                            # rescue via -- every foreign passive is
                            # immovable for via legality (see
                            # immovable_foreign_pads).
                            pcb_data._fanout_all_foreign_immovable = True
                            try:
                                _ft, _fv, *_ = generate_bga_fanout(
                                    _fp, pcb_data, net_filter=[net_name],
                                    layers=list(config.layers),
                                    track_width=config.track_width,
                                    clearance=config.clearance,
                                    via_size=config.via_size,
                                    via_drill=config.via_drill,
                                    escape_method='dogbone',
                                    layer_costs=getattr(config,
                                                        'layer_costs',
                                                        None),
                                    plane_drop='off',
                                    # #1070: THIS run's drill floor, not
                                    # the board's min_hole_to_hole.
                                    hole_to_hole_clearance=(
                                        config.hole_to_hole_clearance))
                            finally:
                                pcb_data._fanout_all_foreign_immovable = \
                                    False
                        except Exception as _fe:
                            print(f"    (fanout-rescue error for "
                                  f"{_pad.component_ref}.{_pad.pad_number}:"
                                  f" {_fe})")
                            _ft, _fv = [], []
                        # PERMISSIVE retry (#666/IO_9): the strict attempt
                        # treats every passive as immovable; when it fails,
                        # allow a MOVABLE cap conflict -- but ship it ONLY
                        # with a verified relocation for the cap, recorded
                        # for the post-write scoped cap move + re-weld
                        # (route.py applies it to the written file; on the
                        # GUI the Route tab's applier moves the live
                        # footprint from results_data['pending_cap_moves'];
                        # the full clearance step is
                        # pre-route only, the scoped move is not). Gate on
                        # NET-FILTERED emptiness: the raw lists can carry
                        # partial copper of a failed escape.
                        _got_own = any(
                            t.get('net_id') == net_id
                            for t in (_ft or [])) or any(
                            v.get('net_id') == net_id
                            for v in (_fv or []))
                        if (not _got_own and not _net_stop()
                                and env_knobs.RESCUE_CAP_MOVE):
                            try:
                                _ft, _fv, *_ = generate_bga_fanout(
                                    _fp, pcb_data, net_filter=[net_name],
                                    layers=list(config.layers),
                                    track_width=config.track_width,
                                    clearance=config.clearance,
                                    via_size=config.via_size,
                                    via_drill=config.via_drill,
                                    escape_method='dogbone',
                                    layer_costs=getattr(
                                        config, 'layer_costs', None),
                                    plane_drop='off',
                                    hole_to_hole_clearance=(
                                        config.hole_to_hole_clearance))
                            except Exception:
                                _ft, _fv = [], []
                            if _ft or _fv:
                                _conf = _cap_conflicts(pcb_data, _fv,
                                                       net_id, config)
                                if _conf:
                                    _av_v = [_Via(
                                        x=v['x'], y=v['y'], size=v['size'],
                                        drill=v['drill'],
                                        layers=v.get('layers',
                                                     ['F.Cu', 'B.Cu']),
                                        net_id=net_id) for v in (_fv or [])]
                                    _av_s = [_Seg(
                                        start_x=t['start'][0],
                                        start_y=t['start'][1],
                                        end_x=t['end'][0],
                                        end_y=t['end'][1],
                                        width=t['width'], layer=t['layer'],
                                        net_id=net_id) for t in (_ft or [])]
                                    _moves = []
                                    for _cf in _conf.values():
                                        _np = _find_cap_relocation(
                                            pcb_data, _cf, _av_v, _av_s,
                                            config.clearance, config=config)
                                        if _np is None:
                                            _moves = None
                                            break
                                        _moves.append(
                                            {'reference': _cf.reference,
                                             'new_x': _np[0],
                                             'new_y': _np[1],
                                             'new_rotation': _cf.rotation,
                                             'net_ids': sorted(
                                                 {p.net_id
                                                  for p in _cf.pads
                                                  if p.net_id})})
                                    if _moves is None:
                                        print(f"    bare-ball escape: "
                                              f"{_pad.component_ref}."
                                              f"{_pad.pad_number} declined "
                                              f"(cap conflict, no legal "
                                              f"relocation)")
                                        _ft, _fv = [], []
                                    else:
                                        # Held, not queued: the escape may
                                        # still be declined below, and a
                                        # move whose escape never ships
                                        # moves a cap to make room for
                                        # nothing.
                                        _capmv666 = _moves
                                        for _mv in _moves:
                                            _mv['net_names'] = sorted(
                                                pcb_data.nets[n].name
                                                for n in _mv['net_ids']
                                                if n in pcb_data.nets)
                                            print(
                                                f"    bare-ball escape: "
                                                f"cap {_mv['reference']} "
                                                f"conflicts -- relocation "
                                                f"to ({_mv['new_x']:.2f},"
                                                f"{_mv['new_y']:.2f}) "
                                                f"verified")
                        _gsegs = [_Seg(
                            start_x=t['start'][0], start_y=t['start'][1],
                            end_x=t['end'][0], end_y=t['end'][1],
                            width=t['width'], layer=t['layer'],
                            net_id=net_id) for t in (_ft or [])
                            if t.get('net_id') == net_id]
                        _gvias = [_Via(
                            x=v['x'], y=v['y'], size=v['size'],
                            drill=v['drill'],
                            layers=v.get('layers', ['F.Cu', 'B.Cu']),
                            net_id=net_id) for v in (_fv or [])
                            if v.get('net_id') == net_id]
                    if not _gsegs and not _gvias:
                        continue
                    # Would-short guard (#468 doctrine, rescue-escape
                    # edition): generate_bga_fanout's conflict model
                    # covers balls/teeth/passives, NOT this run's
                    # routed tracks -- at rescue time the board is
                    # ROUTED, and an unchecked escape ships a short
                    # (measured yh1 K=51: SDQ4's lap-rescue escape at
                    # the 0.127 fab-floor clamp laid 8 segs from
                    # DU1.E3 straight across SDQ3's F.Cu straight --
                    # in-CONTACT + crossing DRC; the trace proved no
                    # choke-point writer laid it). Exact-check every
                    # emitted seg and via against foreign copper;
                    # decline the escape like any other no-escape
                    # outcome rather than ship it.
                    # A cap-conflicting escape is judged with its caps
                    # RELOCATED (#666): that is the board it ships onto, and
                    # judged with a cap still on it the via is a short
                    # against the pad the move exists to clear.
                    _lc666, _vc666 = _leg_clear, _via_site_clear
                    _short666 = None
                    with _caps_at_relocation(pcb_data, _capmv666):
                        for _sg6 in _gsegs:
                            if not _lc666(pcb_data,
                                          [(_sg6.start_x, _sg6.start_y),
                                           (_sg6.end_x, _sg6.end_y)],
                                          _sg6.layer, _sg6.width,
                                          config.clearance, net_id,
                                          config=config):
                                _short666 = 'seg'
                                break
                        if _short666 is None:
                            for _v6 in _gvias:
                                if not _vc666(pcb_data, _v6.x, _v6.y,
                                              config, net_id):
                                    _short666 = 'via'
                                    break
                    # ...and against EACH OTHER (#1070): _via_site_clear sees
                    # only the board's vias, and this escape's own drills are
                    # not on it yet.
                    if _short666 is None and _drills_too_close(
                            _gvias, config.hole_to_hole_clearance):
                        _short666 = 'via'
                    if _short666 is not None:
                        print(f"    bare-ball escape: "
                              f"{_pad.component_ref}.{_pad.pad_number} "
                              f"declined (escape {_short666} would "
                              f"short routed copper)"
                              + (f"; cap(s) "
                                 f"{', '.join(m['reference'] for m in _capmv666)}"
                                 f" stay where they are" if _capmv666
                                 else ""))
                        continue
                    pcb_data.segments.extend(_gsegs)
                    pcb_data.vias.extend(_gvias)
                    # #803: bump the copper epoch -- _blockid_geom_memo and
                    # _via_place_fail_memo key on it, and without this they keep
                    # serving answers computed before this escape existed.
                    pcb_data._copper_epoch = getattr(
                        pcb_data, '_copper_epoch', 0) + 1
                    # The cap moves ride with the escape they make room for:
                    # queued below, once the net's escapes are final.
                    for _mv in _capmv666:
                        # by net NAME: a move can be handed back from a
                        # board parsed separately (route.py, sequence point 2)
                        _mv['_escape_vias'] = [(v.x, v.y, net_name, v.size)
                                               for v in _gvias]
                    tap_results.append({'new_segments': _gsegs,
                                        'new_vias': _gvias,
                                        'iterations': 0,
                                        'cap_moves': _capmv666})
                    _tapped += 1
                    print(f"    bare-ball escape: {_pad.component_ref}."
                          f"{_pad.pad_number} fanout-rescue escape "
                          f"({len(_gsegs)} seg(s), {len(_gvias)} via(s)) "
                          f"(#666)")
                    continue
                _tsegs, _tvias = [], []
                if _tr.via is not None:
                    _v = _tr.via
                    _tvias.append(_Via(
                        x=_v['x'], y=_v['y'], size=_v['size'],
                        drill=_v['drill'],
                        layers=_v.get('layers', ['F.Cu', 'B.Cu']),
                        net_id=net_id))
                for _s in (_tr.segments or []):
                    _tsegs.append(_Seg(
                        start_x=_s['start'][0], start_y=_s['start'][1],
                        end_x=_s['end'][0], end_y=_s['end'][1],
                        width=_s['width'], layer=_s['layer'],
                        net_id=net_id))
                if not _tsegs and not _tvias:
                    continue
                pcb_data.segments.extend(_tsegs)
                pcb_data.vias.extend(_tvias)
                # #803: bump the copper epoch (see the sibling append above).
                pcb_data._copper_epoch = getattr(
                    pcb_data, '_copper_epoch', 0) + 1
                tap_results.append({'new_segments': _tsegs,
                                    'new_vias': _tvias, 'iterations': 0})
                _tapped += 1
                print(f"    bare-ball escape: {_pad.component_ref}."
                      f"{_pad.pad_number} dogbone ({len(_tsegs)} seg(s), "
                      f"{len(_tvias)} via(s)) (#666)")
            if tap_results:
                num0, comp_points, comp_pads = _net_component_info(
                    pcb_data, net_id)

        edge_results = []
        used_widths = []
        stepped_vias = []   # (via the edge's rung drew, vias it shipped)
        failed_gaps = set()
        attempts = 0
        consec_fails = 0
        ordinary_misses = set()
        num = num0
        while attempts < defaults.RESCUE_MAX_EDGES_PER_NET and num > 1:
            if cancel_check and cancel_check():
                break  # additive copper: keep what landed, stop attempting
            if _net_deadline is not None and time.time() > _net_deadline:
                print(f"    rescue net budget reached for {net_name} ({time.time() - net_start:.1f}s)")
                break
            if consec_fails >= 4 and (time.time() - net_start) >= 15.0:
                print(f"    rescue early-stop for {net_name} after {consec_fails} consecutive failed gaps ({time.time() - net_start:.1f}s)")
                break
            candidate = next((g for g in _rescue_gaps(comp_points, comp_pads)
                              if g[0] not in failed_gaps), None)
            if candidate is None:
                break
            key, gap, _isl, _ = candidate
            attempts += 1
            result, used_cfg = _attempt_edge(pcb_data, net_id, gap, config,
                                             net_clearances,
                                             island_points=_isl,
                                             deadline=_net_deadline,
                                             cancel_check=cancel_check,
                                             pending_pad_nets=pending_pad_nets,
                                             fast_ladder=_use_fast_ladder)
            if result is None:
                ordinary_misses.add(key)
                failed_gaps.add(key)
                consec_fails += 1
                continue
            add_route_to_pcb_data(pcb_data, result,
                                  debug_lines=config.debug_lines)
            num_after, comp_points, comp_pads = _net_component_info(pcb_data,
                                                                    net_id)
            if num_after >= num:
                # Window connectivity lied (copper outside the window) - undo.
                remove_route_from_pcb_data(pcb_data, result)
                num, comp_points, comp_pads = _net_component_info(pcb_data,
                                                                  net_id)
                failed_gaps.add(key)
                consec_fails += 1
                continue
            consec_fails = 0
            num = num_after
            if used_cfg.clearance < config.clearance - 1e-9:
                note_clearance_used(pcb_data, used_cfg.clearance, net_id=net_id,
                                    requested=config.clearance,
                                    site='net rescue')
            edge_results.append(result)
            used_widths.append(used_cfg.track_width)
            if result.get('new_vias') and \
                    used_cfg.net_via(net_id)[0] < config.net_via(net_id)[0] - 1e-9:
                stepped_vias.append((used_cfg.net_via(net_id)[0],
                                     len(result['new_vias'])))
            # Print the NET's width, not the board default: a 0.8 mm rail's gap
            # logged "track 0.09" while its segments shipped at 0.1/0.2 (the
            # ledger row said so; the line contradicted it).
            _seg_w = sorted({round(float(getattr(sg, 'width', 0.0)), 4)
                             for sg in result['new_segments']
                             if getattr(sg, 'width', None)})
            _seg_txt = ('/'.join(f'{w:g}' for w in _seg_w) if _seg_w
                        else f'{used_cfg.track_width:g}')
            print(f"    {GREEN}rescued a gap{RESET}: grid {used_cfg.grid_step:g}, "
                  f"clearance {used_cfg.clearance:g}, track "
                  f"{_seg_txt} ({len(result['new_segments'])} segs, "
                  f"{len(result.get('new_vias', []))} vias, "
                  f"{result.get('iterations', 0)} iters)")

        far = None
        prior_failed = len((routed_results.get(net_id) or {}).get('failed_pads_info') or ())
        _allow_far = True
        _far_stop = _net_stop
        if _use_fast_ladder:
            # On mass-rescue boards (>=20 candidates), keep _far_rescue / _exchange_gap
            # from starving later candidates of their ordinary rescue pass.
            if (_total_budget_s > 0
                    and (time.time() - pass_start) >= _total_budget_s * 0.65):
                _allow_far = False
            else:
                _far_dl = time.time() + 3.5
                if _net_deadline is not None:
                    _far_dl = min(_far_dl, _net_deadline)
                _far_stop = (
                    lambda _fd=_far_dl: (
                        bool(cancel_check and cancel_check())
                        or time.time() > _fd
                    )
                )
        if _allow_far and num > 1 and ordinary_misses and not _far_stop():
            far = _far_rescue(state, net_id, ordinary_misses, failed_gaps,
                              defaults.RESCUE_MAX_EDGES_PER_NET - attempts,
                              tap_results, edge_results, net_clearances,
                              pending_pad_nets, _far_stop,
                              fast_ladder=_use_fast_ladder)
        if far is not None:
            tap_results, more, taken = far
            for result, used in more:
                edge_results.append(result)
                used_widths.append(used.track_width)
                if result.get('new_vias') and used.net_via(net_id)[0] < config.net_via(net_id)[0]:
                    stepped_vias.append((used.net_via(net_id)[0], len(result['new_vias'])))
            num, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
            if taken:
                summary.setdefault('exchanges', []).append({
                    'net': net_name, 'moved': sorted({pcb_data.nets[o.net_id].name for o in taken})})
        elif tap_results and num <= 1:
            tap_results = _withdraw_unused_escapes(pcb_data, net_id,
                                                   tap_results, config)
        elif (tap_results and not edge_results and num >= _pre_tap_num0
              and len(getattr(pcb_data.board_info, 'copper_layers', None) or config.layers) == 2):
            # On 2-layer boards, a failed fine-pitch QFP net's bare via-in-pad
            # (0 segments, 0 connectivity progress) builds a solid B.Cu via fence
            # sealing off adjacent pins. Only withdraw if trial-removal under a
            # savepoint preserves every current connected pad group and count.
            from kicad_parser import detect_package_type as _dpt_w
            _all_non_bga = True
            for _tr_w in tap_results:
                if _tr_w.get('new_segments'):
                    _all_non_bga = False
                    break
                for _vw in (_tr_w.get('new_vias') or ()):
                    for _pw in pcb_data.pads_by_net.get(net_id, ()):
                        if math.hypot(_vw.x - _pw.global_x, _vw.y - _pw.global_y) <= max(_pw.size_x, _pw.size_y) * 0.6 + 0.15:
                            _fpw = pcb_data.footprints.get(_pw.component_ref)
                            if _fpw is not None and _dpt_w(_fpw) == 'BGA':
                                _all_non_bga = False
                                break
                    if not _all_non_bga:
                        break
            if _all_non_bga:
                _drop_vids = {id(_vw) for _tr_w in tap_results for _vw in (_tr_w.get('new_vias') or ())}
                if _drop_vids:
                    _cur_groups_w = _pad_groups(comp_pads)
                    with _copper_savepoint(pcb_data) as _w_undo:
                        from pcb_modification import bump_copper_epoch as _bce_w
                        pcb_data.vias[:] = [v for v in pcb_data.vias if id(v) not in _drop_vids]
                        _bce_w(pcb_data)
                        _invalidate_pcb_copper_caches(pcb_data)
                        _wnum, _wpts, _wcpads = _net_component_info(pcb_data, net_id)
                        if (_wnum <= num
                                and _groups_preserved(_cur_groups_w, _pad_groups(_wcpads))
                                and _groups_preserved(_pre_tap_groups0, _pad_groups(_wcpads))):
                            _w_undo.pop_all()
                            num, comp_points, comp_pads = _wnum, _wpts, _wcpads
                            tap_results = []
        # #666: queue the cap moves of the escapes that SHIP. A move is made
        # for its escape's vias (they are what land on the cap), so an escape
        # whose vias were withdrawn above makes room for nothing. The run's
        # sequence points check the vias again before moving the cap: a later
        # pass can still take them out.
        for _r in tap_results:
            if _r.get('cap_moves') and _r.get('new_vias'):
                _pend = getattr(pcb_data, '_pending_cap_moves', None)
                if _pend is None:
                    _pend = pcb_data._pending_cap_moves = []
                _pend.extend(_r['cap_moves'])
                for _mv in _r['cap_moves']:
                    print(f"    bare-ball escape: cap {_mv['reference']} move "
                          f"to ({_mv['new_x']:.2f},{_mv['new_y']:.2f}) "
                          f"queued for post-write (#666)")
        elapsed = time.time() - net_start
        if not edge_results and not tap_results:
            summary['unchanged'].append(net_name)
            _consec_unchanged_nets += 1
            record_net_event(state, net_id, "rescue_failed",
                             {"components": num0, "attempts": attempts,
                              "time_s": round(elapsed, 2)})
            print(f"    {RED}rescue failed{RESET} ({elapsed:.1f}s)")
            continue

        # tap_results ride the same write path as edge copper (#292/#508:
        # copper in pcb_data but absent from state.results is orphan-stripped
        # or ships only via the #666 write-boundary guard). A tap-only
        # outcome ships the dogbone even when the gap route failed -- the
        # terminal escalation and later passes start from escaped terrain.
        merged = {
            'net_name': net_name,
            'net_id': net_id,
            'new_segments': [s for r in (tap_results + edge_results)
                             for s in r['new_segments']],
            'new_vias': [v for r in (tap_results + edge_results)
                         for v in r.get('new_vias', [])],
            'iterations': sum(r.get('iterations', 0) for r in edge_results),
            'is_rescue': True,
        }
        fully = num <= 1
        if far is not None:
            summary['pads_reconnected'] += prior_failed
        elif kind == 'failed':
            # Tap-only copper with ZERO connectivity progress (no gap edge
            # routed, part count unchanged) is escape TERRAIN, not a result:
            # the net is still entirely unrouted, and classifying it as a
            # kept-but-open result moved it from failed_single to
            # open_single in the run summary (test_409/432 contract). The
            # copper still ships via state.results (later passes start from
            # the escaped terrain, the #666 design), but summary
            # classification treats a terrain-only net as a clean failure.
            if not edge_results and not fully and num >= num0:
                merged['rescue_terrain'] = True
            # A FAILED attempt must not throw away copper an EARLIER attempt
            # on this same net already laid. The rescue runs once per
            # disconnected-part count, so a net can be rescued more than
            # once in a run: on interf_u_unrouted_placed /PC-A9 the first
            # attempt (kind=partial) succeeded -- 32 segments, 7 vias,
            # 2 parts folded to 1 -- and the two later attempts (kind=failed)
            # each replaced routed_results[net_id] with a merged dict built
            # ONLY from their own tap_results+edge_results. The successful
            # copper was dropped and the net shipped broken while the log
            # said 'fully reconnected'. Fold into the existing result the
            # same way the partial branch below does.
            _prev = routed_results.get(net_id)
            if _prev is not None:
                merged['new_segments'] = (list(_prev.get('new_segments') or [])
                                          + list(merged['new_segments']))
                merged['new_vias'] = (list(_prev.get('new_vias') or [])
                                      + list(merged['new_vias']))
                merged['iterations'] = (int(_prev.get('iterations') or 0)
                    + int(merged.get('iterations') or 0))
                if _prev.get('rescue_terrain'):
                    merged['rescue_terrain'] = True
            state.results.append(merged)
            if not fully:
                merged['failed_pads_info'] = _unconnected_pads_info(comp_pads)
            routed_results[net_id] = merged
            if net_id in state.remaining_net_ids:
                state.remaining_net_ids.remove(net_id)
            if net_id not in state.routed_net_ids:
                state.routed_net_ids.append(net_id)
        else:
            # Partial multipoint net: fold the rescue copper INTO the net's
            # AUTHORITATIVE result. A separate `merged` entry in
            # state.results is dropped by route.py's #87 superseded-result
            # filter (only routed_results survive) and the phantom pass then
            # orphan-strips its copper from the board -- successful partial
            # rescues shipped BROKEN (the k_seam SDC0_CMD netstory shows
            # rescue_succeeded fully_connected=True while the file stayed
            # open; reproduced deterministically on the parity board).
            prev = routed_results[net_id]
            _fold_into_result(state, prev, merged)
            prev_failed = prev.get('failed_pads_info') or []
            still = ({} if fully else
                     {(p['component_ref'], p['pad_number'])
                      for p in _unconnected_pads_info(comp_pads)})
            new_failed = [p for p in prev_failed
                          if (p['component_ref'], p['pad_number']) in still]
            reconnected = len(prev_failed) - len(new_failed)
            prev['failed_pads_info'] = new_failed
            if reconnected and 'tap_pads_connected' in prev:
                prev['tap_pads_connected'] = (prev.get('tap_pads_connected', 0)
                                              + reconnected)
            summary['pads_reconnected'] += reconnected

        # The rescue put copper on the board, so the persistent working map
        # must be told -- `refresh_net_obstacles` is that contract, spelled
        # once (#806). Rescue builds its OWN pristine windows (keyed on a
        # copper epoch), so it sees its own copper fine; what goes stale is
        # `state.working_obstacles` / `net_obstacles_cache`, which the passes
        # AFTER rescue use -- the pre-existing-victim restore ladder and the
        # final reconciliation. Registration is already done above (both
        # branches put the net in routed_net_ids); only the map was missed.
        #
        # Measured on cparti_fpga's retry step with KICAD_STAGE_AUDIT: rescue
        # was the last remaining source of invariant-E staleness once the
        # #134 sites were fixed -- 3 stale entries and ~3.4k under-blocked
        # cells appearing between the casualty and rescue stage audits.
        if far is None:
            from obstacle_cache import refresh_net_obstacles  # #806
            refresh_net_obstacles(getattr(state, 'working_obstacles', None),
                                  getattr(state, 'net_obstacles_cache', None),
                                  pcb_data, config, [net_id])

        record_net_event(state, net_id, "rescue_succeeded",
                         {"fully_connected": fully,
                          "edges_routed": len(edge_results),
                          "bare_ball_escapes": len(tap_results),
                          "components_before": num0, "components_after": num,
                          "time_s": round(elapsed, 2)})
        bucket = 'recovered' if fully else 'improved'
        summary[bucket].append(net_name)
        if fully or edge_results or num < num0:
            _consec_unchanged_nets = 0
        else:
            _consec_unchanged_nets += 1
        # Width provenance: widths are REQUESTS, and the rescue is the single
        # largest producer of quietly-thinner copper in the chain. Record what
        # was asked and what was delivered so the JSON tells the truth without
        # anyone re-measuring the board.
        _req_w = config.get_net_track_width(net_id, config.layers[0])
        # A HISTOGRAM, not a scalar. `delivered_mm` was min(used_widths) under
        # a name that reads as "what it got", and this net's copper is
        # routinely MIXED: one rail came out 59 segments at 0.0889, 3 at
        # 0.1998 and 67 at 0.2, reported as 0.0889. Both readings mislead in
        # opposite directions -- the minimum makes a mostly-wide rail look
        # uniformly thin, and a mean would hide the thin run entirely.
        #
        # Ampacity is set by the NARROWEST series segment, so `min` stays and
        # keeps its meaning; `by_width` is what tells a reader whether that
        # minimum is the whole net or a short neck. Taken from the emitted
        # segments rather than the requested widths, because a request is not
        # a result -- impedance and neckdown both diverge from it.
        _hist = _c.Counter(round(float(getattr(sg, 'width', 0.0)), 4)
                           for sg in merged['new_segments']
                           if getattr(sg, 'width', None))
        _del_w = min(_hist) if _hist else (min(used_widths) if used_widths
                                           else _req_w)
        _w = {
            'requested_mm': round(_req_w, 4),
            'delivered_mm': round(_del_w, 4),          # the NARROWEST, as before
        }
        if _hist:
            # SCOPED, and named so. This histogram covers the copper THIS
            # RESCUE emitted -- not the net's whole copper. That distinction
            # is the difference between informing a reader and misleading one:
            # the finding that motivated it measured +1V2 across the finished
            # board as 59 segments @ 0.0889, 3 @ 0.1998 and 67 @ 0.2, but only
            # the 0.0889 run came from the rescue. An unscoped name here would
            # show a single 0.0889 bin and look like CORROBORATION of exactly
            # the "uniformly thin" reading the finding was warning against.
            #
            # Emitted widths, not the requested rung: a request is not a
            # result, and neckdown and the oracle's width clamp both diverge
            # from it (measured: a 0.2 rung emitting a 0.1 and a 0.4 segment).
            _w.update({
                'rescue_min_mm': round(_del_w, 4),
                'rescue_max_mm': round(max(_hist), 4),
                'rescue_segments_emitted': sum(_hist.values()),
                'rescue_by_width': {f'{w:g}': n for w, n in sorted(_hist.items())},
                'scope': ('THIS RESCUE ONLY -- not the net. Counts are as '
                          'EMITTED, before cycle-prune drops redundant loop '
                          'segments, so the board can carry fewer. For the '
                          "net's whole width profile, measure the board."),
            })
        else:
            # No emitted segment carried a width (a vias-only edge). Say that,
            # rather than asserting a min and max over an empty histogram.
            _w['scope'] = ('this rescue emitted no width-bearing segment; '
                           'delivered_mm falls back to the requested rung')
        summary['widths'][net_name] = _w
        if _del_w < _req_w - 1e-9:
            from fab_tiers import note_narrowing
            note_narrowing(net_id, 'track_width', _req_w, _del_w, 'net rescue',
                           net_name=net_name)
        if stepped_vias:
            # The via step-down rungs are a descent like the width's: what the
            # edges routed on them shipped, against the via this net draws
            # (its own #530 via, else the run's).
            from fab_tiers import note_narrowing
            note_narrowing(net_id, 'via_diameter', config.net_via(net_id)[0],
                           min(v for v, _ in stepped_vias), 'net rescue',
                           count=sum(n for _, n in stepped_vias), net_name=net_name)
        _thin = (f", {YELLOW}width {_del_w:g} vs requested {_req_w:g}{RESET}"
                 if _del_w < _req_w - 1e-9 else "")
        print(f"    {GREEN}{'fully reconnected' if fully else 'improved'}{RESET} "
              f"({num0} -> {num} parts, {elapsed:.1f}s{_thin})")

    summary['time'] = round(time.time() - pass_start, 2)
    if summary['attempted']:
        print(f"Rescue pass: {len(summary['recovered'])} recovered, "
              f"{len(summary['improved'])} improved, "
              f"{len(summary['unchanged'])} unchanged "
              f"({summary['time']:.1f}s)")
    return summary if summary['attempted'] else None


# ---------------------------------------------------------------------------
# Terminal geometry escalation ("better than shipping opens", 2026-08-05)
# ---------------------------------------------------------------------------

def _escalation_ladder(config, pcb_data, net_id):
    """The terminal escalation rungs for one net: 2-3 whole-net retry configs
    whose track width AND via size march down TOGETHER from the net's current
    geometry to the fab-tier floor (fab_floor_clearance_track for the track,
    fab_floor_ladder for the via -- the same fab-floor resolution and
    standard->advanced escalation policy the rescue rungs use, including
    warn_fab_escalation). Clearance is deliberately NEVER reduced: that is
    the DRC floor's job, and reducing it here would change grading.

    Returns [] when the net's geometry is already at the floor (nothing to
    march) -- callers skip such nets silently.
    """
    from plane_pad_tap import fab_floor_clearance_track
    from fab_tiers import escalation_rungs, warn_fab_escalation, may_narrow

    if not may_narrow():
        return []  # --escalation off: nothing may march (#842)
    _fab_clear, fab_track = fab_floor_clearance_track(pcb_data)
    w0 = config.get_net_track_width(net_id, config.layers[0])
    w_floor = min(w0, fab_track,
                  (config.netclass_width_floors or {}).get(net_id, w0))
    # #530: never below the net's own .kicad_dru / Board Setup minimum.
    _rf = config.rule_floors(net_id, config.layers[0]).get('track_width')
    if _rf:
        w_floor = min(w0, max(w_floor, _rf))
    width_travel = w0 - w_floor > 1e-9

    n_layers = len(pcb_data.board_info.copper_layers) or 2
    # escalation_rungs: raised to the board's own minimums under board (#857)
    # and to this net's rule minimums (#530).
    ladder = escalation_rungs(n_layers, extra_floors=config.rule_floors(net_id))
    # Smaller than the via this NET draws (its own #530 via, else the run's).
    own_via = config.net_via(net_id)
    via_rungs = [(f['via_diameter'], f['via_drill']) for f in ladder
                 if f['via_diameter'] < own_via[0] - 1e-9]
    if not width_travel and not via_rungs:
        return []  # already at the floor: nothing to march

    m = len(via_rungs)
    n = 3 if (width_travel and m) else (2 if width_travel else m)
    max_iters = max(config.max_iterations, defaults.RESCUE_MAX_ITERATIONS)
    # The marched width must actually APPLY to this net: clear per-net width
    # overrides that outrank track_width in get_net_track_width. Mirror #1033
    # (_rescue_rungs): when power_tap_neckdown is enabled, keep power_net_widths
    # so the router attempts full wide trunks and necks down only where pinched
    # instead of collapsing the entire net to w_floor.
    config = _scope_config_net_vias(config, net_id)
    power_widths = dict(config.power_net_widths)
    if not getattr(config, 'power_tap_neckdown', True):
        power_widths.pop(net_id, None)
    net_layer_widths = dict(config.net_layer_widths or {})
    net_layer_widths.pop(net_id, None)
    net_track_widths = dict(config.net_track_widths or {})
    net_track_widths.pop(net_id, None)
    coplanar_ids = set(config.coplanar_net_ids or set())
    coplanar_ids.discard(net_id)

    rungs = []
    prev_key = None
    for k in range(1, n + 1):
        w = w0 + (w_floor - w0) * k / n if width_travel else w0
        if m:
            v_dia, v_drill = via_rungs[min(m - 1, (k * m - 1) // n)]
        else:
            v_dia, v_drill = own_via
        key = (round(w, 6), round(v_dia, 6), round(v_drill, 6))
        if key == prev_key:
            continue  # discrete via ladder can repeat a rung; dedupe
        prev_key = key
        if m and v_dia < ladder[0]['via_diameter'] - 1e-9:
            warn_fab_escalation(f"terminal escalation net_{net_id}")
        _rung = dict(track_width=w, layer_widths={},
                     power_net_widths=power_widths,
                     net_layer_widths=net_layer_widths,
                     net_track_widths=net_track_widths,
                     coplanar_net_ids=coplanar_ids,
                     bga_exclusion_zones=[],
                     max_iterations=max_iters,
                     allow_dynamic_iterations=False)
        if m:
            rungs.append(_via_step_down(config, net_id, via_size=v_dia,
                                        via_drill=v_drill, **_rung))
        else:
            # width only: the net keeps the via it draws (its own #530 via
            # is re-applied by route_net_with_obstacles; the run via here)
            rungs.append(replace(config, **_rung))
    return rungs


def _attempt_net_at_geometry(pcb_data, net_id, cfg, net_clearances,
                             cancel_check=None):
    from si_enforce import relax_ref_plane_penalties
    from single_ended_routing import fine_grid_rescue_search
    with relax_ref_plane_penalties(), fine_grid_rescue_search():
        return _attempt_net_at_geometry_impl(
            pcb_data, net_id, cfg, net_clearances, cancel_check=cancel_check)


def _attempt_net_at_geometry_impl(pcb_data, net_id, cfg, net_clearances,
                                  cancel_check=None):
    """One escalation rung: a BOARD-GLOBAL obstacle map rebuilt at the rung's
    geometry (a smaller width/via gains nothing on the run's shared map --
    its inflation is baked at the run geometry, the #371 lesson), then the
    net's gaps are closed one edge at a time, whole-net. NO rip authority:
    copper is only ever ADDED for this net, so no casualties are possible.

    Returns (edge_results, fully_connected). The copper of edge_results is
    already committed to pcb_data; a caller rejecting the rung must undo it
    (remove_route_from_pcb_data, reverse order) so a failed rung leaves the
    board untouched.
    """
    from obstacle_map import (build_base_obstacle_map,
                              add_same_net_via_clearance,
                              add_same_net_pad_drill_via_clearance)
    from pcb_modification import add_route_to_pcb_data, remove_route_from_pcb_data
    from routing_context import _add_free_via_positions
    from single_ended_routing import route_net_with_obstacles
    from connectivity import get_net_endpoints_anchor_split

    cfg = _scope_config_net_vias(cfg, net_id)
    obstacles = _pristine_rescue_map(pcb_data, pcb_data, cfg, net_id,
                                     net_clearances, ('full',))
    # Same-net barrels are free transitions, at h2h distance (the rescue's
    # #470 + custody-h2h pairing; every seeding site carries both).
    _add_free_via_positions(obstacles, pcb_data, [net_id], cfg)
    add_same_net_via_clearance(obstacles, pcb_data, net_id, cfg)
    add_same_net_pad_drill_via_clearance(obstacles, pcb_data, net_id, cfg)
    # #1146: the keep-away band (a per-call clone; nothing to clear).
    stamp_keep_away(obstacles, cfg, pcb_data, net_id)

    edge_results = []
    failed_gaps = set()
    attempts = 0
    num, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
    try:
        return _attempt_net_at_geometry_loop(
            pcb_data, net_id, cfg, obstacles, edge_results, failed_gaps,
            num, comp_points, comp_pads, cancel_check)
    except Exception:
        for _er in reversed(edge_results):
            try:
                remove_route_from_pcb_data(pcb_data, _er)
            except Exception:
                pass
        raise


def _attempt_net_at_geometry_loop(pcb_data, net_id, cfg, obstacles,
                                  edge_results, failed_gaps,
                                  num, comp_points, comp_pads, cancel_check):
    from pcb_modification import add_route_to_pcb_data, remove_route_from_pcb_data
    from single_ended_routing import route_net_with_obstacles
    from connectivity import get_net_endpoints_anchor_split
    attempts = 0
    while attempts < defaults.RESCUE_MAX_EDGES_PER_NET and num > 1:
        if cancel_check and cancel_check():
            break
        main = _main_component(comp_pads)
        gaps = []
        for cid, pts in comp_points.items():
            if cid == main or cid not in comp_pads:
                continue
            pair = _closest_pair(comp_points[main], pts)
            if pair is None:
                continue
            key = (round((pair[1] + pair[3]) / 2, 2),
                   round((pair[2] + pair[4]) / 2, 2))
            if key not in failed_gaps:
                gaps.append((key, pair, cid))
        if not gaps:
            break
        gaps.sort(key=lambda g: g[1][0])
        key, gap, gap_cid = gaps[0]
        attempts += 1
        _d, ax, ay, bx, by = gap
        # Aim island<->trunk by MEMBERSHIP (the rescue's split); board-global
        # there is no window crop, so on split failure fall back to the
        # standard largest-two-groups derivation instead of giving up.
        _isl = {(round(x, 3), round(y, 3))
                for x, y in comp_points.get(gap_cid, [])}
        _isl.update((round(p.global_x, 3), round(p.global_y, 3))
                    for p in comp_pads.get(gap_cid, []))
        src_over, tgt_over, split_err = get_net_endpoints_anchor_split(
            pcb_data, net_id, cfg, (ax, ay), (bx, by), island_points=_isl)
        if split_err:
            src_over = tgt_over = None
        result = route_net_with_obstacles(pcb_data, net_id, cfg, obstacles,
                                          sources_override=src_over,
                                          targets_override=tgt_over)
        if not result or result.get('failed'):
            failed_gaps.add(key)
            continue
        edge_results.append(result)
        add_route_to_pcb_data(pcb_data, result, debug_lines=cfg.debug_lines)
        num_after, comp_points, comp_pads = _net_component_info(pcb_data,
                                                                net_id)
        if num_after >= num:
            # The route joined nothing new (authoritative check) - undo before popping.
            remove_route_from_pcb_data(pcb_data, result)
            edge_results.pop()
            num, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
            failed_gaps.add(key)
            continue
        num = num_after
    return edge_results, num <= 1


def terminal_geometry_escalation(state, single_ended_nets, net_clearances=None,
                                 progress_callback=None, cancel_check=None,
                                 pass_budget_s: Optional[float] = None,
                                 per_net_budget_s: Optional[float] = None):
    """Post-rescue terminal geometry escalation ("better than shipping
    opens", Andy's design, 2026-08-05).

    After the #331/#371 rescue pass has had its shot, every net this run
    would still ship failed or open -- failed_single (no result at all),
    open_single (kept result, pads disconnected) and multipoint nets with
    unconnected pads; membership re-derived here per net with the
    authoritative zone-aware check, since the summary buckets are only
    computed after cleanup -- gets a WHOLE-NET retry with track width and
    via size marching DOWN TOGETHER toward the fab-tier floor
    (_escalation_ladder). Clearance is never reduced.

    A rung is accepted only when the net grades FULLY connected afterward
    (the same authoritative check); an accepted net's copper merges through
    the normal result channels exactly as a rescue-recovered net's does. A
    rejected rung is undone completely, so the worst case is "nothing
    changes". No rip authority: only this net's copper is ever added.

    This pass replaces the removed mid-retry via rung
    (single_ended_routing._via_rung_retry: 459 firings / ~2 wins on the
    wave4 set5 logs) at the only point that mechanism ever paid.

    Returns {'attempted', 'nets': {net_name: "recovered at WxS/D" |
    "unrecovered"}, 'time'} or None when nothing was attempted (or
    KICAD_TERMINAL_ESCALATION=0).
    """
    if not env_knobs.TERMINAL_ESCALATION:
        return None
    from pcb_modification import remove_route_from_pcb_data

    pcb_data = state.pcb_data
    config = state.config
    routed_results = state.routed_results

    _env_esc_total = os.environ.get('KICAD_TERMINAL_ESC_BUDGET_S')
    _env_esc_net = os.environ.get('KICAD_TERMINAL_ESC_PER_NET_BUDGET_S')
    try:
        _esc_total_s = float(_env_esc_total) if _env_esc_total is not None else float(
            45.0 if pass_budget_s is None else pass_budget_s)
    except (TypeError, ValueError):
        _esc_total_s = float(45.0 if pass_budget_s is None else pass_budget_s)
    try:
        _esc_net_s = float(_env_esc_net) if _env_esc_net is not None else float(
            15.0 if per_net_budget_s is None else per_net_budget_s)
    except (TypeError, ValueError):
        _esc_net_s = float(15.0 if per_net_budget_s is None else per_net_budget_s)
    _esc_mono_start = time.monotonic()
    _rec_rem_esc = _reconcile_remaining_s()
    if _rec_rem_esc is not None:
        _esc_total_s = min(_esc_total_s, _rec_rem_esc) if _esc_total_s > 0 else _rec_rem_esc
        _esc_net_s = min(_esc_net_s, _esc_total_s) if _esc_net_s > 0 else _esc_total_s
        if _esc_total_s <= 0.0:
            return None

    candidates = []
    for net_name, net_id in sorted(set(single_ended_nets)):
        if cancel_check and cancel_check():
            break
        if _rec_rem_esc is not None and (time.monotonic() - _esc_mono_start) >= _esc_total_s:
            break
        if net_id not in pcb_data.nets:
            continue
        if len(pcb_data.pads_by_net.get(net_id, [])) < 2:
            continue
        num0, _pts, _pads = _net_component_info(pcb_data, net_id)
        if num0 <= 1:
            continue  # authoritative check says connected (zones included)
        rungs = _escalation_ladder(config, pcb_data, net_id)
        if not rungs:
            continue  # geometry already at the floor: nothing to march
        candidates.append((net_name, net_id, num0, rungs))
    if not candidates:
        return None
    # Attempt simplest / smallest-deficit nets first (e.g. 2-pad opens before
    # 30+ pad power nets like '+5V') so one huge net cannot starve the queue.
    candidates.sort(key=lambda c: (c[2], len(pcb_data.pads_by_net.get(c[1], ())), c[0]))
    pass_start = time.monotonic()
    _rec_rem_esc2 = _reconcile_remaining_s()
    if _rec_rem_esc2 is not None:
        _esc_total_s = min(_esc_total_s, _rec_rem_esc2)
        _esc_net_s = min(_esc_net_s, _esc_total_s)
        if _esc_total_s <= 0.0:
            return None
    _esc_pass_deadline = (pass_start + _esc_total_s) if _esc_total_s > 0 else None

    print(f"\nTerminal geometry escalation (better than shipping opens): "
          f"{len(candidates)} candidate net(s)")
    outcomes: Dict[str, str] = {}
    summary = {'attempted': 0, 'nets': outcomes, 'time': 0.0}

    for _idx, (net_name, net_id, num0, rungs) in enumerate(candidates):
        if cancel_check and cancel_check():
            print("  Terminal escalation cancelled")
            break
        now_m = time.monotonic()
        if _esc_pass_deadline is not None and now_m > _esc_pass_deadline:
            print(f"  Terminal escalation budget ({_esc_total_s:.0f}s) reached; stopping")
            break
        if progress_callback:
            progress_callback(_idx + 1, len(candidates),
                              f"Terminal escalation: {net_name}")
        num0, _, comp_pads0 = _net_component_info(pcb_data, net_id)
        if num0 <= 1:
            continue
        _te_base_groups0 = _pad_groups(comp_pads0)
        summary['attempted'] += 1
        net_start = time.monotonic()
        # Fair per-net slice when multiple candidates remain so one stubborn
        # multi-point net cannot consume the entire pass budget.
        _eff_net_s = _esc_net_s
        if _esc_pass_deadline is not None and len(candidates) - _idx > 1:
            _rem_total = max(0.0, _esc_pass_deadline - net_start)
            _fair = max(1.5, (_rem_total / max(1, len(candidates) - _idx)) * 2.0)
            _eff_net_s = min(_eff_net_s, _fair) if _eff_net_s > 0 else _fair
        _esc_net_deadline = (net_start + _eff_net_s) if _eff_net_s > 0 else None
        if _esc_pass_deadline is not None:
            _esc_net_deadline = (min(_esc_net_deadline, _esc_pass_deadline)
                                 if _esc_net_deadline is not None else _esc_pass_deadline)
        _esc_stop = (
            lambda _nd=_esc_net_deadline: (
                bool(cancel_check and cancel_check())
                or (_nd is not None and time.monotonic() > _nd)
            )
        )
        accepted_cfg = None
        edge_results = []
        accepted_fully = False
        best_partial = None  # (num_after, cfg, edges)
        n_rungs = len(rungs)
        for k, cfg in enumerate(rungs, 1):
            if _esc_stop():
                break
            print(f"  terminal escalation: {net_name} at track "
                  f"{cfg.track_width:.4g} via {cfg.via_size:.4g}/"
                  f"{cfg.via_drill:.4g} (rung {k}/{n_rungs})")
            with _copper_savepoint(pcb_data) as _te_undo:
                edges, fully = _attempt_net_at_geometry(
                    pcb_data, net_id, cfg, net_clearances, _esc_stop)
                if fully:
                    accepted_cfg = cfg
                    edge_results = edges
                    accepted_fully = True
                    _te_undo.pop_all()
                    break
                if edges and num0 > 2:
                    _n_after_p, _, _cp_after_p = _net_component_info(pcb_data, net_id)
                    if (_n_after_p < num0
                            and _groups_preserved(_te_base_groups0, _pad_groups(_cp_after_p))):
                        _uclr_p = cfg.clearance
                        _touched_p = [(net_id, r.get('new_segments') or [],
                                       r.get('new_vias') or [], _uclr_p) for r in edges]
                        if _blocker_rip_drc_ok(pcb_data, _touched_p, config, net_clearances):
                            if k == n_rungs and (best_partial is None or _n_after_p < best_partial[0]):
                                accepted_cfg = cfg
                                edge_results = edges
                                accepted_fully = False
                                _te_undo.pop_all()
                            elif best_partial is None or _n_after_p < best_partial[0]:
                                best_partial = (_n_after_p, cfg, edges)

        if accepted_cfg is None and best_partial is not None:
            from pcb_modification import add_route_to_pcb_data as _te_add, bump_copper_epoch as _te_bce
            _bp_num, _bp_cfg, _bp_edges = best_partial
            with _copper_savepoint(pcb_data) as _bp_undo:
                for _br in _bp_edges:
                    _te_add(pcb_data, _br, debug_lines=config.debug_lines)
                _te_bce(pcb_data)
                _invalidate_pcb_copper_caches(pcb_data)
                _ver_n, _, _ver_cp = _net_component_info(pcb_data, net_id)
                _touched_bp = [(net_id, r.get('new_segments') or [],
                                r.get('new_vias') or [], _bp_cfg.clearance) for r in _bp_edges]
                if (_ver_n < num0
                        and _groups_preserved(_te_base_groups0, _pad_groups(_ver_cp))
                        and _blocker_rip_drc_ok(pcb_data, _touched_bp, config, net_clearances)):
                    accepted_cfg = _bp_cfg
                    edge_results = _bp_edges
                    accepted_fully = (_ver_n <= 1)
                    _bp_undo.pop_all()

        elapsed = time.monotonic() - net_start
        if accepted_cfg is None:
            outcomes[net_name] = 'unrecovered'
            record_net_event(state, net_id, "terminal_escalation_failed",
                             {"components": num0, "rungs": n_rungs,
                              "time_s": round(elapsed, 2)})
            print(f"    {RED}terminal escalation: {net_name} unrecovered"
                  f"{RESET} ({elapsed:.1f}s)")
            continue

        _acc_via = accepted_cfg.net_via(net_id)   # the via this net drew
        geom = (f"{accepted_cfg.track_width:.4g}x"
                f"{_acc_via[0]:.4g}/{_acc_via[1]:.4g}")
        try:
            from fab_tiers import note_narrowing
            note_narrowing(net_id, 'track_width',
                           config.get_net_track_width(net_id, config.layers[0]),
                           accepted_cfg.track_width, 'terminal escalation',
                           net_name=net_name)
            note_narrowing(net_id, 'via_diameter', config.net_via(net_id)[0],
                           _acc_via[0], 'terminal escalation',
                           net_name=net_name)
        except Exception:                                       # noqa: BLE001
            pass
        merged = {
            'net_name': net_name,
            'net_id': net_id,
            'new_segments': [s for r in edge_results
                             for s in r['new_segments']],
            'new_vias': [v for r in edge_results
                         for v in r.get('new_vias', [])],
            'iterations': sum(r.get('iterations', 0) for r in edge_results),
            'is_terminal_escalation': True,
        }
        prev = routed_results.get(net_id)
        if prev is None:
            state.results.append(merged)
            routed_results[net_id] = merged
            target_te_res = merged
        else:
            _fold_into_result(state, prev, merged)
            target_te_res = prev
        _te_fin_num, _, _te_fin_cpads = _net_component_info(pcb_data, net_id)
        accepted_fully = (_te_fin_num <= 1)
        _reconcile_net_bookkeeping(
            state, pcb_data, net_id, target_te_res,
            _te_fin_num, _te_fin_cpads, made_progress=True)
        from obstacle_cache import refresh_net_obstacles as _te_refresh
        _te_refresh(getattr(state, 'working_obstacles', None),
                    getattr(state, 'net_obstacles_cache', None),
                    pcb_data, config, [net_id])
        record_net_event(state, net_id, "terminal_escalation_succeeded",
                         {"geometry": geom, "edges_routed": len(edge_results),
                          "components_before": num0,
                          "time_s": round(elapsed, 2)})
        if accepted_fully:
            outcomes[net_name] = f"recovered at {geom}"
            print(f"    {GREEN}terminal escalation: {net_name} recovered at "
                  f"{geom}{RESET} ({num0} -> 1 parts, {elapsed:.1f}s)")
        else:
            _n_fin_te = _net_component_info(pcb_data, net_id)[0]
            outcomes[net_name] = f"improved at {geom} ({num0}->{_n_fin_te})"
            print(f"    {GREEN}terminal escalation: {net_name} improved at "
                  f"{geom}{RESET} ({num0} -> {_n_fin_te} parts, {elapsed:.1f}s)")

    summary['time'] = round(time.monotonic() - pass_start, 2)
    if summary['attempted']:
        _rec = sum(1 for v in outcomes.values() if v != 'unrecovered')
        print(f"Terminal escalation: {_rec} recovered, "
              f"{summary['attempted'] - _rec} unrecovered "
              f"({summary['time']:.1f}s)")
    return summary if summary['attempted'] else None


# ---------------------------------------------------------------------------
# Transactional blocker-rip rescue (R2-1)
# ---------------------------------------------------------------------------

def _rescue_connect_net(pcb_data, net_id, config, net_clearances,
                        max_edges=None, cancel_check=None, deadline=None,
                        pending_pad_nets=None, parts_goal=1, *, trial_edge=None,
                        preferred_anchor=None, iter_cap=300_000,
                        allow_full_board_fallback: bool = False):
    """Bridge all remaining gaps of ``net_id`` using windowed `_attempt_edge`
    on the current board. Mutates ``pcb_data`` by adding accepted edges; caller
    is responsible for rollback if the overall transaction fails.

    With trial_edge, lay only that precomputed edge under the caller's copper
    savepoint. Trace and obstacle publication wait for the outer commit.
    Otherwise return (edge_results, used_cfgs, num_after)."""
    from pcb_modification import add_route_to_pcb_data, bump_copper_epoch, remove_route_from_pcb_data

    if trial_edge is not None:
        if trial_edge['new_segments']:
            trace = getattr(pcb_data, '_route_trace', None)
            try:
                if trace is not None:
                    pcb_data._route_trace = None
                add_route_to_pcb_data(pcb_data, trial_edge, debug_lines=config.debug_lines)
            finally:
                if trace is not None:
                    pcb_data._route_trace = trace
        else:
            # The normal commit helper skips vias-only results.
            existing = {id(v) for v in pcb_data.vias}
            trial_edge['new_vias'] = [v for v in trial_edge.get('new_vias') or () if id(v) not in existing]
            pcb_data.vias.extend(trial_edge['new_vias'])
            bump_copper_epoch(pcb_data)
        _invalidate_pcb_copper_caches(pcb_data)
        return

    limit = max_edges if max_edges is not None else defaults.RESCUE_MAX_EDGES_PER_NET
    max_attempts = max(defaults.RESCUE_MAX_EDGES_PER_NET, limit)
    num, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
    edge_results = []
    used_cfgs = []
    failed_gaps = set()
    attempts = 0
    while len(edge_results) < limit and attempts < max_attempts and num > parts_goal:
        if cancel_check and cancel_check():
            break
        if deadline is not None and time.time() > deadline:
            break
        _cands_rcn = [g for g in _rescue_gaps(comp_points, comp_pads)
                      if g[0] not in failed_gaps]
        if preferred_anchor is not None and len(_cands_rcn) > 1:
            _pax, _pay = preferred_anchor
            def _pref_key(_g):
                _d, _x1, _y1, _x2, _y2 = _g[1]
                _hit = min(math.hypot(_x1 - _pax, _y1 - _pay),
                           math.hypot(_x2 - _pax, _y2 - _pay))
                return (0 if _hit <= 0.6 else 1, _hit, _d)
            _cands_rcn.sort(key=_pref_key)
        candidate = _cands_rcn[0] if _cands_rcn else None
        if candidate is None:
            break
        key, gap, _isl, _ = candidate
        attempts += 1
        ceiling = getattr(config, 'dynamic_iter_ceiling', 0) or 0
        _cap_rcn = max(300_000, int(iter_cap or 300_000))
        _rcn_cfg = replace(config, dynamic_iter_ceiling=min(
            ceiling if ceiling > 0 else env_knobs.DYNAMIC_ITERATIONS_CEILING,
            env_knobs.DYNAMIC_ITERATIONS_CEILING, _cap_rcn))
        speculative = _speculative_rescue.get()
        trial = _copper_savepoint(pcb_data) if speculative else contextlib.nullcontext()
        with trial as undo:
            result, used_cfg = _attempt_edge(
                pcb_data, net_id, gap, _rcn_cfg, net_clearances,
                island_points=_isl, deadline=deadline, cancel_check=cancel_check,
                pending_pad_nets=pending_pad_nets, fit_gap=speculative,
                allow_full_board_fallback=allow_full_board_fallback)
            if result is None:
                failed_gaps.add(key)
                continue
            if speculative:
                _rescue_connect_net(pcb_data, net_id, config, net_clearances, trial_edge=result)
            else:
                add_route_to_pcb_data(pcb_data, result, debug_lines=config.debug_lines)
            num_after, points_after, pads_after = _net_component_info(pcb_data, net_id)
            if num_after >= num:
                if not speculative:
                    remove_route_from_pcb_data(pcb_data, result)
                    num, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
                failed_gaps.add(key)
                continue
            if speculative:
                undo.pop_all()
            comp_points, comp_pads = points_after, pads_after
        num = num_after
        edge_results.append(result)
        used_cfgs.append(used_cfg)
    return edge_results, used_cfgs, num


def _blocker_rip_drc_ok(pcb_data, touched_items, config, net_clearances, clearance_margin: float = 0.05):
    """Verify that newly added segments/vias in touched_items
    [(net_id, segs, vias, used_clr), ...] introduce ZERO hard shorts,
    crossings, or exact-clearance violations against foreign copper on
    pcb_data (graded at each edge's effective clearance with check_drc's
    0.05 tolerance, honoring any foreign netclass excess above config.clearance).
    """
    from check_drc import (
        segments_cross, check_segment_overlap, check_via_segment_overlap,
        check_via_via_overlap, check_pad_segment_overlap, check_pad_via_overlap,
        _net_tie_span_waived, _pad_has_no_copper,
    )
    from geometry_utils import point_to_segment_distance, via_on_layer
    from kicad_parser import pad_drill_capsule
    from net_queries import expand_pad_layers
    nc = net_clearances or {}
    base_clr = config.clearance
    _h2h_raw = getattr(config, 'hole_to_hole_clearance', None)
    h2h = 0.2 if _h2h_raw is None else float(_h2h_raw)
    routing_layers = list(getattr(pcb_data.board_info, 'copper_layers', None) or config.layers)

    def _pair_clr(nid, other_nid, used_clr, layer=None, kind='layer', pad=None):
        base = max(used_clr, nc.get(nid, 0.0), nc.get(other_nid, 0.0))
        clr = config.pair_clearance(nid, other_nid, layer, kind=kind, base=base)
        if pad is not None and hasattr(config, 'pad_override_clearance'):
            clr = config.pad_override_clearance(clr, pad)
        return clr

    max_nc = max((v for v in nc.values() if isinstance(v, (int, float))), default=0.0)

    # Index ALL pads (copper pads + drilled NPTH/THT pads) with physical half-extents
    all_pads = []
    drilled_pads = []
    max_pad_lc = 0.0
    for pnid, plist in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
        for p in plist:
            p_drill = getattr(p, 'drill', 0.0) or 0.0
            if p_drill > 0:
                (c1x, c1y), (c2x, c2y), prad = pad_drill_capsule(p)
                drilled_pads.append((pnid, p, c1x, c1y, c2x, c2y, prad))
            if getattr(p, 'pad_type', '') == 'np_thru_hole' or _pad_has_no_copper(p):
                continue
            pr = math.hypot(getattr(p, 'size_x', 0.0) or 0.0,
                            getattr(p, 'size_y', 0.0) or 0.0) * 0.5
            lc = getattr(p, 'local_clearance', 0.0) or 0.0
            if lc > max_pad_lc:
                max_pad_lc = lc
            all_pads.append((pnid, p, pr))

    for nid, new_segs, new_vias, used_clr in touched_items:
        # Compute bounding box of new copper expanded by own physical half-extent
        # plus max applicable clearance; each foreign item is filtered against
        # its OWN physical half-extent so wide pads (>2.5mm) are never missed.
        xs = []
        ys = []
        own_half = 0.0
        for s in new_segs:
            xs.extend((s.start_x, s.end_x))
            ys.extend((s.start_y, s.end_y))
            own_half = max(own_half, (s.width or 0.0) * 0.5)
        for v in new_vias:
            xs.append(v.x)
            ys.append(v.y)
            own_half = max(own_half, (v.size or 0.0) * 0.5,
                           (getattr(v, 'drill', 0.0) or 0.0) * 0.5)
        if not xs:
            continue
        max_clr = max(base_clr, used_clr, max_nc, max_pad_lc, h2h)
        if hasattr(config, 'max_pair_clearance'):
            try:
                max_clr = max(max_clr, config.max_pair_clearance(base=max_clr))
            except Exception:
                pass
        pad_box = own_half + max_clr + 0.1
        bx0, bx1 = min(xs) - pad_box, max(xs) + pad_box
        by0, by1 = min(ys) - pad_box, max(ys) + pad_box

        foreign_segs_by_layer = {}
        for o in pcb_data.segments:
            if o.net_id == nid or getattr(o, 'graphic', False):
                continue
            oh = (o.width or 0.0) * 0.5
            if (max(o.start_x, o.end_x) + oh < bx0 or min(o.start_x, o.end_x) - oh > bx1 or
                    max(o.start_y, o.end_y) + oh < by0 or min(o.start_y, o.end_y) - oh > by1):
                continue
            foreign_segs_by_layer.setdefault(o.layer, []).append(o)

        new_via_ids = {id(v) for v in new_vias}
        near_all_vias = [
            v for v in pcb_data.vias
            if v.x + max((v.size or 0.0) * 0.5, (getattr(v, 'drill', 0.0) or 0.0) * 0.5) >= bx0
            and v.x - max((v.size or 0.0) * 0.5, (getattr(v, 'drill', 0.0) or 0.0) * 0.5) <= bx1
            and v.y + max((v.size or 0.0) * 0.5, (getattr(v, 'drill', 0.0) or 0.0) * 0.5) >= by0
            and v.y - max((v.size or 0.0) * 0.5, (getattr(v, 'drill', 0.0) or 0.0) * 0.5) <= by1
        ]
        foreign_vias = [v for v in near_all_vias if v.net_id != nid]
        foreign_pads = [
            (pnid, p) for pnid, p, pr in all_pads
            if pnid != nid
            and p.global_x + pr >= bx0 and p.global_x - pr <= bx1
            and p.global_y + pr >= by0 and p.global_y - pr <= by1
        ]
        near_drilled_pads = [
            (pnid, p, c1x, c1y, c2x, c2y, prad)
            for pnid, p, c1x, c1y, c2x, c2y, prad in drilled_pads
            if max(c1x, c2x) + prad >= bx0 and min(c1x, c2x) - prad <= bx1
            and max(c1y, c2y) + prad >= by0 and min(c1y, c2y) - prad <= by1
        ]

        for s in new_segs:
            for o in foreign_segs_by_layer.get(s.layer, ()):
                if segments_cross(s, o)[0]:
                    return False
                clr = _pair_clr(nid, o.net_id, used_clr, s.layer, kind='track')
                if check_segment_overlap(s, o, clr, clearance_margin=clearance_margin)[0]:
                    return False
            for v in foreign_vias:
                clr = _pair_clr(nid, v.net_id, used_clr, layer=s.layer)
                if check_via_segment_overlap(v, s, clr, clearance_margin=clearance_margin)[0]:
                    return False
            for pnid, p in foreign_pads:
                clr = _pair_clr(nid, pnid, used_clr, layer=s.layer, pad=p)
                if check_pad_segment_overlap(p, s, clr, routing_layers, clearance_margin=clearance_margin)[0]:
                    if not _net_tie_span_waived(pcb_data, s, nid, p, clr):
                        return False

        for v in new_vias:
            for segs_l in foreign_segs_by_layer.values():
                for o in segs_l:
                    clr = _pair_clr(nid, o.net_id, used_clr, layer=o.layer)
                    if check_via_segment_overlap(v, o, clr, clearance_margin=clearance_margin)[0]:
                        return False
            v_drill = getattr(v, 'drill', 0.0) or 0.0
            for o in near_all_vias:
                if o is v:
                    continue
                d_vo = math.hypot(v.x - o.x, v.y - o.y)
                if o.net_id != nid:
                    clr = _pair_clr(nid, o.net_id, used_clr, kind='stack')
                    if check_via_via_overlap(v, o, clr, clearance_margin=clearance_margin)[0]:
                        return False
                o_drill = getattr(o, 'drill', 0.0) or 0.0
                if h2h > 0 and v_drill > 0 and o_drill > 0:
                    # Distinct drills on ANY net (incl. same net) must obey h2h
                    if o.net_id != nid or d_vo > 1e-4:
                        if d_vo < (v_drill + o_drill) / 2.0 + h2h - 1e-6:
                            return False
            for pnid, p in foreign_pads:
                shared_layers = [
                    l for l in expand_pad_layers(p.layers or [], routing_layers)
                    if via_on_layer(v, l)
                ]
                if not shared_layers:
                    continue
                clr = max(_pair_clr(nid, pnid, used_clr, layer=l, pad=p)
                          for l in shared_layers)
                if check_pad_via_overlap(p, v, clr, shared_layers, clearance_margin=clearance_margin)[0]:
                    return False
            if h2h > 0 and v_drill > 0:
                for pnid, p, c1x, c1y, c2x, c2y, prad in near_drilled_pads:
                    d_vp = point_to_segment_distance(v.x, v.y, c1x, c1y, c2x, c2y)
                    if pnid != nid or d_vp > 1e-4:
                        if d_vp < v_drill * 0.5 + prad + h2h - 1e-6:
                            return False
    return True


def _stage_proximity_entries(state, pcb_data, config, net_ids):
    """Precompute canonical track_proximity_cache entries for ``net_ids``.

    Returns ``None`` when the state has no proximity cache. Never swallows
    computation errors so a failing refresh aborts the enclosing transaction
    before persistent state is mutated.
    """
    track_prox = getattr(state, 'track_proximity_cache', None)
    if track_prox is None:
        return None
    layer_map = getattr(state, 'layer_map', None)
    if not layer_map:
        layer_map = {l: i for i, l in enumerate(config.layers)}
    from obstacle_costs import compute_track_proximity_for_net
    return {
        nid: compute_track_proximity_for_net(pcb_data, nid, config, layer_map)
        for nid in dict.fromkeys(net_ids)
    }


def _atomic_refresh_obstacles(working_obstacles, net_obstacles_cache,
                              pcb_data, config, net_ids):
    """Precompute and atomically swap obstacle entries for ``net_ids``.

    Precomputes all replacement entries BEFORE removing any existing stamps
    from ``working_obstacles``, and journals every individual Rust batch op
    so even a mid-entry batch failure rolls back with exact refcount parity.
    """
    if working_obstacles is None or net_obstacles_cache is None:
        return lambda: None
    import obstacle_cache as _oc
    unique_ids = list(dict.fromkeys(net_ids))
    # Honor explicit mock/monkeypatch of refresh_net_obstacles or stub maps
    if (not hasattr(working_obstacles, 'remove_blocked_cells_batch')
            or getattr(_oc.refresh_net_obstacles, '__module__', '') != 'obstacle_cache'):
        _oc.refresh_net_obstacles(working_obstacles, net_obstacles_cache,
                                  pcb_data, config, unique_ids)
        return lambda: None
    staged = {
        nid: _oc.precompute_net_obstacles(pcb_data, nid, config)
        for nid in unique_ids
    }
    undo_ops = []  # list of zero-arg callables executed in reverse on rollback

    def _run_batch(do_fn, undo_fn, *args):
        do_fn(*args)
        undo_ops.append(lambda f=undo_fn, a=args: f(*a))

    def _apply_entry(entry, removing: bool):
        if _oc._LEDGER is not None:
            op = "remove" if removing else "add"
            inv = "add" if removing else "remove"
            _oc._ledger_cache_op(op, working_obstacles, entry)
            undo_ops.append(lambda e=entry, o=inv: _oc._ledger_cache_op(o, working_obstacles, e))
        if len(entry.blocked_cells) > 0:
            if removing:
                _run_batch(working_obstacles.remove_blocked_cells_batch,
                           working_obstacles.add_blocked_cells_batch,
                           entry.blocked_cells)
            else:
                _run_batch(working_obstacles.add_blocked_cells_batch,
                           working_obstacles.remove_blocked_cells_batch,
                           entry.blocked_cells)
        if len(entry.blocked_vias) > 0:
            if removing:
                _run_batch(working_obstacles.remove_blocked_vias_batch,
                           working_obstacles.add_blocked_vias_batch,
                           entry.blocked_vias)
            else:
                _run_batch(working_obstacles.add_blocked_vias_batch,
                           working_obstacles.remove_blocked_vias_batch,
                           entry.blocked_vias)
        _cs = getattr(entry, 'blocked_cell_spans', None)
        if _cs is not None and len(_cs) > 0:
            if removing:
                _run_batch(working_obstacles.remove_blocked_cell_spans_batch,
                           working_obstacles.add_blocked_cell_spans_batch, _cs)
            else:
                _run_batch(working_obstacles.add_blocked_cell_spans_batch,
                           working_obstacles.remove_blocked_cell_spans_batch, _cs)
        _vs = getattr(entry, 'blocked_via_spans', None)
        if _vs is not None and len(_vs) > 0:
            if removing:
                _run_batch(working_obstacles.remove_blocked_via_spans_batch,
                           working_obstacles.add_blocked_via_spans_batch, _vs)
            else:
                _run_batch(working_obstacles.add_blocked_via_spans_batch,
                           working_obstacles.remove_blocked_via_spans_batch, _vs)
        _small = getattr(entry, 'blocked_vias_small', None)
        _rungs = getattr(entry, 'blocked_vias_rungs', None) or {}
        if _small is not None and len(_small) > 0 and 1 not in _rungs:
            if removing:
                _run_batch(working_obstacles.remove_blocked_vias_small_batch,
                           working_obstacles.add_blocked_vias_small_batch, _small)
            else:
                _run_batch(working_obstacles.add_blocked_vias_small_batch,
                           working_obstacles.remove_blocked_vias_small_batch, _small)
        for _r, _cells in sorted(_rungs.items()):
            if _cells is not None and len(_cells) > 0:
                if removing:
                    _run_batch(working_obstacles.remove_blocked_vias_rung_batch,
                               working_obstacles.add_blocked_vias_rung_batch,
                               _r, _cells)
                else:
                    _run_batch(working_obstacles.add_blocked_vias_rung_batch,
                               working_obstacles.remove_blocked_vias_rung_batch,
                               _r, _cells)

    def _rollback():
        for fn in reversed(undo_ops):
            fn()

    try:
        for nid in unique_ids:
            new_entry = staged[nid]
            had_old = nid in net_obstacles_cache
            old_entry = net_obstacles_cache.get(nid)
            if had_old:
                _apply_entry(old_entry, removing=True)
            _apply_entry(new_entry, removing=False)
            net_obstacles_cache[nid] = new_entry
            if had_old:
                undo_ops.append(lambda n=nid, e=old_entry: net_obstacles_cache.__setitem__(n, e))
            else:
                undo_ops.append(lambda n=nid: net_obstacles_cache.pop(n, None))
    except Exception:
        _rollback()
        raise
    return _rollback


def _notify_fragility_change(config, pcb_data, changed_segs, changed_vias):
    """Refresh dynamic plane-fragility windows for removed/added copper."""
    if not changed_segs and not changed_vias:
        return
    from plane_fragility import fragility_on_copper_change
    fragility_on_copper_change(config, pcb_data, changed_segs, changed_vias)


def _length_matched_net_ids(pcb_data, config) -> set:
    """All net IDs belonging to any resolved or patterned length-match group."""
    from length_matching import match_net_pattern
    matched_ids = set()
    resolved_names = set(getattr(config, '_length_matched_names', None) or ())
    lm_patterns = [
        pat for grp in (getattr(config, 'length_match_groups', None) or ())
        for pat in (grp or ())
        if isinstance(pat, str) and pat.strip().lower() != 'auto'
    ]
    if not resolved_names and not lm_patterns:
        return matched_ids
    for nid, net in (getattr(pcb_data, 'nets', None) or {}).items():
        nname = getattr(net, 'name', '') or ''
        if nname in resolved_names or (
            lm_patterns and any(match_net_pattern(nname, p) for p in lm_patterns)
        ):
            matched_ids.add(nid)
    return matched_ids


def _build_protected_net_ids(state, pcb_data, config) -> set:
    """Net IDs that blocker-rip rescue and high-via polish must never disturb."""
    from kicad_parser import pour_zones
    from protected_nets import in_run_rip_reason

    zoned_nets = {z.net_id for z in pour_zones(getattr(pcb_data, 'zones', None))}
    protected = set(getattr(config, 'net_layer_widths', None) or ())
    protected |= set(getattr(config, 'coplanar_net_ids', None) or ())
    protected |= set(getattr(config, 'diff_pair_net_ids', None) or ())
    protected |= set((getattr(state, 'diff_pair_by_net_id', None) or {}).keys())
    protected |= _length_matched_net_ids(pcb_data, config)
    protected |= zoned_nets

    for nid, res in (getattr(state, 'routed_results', None) or {}).items():
        if (res and not res.get('failed') and not res.get('selfgraze')
                and (res.get('is_diff_pair') or res.get('hybrid_escape'))):
            protected.add(nid)

    for nid, net in (getattr(pcb_data, 'nets', None) or {}).items():
        nname = getattr(net, 'name', None)
        if nname and in_run_rip_reason(pcb_data, nname):
            protected.add(nid)
    return protected


def _via_touches_pad_outline(v, p, vr: float) -> bool:
    """True when via annulus (radius ``vr``) intersects pad ``p``'s outline.

    ``Pad.size_x``/``size_y`` already bake orthogonal 90/180/270 deg rotations
    into global board coordinates; only ``Pad.rect_rotation`` is a residual
    non-orthogonal tilt angle (kicad_parser.Pad:413). Custom-polygon pads
    (``Pad.polygons``) are checked directly in global board coordinates.
    """
    polys = getattr(p, 'polygons', None)
    if polys:
        from geometry_utils import point_to_segment_distance
        for poly in polys:
            if len(poly) >= 3:
                if _point_in_poly(v.x, v.y, poly):
                    return True
                for i in range(len(poly)):
                    x1, y1 = poly[i]
                    x2, y2 = poly[(i + 1) % len(poly)]
                    if point_to_segment_distance(v.x, v.y, x1, y1, x2, y2) <= vr:
                        return True
        return False
    dx = v.x - p.global_x
    dy = v.y - p.global_y
    rot = getattr(p, 'rect_rotation', 0.0) or 0.0
    if rot:
        rad = math.radians(-rot)
        c, s = math.cos(rad), math.sin(rad)
        dx, dy = dx * c - dy * s, dx * s + dy * c
    hx = (p.size_x or 0.0) * 0.5
    hy = (p.size_y or 0.0) * 0.5
    cx = max(-hx, min(hx, dx))
    cy = max(-hy, min(hy, dy))
    return math.hypot(dx - cx, dy - cy) <= vr


def _vias_layers_legal(vias, segs, pads, allowed_layers, all_layers) -> bool:
    """Verify every newly emitted via operates strictly on ``allowed_layers``.

    A through-via may legitimately span a forbidden inner layer while bridging
    two allowed layers; however, a via whose physical span contains fewer than
    two allowed layers, or that connects a segment on a forbidden layer, or
    that lands on a pad whose spanned layers are all forbidden (e.g. an F.Cu
    SMD pad when F.Cu is forbidden) is rejected.
    """
    if not vias:
        return True
    from geometry_utils import via_on_layer
    from net_queries import expand_pad_layers

    all_layers_list = list(all_layers)
    pad_layers_cache = [
        (p, set(expand_pad_layers(p.layers or [], all_layers_list)))
        for p in (pads or ())
    ]

    for v in vias:
        spanned_allowed = {
            ln for ln in all_layers_list
            if ln in allowed_layers and via_on_layer(v, ln)
        }
        if len(spanned_allowed) < 2:
            return False
        vr = max((v.size or 0.4) * 0.5, 0.05) + 0.04
        for s in (segs or ()):
            if not via_on_layer(v, s.layer):
                continue
            if (math.hypot(s.start_x - v.x, s.start_y - v.y) <= vr
                    or math.hypot(s.end_x - v.x, s.end_y - v.y) <= vr):
                if s.layer not in allowed_layers:
                    return False
        for p, p_lyrs in pad_layers_cache:
            if _via_touches_pad_outline(v, p, vr):
                v_pad_lyrs = {ln for ln in p_lyrs if via_on_layer(v, ln)}
                if v_pad_lyrs and not (v_pad_lyrs & allowed_layers):
                    return False
    return True


def _invalidate_pcb_copper_caches(pcb_data):
    """Clear derived foreign-copper array caches after copper list mutation."""
    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
        pcb_data._foreign_seg_arr_cache = None
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    if hasattr(pcb_data, '_foreign_via_arr_cache'):
        pcb_data._foreign_via_arr_cache = None
    if hasattr(pcb_data, '_nr_copper_buckets'):
        pcb_data._nr_copper_buckets = None


def _point_in_poly(x: float, y: float, poly) -> bool:
    """Standard ray-casting point-in-polygon check."""
    n = len(poly)
    if n < 3:
        return False
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _point_on_poly_edge(x: float, y: float, poly, eps: float = 1e-6) -> bool:
    """True if ``(x, y)`` lies within ``eps`` of any edge of ``poly``."""
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 <= 1e-18:
            if math.hypot(x - x1, y - y1) <= eps:
                return True
            continue
        t = max(0.0, min(1.0, ((x - x1) * dx + (y - y1) * dy) / l2))
        if math.hypot(x - (x1 + t * dx), y - (y1 + t * dy)) <= eps:
            return True
    return False


def _seg_poly_inside_intervals(x0: float, y0: float, x1: float, y1: float,
                               poly, include_boundary: bool = True):
    """Exact parametric intervals ``(t_lo, t_hi)`` in [0, 1] inside ``poly``."""
    n = len(poly)
    if n < 3:
        return []
    dx = x1 - x0
    dy = y1 - y0
    l2 = dx * dx + dy * dy
    ts = [0.0, 1.0]
    for i in range(n):
        px, py = poly[i]
        qx, qy = poly[(i + 1) % n]
        ex = qx - px
        ey = qy - py
        denom = dx * ey - dy * ex
        if abs(denom) > 1e-12:
            rx = px - x0
            ry = py - y0
            t = (rx * ey - ry * ex) / denom
            u = (rx * dy - ry * dx) / denom
            if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
                ts.append(max(0.0, min(1.0, t)))
        elif l2 > 1e-18:
            # Collinear edge: include projections of edge endpoints onto segment
            for vx, vy in ((px, py), (qx, qy)):
                t = ((vx - x0) * dx + (vy - y0) * dy) / l2
                if -1e-9 <= t <= 1.0 + 1e-9:
                    if math.hypot(vx - (x0 + t * dx), vy - (y0 + t * dy)) <= 1e-6:
                        ts.append(max(0.0, min(1.0, t)))
    ts.sort()
    uniq = [ts[0]]
    for t in ts[1:]:
        if t - uniq[-1] > 1e-9:
            uniq.append(t)
    intervals = []
    for i in range(len(uniq) - 1):
        a, b = uniq[i], uniq[i + 1]
        tm = 0.5 * (a + b)
        mx, my = x0 + dx * tm, y0 + dy * tm
        on_edge = _point_on_poly_edge(mx, my, poly)
        inside = (on_edge or _point_in_poly(mx, my, poly)) if include_boundary else (
            not on_edge and _point_in_poly(mx, my, poly)
        )
        if inside:
            if intervals and a <= intervals[-1][1] + 1e-9:
                intervals[-1] = (intervals[-1][0], b)
            else:
                intervals.append((a, b))
    return intervals


def _subtract_intervals(base_iv, cut_iv):
    """Subtract sorted intervals ``cut_iv`` from ``base_iv``."""
    if not base_iv or not cut_iv:
        return list(base_iv)
    out = list(base_iv)
    for ca, cb in cut_iv:
        nxt = []
        for ba, bb in out:
            if cb <= ba + 1e-9 or ca >= bb - 1e-9:
                nxt.append((ba, bb))
            else:
                if ba < ca - 1e-9:
                    nxt.append((ba, ca))
                if cb < bb - 1e-9:
                    nxt.append((cb, bb))
        out = nxt
        if not out:
            break
    return out


def _pour_cut_len_by_layer(segs, zones_by_layer, own_net_id: int) -> dict:
    """Exact analytic length of ``segs`` inside solid foreign pour polygons."""
    out = {ln: 0.0 for ln in zones_by_layer}
    for s in segs:
        zlist = zones_by_layer.get(s.layer)
        if not zlist:
            continue
        seg_len = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        if seg_len <= 1e-9:
            continue
        sminx = min(s.start_x, s.end_x)
        smaxx = max(s.start_x, s.end_x)
        sminy = min(s.start_y, s.end_y)
        smaxy = max(s.start_y, s.end_y)
        all_iv = []
        for z_entry in zlist:
            z_nid, bbox, poly = z_entry[0], z_entry[1], z_entry[2]
            holes = z_entry[3] if len(z_entry) > 3 else ()
            if z_nid == own_net_id:
                continue
            if smaxx < bbox[0] - 1e-6 or sminx > bbox[2] + 1e-6 or smaxy < bbox[1] - 1e-6 or sminy > bbox[3] + 1e-6:
                continue
            iv = _seg_poly_inside_intervals(
                s.start_x, s.start_y, s.end_x, s.end_y, poly, include_boundary=True)
            if iv and holes:
                for h_poly in holes:
                    if len(h_poly) >= 3:
                        h_iv = _seg_poly_inside_intervals(
                            s.start_x, s.start_y, s.end_x, s.end_y, h_poly,
                            include_boundary=False)
                        if h_iv:
                            iv = _subtract_intervals(iv, h_iv)
                            if not iv:
                                break
            if iv:
                all_iv.extend(iv)
        if all_iv:
            all_iv.sort()
            merged_iv = [all_iv[0]]
            for a, b in all_iv[1:]:
                if a <= merged_iv[-1][1]:
                    merged_iv[-1] = (merged_iv[-1][0], max(merged_iv[-1][1], b))
                else:
                    merged_iv.append((a, b))
            out[s.layer] += seg_len * sum(b - a for a, b in merged_iv)
    return out


def _reconcile_net_bookkeeping(state, pcb_data, net_id, res_dict,
                               num_parts, comp_pads, made_progress=False):
    """Reconcile failed_pads_info, multipoint counts, and disjoint membership."""
    still_failed = _unconnected_pads_info(comp_pads) if num_parts > 1 else []
    total_pads = len(pcb_data.pads_by_net.get(net_id, []))
    if still_failed:
        res_dict['failed_pads_info'] = still_failed
    elif 'failed_pads_info' in res_dict:
        res_dict['failed_pads_info'] = []

    if total_pads > 2 and (made_progress or res_dict.get('is_rescue')):
        res_dict['is_multipoint'] = True
    if res_dict.get('is_multipoint') or 'tap_pads_connected' in res_dict:
        res_dict['tap_pads_total'] = total_pads
        res_dict['tap_pads_connected'] = max(0, total_pads - len(still_failed))

    if made_progress:
        res_dict.pop('rescue_terrain', None)

    rem = getattr(state, 'remaining_net_ids', None)
    routed = getattr(state, 'routed_net_ids', None)
    if num_parts <= 1:
        if rem is not None and net_id in rem:
            rem.remove(net_id)
        if routed is not None and net_id not in routed:
            routed.append(net_id)
    else:
        if routed is not None and net_id in routed:
            routed.remove(net_id)
        if rem is not None and net_id not in rem:
            rem.append(net_id)
    return still_failed


def _release_trial_obs(trial_obs, working_obstacles, net_id,
                       net_obstacles_cache, prepared, via_cells):
    """Release lift pins / restore ``trial_obs`` cleanly after a polish trial."""
    from routing_context import restore_obstacles_inplace
    if prepared:
        restore_obstacles_inplace(trial_obs, net_id,
                                  net_obstacles_cache, via_cells)
        return
    # prepare_obstacles_inplace raised partway: always unpin any recorded lifts
    # for trial_obs so the map cannot leak in module-level lift registries.
    try:
        from routing_context import (
            _TIE_LIFTED, _OWNPAD_LIFTED, _OWNPAD_VIA_LIFTED,
            _SAME_NET_RUNG_MIRROR, _FREE_VIA_SPAN, _lift_take,
        )
        for _reg in (_TIE_LIFTED, _OWNPAD_LIFTED, _OWNPAD_VIA_LIFTED,
                     _SAME_NET_RUNG_MIRROR, _FREE_VIA_SPAN):
            _lift_take(_reg, trial_obs, net_id)
    except Exception:
        pass
    if trial_obs is working_obstacles:
        try:
            import numpy as _np
            restore_obstacles_inplace(trial_obs, net_id,
                                      net_obstacles_cache,
                                      _np.empty((0, 2), dtype=_np.int32))
        except Exception:
            pass


def rescue_with_blocker_rip(state, single_ended_nets, net_clearances=None,
                            progress_callback=None, cancel_check=None,
                            search_radius: float = 0.95,
                            local_rip_radius: float = 2.8,
                            time_budget_s: float = 30.0,
                            per_net_budget_s: float = 12.0,
                            *,
                            wide_search_radius: float = 2.4,
                            transactional_rip_names=None,
                            hard_budget_cap_s=None):
    """Transactional blocker-rip rescue for nets still stranded after
    ``rescue_failed_nets`` and ``terminal_geometry_escalation`` (R2-1).

    On dense fine-pitch boards (e.g. tigard /~{UART_RTS}, /AD4; watchy SDA),
    earlier rescued nets frequently route directly underneath or beside
    still-unrouted neighbor pins on inner/back layers, sealing them off with
    no rip authority in the additive rescue passes.

    For each still-open net:
      1. Identify rippable foreign nets routed this run whose segments/vias lie
         within ``search_radius`` of a stranded pad (across ALL copper layers).
      2. Try ripping 1 blocker (top 5 closest), then pairs of 2 blockers (from
         top 4 closest). Small nets (<= 4 pads) are ripped whole; larger
         multipoint blockers are ripped only within ``local_rip_radius`` of the
         stranded pad so rerouting bridges a single local gap.
      3. Rescue-route the stranded net to full connectivity (`num <= 1`), then
         rescue-reroute every ripped blocker back to full connectivity.
      4. Commit STRICTLY iff the stranded net connects AND every ripped blocker
         reconnects cleanly; otherwise roll back ``pcb_data`` verbatim.

    Zero-cost no-op when all nets are already connected. Controlled by
    ``KICAD_RESCUE_BLOCKER_RIP=0``.
    """
    if not env_knobs.RESCUE_BLOCKER_RIP or getattr(state.config, 'max_rip_up_count', 0) <= 0:
        return None
    import copy
    from geometry_utils import point_to_segment_distance
    from kicad_parser import is_immutable_copper
    from pcb_modification import bump_copper_epoch
    from plane_pad_tap import note_clearance_used

    pcb_data = state.pcb_data
    config = state.config
    routed_results = state.routed_results

    pass_start = time.monotonic()
    _soft_budget_s = float(time_budget_s)
    _hard_budget_s = min(45.0, float(time_budget_s) * 1.8) if time_budget_s >= 20.0 else min(35.0, float(time_budget_s) * 2.4)
    if hard_budget_cap_s is not None:
        _hard_budget_s = min(_hard_budget_s, max(0.0, float(hard_budget_cap_s)))
        _soft_budget_s = min(_soft_budget_s, _hard_budget_s)
    _rec_rem_brip = _reconcile_remaining_s()
    if _rec_rem_brip is not None:
        _hard_budget_s = min(_hard_budget_s, _rec_rem_brip)
        _soft_budget_s = min(_soft_budget_s, _rec_rem_brip)
    if _soft_budget_s <= 0.0:
        return {'attempted': 0, 'recovered': [], 'unrecovered': [], 'time': 0.0}

    def _brip_expired():
        if (time.monotonic() - pass_start) >= _soft_budget_s:
            return True
        _rr_e = _reconcile_remaining_s()
        return _rr_e is not None and _rr_e <= 0.0

    protected_nets = _build_protected_net_ids(state, pcb_data, config)

    stranded = []
    for net_name, net_id in sorted(set(single_ended_nets)):
        if cancel_check and cancel_check():
            break
        if (time.monotonic() - pass_start) >= _soft_budget_s:
            break
        if net_id in protected_nets or net_id not in pcb_data.nets:
            continue
        if len(pcb_data.pads_by_net.get(net_id, [])) < 2:
            continue
        num0, _pts, comp_pads = _net_component_info(pcb_data, net_id)
        if num0 > 1:
            stranded.append((net_name, net_id, num0, comp_pads))
    if not stranded:
        return None
    if (time.monotonic() - pass_start) >= _soft_budget_s:
        return {'attempted': len(stranded), 'recovered': [],
                'unrecovered': [n for n, _, _, _ in stranded],
                'time': round(time.monotonic() - pass_start, 2)}

    # Solve shortest-gap stranded nets first (tie-break by pad count, net_name):
    # short local gaps (0.2-2mm) resolve in 0.3-1.0s and lift shared pin-row walls
    # before long 30-50mm cross-board nets consume the pass budget.
    def _stranded_min_gap(item):
        _nm, _nid, _n0, _cp = item
        if (time.monotonic() - pass_start) >= _soft_budget_s:
            return (2, len(pcb_data.pads_by_net.get(_nid, ())), 1e9, _nm)
        try:
            _, _pts_s, _pads_s = _net_component_info(pcb_data, _nid)
            _first_g = next(_rescue_gaps(_pts_s, _pads_s), None)
            _gdist = round(float(_first_g[1][0]), 2) if _first_g is not None else 1e9
        except Exception:
            _gdist = 1e9
        # Group into distance buckets (<=3mm local, <=15mm medium, >15mm long)
        # and within each bucket prefer fewer pads (2-4 pad signals before 100-pad rails)
        _bucket = 0 if _gdist <= 3.0 else (1 if _gdist <= 15.0 else 2)
        return (_bucket, len(pcb_data.pads_by_net.get(_nid, ())), _gdist, _nm)

    stranded.sort(key=_stranded_min_gap)

    print(f"\nTransactional blocker-rip rescue (R2-1): "
          f"{len(stranded)} stranded net(s)")
    recovered = []
    unrecovered = []

    preexisting_ok = set(getattr(state, 'preexisting_registered', None) or ())
    zone_net_ids = {
        z.net_id for z in (getattr(pcb_data, 'zones', None) or [])
        if getattr(z, 'net_id', 0)
    }
    if transactional_rip_names:
        for _nid_t, _net_t in pcb_data.nets.items():
            if (_net_t.name in transactional_rip_names
                    and _nid_t not in protected_nets
                    and _nid_t not in zone_net_ids):
                preexisting_ok.add(_nid_t)

    from check_drc import segment_pad_gap as _brip_seg_pad_gap
    from net_queries import expand_pad_layers as _brip_expand_layers
    from plane_pad_tap import fab_floor_clearance_track as _brip_fab_floor
    from fab_tiers import fab_floor_min as _brip_fab_floor_min, may_narrow as _brip_may_narrow
    try:
        _fab_clr_brip, _fab_track_brip = _brip_fab_floor(pcb_data)
    except Exception:
        _fab_clr_brip = config.clearance
        _fab_track_brip = float(getattr(config, 'track_width', 0.127) or 0.127)
    _copper_layers_brip = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
        or getattr(config, 'layers', None) or ('F.Cu', 'B.Cu')
    )
    _min_clr_brip = min(float(getattr(config, 'clearance', 0.15) or 0.15), float(_fab_clr_brip or 0.15))
    _h2h_brip = float(getattr(config, 'hole_to_hole_clearance', 0.2) or 0.2)
    _brip_rules = getattr(config, 'rules', None)
    _brip_bi = getattr(pcb_data, 'board_info', None)
    _brip_bi_tw = float(getattr(_brip_bi, 'min_track_width', 0.0) or 0.0)
    _brip_bi_vd = float(getattr(_brip_bi, 'min_via_diameter', 0.0) or 0.0)
    _brip_bi_vdr = float(getattr(_brip_bi, 'min_via_drill', 0.0) or 0.0)
    _brip_fab_min = _brip_fab_floor_min(len(_copper_layers_brip)) or {}
    _brip_can_narrow = bool(_brip_may_narrow())

    _brip_dru_only = None
    if _brip_rules is not None and hasattr(_brip_rules, 'rules') and hasattr(_brip_rules, 'fab_floor'):
        if _brip_rules.rules:
            from dataclasses import replace as _brip_dc_replace
            _brip_dru_only = _brip_dc_replace(_brip_rules, board_min={}, fab_floor={}, _cache={})

    def _via_spanned_layers(via_obj):
        _v_raw = getattr(via_obj, 'layers', None) or ()
        if (len(_v_raw) == 2 and _v_raw[0] in _copper_layers_brip
                and _v_raw[1] in _copper_layers_brip):
            _i0 = _copper_layers_brip.index(_v_raw[0])
            _i1 = _copper_layers_brip.index(_v_raw[1])
            return _copper_layers_brip[min(_i0, _i1):max(_i0, _i1) + 1]
        _v_in = [l for l in _v_raw if l in _copper_layers_brip]
        return _v_in or list(_copper_layers_brip)

    def _binding_size_floors(nid, layer=None):
        _rf = config.rule_floors(nid, layer=layer) if hasattr(config, 'rule_floors') else {}
        _dru_tw = _dru_vd = _dru_vdr = 0.0
        if _brip_dru_only is not None:
            _dru_tw = float(_brip_dru_only.floor('track_width', nid, layer=layer) or 0.0)
            _dru_vd = float(_brip_dru_only.floor('via_diameter', nid, layer=layer, type='via') or 0.0)
            _dru_vdr = float(_brip_dru_only.floor('hole_size', nid, layer=layer, type='via') or 0.0)
        elif _brip_rules is not None and not (hasattr(_brip_rules, 'rules') and hasattr(_brip_rules, 'fab_floor')):
            _dru_tw = float(_brip_rules.floor('track_width', nid, layer=layer) or 0.0)
            _dru_vd = float(_brip_rules.floor('via_diameter', nid, layer=layer, type='via') or 0.0)
            _dru_vdr = float(
                _brip_rules.floor('hole_size', nid, layer=layer, type='via')
                or _brip_rules.floor('via_drill', nid, layer=layer, type='via')
                or 0.0
            )
        _nv_sz_b, _nv_dr_b = (
            config.net_via(nid) if hasattr(config, 'net_via')
            else (float(getattr(config, 'via_size', 0.45) or 0.45),
                  float(getattr(config, 'via_drill', 0.2) or 0.2))
        )
        _nv_sz_b = float(_nv_sz_b or getattr(config, 'via_size', 0.45) or 0.45)
        _nv_dr_b = float(_nv_dr_b or getattr(config, 'via_drill', 0.2) or 0.2)
        _tw_lyr_b = layer or (_copper_layers_brip[0] if _copper_layers_brip else 'F.Cu')
        if hasattr(config, 'get_net_track_width'):
            _cfg_tw_b = float(config.get_net_track_width(nid, _tw_lyr_b) or getattr(config, 'track_width', 0.15) or 0.15)
        elif layer and hasattr(config, 'get_track_width'):
            _cfg_tw_b = float(config.get_track_width(layer) or getattr(config, 'track_width', 0.15) or 0.15)
        else:
            _cfg_tw_b = float(getattr(config, 'track_width', 0.15) or 0.15)
        _fab_tw_min = float(_brip_fab_min.get('track_width', 0.0762) or 0.0762)
        _fab_tw_b = min(_cfg_tw_b, _fab_tw_min) if _brip_can_narrow else _cfg_tw_b
        _fab_vd_b = float(_brip_fab_min.get('via_diameter', 0.25) or 0.25)
        _fab_vdr_b = float(_brip_fab_min.get('via_drill', 0.15) or 0.15)
        if not _brip_can_narrow:
            _fab_vd_b = max(_fab_vd_b, _nv_sz_b)
            _fab_vdr_b = max(_fab_vdr_b, _nv_dr_b)
        _req_tw = max(_fab_tw_b, float(_rf.get('track_width', 0.0) or 0.0), _dru_tw, _brip_bi_tw)
        _req_vd = max(_fab_vd_b, float(_rf.get('via_diameter', 0.0) or 0.0), _dru_vd, _brip_bi_vd)
        _req_vdr = max(_fab_vdr_b, float(_rf.get('via_drill', 0.0) or 0.0), _dru_vdr, _brip_bi_vdr)
        return _req_tw, _req_vd, _req_vdr

    def _admissible_via_for_net(nid):
        _max_vd = _max_vdr = 0.0
        for _vlyr_a in (_copper_layers_brip or [None]):
            _, _vd_l, _vdr_l = _binding_size_floors(nid, layer=_vlyr_a)
            if _vd_l > _max_vd:
                _max_vd = _vd_l
            if _vdr_l > _max_vdr:
                _max_vdr = _vdr_l
        return _max_vd, _max_vdr

    def _admissible_clr(nid_a, nid_b, layer=None, kind='layer'):
        _base_c = _min_clr_brip if _brip_can_narrow else float(getattr(config, 'clearance', 0.15) or 0.15)
        _rf_a = config.rule_floors(nid_a, layer=layer) if hasattr(config, 'rule_floors') else {}
        _rf_b = config.rule_floors(nid_b, layer=layer) if hasattr(config, 'rule_floors') else {}
        _floor_c = max(
            _base_c,
            float(_rf_a.get('clearance', 0.0) or 0.0),
            float(_rf_b.get('clearance', 0.0) or 0.0),
        )
        if hasattr(config, 'pair_clearance'):
            return float(config.pair_clearance(nid_a, nid_b, layer=layer, kind=kind, base=_floor_c))
        return _floor_c

    def _collect_rip_slice(b_id, anchor_pts, local_only: bool = False, stranded_net_id=None):
        """Return (rip_seg_ids, rip_via_ids) for blocker b_id, or None if not rippable."""
        # Preserve verified exact-fill oracle_links_resolved witnesses: never rip a resolved donor
        if b_id in (getattr(state, 'oracle_links_resolved', None) or ()):
            return None
        b_pads = pcb_data.pads_by_net.get(b_id, [])
        if len(b_pads) < 2:
            return None
        # Never locally rip zone-backed plane nets when they are huge multipoint nets
        if len(b_pads) > 24 and b_id in zone_net_ids:
            return None

        _by_s_cs, _by_v_cs, _ = _net_copper_buckets(pcb_data)
        b_segs = _by_s_cs.get(b_id, [])
        b_vias = _by_v_cs.get(b_id, [])
        b_res = routed_results.get(b_id)
        if b_res is None:
            if b_id not in preexisting_ok or b_id in zone_net_ids:
                return None
            b_routed_s = {
                id(s) for s in b_segs
                if not is_immutable_copper(s) and not getattr(s, 'graphic', False)
            }
            b_routed_v = {
                id(v) for v in b_vias
                if not is_immutable_copper(v)
            }
        else:
            if b_res.get('is_existing_route') and b_id not in preexisting_ok:
                return None
            b_routed_s = {id(s) for s in (b_res.get('new_segments') or [])}
            b_routed_v = {id(v) for v in (b_res.get('new_vias') or [])}
        if not b_routed_s and not b_routed_v:
            return None
        if len(b_pads) <= 4 and local_only:
            # Local mid-run rip for small 2-4 pad blockers: lift only segments/vias
            # within a tight radius around anchor_pts[0] that do NOT directly touch
            # any pad of b_id, preserving b_id's BGA/QFP pad escape stubs intact so
            # Phase B only bridges a short local detour instead of re-escaping a BGA.
            if len(b_segs) < 3 or not anchor_pts:
                return None
            _ax0, _ay0 = anchor_pts[0]
            _bpad_layers = [
                (_bp,
                 0.5 * max(getattr(_bp, 'size_x', 0.2) or 0.2,
                           getattr(_bp, 'size_y', 0.2) or 0.2) + 0.04,
                 set(_brip_expand_layers(getattr(_bp, 'layers', None) or (), _copper_layers_brip)))
                for _bp in b_pads
            ]
            def _touches_own_pad(s):
                # Layer-aware: preserve same-layer pad escape stubs on the pad's
                # copper layer(s), while allowing inner/back-layer segments that
                # merely pass under (or leave a via-in-pad at) an SMD BGA/QFP pad
                # to be locally ripped without disturbing the pad's own via.
                for _bp, _pr, _blyrs in _bpad_layers:
                    if s.layer not in _blyrs:
                        continue
                    if (math.hypot(s.start_x - _bp.global_x, s.start_y - _bp.global_y) <= _pr
                            or math.hypot(s.end_x - _bp.global_x, s.end_y - _bp.global_y) <= _pr):
                        return True
                return False
            def _via_on_own_pad(v):
                for _bp, _pr, _blyrs in _bpad_layers:
                    if math.hypot(v.x - _bp.global_x, v.y - _bp.global_y) <= _pr:
                        return True
                return False
            _lrad_s = 0.85
            rip_s = [
                s for s in b_segs
                if id(s) in b_routed_s and not is_immutable_copper(s)
                and not getattr(s, 'graphic', False)
                and not _touches_own_pad(s)
                and point_to_segment_distance(_ax0, _ay0, s.start_x, s.start_y, s.end_x, s.end_y) <= _lrad_s
            ]
            _sv_sz, _sv_dr = (
                _admissible_via_for_net(stranded_net_id)
                if stranded_net_id is not None
                else (float(getattr(config, 'via_size', 0.45) or 0.45),
                      float(getattr(config, 'via_drill', 0.2) or 0.2))
            )
            _sv_stack_clr = (
                _admissible_clr(stranded_net_id, b_id, kind='stack')
                if stranded_net_id is not None else _min_clr_brip
            )
            rip_v = [
                v for v in b_vias
                if id(v) in b_routed_v and not is_immutable_copper(v)
                and not _via_on_own_pad(v)
                and (math.hypot(v.x - _ax0, v.y - _ay0)
                     < max(_sv_sz * 0.5 + 0.5 * (getattr(v, 'size', 0.3) or 0.3) + _sv_stack_clr + 0.02,
                           _sv_dr * 0.5 + 0.5 * (getattr(v, 'drill', 0.15) or 0.15) + _h2h_brip + 0.02))
            ]
            # Must be a strict proper local slice (otherwise fall back to whole-net)
            if (not rip_s and not rip_v) or (len(rip_s) >= len(b_segs) and len(rip_v) >= len(b_vias)):
                return None
            # Must actually clear at least one item inside the via-in-pad footprint at (_ax0, _ay0)
            _clears_vfp = (
                any(
                    point_to_segment_distance(_ax0, _ay0, s.start_x, s.start_y, s.end_x, s.end_y)
                    < _sv_sz * 0.5 + 0.5 * (getattr(s, 'width', 0.1) or 0.1)
                    + (_admissible_clr(stranded_net_id, b_id, layer=s.layer, kind='layer')
                       if stranded_net_id is not None else _min_clr_brip) + 0.002
                    for s in rip_s
                )
                or any(
                    math.hypot(v.x - _ax0, v.y - _ay0)
                    < max(_sv_sz * 0.5 + 0.5 * (getattr(v, 'size', 0.3) or 0.3) + _sv_stack_clr + 0.002,
                          _sv_dr * 0.5 + 0.5 * (getattr(v, 'drill', 0.15) or 0.15) + _h2h_brip + 0.002)
                    for v in rip_v
                )
            )
            if not _clears_vfp:
                return None
        elif len(b_pads) <= 4:
            # Whole-net rip for small 2-4 pad nets (only this-run / authorized unlocked copper)
            rip_s = [s for s in b_segs
                     if id(s) in b_routed_s and not is_immutable_copper(s)
                     and not getattr(s, 'graphic', False)]
            rip_v = [v for v in b_vias
                     if id(v) in b_routed_v and not is_immutable_copper(v)]
        else:
            # Local-window rip for larger multipoint nets (incl. >24-pad non-zone power/GND).
            # For huge multipoint nets (>24 pads), start with the TIGHTEST local radius
            # around anchor_pts[0] (the stranded pad) so only the minimal blocking branch
            # is lifted and rerouted (Codex Audit 3 #4: RP2350 GND under U2.B6).
            _rad_try = ([local_rip_radius] if len(b_pads) <= 24
                        else [min(local_rip_radius, r) for r in (0.65, 1.0, 1.5, 2.2)])
            _anchor_core = [anchor_pts[0]] if (len(b_pads) > 24 and anchor_pts) else anchor_pts
            rip_s, rip_v = [], []
            for _lrad in _rad_try:
                _pts_q = _anchor_core if _lrad <= 1.0 else anchor_pts
                _rs, _rv = [], []
                for s in b_segs:
                    if id(s) not in b_routed_s or is_immutable_copper(s) or getattr(s, 'graphic', False):
                        continue
                    if any(point_to_segment_distance(ax, ay,
                                                     s.start_x, s.start_y,
                                                     s.end_x, s.end_y) <= _lrad
                           for ax, ay in _pts_q):
                        _rs.append(s)
                for v in b_vias:
                    if id(v) not in b_routed_v or is_immutable_copper(v):
                        continue
                    if any(math.hypot(v.x - ax, v.y - ay) <= _lrad
                           for ax, ay in _pts_q):
                        _rv.append(v)
                if not _rs and not _rv:
                    continue
                if not (len(b_pads) > 24 and _lrad <= 0.7):
                    _rs_ids = {id(s) for s in _rs}
                    _rv_ids = {id(v) for v in _rv}
                    for v in b_vias:
                        if id(v) in _rv_ids or id(v) not in b_routed_v or is_immutable_copper(v):
                            continue
                        if any(point_to_segment_distance(v.x, v.y, s.start_x, s.start_y,
                                                         s.end_x, s.end_y) <= (v.size or 0.5) / 2 + 0.05
                               for s in _rs):
                            _rv.append(v)
                            _rv_ids.add(id(v))
                    for s in b_segs:
                        if id(s) in _rs_ids or id(s) not in b_routed_s or is_immutable_copper(s) or getattr(s, 'graphic', False):
                            continue
                        if any(math.hypot(v.x - s.start_x, v.y - s.start_y) <= (v.size or 0.5) / 2 + 0.05
                               or math.hypot(v.x - s.end_x, v.y - s.end_y) <= (v.size or 0.5) / 2 + 0.05
                               for v in _rv):
                            _rs.append(s)
                            _rs_ids.add(id(s))
                if len(b_pads) <= 24 or (len(_rs) <= 24 and len(_rv) <= 8):
                    rip_s, rip_v = _rs, _rv
                    break
        if not rip_s and not rip_v:
            return None
        if len(b_pads) > 24 and (len(rip_s) > 24 or len(rip_v) > 8):
            return None
        return {id(s) for s in rip_s}, {id(v) for v in rip_v}

    _max_rounds = 6 if len(stranded) <= 4 else 8
    _round_queue = list(stranded)
    _ever_recovered = set()
    _ever_recovered_ids = set()
    for _round_idx in range(_max_rounds):
        if not _round_queue or (cancel_check and cancel_check()):
            break
        if time.monotonic() - pass_start > _soft_budget_s:
            break
        _next_queue = []
        _round_progress = False
        for _idx, (net_name, net_id, num0, comp_pads0) in enumerate(_round_queue):
            if cancel_check and cancel_check():
                _next_queue.extend(_round_queue[_idx:])
                break
            if time.monotonic() - pass_start > _soft_budget_s:
                _next_queue.extend(_round_queue[_idx:])
                break
            if progress_callback:
                progress_callback(_idx + 1, len(_round_queue),
                                  f"Blocker-rip rescue: {net_name}")
            # Re-check connectivity (an earlier rescue in this pass might have changed terrain)
            num_now, _pts_now, comp_pads = _net_component_info(pcb_data, net_id)
            if num_now <= 1:
                if net_name not in _ever_recovered:
                    recovered.append(net_name)
                    _ever_recovered.add(net_name)
                _ever_recovered_ids.add(net_id)
                continue

            # Build per-island anchor groups so a multipoint net with 2+ stranded
            # islands (e.g. RP2350 +3V3 U2.B6 and U2.F7) scopes blocker slices to
            # ONE island at a time rather than sweeping unrelated segments across
            # distant pads (Codex Audit 3 #4).
            main_cid = _main_component(comp_pads)
            _all_gaps = list(_rescue_gaps(_pts_now, comp_pads))
            _all_net_pads = list(pcb_data.pads_by_net.get(net_id, []))
            _island_anchors = []  # tuples of (anchor_pts, gap_segs_with_d, island_pads)
            if len(comp_pads) > 2 and len(comp_pads) < len(_all_net_pads):
                for _g_i, (_gk, _gap, _gisl, _) in enumerate(_all_gaps):
                    if _g_i >= 4:
                        break
                    _gd, _gx1, _gy1, _gx2, _gy2 = _gap
                    # Put the island-side endpoint FIRST so anchor_pts[0] is the stranded island
                    _is1 = (round(_gx1, 3), round(_gy1, 3)) in _gisl
                    _ap = ([(_gx1, _gy1), (_gx2, _gy2)] if _is1 else [(_gx2, _gy2), (_gx1, _gy1)])
                    for _ix, _iy in sorted(_gisl):
                        if all(math.hypot(_ix - ax, _iy - ay) > 0.25 for ax, ay in _ap):
                            _ap.append((_ix, _iy))
                            if len(_ap) >= 6:
                                break
                    _gs = []
                    _chord_cap = 12.0 if len(_copper_layers_brip) <= 2 else 45.0
                    if 0.5 <= _gd <= (8.0 if len(_copper_layers_brip) <= 2 else 45.0):
                        _ap.append(((_gx1 + _gx2) * 0.5, (_gy1 + _gy2) * 0.5))
                    if 0.5 <= _gd <= _chord_cap:
                        _gs.append((_gx1, _gy1, _gx2, _gy2, _gd))
                    _ipads = [
                        p for p in _all_net_pads
                        if (round(p.global_x, 3), round(p.global_y, 3)) in _gisl
                    ]
                    _island_anchors.append((_ap, _gs, _ipads))
            # Build combined anchor group when per-island groups are not used (2-part / unrouted nets)
            if len(comp_pads) == len(_all_net_pads):
                spads = list(_all_net_pads)
            else:
                non_main_cids = {cid for cid in comp_pads if cid != main_cid}
                spads = [p for cid, plist in comp_pads.items()
                         if cid in non_main_cids for p in plist] or list(_all_net_pads)
            _comb_ap = [(p.global_x, p.global_y) for p in spads]
            _comb_gs = []
            for _g_i, (_gk, _gap, _gisl, _) in enumerate(_all_gaps):
                if _g_i >= 2:
                    break
                _gd, _gx1, _gy1, _gx2, _gy2 = _gap
                for _pt in ((_gx1, _gy1), (_gx2, _gy2)):
                    if all(math.hypot(_pt[0] - ax, _pt[1] - ay) > 0.25 for ax, ay in _comb_ap):
                        _comb_ap.append(_pt)
                _chord_cap_c = 12.0 if len(_copper_layers_brip) <= 2 else 45.0
                if 0.5 <= _gd <= (8.0 if len(_copper_layers_brip) <= 2 else 45.0):
                    _comb_ap.append(((_gx1 + _gx2) * 0.5, (_gy1 + _gy2) * 0.5))
                if 0.5 <= _gd <= _chord_cap_c:
                    _comb_gs.append((_gx1, _gy1, _gx2, _gy2, _gd))
            if not _island_anchors:
                _island_anchors.append((_comb_ap, _comb_gs, spads))

            def _seg_crosses_gap(sx1, sy1, sx2, sy2, gx1, gy1, gx2, gy2):
                def _ccw(ax, ay, bx, by, cx, cy):
                    return (cy - ay) * (bx - ax) - (by - ay) * (cx - ax)
                d1 = _ccw(gx1, gy1, gx2, gy2, sx1, sy1)
                d2 = _ccw(gx1, gy1, gx2, gy2, sx2, sy2)
                d3 = _ccw(sx1, sy1, sx2, sy2, gx1, gy1)
                d4 = _ccw(sx1, sy1, sx2, sy2, gx2, gy2)
                return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))

            _eff_search_rad = max(search_radius, 1.15) if len(_copper_layers_brip) <= 2 else search_radius
            _eff_max_rad = max(_eff_search_rad, wide_search_radius)
            _p3_hint_ids = set((getattr(state, '_phase3_blocker_hints', None) or {}).get(net_id) or ())
            _bf_fast = (len(_round_queue) > 6 and _round_idx == 0)

            # Build (priority_bucket, rip_ids, anchor_pts, local_mode) trials across each island group
            _nv_sz_s, _nv_dr_s = _admissible_via_for_net(net_id)
            _trial_entries = []
            _seen_trial_keys = set()
            for _ap_grp, _gs_grp, _ipads_grp in _island_anchors:
                if (cancel_check and cancel_check()) or _brip_expired():
                    break
                blocker_dist = {}
                same_layer_dist = {}
                direct_wall_ids = set()
                _pad_meta = []
                _grp_same_layers = set()
                _exit_rays = []  # (x0, y0, x1, y1, pad_layers_set) for crowded SMD pin outward throats
                for _ip in _ipads_grp:
                    _plys = set(_brip_expand_layers(getattr(_ip, 'layers', None) or (), _copper_layers_brip))
                    _prad = 0.5 * math.hypot(getattr(_ip, 'size_x', 0.0) or 0.0,
                                             getattr(_ip, 'size_y', 0.0) or 0.0)
                    _is_smd = not (getattr(_ip, 'drill', 0) and _ip.drill > 0)
                    _pad_meta.append((_ip, _plys, _prad, _is_smd))
                    _grp_same_layers.update(_plys)
                    if len(_copper_layers_brip) <= 2 and _is_smd and _plys:
                        _fp_ip = (getattr(pcb_data, 'footprints', None) or {}).get(getattr(_ip, 'component_ref', None))
                        _fp_pads = getattr(_fp_ip, 'pads', None) or () if _fp_ip is not None else ()
                        if len(_fp_pads) >= 8:
                            _fcx = sum(fp_p.global_x for fp_p in _fp_pads) / len(_fp_pads)
                            _fcy = sum(fp_p.global_y for fp_p in _fp_pads) / len(_fp_pads)
                            _odx = _ip.global_x - _fcx
                            _ody = _ip.global_y - _fcy
                            if abs(_odx) >= abs(_ody):
                                _ux, _uy = (1.0 if _odx >= 0 else -1.0), 0.0
                                _h_ext = 0.5 * (getattr(_ip, 'size_x', 0.0) or 0.0)
                            else:
                                _ux, _uy = 0.0, (1.0 if _ody >= 0 else -1.0)
                                _h_ext = 0.5 * (getattr(_ip, 'size_y', 0.0) or 0.0)
                            # Outward throat ray from pad center past pad tip by 2.0mm
                            _exit_rays.append((
                                _ip.global_x, _ip.global_y,
                                _ip.global_x + _ux * (_h_ext + 2.0),
                                _ip.global_y + _uy * (_h_ext + 2.0),
                                _plys,
                            ))

                # Track exact via-in-pad footprint blockers for bare SMD/BGA pads
                _vfp_per_pad = [set() for _ in _pad_meta]

                _scan_expired = False
                for s in pcb_data.segments:
                    if _brip_expired():
                        _scan_expired = True
                        break
                    bid = s.net_id
                    if bid == 0 or bid == net_id or bid in protected_nets:
                        continue
                    if getattr(s, 'graphic', False) or is_immutable_copper(s):
                        continue
                    sx0 = min(s.start_x, s.end_x)
                    sx1 = max(s.start_x, s.end_x)
                    sy0 = min(s.start_y, s.end_y)
                    sy1 = max(s.start_y, s.end_y)
                    _shw = 0.5 * (getattr(s, 'width', 0.1) or 0.1)
                    # 1. Exact pad-boundary distance (captures elongated QFP/SOP pad tips on 2L!)
                    for _pi, (_ip, _plys, _prad, _is_smd) in enumerate(_pad_meta):
                        _reach_p = _prad + _eff_max_rad + _shw + 0.05
                        if (sx1 < _ip.global_x - _reach_p or sx0 > _ip.global_x + _reach_p
                                or sy1 < _ip.global_y - _reach_p or sy0 > _ip.global_y + _reach_p):
                            continue
                        if len(_copper_layers_brip) <= 2:
                            _d_edge = max(0.0, _brip_seg_pad_gap(
                                s.start_x, s.start_y, s.end_x, s.end_y, _ip) - _shw)
                            if _d_edge <= _eff_max_rad:
                                _pd = blocker_dist.get(bid)
                                if _pd is None or _d_edge < _pd:
                                    blocker_dist[bid] = _d_edge
                                if s.layer in _plys:
                                    _sd = same_layer_dist.get(bid)
                                    if _sd is None or _d_edge < _sd:
                                        same_layer_dist[bid] = _d_edge
                        if _is_smd:
                            _dc_via = point_to_segment_distance(
                                _ip.global_x, _ip.global_y,
                                s.start_x, s.start_y, s.end_x, s.end_y)
                            _vclr_s = _admissible_clr(net_id, bid, layer=s.layer, kind='layer')
                            if _dc_via < _nv_sz_s * 0.5 + _shw + _vclr_s + 0.002:
                                _vfp_per_pad[_pi].add(bid)
                    # 2. Anchor-point distances (captures segment stub endpoints)
                    for ax, ay in _ap_grp:
                        if (sx1 < ax - _eff_max_rad or sx0 > ax + _eff_max_rad
                                or sy1 < ay - _eff_max_rad or sy0 > ay + _eff_max_rad):
                            continue
                        d = point_to_segment_distance(ax, ay,
                                                      s.start_x, s.start_y,
                                                      s.end_x, s.end_y)
                        if d <= _eff_max_rad:
                            prev_d = blocker_dist.get(bid)
                            if prev_d is None or d < prev_d:
                                blocker_dist[bid] = d
                            if s.layer in _grp_same_layers:
                                _sd = same_layer_dist.get(bid)
                                if _sd is None or d < _sd:
                                    same_layer_dist[bid] = d
                    # 2b. Same-layer segments cutting an open SMD pin's outward exit throat
                    for _rx0, _ry0, _rx1, _ry1, _rplys in _exit_rays:
                        if s.layer in _rplys and _seg_crosses_gap(
                                s.start_x, s.start_y, s.end_x, s.end_y,
                                _rx0, _ry0, _rx1, _ry1):
                            direct_wall_ids.add(bid)
                            prev_d = blocker_dist.get(bid)
                            if prev_d is None or 0.15 < prev_d:
                                blocker_dist[bid] = 0.15
                            _sd = same_layer_dist.get(bid)
                            if _sd is None or 0.15 < _sd:
                                same_layer_dist[bid] = 0.15
                    # 3. Direct short-gap crossing walls (<= 12mm; same-layer <= 8mm gets top priority)
                    for gx1, gy1, gx2, gy2, _gd_g in _gs_grp:
                        if _seg_crosses_gap(s.start_x, s.start_y, s.end_x, s.end_y,
                                            gx1, gy1, gx2, gy2):
                            if _gd_g <= 8.0 and s.layer in _grp_same_layers:
                                direct_wall_ids.add(bid)
                                prev_d = blocker_dist.get(bid)
                                if prev_d is None or 0.15 < prev_d:
                                    blocker_dist[bid] = 0.15
                                _sd = same_layer_dist.get(bid)
                                if _sd is None or 0.15 < _sd:
                                    same_layer_dist[bid] = 0.15
                            else:
                                _cg_d = _eff_search_rad
                                prev_d = blocker_dist.get(bid)
                                if prev_d is None or _cg_d < prev_d:
                                    blocker_dist[bid] = _cg_d
                if _scan_expired:
                    break
                for v in pcb_data.vias:
                    if _brip_expired():
                        _scan_expired = True
                        break
                    bid = v.net_id
                    if bid == 0 or bid == net_id or bid in protected_nets:
                        continue
                    if is_immutable_copper(v):
                        continue
                    _vr = 0.5 * (getattr(v, 'size', 0.3) or 0.3)
                    _vdr = 0.5 * (getattr(v, 'drill', 0.15) or 0.15)
                    for _pi, (_ip, _plys, _prad, _is_smd) in enumerate(_pad_meta):
                        _dv = math.hypot(v.x - _ip.global_x, v.y - _ip.global_y)
                        if len(_copper_layers_brip) <= 2 and _dv <= _eff_max_rad + _prad:
                            _d_e = max(0.0, _dv - _prad - _vr)
                            prev_d = blocker_dist.get(bid)
                            if prev_d is None or _d_e < prev_d:
                                blocker_dist[bid] = _d_e
                        if _is_smd:
                            _vclr_v = _admissible_clr(net_id, bid, kind='stack')
                            if (_dv < _nv_sz_s * 0.5 + _vr + _vclr_v + 0.002
                                    or _dv < _nv_dr_s * 0.5 + _vdr + _h2h_brip + 0.002):
                                _vfp_per_pad[_pi].add(bid)
                    for ax, ay in _ap_grp:
                        d = math.hypot(v.x - ax, v.y - ay)
                        if d <= _eff_max_rad:
                            prev_d = blocker_dist.get(bid)
                            if prev_d is None or d < prev_d:
                                blocker_dist[bid] = d

                if _scan_expired:
                    break
                _slice_ok = {}
                for bid in blocker_dist:
                    if _brip_expired():
                        _scan_expired = True
                        break
                    _slice_ok[bid] = (_collect_rip_slice(bid, _ap_grp, stranded_net_id=net_id) is not None)
                if _scan_expired:
                    break
                ranked_g = [
                    bid for bid, _d in sorted(
                        blocker_dist.items(),
                        key=lambda kv: (
                            0 if kv[0] in direct_wall_ids else 1,
                            0 if same_layer_dist.get(kv[0], 1e9) <= _eff_search_rad else 1,
                            0 if kv[1] <= _eff_search_rad else 1,
                            0 if (kv[0] in _p3_hint_ids and kv[1] <= _eff_search_rad) else 1,
                            round(min(kv[1], same_layer_dist.get(kv[0], 1e9)), 3),
                            len(pcb_data.pads_by_net.get(kv[0], [])),
                            kv[0],
                        ))
                    if _slice_ok.get(bid)
                ]
                ranked_all = [
                    bid for bid, _d in sorted(
                        blocker_dist.items(),
                        key=lambda kv: (
                            0 if kv[1] <= _eff_search_rad else 1,
                            0 if (kv[0] in _p3_hint_ids and kv[1] <= _eff_search_rad) else 1,
                            round(kv[1], 3),
                            len(pcb_data.pads_by_net.get(kv[0], [])),
                            kv[0],
                        ))
                    if _slice_ok.get(bid)
                ]
                if not ranked_g:
                    continue
                _multi_isl = len(_island_anchors) > 1
                _n_singles = 2 if _multi_isl else (3 if _bf_fast else 6)
                _merged_top = []
                _mg_lim = max(_n_singles, 4)
                if len(_copper_layers_brip) <= 2:
                    for _ci in range(_mg_lim):
                        if _ci < len(ranked_g) and ranked_g[_ci] not in _merged_top:
                            _merged_top.append(ranked_g[_ci])
                        if _ci < len(ranked_all) and ranked_all[_ci] not in _merged_top:
                            _merged_top.append(ranked_all[_ci])
                else:
                    for _cand_b in ranked_all[:_mg_lim] + ranked_g[:_mg_lim]:
                        if _cand_b not in _merged_top:
                            _merged_top.append(_cand_b)
                _singles = _merged_top[:_n_singles]
                # (prio, rip_ids, local_mode, trial_ap)
                _grp_sets = []
                for b in _singles:
                    _grp_sets.append((1.0, [b], False, _ap_grp))

                # Exact via-in-pad footprint blocker sets (1..min(3, max_rip_up_count)):
                # anchor every _vfp_s trial at the EXACT triggering pad (_vp_obj) so
                # local slices and Phase A target the exact blocked via site.
                _max_vfp = min(3, max(1, int(getattr(config, 'max_rip_up_count', 0) or 0)))
                if _max_vfp >= 1:
                    for _pi_v, _vfp_s in enumerate(_vfp_per_pad):
                        if 1 <= len(_vfp_s) <= _max_vfp:
                            _vfp_list = sorted(_vfp_s)
                            _vp_obj = _pad_meta[_pi_v][0] if _pi_v < len(_pad_meta) else None
                            if _vp_obj is not None:
                                _vpx, _vpy = _vp_obj.global_x, _vp_obj.global_y
                                _vfp_ap = [(_vpx, _vpy)] + [
                                    pt for pt in _ap_grp
                                    if math.hypot(pt[0] - _vpx, pt[1] - _vpy) > 0.05
                                ]
                            else:
                                _vfp_ap = _ap_grp
                            if all(_collect_rip_slice(b, _vfp_ap, stranded_net_id=net_id) is not None
                                   for b in _vfp_list):
                                _any_loc = any(
                                    _collect_rip_slice(b, _vfp_ap, local_only=True, stranded_net_id=net_id) is not None
                                    for b in _vfp_list
                                )
                                if len(_vfp_list) >= 2 or _any_loc:
                                    _vp_compact = (
                                        _vp_obj is not None
                                        and max(getattr(_vp_obj, 'size_x', 0.0) or 0.0,
                                                getattr(_vp_obj, 'size_y', 0.0) or 0.0) <= 0.50
                                    )
                                    _vp_prio = (
                                        0.9 if (len(_vfp_list) == 1 and _vp_compact)
                                        else (1.05 if len(_vfp_list) == 1 else 1.5)
                                    )
                                    _grp_sets.append((_vp_prio, _vfp_list, _any_loc, _vfp_ap))
                                    if _any_loc:
                                        # Also schedule whole-net fallback if local slice fails
                                        _fb_prio = 1.55 if len(_vfp_list) >= 2 else 1.1
                                        _grp_sets.append((_fb_prio, _vfp_list, False, _vfp_ap))

                if config.max_rip_up_count >= 2:
                    _top_p = _merged_top[:3] if (_bf_fast or _multi_isl) else _merged_top[:5]
                    for i in range(len(_top_p)):
                        for j in range(i + 1, len(_top_p)):
                            _grp_sets.append((2.0, [_top_p[i], _top_p[j]], False, _ap_grp))
                    if not _bf_fast and config.max_rip_up_count >= 3 and len(stranded) <= 6 and len(_merged_top) >= 3:
                        top_t = _merged_top[:3] if _multi_isl else _merged_top[:4]
                        for i in range(len(top_t)):
                            for j in range(i + 1, len(top_t)):
                                for k in range(j + 1, len(top_t)):
                                    _grp_sets.append((3.0, [top_t[i], top_t[j], top_t[k]], False, _ap_grp))
                for _prio_t, _rs_t, _loc_t, _tr_ap in _grp_sets:
                    _tk = (tuple(sorted(_rs_t)), bool(_loc_t), round(_tr_ap[0][0], 2), round(_tr_ap[0][1], 2))
                    if _tk not in _seen_trial_keys:
                        _seen_trial_keys.add(_tk)
                        _trial_entries.append((_prio_t, _rs_t, _tr_ap, _loc_t))

            if not _trial_entries:
                _next_queue.append((net_name, net_id, num_now, comp_pads))
                continue
            base_s_groups = _pad_groups(comp_pads)

            # Order singles -> exact via-footprint sets -> pairs -> triples across islands
            _trial_entries.sort(key=lambda item: item[0])
            net_start = time.monotonic()
            _eff_net_budget = (
                max(2.0, min(3.5, _soft_budget_s * 0.65 / max(len(_round_queue), 1)))
                if _bf_fast else (
                    min(_soft_budget_s, max(per_net_budget_s, 14.0))
                    if len(_round_queue) == 1 else min(per_net_budget_s, _soft_budget_s * 0.6)
                )
            )
            _trial_mono_dl = min(net_start + _eff_net_budget, pass_start + _soft_budget_s)
            _still_open_ids = {
                _qnid for _, _qnid, _, _ in _round_queue
                if _qnid != net_id and _qnid not in _ever_recovered_ids
            }
            # Hoisted per-net third-net pour baseline cache (invalidated only on commit):
            # avoids rebuilding ZoneFillModel from scratch for snap_segs/snap_vias on
            # every single candidate trial (Audit 11A / coldfire_4L).
            _hoisted_bv_p = None
            _hoisted_zm_ok = {}
            _hoisted_third_info = {}
            _seen_compact_keys = set()
            _seen_cascade_pairs = {
                tuple(sorted(_r)) for _, _r, _, _ in _trial_entries if len(_r) == 2
            }
            _b1_cascaded = set()
            _cascade_added = 0
            committed = False
            _pending_trials = [(_p, _r, _a, _l, (), (), 0, 0) for _p, _r, _a, _l in _trial_entries]
            _t_idx = 0
            while _t_idx < len(_pending_trials):
                _prio_t, rip_ids, anchor_pts, _use_local_slice, _avoid_a_lyrs, _avoid_b_lyrs, _retry_d, _compact_geom = _pending_trials[_t_idx]
                _t_idx += 1
                if cancel_check and cancel_check():
                    break
                _rem_tr_s = _trial_mono_dl - time.monotonic()
                _rec_tr_s = _reconcile_remaining_s()
                if _rec_tr_s is not None:
                    _rem_tr_s = min(_rem_tr_s, _rec_tr_s)
                if _rem_tr_s <= 0.0:
                    break
                trial_deadline = time.time() + _rem_tr_s
                rip_slices = {}
                base_b_nums = {}
                base_b_groups = {}
                base_b_padless = {}
                valid_set = True
                for bid in rip_ids:
                    sl = (_collect_rip_slice(bid, anchor_pts, local_only=True, stranded_net_id=net_id)
                          if _use_local_slice else None)
                    if sl is None:
                        sl = _collect_rip_slice(bid, anchor_pts, stranded_net_id=net_id)
                    if sl is None:
                        valid_set = False
                        break
                    rip_slices[bid] = sl
                    b_num0, _b_pts0, b_cpads0 = _net_component_info(pcb_data, bid)
                    base_b_nums[bid] = b_num0
                    base_b_groups[bid] = _pad_groups(b_cpads0)
                    base_b_padless[bid] = _padless_copper_ids(pcb_data, bid)
                if not valid_set:
                    continue

                orig_segs_ref = pcb_data.segments
                orig_vias_ref = pcb_data.vias
                snap_segs = list(orig_segs_ref)
                snap_vias = list(orig_vias_ref)
                _had_uvs = hasattr(pcb_data, '_unblock_via_sizes')
                _snap_uvs = (
                    dict(pcb_data._unblock_via_sizes)
                    if _had_uvs and pcb_data._unblock_via_sizes is not None else None
                )
                _had_vuf = hasattr(pcb_data, '_via_unblock_failed')
                _snap_vuf = (
                    set(pcb_data._via_unblock_failed)
                    if _had_vuf and pcb_data._via_unblock_failed is not None else None
                )
                _had_vub = hasattr(pcb_data, '_via_unblock_blame')
                _snap_vub = (
                    {
                        k: (set(v) if isinstance(v, set) else list(v) if isinstance(v, list)
                            else dict(v) if isinstance(v, dict) else v)
                        for k, v in pcb_data._via_unblock_blame.items()
                    }
                    if _had_vub and pcb_data._via_unblock_blame is not None else None
                )
                all_rip_s = set().union(*(sl[0] for sl in rip_slices.values()))
                all_rip_v = set().union(*(sl[1] for sl in rip_slices.values()))
                # Wave 11A: for an unconnected 2-pad net (num_now == 2 -> 0 pad pairs
                # connected), dead stub copper (e.g. wiggleport MOD7_PIN6 22-seg loop
                # or FIFO_DATA7 1-seg stub) connects nothing and can self-block escape.
                # Clear mutable dead stubs during the trial (restored on rollback).
                _s_dead_s = set()
                _s_dead_v = set()
                _s_dead_has_pe = False
                if len(_all_net_pads) == 2 and num_now == 2:
                    _s_res_cur = routed_results.get(net_id)
                    _s_owned_s = set()
                    _s_owned_v = set()
                    if _s_res_cur is not None and not _s_res_cur.get('is_existing_route'):
                        _s_owned_s.update(id(s) for s in (_s_res_cur.get('new_segments') or ()))
                        _s_owned_v.update(id(v) for v in (_s_res_cur.get('new_vias') or ()))
                    for _er_s in state.results:
                        if _er_s.get('is_existing_route'):
                            continue
                        if _er_s.get('net_id') == net_id or (_s_res_cur is not None and _er_s.get('extends') is _s_res_cur):
                            _s_owned_s.update(id(s) for s in (_er_s.get('new_segments') or ()))
                            _s_owned_v.update(id(v) for v in (_er_s.get('new_vias') or ()))
                    _s_keep_in = bool(getattr(config, '_keep_input_copper', False))
                    _s_can_pe = (not _s_keep_in) and (
                        (net_id in preexisting_ok)
                        or _s_res_cur is None
                        or not _s_res_cur.get('is_existing_route')
                    )
                    _cand_ds = []
                    _cand_dv = []
                    for _ds in snap_segs:
                        if (_ds.net_id == net_id and not is_immutable_copper(_ds)
                                and not getattr(_ds, 'graphic', False)
                                and (_s_can_pe or id(_ds) in _s_owned_s)):
                            _cand_ds.append(_ds)
                    for _dv in snap_vias:
                        if (_dv.net_id == net_id and not is_immutable_copper(_dv)
                                and (_s_can_pe or id(_dv) in _s_owned_v)):
                            _cand_dv.append(_dv)
                    if _cand_ds or _cand_dv:
                        _tot_dlen = sum(
                            math.hypot(_ds.end_x - _ds.start_x, _ds.end_y - _ds.start_y)
                            for _ds in _cand_ds
                        )
                        _max_dpad = 0.0
                        for _ds in _cand_ds:
                            for _dx, _dy in ((_ds.start_x, _ds.start_y), (_ds.end_x, _ds.end_y)):
                                _dp = min(math.hypot(_dx - _p.global_x, _dy - _p.global_y) for _p in _all_net_pads)
                                if _dp > _max_dpad:
                                    _max_dpad = _dp
                        for _dv in _cand_dv:
                            _dp = min(math.hypot(_dv.x - _p.global_x, _dv.y - _p.global_y) for _p in _all_net_pads)
                            if _dp > _max_dpad:
                                _max_dpad = _dp
                        # Only clear pad-local dead stubs/tangles (made no real escape
                        # progress beyond 1.5mm from pads and <=3.0mm total length).
                        # Longer partial routes (e.g. an already-escaped QFP fanout)
                        # stay intact so blocker-rip bridges from their tip.
                        if _max_dpad <= 1.5 and _tot_dlen <= 3.0:
                            _s_dead_s = {id(_ds) for _ds in _cand_ds}
                            _s_dead_v = {id(_dv) for _dv in _cand_dv}
                            _s_dead_has_pe = (
                                any(id(_ds) not in _s_owned_s for _ds in _cand_ds)
                                or any(id(_dv) not in _s_owned_v for _dv in _cand_dv)
                            )
                _strip_s_all = all_rip_s | _s_dead_s
                _strip_v_all = all_rip_v | _s_dead_v
                ripped_segs = [s for s in snap_segs if id(s) in _strip_s_all]
                ripped_vias = [v for v in snap_vias if id(v) in _strip_v_all]

                import fab_tiers as _ft_brip
                import clearance_ledger as _cl_brip
                _snap_ft_lens = {k: len(rows) for k, rows in _ft_brip._LEDGER.items()}
                _snap_cl_min = _cl_brip._min_clearance
                _snap_bi_min = getattr(getattr(pcb_data, 'board_info', None), 'min_clearance_used', None)
                _rt_brip = getattr(pcb_data, '_route_trace', None)
                _snap_rt_ev_len = len(_rt_brip.events) if _rt_brip is not None else 0
                _snap_rt_seq = getattr(_rt_brip, '_seq', 0) if _rt_brip is not None else 0
                _trial_expired = False

                trial_committed = False
                try:
                    orig_segs_ref[:] = [s for s in snap_segs if id(s) not in _strip_s_all]
                    orig_vias_ref[:] = [v for v in snap_vias if id(v) not in _strip_v_all]
                    pcb_data.segments = orig_segs_ref
                    pcb_data.vias = orig_vias_ref
                    # Clear non-epoch-keyed via-in-pad failure cache for the
                    # stranded net and ripped blockers so newly unblocked pads
                    # are actually retried after ripping their blockers.
                    _touched_vuf = {net_id} | set(rip_ids)
                    if _snap_vuf:
                        pcb_data._via_unblock_failed = {
                            k for k in _snap_vuf
                            if (k[0] if isinstance(k, tuple) else k) not in _touched_vuf
                        }
                    if _snap_vub:
                        pcb_data._via_unblock_blame = {
                            k: (set(v) if isinstance(v, set) else list(v) if isinstance(v, list)
                                else dict(v) if isinstance(v, dict) else v)
                            for k, v in _snap_vub.items()
                            if (k[0] if isinstance(k, tuple) else k) not in _touched_vuf
                        }
                    _invalidate_pcb_copper_caches(pcb_data)
                    bump_copper_epoch(pcb_data)

                    # Phase A: rescue the stranded net (full connect for 2-part nets;
                    # strict component reduction permitted for >2-part multipoint nets).
                    # Pass pending_pad_nets=set(rip_ids) so Phase A avoids routing
                    # directly over ripped blockers' bare SMD/BGA pads.
                    _pref_a = anchor_pts[0] if anchor_pts else None
                    # When targeting a single island of a multi-island net (num_now > 2),
                    # stop Phase A as soon as THIS island joins (max_edges=1) so we do not
                    # waste trial budget failing on other islands whose blockers are still up!
                    _target_isl_grp = None
                    if num_now > 2 and _pref_a is not None:
                        _best_gd = 1e9
                        for _cid_t, _plist_t in comp_pads.items():
                            for _pt_t in _plist_t:
                                _dt = math.hypot(_pt_t.global_x - _pref_a[0], _pt_t.global_y - _pref_a[1])
                                if _dt < _best_gd:
                                    _best_gd = _dt
                                    _target_isl_grp = frozenset(
                                        (_p.component_ref, _p.pad_number,
                                         round(_p.global_x, 4), round(_p.global_y, 4))
                                        for _p in _plist_t
                                    )
                    def _cfg_forbid_layers(forbid_lyrs):
                        if not forbid_lyrs:
                            return config
                        from dataclasses import replace as _brip_cfg_replace
                        _base_lc = list(getattr(config, 'layer_costs', None) or [])
                        _cfg_lyrs = list(getattr(config, 'layers', None) or _copper_layers_brip)
                        _new_lc = [
                            (-1.0 if lyr in forbid_lyrs else (_base_lc[li] if li < len(_base_lc) else 1.0))
                            for li, lyr in enumerate(_cfg_lyrs)
                        ]
                        _cur_ceil = int(getattr(config, 'dynamic_iter_ceiling', 0) or 0)
                        _retry_iters = max(int(getattr(config, 'max_iterations', 300000) or 300000), 600000)
                        _retry_ceil = _cur_ceil if _cur_ceil > 0 else _retry_iters
                        return _brip_cfg_replace(
                            config, layer_costs=_new_lc,
                            max_iterations=min(_retry_iters, _retry_ceil),
                            dynamic_iter_ceiling=_retry_ceil,
                        )
                    _pre_a_sids = {id(s) for s in pcb_data.segments}
                    _pre_a_vids = {id(v) for v in pcb_data.vias}
                    def _cfg_compact_brip(_base_c, _target_nid, via_cost_floor=None):
                        _vc_cur = int(getattr(_base_c, "via_cost", 50) or 50)
                        _vc_eff = max(_vc_cur, int(via_cost_floor)) if via_cost_floor else _vc_cur
                        if not _brip_can_narrow:
                            if _vc_eff == _vc_cur:
                                return _base_c
                            from dataclasses import replace as _c_rep
                            return _c_rep(_base_c, via_cost=_vc_eff)
                        from dataclasses import replace as _c_rep
                        from fab_tiers import escalation_rungs as _c_erungs
                        _req_vd_c, _req_vdr_c = _admissible_via_for_net(_target_nid)
                        _req_tw_c = max(
                            _binding_size_floors(_target_nid, layer=_l_c)[0]
                            for _l_c in (_copper_layers_brip or [None])
                        )
                        _nom_vd_c, _nom_vdr_c = (
                            _base_c.net_via(_target_nid) if hasattr(_base_c, 'net_via')
                            else (float(getattr(_base_c, 'via_size', 0.45) or 0.45),
                                  float(getattr(_base_c, 'via_drill', 0.20) or 0.20))
                        )
                        _nom_vd_c = float(_nom_vd_c or getattr(_base_c, 'via_size', 0.45) or 0.45)
                        _nom_vdr_c = float(_nom_vdr_c or getattr(_base_c, 'via_drill', 0.20) or 0.20)
                        _is_pwr_c = _target_nid in (getattr(_base_c, 'power_net_widths', None) or {})
                        _rf_m = dict(_base_c.rule_floors(_target_nid) if hasattr(_base_c, 'rule_floors') else {})
                        for _l_rf in (_copper_layers_brip or ()):
                            _rfl = _base_c.rule_floors(_target_nid, layer=_l_rf) if hasattr(_base_c, 'rule_floors') else {}
                            for _rk, _rv in (_rfl or {}).items():
                                if _rv is not None and float(_rv) > float(_rf_m.get(_rk, 0.0) or 0.0):
                                    _rf_m[_rk] = float(_rv)
                        _rf_m['via_diameter'] = max(float(_rf_m.get('via_diameter', 0.0) or 0.0), _req_vd_c)
                        _rf_m['via_drill'] = max(float(_rf_m.get('via_drill', 0.0) or 0.0), _req_vdr_c)
                        _rf_m['track_width'] = max(float(_rf_m.get('track_width', 0.0) or 0.0), _req_tw_c)
                        _elad = _c_erungs(len(_copper_layers_brip), extra_floors=_rf_m)
                        if _is_pwr_c:
                            _cv_d, _cv_dr = _nom_vd_c, _nom_vdr_c
                        else:
                            _cv_d = max(_req_vd_c, _nom_vd_c)
                            _cv_dr = max(_req_vdr_c, _nom_vdr_c)
                            if _elad:
                                _cand_d = max(float(_elad[-1]['via_diameter']), _req_vd_c)
                                _cand_dr = max(float(_elad[-1]['via_drill']), _req_vdr_c)
                                if _cand_d < _cv_d - 1e-6:
                                    _cv_d = _cand_d
                                    _cv_dr = max(_req_vdr_c, min(_cand_dr, _cv_dr))
                        _nom_tw_c = max(
                            _base_c.get_net_track_width(_target_nid, _l_c)
                            for _l_c in (_copper_layers_brip or ['F.Cu'])
                        )
                        _ctw = max(
                            _req_tw_c,
                            min(
                                _nom_tw_c,
                                max(
                                    float(_fab_track_brip or _nom_tw_c),
                                    float(_brip_fab_min.get('track_width', _nom_tw_c) or _nom_tw_c),
                                ),
                            ),
                        )
                        _nvs_c = dict(getattr(_base_c, 'net_via_sizes', None) or {})
                        if not _is_pwr_c:
                            _nvs_c[_target_nid] = (_cv_d, _cv_dr)
                        _ntw_c = dict(getattr(_base_c, 'net_track_widths', None) or {})
                        if not _is_pwr_c:
                            _ntw_c[_target_nid] = _ctw
                        return _c_rep(
                            _base_c,
                            via_size=(
                                float(getattr(_base_c, 'via_size', _cv_d) or _cv_d)
                                if _is_pwr_c
                                else max(_req_vd_c, min(float(getattr(_base_c, 'via_size', _cv_d) or _cv_d), _cv_d))
                            ),
                            via_drill=(
                                float(getattr(_base_c, 'via_drill', _cv_dr) or _cv_dr)
                                if _is_pwr_c
                                else max(_req_vdr_c, min(float(getattr(_base_c, 'via_drill', _cv_dr) or _cv_dr), _cv_dr))
                            ),
                            track_width=(
                                float(getattr(_base_c, 'track_width', _ctw) or _ctw)
                                if _is_pwr_c
                                else max(_req_tw_c, min(float(getattr(_base_c, 'track_width', _ctw) or _ctw), _ctw))
                            ),
                            via_cost=_vc_eff,
                            net_via_sizes=_nvs_c,
                            net_track_widths=_ntw_c,
                        )

                    _phase_a_cfg = _cfg_forbid_layers(_avoid_a_lyrs)
                    _phase_b_cfg = _cfg_forbid_layers(_avoid_b_lyrs)
                    _brip_vc_floor = 50 if _compact_geom == 2 else None
                    if _compact_geom:
                        _phase_a_cfg = _cfg_compact_brip(_phase_a_cfg, net_id, via_cost_floor=_brip_vc_floor)
                    _phase_a_max = 1 if num_now > 2 else None
                    _fb_ok_brip = (len(_round_queue) <= 3 and (_compact_geom or len(rip_ids) == 1))
                    _rcn_kw_a = {'allow_full_board_fallback': _fb_ok_brip}
                    if _avoid_a_lyrs or (_compact_geom and len(_copper_layers_brip) <= 2):
                        _rcn_kw_a['iter_cap'] = 600_000
                    s_edges, s_cfgs, s_num = _rescue_connect_net(
                        pcb_data, net_id, _phase_a_cfg, net_clearances,
                        max_edges=_phase_a_max,
                        cancel_check=cancel_check, deadline=trial_deadline,
                        pending_pad_nets=(set(rip_ids) | _still_open_ids),
                        preferred_anchor=_pref_a, **_rcn_kw_a)
                    _s_num_a, _, _s_cp_a = _net_component_info(pcb_data, net_id)
                    _s_grps_a = _pad_groups(_s_cp_a)
                    _s_improved = (
                        ((_s_num_a <= 1) if num_now <= 2 else (_s_num_a < num_now))
                        and _groups_preserved(base_s_groups, _s_grps_a)
                    )
                    if _s_improved and _target_isl_grp is not None:
                        _isl_merged = any(
                            _target_isl_grp.issubset(_g) and len(_g) > len(_target_isl_grp)
                            for _g in _s_grps_a
                        )
                        if not _isl_merged:
                            _s_improved = False
                    if not _s_improved or not s_edges:
                        continue
                    _after_a_segs = list(pcb_data.segments)
                    _after_a_vias = list(pcb_data.vias)

                    # Phase B: rescue-reroute every ripped blocker (requiring BOTH no
                    # component count increase AND zero split of previously connected pad groups)
                    b_outcomes = {}
                    all_b_ok = True
                    _failed_b_id = None
                    for _bi, bid in enumerate(rip_ids):
                        _rem_b = (set(rip_ids[_bi + 1:]) | _still_open_ids) - {bid}
                        _rcn_kw_b = {'allow_full_board_fallback': _fb_ok_brip}
                        if _avoid_b_lyrs or (_compact_geom and len(_copper_layers_brip) <= 2):
                            _rcn_kw_b['iter_cap'] = 600_000
                        _pb_cfg_i = _cfg_compact_brip(_phase_b_cfg, bid, via_cost_floor=_brip_vc_floor) if _compact_geom else _phase_b_cfg
                        b_edges, b_cfgs, b_num = _rescue_connect_net(
                            pcb_data, bid, _pb_cfg_i, net_clearances,
                            cancel_check=cancel_check, deadline=trial_deadline,
                            pending_pad_nets=_rem_b or None,
                            parts_goal=base_b_nums[bid], **_rcn_kw_b)
                        _bn_now, _, _bcp_now = _net_component_info(pcb_data, bid)
                        _cur_ps_b, _cur_pv_b = _padless_copper_ids(pcb_data, bid)
                        if (_bn_now > base_b_nums[bid]
                                or not _groups_preserved(base_b_groups[bid], _pad_groups(_bcp_now))
                                or not _cur_ps_b.issubset(base_b_padless[bid][0])
                                or not _cur_pv_b.issubset(base_b_padless[bid][1])):
                            all_b_ok = False
                            _failed_b_id = bid
                            break
                        b_outcomes[bid] = (b_edges, b_cfgs)

                    # Wave 11A: when Phase A succeeded but Phase B failed:
                    # (1) Retry this exact trial ONCE with compact admissible geometry if
                    #     Phase A used a fat via/track or high 2L via_cost that starved Phase B.
                    # (2) For a 1-blocker trial [B1], enqueue Phase-B-guided cascade pairs
                    #     [B1, B2] from B1's own closest rippable neighbor pads (shove-and-rip).
                    if not all_b_ok and not _trial_expired and not _brip_expired() and time.monotonic() < _trial_mono_dl:
                        _ins_b = _t_idx
                        _low_vc_a = int(getattr(_phase_a_cfg, "via_cost", 50) or 50) < 50
                        if not _compact_geom and _brip_can_narrow and (len(_round_queue) <= 4 or len(_copper_layers_brip) <= 2):
                            _ckey = (tuple(sorted(rip_ids)), bool(_use_local_slice), _avoid_a_lyrs, _avoid_b_lyrs, 1)
                            if _ckey not in _seen_compact_keys:
                                _cmp_a_cfg = _cfg_compact_brip(_phase_a_cfg, net_id)
                                _a_new_v = [v for r in s_edges for v in (r.get('new_vias') or ())]
                                _a_new_s = [s for r in s_edges for s in (r.get('new_segments') or ())]
                                _cmp_a_vd = (
                                    _cmp_a_cfg.net_via(net_id)[0]
                                    if hasattr(_cmp_a_cfg, 'net_via')
                                    else (_cmp_a_cfg.via_size or 0.0)
                                )
                                _cmp_a_tw = _cmp_a_cfg.get_net_track_width(net_id, _copper_layers_brip[0])
                                _can_shrink = (
                                    any((v.size or 0.0) > (_cmp_a_vd or 0.0) + 1e-6 for v in _a_new_v)
                                    or any((s.width or 0.0) > (_cmp_a_tw or 0.0) + 1e-6 for s in _a_new_s)
                                )
                                if _can_shrink:
                                    _seen_compact_keys.add(_ckey)
                                    _pending_trials.insert(
                                        _ins_b,
                                        (_prio_t, rip_ids, anchor_pts, _use_local_slice,
                                         _avoid_a_lyrs, _avoid_b_lyrs, _retry_d, 1)
                                    )
                                    _ins_b += 1
                        if _compact_geom != 2 and _low_vc_a and len(_round_queue) <= 2:
                            _a_new_v2 = [v for r in s_edges for v in (r.get('new_vias') or ())]
                            if len(_a_new_v2) >= 2:
                                _ckey2 = (tuple(sorted(rip_ids)), bool(_use_local_slice), _avoid_a_lyrs, _avoid_b_lyrs, 2)
                                if _ckey2 not in _seen_compact_keys:
                                    _seen_compact_keys.add(_ckey2)
                                    _pending_trials.insert(
                                        _ins_b,
                                        (_prio_t, rip_ids, anchor_pts, _use_local_slice,
                                         _avoid_a_lyrs, _avoid_b_lyrs, _retry_d, 2)
                                    )
                                    _ins_b += 1
                        if (len(rip_ids) == 1 and _failed_b_id is not None
                                and rip_ids[0] not in _b1_cascaded
                                and config.max_rip_up_count >= 2
                                and len(stranded) <= 6 and _cascade_added < 12):
                            _b1 = rip_ids[0]
                            _b1_cascaded.add(_b1)
                            _b1_pads = pcb_data.pads_by_net.get(_b1, ())
                            if 2 <= len(_b1_pads) <= 4:
                                _b1_plyrs = [
                                    (_bp1, set(_brip_expand_layers(getattr(_bp1, 'layers', None) or (), _copper_layers_brip)))
                                    for _bp1 in _b1_pads
                                ]
                                _b1_refs = {getattr(_bp1, 'component_ref', None) for _bp1 in _b1_pads} - {None}
                                _b2_dist = {}
                                _b2_same_l = set()
                                for _sp in snap_segs:
                                    _b2 = _sp.net_id
                                    if _b2 in (0, net_id, _b1) or _b2 in protected_nets:
                                        continue
                                    if getattr(_sp, 'graphic', False) or is_immutable_copper(_sp):
                                        continue
                                    if len(pcb_data.pads_by_net.get(_b2, ())) > 4:
                                        continue
                                    for _bp1, _bp1_l in _b1_plyrs:
                                        _d12 = point_to_segment_distance(
                                            _bp1.global_x, _bp1.global_y,
                                            _sp.start_x, _sp.start_y, _sp.end_x, _sp.end_y)
                                        if _d12 <= 2.6:
                                            _pd2 = _b2_dist.get(_b2)
                                            if _pd2 is None or _d12 < _pd2:
                                                _b2_dist[_b2] = _d12
                                            if _sp.layer in _bp1_l:
                                                _b2_same_l.add(_b2)
                                def _b2_rank(_kv):
                                    _bnid, _bd = _kv
                                    _b2_refs = {getattr(_p2, 'component_ref', None) for _p2 in pcb_data.pads_by_net.get(_bnid, ())} - {None}
                                    _shared_fp = len(_b1_refs & _b2_refs)
                                    return (
                                        0 if (_shared_fp >= 2 and _bd <= 1.8) else 1,
                                        0 if _bnid in _b2_same_l else 1,
                                        round(_bd, 3),
                                        _bnid,
                                    )
                                _b2_added_here = 0
                                for _b2, _ in sorted(_b2_dist.items(), key=_b2_rank):
                                    _pair_k = tuple(sorted((_b1, _b2)))
                                    if _pair_k in _seen_cascade_pairs:
                                        continue
                                    if _collect_rip_slice(_b2, anchor_pts, stranded_net_id=net_id) is None:
                                        continue
                                    _seen_cascade_pairs.add(_pair_k)
                                    _pending_trials.insert(
                                        _ins_b,
                                        (1.6, [_b1, _b2], anchor_pts, False,
                                         (), (), 0, 1 if _brip_can_narrow else 0)
                                    )
                                    _ins_b += 1
                                    _cascade_added += 1
                                    _b2_added_here += 1
                                    if _b2_added_here >= 3 or _cascade_added >= 12:
                                        break

                    # Phase C: re-verify stranded net (count + group custody) AND all blockers + floors + 0 new DRC + pours
                    if all_b_ok:
                        _s_ver, _, _s_ver_cp = _net_component_info(pcb_data, net_id)
                        _s_ver_grps = _pad_groups(_s_ver_cp)
                        if (((_s_ver > 1) if num_now <= 2 else (_s_ver >= num_now))
                                or not _groups_preserved(base_s_groups, _s_ver_grps)):
                            all_b_ok = False
                        elif _target_isl_grp is not None:
                            if not any(_target_isl_grp.issubset(_g) and len(_g) > len(_target_isl_grp)
                                       for _g in _s_ver_grps):
                                all_b_ok = False
                        for bid in rip_ids:
                            _bv_num, _, _bv_cpads = _net_component_info(pcb_data, bid)
                            _cur_ps_c, _cur_pv_c = _padless_copper_ids(pcb_data, bid)
                            if (_bv_num > base_b_nums[bid]
                                    or not _groups_preserved(base_b_groups[bid], _pad_groups(_bv_cpads))
                                    or not _cur_ps_c.issubset(base_b_padless[bid][0])
                                    or not _cur_pv_c.issubset(base_b_padless[bid][1])):
                                all_b_ok = False
                                break
                    if all_b_ok:
                        touched_items = []
                        for r_edge, uc in zip(s_edges, s_cfgs):
                            uclr = uc.clearance if uc is not None else config.clearance
                            touched_items.append((net_id, r_edge.get('new_segments') or [],
                                                  r_edge.get('new_vias') or [], uclr))
                        for bid in rip_ids:
                            b_edges, b_cfgs = b_outcomes[bid]
                            for r_edge, uc in zip(b_edges, b_cfgs):
                                uclr = uc.clearance if uc is not None else config.clearance
                                touched_items.append((bid, r_edge.get('new_segments') or [],
                                                      r_edge.get('new_vias') or [], uclr))
                        # Fail-closed binding track/via floor check (fab_floor_min + rule_floors + .kicad_dru + board_info)
                        for _tid_fl, _tsegs_fl, _tvias_fl, _ in touched_items:
                            for _eseg in _tsegs_fl:
                                _req_w, _, _ = _binding_size_floors(_tid_fl, layer=_eseg.layer)
                                if _req_w > 0.0 and (_eseg.width or 0.0) + 1e-6 < _req_w:
                                    all_b_ok = False
                                    break
                            if not all_b_ok:
                                break
                            for _evia in _tvias_fl:
                                for _vlyr_c in _via_spanned_layers(_evia):
                                    _, _req_vd, _req_vdr = _binding_size_floors(_tid_fl, layer=_vlyr_c)
                                    if ((_req_vd > 0.0 and (_evia.size or 0.0) + 1e-6 < _req_vd)
                                            or (_req_vdr > 0.0 and (_evia.drill or 0.0) + 1e-6 < _req_vdr)):
                                        all_b_ok = False
                                        break
                                if not all_b_ok:
                                    break
                            if not all_b_ok:
                                break
                    if all_b_ok:
                        if not _blocker_rip_drc_ok(pcb_data, touched_items, config, net_clearances):
                            all_b_ok = False
                    if all_b_ok and getattr(pcb_data, 'zones', None):
                        from kicad_parser import pour_zones as _brip_pour_zones
                        from plane_fill_model import CopperView as _BripCopperView, get_zone_model as _brip_get_zm
                        _touched_set_p = {net_id} | set(rip_ids)
                        _third_zones = [
                            z for z in _brip_pour_zones(getattr(pcb_data, 'zones', ()))
                            if z.net_id not in _touched_set_p
                            and len(pcb_data.pads_by_net.get(z.net_id, ())) >= 2
                        ]
                        _third_poured = {z.net_id for z in _third_zones}
                        if _third_poured:
                            # Compute exact copper layers touched by this trial's ripped or
                            # added segments/vias. Any third-net pour whose zone layers are
                            # disjoint from _changed_lyrs_p has bit-identical fill to baseline.
                            _changed_lyrs_p = set()
                            for _cs_p in ripped_segs:
                                if getattr(_cs_p, 'layer', None):
                                    _changed_lyrs_p.add(_cs_p.layer)
                            for _cv_p in ripped_vias:
                                _changed_lyrs_p.update(_via_spanned_layers(_cv_p))
                            for _, _tsegs_p, _tvias_p, _ in touched_items:
                                for _cs_p in _tsegs_p:
                                    if getattr(_cs_p, 'layer', None):
                                        _changed_lyrs_p.add(_cs_p.layer)
                                for _cv_p in _tvias_p:
                                    _changed_lyrs_p.update(_via_spanned_layers(_cv_p))
                            _third_poured_active = {
                                _zp_a.net_id for _zp_a in _third_zones
                                if getattr(_zp_a, 'layer', None) in _changed_lyrs_p
                            }
                        else:
                            _third_poured_active = set()
                        if _third_poured:
                            if _hoisted_bv_p is None:
                                _hoisted_bv_p = _BripCopperView(pcb_data, snap_segs, snap_vias)
                            _bv_p = _hoisted_bv_p
                            _av_p = _BripCopperView(pcb_data, pcb_data.segments, pcb_data.vias) if _third_poured_active else None
                            _split_a_lyrs = set()
                            _split_b_lyrs = set()
                            _mv_p = None
                            _a_seg_lyrs_p = None
                            _a_via_lyrs_p = None
                            _b_seg_lyrs_p = None
                            _b_via_lyrs_p = None
                            try:
                                for _zp in _bv_p.zones:
                                    if _brip_expired() or time.monotonic() >= _trial_mono_dl:
                                        all_b_ok = False
                                        _trial_expired = True
                                        break
                                    if _zp.net_id in _third_poured:
                                        _zkey = id(_zp)
                                        if _zkey not in _hoisted_zm_ok:
                                            _zm_b = _brip_get_zm(_bv_p, _zp)
                                            _hoisted_zm_ok[_zkey] = (
                                                _zm_b is not None
                                                and not any(_zm_b.query_component(x, y) is None for x, y in _zp.polygon)
                                            )
                                        if not _hoisted_zm_ok[_zkey]:
                                            all_b_ok = False
                                            break
                                if all_b_ok and _av_p is not None:
                                    for _zp in _av_p.zones:
                                        if _brip_expired() or time.monotonic() >= _trial_mono_dl:
                                            all_b_ok = False
                                            _trial_expired = True
                                            break
                                        if _zp.net_id in _third_poured_active:
                                            _zm = _brip_get_zm(_av_p, _zp)
                                            if _zm is None or any(_zm.query_component(x, y) is None for x, y in _zp.polygon):
                                                all_b_ok = False
                                                break
                                if all_b_ok:
                                    for _pnid in sorted(_third_poured_active):
                                        if _brip_expired() or time.monotonic() >= _trial_mono_dl:
                                            all_b_ok = False
                                            _trial_expired = True
                                            break
                                        if _pnid not in _hoisted_third_info:
                                            _oc0, _, _op0 = _net_component_info(_bv_p, _pnid)
                                            _hoisted_third_info[_pnid] = (_oc0, _pad_groups(_op0))
                                        _oc_p, _og_p = _hoisted_third_info[_pnid]
                                        _nc_p, _, _np_p = _net_component_info(_av_p, _pnid)
                                        _ng_p = _pad_groups(_np_p)
                                        if _nc_p > _oc_p or not _groups_preserved(_og_p, _ng_p):
                                            all_b_ok = False
                                            _zlyrs_p = {
                                                _zp2.layer for _zp2 in _third_zones
                                                if _zp2.net_id == _pnid and getattr(_zp2, 'layer', None)
                                            }
                                            if _mv_p is None:
                                                _mv_p = _BripCopperView(pcb_data, _after_a_segs, _after_a_vias)
                                            if _a_seg_lyrs_p is None:
                                                _after_a_sids_p = {id(s) for s in _after_a_segs}
                                                _after_a_vids_p = {id(v) for v in _after_a_vias}
                                                _a_seg_lyrs_p = {
                                                    s.layer for s in _after_a_segs
                                                    if id(s) not in _pre_a_sids and getattr(s, 'layer', None)
                                                }
                                                _a_via_lyrs_p = set()
                                                for _av_v in _after_a_vias:
                                                    if id(_av_v) not in _pre_a_vids:
                                                        _a_via_lyrs_p.update(_via_spanned_layers(_av_v))
                                                _b_seg_lyrs_p = {
                                                    s.layer for s in pcb_data.segments
                                                    if id(s) not in _after_a_sids_p and getattr(s, 'layer', None)
                                                }
                                                _b_via_lyrs_p = set()
                                                for _bv_v in pcb_data.vias:
                                                    if id(_bv_v) not in _after_a_vids_p:
                                                        _b_via_lyrs_p.update(_via_spanned_layers(_bv_v))
                                            _mc_p, _, _mp_p = _net_component_info(_mv_p, _pnid)
                                            _mg_p = _pad_groups(_mp_p)
                                            _a_broke = (_mc_p > _oc_p or not _groups_preserved(_og_p, _mg_p))
                                            _b_broke = (_nc_p > _mc_p or not _groups_preserved(_mg_p, _ng_p))
                                            if _a_broke:
                                                _a_hit = (_zlyrs_p & _a_seg_lyrs_p) or (_zlyrs_p & _a_via_lyrs_p) or _zlyrs_p
                                                _split_a_lyrs.update(_a_hit)
                                            if _b_broke or not _a_broke:
                                                _b_hit = (_zlyrs_p & _b_seg_lyrs_p) or (_zlyrs_p & _b_via_lyrs_p) or _zlyrs_p
                                                _split_b_lyrs.update(_b_hit)
                            except Exception:
                                all_b_ok = False
                            if not all_b_ok and not _trial_expired and _retry_d < 2 and (_split_a_lyrs or _split_b_lyrs):
                                # Retry this exact trial forbidding ONLY the pour layer(s) actually touched
                                # by the splitting phase(s); fall back to single-layer exclusions if the
                                # combined exclusion would leave zero routable layers.
                                _cfg_lyrs_p = list(getattr(config, 'layers', None) or _copper_layers_brip)
                                _base_lc_p = list(getattr(config, 'layer_costs', None) or [])
                                _routable_p = {
                                    l for li, l in enumerate(_cfg_lyrs_p)
                                    if (li >= len(_base_lc_p) or _base_lc_p[li] >= 0)
                                }
                                _cur_a_p = set(_avoid_a_lyrs)
                                _cur_b_p = set(_avoid_b_lyrs)
                                def _phase_forbid_cands(cur_set, split_set):
                                    if not split_set or split_set.issubset(cur_set):
                                        return [cur_set]
                                    comb = cur_set | split_set
                                    if _routable_p - comb:
                                        return [comb]
                                    return [
                                        cur_set | {lyr}
                                        for lyr in sorted(split_set - cur_set)
                                        if _routable_p - (cur_set | {lyr})
                                    ]
                                _a_cands = _phase_forbid_cands(_cur_a_p, _split_a_lyrs)
                                _b_cands = _phase_forbid_cands(_cur_b_p, _split_b_lyrs)
                                _ins_pos = _t_idx
                                for _na_p in _a_cands:
                                    for _nb_p in _b_cands:
                                        if _na_p > _cur_a_p or _nb_p > _cur_b_p:
                                            _pending_trials.insert(
                                                _ins_pos,
                                                (_prio_t, rip_ids, anchor_pts, _use_local_slice,
                                                 tuple(sorted(_na_p)), tuple(sorted(_nb_p)),
                                                 _retry_d + 1, _compact_geom)
                                            )
                                            _ins_pos += 1

                    if _trial_expired:
                        break
                    if not all_b_ok:
                        continue

                    # Precompute post-commit connectivity and stage caches BEFORE
                    # mutating any persistent map, cache, or writer ledger.
                    _touched_ids = [net_id] + list(rip_ids)
                    _final_parts, _, _final_comp_pads = _net_component_info(pcb_data, net_id)
                    _blocker_final_info = {
                        bid: _net_component_info(pcb_data, bid)
                        for bid in rip_ids
                    }
                    _staged_prox = _stage_proximity_entries(
                        state, pcb_data, config, _touched_ids)
                    _noc_r21 = getattr(state, 'net_obstacles_cache', None)
                    _bme_r21 = getattr(state, '_base_map_exclusions', None)
                    _s_had_copper = any(
                        s.net_id == net_id for s in snap_segs
                    ) or any(
                        v.net_id == net_id for v in snap_vias
                    )
                    _check_uncached_ids = _touched_ids if _s_had_copper else list(rip_ids)
                    _has_uncached_donor = (
                        getattr(state, 'working_obstacles', None) is not None
                        and (
                            (_bme_r21 is not None and any(_tid not in _bme_r21 for _tid in _touched_ids))
                            or (isinstance(_noc_r21, dict) and any(_tid not in _noc_r21 for _tid in _check_uncached_ids))
                        )
                    )
                    # Snapshot all mutable writer/bookkeeping objects BEFORE any
                    # persistent mutation (including working_obstacles) so a
                    # BaseException at any point rolls back board, map, and writer.
                    _saved_results = list(state.results)
                    _saved_remaining = (
                        list(state.remaining_net_ids)
                        if getattr(state, 'remaining_net_ids', None) is not None else None
                    )
                    _saved_routed = (
                        list(state.routed_net_ids)
                        if getattr(state, 'routed_net_ids', None) is not None else None
                    )
                    def _snap_res_dict(_rd):
                        _cp = copy.copy(_rd)
                        if 'new_segments' in _cp and _cp['new_segments'] is not None:
                            _cp['new_segments'] = list(_cp['new_segments'])
                        if 'new_vias' in _cp and _cp['new_vias'] is not None:
                            _cp['new_vias'] = list(_cp['new_vias'])
                        return _cp
                    _saved_routed_keys = {
                        nid: (nid in routed_results,
                              _snap_res_dict(routed_results[nid]) if nid in routed_results else None)
                        for nid in _touched_ids
                    }
                    _touched_res_objs = {
                        id(routed_results[nid]) for nid in _touched_ids
                        if nid in routed_results
                    }
                    _seen_ext_ids = set()
                    _saved_extends = []
                    for r in state.results:
                        if (id(r.get('extends')) in _touched_res_objs
                                or ((_s_dead_s or _s_dead_v) and r.get('net_id') == net_id)):
                            if id(r) not in _seen_ext_ids:
                                _seen_ext_ids.add(id(r))
                                _saved_extends.append((r, _snap_res_dict(r)))
                    _had_pe_rips = hasattr(pcb_data, '_preexisting_rips')
                    _pe_rips_ref = getattr(pcb_data, '_preexisting_rips', None) if _had_pe_rips else None
                    _saved_pe_rips = None if _pe_rips_ref is None else dict(_pe_rips_ref)
                    _had_rip_saved = hasattr(pcb_data, '_rip_saved')
                    _rip_saved_ref = getattr(pcb_data, '_rip_saved', None) if _had_rip_saved else None
                    _saved_rip_saved = dict(_rip_saved_ref) if _rip_saved_ref is not None else None
                    _saved_prox = (
                        {nid: (nid in state.track_proximity_cache,
                               state.track_proximity_cache.get(nid))
                         for nid in _touched_ids}
                        if _staged_prox is not None else None
                    )
                    _added_segs = [s for r in s_edges for s in (r.get('new_segments') or [])]
                    _added_vias = [v for r in s_edges for v in (r.get('new_vias') or [])]
                    for bid in rip_ids:
                        _be, _ = b_outcomes[bid]
                        _added_segs.extend(s for r in _be for s in (r.get('new_segments') or []))
                        _added_vias.extend(v for r in _be for v in (r.get('new_vias') or []))

                    if _brip_expired() or time.monotonic() >= _trial_mono_dl:
                        _trial_expired = True
                        break
                    _rollback_obs = None
                    try:
                        if _has_uncached_donor:
                            _saved_wo_r21 = state.working_obstacles
                            def _rollback_obs(_wo=_saved_wo_r21):
                                state.working_obstacles = _wo
                            state.working_obstacles = None
                        else:
                            _rollback_obs = _atomic_refresh_obstacles(
                                getattr(state, 'working_obstacles', None),
                                _noc_r21, pcb_data, config, _touched_ids)
                        # COMMIT transaction into routed_results / state.results!
                        for bid in rip_ids:
                            rs_ids, rv_ids = rip_slices[bid]
                            b_edges, b_cfgs = b_outcomes[bid]
                            b_res = routed_results.get(bid)
                            if b_res is None:
                                b_res = {
                                    'net_id': bid,
                                    'net_name': (pcb_data.nets[bid].name
                                                 if bid in pcb_data.nets else str(bid)),
                                    'new_segments': [
                                        s for s in snap_segs
                                        if s.net_id == bid
                                        and not is_immutable_copper(s)
                                        and not getattr(s, 'graphic', False)
                                    ],
                                    'new_vias': [
                                        v for v in snap_vias
                                        if v.net_id == bid
                                        and not is_immutable_copper(v)
                                    ],
                                    'is_existing_route': True,
                                    'iterations': 0,
                                }
                                routed_results[bid] = b_res
                            _b_new_s = [s for r in b_edges for s in r['new_segments']]
                            _b_new_v = [v for r in b_edges for v in r.get('new_vias', [])]
                            if b_res.get('is_existing_route'):
                                # Preserve full pre-edit payload AND any prior `extends`
                                # write carriers so restore-first restores cleanly if ever
                                # needed. Keep b_res OFF state.results (is_existing_route=True)
                                # so untouched original input segments/vias are NOT re-emitted
                                # alongside the input file (which would duplicate and trip
                                # #284/file_only_copper); emit ONLY _b_new_s/_b_new_v via
                                # _fold_into_result's extends carrier, and register bid in
                                # _preexisting_rips so #220 strips ONLY rs_ids/rv_ids.
                                _was_in_res = any(r is b_res for r in state.results)
                                _orig_b = copy.copy(b_res)
                                _orig_b['new_segments'] = list(b_res.get('new_segments') or [])
                                _orig_b['new_vias'] = list(b_res.get('new_vias') or [])
                                _ext_copies = []
                                for _er in state.results:
                                    if _er.get('extends') is b_res:
                                        _ec = copy.copy(_er)
                                        _ec['new_segments'] = list(_er.get('new_segments') or [])
                                        _ec['new_vias'] = list(_er.get('new_vias') or [])
                                        _ec['extends'] = _orig_b
                                        _ext_copies.append(_ec)
                                if _ext_copies:
                                    _orig_b['_saved_extends'] = _ext_copies
                                _rs_reg = getattr(pcb_data, '_rip_saved', None)
                                if _rs_reg is None:
                                    _rs_reg = {}
                                    pcb_data._rip_saved = _rs_reg
                                _rs_reg.setdefault(bid, (_orig_b, [bid], _was_in_res))

                                _pe_reg_map = getattr(pcb_data, '_preexisting_rips', None)
                                if _pe_reg_map is None:
                                    pcb_data._preexisting_rips = _pe_reg_map = {}
                                _pe_reg_map.setdefault(
                                    bid, pcb_data.nets[bid].name if bid in pcb_data.nets else str(bid))
                                b_res['locally_modified'] = True
                                b_res['original_copper_intact'] = False
                                b_res['new_segments'] = [
                                    s for s in (b_res.get('new_segments') or []) if id(s) not in rs_ids
                                ]
                                b_res['new_vias'] = [
                                    v for v in (b_res.get('new_vias') or []) if id(v) not in rv_ids
                                ]
                                for _er in state.results:
                                    if _er.get('extends') is b_res:
                                        _er['new_segments'] = [
                                            s for s in (_er.get('new_segments') or [])
                                            if id(s) not in rs_ids
                                        ]
                                        _er['new_vias'] = [
                                            v for v in (_er.get('new_vias') or [])
                                            if id(v) not in rv_ids
                                        ]
                                _fold_into_result(state, b_res, {
                                    'net_name': pcb_data.nets[bid].name if bid in pcb_data.nets else str(bid),
                                    'net_id': bid,
                                    'new_segments': _b_new_s,
                                    'new_vias': _b_new_v,
                                    'iterations': sum(r.get('iterations', 0) for r in b_edges),
                                })
                            else:
                                b_res['new_segments'] = [
                                    s for s in (b_res.get('new_segments') or []) if id(s) not in rs_ids
                                ]
                                b_res['new_vias'] = [
                                    v for v in (b_res.get('new_vias') or []) if id(v) not in rv_ids
                                ]
                                if any(r is b_res for r in state.results):
                                    state.results[:] = [
                                        r for r in state.results if r.get('extends') is not b_res
                                    ]
                                    b_res['new_segments'].extend(_b_new_s)
                                    b_res['new_vias'].extend(_b_new_v)
                                else:
                                    for _er in state.results:
                                        if _er.get('extends') is b_res:
                                            _er['new_segments'] = [
                                                s for s in (_er.get('new_segments') or [])
                                                if id(s) not in rs_ids
                                            ]
                                            _er['new_vias'] = [
                                                v for v in (_er.get('new_vias') or [])
                                                if id(v) not in rv_ids
                                            ]
                                    _fold_into_result(state, b_res, {
                                        'net_name': pcb_data.nets[bid].name if bid in pcb_data.nets else str(bid),
                                        'net_id': bid,
                                        'new_segments': _b_new_s,
                                        'new_vias': _b_new_v,
                                        'iterations': sum(r.get('iterations', 0) for r in b_edges),
                                    })
                            _bf_num, _, _bf_cpads = _blocker_final_info[bid]
                            _reconcile_net_bookkeeping(
                                state, pcb_data, bid, b_res,
                                _bf_num, _bf_cpads,
                                made_progress=(_bf_num < base_b_nums[bid]))


                        _target_pads = pcb_data.pads_by_net.get(net_id, [])
                        merged = {
                            'net_name': net_name,
                            'net_id': net_id,
                            'new_segments': [s for r in s_edges for s in r['new_segments']],
                            'new_vias': [v for r in s_edges for v in r.get('new_vias', [])],
                            'iterations': sum(r.get('iterations', 0) for r in s_edges),
                            'is_rescue': True,
                        }
                        if len(_target_pads) > 2:
                            merged['is_multipoint'] = True


                        prev = routed_results.get(net_id)
                        if _s_dead_s or _s_dead_v:
                            def _strip_dead_from_results(_prev_ref):
                                for _er_s2 in state.results:
                                    if (_er_s2 is _prev_ref
                                            or _er_s2.get('net_id') == net_id
                                            or (_prev_ref is not None and _er_s2.get('extends') is _prev_ref)):
                                        _er_s2['new_segments'] = [
                                            s for s in (_er_s2.get('new_segments') or []) if id(s) not in _s_dead_s
                                        ]
                                        _er_s2['new_vias'] = [
                                            v for v in (_er_s2.get('new_vias') or []) if id(v) not in _s_dead_v
                                        ]
                            if prev is None:
                                if _s_dead_has_pe:
                                    _pe_rm_s = getattr(pcb_data, '_preexisting_rips', None)
                                    if _pe_rm_s is None:
                                        pcb_data._preexisting_rips = _pe_rm_s = {}
                                    _pe_rm_s.setdefault(net_id, net_name)
                                _strip_dead_from_results(None)
                                state.results.append(merged)
                                routed_results[net_id] = merged
                                target_res = merged
                            elif prev.get('is_existing_route'):
                                if _s_dead_has_pe:
                                    _was_in_res_s = any(r is prev for r in state.results)
                                    _orig_s = copy.copy(prev)
                                    _orig_s['new_segments'] = list(prev.get('new_segments') or [])
                                    _orig_s['new_vias'] = list(prev.get('new_vias') or [])
                                    _ext_copies_s = []
                                    for _er_c in state.results:
                                        if _er_c.get('extends') is prev:
                                            _ec_s = copy.copy(_er_c)
                                            _ec_s['new_segments'] = list(_er_c.get('new_segments') or [])
                                            _ec_s['new_vias'] = list(_er_c.get('new_vias') or [])
                                            _ec_s['extends'] = _orig_s
                                            _ext_copies_s.append(_ec_s)
                                    if _ext_copies_s:
                                        _orig_s['_saved_extends'] = _ext_copies_s
                                    _rs_reg_s = getattr(pcb_data, '_rip_saved', None)
                                    if _rs_reg_s is None:
                                        pcb_data._rip_saved = _rs_reg_s = {}
                                    _rs_reg_s.setdefault(net_id, (_orig_s, [net_id], _was_in_res_s))
                                    _pe_rm_s = getattr(pcb_data, '_preexisting_rips', None)
                                    if _pe_rm_s is None:
                                        pcb_data._preexisting_rips = _pe_rm_s = {}
                                    _pe_rm_s.setdefault(net_id, net_name)
                                    prev['locally_modified'] = True
                                    prev['original_copper_intact'] = False
                                prev['new_segments'] = [
                                    s for s in (prev.get('new_segments') or []) if id(s) not in _s_dead_s
                                ]
                                prev['new_vias'] = [
                                    v for v in (prev.get('new_vias') or []) if id(v) not in _s_dead_v
                                ]
                                _strip_dead_from_results(prev)
                                _fold_into_result(state, prev, merged)
                                target_res = prev
                            else:
                                if _s_dead_has_pe:
                                    _pe_rm_s = getattr(pcb_data, '_preexisting_rips', None)
                                    if _pe_rm_s is None:
                                        pcb_data._preexisting_rips = _pe_rm_s = {}
                                    _pe_rm_s.setdefault(net_id, net_name)
                                prev['new_segments'] = [
                                    s for s in (prev.get('new_segments') or []) if id(s) not in _s_dead_s
                                ]
                                prev['new_vias'] = [
                                    v for v in (prev.get('new_vias') or []) if id(v) not in _s_dead_v
                                ]
                                _strip_dead_from_results(prev)
                                _fold_into_result(state, prev, merged)
                                target_res = prev
                        elif prev is None:
                            state.results.append(merged)
                            routed_results[net_id] = merged
                            target_res = merged
                        else:
                            _fold_into_result(state, prev, merged)
                            target_res = prev
                        _reconcile_net_bookkeeping(
                            state, pcb_data, net_id, target_res,
                            _final_parts, _final_comp_pads,
                            made_progress=(_final_parts < num_now))

                        if _staged_prox is not None:
                            state.track_proximity_cache.update(_staged_prox)
                        _notify_fragility_change(
                            config, pcb_data,
                            ripped_segs + _added_segs,
                            ripped_vias + _added_vias)
                        if pcb_data.segments is not orig_segs_ref:
                            orig_segs_ref[:] = pcb_data.segments
                            pcb_data.segments = orig_segs_ref
                        if pcb_data.vias is not orig_vias_ref:
                            orig_vias_ref[:] = pcb_data.vias
                            pcb_data.vias = orig_vias_ref
                        _invalidate_pcb_copper_caches(pcb_data)
                        trial_committed = True
                    except BaseException:
                        if _rollback_obs is not None:
                            _rollback_obs()
                        state.results[:] = _saved_results
                        if _saved_remaining is not None:
                            state.remaining_net_ids[:] = _saved_remaining
                        if _saved_routed is not None:
                            state.routed_net_ids[:] = _saved_routed
                        for nid, (existed, snap_d) in _saved_routed_keys.items():
                            if existed:
                                orig_obj = routed_results.get(nid)
                                if orig_obj is not None:
                                    orig_obj.clear()
                                    orig_obj.update(snap_d)
                                else:
                                    routed_results[nid] = snap_d
                            else:
                                routed_results.pop(nid, None)
                        for ext_obj, snap_ext in _saved_extends:
                            ext_obj.clear()
                            ext_obj.update(snap_ext)
                        if _saved_prox is not None:
                            for nid, (existed, old_val) in _saved_prox.items():
                                if existed:
                                    state.track_proximity_cache[nid] = old_val
                                else:
                                    state.track_proximity_cache.pop(nid, None)
                        if _had_pe_rips:
                            if _pe_rips_ref is not None:
                                _pe_rips_ref.clear()
                                _pe_rips_ref.update(_saved_pe_rips)
                                pcb_data._preexisting_rips = _pe_rips_ref
                            else:
                                pcb_data._preexisting_rips = None
                        elif hasattr(pcb_data, '_preexisting_rips'):
                            delattr(pcb_data, '_preexisting_rips')
                        if _had_rip_saved:
                            if _rip_saved_ref is not None:
                                _rip_saved_ref.clear()
                                _rip_saved_ref.update(_saved_rip_saved)
                                pcb_data._rip_saved = _rip_saved_ref
                            else:
                                pcb_data._rip_saved = None
                        elif hasattr(pcb_data, '_rip_saved'):
                            delattr(pcb_data, '_rip_saved')
                        raise

                    for uc in s_cfgs:
                        if uc and uc.clearance < config.clearance - 1e-9:
                            note_clearance_used(pcb_data, uc.clearance, net_id=net_id,
                                                requested=config.clearance,
                                                site='blocker-rip rescue')
                    for bid in rip_ids:
                        _b_ed, _b_cf = b_outcomes[bid]
                        for uc in _b_cf:
                            if uc and uc.clearance < config.clearance - 1e-9:
                                note_clearance_used(pcb_data, uc.clearance, net_id=bid,
                                                    requested=config.clearance,
                                                    site='blocker-rip rescue')
                    b_names = ', '.join(
                        pcb_data.nets[b].name if b in pcb_data.nets else str(b)
                        for b in rip_ids)
                    elapsed = time.monotonic() - net_start
                    print(f"    {GREEN}blocker-rip rescue: {net_name} "
                          f"{'recovered' if _final_parts <= 1 else 'improved'} "
                          f"(ripped+rerouted [{b_names}], {num_now} -> {_final_parts} parts, "
                          f"{elapsed:.1f}s){RESET}")
                    _round_progress = True
                    _soft_budget_s = min(_hard_budget_s, max(_soft_budget_s + 3.0, (time.monotonic() - pass_start) + 10.0))
                    if _final_parts <= 1:
                        if net_name not in _ever_recovered:
                            recovered.append(net_name)
                            _ever_recovered.add(net_name)
                        _ever_recovered_ids.add(net_id)
                    else:
                        _next_queue.append((net_name, net_id, _final_parts, _final_comp_pads))
                    committed = True
                    break
                finally:
                    if not trial_committed:
                        orig_segs_ref[:] = snap_segs
                        orig_vias_ref[:] = snap_vias
                        pcb_data.segments = orig_segs_ref
                        pcb_data.vias = orig_vias_ref
                        if _had_uvs:
                            pcb_data._unblock_via_sizes = _snap_uvs
                        elif hasattr(pcb_data, '_unblock_via_sizes'):
                            delattr(pcb_data, '_unblock_via_sizes')
                        if _had_vuf:
                            pcb_data._via_unblock_failed = _snap_vuf
                        elif hasattr(pcb_data, '_via_unblock_failed'):
                            delattr(pcb_data, '_via_unblock_failed')
                        if _had_vub:
                            pcb_data._via_unblock_blame = _snap_vub
                        elif hasattr(pcb_data, '_via_unblock_blame'):
                            delattr(pcb_data, '_via_unblock_blame')
                        for _lk_rb, _llen_rb in _snap_ft_lens.items():
                            _lrows_rb = _ft_brip._LEDGER.get(_lk_rb)
                            if _lrows_rb is not None and len(_lrows_rb) > _llen_rb:
                                del _lrows_rb[_llen_rb:]
                        _cl_brip._min_clearance = _snap_cl_min
                        if getattr(pcb_data, 'board_info', None) is not None:
                            pcb_data.board_info.min_clearance_used = _snap_bi_min
                        if _rt_brip is not None and len(_rt_brip.events) > _snap_rt_ev_len:
                            del _rt_brip.events[_snap_rt_ev_len:]
                            if hasattr(_rt_brip, '_seq'):
                                _rt_brip._seq = _snap_rt_seq
                        _invalidate_pcb_copper_caches(pcb_data)
                        bump_copper_epoch(pcb_data)
                    else:
                        # Committed rip+reroute changed copper geometry; clear
                        # stale non-epoch-keyed via-unblock failure cache so
                        # subsequent rounds/nets re-evaluate freed pads.
                        if getattr(pcb_data, '_via_unblock_failed', None):
                            pcb_data._via_unblock_failed.clear()
                        _blame = getattr(pcb_data, '_via_unblock_blame', None) or {}
                        if _blame:
                            _blame.clear()

            if not committed:
                _next_queue.append((net_name, net_id, num_now, comp_pads))
                if _round_idx + 1 >= _max_rounds:
                    print(f"    {RED}blocker-rip rescue: {net_name} unrecovered "
                          f"({time.monotonic() - net_start:.1f}s){RESET}")

        _round_queue = _next_queue
        if not _round_progress:
            break
    for _rn, _rid, _, _ in _round_queue:
        if _rn not in _ever_recovered:
            _n_fin, _, _ = _net_component_info(pcb_data, _rid)
            if _n_fin <= 1:
                recovered.append(_rn)
                _ever_recovered.add(_rn)
            else:
                unrecovered.append(_rn)
    total_t = round(time.monotonic() - pass_start, 2)
    print(f"Blocker-rip rescue: {len(recovered)} recovered, "
          f"{len(unrecovered)} unrecovered ({total_t:.1f}s)")
    return {'attempted': len(stranded), 'recovered': recovered,
            'unrecovered': unrecovered, 'time': total_t}


# ---------------------------------------------------------------------------
# Post-route high-via net rip-and-polish (R2-3)
# ---------------------------------------------------------------------------

def polish_high_via_nets(state, single_ended_nets, net_clearances=None,
                         progress_callback=None, cancel_check=None,
                         max_nets: int = 40, max_pads: int = 12,
                         time_budget_s: float = 25.0):
    """Post-route high-via net rip-and-polish on the settled board (R2-3).

    After the main loop, rescue, and blocker-rip have settled, selects the top
    high-via unlocked/non-protected/non-impedance/non-plane connected nets
    (>= 2 vias, 2..max_pads pads) and tries a bounded single-net rip-and-reroute
    using the live Rust obstacle map with elevated ``via_cost`` and relaxed
    ``direction_preference_cost`` (while honoring ``layer_costs`` and
    ``pour_zones()`` so 2L B.Cu ground planes are never sliced).

    Commits strictly iff:
      * ``new_vias < old_vias`` (or ``new_vias == old_vias`` with a >= 5.0 mm
        reduction on plane layers / 2L B.Cu),
      * ``new_len <= old_len * 1.35 + 5.0``,
      * ``new_bcu <= old_bcu + 1.0`` (and on 2L poured boards,
        ``new_plane_len <= old_plane_len + 0.1``),
      * 100% connected (``_net_component_info == 1``), and
      * 0 new DRC violations (``_blocker_rip_drc_ok``).
    Otherwise restores ``pcb_data`` and ``working_obstacles`` verbatim.

    Controlled by ``KICAD_VIA_POLISH=0``.
    """
    if not env_knobs.VIA_POLISH:
        return None
    import copy
    from geometry_utils import via_on_layer
    from kicad_parser import is_immutable_copper, pour_zones
    from net_queries import expand_pad_layers
    from pcb_modification import add_route_to_pcb_data, bump_copper_epoch
    from routing_context import prepare_obstacles_inplace
    from single_ended_routing import route_net_with_obstacles, uncommit_dropped_result
    from connectivity import get_net_endpoints_anchor_split

    pcb_data = state.pcb_data
    config = state.config
    routed_results = state.routed_results
    working_obstacles = getattr(state, 'working_obstacles', None)
    net_obstacles_cache = getattr(state, 'net_obstacles_cache', None)

    if len(config.layers) < 2 or working_obstacles is None or not net_obstacles_cache:
        return None

    zones = pour_zones(getattr(pcb_data, 'zones', None))
    plane_layers = {z.layer for z in zones if getattr(z, 'layer', None)}
    zones_by_layer = {}
    for z in zones:
        zl = getattr(z, 'layer', None)
        poly = getattr(z, 'polygon', None) or []
        if zl and len(poly) >= 3:
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            holes = tuple(
                h for h in (getattr(z, 'holes', None) or ())
                if len(h) >= 3
            )
            zones_by_layer.setdefault(zl, []).append(
                (z.net_id, (min(xs), min(ys), max(xs), max(ys)), poly, holes)
            )
    orig_lc = list(getattr(config, 'layer_costs', None) or [])
    while len(orig_lc) < len(config.layers):
        orig_lc.append(1.0)
    orig_routable = (
        set(config.routable_layers())
        if hasattr(config, 'routable_layers')
        else {ln for ln, lc in zip(config.layers, orig_lc) if float(lc) >= 0.0}
    )
    pos_lc = [float(lc) for lc in orig_lc if float(lc) >= 0.0]
    min_lc = min(pos_lc) if pos_lc else 1.0
    protected_layers = set(plane_layers) | {
        lname for lname, lc in zip(config.layers, orig_lc)
        if float(lc) > min_lc + 0.05
    }

    protected_nets = _build_protected_net_ids(state, pcb_data, config)

    # Index current segments & vias by net
    segs_by_net = {}
    for s in pcb_data.segments:
        if getattr(s, 'graphic', False):
            continue
        segs_by_net.setdefault(s.net_id, []).append(s)
    vias_by_net = {}
    for v in pcb_data.vias:
        vias_by_net.setdefault(v.net_id, []).append(v)

    candidates = []
    seen_ids = set()
    for net_name, net_id in sorted(set(single_ended_nets)):
        if net_id in seen_ids or net_id in protected_nets or net_id not in pcb_data.nets:
            continue
        seen_ids.add(net_id)
        res = routed_results.get(net_id)
        if res is None or res.get('is_existing_route'):
            continue
        pads = pcb_data.pads_by_net.get(net_id, [])
        if len(pads) < 2 or len(pads) > max_pads:
            continue
        cur_vias = vias_by_net.get(net_id, [])
        if len(cur_vias) < 2:
            continue
        cur_segs = segs_by_net.get(net_id, [])
        if not cur_segs:
            continue
        if any(is_immutable_copper(s) for s in cur_segs) or any(is_immutable_copper(v) for v in cur_vias):
            continue
        # Only polish nets whose entire non-graphic copper belongs to this run's result
        res_s_ids = {id(s) for s in (res.get('new_segments') or [])}
        res_v_ids = {id(v) for v in (res.get('new_vias') or [])}
        if any(id(s) not in res_s_ids for s in cur_segs) or any(id(v) not in res_v_ids for v in cur_vias):
            continue
        # Only polish already-connected nets (never disturb open nets)
        if _net_component_info(pcb_data, net_id)[0] > 1:
            continue
        old_bcu = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                      for s in cur_segs if s.layer == 'B.Cu')
        old_plane = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                        for s in cur_segs if s.layer in protected_layers)
        candidates.append((net_name, net_id, len(cur_vias), old_plane, old_bcu))

    if not candidates:
        return None

    # Deterministic priority order: most vias, most plane/B.Cu copper, net_id tie-break
    candidates.sort(key=lambda c: (-c[2], -round(c[3], 2), -round(c[4], 2), c[1]))
    candidates = candidates[:max_nets]

    polish_cfg = copy.copy(config)
    polish_cfg.via_cost = max(int(getattr(config, 'via_cost', 75)) * 6, 600)
    polish_cfg.direction_preference_cost = 0
    polish_cfg.max_iterations = min(int(getattr(config, 'max_iterations', 200000)), 80000)
    polish_cfg.allow_dynamic_iterations = False
    base_lc = [float(c) for c in orig_lc]
    for li, lname in enumerate(config.layers):
        # Strictly preserve negative forbidden-layer sentinels (-1.0)!
        if base_lc[li] < 0.0:
            continue
        if lname in protected_layers:
            base_lc[li] = max(base_lc[li], 2.5 if len(config.layers) == 2 else 2.0)
    polish_cfg.layer_costs = base_lc

    # Phase 1 config: pure F.Cu planar search (FORBIDDEN_LAYER_COST = -1.0 on
    # all non-F.Cu layers) ONLY when F.Cu itself is originally routable!
    polish_fcu_cfg = None
    if 'F.Cu' in orig_routable:
        polish_fcu_cfg = copy.copy(polish_cfg)
        polish_fcu_cfg.layer_costs = [
            (1.0 if lname == 'F.Cu' else -1.0) for lname in config.layers
        ]
        polish_fcu_cfg.max_iterations = min(polish_cfg.max_iterations, 60000)

    pass_start = time.time()
    improved_nets = 0
    vias_saved = 0
    bcu_saved_mm = 0.0
    attempted = 0
    all_unrouted = getattr(state, 'all_unrouted_net_ids', set())
    routed_net_ids = getattr(state, 'routed_net_ids', [])
    track_prox = getattr(state, 'track_proximity_cache', {})
    layer_map = getattr(state, 'layer_map', None) or {
        l: i for i, l in enumerate(config.layers)
    }

    def _filter_anchors(anchors, nid, allowed_lyrs):
        """Drop anchors on disallowed layers or non-spanned blind/buried vias."""
        allowed_idxs = {layer_map[l] for l in allowed_lyrs if l in layer_map}
        net_vias = [v for v in pcb_data.vias if v.net_id == nid]
        has_restricted_vias = any(
            getattr(v, 'layers', None) and len(v.layers) >= 2
            and not all(via_on_layer(v, ln) for ln in config.layers)
            for v in net_vias
        )
        if not has_restricted_vias:
            return [a for a in anchors if a[2] in allowed_idxs]
        # Build exact (round(x,3), round(y,3), l_idx) set of valid copper anchors
        valid_pts = set()
        for s in pcb_data.segments:
            if s.net_id == nid and not getattr(s, 'graphic', False):
                li = layer_map.get(s.layer)
                if li in allowed_idxs:
                    valid_pts.add((round(s.start_x, 3), round(s.start_y, 3), li))
                    valid_pts.add((round(s.end_x, 3), round(s.end_y, 3), li))
        for p in pcb_data.pads_by_net.get(nid, []):
            for pl in expand_pad_layers(p.layers or [], list(config.layers)):
                li = layer_map.get(pl)
                if li in allowed_idxs:
                    valid_pts.add((round(p.global_x, 3), round(p.global_y, 3), li))
        for v in net_vias:
            for ln in allowed_lyrs:
                li = layer_map.get(ln)
                if li is not None and via_on_layer(v, ln):
                    valid_pts.add((round(v.x, 3), round(v.y, 3), li))
        return [
            a for a in anchors
            if a[2] in allowed_idxs and (round(a[3], 3), round(a[4], 3), a[2]) in valid_pts
        ]

    def _layer_len_map(segs, layers_set):
        out = {ln: 0.0 for ln in layers_set}
        for s in segs:
            if s.layer in out:
                out[s.layer] += math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        return out

    def _commit_polish_result(res, nid, net_nm, new_segs, new_vias,
                              rm_s_ids=None, rm_v_ids=None, replace_all=False):
        """Update ``res`` and keep ``state.results`` / ``extends`` carriers in sync."""
        if replace_all:
            res['new_segments'] = list(new_segs)
            res['new_vias'] = list(new_vias)
            if not any(r is res for r in state.results):
                state.results[:] = [
                    r for r in state.results if r.get('extends') is not res
                ]
                state.results.append({
                    'net_name': net_nm,
                    'net_id': nid,
                    'new_segments': list(new_segs),
                    'new_vias': list(new_vias),
                    'extends': res,
                })
        else:
            res['new_segments'] = (
                [s for s in (res.get('new_segments') or []) if id(s) not in rm_s_ids]
                + list(new_segs)
            )
            res['new_vias'] = (
                [v for v in (res.get('new_vias') or []) if id(v) not in rm_v_ids]
                + list(new_vias)
            )
            if not any(r is res for r in state.results):
                for _er in state.results:
                    if _er.get('extends') is res:
                        _er['new_segments'] = [
                            s for s in (_er.get('new_segments') or [])
                            if id(s) not in rm_s_ids
                        ]
                        _er['new_vias'] = [
                            v for v in (_er.get('new_vias') or [])
                            if id(v) not in rm_v_ids
                        ]
                if new_segs or new_vias:
                    state.results.append({
                        'net_name': net_nm,
                        'net_id': nid,
                        'new_segments': list(new_segs),
                        'new_vias': list(new_vias),
                        'extends': res,
                    })

    for idx, (net_name, net_id, _v0, _pl0, _bcu0) in enumerate(candidates):
        if cancel_check and cancel_check():
            break
        if time.time() - pass_start > time_budget_s:
            break
        if progress_callback:
            progress_callback(idx + 1, len(candidates), f"Via polish: {net_name}")
        attempted += 1

        cur_segs = [s for s in pcb_data.segments
                    if s.net_id == net_id and not getattr(s, 'graphic', False)]
        cur_vias = [v for v in pcb_data.vias if v.net_id == net_id]
        old_vias = len(cur_vias)
        if old_vias < 2:
            continue
        old_len = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) for s in cur_segs)
        old_bcu = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                      for s in cur_segs if s.layer == 'B.Cu')
        old_plane = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                        for s in cur_segs if s.layer in protected_layers)
        old_plane_by_layer = _layer_len_map(cur_segs, protected_layers)
        old_pour_cut = _pour_cut_len_by_layer(cur_segs, zones_by_layer, net_id)
        pads = pcb_data.pads_by_net.get(net_id, [])

        # For multipoint nets (5..max_pads pads), try targeted per-branch planar
        # dip elimination: rip a single-layer 2-via dip component and re-bridge
        # the 2 resulting components on the main layer without disturbing the rest.
        if len(pads) > 4:
            branch_improved = False
            while time.time() - pass_start <= time_budget_s:
                if cancel_check and cancel_check():
                    break
                b_segs = [s for s in pcb_data.segments
                          if s.net_id == net_id and not getattr(s, 'graphic', False)]
                b_vias = [v for v in pcb_data.vias if v.net_id == net_id]
                if len(b_vias) < 2:
                    break

                via_layers = {}
                for vi, v in enumerate(b_vias):
                    vr = max((v.size or 0.4) * 0.5, 0.05) + 0.04
                    v_lyrs = set()
                    for s in b_segs:
                        if not via_on_layer(v, s.layer):
                            continue
                        if (math.hypot(s.start_x - v.x, s.start_y - v.y) <= vr
                                or math.hypot(s.end_x - v.x, s.end_y - v.y) <= vr):
                            v_lyrs.add(s.layer)
                    via_layers[vi] = v_lyrs

                dip_candidates = []
                segs_by_lyr = {}
                for s in b_segs:
                    segs_by_lyr.setdefault(s.layer, []).append(s)

                for l_dip, l_segs in segs_by_lyr.items():
                    n_ls = len(l_segs)
                    parent = list(range(n_ls))

                    def _find(a):
                        while parent[a] != a:
                            parent[a] = parent[parent[a]]
                            a = parent[a]
                        return a

                    def _union(a, b):
                        ra, rb = _find(a), _find(b)
                        if ra != rb:
                            parent[ra] = rb

                    ep_map = {}
                    for i, s in enumerate(l_segs):
                        for ex, ey in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
                            k = (round(ex, 2), round(ey, 2))
                            prev_i = ep_map.get(k)
                            if prev_i is not None:
                                _union(i, prev_i)
                            else:
                                ep_map[k] = i
                    for vi, v in enumerate(b_vias):
                        if not via_on_layer(v, l_dip):
                            continue
                        vr = max((v.size or 0.4) * 0.5, 0.05) + 0.04
                        touch = [
                            i for i, s in enumerate(l_segs)
                            if (math.hypot(s.start_x - v.x, s.start_y - v.y) <= vr
                                or math.hypot(s.end_x - v.x, s.end_y - v.y) <= vr)
                        ]
                        for t_i in touch[1:]:
                            _union(touch[0], t_i)

                    comps = {}
                    for i in range(n_ls):
                        comps.setdefault(_find(i), []).append(l_segs[i])

                    for comp_segs in comps.values():
                        has_pad = False
                        for p in pads:
                            pls = p.layers or ()
                            if l_dip not in pls and '*.Cu' not in pls and not (getattr(p, 'drill', 0) and p.drill > 0):
                                continue
                            pr = max(p.size_x, p.size_y) * 0.5 + 0.05
                            if any(
                                math.hypot(s.start_x - p.global_x, s.start_y - p.global_y) <= pr
                                or math.hypot(s.end_x - p.global_x, s.end_y - p.global_y) <= pr
                                for s in comp_segs
                            ):
                                has_pad = True
                                break
                        if has_pad:
                            continue
                        comp_vias = []
                        comp_v_idxs = []
                        for vi, v in enumerate(b_vias):
                            if not via_on_layer(v, l_dip):
                                continue
                            vr = max((v.size or 0.4) * 0.5, 0.05) + 0.04
                            if any(
                                math.hypot(s.start_x - v.x, s.start_y - v.y) <= vr
                                or math.hypot(s.end_x - v.x, s.end_y - v.y) <= vr
                                for s in comp_segs
                            ):
                                comp_vias.append(v)
                                comp_v_idxs.append(vi)
                        if len(comp_vias) != 2:
                            continue
                        other_lyrs = [via_layers[vi] - {l_dip} for vi in comp_v_idxs]
                        if len(other_lyrs[0]) != 1 or other_lyrs[0] != other_lyrs[1]:
                            continue
                        l_main = next(iter(other_lyrs[0]))
                        if l_main not in orig_routable:
                            continue
                        dip_len = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                      for s in comp_segs)
                        dip_candidates.append((dip_len, l_dip, l_main, comp_segs, comp_vias))

                if not dip_candidates:
                    break
                dip_candidates.sort(key=lambda t: t[0])

                round_saved = False
                for dip_len, l_dip, l_main, comp_segs, comp_vias in dip_candidates:
                    if time.time() - pass_start > time_budget_s or (cancel_check and cancel_check()):
                        break
                    b_orig_s_ref = pcb_data.segments
                    b_orig_v_ref = pcb_data.vias
                    b_snap_s = list(b_orig_s_ref)
                    b_snap_v = list(b_orig_v_ref)
                    b_had_uvs = hasattr(pcb_data, '_unblock_via_sizes')
                    b_snap_uvs = (
                        dict(pcb_data._unblock_via_sizes)
                        if b_had_uvs and pcb_data._unblock_via_sizes is not None else None
                    )
                    rm_s_ids = {id(s) for s in comp_segs}
                    rm_v_ids = {id(v) for v in comp_vias}

                    br_ok = False
                    r_br = None
                    try:
                        b_orig_s_ref[:] = [s for s in b_snap_s if id(s) not in rm_s_ids]
                        b_orig_v_ref[:] = [v for v in b_snap_v if id(v) not in rm_v_ids]
                        pcb_data.segments = b_orig_s_ref
                        pcb_data.vias = b_orig_v_ref
                        _invalidate_pcb_copper_caches(pcb_data)
                        bump_copper_epoch(pcb_data)

                        num_split, cp_pts, cp_pads = _net_component_info(pcb_data, net_id)
                        if num_split != 2:
                            continue

                        main_cid = _main_component(cp_pads)
                        other_cids = [c for c in cp_pts if c != main_cid and c in cp_pads]
                        if len(other_cids) != 1:
                            continue
                        gap_cid = other_cids[0]
                        pair = _closest_pair(cp_pts[main_cid], cp_pts[gap_cid])
                        if pair is None:
                            continue

                        _isl = {(round(x, 3), round(y, 3)) for x, y in cp_pts.get(gap_cid, [])}
                        _isl.update((round(p.global_x, 3), round(p.global_y, 3))
                                    for p in cp_pads.get(gap_cid, []))

                        branch_cfg = copy.copy(polish_cfg)
                        branch_cfg.layer_costs = [
                            (1.0 if ln == l_main else -1.0) for ln in config.layers
                        ]
                        branch_cfg.max_iterations = min(polish_cfg.max_iterations, 40000)

                        src_o, tgt_o, split_err = get_net_endpoints_anchor_split(
                            pcb_data, net_id, branch_cfg,
                            (pair[1], pair[2]), (pair[3], pair[4]),
                            island_points=_isl)
                        if split_err:
                            continue
                        src_o = _filter_anchors(src_o, net_id, {l_main})
                        tgt_o = _filter_anchors(tgt_o, net_id, {l_main})
                        if not src_o or not tgt_o:
                            continue

                        trial_obs = (
                            working_obstacles.clone_fresh()
                            if hasattr(working_obstacles, 'clone_fresh')
                            else working_obstacles
                        )
                        prepared_br = False
                        via_cells_br = None
                        try:
                            _, via_cells_br = prepare_obstacles_inplace(
                                trial_obs, pcb_data, branch_cfg, net_id,
                                all_unrouted, routed_net_ids, track_prox, layer_map,
                                net_obstacles_cache, None, None)
                            prepared_br = True
                            r_br = route_net_with_obstacles(
                                pcb_data, net_id, branch_cfg, trial_obs,
                                sources_override=src_o, targets_override=tgt_o)
                        finally:
                            _release_trial_obs(trial_obs, working_obstacles, net_id,
                                               net_obstacles_cache, prepared_br, via_cells_br)

                        if (r_br and not r_br.get('failed')
                                and r_br.get('new_segments')
                                and not (r_br.get('new_vias') or [])):
                            add_route_to_pcb_data(pcb_data, r_br, debug_lines=config.debug_lines)
                            br_segs = list(r_br.get('new_segments') or [])
                            br_vias = list(r_br.get('new_vias') or [])
                            if (br_segs and not br_vias
                                    and all(s.layer == l_main and s.layer in orig_routable
                                            for s in br_segs)):
                                br_len = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                             for s in br_segs)
                                all_now = [s for s in pcb_data.segments
                                           if s.net_id == net_id and not getattr(s, 'graphic', False)]
                                new_bcu = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                              for s in all_now if s.layer == 'B.Cu')
                                new_plane = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                                for s in all_now if s.layer in protected_layers)
                                new_plane_by_layer = _layer_len_map(all_now, protected_layers)
                                new_pour_cut = _pour_cut_len_by_layer(all_now, zones_by_layer, net_id)
                                plane_safe = (
                                    (new_plane <= old_plane + 0.1)
                                    and all(new_plane_by_layer[pl] <= old_plane_by_layer[pl] + 0.1
                                            for pl in protected_layers)
                                ) if protected_layers else True
                                pour_safe = all(
                                    new_pour_cut[pl] <= old_pour_cut[pl] + 0.1
                                    for pl in zones_by_layer
                                )
                                bcu_safe = (new_bcu <= old_bcu + 0.1) if ('B.Cu' in protected_layers) else True
                                if (plane_safe and pour_safe and bcu_safe
                                        and br_len <= dip_len * 1.5 + 4.0
                                        and _net_component_info(pcb_data, net_id)[0] <= 1
                                        and _blocker_rip_drc_ok(
                                            pcb_data, [(net_id, br_segs, [], config.clearance)],
                                            config, net_clearances)):
                                    _invalidate_pcb_copper_caches(pcb_data)
                                    bump_copper_epoch(pcb_data)
                                    _staged_prox = _stage_proximity_entries(
                                        state, pcb_data, config, [net_id])
                                    _rollback_obs = _atomic_refresh_obstacles(
                                        working_obstacles, net_obstacles_cache,
                                        pcb_data, config, [net_id])
                                    res = routed_results[net_id]
                                    _snap_res = copy.copy(res)
                                    _snap_results_list = list(state.results)
                                    _snap_ext = [
                                        (er, copy.copy(er)) for er in state.results
                                        if er.get('extends') is res
                                    ]
                                    _snap_prox = (
                                        (net_id in state.track_proximity_cache,
                                         state.track_proximity_cache.get(net_id))
                                        if _staged_prox is not None else None
                                    )
                                    try:
                                        _commit_polish_result(
                                            res, net_id, net_name, br_segs, [],
                                            rm_s_ids=rm_s_ids, rm_v_ids=rm_v_ids,
                                            replace_all=False)
                                        if _staged_prox is not None:
                                            state.track_proximity_cache.update(_staged_prox)
                                        _notify_fragility_change(
                                            config, pcb_data,
                                            list(comp_segs) + br_segs,
                                            list(comp_vias))
                                        br_ok = True
                                    except Exception:
                                        _rollback_obs()
                                        res.clear()
                                        res.update(_snap_res)
                                        state.results[:] = _snap_results_list
                                        for er, snap_er in _snap_ext:
                                            er.clear()
                                            er.update(snap_er)
                                        if _snap_prox is not None:
                                            if _snap_prox[0]:
                                                state.track_proximity_cache[net_id] = _snap_prox[1]
                                            else:
                                                state.track_proximity_cache.pop(net_id, None)
                                        raise
                                    vias_saved += len(comp_vias)
                                    bcu_saved_mm += max(0.0, old_bcu - new_bcu)
                                    old_bcu = new_bcu
                                    old_plane = new_plane
                                    old_plane_by_layer = new_plane_by_layer
                                    old_pour_cut = new_pour_cut
                                    if pcb_data.segments is not b_orig_s_ref:
                                        b_orig_s_ref[:] = pcb_data.segments
                                        pcb_data.segments = b_orig_s_ref
                                    if pcb_data.vias is not b_orig_v_ref:
                                        b_orig_v_ref[:] = pcb_data.vias
                                        pcb_data.vias = b_orig_v_ref
                                    branch_improved = True
                                    round_saved = True
                                    break
                    finally:
                        if not br_ok:
                            try:
                                if r_br:
                                    uncommit_dropped_result(pcb_data, r_br)
                            finally:
                                b_orig_s_ref[:] = b_snap_s
                                b_orig_v_ref[:] = b_snap_v
                                pcb_data.segments = b_orig_s_ref
                                pcb_data.vias = b_orig_v_ref
                                if b_had_uvs:
                                    pcb_data._unblock_via_sizes = b_snap_uvs
                                elif hasattr(pcb_data, '_unblock_via_sizes'):
                                    delattr(pcb_data, '_unblock_via_sizes')
                                _invalidate_pcb_copper_caches(pcb_data)
                                bump_copper_epoch(pcb_data)

                if not round_saved:
                    break

            if branch_improved:
                improved_nets += 1
            continue

        orig_segs_ref = pcb_data.segments
        orig_vias_ref = pcb_data.vias
        snap_segs = list(orig_segs_ref)
        snap_vias = list(orig_vias_ref)
        _had_uvs = hasattr(pcb_data, '_unblock_via_sizes')
        _snap_uvs = (
            dict(pcb_data._unblock_via_sizes)
            if _had_uvs and pcb_data._unblock_via_sizes is not None else None
        )
        cur_s_ids = {id(s) for s in cur_segs}
        cur_v_ids = {id(v) for v in cur_vias}

        all_pads_fcu = (
            polish_fcu_cfg is not None
            and all(
                (getattr(p, 'drill', 0) and p.drill > 0)
                or ('F.Cu' in (p.layers or ()))
                or ('*.Cu' in (p.layers or ()))
                for p in pads
            )
        )
        trial_cfgs = ([polish_fcu_cfg] if all_pads_fcu else []) + [polish_cfg]

        accepted = False
        try:
            for cfg_try in trial_cfgs:
                # Ensure clean stripped board & via-size registry before each trial config
                orig_segs_ref[:] = [s for s in snap_segs if id(s) not in cur_s_ids]
                orig_vias_ref[:] = [v for v in snap_vias if id(v) not in cur_v_ids]
                pcb_data.segments = orig_segs_ref
                pcb_data.vias = orig_vias_ref
                if _had_uvs:
                    pcb_data._unblock_via_sizes = (
                        dict(_snap_uvs) if _snap_uvs is not None else None
                    )
                elif hasattr(pcb_data, '_unblock_via_sizes'):
                    delattr(pcb_data, '_unblock_via_sizes')
                _invalidate_pcb_copper_caches(pcb_data)
                bump_copper_epoch(pcb_data)

                trial_routable = (
                    set(cfg_try.routable_layers())
                    if hasattr(cfg_try, 'routable_layers')
                    else {ln for ln, lc in zip(config.layers, cfg_try.layer_costs)
                          if float(lc) >= 0.0}
                ) & orig_routable

                edge_results = []
                route_ok = True
                trial_obs = (
                    working_obstacles.clone_fresh()
                    if hasattr(working_obstacles, 'clone_fresh')
                    else working_obstacles
                )
                prepared_wn = False
                via_cells = None
                try:
                    _, via_cells = prepare_obstacles_inplace(
                        trial_obs, pcb_data, cfg_try, net_id,
                        all_unrouted, routed_net_ids, track_prox, layer_map,
                        net_obstacles_cache, None, None)
                    prepared_wn = True
                    if len(pads) == 2:
                        r_new = route_net_with_obstacles(
                            pcb_data, net_id, cfg_try, trial_obs)
                        if r_new and not r_new.get('failed') and r_new.get('new_segments'):
                            edge_results.append(r_new)
                            add_route_to_pcb_data(pcb_data, r_new, debug_lines=config.debug_lines)
                        else:
                            if r_new:
                                uncommit_dropped_result(pcb_data, r_new)
                            route_ok = False
                    else:
                        num, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
                        steps = 0
                        while num > 1 and steps < len(pads):
                            steps += 1
                            main_cid = _main_component(comp_pads)
                            gaps = []
                            for cid, pts in comp_points.items():
                                if cid == main_cid or cid not in comp_pads:
                                    continue
                                pair = _closest_pair(comp_points[main_cid], pts)
                                if pair is not None:
                                    gaps.append((pair[0], round(pair[1], 3), round(pair[2], 3),
                                                 round(pair[3], 3), round(pair[4], 3), pair, cid))
                            if not gaps:
                                route_ok = False
                                break
                            gaps.sort()
                            _, _, _, _, _, gap, gap_cid = gaps[0]
                            _isl = {(round(x, 3), round(y, 3))
                                    for x, y in comp_points.get(gap_cid, [])}
                            _isl.update((round(p.global_x, 3), round(p.global_y, 3))
                                        for p in comp_pads.get(gap_cid, []))
                            src_o, tgt_o, split_err = get_net_endpoints_anchor_split(
                                pcb_data, net_id, cfg_try,
                                (gap[1], gap[2]), (gap[3], gap[4]),
                                island_points=_isl)
                            if split_err:
                                route_ok = False
                                break
                            src_o = _filter_anchors(src_o, net_id, trial_routable)
                            tgt_o = _filter_anchors(tgt_o, net_id, trial_routable)
                            if not src_o or not tgt_o:
                                route_ok = False
                                break
                            r_new = route_net_with_obstacles(
                                pcb_data, net_id, cfg_try, trial_obs,
                                sources_override=src_o, targets_override=tgt_o)
                            if not r_new or r_new.get('failed') or not r_new.get('new_segments'):
                                if r_new:
                                    uncommit_dropped_result(pcb_data, r_new)
                                route_ok = False
                                break
                            edge_results.append(r_new)
                            add_route_to_pcb_data(pcb_data, r_new, debug_lines=config.debug_lines)
                            num_after, comp_points, comp_pads = _net_component_info(pcb_data, net_id)
                            if num_after >= num:
                                route_ok = False
                                break
                            num = num_after
                        if num > 1:
                            route_ok = False
                finally:
                    _release_trial_obs(trial_obs, working_obstacles, net_id,
                                       net_obstacles_cache, prepared_wn, via_cells)

                if route_ok and edge_results:
                    new_segs = [s for r in edge_results for s in (r.get('new_segments') or [])]
                    new_vias_list = [v for r in edge_results for v in (r.get('new_vias') or [])]
                    new_vias = len(new_vias_list)
                    new_len = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) for s in new_segs)
                    new_bcu = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                  for s in new_segs if s.layer == 'B.Cu')
                    new_plane = sum(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                    for s in new_segs if s.layer in protected_layers)
                    new_plane_by_layer = _layer_len_map(new_segs, protected_layers)
                    new_pour_cut = _pour_cut_len_by_layer(new_segs, zones_by_layer, net_id)

                    vias_better = new_vias < old_vias
                    bcu_better = (
                        new_vias == old_vias
                        and ((old_plane - new_plane >= 3.0)
                             or (len(config.layers) == 2 and old_bcu - new_bcu >= 3.0))
                    )
                    plane_safe = (
                        (new_plane <= old_plane + 0.1)
                        and all(new_plane_by_layer[pl] <= old_plane_by_layer[pl] + 0.1
                                for pl in protected_layers)
                    ) if protected_layers else True
                    pour_safe = all(
                        new_pour_cut[pl] <= old_pour_cut[pl] + 0.1
                        for pl in zones_by_layer
                    )
                    bcu_safe = (
                        (new_bcu <= old_bcu + 0.1)
                        if ('B.Cu' in protected_layers)
                        else True
                    )
                    segs_legal = bool(new_segs) and all(
                        s.layer in trial_routable for s in new_segs
                    )
                    vias_legal = (
                        (not new_vias_list)
                        if (cfg_try is polish_fcu_cfg)
                        else _vias_layers_legal(
                            new_vias_list, new_segs, pads,
                            trial_routable, config.layers)
                    )
                    if ((vias_better or bcu_better)
                            and segs_legal
                            and vias_legal
                            and plane_safe
                            and pour_safe
                            and bcu_safe
                            and new_len <= old_len * 1.35 + 5.0
                            and _net_component_info(pcb_data, net_id)[0] <= 1
                            and _blocker_rip_drc_ok(
                                pcb_data, [(net_id, new_segs, new_vias_list, config.clearance)],
                                config, net_clearances)):
                        _invalidate_pcb_copper_caches(pcb_data)
                        bump_copper_epoch(pcb_data)
                        _staged_prox = _stage_proximity_entries(
                            state, pcb_data, config, [net_id])
                        _rollback_obs = _atomic_refresh_obstacles(
                            working_obstacles, net_obstacles_cache,
                            pcb_data, config, [net_id])
                        res = routed_results[net_id]
                        _snap_res = copy.copy(res)
                        _snap_results_list = list(state.results)
                        _snap_ext = [
                            (er, copy.copy(er)) for er in state.results
                            if er.get('extends') is res
                        ]
                        _snap_prox = (
                            (net_id in state.track_proximity_cache,
                             state.track_proximity_cache.get(net_id))
                            if _staged_prox is not None else None
                        )
                        try:
                            _commit_polish_result(
                                res, net_id, net_name, new_segs, new_vias_list,
                                replace_all=True)
                            if _staged_prox is not None:
                                state.track_proximity_cache.update(_staged_prox)
                            _notify_fragility_change(
                                config, pcb_data,
                                list(cur_segs) + new_segs,
                                list(cur_vias) + new_vias_list)
                            if pcb_data.segments is not orig_segs_ref:
                                orig_segs_ref[:] = pcb_data.segments
                                pcb_data.segments = orig_segs_ref
                            if pcb_data.vias is not orig_vias_ref:
                                orig_vias_ref[:] = pcb_data.vias
                                pcb_data.vias = orig_vias_ref
                            accepted = True
                        except Exception:
                            _rollback_obs()
                            res.clear()
                            res.update(_snap_res)
                            state.results[:] = _snap_results_list
                            for er, snap_er in _snap_ext:
                                er.clear()
                                er.update(snap_er)
                            if _snap_prox is not None:
                                if _snap_prox[0]:
                                    state.track_proximity_cache[net_id] = _snap_prox[1]
                                else:
                                    state.track_proximity_cache.pop(net_id, None)
                            raise
                        improved_nets += 1
                        vias_saved += (old_vias - new_vias)
                        bcu_saved_mm += max(0.0, old_bcu - new_bcu)
                        break

                for r in edge_results:
                    uncommit_dropped_result(pcb_data, r)
        finally:
            if not accepted:
                orig_segs_ref[:] = snap_segs
                orig_vias_ref[:] = snap_vias
                pcb_data.segments = orig_segs_ref
                pcb_data.vias = orig_vias_ref
                if _had_uvs:
                    pcb_data._unblock_via_sizes = _snap_uvs
                elif hasattr(pcb_data, '_unblock_via_sizes'):
                    delattr(pcb_data, '_unblock_via_sizes')
                _invalidate_pcb_copper_caches(pcb_data)
                bump_copper_epoch(pcb_data)

    elapsed = round(time.time() - pass_start, 2)
    if improved_nets:
        print(f"High-via polish (R2-3): improved {improved_nets}/{attempted} net(s) "
              f"(-{vias_saved} vias, -{bcu_saved_mm:.1f} mm B.Cu, {elapsed:.1f}s)")
    return {
        'attempted': attempted,
        'improved': improved_nets,
        'vias_saved': vias_saved,
        'bcu_saved_mm': round(bcu_saved_mm, 2),
        'time': elapsed,
    }

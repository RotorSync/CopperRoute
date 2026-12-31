"""
Route modification utilities for PCB routing.

Functions for adding/removing routes from PCB data and cleaning up
self-intersecting or redundant segments.
"""
from __future__ import annotations

import math
import sys
import os
from typing import Dict, List, NamedTuple, Optional, Tuple

from kicad_parser import PCBData, Segment, Via, is_immutable_copper
from routing_utils import pos_key, POSITION_DECIMALS, into_pad_frame_point
from geometry_utils import point_to_segment_distance

# Read once at import: both are checked inside per-segment cleanup loops (hot).
_COLLAPSE_DEBUG = os.environ.get('KICAD_COLLAPSE_DEBUG')
_PRUNE_CONN_VERIFY = os.environ.get('PRUNE_CONN_VERIFY')


def _locked(item) -> bool:
    """KiCad `(locked yes)` copper (#521), or copper a `sense:` group holds
    (#1279, kicad_parser.is_immutable_copper). Every subtractive or rewriting
    cleanup pass treats it exactly as it treats input copper under
    keep_input_copper -- it anchors the models but is never removed, split,
    moved or re-bent -- whether or not keep_input_copper is set (#1261).
    This run never creates such copper, so a locked item is input copper."""
    return is_immutable_copper(item)


def _point_anchored(x: float, y: float, layer: str, via_pts, pad_pts,
                    seg_index, cell: float, ignore_seg, tol: float) -> bool:
    """A segment endpoint is anchored if it lands on a same-net via (vias span
    layers), on a same-net pad (on a shared layer), or in the middle of another
    same-net segment on the same layer (a T-junction). Anchored endpoints are
    real connections, never dead ends.

    ``seg_index`` is a grid {(layer, cell_x, cell_y): [segments]} (each segment
    bucketed into the cells its bbox covers); the T-junction test scans only the
    3x3 cells around (x, y) instead of every same-net segment -- the interaction
    radius (a trace half-width + tol) is well under one cell, so no landing is
    missed. Without it this was O(endpoints x segments), the plane sweep's cost."""
    # A pad/via anchors a segment endpoint only when the segment's copper actually
    # reaches the pad/via copper: dist < (pad|via)_half + seg_half. The old fixed
    # +0.05 slop anchored a near-miss -- a fine-track (0.0889mm) plane-repair stub
    # that stopped 0.049mm OUTSIDE a 0.27mm BGA ball, its copper 0.0045mm short of
    # touching -- so a useless, GND-grazing dead-end stub was never swept (#209/#216).
    # Tying the slop to the segment's own half-width keeps wide power traces lenient
    # while a fine stub must genuinely reach the copper; the _safe_prune_net
    # connectivity gate still backstops any real connection this would flag.
    seg_half = (getattr(ignore_seg, 'width', 0.0) or 0.0) / 2.0
    for vx, vy, vsize in via_pts:
        if math.hypot(x - vx, y - vy) < vsize / 2 + seg_half:
            return True
    for px, py, psize, players in pad_pts:
        on_layer = (not players) or layer in players or any('*' in L for L in players)
        if on_layer and math.hypot(x - px, y - py) < psize / 2 + seg_half:
            return True
    ig_ends = (((ignore_seg.start_x, ignore_seg.start_y),
                (ignore_seg.end_x, ignore_seg.end_y)) if ignore_seg is not None else ())
    bx, by = int(x // cell), int(y // cell)
    seen = set()
    for gx in (bx - 1, bx, bx + 1):
        for gy in (by - 1, by, by + 1):
            for s in seg_index.get((layer, gx, gy), ()):
                if s is ignore_seg or id(s) in seen:
                    continue
                seen.add(id(s))
                # Skip a segment that shares a vertex with ignore_seg: a dead-end stub
                # that bends sharply lands its loose end near its OWN chain-neighbour,
                # and that fold is not a real T-junction onto independent copper --
                # counting it kept a useless GND-grazing plane-repair stub un-swept
                # (#209/#216 lpddr4 C30.2).
                if any((abs(s.start_x - ax) < tol and abs(s.start_y - ay) < tol) or
                       (abs(s.end_x - ax) < tol and abs(s.end_y - ay) < tol)
                       for ax, ay in ig_ends):
                    continue
                dx = s.end_x - s.start_x
                dy = s.end_y - s.start_y
                seg_len_sq = dx * dx + dy * dy
                if seg_len_sq < 1e-9:
                    continue
                t = ((x - s.start_x) * dx + (y - s.start_y) * dy) / seg_len_sq
                # Strictly interior (endpoints are handled by the degree count) so a
                # shared endpoint isn't double-counted as a T-junction. Interior is
                # a distance from both ends, not a fraction of the length (#1186).
                if not lands_on_interior(t, seg_len_sq, tol):
                    continue
                cx = s.start_x + t * dx
                cy = s.start_y + t * dy
                # A landing anywhere within the trace's copper (half-width) is a real
                # connection; use the wider of tol and the trace half-width so a stub
                # landing inside a wide power trace is not mistaken for a dead end.
                if math.hypot(x - cx, y - cy) < max(tol, getattr(s, 'width', 0.0) / 2 + 0.025):
                    return True
    return False


def prune_dead_end_segments(prunable: List[Segment], anchor_segments: List[Segment] = None,
                            vias: List = None, pads: List = None,
                            tol: float = 0.05,
                            keep_terminal_escapes: bool = True,
                            fill_anchor=None) -> Tuple[List[Segment], List[Segment]]:
    """Iteratively drop a net's dead-end segments (issue #84).

    A dead end is a segment endpoint of degree 1 -- no other same-net segment
    endpoint coincides with it on its layer -- that also does not land on a pad,
    a via, or the interior of another same-net segment (a T-junction). Such an
    endpoint connects nothing, so the segment is dead copper: a tap tail left
    when the branch it fed was superseded, a stub a net routed away from, a
    fragment orphaned by rip-and-reroute. Removing it can never disconnect the
    net (the other end stays joined to the rest), and it exposes the next
    segment of a spur chain, so this iterates to a fixpoint.

    This is the whole-net post-route dead-end trim (#84): it removes dead ends of
    any length and unwinds whole spurs (the per-commit ``collapse_appendices``
    short-spur pass it superseded was removed as redundant in #148).

    Args:
        prunable: segments eligible for removal (one net).
        anchor_segments: extra same-net segments that count toward junctions /
            T-anchoring but are never removed (e.g. original file copper that the
            output writer cannot delete). Endpoints shared with these are kept.
        vias, pads: same-net vias / pads that anchor an endpoint.
        tol: proximity tolerance (mm) for the on-segment / coincidence tests.

    Returns ``(kept, removed)`` from ``prunable``; ``anchor_segments`` are never
    returned (they were never candidates).
    """
    anchor_segments = anchor_segments or []
    via_pts = [(v.x, v.y, getattr(v, 'size', 0.6)) for v in (vias or [])]
    pad_pts = []
    for p in (pads or []):
        px = getattr(p, 'global_x', getattr(p, 'x', 0.0))
        py = getattr(p, 'global_y', getattr(p, 'y', 0.0))
        psize = max(getattr(p, 'size_x', 0.5), getattr(p, 'size_y', 0.5))
        pad_pts.append((px, py, psize, getattr(p, 'layers', [])))

    def key(x, y, layer):
        return (round(x, 3), round(y, 3), layer)

    from collections import defaultdict
    _CELL = 1.0
    kept = list(prunable)
    removed = []
    changed = True
    while changed:
        changed = False
        all_segs = kept + anchor_segments
        degree = {}
        seg_index = defaultdict(list)
        for s in all_segs:
            degree[key(s.start_x, s.start_y, s.layer)] = \
                degree.get(key(s.start_x, s.start_y, s.layer), 0) + 1
            degree[key(s.end_x, s.end_y, s.layer)] = \
                degree.get(key(s.end_x, s.end_y, s.layer), 0) + 1
            lo_x = int(min(s.start_x, s.end_x) // _CELL); hi_x = int(max(s.start_x, s.end_x) // _CELL)
            lo_y = int(min(s.start_y, s.end_y) // _CELL); hi_y = int(max(s.start_y, s.end_y) // _CELL)
            for cx in range(lo_x, hi_x + 1):
                for cy in range(lo_y, hi_y + 1):
                    seg_index[(s.layer, cx, cy)].append(s)

        survivors = []
        for s in kept:
            sk = key(s.start_x, s.start_y, s.layer)
            ek = key(s.end_x, s.end_y, s.layer)
            start_free = (degree[sk] == 1 and
                          not _point_anchored(s.start_x, s.start_y, s.layer,
                                              via_pts, pad_pts, seg_index, _CELL, s, tol)
                          and not (fill_anchor is not None
                                   and fill_anchor(s.start_x, s.start_y, s.layer)))
            end_free = (degree[ek] == 1 and
                        not _point_anchored(s.end_x, s.end_y, s.layer,
                                            via_pts, pad_pts, seg_index, _CELL, s, tol)
                        and not (fill_anchor is not None
                                 and fill_anchor(s.end_x, s.end_y, s.layer)))
            remove = False
            if start_free and end_free:
                remove = True                      # isolated fragment
            elif start_free or end_free:
                # Exactly one free end. The rooted end is either a junction
                # (degree >= 2 -- a spur hanging off the through-path) or a
                # degree-1 pad/via anchor (the net's escape stub).
                root = ek if start_free else sk
                if degree[root] >= 2:
                    remove = True                  # spur off the through-path
                elif not keep_terminal_escapes:
                    # Whole branch back to a pad/via is dead (the chain unwound to
                    # here). It is a dead antenna -- the pad/via connects nothing
                    # through it -- so removing it cannot change connectivity. The
                    # per-commit pass keeps these (the net may still be routing);
                    # the final sweep removes them.
                    remove = True
            if remove:
                removed.append(s)
                changed = True
            else:
                survivors.append(s)
        kept = survivors
    return kept, removed


# Width clamp for the STRICT connectivity gate (#322): overlap connectivity
# is width-dependent (endpoint caps touch when gap < (w1+w2)/2), so a fat
# power track grades "connected" across a 0.28mm hole in its own chain. For
# REMOVAL decisions the cleanup passes also grade a width-clamped twin of the
# net -- 0.02mm keeps quantization-level coincidence (<=10um slack per end,
# matching the cycle prune's tol and SOFT_JOINT_MIN_GAP) while cap lenses and
# wide T-slop no longer count. Grading/checker semantics are untouched: this
# is deliberately asymmetric (measure reality physically; refuse to ship
# fragility). See issue #322 (smartknob +5V: mid-chain removals each passed
# the overlap gate until 5 pads were genuinely disconnected).
from connectivity import (COINCIDENCE_TOL, endpoint_reaches_pad,
                          endpoint_reaches_via, lands_on_interior)
_STRICT_GATE_WIDTH = COINCIDENCE_TOL  # one constant (#320): strict twin gate width


def _strict_conn_graph(net_id, universe, vias, pads, zones,
                       zone_credit_validator=None, pcb_data=None):
    """check_net_connectivity graph over width-clamped copies of ``universe``
    (same order, so analyze_conn_excluding indices are interchangeable with
    the physical graph's). Returns (result_dict, graph_or_None)."""
    import copy as _copy
    from check_connected import check_net_connectivity
    clamped = []
    for s in universe:
        c = _copy.copy(s)
        c.width = min(c.width, _STRICT_GATE_WIDTH)
        clamped.append(c)
    r = check_net_connectivity(net_id, clamped, vias, pads, zones,
                               return_graph=True,
                               zone_credit_validator=zone_credit_validator,
                               pcb_data=pcb_data)
    return r, r.get('graph')


def _base_disconnected_component_ids(graph, base_result_pads=None):
    """Segment ids protected because their component holds a pad the model
    could NOT prove connected even with all copper present.

    The subtractive gates compare disconnected-pad COUNTS before/after a
    removal; when a pad is already counted disconnected in BASE (e.g. the
    fill validator denies zone credit in a dense pocket where fill in fact
    reaches), removing its tap keeps the count unchanged and the gate waves
    it through -- Andy's Q2 GND stubs, round two. Such pads' entire copper
    components are off-limits instead: that copper is their only hope.

    Returns a set of ROOTS in the graph's union-find id space; callers test
    segment i via uf.find(2*i)."""
    from check_connected import analyze_conn_excluding
    from geometry_utils import UnionFind
    if not graph:
        return set(), None
    uf = UnionFind()
    for a, b in graph.get('edges', []):
        uf.union(a, b)
    base = analyze_conn_excluding(graph, ())
    disc = base.get('disconnected_pads') or []
    if not disc:
        return set(), uf
    disc_keys = {(round(x, 3), round(y, 3)) for (x, y, _l, _r) in disc}
    roots = set()
    reprs = graph.get('pad_index_repr', {})
    locs = graph.get('pad_locations', [])
    pad_ids = graph.get('pad_ids', [])
    # pad_locations parallels pad_ids (per-layer points); map back to roots
    for pid, (x, y, _layer, _ref) in zip(pad_ids, locs):
        if (round(x, 3), round(y, 3)) in disc_keys:
            roots.add(uf.find(pid))
    return roots, uf


def _safe_prune_net(net_id, prunable, vias, pads, zones,
                    anchor_segments=None, aggressive=False, tol=None,
                    zone_credit_validator=None, fill_anchor_validator=None,
                    pcb_data=None):
    """Prune a net's dead ends, but never at the cost of pad connectivity.

    prune_dead_end_segments works on an endpoint-coincidence model that does not
    know about zones (a segment ending on a plane is connected) or segment
    overlap, so on its own it can remove copper that actually carries a pad to a
    plane. This gates it against check_net_connectivity (the authoritative
    union-find the connectivity checker uses).

    Removing any subset of genuinely-dead copper is independently connectivity-
    safe, so rather than accept-or-revert the whole net, each flagged segment is
    validated on its own: drop it only if doing so does not raise the net's
    disconnected-pad count. A dead-end that actually lands on a plane (the
    geometric model's blind spot) fails that check and is kept, while the net's
    true dead ends are still removed. Returns ``(kept_prunable, removed)``.
    """
    if tol is None:
        from connectivity import COINCIDENCE_TOL
        tol = COINCIDENCE_TOL  # #320: the one strict coincidence tolerance
    # #479 duodyne C12: an endpoint landing on ANY same-net fill (whatever
    # fill COMPONENT the model assigns it) is an anchor, never a dead end.
    # Without this, a model fill-split (our pour model diverging from
    # KiCad's) marks a strap-served pad disconnected in the BASE count, and
    # the per-candidate gate below then happily unwinds the strap "without
    # raising the count" -- converting a grading false-negative into real
    # board damage (the cleanup trimmed 144 live gate-repair segments).
    # Over-keeping a genuinely dead fill-touching stub is harmless copper.
    # Anchoring wants the OPPOSITE conservatism from crediting: the credit
    # validator's 0.25mm interior margin (bitaxe Q2 over-credit guard) makes
    # a strap landed on a narrow fill neck read as UN-anchored and the whole
    # join chain unwinds (duodyne fill-path joins: 64 -> 8 emitted segs).
    # Callers pass a near-zero-margin validator for anchoring; the credit
    # validator stays the fallback.
    _fa = fill_anchor_validator or zone_credit_validator
    _, candidates = prune_dead_end_segments(prunable, anchor_segments=anchor_segments,
                                            vias=vias, pads=pads, tol=tol,
                                            keep_terminal_escapes=not aggressive,
                                            fill_anchor=_fa)
    if not candidates:
        return prunable, []

    from collections import defaultdict
    from check_connected import check_net_connectivity, analyze_conn_excluding
    anchor = anchor_segments or []

    # Every trial below is (anchor + prunable) minus some prunable segments, so
    # build the expensive spatial union graph ONCE and re-evaluate each trial by
    # dropping the excluded segments' edges instead of a full-net rebuild --
    # O(net + trials) instead of O(net x trials), the same cached-graph fast
    # path as prune_grazing_segments (#263; this dead-end sweep was ~60% of a
    # daisho plane-repair run on its 18k-segment GND net). PRUNE_CONN_VERIFY=1
    # checks every fast-path count against a real recompute.
    universe = anchor + list(prunable)
    graph = check_net_connectivity(
        net_id, universe, vias, pads, zones, return_graph=True,
        zone_credit_validator=zone_credit_validator,
        pcb_data=pcb_data).get('graph')
    # Strict twin (#322): removals must ALSO not worsen coincidence-level
    # connectivity, or fat-cap lenses let a chain be chipped hole by hole.
    _, graph_strict = _strict_conn_graph(
        net_id, universe, vias, pads, zones,
        zone_credit_validator=zone_credit_validator, pcb_data=pcb_data)
    seg_pos = {id(s): i for i, s in enumerate(universe)}
    prunable_ids = [id(s) for s in prunable]
    _verify = _PRUNE_CONN_VERIFY

    def disconnected(segs):
        """(physical, strict) disconnected-pad counts with only ``segs`` of the
        prunable kept, and that state's strict (union-find, excluded universe
        indices) for ``splits`` -- None without a strict graph."""
        if graph is not None:
            keep = {id(s) for s in segs}
            excl = {seg_pos[pid] for pid in prunable_ids if pid not in keep}
            n = len(analyze_conn_excluding(graph, excl)['disconnected_pads'])
            if _verify:
                ref = len(check_net_connectivity(
                    net_id, anchor + segs, vias, pads, zones,
                    zone_credit_validator=zone_credit_validator,
                    pcb_data=pcb_data)['disconnected_pads'])
                assert n == ref, \
                    f"safe-prune fast-path mismatch: net {net_id} ({n} vs {ref})"
            if graph_strict is None:
                return (n, 0), None
            ts = analyze_conn_excluding(graph_strict, excl, return_uf=True)
            return (n, len(ts['disconnected_pads'])), (ts['uf'], excl)
        return (len(check_net_connectivity(
            net_id, anchor + segs, vias, pads, zones,
            zone_credit_validator=zone_credit_validator,
            pcb_data=pcb_data)['disconnected_pads']), 0), None

    def splits(state, trial):
        """True when a removal breaks one of the accepted ``state``'s strict
        copper components into pieces (#1227). A dead end hangs off the copper
        at ONE end, so removing it never splits anything; a segment that does
        split is carrying copper on both sides. The pad counts cannot see this
        once the strict base is already split: a route committed with a
        0.022mm hole of its own (strictly open) unwinds from the hole back to
        its pad, the hole's bridge is rejected, and the fine-track steps behind
        it each passed the physical gate on their neighbours' cap overlap --
        11 of 18 segments chipped out, segment-endpoint-gap on every stump.
        Compared against the CURRENT state, not the base: removing an island
        lowers the component count, which must not pay for a split.

        Only the removal's boundary is read: every surviving point of a
        component the removal touches still reaches a surviving NEIGHBOUR of a
        removed point (the step before its path first meets one), so the
        component split iff those neighbours land in different pieces -- exact,
        and O(removed) rather than O(net) per trial."""
        if state is None or trial is None:
            return False
        uf_s, excl_s = state
        uf_t, excl_t = trial
        gone = set()
        for i in excl_t - excl_s:
            gone.add(2 * i)
            gone.add(2 * i + 1)
        piece = {}
        for p in gone:
            for u in strict_adj.get(p, ()):
                if u in gone or (u < n_seg_points and (u >> 1) in excl_t):
                    continue
                t = uf_t.find(u)
                if piece.setdefault(uf_s.find(u), t) != t:
                    return True
        return False

    strict_adj = defaultdict(list)
    n_seg_points = 2 * len(universe)
    for _a, _b in (graph_strict or {}).get('edges', ()):
        strict_adj[_a].append(_b)
        strict_adj[_b].append(_a)

    base, strict_state = disconnected(list(prunable))
    # Protect components of base-disconnected pads (see helper docstring):
    # index space here is the UNIVERSE list (anchor + prunable).
    _prot_roots, _prot_uf = _base_disconnected_component_ids(graph)
    if _prot_roots and _prot_uf is not None:
        _keep_ids = set()
        for _i, _s in enumerate(universe):
            if _prot_uf.find(2 * _i) in _prot_roots:
                _keep_ids.add(id(_s))
        if _keep_ids:
            candidates = [c for c in candidates if id(c) not in _keep_ids]
    kept = list(prunable)
    kept_ids = {id(s) for s in kept}
    removed = []
    # Removing a dead end can expose its neighbour as a new dead end (a chain
    # unwinds one segment at a time), so iterate: re-derive candidates from what
    # is left until a full pass removes nothing. A candidate whose removal would
    # strand a pad stays load-bearing no matter what other dead copper goes, so
    # cache those rejections and never re-test them (keeps it O(dead ends) and
    # guarantees termination). A split rejection is just as permanent:
    # candidates come leaf-first, so whatever the candidate still carries was
    # tried before it and kept.
    #
    # Fast path: try dropping the WHOLE round's candidate batch with one
    # connectivity check. Dead-end removal is monotonic -- removing copper never
    # reconnects a pad -- so if dropping every candidate strands no pad, then so
    # does every subset, and the batch result is identical to validating one at a
    # time (leaf-first, each removal a leaf, so none splits either). This turns
    # the plane sweep on a big pour net (hundreds of tap dead ends x a full-net
    # union-find each) from O(dead ends) checks into ~O(rounds). Only when the
    # batch DOES strand a pad or split copper do we fall back to per-candidate to
    # find the load-bearing one(s).
    def accept(d, st):
        return d[0] <= base[0] and d[1] <= base[1] and not splits(strict_state, st)

    rejected = set()
    while True:
        active = [c for c in candidates
                  if id(c) not in rejected and id(c) in kept_ids]
        if not active:
            break
        aids = {id(c) for c in active}
        trial_all = [s for s in kept if id(s) not in aids]
        _d, _st = disconnected(trial_all)
        if accept(_d, _st):
            kept = trial_all
            strict_state = _st
            kept_ids = {id(s) for s in kept}
            removed.extend(active)
        else:
            progress = False
            for c in active:
                trial = [s for s in kept if s is not c]
                _d, _st = disconnected(trial)
                if accept(_d, _st):
                    kept = trial
                    strict_state = _st
                    kept_ids.discard(id(c))
                    removed.append(c)
                    progress = True
                else:
                    rejected.add(id(c))
            if not progress:
                break
        _, candidates = prune_dead_end_segments(kept, anchor_segments=anchor_segments,
                                                vias=vias, pads=pads, tol=tol,
                                                keep_terminal_escapes=not aggressive,
                                                fill_anchor=_fa)
    return kept, removed


def _pad_corner_radius_mod(pad):
    """Corner radius for the rounded-rect pad model (matches check_drc's
    point_to_pad_distance): circle/oval -> min(half), roundrect -> rratio*min,
    rect/custom -> 0. Custom pads keep the conservative bbox (their real
    outline is a polygon)."""
    sx = pad.size_x; sy = pad.size_y
    shape = getattr(pad, 'shape', 'rect')
    if shape in ('circle', 'oval'):
        return min(sx, sy) / 2.0
    if shape == 'roundrect':
        rr = getattr(pad, 'roundrect_rratio', 0.0) or 0.0
        return rr * min(sx, sy)
    return 0.0


def _nearest_pad_copper_point(px: float, py: float, pad, layer=None):
    """Exact (closest_point, distance) from (px, py) to pad copper, using
    `pad_copper_polygons(pad, layer=layer)` when polygon-backed (custom or
    trapezoid_layer_specs), else `_nearest_pad_point`."""
    from check_drc import pad_copper_polygons
    from obstacle_map import point_in_polygon
    polys = pad_copper_polygons(pad, layer=layer)
    if not polys:
        return _nearest_pad_point(px, py, pad)
    best_d = float('inf')
    best_pt = (pad.global_x, pad.global_y)
    for ring in polys:
        if len(ring) < 3:
            continue
        if point_in_polygon(px, py, ring):
            return (px, py), 0.0
        rn = len(ring)
        for i in range(rn):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % rn]
            dx, dy = bx - ax, by - ay
            l2 = dx * dx + dy * dy
            if l2 <= 1e-18:
                cx, cy = ax, ay
            else:
                t = ((px - ax) * dx + (py - ay) * dy) / l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                cx, cy = ax + t * dx, ay + t * dy
            d = math.hypot(px - cx, py - cy)
            if d < best_d:
                best_d = d
                best_pt = (cx, cy)
    if best_d == float('inf'):
        return _nearest_pad_point(px, py, pad)
    return best_pt, best_d


def _segment_to_pad_copper_distance(x1: float, y1: float, x2: float, y2: float, pad, layer=None) -> float:
    """Exact edge distance from segment (x1,y1)-(x2,y2) to pad copper, using
    `pad_copper_polygons(pad, layer=layer)` when polygon-backed (custom or
    trapezoid_layer_specs), else rotated `segment_to_rect_distance`."""
    from check_drc import pad_copper_polygons, segment_to_rect_distance
    polys = pad_copper_polygons(pad, layer=layer)
    if not polys:
        rx1, ry1 = into_pad_frame_point(x1, y1, pad)
        rx2, ry2 = into_pad_frame_point(x2, y2, pad)
        d, _ = segment_to_rect_distance(rx1, ry1, rx2, ry2, pad.global_x, pad.global_y,
                                        pad.size_x / 2, pad.size_y / 2)
        return d
    from obstacle_map import point_in_polygon
    from geometry_utils import segment_to_segment_distance
    best_d = float('inf')
    for ring in polys:
        if len(ring) < 3:
            continue
        if point_in_polygon(x1, y1, ring) or point_in_polygon(x2, y2, ring):
            return 0.0
        rn = len(ring)
        for i in range(rn):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % rn]
            d = segment_to_segment_distance(x1, y1, x2, y2, ax, ay, bx, by)
            if d < best_d:
                best_d = d
                if best_d <= 0.0:
                    return 0.0
    if best_d == float('inf'):
        rx1, ry1 = into_pad_frame_point(x1, y1, pad)
        rx2, ry2 = into_pad_frame_point(x2, y2, pad)
        d, _ = segment_to_rect_distance(rx1, ry1, rx2, ry2, pad.global_x, pad.global_y,
                                        pad.size_x / 2, pad.size_y / 2)
        return d
    return best_d


def _nearest_pad_point(px, py, pad):
    """Nearest point on a pad's copper outline to (px, py), and the gap.

    Uses the SAME rounded-rect model as check_drc's point_to_pad_distance
    (circle/oval/roundrect pads get their corner radius; rect/custom keep the
    sharp bbox), so the nudge's shortfall estimate matches what DRC grades.
    The old sharp-bbox-only version over-estimated the gap to a round BGA ball
    by up to (sqrt(2)-1)*r at the corner -- a via 16um inside a ball's clearance
    read as 88um short, beyond the nudge cap, so a fixable graze shipped."""
    cx, cy = pad.global_x, pad.global_y
    rot = math.radians(getattr(pad, 'rect_rotation', 0.0) or 0.0)
    ca, sa = math.cos(-rot), math.sin(-rot)
    # into pad-local frame
    lx = (px - cx) * ca - (py - cy) * sa
    ly = (px - cx) * sa + (py - cy) * ca
    hx, hy = pad.size_x / 2, pad.size_y / 2
    cr = _pad_corner_radius_mod(pad)
    if cr > 0:
        # Rounded rect: clamp to the inner rect (half-extents shrunk by cr),
        # then push out to the arc radius when in a corner region.
        ihx, ihy = hx - cr, hy - cr
        clx = max(-ihx, min(ihx, lx))
        cly = max(-ihy, min(ihy, ly))
        # If the clamped point is at an inner corner, the nearest outline point
        # is on the arc: extend from the corner centre by cr.
        if abs(lx) > ihx and abs(ly) > ihy:
            ddx = lx - clx
            ddy = ly - cly
            dd = math.hypot(ddx, ddy)
            if dd > 1e-12:
                clx += ddx / dd * cr
                cly += ddy / dd * cr
            else:
                clx += cr
                cly += cr
        else:
            # FLAT-EDGE branch. The inner-rect clamp above is only correct
            # while the point is inside the inner rect on that axis; on a
            # full-radius pad (oval / circle, where hy == cr) the inner
            # half-extent collapses to 0 and the clamp pins the coordinate to
            # the CENTERLINE, so the "nearest point" lands in the middle of
            # the pad and the gap is over-estimated by up to hy. Measured on
            # glasgow_revC: an oval GND pad 1.0x0.28 (cr = 0.14) read a via
            # 0.35mm away as a 0.35mm gap when the true edge-to-edge distance
            # is 0.21mm -- the nudge saw a clear via where check_drc saw a
            # 0.020mm violation, so the graze shipped. Re-clamp to the FULL
            # half-extents on any axis the point lies outside the inner rect.
            if abs(lx) > ihx:
                clx = max(-hx, min(hx, lx))
            if abs(ly) > ihy:
                cly = max(-hy, min(hy, ly))
    else:
        clx = max(-hx, min(hx, lx))
        cly = max(-hy, min(hy, ly))
    # back to board frame
    ca2, sa2 = math.cos(rot), math.sin(rot)
    tx = cx + clx * ca2 - cly * sa2
    ty = cy + clx * sa2 + cly * ca2
    return (tx, ty), math.hypot(px - tx, py - ty)


def _duplicate_connector(px: float, py: float, tx: float, ty: float,
                         segs, tol: float = COINCIDENCE_TOL) -> bool:
    """True if a same-net segment in ``segs`` already directly joins (px,py) and
    (tx,ty) on this layer.

    snap_stub_gaps treats a degree-1 endpoint as a loose stub even when a via /
    TH pad anchors it to another layer, so it can try to bridge that endpoint to
    copper it is ALREADY joined to -- adding a segment coincident with an existing
    one. That duplicate is a degenerate 2-edge cycle, which prune_redundant_cycles
    then "breaks" by deleting load-bearing copper, silently disconnecting the pad
    (issue #209, free_dap +3V3 IC2.13). Such a connector is always redundant (the
    join already exists), so suppressing it can never disconnect anything -- unlike
    skipping the endpoint outright, which can drop a genuinely load-bearing snap."""
    for s in segs:
        a = (abs(s.start_x - px) < tol and abs(s.start_y - py) < tol and
             abs(s.end_x - tx) < tol and abs(s.end_y - ty) < tol)
        b = (abs(s.start_x - tx) < tol and abs(s.start_y - ty) < tol and
             abs(s.end_x - px) < tol and abs(s.end_y - py) < tol)
        if a or b:
            return True
    return False


def _own_net_npth_hole_dist(pcb_data, net_id, x1, y1, x2, y2) -> float:
    """Distance from segment (x1,y1)-(x2,y2) to the drill of any SAME-net
    UNPLATED pad. inf when there is none.

    The foreign-hole scan deliberately skips own-net holes, because a plated
    own-net barrel IS this net's copper. An unplated one is not copper at all
    (#328) -- it is a hole, and a track crossing it is a fab defect no
    clearance check was looking at."""
    from kicad_parser import pad_drill_capsule
    pbn = pcb_data.pads_by_net
    if getattr(pcb_data, '_foreign_seg_arr_trust', False):
        _npth_c = getattr(pcb_data, '_own_npth_caps_cache', None)
        _npth_key = (id(pbn), len(pbn), getattr(pcb_data, '_copper_epoch', 0))
        if _npth_c is None or _npth_c[0] != _npth_key:
            _caps_by_net = {}
            for _pads_n in pbn.values():
                for _pad_n in _pads_n:
                    if getattr(_pad_n, 'pad_type', '') != 'np_thru_hole':
                        continue
                    (_ax, _ay), (_bx, _by), _rad = pad_drill_capsule(_pad_n)
                    if _rad <= 0.0:
                        continue
                    _nid_n = getattr(_pad_n, 'net_id', 0)
                    _caps_by_net.setdefault(_nid_n, []).append((_ax, _ay, _bx, _by, _rad))
            _npth_c = (_npth_key, _caps_by_net)
            try:
                pcb_data._own_npth_caps_cache = _npth_c
            except Exception:
                pass
        _caps = _npth_c[1].get(net_id)
        if not _caps:
            return float('inf')
        best = float('inf')
        for ax, ay, bx, by, radius in _caps:
            d_cap = _seg_seg_min_dist(x1, y1, x2, y2, ax, ay, bx, by) - radius
            if d_cap < best:
                best = d_cap
        return best
    best = float('inf')
    for pad in pbn.get(net_id, ()):
        if getattr(pad, 'pad_type', '') != 'np_thru_hole':
            continue
        if getattr(pad, 'net_id', 0) != net_id:
            continue          # foreign NPTH holes: the foreign scan has them
        # Exact capsule distance (handles both circular drills and milled slots
        # without circle-sampling error -- Codex R3 #4).
        (ax, ay), (bx, by), radius = pad_drill_capsule(pad)
        if radius <= 0.0:
            continue
        d_cap = _seg_seg_min_dist(x1, y1, x2, y2, ax, ay, bx, by) - radius
        if d_cap < best:
            best = d_cap
    return best


def _sense_copper(item) -> bool:
    """#1279: copper the bridging passes (close_soft_joints, snap_stub_gaps)
    never join by geometry -- a protected Kelvin sense branch's member copper
    and sense pads (`sense`), and the member copper of any `sense:` group the
    board holds (`held_by`). Same-net copper is invisible to their clearance
    gates, so a via parked legally at clearance beside a sense pad, or a
    dead end at clearance from the sense trace, read as a soft joint and was
    bridged onto it: load current on the sense copper, off the join pad."""
    return bool(getattr(item, 'sense', '') or getattr(item, 'held_by', ''))


def _resolve_descended_clearance(nom_clr: float, config) -> float:
    """Resolve effective clearance honoring clearance_ledger descents without
    dropping below any binding board_min['min_clearance'] in config.rules
    (Codex R2 #4)."""
    try:
        import clearance_ledger as _cl_rdc
        eff = _cl_rdc.effective(nom_clr)
    except Exception:
        eff = nom_clr
    bmin = 0.0
    if config is not None:
        _rules = getattr(config, 'rules', None)
        if _rules is not None:
            _bm = getattr(_rules, 'board_min', None) or {}
            bmin = max(bmin, float(_bm.get('min_clearance', 0.0) or 0.0))
        bmin = max(bmin, float(getattr(config, 'board_min_clearance', 0.0) or 0.0))
    if bmin > eff:
        eff = bmin
    return eff


def close_soft_joints(results, pcb_data: PCBData, scope_net_ids, config,
                      clearance: float = None) -> int:
    """Bridge same-net SOFT JOINTS with a TINY coincident segment (#soft-joint).

    A soft joint is a dangling free end (a segment terminus that is not a shared
    vertex, a via, or an own pad) that reaches the rest of the net ONLY by cap-
    OVERLAPPING another dangling free end -- a fragile near-open left when a
    rip-up deleted the real connecting segment (butterstick DQ5) or a tap landed
    on-grid short of the off-grid endpoint it joined. Rather than rely on the
    overlap (which check_drc flags as 'segment-endpoint-gap') or snap a tap
    endpoint (which distorts its route), add a short segment from endpoint 1 to
    endpoint 2 so the joint becomes a COINCIDENT connection. The bridge spans only
    the gap (< a track width), so it is always tiny. Uses check_drc's exact
    soft-joint definition/tolerance so detection and repair agree. The bridge is
    only added when it clears every OTHER net's copper (it lives inside the two
    overlapping caps, so it normally does). Returns the number of bridges added.
    """
    import math
    from collections import defaultdict
    from routing_constants import SOFT_JOINT_MIN_GAP
    from check_drc import point_to_pad_distance
    from single_ended_routing import (_seg_foreign_pad_dist, _seg_foreign_seg_dist,
                                       _seg_foreign_via_dist, _seg_foreign_hole_dist,
                                       _scan_window)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    nom_clr = config.clearance if clearance is None else clearance
    clr = _resolve_descended_clearance(nom_clr, config) if clearance is None else nom_clr
    _sj_nc = getattr(config, 'net_clearances', None) if config is not None else None
    _sj_bec = float(getattr(config, 'board_edge_clearance', 0.0) or 0.0) if config is not None else 0.0
    # NPTH holes are graded at the higher NPTH-to-track fab floor, not the
    # routing clearance (#370 B2; mirrors the microshift's #308 term).
    #
    # #617 deliberately does NOT raise this to the board's declared
    # min_hole_clearance. A soft joint spans two dangling ends whose caps
    # ALREADY overlap (`gap < (w1+w2)/2` below), so the bridge's copper sits
    # inside copper that already exists: when the bridge violates a declared
    # floor the flanking segments almost always do too, and refusing the
    # bridge drops a `segment-endpoint-gap` repair without removing the
    # violation. Measured over 12.2M bridge geometries at a declared 0.25:
    # the raised gate refuses 44.29% of them and in 99.96% of those refusals
    # the violation is present either way. The declared floor belongs on the
    # passes that MOVE copper (nudge_grazing_microshift), not here.
    npth_clr = max(clr, NPTH_TO_TRACK_CLEARANCE)

    def rk(x, y):
        return (round(x, 3), round(y, 3))

    ep_count = defaultdict(int)
    for s in pcb_data.segments:
        if scope_net_ids is not None and s.net_id not in scope_net_ids:
            continue
        # Copper-layer GRAPHICS COUNT toward the degree, exactly as they do
        # in check_drc's detector and check_weird's -- they were skipped here,
        # so a track end sharing a vertex with copper art was degree 1 in this
        # pass and degree 2 there: check_drc reported nothing while this pass
        # wrote a bridge. This function's contract is "check_drc's exact
        # soft-joint definition, so detection and repair agree"; that only
        # holds if the degree is counted the same way. Graphics are still not
        # CANDIDATES (below) -- #337 keeps the art itself untouchable.
        ep_count[(s.net_id, s.layer, rk(s.start_x, s.start_y))] += 1
        ep_count[(s.net_id, s.layer, rk(s.end_x, s.end_y))] += 1
    vias_by_net = defaultdict(list)
    via_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
        # (x, y, radius) tuples for the via->pad GRAZE bridge below and the
        # terminal-web via-terminal skip: those ask a DIFFERENT question (a
        # graze band, a "is this a via terminal" test), not "does this end's
        # own copper reach the barrel", so they keep their own geometry.
        via_by_net[v.net_id].append((v.x, v.y,
                                     (getattr(v, "size", 0) or 0) / 2.0))

    _copper = list(getattr(pcb_data.board_info, 'copper_layers', None) or ())
    from net_queries import expand_pad_layers as _csj_expand_pl
    from connectivity import COINCIDENCE_TOL as _CSJ_TOL
    _csj_pad_meta = {}
    def _get_csj_pads(nid):
        pm = _csj_pad_meta.get(nid)
        if pm is None:
            pm = []
            for p in pcb_data.pads_by_net.get(nid, []):
                if getattr(p, 'pad_type', '') == 'np_thru_hole':
                    continue
                pl = frozenset(_csj_expand_pl(list(getattr(p, 'layers', None) or ()), _copper)) if _copper else None
                bx0, by0, bx1, by1 = _pad_copper_bbox(p)
                pm.append((p, bx0, by0, bx1, by1, pl))
            _csj_pad_meta[nid] = pm
        return pm

    def at_anchor(nid, x, y, layer, width):
        """Does this end's own COPPER reach a same-net via barrel or pad?

        Shared predicate (connectivity.endpoint_reaches_*). This function and
        check_drc's soft-joint detector MUST agree -- this pass repairs what
        that one reports -- and they did not: a pad was credited by its CENTRE
        while a via was credited by its RADIUS, so two ordinary stubs landing
        on one pad were "dangling" and this pass bridged them with a segment
        laid across copper both ends already touched (#722).
        """
        r = (width or 0.0) / 2.0
        _m = (r if r > _CSJ_TOL else _CSJ_TOL) + 1e-4
        for v in vias_by_net.get(nid, []):
            _rv = ((getattr(v, 'size', 0.6) or 0.6) * 0.5) + _m
            if abs(x - v.x) <= _rv and abs(y - v.y) <= _rv:
                if endpoint_reaches_via(x, y, r, v, (layer,), _copper):
                    return True
        for p, bx0, by0, bx1, by1, pl in _get_csj_pads(nid):
            if (pl is None or layer in pl) and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                if endpoint_reaches_pad(x, y, r, (layer,), p):
                    return True
        return False

    dangles = defaultdict(list)  # (net_id, layer) -> [(x, y, width, graphic)]
    for s in pcb_data.segments:
        if scope_net_ids is not None and s.net_id not in scope_net_ids:
            continue
        if _sense_copper(s):
            continue  # #1279: never a bridge end
        for (x, y) in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            if ep_count[(s.net_id, s.layer, rk(x, y))] != 1:
                continue
            if at_anchor(s.net_id, x, y, s.layer, s.width):
                continue
            dangles[(s.net_id, s.layer)].append(
                (x, y, s.width, getattr(s, 'graphic', False), id(s)))

    _sj_exact_clears = _make_exact_segment_clearance_checker(
        pcb_data, clearance=clr, net_clearances=_sj_nc,
        board_edge_clearance=_sj_bec, config=config,
        npth_clearance_override=npth_clr)

    def clears(nid, x1, y1, x2, y2, layer, w):
        return _sj_exact_clears(x1, y1, x2, y2, layer, nid, w)
    with _trust_foreign_seg_cache(pcb_data):
        return _close_soft_joints_body(
            results, pcb_data, scope_net_ids, config, dangles,
            vias_by_net, via_by_net, ep_count, rk, clears,
        )


def _close_soft_joints_body(results, pcb_data, scope_net_ids, config, dangles,
                            vias_by_net, via_by_net, ep_count, rk, clears):
    from routing_constants import SOFT_JOINT_MIN_GAP
    from check_drc import point_to_pad_distance
    new_conns = []
    for (net_id, layer), ends in dangles.items():
        used = set()
        for i in range(len(ends)):
            if i in used:
                continue
            xi, yi, wi, gi, oi = ends[i]
            for j in range(i + 1, len(ends)):
                if j in used:
                    continue
                xj, yj, wj, gj, oj = ends[j]
                if oi == oj:
                    continue  # #672: one segment's own two ends (see _soft_joint_pairs)
                if gi and gj:
                    continue  # art meets art: #337 forbids touching either end
                gap = math.hypot(xi - xj, yi - yj)
                cap = (wi + wj) / 2.0
                if SOFT_JOINT_MIN_GAP < gap < cap - 1e-6:
                    w = min(wi, wj)
                    if not clears(net_id, xi, yi, xj, yj, layer, w):
                        continue
                    new_conns.append(Segment(start_x=xi, start_y=yi, end_x=xj,
                                             end_y=yj, width=w, layer=layer, net_id=net_id))
                    used.add(i); used.add(j)
                    break

    # Via->pad graze bridge (#470 class 1): a same-net via whose barrel edge
    # sits within a graze of an SMD pad's copper -- a rescue/late-pass
    # terminal via parked BESIDE the ball it serves, barrel microns short of
    # the pad, electrically credited only through other copper. Neither party
    # is a segment dangle (the via anchors its own termini; the pad has no
    # free end), so the cap-overlap pass above never sees this joint class.
    # Firm it the soft-joint way: a short stub from via center to pad center
    # (both ends deep inside own copper), same clears() gate, never moving
    # the via. Joints already served by a DIRECT stub (an existing segment
    # with one endpoint on the barrel and the other inside the pad -- every
    # healthy dogbone) are skipped.
    via_pad_conns = []
    # Some plane-flow callers pass a minimal namespace config with no
    # track_width (only clearance); fall back to the stock default.
    _vp_tw = getattr(config, 'track_width', 0) or 0.127
    for vp_net, vobjs in vias_by_net.items():
        if scope_net_ids is not None and vp_net not in scope_net_ids:
            continue
        # #1279: neither end of the stub may be sense copper.
        vp_pads = [p for p in pcb_data.pads_by_net.get(vp_net, [])
                   if not getattr(p, 'drill', 0) and p.size_x and p.size_y
                   and not _sense_copper(p)]
        if not vp_pads:
            continue
        vp_segs = [s for s in pcb_data.segments
                   if s.net_id == vp_net and not getattr(s, 'graphic', False)]
        vlist = [(v.x, v.y, (getattr(v, "size", 0) or 0) / 2.0)
                 for v in vobjs if not _sense_copper(v)]
        for vx, vy, vr in vlist:
            if vr <= 0:
                continue
            for p in vp_pads:
                if (abs(vx - p.global_x) > p.size_x / 2 + vr + 0.2 or
                        abs(vy - p.global_y) > p.size_y / 2 + vr + 0.2):
                    continue
                g = point_to_pad_distance(vx, vy, p) - vr
                # Graze class only: barrel edge within (-0.05, +track_width)
                # of the pad copper edge. Deeper bites are genuine joints;
                # farther apart is a route's business, not a joint's.
                if g < -0.05 or g >= _vp_tw:
                    continue
                vp_layers = [L for L in p.layers if L.endswith('.Cu')]
                if not vp_layers:
                    continue
                vp_layer = vp_layers[0]
                served = False
                for s2 in vp_segs:
                    if s2.layer != vp_layer:
                        continue
                    for (ax, ay, bx2, by2) in (
                            (s2.start_x, s2.start_y, s2.end_x, s2.end_y),
                            (s2.end_x, s2.end_y, s2.start_x, s2.start_y)):
                        if (math.hypot(ax - vx, ay - vy) <= vr + 1e-6 and
                                point_to_pad_distance(bx2, by2, p) <= 1e-3):
                            served = True
                            break
                    if served:
                        break
                if served:
                    continue
                w2 = min(_vp_tw, p.size_x, p.size_y, 2 * vr)
                if not clears(vp_net, vx, vy, p.global_x, p.global_y,
                              vp_layer, w2):
                    continue  # bridge would graze foreign copper: leave for DRC
                via_pad_conns.append(Segment(
                    start_x=vx, start_y=vy,
                    end_x=p.global_x, end_y=p.global_y,
                    width=w2, layer=vp_layer, net_id=vp_net))

    # Terminal corner-graze web (issue #416): a degree-1 free end whose cap
    # overlaps a same-net pad only near a CORNER joins through a sub-floor copper
    # web -- connected and DRC-clean, but a fab hazard. Firm it the soft-joint
    # way (add copper, never move the routed track): a short connector from the
    # endpoint to a point deep enough inside the pad that the connector's OWN
    # overlap with the pad is a full floor-width band -- a parallel path that
    # lifts the joint web to the floor (see the header above terminal_pad_web_
    # shortfall). Same clears() gate as the bridges above; it lands on the net's
    # OWN pad, so it cannot short or disconnect anything.
    from routing_utils import _to_pad_frame
    web_conns = []
    F416 = _board_min_track_width(pcb_data, scope_net_ids, config)
    e416 = F416 / 2.0
    for s in list(pcb_data.segments):
        if scope_net_ids is not None and s.net_id not in scope_net_ids:
            continue
        if getattr(s, 'graphic', False) or _sense_copper(s):
            continue  # art (#337); sense member copper (#1279)
        w = s.width
        r = w / 2.0
        if r < e416 - 1e-9:
            continue  # track thinner than the floor: no floor-width web exists
        for (ex, ey, nx, ny) in ((s.start_x, s.start_y, s.end_x, s.end_y),
                                 (s.end_x, s.end_y, s.start_x, s.start_y)):
            if ep_count[(s.net_id, s.layer, rk(ex, ey))] != 1:
                continue  # not a free end
            if any(math.hypot(ex - vx, ey - vy) <= vr + 0.01
                   for vx, vy, vr in via_by_net.get(s.net_id, [])):
                continue  # anchored on a same-net via: a via terminal, not this
            target = None
            for pad in pcb_data.pads_by_net.get(s.net_id, []):
                if getattr(pad, 'shape', None) not in ('rect', 'roundrect',
                                                       'oval', 'circle'):
                    continue  # custom-polygon pads have no closed-form web
                if not pad.size_x or not pad.size_y or _sense_copper(pad):
                    continue  # (a sense pad is never firmed onto, #1279)
                if not (s.layer in pad.layers or any('*' in L for L in pad.layers)):
                    continue
                if point_to_pad_distance(ex, ey, pad) < r - 1e-6:
                    target = pad
                    break
            if target is None:
                continue
            elx, ely = _to_pad_frame(ex, ey, target)
            nlx, nly = _to_pad_frame(nx, ny, target)
            if _is_round_pad(target):
                is_neck, tloc = circular_pad_web_shortfall(
                    elx, ely, target.size_x / 2.0, r, e416)
            else:
                is_neck, tloc = terminal_pad_web_shortfall(
                    nlx, nly, elx, ely, target.size_x / 2.0,
                    target.size_y / 2.0, r, e416)
            if not is_neck:
                continue
            # Confirm the cheap (over-reporting) pre-filter with KiCad's exact
            # erosion, so a perpendicular shallow entry that only trips the
            # filter is left alone; False = provably not a neck, None = shapely
            # unavailable (keep the conservative verdict).
            if terminal_web_neck_exact(pcb_data, s.net_id, s.layer,
                                       ex, ey, F416) is False:
                continue
            tlx, tly = tloc
            rad = math.radians(getattr(target, 'rect_rotation', 0.0) or 0.0)
            cc, ssn = math.cos(rad), math.sin(rad)
            bx = round(target.global_x + tlx * cc - tly * ssn, 4)
            by = round(target.global_y + tlx * ssn + tly * cc, 4)
            if math.hypot(bx - ex, by - ey) < 1e-4:
                continue
            if not clears(s.net_id, ex, ey, bx, by, s.layer, w):
                continue  # connector would graze foreign copper: leave for DRC
            web_conns.append(Segment(start_x=ex, start_y=ey, end_x=bx, end_y=by,
                                     width=w, layer=s.layer, net_id=s.net_id))
            break  # one connector firms the joint; move to the next segment

    if new_conns or web_conns or via_pad_conns:
        for c in new_conns + web_conns + via_pad_conns:
            pcb_data.segments.append(c)
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        bump_copper_epoch(pcb_data)
        # Tagged so accounting/summary code can tell this cleanup copper from a
        # net's routed result (it has no net-level identity of its own).
        if new_conns:
            results.append({'new_segments': new_conns, 'new_vias': [],
                            'cleanup': 'soft_joint_bridge'})
        if web_conns:
            results.append({'new_segments': web_conns, 'new_vias': [],
                            'cleanup': 'terminal_web_connector'})
        if via_pad_conns:
            results.append({'new_segments': via_pad_conns, 'new_vias': [],
                            'cleanup': 'via_pad_bridge'})
    return len(new_conns) + len(web_conns) + len(via_pad_conns)


# ---------------------------------------------------------------------------
# Corner-graze terminal joint web (issue #416)
# ---------------------------------------------------------------------------
# The A* terminal cell is grid-quantised: a track can terminate so its round END
# CAP overlaps only the CORNER of its target SMD pad. The joint is electrically
# connected and DRC-clean (the caps touch), so no gap-closer fires -- but the
# only copper joining track to pad is a thin corner sliver, narrower than the
# board's minimum track width (KiCad's connection_width class): a fab hazard, the
# joint can etch open. This is NOT an open, so it is a natural extension of
# close_soft_joints, which already firms up fragile same-net joints with a short
# added connector -- here the second endpoint is a PAD rather than a dangle, and
# the connector adds a PARALLEL wide copper path into the pad interior so the
# thin corner sliver is no longer the sole connection.
#
# The min-web test is KiCad's own: union the joint's copper and erode by floor/2;
# a web >= floor survives connected, a sub-floor web splits/vanishes
# (tests/stress/classify_connection_width.py). Specialised to a terminal (a
# round-capped segment meeting a convex pad rectangle) that erosion has an exact
# closed form -- no shapely, so it runs in the KiCad-python GUI front too: in the
# pad's axis-aligned local frame the eroded track is the segment buffered by
# (r - e) (r = track half-width, e = floor/2; a track with r < e is skipped,
# since no floor-width web can exist through it), and the eroded pad is the
# rectangle shrunk by e. The floor is the project's (connection_width_floor).
# The joint survives IFF that buffered segment reaches the shrunk rectangle, i.e.
#   dist(segment, pad_rect_shrunk_by_e) <= r - e.
# When it does not, close_soft_joints adds a short connector from the endpoint to
# the nearest point INSIDE the shrunk rectangle: the connector's far cap then
# lands deep enough that its own overlap with the pad is a full floor-width band,
# a parallel path that survives the erosion. The connector is clearance-checked
# against every foreign object and the board edge, and lands on the SAME net's
# own pad, so it can never disconnect or short anything.


def terminal_pad_web_shortfall(nlx, nly, elx, ely, hx, hy, r, e,
                               target_margin=0.0):
    """CONSERVATIVE pre-filter for a sub-floor terminal joint, plus the connector
    target -- in the pad's axis-aligned LOCAL frame (pad centred at the origin).

    This tests the union-OF-erosions (does the eroded track reach the eroded
    pad), which is a SUBSET of the erosion-OF-union KiCad actually measures, so
    it never MISSES a real neck but it over-reports (a perpendicular shallow
    entry crossing an edge far from a corner is fine yet trips it). Callers use
    it as a cheap reject and CONFIRM a positive with ``terminal_web_neck_exact``
    (exact shapely erosion, matches kicad-cli's connection_width). Kept separate
    so the confirm runs only on the handful of candidates, and so a shapely-less
    environment still has a safe (conservative) fallback.

    Args:
        nlx, nly: neighbour (non-terminal) segment vertex, local frame.
        elx, ely: terminal endpoint (the cap centre), local frame.
        hx, hy:   pad rectangle half-extents.
        r:        track half-width (cap radius).
        e:        erosion radius = floor / 2.
        target_margin: extra inset for the connector target (0 for a pure test).

    Returns ``(maybe_neck, target_local_or_None)``. ``target_local`` is the
    nearest point inside the (e + target_margin)-eroded rectangle -- the far end
    of the short connector that firms the joint -- or None when the pad is too
    small in some dimension to host a floor-width web (< 2e wide: unfixable)."""
    from check_drc import segment_to_rect_distance
    ex_half, ey_half = hx - e, hy - e
    if ex_half <= 1e-6 or ey_half <= 1e-6:
        return False, None  # pad narrower than the floor: no floor-width web exists
    reach = max(0.0, r - e)
    d, _ = segment_to_rect_distance(nlx, nly, elx, ely, 0.0, 0.0, ex_half, ey_half)
    if d <= reach + 1e-4:
        return False, None  # eroded track already reaches the eroded pad: web OK
    # Candidate neck: the connector target is the nearest point inside the
    # (e+margin)-shrunk rectangle (margin capped so the rectangle stays non-empty).
    ti = min(e + target_margin, hx - 1e-3, hy - 1e-3)
    if ti < e:
        return False, None  # cannot reach even the bare erosion floor: unfixable
    txh, tyh = hx - ti, hy - ti
    tlx = max(-txh, min(txh, elx))
    tly = max(-tyh, min(tyh, ely))
    return True, (tlx, tly)


#: The exact web test's window: copper farther than this from the endpoint is
#: not in its union, so removing it cannot change the verdict there.
TERMINAL_WEB_RADIUS = 3.0


def _pad_web_polygon(pad):
    """Shapely polygon of a pad's copper for the connection_width erosion test
    (tests/stress/classify_connection_width.py calls this). None for no-copper
    NPTH pads or degenerate sizes.

    Rounded shapes are built OUTWARD from their core, never by eroding the
    box (#1161): an oval is the segment between its foci (a point when the
    axes are equal) grown by half its short axis, and a roundrect is its box
    shrunk by the corner radius and grown back. ``box.buffer(-r)`` with r the
    half short axis collapsed every oval to an EMPTY polygon, so the exact
    test never saw a pin-header pad. The roundrect radius is KiCad's:
    rratio x the FULL short side, not the half side."""
    from shapely.geometry import LineString, Point, box
    import shapely.affinity as aff
    if getattr(pad, 'pad_type', None) == 'np_thru_hole':
        return None
    w = (pad.size_x or 0) / 2.0
    h = (pad.size_y or 0) / 2.0
    if w <= 0 or h <= 0:
        return None
    cx, cy = pad.global_x, pad.global_y
    if pad.shape == 'circle':
        return Point(cx, cy).buffer(w, quad_segs=32)
    if pad.shape == 'oval':
        rr = min(w, h)
    elif pad.shape == 'roundrect':
        rr = 2.0 * min(w, h) * (getattr(pad, 'roundrect_rratio', 0.25) or 0.25)
    else:
        rr = 0.0
    rr = min(rr, w, h)
    if rr <= 1e-6:
        shp = box(cx - w, cy - h, cx + w, cy + h)
    else:
        ix, iy = w - rr, h - rr
        if ix <= 1e-9 and iy <= 1e-9:
            core = Point(cx, cy)
        elif ix <= 1e-9 or iy <= 1e-9:
            core = LineString([(cx - ix, cy - iy), (cx + ix, cy + iy)])
        else:
            core = box(cx - ix, cy - iy, cx + ix, cy + iy)
        shp = core.buffer(rr, quad_segs=32)
    rot = getattr(pad, 'rect_rotation', 0) or 0
    if rot:
        shp = aff.rotate(shp, rot, origin=(pad.global_x, pad.global_y))
    return shp


def _is_round_pad(pad) -> bool:
    """A true circle: `circle`, or an `oval` whose axes are equal (KiCad writes
    a round pad either way). Only these have the rotationally-symmetric web
    circular_pad_web_shortfall solves; an elongated oval is a stadium and stays
    on the conservative rectangular pre-filter."""
    if not pad.size_x or not pad.size_y:
        return False
    return (getattr(pad, 'shape', None) in ('circle', 'oval')
            and abs(pad.size_x - pad.size_y) < 1e-9)


def circular_pad_web_shortfall(elx, ely, R, r, e, target_margin=0.0):
    """The terminal-web pre-filter for a ROUND pad, in the pad's local frame.

    terminal_pad_web_shortfall models the pad as a rectangle, so both callers
    skipped circle pads entirely -- "a circle has no corner to graze". It has no
    corner, but it still has a RIM: a cap landing near the edge of a round pad
    joins it through a lens whose chord can be far thinner than the floor, which
    is the same connection_width hazard (#416) the rect model catches. The
    exact confirm (terminal_web_neck_exact -> _pad_web_polygon) has handled
    circles all along; only this pre-filter and the shape gate did not.

    Two circles, radii R (pad) and r (cap), centres d apart, intersect in a lens
    whose chord half-width is h = sqrt(R^2 - a^2), a = (d^2 - r^2 + R^2) / 2d.
    The joint is sub-floor when 2h < 2e. This is exact for the pair, and the
    caller still confirms with KiCad's own erosion.

    Returns ``(maybe_neck, target_local_or_None)`` like its rectangular twin.
    """
    d = math.hypot(elx, ely)
    if R <= e + 1e-6:
        return False, None      # pad narrower than the floor: unfixable
    if d + r <= R + 1e-9:
        return False, None      # cap fully inside: the web is the full cap
    if d <= 1e-9 or d >= R + r:
        return False, None      # concentric, or no contact at all
    a = (d * d - r * r + R * R) / (2.0 * d)
    h = math.sqrt(max(0.0, R * R - a * a))
    if h >= e - 1e-9:
        return False, None      # the chord already clears the floor
    reach = R - e - target_margin
    if reach <= 1e-6:
        return False, None      # no floor-width band exists inside this pad
    t = min(d, reach) / d
    return True, (elx * t, ely * t)


def terminal_web_neck_exact(pcb_data, net_id, layer, ex, ey, floor,
                            radius=TERMINAL_WEB_RADIUS):
    """EXACT connection_width neck test at a terminal endpoint (ex, ey), by
    KiCad's own method: union the net's LOCAL copper on ``layer`` (same-net
    round-capped segments + pads within ``radius`` mm), erode by floor/2, and
    test whether the component nearest the endpoint stays connected. Returns
    True for a real sub-floor neck, False when the web clears the floor, or None
    when the geometry cannot be built (shapely missing / no local copper) so the
    caller keeps the conservative pre-filter verdict. Same erosion as
    tests/stress/classify_connection_width.py -- detection and repair agree."""
    try:
        from shapely.geometry import LineString, Point
        from shapely.ops import unary_union
    except Exception:
        return None
    e = floor / 2.0
    P = Point(ex, ey)
    shapes = []
    for s in pcb_data.segments:
        if s.net_id != net_id or s.layer != layer:
            continue
        seg = LineString([(s.start_x, s.start_y), (s.end_x, s.end_y)])
        if seg.distance(P) < radius:
            shapes.append(seg.buffer(s.width / 2.0, quad_segs=32))
    for pad in pcb_data.pads_by_net.get(net_id, []):
        if not (layer in pad.layers or any('*' in L for L in pad.layers)):
            continue
        # Extent-aware window (the foreign-long-pad class): a long pad's
        # copper can reach the endpoint while its CENTER sits outside the
        # radius; missing it under-credits own copper here and produces
        # false "dangling" verdicts downstream.
        if (abs(pad.global_x - ex) < radius + pad.size_x / 2
                and abs(pad.global_y - ey) < radius + pad.size_y / 2):
            shp = _pad_web_polygon(pad)
            if shp is not None:
                shapes.append(shp)
    if not shapes:
        return None
    union = unary_union(shapes)
    comps = list(union.geoms) if union.geom_type == 'MultiPolygon' else [union]
    comp = min(comps, key=lambda c: c.distance(P))
    eroded = comp.buffer(-e * (1.0 - 1e-3))
    if eroded.is_empty:
        return True
    return eroded.geom_type == 'MultiPolygon' and len(list(eroded.geoms)) > 1


def _board_min_track_width(pcb_data, scope_net_ids, config) -> float:
    """The connection_width floor the board ships graded at
    (fix_kicad_drc_settings.connection_width_floor, #1187): the project's,
    lowered to the run's track width and the thinnest track, as the
    writeback will lower it. 0.1 when nothing records a floor."""
    from fix_kicad_drc_settings import connection_width_floor
    return connection_width_floor(
        pcb_data, getattr(config, 'track_width', 0.0) or 0.0,
        shipped=True) or 0.1


def snap_stub_gaps(results, pcb_data: PCBData, scope_net_ids, config,
                   max_gap_factor: float = 1.5) -> int:
    """Close small gaps where a routed dead end stopped just short of same-net
    copper (issue #84).

    A route can land up to ~half a grid step shy of its target, leaving a stub
    whose loose end is a fraction of a track width from a same-net pad, via, or
    trace. The connectivity model bridges that with tolerance, but the copper does
    not physically touch -- KiCad's DRC sees a dangling end. Rather than report it
    or loosen the checker, extend the stub with a short connector to the nearest
    same-net copper, provided the connector clears every OTHER net's copper by the
    configured clearance (same gate principle as removal, applied to addition).

    Only gaps up to ``max_gap_factor`` x the stub's track width are closed. Adds
    the connector to ``results`` (and pcb_data) so both the CLI writer and the GUI
    pick it up. Returns the number of connectors added.
    """
    # #436/#438: connector clearance = the stub net's own floor (foreign class
    # excess folded per-object in _connector_clear); edge at the board rule.
    _nc = getattr(config, 'net_clearances', None) or None
    _bec = getattr(config, 'board_edge_clearance', 0.0) or 0.0
    added = 0
    new_conns = []

    # Board outline / cutouts (#281): a connector is drawn geometrically, not
    # routed, so it must be gated against Edge.Cuts itself -- on sofle_pico a
    # snap toward a reverse-mount LED pad's bbox corner ran straight across
    # the LED's window cutout.
    from check_drc import (board_edge_geometry, _point_on_board,
                           _segment_to_rings_distance)
    edge_rings, edge_outer, edge_cutouts = board_edge_geometry(
        getattr(pcb_data, 'board_info', None))

    # Same-net copper grouped for fast lookup.
    segs_by_net_layers = {}
    for s in pcb_data.segments:
        if getattr(s, 'graphic', False):
            continue  # #337: never snap an immutable-art endpoint
        segs_by_net_layers.setdefault(s.net_id, {}).setdefault(s.layer, []).append(s)
    vias_by_net_snap = {}
    for v in pcb_data.vias:
        vias_by_net_snap.setdefault(v.net_id, []).append(v)

    from collections import defaultdict
    from net_queries import expand_pad_layers as _snap_epl
    from connectivity import pad_unflashed_layers as _snap_unfl
    from kicad_parser import pad_is_plated_through as _snap_pth, pad_drill_capsule as _snap_dcap
    _snap_cu_layers = list(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None) or ['F.Cu', 'B.Cu'])
    _snap_cu_set = set(_snap_cu_layers)
    _snap_floor = math.floor
    _snap_hypot = math.hypot
    _snap_cell = 2.0

    _snap_conn_idx = [None]
    _snap_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
      for net_id in scope_net_ids:
        net = pcb_data.nets.get(net_id)
        if net is None:
            continue
        coord_clear = (config.obstacle_clearance(net_id)
                       if hasattr(config, 'obstacle_clearance') else config.clearance)
        net_vias = vias_by_net_snap.get(net_id, [])
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        _net_pad_base = []
        _epl_memo = {}
        for pad in net_pads:
            if _sense_copper(pad):
                continue
            _pk = tuple(pad.layers) if pad.layers else ()
            _exp_pl = _epl_memo.get(_pk)
            if _exp_pl is None:
                _exp_pl = frozenset(_snap_epl(list(_pk), _snap_cu_layers))
                _epl_memo[_pk] = _exp_pl
            _is_pth = _snap_pth(pad)
            _unfl = _snap_unfl(pad, _snap_cu_layers) if _is_pth else frozenset()
            _pbx0, _pby0, _pbx1, _pby1 = _pad_copper_bbox(pad)
            _net_pad_base.append((pad, _exp_pl, _is_pth, _unfl, _pbx0, _pby0, _pbx1, _pby1))
        for lyr, segs in list(segs_by_net_layers.get(net_id, {}).items()):
            # Degree-1 endpoints on this layer (exact-coord coincidence).
            deg = {}
            for s in segs:
                deg[(s.start_x, s.start_y)] = deg.get((s.start_x, s.start_y), 0) + 1
                deg[(s.end_x, s.end_y)] = deg.get((s.end_x, s.end_y), 0) + 1
            # Pre-filter non-sense target segments and index spatially when large
            _use_sgrid = len(segs) > 24
            _sgrid = defaultdict(list) if _use_sgrid else None
            _slarge = [] if _use_sgrid else None
            _non_sense_segs = []
            _next_oi = [0]

            def _index_snap_seg(o):
                _oi = _next_oi[0]
                _next_oi[0] = _oi + 1
                if _sense_copper(o):
                    return
                _ox0, _ox1 = (o.start_x, o.end_x) if o.start_x <= o.end_x else (o.end_x, o.start_x)
                _oy0, _oy1 = (o.start_y, o.end_y) if o.start_y <= o.end_y else (o.end_y, o.start_y)
                dx, dy = o.end_x - o.start_x, o.end_y - o.start_y
                L2 = dx * dx + dy * dy
                if L2 < 1e-12:
                    return
                _ent = (_oi, o, _ox0, _ox1, _oy0, _oy1, dx, dy, L2)
                _non_sense_segs.append(_ent)
                if _sgrid is not None:
                    if not (math.isfinite(_ox0) and math.isfinite(_ox1)
                            and math.isfinite(_oy0) and math.isfinite(_oy1)):
                        _slarge.append(_ent)
                    else:
                        gx0 = int(_snap_floor(_ox0 / _snap_cell))
                        gx1 = int(_snap_floor(_ox1 / _snap_cell))
                        gy0 = int(_snap_floor(_oy0 / _snap_cell))
                        gy1 = int(_snap_floor(_oy1 / _snap_cell))
                        if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 32:
                            _slarge.append(_ent)
                        else:
                            for gx in range(gx0, gx1 + 1):
                                for gy in range(gy0, gy1 + 1):
                                    _sgrid[(gx, gy)].append(_ent)

            for o in segs:
                _index_snap_seg(o)
            _lyr_in_cu = lyr in _snap_cu_set
            _lyr_pads = []
            for pad, _exp_pl, _is_pth, _unfl, _pbx0, _pby0, _pbx1, _pby1 in _net_pad_base:
                _on_unfl = (lyr in _unfl) or (_is_pth and lyr not in _exp_pl and _lyr_in_cu)
                if lyr not in _exp_pl and not _on_unfl:
                    continue
                _lyr_pads.append((pad, _on_unfl, _pbx0, _pby0, _pbx1, _pby1))
            _use_pgrid = len(_lyr_pads) > 24
            _pgrid_snap = None
            _plarge_snap = None
            if _use_pgrid:
                _pgrid_snap = defaultdict(list)
                _plarge_snap = []
                for _pi, _pent in enumerate(_lyr_pads):
                    _, _, _pbx0, _pby0, _pbx1, _pby1 = _pent
                    if not (math.isfinite(_pbx0) and math.isfinite(_pbx1)
                            and math.isfinite(_pby0) and math.isfinite(_pby1)):
                        _plarge_snap.append((_pi, _pent))
                        continue
                    gx0 = int(_snap_floor(_pbx0 / _snap_cell))
                    gx1 = int(_snap_floor(_pbx1 / _snap_cell))
                    gy0 = int(_snap_floor(_pby0 / _snap_cell))
                    gy1 = int(_snap_floor(_pby1 / _snap_cell))
                    if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 32:
                        _plarge_snap.append((_pi, _pent))
                    else:
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                _pgrid_snap[(gx, gy)].append((_pi, _pent))
            for s in segs:
                if _sense_copper(s):
                    continue  # #1279: sense member copper is never extended
                for (px, py) in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
                    if deg[(px, py)] != 1:
                        continue
                    w = s.width
                    limit = max_gap_factor * w
                    best = None  # (gap, target_point)
                    _cap = limit + 1e-5
                    # nearest same-net trace on this layer (a real T-junction);
                    # never sense copper (#1279, _sense_copper)
                    if _sgrid is not None and math.isfinite(px) and math.isfinite(py) and math.isfinite(_cap):
                        _seen_oi = set()
                        _cands = []
                        gx0 = int(_snap_floor((px - _cap) / _snap_cell))
                        gx1 = int(_snap_floor((px + _cap) / _snap_cell))
                        gy0 = int(_snap_floor((py - _cap) / _snap_cell))
                        gy1 = int(_snap_floor((py + _cap) / _snap_cell))
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                for _ent in _sgrid.get((gx, gy), ()):
                                    if _ent[0] not in _seen_oi:
                                        _seen_oi.add(_ent[0])
                                        _cands.append(_ent)
                        if _slarge:
                            _cands.extend(_slarge)
                        if len(_cands) > 1:
                            _cands.sort(key=lambda e: e[0])
                    else:
                        _cands = _non_sense_segs
                    for _oi, o, _ox0, _ox1, _oy0, _oy1, dx, dy, L2 in _cands:
                        if o is s:
                            continue
                        if px < _ox0 - _cap or px > _ox1 + _cap:
                            continue
                        if py < _oy0 - _cap or py > _oy1 + _cap:
                            continue
                        t = max(0.0, min(1.0, ((px - o.start_x) * dx + (py - o.start_y) * dy) / L2))
                        fx, fy = o.start_x + t * dx, o.start_y + t * dy
                        g = _snap_hypot(px - fx, py - fy)
                        if best is None or g < best[0]:
                            best = (g, (fx, fy))
                            if g + 1e-5 < _cap:
                                _cap = g + 1e-5
                    # nearest same-net pad on this layer (land on its copper, or
                    # on its plated drill capsule when `lyr` is unflashed)
                    if _pgrid_snap is not None and math.isfinite(px) and math.isfinite(py) and math.isfinite(_cap):
                        _seen_pi = set()
                        _pcands = []
                        gx0 = int(_snap_floor((px - _cap) / _snap_cell))
                        gx1 = int(_snap_floor((px + _cap) / _snap_cell))
                        gy0 = int(_snap_floor((py - _cap) / _snap_cell))
                        gy1 = int(_snap_floor((py + _cap) / _snap_cell))
                        for gx in range(gx0, gx1 + 1):
                            for gy in range(gy0, gy1 + 1):
                                for _pi, _pent in _pgrid_snap.get((gx, gy), ()):
                                    if _pi not in _seen_pi:
                                        _seen_pi.add(_pi)
                                        _pcands.append((_pi, _pent))
                        if _plarge_snap:
                            _pcands.extend(_plarge_snap)
                        if len(_pcands) > 1:
                            _pcands.sort(key=lambda e: e[0])
                        _pad_iter = (e[1] for e in _pcands)
                    else:
                        _pad_iter = _lyr_pads
                    for pad, _on_unfl, _pbx0, _pby0, _pbx1, _pby1 in _pad_iter:
                        if px < _pbx0 - _cap or px > _pbx1 + _cap or py < _pby0 - _cap or py > _pby1 + _cap:
                            continue
                        if _on_unfl:
                            _ca, _cb, _cr = _snap_dcap(pad)
                            if _cr <= 0.0:
                                continue
                            _cdx, _cdy = _cb[0] - _ca[0], _cb[1] - _ca[1]
                            _cl2 = _cdx * _cdx + _cdy * _cdy
                            if _cl2 > 1e-18:
                                _ct = max(0.0, min(1.0, ((px - _ca[0]) * _cdx + (py - _ca[1]) * _cdy) / _cl2))
                                _fx, _fy = _ca[0] + _ct * _cdx, _ca[1] + _ct * _cdy
                            else:
                                _fx, _fy = _ca
                            _dc = math.hypot(px - _fx, py - _fy)
                            if _dc <= _cr:
                                tp, g = (px, py), 0.0
                            else:
                                _ux, _uy = (_fx - px) / _dc, (_fy - py) / _dc
                                tp = (px + _ux * max(0.0, _dc - 0.9 * _cr),
                                      py + _uy * max(0.0, _dc - 0.9 * _cr))
                                g = math.hypot(px - tp[0], py - tp[1])
                        else:
                            # A 'custom'-shaped pad's size is only a bounding box;
                            # its corner can be off-copper (#281: an SK6803 LED
                            # aperture). Prefer the coincident anchor pad (same
                            # component+number, real rect/roundrect) when one
                            # exists -- it is guaranteed copper.
                            if getattr(pad, 'shape', None) == 'custom' and any(
                                    q is not pad
                                    and getattr(q, 'shape', None) != 'custom'
                                    and getattr(q, 'component_ref', None) ==
                                        getattr(pad, 'component_ref', None)
                                    and getattr(q, 'pad_number', None) ==
                                        getattr(pad, 'pad_number', None)
                                    and abs(q.global_x - pad.global_x) < 1e-6
                                    and abs(q.global_y - pad.global_y) < 1e-6
                                    for q in net_pads):
                                continue
                            tp, g = _nearest_pad_point(px, py, pad)
                        if best is None or g < best[0]:
                            best = (g, tp)
                            if g + 1e-5 < _cap:
                                _cap = g + 1e-5
                    # nearest same-net via (vias span layers): land just inside it
                    for v in net_vias:
                        r = getattr(v, 'size', 0.0) / 2
                        _vr_hi = 0.9 * r + _cap
                        if abs(px - v.x) > _vr_hi or abs(py - v.y) > _vr_hi:
                            continue
                        dc = math.hypot(px - v.x, py - v.y)
                        if dc < 1e-9 or _sense_copper(v):
                            continue
                        ux, uy = (v.x - px) / dc, (v.y - py) / dc
                        tp = (px + ux * max(0.0, dc - 0.9 * r), py + uy * max(0.0, dc - 0.9 * r))
                        g = math.hypot(px - tp[0], py - tp[1])
                        if best is None or g < best[0]:
                            best = (g, tp)
                            if g + 1e-5 < _cap:
                                _cap = g + 1e-5

                    if best is None or not (1e-4 < best[0] <= limit):
                        continue  # already touching, no target, or gap too big
                    tx, ty = best[1]

                    # Don't add a connector coincident with an existing same-net
                    # segment (issue #209): the endpoint only looked loose because
                    # a via/TH pad anchors it to another layer, so the join already
                    # exists. The duplicate would seed a degenerate cycle.
                    if _duplicate_connector(px, py, tx, ty, segs):
                        continue

                    # Board-edge check (#281): the connector's copper must stay
                    # on the board and keep clearance from the outline and
                    # every cutout, exactly as check_drc grades segments.
                    if edge_rings:
                        if not (_point_on_board(px, py, edge_outer, edge_cutouts)
                                and _point_on_board(tx, ty, edge_outer,
                                                    edge_cutouts)):
                            continue
                        if _segment_to_rings_distance(px, py, tx, ty, edge_rings) \
                                < w / 2 + max(coord_clear, _bec) - 1e-6:
                            continue

                    # Clearance check: the connector must keep `clearance` from
                    # every OTHER net's copper. #498: a .kicad_dru layer rule
                    # replaces the net/class value on the connector's layer.
                    _lyr_clear = (config.layer_clearance(lyr, coord_clear)
                                  if hasattr(config, 'layer_clearance') else coord_clear)
                    if _snap_conn_idx[0] is None:
                        _snap_conn_idx[0] = _build_connector_clear_index(pcb_data, _nc)
                    if not _connector_clear(px, py, tx, ty, w, lyr, net_id,
                                            pcb_data, _lyr_clear, net_clearances=_nc,
                                            _idx=_snap_conn_idx[0]):
                        continue
                    conn = Segment(start_x=px, start_y=py, end_x=tx, end_y=ty,
                                   width=w, layer=lyr, net_id=net_id)
                    new_conns.append(conn)
                    segs.append(conn)  # so a later endpoint sees it connected
                    _index_snap_seg(conn)
                    if _snap_conn_idx[0] is not None:
                        _index_connector_seg(_snap_conn_idx[0], conn)
                    deg[(px, py)] = deg.get((px, py), 0) + 1
                    deg[(tx, ty)] = deg.get((tx, ty), 0) + 1
                    added += 1

    finally:
        _exit_trust_foreign_caches(pcb_data, _snap_trust_tok)

    if new_conns:
        for c in new_conns:
            pcb_data.segments.append(c)
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        bump_copper_epoch(pcb_data)
        # Tagged like close_soft_joints' bridges: cleanup copper, not a route.
        results.append({'new_segments': new_conns, 'new_vias': [],
                        'cleanup': 'stub_gap_snap'})
    return added


def _index_connector_seg(idx, s):
    """Insert a segment (existing or newly accepted pending connector) into `_idx`."""
    _inv = idx['inv']
    hw = (s.width or 0.0) * 0.5
    if hw > idx['max_seg_hw'][s.layer]:
        idx['max_seg_hw'][s.layer] = hw
    sx0, sx1 = (s.start_x, s.end_x) if s.start_x <= s.end_x else (s.end_x, s.start_x)
    sy0, sy1 = (s.start_y, s.end_y) if s.start_y <= s.end_y else (s.end_y, s.start_y)
    gx0 = int(math.floor(sx0 * _inv))
    gx1 = int(math.floor(sx1 * _inv))
    gy0 = int(math.floor(sy0 * _inv))
    gy1 = int(math.floor(sy1 * _inv))
    if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 16:
        idx['long_segs'][s.layer].append(s)
    else:
        lyr = s.layer
        sg = idx['seg_grid']
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                sg[(lyr, gx, gy)].append(s)


def _build_connector_clear_index(pcb_data, net_clearances=None):
    """Build a pass-local spatial index for `_connector_clear` over a board
    snapshot (segments, vias, pads, zones); updated incrementally as pending
    connectors are accepted."""
    from collections import defaultdict as _cc_dd
    from design_rules import override_clearance, board_min_clearance_cached
    from net_queries import expand_pad_layers
    _CELL = 4.0
    _INV = 1.0 / _CELL
    _bmin = board_min_clearance_cached(pcb_data)
    _max_nc = max((float(v) for v in (net_clearances or {}).values() if v is not None), default=0.0)
    _win_base = _fast_scan_window_base(pcb_data, None)
    _cu_layers = list(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None) or ['F.Cu', 'B.Cu'])

    seg_grid = _cc_dd(list)       # (layer, gx, gy) -> [seg, ...]
    long_segs = _cc_dd(list)      # layer -> [seg, ...]
    max_seg_hw = _cc_dd(float)
    _idx_tmp = {'inv': _INV, 'seg_grid': seg_grid, 'long_segs': long_segs, 'max_seg_hw': max_seg_hw}
    for s in pcb_data.segments:
        _index_connector_seg(_idx_tmp, s)

    via_grid = _cc_dd(list)       # (gx, gy) -> [via, ...]
    max_via_r = 0.0
    for v in pcb_data.vias:
        vr = (getattr(v, 'size', 0.0) or 0.0) * 0.5
        if vr > max_via_r:
            max_via_r = vr
        via_grid[(int(math.floor(v.x * _INV)), int(math.floor(v.y * _INV)))].append(v)

    # Pads: expand pad copper layers via expand_pad_layers (handles *.Cu, F&B.Cu,
    # ignores *.Mask/*.Paste!) and index by exact copper/polygon/rotated bbox.
    # Also index ALL plated TH drill capsules independently of flashed layers so
    # inner-layer connectors cannot cross a foreign F&B.Cu plated hole/slot!
    from kicad_parser import pad_is_plated_through as _cc_pth, pad_drill_capsule as _cc_dcap
    pad_grid = _cc_dd(list)         # (layer, gx, gy) -> [(nid, pad, bx0, by0, bx1, by1), ...]
    plated_hole_grid = _cc_dd(list) # (gx, gy) -> [(nid, pad, ax, ay, bx, by, cr, hx0, hy0, hx1, hy1), ...]
    max_pad_ovr = _bmin
    for nid, pads in pcb_data.pads_by_net.items():
        for pad in pads:
            ovr_hi = override_clearance(_max_nc, _bmin, pad)
            if ovr_hi > max_pad_ovr:
                max_pad_ovr = ovr_hi
            exp_layers = expand_pad_layers(pad.layers, _cu_layers)
            if exp_layers:
                bx0, by0, bx1, by1 = _pad_copper_bbox(pad)
                _pr = 0.5 * math.hypot(pad.size_x, pad.size_y)
                if pad.global_x - _pr < bx0:
                    bx0 = pad.global_x - _pr
                if pad.global_x + _pr > bx1:
                    bx1 = pad.global_x + _pr
                if pad.global_y - _pr < by0:
                    by0 = pad.global_y - _pr
                if pad.global_y + _pr > by1:
                    by1 = pad.global_y + _pr
                gx0 = int(math.floor(bx0 * _INV))
                gx1 = int(math.floor(bx1 * _INV))
                gy0 = int(math.floor(by0 * _INV))
                gy1 = int(math.floor(by1 * _INV))
                ent = (nid, pad, bx0, by0, bx1, by1)
                for lk in exp_layers:
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            pad_grid[(lk, gx, gy)].append(ent)
            if _cc_pth(pad) and ((pad.drill or 0.0) > 0.0 or (getattr(pad, 'drill_w', 0.0) or 0.0) > 0.0 or (getattr(pad, 'drill_h', 0.0) or 0.0) > 0.0):
                _ca, _cb, _cr = _cc_dcap(pad)
                if _cr > 0.0:
                    hx0 = (_ca[0] if _ca[0] <= _cb[0] else _cb[0]) - _cr
                    hx1 = (_ca[0] if _ca[0] >= _cb[0] else _cb[0]) + _cr
                    hy0 = (_ca[1] if _ca[1] <= _cb[1] else _cb[1]) - _cr
                    hy1 = (_ca[1] if _ca[1] >= _cb[1] else _cb[1]) + _cr
                    hent = (nid, pad, _ca[0], _ca[1], _cb[0], _cb[1], _cr, hx0, hy0, hx1, hy1)
                    for gx in range(int(math.floor(hx0 * _INV)), int(math.floor(hx1 * _INV)) + 1):
                        for gy in range(int(math.floor(hy0 * _INV)), int(math.floor(hy1 * _INV)) + 1):
                            plated_hole_grid[(gx, gy)].append(hent)

    zones_by_layer = _cc_dd(list)
    for z in (getattr(pcb_data, 'zones', None) or ()):
        if not z.polygon:
            continue
        xs = [p[0] for p in z.polygon]
        ys = [p[1] for p in z.polygon]
        zones_by_layer[z.layer].append((z, min(xs), min(ys), max(xs), max(ys)))

    return {
        'inv': _INV,
        'bmin': _bmin,
        'max_nc': _max_nc,
        'win_base': _win_base,
        'seg_grid': seg_grid,
        'long_segs': long_segs,
        'max_seg_hw': max_seg_hw,
        'via_grid': via_grid,
        'max_via_r': max_via_r,
        'pad_grid': pad_grid,
        'plated_hole_grid': plated_hole_grid,
        'max_pad_ovr': max_pad_ovr,
        'zones_by_layer': zones_by_layer,
    }


def _connector_clear(x1, y1, x2, y2, width, layer, net_id, pcb_data, clearance,
                     net_clearances=None, _idx=None, ignore_foreign_zones=False):
    """True if a candidate connector segment keeps `clearance` from all OTHER
    nets' copper (segments on its layer, vias on any layer, pads on its layer)
    and the higher NPTH-to-track floor from copper-less drill holes.

    #436: `clearance` is the connector net's own floor; when `net_clearances`
    is given each foreign object is cleared at the pairwise max(clearance, its
    class), so an added connector never grazes a wider (impedance) neighbour."""
    from geometry_utils import segment_to_segment_distance, point_to_segment_distance
    from check_drc import segment_to_rect_distance
    from single_ended_routing import _seg_foreign_hole_dist
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from design_rules import override_clearance, board_min_clearance_cached
    half = width / 2

    def _req(fnid):
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(fnid, clearance))

    sx0, sx1 = (x1, x2) if x1 <= x2 else (x2, x1)
    sy0, sy1 = (y1, y2) if y1 <= y2 else (y2, y1)

    # NPTH (no-copper) drill holes (#370 B2): the pad/via/segment loops below
    # all measure to COPPER, so a connector drawn straight across a mounting
    # hole passed every check. Slot/offset drills handled by the capsule.
    #
    # #617 deliberately leaves this at the flat fab floor, for the same reason
    # as close_soft_joints: a stub-snap connector bridges a gap of at most
    # 1.5 track widths between copper that already exists, so raising it to a
    # declared min_hole_clearance drops the `snap_stub_gaps` repair without
    # removing the violation in 99.96% of the geometries where it fires.
    npth_clr = max(clearance, NPTH_TO_TRACK_CLEARANCE)
    _hole_win = (_idx['win_base'] if _idx is not None else _fast_scan_window_base(pcb_data, None)) + npth_clr + half
    if _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                              window=_hole_win) \
            < npth_clr + half - 1e-4:
        return False

    if _idx is not None:
        _inv = _idx['inv']
        _max_clr = clearance if clearance >= _idx['max_nc'] else _idx['max_nc']
        # Foreign segments on `layer`
        _sr = _max_clr + half + _idx['max_seg_hw'].get(layer, 0.0) + 1e-4
        _gx0 = int(math.floor((sx0 - _sr) * _inv))
        _gx1 = int(math.floor((sx1 + _sr) * _inv))
        _gy0 = int(math.floor((sy0 - _sr) * _inv))
        _gy1 = int(math.floor((sy1 + _sr) * _inv))
        _sg = _idx['seg_grid']
        _seen_s = set()
        for _gx in range(_gx0, _gx1 + 1):
            for _gy in range(_gy0, _gy1 + 1):
                for s in _sg.get((layer, _gx, _gy), ()):
                    if s.net_id == net_id:
                        continue
                    _sid = id(s)
                    if _sid in _seen_s:
                        continue
                    _seen_s.add(_sid)
                    _lim = _req(s.net_id) + half + s.width / 2
                    if ((s.start_x if s.start_x > s.end_x else s.end_x) < sx0 - _lim
                            or (s.start_x if s.start_x < s.end_x else s.end_x) > sx1 + _lim
                            or (s.start_y if s.start_y > s.end_y else s.end_y) < sy0 - _lim
                            or (s.start_y if s.start_y < s.end_y else s.end_y) > sy1 + _lim):
                        continue
                    if segment_to_segment_distance(x1, y1, x2, y2,
                                                   s.start_x, s.start_y, s.end_x, s.end_y) < _lim:
                        return False
        for s in _idx['long_segs'].get(layer, ()):
            if s.net_id == net_id:
                continue
            _lim = _req(s.net_id) + half + s.width / 2
            if ((s.start_x if s.start_x > s.end_x else s.end_x) < sx0 - _lim
                    or (s.start_x if s.start_x < s.end_x else s.end_x) > sx1 + _lim
                    or (s.start_y if s.start_y > s.end_y else s.end_y) < sy0 - _lim
                    or (s.start_y if s.start_y < s.end_y else s.end_y) > sy1 + _lim):
                continue
            if segment_to_segment_distance(x1, y1, x2, y2,
                                           s.start_x, s.start_y, s.end_x, s.end_y) < _lim:
                return False

        # Foreign vias
        _vr = _max_clr + half + _idx['max_via_r'] + 1e-4
        _vg = _idx['via_grid']
        for _gx in range(int(math.floor((sx0 - _vr) * _inv)), int(math.floor((sx1 + _vr) * _inv)) + 1):
            for _gy in range(int(math.floor((sy0 - _vr) * _inv)), int(math.floor((sy1 + _vr) * _inv)) + 1):
                for v in _vg.get((_gx, _gy), ()):
                    if v.net_id == net_id:
                        continue
                    _lim = _req(v.net_id) + half + getattr(v, 'size', 0.0) / 2
                    if v.x < sx0 - _lim or v.x > sx1 + _lim or v.y < sy0 - _lim or v.y > sy1 + _lim:
                        continue
                    if point_to_segment_distance(v.x, v.y, x1, y1, x2, y2) < _lim:
                        return False

        # Foreign pads on `layer` or wildcard '*'
        _bmin = _idx['bmin']
        _pr_q = max(_max_clr, _idx['max_pad_ovr']) + half + 1e-4
        _pg = _idx['pad_grid']
        _seen_p = set()
        _px0 = int(math.floor((sx0 - _pr_q) * _inv))
        _px1 = int(math.floor((sx1 + _pr_q) * _inv))
        _py0 = int(math.floor((sy0 - _pr_q) * _inv))
        _py1 = int(math.floor((sy1 + _pr_q) * _inv))
        for _gx in range(_px0, _px1 + 1):
            for _gy in range(_py0, _py1 + 1):
                for nid, pad, bx0, by0, bx1, by1 in _pg.get((layer, _gx, _gy), ()):
                    if nid == net_id:
                        continue
                    _pid = id(pad)
                    if _pid in _seen_p:
                        continue
                    _seen_p.add(_pid)
                    _plim = override_clearance(_req(nid), _bmin, pad) + half
                    if bx1 < sx0 - _plim or bx0 > sx1 + _plim or by1 < sy0 - _plim or by0 > sy1 + _plim:
                        continue
                    d = _segment_to_pad_copper_distance(x1, y1, x2, y2, pad, layer=layer)
                    if d < _plim:
                        return False

        # Foreign plated TH drill capsules (layer-independent: an inner-layer
        # connector must never cross a foreign F&B.Cu plated barrel/slot!)
        _phg = _idx['plated_hole_grid']
        if _phg:
            _seen_ph = set()
            for _gx in range(_px0, _px1 + 1):
                for _gy in range(_py0, _py1 + 1):
                    for nid, pad, ax, ay, bx, by, cr, hx0, hy0, hx1, hy1 in _phg.get((_gx, _gy), ()):
                        if nid == net_id:
                            continue
                        _pid = id(pad)
                        if _pid in _seen_ph:
                            continue
                        _seen_ph.add(_pid)
                        _plim = override_clearance(_req(nid), _bmin, pad) + half
                        if hx1 < sx0 - _plim or hx0 > sx1 + _plim or hy1 < sy0 - _plim or hy0 > sy1 + _plim:
                            continue
                        if segment_to_segment_distance(x1, y1, x2, y2, ax, ay, bx, by) - cr < _plim:
                            return False

        # Foreign zones on `layer` (teardrops are real copper and NEVER skipped)
        _zlist = _idx['zones_by_layer'].get(layer)
        if _zlist:
            from obstacle_map import point_in_polygon, point_to_polygon_edge_distance
            n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.05) + 1)
            for z, zx0, zy0, zx1, zy1 in _zlist:
                if z.net_id == net_id:
                    continue
                if ignore_foreign_zones and not getattr(z, 'teardrop', False):
                    continue
                _zlim = _req(z.net_id) + half
                if zx1 < sx0 - _zlim or zx0 > sx1 + _zlim or zy1 < sy0 - _zlim or zy0 > sy1 + _zlim:
                    continue
                for i in range(n + 1):
                    t = i / n
                    px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                    if point_in_polygon(px, py, z.polygon) or \
                            point_to_polygon_edge_distance(px, py, z.polygon) < _zlim:
                        return False
        return True

    _bmin = board_min_clearance_cached(pcb_data)
    for s in pcb_data.segments:
        if s.net_id == net_id or s.layer != layer:
            continue
        _lim = _req(s.net_id) + half + s.width / 2
        if ((s.start_x if s.start_x > s.end_x else s.end_x) < sx0 - _lim
                or (s.start_x if s.start_x < s.end_x else s.end_x) > sx1 + _lim
                or (s.start_y if s.start_y > s.end_y else s.end_y) < sy0 - _lim
                or (s.start_y if s.start_y < s.end_y else s.end_y) > sy1 + _lim):
            continue
        if segment_to_segment_distance(x1, y1, x2, y2,
                                       s.start_x, s.start_y, s.end_x, s.end_y) < _lim:
            return False
    for v in pcb_data.vias:
        if v.net_id == net_id:
            continue
        _lim = _req(v.net_id) + half + getattr(v, 'size', 0.0) / 2
        if v.x < sx0 - _lim or v.x > sx1 + _lim or v.y < sy0 - _lim or v.y > sy1 + _lim:
            continue
        if point_to_segment_distance(v.x, v.y, x1, y1, x2, y2) < _lim:
            return False
    from net_queries import expand_pad_layers
    from kicad_parser import pad_is_plated_through as _cc_pth, pad_drill_capsule as _cc_dcap
    _cu_layers = list(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None) or ['F.Cu', 'B.Cu'])
    for nid, pads in pcb_data.pads_by_net.items():
        if nid == net_id:
            continue
        for pad in pads:
            _plim = override_clearance(_req(nid), _bmin, pad) + half
            if layer in expand_pad_layers(pad.layers, _cu_layers):
                bx0, by0, bx1, by1 = _pad_copper_bbox(pad)
                if not (bx1 < sx0 - _plim or bx0 > sx1 + _plim or by1 < sy0 - _plim or by0 > sy1 + _plim):
                    d = _segment_to_pad_copper_distance(x1, y1, x2, y2, pad, layer=layer)
                    if d < _plim:
                        return False
            # Plated TH barrel/slot spans all layers even when unflashed on `layer`.
            if _cc_pth(pad) and ((pad.drill or 0.0) > 0.0 or (getattr(pad, 'drill_w', 0.0) or 0.0) > 0.0 or (getattr(pad, 'drill_h', 0.0) or 0.0) > 0.0):
                _ca, _cb, _cr = _cc_dcap(pad)
                if _cr > 0.0:
                    if segment_to_segment_distance(x1, y1, x2, y2, _ca[0], _ca[1], _cb[0], _cb[1]) - _cr < _plim:
                        return False
    # Other-net copper pours (planes): a connector must not enter or graze them.
    zones = getattr(pcb_data, 'zones', None)
    if zones:
        from obstacle_map import point_in_polygon, point_to_polygon_edge_distance
        n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.05) + 1)
        for z in zones:
            if z.net_id == net_id or z.layer != layer or not z.polygon:
                continue
            if ignore_foreign_zones and not getattr(z, 'teardrop', False):
                continue
            _zlim = _req(z.net_id) + half
            _zxs = [pt[0] for pt in z.polygon]
            _zys = [pt[1] for pt in z.polygon]
            if max(_zxs) < sx0 - _zlim or min(_zxs) > sx1 + _zlim or max(_zys) < sy0 - _zlim or min(_zys) > sy1 + _zlim:
                continue
            for i in range(n + 1):
                t = i / n
                px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                if point_in_polygon(px, py, z.polygon) or \
                        point_to_polygon_edge_distance(px, py, z.polygon) < _zlim:
                    return False
    return True


class PlaneCleanupDelta(NamedTuple):
    """Result of the plane-copper cleanup, as a board-independent DELTA so the
    CLI (file rewrite) and GUI (live pcbnew board) can apply the SAME cleanup.

    connectors        : List[Segment]  -- new copper to ADD (snap connectors,
                        micro-shift replacements, soft-joint bridges)
    segments_to_remove: List[Segment]  -- input copper to STRIP (dead-ends, grazes)
    vias_to_remove    : List[Via]
    snapped           : int            -- stub gaps closed (for the log line)
    """
    connectors: list
    segments_to_remove: list
    vias_to_remove: list
    snapped: int

    @property
    def is_empty(self):
        return not (self.connectors or self.segments_to_remove or self.vias_to_remove)


def compute_plane_copper_cleanup(pcb, plane_net_names, clearance: float = 0.1,
                                 grid_step: float = 0.05,
                                 progress_callback=None,
                                 track_width: float = None) -> "PlaneCleanupDelta":
    """Board-level core of the plane-copper cleanup (issues #84, #308, #319).

    Runs the ONE shared run_post_route_cleanup pipeline the signal fronts use --
    gap snap, graze prune, octolinear re-bend, micro-shift (full-grid cap,
    #308), cycle prune, dead-end sweep, soft-joint bridge -- on an already-parsed
    ``pcb`` (PCBData), and returns the cleanup as a PlaneCleanupDelta instead of
    touching any file. clean_plane_copper() (file front) and the GUI planes tab
    (live-board front) both call this, so the two CANNOT drift: a plane-cleanup
    fix lands in one place and both inherit it.

    The excluded passes are the ones a segment-level DELTA cannot express (via
    moves: #280/#281) or that need a routing write-list (phantom drop, width
    neck) -- neither applies to plane copper. microshift_max_shift = grid_step
    (not grid_step/2) because a plane-repair quantization graze can be a full
    grid cell (#308: on-grid track vs off-grid hole); each shift is still
    verified to clear all foreign copper and keep the net connected.
    """
    from types import SimpleNamespace
    from cleanup_pipeline import run_post_route_cleanup

    names = set(plane_net_names)
    scope = {nid for nid, net in pcb.nets.items() if net.name in names}
    if not scope:
        return PlaneCleanupDelta([], [], [], 0)

    plane_results: list = []
    _cfg = SimpleNamespace(clearance=clearance, grid_step=grid_step, track_width=track_width)
    _outcome = run_post_route_cleanup(
        plane_results, pcb, scope, _cfg,
        label='Plane ', phantom=False, via_nudge=False, neck=False,
        microshift_max_shift=grid_step,
        progress_callback=progress_callback)
    _raw_conns = [s for r in plane_results for s in (r.get('new_segments') or [])]
    _segs_rm = list(_outcome.input_strip_segments)
    if _raw_conns:
        from kicad_parser import is_immutable_copper as _is_imm_cpc
        _conn_ids = {id(s) for s in _raw_conns}
        _rm_ids = {id(s) for s in _segs_rm}

        def _ck_cpc(s):
            fx1, fy1, fx2, fy2 = float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y)
            wf = float(s.width)
            if not (math.isfinite(fx1) and math.isfinite(fy1)
                    and math.isfinite(fx2) and math.isfinite(fy2)
                    and math.isfinite(wf) and wf > 0.0):
                return None, None
            a = (round(fx1, 6), round(fy1, 6))
            b = (round(fx2, 6), round(fy2, 6))
            lo, hi = (a, b) if a <= b else (b, a)
            return (int(s.net_id), str(s.layer), lo, hi), round(wf, 6)

        def _locked_cpc(s):
            return bool(
                getattr(s, 'locked', False)
                or getattr(s, 'graphic', False)
                or _is_imm_cpc(s)
            )

        # Width-ignoring coincident segment dedup (GitHub #49): keep the widest
        # segment at every (net_id, layer, endpoints), never stripping locked/graphic
        # existing copper, and queueing superseded narrower unlocked existing segments
        # into _segs_rm so clean_plane_copper never ships coincident different-width pairs.
        _existing_max_w = {}
        _existing_unlocked = {}
        for s in pcb.segments:
            sid = id(s)
            if sid in _conn_ids or sid in _rm_ids:
                continue
            ck, w = _ck_cpc(s)
            if ck is None:
                continue
            if w > _existing_max_w.get(ck, -1.0):
                _existing_max_w[ck] = w
            if not _locked_cpc(s):
                _existing_unlocked.setdefault(ck, []).append((s, w))

        _target_max_w = dict(_existing_max_w)
        _parsed_conns = []
        for s in _raw_conns:
            ck, w = _ck_cpc(s)
            _parsed_conns.append((s, ck, w))
            if ck is not None and w > _target_max_w.get(ck, -1.0):
                _target_max_w[ck] = w

        _emitted_w = {}
        _dedup_conns = []
        for s, ck, w in _parsed_conns:
            if ck is None:
                continue
            if ck in _emitted_w and w <= _emitted_w[ck] + 1e-9:
                continue
            ex_w = _existing_max_w.get(ck, -1.0)
            if ex_w >= 0.0 and w <= ex_w + 1e-9:
                continue
            if w < _target_max_w.get(ck, -1.0) - 1e-9:
                continue
            if ck in _existing_unlocked:
                for ex_s, ex_sw in _existing_unlocked[ck]:
                    if ex_sw < w - 1e-9 and id(ex_s) not in _rm_ids:
                        _segs_rm.append(ex_s)
                        _rm_ids.add(id(ex_s))
            _emitted_w[ck] = w
            _dedup_conns.append(s)
        _raw_conns = _dedup_conns
    return PlaneCleanupDelta(
        connectors=_raw_conns,
        segments_to_remove=_segs_rm,
        vias_to_remove=list(getattr(_outcome, 'input_strip_vias', None) or []),
        snapped=_outcome.counts.get('stub_gaps_snapped', 0))


def clean_plane_copper(output_file: str, plane_net_names, clearance: float = 0.1,
                       grid_step: float = 0.05,
                       track_width: float = None) -> Tuple[int, int]:
    """FILE front for the plane-copper cleanup: parse the plane tool's OUTPUT
    FILE, compute the cleanup delta via compute_plane_copper_cleanup (the shared
    board-level core), and rewrite the file (stripping removed segments/vias,
    appending connectors). Because the board here IS a fresh parse of the file,
    the board==file contract holds by construction. Returns ``(snapped, removed)``.

    The GUI planes tab applies the SAME delta to the live pcbnew board instead of
    a file -- see kicad_routing_plugin/planes_gui.py -- so CLI and GUI plane
    copper come out identical.
    """
    clean_plane_copper._last_write_meta = None
    from kicad_parser import parse_kicad_pcb, board_uses_name_nets
    from kicad_writer import remove_segments_from_content, generate_segment_sexpr

    pcb = parse_kicad_pcb(output_file)
    with open(output_file, 'r', encoding='utf-8') as f:
        content = f.read()
    delta = compute_plane_copper_cleanup(pcb, plane_net_names, clearance, grid_step, track_width=track_width)
    if delta.is_empty:
        return 0, 0

    n2n = getattr(pcb, 'net_id_to_name', {}) or {}
    v10 = board_uses_name_nets(content)
    if delta.segments_to_remove:
        content, _ = remove_segments_from_content(content, delta.segments_to_remove,
                                                  n2n if v10 else None,
                                                  match_width=True)
    if delta.vias_to_remove:
        from plane_io import _remove_vias_at_positions
        content, _ = _remove_vias_at_positions(
            content, [(v.x, v.y) for v in delta.vias_to_remove],
            net_ids=[v.net_id for v in delta.vias_to_remove],
            net_names=[n2n.get(v.net_id) for v in delta.vias_to_remove])
    if delta.connectors:
        sexprs = [generate_segment_sexpr((s.start_x, s.start_y), (s.end_x, s.end_y),
                                         s.width, s.layer, s.net_id,
                                         n2n.get(s.net_id) if v10 else None)
                  for s in delta.connectors]
        lp = content.rfind(')')
        content = content[:lp] + '\n'.join(sexprs) + '\n' + content[lp:]
    import hashlib as _hl_cpc
    _cpc_bytes = content.encode('utf-8')
    with open(output_file, 'wb') as f:
        f.write(_cpc_bytes)
        f.flush()
        _cpc_st = os.fstat(f.fileno())
    clean_plane_copper._last_write_meta = {
        'alias_abs': os.path.abspath(output_file),
        'dev_ino': (_cpc_st.st_dev, _cpc_st.st_ino),
        'stat_sig': (_cpc_st.st_dev, _cpc_st.st_ino, _cpc_st.st_size, _cpc_st.st_mtime_ns, _cpc_st.st_ctime_ns),
        'digest': _hl_cpc.sha256(_cpc_bytes).hexdigest(),
    }
    return delta.snapped, len(delta.segments_to_remove)


class CastellationRetractDelta(NamedTuple):
    """Endpoint moves for castellated landings, as a board-independent DELTA so
    the CLI (file rewrite) and GUI (live pcbnew board) apply the SAME retract.

    moves: List[(segment, end, new_x, new_y)] -- `end` is 'start' or 'end';
           the named endpoint of `segment` moves to (new_x, new_y).
    """
    moves: list

    @property
    def is_empty(self):
        return not self.moves


def compute_castellated_landing_retract(pcb, board_edge_clearance: float,
                                        margin: float = 0.02
                                        ) -> "CastellationRetractDelta":
    """Board-level core of the castellated-landing retract (run-6 fix 1.7).

    A castellated pad's copper deliberately straddles the outline, so the
    router's landing on its center sits ON the board edge -- and while the PAD
    is the fab's business (pad_prop_castellated), the TRACK is graded
    SEGMENT-BOARD-EDGE. Run 5 hand-trimmed those landings (two boards, values
    like y60.52/y80.48) every convergence lap. This computes the same trim:
    for each segment endpoint that lies inside a same-net castellated pad and
    closer to the outline than `board_edge_clearance + width/2 + margin`, pull
    the endpoint back ALONG the segment to the first point that clears -- capped
    at the pad's inner reach, so the landing always stays on pad copper and
    connectivity is preserved by the pad itself.

    Deliberately skipped: endpoints that coincide with other same-net copper
    endpoints (a joint inside the pad -- moving one side would open the joint),
    pads with residual rect tilt (the axis-aligned containment test would
    lie), and KiCad-locked or `sense:`-held tracks (`_locked`, #521/#1279):
    the file front strips a moved track and re-emits it under a new uuid,
    which took a held member out of its group and left the next parse
    refusing the branch. Measured against the real Edge.Cuts rings
    (check_drc's geometry), falling back to the bbox when the board has no
    usable outline.
    """
    from check_drc import board_edge_geometry, _point_to_rings_distance
    pads = [p for fp in pcb.footprints.values() for p in fp.pads
            if getattr(p, 'castellated', False) and abs(getattr(p, 'rect_rotation', 0.0)) < 1e-6]
    if not pads:
        return CastellationRetractDelta([])
    rings, _outer, _cutouts = board_edge_geometry(pcb.board_info)
    if not rings:
        b = getattr(pcb.board_info, 'board_bounds', None)
        if not b:
            return CastellationRetractDelta([])
        rings = [[(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])]]

    by_net: Dict[int, list] = {}
    for p in pads:
        by_net.setdefault(p.net_id, []).append(p)

    # Joint map: how many same-net copper endpoints (segment ends, via centers)
    # sit at each rounded position.
    joints: Dict[tuple, int] = {}
    for s in pcb.segments:
        for x, y in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            k = (s.net_id, round(x, 3), round(y, 3))
            joints[k] = joints.get(k, 0) + 1
    for v in pcb.vias:
        k = (v.net_id, round(v.x, 3), round(v.y, 3))
        joints[k] = joints.get(k, 0) + 1

    def _pad_covers(pad, layer):
        return any(l == layer or l == '*.Cu' for l in pad.layers)

    def _inside(pad, x, y, eps=1e-6):
        return (abs(x - pad.global_x) <= pad.size_x / 2 + eps and
                abs(y - pad.global_y) <= pad.size_y / 2 + eps)

    moves = []
    for s in pcb.segments:
        cands = by_net.get(s.net_id)
        if not cands or _locked(s):
            continue
        for end, (x, y), (ox, oy) in (
                ('start', (s.start_x, s.start_y), (s.end_x, s.end_y)),
                ('end', (s.end_x, s.end_y), (s.start_x, s.start_y))):
            pad = next((p for p in cands
                        if _pad_covers(p, s.layer) and _inside(p, x, y)), None)
            if pad is None:
                continue
            required = board_edge_clearance + s.width / 2 + margin
            if _point_to_rings_distance(x, y, rings) >= required:
                continue
            if joints.get((s.net_id, round(x, 3), round(y, 3)), 0) > 1:
                continue  # a joint: moving only this side would open it
            length = math.hypot(ox - x, oy - y)
            if length < 1e-6:
                continue
            ux, uy = (ox - x) / length, (oy - y) / length
            # Exit distance of the pullback ray from the pad rect: the landing
            # must stay on pad copper.
            t_cap = length
            for delta, u, half in ((pad.global_x - x, ux, pad.size_x / 2),
                                   (pad.global_y - y, uy, pad.size_y / 2)):
                if abs(u) > 1e-9:
                    t_exit = (delta + math.copysign(half, u)) / u
                    t_cap = min(t_cap, max(0.0, t_exit))
            best = None
            t = 0.0
            while t <= t_cap + 1e-9:
                nx, ny = x + ux * t, y + uy * t
                if _point_to_rings_distance(nx, ny, rings) >= required:
                    best = (nx, ny)
                    break
                t += 0.01
            if best is None:
                # best effort: the pad's inner reach, if it actually helps
                nx, ny = x + ux * t_cap, y + uy * t_cap
                if _point_to_rings_distance(nx, ny, rings) > \
                        _point_to_rings_distance(x, y, rings) + 1e-9:
                    best = (nx, ny)
            if best is not None:
                moves.append((s, end, round(best[0], 4), round(best[1], 4)))
    return CastellationRetractDelta(moves)


def retract_castellated_landings(output_file: str,
                                 board_edge_clearance: float) -> int:
    """FILE front for the castellated-landing retract: parse the routed OUTPUT
    FILE, compute the endpoint moves via compute_castellated_landing_retract
    (the shared board-level core), and rewrite the file (each moved segment is
    stripped and re-emitted with the retracted endpoint). Returns the number of
    landings retracted. The GUI applies the SAME delta to the live pcbnew board
    (gui_utils.apply_castellated_landing_retract), so the two cannot drift."""
    from kicad_parser import parse_kicad_pcb, board_uses_name_nets
    from kicad_writer import remove_segments_from_content, generate_segment_sexpr

    pcb = parse_kicad_pcb(output_file)
    delta = compute_castellated_landing_retract(pcb, board_edge_clearance)
    if delta.is_empty:
        return 0
    with open(output_file, 'r', encoding='utf-8') as f:
        content = f.read()
    n2n = getattr(pcb, 'net_id_to_name', {}) or {}
    v10 = board_uses_name_nets(content)
    content, _ = remove_segments_from_content(
        content, [m[0] for m in delta.moves], n2n if v10 else None)
    sexprs = []
    for s, end, nx, ny in delta.moves:
        sx, sy = (nx, ny) if end == 'start' else (s.start_x, s.start_y)
        ex, ey = (nx, ny) if end == 'end' else (s.end_x, s.end_y)
        sexprs.append(generate_segment_sexpr(
            (sx, sy), (ex, ey), s.width, s.layer, s.net_id,
            n2n.get(s.net_id) if v10 else None))
    lp = content.rfind(')')
    content = content[:lp] + '\n'.join(sexprs) + '\n' + content[lp:]
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"  Castellated landings: {len(delta.moves)} track end(s) retracted "
          f"inside the edge-clearance zone (pad_prop_castellated)")
    return len(delta.moves)


def _rk3(x, y):
    """Endpoint-coincidence key at the soft-joint rounding (1um)."""
    return (round(x, 3), round(y, 3))


def _soft_joint_pairs_from_dangles(dangles):
    """Pair up unanchored same-layer degree-1 dangles into canonical soft-joint frozensets."""
    from collections import defaultdict
    from routing_constants import SOFT_JOINT_MIN_GAP
    pairs = set()
    for _layer, ends in dangles.items():
        n_ends = len(ends)
        if n_ends < 2:
            continue
        if n_ends <= 24:
            for i in range(n_ends):
                ki, xi, yi, wi, gi, oi = ends[i]
                for j in range(i + 1, n_ends):
                    kj, xj, yj, wj, gj, oj = ends[j]
                    if oi == oj or (gi and gj):
                        continue
                    gap = math.hypot(xi - xj, yi - yj)
                    if SOFT_JOINT_MIN_GAP < gap < (wi + wj) / 2.0 - 1e-6:
                        pairs.add(frozenset((ki, kj)))
        else:
            # Spatial bucket over dangles (R3-3): O(D) instead of O(D^2)
            max_w = max((e[3] or 0.0) for e in ends)
            ecell = max(max_w, 0.5)
            ebuckets = defaultdict(list)
            for idx, e in enumerate(ends):
                ebuckets[(int(e[1] // ecell), int(e[2] // ecell))].append(idx)
            for i in range(n_ends):
                ki, xi, yi, wi, gi, oi = ends[i]
                bx, by = int(xi // ecell), int(yi // ecell)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for j in ebuckets.get((bx + dx, by + dy), ()):
                            if j <= i:
                                continue
                            kj, xj, yj, wj, gj, oj = ends[j]
                            if oi == oj or (gi and gj):
                                continue
                            gap = math.hypot(xi - xj, yi - yj)
                            if SOFT_JOINT_MIN_GAP < gap < (wi + wj) / 2.0 - 1e-6:
                                pairs.add(frozenset((ki, kj)))
    return pairs


def _soft_joint_pairs(segs, vias, pads, *, _pv_cache=None):
    """Canonical set of SOFT-JOINT pairs among ``segs``: same-layer degree-1
    free ends (not anchored on a same-net via/pad) whose round end caps overlap
    without the endpoints being coincident. Each pair is a frozenset of two
    (layer, rounded-point) keys, so pair sets from different segment subsets of
    the same net are directly comparable."""
    from collections import defaultdict
    from net_queries import expand_pad_layers as _sjp_expand_pl
    from connectivity import COINCIDENCE_TOL as _SJP_TOL
    from kicad_parser import pad_is_plated_through

    # Wave 49: single-pass endpoint rounding + early exit when no layer has >= 2
    # degree-1 endpoints (avoids building pad/via spatial grids on clean nets).
    if not isinstance(segs, (list, tuple)):
        # Preserve original two-pass exhaustion semantics for one-shot iterators.
        for _s in segs:
            _ = (_s.layer, _rk3(_s.start_x, _s.start_y), _rk3(_s.end_x, _s.end_y))
        return set()
    deg = defaultdict(int)
    seg_keys = []
    _sk_app = seg_keys.append
    _sk_memo = _pv_cache.setdefault('_sk_memo', {}) if _pv_cache is not None else None
    _round = round
    for s in segs:
        lyr = s.layer
        sx, sy = s.start_x, s.start_y
        ex, ey = s.end_x, s.end_y
        if (_sk_memo is not None and type(sx) in (float, int) and type(sy) in (float, int) and type(ex) in (float, int) and type(ey) in (float, int) and sx == sx and sy == sy and ex == ex and ey == ey):
            _rk = (lyr, sx, sy, ex, ey)
            _hit = _sk_memo.get(_rk)
            if _hit is not None:
                ka, kb = _hit
                deg[ka] += 1
                deg[kb] += 1
                _sk_app((s, lyr, ka, sx, sy, kb, ex, ey))
                continue
            ka = (lyr, (_round(sx, 3), _round(sy, 3)))
            kb = (lyr, (_round(ex, 3), _round(ey, 3)))
            _sk_memo[_rk] = (ka, kb)
            deg[ka] += 1
            deg[kb] += 1
            _sk_app((s, lyr, ka, sx, sy, kb, ex, ey))
            continue
        r_sx, r_sy = _round(sx, 3), _round(sy, 3)
        r_ex, r_ey = _round(ex, 3), _round(ey, 3)
        ka = (lyr, (r_sx, r_sy))
        kb = (lyr, (r_ex, r_ey))
        deg[ka] += 1
        deg[kb] += 1
        # Only cache finite keys (NaN != NaN causes pass-2 key miss in baseline)
        _ka_ok = (r_sx == r_sx and r_sy == r_sy)
        _kb_ok = (r_ex == r_ex and r_ey == r_ey)
        _sk_app((s, lyr, ka if _ka_ok else None, sx, sy, kb if _kb_ok else None, ex, ey))
    deg1_by_layer = defaultdict(int)
    for (lyr, _pt), cnt in deg.items():
        if cnt == 1:
            deg1_by_layer[lyr] += 1
    active_layers = [lyr for lyr, cnt in deg1_by_layer.items() if cnt >= 2]
    if not active_layers:
        return set()
    active_layer_set = set(active_layers)

    # Pre-index vias and pads with exact copper bboxes + expanded layers so
    # anchored() avoids calling endpoint_reaches_pad / expand_pad_layers on
    # distant or wrong-layer pads. When a caller passes a per-net `_pv_cache`
    # dict over immutable (vias, pads), reuse both the spatial index and exact
    # `(x, y, layer, width) -> anchored` memo across trials.
    _acell = 2.0
    _pvc_key = None
    _anc_memo = None
    if _pv_cache is not None:
        _pvc_key = (id(vias), len(vias) if vias is not None else 0,
                    id(pads), len(pads) if pads is not None else 0,
                    tuple(sorted(active_layers)))
        _pvc_ent = _pv_cache.get(_pvc_key)
    else:
        _pvc_ent = None
    if _pvc_ent is not None:
        _vmeta, _pmeta, _use_ap_grid, _vgrid, _pgrid, _vmax_r, _anc_memo = _pvc_ent
    else:
        _vlist = list(vias or ())
        _vmeta = [(v, v.x, v.y, (getattr(v, 'size', 0.6) or 0.6) * 0.5) for v in _vlist]
        _pmeta = []
        _pl_memo_sjp = {}
        _al_fs = frozenset(active_layers)
        for p in (pads or ()):
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            if pad_is_plated_through(p):
                _pl = _al_fs
            else:
                _pk = tuple(getattr(p, 'layers', None) or ())
                _pl = _pl_memo_sjp.get(_pk)
                if _pl is None:
                    _pl = frozenset(_sjp_expand_pl(list(_pk), active_layers))
                    _pl_memo_sjp[_pk] = _pl
            if not _pl:
                continue
            _bx0, _by0, _bx1, _by1 = _pad_copper_bbox(p)
            _pmeta.append((p, _bx0, _by0, _bx1, _by1, _pl))

        _use_ap_grid = (len(_vmeta) + len(_pmeta)) > 16
        _vgrid = None
        _pgrid = None
        _vmax_r = 0.0
        if _use_ap_grid:
            _vgrid = defaultdict(list)
            for _ve in _vmeta:
                if _ve[3] > _vmax_r:
                    _vmax_r = _ve[3]
                _vgrid[(int(_ve[1] // _acell), int(_ve[2] // _acell))].append(_ve)
            _pgrid = defaultdict(list)
            for _pe in _pmeta:
                _gx0, _gx1 = int(_pe[1] // _acell), int(_pe[3] // _acell)
                _gy0, _gy1 = int(_pe[2] // _acell), int(_pe[4] // _acell)
                for _gx in range(_gx0, _gx1 + 1):
                    for _gy in range(_gy0, _gy1 + 1):
                        _pgrid[(_gx, _gy)].append(_pe)
        if _pv_cache is not None and _pvc_key is not None:
            _anc_memo = {}
            _pv_cache[_pvc_key] = (_vmeta, _pmeta, _use_ap_grid, _vgrid, _pgrid, _vmax_r, _anc_memo)

    def anchored(x, y, layer, width):
        if _anc_memo is not None:
            _ak = (x, y, layer, width)
            _av = _anc_memo.get(_ak)
            if _av is not None:
                return _av
        r = (width or 0.0) / 2.0
        _m = (r if r > _SJP_TOL else _SJP_TOL) + 1e-4
        res = False
        if not _use_ap_grid:
            for v, vx, vy, vr in _vmeta:
                _rv = vr + _m
                if abs(x - vx) <= _rv and abs(y - vy) <= _rv:
                    if endpoint_reaches_via(x, y, r, v, (layer,)):
                        res = True
                        break
            if not res:
                for p, bx0, by0, bx1, by1, pl in _pmeta:
                    if layer in pl and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                        if endpoint_reaches_pad(x, y, r, (layer,), p):
                            res = True
                            break
        else:
            if _vmeta:
                mv = _vmax_r + _m
                x0, x1 = int((x - mv) // _acell), int((x + mv) // _acell)
                y0, y1 = int((y - mv) // _acell), int((y + mv) // _acell)
                for gx in range(x0, x1 + 1):
                    if res:
                        break
                    for gy in range(y0, y1 + 1):
                        if res:
                            break
                        for v, vx, vy, vr in _vgrid.get((gx, gy), ()):
                            _rv = vr + _m
                            if abs(x - vx) <= _rv and abs(y - vy) <= _rv:
                                if endpoint_reaches_via(x, y, r, v, (layer,)):
                                    res = True
                                    break
            if not res and _pmeta:
                x0, x1 = int((x - _m) // _acell), int((x + _m) // _acell)
                y0, y1 = int((y - _m) // _acell), int((y + _m) // _acell)
                for gx in range(x0, x1 + 1):
                    if res:
                        break
                    for gy in range(y0, y1 + 1):
                        if res:
                            break
                        for p, bx0, by0, bx1, by1, pl in _pgrid.get((gx, gy), ()):
                            if layer in pl and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                                if endpoint_reaches_pad(x, y, r, (layer,), p):
                                    res = True
                                    break
        if _anc_memo is not None:
            _anc_memo[(x, y, layer, width)] = res
        return res

    dangles = defaultdict(list)  # layer -> [(key, x, y, width, is_graphic, seg_id)]
    seen = set()
    for s, lyr, ka, sx, sy, kb, ex, ey in seg_keys:
        if lyr not in active_layer_set:
            continue
        if ka is not None and deg[ka] == 1 and ka not in seen:
            if not anchored(sx, sy, lyr, s.width):
                seen.add(ka)
                dangles[lyr].append((ka, sx, sy, s.width,
                                     getattr(s, 'graphic', False), id(s)))
        if kb is not None and deg[kb] == 1 and kb not in seen:
            if not anchored(ex, ey, lyr, s.width):
                seen.add(kb)
                dangles[lyr].append((kb, ex, ey, s.width,
                                     getattr(s, 'graphic', False), id(s)))
    return _soft_joint_pairs_from_dangles(dangles)


def _restore_soft_joint_bridges(kept, removed, vias, pads):
    """Restrictive guard for the copper-removal passes (issue #319): put back any
    just-removed segment whose removal CREATED a new SOFT JOINT anywhere on the
    net -- two dangling free ends (degree-1, not on a via/pad) held together only
    by cap overlap.

    sweep_dead_ends / prune_redundant_cycles gate removals on the OVERLAP
    connectivity model, which counts cap overlap as "still connected" and so
    happily deletes the coincident bridge between two pieces (butterstick DQ5's
    escape<->tap link). Generalized from the original both-endpoints-of-the-
    removed-segment shape: the confirmed glasgow B1 mechanism is a removal that
    turns a NEIGHBOUR endpoint into a degree-1 dangle which then cap-overlaps a
    THIRD dangle elsewhere on the net -- the old guard missed it, which is why
    mirroring the sweep into pcb_data used to let close_soft_joints plant a
    butterfly bridge. Soft joints that existed BEFORE the removals (router-born)
    never trigger a restore -- repairing those is close_soft_joints' job.

    This pass NEVER removes copper -- it only moves segments back from
    ``removed`` to ``kept`` -- so it cannot regress connectivity or change any
    connectivity definition anywhere; it just stops the subtractive passes from
    manufacturing a soft joint. Returns updated ``(kept, removed)``.
    """
    if not removed:
        return kept, removed
    baseline = _soft_joint_pairs(list(kept) + list(removed), vias, pads)
    for _ in range(len(removed)):
        new_pairs = _soft_joint_pairs(kept, vias, pads) - baseline
        if not new_pairs:
            break
        hot = {key for pair in new_pairs for key in pair}
        restored = False
        for r in list(removed):
            if ((r.layer, _rk3(r.start_x, r.start_y)) in hot
                    or (r.layer, _rk3(r.end_x, r.end_y)) in hot):
                # Restoring r re-anchors the dangle (its degree rises above 1),
                # dissolving the new pair. r's other end may re-add a dangle,
                # but any pair that one forms was already in the baseline.
                kept.append(r)
                removed.remove(r)
                restored = True
                break
        if not restored:
            break  # gap not attributable to these removals; leave it
    return kept, removed


def _prune_sub_cell_slivers(net_id, prunable, vias, pads, zones, eps,
                            anchor_segments=None, tol=None,
                            zone_credit_validator=None,
                            fill_anchor_validator=None, pcb_data=None):
    """#672: drop a net's dead-end pieces SHORTER THAN ``eps`` -- and only
    those -- when the net grades no worse without them.

    This is the sliver-only twin of ``_safe_prune_net`` for nets the sweep
    otherwise leaves untouched (the #473 unfinished-net exemption). The
    candidate set is every dead end ``prune_dead_end_segments`` reports --
    an ISOLATED fragment, a spur off a through-path or a T-junction, or a
    stub off a pad/via -- filtered to length < ``eps``: a stub shorter than
    one routing cell offers no landing its root does not already offer, so
    the escape exemption the full sweep's per-commit mode keeps does not
    apply. A piece whose free end lands on a same-net fill, or that bridges
    two neighbours (no free end), is never a dead end and so never offered.
    Locked and graphic copper is never removed. Each round is gated by the
    authoritative ``check_net_connectivity`` (disconnected-pad count AND
    component count
    must not rise, the same two terms the dangling-via drop grades), first
    as a batch, then per piece when the batch is refused; removing one
    piece can expose the next, so it iterates to a fixpoint. Returns
    ``(kept, removed)`` over ``prunable``."""
    if tol is None:
        from connectivity import COINCIDENCE_TOL
        tol = COINCIDENCE_TOL
    from check_connected import check_net_connectivity
    anchor = list(anchor_segments or [])
    _fa = fill_anchor_validator or zone_credit_validator

    def _short(s):
        return (math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) < eps
                and not getattr(s, 'graphic', False)
                and not _locked(s))

    def _grade(segs):
        r = check_net_connectivity(net_id, anchor + list(segs), vias, pads,
                                   zones,
                                   zone_credit_validator=zone_credit_validator,
                                   pcb_data=pcb_data)
        return (len(r.get('disconnected_pads') or []),
                r.get('num_components') or 1)

    kept = list(prunable)
    removed = []
    base = None
    rejected = set()
    for _ in range(64):
        _, cands = prune_dead_end_segments(kept, anchor_segments=anchor or None,
                                           vias=vias, pads=pads, tol=tol,
                                           keep_terminal_escapes=False,
                                           fill_anchor=_fa)
        cands = [c for c in cands if _short(c) and id(c) not in rejected]
        if not cands:
            break
        if base is None:
            base = _grade(kept)
        cid = {id(c) for c in cands}
        trial = [s for s in kept if id(s) not in cid]
        g = _grade(trial)
        if g[0] <= base[0] and g[1] <= base[1]:
            kept = trial
            removed.extend(cands)
            continue
        progress = False
        for c in cands:
            trial = [s for s in kept if s is not c]
            g = _grade(trial)
            if g[0] <= base[0] and g[1] <= base[1]:
                kept = trial
                removed.append(c)
                progress = True
            else:
                rejected.add(id(c))
        if not progress:
            break
    return kept, removed


def sweep_dead_ends(results, pcb_data: PCBData, scope_net_ids=None,
                    protect_net_ids=None,
                    tol: float = None,
                    keep_input_copper: bool = False,
                    sliver_eps: float = 0.0) -> Tuple[int, int, List[Segment]]:
    """Final whole-net dead-end sweep, after routing has settled (issue #84).

    the per-commit self-intersection clean (removed #159) used to fix
    self-intersections (its short-appendix trim was removed in #148 as redundant
    with this sweep), so dead ends survive on nets that otherwise route
    100% and pass DRC + connectivity: a tap tail superseded by a rip-and-reroute,
    a spur left when a blocker was ripped, and -- the dominant source -- fanout /
    escape stubs from earlier pipeline stages that a net routed away from or never
    completed. This prunes each in-scope net's FULL board copper once via
    prune_dead_end_segments, so original (input-file) dead copper is reached too,
    not only this run's new copper.

    Removed copper is split by origin:
      * segments/vias produced by this run (present in ``results``) are dropped
        from the write-list in place;
      * original input-file segments are returned so the caller can strip them
        from the output (the writer otherwise copies the input verbatim).

    ``scope_net_ids`` limits the sweep to the nets this run was asked to route
    (so untouched planes / excluded nets are never altered); None sweeps every net
    with copper. ``keep_input_copper`` makes original input-file copper read-only:
    it still anchors degree / T-junction / connectivity decisions (as
    ``anchor_segments``) but is never a removal candidate — for chained flows
    whose earlier stages author escape stubs that a later run must still see.

    ``sliver_eps`` (#672) is the one exception to the ``protect_net_ids``
    exemption: a PROTECTED net still loses a dead-end piece SHORTER THAN
    ``sliver_eps`` -- an isolated fragment, or a spur off a through-path --
    when the authoritative connectivity check grades the net no worse without
    it. The caller passes one routing cell (``config.grid_step``): no A* span
    is shorter than a cell, so such a piece can only be rip/restore/prune
    debris, and it is too short to be the landing site the exemption exists
    to keep (its root, which stays, is). Measured motive: a 0.02mm same-net
    sliver of a net being retried across an iteration ladder shipped
    overlapping a foreign track as a real seg-seg violation, because the
    exemption kept it every step. A piece with no free end (bridging two
    neighbours, or pad-to-track) or whose free end lands on a fill is never
    a candidate; a removal the gate refuses is kept. 0 disables the pass.
    Returns ``(segments_removed, vias_removed, original_segments_to_remove)``.
    """
    from collections import defaultdict

    if tol is None:
        from connectivity import COINCIDENCE_TOL
        tol = COINCIDENCE_TOL  # #320: the one strict coincidence tolerance

    routed_seg_ids = set()
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_ids.add(id(s))

    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)

    all_zones = getattr(pcb_data, 'zones', []) or []
    removed_routed_ids = set()
    original_to_remove = []
    kept_segs_by_net = {}
    for net_id, net_segs in segs_by_net.items():
        # Nets with UNFINISHED pads keep everything: their "dead ends" are
        # the landing sites the next chain step (or the #468 restore, or a
        # rescue) routes to. The sweep's own docstring says it prunes stubs
        # a net "never completed" -- for a net still failed this run that is
        # exactly the copper a later pass needs, and sweeping it each step
        # ERODED failed nets across a chain (the #473 USB_D_N trunk decay:
        # rip gaps -> fragments graded dead -> swept -> next step starts
        # with less copper, repeat).
        _protected = bool(protect_net_ids and net_id in protect_net_ids)
        if _protected and not (sliver_eps and sliver_eps > 0):
            kept_segs_by_net[net_id] = net_segs
            continue
        vias = [v for v in pcb_data.vias if v.net_id == net_id]
        pads = pcb_data.pads_by_net.get(net_id, [])
        zones = [z for z in all_zones if z.net_id == net_id]
        _zcv = None
        _zfa = None
        if zones:
            from check_connected import make_real_fill_validator
            _fvb = {}
            _zcv = make_real_fill_validator(pcb_data, net_id,
                                            shared_buckets=_fvb)
            _zfa = make_model_fill_anchor(
                pcb_data, net_id,
                fallback=make_real_fill_validator(pcb_data, net_id,
                                                  margin=0.02,
                                                  shared_buckets=_fvb))
        anchor = []
        if keep_input_copper:
            # Input copper is read-only: anchor it (counts for degree/T-junction/
            # connectivity in the pruner) instead of offering it as a candidate.
            anchor = [s for s in net_segs if id(s) not in routed_seg_ids]
            net_segs = [s for s in net_segs if id(s) in routed_seg_ids]
        if any(_locked(s) for s in net_segs):
            # KiCad-locked copper anchors the same way, always (#1261).
            anchor = anchor + [s for s in net_segs if _locked(s)]
            net_segs = [s for s in net_segs if not _locked(s)]
        if _protected:
            # #672: the exemption keeps every landing site; a sub-cell
            # sliver is not one. Everything else on this net stays.
            kept, removed = _prune_sub_cell_slivers(
                net_id, net_segs, vias, pads, zones, sliver_eps,
                anchor_segments=anchor or None, tol=tol,
                zone_credit_validator=_zcv, fill_anchor_validator=_zfa,
                pcb_data=pcb_data)
        else:
            kept, removed = _safe_prune_net(net_id, net_segs, vias, pads, zones,
                                            anchor_segments=anchor or None,
                                            zone_credit_validator=_zcv,
                                            fill_anchor_validator=_zfa,
                                            aggressive=True, tol=tol,
                                            pcb_data=pcb_data)
        # #319: never delete a coincident bridge and leave a soft joint.
        kept, removed = _restore_soft_joint_bridges(list(kept) + anchor, removed,
                                                    vias, pads)
        # Copper graphics (#337) participate in the connectivity ANALYSIS above
        # (a routed stub may genuinely continue through one) but are immutable
        # input art: force-keep any the pruner selected (the writer has no
        # (segment) block to strip anyway).
        g = [x for x in removed if getattr(x, 'graphic', False)]
        if g:
            kept = list(kept) + g
            removed = [x for x in removed if not getattr(x, 'graphic', False)]
        kept_segs_by_net[net_id] = kept
        for s in removed:
            if id(s) in routed_seg_ids:
                removed_routed_ids.add(id(s))
            else:
                original_to_remove.append(s)

    if removed_routed_ids:
        for r in results:
            segs = r.get('new_segments')
            if segs:
                r['new_segments'] = [s for s in segs if id(s) not in removed_routed_ids]

    # Drop routed vias left unsupported by the pruning: no kept same-net segment
    # endpoint and no pad lands on them. Original vias are left in place (their
    # dead-end segment, if any, would have anchored on them and not been removed).
    removed_via_ids = set()
    for net_id, kept in kept_segs_by_net.items():
        pad_pts = []
        for p in pcb_data.pads_by_net.get(net_id, []):
            px = getattr(p, 'global_x', getattr(p, 'x', 0.0))
            py = getattr(p, 'global_y', getattr(p, 'y', 0.0))
            psize = max(getattr(p, 'size_x', 0.5), getattr(p, 'size_y', 0.5))
            pad_pts.append((px, py, psize))
        endpoints = []
        for s in kept:
            endpoints.append((s.start_x, s.start_y))
            endpoints.append((s.end_x, s.end_y))
        for r in results:
            for v in r.get('new_vias') or []:
                if v.net_id != net_id or id(v) in removed_via_ids:
                    continue
                # PHYSICAL-attach test, not endpoint coincidence (#320): a
                # segment lands on a via when its endpoint is inside the via
                # barrel copper (radius), same as the pad test below uses the
                # pad size. Grading this at the 0.02 chaining tol trimmed a
                # LOAD-BEARING via whose track endpoint sat ~30um off-center
                # (glasgow Z0: via + 7 segs dropped, pad stranded).
                _v_reach = max(getattr(v, 'size', 0.0) / 2.0, 0.05)
                supported = any(math.hypot(v.x - ex, v.y - ey) < _v_reach for ex, ey in endpoints) \
                    or any(math.hypot(v.x - px, v.y - py) < ps / 2 + 0.05 for px, py, ps in pad_pts)
                if not supported:
                    removed_via_ids.add(id(v))
    if removed_via_ids:
        # The physical-attach heuristic is a proxy and has dropped a LOAD-
        # BEARING via before (glasgow Z0, patched by widening reach -- but any
        # endpoint past _v_reach still trips it). VERIFY per net with the
        # authoritative connectivity check, exactly like prune_redundant_cycles:
        # if dropping a net's "unsupported" vias splits it or strands a pad,
        # keep that net's vias (a floating via is cosmetic; a broken net is
        # not, #329 audit).
        from check_connected import check_net_connectivity
        for net_id, kept in kept_segs_by_net.items():
            net_vias_all, _seen = [], set()
            for v in [v for v in pcb_data.vias if v.net_id == net_id] + \
                     [v for r in results for v in (r.get('new_vias') or []) if v.net_id == net_id]:
                if id(v) not in _seen:
                    _seen.add(id(v))
                    net_vias_all.append(v)
            drop = [v for v in net_vias_all if id(v) in removed_via_ids]
            if not drop:
                continue
            pads = pcb_data.pads_by_net.get(net_id, [])
            zones = [z for z in all_zones if z.net_id == net_id]
            _zcv3 = None
            if zones:
                from check_connected import make_real_fill_validator
                _zcv3 = make_real_fill_validator(pcb_data, net_id)
            before = check_net_connectivity(net_id, kept, net_vias_all, pads,
                                            zones, zone_credit_validator=_zcv3,
                                            pcb_data=pcb_data)
            keep_v = [v for v in net_vias_all if id(v) not in removed_via_ids]
            after = check_net_connectivity(net_id, kept, keep_v, pads, zones,
                                           zone_credit_validator=_zcv3,
                                           pcb_data=pcb_data)
            if (before.get('connected') and not after.get('connected')) or \
               len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or \
               (after.get('num_components') or 1) > (before.get('num_components') or 1):
                for v in drop:
                    removed_via_ids.discard(id(v))
        for r in results:
            vias = r.get('new_vias')
            if vias:
                r['new_vias'] = [v for v in vias if id(v) not in removed_via_ids]

    # Uniform mutation contract (#319): mirror the removals into pcb_data so
    # that after this pass -- like after every other cleanup pass -- pcb_data IS
    # the board that will be written, and everything downstream
    # (close_soft_joints' endpoint degrees, the board-vs-file ledger) reads
    # truth instead of pre-sweep fiction. Two failure paths were found here
    # (the glasgow_revC B1 regression) and are both fixed at the source:
    #   (1) the #220/#284 stale-input strip read live pcb_data as "the final
    #       board" and over-removed load-bearing input copper -- it now
    #       references a frozen, object-copied pre-cleanup snapshot
    #       (route.py freeze hook in the cleanup pipeline);
    #   (2) close_soft_joints would bridge the gaps the sweep opened (glasgow:
    #       a 24.8um bridge on /IO_Banks/Z4_P), perturbing the board the next
    #       chain step starts from (rip-reroute butterfly) -- now prevented at
    #       the source: the generalized _restore_soft_joint_bridges guard above
    #       restores ANY removal that would create a new soft joint (including
    #       the neighbour-dangle shape that caused B1), so the sweep cannot
    #       open a gap for close to see in the first place.
    orig_ids = {id(s) for s in original_to_remove}
    if removed_routed_ids or orig_ids:
        pcb_data.segments = [s for s in pcb_data.segments
                             if id(s) not in removed_routed_ids and id(s) not in orig_ids]
    if removed_via_ids:
        pcb_data.vias = [v for v in pcb_data.vias if id(v) not in removed_via_ids]

    segs_removed = len(removed_routed_ids) + len(original_to_remove)
    return segs_removed, len(removed_via_ids), original_to_remove


def _via_support_layers(v, segs, pads, zones, copper_layers):
    """Copper layers on which same-net copper actually reaches the via
    barrel: segments (body distance, not endpoint coincidence), pads
    (plated barrel credits the whole span; SMD its own copper layers),
    zone polygons. A via supported on <=1 layer of its span joins
    nothing -- KiCad's own `via_dangling` rule."""
    from check_weird import _via_span
    span = _via_span(v, copper_layers)
    r = (getattr(v, 'size', 0.6) or 0.6) / 2.0
    sup = set()
    for s in segs:
        if s.layer in span and s.layer not in sup and _pt_seg_dist(
                v.x, v.y, s.start_x, s.start_y,
                s.end_x, s.end_y) < r + s.width / 2 - 1e-6:
            sup.add(s.layer)
    for p in pads:
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        if p.drill and p.drill > 0:
            on = set(span)
        else:
            pl = set(p.layers or [])
            on = set(span) if any('*' in L for L in pl) else (span & pl)
        if not on or on <= sup:
            continue
        px = getattr(p, 'global_x', 0.0)
        py = getattr(p, 'global_y', 0.0)
        ps = max(getattr(p, 'size_x', 0.5), getattr(p, 'size_y', 0.5))
        if math.hypot(v.x - px, v.y - py) < ps / 2 + r:
            sup |= on
    if zones:
        from check_connected import point_in_polygon
        for z in zones:
            if z.layer in span and z.layer not in sup and point_in_polygon(
                    v.x, v.y, z.polygon):
                sup.add(z.layer)
    return sup & span


def trim_net_stub_debris(pcb_data: PCBData, net_id: int, result, config,
                         swap_vias=None, vias_only=False):
    """In-loop stub-debris trim: the moment a net's route COMMITS, prune
    the branches of its own pre-existing stub tree the route left unused
    -- and any via those branches leave DANGLING (same-net copper on <=1
    layer of its span).

    Timing is the point (#622): sweep_dead_ends does this board-wide but
    runs in the post-route cleanup, AFTER every net has routed -- so an
    orphaned fanout tail, and worse its via barrel (which blocks every
    layer), holds its space against ALL later nets and is only swept
    when nobody can use it anymore. This runs between
    add_route_to_pcb_data and update_net_obstacles_after_routing, so the
    freed cells never enter the recomputed obstacle cache and the very
    NEXT net can route through them. Measured motive (allwinner DDR
    microscope): a member attaching at its ball orphans its escape stub;
    the tail plus the ball via then blocked the under-field channels its
    own siblings needed.

    Safety mirrors sweep_dead_ends: per-segment connectivity-validated
    prune (_safe_prune_net), soft-joint restore, graphics and LOCKED
    copper anchored (never removed), and via drops verified by a whole-
    net before/after connectivity check (locked vias exempt). Mutates
    pcb_data and the result's write-lists in place; input copper removed
    here leaves the written output via the #220/#284 stale-input strip,
    whose reference snapshot freezes later (at cleanup); in
    --keep-input-copper runs (config._keep_input_copper) input copper is
    read-only. Returns (segments_removed, vias_removed).

    `vias_only` runs the DANGLING-VIA pass WITHOUT the stub prune. It is NOT
    USED, and the reason is worth keeping: it was written to let MULTIPOINT nets
    trim their dangling vias, on the argument that the exemption protects stubs
    (Phase-3 landing sites) and a via is not one. THAT ARGUMENT IS WRONG and the
    corpus said so -- on glasgow_revC, one pass from an identical input went from
    2 open nets to 5, and the log shows one net losing 8 vias at once. On a
    multipoint net the via IS where a later Phase-3 tap lands, and
    `_via_support_layers(...) <= 1` measures support BEFORE those taps arrive --
    so a via that is legitimately half-connected at trim time reads as dangling.
    The exemption is load-bearing exactly as the original author wrote it.

    The DRC symptom that motivated this is real and still open (see below); it
    needs a remedy that runs AFTER Phase 3, not an in-loop trim.

    Measured on glasgow_revC: a multipoint net kept a via carrying copper on
    B.Cu only, 50 um from its own functional via, against a 250 um hole-to-hole
    rule -- a real DRC violation. The board-wide sweep does not catch it either:
    sweep_dead_ends never calls _via_support_layers and never removes input
    vias, which is the whole reason this in-loop pass exists.

    `swap_vias` is the run's stub-layer-swap via list (`state.all_swap_vias`),
    and it MUST be passed or this pass ships DRC violations. The output writer
    emits vias from TWO sources -- each result's `new_vias`, and that list --
    and a swap via also lives in `pcb_data.vias`. Dropping it from `pcb_data`
    alone frees its cells in the obstacle map while the writer still emits it
    from `all_swap_vias`: a later net routes through the vacated space and the
    via reappears beside the new track. Measured on tinytapeout_qfn: 10 of 34
    swap vias were freed here and every one was still written (a "ghost" -- in
    the file, absent from the board model), producing 12 Via<->Seg clearance
    violations on a board that graded clean before this pass existed. The
    `vias_to_remove` writer channel cannot help: it strips vias from the
    verbatim copy of the INPUT file, so it never reaches copper this run
    appended. The list is filtered IN PLACE because the writer holds the same
    list object.
    """
    pads = pcb_data.pads_by_net.get(net_id, [])
    if not pads:
        return 0, 0
    net_segs = [s for s in pcb_data.segments if s.net_id == net_id]
    net_vias = [v for v in pcb_data.vias if v.net_id == net_id]
    if not net_segs and not net_vias:
        return 0, 0
    zones = [z for z in (getattr(pcb_data, 'zones', []) or [])
             if z.net_id == net_id]
    _zcv = None
    _zfa = None
    if zones:
        from check_connected import make_real_fill_validator
        _fvb = {}
        _zcv = make_real_fill_validator(pcb_data, net_id, shared_buckets=_fvb)
        _zfa = make_model_fill_anchor(
            pcb_data, net_id,
            fallback=make_real_fill_validator(pcb_data, net_id, margin=0.02,
                                              shared_buckets=_fvb))
    from connectivity import COINCIDENCE_TOL as _tol
    _keep_input = bool(getattr(config, '_keep_input_copper', False))
    _new_seg_ids = {id(s) for s in (result.get('new_segments') or [])}
    _new_via_ids = {id(v) for v in (result.get('new_vias') or [])}
    anchor = [s for s in net_segs
              if getattr(s, 'graphic', False) or _locked(s)
              or (_keep_input and id(s) not in _new_seg_ids)]
    prunable = [s for s in net_segs if id(s) not in {id(a) for a in anchor}]
    if vias_only:
        # Multipoint: keep every stub (Phase-3 landing sites); vias below only.
        kept, removed = list(net_segs), []
    else:
        kept, removed = _safe_prune_net(net_id, prunable, net_vias, pads, zones,
                                        anchor_segments=anchor or None,
                                        zone_credit_validator=_zcv,
                                        fill_anchor_validator=_zfa,
                                        aggressive=True, tol=_tol,
                                        pcb_data=pcb_data)
        kept, removed = _restore_soft_joint_bridges(list(kept) + anchor, removed,
                                                    net_vias, pads)
        removed = [s for s in removed if not getattr(s, 'graphic', False)
                   and not _locked(s)]
    kept_all = [s for s in net_segs
                if id(s) not in {id(x) for x in removed}]

    # Dangling-via pass over the post-prune copper. Locked vias exempt.
    copper_layers = pcb_data.board_info.copper_layers or ['F.Cu', 'B.Cu']
    via_candidates = [
        v for v in net_vias
        if not _locked(v)
        and not (_keep_input and id(v) not in _new_via_ids)
        and len(_via_support_layers(v, kept_all, pads, zones,
                                    copper_layers)) <= 1]
    if via_candidates:
        from check_connected import check_net_connectivity
        keep_v = [v for v in net_vias
                  if id(v) not in {id(c) for c in via_candidates}]
        before = check_net_connectivity(net_id, kept_all, net_vias, pads,
                                        zones, zone_credit_validator=_zcv,
                                        pcb_data=pcb_data)
        after = check_net_connectivity(net_id, kept_all, keep_v, pads, zones,
                                       zone_credit_validator=_zcv,
                                       pcb_data=pcb_data)
        if (before.get('connected') and not after.get('connected')) or \
           len(after.get('disconnected_pads') or []) > \
           len(before.get('disconnected_pads') or []) or \
           (after.get('num_components') or 1) > \
           (before.get('num_components') or 1):
            via_candidates = []

    if not removed and not via_candidates:
        return 0, 0
    rm_seg_ids = {id(s) for s in removed}
    rm_via_ids = {id(v) for v in via_candidates}
    if rm_seg_ids:
        pcb_data.segments = [s for s in pcb_data.segments
                             if id(s) not in rm_seg_ids]
        segs = result.get('new_segments')
        if segs:
            result['new_segments'] = [s for s in segs
                                      if id(s) not in rm_seg_ids]
    if rm_via_ids:
        pcb_data.vias = [v for v in pcb_data.vias if id(v) not in rm_via_ids]
        vias = result.get('new_vias')
        if vias:
            result['new_vias'] = [v for v in vias if id(v) not in rm_via_ids]
        # The writer's OTHER via source (see `swap_vias` in the docstring).
        # In place: the writer holds this same list object.
        if swap_vias:
            swap_vias[:] = [v for v in swap_vias if id(v) not in rm_via_ids]
    return len(rm_seg_ids), len(rm_via_ids)


#: #1063: ONE per-net segment cap for the strict removability model, shared by
#: the removal pass (collapse_strict_redundant) and the checker (check_weird's
#: removable-segment and redundant-cycle scans). It used to be 400 here and 500
#: there, so a net of 401-500 segments was graded removable and never cleaned.
#: Above it both leave the net alone -- the model costs O(units x graph) per
#: round -- and the checker names what it skipped (its --thorough lifts the
#: cap for a slow diagnostic scan only).
STRICT_REMOVAL_MAX_SEGS = 500

#: The copper close_soft_joints lays to FIRM a joint, by its results tag. The
#: final strict collapse runs after close (#1063) and never takes these back
#: (#319): a soft-joint bridge is the joint's only coincident copper, and a
#: terminal web connector is what lifts a narrow pad joint to the floor. Its
#: third kind, the via->pad bridge (#470), is ordinary copper to the collapse:
#: it closes a loop through the via it firms (esp_prog /D_N: a direct F.Cu
#: path beside a B.Cu detour through two vias), and the model breaks that loop
#: like any other -- through the via branch when those vias can go, else
#: through the bridge; and where a trace already runs through both via and pad
#: the bridge is the only redundant copper there (watchy RESE: a 0.25 bridge
#: laid over a 0.0889 trace).
CLOSE_SOFT_JOINT_KINDS = frozenset({'soft_joint_bridge', 'terminal_web_connector'})


def _rk_node(layer, x, y):
    """Endpoint node key: layer + 1um-rounded point (the soft-joint rounding)."""
    return (layer, round(x, 3), round(y, 3))


class _RemovalUnit(NamedTuple):
    segs: Tuple[int, ...]   # segment indices into the model's net_segs
    vias: Tuple[int, ...]   # pass-through via indices the unit carries away


class StrictRemovalModel:
    """THE removability predicate (#1063), shared by collapse_strict_redundant
    (which deletes what it accepts) and check_weird (which reports what it
    accepts), so the checker can never call copper removable that the
    delete-only pass keeps.

    A removal -- a set of segments plus the vias they leave joining nothing --
    is accepted only when ALL of these hold on one net:

      * STRICT graph (#322): segment widths clamped to COINCIDENCE_TOL, so
        tracks join only where coincident, at T-junctions, inside a pad's
        exact outline, or inside a via barrel (#1045: a track end inside the
        barrel is copper, not a cap-overlap graze). A via joins a pad only
        with its CENTRE in the pad -- an off-centre via-in-pad grazing the
        outline is a joint KiCad accepts but not one a removal may lean on
        (the 0708d lesson). On a layer a pad's unconnected-layer mode removes,
        only its HOLE joins (pad_unflashed_layers: KiCad flashes no copper
        there otherwise, so an end left in the annulus is open). Every pad
        stays in ONE component and no pad-less copper island appears
        (num_copper_components);
      * PHYSICAL graph (real widths and barrels, the same hole rule) keeps
        every pad connected (a branch carrying an overlap-credited pad
        connection stays whole);
      * no via this pass may not drop gets WORSE in check_weird's via grading
        (joins >= 2 layers -> dangling, or dangling -> floating). A droppable
        via (this run's own, unlocked) that does is removed WITH the segments,
        and is graded as gone in every test here;
      * no NEW dangling end: an endpoint the removal leaves at degree 1 must
        still reach a pad, a remaining via, or another track's body -- the
        pass never leaves debris for a sweep it may not be followed by;
      * no NEW soft joint (#319: _soft_joint_pairs, the guard every
        subtractive pass runs), and no NEW narrow pad joint (#416: a terminal
        whose cap meets its pad through a web under ``web_floor``, the
        board's connection_width floor -- check_weird's narrow-pad-joint).

    Candidates are unlocked, non-graphic track segments outside
    ``readonly_ids``. They are tried in UNITS: every single segment, and every
    unbranched run -- segments chained through plain degree-2 vertices or
    through a droppable via that carries nothing else -- so a superseded
    detour leaves as a whole instead of being peeled end-in across rounds.

    A net is gradable (``valid``) only when it has >= 2 pads, a candidate, and
    is already ONE strict component: on a strictly split net 'connectivity
    unchanged' could license removing load-bearing copper on the broken side.
    Zoned nets are the caller's to skip (the zone-outline model over-credits).
    ``readonly_ids`` and ``droppable_via_ids`` are sets of object ids.
    """

    MAX_ROUNDS = 12

    def __init__(self, net_id, net_segs, net_vias, net_pads, copper_layers=None,
                 readonly_ids=frozenset(), droppable_via_ids=frozenset(),
                 web_floor: float = 0.0):
        import copy as _copy
        from collections import defaultdict
        from check_connected import check_net_connectivity, analyze_conn_excluding
        from check_weird import via_support_parts_batch

        self.net_id = net_id
        self.segs = list(net_segs)
        self.vias = list(net_vias)
        self.pads = list(net_pads)
        self.copper_layers = list(copper_layers or ['F.Cu', 'B.Cu'])
        self.valid = False
        ro = set(readonly_ids or ())
        self.candidates = [i for i, s in enumerate(self.segs)
                           if not getattr(s, 'graphic', False)
                           and not _locked(s)
                           and id(s) not in ro]
        self._cand_set = set(self.candidates)
        if not self.candidates or len(self.pads) < 2:
            return

        tol = COINCIDENCE_TOL
        rp = check_net_connectivity(net_id, self.segs, self.vias, self.pads, [],
                                    return_graph=True, unflashed_hole_only=True)
        gp = rp.get('graph')
        if not gp or not gp.get('pad_ids'):
            return
        if rp['num_components'] != 1 or rp['disconnected_pads']:
            return
        r = check_net_connectivity(net_id, self.segs, self.vias, self.pads, [],
                                   return_graph=True, via_in_pad_margin=tol,
                                   unflashed_hole_only=True, max_seg_width=tol)
        g = r.get('graph')
        if not g or not g.get('pad_ids'):
            return
        if isinstance(g, dict):
            g["_edges_immutable"] = True
            g["_pad_locs_immutable"] = True
        if isinstance(gp, dict):
            gp["_edges_immutable"] = True
            gp["_pad_locs_immutable"] = True
        base = analyze_conn_excluding(g, ())
        self._g, self._gp = g, gp
        self._analyze = analyze_conn_excluding
        self._default_analyze = analyze_conn_excluding
        self._base_strict_comps = base['num_components']
        self._base_strict_disc = frozenset(base['disconnected_pads'])
        self._base_copper = base.get('num_copper_components', 1)
        self._base_phys_comps = 1
        self._base_phys_disc = 0

        # --- via grading: check_weird.via_support_parts, the checker's model --
        dropp = set(droppable_via_ids or ())
        self._droppable = {j for j, v in enumerate(self.vias)
                           if id(v) in dropp and not _locked(v)}
        self._via_span = []
        self._via_fixed = []
        self._via_by_layer = []
        self._seg_vias = defaultdict(set)
        for j, (span, fixed, by_seg) in enumerate(
            via_support_parts_batch(self.vias, self.segs, self.pads, [], self.copper_layers)
        ):
            by_layer = defaultdict(set)
            for i, L in by_seg.items():
                by_layer[L].add(i)
                self._seg_vias[i].add(j)
            self._via_span.append(set(span))
            self._via_fixed.append(frozenset(fixed))
            self._via_by_layer.append(dict(by_layer))

        # --- endpoint nodes: degree, dangle guard, unit chaining --------------
        _len_list = []
        _seg_tie = []
        _node_ends = defaultdict(list)   # node -> [segment index, ...]
        _seg_nodes = []
        _sj_layers_set = set()
        _sj_base_deg = defaultdict(int)
        _sj_seg_ends = []
        _sj_node_segs = defaultdict(list)
        _len_app = _len_list.append
        _tie_app = _seg_tie.append
        _sn_app = _seg_nodes.append
        _se_app = _sj_seg_ends.append
        _add_lyr = _sj_layers_set.add
        _round = round
        _hypot = math.hypot
        _getattr = getattr
        _id = id
        for _si, _s in enumerate(self.segs):
            _lyr = _s.layer
            _sx, _sy = _s.start_x, _s.start_y
            _ex, _ey = _s.end_x, _s.end_y
            _add_lyr(_lyr)
            _len_app(_hypot(_ex - _sx, _ey - _sy))
            _pa = (_sx, _sy)
            _pb = (_ex, _ey)
            _tie_app((_lyr, min(_pa, _pb), max(_pa, _pb)))
            _r3sx, _r3sy = _round(_sx, 3), _round(_sy, 3)
            _r3ex, _r3ey = _round(_ex, 3), _round(_ey, 3)
            a = (_lyr, _r3sx, _r3sy)
            b = (_lyr, _r3ex, _r3ey)
            _node_ends[a].append(_si)
            _node_ends[b].append(_si)
            _sn_app((a, b))
            _ka = (_lyr, (_r3sx, _r3sy))
            _kb = (_lyr, (_r3ex, _r3ey))
            _sj_base_deg[_ka] += 1
            _sj_base_deg[_kb] += 1
            _ig = _getattr(_s, 'graphic', False)
            _oid = _id(_s)
            _ea = (_ka, _sx, _sy, _lyr, _s.width, _ig, _oid)
            _eb = (_kb, _ex, _ey, _lyr, _s.width, _ig, _oid)
            _se_app((_ea, _eb))
            _sj_node_segs[_ka].append((_si, _ea))
            _sj_node_segs[_kb].append((_si, _eb))
        self._len = _len_list
        self._seg_tie = _seg_tie
        self._node_ends = _node_ends
        self._seg_nodes = _seg_nodes
        self._sj_base_deg = _sj_base_deg
        self._sj_seg_ends = _sj_seg_ends
        self._sj_node_segs = _sj_node_segs

        # Wave 49: Pre-index pads, vias, and base degree-1 state ONCE, and
        # derive self._soft_base directly from _sj_base_unanchored_by_layer
        # (eliminates redundant _soft_joint_pairs + duplicate pad/via indexing).
        from net_queries import expand_pad_layers as _sj_expand_pl
        from kicad_parser import pad_is_plated_through
        _sj_layers = list(_sj_layers_set)
        _sj_layers_fs = frozenset(_sj_layers)
        self._sj_layers_subset_cu = _sj_layers_set.issubset(self.copper_layers)
        _pmeta = []
        _pmeta_app = _pmeta.append
        _pl_memo = {}
        for _p in (self.pads or ()):
            if _getattr(_p, 'pad_type', '') == 'np_thru_hole':
                continue
            if pad_is_plated_through(_p):
                _pl = _sj_layers_fs
            else:
                _raw_pl = _getattr(_p, 'layers', None) or ()
                _pl_key = tuple(_raw_pl)
                _pl = _pl_memo.get(_pl_key)
                if _pl is None:
                    _pl = frozenset(_sj_expand_pl(list(_pl_key), _sj_layers))
                    _pl_memo[_pl_key] = _pl
            if not _pl:
                continue
            _bx0, _by0, _bx1, _by1 = _pad_copper_bbox(_p)
            _pmeta_app((_p, _bx0, _by0, _bx1, _by1, _pl))
        self._sj_pmeta = _pmeta
        self._sj_pgrid = None
        if len(self._sj_pmeta) > 16:
            _pg = defaultdict(list)
            for _pe in self._sj_pmeta:
                for _gx in range(int(_pe[1] // 2.0), int(_pe[3] // 2.0) + 1):
                    for _gy in range(int(_pe[2] // 2.0), int(_pe[4] // 2.0) + 1):
                        _pg[(_gx, _gy)].append(_pe)
            self._sj_pgrid = _pg
        self._sj_vmeta = [
            (j, v, v.x, v.y, (getattr(v, 'size', 0.6) or 0.6) * 0.5)
            for j, v in enumerate(self.vias)
        ]
        self._sj_pad_anchor_cache = {}
        # Base degree-1 endpoints (for fast check of via-unanchored deg-1 nodes when D != empty)
        self._sj_base_deg1_by_via = defaultdict(list)
        self._sj_base_unanchored_keys = set()
        self._sj_base_unanchored_by_layer = defaultdict(list)
        _soft_base_dangles = defaultdict(list)
        _seen_b = set()
        for _si, (_ea, _eb) in enumerate(self._sj_seg_ends):
            for _e in (_ea, _eb):
                _k = _e[0]
                if self._sj_base_deg[_k] != 1 or _k in _seen_b:
                    continue
                _seen_b.add(_k)
                if self._sj_pad_anchored(_e[1], _e[2], _e[3], _e[4]):
                    continue
                _hit_v = self._sj_covering_vias(_e[1], _e[2], _e[3], _e[4])
                if _hit_v:
                    for _vj in _hit_v:
                        self._sj_base_deg1_by_via[_vj].append((_si, _e))
                else:
                    self._sj_base_unanchored_keys.add(_k)
                    self._sj_base_unanchored_by_layer[_e[3]].append((_si, _e))
                    _soft_base_dangles[_e[3]].append((_k, _e[1], _e[2], _e[4], _e[5], _e[6]))
        self._soft_base = _soft_joint_pairs_from_dangles(_soft_base_dangles) if _soft_base_dangles else set()
        self._web_floor = float(web_floor or 0.0)
        self.valid = True

    # ---- via grading ------------------------------------------------------
    def _via_support_n(self, j, excl_segs):
        sup = set(self._via_fixed[j])
        for L, ss in self._via_by_layer[j].items():
            if L not in sup and any(i not in excl_segs for i in ss):
                sup.add(L)
        return len(sup)

    def _worsened_vias(self, E, prev_E, _delta=None):
        """Vias whose check_weird grade (joins >= 2 layers / dangling /
        floating) removing E makes WORSE than removing prev_E did. Returns
        (the droppable ones, whether a non-droppable one worsened)."""
        seg_vias = self._seg_vias
        if not seg_vias:
            return set(), False
        touched = None
        if _delta is not None:
            for i in _delta:
                vs = seg_vias.get(i)
                if vs:
                    if touched is None:
                        touched = set(vs)
                    else:
                        touched |= vs
        else:
            for i in E:
                if i not in prev_E:
                    vs = seg_vias.get(i)
                    if vs:
                        if touched is None:
                            touched = set(vs)
                        else:
                            touched |= vs
        if not touched:
            return set(), False
        worse, blocked = set(), False
        for j in touched:
            if len(self._via_span[j]) < 2:
                continue
            before = min(self._via_support_n(j, prev_E), 2)
            after = min(self._via_support_n(j, E), 2)
            if after < before:
                if j in self._droppable:
                    worse.add(j)
                else:
                    blocked = True
        return worse, blocked

    # ---- anchoring: check_weird's dangling-end definition -------------------
    def _end_anchored(self, i, x, y, E, D):
        s = self.segs[i]
        half = (s.width or 0.0) / 2.0
        for j, v in enumerate(self.vias):
            if j in D or s.layer not in self._via_span[j]:
                continue
            if math.hypot(x - v.x, y - v.y) < (getattr(v, 'size', 0.6) or 0.6) / 2 + half:
                return True
        for p in self.pads:
            if endpoint_reaches_pad(x, y, half, (s.layer,), p,
                                    unflashed_hole_only=True):
                return True
        tol = COINCIDENCE_TOL
        ends = ((s.start_x, s.start_y), (s.end_x, s.end_y))
        for k, o in enumerate(self.segs):
            if k == i or k in E or o.layer != s.layer:
                continue
            if any((abs(o.start_x - ax) < tol and abs(o.start_y - ay) < tol) or
                   (abs(o.end_x - ax) < tol and abs(o.end_y - ay) < tol)
                   for ax, ay in ends):
                continue  # a fold onto its own chain neighbour is no T (#209)
            dx, dy = o.end_x - o.start_x, o.end_y - o.start_y
            L2 = dx * dx + dy * dy
            if L2 < 1e-9:
                continue
            t = ((x - o.start_x) * dx + (y - o.start_y) * dy) / L2
            if not lands_on_interior(t, L2, tol):              # #1186
                continue
            if math.hypot(x - (o.start_x + t * dx), y - (o.start_y + t * dy)) < \
                    max(tol, (o.width or 0.0) / 2 + 0.025):
                return True
        return False

    def _is_dangle(self, node, E, D):
        rest = [i for i in self._node_ends[node] if i not in E]
        if len(rest) != 1:
            return False
        i = rest[0]
        s = self.segs[i]
        x, y = ((s.start_x, s.start_y) if self._seg_nodes[i][0] == node
                else (s.end_x, s.end_y))
        return not self._end_anchored(i, x, y, E, D)

    def _narrow_terminal(self, node, E):
        """check_weird's narrow-pad-joint test (#416) on the one end left at
        ``node`` once E is gone: a terminal whose cap meets a same-net pad only
        through a web thinner than the board's min-track floor. The model
        refuses to CREATE one -- which is also what keeps it off the web
        connectors close_soft_joints lays to cure exactly this."""
        if self._web_floor <= 0:
            return False
        rest = [i for i in self._node_ends[node] if i not in E]
        if len(rest) != 1:
            return False
        i = rest[0]
        s = self.segs[i]
        if getattr(s, 'graphic', False):
            return False
        r = (s.width or 0.0) / 2.0
        e = self._web_floor / 2.0
        if r < e - 1e-9:
            return False
        if self._seg_nodes[i][0] == node:
            ex, ey, nx, ny = s.start_x, s.start_y, s.end_x, s.end_y
        else:
            ex, ey, nx, ny = s.end_x, s.end_y, s.start_x, s.start_y
        from check_drc import point_to_pad_distance
        from routing_utils import _to_pad_frame
        target = None
        for pad in self.pads:
            if getattr(pad, 'shape', None) not in ('rect', 'roundrect', 'oval',
                                                   'circle'):
                continue
            if not pad.size_x or not pad.size_y:
                continue
            if not (s.layer in pad.layers or any('*' in L for L in pad.layers)):
                continue
            if point_to_pad_distance(ex, ey, pad) < r - 1e-6:
                target = pad
                break
        if target is None:
            return False
        elx, ely = _to_pad_frame(ex, ey, target)
        nlx, nly = _to_pad_frame(nx, ny, target)
        if _is_round_pad(target):
            is_neck, _ = circular_pad_web_shortfall(
                elx, ely, target.size_x / 2.0, r, e)
        else:
            is_neck, _ = terminal_pad_web_shortfall(
                nlx, nly, elx, ely, target.size_x / 2.0, target.size_y / 2.0,
                r, e)
        if not is_neck:
            return False
        from types import SimpleNamespace
        view = SimpleNamespace(
            segments=[x for k, x in enumerate(self.segs) if k not in E],
            pads_by_net={self.net_id: self.pads})
        return terminal_web_neck_exact(view, self.net_id, s.layer, ex, ey,
                                       self._web_floor) is not False

    def _dangle_ok(self, E, D, prev_E, prev_D):
        nodes = set()
        for i in E:
            if i not in prev_E:
                nodes.update(self._seg_nodes[i])
        for j in D:
            if j in prev_D:
                continue
            v = self.vias[j]
            reach = (getattr(v, 'size', 0.6) or 0.6) / 2
            for i, s in enumerate(self.segs):
                if i in E:
                    continue
                for (x, y), n in zip(((s.start_x, s.start_y), (s.end_x, s.end_y)),
                                     self._seg_nodes[i]):
                    if math.hypot(x - v.x, y - v.y) < reach + (s.width or 0) / 2:
                        nodes.add(n)
        for n in nodes:
            if self._is_dangle(n, E, D) and not self._is_dangle(n, prev_E, prev_D):
                return False
            if self._narrow_terminal(n, E) and not self._narrow_terminal(n, prev_E):
                return False
        # #1161: removed copper narrows a terminal's web wherever it sat in
        # the exact test's window, not only at its own ends -- an in-pad
        # wiggle widening a neighbouring end's joint is a different unit.
        # Re-test every terminal end on a removed segment's layer within
        # TERMINAL_WEB_RADIUS of it (vias are not in the web union).
        if self._web_floor > 0:
            gone = [self.segs[i] for i in E if i not in prev_E]
            for i, s in enumerate(self.segs):
                if i in E or getattr(s, 'graphic', False):
                    continue
                for (x, y), n in zip(((s.start_x, s.start_y), (s.end_x, s.end_y)),
                                     self._seg_nodes[i]):
                    if n in nodes or not any(
                            g.layer == s.layer and point_to_segment_distance(
                                x, y, g.start_x, g.start_y, g.end_x, g.end_y)
                            < TERMINAL_WEB_RADIUS for g in gone):
                        continue
                    nodes.add(n)
                    if self._narrow_terminal(n, E) and \
                            not self._narrow_terminal(n, prev_E):
                        return False
        return True

    def __getstate__(self):
        state = self.__dict__.copy()
        for _gk in ('_g', '_gp'):
            _gd = state.get(_gk)
            if isinstance(_gd, dict) and '_rust_conn_eval' in _gd:
                _gd2 = _gd.copy()
                _gd2.pop('_rust_conn_eval', None)
                state[_gk] = _gd2
        return state

    def _live_cg(self, g, lazy_init=False):
        if not (isinstance(g, dict) and g.get('_edges_immutable', False)):
            return None
        _cg = g.get('_rust_conn_eval')
        if _cg is None and lazy_init:
            self._analyze(g, ())
            _cg = g.get('_rust_conn_eval')
        return _cg if (_cg and hasattr(_cg, 'eval_strict_ok')) else None

    # ---- the predicate ------------------------------------------------------
    def _trial_checked(self, prev_E, prev_D, E, D):
        _cg_g = (self._live_cg(self._g)
                 if (self._analyze is self._default_analyze
                     and all(type(i) is int for i in E)
                     and all(type(j) is int for j in D))
                 else None)
        if _cg_g is not None:
            _el = list(E) if E else []
            _dl = list(D) if D else []
            _st = _cg_g.eval_strict_ok(_el, _dl, self._base_strict_comps, self._base_copper, True)
            if _st == 0:
                return False, prev_E, prev_D
            if _st == 2:
                t = self._analyze(self._g, E, D)
                _td = t['disconnected_pads']
                if _td and (not self._base_strict_disc or not self._base_strict_disc.issuperset(_td)):
                    return False, prev_E, prev_D
            _cg_gp = self._live_cg(self._gp, lazy_init=True)
            if _cg_gp is not None:
                if _cg_gp.eval_strict_ok(_el, _dl, 1, 0, False) != 1:
                    return False, prev_E, prev_D
            else:
                tp = self._analyze(self._gp, E, D)
                if (tp['num_components'] > self._base_phys_comps
                        or len(tp['disconnected_pads']) > self._base_phys_disc):
                    return False, prev_E, prev_D
        else:
            t = self._analyze(self._g, E, D)
            if t['num_components'] > self._base_strict_comps:
                return False, prev_E, prev_D
            _td = t['disconnected_pads']
            if _td and (not self._base_strict_disc or not self._base_strict_disc.issuperset(_td)):
                return False, prev_E, prev_D
            if t.get('num_copper_components', 1) > self._base_copper:
                return False, prev_E, prev_D
            tp = self._analyze(self._gp, E, D)
            if (tp['num_components'] > self._base_phys_comps
                    or len(tp['disconnected_pads']) > self._base_phys_disc):
                return False, prev_E, prev_D
        if not self._dangle_ok(E, D, prev_E, prev_D):
            return False, prev_E, prev_D
        if self._has_new_soft_joint(E, D):
            return False, prev_E, prev_D
        return True, E, D

    def trial(self, prev_E, prev_D, unit_segs, unit_vias=()):
        """Grade removing ``unit_segs`` (and the pass-through ``unit_vias``) on
        top of an already-accepted state (prev_E segments, prev_D vias).
        Returns (ok, E, D): the removed-segment and dropped-via index sets
        after the removal (the previous ones when refused)."""
        if type(prev_E) is not frozenset:
            prev_E = frozenset(prev_E)
        if type(prev_D) is not frozenset:
            prev_D = frozenset(prev_D)
        cand_set = self._cand_set
        _ts = type(unit_segs)
        if (_ts is tuple or _ts is list) and len(unit_segs) == 1:
            if unit_segs[0] not in cand_set:
                return False, prev_E, prev_D
        else:
            for i in unit_segs:
                if i not in cand_set:
                    return False, prev_E, prev_D
        _tv = type(unit_vias)
        _empty_vias = (_tv is tuple or _tv is list) and len(unit_vias) == 0
        if not _empty_vias:
            dropp = self._droppable
            for j in unit_vias:
                if j not in dropp:
                    return False, prev_E, prev_D
        E = prev_E | frozenset(unit_segs) if prev_E else frozenset(unit_segs)
        delta = (unit_segs if (_ts is tuple or _ts is list)
                 and (not prev_E or prev_E.isdisjoint(unit_segs)) else None)
        worse, blocked = self._worsened_vias(E, prev_E, _delta=delta)
        if blocked:
            return False, prev_E, prev_D
        if worse or not _empty_vias:
            D = prev_D | frozenset(worse) | frozenset(unit_vias)
        else:
            D = prev_D
        return self._trial_checked(prev_E, prev_D, E, D)

    def _sj_pad_anchored(self, x, y, layer, width):
        ck = (x, y, layer, width)
        res = self._sj_pad_anchor_cache.get(ck)
        if res is not None:
            return res
        r = (width or 0.0) / 2.0
        _m = (r if r > COINCIDENCE_TOL else COINCIDENCE_TOL) + 1e-4
        res = False
        if self._sj_pgrid is None:
            for p, bx0, by0, bx1, by1, pl in self._sj_pmeta:
                if layer in pl and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                    if endpoint_reaches_pad(x, y, r, (layer,), p):
                        res = True
                        break
        else:
            x0, x1 = int((x - _m) // 2.0), int((x + _m) // 2.0)
            y0, y1 = int((y - _m) // 2.0), int((y + _m) // 2.0)
            for gx in range(x0, x1 + 1):
                for gy in range(y0, y1 + 1):
                    for p, bx0, by0, bx1, by1, pl in self._sj_pgrid.get((gx, gy), ()):
                        if layer in pl and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                            if endpoint_reaches_pad(x, y, r, (layer,), p):
                                res = True
                                break
                    if res:
                        break
                if res:
                    break
        self._sj_pad_anchor_cache[ck] = res
        return res

    def _sj_covering_vias(self, x, y, layer, width):
        r = (width or 0.0) / 2.0
        _m = (r if r > COINCIDENCE_TOL else COINCIDENCE_TOL) + 1e-4
        out = []
        for j, v, vx, vy, vr in self._sj_vmeta:
            _rv = vr + _m
            if abs(x - vx) <= _rv and abs(y - vy) <= _rv:
                if endpoint_reaches_via(x, y, r, v, (layer,)):
                    out.append(j)
        return out

    def _sj_via_anchored(self, x, y, layer, width, D):
        r = (width or 0.0) / 2.0
        _m = (r if r > COINCIDENCE_TOL else COINCIDENCE_TOL) + 1e-4
        for j, v, vx, vy, vr in self._sj_vmeta:
            if j in D:
                continue
            _rv = vr + _m
            if abs(x - vx) <= _rv and abs(y - vy) <= _rv:
                if endpoint_reaches_via(x, y, r, v, (layer,)):
                    return True
        return False

    def _has_new_soft_joint(self, E, D):
        # Exact incremental equivalent of `bool(_soft_joint_pairs(kept, kept_v, self.pads) - self._soft_base)`.
        # A soft-joint pair not in `_soft_base` MUST involve at least one NEW
        # unanchored degree-1 free end created either by:
        #   (a) a node touched by removed segs E whose remaining degree becomes 1, or
        #   (b) a base degree-1 node whose covering via(s) were all dropped in D.
        if not E and not D:
            return False
        from collections import defaultdict
        rem_cnt = defaultdict(int)
        for si in E:
            ea, eb = self._sj_seg_ends[si]
            rem_cnt[ea[0]] += 1
            rem_cnt[eb[0]] += 1
        new_ends_by_layer = defaultdict(list)
        new_keys = set()
        for k, rc in rem_cnt.items():
            if self._sj_base_deg[k] - rc != 1:
                continue
            # Find the unique surviving segment incident to node k
            for si, e in self._sj_node_segs[k]:
                if si not in E:
                    if not self._sj_pad_anchored(e[1], e[2], e[3], e[4]) and not self._sj_via_anchored(e[1], e[2], e[3], e[4], D):
                        if k not in self._sj_base_unanchored_keys and k not in new_keys:
                            new_keys.add(k)
                            new_ends_by_layer[e[3]].append(e)
                    break
        if D:
            for vj in D:
                for si, e in self._sj_base_deg1_by_via.get(vj, ()):
                    if si in E:
                        continue
                    k = e[0]
                    if k in new_keys or k in self._sj_base_unanchored_keys:
                        continue
                    if not self._sj_via_anchored(e[1], e[2], e[3], e[4], D):
                        new_keys.add(k)
                        new_ends_by_layer[e[3]].append(e)
        if not new_ends_by_layer:
            return False
        from routing_constants import SOFT_JOINT_MIN_GAP
        # Check each new unanchored free end against (1) other new free ends on the
        # same layer and (2) surviving base unanchored free ends on the same layer.
        for layer, new_list in new_ends_by_layer.items():
            # Collect surviving base unanchored free ends on `layer`
            surv = [
                e for si, e in self._sj_base_unanchored_by_layer.get(layer, ())
                if si not in E
            ]
            # (1) new vs new
            n_new = len(new_list)
            for i in range(n_new):
                ki, xi, yi, _, wi, gi, oi = new_list[i]
                for j in range(i + 1, n_new):
                    kj, xj, yj, _, wj, gj, oj = new_list[j]
                    if oi == oj or (gi and gj):
                        continue
                    gap = math.hypot(xi - xj, yi - yj)
                    if SOFT_JOINT_MIN_GAP < gap < (wi + wj) / 2.0 - 1e-6:
                        if frozenset((ki, kj)) not in self._soft_base:
                            return True
                # (2) new vs surviving base unanchored
                for kj, xj, yj, _, wj, gj, oj in surv:
                    if oi == oj or (gi and gj):
                        continue
                    gap = math.hypot(xi - xj, yi - yj)
                    if SOFT_JOINT_MIN_GAP < gap < (wi + wj) / 2.0 - 1e-6:
                        if frozenset((ki, kj)) not in self._soft_base:
                            return True
        return False

    # ---- units ------------------------------------------------------------
    def _pass_through_via(self, j):
        """A droppable via that joins exactly two candidate segments' ENDS and
        nothing else (no pad or zone, no other track through its barrel): an
        unbranched run continues through it, and leaves with it."""
        if j not in self._droppable or self._via_fixed[j]:
            return None
        v = self.vias[j]
        reach_segs = set()
        for ss in self._via_by_layer[j].values():
            reach_segs |= ss
        if len(reach_segs) != 2 or not reach_segs <= self._cand_set:
            return None
        ends = []
        r = (getattr(v, 'size', 0.6) or 0.6) / 2
        for i in sorted(reach_segs):
            s = self.segs[i]
            for pos, (x, y) in enumerate(((s.start_x, s.start_y), (s.end_x, s.end_y))):
                if math.hypot(x - v.x, y - v.y) < r + (s.width or 0) / 2:
                    ends.append((i, pos))
        if len(ends) != 2 or ends[0][0] == ends[1][0]:
            return None
        return ends

    def units(self):
        """Every candidate as a single, plus every unbranched run of >= 2
        (or one carrying a pass-through via)."""
        from collections import defaultdict
        from net_queries import expand_pad_layers
        from connectivity import COINCIDENCE_TOL as _U_TOL
        from kicad_parser import pad_is_plated_through
        _pads_by_layer = defaultdict(list)
        if self._sj_layers_subset_cu:
            for _p, _bx0, _by0, _bx1, _by1, _pl in self._sj_pmeta:
                _ent = (_bx0, _by0, _bx1, _by1, _p)
                for _l in _pl:
                    _pads_by_layer[_l].append(_ent)
        else:
            _cu = self.copper_layers
            for _p in self.pads:
                if getattr(_p, 'pad_type', '') == 'np_thru_hole':
                    continue
                _bx0, _by0, _bx1, _by1 = _pad_copper_bbox(_p)
                _pl = (list(_cu) if pad_is_plated_through(_p)
                       else expand_pad_layers(list(getattr(_p, 'layers', None) or ()), _cu))
                _ent = (_bx0, _by0, _bx1, _by1, _p)
                for _l in _pl:
                    _pads_by_layer[_l].append(_ent)
        _vias_by_layer = defaultdict(list)
        for _j, _v, _vx, _vy, _vr in self._sj_vmeta:
            _vent = (_vx, _vy, _vr)
            for _l in self._via_span[_j]:
                _vias_by_layer[_l].append(_vent)

        partner = {}
        for n, idxs in self._node_ends.items():
            if len(idxs) != 2 or idxs[0] == idxs[1]:
                continue
            if not all(i in self._cand_set for i in idxs):
                continue
            layer, x, y = n
            half = max((self.segs[k].width or 0) for k in idxs) / 2
            _hit_pad = False
            _plim = (half if half > _U_TOL else _U_TOL) + 1e-4
            for _bx0, _by0, _bx1, _by1, _p in _pads_by_layer.get(layer, ()):
                if _bx0 - _plim <= x <= _bx1 + _plim and _by0 - _plim <= y <= _by1 + _plim:
                    if endpoint_reaches_pad(x, y, half, (layer,), _p):
                        _hit_pad = True
                        break
            if _hit_pad:
                continue  # a pad vertex is a junction: other copper lands there
            _hit_via = False
            for _vx, _vy, _vr in _vias_by_layer.get(layer, ()):
                _lim = _vr + half
                if abs(x - _vx) < _lim and abs(y - _vy) < _lim:
                    if math.hypot(x - _vx, y - _vy) < _lim:
                        _hit_via = True
                        break
            if _hit_via:
                continue  # so is a via vertex (pass-through vias: below)
            a, b = idxs
            pa = 0 if self._seg_nodes[a][0] == n else 1
            pb = 0 if self._seg_nodes[b][0] == n else 1
            partner[(a, pa)] = ((b, pb), None)
            partner[(b, pb)] = ((a, pa), None)
        for j in range(len(self.vias)):
            ends = self._pass_through_via(j)
            if not ends:
                continue
            (a, pa), (b, pb) = ends
            if (a, pa) in partner or (b, pb) in partner:
                continue
            partner[(a, pa)] = ((b, pb), j)
            partner[(b, pb)] = ((a, pa), j)

        out, seen = [], set()
        for i in self.candidates:
            if i in seen:
                continue
            segs, vias = [i], []
            seen.add(i)
            for start_port in ((i, 1), (i, 0)):
                port = start_port
                while port in partner:
                    (nxt, npos), via = partner[port]
                    if via is not None and via not in vias:
                        vias.append(via)
                    if nxt in seen:
                        break  # closed a cycle
                    seen.add(nxt)
                    segs.append(nxt)
                    port = (nxt, 1 - npos)
            if len(segs) > 1 or vias:
                out.append(_RemovalUnit(tuple(sorted(segs)), tuple(sorted(vias))))
        out.extend(_RemovalUnit((i,), ()) for i in self.candidates)
        return out

    def _tie(self, segs):
        st = self._seg_tie
        if (type(segs) is tuple or type(segs) is list) and len(segs) == 1:
            return st[segs[0]]
        best = None
        for i in segs:
            k = st[i]
            if best is None or k < best:
                best = k
        return best

    # ---- the removal pass's search ------------------------------------------
    def greedy(self, debug_name=None):
        """Accept units until a full round accepts nothing. Order: units that
        free the most droppable vias first (a redundant loop through vias
        loses its via branch, not the direct edge), then the longest (a
        superseded detour goes, the short live path stays), then a geometric
        tie-break -- never board order, which differs between the CLI and GUI
        fronts. Returns (removed segment indices, dropped via indices)."""
        E, D = frozenset(), frozenset()
        units = self.units()
        seg_lens = self._len
        seg_tie = self._seg_tie
        cand_set = self._cand_set
        dropp = self._droppable
        for _ in range(self.MAX_ROUNDS):
            pending = []
            round_E = E
            for u in units:
                u_segs = u.segs
                if not E or E.isdisjoint(u_segs):
                    segs = u_segs
                else:
                    segs = tuple(i for i in u_segs if i not in E)
                    if not segs:
                        continue
                u_vias = u.vias
                if not u_vias or not D or D.isdisjoint(u_vias):
                    vias = u_vias
                else:
                    vias = tuple(j for j in u_vias if j not in D)
                E_cand = E | frozenset(segs) if E else frozenset(segs)
                if not self._seg_vias or (len(segs) == 1 and segs[0] not in self._seg_vias):
                    worse, blocked = (), False
                else:
                    worse, blocked = self._worsened_vias(E_cand, E, _delta=segs)
                if blocked:
                    continue
                if worse and vias:
                    n_freed = len(worse | set(vias))
                elif worse:
                    n_freed = len(worse)
                elif vias:
                    n_freed = len(vias)
                else:
                    n_freed = 0
                if len(segs) == 1:
                    si0 = segs[0]
                    neg_len = -seg_lens[si0]
                    tie_k = seg_tie[si0]
                else:
                    # Keep Python's exact sum() (Neumaier compensated on 3.12+)
                    neg_len = -sum(seg_lens[si] for si in segs)
                    tie_k = seg_tie[segs[0]]
                    for si in segs[1:]:
                        tk = seg_tie[si]
                        if tk < tie_k:
                            tie_k = tk
                pending.append(((-n_freed, neg_len, tie_k), segs, vias, worse, E_cand))
            pending.sort(key=lambda t: t[0])
            _cut_rej = None
            _cg_g = self._live_cg(self._g) if self._analyze is self._default_analyze else None
            if (_cg_g is not None and len(pending) >= 4
                    and all(type(i) is int for i in round_E)
                    and all(type(j) is int for j in D)
                    and hasattr(_cg_g, 'prepare_single_seg_cut_reject')):
                _cut_rej = _cg_g.prepare_single_seg_cut_reject(
                    list(round_E) if round_E else [],
                    list(D) if D else [],
                    self._base_strict_comps,
                    self._base_copper,
                )
            progress = False
            for _key, segs, vias, pre_worse, pre_E_cand in pending:
                if E is round_E:
                    # All units in `pending` already passed `_worsened_vias` against
                    # `round_E` with `blocked=False`; verify cand/droppable and check
                    # connectivity directly without recomputing `_worsened_vias`.
                    if len(segs) == 1:
                        _s0 = segs[0]
                        if _s0 not in cand_set:
                            continue
                        if _cut_rej is not None and not pre_worse and not vias and _cut_rej[_s0]:
                            continue
                    elif any(i not in cand_set for i in segs):
                        continue
                    if vias and any(j not in dropp for j in vias):
                        continue
                    D_cand = (D | frozenset(pre_worse) | frozenset(vias)) if (pre_worse or vias) else D
                    ok, E2, D2 = self._trial_checked(E, D, pre_E_cand, D_cand)
                else:
                    if not E.isdisjoint(segs):
                        segs = tuple(i for i in segs if i not in E)
                        if not segs:
                            continue
                    if vias and D and not D.isdisjoint(vias):
                        vias = tuple(j for j in vias if j not in D)
                    ok, E2, D2 = self.trial(E, D, segs, vias)
                if not ok:
                    continue
                if debug_name:
                    for i in segs:
                        s = self.segs[i]
                        print(f"[COLLAPSE_DEBUG] net {debug_name}: ACCEPT seg "
                              f"({s.start_x},{s.start_y})->({s.end_x},{s.end_y}) "
                              f"{s.layer}"
                              + (f"; drops via(s) {sorted(D2 - D)}" if D2 - D else ""))
                E, D = E2, D2
                progress = True
            if not progress:
                break
        return E, D


def strict_removable_segments(model) -> set:
    """Segment indices the model accepts on the board AS IS: each single, and
    each unbranched run as a whole. This is check_weird's removable-segment
    set, graded by the same predicate collapse_strict_redundant deletes by."""
    out = set()
    if not model.valid:
        return out
    for u in model.units():
        if set(u.segs) <= out:
            continue
        ok, _E, _D = model.trial((), (), u.segs, u.vias)
        if ok:
            out.update(u.segs)
    return out


def sweep_dangling_via_branches(board, net_ids, protected_ids=frozenset(),
                                max_rounds: int = 32, stats=None):
    """Remove every via check_weird calls dangling or floating on ``net_ids``,
    with the dead branch it ends (#1166). Mutates ``board.segments`` /
    ``board.vias``; returns ``(removed segments, removed vias)``.

    A via reached on one layer only joins nothing (KiCad's ``via_dangling``),
    and no other pass removes one: prune_dead_end_segments and the sweep
    count ANY same-net via as an anchor, so a branch ending on one is never a
    dead end; trim_net_stub_debris skips multipoint nets; the strict collapse
    never makes an input via worse and its units stop at vertices. StickHub
    VIN shipped such a via ending a 6.8 mm spur; One-Air-Max shipped dead
    branches running via to via, so removing one exposes the next.

    Candidates are graded by the checker's own model (check_weird
    ``via_support_parts``: tracks, pads and zones reaching the barrel). What
    goes is the via and the chain its one supported layer carries away: from
    the barrel through every plain vertex (exactly two segment ends meeting,
    no via, pad or zone there) up to the first junction, tee, pad, via, zone
    or free end. A via with several segments on its one layer goes alone.
    Every removal is GATED on the net, before vs after: the pads stay as
    connected as they were (check_net_connectivity), no dangling end appears
    where there was none, and no new soft joint and no more dangling or
    floating vias appear (a via the
    removal exposes is the next round's candidate, so the pass iterates to a
    fixed point). A net with a pad still disconnected is left alone: its
    copper is what the next chain step welds to (#473). A pad is never
    removed. Locked copper and ``protected_ids``
    (``id()`` of input copper under --keep-input-copper) are never touched,
    and a removal that would need one is skipped."""
    from collections import defaultdict
    from check_weird import (via_support_parts, _check_dangles,
                             _check_unsupported_vias)
    from check_connected import (check_net_connectivity, _point_in_pad,
                                 point_in_polygon)
    copper = list(getattr(board.board_info, 'copper_layers', None)
                  or ['F.Cu', 'B.Cu'])
    removed_s, removed_v = [], []
    tol = 1e-3

    def grade(nid, segs, vias, pads, zones):
        r = check_net_connectivity(nid, segs, vias, pads, zones)
        f = []
        _check_dangles(nid, '', segs, vias, pads, zones, set(), f,
                       copper_layers=copper)
        _check_unsupported_vias(nid, '', segs, vias, pads, zones, copper, f)
        return (len(r.get('disconnected_pads') or ()),
                {(x['layer'], round(x['x'], 3), round(x['y'], 3))
                 for x in f if x['category'] == 'dangling-end'},
                sum(1 for x in f if x['category'] in ('dangling-via',
                                                      'unsupported-via')),
                _soft_joint_pairs(segs, vias, pads))

    def keep_out(item):
        return _locked(item) or id(item) in protected_ids

    def chain_from(v, s0, layer, segs, vias, pads, zones):
        """The segments a dangling via's one layer carries away, or None."""
        r = (getattr(v, 'size', 0.6) or 0.6) / 2.0
        chain, cur = [s0], s0
        # The far end is the one away from the barrel.
        da = math.hypot(cur.start_x - v.x, cur.start_y - v.y)
        db = math.hypot(cur.end_x - v.x, cur.end_y - v.y)
        q = (cur.end_x, cur.end_y) if da <= db else (cur.start_x, cur.start_y)
        while True:
            if any(math.hypot(w.x - q[0], w.y - q[1]) <
                   (getattr(w, 'size', 0.6) or 0.6) / 2.0 for w in vias
                   if w is not v):
                return chain
            if any(_point_in_pad(q[0], q[1], p, margin=0.0) for p in pads
                   if layer in (p.layers or ()) or any('*' in L for L in (p.layers or ()))
                   or (p.drill and p.drill > 0)):
                return chain
            if any(z.layer == layer and point_in_polygon(q[0], q[1], z.polygon)
                   for z in zones):
                return chain
            if math.hypot(q[0] - v.x, q[1] - v.y) < r:
                return None        # the chain came back to its own via
            ids = {id(c) for c in chain}
            nxt = [o for o in segs if o.layer == layer and id(o) not in ids
                   and (math.hypot(o.start_x - q[0], o.start_y - q[1]) < tol
                        or math.hypot(o.end_x - q[0], o.end_y - q[1]) < tol)]
            if len(nxt) != 1:
                return chain       # a free end (0) or a junction (2+)
            o = nxt[0]
            if keep_out(o) or getattr(o, 'graphic', False):
                return chain
            chain.append(o)
            q = ((o.end_x, o.end_y)
                 if math.hypot(o.start_x - q[0], o.start_y - q[1]) < tol
                 else (o.start_x, o.start_y))
            if len(chain) > 4096:
                return None

    for _round in range(max_rounds):
        progressed = False
        for nid in sorted(net_ids):
            segs = [s for s in board.segments if s.net_id == nid]
            vias = [v for v in board.vias if v.net_id == nid]
            if not vias:
                continue
            pads = board.pads_by_net.get(nid, [])
            zones = [z for z in (getattr(board, 'zones', None) or [])
                     if z.net_id == nid]
            base = None
            for v in list(vias):
                if keep_out(v) or not any(w is v for w in vias):
                    continue
                span, fixed, by_seg = via_support_parts(v, segs, pads, zones,
                                                        copper)
                sup = set(fixed) | set(by_seg.values())
                if len(sup) >= 2 or (len(sup) == 1 and len(span) <= 1):
                    continue
                gone_s = []
                tsegs = [segs[i] for i in by_seg]
                if len(sup) == 1 and not fixed and len(tsegs) == 1:
                    s0 = tsegs[0]
                    if keep_out(s0) or getattr(s0, 'graphic', False):
                        continue
                    gone_s = chain_from(v, s0, next(iter(sup)), segs, vias,
                                        pads, zones)
                    if gone_s is None:
                        continue
                if base is None:
                    base = grade(nid, segs, vias, pads, zones)
                if base[0]:
                    # An UNFINISHED net keeps its copper (#473): a dangling
                    # via there may be the landing site the next chain step
                    # welds to, as the orphan sweep already respects.
                    break
                gid = {id(x) for x in gone_s}
                t_segs = [s for s in segs if id(s) not in gid]
                t_vias = [w for w in vias if w is not v]
                after = grade(nid, t_segs, t_vias, pads, zones)
                # No pad less connected, no dangling end where there was
                # none (a branch another track tees into would free that
                # track's end), no more dangling vias, no new soft joint.
                if (after[0] > base[0] or (after[1] - base[1])
                        or after[2] > base[2] or (after[3] - base[3])):
                    continue
                segs, vias, base = t_segs, t_vias, after
                removed_s.extend(gone_s)
                removed_v.append(v)
                progressed = True
        if removed_s or removed_v:
            gs = {id(x) for x in removed_s}
            gv = {id(x) for x in removed_v}
            board.segments = [s for s in board.segments if id(s) not in gs]
            board.vias = [v for v in board.vias if id(v) not in gv]
        if not progressed:
            break
    if stats is not None:
        stats['nets'] = len({x.net_id for x in removed_s + removed_v})
    return removed_s, removed_v


def collapse_strict_redundant(results, pcb_data: PCBData, scope_net_ids=None,
                              keep_input_copper: bool = False,
                              protect_segment_ids=None,
                              stats: Optional[dict] = None,
                              ) -> Tuple[int, List[Segment]]:
    """Remove copper that is redundant under the STRICT removability model
    (StrictRemovalModel; #217 classes 1-2, #1063): superseded parallel chains
    (glasgow /CLKREF: a 5.2mm leftover B.Cu run still touching live copper at
    both ends after a reroute took another path), superseded tails ending
    inside a pad/via (glasgow /SCL: 5.7mm on In2), and in-pad / in-via
    wiggles -- segments whose ends both lie in same-net pad or via copper.

    The model is the one check_weird grades with, so whatever the checker
    calls removable, this pass removes. It never disconnects a pad, never
    strands a copper island, never leaves a new dangling end or soft joint,
    and never leaves a via joining nothing: a redundant loop through vias
    loses its via branch first, and each of THIS run's vias that branch frees
    goes with it. A via this pass may not drop (input copper, a stub-swap
    via, a locked via) is never left dangling -- the removal that would do
    it is refused instead.

    Exemptions: graphics copper (#337 immutable art); KiCad-locked copper;
    input copper when ``keep_input_copper``; ``protect_segment_ids`` (the
    pipeline's final run passes close_soft_joints' own copper, #319); zoned
    nets (the zone-outline union over-credits vs the real fill -- the
    castor_pollux lesson -- so 'redundant' cannot be trusted there); nets over
    STRICT_REMOVAL_MAX_SEGS segments.

    Returns (segments_removed, original_segments_to_strip); write-list /
    strip / pcb_data mutation contracts match the other subtractive passes.
    Dropped vias are always this run's own (a ``results`` new_vias entry), so
    they leave the write-list and pcb_data and need no strip channel.
    ``stats``, if given, receives {'segments', 'vias', 'nets'}.
    """
    from collections import defaultdict

    seg_owner = set()
    via_owner = set()
    for r in results:
        if r.get('is_existing_route'):
            continue
        for s in r.get('new_segments') or []:
            seg_owner.add(id(s))
        for v in r.get('new_vias') or []:
            via_owner.add(id(v))
    protect = set(protect_segment_ids or ())

    from kicad_parser import pour_zones
    zoned = {z.net_id for z in pour_zones(getattr(pcb_data, 'zones', None))}
    copper_layers = (getattr(getattr(pcb_data, 'board_info', None),
                             'copper_layers', None) or ['F.Cu', 'B.Cu'])

    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)
    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    # The narrow-pad-joint floor the board ships graded at: the project's,
    # lowered as the writeback will lower it (connection_width_floor, #1187).
    from fix_kicad_drc_settings import connection_width_floor
    web_floor = connection_width_floor(pcb_data, shipped=True)

    removed_ids = set()
    dropped_via_ids = set()
    originals: List[Segment] = []
    nets_touched = 0
    for net_id in sorted(segs_by_net):
        if net_id == 0 or net_id in zoned:
            continue
        pads = pcb_data.pads_by_net.get(net_id, [])
        if len(pads) < 2:
            continue
        net_segs = segs_by_net[net_id]
        if len(net_segs) > STRICT_REMOVAL_MAX_SEGS:
            # O(units x graph) per round: a 18k-segment GND harness would take
            # minutes-to-hours for copper savings that only matter on signal
            # nets. Big nets keep their copper (check_weird skips them too).
            continue
        net_vias = vias_by_net.get(net_id, [])
        readonly = {id(s) for s in net_segs
                    if id(s) in protect
                    or (keep_input_copper and id(s) not in seg_owner)}
        droppable = {id(v) for v in net_vias if id(v) in via_owner}
        model = StrictRemovalModel(net_id, net_segs, net_vias, pads,
                                   copper_layers, readonly_ids=readonly,
                                   droppable_via_ids=droppable,
                                   web_floor=web_floor)
        if not model.valid:
            continue
        _dbg = None
        if _COLLAPSE_DEBUG:
            _nm = pcb_data.nets.get(net_id)
            if _nm and _nm.name == _COLLAPSE_DEBUG:
                _dbg = _nm.name
        E, D = model.greedy(debug_name=_dbg)
        if not E:
            continue
        nets_touched += 1
        for i in sorted(E):
            s = net_segs[i]
            removed_ids.add(id(s))
            if id(s) not in seg_owner:
                originals.append(s)
        for j in D:
            dropped_via_ids.add(id(net_vias[j]))

    if stats is not None:
        stats.update({'segments': len(removed_ids), 'vias': len(dropped_via_ids),
                      'nets': nets_touched})
    if not removed_ids:
        return 0, []
    for r in results:
        if r.get('is_existing_route'):
            continue
        segs = r.get('new_segments')
        if segs:
            r['new_segments'] = [s for s in segs if id(s) not in removed_ids]
        rv = r.get('new_vias')
        if rv and dropped_via_ids:
            r['new_vias'] = [v for v in rv if id(v) not in dropped_via_ids]
    pcb_data.segments = [s for s in pcb_data.segments
                         if id(s) not in removed_ids]
    if dropped_via_ids:
        pcb_data.vias = [v for v in pcb_data.vias
                         if id(v) not in dropped_via_ids]
    return len(removed_ids), originals


def remove_orphan_islands(results, pcb_data: PCBData, scope_net_ids=None,
                          keep_input_copper: bool = False
                          ) -> Tuple[int, int, List[Segment]]:
    """Remove same-net track-copper components that reach NO pad of the net
    (#217 orphan-island class): dead copper stranded by rip/reroute churn
    (hackrf VREGMODE: 4 segments / 2.84mm connected to nothing).

    Detection rides check_net_connectivity's own graph -- vias, T-junctions,
    cap overlap, and zone-outline membership all count as connections -- so a
    removed island is one the authoritative model calls pad-less. Removing it
    cannot change any pad's connectivity by construction (maximal component
    with no pad in it). Components containing graphics copper (#337 immutable
    art) are skipped whole. Nets with no pads at all are left alone.

    Returns (islands_removed, segments_removed, original_segments_to_strip,
    original_vias_to_strip, vias_removed); this-run copper is dropped from its
    result's write-list in place, original input copper is returned for the
    writer's strip lists (an island's via barrel would otherwise ship
    floating). `vias_removed` counts BOTH sources, so a via-only island (#659)
    is reportable -- it has no segments at all.
    """
    from collections import defaultdict
    from check_connected import check_net_connectivity
    from geometry_utils import UnionFind

    seg_owner = {}
    for r in results:
        for s in r.get('new_segments') or []:
            seg_owner[id(s)] = r
    via_owner = {}
    for r in results:
        for v in r.get('new_vias') or []:
            via_owner[id(v)] = r

    # Nets are gathered from VIAS as well as segments (#659 follow-up): a
    # failed reroute strips a net's tracks and leaves the barrels behind, so
    # the net's whole remaining copper can be via-only -- invisible to a scan
    # seeded from pcb_data.segments. Measured on spartan6_4layer step 6:
    # /GPIOS/GPIO-P27 went from 28 segments + 6 vias to 0 segments + 6 bare
    # vias, and no cleanup in the codebase could see any of them.
    net_ids = {s.net_id for s in pcb_data.segments
               if scope_net_ids is None or s.net_id in scope_net_ids}
    net_ids |= {v.net_id for v in pcb_data.vias
                if scope_net_ids is None or v.net_id in scope_net_ids}
    net_ids.discard(0)

    islands_removed = 0
    removed_ids = set()
    removed_via_ids = set()
    originals: List[Segment] = []
    original_vias: List = []
    for net_id in net_ids:
        pads = pcb_data.pads_by_net.get(net_id, [])
        if not pads:
            continue
        net_segs = [s for s in pcb_data.segments if s.net_id == net_id]
        net_vias = [v for v in pcb_data.vias if v.net_id == net_id]
        net_zones = [z for z in (getattr(pcb_data, 'zones', []) or [])
                     if z.net_id == net_id]
        if not net_segs and not net_vias:
            continue
        r = check_net_connectivity(net_id, net_segs, net_vias, pads,
                                   net_zones, return_graph=True,
                                   pcb_data=pcb_data)
        graph = r.get('graph')
        if not graph:
            continue
        uf = UnionFind()
        for a, b in graph.get('edges', []):
            uf.union(a, b)
        pad_roots = {uf.find(rep)
                     for rep in graph.get('pad_index_repr', {}).values()}
        # Zone-anchored copper is NOT orphaned (#659 follow-up): a stitch via
        # or a feed stub whose only tie is the net's pour reaches the net
        # through the fill, and `pad_index_repr` alone cannot say so. The
        # oracle's own debris deleter already excludes zone roots; matching it
        # here can only make this pass MORE conservative, never delete more.
        pad_roots |= {uf.find(rep)
                      for rep in graph.get('zone_index_repr', {}).values()}
        via_reprs = graph.get('via_index_repr', {})
        comp_segs = defaultdict(list)
        for i, s in enumerate(net_segs):
            comp_segs[uf.find(2 * i)].append(s)
        # A component can be VIA-ONLY, and such a component has no entry in
        # comp_segs -- the loop below would never visit it. Seed those roots
        # with an empty segment list so a bare barrel is a candidate island in
        # its own right (the graphics/keep-input guards below still apply, and
        # the via-collection step already sweeps each island's barrels).
        for j, v in enumerate(net_vias):
            rep = via_reprs.get(j)
            if rep is not None:
                comp_segs.setdefault(uf.find(rep), [])
        # #513 item 6 made graphics NON-conductive in the connectivity graph
        # (correct for grading: KiCad never credits them), so a track that
        # touches only a graphic is now its OWN pad-less component and the
        # in-component graphic test below can no longer see the anchor. The
        # copper still physically touches real (graphic) copper on the board,
        # and deletion must stay conservative (#337) -- so anchor by GEOMETRY:
        # an island whose copper overlaps a same-net graphic capsule is kept.
        net_graphics = [g for g in net_segs if getattr(g, 'graphic', False)]

        def _touches_graphic(segs, vias_=()):
            from geometry_utils import segment_to_segment_distance
            for s in segs:
                for g in net_graphics:
                    if s.layer != g.layer:
                        continue
                    d = segment_to_segment_distance(
                        s.start_x, s.start_y, s.end_x, s.end_y,
                        g.start_x, g.start_y, g.end_x, g.end_y)
                    if d <= (s.width + g.width) / 2 + 1e-6:
                        return True
            # VIAS too (#659 audit follow-up). A via-only component has NO
            # segments, so the loop above was vacuous for it and a barrel
            # sitting ON a same-net graphic was swept as debris -- measured
            # on openstint /A-, where the via bridging the net's copper to
            # its 216-segment graphic disappeared and KiCad went from 0
            # unconnected items to 2. Our model does not credit graphics
            # (#513), so such a via looks pad-less; KiCad DOES credit them,
            # so it is load-bearing. No layer test: a barrel spans layers.
            import math as _m
            for v in vias_:
                for g in net_graphics:
                    dx, dy = g.end_x - g.start_x, g.end_y - g.start_y
                    L2 = dx * dx + dy * dy
                    tt = (max(0.0, min(1.0, ((v.x - g.start_x) * dx
                                            + (v.y - g.start_y) * dy) / L2))
                          if L2 else 0.0)
                    d = _m.hypot(v.x - (g.start_x + tt * dx),
                                 v.y - (g.start_y + tt * dy))
                    if d <= v.size / 2.0 + g.width / 2 + 1e-6:
                        return True
            return False

        for root, segs in comp_segs.items():
            if root in pad_roots:
                continue
            if any(getattr(s, 'graphic', False) for s in segs):
                continue  # immutable input art anchors the island
            _cv_gfx = [v for j, v in enumerate(net_vias)
                       if via_reprs.get(j) is not None
                       and uf.find(via_reprs[j]) == root]
            if net_graphics and _touches_graphic(segs, _cv_gfx):
                continue  # copper abutting input art (#337): physically joined
            if any(_locked(s) for s in segs) or any(
                    _locked(v) and via_reprs.get(j) is not None
                    and uf.find(via_reprs[j]) == root
                    for j, v in enumerate(net_vias)):
                continue  # island holds KiCad-locked copper (#1261): keep it whole
            if keep_input_copper and (
                    any(id(s) not in seg_owner for s in segs)
                    or any(via_reprs.get(j) is not None
                           and uf.find(via_reprs[j]) == root
                           and id(v) not in via_owner
                           for j, v in enumerate(net_vias))):
                continue  # island contains read-only input copper: keep it whole
            islands_removed += 1
            for s in segs:
                removed_ids.add(id(s))
                if id(s) in seg_owner:
                    pass  # dropped from the write-list below
                else:
                    originals.append(s)
            # The island's vias go with it (a barrel with its tracks removed
            # would ship floating).
            for j, v in enumerate(net_vias):
                rep = via_reprs.get(j)
                if rep is not None and uf.find(rep) == root:
                    removed_via_ids.add(id(v))
                    if id(v) not in via_owner:
                        original_vias.append(v)

    if not removed_ids and not removed_via_ids:
        return 0, 0, [], [], 0
    for r in results:
        segs = r.get('new_segments')
        if segs:
            r['new_segments'] = [s for s in segs if id(s) not in removed_ids]
        rv = r.get('new_vias')
        if rv:
            r['new_vias'] = [v for v in rv if id(v) not in removed_via_ids]
    pcb_data.segments = [s for s in pcb_data.segments
                         if id(s) not in removed_ids]
    pcb_data.vias = [v for v in pcb_data.vias
                     if id(v) not in removed_via_ids]
    return (islands_removed, len(removed_ids), originals, original_vias,
            len(removed_via_ids))


def trim_dangles_past_body_anchor(results, pcb_data: PCBData, scope_net_ids=None,
                                  tol: float = None,
                                  keep_input_copper: bool = False) -> Tuple[int, List[Segment]]:
    """Shorten a dead-end segment back to the LAST same-net anchor on its BODY
    (#347, core1106 CLK1P tail).

    sweep_dead_ends works at SEGMENT granularity: a segment whose free end
    dangles but whose body is T-anchored mid-span (a via sits ON the trace, or
    another trace tees into it) is load-bearing THROUGH the anchor, so the
    whole-segment prune correctly keeps it -- and the copper past the anchor
    ships as a dangling antenna (a partial-restore kept piece that a reconnect
    joined mid-body). The correct cleanup is a split: trim the free end back
    to the anchor point.

    Only trims when the free end has degree 1 and is itself unanchored (the
    same tests the pruner uses), and only back to a same-net via on the body
    or another same-net segment endpoint teeing into the body. In-run
    segments are shortened in place; original input segments are replaced
    (old one returned for the writer's strip list, shortened copy appended to
    ``results`` as cleanup copper). Returns (n_trimmed, originals_to_strip).
    """
    from collections import defaultdict
    if tol is None:
        from connectivity import COINCIDENCE_TOL
        tol = COINCIDENCE_TOL

    routed_seg_ids = set()
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_ids.add(id(s))

    def key(x, y, layer):
        return (round(x, 3), round(y, 3), layer)

    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)

    from check_connected import check_net_connectivity
    from check_drc import point_to_pad_distance

    n_trimmed = 0
    originals_to_strip: List[Segment] = []
    replacements: List[Segment] = []
    _CELL = 1.0
    for net_id, all_net_segs in segs_by_net.items():
        # Graphics copper (#337) is immutable but CONDUCTS: it participates in
        # the degree map, the tee-anchor scan and the connectivity gate; only
        # non-graphic segments are trim candidates. Under keep_input_copper,
        # input segments are read-only too: they anchor (all_net_segs feeds
        # every model) but are never split-trimmed.
        net_segs = [s for s in all_net_segs if not getattr(s, 'graphic', False)
                    and not _locked(s)   # #1261
                    and not (keep_input_copper and id(s) not in routed_seg_ids)]
        if not net_segs:
            continue
        vias = [v for v in pcb_data.vias if v.net_id == net_id]
        via_pts = [(v.x, v.y, getattr(v, 'size', 0.6)) for v in vias]
        pads_n = pcb_data.pads_by_net.get(net_id, [])
        zones_n = [z for z in (getattr(pcb_data, 'zones', []) or [])
                   if z.net_id == net_id]
        pad_pts = []
        for p in pads_n:
            px = getattr(p, 'global_x', getattr(p, 'x', 0.0))
            py = getattr(p, 'global_y', getattr(p, 'y', 0.0))
            psize = max(getattr(p, 'size_x', 0.5), getattr(p, 'size_y', 0.5))
            pad_pts.append((px, py, psize, getattr(p, 'layers', [])))
        base_disc = None  # lazily computed only when a trim is proposed
        degree = defaultdict(int)
        seg_index = defaultdict(list)
        for s in all_net_segs:
            degree[key(s.start_x, s.start_y, s.layer)] += 1
            degree[key(s.end_x, s.end_y, s.layer)] += 1
            lo_x = int(min(s.start_x, s.end_x) // _CELL)
            hi_x = int(max(s.start_x, s.end_x) // _CELL)
            lo_y = int(min(s.start_y, s.end_y) // _CELL)
            hi_y = int(max(s.start_y, s.end_y) // _CELL)
            for cx in range(lo_x, hi_x + 1):
                for cy in range(lo_y, hi_y + 1):
                    seg_index[(s.layer, cx, cy)].append(s)

        for s in list(net_segs):
            dx, dy = s.end_x - s.start_x, s.end_y - s.start_y
            L2 = dx * dx + dy * dy
            if L2 < 1e-9:
                continue
            for free_is_start in (True, False):
                fx, fy = (s.start_x, s.start_y) if free_is_start else (s.end_x, s.end_y)
                if degree[key(fx, fy, s.layer)] != 1:
                    continue
                if _point_anchored(fx, fy, s.layer, via_pts, pad_pts,
                                   seg_index, _CELL, s, tol):
                    continue
                # Exact pad anchoring: _point_anchored's pad test is RADIAL
                # (max-half-dim), which both over- and under-credits (a stub
                # ending on a rect pad's corner read as dangling, and a stub
                # merely NEAR an elongated pad read as anchored). The free
                # end touching real pad copper is never a dangle.
                if any(point_to_pad_distance(fx, fy, p) <= s.width / 2
                       for p in pads_n):
                    continue
                # A free end inside a same-net zone outline may be carried by
                # the FILL (plane region-join tracks end bare in fill by
                # design); the connectivity gate below re-checks with zones,
                # but skip early so we never even propose the trim.
                if zones_n:
                    from check_connected import point_in_polygon
                    if any(z.layer == s.layer
                           and point_in_polygon(fx, fy, z.polygon)
                           for z in zones_n):
                        continue
                # Anchors on the body: same-net via barrels overlapping the
                # centerline, and other same-net segments' endpoints teeing in.
                # Absolute distance bands (not the old relative 2%, which on a
                # long segment hid real anchors millimetres from the ends):
                # an anchor counts when it sits at least `tol` from the far
                # end and at least the minimum tail from the free end.
                seg_len = math.sqrt(L2)
                lo_d = max(tol, 0.05)
                cands = []  # t values
                for vx, vy, vsize in via_pts:
                    t = ((vx - s.start_x) * dx + (vy - s.start_y) * dy) / L2
                    d_from_start = t * seg_len
                    d_from_end = (1 - t) * seg_len
                    if d_from_start <= lo_d or d_from_end <= lo_d:
                        continue
                    cx_, cy_ = s.start_x + t * dx, s.start_y + t * dy
                    if math.hypot(vx - cx_, vy - cy_) < (vsize + s.width) / 2 - 1e-6:
                        cands.append(t)
                for o in all_net_segs:
                    if o is s or o.layer != s.layer:
                        continue
                    for ox, oy in ((o.start_x, o.start_y), (o.end_x, o.end_y)):
                        t = ((ox - s.start_x) * dx + (oy - s.start_y) * dy) / L2
                        d_from_start = t * seg_len
                        d_from_end = (1 - t) * seg_len
                        if d_from_start <= lo_d or d_from_end <= lo_d:
                            continue
                        cx_, cy_ = s.start_x + t * dx, s.start_y + t * dy
                        if math.hypot(ox - cx_, oy - cy_) < (o.width + s.width) / 2 - 1e-6:
                            cands.append(t)
                if not cands:
                    continue
                t_anchor = min(cands) if free_is_start else max(cands)
                nx, ny = s.start_x + t_anchor * dx, s.start_y + t_anchor * dy
                tail_len = math.hypot(fx - nx, fy - ny)
                if tail_len <= max(tol, 3 * s.width):
                    continue  # sub-visible nib; not worth churn
                # Connectivity gate (parity with every other subtractive
                # pass): the trim must not strand a pad under the
                # authoritative model INCLUDING zones. The anchor heuristics
                # above are a proposal; this is the safety.
                _twin = Segment(
                    start_x=(nx if free_is_start else s.start_x),
                    start_y=(ny if free_is_start else s.start_y),
                    end_x=(s.end_x if free_is_start else nx),
                    end_y=(s.end_y if free_is_start else ny),
                    width=s.width, layer=s.layer, net_id=s.net_id)
                if base_disc is None:
                    _zcv_t = None
                    if zones_n:
                        from check_connected import make_real_fill_validator
                        _zcv_t = make_real_fill_validator(pcb_data, net_id)
                    _trim_zcv = _zcv_t
                    _base_r = check_net_connectivity(
                        net_id, all_net_segs, vias, pads_n, zones_n,
                        zone_credit_validator=_trim_zcv, return_graph=True)
                    base_disc = len(_base_r['disconnected_pads'])
                    _tprot_roots, _tprot_uf = \
                        _base_disconnected_component_ids(_base_r.get('graph'))
                if _tprot_roots and _tprot_uf is not None:
                    try:
                        _si = all_net_segs.index(s)
                        if _tprot_uf.find(2 * _si) in _tprot_roots:
                            continue  # protected component: never trim
                    except ValueError:
                        pass
                _trial = [x for x in all_net_segs if x is not s] + [_twin]
                if len(check_net_connectivity(
                        net_id, _trial, vias, pads_n, zones_n,
                        zone_credit_validator=_trim_zcv)['disconnected_pads']) \
                        > base_disc:
                    continue
                if id(s) in routed_seg_ids:
                    if free_is_start:
                        s.start_x, s.start_y = nx, ny
                    else:
                        s.end_x, s.end_y = nx, ny
                else:
                    trimmed = Segment(
                        start_x=(nx if free_is_start else s.start_x),
                        start_y=(ny if free_is_start else s.start_y),
                        end_x=(s.end_x if free_is_start else nx),
                        end_y=(s.end_y if free_is_start else ny),
                        width=s.width, layer=s.layer, net_id=s.net_id)
                    originals_to_strip.append(s)
                    replacements.append(trimmed)
                    pcb_data.segments = [x for x in pcb_data.segments if x is not s]
                    pcb_data.segments.append(trimmed)
                n_trimmed += 1
                break  # one trim per segment is enough per pass

    if replacements:
        results.append({'new_segments': replacements, 'new_vias': [],
                        'cleanup': 'dangle_trim'})
    return n_trimmed, originals_to_strip


def _pt_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Shortest distance from point (px,py) to segment (x1,y1)-(x2,y2)."""
    dx, dy = x2 - x1, y2 - y1
    if dx == 0.0 and dy == 0.0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * dx + (py - y1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def neck_wide_segments_grazing_pads(results, pcb_data, config) -> int:
    """Neck any routed segment wider than its layer default that VIOLATES clearance
    with a foreign-net pad on its layer.

    A wide power trunk that ROUTES SUCCESSFULLY at full width (necked_down=False,
    so the routing-time neck-down never runs) keeps its full width into a fanout
    via-in-pad terminal; the router exempts the terminal region, so the wide copper
    overlaps the neighbouring foreign pad on a fine-pitch part (VSYS->U7.D1 shorting
    GND pad U7.C1). Necking the offending segment to the layer default restores
    clearance without moving the centreline, so connectivity is preserved.

    Only segments that (a) violate at full width AND (b) clear at the default width
    are necked -- a legitimately-clear wide trunk is left alone, and a violation
    necking can't fix is left for the DRC report. Returns the count necked.
    """
    from net_queries import expand_pad_layers
    from collections import defaultdict
    from dataclasses import replace
    from check_drc import check_pad_segment_overlap
    # #436: pairwise clearance = max(seg-net floor, foreign-pad class,
    # pad local_clearance override), not the flat global clearance.
    nc = getattr(config, 'net_clearances', None) or None
    def _own(nid):
        if not nc:
            return config.clearance
        return max(config.clearance, nc.get(nid, config.clearance))
    _NW_CELL = 2.0
    pad_grid_by_layer = defaultdict(lambda: defaultdict(list))
    _max_pad_clr = max(config.clearance, max((float(v) for v in (nc or {}).values()), default=0.0))
    for fp in pcb_data.footprints.values():
        for pad in fp.pads:
            if pad.net_id == 0:
                continue
            p_clr = config.pad_override_clearance(_own(pad.net_id), pad)
            if p_clr > _max_pad_clr:
                _max_pad_clr = p_clr
            bx0, by0, bx1, by1 = _pad_copper_bbox(pad)
            gx0, gx1 = int(math.floor(bx0 / _NW_CELL)), int(math.floor(bx1 / _NW_CELL))
            gy0, gy1 = int(math.floor(by0 / _NW_CELL)), int(math.floor(by1 / _NW_CELL))
            entry = (pad, pad.net_id, p_clr, bx0, by0, bx1, by1)
            for layer in expand_pad_layers(pad.layers, config.layers):
                lg = pad_grid_by_layer[layer]
                for gx in range(gx0, gx1 + 1):
                    for gy in range(gy0, gy1 + 1):
                        lg[(gx, gy)].append(entry)
    necked = 0
    pcb_segs_list = getattr(pcb_data, 'segments', None)
    pcb_replaced = {}  # id(old_seg) -> list of new segments

    def _pad_grazes(s_test, layer_grid, own_clr):
        if not layer_grid:
            return False
        reach = max(own_clr, _max_pad_clr) + s_test.width * 0.5 + 0.05
        sx0 = (s_test.start_x if s_test.start_x < s_test.end_x else s_test.end_x) - reach
        sx1 = (s_test.end_x if s_test.start_x < s_test.end_x else s_test.start_x) + reach
        sy0 = (s_test.start_y if s_test.start_y < s_test.end_y else s_test.end_y) - reach
        sy1 = (s_test.end_y if s_test.start_y < s_test.end_y else s_test.start_y) + reach
        gx0, gx1 = int(math.floor(sx0 / _NW_CELL)), int(math.floor(sx1 / _NW_CELL))
        gy0, gy1 = int(math.floor(sy0 / _NW_CELL)), int(math.floor(sy1 / _NW_CELL))
        seen = set()
        snid = s_test.net_id
        shw = s_test.width * 0.5
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                bkt = layer_grid.get((gx, gy))
                if not bkt:
                    continue
                for pad, pnid, p_clr, bx0, by0, bx1, by1 in bkt:
                    if pnid == snid:
                        continue
                    pid = id(pad)
                    if pid in seen:
                        continue
                    seen.add(pid)
                    if bx1 < sx0 or bx0 > sx1 or by1 < sy0 or by0 > sy1:
                        continue
                    clr = config.pad_override_clearance(max(own_clr, _own(pnid)), pad)
                    if (check_pad_segment_overlap(pad, s_test, clr, config.layers, 0.0)[0]
                            and not check_pad_segment_overlap(
                                pad, replace(s_test, width=default_w), clr,
                                config.layers, 0.0)[0]):
                        return True
        return False

    for r in results:
        new_segs = r.get('new_segments', [])
        if not new_segs:
            continue
        rebuilt = None
        for idx, seg in enumerate(new_segs):
            if _locked(seg):
                if rebuilt is not None:
                    rebuilt.append(seg)
                continue
            default_w = config.get_track_width(seg.layer)
            if seg.width <= default_w + 1e-9:
                if rebuilt is not None:
                    rebuilt.append(seg)
                continue
            own = _own(seg.net_id)
            layer_pads = pad_grid_by_layer.get(seg.layer)
            if not _pad_grazes(seg, layer_pads, own):
                if rebuilt is not None:
                    rebuilt.append(seg)
                continue
            seg_len = math.hypot(seg.end_x - seg.start_x, seg.end_y - seg.start_y)
            if seg_len > 1.5 and pcb_segs_list is not None:
                # Split locally (0.5mm pieces) so only the grazing portion necks
                # down while the clear trunk preserves its full wide width (#193 #2).
                n_pcs = max(2, int(math.ceil(seg_len / 0.5)))
                dx = (seg.end_x - seg.start_x) / n_pcs
                dy = (seg.end_y - seg.start_y) / n_pcs
                pts = [(seg.start_x + dx * k, seg.start_y + dy * k) for k in range(n_pcs)]
                pts.append((seg.end_x, seg.end_y))
                widths = []
                for k in range(n_pcs):
                    pc = Segment(start_x=pts[k][0], start_y=pts[k][1],
                                 end_x=pts[k + 1][0], end_y=pts[k + 1][1],
                                 width=seg.width, layer=seg.layer, net_id=seg.net_id)
                    widths.append(default_w if _pad_grazes(pc, layer_pads, own) else seg.width)
                if any(w > default_w + 1e-9 for w in widths) and any(w <= default_w + 1e-9 for w in widths):
                    merged = []
                    i = 0
                    while i < n_pcs:
                        j = i
                        while j < n_pcs and abs(widths[j] - widths[i]) < 1e-9:
                            j += 1
                        merged.append(Segment(start_x=pts[i][0], start_y=pts[i][1],
                                              end_x=pts[j][0], end_y=pts[j][1],
                                              width=widths[i], layer=seg.layer, net_id=seg.net_id))
                        i = j
                    if rebuilt is None:
                        rebuilt = list(new_segs[:idx])
                    rebuilt.extend(merged)
                    pcb_replaced[id(seg)] = merged
                    necked += 1
                    continue
            seg.width = default_w
            necked += 1
            if rebuilt is not None:
                rebuilt.append(seg)
        if rebuilt is not None:
            r['new_segments'] = rebuilt
    if pcb_replaced and pcb_segs_list is not None:
        new_pcb_segs = []
        for s in pcb_segs_list:
            repl = pcb_replaced.get(id(s))
            if repl is not None:
                new_pcb_segs.extend(repl)
            else:
                new_pcb_segs.append(s)
        pcb_data.segments = new_pcb_segs
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        bump_copper_epoch(pcb_data)
    return necked


def _prune_net_cycles(net_id: int, net_segs: List[Segment], net_vias, net_pads,
                      fgrid, fcell: float, fmax_rad: float, clearance: float,
                      protected_ids=None, droppable_via_ids=None,
                      allow_split: bool = True,
                      added_out: Optional[List[Segment]] = None,
                      dropped_vias_out: Optional[List[Via]] = None,
                      web_floor: float = 0.0, exact_clears_fn=None,
                      base_conn_out=None):
    """Reduce one net's routed copper to a spanning tree (forest if split).

    Builds a spanning tree by union-find over the segments, so every segment that
    would close a cycle (endpoints already connected) is REDUNDANT and removed,
    while every structural (bridge) segment is kept -- connectivity is preserved
    exactly. Nodes are keyed by (x, y, layer); vias and plated through-hole pads
    join layer-nodes at their location, and SMD pads join same-layer ports on
    their copper, so both inter-layer and same-pad loops are found.

    Segments with interior T-junctions are split virtually in Kruskal so a
    segment A--T--B whose A--T half closes a loop can drop A--T while keeping
    T--B. A removal that frees a droppable via is allowed when the net remains
    connected without both the segment and the freed via(s).

    Segments are processed non-grazing-and-short first, so a segment that grazes
    foreign copper (within ``clearance``) is the one left as the redundant cycle
    edge and dropped. Returns (kept, removed)."""
    if len(net_segs) < 2:
        return net_segs, []
    from connectivity import COINCIDENCE_TOL
    from kicad_parser import pad_is_plated_through
    from check_drc import point_to_pad_distance
    tol = COINCIDENCE_TOL  # THE endpoint coincidence tolerance (#320)

    def grazes(s):
        # Query only the foreign copper whose CENTRE could lie within
        # (rad + hw + clearance) of the segment; fmax_rad bounds the unknown per-item
        # rad so the exact circle test below still sees every real graze. Formerly an
        # O(all pads+vias) scan per segment -- the cycle prune's dominant cost.
        hw = s.width / 2.0
        margin = fmax_rad + hw + clearance
        lo_x = int((min(s.start_x, s.end_x) - margin) // fcell)
        hi_x = int((max(s.start_x, s.end_x) + margin) // fcell)
        lo_y = int((min(s.start_y, s.end_y) - margin) // fcell)
        hi_y = int((max(s.start_y, s.end_y) + margin) // fcell)
        for gx in range(lo_x, hi_x + 1):
            for gy in range(lo_y, hi_y + 1):
                for cx, cy, rad, n, layers in fgrid.get((gx, gy), ()):
                    if n == net_id:
                        continue
                    if layers is not None and s.layer not in layers:
                        continue
                    if _pt_seg_dist(cx, cy, s.start_x, s.start_y, s.end_x, s.end_y) < rad + hw + clearance:
                        return True
        return False

    # --- Phase 1: cluster segment endpoints into NODES (real connectivity) ---
    # Each segment contributes two "ports" (its endpoints). Ports coincide (same
    # node) when they match on the same layer, OR are bridged across layers by a
    # via / plated through-hole pad, OR lie on the same SMD pad on a shared layer.
    ports = []  # (x, y, layer, seg_index, end 0/1)
    for i, s in enumerate(net_segs):
        ports.append((s.start_x, s.start_y, s.layer, i, 0))
        ports.append((s.end_x, s.end_y, s.layer, i, 1))

    pp = list(range(len(ports)))

    def pfind(x):
        while pp[x] != x:
            pp[x] = pp[pp[x]]
            x = pp[x]
        return x

    def punion(a, b):
        ra, rb = pfind(a), pfind(b)
        if ra != rb:
            pp[ra] = rb

    n = len(ports)
    # Same-layer coincidence via the ONE shared primitive (#320) -- replaces
    # an O(n^2) pairwise loop with spatial hashing, same tolerance.
    from connectivity import cluster_coincident_points
    _roots = cluster_coincident_points([(p[0], p[1], p[2]) for p in ports], tol)
    _first_in_cluster = {}
    for a in range(n):
        r = _roots[a]
        if r in _first_in_cluster:
            punion(_first_in_cluster[r], a)
        else:
            _first_in_cluster[r] = a

    # Vias and plated through-hole pads bridge layers; SMD pads bridge ports on
    # their own copper layer(s). Spatial-index ports when large to avoid O(S*(V+P)).
    from collections import defaultdict
    _use_pgrid = n > 24
    if _use_pgrid:
        _PCELL = 1.0
        _pgrid = defaultdict(list)
        for _pi, _pt in enumerate(ports):
            _pgrid[(int(math.floor(_pt[0] / _PCELL)), int(math.floor(_pt[1] / _PCELL)))].append(_pi)

        def _query_ports_box(x0, y0, x1, y1):
            out = []
            for _gx in range(int(math.floor(x0 / _PCELL)), int(math.floor(x1 / _PCELL)) + 1):
                for _gy in range(int(math.floor(y0 / _PCELL)), int(math.floor(y1 / _PCELL)) + 1):
                    bkt = _pgrid.get((_gx, _gy))
                    if bkt:
                        out.extend(bkt)
            return out
    else:
        _all_port_idxs = list(range(n))

        def _query_ports_box(x0, y0, x1, y1):
            return _all_port_idxs

    def join_near(cx, cy, reach):
        cands = _query_ports_box(cx - reach, cy - reach, cx + reach, cy + reach)
        near = [i for i in cands if math.hypot(ports[i][0] - cx, ports[i][1] - cy) < reach]
        for j in near[1:]:
            punion(near[0], j)

    for v in (net_vias or []):
        join_near(v.x, v.y, max(getattr(v, 'size', 0.6) / 4.0, tol))
    for pad in (net_pads or []):
        if getattr(pad, 'pad_type', '') == 'np_thru_hole':
            continue
        gx = getattr(pad, 'global_x', 0.0)
        gy = getattr(pad, 'global_y', 0.0)
        bx0, by0, bx1, by1 = _pad_copper_bbox(pad)
        if pad_is_plated_through(pad):
            reach = max(max(pad.size_x, pad.size_y) / 4.0, tol)
            qx0 = min(bx0 - tol, gx - reach)
            qy0 = min(by0 - tol, gy - reach)
            qx1 = max(bx1 + tol, gx + reach)
            qy1 = max(by1 + tol, gy + reach)
            cands = _query_ports_box(qx0, qy0, qx1, qy1)
            near = [
                i for i in cands
                if (math.hypot(ports[i][0] - gx, ports[i][1] - gy) < reach
                    or point_to_pad_distance(ports[i][0], ports[i][1], pad) <= tol)
            ]
            for j in near[1:]:
                punion(near[0], j)
        else:
            pl = list(getattr(pad, 'layers', None) or ())
            if not pl:
                continue
            wildcard = any('*' in L for L in pl)
            pl_set = set(pl)
            cands = _query_ports_box(bx0 - tol, by0 - tol, bx1 + tol, by1 + tol)
            by_layer = {}
            for i in cands:
                L = ports[i][2]
                if not wildcard and L not in pl_set:
                    continue
                if point_to_pad_distance(ports[i][0], ports[i][1], pad) <= tol:
                    by_layer.setdefault(L, []).append(i)
            for idxs in by_layer.values():
                for j in idxs[1:]:
                    punion(idxs[0], j)

    # --- Phase 2: T-junction-aware spanning tree; redundant segments removed ---
    # A segment "touches" its two endpoint clusters AND any cluster that lies on
    # its INTERIOR (a T-junction). Non-protected segments with interior T-junctions
    # are decomposed into sub-edges along the segment for Kruskal so a loop on
    # one half (A--T) can be dropped while the load-bearing half (T--B) stays.
    from check_connected import point_on_segment, points_match

    reps = {}
    rep_layers = defaultdict(set)
    for i in range(n):
        r = pfind(i)
        reps.setdefault(r, (ports[i][0], ports[i][1]))
        rep_layers[r].add(ports[i][2])
    rep_items = list(reps.items())

    # Index cluster reps into a per-layer spatial grid (inserting each cluster
    # into EVERY layer in rep_layers[r]) to replace O(S*R) interior T-junction scan.
    _rep_rank = {r: idx_r for idx_r, (r, _xy) in enumerate(rep_items)}
    _use_rgrid = len(rep_items) > 24
    if _use_rgrid:
        _RCELL = 1.0
        _rep_grid = defaultdict(list)
        for r, (cx, cy) in rep_items:
            _gx, _gy = int(math.floor(cx / _RCELL)), int(math.floor(cy / _RCELL))
            for _rl in rep_layers[r]:
                _rep_grid[(_rl, _gx, _gy)].append((r, cx, cy))

    # Build Kruskal edges: either whole segment (no splits / protected) or
    # consecutive sub-pieces along interior T-junctions.
    # Each edge: (seg_idx, piece_idx, node_u, node_v, seg_obj, is_split_piece)
    seg_pieces = {}  # seg_idx -> list of (node_u, node_v, seg_obj)
    edges = []
    for i, s in enumerate(net_segs):
        ra, rb = pfind(2 * i), pfind(2 * i + 1)
        is_prot = bool(protected_ids and id(s) in protected_ids) or _locked(s)
        dx = s.end_x - s.start_x
        dy = s.end_y - s.start_y
        l2 = dx * dx + dy * dy
        interior = []
        if ra != rb and l2 > 1e-9:
            if _use_rgrid:
                _sx0 = (s.start_x if s.start_x < s.end_x else s.end_x) - tol
                _sx1 = (s.end_x if s.start_x < s.end_x else s.start_x) + tol
                _sy0 = (s.start_y if s.start_y < s.end_y else s.end_y) - tol
                _sy1 = (s.end_y if s.start_y < s.end_y else s.start_y) + tol
                _sl = s.layer
                for _gx in range(int(math.floor(_sx0 / _RCELL)), int(math.floor(_sx1 / _RCELL)) + 1):
                    for _gy in range(int(math.floor(_sy0 / _RCELL)), int(math.floor(_sy1 / _RCELL)) + 1):
                        for r, cx, cy in _rep_grid.get((_sl, _gx, _gy), ()):
                            if r == ra or r == rb:
                                continue
                            if cx < _sx0 or cx > _sx1 or cy < _sy0 or cy > _sy1:
                                continue
                            if point_on_segment(cx, cy, s.start_x, s.start_y, s.end_x, s.end_y, tol) \
                               and not points_match(cx, cy, s.start_x, s.start_y, tol) \
                               and not points_match(cx, cy, s.end_x, s.end_y, tol):
                                t = ((cx - s.start_x) * dx + (cy - s.start_y) * dy) / l2
                                if 0.0 < t < 1.0:
                                    interior.append((t, r, cx, cy))
            else:
                for r, (cx, cy) in rep_items:
                    if r == ra or r == rb or s.layer not in rep_layers[r]:
                        continue
                    if point_on_segment(cx, cy, s.start_x, s.start_y, s.end_x, s.end_y, tol) \
                       and not points_match(cx, cy, s.start_x, s.start_y, tol) \
                       and not points_match(cx, cy, s.end_x, s.end_y, tol):
                        t = ((cx - s.start_x) * dx + (cy - s.start_y) * dy) / l2
                        if 0.0 < t < 1.0:
                            interior.append((t, r, cx, cy))
        if interior and allow_split and not is_prot:
            interior.sort(key=lambda it: (it[0], _rep_rank.get(it[1], 0)))
            chain_pts = [(0.0, ra, s.start_x, s.start_y)]
            for t, r, cx, cy in interior:
                prev = chain_pts[-1]
                if math.hypot(cx - prev[2], cy - prev[3]) <= tol:
                    continue
                if math.hypot(cx - s.end_x, cy - s.end_y) <= tol:
                    continue
                chain_pts.append((t, r, cx, cy))
            chain_pts.append((1.0, rb, s.end_x, s.end_y))
            if len(chain_pts) > 2:
                pcs = []
                for pi in range(len(chain_pts) - 1):
                    _, ru, ux, uy = chain_pts[pi]
                    _, rv, vx, vy = chain_pts[pi + 1]
                    pseg = Segment(start_x=ux, start_y=uy, end_x=vx, end_y=vy,
                                   width=s.width, layer=s.layer, net_id=s.net_id)
                    pcs.append((ru, rv, pseg))
                    edges.append((i, pi, ru, rv, pseg, True))
                seg_pieces[i] = pcs
                continue
        # Whole segment (may still touch interior clusters if protected/no-split)
        nodes = {ra, rb}
        for _, r, _, _ in interior:
            nodes.add(r)
        edges.append((i, -1, nodes, None, s, False))

    # Fast acyclicity pre-check (R3-3): if Phase-1 graph is already a forest
    # (cyclomatic == 0), skip grazes(), Kruskal sort, and connectivity oracle!
    _qpar = {r: r for r in reps}
    def _qfind(x):
        while _qpar[x] != x:
            _qpar[x] = _qpar[_qpar[x]]
            x = _qpar[x]
        return x
    _has_cycle = False
    for _seg_i, _pi, _u, _v, _so, _is_sp in edges:
        if _is_sp:
            ru, rv = _qfind(_u), _qfind(_v)
            if ru == rv:
                _has_cycle = True
                break
            _qpar[ru] = rv
        else:
            roots = {_qfind(r) for r in _u}
            if len(roots) <= 1 or len(roots) < len(_u):
                _has_cycle = True
                break
            base_r = next(iter(_u))
            for r in _u:
                ra, rb = _qfind(base_r), _qfind(r)
                if ra != rb:
                    _qpar[ra] = rb
    def _find_collinear_overlap_actions(seg_list):
        """Find same-layer collinear/near-collinear overlapping segment pairs
        where one segment's interior contains an endpoint of the other (producing
        a parallel-edge cycle in check_cycles.py even when both overlap ends lie
        inside an SMD pad). Returns candidate ('remove'|'split', orig, kept_pcs,
        dropped_pcs) actions validated by the exact same oracle guards below."""
        if not allow_split or len(seg_list) < 2:
            return []
        by_l = defaultdict(list)
        for seg in seg_list:
            by_l[seg.layer].append(seg)
        ovl_acts = []
        seen_target = set()
        for _lyr, lsegs in by_l.items():
            if len(lsegs) < 2:
                continue
            # Precompute AABBs and unit directions
            meta = []
            for seg in lsegs:
                dx_ = seg.end_x - seg.start_x
                dy_ = seg.end_y - seg.start_y
                L_ = math.hypot(dx_, dy_)
                if L_ < 1e-6:
                    meta.append(None)
                else:
                    meta.append((
                        min(seg.start_x, seg.end_x) - tol,
                        max(seg.start_x, seg.end_x) + tol,
                        min(seg.start_y, seg.end_y) - tol,
                        max(seg.start_y, seg.end_y) + tol,
                        dx_ / L_, dy_ / L_, L_
                    ))
            m_len = len(lsegs)
            # Build per-layer spatial grid when large to avoid O(S^2) pair scan and O(S^3) 3rd-seg check.
            if m_len > 16:
                _OV_CELL = 2.0
                _ov_grid = defaultdict(list)
                for _oi in range(m_len):
                    _mo = meta[_oi]
                    if _mo is None:
                        continue
                    for _gx in range(int(math.floor(_mo[0] / _OV_CELL)), int(math.floor(_mo[1] / _OV_CELL)) + 1):
                        for _gy in range(int(math.floor(_mo[2] / _OV_CELL)), int(math.floor(_mo[3] / _OV_CELL)) + 1):
                            _ov_grid[(_gx, _gy)].append(_oi)
                _pair_set = set()
                for _bkt in _ov_grid.values():
                    _bl = len(_bkt)
                    if _bl < 2:
                        continue
                    for _bi in range(_bl):
                        _ia = _bkt[_bi]
                        for _bj in range(_bi + 1, _bl):
                            _ib = _bkt[_bj]
                            _pair_set.add((_ia, _ib) if _ia < _ib else (_ib, _ia))
                _cand_pairs = sorted(_pair_set)
                _cu_grid = None
                _cu_max_hw = max(((sg.width or 0.0) * 0.5 for sg in lsegs), default=0.0)

                def _nearby_lsegs(x0, y0, x1, y1, rad):
                    nonlocal _cu_grid
                    if _cu_grid is None:
                        _cu_grid = defaultdict(list)
                        for _ci, _cs in enumerate(lsegs):
                            _chw = (_cs.width or 0.0) * 0.5
                            _cx0 = (_cs.start_x if _cs.start_x < _cs.end_x else _cs.end_x) - _chw
                            _cx1 = (_cs.end_x if _cs.start_x < _cs.end_x else _cs.start_x) + _chw
                            _cy0 = (_cs.start_y if _cs.start_y < _cs.end_y else _cs.end_y) - _chw
                            _cy1 = (_cs.end_y if _cs.start_y < _cs.end_y else _cs.start_y) + _chw
                            for _gx in range(int(math.floor(_cx0 / _OV_CELL)), int(math.floor(_cx1 / _OV_CELL)) + 1):
                                for _gy in range(int(math.floor(_cy0 / _OV_CELL)), int(math.floor(_cy1 / _OV_CELL)) + 1):
                                    _cu_grid[(_gx, _gy)].append(_cs)
                    _pad = rad + _cu_max_hw + tol
                    _qx0, _qx1 = x0 - _pad, x1 + _pad
                    _qy0, _qy1 = y0 - _pad, y1 + _pad
                    _seen = set()
                    _out = []
                    for _gx in range(int(math.floor(_qx0 / _OV_CELL)), int(math.floor(_qx1 / _OV_CELL)) + 1):
                        for _gy in range(int(math.floor(_qy0 / _OV_CELL)), int(math.floor(_qy1 / _OV_CELL)) + 1):
                            for _cs in _cu_grid.get((_gx, _gy), ()):
                                _cid = id(_cs)
                                if _cid not in _seen:
                                    _seen.add(_cid)
                                    _out.append(_cs)
                    return _out
            else:
                _cand_pairs = [(ia, ib) for ia in range(m_len) if meta[ia] is not None
                               for ib in range(ia + 1, m_len) if meta[ib] is not None]

                def _nearby_lsegs(x0, y0, x1, y1, rad):
                    return lsegs

            for idx_a, idx_b in _cand_pairs:
                ma = meta[idx_a]
                mb = meta[idx_b]
                # Fast AABB reject
                if ma[1] < mb[0] or mb[1] < ma[0] or ma[3] < mb[2] or mb[3] < ma[2]:
                    continue
                # Require near-collinear orientation (within ~10 deg)
                if abs(ma[4] * mb[4] + ma[5] * mb[5]) < 0.985:
                    continue
                sa = lsegs[idx_a]
                sb = lsegs[idx_b]
                # Check both orientations: host A trims/subsumes candidate B
                for host, cand in ((sa, sb), (sb, sa)):
                    if id(cand) in seen_target or id(host) in seen_target:
                        continue
                    if _locked(cand) or (protected_ids and id(cand) in protected_ids):
                        continue
                    if cand.width > host.width + 1e-4:
                        continue
                    c0_on = point_on_segment(cand.start_x, cand.start_y,
                                             host.start_x, host.start_y, host.end_x, host.end_y, tol)
                    c1_on = point_on_segment(cand.end_x, cand.end_y,
                                             host.start_x, host.start_y, host.end_x, host.end_y, tol)
                    if c0_on and c1_on:
                        # cand is fully subsumed by host; verify no third branch depends on cand alone (Codex R2 #9)
                        _cw_f = (cand.width or 0.0) / 2.0
                        _hw_f = (host.width or 0.0) / 2.0
                        _strands_f = False
                        _cx0 = cand.start_x if cand.start_x < cand.end_x else cand.end_x
                        _cx1 = cand.end_x if cand.start_x < cand.end_x else cand.start_x
                        _cy0 = cand.start_y if cand.start_y < cand.end_y else cand.end_y
                        _cy1 = cand.end_y if cand.start_y < cand.end_y else cand.start_y
                        for _oth in _nearby_lsegs(_cx0, _cy0, _cx1, _cy1, _cw_f):
                            if _oth is cand or _oth is host:
                                continue
                            _ow_f = (_oth.width or 0.0) / 2.0
                            if _seg_seg_min_dist(_oth.start_x, _oth.start_y, _oth.end_x, _oth.end_y,
                                                 cand.start_x, cand.start_y, cand.end_x, cand.end_y) <= _ow_f + _cw_f + tol:
                                if _seg_seg_min_dist(_oth.start_x, _oth.start_y, _oth.end_x, _oth.end_y,
                                                     host.start_x, host.start_y, host.end_x, host.end_y) > _ow_f + _hw_f - 1e-4:
                                    _strands_f = True
                                    break
                        if not _strands_f:
                            seen_target.add(id(cand))
                            ovl_acts.append(('remove', cand, [], [cand]))
                        break
                    if c0_on == c1_on:
                        continue
                    # Exactly one end of cand lies on host's interior
                    if c0_on:
                        bin_x, bin_y = cand.start_x, cand.start_y
                        bout_x, bout_y = cand.end_x, cand.end_y
                    else:
                        bin_x, bin_y = cand.end_x, cand.end_y
                        bout_x, bout_y = cand.start_x, cand.start_y
                    if (points_match(bin_x, bin_y, host.start_x, host.start_y, tol)
                            or points_match(bin_x, bin_y, host.end_x, host.end_y, tol)):
                        continue
                    # Find the host endpoint lying strictly inside cand
                    h_in = None
                    for hx_, hy_ in ((host.start_x, host.start_y), (host.end_x, host.end_y)):
                        if (point_on_segment(hx_, hy_, cand.start_x, cand.start_y,
                                             cand.end_x, cand.end_y, tol)
                                and not points_match(hx_, hy_, bin_x, bin_y, tol)
                                and not points_match(hx_, hy_, bout_x, bout_y, tol)):
                            h_in = (hx_, hy_)
                            break
                    if h_in is None:
                        continue
                    rem_len = math.hypot(bout_x - h_in[0], bout_y - h_in[1])
                    if rem_len < 0.02:
                        continue
                    trimmed = Segment(start_x=h_in[0], start_y=h_in[1],
                                      end_x=bout_x, end_y=bout_y,
                                      width=cand.width, layer=cand.layer, net_id=cand.net_id)
                    dropped_stub = Segment(start_x=bin_x, start_y=bin_y,
                                           end_x=h_in[0], end_y=h_in[1],
                                           width=cand.width, layer=cand.layer, net_id=cand.net_id)
                    _cw = (cand.width or 0.0) / 2.0
                    _hw = (host.width or 0.0) / 2.0
                    _strands_third = False
                    _sx0 = bin_x if bin_x < h_in[0] else h_in[0]
                    _sx1 = h_in[0] if bin_x < h_in[0] else bin_x
                    _sy0 = bin_y if bin_y < h_in[1] else h_in[1]
                    _sy1 = h_in[1] if bin_y < h_in[1] else bin_y
                    for _oth in _nearby_lsegs(_sx0, _sy0, _sx1, _sy1, _cw):
                        if _oth is cand or _oth is host:
                            continue
                        _ow = (_oth.width or 0.0) / 2.0
                        if _seg_seg_min_dist(_oth.start_x, _oth.start_y, _oth.end_x, _oth.end_y,
                                             bin_x, bin_y, h_in[0], h_in[1]) <= _ow + _cw + tol:
                            _d_h = _seg_seg_min_dist(_oth.start_x, _oth.start_y, _oth.end_x, _oth.end_y,
                                                     host.start_x, host.start_y, host.end_x, host.end_y)
                            _d_t = _seg_seg_min_dist(_oth.start_x, _oth.start_y, _oth.end_x, _oth.end_y,
                                                     trimmed.start_x, trimmed.start_y, trimmed.end_x, trimmed.end_y)
                            if _d_h > _ow + _hw - 1e-4 and _d_t > _ow + _cw - 1e-4:
                                _strands_third = True
                                break
                    if _strands_third:
                        continue
                    _cdx = cand.end_x - cand.start_x
                    _cdy = cand.end_y - cand.start_y
                    _cL = math.hypot(_cdx, _cdy)
                    _perp = (abs((h_in[0] - cand.start_x) * _cdy - (h_in[1] - cand.start_y) * _cdx) / _cL
                             if _cL > 1e-9 else 1e9)
                    if _perp > 1e-4:
                        if exact_clears_fn is not None:
                            if not exact_clears_fn(trimmed.start_x, trimmed.start_y,
                                                   trimmed.end_x, trimmed.end_y,
                                                   trimmed.layer, trimmed.net_id, trimmed.width):
                                continue
                        elif grazes(trimmed):
                            continue
                    elif grazes(trimmed) and not grazes(cand):
                        continue
                    seen_target.add(id(cand))
                    ovl_acts.append(('split', cand, [trimmed], [dropped_stub]))
                    break
        return ovl_acts

    _ovl_actions = _find_collinear_overlap_actions(net_segs)
    if not _has_cycle and not _ovl_actions:
        return list(net_segs), []

    cpar = {r: r for r in reps}

    def cfind(x):
        while cpar[x] != x:
            cpar[x] = cpar[cpar[x]]
            x = cpar[x]
        return x

    def _edge_key(e):
        seg_i, _pi, _u, _v, seg_obj, _is_sp = e
        s = net_segs[seg_i]
        is_prot = bool(protected_ids and id(s) in protected_ids) or _locked(s)
        return (not is_prot, grazes(seg_obj),
                math.hypot(seg_obj.end_x - seg_obj.start_x,
                           seg_obj.end_y - seg_obj.start_y))

    order = sorted(range(len(edges)), key=lambda ei: _edge_key(edges[ei]))
    kept_whole = []
    removed_whole = []
    piece_kept = defaultdict(list)
    piece_removed = defaultdict(list)
    for ei in order:
        seg_i, pi, u, v, seg_obj, is_sp = edges[ei]
        if is_sp:
            ru, rv = cfind(u), cfind(v)
            if ru == rv:
                piece_removed[seg_i].append(seg_obj)
            else:
                cpar[ru] = rv
                piece_kept[seg_i].append(seg_obj)
        else:
            nodes = u
            roots = {cfind(r) for r in nodes}
            if len(roots) <= 1:
                removed_whole.append(net_segs[seg_i])
            else:
                base_r = next(iter(nodes))
                for r in nodes:
                    ra, rb = cfind(base_r), cfind(r)
                    if ra != rb:
                        cpar[ra] = rb
                kept_whole.append(net_segs[seg_i])

    # Assemble candidate actions: ('remove', orig_seg) or ('split', orig_seg, kept_pcs, dropped_pcs)
    actions = []
    for s in removed_whole:
        actions.append(('remove', s, [], [s]))
    for seg_i, pcs in seg_pieces.items():
        s = net_segs[seg_i]
        rem_pcs = piece_removed.get(seg_i, [])
        kp_pcs = piece_kept.get(seg_i, [])
        if not rem_pcs:
            continue  # all pieces kept -> keep original segment intact (no fragmentation)
        if not kp_pcs:
            actions.append(('remove', s, [], [s]))
        else:
            actions.append(('split', s, kp_pcs, rem_pcs))

    if _ovl_actions:
        _act_ids = {id(a[1]) for a in actions}
        for _oa in _ovl_actions:
            if id(_oa[1]) not in _act_ids:
                actions.append(_oa)
                _act_ids.add(id(_oa[1]))

    if not actions:
        return list(net_segs), []

    # Validate each PROPOSED removal/split against the authoritative connectivity oracle.
    from check_connected import check_net_connectivity
    from routing_constants import SOFT_JOINT_MIN_GAP as _PNC_SJ_MIN_GAP
    from net_queries import expand_pad_layers as _pnc_expand_pl
    from connectivity import COINCIDENCE_TOL as _PNC_TOL
    base = check_net_connectivity(net_id, net_segs, net_vias, net_pads,
                                  unflashed_hole_only=True)
    if base_conn_out is not None:
        base_conn_out.append(base)
    if base.get('connected') is False:
        return net_segs, []
    base_comps = base.get('num_components') or 1
    base_disc = len(base.get('disconnected_pads') or [])
    base_soft = _soft_joint_pairs(net_segs, net_vias, net_pads)

    # Precompute pad coverage points & via spatial grid ONCE (eliminates O(V*S)
    # supported_vias rescans on every candidate action).
    _nv_list = list(net_vias or ())
    pad_cover = []
    for p in (net_pads or []):
        px = getattr(p, 'global_x', getattr(p, 'x', 0.0))
        py = getattr(p, 'global_y', getattr(p, 'y', 0.0))
        ps = max(getattr(p, 'size_x', 0.5), getattr(p, 'size_y', 0.5))
        pad_cover.append((px, py, ps))

    _VS_CELL = 0.5
    _vs_grid = defaultdict(list)
    pad_covered_vias = set()
    _via_meta_all = []
    _vmax_r_all = 0.0
    for idx, v in enumerate(_nv_list):
        vr = (getattr(v, 'size', 0.6) or 0.6) * 0.5
        if vr > _vmax_r_all:
            _vmax_r_all = vr
        _via_meta_all.append((idx, v, v.x, v.y, vr))
        _vs_grid[(int(math.floor(v.x / _VS_CELL)), int(math.floor(v.y / _VS_CELL)))].append((idx, v.x, v.y))
        if any(math.hypot(v.x - cx, v.y - cy) < cs / 2 + 0.05 for cx, cy, cs in pad_cover):
            pad_covered_vias.add(idx)

    _seg_vias_memo = {}

    def _seg_supported_via_idxs(sg):
        sid = id(sg)
        res = _seg_vias_memo.get(sid)
        if res is not None:
            return res
        if not _nv_list:
            _seg_vias_memo[sid] = ()
            return ()
        hits = None
        for ex, ey in ((sg.start_x, sg.start_y), (sg.end_x, sg.end_y)):
            gx0 = int(math.floor((ex - 0.05) / _VS_CELL))
            gx1 = int(math.floor((ex + 0.05) / _VS_CELL))
            gy0 = int(math.floor((ey - 0.05) / _VS_CELL))
            gy1 = int(math.floor((ey + 0.05) / _VS_CELL))
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for vi, vx, vy in _vs_grid.get((gx, gy), ()):
                        if abs(vx - ex) < 0.05 and abs(vy - ey) < 0.05 and math.hypot(vx - ex, vy - ey) < 0.05:
                            if hits is None:
                                hits = set()
                            hits.add(vi)
        res = tuple(hits) if hits else ()
        _seg_vias_memo[sid] = res
        return res

    def _can_drop_via(idx):
        v = _nv_list[idx]
        if _locked(v):
            return False
        if droppable_via_ids is None:
            return False
        return id(v) in droppable_via_ids

    # Precompute pad metadata + spatial grid ONCE for anchor checks, _creates_narrow_pad_joint, and _strands_any_branch.
    _net_layers_all = list({sg.layer for sg in net_segs})
    _pmeta_all = []
    _pgrid_all = defaultdict(list)
    _PGRID_CELL = 2.0
    _web_pads_by_layer = defaultdict(list)
    for p in (net_pads or ()):
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        bx0, by0, bx1, by1 = _pad_copper_bbox(p)
        pl = frozenset(_pnc_expand_pl(list(getattr(p, 'layers', None) or ()), _net_layers_all))
        if pl:
            ent = (p, bx0, by0, bx1, by1, pl)
            _pmeta_all.append(ent)
            for _gx in range(int(math.floor(bx0 / _PGRID_CELL)), int(math.floor(bx1 / _PGRID_CELL)) + 1):
                for _gy in range(int(math.floor(by0 / _PGRID_CELL)), int(math.floor(by1 / _PGRID_CELL)) + 1):
                    _pgrid_all[(_gx, _gy)].append(ent)
        if (web_floor > 0.0
                and getattr(p, 'shape', None) in ('rect', 'roundrect', 'oval', 'circle')
                and p.size_x and p.size_y):
            _raw_pl = list(getattr(p, 'layers', None) or ())
            _wc = any('*' in L for L in _raw_pl)
            for _L in _net_layers_all:
                if _wc or _L in _raw_pl:
                    _web_pads_by_layer[_L].append((p, bx0, by0, bx1, by1))

    _pad_anch_memo = {}

    def _is_pad_anchored(x, y, layer, width):
        ak = (x, y, layer, width)
        res = _pad_anch_memo.get(ak)
        if res is not None:
            return res
        r = (width or 0.0) * 0.5
        _m = (r if r > _PNC_TOL else _PNC_TOL) + 1e-4
        ans = False
        if len(_pmeta_all) <= 16:
            for p, bx0, by0, bx1, by1, pl in _pmeta_all:
                if layer in pl and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                    if endpoint_reaches_pad(x, y, r, (layer,), p):
                        ans = True
                        break
        else:
            gx0 = int(math.floor((x - _m) / _PGRID_CELL))
            gx1 = int(math.floor((x + _m) / _PGRID_CELL))
            gy0 = int(math.floor((y - _m) / _PGRID_CELL))
            gy1 = int(math.floor((y + _m) / _PGRID_CELL))
            seen_p = set()
            for gx in range(gx0, gx1 + 1):
                for gy in range(gy0, gy1 + 1):
                    for p, bx0, by0, bx1, by1, pl in _pgrid_all.get((gx, gy), ()):
                        pid = id(p)
                        if pid in seen_p:
                            continue
                        seen_p.add(pid)
                        if layer in pl and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                            if endpoint_reaches_pad(x, y, r, (layer,), p):
                                ans = True
                                break
                    if ans:
                        break
                if ans:
                    break
        _pad_anch_memo[ak] = ans
        return ans

    _VGRID_CELL = 2.0
    _vgrid_all = defaultdict(list)
    for _ve in _via_meta_all:
        _vgrid_all[(int(math.floor(_ve[2] / _VGRID_CELL)), int(math.floor(_ve[3] / _VGRID_CELL)))].append(_ve)

    def _is_via_anchored(x, y, layer, width, active_via_set):
        if not active_via_set:
            return False
        r = (width or 0.0) * 0.5
        _m = (r if r > _PNC_TOL else _PNC_TOL) + 1e-4
        if len(_via_meta_all) <= 16:
            for vi, v, vx, vy, vr in _via_meta_all:
                if vi not in active_via_set:
                    continue
                rv = vr + _m
                if abs(x - vx) <= rv and abs(y - vy) <= rv:
                    if endpoint_reaches_via(x, y, r, v, (layer,)):
                        return True
            return False
        mv = _vmax_r_all + _m
        gx0 = int(math.floor((x - mv) / _VGRID_CELL))
        gx1 = int(math.floor((x + mv) / _VGRID_CELL))
        gy0 = int(math.floor((y - mv) / _VGRID_CELL))
        gy1 = int(math.floor((y + mv) / _VGRID_CELL))
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for vi, v, vx, vy, vr in _vgrid_all.get((gx, gy), ()):
                    if vi not in active_via_set:
                        continue
                    rv = vr + _m
                    if abs(x - vx) <= rv and abs(y - vy) <= rv:
                        if endpoint_reaches_via(x, y, r, v, (layer,)):
                            return True
        return False

    # Incremental state over `cur`:
    # - via_sup_cnt[vi]: number of segments in `cur` supporting via `vi`
    # - ep_segs[(layer, rk3)]: list of (seg, x, y, width, is_graphic)
    # - ng_deg[(layer, rk3)]: non-graphic segment endpoint degree (for narrow-pad-joint)
    # - cur_dangles[layer][key]: (x, y, width, is_graphic, id(seg)) for current degree-1 unanchored dangles
    # - cur_seg_grid[(layer, gx, gy)]: list of segments in `cur` overlapping cell (for spatial neighbor queries)
    _SGRID_CELL = 2.0
    cur = list(net_segs)
    active_vias = set(range(len(_nv_list)))
    via_sup_cnt = [0] * len(_nv_list)
    ep_segs = defaultdict(list)
    ng_deg = defaultdict(int)
    cur_seg_grid = defaultdict(list)
    cur_seg_cells = {}
    cur_dangles = defaultdict(dict)
    _cur_max_hw = max(((sg.width or 0.0) * 0.5 for sg in cur), default=0.0)

    def _rebuild_cur_state():
        nonlocal cur_supported, _cur_max_hw
        for vi in range(len(via_sup_cnt)):
            via_sup_cnt[vi] = 0
        ep_segs.clear()
        ng_deg.clear()
        cur_seg_grid.clear()
        cur_seg_cells.clear()
        cur_dangles.clear()
        _mhw = 0.0
        for sg in cur:
            hw = (sg.width or 0.0) * 0.5
            if hw > _mhw:
                _mhw = hw
            for vi in _seg_supported_via_idxs(sg):
                via_sup_cnt[vi] += 1
            is_g = getattr(sg, 'graphic', False)
            for ex, ey in ((sg.start_x, sg.start_y), (sg.end_x, sg.end_y)):
                k = (sg.layer, _rk3(ex, ey))
                ep_segs[k].append((sg, ex, ey, sg.width, is_g))
                if not is_g:
                    ng_deg[k] += 1
            sx0 = (sg.start_x if sg.start_x < sg.end_x else sg.end_x) - hw
            sx1 = (sg.end_x if sg.start_x < sg.end_x else sg.start_x) + hw
            sy0 = (sg.start_y if sg.start_y < sg.end_y else sg.end_y) - hw
            sy1 = (sg.end_y if sg.start_y < sg.end_y else sg.start_y) + hw
            cells = []
            for gx in range(int(math.floor(sx0 / _SGRID_CELL)), int(math.floor(sx1 / _SGRID_CELL)) + 1):
                for gy in range(int(math.floor(sy0 / _SGRID_CELL)), int(math.floor(sy1 / _SGRID_CELL)) + 1):
                    ck = (sg.layer, gx, gy)
                    cur_seg_grid[ck].append(sg)
                    cells.append(ck)
            cur_seg_cells[id(sg)] = cells
        _cur_max_hw = _mhw
        cur_supported = {vi for vi in active_vias if vi in pad_covered_vias or via_sup_cnt[vi] > 0}
        for k, hits in ep_segs.items():
            if len(hits) != 1:
                continue
            sg, ex, ey, sw, is_g = hits[0]
            if not _is_pad_anchored(ex, ey, k[0], sw) and not _is_via_anchored(ex, ey, k[0], sw, active_vias):
                cur_dangles[k[0]][k] = (ex, ey, sw, is_g, id(sg))

    cur_supported = set()
    _rebuild_cur_state()

    def _trial_lost_vias(drop_segs, add_segs):
        if not _nv_list:
            return set()
        delta = {}
        for sg in drop_segs:
            for vi in _seg_supported_via_idxs(sg):
                delta[vi] = delta.get(vi, 0) - 1
        if not delta:
            return set()
        for sg in add_segs:
            for vi in _seg_supported_via_idxs(sg):
                if vi in delta:
                    delta[vi] += 1
        lost = set()
        for vi, dv in delta.items():
            if dv < 0 and vi in cur_supported and vi not in pad_covered_vias:
                if via_sup_cnt[vi] + dv <= 0:
                    lost.add(vi)
        return lost

    def _trial_creates_new_soft_joint(drop_segs, add_segs, lost_vias, new_active_vias):
        """O(1) incremental equivalent of `bool(_soft_joint_pairs(trial, trial_vias, net_pads) - base_soft)`."""
        drop_ids = {id(sg) for sg in drop_segs}
        changed_keys = set()
        add_by_key = defaultdict(list)
        for sg in drop_segs:
            changed_keys.add((sg.layer, _rk3(sg.start_x, sg.start_y)))
            changed_keys.add((sg.layer, _rk3(sg.end_x, sg.end_y)))
        for sg in add_segs:
            is_g = getattr(sg, 'graphic', False)
            for ex, ey in ((sg.start_x, sg.start_y), (sg.end_x, sg.end_y)):
                k = (sg.layer, _rk3(ex, ey))
                changed_keys.add(k)
                add_by_key[k].append((sg, ex, ey, sg.width, is_g))

        newly_exposed = defaultdict(dict)  # layer -> {key: (x, y, w, is_g, oid)}
        for k in changed_keys:
            rem = [h for h in ep_segs.get(k, ()) if id(h[0]) not in drop_ids]
            if k in add_by_key:
                rem.extend(add_by_key[k])
            if len(rem) == 1:
                sg, ex, ey, sw, is_g = rem[0]
                if not _is_pad_anchored(ex, ey, k[0], sw) and not _is_via_anchored(ex, ey, k[0], sw, new_active_vias):
                    newly_exposed[k[0]][k] = (ex, ey, sw, is_g, id(sg))

        if lost_vias:
            # Any existing degree-1 endpoint previously anchored by a lost via may now be exposed.
            for vi in lost_vias:
                _, v, vx, vy, vr = _via_meta_all[vi]
                reach = vr + _cur_max_hw + _PNC_TOL + 0.05
                # Inspect segments near the lost via via cur_seg_grid
                seen_k = set()
                for lyr in _net_layers_all:
                    gx0 = int(math.floor((vx - reach) / _SGRID_CELL))
                    gx1 = int(math.floor((vx + reach) / _SGRID_CELL))
                    gy0 = int(math.floor((vy - reach) / _SGRID_CELL))
                    gy1 = int(math.floor((vy + reach) / _SGRID_CELL))
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            for sg in cur_seg_grid.get((lyr, gx, gy), ()):
                                if id(sg) in drop_ids:
                                    continue
                                for ex, ey in ((sg.start_x, sg.start_y), (sg.end_x, sg.end_y)):
                                    k = (lyr, _rk3(ex, ey))
                                    if k in changed_keys or k in seen_k:
                                        continue
                                    seen_k.add(k)
                                    hits = ep_segs.get(k)
                                    if hits and len(hits) == 1 and k not in cur_dangles.get(lyr, ()):
                                        _s0, _x0, _y0, _w0, _g0 = hits[0]
                                        if not _is_pad_anchored(_x0, _y0, lyr, _w0) and not _is_via_anchored(_x0, _y0, lyr, _w0, new_active_vias):
                                            newly_exposed[lyr][k] = (_x0, _y0, _w0, _g0, id(_s0))

        if not newly_exposed:
            return False

        for lyr, new_map in newly_exposed.items():
            surv_map = cur_dangles.get(lyr)
            new_items = list(new_map.items())
            # 1) Compare new vs new
            for i in range(len(new_items)):
                ki, (xi, yi, wi, gi, oi) = new_items[i]
                for j in range(i + 1, len(new_items)):
                    kj, (xj, yj, wj, gj, oj) = new_items[j]
                    if oi == oj or (gi and gj):
                        continue
                    cap = (wi + wj) * 0.5 - 1e-6
                    if abs(xi - xj) < cap and abs(yi - yj) < cap:
                        gap = math.hypot(xi - xj, yi - yj)
                        if _PNC_SJ_MIN_GAP < gap < cap and frozenset((ki, kj)) not in base_soft:
                            return True
            # 2) Compare new vs surviving existing dangles on lyr
            if surv_map:
                for ki, (xi, yi, wi, gi, oi) in new_items:
                    for kj, (xj, yj, wj, gj, oj) in surv_map.items():
                        if kj in changed_keys:
                            continue
                        if oi == oj or (gi and gj):
                            continue
                        cap = (wi + wj) * 0.5 - 1e-6
                        if abs(xi - xj) < cap and abs(yi - yj) < cap:
                            gap = math.hypot(xi - xj, yi - yj)
                            if _PNC_SJ_MIN_GAP < gap < cap and frozenset((ki, kj)) not in base_soft:
                                return True
        return False

    def _apply_cur_state_delta(drop_segs, add_segs, lost_vias, new_active_vias):
        nonlocal cur_supported, _cur_max_hw
        drop_ids = {id(sg) for sg in drop_segs}
        changed_keys = set()
        for sg in drop_segs:
            for vi in _seg_supported_via_idxs(sg):
                via_sup_cnt[vi] -= 1
            is_g = getattr(sg, 'graphic', False)
            for ex, ey in ((sg.start_x, sg.start_y), (sg.end_x, sg.end_y)):
                k = (sg.layer, _rk3(ex, ey))
                changed_keys.add(k)
                if not is_g:
                    ng_deg[k] -= 1
            for ck in cur_seg_cells.pop(id(sg), ()):
                bkt = cur_seg_grid.get(ck)
                if bkt:
                    cur_seg_grid[ck] = [x for x in bkt if id(x) != id(sg)]
        for sg in add_segs:
            hw = (sg.width or 0.0) * 0.5
            if hw > _cur_max_hw:
                _cur_max_hw = hw
            for vi in _seg_supported_via_idxs(sg):
                via_sup_cnt[vi] += 1
            is_g = getattr(sg, 'graphic', False)
            for ex, ey in ((sg.start_x, sg.start_y), (sg.end_x, sg.end_y)):
                k = (sg.layer, _rk3(ex, ey))
                changed_keys.add(k)
                ep_segs[k].append((sg, ex, ey, sg.width, is_g))
                if not is_g:
                    ng_deg[k] += 1
            sx0 = (sg.start_x if sg.start_x < sg.end_x else sg.end_x) - hw
            sx1 = (sg.end_x if sg.start_x < sg.end_x else sg.start_x) + hw
            sy0 = (sg.start_y if sg.start_y < sg.end_y else sg.end_y) - hw
            sy1 = (sg.end_y if sg.start_y < sg.end_y else sg.start_y) + hw
            cells = []
            for gx in range(int(math.floor(sx0 / _SGRID_CELL)), int(math.floor(sx1 / _SGRID_CELL)) + 1):
                for gy in range(int(math.floor(sy0 / _SGRID_CELL)), int(math.floor(sy1 / _SGRID_CELL)) + 1):
                    ck = (sg.layer, gx, gy)
                    cur_seg_grid[ck].append(sg)
                    cells.append(ck)
            cur_seg_cells[id(sg)] = cells
        for k in changed_keys:
            rem = [h for h in ep_segs.get(k, ()) if id(h[0]) not in drop_ids]
            if rem:
                ep_segs[k] = rem
            else:
                ep_segs.pop(k, None)
            lyr = k[0]
            if len(rem) == 1:
                sg, ex, ey, sw, is_g = rem[0]
                if not _is_pad_anchored(ex, ey, lyr, sw) and not _is_via_anchored(ex, ey, lyr, sw, new_active_vias):
                    cur_dangles[lyr][k] = (ex, ey, sw, is_g, id(sg))
                else:
                    cur_dangles[lyr].pop(k, None)
            else:
                cur_dangles[lyr].pop(k, None)
        if lost_vias:
            cur_supported = cur_supported - lost_vias
            # Re-check any degree-1 endpoints near lost vias so cur_dangles stays exact
            for vi in lost_vias:
                _, v, vx, vy, vr = _via_meta_all[vi]
                reach = vr + _cur_max_hw + _PNC_TOL + 0.05
                for lyr in _net_layers_all:
                    gx0 = int(math.floor((vx - reach) / _SGRID_CELL))
                    gx1 = int(math.floor((vx + reach) / _SGRID_CELL))
                    gy0 = int(math.floor((vy - reach) / _SGRID_CELL))
                    gy1 = int(math.floor((vy + reach) / _SGRID_CELL))
                    for gx in range(gx0, gx1 + 1):
                        for gy in range(gy0, gy1 + 1):
                            for sg in cur_seg_grid.get((lyr, gx, gy), ()):
                                for ex, ey in ((sg.start_x, sg.start_y), (sg.end_x, sg.end_y)):
                                    k = (lyr, _rk3(ex, ey))
                                    hits = ep_segs.get(k)
                                    if hits and len(hits) == 1 and k not in cur_dangles[lyr]:
                                        _s0, _x0, _y0, _w0, _g0 = hits[0]
                                        if not _is_pad_anchored(_x0, _y0, lyr, _w0) and not _is_via_anchored(_x0, _y0, lyr, _w0, new_active_vias):
                                            cur_dangles[lyr][k] = (_x0, _y0, _w0, _g0, id(_s0))

    def _creates_narrow_pad_joint(cur_segs, trial_segs, dropped_pcs, drop_orig_segs=(), added_pcs=()):
        if web_floor <= 0.0 or not net_pads or not dropped_pcs:
            return False
        from types import SimpleNamespace
        from routing_utils import _to_pad_frame
        e = web_floor / 2.0
        # Compute degree deltas only at modified endpoints using incremental ng_deg
        drop_ids = {id(sg) for sg in drop_orig_segs}
        deg_delta = defaultdict(int)
        for sg in drop_orig_segs:
            if not getattr(sg, 'graphic', False):
                deg_delta[(sg.layer, _rk3(sg.start_x, sg.start_y))] -= 1
                deg_delta[(sg.layer, _rk3(sg.end_x, sg.end_y))] -= 1
        for sg in added_pcs:
            if not getattr(sg, 'graphic', False):
                deg_delta[(sg.layer, _rk3(sg.start_x, sg.start_y))] += 1
                deg_delta[(sg.layer, _rk3(sg.end_x, sg.end_y))] += 1

        # Spatial query: only segments within TERMINAL_WEB_RADIUS of dropped_pcs can trigger!
        cand_segs = []
        seen_s = set()
        for dp in dropped_pcs:
            lyr = dp.layer
            if not _web_pads_by_layer.get(lyr):
                continue
            dx0 = (dp.start_x if dp.start_x < dp.end_x else dp.end_x) - TERMINAL_WEB_RADIUS
            dx1 = (dp.end_x if dp.start_x < dp.end_x else dp.start_x) + TERMINAL_WEB_RADIUS
            dy0 = (dp.start_y if dp.start_y < dp.end_y else dp.end_y) - TERMINAL_WEB_RADIUS
            dy1 = (dp.end_y if dp.start_y < dp.end_y else dp.start_y) + TERMINAL_WEB_RADIUS
            for gx in range(int(math.floor(dx0 / _SGRID_CELL)), int(math.floor(dx1 / _SGRID_CELL)) + 1):
                for gy in range(int(math.floor(dy0 / _SGRID_CELL)), int(math.floor(dy1 / _SGRID_CELL)) + 1):
                    for ts in cur_seg_grid.get((lyr, gx, gy), ()):
                        tid = id(ts)
                        if tid in drop_ids or tid in seen_s or getattr(ts, 'graphic', False):
                            continue
                        seen_s.add(tid)
                        cand_segs.append(ts)
        for ts in added_pcs:
            if not getattr(ts, 'graphic', False) and _web_pads_by_layer.get(ts.layer):
                cand_segs.append(ts)

        if not cand_segs:
            return False
        cur_view = None
        trial_view = None
        checked = set()
        for ts in cand_segs:
            r = (ts.width or 0.0) / 2.0
            if r < e - 1e-9:
                continue
            lyr = ts.layer
            wpads = _web_pads_by_layer.get(lyr)
            if not wpads:
                continue
            for (ex, ey, nx, ny) in (
                (ts.start_x, ts.start_y, ts.end_x, ts.end_y),
                (ts.end_x, ts.end_y, ts.start_x, ts.start_y),
            ):
                k = (lyr, _rk3(ex, ey))
                if ng_deg.get(k, 0) + deg_delta.get(k, 0) != 1 or k in checked:
                    continue
                if not any(
                    dp.layer == lyr
                    and point_to_segment_distance(
                        ex, ey, dp.start_x, dp.start_y, dp.end_x, dp.end_y)
                    < TERMINAL_WEB_RADIUS
                    for dp in dropped_pcs
                ):
                    continue
                checked.add(k)
                target = None
                for pad, bx0, by0, bx1, by1 in wpads:
                    if bx0 - r <= ex <= bx1 + r and by0 - r <= ey <= by1 + r:
                        if point_to_pad_distance(ex, ey, pad) < r - 1e-6:
                            target = pad
                            break
                if target is None:
                    continue
                elx, ely = _to_pad_frame(ex, ey, target)
                nlx, nly = _to_pad_frame(nx, ny, target)
                if _is_round_pad(target):
                    is_neck, _ = circular_pad_web_shortfall(
                        elx, ely, target.size_x / 2.0, r, e)
                else:
                    is_neck, _ = terminal_pad_web_shortfall(
                        nlx, nly, elx, ely, target.size_x / 2.0, target.size_y / 2.0,
                        r, e)
                if not is_neck:
                    continue
                if trial_view is None:
                    trial_view = SimpleNamespace(
                        segments=trial_segs, pads_by_net={net_id: net_pads})
                    cur_view = SimpleNamespace(
                        segments=cur_segs, pads_by_net={net_id: net_pads})
                if (terminal_web_neck_exact(trial_view, net_id, lyr, ex, ey, web_floor) is not False
                        and terminal_web_neck_exact(cur_view, net_id, lyr, ex, ey, web_floor) is False):
                    return True
        return False

    def _strands_any_branch(cur_segs, trial_segs, dropped_list, drop_orig_segs=(), added_pcs=()):
        """Return True if dropping dropped_list physically isolates any kept
        same-layer segment that previously touched dropped_list (Codex R3 #5)."""
        if not dropped_list:
            return False
        drop_ids = {id(sg) for sg in drop_orig_segs}
        add_by_l = defaultdict(list)
        for _ap in added_pcs:
            add_by_l[_ap.layer].append(_ap)

        def _query_kept_near(lyr, x0, y0, x1, y1, rad):
            pad_r = rad + _cur_max_hw + tol
            qx0, qx1 = x0 - pad_r, x1 + pad_r
            qy0, qy1 = y0 - pad_r, y1 + pad_r
            seen = set()
            out = []
            for gx in range(int(math.floor(qx0 / _SGRID_CELL)), int(math.floor(qx1 / _SGRID_CELL)) + 1):
                for gy in range(int(math.floor(qy0 / _SGRID_CELL)), int(math.floor(qy1 / _SGRID_CELL)) + 1):
                    for sg in cur_seg_grid.get((lyr, gx, gy), ()):
                        sid = id(sg)
                        if sid not in drop_ids and sid not in seen:
                            seen.add(sid)
                            out.append(sg)
            for _ap in add_by_l.get(lyr, ()):
                sid = id(_ap)
                if sid not in seen:
                    seen.add(sid)
                    out.append(_ap)
            return out

        from connectivity import endpoint_reaches_pad as _erp_sab
        for ds in dropped_list:
            dw = (ds.width or 0.0) / 2.0
            lyr = ds.layer
            dx0 = ds.start_x if ds.start_x < ds.end_x else ds.end_x
            dx1 = ds.end_x if ds.start_x < ds.end_x else ds.start_x
            dy0 = ds.start_y if ds.start_y < ds.end_y else ds.end_y
            dy1 = ds.end_y if ds.start_y < ds.end_y else ds.start_y
            for ks in _query_kept_near(lyr, dx0, dy0, dx1, dy1, dw):
                kw = (ks.width or 0.0) / 2.0
                if _seg_seg_min_dist(ks.start_x, ks.start_y, ks.end_x, ks.end_y,
                                     ds.start_x, ds.start_y, ds.end_x, ds.end_y) <= kw + dw + tol:
                    still_linked = False
                    kx0 = ks.start_x if ks.start_x < ks.end_x else ks.end_x
                    kx1 = ks.end_x if ks.start_x < ks.end_x else ks.start_x
                    ky0 = ks.start_y if ks.start_y < ks.end_y else ks.end_y
                    ky1 = ks.end_y if ks.start_y < ks.end_y else ks.start_y
                    for osg in _query_kept_near(lyr, kx0, ky0, kx1, ky1, kw):
                        if osg is ks:
                            continue
                        ow = (osg.width or 0.0) / 2.0
                        if _seg_seg_min_dist(ks.start_x, ks.start_y, ks.end_x, ks.end_y,
                                             osg.start_x, osg.start_y, osg.end_x, osg.end_y) <= kw + ow - 1e-4:
                            still_linked = True
                            break
                    if not still_linked and _via_meta_all:
                        _vr_q = _vmax_r_all + kw + tol
                        for gx in range(int(math.floor((kx0 - _vr_q) / _VGRID_CELL)), int(math.floor((kx1 + _vr_q) / _VGRID_CELL)) + 1):
                            for gy in range(int(math.floor((ky0 - _vr_q) / _VGRID_CELL)), int(math.floor((ky1 + _vr_q) / _VGRID_CELL)) + 1):
                                for _vi, _v, _vx, _vy, _vr in _vgrid_all.get((gx, gy), ()):
                                    if _pt_seg_dist(_vx, _vy, ks.start_x, ks.start_y, ks.end_x, ks.end_y) <= _vr + kw + tol:
                                        still_linked = True
                                        break
                                if still_linked:
                                    break
                            if still_linked:
                                break
                    if not still_linked and _pmeta_all:
                        _pm = kw + tol + 1e-4
                        for ex, ey in ((ks.start_x, ks.start_y), (ks.end_x, ks.end_y)):
                            gx0 = int(math.floor((ex - _pm) / _PGRID_CELL))
                            gx1 = int(math.floor((ex + _pm) / _PGRID_CELL))
                            gy0 = int(math.floor((ey - _pm) / _PGRID_CELL))
                            gy1 = int(math.floor((ey + _pm) / _PGRID_CELL))
                            for gx in range(gx0, gx1 + 1):
                                for gy in range(gy0, gy1 + 1):
                                    for _p, bx0, by0, bx1, by1, pl in _pgrid_all.get((gx, gy), ()):
                                        if lyr in pl and bx0 - _pm <= ex <= bx1 + _pm and by0 - _pm <= ey <= by1 + _pm:
                                            if _erp_sab(ex, ey, kw + tol, (lyr,), _p, unflashed_hole_only=True):
                                                still_linked = True
                                                break
                                    if still_linked:
                                        break
                                if still_linked:
                                    break
                            if still_linked:
                                break
                    if not still_linked:
                        return True
        return False

    safe_removed = []
    safe_added = []
    safe_dropped_vias = []

    def _action_sort_key(act):
        _kind, _orig, _kp, dropped_pcs = act
        any_g = any(grazes(p) for p in dropped_pcs)
        drop_len = sum(math.hypot(p.end_x - p.start_x, p.end_y - p.start_y) for p in dropped_pcs)
        return (not any_g, -drop_len)

    sorted_actions = sorted(actions, key=_action_sort_key)
    # 1-shot batch fast path (R3-3): when Kruskal found >= 2 removable whole
    # segments, try dropping all unlocked non-via-losing ones in ONE oracle call
    # instead of N full check_net_connectivity calls. Falls back verbatim to
    # per-action validation if any guard rejects the batch.
    _batch_acts = [
        act for act in sorted_actions
        if act[0] == 'remove'
        and not (_locked(act[1]) or (protected_ids and id(act[1]) in protected_ids))
    ]
    _batch_committed_ids = set()
    if len(_batch_acts) >= 2:
        _b_drop_segs = [act[1] for act in _batch_acts]
        _b_drop_ids = {id(sg) for sg in _b_drop_segs}
        if not _trial_lost_vias(_b_drop_segs, ()):
            _b_trial = [x for x in cur if id(x) not in _b_drop_ids]
            _b_vias = [_nv_list[idx] for idx in sorted(active_vias)]
            _bt = check_net_connectivity(net_id, _b_trial, _b_vias, net_pads,
                                         unflashed_hole_only=True)
            if (_bt.get('connected')
                    and (_bt.get('num_components') or 1) <= base_comps
                    and len(_bt.get('disconnected_pads') or []) <= base_disc
                    and not (_soft_joint_pairs(_b_trial, _b_vias, net_pads) - base_soft)
                    and not _creates_narrow_pad_joint(
                        cur, _b_trial, _b_drop_segs, drop_orig_segs=_b_drop_segs)
                    and not _strands_any_branch(
                        cur, _b_trial, _b_drop_segs, drop_orig_segs=_b_drop_segs)):
                cur = _b_trial
                _rebuild_cur_state()
                for act in _batch_acts:
                    safe_removed.append(act[1])
                _batch_committed_ids = _b_drop_ids

    for kind, s, kp_pcs, dropped_pcs in sorted_actions:
        if id(s) in _batch_committed_ids:
            continue
        if _locked(s) or (protected_ids and id(s) in protected_ids):
            continue  # read-only/locked copper: a loop through it stays closed
        _add_pcs = () if kind == 'remove' else tuple(kp_pcs)
        if kind != 'remove':
            # Verify any displaced split piece (>1e-4 mm off original segment's centerline)
            # passes exact clearance before committing (Codex R2 #2).
            if exact_clears_fn is not None:
                _sdx = s.end_x - s.start_x
                _sdy = s.end_y - s.start_y
                _sL = math.hypot(_sdx, _sdy)
                _disp_fail = False
                for _kp in kp_pcs:
                    _d0 = (abs((_kp.start_x - s.start_x) * _sdy - (_kp.start_y - s.start_y) * _sdx) / _sL
                           if _sL > 1e-9 else 1e9)
                    _d1 = (abs((_kp.end_x - s.start_x) * _sdy - (_kp.end_y - s.start_y) * _sdx) / _sL
                           if _sL > 1e-9 else 1e9)
                    if max(_d0, _d1) > 1e-4:
                        if not exact_clears_fn(_kp.start_x, _kp.start_y, _kp.end_x, _kp.end_y,
                                               _kp.layer, _kp.net_id, _kp.width):
                            _disp_fail = True
                            break
                if _disp_fail:
                    continue
        # Check cheap O(1) via-support guard BEFORE expensive check_net_connectivity (R3-3)
        lost_vias = _trial_lost_vias((s,), _add_pcs)
        if lost_vias:
            if not all(_can_drop_via(vi) for vi in lost_vias):
                continue
            new_active_vias = active_vias - lost_vias
            trial_vias_list = [_nv_list[idx] for idx in sorted(new_active_vias)]
        else:
            new_active_vias = active_vias
            trial_vias_list = [_nv_list[idx] for idx in sorted(active_vias)]
        if kind == 'remove':
            trial = [x for x in cur if x is not s]
        else:
            trial = [x for x in cur if x is not s] + list(kp_pcs)
        t = check_net_connectivity(net_id, trial, trial_vias_list, net_pads,
                                   unflashed_hole_only=True)
        if not (t.get('connected') and (t.get('num_components') or 1) <= base_comps
                and len(t.get('disconnected_pads') or []) <= base_disc):
            continue
        if _trial_creates_new_soft_joint((s,), _add_pcs, lost_vias, new_active_vias):
            continue
        if _creates_narrow_pad_joint(cur, trial, dropped_pcs, drop_orig_segs=(s,), added_pcs=_add_pcs):
            continue
        if _strands_any_branch(cur, trial, dropped_pcs, drop_orig_segs=(s,), added_pcs=_add_pcs):
            continue
        cur = trial
        active_vias = new_active_vias
        _apply_cur_state_delta((s,), _add_pcs, lost_vias, new_active_vias)
        safe_removed.append(s)
        if kind == 'split':
            safe_added.extend(kp_pcs)
        for vi in sorted(lost_vias):
            safe_dropped_vias.append(_nv_list[vi])

    if added_out is not None and safe_added:
        added_out.extend(safe_added)
    if dropped_vias_out is not None and safe_dropped_vias:
        dropped_vias_out.extend(safe_dropped_vias)
    return cur, safe_removed


def prune_redundant_cycles(results, pcb_data: PCBData, scope_net_ids=None,
                           clearance: float = 0.1,
                           keep_input_copper: bool = False,
                           added_segments_out: Optional[List[Segment]] = None,
                           dropped_vias_out: Optional[List[Via]] = None,
                           net_clearances=None,
                           board_edge_clearance: Optional[float] = None,
                           config=None) -> Tuple[int, int, List[Segment]]:
    """Enforce the per-net TREE invariant: remove redundant cycle edges (the cycle
    analog of sweep_dead_ends).

    A multipoint net is routed as an MST (a tree on pads), but the incremental
    repair layer -- rip+restore and failed-edge retry -- re-adds obstacle-exempt
    same-net copper to reconnect pads WITHOUT enforcing acyclicity, so cycles
    accumulate (e.g. RAM_A9: 3 loops / 27 segments for a 3-pad net, with the short
    sitting on a loop edge). This breaks every cycle by dropping a redundant
    (non-bridge) segment, keeping all pads/vias connected, preferring to drop one
    that grazes foreign copper. Nets with a copper pour/zone are skipped (planes
    are meshes, not trees). Mirrors sweep_dead_ends' write-list sync; also drops
    removed routed copper from pcb_data so the later passes see the tree.

    Returns (segments_removed, nets_pruned, original_segments_to_remove)."""
    from collections import defaultdict
    from kicad_parser import pour_zones

    routed_seg_ids = set()
    routed_via_ids = set()
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_ids.add(id(s))
        for v in r.get('new_vias') or []:
            routed_via_ids.add(id(v))

    # Foreign copper (other nets' pads + vias), built once for the grazing test.
    copper = set(getattr(pcb_data.board_info, 'copper_layers', None) or [])
    foreign = []
    for fp in pcb_data.footprints.values():
        for p in fp.pads:
            rad = max(p.size_x, p.size_y) / 2.0
            if rad <= 0:
                continue
            if p.drill and p.drill > 0:
                layers = None
            else:
                pl = set(p.layers or [])
                on = frozenset(l for l in pl if l in copper)
                layers = None if any(l == '*.Cu' for l in pl) else (on or None)
            foreign.append((p.global_x, p.global_y, rad, p.net_id, layers))
    for v in pcb_data.vias:
        foreign.append((v.x, v.y, v.size / 2.0, v.net_id, None))

    # Spatial index over foreign copper (bucketed by centre cell) so the per-segment
    # grazing-order test in _prune_net_cycles is local, not O(all pads+vias).
    _FCELL = 1.0
    fmax_rad = max((it[2] for it in foreign), default=0.0)
    fgrid = defaultdict(list)
    for it in foreign:
        fgrid[(int(it[0] // _FCELL), int(it[1] // _FCELL))].append(it)

    zoned_nets = {z.net_id for z in pour_zones(getattr(pcb_data, 'zones', None))}
    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            if getattr(s, 'graphic', False):
                continue  # copper graphics are immutable input art (#337)
            segs_by_net[s.net_id].append(s)

    removed_routed_ids = set()
    original_to_remove = []
    added_all: List[Segment] = []
    dropped_vias_all: List[Via] = []
    nets_pruned = 0
    from check_connected import check_net_connectivity

    # Only allow splitting when replacements have a write-back channel (results
    # list or caller-provided added_segments_out), or for standalone in-memory
    # callers without results (results is empty and keep_input_copper is False).
    _has_write_target = any(r.get('new_segments') is not None for r in results)
    _allow_split = bool(_has_write_target or added_segments_out is not None or not results)
    from fix_kicad_drc_settings import connection_width_floor
    web_floor = connection_width_floor(pcb_data, shipped=True)
    _cyc_clr_eff = _resolve_descended_clearance(clearance, config)
    _cyc_nc = net_clearances if net_clearances is not None else (
        getattr(config, 'net_clearances', None) if config is not None else None
    )
    _cyc_bec = (float(board_edge_clearance)
                if board_edge_clearance is not None
                else float((getattr(config, 'board_edge_clearance', 0.0) if config is not None else 0.0)
                           or getattr(getattr(pcb_data, 'board_info', None), 'edge_clearance', 0.0)
                           or 0.0))
    _cyc_exact_clears = _make_exact_segment_clearance_checker(
        pcb_data, clearance=_cyc_clr_eff, net_clearances=_cyc_nc,
        board_edge_clearance=_cyc_bec, config=config)

    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    _cyc_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
      for net_id, net_segs in segs_by_net.items():
        if net_id in zoned_nets:  # planes / pours are meshes, not trees
            continue
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        net_vias = vias_by_net.get(net_id, [])
        _protected = ({id(s) for s in net_segs
                       if _locked(s)   # #1261: locked copper never pruned
                       or (keep_input_copper and id(s) not in routed_seg_ids)}
                      or None)
        if dropped_vias_out is not None and not keep_input_copper:
            _droppable_vias = {id(v) for v in net_vias if not _locked(v)}
        else:
            _droppable_vias = {id(v) for v in net_vias
                               if id(v) in routed_via_ids and not _locked(v)}
        net_added: List[Segment] = []
        net_dropped_vias: List[Via] = []
        _base_conn_box = []
        kept, removed = _prune_net_cycles(net_id, net_segs, net_vias,
                                          net_pads, fgrid, _FCELL, fmax_rad, clearance,
                                          protected_ids=_protected,
                                          droppable_via_ids=_droppable_vias,
                                          allow_split=_allow_split,
                                          added_out=net_added,
                                          dropped_vias_out=net_dropped_vias,
                                          web_floor=web_floor,
                                          exact_clears_fn=_cyc_exact_clears,
                                          base_conn_out=_base_conn_box)
        if not removed:
            continue
        if not net_added and not net_dropped_vias:
            # #319: never break a "loop" whose alternate path is only a soft joint.
            kept, removed = _restore_soft_joint_bridges(kept, removed, net_vias, net_pads)
            if not removed:
                continue
        # Safety: verify with the authoritative connectivity check that the
        # prune (including any freed vias) did not split the net or strand a pad.
        dropped_v_ids = {id(v) for v in net_dropped_vias}
        kept_vias = [v for v in net_vias if id(v) not in dropped_v_ids]
        before = (_base_conn_box[0] if _base_conn_box
                  else check_net_connectivity(net_id, net_segs, net_vias, net_pads,
                                              unflashed_hole_only=True))
        after = check_net_connectivity(net_id, kept, kept_vias, net_pads,
                                       unflashed_hole_only=True)
        if (before.get('connected') and not after.get('connected')) or \
           len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or \
           (after.get('num_components') or 1) > (before.get('num_components') or 1):
            continue  # revert: keep all of this net's copper
        nets_pruned += 1
        for s in removed:
            if id(s) in routed_seg_ids:
                removed_routed_ids.add(id(s))
            else:
                original_to_remove.append(s)
        added_all.extend(net_added)
        dropped_vias_all.extend(net_dropped_vias)
    finally:
        _exit_trust_foreign_caches(pcb_data, _cyc_trust_tok)

    if removed_routed_ids:
        for r in results:
            segs = r.get('new_segments')
            if segs:
                r['new_segments'] = [s for s in segs if id(s) not in removed_routed_ids]
    if added_all:
        _target = next((r for r in results if r.get('new_segments') is not None), None)
        if _target is not None:
            _target.setdefault('new_segments', []).extend(added_all)
        if added_segments_out is not None:
            added_segments_out.extend(added_all)
    dropped_via_ids_all = {id(v) for v in dropped_vias_all}
    if dropped_via_ids_all:
        for r in results:
            vs = r.get('new_vias')
            if vs:
                r['new_vias'] = [v for v in vs if id(v) not in dropped_via_ids_all]
        pcb_data.vias = [v for v in pcb_data.vias if id(v) not in dropped_via_ids_all]
        if dropped_vias_out is not None:
            dropped_vias_out.extend(dropped_vias_all)
    if removed_routed_ids or original_to_remove or added_all:
        orig_ids = {id(s) for s in original_to_remove}
        pcb_data.segments = [s for s in pcb_data.segments
                             if id(s) not in removed_routed_ids and id(s) not in orig_ids]
        pcb_data.segments.extend(added_all)
    if removed_routed_ids or original_to_remove or added_all or dropped_via_ids_all:
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if hasattr(pcb_data, '_foreign_via_arr_cache'):
            pcb_data._foreign_via_arr_cache = None
        bump_copper_epoch(pcb_data)

    return len(removed_routed_ids) + len(original_to_remove), nets_pruned, original_to_remove


def _pt_seg(px, py, x1, y1, x2, y2):
    vx, vy = x2 - x1, y2 - y1
    l2 = vx * vx + vy * vy
    if l2 <= 0.0:
        return math.hypot(px - x1, py - y1)
    t = ((px - x1) * vx + (py - y1) * vy) / l2
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return math.hypot(px - (x1 + t * vx), py - (y1 + t * vy))


def _seg_seg_min_dist(ax, ay, bx, by, cx, cy, dx, dy) -> float:
    """Minimum Euclidean distance between segments AB and CD (returns 0.0 on
    proper or collinear intersection)."""
    from geometry_utils import segments_intersect
    if segments_intersect(ax, ay, bx, by, cx, cy, dx, dy):
        return 0.0
    return min(_pt_seg(ax, ay, cx, cy, dx, dy), _pt_seg(bx, by, cx, cy, dx, dy),
               _pt_seg(cx, cy, ax, ay, bx, by), _pt_seg(dx, dy, ax, ay, bx, by))


def weld_redundant_grazing_detours(results, pcb_data: PCBData, scope_net_ids=None,
                                   clearance: float = 0.1,
                                   keep_input_copper: bool = False,
                                   net_clearances=None) -> Tuple[int, int, List[Segment]]:
    """Remove a redundant out-and-back DETOUR whose middle vertex nubs a foreign
    net, welding the two solidly-overlapping neighbour endpoints coincident so the
    connection also survives at the STRICT (coincidence) level (#441 picodvi DVI_CK).

    Pattern -- ``A --s1--> B --s2--> C`` on ONE net, where:
      * ``B`` is a vertex touched by ONLY ``s1`` and ``s2`` (no via/pad there),
      * ``s1``/``s2`` are ROUTED short jogs (a grid->float bridge, not a real run),
      * ``A`` and ``C`` are each anchored to the net's MAIN path (another same-net
        segment / via / pad),
      * ``A`` and ``C`` already OVERLAP in copper -- ``dist(A,C) < (wA+wC)/2`` -- so
        the pair is *physically connected already*; welding only FORMALISES that
        overlap, it never invents a new connection, and
      * ``s1`` or ``s2`` grazes FOREIGN copper below clearance (the reason to act).

    route_diff's hybrid leaves this when a terminal leg's A* near-end lands ~half a
    grid step off the coupled-middle end: ``_path_to_segments_vias`` bridges the gap
    with an out-and-back jog that pokes at the partner track.
    :func:`prune_grazing_segments` detects that graze but its strict connectivity
    gate (#322) refuses to drop the jog -- the surviving ``A~C`` overlap is
    non-coincident, so the strict graph sees the removal as a split -- and necking
    can't clear it (already at the fab floor). Here we instead WELD ``C`` onto ``A``
    (a ``< (wA+wC)/2`` move, i.e. entirely inside the copper the pair already
    shares), re-anchor ``C``'s main segment to ``A``, and delete ``s1``/``s2`` --
    but ONLY when the re-anchored segment still clears foreign copper and the net's
    connectivity is no worse. The join is coincident afterwards, so the strict gate
    is satisfied and the graze is gone. Widths/positions of unrelated copper are
    untouched, and a weld that can't provably clear foreign copper is skipped (the
    graze then ships honestly), so this cannot manufacture a new violation.

    Returns (detours_welded, nets_touched, original_segments_removed)."""
    from collections import defaultdict
    import numpy as np          # this module imports numpy per-function
    from single_ended_routing import _seg_foreign_pad_dist, _seg_foreign_via_dist, _scan_window
    from clearance_batch import _seg_foreign_seg_dist_batch
    from check_connected import check_net_connectivity

    routed_seg_ids = set()
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_ids.add(id(s))

    def _eff(nid):
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(nid, clearance))

    # Per-layer arrays of EVERY segment on the layer, so the seg-vs-seg sweep
    # below runs once in numpy instead of once per foreign segment in Python.
    # Measured on glasgow: the scalar loop drove 7,497,266 _seg_seg_min_dist
    # calls (886 ns each) and 29,989,064 _pt_seg calls -- 13.5 s of a route,
    # from 4,225 clears() calls each scanning ~1,775 segments.
    #
    # Rebuilt whenever this pass moves an endpoint. That is cheap (welds are
    # rare) and it is the honest guard: try_weld mutates coordinates IN PLACE,
    # and although those movers are always SAME-NET -- so the mask below
    # already excludes them for the net being welded -- they are foreign to
    # every LATER net, and a stale coordinate there would be a wrong
    # clearance verdict rather than a slow one.
    _fs_cache = {}

    def _foreign_arrays(layer):
        arr = _fs_cache.get(layer)
        if arr is None:
            sx, sy, ex, ey, wd, ef, nd = [], [], [], [], [], [], []
            for o in pcb_data.segments:
                if o.layer != layer:
                    continue
                sx.append(o.start_x); sy.append(o.start_y)
                ex.append(o.end_x); ey.append(o.end_y)
                wd.append(o.width); ef.append(_eff(o.net_id)); nd.append(o.net_id)
            arr = (np.asarray(sx, dtype=float), np.asarray(sy, dtype=float),
                   np.asarray(ex, dtype=float), np.asarray(ey, dtype=float),
                   np.asarray(wd, dtype=float), np.asarray(ef, dtype=float),
                   np.asarray(nd, dtype=np.int64),
                   [o for o in pcb_data.segments if o.layer == layer])
            _fs_cache[layer] = arr
        return arr

    def _pt_to_segs(px, py, ax, ay, bx, by):
        """One point to MANY segments (the vector twin of _pt_seg)."""
        vx = bx - ax
        vy = by - ay
        l2 = vx * vx + vy * vy
        safe = np.where(l2 > 0.0, l2, 1.0)
        t = ((px - ax) * vx + (py - ay) * vy) / safe
        np.clip(t, 0.0, 1.0, out=t)
        t = np.where(l2 > 0.0, t, 0.0)
        return np.hypot(px - (ax + t * vx), py - (ay + t * vy))

    def _pts_to_seg(pxs, pys, ax, ay, bx, by):
        """MANY points to one segment."""
        vx = bx - ax
        vy = by - ay
        l2 = vx * vx + vy * vy
        if l2 <= 0.0:
            return np.hypot(pxs - ax, pys - ay)
        t = ((pxs - ax) * vx + (pys - ay) * vy) / l2
        np.clip(t, 0.0, 1.0, out=t)
        return np.hypot(pxs - (ax + t * vx), pys - (ay + t * vy))

    # Width of the band around the verdict boundary that is re-judged with the
    # SCALAR kernel. numpy and math.hypot can disagree in the last ULP or two
    # (~1e-16 relative, i.e. ~1e-14 mm here), so 1e-9 mm is orders of magnitude
    # above the disagreement and orders below anything physical -- every
    # decision this pass makes stays bit-identical to the scalar loop, while
    # only a handful of borderline segments pay for it. Same nominate-then-
    # re-judge idiom the vectorized kernels in obstacle_map / check_drc use.
    _BAND = 1e-9

    _weld_win_base = _fast_scan_window_base(pcb_data, net_clearances)

    def clears(x0, y0, x1, y1, w, layer, nid):
        """True iff a segment at these coords clears ALL foreign copper by the
        pairwise clearance (same metric as prune_grazing_segments.grazes)."""
        eff = _eff(nid)
        thr = eff + w / 2.0 - 1e-4
        win = _weld_win_base + eff + w / 2.0
        if _seg_foreign_pad_dist(pcb_data, nid, x0, y0, x1, y1, layer,
                                 base_clearance=eff, net_clearances=net_clearances,
                                 window=win) < thr:
            return False
        # C3 (#bulk-profile): the foreign-SEGMENT term was a Python loop over
        # EVERY same-layer segment per call (O(scope x layer) -- the dominant
        # cost of this pass on dense boards). The batched kernel evaluates the
        # same exact geometry (segment-to-segment edge distance minus each
        # foreign net's class excess over the moving net's floor) in one
        # vectorized op; it also folds foreign VIAS in as degenerate segments,
        # so the separate via check above is redundant but kept for clarity.
        # Bit-for-bit identical verdict (verified: batch == single kernels).
        import numpy as _np
        sd = _seg_foreign_seg_dist_batch(
            pcb_data, [nid], _np.array([x0]), _np.array([y0]),
            _np.array([x1]), _np.array([y1]), layer,
            net_clearances=net_clearances, base_clearance=eff,
            window=win)[0]
        if sd < thr:
            return False
        ax, ay, bx, by, wd, ef, nd, objs = _foreign_arrays(layer)
        if len(nd) == 0:
            return True
        foreign = nd != nid
        if not foreign.any():
            return True
        fax, fay = ax[foreign], ay[foreign]
        fbx, fby = bx[foreign], by[foreign]
        fwd, fef = wd[foreign], ef[foreign]
        d = np.minimum(
            np.minimum(_pt_to_segs(x0, y0, fax, fay, fbx, fby),
                       _pt_to_segs(x1, y1, fax, fay, fbx, fby)),
            np.minimum(_pts_to_seg(fax, fay, x0, y0, x1, y1),
                       _pts_to_seg(fbx, fby, x0, y0, x1, y1)))
        req = np.maximum(eff, fef) - 1e-4
        margin = d - (w + fwd) / 2.0 - req
        if (margin < -_BAND).any():
            return False                      # unambiguously violating
        border = np.flatnonzero(margin < _BAND)
        if border.size:
            idx = np.flatnonzero(foreign)
            for bi in border:                 # re-judge with the SCALAR kernel
                o = objs[idx[bi]]
                dd = _seg_seg_min_dist(x0, y0, x1, y1,
                                       o.start_x, o.start_y, o.end_x, o.end_y)
                if dd - (w + o.width) / 2.0 < max(eff, _eff(o.net_id)) - 1e-4:
                    return False
        return True

    def _worse(before, after):
        return ((before.get('connected') and not after.get('connected')) or
                len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or
                (after.get('num_components') or 1) > (before.get('num_components') or 1))

    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    segs_by_net = defaultdict(list)
    _seen = set()
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            if id(s) in _seen:
                continue
            _seen.add(id(s))
            segs_by_net[s.net_id].append(s)

    def kk(x, y):
        return (round(x, 4), round(y, 4))

    welded = 0
    nets = set()
    original_to_remove = []
    removed_routed_ids = set()

    _weld_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
      for net_id, net_segs in segs_by_net.items():
        net_vias = vias_by_net.get(net_id, [])
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        via_pts = {kk(v.x, v.y) for v in net_vias}
        pad_pts = {kk(pd.global_x, pd.global_y) for pd in net_pads}
        touch = defaultdict(list)
        for s in net_segs:
            touch[kk(s.start_x, s.start_y)].append((s, 's'))
            touch[kk(s.end_x, s.end_y)].append((s, 'e'))
        before = None

        for Bxy, inc in list(touch.items()):
            if len(inc) != 2 or Bxy in via_pts or Bxy in pad_pts:
                continue
            (s1, e1), (s2, e2) = inc
            if s1 is s2 or s1.layer != s2.layer:
                continue
            if id(s1) not in routed_seg_ids or id(s2) not in routed_seg_ids:
                continue
            if id(s1) in removed_routed_ids or id(s2) in removed_routed_ids:
                continue
            Axy = kk(s1.end_x, s1.end_y) if e1 == 's' else kk(s1.start_x, s1.start_y)
            Cxy = kk(s2.end_x, s2.end_y) if e2 == 's' else kk(s2.start_x, s2.start_y)
            if Axy == Cxy:
                continue

            def anchored(xy, excl):
                if any(t[0] is not excl and t[0] not in (s1, s2) for t in touch.get(xy, [])):
                    return True
                return xy in via_pts or xy in pad_pts

            if not anchored(Axy, s1) or not anchored(Cxy, s2):
                continue
            wA, wC = s1.width, s2.width
            g = math.hypot(Axy[0] - Cxy[0], Axy[1] - Cxy[1])
            if g >= (wA + wC) / 2.0 - 1e-6:
                continue  # not already overlapping -> welding would INVENT a link; skip
            if not (not clears(s1.start_x, s1.start_y, s1.end_x, s1.end_y, s1.width, s1.layer, net_id)
                    or not clears(s2.start_x, s2.start_y, s2.end_x, s2.end_y, s2.width, s2.layer, net_id)):
                continue  # neither jog grazes foreign copper -> leave clean detours alone

            if before is None:
                before = check_net_connectivity(net_id, net_segs, net_vias, net_pads, [])

            def _revert_snap(snap_list):
                for (s, sx, sy, ex, ey) in snap_list:
                    s.start_x, s.start_y, s.end_x, s.end_y = sx, sy, ex, ey
                _fs_cache.clear()
                if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                    pcb_data._foreign_seg_arr_cache = None
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1

            def try_weld(keepxy, movexy):
                movers = [(s, end) for (s, end) in touch.get(movexy, []) if s is not s1 and s is not s2]
                if not movers or any(id(s) not in routed_seg_ids for (s, _) in movers):
                    return None  # nothing to move, or would mutate an ORIGINAL seg in place
                snap = [(s, s.start_x, s.start_y, s.end_x, s.end_y) for (s, _) in movers]
                kept_snap = False
                try:
                    for (s, end) in movers:
                        if end == 's':
                            s.start_x, s.start_y = keepxy
                        else:
                            s.end_x, s.end_y = keepxy
                    _fs_cache.clear()          # coordinates moved in place
                    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                        pcb_data._foreign_seg_arr_cache = None
                    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                    if all(clears(s.start_x, s.start_y, s.end_x, s.end_y, s.width, s.layer, net_id)
                           for (s, _) in movers):
                        kept_snap = True
                        return snap
                    return None
                finally:
                    if not kept_snap:
                        _revert_snap(snap)

            snap = try_weld(Axy, Cxy)              # weld C onto A (move C's main seg)
            if snap is None:
                snap = try_weld(Cxy, Axy)          # else weld A onto C
            if snap is None:
                continue
            trial = [s for s in net_segs if s is not s1 and s is not s2]
            weld_ok = False
            try:
                if not _worse(before, check_net_connectivity(net_id, trial, net_vias, net_pads, [])):
                    weld_ok = True
            finally:
                if not weld_ok:
                    _revert_snap(snap)
            if not weld_ok:
                continue
            # Commit this weld atomically so any exception on a later candidate/net
            # can never leave moved endpoints paired with unremoved s1/s2 or stale epoch.
            _rm_pair = {id(s1), id(s2)}
            for s in (s1, s2):
                if id(s) in routed_seg_ids:
                    removed_routed_ids.add(id(s))
                else:
                    original_to_remove.append(s)
            for r in results:
                rsegs = r.get('new_segments')
                if rsegs and any(id(x) in _rm_pair for x in rsegs):
                    r['new_segments'] = [x for x in rsegs if id(x) not in _rm_pair]
            pcb_data.segments = [x for x in pcb_data.segments if id(x) not in _rm_pair]
            net_segs[:] = [x for x in net_segs if id(x) not in _rm_pair]
            _fs_cache.clear()
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            bump_copper_epoch(pcb_data)
            before = None
            welded += 1
            nets.add(net_id)
    finally:
        _exit_trust_foreign_caches(pcb_data, _weld_trust_tok)

    return welded, len(nets), original_to_remove


def make_model_fill_anchor(pcb_data, net_id, fallback=None):
    """Fill-anchor for dead-end pruning backed by the (KiCad-parity)
    ZoneFillModel (#483 item 4): an endpoint is anchored iff real fill
    EXISTS there per the model. The old local-disc validator answered
    "fill COULD exist here" -- generous by design when the model was
    untrustworthy -- which kept stubs whose ends KiCad grades
    track_dangling (no actual fill under them). Model false-positives
    (~1%) only KEEP ends (safe); false-negatives (~0.1%) trim a stub the
    real pour anchors, which is harmless same-net copper next to the pour
    and still connectivity-gated. Falls back to `fallback` (or True) when
    no model is available."""
    try:
        from plane_fill_model import get_fill_models
        models = get_fill_models(pcb_data, net_id)
    except Exception:
        models = {}
    if not models:
        return fallback

    def _anchor(x, y, layer):
        ms = models.get(layer)
        if not ms:
            return fallback(x, y, layer) if fallback else False
        for m in ms:
            c = m.query_component(x, y, size=0.05)
            if c is not None and c > 0:
                return True
        return False
    return _anchor


def drop_orphan_restore_pieces(keep_segs, keep_vias, net_id, pcb_data,
                               eps=1e-3):
    """Connectivity-filter a partial-restore keep-set (the XTAL_O debris
    class): the collision filter drops restored pieces one by one and can
    orphan the survivors -- the dropped pieces were their only bridges to
    the trunk. Pad-less remnants then ship forever: the pads-only
    "connected" verdict never flags them, every cleanup's input-copper
    guard protects them, and KiCad demands a ratsnest link to the stranded
    cluster on every future run (quickfeather Net-(U6-XTAL_O), 2 fragments).

    A kept piece survives only if it reaches an ANCHOR -- a pad of the net,
    or net copper already on the board (not part of this restore) --
    transitively through other kept pieces. Contact tests are GENEROUS
    (cap reach + circumscribed pad circle): over-keeping is harmless (the
    oracle debris pass backstops), over-dropping would delete live copper.
    Mutates both lists in place; returns the number of orphans dropped."""
    import math as _m
    if not keep_segs and not keep_vias:
        return 0
    n_s = len(keep_segs)
    n_v = len(keep_vias)
    parent = list(range(n_s + n_v + 1))
    ANCHOR = n_s + n_v

    def _find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def _union(a, b):
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    def _d_pt_seg(px, py, s):
        dx, dy = s.end_x - s.start_x, s.end_y - s.start_y
        L2 = dx * dx + dy * dy
        t = max(0.0, min(1.0, ((px - s.start_x) * dx
                               + (py - s.start_y) * dy) / L2)) if L2 else 0.0
        return _m.hypot(px - (s.start_x + t * dx), py - (s.start_y + t * dy))

    def _seg_touch(a, b):
        if a.layer != b.layer:
            return False
        r = (a.width + b.width) / 2.0 + eps
        return (_d_pt_seg(a.start_x, a.start_y, b) < r
                or _d_pt_seg(a.end_x, a.end_y, b) < r
                or _d_pt_seg(b.start_x, b.start_y, a) < r
                or _d_pt_seg(b.end_x, b.end_y, a) < r)

    def _via_seg_touch(v, s):
        return _d_pt_seg(v.x, v.y, s) < v.size / 2.0 + s.width / 2.0 + eps

    def _via_via_touch(a, b):
        return _m.hypot(a.x - b.x, a.y - b.y) < (a.size + b.size) / 2.0 + eps

    # intra-keep-set edges
    for i in range(n_s):
        for j in range(i + 1, n_s):
            if _seg_touch(keep_segs[i], keep_segs[j]):
                _union(i, j)
        for j in range(n_v):
            if _via_seg_touch(keep_vias[j], keep_segs[i]):
                _union(i, n_s + j)
    for i in range(n_v):
        for j in range(i + 1, n_v):
            if _via_via_touch(keep_vias[i], keep_vias[j]):
                _union(n_s + i, n_s + j)

    # anchors: pads of the net (circumscribed circle, generous)...
    for p in pcb_data.pads_by_net.get(net_id, []):
        pr = max(p.size_x, p.size_y) / 2.0
        for i, s in enumerate(keep_segs):
            if _d_pt_seg(p.global_x, p.global_y, s) < pr + s.width / 2.0 + eps:
                _union(ANCHOR, i)
        for j, v in enumerate(keep_vias):
            if _m.hypot(p.global_x - v.x, p.global_y - v.y) \
                    < pr + v.size / 2.0 + eps:
                _union(ANCHOR, n_s + j)
    # ...and net copper already on the board (trunk not part of this restore)
    _keep_ids = {id(x) for x in keep_segs} | {id(x) for x in keep_vias}
    for s in pcb_data.segments:
        if s.net_id != net_id or id(s) in _keep_ids:
            continue
        for i, k in enumerate(keep_segs):
            if _seg_touch(s, k):
                _union(ANCHOR, i)
        for j, v in enumerate(keep_vias):
            if _via_seg_touch(v, s):
                _union(ANCHOR, n_s + j)
    for v in pcb_data.vias:
        if v.net_id != net_id or id(v) in _keep_ids:
            continue
        for i, k in enumerate(keep_segs):
            if _via_seg_touch(v, k):
                _union(ANCHOR, i)
        for j, kv in enumerate(keep_vias):
            if _via_via_touch(v, kv):
                _union(ANCHOR, n_s + j)

    root = _find(ANCHOR)
    ok_s = [s for i, s in enumerate(keep_segs) if _find(i) == root]
    ok_v = [v for j, v in enumerate(keep_vias) if _find(n_s + j) == root]
    dropped = (n_s - len(ok_s)) + (n_v - len(ok_v))
    if dropped:
        keep_segs[:] = ok_s
        keep_vias[:] = ok_v
    return dropped


# C3 (#bulk-profile): exactness-preserving fast foreign-PAD graze check.
#
# The graze passes (prune / octolinear re-bend / micro-shift) each sweep every
# candidate segment against the full-layer foreign-pad arrays via
# _seg_foreign_pad_dist -- the exact rounded-rect kernel. On dense boards that
# kernel's exact geometry dominates the pass (F.Cu: ~5.6s of microshift's 9.3s
# under cProfile). The exact geometry is only needed for pads that COULD be
# within threshold; a cheap conservative lower bound on the pad edge distance
# (point-to-segment distance from the pad CENTRE minus the pad's max half-
# extent, minus the per-pad clearance excess) skips the ~85-90% of near pads
# that provably cannot graze. The bound is a true lower bound on the ADJUSTED
# distance (centre-to-segment minus max-extent <= any point on the pad, and the
# excess is subtracted from both), so skipping a pad whose bound >= thr + excess
# is verdict-preserving: it cannot make the min drop below thr. The survivors
# are evaluated with the exact batch kernel (bit-for-bit identical to the single
# kernel -- verified), so the returned flag is EXACTLY the same as calling
# _seg_foreign_pad_dist once per segment. Gated by KICAD_GRAZE_PAD_PREFILTER
# (default ON; '0' restores the plain per-segment kernel for A/B testing).
_GRAZE_PAD_PREFILTER = None  # lazily resolved from env (module import order)


def _pad_grazes_fast(pcb_data, net_id, x1, y1, x2, y2, layer, w,
                     base_clearance=None, net_clearances=None, window=None):
    """True iff any FOREIGN pad's exact edge distance to the segment is below
    thr = base_clearance + w/2 - 1e-4 -- bit-for-bit the same verdict as calling
    _seg_foreign_pad_dist once per segment (see module note above)."""
    global _GRAZE_PAD_PREFILTER
    if _GRAZE_PAD_PREFILTER is None:
        import os as _os
        _GRAZE_PAD_PREFILTER = (_os.environ.get('KICAD_GRAZE_PAD_PREFILTER', '1')
                                .strip().lower() not in ('0', 'false', 'off', 'no'))
    if not _GRAZE_PAD_PREFILTER:
        from single_ended_routing import _seg_foreign_pad_dist, _scan_window
        eff = base_clearance if base_clearance is not None else 0.1
        thr = eff + w / 2.0 - 1e-4
        win = window if window is not None else _scan_window(pcb_data, eff + w / 2.0, net_clearances)
        return (_seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      base_clearance=base_clearance,
                                      net_clearances=net_clearances,
                                      window=win) < thr)
    import numpy as np
    from single_ended_routing import (_foreign_pad_arrays, _custom_pad_seg_min_dist,
                                      _scan_window, _seg_foreign_pad_min_dist as _rs_pad_min_dist)
    from clearance_batch import _seg_foreign_pad_dist_batch
    eff = base_clearance if base_clearance is not None else 0.1
    thr = eff + w / 2.0 - 1e-4
    if window is None:
        window = _scan_window(pcb_data, eff + w / 2.0, net_clearances)
    nids, cx, cy, hx, hy, crr_, rc_, rs_, ex_, ey_, plc_, custom = \
        _foreign_pad_arrays(pcb_data, layer)
    if custom:
        _sminx = (x1 if x1 < x2 else x2) - window
        _smaxx = (x2 if x1 < x2 else x1) + window
        _sminy = (y1 if y1 < y2 else y2) - window
        _smaxy = (y2 if y1 < y2 else y1) + window
        _near_custom = []
        for _ce in custom:
            _cnid, _cpad = _ce
            if _cnid == net_id:
                continue
            _bx0, _by0, _bx1, _by1 = _pad_copper_bbox(_cpad)
            if _bx1 >= _sminx and _bx0 <= _smaxx and _by1 >= _sminy and _by0 <= _smaxy:
                _near_custom.append(_ce)
        if _near_custom:
            if _custom_pad_seg_min_dist(
                    _near_custom, net_id, x1, y1, x2, y2,
                    base_clearance, net_clearances, window) < thr:
                return True
    if cx.size == 0:
        return False
    # Wave 79A: Delegate directly to the exact Rust `seg_foreign_pad_min_dist` kernel
    # (same continuous rounded-rect geometry as `_seg_foreign_pad_dist`, eliminating
    # ~60 per-call NumPy allocations and redundant custom-pad re-checks).
    # Guard against non-finite query scalars so Rust's `f64::min/max` cannot drop NaN.
    if (_rs_pad_min_dist is not None
            and isinstance(x1, (int, float)) and isinstance(y1, (int, float))
            and isinstance(x2, (int, float)) and isinstance(y2, (int, float))
            and isinstance(thr, (int, float)) and isinstance(window, (int, float))
            and math.isfinite(x1) and math.isfinite(y1)
            and math.isfinite(x2) and math.isfinite(y2)
            and math.isfinite(thr) and math.isfinite(window)):
        _d_rs = _rs_pad_min_dist(
            x1, y1, x2, y2,
            net_id, window,
            nids, cx, cy, hx, hy, crr_, rc_, rs_, ex_, ey_, plc_,
            base_clearance,
            net_clearances if net_clearances else None,
        )
        if _d_rs is not None:
            return bool(_d_rs < thr)
    R = window
    near = ((cx + ex_ >= min(x1, x2) - R) & (cx - ex_ <= max(x1, x2) + R) &
            (cy + ey_ >= min(y1, y2) - R) & (cy - ey_ <= max(y1, y2) + R) &
            (nids != net_id))
    if not near.any():
        return False
    ncx = cx[near]; ncy = cy[near]
    dx = x2 - x1; dy = y2 - y1
    L2 = dx * dx + dy * dy
    t = np.clip(((ncx - x1) * dx + (ncy - y1) * dy) / max(L2, 1e-12), 0.0, 1.0)
    d = np.hypot(ncx - (x1 + t * dx), ncy - (y1 + t * dy))
    maxext = np.hypot(ex_[near], ey_[near])
    lb = d - maxext
    # Tight per-query excess bound: max over near pads of (local-clearance,
    # netclass) excess above the moving net's floor -- only applies when
    # base_clearance is given (matches _seg_foreign_pad_dist_batch & Rust).
    if base_clearance is not None:
        exc = np.maximum(plc_[near] - base_clearance, 0.0)
        if net_clearances:
            fcls = np.array([max(0.0, net_clearances.get(int(f), base_clearance) - base_clearance)
                             for f in nids[near]], dtype=float)
            exc = np.maximum(exc, fcls)
        eb = float(exc.max()) if exc.size else 0.0
    else:
        eb = 0.0
    surv = lb < thr + eb   # superset of pads with adjusted dist < thr
    if not surv.any():
        return False
    idx = np.where(near)[0][surv]
    arr = (nids[idx], cx[idx], cy[idx], hx[idx], hy[idx], crr_[idx], rc_[idx],
           rs_[idx], ex_[idx], ey_[idx], plc_[idx], ())
    dmin = _seg_foreign_pad_dist_batch(
        pcb_data, [net_id], np.array([x1]), np.array([y1]),
        np.array([x2]), np.array([y2]), layer,
        base_clearance=base_clearance, net_clearances=net_clearances,
        window=window, arrays=arr)[0]
    return dmin < thr


def prune_grazing_segments(results, pcb_data: PCBData, scope_net_ids=None,
                           clearance: float = 0.1,
                           check_foreign_segments: bool = False,
                           keep_input_copper: bool = False,
                           net_clearances=None) -> Tuple[int, int, List[Segment]]:
    """Drop a segment that grazes a FOREIGN pad/via below clearance when the net
    stays fully connected without it (issue #224).

    With ``check_foreign_segments`` (diff-pair cleanup, #215) a segment that grazes
    another NET's track below clearance is also a candidate -- e.g. a redundant P
    connector overshoot that pokes within clearance of the partner N track. Same
    connectivity gate, so a load-bearing track (the partner's own through-run) is
    kept; only the redundant overshoot is dropped.

    The router lays a terminal/tap segment toward its own pad/via through the
    obstacle-exempt endpoint region, so at tight connector / fine pad pitch it can
    sit sub-clearance to a NEIGHBOURING foreign pad -- a route.py launch jog, a
    repair_planes tap. `_neck_terminal_grazes` only narrows such a
    segment and is floored at the fab track minimum, so a sub-floor graze survives
    to DRC. But these grazing segments are frequently a REDUNDANT detour/appendix:
    the adjacent (wider) copper already overlaps enough to carry the connection, so
    dropping the grazing segment leaves the net fully connected and removes the
    violation outright (e.g. ottercast Net-(R81-Pad1)'s tab poking at the C3 pad).

    A candidate is removed only when the AUTHORITATIVE copper-width-aware
    check_net_connectivity confirms the net is no worse connected without it -- a
    load-bearing graze (e.g. a plane tap that is a pad's sole connection to the
    pour) is kept and left for DRC. Zoned nets are checked WITH their pour, so a
    tap that the fill makes redundant can still be dropped. Mirrors
    prune_redundant_cycles' write-list / pcb_data sync.

    Returns (segments_removed, nets_pruned, original_segments_to_remove)."""
    from collections import defaultdict
    from check_connected import check_net_connectivity, analyze_conn_excluding
    # Accurate (rect-edge, windowed) foreign-pad distance -- the same one the router's
    # terminal-neck uses, so "grazes" matches what DRC flags. The circle model in
    # _prune_net_cycles.grazes only ORDERS cycle-edge drops, but here grazing GATES
    # removal, so an over-approximation would delete legitimate non-violating copper.
    from single_ended_routing import _seg_foreign_pad_dist, _seg_foreign_via_dist, _scan_window

    routed_seg_ids = set()
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_ids.add(id(s))

    # Foreign-segment spatial index (only when segment grazing is requested): a
    # uniform grid keyed by (layer, cell_x, cell_y), each segment bucketed into the
    # cells its bounding box covers. Without it, grazes() scanned EVERY same-layer
    # segment per query -- O(scope x layer), the dominant cost on dense boards
    # (~3s of the graze pass on an 12k-segment board). The grid bounds each query to
    # local density. Cell is a few clearances wide so a short track sits in ~1 cell;
    # the query widens by one cell so a graze margin (< cell) can't fall through.
    _CELL = 1.0
    seg_grid = defaultdict(list)
    if check_foreign_segments:
        for o in pcb_data.segments:
            olo_x = int(min(o.start_x, o.end_x) // _CELL); ohi_x = int(max(o.start_x, o.end_x) // _CELL)
            olo_y = int(min(o.start_y, o.end_y) // _CELL); ohi_y = int(max(o.start_y, o.end_y) // _CELL)
            for cx in range(olo_x, ohi_x + 1):
                for cy in range(olo_y, ohi_y + 1):
                    seg_grid[(o.layer, cx, cy)].append(o)

    def _eff(nid):
        # #436: moving net's own floor; foreign class excess folded by the dist
        # fns (inert on all-Default boards).
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(nid, clearance))

    _pg_win_base = [None]

    def grazes(s):
        eff = _eff(s.net_id)
        thr = eff + s.width / 2.0 - 1e-4
        wb = _pg_win_base[0]
        win = (eff + s.width / 2.0 + wb) if wb is not None else _scan_window(pcb_data, eff + s.width / 2.0, net_clearances)
        # C3: the pad term uses the exactness-preserving prefiltered check
        # (same verdict as _seg_foreign_pad_dist, ~1.4x faster on dense boards).
        if (_pad_grazes_fast(pcb_data, s.net_id, s.start_x, s.start_y,
                             s.end_x, s.end_y, s.layer, s.width,
                             base_clearance=eff, net_clearances=net_clearances,
                             window=win) or
                _seg_foreign_via_dist(pcb_data, s.net_id, s.start_x, s.start_y,
                                      s.end_x, s.end_y, s.layer,
                                      base_clearance=eff, net_clearances=net_clearances,
                                      window=win) < thr):
            return True
        if check_foreign_segments:
            slo_x, shi_x = min(s.start_x, s.end_x), max(s.start_x, s.end_x)
            slo_y, shi_y = min(s.start_y, s.end_y), max(s.start_y, s.end_y)
            # widest possible pairwise clearance bounds the bbox prefilter
            _cmax = max(eff, max(net_clearances.values()) if net_clearances else eff)
            cx0 = int(slo_x // _CELL) - 1; cx1 = int(shi_x // _CELL) + 1
            cy0 = int(slo_y // _CELL) - 1; cy1 = int(shi_y // _CELL) + 1
            seen = set()
            for cx in range(cx0, cx1 + 1):
                for cy in range(cy0, cy1 + 1):
                    for o in seg_grid.get((s.layer, cx, cy), ()):
                        if o.net_id == s.net_id or id(o) in seen:
                            continue
                        seen.add(id(o))
                        req = max(eff, _eff(o.net_id))   # #436 pairwise clearance
                        margin = _cmax + (s.width + o.width) / 2.0
                        if (max(o.start_x, o.end_x) < slo_x - margin or min(o.start_x, o.end_x) > shi_x + margin or
                                max(o.start_y, o.end_y) < slo_y - margin or min(o.start_y, o.end_y) > shi_y + margin):
                            continue  # bbox prefilter
                        d = _seg_seg_min_dist(s.start_x, s.start_y, s.end_x, s.end_y,
                                              o.start_x, o.start_y, o.end_x, o.end_y)
                        if d - (s.width + o.width) / 2.0 < req - 1e-4:
                            return True
        return False

    zones_by_net = defaultdict(list)
    for z in (getattr(pcb_data, 'zones', []) or []):
        zones_by_net[z.net_id].append(z)
    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    # Dedupe by object identity: a segment referenced TWICE in pcb_data.segments
    # would become two graph nodes, and excluding one copy leaves its twin
    # carrying the connection -- every removal then looks safe while the
    # id-based application deletes both entries and guts the net (#195).
    segs_by_net = defaultdict(list)
    _seen_ids = set()
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            if id(s) in _seen_ids:
                continue
            _seen_ids.add(id(s))
            segs_by_net[s.net_id].append(s)

    def worse(before, after):
        return ((before.get('connected') and not after.get('connected')) or
                len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or
                (after.get('num_components') or 1) > (before.get('num_components') or 1))

    removed_routed_ids = set()
    original_to_remove = []
    nets_pruned = 0
    _pg_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
      _pg_win_base[0] = _fast_scan_window_base(pcb_data, net_clearances)
      for net_id, net_segs in segs_by_net.items():
        grazing = [s for s in net_segs
                   if (not keep_input_copper or id(s) in routed_seg_ids)
                   and not _locked(s)   # #1261
                   and grazes(s)]
        if not grazing:
            continue
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        net_vias = vias_by_net.get(net_id, [])
        net_zones = zones_by_net.get(net_id, [])
        # Build the connectivity graph ONCE, then test each candidate removal by
        # dropping that segment's edges instead of rebuilding the (expensive)
        # spatial graph per candidate -- O(net + G) instead of O(net x G) full-net
        # checks, the dominant cost of this cleanup on big plane nets (#263). Falls
        # back to per-candidate recompute if the graph is unavailable, and an
        # env-gated assertion (PRUNE_CONN_VERIFY=1) checks the fast path against a
        # real recompute on every trial during verification.
        _zcv = None
        if net_zones:
            from check_connected import make_real_fill_validator
            _zcv = make_real_fill_validator(pcb_data, net_id)
        before = check_net_connectivity(net_id, net_segs, net_vias, net_pads,
                                        net_zones, return_graph=True,
                                        zone_credit_validator=_zcv,
                                        pcb_data=pcb_data)
        graph = before.get('graph')
        # Components holding base-disconnected pads are off-limits (their
        # copper is that pad's only hope -- Q2 GND stubs round two).
        _prot_roots, _prot_uf = _base_disconnected_component_ids(graph)
        # Strict twin (#322): see _STRICT_GATE_WIDTH. A mid-chain removal whose
        # hole is lens-bridged by fat caps passes the physical gate; the strict
        # gate sees the split immediately.
        before_strict, graph_strict = _strict_conn_graph(
            net_id, net_segs, net_vias, net_pads, net_zones,
            zone_credit_validator=_zcv, pcb_data=pcb_data)
        seg_pos = {id(s): i for i, s in enumerate(net_segs)}
        _verify = _PRUNE_CONN_VERIFY
        dropped = []
        dropped_idx = set()
        # Shortest grazing segments first: an appendix tip / tap stub is the most
        # likely to be redundant, and dropping it can only help the longer ones.
        # Soft-joint-aware removal (#318): removing a COINCIDENT-BRIDGE segment
        # whose neighbours' caps overlap passes the overlap-connectivity gate
        # but manufactures a soft joint that close_soft_joints then cannot
        # bridge (the bridge would graze the same foreign copper the removed
        # segment did -- smartknob /STRAIN_S- 141um diagonal vs pad R5.2, the
        # glasgow diff-step jog vs the partner leg). For such a segment,
        # prefer NECKING it to clear the graze (fixes the violation AND keeps
        # the coincident chain); only remove when even the fab floor cannot
        # clear. Baseline joints (pre-existing) never block a removal.
        _pg_sjp_pv = {}
        baseline_joints = _soft_joint_pairs(net_segs, net_vias, net_pads, _pv_cache=_pg_sjp_pv)
        # Geometric tie-break -- equal-length grazers fell back to board order.
        for s in sorted(grazing, key=lambda s: (
                math.hypot(s.end_x - s.start_x, s.end_y - s.start_y), s.layer,
                min((s.start_x, s.start_y), (s.end_x, s.end_y)),
                max((s.start_x, s.start_y), (s.end_x, s.end_y)))):
            if _prot_roots and _prot_uf is not None and \
                    _prot_uf.find(2 * seg_pos[id(s)]) in _prot_roots:
                continue  # base-disconnected pad's component: off-limits
            trial_excl = dropped_idx | {seg_pos[id(s)]}
            if graph is not None:
                after = analyze_conn_excluding(graph, trial_excl)
                if _verify:
                    trial = [x for i, x in enumerate(net_segs) if i not in trial_excl]
                    ref = check_net_connectivity(net_id, trial, net_vias, net_pads, net_zones,
                                                 pcb_data=pcb_data)
                    assert worse(before, after) == worse(before, ref), \
                        f"prune-conn fast-path mismatch: net {net_id}, seg {seg_pos[id(s)]}"
            else:
                trial = [x for i, x in enumerate(net_segs) if i not in trial_excl]
                after = check_net_connectivity(net_id, trial, net_vias, net_pads, net_zones,
                                               pcb_data=pcb_data)
            if worse(before, after):
                continue
            if graph_strict is not None and worse(
                    before_strict, analyze_conn_excluding(graph_strict, trial_excl)):
                continue  # #322: coincidence-level connectivity would worsen
            kept_after = [x for i, x in enumerate(net_segs) if i not in trial_excl]
            if _soft_joint_pairs(kept_after, net_vias, net_pads, _pv_cache=_pg_sjp_pv) - baseline_joints:
                # Removal would open a soft joint: neck to clear instead.
                from single_ended_routing import (_seg_foreign_pad_dist as _fpd,
                                                  _seg_foreign_via_dist as _fvd,
                                                  _fab_track_floor, _scan_window)
                eff = _eff(s.net_id)  # #436 own-net floor; foreign class folded
                win = _scan_window(pcb_data, eff + s.width / 2.0, net_clearances)
                d = min(_fpd(pcb_data, s.net_id, s.start_x, s.start_y,
                             s.end_x, s.end_y, s.layer,
                             base_clearance=eff, net_clearances=net_clearances,
                             window=win),
                        _fvd(pcb_data, s.net_id, s.start_x, s.start_y,
                             s.end_x, s.end_y, s.layer,
                             base_clearance=eff, net_clearances=net_clearances,
                             window=win))
                if check_foreign_segments:
                    for o in pcb_data.segments:
                        if o.net_id == s.net_id or o.layer != s.layer or o is s:
                            continue
                        dd = _seg_seg_min_dist(s.start_x, s.start_y, s.end_x, s.end_y,
                                               o.start_x, o.start_y, o.end_x, o.end_y) - o.width / 2.0
                        if net_clearances:
                            dd -= max(0.0, _eff(o.net_id) - eff)  # #436 fold class
                        if dd < d:
                            d = dd
                allowed = 2.0 * (d - eff - 1e-4)
                floor = _fab_track_floor(pcb_data)
                from fab_tiers import may_narrow as _pm_may_narrow
                if (_pm_may_narrow() and allowed >= floor - 1e-9 and allowed < s.width - 1e-9
                        and id(s) in routed_seg_ids):
                    # Necking mutates width in place, which only the writer's
                    # re-emit path can express -- so ROUTED segments only. An
                    # ORIGINAL input segment falls through to the defer path
                    # below: the octolinear/microshift passes have proper
                    # strip+replace plumbing for originals (in-place necking
                    # them drifted board vs file, and a strip+re-emit attempt
                    # here interacted badly with the later passes' results
                    # bookkeeping -- sechzig /DRAM_CK, /DRAM_LDQS_P).
                    #
                    # #322: overlap connectivity is WIDTH-DEPENDENT -- a neck
                    # can silently break a cap/T contact elsewhere on the
                    # chain (smartknob +5V: neighbour necked 0.3->0.22 opened
                    # a 0.28mm lens the physical gate had just relied on).
                    # Verify the necked net before committing; revert + defer
                    # to the nudges if connectivity would worsen.
                    _old_w = s.width
                    s.width = round(max(floor, allowed), 4)
                    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                    _kept_now = [x for i, x in enumerate(net_segs)
                                 if i not in dropped_idx]
                    if worse(before, check_net_connectivity(
                            net_id, _kept_now, net_vias, net_pads, net_zones,
                            pcb_data=pcb_data)):
                        s.width = _old_w  # neck would break a contact: defer
                        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                        continue
                    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                        pcb_data._foreign_seg_arr_cache = None
                    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                    bump_copper_epoch(pcb_data)
                    continue  # necked clear; keep the coincident bridge
                if allowed >= s.width - 1e-9:
                    continue  # already clear at current width (stale cache)
                # Even the fab floor cannot clear it. Under the TIGHTENED
                # connectivity definition (#320 direction: cap overlap without
                # coincidence is NOT a connection), this segment is load-
                # bearing -- removing it would really disconnect the net. KEEP
                # it and let the downstream nudge passes (octolinear re-bend /
                # microshift) move it clear; they preserve coincident anchors
                # and are verified + connectivity-gated. If they also cannot
                # fix it, the graze ships as an honest DRC violation instead
                # of a masked near-open (smartknob /STRAIN_S- vs the rotated
                # J5.3 oval: shortfall 49um -- inside the microshift's cap).
                continue
            dropped_idx.add(seg_pos[id(s)])
            dropped.append(s)
        if not dropped:
            continue
        nets_pruned += 1
        for s in dropped:
            if id(s) in routed_seg_ids:
                removed_routed_ids.add(id(s))
            else:
                original_to_remove.append(s)

    finally:
        _exit_trust_foreign_caches(pcb_data, _pg_trust_tok)

    if removed_routed_ids:
        for r in results:
            segs = r.get('new_segments')
            if segs:
                r['new_segments'] = [s for s in segs if id(s) not in removed_routed_ids]

    if removed_routed_ids or original_to_remove:
        orig_ids = {id(s) for s in original_to_remove}
        pcb_data.segments = [s for s in pcb_data.segments
                             if id(s) not in removed_routed_ids and id(s) not in orig_ids]
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        bump_copper_epoch(pcb_data)

    return len(removed_routed_ids) + len(original_to_remove), nets_pruned, original_to_remove


# #958: smooth_octolinear_chains accepts an octolinear connector of EQUAL
# length -- equal to floating-point roundoff, never min_gain as an allowance to
# get longer -- when it emits strictly fewer legs; a leg at or under
# _SMOOTH_DEGENERATE_LEG mm is neither emitted nor counted.
_SMOOTH_TIE_TOL = 1e-9
_SMOOTH_DEGENERATE_LEG = 1e-5
#: A pad field is a CORRIDOR when the space between adjacent pads admits fewer
#: than this many routing channels -- one channel being `track_width + 2 *
#: clearance`, what it costs to thread one track between two pieces of copper.
#: #958's equal-length tie-break does not rearrange copper inside one.
#:
#: Derived, not a fixed pitch. This was `pitch <= 0.8mm`, and 0.8 was only ever
#: a round number above the four parts the fix was built for (0.2/0.31/0.5/0.65
#: -- no 0.8mm part appears in its rationale). Two things went wrong with that.
#: It is the commonest BGA pitch in the corpus, so cparti_fpga U3, icepi_zero
#: U11 and zynq_ad9364 U1/U5 compute to 0.8000000000000114 / 0.8001 / 0.800092
#: and a bare `>` put every one of them on the coarse side by float noise. And
#: pitch is the wrong measure anyway: what the smoothing diagonal sweeps
#: through is the GAP between pads, and gap does not follow pitch --
#: bitaxe_ultra's 1.27mm U12 leaves 0.370mm between its pads while
#: zynq_ad9364's 0.8mm U1 leaves 0.450mm. Normalised by the board's own channel
#: the two populations separate where pitch could not:
#:
#: MEASURED over the parts this guard must decide, each at its OWN board's
#: channel (none of these boards declares a netclass, so all fall back to
#: routing_defaults 0.3 track / 0.25 clearance -> chan 0.800):
#:
#:   0.250  ft2232h  U4   0.5mm QFP   gap 0.200   protect
#:   0.250  ottercast U3  0.4mm QFN   gap 0.200   protect
#:   0.313  cparti   U3   0.8mm       gap 0.250   protect
#:   0.428  icepi    U11  0.8mm       gap 0.342   protect
#:   0.438  ottercast U1  0.65mm BGA  gap 0.350   protect
#:   0.563  zynq     U1   0.8mm 400b  gap 0.450   protect   <- highest protect
#:   ----------------------------------------------------------------------
#:   0.637  glasgow  J5   1.27mm      gap 0.510   coarse    <- lowest coarse
#:   0.750  cparti   U1   1.0mm       gap 0.600   coarse
#:   0.838  splitflap U1  1.27mm      gap 0.670   coarse
#:
#: 0.6 sits in the 0.563 -> 0.637 gap, with margin either side. It is derived,
#: not picked: a wider value pulls in splitflap_driver's nine 1.27mm parts,
#: which costs +79 segments there with `truth.blocking` unmoved
#: (test_703_predictor_regen's splitflap_driver:authored row) -- copper
#: rearranged for no connectivity gain, on parts #958 never claimed.
_SMOOTH_DENSE_CHANNELS = 0.6


def pad_field_is_corridor(footprint, track_width: float, clearance: float,
                          channels: float = _SMOOTH_DENSE_CHANNELS) -> bool:
    """True when the space between this footprint's adjacent pads is escape
    CORRIDOR rather than spare room -- the #958 fine-pitch test, as one
    callable so the gate can exercise the real decision instead of a copy.

    A channel is `track_width + 2 * clearance`: what it costs to thread one
    track between two pieces of copper. The field is a corridor when the gap
    between adjacent pads admits fewer than `channels` of them.
    """
    from kicad_parser import detect_bga_pitch
    pads = [q for q in (footprint.pads or [])
            if getattr(q, 'pad_type', '') != 'np_thru_hole']
    if len(pads) < 16:
        return False
    pitch = detect_bga_pitch(footprint)
    if not pitch:
        return False
    sizes = sorted(min(q.size_x, q.size_y) for q in pads)
    pad = sizes[len(sizes) // 2] if sizes else 0.0
    chan = (track_width or 0.15) + 2 * clearance
    if chan <= 0:
        return False
    return (pitch - pad) < channels * chan


def _octolinear_bends(A, B):
    """Candidate octolinear (45-degree) polylines from A to B: the direct segment
    (when A->B is already octolinear) and the two single-bend L-elbows (diagonal-
    then-orthogonal and orthogonal-then-diagonal). Each is returned as the list of
    INTERMEDIATE points ([] = direct)."""
    ax, ay = A
    bx, by = B
    dx, dy = bx - ax, by - ay
    adx, ady = abs(dx), abs(dy)
    sx = 1.0 if dx >= 0 else -1.0
    sy = 1.0 if dy >= 0 else -1.0
    out = []
    if adx < 1e-9 or ady < 1e-9 or abs(adx - ady) < 1e-6:
        out.append([])                                   # already octolinear
    if adx >= ady:
        out.append([(round(ax + sx * ady, 4), round(by, 4))])   # diag then horizontal
        out.append([(round(bx - sx * ady, 4), round(ay, 4))])   # horizontal then diag
    else:
        out.append([(round(bx, 4), round(ay + sy * adx, 4))])   # diag then vertical
        out.append([(round(ax, 4), round(by - sy * adx, 4))])   # vertical then diag
    return out


def nudge_grazing_octolinear(results, pcb_data: PCBData, scope_net_ids=None,
                             clearance: float = 0.1,
                             keep_input_copper: bool = False,
                             net_clearances=None,
                             board_edge_clearance: float = 0.0) -> Tuple[int, int, List[Segment]]:
    """Re-bend a foreign-pad-grazing octolinear jog so it clears the pad (issue #224).

    The complement to prune_grazing_segments: when a grazing segment is LOAD-BEARING
    (removing it would disconnect the net) it can't be dropped, but the little jog it
    forms can often be re-routed around the pad with a different octolinear bend that
    keeps the SAME two anchor endpoints -- so connectivity is untouched and only the
    poking corner moves (e.g. ottercast Net-(R81-Pad1): the 45-degree apex poking at
    the C3 pad becomes a 45-then-vertical bend that stays clear). All-45-degree
    geometry is preserved; the new segments are verified to clear every foreign pad
    AND track/via before they replace the old jog, and the net's connectivity is
    re-checked, so the pass can only ever remove a graze, never introduce one or
    disconnect a net. A jog with no clearing octolinear bend is left for DRC.

    Returns (segments_changed, nets_changed, original_segments_to_remove)."""
    from collections import defaultdict
    from check_connected import check_net_connectivity
    from single_ended_routing import (_seg_foreign_pad_dist, _seg_foreign_seg_dist,
                                      _seg_foreign_via_dist, _seg_foreign_hole_dist,
                                      _scan_window)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE

    # NPTH (no-copper) drill holes are graded at the higher NPTH-to-track floor,
    # and the copper distance terms don't see them (#370 B2; the microshift
    # sibling gained this term for #308, this re-bend path never did).
    #
    # #617 deliberately leaves this at the flat fab floor. The re-bend is
    # all-or-nothing: when its only clearing bend runs inside a declared
    # min_hole_clearance band, raising the gate does not move the copper
    # elsewhere, it abandons the graze repair. Measured on a fixture whose jog
    # overlaps a foreign pad by 0.1 mm, declaring 0.25: raised, the re-bend is
    # refused and the -0.1000 net-to-net OVERLAP stays; flat, the re-bend fires
    # and the overlap becomes +0.3500 at the cost of a 0.2200 hole gap. Trading
    # a 0.1 mm short for a 0.03 mm hole shortfall is not an improvement. The
    # sibling micro-shift, which moves copper by the measured shortfall instead
    # of choosing among fixed bends, does carry the declared floor.
    npth_clr = max(clearance, NPTH_TO_TRACK_CLEARANCE)

    def eff_clr(nid):
        # #436: the moving net's own clearance floor = max(global, its netclass).
        # Foreign-net class EXCESS above this is folded in by the distance
        # functions when net_clearances is passed. Inert on all-Default boards.
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(nid, clearance))

    routed_seg_result = {}
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_result[id(s)] = r

    _oct_win_base = [None]

    def grazes(s):
        eff = eff_clr(s.net_id)
        thr = eff + s.width / 2.0 - 1e-4
        wb = _oct_win_base[0]
        win = (eff + s.width / 2.0 + wb) if wb is not None else _scan_window(pcb_data, eff + s.width / 2.0, net_clearances)
        # C3: the pad term uses the exactness-preserving prefiltered check
        # (same verdict as _seg_foreign_pad_dist, ~1.4x faster on dense boards).
        return (_pad_grazes_fast(pcb_data, s.net_id, s.start_x, s.start_y,
                                 s.end_x, s.end_y, s.layer, s.width,
                                 base_clearance=eff, net_clearances=net_clearances,
                                 window=win) or
                _seg_foreign_via_dist(pcb_data, s.net_id, s.start_x, s.start_y,
                                      s.end_x, s.end_y, s.layer,
                                      base_clearance=eff, net_clearances=net_clearances,
                                      window=win) < thr)

    # A re-bent jog must also respect the board edge: the octolinear candidates
    # only clear FOREIGN COPPER, so a bend could otherwise be pushed off-board /
    # across an Edge.Cuts cutout that the original A* route legally skirted
    # (lily58 Net-(LED10-DIN): a dogleg re-bent 1mm INTO a switch cutout, #256).
    from check_drc import (board_edge_geometry, _point_on_board, _segment_to_rings_distance,
                           npth_slot_capsules, segment_to_npth_slots_distance)
    edge_rings, edge_outer, edge_cutouts = board_edge_geometry(pcb_data.board_info)
    board_bounds = pcb_data.board_info.board_bounds
    # #438: honor the board's own copper-edge rule (0.5mm on strict boards), not
    # the flat routing clearance -- a re-bend must not re-open the edge band the
    # base A* map kept clear.
    _edge_clr = max(clearance, board_edge_clearance)
    # An NPTH SLOT is milled board edge, not a drill (#448): KiCad grades copper
    # against a slot wall at copper_edge_clearance, ABOVE the NPTH-to-track floor
    # the hole term applies, and Edge.Cuts rings do not contain these. Geometry
    # and distance both come from check_drc so a copper-moving pass and the
    # checker cannot disagree about what counts as an edge (sofle_pico SW25).
    _slot_caps = npth_slot_capsules(pcb_data)

    def edge_clears(x1, y1, x2, y2, w):
        required = _edge_clr + w / 2.0 - 1e-4
        if segment_to_npth_slots_distance(_slot_caps, x1, y1, x2, y2) < required:
            return False
        if edge_rings:
            if not _point_on_board(x1, y1, edge_outer, edge_cutouts) or \
               not _point_on_board(x2, y2, edge_outer, edge_cutouts):
                return False
            return _segment_to_rings_distance(x1, y1, x2, y2, edge_rings) >= required
        if board_bounds:
            # Rectangular fallback: inside a rectangle the segment-to-boundary
            # minimum is attained at an endpoint.
            min_x, min_y, max_x, max_y = board_bounds
            return all(min(x - min_x, max_x - x, y - min_y, max_y - y) >= required
                       for x, y in ((x1, y1), (x2, y2)))
        return True

    def clears(x1, y1, x2, y2, layer, net_id, w):
        # Foreign VIAS must be checked too: grazes() fires on via proximity, so
        # omitting them here let a re-bend that fixed a pad graze land within
        # clearance of (or onto) a foreign via (#254 neo6502 /GPIO1 vs /GPIO2).
        eff = eff_clr(net_id)  # #436 own-net floor; foreign class excess folded in
        wb = _oct_win_base[0]
        win = (eff + w / 2.0 + wb) if wb is not None else _scan_window(pcb_data, eff + w / 2.0, net_clearances)
        d = min(_seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      base_clearance=eff, net_clearances=net_clearances,
                                      window=win),
                _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      net_clearances=net_clearances, base_clearance=eff,
                                      window=win),
                _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      net_clearances=net_clearances, base_clearance=eff,
                                      window=win))
        # NPTH drill holes at the higher NPTH-to-track floor (#370 B2): the
        # copper terms above never see a copper-less hole, so a re-bend could
        # land the jog across a mounting hole.
        hd = _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                                    window=_scan_window(pcb_data, npth_clr + w / 2.0))
        return (d >= eff + w / 2.0 - 1e-4 and
                hd >= npth_clr + w / 2.0 - 1e-4 and
                edge_clears(x1, y1, x2, y2, w))

    def vk(x, y):
        return (round(x, 3), round(y, 3))

    zones_by_net = defaultdict(list)
    for z in (getattr(pcb_data, 'zones', []) or []):
        zones_by_net[z.net_id].append(z)
    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)

    def worse(before, after):
        return ((before.get('connected') and not after.get('connected')) or
                len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or
                (after.get('num_components') or 1) > (before.get('num_components') or 1))

    removed_ids = set()
    original_to_remove = []
    added_segments = []
    nets_changed = 0
    MAX_CHAIN = 5

    # Re-bending keeps a jog's two anchor endpoints fixed, so it preserves
    # connectivity on a plane mesh as much as on a signal net -- unlike a cycle
    # prune, it removes no structural edge. So zoned (plane) nets are NOT skipped;
    # their grazing taps (e.g. a GND tap pinched against a connector pad) get
    # re-bent too. The connectivity check is run WITH the net's pour.
    _oct_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
      _oct_win_base[0] = _fast_scan_window_base(pcb_data, net_clearances)
      for net_id, net_segs in segs_by_net.items():
        grazing = [s for s in net_segs
                   if (not keep_input_copper or id(s) in routed_seg_result)
                   and not _locked(s)   # #1261
                   and grazes(s)]
        if not grazing:
            continue
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        net_vias = vias_by_net.get(net_id, [])
        net_zones = zones_by_net.get(net_id, [])
        before = check_net_connectivity(net_id, net_segs, net_vias, net_pads,
                                        net_zones, pcb_data=pcb_data)

        # Group the grazing segments into simple chains: a vertex touching exactly
        # one grazing segment is an ANCHOR (it ties into non-grazing copper / a
        # pad / a via and must not move); interior vertices touch two.
        gadj = defaultdict(list)
        for s in grazing:
            gadj[vk(s.start_x, s.start_y)].append(s)
            gadj[vk(s.end_x, s.end_y)].append(s)
        anchors = [v for v, ss in gadj.items() if len(ss) == 1]
        used = set()
        net_changed = False
        for start in anchors:
            seg0 = next((s for s in gadj[start] if id(s) not in used), None)
            if seg0 is None:
                continue
            # Walk the chain from this anchor to the next anchor / junction.
            chain = []
            cur = start
            ok_chain = True
            while True:
                nxt = [s for s in gadj[cur] if id(s) not in used]
                if not nxt:
                    break
                s = nxt[0]
                used.add(id(s))
                chain.append(s)
                other = vk(s.end_x, s.end_y) if vk(s.start_x, s.start_y) == cur else vk(s.start_x, s.start_y)
                cur = other
                if len(gadj[cur]) != 2:          # reached the far anchor / a junction
                    break
                if len(chain) > MAX_CHAIN:
                    ok_chain = False
                    break
            B = cur
            if not ok_chain or len(gadj[B]) > 2 or B == start:
                continue                          # branchy / loop -> skip
            A = start
            w = min(s.width for s in chain)
            layer = chain[0].layer
            if any(s.layer != layer for s in chain):
                continue                          # mixed-layer jog (has a via) -> skip
            # Try each octolinear reconnection; commit the first that clears.
            for inter in _octolinear_bends(A, B):
                pts = [A] + inter + [B]
                if all(clears(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], layer, net_id, w)
                       for i in range(len(pts) - 1)):
                    new = [Segment(start_x=pts[i][0], start_y=pts[i][1],
                                   end_x=pts[i + 1][0], end_y=pts[i + 1][1],
                                   width=w, layer=layer, net_id=net_id)
                           for i in range(len(pts) - 1)
                           if (pts[i][0], pts[i][1]) != (pts[i + 1][0], pts[i + 1][1])]
                    trial = [s for s in net_segs if s not in chain] + new
                    if worse(before, check_net_connectivity(net_id, trial, net_vias,
                                                            net_pads, net_zones,
                                                            pcb_data=pcb_data)):
                        continue
                    # Commit: drop the chain, splice in the new octolinear segments.
                    res = None
                    for s in chain:
                        if id(s) in routed_seg_result:
                            removed_ids.add(id(s))
                            res = res or routed_seg_result[id(s)]
                        else:
                            original_to_remove.append(s)
                    if res is None:
                        res = {'new_segments': [], 'new_vias': []}
                        results.append(res)
                    res['new_segments'] = list(res.get('new_segments') or []) + new
                    added_segments.extend(new)
                    # #508 finding 5: splice pcb_data NOW, per commit, not
                    # after the whole loop -- later nets' clears()/grazes()
                    # read foreign copper from pcb_data, and a deferred splice
                    # let two nets be re-bent into the SAME free pocket (an
                    # earlier commit's added copper invisible, its removed
                    # chain still blocking).
                    _chain_ids = {id(s) for s in chain}
                    pcb_data.segments = [s for s in pcb_data.segments
                                         if id(s) not in _chain_ids] + new
                    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                        pcb_data._foreign_seg_arr_cache = None
                    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                    bump_copper_epoch(pcb_data)
                    net_segs = trial
                    net_changed = True
                    break
        if net_changed:
            nets_changed += 1
    finally:
        _exit_trust_foreign_caches(pcb_data, _oct_trust_tok)

    if removed_ids:
        for r in results:
            segs = r.get('new_segments')
            if segs:
                r['new_segments'] = [s for s in segs if id(s) not in removed_ids]
    # pcb_data was spliced per commit above (#508 finding 5); a final flush
    # keeps the next pass's foreign caches honest even when nothing changed
    # here but the caller mutated segments between calls.
    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
        pcb_data._foreign_seg_arr_cache = None
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1

    return (len(removed_ids) + len(original_to_remove) + len(added_segments),
            nets_changed, original_to_remove, added_segments)


def _seg_cross_point(ax, ay, bx, by, cx, cy, dx, dy):
    """Intersection point of segments AB and CD, or None when parallel /
    collinear (caller decides the conservative fallback)."""
    rx, ry = bx - ax, by - ay
    sx, sy = dx - cx, dy - cy
    den = rx * sy - ry * sx
    if abs(den) < 1e-12:
        return None
    t = ((cx - ax) * sy - (cy - ay) * sx) / den
    return (ax + t * rx, ay + t * ry)


from contextlib import contextmanager as _contextmanager


from kicad_parser import Pad as _PCB_PAD_CLS


def _pad_copper_bbox(pad):
    """Conservative board-frame (x0, y0, x1, y1) covering a pad's copper,
    rotated outline, custom/trapezoid/padstack polygons, and offset/slot drill capsule."""
    if type(pad) is _PCB_PAD_CLS:
        gx = float(pad.global_x or 0.0)
        gy = float(pad.global_y or 0.0)
        sx = float(pad.size_x or 0.0)
        sy = float(pad.size_y or 0.0)
        rot = pad.rect_rotation or pad.rotation or 0.0
        if rot:
            r_ext = math.hypot(sx, sy) * 0.5
            x0, y0, x1, y1 = gx - r_ext, gy - r_ext, gx + r_ext, gy + r_ext
        else:
            hx, hy = sx * 0.5, sy * 0.5
            x0, y0, x1, y1 = gx - hx, gy - hy, gx + hx, gy + hy
        if (not pad.polygons and not pad.trapezoid_layer_specs
                and not pad.trapezoid_polygons
                and not pad.drill and not pad.drill_w and not pad.drill_h):
            return (x0, y0, x1, y1)
    else:
        gx = float(getattr(pad, 'global_x', getattr(pad, 'x', 0.0)) or 0.0)
        gy = float(getattr(pad, 'global_y', getattr(pad, 'y', 0.0)) or 0.0)
        sx = float(getattr(pad, 'size_x', 0.0) or 0.0)
        sy = float(getattr(pad, 'size_y', 0.0) or 0.0)
        rot = (getattr(pad, 'rect_rotation', 0.0) or 0.0) or (getattr(pad, 'rotation', 0.0) or 0.0)
        if rot:
            r_ext = math.hypot(sx, sy) * 0.5
            x0, y0, x1, y1 = gx - r_ext, gy - r_ext, gx + r_ext, gy + r_ext
        else:
            hx, hy = sx * 0.5, sy * 0.5
            x0, y0, x1, y1 = gx - hx, gy - hy, gx + hx, gy + hy
    from check_drc import pad_copper_polygons as _pcb_pad_polys
    from kicad_parser import pad_drill_capsule as _pcb_drill_cap
    polys = _pcb_pad_polys(pad, layer=None)
    if polys:
        for poly in polys:
            for pt in poly:
                px, py = pt[0], pt[1]
                if px < x0:
                    x0 = px
                if px > x1:
                    x1 = px
                if py < y0:
                    y0 = py
                if py > y1:
                    y1 = py
    drill = float(getattr(pad, 'drill', 0.0) or 0.0)
    dw = float(getattr(pad, 'drill_w', 0.0) or 0.0)
    dh = float(getattr(pad, 'drill_h', 0.0) or 0.0)
    if drill > 0.0 or dw > 0.0 or dh > 0.0:
        cap_a, cap_b, cap_r = _pcb_drill_cap(pad)
        cx0 = (cap_a[0] if cap_a[0] <= cap_b[0] else cap_b[0]) - cap_r
        cx1 = (cap_a[0] if cap_a[0] >= cap_b[0] else cap_b[0]) + cap_r
        cy0 = (cap_a[1] if cap_a[1] <= cap_b[1] else cap_b[1]) - cap_r
        cy1 = (cap_a[1] if cap_a[1] >= cap_b[1] else cap_b[1]) + cap_r
        if cx0 < x0:
            x0 = cx0
        if cx1 > x1:
            x1 = cx1
        if cy0 < y0:
            y0 = cy0
        if cy1 > y1:
            y1 = cy1
    return (x0, y0, x1, y1)


def _fast_scan_window_base(pcb_data, net_clearances=None, track_clearances=None):
    """Precompute the threshold-independent addend of single_ended_routing._scan_window
    so tight loops avoid re-scanning net_clearances/track_clearances per segment."""
    from single_ended_routing import _ensure_pad_bounds_meta
    cap, pad_ext = _ensure_pad_bounds_meta(pcb_data)
    if net_clearances:
        m = max((float(v) for v in net_clearances.values()), default=0.0)
        if m > cap:
            cap = m
    if track_clearances:
        m = max((float(v) for v in track_clearances.values()), default=0.0)
        if m > cap:
            cap = m
    return cap + pad_ext


def _enter_trust_foreign_caches(pcb_data):
    """Validate once on entry and enable trusted _foreign_seg_arrays and
    _foreign_pad_arrays reuse for passes that never mutate pads and flush
    _foreign_seg_arr_cache on every copper mutation.

    Exception-safe: validates pad metadata BEFORE flipping either trust flag,
    and flushes segment, via, and #908 graphic-owner caches on entry and exit."""
    prev_seg = getattr(pcb_data, '_foreign_seg_arr_trust', False)
    prev_pad = getattr(pcb_data, '_foreign_pad_arr_trust', False)
    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
        pcb_data._foreign_seg_arr_cache = None
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    if hasattr(pcb_data, '_foreign_via_arr_cache'):
        pcb_data._foreign_via_arr_cache = None
    if hasattr(pcb_data, '_gopn_cache'):
        pcb_data._gopn_cache = None
    pad_trusted_here = False
    enable_pad_trust = False
    if not prev_pad and getattr(pcb_data, 'pads_by_net', None) is not None:
        from single_ended_routing import _ensure_pad_bounds_meta
        _ensure_pad_bounds_meta(pcb_data)
        _meta = getattr(pcb_data, '_board_pad_bounds_meta', None)
        _pcache = getattr(pcb_data, '_foreign_pad_arr_cache', None)
        if isinstance(_meta, tuple):
            if _pcache is None or not isinstance(_pcache, tuple) or _pcache[0] != _meta[0]:
                pcb_data._foreign_pad_arr_cache = (_meta[0], {})
            enable_pad_trust = True
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    pcb_data._foreign_seg_arr_trust = True
    if enable_pad_trust:
        pcb_data._foreign_pad_arr_trust = True
        pad_trusted_here = True
    return (prev_seg, prev_pad, pad_trusted_here)


def _exit_trust_foreign_caches(pcb_data, tok):
    prev_seg, prev_pad, pad_trusted_here = tok
    pcb_data._foreign_seg_arr_trust = prev_seg
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    if pad_trusted_here:
        pcb_data._foreign_pad_arr_trust = prev_pad
    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
        pcb_data._foreign_seg_arr_cache = None
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    if hasattr(pcb_data, '_foreign_via_arr_cache'):
        pcb_data._foreign_via_arr_cache = None
    if hasattr(pcb_data, '_gopn_cache'):
        pcb_data._gopn_cache = None


@_contextmanager
def _trust_foreign_seg_cache(pcb_data):
    """Enable trusted _foreign_seg_arrays and _foreign_pad_arrays reuse inside
    a pass that never mutates pads or seg.layer in place and explicitly clears
    _foreign_seg_arr_cache on every copper splice (mirrors smooth_octolinear_chains, R3-3)."""
    tok = _enter_trust_foreign_caches(pcb_data)
    try:
        yield
    finally:
        _exit_trust_foreign_caches(pcb_data, tok)


def _make_exact_segment_clearance_checker(pcb_data: PCBData,
                                          clearance: float = 0.1,
                                          net_clearances=None,
                                          board_edge_clearance: float = 0.0,
                                          config=None,
                                          kicad_epsilon: bool = False,
                                          npth_clearance_override: float = None,
                                          own_npth_caps_by_net=None,
                                          tol_mm: float = None):
    """Build an exact segment-clearance predicate matching smooth_octolinear_chains
    and check_drc: pairwise netclass, .kicad_dru layer & track rules (#498/#735),
    NPTH / per-hole floor (#1038/#760), board outline + NPTH slots (#448), and
    native / net-filtered / user keepouts.

    When ``kicad_epsilon=True`` (upstream bbee78f10), clearance shortfalls on
    foreign copper, foreign holes, and board edges are graded with KiCad's
    whole-nanometre 500 nm epsilon (``net_queries.kicad_grades_shortfall``)
    instead of the private 1e-4 mm tolerance. Off-board containment and
    keepout vetoes remain unconditional.
    """
    from single_ended_routing import (_seg_foreign_pad_dist, _seg_foreign_seg_dist,
                                      _seg_foreign_via_dist, _seg_foreign_hole_dist,
                                      _scan_window)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from kicad_parser import Pad as _PadCls
    from check_drc import (board_edge_geometry, _point_on_board,
                           _segment_to_rings_distance,
                           npth_slot_capsules, segment_to_npth_slots_distance,
                           _expand_cu, segment_pad_gap, SpatialIndex,
                           graphic_own_pad_nets)
    from geometry_utils import (segment_to_segment_distance as _seg_seg_dist_c,
                                point_to_segment_distance as _pt_seg_dist_c,
                                via_on_layer as _via_on_layer_c)
    from obstacle_map import (resolve_hole_clearance,
                              point_in_polygon,
                              point_to_polygon_edge_distance)
    from net_keepouts import binds as _nk_binds
    from net_queries import kicad_grades_shortfall

    if net_clearances is None and config is not None:
        net_clearances = getattr(config, 'net_clearances', None)

    def _dist_ok(measured: float, required: float) -> bool:
        if tol_mm is not None:
            return measured >= required - tol_mm
        if kicad_epsilon:
            return not kicad_grades_shortfall(required - measured)
        return measured >= required - 1e-4

    npth_clr = (float(npth_clearance_override)
                if npth_clearance_override is not None
                else max(clearance, NPTH_TO_TRACK_CLEARANCE,
                         resolve_hole_clearance(pcb_data, config)))
    _cfg_max_seg_hw = max(
        (getattr(config, 'track_width', 0.0) or 0.0) if config is not None else 0.0,
        max((getattr(config, 'power_net_widths', None) or {}).values(), default=0.0)
        if config is not None else 0.0,
        max((getattr(config, 'net_track_widths', None) or {}).values(), default=0.0)
        if config is not None else 0.0,
        max((getattr(config, 'netclass_width_floors', None) or {}).values(), default=0.0)
        if config is not None else 0.0,
        max((getattr(config, 'layer_widths', None) or {}).values(), default=0.0)
        if config is not None else 0.0,
        max((getattr(config, 'coplanar_layer_widths', None) or {}).values(), default=0.0)
        if config is not None else 0.0,
        max((w for d in (getattr(config, 'net_layer_widths', None) or {}).values()
             for w in (d or {}).values()), default=0.0)
        if config is not None else 0.0,
    ) / 2.0
    _init_seg_hw = max(
        _cfg_max_seg_hw,
        max(((getattr(s, 'width', 0.0) or 0.0)
             for s in (getattr(pcb_data, 'segments', None) or ())),
            default=0.0) / 2.0,
    )
    _live_radii_box = [None]

    def _current_seg_tok():
        _segs_now = getattr(pcb_data, 'segments', None) or ()
        _vias_now = getattr(pcb_data, 'vias', None) or ()
        _shead = _segs_now[0] if _segs_now else None
        _stail = _segs_now[-1] if _segs_now else None
        _vtail = _vias_now[-1] if _vias_now else None
        return (
            getattr(pcb_data, '_copper_epoch', 0),
            id(_segs_now),
            len(_segs_now),
            id(_shead) if _shead is not None else 0,
            id(_stail) if _stail is not None else 0,
            (_stail.start_x, _stail.start_y, _stail.end_x, _stail.end_y,
             _stail.layer, _stail.width, _stail.net_id) if _stail is not None else None,
            id(_vias_now),
            len(_vias_now),
            id(_vtail) if _vtail is not None else 0,
            (_vtail.x, _vtail.y, _vtail.size, _vtail.net_id) if _vtail is not None else None,
            id(getattr(pcb_data, '_foreign_seg_arr_cache', None)),
        )

    def _live_cu_radii():
        _tok = _current_seg_tok()
        if _live_radii_box[0] is not None and _live_radii_box[0][0] == _tok:
            return _live_radii_box[0][1], _live_radii_box[0][2]
        _segs_now = getattr(pcb_data, 'segments', None) or ()
        _vias_now = getattr(pcb_data, 'vias', None) or ()
        _SegT = Segment
        _ViaT = Via
        _seg_hw = max(
            _cfg_max_seg_hw,
            max(
                ((_s.width or 0.0) if type(_s) is _SegT else (getattr(_s, 'width', 0.0) or 0.0)
                 for _s in _segs_now),
                default=0.0,
            ) / 2.0,
        )
        _via_r = max(
            ((_v.size or 0.0) if type(_v) is _ViaT else (getattr(_v, 'size', 0.0) or 0.0)
             for _v in _vias_now),
            default=0.0,
        ) / 2.0
        _live_radii_box[0] = (_tok, _seg_hw, _via_r)
        return _seg_hw, _via_r
    # Pads whose local/footprint clearance override is raised by board_min
    # (rules.min_clearance): _seg_foreign_pad_dist only reads raw local_clearance,
    # so index them in a spatial grid for O(1) per-segment lookup without scanning
    # distant pads. Also track _max_any_pad_ovc across all pads (raw + floored).
    _floored_idx = None
    _floored_ovc = {}
    _cu_all = list(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
                   or (getattr(config, 'layers', ()) if config is not None else ()) or ())
    _max_fl_ovc = 0.0
    _max_any_pad_ovc = 0.0
    if config is not None and hasattr(config, 'pad_override_clearance'):
        _fl_items = []
        for _pnid, _plist in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
            for _p in _plist:
                if getattr(_p, 'pad_type', '') == 'np_thru_hole':
                    continue
                _ovc = config.pad_override_clearance(0.0, _p)
                if _ovc > _max_any_pad_ovc:
                    _max_any_pad_ovc = _ovc
                _raw_lc = getattr(_p, 'local_clearance', 0.0) or 0.0
                if _ovc > _raw_lc + 1e-9:
                    _plys = _expand_cu(_p.layers or [], _cu_all)
                    if _plys:
                        _fl_items.append((_p, _pnid, _plys, _ovc))
                        if _ovc > _max_fl_ovc:
                            _max_fl_ovc = _ovc
        if _fl_items:
            _floored_idx = SpatialIndex(cell_size=max(2.0, _max_fl_ovc + _init_seg_hw + 0.25))
            for _p, _pnid, _plys, _ovc in _fl_items:
                _floored_idx.add_pad(_p, _pnid, _plys)
                _floored_ovc[id(_p)] = _ovc
    else:
        for _plist in (getattr(pcb_data, 'pads_by_net', None) or {}).values():
            for _p in _plist:
                _raw_lc = getattr(_p, 'local_clearance', 0.0) or 0.0
                if _raw_lc > _max_any_pad_ovc:
                    _max_any_pad_ovc = _raw_lc

    def _kind_classes(cls):
        if cls is None:
            return None
        _out = [cls]
        _cname = getattr(cls, '__name__', '')
        if _cname:
            for _mname in ('kicad_parser', 'py_router.kicad_parser'):
                _mod = sys.modules.get(_mname)
                _alt = getattr(_mod, _cname, None) if _mod is not None else None
                if isinstance(_alt, type) and _alt not in _out:
                    _out.append(_alt)
        return tuple(_out)

    def _idx_nearby_objs(idx, x1, y1, x2, y2, layer, kind_cls=None,
                         all_layers=False, reach_mm=None):
        """O(1) spatial query across every cell the segment crosses +-k cells."""
        _q = Segment(x1, y1, x2, y2, 0.0, layer, 0)
        base_cells = idx._get_segment_cells(_q)
        store = idx.all_layer_cells if all_layers else idx.cells_by_layer[layer]
        k = (int(math.floor(reach_mm * idx.inv_cell_size)) + 1
             if reach_mm is not None and reach_mm > 0.0 else 1)
        _cls_tuple = _kind_classes(kind_cls)
        seen_ids = set()
        visited = set()
        out = []
        for cx, cy in base_cells:
            for dx in range(-k, k + 1):
                for dy in range(-k, k + 1):
                    cell = (cx + dx, cy + dy)
                    if cell in visited:
                        continue
                    visited.add(cell)
                    for obj, onid in store.get(cell, ()):
                        if _cls_tuple is not None and not isinstance(obj, _cls_tuple):
                            continue
                        oid = id(obj)
                        if oid not in seen_ids:
                            seen_ids.add(oid)
                            out.append((obj, onid))
        return out

    # Coupled-pair rules (.kicad_dru AB.isCoupledDiffPair()): resolve both
    # tightening (> eff) AND relaxing (< eff) partner rules for pads, tracks,
    # and vias using spatial indexes so distant partner pads never incur scans.
    _rules = getattr(config, 'rules', None) if config is not None else None
    _coupled_partner = {}
    _coupled_pads_idx = None
    _relax_idx_box = [None]
    _own_pad_nets_box = [None]
    if _rules is not None and hasattr(_rules, 'has_coupled_rules') and _rules.has_coupled_rules():
        from design_rules import match_dp_suffix
        _by_name = {n.name: nid for nid, n in (getattr(pcb_data, 'nets', None) or {}).items()
                    if getattr(n, 'name', None)}
        for _nm, _nid in _by_name.items():
            _m_dp = match_dp_suffix(_nm)
            if _m_dp[0] and _m_dp[1] in _by_name:
                _coupled_partner[_nid] = _by_name[_m_dp[1]]
    _cp_clrs_cfg = getattr(config, 'coupled_pair_clearances', None) if config is not None else None
    if _cp_clrs_cfg:
        for _cpk in _cp_clrs_cfg:
            _cp_pair = tuple(_cpk)
            if len(_cp_pair) == 2:
                _ca, _cb = _cp_pair
                _coupled_partner.setdefault(_ca, _cb)
                _coupled_partner.setdefault(_cb, _ca)
    # Codex P15-H1: build _coupled_pads_idx whenever ANY coupled partner was
    # discovered (from config.rules OR config.coupled_pair_clearances), so
    # Track-Pad coupled rules enforce even when coupled_pair_clearances is empty.
    if _coupled_partner:
        _cp_pad_items = []
        for _pnid in set(_coupled_partner.values()):
            for _p in (getattr(pcb_data, 'pads_by_net', None) or {}).get(_pnid, ()):
                if getattr(_p, 'pad_type', '') == 'np_thru_hole':
                    continue
                _plys = _expand_cu(_p.layers or [], _cu_all)
                if _plys:
                    _cp_pad_items.append((_p, _pnid, _plys))
        if _cp_pad_items:
            _coupled_pads_idx = SpatialIndex(
                cell_size=max(2.0, _max_any_pad_ovc + _init_seg_hw + 0.25))
            for _p, _pnid, _plys in _cp_pad_items:
                _coupled_pads_idx.add_pad(_p, _pnid, _plys)

    def _get_own_pad_nets():
        if _own_pad_nets_box[0] is None:
            _own_pad_nets_box[0] = graphic_own_pad_nets(pcb_data)
        return _own_pad_nets_box[0]

    _cp_max_rule = max(
        (c['min'] for r in (getattr(_rules, 'rules', None) or ())
         for c in (getattr(r, 'constraints', {}).get('clearance'),)
         if isinstance(c, dict) and c.get('min') is not None),
        default=0.0,
    )

    def _get_relax_idx():
        _seg_tok = _current_seg_tok()
        if _relax_idx_box[0] is not None and _relax_idx_box[0][0] == _seg_tok:
            return _relax_idx_box[0][1]
        _segs_now = getattr(pcb_data, 'segments', None) or ()
        _vias_now = getattr(pcb_data, 'vias', None) or ()
        _cur_seg_hw, _cur_via_r = _live_cu_radii()
        _max_c = max(
            clearance,
            _max_any_pad_ovc,
            _cp_max_rule,
            max((net_clearances or {}).values(), default=0.0),
            max((getattr(config, 'layer_clearances', None) or {}).values(), default=0.0)
            if config is not None else 0.0,
            max((_trk_clr or {}).values(), default=0.0),
            max((_trk_partner_clr or {}).values(), default=0.0),
        )
        idx = SpatialIndex(cell_size=max(2.0, _max_c + 2.0 * max(_cur_seg_hw, _cur_via_r) + 0.25))
        for _pnid, _plist in (getattr(pcb_data, 'pads_by_net', None) or {}).items():
            for _p in _plist:
                if getattr(_p, 'pad_type', '') != 'np_thru_hole':
                    idx.add_pad(_p, _pnid, _expand_cu(_p.layers or [], _cu_all))
        for _s in _segs_now:
            idx.add_segment(_s, _s.net_id)
        for _v in _vias_now:
            idx.add_via(_v, _v.net_id)
        _relax_idx_box[0] = (_seg_tok, idx)
        return idx

    def eff_clr(nid):
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(nid, clearance))

    def pair_base(nid, layer):
        base = eff_clr(nid)
        if config is not None and hasattr(config, 'layer_clearance'):
            return config.layer_clearance(layer, base)
        return base

    _trk_clr = (getattr(config, 'track_clearances', None) or None
                if config is not None else None)
    _trk_partner_clr = (getattr(config, 'track_partner_clearances', None) or None
                        if config is not None else None)
    _tp_by_net = {}
    if _trk_partner_clr:
        for _tpk, _tpv in _trk_partner_clr.items():
            _tp_pair = tuple(_tpk)
            if len(_tp_pair) == 2:
                _tpa, _tpb = _tp_pair
                _tp_by_net.setdefault(_tpa, {})[_tpb] = float(_tpv)
                _tp_by_net.setdefault(_tpb, {})[_tpa] = float(_tpv)

    board_info = getattr(pcb_data, 'board_info', None)
    edge_rings, edge_outer, edge_cutouts = (
        board_edge_geometry(board_info) if board_info is not None else (None, None, None)
    )
    board_bounds = getattr(board_info, 'board_bounds', None) if board_info is not None else None
    _edge_clr = max(clearance, board_edge_clearance or 0.0)
    _slot_caps = npth_slot_capsules(pcb_data)
    _ec_rules = getattr(config, 'rules', None) if config is not None else None
    _has_ec_rules = bool(
        _ec_rules is not None
        and any('edge_clearance' in getattr(_r, 'constraints', {}) for _r in (getattr(_ec_rules, 'rules', None) or ()))
    )

    def edge_clears(x1, y1, x2, y2, w, net_id=None, layer=None):
        _eff_ec = _edge_clr
        if _has_ec_rules and net_id is not None and layer is not None:
            for _ex_p, _ey_p in ((x1, y1), (x2, y2), ((x1 + x2) * 0.5, (y1 + y2) * 0.5)):
                _it_e = _ec_rules.item_for_net(net_id, 'track', layer, xy=(_ex_p, _ey_p))
                _res_e = _ec_rules.resolve('edge_clearance', _it_e, None, layer)
                if _res_e.min is not None and float(_res_e.min) > _eff_ec:
                    _eff_ec = float(_res_e.min)
        required = _eff_ec + w / 2.0
        if _slot_caps and not _dist_ok(
            segment_to_npth_slots_distance(_slot_caps, x1, y1, x2, y2), required
        ):
            return False
        if edge_rings:
            if not _point_on_board(x1, y1, edge_outer, edge_cutouts) or \
               not _point_on_board(x2, y2, edge_outer, edge_cutouts):
                return False
            return _dist_ok(_segment_to_rings_distance(x1, y1, x2, y2, edge_rings), required)
        if board_bounds:
            min_x, min_y, max_x, max_y = board_bounds
            return all(_dist_ok(min(x - min_x, max_x - x, y - min_y, max_y - y), required)
                       for x, y in ((x1, y1), (x2, y2)))
        return True

    from geometry_utils import segment_to_segment_distance as _ko_seg_dist

    def _pack_ko_rings(rings):
        meta = []
        for ring in rings:
            rxs = [p[0] for p in ring]
            rys = [p[1] for p in ring]
            edges = []
            rn = len(ring)
            for idx_e in range(rn):
                ax, ay = ring[idx_e]
                bx, by = ring[(idx_e + 1) % rn]
                edges.append((
                    ax, ay, bx, by,
                    ax if ax <= bx else bx, ay if ay <= by else by,
                    bx if ax <= bx else ax, by if ay <= by else ay,
                ))
            meta.append((ring, (min(rxs), min(rys), max(rxs), max(rys)), edges))
        return meta

    from mask_artwork import routing_keepouts as _rk_pm1
    _keepout_areas = []
    for _ko in _rk_pm1(pcb_data):
        if _ko.get('tracks_allowed', True):
            continue
        _poly = _ko.get('polygon') or []
        if len(_poly) < 3:
            continue
        _rings = [_poly] + [h for h in (_ko.get('holes') or []) if len(h) >= 3]
        _kxs = [p[0] for r in _rings for p in r]
        _kys = [p[1] for r in _rings for p in r]
        _kls = _ko.get('layers') or set()
        _ko_meta = _ko if _ko.get('clearance') is not None else None
        _keepout_areas.append((_pack_ko_rings(_rings), (min(_kxs), min(_kys), max(_kxs), max(_kys)),
                               set(_kls) if _kls else None, _ko_meta))
    for _ko in (getattr(pcb_data, '_net_keepouts', None) or []):
        if _ko.get('tracks_allowed', True):
            continue
        _poly = _ko['polygon']
        _rings = [_poly] + [h for h in (_ko.get('holes') or []) if len(h) >= 3]
        _keepout_areas.append((_pack_ko_rings(_rings),
                               (min(p[0] for p in _poly), min(p[1] for p in _poly),
                                max(p[0] for p in _poly), max(p[1] for p in _poly)),
                               set(_ko.get('layers') or ()) or None, _ko))
    if getattr(config, 'keepout_enabled', False):
        for _kz in (getattr(pcb_data, 'keepout_zones', None) or []):
            if len(_kz.points) >= 3:
                _kxs = [p[0] for p in _kz.points]
                _kys = [p[1] for p in _kz.points]
                _keepout_areas.append((_pack_ko_rings([list(_kz.points)]),
                                       (min(_kxs), min(_kys), max(_kxs), max(_kys)),
                                       None, None))

    def _ko_on_layer(kls, layer):
        if kls is None:
            return True
        return (layer in kls or '*.Cu' in kls
                or (layer in ('F.Cu', 'B.Cu') and ('F&B.Cu' in kls or 'F&B' in kls)))

    def keepout_clears(x1, y1, x2, y2, layer, w, net_id):
        if not _keepout_areas:
            return True
        eff = pair_base(net_id, layer)
        base_margin = eff + w / 2.0 - 1e-4
        _nobj = pcb_data.nets.get(net_id)
        _nname = _nobj.name if _nobj is not None else ''
        sx0, sx1 = (x1, x2) if x1 <= x2 else (x2, x1)
        sy0, sy1 = (y1, y2) if y1 <= y2 else (y2, y1)
        for ring_meta, (kx0, ky0, kx1, ky1), kls, nko in _keepout_areas:
            if not _ko_on_layer(kls, layer):
                continue
            _is_mask_ko = (nko is not None and nko.get('mask_artwork', False))
            if nko is not None and not _is_mask_ko and not (_nname and _nk_binds(nko, _nname)):
                continue
            if nko is not None and not _is_mask_ko and nko.get('keep_in', False):
                from net_keepouts import segment_violates_keep_in as _nk_ki_seg1
                if _nk_ki_seg1(x1, y1, x2, y2, w, nko):
                    return False
                continue
            margin = (float(nko['clearance']) + w / 2.0 - 1e-4) if (_is_mask_ko and nko.get('clearance') is not None) else base_margin
            if (sx1 < kx0 - margin or sx0 > kx1 + margin or
                    sy1 < ky0 - margin or sy0 > ky1 + margin):
                continue
            # Exact edge-clearance fast path: if margin > 0 and NO ring edge is
            # within margin + 1e-9 of the segment, then no sample point can be
            # within margin of any ring edge AND the segment cannot cross any
            # ring boundary (so even-odd containment is constant along the seg).
            if margin > 1e-9:
                _m_safe = margin + 1e-9
                _near_edge = False
                for _ring, (rx0, ry0, rx1, ry1), _edges in ring_meta:
                    if sx1 < rx0 - _m_safe or sx0 > rx1 + _m_safe or sy1 < ry0 - _m_safe or sy0 > ry1 + _m_safe:
                        continue
                    for ax, ay, bx, by, ex0, ey0, ex1, ey1 in _edges:
                        if sx1 < ex0 - _m_safe or sx0 > ex1 + _m_safe or sy1 < ey0 - _m_safe or sy0 > ey1 + _m_safe:
                            continue
                        if _ko_seg_dist(x1, y1, x2, y2, ax, ay, bx, by) < _m_safe:
                            _near_edge = True
                            break
                    if _near_edge:
                        break
                if not _near_edge:
                    inside = False
                    for _ring, (rx0, ry0, rx1, ry1), _edges in ring_meta:
                        if rx0 <= x1 <= rx1 and ry0 <= y1 <= ry1 and point_in_polygon(x1, y1, _ring):
                            inside = not inside
                    if inside:
                        return False
                    continue
            n_samp = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.1) + 1)
            for q in range(n_samp + 1):
                t = q / n_samp
                px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                inside = False
                for _ring, (rx0, ry0, rx1, ry1), _edges in ring_meta:
                    if rx0 <= px <= rx1 and ry0 <= py <= ry1 and point_in_polygon(px, py, _ring):
                        inside = not inside
                if inside:
                    return False
                for _ring, (rx0, ry0, rx1, ry1), _edges in ring_meta:
                    if (rx0 - margin <= px <= rx1 + margin and ry0 - margin <= py <= ry1 + margin
                            and point_to_polygon_edge_distance(px, py, _ring) < margin):
                        return False
        return True

    # Optional precomputed same-net NPTH capsule index, passed ONLY by callers
    # that own a pad-immutable pass (e.g. eliminate_redundant_layer_hops). General
    # retained checkers keep the live _own_net_npth_hole_dist scan so pad edits
    # after construction are never missed.

    from single_ended_routing import _ensure_pad_bounds_meta as _esc_pad_meta

    def clears(x1, y1, x2, y2, layer, net_id, w):
        eff = pair_base(net_id, layer)
        req_cu = eff + w / 2.0
        # #498: an explicit per-layer clearance rule replaces net-class rules on
        # that layer, so do not re-apply foreign net_clearances excess on top.
        _layer_clrs = (getattr(config, 'layer_clearances', None) or ()) if config is not None else ()
        eff_nc = None if layer in _layer_clrs else net_clearances
        _p_cap, _p_ext = _esc_pad_meta(pcb_data)
        _w_cap = _p_cap
        if eff_nc:
            try:
                _m_nc = max(eff_nc.values())
            except TypeError:
                _m_nc = max((float(v) for v in eff_nc.values() if v is not None), default=0.0)
            if _m_nc > _w_cap:
                _w_cap = _m_nc
        if _trk_clr:
            try:
                _m_tc = max(_trk_clr.values())
            except TypeError:
                _m_tc = max((float(v) for v in _trk_clr.values() if v is not None), default=0.0)
            if _m_tc > _w_cap:
                _w_cap = _m_tc
        win = req_cu + _w_cap + _p_ext
        _partner = _coupled_partner.get(net_id)
        _cp_pt_v = _cp_tt_v = _cp_vt_v = None
        if _partner is not None:
            # Codex P29-M2, P30-M2: skip single-layer Pad-Track and Via-Track
            # coupled proxies when concrete coupled rules are active (evaluated
            # directly on concrete pads/vias), while ALWAYS preserving exact
            # single-layer Track-Track coupled pricing!
            if (not getattr(config, '_wave86_concrete_coupled_rules', False)
                    and _rules is not None and hasattr(_rules, 'coupled_pair_clearance')):
                _c = _rules.coupled_pair_clearance(_partner, net_id, layer, ('pad', 'track'))
                if _c is None:
                    _c = _rules.coupled_pair_clearance(net_id, _partner, layer, ('track', 'pad'))
                _cp_pt_v = _c.kicad_min if (_c is not None and _c.kicad_min is not None) else None
                _c = _rules.coupled_pair_clearance(_partner, net_id, layer, ('via', 'track'))
                if _c is None:
                    _c = _rules.coupled_pair_clearance(net_id, _partner, layer, ('track', 'via'))
                _cp_vt_v = _c.kicad_min if (_c is not None and _c.kicad_min is not None) else None
            from clearance_core import coupled_track_pair_clearance as _coupled_tt_fn
            _cp_tt_v = _coupled_tt_fn(config, net_id, _partner, layer)

        _cur_seg_hw, _cur_via_r = _live_cu_radii()
        _own_trk_c = float(_trk_clr.get(net_id, 0.0)) if _trk_clr else 0.0
        _pair_eff = (max(eff, eff_nc.get(_partner, eff))
                     if (_partner is not None and eff_nc) else eff)
        _pair_tt_eff = (max(_pair_eff, float(_trk_clr.get(_partner, 0.0)), _own_trk_c)
                        if (_partner is not None and _trk_clr) else _pair_eff)

        # Pad clearance: if a coupled pad-track rule RELAXES _pair_eff for _partner,
        # grade non-partner pads via _get_relax_idx() and partner pads at _cp_pt_v.
        if _partner is not None and _cp_pt_v is not None and _cp_pt_v < _pair_eff - 1e-9:
            _ridx = _get_relax_idx()
            _pad_reach = max(eff, _max_any_pad_ovc, max((eff_nc or {}).values(), default=0.0)) + w / 2.0
            for _p, _pnid in _idx_nearby_objs(_ridx, x1, y1, x2, y2, layer, _PadCls,
                                              reach_mm=_pad_reach):
                if _pnid == net_id or _pnid == _partner:
                    continue
                _pbase = max(eff, eff_nc.get(_pnid, eff)) if eff_nc else eff
                _pclr = (config.pad_override_clearance(_pbase, _p)
                         if (config is not None and hasattr(config, 'pad_override_clearance'))
                         else max(_pbase, getattr(_p, 'local_clearance', 0.0) or 0.0))
                if not _dist_ok(segment_pad_gap(x1, y1, x2, y2, _p), _pclr + w / 2.0):
                    return False
        else:
            pd = _seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                       base_clearance=eff, net_clearances=eff_nc,
                                       window=win)
            if not _dist_ok(pd, req_cu):
                return False
            if _floored_idx is not None:
                _fl_reach = _max_fl_ovc + w / 2.0
                for _p, _pnid in _idx_nearby_objs(_floored_idx, x1, y1, x2, y2, layer, _PadCls,
                                                  reach_mm=_fl_reach):
                    if _pnid == net_id:
                        continue
                    _ovc = _floored_ovc.get(id(_p))
                    if _ovc is not None:
                        if not _dist_ok(segment_pad_gap(x1, y1, x2, y2, _p), _ovc + w / 2.0):
                            return False
        if _partner is not None and _cp_pt_v is not None and _coupled_pads_idx is not None:
            _cp_reach = max(_cp_pt_v, _max_any_pad_ovc) + w / 2.0
            for _p, _pnid in _idx_nearby_objs(_coupled_pads_idx, x1, y1, x2, y2, layer, _PadCls,
                                              reach_mm=_cp_reach):
                if _pnid != _partner:
                    continue
                _req_p = config.pad_override_clearance(_cp_pt_v, _p) + w / 2.0
                if not _dist_ok(segment_pad_gap(x1, y1, x2, y2, _p), _req_p):
                    return False

        # Track clearance: _seg_foreign_seg_dist also includes vias in its array,
        # so take the indexed segment-only path whenever EITHER track-track OR
        # via-track relaxes the pair's ordinary clearance for _partner!
        # Codex P9-M3, P13-H1, P14-M2: resolve partner exemptions symmetrically
        # against both obstacle-side and candidate-side track clearances, and honor
        # coupled Track-Track overrides consistently with effective_pair_clearance.
        _tp_spec = {}
        _tp_needs_idx = False
        if _trk_partner_clr and _tp_by_net:
            _tp_m = _tp_by_net.get(net_id)
            if _tp_m:
                for _pn, _tpv in _tp_m.items():
                    if _pn == net_id:
                        continue
                    _pn_base = max(eff, eff_nc.get(_pn, eff)) if eff_nc else eff
                    _pn_obs = max(_pn_base, float(_trk_clr.get(_pn, 0.0)) if _trk_clr else 0.0, _own_trk_c)
                    _pn_val = max(_pn_base, float(_tpv))
                    _tp_spec[_pn] = _pn_val
                    if abs(_pn_val - _pn_obs) > 1e-9:
                        _tp_needs_idx = True
        if _own_trk_c > eff + 1e-9:
            _tp_needs_idx = True
        _partner_non_cp_tt = (
            _tp_spec[_partner] if (_partner is not None and _partner in _tp_spec)
            else _pair_tt_eff
        )
        _tt_relaxed = (_partner is not None and _cp_tt_v is not None
                       and _cp_tt_v < max(_pair_tt_eff, _partner_non_cp_tt) - 1e-9)
        _vt_relaxed = (_partner is not None and _cp_vt_v is not None and _cp_vt_v < _pair_tt_eff - 1e-9)
        if _tt_relaxed or _vt_relaxed or _tp_needs_idx:
            _ridx = _get_relax_idx()
            _own_gn = _get_own_pad_nets()
            _trk_reach = (max(eff, max((eff_nc or {}).values(), default=0.0),
                              max((_trk_clr or {}).values(), default=0.0),
                              max(_tp_spec.values(), default=0.0))
                          + w / 2.0 + _cur_seg_hw)
            for _os, _onid in _idx_nearby_objs(_ridx, x1, y1, x2, y2, layer, Segment,
                                               reach_mm=_trk_reach):
                if _onid == net_id or (_cp_tt_v is not None and _onid == _partner):
                    continue
                if getattr(_os, 'graphic', False) and net_id in _own_gn.get(id(_os), ()):
                    continue
                if _onid in _tp_spec:
                    _tclr = _tp_spec[_onid]
                else:
                    _tclr = max(eff, eff_nc.get(_onid, eff)) if eff_nc else eff
                    if _trk_clr:
                        _tclr = max(_tclr, float(_trk_clr.get(_onid, 0.0)), _own_trk_c)
                _req_s = _tclr + w / 2.0 + (_os.width or 0.0) / 2.0
                _ds = _seg_seg_dist_c(x1, y1, x2, y2, _os.start_x, _os.start_y,
                                      _os.end_x, _os.end_y)
                if not _dist_ok(_ds, _req_s):
                    return False
        else:
            sd = _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                       net_clearances=eff_nc, base_clearance=eff,
                                       track_clearances=_trk_clr,
                                       window=win + max(_cur_seg_hw, _cur_via_r),
                                       exact=(True if kicad_epsilon else None))
            if not _dist_ok(sd, req_cu):
                return False
        if _partner is not None and _cp_tt_v is not None:
            _ridx = _get_relax_idx()
            _own_gn = _get_own_pad_nets()
            _cp_tt_reach = _cp_tt_v + w / 2.0 + _cur_seg_hw
            for _os, _onid in _idx_nearby_objs(_ridx, x1, y1, x2, y2, layer, Segment,
                                               reach_mm=_cp_tt_reach):
                if _onid != _partner:
                    continue
                if getattr(_os, 'graphic', False) and net_id in _own_gn.get(id(_os), ()):
                    continue
                _req_s = _cp_tt_v + w / 2.0 + (_os.width or 0.0) / 2.0
                _ds = _seg_seg_dist_c(x1, y1, x2, y2, _os.start_x, _os.start_y,
                                      _os.end_x, _os.end_y)
                if not _dist_ok(_ds, _req_s):
                    return False

        # Via clearance: handle relaxing coupled via-track rule cleanly too.
        if _vt_relaxed:
            _ridx = _get_relax_idx()
            _via_reach = max(eff, max((eff_nc or {}).values(), default=0.0)) + w / 2.0 + _cur_via_r
            for _ov, _onid in _idx_nearby_objs(_ridx, x1, y1, x2, y2, layer, Via,
                                               all_layers=True, reach_mm=_via_reach):
                if _onid == net_id or _onid == _partner or not _via_on_layer_c(_ov, layer):
                    continue
                _vclr = max(eff, eff_nc.get(_onid, eff)) if eff_nc else eff
                _req_v = _vclr + w / 2.0 + (_ov.size or 0.0) / 2.0
                _dv = _pt_seg_dist_c(_ov.x, _ov.y, x1, y1, x2, y2)
                if not _dist_ok(_dv, _req_v):
                    return False
        else:
            vd = _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                       net_clearances=eff_nc, base_clearance=eff,
                                       window=win + _cur_via_r)
            if not _dist_ok(vd, req_cu):
                return False
        if _partner is not None and _cp_vt_v is not None:
            _ridx = _get_relax_idx()
            _cp_vt_reach = _cp_vt_v + w / 2.0 + _cur_via_r
            for _ov, _onid in _idx_nearby_objs(_ridx, x1, y1, x2, y2, layer, Via,
                                               all_layers=True, reach_mm=_cp_vt_reach):
                if _onid != _partner or not _via_on_layer_c(_ov, layer):
                    continue
                _req_v = _cp_vt_v + w / 2.0 + (_ov.size or 0.0) / 2.0
                _dv = _pt_seg_dist_c(_ov.x, _ov.y, x1, y1, x2, y2)
                if not _dist_ok(_dv, _req_v):
                    return False
        hole_req = npth_clr + w / 2.0
        hole_win = _scan_window(pcb_data, hole_req, None, None) + _cur_via_r
        if own_npth_caps_by_net is None:
            _own_hd = _own_net_npth_hole_dist(pcb_data, net_id, x1, y1, x2, y2)
        else:
            _own_hd = float('inf')
            _own_caps = own_npth_caps_by_net.get(net_id)
            if _own_caps:
                for _ax_n, _ay_n, _bx_n, _by_n, _rad_n in _own_caps:
                    _dc_n = _seg_seg_min_dist(x1, y1, x2, y2, _ax_n, _ay_n, _bx_n, _by_n) - _rad_n
                    if _dc_n < _own_hd:
                        _own_hd = _dc_n
        hd = min(
            _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                                   window=hole_win, base_clearance=npth_clr),
            _own_hd,
        )
        if not _dist_ok(hd, hole_req):
            return False
        if not edge_clears(x1, y1, x2, y2, w, net_id=net_id, layer=layer):
            return False
        if not keepout_clears(x1, y1, x2, y2, layer, w, net_id):
            return False
        if getattr(pcb_data, '_pairwise_clearances', None):
            from clearance_core import segment_violates_pairwise_moats as _cc_moat_bad
            if _cc_moat_bad(pcb_data, net_id, x1, y1, x2, y2, layer, w):
                return False
        return True

    return clears


def eliminate_redundant_layer_hops(results, pcb_data: PCBData, scope_net_ids=None,
                                   clearance: float = 0.1,
                                   keep_input_copper: bool = False,
                                   net_clearances=None,
                                   board_edge_clearance: float = 0.0,
                                   config=None,
                                   skip_net_ids=None,
                                   max_rounds: int = 12):
    """Eliminate unnecessary cross-layer hops and their vias (#193 #1).

    Iterates to fixed point across unlocked, non-protected, non-impedance,
    non-pour nets so eliminating one hop frees space for the next:
      1. k-via -> 0-via hop collapse (typically 2-via F.Cu->via->B.Cu->via->F.Cu):
         moves a single-layer connected component onto the shared destination
         layer of its droppable vias via direct/octolinear chord, exact-path
         transfer, or small perpendicular U-jog, dropping all bounding vias.
      2. 1-via -> 0-via plated TH-pad collapse: moves a component connecting a
         droppable via to plated through-hole pad(s) (pad_is_plated_through)
         onto the via's other layer so the TH pad serves as the layer transition.

    Every candidate replacement is gated on exact clearance kernels (.kicad_dru
    layer & track rules, pairwise netclass, NPTH/per-hole, board edge + NPTH
    slots, keepouts), same-net non-crossing (no new cycles), check_net_connectivity
    (unflashed_hole_only=True), no new soft joints or worsened via support, and
    the router's layer_costs/via_cost trade-off.

    Returns (hops_collapsed, vias_removed, original_segments_to_remove,
             original_vias_to_remove, added_segments, stats)."""
    from collections import defaultdict
    from check_connected import check_net_connectivity, point_on_segment
    from check_drc import point_to_pad_distance
    from check_weird import via_support_parts
    from connectivity import COINCIDENCE_TOL, cluster_coincident_points
    from geometry_utils import segments_intersect
    from kicad_parser import pad_is_plated_through, pour_zones
    from net_queries import expand_pad_layers
    from routing_config import REFERENCE_GRID_STEP
    from via_reduce import (
        net_cycle_rank as _net_cycle_rank,
        generate_ujog_candidates as _gen_ujogs,
        route_multiterminal_hop as _route_mt_hop,
        absorb_th_pad_via_leaves as _absorb_th_leaves,
        consolidate_close_same_net_vias as _consolidate_close_vias,
        flatten_via_branches as _flatten_via_branches,
    )

    from obstacle_map import resolve_hole_clearance as _hop_res_hole_clr
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE as _HOP_NPTH_CLR
    tol = COINCIDENCE_TOL
    orig_clearance = float(clearance)
    # Preserve pre-descent hole & board-edge clearance floors (Codex Blocker 1):
    # board_edge_clearance==0 means "use nominal track clearance", never descended clearance.
    _eff_edge_clr = max(
        orig_clearance,
        float(board_edge_clearance or 0.0),
        float((getattr(config, 'board_edge_clearance', 0.0) or 0.0) if config is not None else 0.0),
    )
    _eff_npth_clr = max(orig_clearance, _HOP_NPTH_CLR, _hop_res_hole_clr(pcb_data, config))

    # Descend ONLY the Default netclass clearance via clearance_ledger when
    # config is supplied and no custom .kicad_dru clearance rules exist, honoring
    # binding board_min_clearance and preserving named non-Default net_clearances
    # verbatim (mirrors beautify._resolve_beautify_tiers; Codex Blockers 1 & 2).
    if config is not None:
        _bmin_clr = 0.0
        _rules_h = getattr(config, 'rules', None)
        _has_custom_clr_rules = False
        if _rules_h is not None:
            _bm_h = getattr(_rules_h, 'board_min', None) or {}
            _bmin_clr = max(_bmin_clr, float(_bm_h.get('min_clearance', 0.0) or 0.0))
            for _dr in (getattr(_rules_h, 'rules', None) or ()):
                _cons = getattr(_dr, 'constraints', None)
                if isinstance(_cons, dict) and 'clearance' in _cons:
                    _has_custom_clr_rules = True
                    break
        _bmin_clr = max(_bmin_clr, float(getattr(config, 'board_min_clearance', 0.0) or 0.0))
        if _has_custom_clr_rules:
            clearance = max(orig_clearance, _bmin_clr)
        else:
            clearance = max(_resolve_descended_clearance(orig_clearance, config), _bmin_clr)
        _nc_src = net_clearances if net_clearances is not None else getattr(config, 'net_clearances', None)
        if _nc_src:
            net_clearances = {k: max(float(v), _bmin_clr) for k, v in _nc_src.items()}
    board_info = getattr(pcb_data, 'board_info', None)
    copper_layers = list(
        getattr(board_info, 'copper_layers', None) or ['F.Cu', 'B.Cu']
    )
    raw_layers = list(getattr(config, 'layers', None) or copper_layers)
    raw_costs = list(getattr(config, 'layer_costs', None) or [])
    # Respect FORBIDDEN_LAYER_COST (< 0): never place copper onto forbidden layers.
    allowed_layers = []
    layer_cost_map = {}
    for idx, L in enumerate(raw_layers):
        c = float(raw_costs[idx]) if idx < len(raw_costs) else 1.0
        if c < 0.0:
            continue
        allowed_layers.append(L)
        layer_cost_map[L] = c
    if len(allowed_layers) < 2 or max_rounds <= 0:
        return 0, 0, [], [], [], {'hops': 0, 'vias': 0, 'nets': 0, 'saved_bcu_mm': 0.0}
    allowed_set = set(allowed_layers)
    _raw_vc = getattr(config, 'via_cost', 225)
    via_cost_mm = (225.0 if _raw_vc is None else float(_raw_vc)) * float(REFERENCE_GRID_STEP)
    from obstacle_map import point_in_polygon as _pip
    from geometry_utils import segments_intersect as _hop_segs_intersect
    # Per-layer pour polygons (+ optional holes) with bboxes for exact geometric
    # pour checks (replaces blanket layer-name veto so a small local pour on L_dst
    # does not block collapsing an unrelated 2-via hop in open space on L_dst).
    def _build_ring_edges_meta(ring):
        rxs = [pt[0] for pt in ring]
        rys = [pt[1] for pt in ring]
        n_v = len(ring)
        edges = []
        for k in range(n_v):
            ax, ay = ring[k]
            bx, by = ring[(k + 1) % n_v]
            edges.append((
                ax, ay, bx, by,
                ax if ax < bx else bx, ay if ay < by else by,
                bx if ax < bx else ax, by if ay < by else ay,
            ))
        return (min(rxs), min(rys), max(rxs), max(rys)), edges

    def _is_axis_aligned_rect(poly, px0, py0, px1, py1):
        if (len(poly) != 4
                or not (math.isfinite(px0) and math.isfinite(py0)
                        and math.isfinite(px1) and math.isfinite(py1))
                or px0 >= px1 or py0 >= py1):
            return False
        corners = set()
        for k in range(4):
            ax, ay = poly[k]
            bx, by = poly[(k + 1) & 3]
            if (ax != px0 and ax != px1) or (ay != py0 and ay != py1):
                return False
            if ax != bx and ay != by:
                return False
            corners.add((ax, ay))
        return len(corners) == 4

    pour_polys_by_layer = defaultdict(list)
    for z in pour_zones(getattr(pcb_data, 'zones', None)):
        zl = getattr(z, 'layer', None)
        poly = getattr(z, 'polygon', None) or []
        if zl and len(poly) >= 3:
            pbbox, pedges = _build_ring_edges_meta(poly)
            px0, py0, px1, py1 = pbbox
            holes = [h for h in (getattr(z, 'holes', None) or ()) if len(h) >= 3]
            hole_meta = [(h, *_build_ring_edges_meta(h)) for h in holes]
            ring_meta = [(pbbox, pedges)] + [(hb, he) for _, hb, he in hole_meta]
            is_rect = (not holes) and _is_axis_aligned_rect(poly, px0, py0, px1, py1)
            z_clr = float(getattr(z, 'clearance', 0.0) or 0.0)
            z_nid = getattr(z, 'net_id', None)
            pour_polys_by_layer[zl].append(
                (poly, holes, pbbox, z_clr, z_nid, is_rect, ring_meta, hole_meta)
            )

    def _pt_in_filled_zone(x, y, poly, holes, is_rect=False, pbbox=None, hole_meta=None):
        if is_rect and pbbox is not None:
            px0, py0, px1, py1 = pbbox
            if px0 < x < px1 and py0 < y < py1:
                return True
            if x < px0 or x > px1 or y < py0 or y > py1:
                return False
        if not _pip(x, y, poly):
            return False
        if hole_meta is not None:
            for h, (hx0, hy0, hx1, hy1), _ in hole_meta:
                if (hx0 - 1e-9 <= x <= hx1 + 1e-9
                        and hy0 - 1e-9 <= y <= hy1 + 1e-9
                        and _pip(x, y, h)):
                    return False
        else:
            for h in holes:
                if _pip(x, y, h):
                    return False
        return True

    _rules_pour = getattr(config, 'rules', None) if config is not None else None
    _has_rules_pour = (
        _rules_pour is not None
        and hasattr(_rules_pour, 'resolve')
        and hasattr(_rules_pour, 'item_for_net')
    )
    _has_layer_clr_cfg = config is not None and hasattr(config, 'layer_clearance')
    _POUR_REQ_MISS = object()
    _pour_rule_cache = {}  # (s_net_id, layer, z_nid) -> float (successful rule min only; never caches exceptions)

    def _seg_overlaps_pour(s, layer):
        polys = pour_polys_by_layer.get(layer)
        if not polys:
            return False
        x1, y1, x2, y2 = s.start_x, s.start_y, s.end_x, s.end_y
        if not (math.isfinite(x1) and math.isfinite(y1) and math.isfinite(x2) and math.isfinite(y2)):
            return True
        sx0 = x1 if x1 < x2 else x2
        sx1 = x2 if x1 < x2 else x1
        sy0 = y1 if y1 < y2 else y2
        sy1 = y2 if y1 < y2 else y1
        hw = (s.width or 0.0) * 0.5
        snid = s.net_id
        s_nc = float((net_clearances or {}).get(snid, clearance) or clearance)
        s_req = max(clearance, s_nc)
        if _has_layer_clr_cfg:
            s_req = max(s_req, float(config.layer_clearance(layer, s_req) or s_req))
        for poly, holes, pbbox, z_clr, z_nid, is_rect, ring_meta, hole_meta in polys:
            z_nc = (
                float((net_clearances or {}).get(z_nid, clearance) or clearance)
                if z_nid is not None else clearance
            )
            _req_p = max(s_req, z_clr, z_nc)
            if _has_rules_pour and z_nid is not None:
                _rk = (snid, layer, z_nid)
                _rv = _pour_rule_cache.get(_rk, _POUR_REQ_MISS)
                if _rv is _POUR_REQ_MISS:
                    try:
                        _zr_c = _rules_pour.resolve(
                            'clearance',
                            _rules_pour.item_for_net(snid, 'track', layer),
                            _rules_pour.item_for_net(z_nid, 'zone', layer),
                            layer,
                        )
                        _rv = float(_zr_c.min) if (_zr_c is not None and _zr_c.min is not None) else None
                    except Exception:
                        return True
                    _pour_rule_cache[_rk] = _rv
                if _rv is not None:
                    _req_p = max(_req_p, _rv)
            pad_m = hw + _req_p
            if not math.isfinite(pad_m):
                return True
            _bbox_pad = (pad_m if pad_m > 0.0 else 0.0) + 1e-9
            px0, py0, px1, py1 = pbbox
            if sx1 + _bbox_pad < px0 or sx0 - _bbox_pad > px1 or sy1 + _bbox_pad < py0 or sy0 - _bbox_pad > py1:
                continue
            if (_pt_in_filled_zone(x1, y1, poly, holes, is_rect, pbbox, hole_meta)
                    or _pt_in_filled_zone(x2, y2, poly, holes, is_rect, pbbox, hole_meta)
                    or _pt_in_filled_zone(0.5 * (x1 + x2), 0.5 * (y1 + y2), poly, holes, is_rect, pbbox, hole_meta)):
                return True
            # Check swept track capsule against outer boundary edges and hole edges
            sx0_m = sx0 - _bbox_pad
            sx1_m = sx1 + _bbox_pad
            sy0_m = sy0 - _bbox_pad
            sy1_m = sy1 + _bbox_pad
            _need_isect = (pad_m <= 0.0)
            for (rx0, ry0, rx1, ry1), edges in ring_meta:
                if sx1_m < rx0 or sx0_m > rx1 or sy1_m < ry0 or sy0_m > ry1:
                    continue
                for ax, ay, bx, by, ex0, ey0, ex1, ey1 in edges:
                    if sx1_m < ex0 or sx0_m > ex1 or sy1_m < ey0 or sy0_m > ey1:
                        continue
                    if _need_isect:
                        if _hop_segs_intersect(x1, y1, x2, y2, ax, ay, bx, by):
                            return True
                    else:
                        if _seg_seg_min_dist(x1, y1, x2, y2, ax, ay, bx, by) < pad_m:
                            return True
        return False

    def _segs_overlap_pour(segs, layer):
        if not segs or layer not in pour_polys_by_layer:
            return False
        return any(_seg_overlaps_pour(s, layer) for s in segs)

    def _pt_in_pour(x, y, layer):
        polys = pour_polys_by_layer.get(layer)
        if not polys:
            return False
        for poly, holes, pbbox, _zc, _zn, is_rect, _rm, hole_meta in polys:
            px0, py0, px1, py1 = pbbox
            if x < px0 or x > px1 or y < py0 or y > py1:
                continue
            if _pt_in_filled_zone(x, y, poly, holes, is_rect, pbbox, hole_meta):
                return True
        return False

    def _cost_accepts(L_src, L_dst, cand_len, old_len, n_vias_saved,
                      src_poured=None, dst_poured=None):
        c_src = layer_cost_map.get(L_src, 1.0)
        c_dst = layer_cost_map.get(L_dst, 1.0)
        if src_poured is None:
            src_poured = L_src in pour_polys_by_layer
        if dst_poured is None:
            dst_poured = L_dst in pour_polys_by_layer
        # Never push non-poured copper into an actual pour polygon on L_dst
        # (e.g. F.Cu -> B.Cu GND pour), which slices return paths and can starve TH thermals.
        if dst_poured:
            return False
        # Moving to a higher-cost layer (e.g. F.Cu -> B.Cu under default 2L [1.0, 3.0]):
        # - Strictly veto if L_dst carries any pour polygon on the board OR has an
        #   explicit steep user penalty (> 3.5x, e.g. --layer-costs 1 10 / 1 10000).
        # - On unpoured boards with mild default cost (<= 3.5x), accept whenever
        #   eliminating n_vias_saved vias strictly beats the weighted length delta!
        if c_dst > c_src + 1e-9:
            if c_dst > 3.5 + 1e-9 or bool(pour_polys_by_layer.get(L_dst)):
                return False
            cost_delta = c_dst * cand_len - c_src * old_len
            if cost_delta > n_vias_saved * max(0.0, via_cost_mm) * 0.90 + 1e-6:
                return False
            if n_vias_saved >= 2:
                return cand_len <= max(old_len * 1.65 + 6.5, 11.0)
            return cand_len <= old_len * 1.45 + 5.0
        if c_dst < c_src - 1e-9 or (src_poured and not dst_poured):
            # Moving OFF a higher-cost or poured plane region (e.g. B.Cu -> F.Cu):
            # double win (fewer vias + cleaner ground plane); allow wider detour
            # on short 2+-via dips where eliminating 2 vias saves >30mm equiv.
            if n_vias_saved >= 2 and old_len <= 5.0 and not dst_poured:
                return cand_len <= max(old_len * 1.85 + 7.5, 11.0)
            return cand_len <= old_len * 1.65 + 4.0
        # Equal-cost layers with no pour-plane violation:
        # Only restrict 2L F.Cu -> B.Cu when B.Cu actually carries a pour plane.
        if len(copper_layers) == 2 and L_src == 'F.Cu' and L_dst == 'B.Cu' and bool(pour_polys_by_layer.get('B.Cu')):
            if n_vias_saved < 2:
                return False
            return cand_len <= min(6.5, old_len * 1.25 + 1.0)
        if n_vias_saved >= 2 and old_len <= 5.0 and not dst_poured:
            return cand_len <= old_len * 1.65 + 5.0
        return cand_len <= old_len * 1.45 + 4.0

    # Pre-index static board pads once per eliminate_redundant_layer_hops pass
    # (pads never move during hop elimination; eliminates millions of repeated
    # footprint scans & expand_pad_layers calls on large boards).
    _LOC_CELL = 3.0
    _INV_LOC_CELL = 1.0 / _LOC_CELL
    _loc_npth_grid = defaultdict(list)
    _loc_th_pad_grid = defaultdict(list)
    _loc_smd_pad_grid = defaultdict(list)
    for _fp_l in pcb_data.footprints.values():
        for _p_l in _fp_l.pads:
            _px_l = _p_l.global_x
            _py_l = _p_l.global_y
            _bk_l = (int(math.floor(_px_l * _INV_LOC_CELL)),
                     int(math.floor(_py_l * _INV_LOC_CELL)))
            if getattr(_p_l, 'pad_type', '') == 'np_thru_hole':
                _loc_npth_grid[_bk_l].append((
                    _px_l, _py_l, _p_l.net_id, float(getattr(_p_l, 'drill', 0.0) or 0.0),
                ))
            elif pad_is_plated_through(_p_l):
                _loc_th_pad_grid[_bk_l].append((
                    _px_l, _py_l, _p_l.net_id,
                    _p_l.size_x * 0.5, _p_l.size_y * 0.5,
                    float(getattr(_p_l, 'local_clearance', 0.0) or 0.0),
                ))
            else:
                _pls_l = expand_pad_layers(getattr(_p_l, 'layers', None) or (), copper_layers)
                if _pls_l:
                    _rec_l = (
                        _px_l, _py_l, _p_l.net_id,
                        _p_l.size_x * 0.5, _p_l.size_y * 0.5,
                        float(getattr(_p_l, 'local_clearance', 0.0) or 0.0),
                    )
                    for _pl_l in _pls_l:
                        _loc_smd_pad_grid[(_pl_l, _bk_l[0], _bk_l[1])].append(_rec_l)

    # Lazily built spatial indexes for mutable segments and vias; invalidated on
    # every copper commit via _invalidate_caches().
    _loc_copper_idx = [None]  # (seg_grid_by_layer, via_grid)

    def _get_loc_copper_idx():
        cur = _loc_copper_idx[0]
        if cur is not None:
            return cur
        seg_grid = defaultdict(list)
        long_segs = defaultdict(list)
        _floor = math.floor
        for _s_l in pcb_data.segments:
            _l_s = _s_l.layer
            _sx0 = _s_l.start_x
            _sy0 = _s_l.start_y
            _sx1 = _s_l.end_x
            _sy1 = _s_l.end_y
            _minx = min(_sx0, _sx1)
            _maxx = max(_sx0, _sx1)
            _miny = min(_sy0, _sy1)
            _maxy = max(_sy0, _sy1)
            _gx0 = int(_floor(_minx * _INV_LOC_CELL))
            _gx1 = int(_floor(_maxx * _INV_LOC_CELL))
            _gy0 = int(_floor(_miny * _INV_LOC_CELL))
            _gy1 = int(_floor(_maxy * _INV_LOC_CELL))
            _sw_raw = _s_l.width
            _shw_val = (_sw_raw * 0.5) if type(_sw_raw) in (float, int) else None
            _srec = (id(_s_l), _s_l.net_id, _sx0, _sy0, _sx1, _sy1,
                     _minx, _maxx, _miny, _maxy, _shw_val, _s_l)
            if (_gx1 - _gx0 + 1) * (_gy1 - _gy0 + 1) > 64:
                long_segs[_l_s].append(_srec)
            else:
                for _gx in range(_gx0, _gx1 + 1):
                    for _gy in range(_gy0, _gy1 + 1):
                        seg_grid[(_l_s, _gx, _gy)].append(_srec)
        via_grid = defaultdict(list)
        for _v_l in pcb_data.vias:
            _vx = _v_l.x
            _vy = _v_l.y
            _vs_raw = _v_l.size
            _vr_val = (_vs_raw * 0.5) if type(_vs_raw) in (float, int) else None
            via_grid[(int(_floor(_vx * _INV_LOC_CELL)),
                      int(_floor(_vy * _INV_LOC_CELL)))].append(
                (_v_l.net_id, _vx, _vy, _vr_val, _v_l)
            )
        cur = (seg_grid, long_segs, via_grid)
        _loc_copper_idx[0] = cur
        return cur

    import heapq as _loc_heapq
    import numpy as _loc_np
    try:
        from grid_router import (
            GridObstacleMap as _RustLocalOM,
            GridRouter as _RustLocalGR,
            capsule_spans as _rust_capsule_spans,
        )
    except Exception:
        _RustLocalOM = None
        _RustLocalGR = None
        _rust_capsule_spans = None

    _r_loc_shared = None
    if _RustLocalGR is not None:
        try:
            _r_loc_shared = _RustLocalGR(
                via_cost=100000,
                h_weight=1.0,
                turn_cost=50,
                via_proximity_cost=0,
                layer_costs=[1000],
                direction_preference_cost=0,
            )
        except Exception:
            _r_loc_shared = None

    def _local_single_layer_route(ptA, ptB, L_src, L_dst, net_id, w, old_len,
                                  src_poured=None, dst_poured=None, use_rust=True):
        """Fast bounded 8-direction octolinear A* on L_dst inside a tight local
        window around ptA..ptB. Every returned segment is still verified by the
        exact clears() kernel afterward."""
        heapq = _loc_heapq
        span = math.hypot(ptB[0] - ptA[0], ptB[1] - ptA[1])
        if span < 0.15 or span > 45.0:
            return None
        c_src = layer_cost_map.get(L_src, 1.0)
        c_dst = layer_cost_map.get(L_dst, 1.0)
        if src_poured is None:
            src_poured = L_src in pour_polys_by_layer
        if dst_poured is None:
            dst_poured = L_dst in pour_polys_by_layer
        down_cost = (c_dst < c_src - 1e-9) or (src_poured and not dst_poured)
        step = max(0.1, float(getattr(config, 'grid_step', 0.1) or 0.1))
        margin = (min(8.0, max(3.5, span * 0.5)) if down_cost
                  else min(5.0, max(2.5, span * 0.4)))
        x0 = min(ptA[0], ptB[0]) - margin
        x1 = max(ptA[0], ptB[0]) + margin
        y0 = min(ptA[1], ptB[1]) - margin
        y1 = max(ptA[1], ptB[1]) + margin
        nx = int(math.ceil((x1 - x0) / step)) + 1
        ny = int(math.ceil((y1 - y0) / step)) + 1
        cap_cells = 18000 if down_cost else 12000
        if nx * ny > cap_cells:
            step = max(step, math.sqrt((x1 - x0) * (y1 - y0) / (cap_cells * 0.75)))
            nx = int(math.ceil((x1 - x0) / step)) + 1
            ny = int(math.ceil((y1 - y0) / step)) + 1

        def to_g(px, py):
            return (int(round((px - x0) / step)), int(round((py - y0) / step)))

        def to_w(gx, gy):
            return (round(x0 + gx * step, 4), round(y0 + gy * step, 4))

        sg = to_g(ptA[0], ptA[1])
        gg = to_g(ptB[0], ptB[1])
        if sg == gg:
            return None

        def oct_h(a, b):
            dx = abs(a[0] - b[0])
            dy = abs(a[1] - b[1])
            return max(dx, dy) + 0.41421356 * min(dx, dy)

        max_g_cost = (
            (min(max(old_len * 1.85 + 7.5, 11.0) if old_len <= 5.0 else old_len * 1.65 + 4.0,
                 old_len + 16.0) if down_cost
             else min(old_len * 1.65 + 5.0 if old_len <= 5.0 else old_len * 1.45 + 3.0,
                      old_len + 12.0)) / step
        )
        # Safe pre-A* octile lower-bound reject before collecting obstacles
        if oct_h(sg, gg) > max_g_cost + 1e-6:
            return None

        # Pre-collect local foreign obstacles on L_dst via spatial indexes
        base_clr = clearance
        if net_clearances:
            base_clr = max(base_clr, net_clearances.get(net_id, clearance))
        if config is not None and hasattr(config, 'layer_clearance'):
            base_clr = config.layer_clearance(L_dst, base_clr)

        seg_grid, long_segs, via_grid = _get_loc_copper_idx()
        hw_w = w * 0.5

        # Local foreign segments on L_dst (exact 1.5mm margin)
        loc_segs = []
        _sx0 = int(math.floor((x0 - 1.5) * _INV_LOC_CELL))
        _sx1 = int(math.floor((x1 + 1.5) * _INV_LOC_CELL))
        _sy0 = int(math.floor((y0 - 1.5) * _INV_LOC_CELL))
        _sy1 = int(math.floor((y1 + 1.5) * _INV_LOC_CELL))
        _seen_s = set()
        _seg_cands = []
        for _gx in range(_sx0, _sx1 + 1):
            for _gy in range(_sy0, _sy1 + 1):
                _sbkt = seg_grid.get((L_dst, _gx, _gy))
                if _sbkt:
                    _seg_cands.extend(_sbkt)
        _slong = long_segs.get(L_dst)
        if _slong:
            _seg_cands.extend(_slong)
        _sx_lo = x0 - 1.5
        _sx_hi = x1 + 1.5
        _sy_lo = y0 - 1.5
        _sy_hi = y1 + 1.5
        for _sid, _snid, _ssx, _ssy, _sex, _sey, _sminx, _smaxx, _sminy, _smaxy, _shw, _sobj in _seg_cands:
            if _snid == net_id or _sid in _seen_s:
                continue
            _seen_s.add(_sid)
            if _smaxx < _sx_lo or _sminx > _sx_hi or _smaxy < _sy_lo or _sminy > _sy_hi:
                continue
            sc = max(base_clr, (net_clearances.get(_snid, base_clr) if net_clearances else base_clr))
            _shw_use = (_sobj.width * 0.5) if _shw is None else _shw
            loc_segs.append((_ssx, _ssy, _sex, _sey, sc + _shw_use + hw_w))

        # Local foreign vias (exact 1.5mm margin)
        loc_vias = []
        for _gx in range(_sx0, _sx1 + 1):
            for _gy in range(_sy0, _sy1 + 1):
                for _vnid, _vx, _vy, _vr, _vobj in via_grid.get((_gx, _gy), ()):
                    if _vnid == net_id:
                        continue
                    if _vx < _sx_lo or _vx > _sx_hi or _vy < _sy_lo or _vy > _sy_hi:
                        continue
                    vc = max(base_clr, (net_clearances.get(_vnid, base_clr) if net_clearances else base_clr))
                    _vr_use = (_vobj.size * 0.5) if _vr is None else _vr
                    loc_vias.append((_vx, _vy, vc + _vr_use + hw_w))

        # Local NPTH pads (exact 2.0mm margin)
        _nx0 = int(math.floor((x0 - 2.0) * _INV_LOC_CELL))
        _nx1 = int(math.floor((x1 + 2.0) * _INV_LOC_CELL))
        _ny0 = int(math.floor((y0 - 2.0) * _INV_LOC_CELL))
        _ny1 = int(math.floor((y1 + 2.0) * _INV_LOC_CELL))
        _npth_base = max(base_clr, 0.25)
        for _gx in range(_nx0, _nx1 + 1):
            for _gy in range(_ny0, _ny1 + 1):
                for px, py, pnid, pdr in _loc_npth_grid.get((_gx, _gy), ()):
                    if pnid == net_id and pnid != 0:
                        continue
                    if px < x0 - 2.0 or px > x1 + 2.0 or py < y0 - 2.0 or py > y1 + 2.0:
                        continue
                    loc_vias.append((px, py, _npth_base + pdr * 0.5 + hw_w))

        # Local foreign TH + L_dst SMD pads (exact 3.0mm margin)
        loc_pads = []
        _px0 = int(math.floor((x0 - 3.0) * _INV_LOC_CELL))
        _px1 = int(math.floor((x1 + 3.0) * _INV_LOC_CELL))
        _py0 = int(math.floor((y0 - 3.0) * _INV_LOC_CELL))
        _py1 = int(math.floor((y1 + 3.0) * _INV_LOC_CELL))
        for _gx in range(_px0, _px1 + 1):
            for _gy in range(_py0, _py1 + 1):
                for px, py, pnid, hsx, hsy, lclr in _loc_th_pad_grid.get((_gx, _gy), ()):
                    if pnid == net_id and pnid != 0:
                        continue
                    if px < x0 - 3.0 or px > x1 + 3.0 or py < y0 - 3.0 or py > y1 + 3.0:
                        continue
                    pc = max(base_clr, (net_clearances.get(pnid, base_clr) if net_clearances else base_clr), lclr)
                    loc_pads.append((px, py, hsx + pc + hw_w, hsy + pc + hw_w))
                for px, py, pnid, hsx, hsy, lclr in _loc_smd_pad_grid.get((L_dst, _gx, _gy), ()):
                    if pnid == net_id and pnid != 0:
                        continue
                    if px < x0 - 3.0 or px > x1 + 3.0 or py < y0 - 3.0 or py > y1 + 3.0:
                        continue
                    pc = max(base_clr, (net_clearances.get(pnid, base_clr) if net_clearances else base_clr), lclr)
                    loc_pads.append((px, py, hsx + pc + hw_w, hsy + pc + hw_w))

        np = _loc_np
        inv_step = 1.0 / step
        max_exp = 4500 if down_cost else 3500
        def _clip_spans_to_win(sp_arr):
            if len(sp_arr) == 0:
                return sp_arr
            m_w = (sp_arr[:, 0] >= 0) & (sp_arr[:, 0] < nx) & (sp_arr[:, 2] >= 0) & (sp_arr[:, 1] < ny)
            if not np.any(m_w):
                return sp_arr[:0]
            out_sp = sp_arr[m_w].copy()
            np.maximum(out_sp[:, 1], 0, out=out_sp[:, 1])
            np.minimum(out_sp[:, 2], ny - 1, out=out_sp[:, 2])
            return out_sp[out_sp[:, 1] <= out_sp[:, 2]]

        def _gpath_to_segs(gp):
            simplified = [gp[0]]
            for k_s in range(1, len(gp) - 1):
                p0_s = simplified[-1]
                p1_s = gp[k_s]
                p2_s = gp[k_s + 1]
                if (p1_s[0] - p0_s[0]) * (p2_s[1] - p1_s[1]) == (p1_s[1] - p0_s[1]) * (p2_s[0] - p1_s[0]):
                    continue
                simplified.append(p1_s)
            simplified.append(gp[-1])
            wpts = [ptA] + [to_w(gx_s, gy_s) for gx_s, gy_s in simplified[1:-1]] + [ptB]
            return _pts_to_segs(wpts, w, L_dst, net_id)

        gpath = None
        _om_local_2d = None

        # Fast Rust span-rasterized 1-layer A* backend (single bulk FFI call)
        if use_rust and _RustLocalOM is not None and _RustLocalGR is not None and _rust_capsule_spans is not None:
            try:
                om = _RustLocalOM(1)
                _om_local_2d = om
                if hasattr(om, 'stamp_local_2d_obstacles'):
                    om.stamp_local_2d_obstacles(loc_segs, loc_vias, loc_pads, x0, y0, nx, ny, step)
                else:
                    raise RuntimeError("legacy fallback")
                om.set_source_target_cells_batch([(sg[0], sg[1], 0), (gg[0], gg[1], 0)])

                # Quick trapped-endpoint check via Rust O(1) lookup (other_pt is exempt as source/target)
                def _rust_has_open_nb(pt, other_pt):
                    px_i, py_i = pt
                    for dxi, dyi in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                        nx_i, ny_i = px_i + dxi, py_i + dyi
                        if 0 <= nx_i < nx and 0 <= ny_i < ny:
                            if (nx_i, ny_i) == other_pt or not om.is_blocked(nx_i, ny_i, 0):
                                if dxi == 0 or dyi == 0 or not (om.is_blocked(px_i + dxi, py_i, 0) and om.is_blocked(px_i, py_i + dyi, 0)):
                                    return True
                    return False

                if not _rust_has_open_nb(sg, gg) or not _rust_has_open_nb(gg, sg):
                    return None

                r_loc = _r_loc_shared if _r_loc_shared is not None else _RustLocalGR(
                    via_cost=100000,
                    h_weight=1.0,
                    turn_cost=50,
                    via_proximity_cost=0,
                    layer_costs=[1000],
                    direction_preference_cost=0,
                )
                if hasattr(r_loc, 'route_path_only'):
                    rpath, _riters = r_loc.route_path_only(
                        om, [(sg[0], sg[1], 0)], [(gg[0], gg[1], 0)], max_exp
                    )
                else:
                    rpath, _riters, _ = r_loc.route_with_frontier(
                        om, [(sg[0], sg[1], 0)], [(gg[0], gg[1], 0)], max_exp
                    )
                if not rpath or len(rpath) < 2:
                    # Only skip legacy Python A* when Rust proved the identical 8-connected
                    # grid has no path (exhausted frontier); on iter-cap, fall back to legacy.
                    if hasattr(r_loc, "last_search_exhausted") and r_loc.last_search_exhausted():
                        return None
                else:
                    # Verify local bounds, diagonal squeeze, exact max_g_cost, and exact clears()
                    g_cost = 0.0
                    prev_dir = None
                    ok_rp = True
                    rp_pts = [(p[0], p[1]) for p in rpath]
                    for k_rp in range(len(rp_pts) - 1):
                        ax_r, ay_r = rp_pts[k_rp]
                        bx_r, by_r = rp_pts[k_rp + 1]
                        if not (0 <= bx_r < nx and 0 <= by_r < ny):
                            ok_rp = False
                            break
                        dx_r, dy_r = bx_r - ax_r, by_r - ay_r
                        if dx_r != 0 and dy_r != 0:
                            if om.is_blocked(ax_r + dx_r, ay_r, 0) and om.is_blocked(ax_r, ay_r + dy_r, 0):
                                ok_rp = False
                                break
                            g_cost += 1.41421356
                        else:
                            g_cost += 1.0
                        cur_dir = (dx_r, dy_r)
                        if prev_dir is not None and cur_dir != prev_dir:
                            g_cost += 0.05
                        prev_dir = cur_dir
                        if g_cost > max_g_cost + 1e-6:
                            ok_rp = False
                            break
                    if ok_rp:
                        _rust_segs = _gpath_to_segs(rp_pts)
                        if _rust_segs and all(
                            clears(_rs.start_x, _rs.start_y, _rs.end_x, _rs.end_y, L_dst, net_id, w)
                            for _rs in _rust_segs
                        ):
                            return _rust_segs
                        # Exact clears() or cost rejected Rust's 0.025-turn path: fall through
                        # to legacy Python A* (0.050-turn) instead of dropping the candidate!
            except Exception:
                gpath = None

        if gpath is None and _om_local_2d is not None and hasattr(_om_local_2d, 'route_local_2d_exact'):
            gpath = _om_local_2d.route_local_2d_exact(
                int(sg[0]), int(sg[1]), int(gg[0]), int(gg[1]),
                int(nx), int(ny), float(max_g_cost), int(max_exp),
            )
            if gpath is None:
                return None

        if gpath is None:
            blocked_arr = np.zeros((nx, ny), dtype=bool)
            gx_coords = x0 + np.arange(nx, dtype=np.float64) * step
            gy_coords = y0 + np.arange(ny, dtype=np.float64) * step

            for vx, vy, r in loc_vias:
                ix0 = max(0, int(math.floor((vx - r - x0) * inv_step)))
                ix1 = min(nx, int(math.ceil((vx + r - x0) * inv_step)) + 1)
                iy0 = max(0, int(math.floor((vy - r - y0) * inv_step)))
                iy1 = min(ny, int(math.ceil((vy + r - y0) * inv_step)) + 1)
                if ix0 < ix1 and iy0 < iy1:
                    dx = gx_coords[ix0:ix1] - vx
                    dy = gy_coords[iy0:iy1] - vy
                    blocked_arr[ix0:ix1, iy0:iy1] |= (dx[:, None] * dx[:, None] + dy[None, :] * dy[None, :]) < (r * r)

            for cx, cy, rx, ry in loc_pads:
                ix0 = max(0, int(math.floor((cx - rx - x0) * inv_step)))
                ix1 = min(nx, int(math.ceil((cx + rx - x0) * inv_step)) + 1)
                iy0 = max(0, int(math.floor((cy - ry - y0) * inv_step)))
                iy1 = min(ny, int(math.ceil((cy + ry - y0) * inv_step)) + 1)
                if ix0 < ix1 and iy0 < iy1:
                    mx = np.abs(gx_coords[ix0:ix1] - cx) < rx
                    my = np.abs(gy_coords[iy0:iy1] - cy) < ry
                    blocked_arr[ix0:ix1, iy0:iy1] |= mx[:, None] & my[None, :]

            for ax, ay, bx, by, r in loc_segs:
                ix0 = max(0, int(math.floor((min(ax, bx) - r - x0) * inv_step)))
                ix1 = min(nx, int(math.ceil((max(ax, bx) + r - x0) * inv_step)) + 1)
                iy0 = max(0, int(math.floor((min(ay, by) - r - y0) * inv_step)))
                iy1 = min(ny, int(math.ceil((max(ay, by) + r - y0) * inv_step)) + 1)
                if ix0 < ix1 and iy0 < iy1:
                    sx_c = gx_coords[ix0:ix1][:, None]
                    sy_c = gy_coords[iy0:iy1][None, :]
                    svx, svy = bx - ax, by - ay
                    l2 = svx * svx + svy * svy
                    if l2 <= 0.0:
                        d2 = (sx_c - ax) ** 2 + (sy_c - ay) ** 2
                    else:
                        t = ((sx_c - ax) * svx + (sy_c - ay) * svy) / l2
                        np.clip(t, 0.0, 1.0, out=t)
                        d2 = (sx_c - (ax + t * svx)) ** 2 + (sy_c - (ay + t * svy)) ** 2
                    blocked_arr[ix0:ix1, iy0:iy1] |= d2 < (r * r)

            if 0 <= sg[0] < nx and 0 <= sg[1] < ny:
                blocked_arr[sg[0], sg[1]] = False
            if 0 <= gg[0] < nx and 0 <= gg[1] < ny:
                blocked_arr[gg[0], gg[1]] = False
            blk_grid = blocked_arr.tolist()

            def is_blocked(gx, gy):
                return gx < 0 or gx >= nx or gy < 0 or gy >= ny or blk_grid[gx][gy]

            DIRS = ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                    (1, 1, 1.41421356), (1, -1, 1.41421356),
                    (-1, 1, 1.41421356), (-1, -1, 1.41421356))

            pq = [(oct_h(sg, gg), 0.0, sg, -1)]
            best_g = {sg: 0.0}
            came = {}
            expansions = 0
            found = False
            while pq and expansions < max_exp:
                _f, g, cur, pdir = heapq.heappop(pq)
                if g > best_g.get(cur, 1e18) + 1e-6:
                    continue
                if cur == gg:
                    found = True
                    break
                expansions += 1
                cx, cy = cur
                for di, (dx, dy, dc) in enumerate(DIRS):
                    nb = (cx + dx, cy + dy)
                    if is_blocked(nb[0], nb[1]):
                        continue
                    if dx != 0 and dy != 0:
                        if is_blocked(cx + dx, cy) and is_blocked(cx, cy + dy):
                            continue
                    ng = g + dc + (0.05 if (pdir >= 0 and pdir != di) else 0.0)
                    if ng > max_g_cost:
                        continue
                    if ng + 1e-6 < best_g.get(nb, 1e18):
                        best_g[nb] = ng
                        came[nb] = cur
                        heapq.heappush(pq, (ng + oct_h(nb, gg), ng, nb, di))
            if not found:
                return None

            gpath = []
            node = gg
            while node != sg:
                gpath.append(node)
                node = came[node]
            gpath.append(sg)
            gpath.reverse()

        # Merge collinear grid steps
        simplified = [gpath[0]]
        for k in range(1, len(gpath) - 1):
            p0 = simplified[-1]
            p1 = gpath[k]
            p2 = gpath[k + 1]
            if (p1[0] - p0[0]) * (p2[1] - p1[1]) == (p1[1] - p0[1]) * (p2[0] - p1[0]):
                continue
            simplified.append(p1)
        simplified.append(gpath[-1])

        wpts = [ptA] + [to_w(gx, gy) for gx, gy in simplified[1:-1]] + [ptB]
        return _pts_to_segs(wpts, w, L_dst, net_id)

    _hop_own_npth_caps_by_net = {}
    if getattr(pcb_data, 'pads_by_net', None):
        from kicad_parser import pad_drill_capsule as _pdc_hop_npth
        for _pads_n in pcb_data.pads_by_net.values():
            for _pad_n in _pads_n:
                if getattr(_pad_n, 'pad_type', '') != 'np_thru_hole':
                    continue
                (_ax_n, _ay_n), (_bx_n, _by_n), _rad_n = _pdc_hop_npth(_pad_n)
                if _rad_n > 0.0:
                    _hop_own_npth_caps_by_net.setdefault(getattr(_pad_n, 'net_id', 0), []).append(
                        (_ax_n, _ay_n, _bx_n, _by_n, _rad_n)
                    )
    clears = _make_exact_segment_clearance_checker(
        pcb_data, clearance=clearance, net_clearances=net_clearances,
        board_edge_clearance=_eff_edge_clr, config=config,
        npth_clearance_override=_eff_npth_clr,
        own_npth_caps_by_net=_hop_own_npth_caps_by_net)
    with _trust_foreign_seg_cache(pcb_data):

        # 1-to-1 mapping from board objects to writable result entries (Codex C):
        # supports both shared object identity AND copied writable entries without
        # touching is_existing_route rows or misclassifying ambiguous input copper.
        from collections import Counter as _HCounter
        _ex_seg_ids = set()
        _ex_via_ids = set()
        _ex_seg_uuids = set()
        _ex_via_uuids = set()
        _wl_segs = []
        _wl_vias = []
        for r in (results or ()):
            if r.get('is_existing_route'):
                for s in r.get('new_segments') or []:
                    _ex_seg_ids.add(id(s))
                    if getattr(s, 'uuid', None):
                        _ex_seg_uuids.add(s.uuid)
                for v in r.get('new_vias') or []:
                    _ex_via_ids.add(id(v))
                    if getattr(v, 'uuid', None):
                        _ex_via_uuids.add(v.uuid)
            else:
                for s in r.get('new_segments') or []:
                    _wl_segs.append(s)
                for v in r.get('new_vias') or []:
                    _wl_vias.append(v)

        def _h_seg_sig(s):
            a = (round(s.start_x, 6), round(s.start_y, 6))
            b = (round(s.end_x, 6), round(s.end_y, 6))
            return (min(a, b), max(a, b), s.layer, round(s.width or 0.0, 6), s.net_id)

        def _h_via_sig(v):
            return (v.net_id, round(v.x, 6), round(v.y, 6),
                    round(getattr(v, 'size', 0.0) or 0.0, 6),
                    round(getattr(v, 'drill', 0.0) or 0.0, 6),
                    tuple(sorted(getattr(v, 'layers', None) or ())))

        board_seg_to_wl = {}
        _claimed_wl_seg = set()
        _b_seg_by_id = {id(s): s for s in pcb_data.segments}
        for ws in _wl_segs:
            if id(ws) in _b_seg_by_id and id(ws) not in _ex_seg_ids:
                board_seg_to_wl[id(ws)] = id(ws)
                _claimed_wl_seg.add(id(ws))
        _wl_seg_uuid = defaultdict(list)
        for ws in _wl_segs:
            if id(ws) not in _claimed_wl_seg and getattr(ws, 'uuid', None):
                _wl_seg_uuid[ws.uuid].append(ws)
        for bs in pcb_data.segments:
            if id(bs) in board_seg_to_wl or id(bs) in _ex_seg_ids:
                continue
            bu = getattr(bs, 'uuid', None)
            if bu and bu not in _ex_seg_uuids and _wl_seg_uuid.get(bu):
                ws = _wl_seg_uuid[bu].pop()
                board_seg_to_wl[id(bs)] = id(ws)
                _claimed_wl_seg.add(id(ws))
        _wl_seg_sig_map = defaultdict(list)
        for ws in _wl_segs:
            if id(ws) not in _claimed_wl_seg and (not keep_input_copper or not getattr(ws, 'uuid', None)):
                _wl_seg_sig_map[_h_seg_sig(ws)].append(ws)
        _unm_b_segs = [bs for bs in pcb_data.segments
                       if id(bs) not in board_seg_to_wl and id(bs) not in _ex_seg_ids
                       and (not keep_input_copper or not getattr(bs, 'uuid', None))
                       and not _locked(bs)]
        _unm_b_seg_cnt = _HCounter(_h_seg_sig(bs) for bs in _unm_b_segs)
        for bs in _unm_b_segs:
            sg = _h_seg_sig(bs)
            cands_w = _wl_seg_sig_map.get(sg)
            if cands_w and _unm_b_seg_cnt[sg] <= len(cands_w):
                bs_u = getattr(bs, 'uuid', None)
                match_idx = next((idx_w for idx_w, ws in enumerate(cands_w)
                                  if not (bs_u and getattr(ws, 'uuid', None) and bs_u != ws.uuid)), None)
                if match_idx is not None:
                    ws = cands_w.pop(match_idx)
                    board_seg_to_wl[id(bs)] = id(ws)
                    _claimed_wl_seg.add(id(ws))
                    _unm_b_seg_cnt[sg] -= 1

        board_via_to_wl = {}
        _claimed_wl_via = set()
        _b_via_by_id = {id(v): v for v in pcb_data.vias}
        for wv in _wl_vias:
            if id(wv) in _b_via_by_id and id(wv) not in _ex_via_ids:
                board_via_to_wl[id(wv)] = id(wv)
                _claimed_wl_via.add(id(wv))
        _wl_via_uuid = defaultdict(list)
        for wv in _wl_vias:
            if id(wv) not in _claimed_wl_via and getattr(wv, 'uuid', None):
                _wl_via_uuid[wv.uuid].append(wv)
        for bv in pcb_data.vias:
            if id(bv) in board_via_to_wl or id(bv) in _ex_via_ids:
                continue
            bu = getattr(bv, 'uuid', None)
            if bu and bu not in _ex_via_uuids and _wl_via_uuid.get(bu):
                wv = _wl_via_uuid[bu].pop()
                board_via_to_wl[id(bv)] = id(wv)
                _claimed_wl_via.add(id(wv))
        _wl_via_sig_map = defaultdict(list)
        for wv in _wl_vias:
            if id(wv) not in _claimed_wl_via and (not keep_input_copper or not getattr(wv, 'uuid', None)):
                _wl_via_sig_map[_h_via_sig(wv)].append(wv)
        _unm_b_vias = [bv for bv in pcb_data.vias
                       if id(bv) not in board_via_to_wl and id(bv) not in _ex_via_ids
                       and (not keep_input_copper or not getattr(bv, 'uuid', None))
                       and not _locked(bv)]
        _unm_b_via_cnt = _HCounter(_h_via_sig(bv) for bv in _unm_b_vias)
        for bv in _unm_b_vias:
            vg = _h_via_sig(bv)
            cands_v = _wl_via_sig_map.get(vg)
            if cands_v and _unm_b_via_cnt[vg] <= len(cands_v):
                bv_u = getattr(bv, 'uuid', None)
                match_idx = next((idx_v for idx_v, wv in enumerate(cands_v)
                                  if not (bv_u and getattr(wv, 'uuid', None) and bv_u != wv.uuid)), None)
                if match_idx is not None:
                    wv = cands_v.pop(match_idx)
                    board_via_to_wl[id(bv)] = id(wv)
                    _claimed_wl_via.add(id(wv))
                    _unm_b_via_cnt[vg] -= 1

        routed_seg_ids = set(board_seg_to_wl.keys())
        routed_via_ids = set(board_via_to_wl.keys())

        zoned_nets = {z.net_id for z in pour_zones(getattr(pcb_data, 'zones', None))}
        skip_set = set(skip_net_ids or ())

        orig_segs_to_remove: List[Segment] = []
        orig_vias_to_remove: List[Via] = []
        added_all: List[Segment] = []
        removed_routed_seg_ids = set()
        removed_routed_via_ids = set()
        hops_total = 0
        vias_total = 0
        nets_changed = set()
        saved_bcu_mm = 0.0

        def _invalidate_caches():
            _loc_copper_idx[0] = None
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if hasattr(pcb_data, '_foreign_via_arr_cache'):
                pcb_data._foreign_via_arr_cache = None
            bump_copper_epoch(pcb_data)

        def _seg_len(s):
            return math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)

        def _pts_to_segs(pts, w, layer, net_id):
            out = []
            for k in range(len(pts) - 1):
                ax, ay = pts[k]
                bx, by = pts[k + 1]
                if math.hypot(bx - ax, by - ay) < 1e-6:
                    continue
                out.append(Segment(start_x=ax, start_y=ay, end_x=bx, end_y=by,
                                   width=w, layer=layer, net_id=net_id))
            return out

        def _resolve_dst_layer_width(_nid, _l_dst, _fallback_w):
            """Resolve legal destination-layer track width (Codex R2 P1 #4):
            respects config.get_net_track_width (netclass/power/coplanar/layer_widths)
            and board_info.min_track_width so uphill/cross-layer moves never emit
            undersized tracks on wider-floor layers."""
            _w = float(_fallback_w or 0.0)
            if config is not None:
                if hasattr(config, 'get_net_track_width'):
                    try:
                        _ntw = float(config.get_net_track_width(_nid, _l_dst) or 0.0)
                        if _ntw > _w:
                            _w = _ntw
                    except Exception:
                        pass
                _lw_map = getattr(config, 'layer_widths', None) or {}
                _nlw_map = (getattr(config, 'net_layer_widths', None) or {}).get(_nid) or {}
                _cpw_map = getattr(config, 'coplanar_layer_widths', None) or {}
                _cpw_nets = getattr(config, 'coplanar_net_ids', None) or ()
                for _cand_w in (_nlw_map.get(_l_dst), _lw_map.get(_l_dst),
                                _cpw_map.get(_l_dst) if _nid in _cpw_nets else None):
                    if _cand_w and float(_cand_w) > _w:
                        _w = float(_cand_w)
            _b_min_tw = float(getattr(board_info, 'min_track_width', 0.0) or 0.0) if board_info is not None else 0.0
            if _b_min_tw > _w:
                _w = _b_min_tw
            return _w

        def _same_net_clean(cand_segs, dst_segs, anchor_pts):
            """Ensure new segments on L_dst don't cross or overlap non-incident
            same-net copper on L_dst (avoids creating closed loops)."""
            if not dst_segs:
                return True
            anchor_r = 0.08
            _snc_m = tol + 1e-6
            for cs in cand_segs:
                _cx0, _cx1 = (cs.start_x, cs.end_x) if cs.start_x <= cs.end_x else (cs.end_x, cs.start_x)
                _cy0, _cy1 = (cs.start_y, cs.end_y) if cs.start_y <= cs.end_y else (cs.end_y, cs.start_y)
                _cx0 -= _snc_m; _cx1 += _snc_m; _cy0 -= _snc_m; _cy1 += _snc_m
                for ds in dst_segs:
                    if ((ds.start_x if ds.start_x > ds.end_x else ds.end_x) < _cx0
                            or (ds.start_x if ds.start_x < ds.end_x else ds.end_x) > _cx1
                            or (ds.start_y if ds.start_y > ds.end_y else ds.end_y) < _cy0
                            or (ds.start_y if ds.start_y < ds.end_y else ds.end_y) > _cy1):
                        continue
                    # Allow contact near anchor points (where the hop attaches)
                    d_min = _seg_seg_min_dist(cs.start_x, cs.start_y, cs.end_x, cs.end_y,
                                              ds.start_x, ds.start_y, ds.end_x, ds.end_y)
                    x_hit = segments_intersect(cs.start_x, cs.start_y, cs.end_x, cs.end_y,
                                               ds.start_x, ds.start_y, ds.end_x, ds.end_y)
                    if d_min > tol and not x_hit:
                        continue
                    # Touching ds is OK only if every contact lies at an anchor
                    # endpoint of cs and ds is incident to that anchor.
                    cs_ends_near_anchor = (
                        any(math.hypot(cs.start_x - ax, cs.start_y - ay) <= anchor_r
                            for ax, ay in anchor_pts)
                        and _pt_seg(cs.start_x, cs.start_y,
                                    ds.start_x, ds.start_y, ds.end_x, ds.end_y) <= tol
                    ) or (
                        any(math.hypot(cs.end_x - ax, cs.end_y - ay) <= anchor_r
                            for ax, ay in anchor_pts)
                        and _pt_seg(cs.end_x, cs.end_y,
                                    ds.start_x, ds.start_y, ds.end_x, ds.end_y) <= tol
                    )
                    if not cs_ends_near_anchor:
                        return False
                    # Also reject collinear/fold-back overlap (in either direction)
                    # or interior crossing away from an anchor.
                    mid_cs_x = 0.5 * (cs.start_x + cs.end_x)
                    mid_cs_y = 0.5 * (cs.start_y + cs.end_y)
                    mid_ds_x = 0.5 * (ds.start_x + ds.end_x)
                    mid_ds_y = 0.5 * (ds.start_y + ds.end_y)
                    if (_pt_seg(mid_cs_x, mid_cs_y, ds.start_x, ds.start_y, ds.end_x, ds.end_y) <= tol
                            or _pt_seg(mid_ds_x, mid_ds_y, cs.start_x, cs.start_y, cs.end_x, cs.end_y) <= tol):
                        return False
                    if segments_intersect(cs.start_x, cs.start_y, cs.end_x, cs.end_y,
                                          ds.start_x, ds.start_y, ds.end_x, ds.end_y):
                        xp = _seg_cross_point(cs.start_x, cs.start_y, cs.end_x, cs.end_y,
                                              ds.start_x, ds.start_y, ds.end_x, ds.end_y)
                        if xp is not None:
                            if not any(math.hypot(xp[0] - ax, xp[1] - ay) <= anchor_r
                                       for ax, ay in anchor_pts):
                                return False
            return True

        from check_weird import via_support_parts_batch as _vsp_batch_vso

        def _via_support_ok(trial_segs, trial_vias, net_pads, before_sup):
            cand_vias = [v for v in trial_vias if before_sup.get(id(v), 0) >= 1]
            if not cand_vias:
                return True
            # Codex M2/M3: restrict Rust/batch path to concrete Via/Segment
            # instances and fall back to sequential via_support_parts on any
            # exception to preserve exact short-circuit and proxy parity.
            if (all(type(v) is Via for v in cand_vias)
                    and all(type(sg) is Segment for sg in trial_segs)):
                try:
                    parts = _vsp_batch_vso(cand_vias, trial_segs, net_pads, [], copper_layers)
                    for v, (span, fixed, by_seg) in zip(cand_vias, parts):
                        if len(span) < 2:
                            continue
                        b = before_sup.get(id(v), 0)
                        sup = set(fixed) | set(by_seg.values())
                        if min(len(sup), 2) < min(b, 2):
                            return False
                    return True
                except Exception:
                    pass
            for v in cand_vias:
                b = before_sup.get(id(v), 0)
                span, fixed, by_seg = via_support_parts(v, trial_segs, net_pads, [], copper_layers)
                if len(span) < 2:
                    continue
                sup = set(fixed) | set(by_seg.values())
                if min(len(sup), 2) < min(b, 2):
                    return False
            return True

        _dec_pad_cache = {}
        from net_queries import expand_pad_layers as _dec_expand_pl
        from connectivity import COINCIDENCE_TOL as _DEC_TOL

        def _dangling_end_count(segs_list, vias_list, pads_list):
            """Count degree-1 segment endpoints not anchored to a pad, via, or
            same-layer T-junction (mirrors StrictRemovalModel._is_dangle)."""
            from connectivity import endpoint_reaches_pad, lands_on_interior
            deg = defaultdict(list)
            by_layer_segs = defaultdict(list)
            for idx, s in enumerate(segs_list):
                by_layer_segs[s.layer].append((idx, s))
                if getattr(s, 'graphic', False):
                    continue
                deg[_rk_node(s.layer, s.start_x, s.start_y)].append((idx, s.start_x, s.start_y))
                deg[_rk_node(s.layer, s.end_x, s.end_y)].append((idx, s.end_x, s.end_y))
            _vmeta_d = [(v.x, v.y, (getattr(v, 'size', 0.6) or 0.6) * 0.5) for v in vias_list]
            _pmeta_d = []
            for p in pads_list:
                if getattr(p, 'pad_type', '') == 'np_thru_hole':
                    continue
                pid = id(p)
                ent = _dec_pad_cache.get(pid)
                if ent is None:
                    pl = frozenset(_dec_expand_pl(list(getattr(p, 'layers', None) or ()), copper_layers))
                    bx0, by0, bx1, by1 = _pad_copper_bbox(p)
                    ent = (p, bx0, by0, bx1, by1, pl)
                    _dec_pad_cache[pid] = ent
                if ent[5]:
                    _pmeta_d.append(ent)
            dangles = 0
            for _nk, hits in deg.items():
                if len(hits) != 1:
                    continue
                idx, x, y = hits[0]
                s = segs_list[idx]
                half = (s.width or 0.0) / 2.0
                anchored = False
                for vx, vy, vr in _vmeta_d:
                    rv = vr + half
                    if abs(x - vx) < rv and abs(y - vy) < rv and math.hypot(x - vx, y - vy) < rv:
                        anchored = True
                        break
                if not anchored:
                    _m = (half if half > _DEC_TOL else _DEC_TOL) + 1e-4
                    sl = s.layer
                    for p, bx0, by0, bx1, by1, pl in _pmeta_d:
                        if sl in pl and bx0 - _m <= x <= bx1 + _m and by0 - _m <= y <= by1 + _m:
                            if endpoint_reaches_pad(x, y, half, (sl,), p, unflashed_hole_only=True):
                                anchored = True
                                break
                if not anchored:
                    ends = ((s.start_x, s.start_y), (s.end_x, s.end_y))
                    for k, o in by_layer_segs.get(s.layer, ()):
                        if k == idx:
                            continue
                        _ow_m = max(tol, (o.width or 0.0) / 2.0 + 0.025)
                        if (x < (o.start_x if o.start_x < o.end_x else o.end_x) - _ow_m
                                or x > (o.end_x if o.start_x < o.end_x else o.start_x) + _ow_m
                                or y < (o.start_y if o.start_y < o.end_y else o.end_y) - _ow_m
                                or y > (o.end_y if o.start_y < o.end_y else o.start_y) + _ow_m):
                            continue
                        if any((abs(o.start_x - ax) < tol and abs(o.start_y - ay) < tol) or
                               (abs(o.end_x - ax) < tol and abs(o.end_y - ay) < tol)
                               for ax, ay in ends):
                            continue
                        dx, dy = o.end_x - o.start_x, o.end_y - o.start_y
                        L2 = dx * dx + dy * dy
                        if L2 < 1e-9:
                            continue
                        t = ((x - o.start_x) * dx + (y - o.start_y) * dy) / L2
                        if not lands_on_interior(t, L2, tol):
                            continue
                        if math.hypot(x - (o.start_x + t * dx), y - (o.start_y + t * dy)) < _ow_m:
                            anchored = True
                            break
                if not anchored:
                    dangles += 1
            return dangles

        for _round in range(max_rounds):
            round_progress = False
            segs_by_net = defaultdict(list)
            for s in pcb_data.segments:
                if scope_net_ids is None or s.net_id in scope_net_ids:
                    segs_by_net[s.net_id].append(s)
            vias_by_net = defaultdict(list)
            for v in pcb_data.vias:
                if scope_net_ids is None or v.net_id in scope_net_ids:
                    vias_by_net[v.net_id].append(v)

            for net_id in sorted(segs_by_net):
                if net_id == 0 or net_id in zoned_nets or net_id in skip_set:
                    continue
                net_vias = vias_by_net.get(net_id, [])
                if not net_vias:
                    continue
                net_segs = segs_by_net[net_id]
                net_pads = pcb_data.pads_by_net.get(net_id, [])
                if len(net_pads) < 2:
                    continue

                # Partition net_segs by layer and find connected components on each layer
                by_layer = defaultdict(list)
                for s in net_segs:
                    by_layer[s.layer].append(s)

                # Try higher-cost source layers first (e.g. B.Cu before F.Cu)
                src_layers = sorted(
                    (L for L in by_layer if L in allowed_set),
                    key=lambda L: (-layer_cost_map.get(L, 1.0), L),
                )

                net_changed_this_round = False
                for L_src in src_layers:
                    l_segs = by_layer[L_src]
                    if not l_segs:
                        continue
                    # Build connected components of l_segs on L_src
                    m = len(l_segs)
                    pts_l = []
                    for s in l_segs:
                        pts_l.append((s.start_x, s.start_y, L_src))
                        pts_l.append((s.end_x, s.end_y, L_src))
                    roots_l = cluster_coincident_points(pts_l, tol)
                    par = list(range(m))

                    def cfind(x):
                        while par[x] != x:
                            par[x] = par[par[x]]
                            x = par[x]
                        return x

                    def cunion(a, b):
                        ra, rb = cfind(a), cfind(b)
                        if ra != rb:
                            par[ra] = rb

                    cluster_owner = {}
                    for idx in range(m):
                        for ep in (2 * idx, 2 * idx + 1):
                            r = roots_l[ep]
                            if r in cluster_owner:
                                cunion(cluster_owner[r], idx)
                            else:
                                cluster_owner[r] = idx
                    # Also union via interior T-junctions on L_src using a 2D spatial grid
                    # (replaces O(m^2) all-pairs scan with O(m) cell-local lookups).
                    if m > 1:
                        _tcell = 2.0
                        _tgrid = defaultdict(list)
                        for j, sj in enumerate(l_segs):
                            gx0 = int(math.floor((min(sj.start_x, sj.end_x) - tol) / _tcell))
                            gx1 = int(math.floor((max(sj.start_x, sj.end_x) + tol) / _tcell))
                            gy0 = int(math.floor((min(sj.start_y, sj.end_y) - tol) / _tcell))
                            gy1 = int(math.floor((max(sj.start_y, sj.end_y) + tol) / _tcell))
                            for gx in range(gx0, gx1 + 1):
                                for gy in range(gy0, gy1 + 1):
                                    _tgrid[(gx, gy)].append(j)
                        for i, si in enumerate(l_segs):
                            for px, py in ((si.start_x, si.start_y), (si.end_x, si.end_y)):
                                cell_key = (int(math.floor(px / _tcell)),
                                            int(math.floor(py / _tcell)))
                                for j in _tgrid.get(cell_key, ()):
                                    if i == j or cfind(i) == cfind(j):
                                        continue
                                    sj = l_segs[j]
                                    if point_on_segment(px, py,
                                                        sj.start_x, sj.start_y,
                                                        sj.end_x, sj.end_y, tol):
                                        cunion(i, j)

                    comps = defaultdict(list)
                    for i in range(m):
                        comps[cfind(i)].append(l_segs[i])

                    # Evaluate components longest-first (biggest B.Cu reduction first)
                    comp_list = sorted(comps.values(),
                                       key=lambda cs: -sum(_seg_len(s) for s in cs))

                    for comp in comp_list:
                        # 1. All segments in comp must be modifiable
                        if any(getattr(s, 'graphic', False) or _locked(s)
                               or (keep_input_copper and id(s) not in routed_seg_ids)
                               for s in comp):
                            continue

                        # 2. Check all same-net pads touched by comp on L_src
                        p_touch = []
                        blocked_by_smd = False
                        _c_x0 = min(min(s.start_x, s.end_x) for s in comp)
                        _c_x1 = max(max(s.start_x, s.end_x) for s in comp)
                        _c_y0 = min(min(s.start_y, s.end_y) for s in comp)
                        _c_y1 = max(max(s.start_y, s.end_y) for s in comp)
                        _c_hw_max = max(((s.width or 0.0) * 0.5 for s in comp), default=0.0) + tol + 0.05
                        for pad in net_pads:
                            if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                                continue
                            _pr_b = (max(pad.size_x, pad.size_y) * 0.75 if not getattr(pad, 'polygons', None) else 1e6) + _c_hw_max
                            if (pad.global_x + _pr_b < _c_x0 or pad.global_x - _pr_b > _c_x1
                                    or pad.global_y + _pr_b < _c_y0 or pad.global_y - _pr_b > _c_y1):
                                continue
                            p_layers = expand_pad_layers(getattr(pad, 'layers', None) or (), copper_layers)
                            if L_src not in p_layers:
                                continue
                            touches = False
                            for s in comp:
                                hw = (s.width or 0.0) / 2.0
                                if (point_to_pad_distance(s.start_x, s.start_y, pad) <= hw + tol
                                        or point_to_pad_distance(s.end_x, s.end_y, pad) <= hw + tol):
                                    touches = True
                                    break
                            if touches:
                                if not pad_is_plated_through(pad):
                                    blocked_by_smd = True
                                    break
                                p_touch.append(pad)
                        if blocked_by_smd:
                            continue

                        # 3. Find all same-net vias touching comp on L_src
                        v_touch = []
                        for v in net_vias:
                            vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
                            if any(point_to_segment_distance(v.x, v.y,
                                                             s.start_x, s.start_y,
                                                             s.end_x, s.end_y) <= vr + (s.width or 0.0) / 2.0 + tol
                                   for s in comp):
                                v_touch.append(v)
                        if not v_touch:
                            continue
                        # All touched vias must be droppable
                        if any(_locked(v) or (keep_input_copper and id(v) not in routed_via_ids)
                               for v in v_touch):
                            continue

                        # 4. Determine common destination layer L_dst of all v in v_touch
                        target_layers = set()
                        multi_layer_via = False
                        for v in v_touch:
                            vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
                            others = set()
                            for s in net_segs:
                                if s.layer == L_src:
                                    continue
                                if point_to_segment_distance(v.x, v.y,
                                                             s.start_x, s.start_y,
                                                             s.end_x, s.end_y) <= vr + (s.width or 0.0) / 2.0 + tol:
                                    others.add(s.layer)
                            for pad in net_pads:
                                if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                                    continue
                                if pad_is_plated_through(pad):
                                    continue
                                if point_to_pad_distance(v.x, v.y, pad) <= vr + tol:
                                    for L in expand_pad_layers(getattr(pad, 'layers', None) or (), copper_layers):
                                        if L != L_src:
                                            others.add(L)
                            if len(others) != 1:
                                multi_layer_via = True
                                break
                            target_layers.update(others)
                        if multi_layer_via or len(target_layers) != 1:
                            continue
                        L_dst = next(iter(target_layers))
                        if L_dst == L_src or L_dst not in allowed_set:
                            continue

                        n_vias_saved = len(v_touch)
                        old_len = sum(_seg_len(s) for s in comp)
                        comp_src_poured = _segs_overlap_pour(comp, L_src)
                        # Fast direction/cost rejection before generating candidates:
                        # only fast-reject on pour if EVERY anchor already sits inside
                        # a L_dst pour (otherwise a candidate can route around a local pour).
                        _anchors_in_dst_pour = (
                            bool(pour_polys_by_layer.get(L_dst))
                            and all(_pt_in_pour(v.x, v.y, L_dst) for v in v_touch)
                            and all(_pt_in_pour(p.global_x, p.global_y, L_dst) for p in p_touch)
                        )
                        if not _cost_accepts(L_src, L_dst, 0.0, old_len, n_vias_saved,
                                             src_poured=comp_src_poured,
                                             dst_poured=_anchors_in_dst_pour):
                            continue

                        # Find exact L_dst anchor coordinates for each v in v_touch
                        dst_segs = by_layer.get(L_dst, [])
                        via_anchor = {}
                        via_stitches = []
                        for v in v_touch:
                            vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
                            # Check if any L_dst segment already lands coincident with (v.x, v.y)
                            exact_hit = False
                            near_eps = []
                            for ds in dst_segs:
                                for ep in ((ds.start_x, ds.start_y), (ds.end_x, ds.end_y)):
                                    d_ep = math.hypot(ep[0] - v.x, ep[1] - v.y)
                                    if d_ep <= tol:
                                        exact_hit = True
                                    elif d_ep <= vr + (ds.width or 0.0) / 2.0 + tol:
                                        near_eps.append((d_ep, ep, ds.width))
                            if exact_hit or not near_eps:
                                via_anchor[id(v)] = (v.x, v.y)
                            else:
                                near_eps.sort(key=lambda t: t[0])
                                via_anchor[id(v)] = near_eps[0][1]
                                via_stitches.append((v.x, v.y, near_eps[0][1][0], near_eps[0][1][1],
                                                     near_eps[0][2]))

                        # Build candidate segment lists on L_dst (Codex R2 P1 #4:
                        # enforce legal destination-layer width incl. power/netclass/layer_widths)
                        candidates = []
                        max_w = _resolve_dst_layer_width(
                            net_id, L_dst, max((s.width for s in comp), default=0.2)
                        )
                        anchor_pts = [via_anchor[id(v)] for v in v_touch] + [
                            (p.global_x, p.global_y) for p in p_touch
                        ]

                        # Simple 2-terminal chain candidates (octolinear chord + U-jogs)
                        is_two_term = (
                            (len(v_touch) == 2 and not p_touch)
                            or (len(v_touch) == 1 and len(p_touch) == 1)
                        )
                        if is_two_term:
                            if len(v_touch) == 2:
                                ptA = via_anchor[id(v_touch[0])]
                                ptB = via_anchor[id(v_touch[1])]
                            else:
                                ptA = via_anchor[id(v_touch[0])]
                                ptB = (p_touch[0].global_x, p_touch[0].global_y)
                            # (a) Direct / 1-elbow octolinear chords
                            for mids in _octolinear_bends(ptA, ptB):
                                c_segs = _pts_to_segs([ptA] + mids + [ptB], max_w, L_dst, net_id)
                                if c_segs:
                                    candidates.append(c_segs)
                            # (b) Exact-path transfer
                            exact_segs = [
                                Segment(start_x=s.start_x, start_y=s.start_y,
                                        end_x=s.end_x, end_y=s.end_y,
                                        width=max(s.width, max_w), layer=L_dst, net_id=net_id)
                                for s in comp
                            ]
                            for sx0, sy0, sx1, sy1, sw in via_stitches:
                                exact_segs.append(Segment(start_x=sx0, start_y=sy0,
                                                          end_x=sx1, end_y=sy1,
                                                          width=sw, layer=L_dst, net_id=net_id))
                            candidates.append(exact_segs)
                            # (c) Axis-aligned & diagonal perpendicular octolinear U-jogs
                            candidates.extend(_gen_ujogs(
                                ptA, ptB, max_w, L_dst, net_id,
                                _pts_to_segs, _octolinear_bends,
                            ))
                        else:
                            # General subtree (e.g. 3-via T-branch or multi-TH-pad): exact-path transfer
                            exact_segs = [
                                Segment(start_x=s.start_x, start_y=s.start_y,
                                        end_x=s.end_x, end_y=s.end_y,
                                        width=max(s.width, max_w), layer=L_dst, net_id=net_id)
                                for s in comp
                            ]
                            for sx0, sy0, sx1, sy1, sw in via_stitches:
                                exact_segs.append(Segment(start_x=sx0, start_y=sy0,
                                                          end_x=sx1, end_y=sy1,
                                                          width=sw, layer=L_dst, net_id=net_id))
                            candidates.append(exact_segs)

                        # Sort candidates shortest-first (and fewest legs on tie)
                        candidates = [c for c in candidates if c]
                        candidates.sort(key=lambda c: (sum(_seg_len(x) for x in c), len(c)))

                        # Baseline connectivity & soft-joint & via-support & cycle snapshot
                        base_conn = None
                        base_soft = None
                        base_sup = None
                        base_dangles = None
                        base_cyc = None
                        comp_ids = {id(s) for s in comp}
                        vt_ids = {id(v) for v in v_touch}

                        def _try_candidate(cand):
                            nonlocal base_conn, base_soft, base_sup, base_dangles, base_cyc
                            cand_len = sum(_seg_len(x) for x in cand)
                            cand_dst_poured = _segs_overlap_pour(cand, L_dst)
                            if not _cost_accepts(L_src, L_dst, cand_len, old_len, n_vias_saved,
                                                 src_poured=comp_src_poured,
                                                 dst_poured=cand_dst_poured):
                                return False
                            if not all(clears(x.start_x, x.start_y, x.end_x, x.end_y,
                                              x.layer, net_id, x.width)
                                       for x in cand):
                                return False
                            if not _same_net_clean(cand, dst_segs, anchor_pts):
                                return False

                            if base_conn is None:
                                base_conn = check_net_connectivity(
                                    net_id, net_segs, net_vias, net_pads,
                                    unflashed_hole_only=True)
                                if base_conn.get('connected') is False:
                                    return False
                                base_soft = _soft_joint_pairs(net_segs, net_vias, net_pads)
                                base_dangles = _dangling_end_count(net_segs, net_vias, net_pads)
                                base_cyc = _net_cycle_rank(net_segs, net_vias, net_pads, copper_layers, tol)
                                base_sup = {}
                                for vv in net_vias:
                                    if id(vv) in vt_ids:
                                        continue
                                    sp, fx, bs = via_support_parts(
                                        vv, net_segs, net_pads, [], copper_layers)
                                    base_sup[id(vv)] = len(set(fx) | set(bs.values()))

                            trial_segs = [s for s in net_segs if id(s) not in comp_ids] + cand
                            trial_vias = [v for v in net_vias if id(v) not in vt_ids]
                            after_conn = check_net_connectivity(
                                net_id, trial_segs, trial_vias, net_pads,
                                unflashed_hole_only=True)
                            if not (after_conn.get('connected')
                                    and (after_conn.get('num_components') or 1) <= (base_conn.get('num_components') or 1)
                                    and len(after_conn.get('disconnected_pads') or []) <= len(base_conn.get('disconnected_pads') or [])):
                                return False
                            if _soft_joint_pairs(trial_segs, trial_vias, net_pads) - base_soft:
                                return False
                            if _dangling_end_count(trial_segs, trial_vias, net_pads) > base_dangles:
                                return False
                            if not _via_support_ok(trial_segs, trial_vias, net_pads, base_sup):
                                return False
                            if _net_cycle_rank(trial_segs, trial_vias, net_pads, copper_layers, tol) > base_cyc:
                                return False
                            return True

                        chosen = None
                        for cand in candidates:
                            if _try_candidate(cand):
                                chosen = cand
                                break
                            if base_conn is not None and base_conn.get('connected') is False:
                                break

                        # (d) Bounded single-layer local A* fallback for 2-terminal hops
                        if chosen is None and is_two_term and not (
                                base_conn is not None and base_conn.get('connected') is False):
                            if len(v_touch) == 2:
                                ptA = via_anchor[id(v_touch[0])]
                                ptB = via_anchor[id(v_touch[1])]
                            else:
                                ptA = via_anchor[id(v_touch[0])]
                                ptB = (p_touch[0].global_x, p_touch[0].global_y)
                            astar_cand = _local_single_layer_route(
                                ptA, ptB, L_src, L_dst, net_id, max_w, old_len,
                                src_poured=comp_src_poured,
                                dst_poured=_anchors_in_dst_pour)
                            if astar_cand and _try_candidate(astar_cand):
                                chosen = astar_cand
                            elif astar_cand and not (base_conn is not None and base_conn.get('connected') is False):
                                # Rust 0.025-turn path was rejected by _try_candidate: retry legacy 0.050-turn A*.
                                _leg_cand = _local_single_layer_route(
                                    ptA, ptB, L_src, L_dst, net_id, max_w, old_len,
                                    src_poured=comp_src_poured,
                                    dst_poured=_anchors_in_dst_pour,
                                    use_rust=False)
                                if _leg_cand and _try_candidate(_leg_cand):
                                    chosen = _leg_cand
                        # (e) Bounded 3-to-4-terminal MST local A* fallback
                        elif (chosen is None and not is_two_term
                              and 3 <= len(anchor_pts) <= 4 and old_len <= 18.0
                              and not (base_conn is not None and base_conn.get('connected') is False)):
                            mt_cand = _route_mt_hop(
                                anchor_pts, L_src, L_dst, net_id, max_w, old_len,
                                _local_single_layer_route, _octolinear_bends, _pts_to_segs, clears,
                                src_poured=comp_src_poured, dst_poured=_anchors_in_dst_pour,
                            )
                            if mt_cand and _try_candidate(mt_cand):
                                chosen = mt_cand
                            elif mt_cand and not (base_conn is not None and base_conn.get('connected') is False):
                                _mt_leg = _route_mt_hop(
                                    anchor_pts, L_src, L_dst, net_id, max_w, old_len,
                                    lambda *_a, **_kw: _local_single_layer_route(*_a, use_rust=False, **_kw),
                                    _octolinear_bends, _pts_to_segs, clears,
                                    src_poured=comp_src_poured, dst_poured=_anchors_in_dst_pour,
                                )
                                if _mt_leg and _try_candidate(_mt_leg):
                                    chosen = _mt_leg

                        if chosen is None:
                            continue

                        # Commit hop elimination immediately so subsequent nets see updated copper!
                        for s in comp:
                            if id(s) in routed_seg_ids:
                                removed_routed_seg_ids.add(id(s))
                                _wl_id = board_seg_to_wl.get(id(s))
                                if _wl_id is not None:
                                    removed_routed_seg_ids.add(_wl_id)
                            else:
                                orig_segs_to_remove.append(s)
                        for v in v_touch:
                            if id(v) in routed_via_ids:
                                removed_routed_via_ids.add(id(v))
                                _wl_vid = board_via_to_wl.get(id(v))
                                if _wl_vid is not None:
                                    removed_routed_via_ids.add(_wl_vid)
                            else:
                                orig_vias_to_remove.append(v)
                        for ns in chosen:
                            routed_seg_ids.add(id(ns))
                            board_seg_to_wl[id(ns)] = id(ns)
                        added_all.extend(chosen)

                        pcb_data.segments = [s for s in pcb_data.segments if id(s) not in comp_ids]
                        pcb_data.segments.extend(chosen)
                        pcb_data.vias = [v for v in pcb_data.vias if id(v) not in vt_ids]
                        _invalidate_caches()

                        # Update local per-net working lists
                        net_segs = [s for s in net_segs if id(s) not in comp_ids] + chosen
                        net_vias = [v for v in net_vias if id(v) not in vt_ids]
                        by_layer[L_src] = [s for s in by_layer[L_src] if id(s) not in comp_ids]
                        by_layer[L_dst].extend(chosen)

                        hops_total += 1
                        vias_total += n_vias_saved
                        nets_changed.add(net_id)
                        if L_src == 'B.Cu':
                            saved_bcu_mm += old_len
                        elif L_dst == 'B.Cu':
                            saved_bcu_mm -= sum(_seg_len(x) for x in chosen)
                        round_progress = True
                        net_changed_this_round = True
                    if net_changed_this_round:
                        break  # rebuild components cleanly on next round

            if not round_progress:
                break

        # Post-hop via-economy Pass A: absorb single-via leaf branches to plated TH pads
        _th_h, _th_v, _th_nets, _th_bcu = _absorb_th_leaves(
            pcb_data,
            scope_net_ids=scope_net_ids,
            layer_width_fn=_resolve_dst_layer_width,
            max_passes=max_rounds,
            zoned_nets=zoned_nets,
            skip_set=skip_set,
            copper_layers=copper_layers,
            allowed_set=allowed_set,
            keep_input_copper=keep_input_copper,
            routed_seg_ids=routed_seg_ids,
            routed_via_ids=routed_via_ids,
            board_seg_to_wl=board_seg_to_wl,
            board_via_to_wl=board_via_to_wl,
            removed_routed_seg_ids=removed_routed_seg_ids,
            removed_routed_via_ids=removed_routed_via_ids,
            orig_segs_to_remove=orig_segs_to_remove,
            orig_vias_to_remove=orig_vias_to_remove,
            added_all=added_all,
            tol=tol,
            locked_fn=_locked,
            clears_fn=clears,
            same_net_clean_fn=_same_net_clean,
            cost_accepts_fn=_cost_accepts,
            segs_overlap_pour_fn=_segs_overlap_pour,
            pt_in_pour_fn=_pt_in_pour,
            pour_polys_by_layer=pour_polys_by_layer,
            local_route_fn=_local_single_layer_route,
            octolinear_bends_fn=_octolinear_bends,
            pts_to_segs_fn=_pts_to_segs,
            soft_joint_pairs_fn=_soft_joint_pairs,
            dangling_end_count_fn=_dangling_end_count,
            via_support_ok_fn=_via_support_ok,
            invalidate_caches_fn=_invalidate_caches,
        )
        hops_total += _th_h
        vias_total += _th_v
        nets_changed.update(_th_nets)
        saved_bcu_mm += _th_bcu

        # Post-hop via-economy Pass B: safely consolidate close same-net via pairs
        _cv_m, _cv_v, _cv_nets, _cv_bcu = _consolidate_close_vias(
            pcb_data,
            scope_net_ids=scope_net_ids,
            layer_cost_map=layer_cost_map,
            layer_width_fn=_resolve_dst_layer_width,
            pour_polys_by_layer=pour_polys_by_layer,
            via_cost_mm=via_cost_mm,
            max_passes=max_rounds,
            zoned_nets=zoned_nets,
            skip_set=skip_set,
            copper_layers=copper_layers,
            allowed_set=allowed_set,
            keep_input_copper=keep_input_copper,
            routed_seg_ids=routed_seg_ids,
            routed_via_ids=routed_via_ids,
            board_seg_to_wl=board_seg_to_wl,
            board_via_to_wl=board_via_to_wl,
            removed_routed_seg_ids=removed_routed_seg_ids,
            removed_routed_via_ids=removed_routed_via_ids,
            orig_segs_to_remove=orig_segs_to_remove,
            orig_vias_to_remove=orig_vias_to_remove,
            added_all=added_all,
            tol=tol,
            locked_fn=_locked,
            clears_fn=clears,
            same_net_clean_fn=_same_net_clean,
            segs_overlap_pour_fn=_segs_overlap_pour,
            local_route_fn=_local_single_layer_route,
            octolinear_bends_fn=_octolinear_bends,
            pts_to_segs_fn=_pts_to_segs,
            soft_joint_pairs_fn=_soft_joint_pairs,
            dangling_end_count_fn=_dangling_end_count,
            via_support_ok_fn=_via_support_ok,
            invalidate_caches_fn=_invalidate_caches,
        )
        hops_total += _cv_m
        vias_total += _cv_v
        nets_changed.update(_cv_nets)
        saved_bcu_mm += _cv_bcu

        # Post-hop via-economy Pass C: flatten multi-segment via-bearing branches
        # directly onto a single compatible unpoured layer, bypassing intermediate vias
        _fb_h, _fb_v, _fb_nets, _fb_bcu = _flatten_via_branches(
            pcb_data,
            scope_net_ids=scope_net_ids,
            layer_cost_map=layer_cost_map,
            layer_width_fn=_resolve_dst_layer_width,
            via_cost_mm=via_cost_mm,
            max_passes=min(max_rounds, 6),
            zoned_nets=zoned_nets,
            skip_set=skip_set,
            copper_layers=copper_layers,
            allowed_set=allowed_set,
            keep_input_copper=keep_input_copper,
            routed_seg_ids=routed_seg_ids,
            routed_via_ids=routed_via_ids,
            board_seg_to_wl=board_seg_to_wl,
            board_via_to_wl=board_via_to_wl,
            removed_routed_seg_ids=removed_routed_seg_ids,
            removed_routed_via_ids=removed_routed_via_ids,
            orig_segs_to_remove=orig_segs_to_remove,
            orig_vias_to_remove=orig_vias_to_remove,
            added_all=added_all,
            tol=tol,
            locked_fn=_locked,
            clears_fn=clears,
            same_net_clean_fn=_same_net_clean,
            segs_overlap_pour_fn=_segs_overlap_pour,
            pt_in_pour_fn=_pt_in_pour,
            pour_polys_by_layer=pour_polys_by_layer,
            local_route_fn=_local_single_layer_route,
            octolinear_bends_fn=_octolinear_bends,
            pts_to_segs_fn=_pts_to_segs,
            soft_joint_pairs_fn=_soft_joint_pairs,
            dangling_end_count_fn=_dangling_end_count,
            via_support_ok_fn=_via_support_ok,
            invalidate_caches_fn=_invalidate_caches,
            search_clearance=clearance,
            net_clearances=net_clearances,
            board_edge_clearance=_eff_edge_clr,
            obs_config=config,
        )
        hops_total += _fb_h
        vias_total += _fb_v
        nets_changed.update(_fb_nets)
        saved_bcu_mm += _fb_bcu

        # Follow-up pass: if Pass B or C freed vias, run one more TH-leaf cleanup
        if (_cv_v + _fb_v) > 0 and max_rounds > 1:
            _th2_h, _th2_v, _th2_nets, _th2_bcu = _absorb_th_leaves(
                pcb_data,
                scope_net_ids=scope_net_ids,
                layer_width_fn=_resolve_dst_layer_width,
                max_passes=min(max_rounds, 4),
                zoned_nets=zoned_nets,
                skip_set=skip_set,
                copper_layers=copper_layers,
                allowed_set=allowed_set,
                keep_input_copper=keep_input_copper,
                routed_seg_ids=routed_seg_ids,
                routed_via_ids=routed_via_ids,
                board_seg_to_wl=board_seg_to_wl,
                board_via_to_wl=board_via_to_wl,
                removed_routed_seg_ids=removed_routed_seg_ids,
                removed_routed_via_ids=removed_routed_via_ids,
                orig_segs_to_remove=orig_segs_to_remove,
                orig_vias_to_remove=orig_vias_to_remove,
                added_all=added_all,
                tol=tol,
                locked_fn=_locked,
                clears_fn=clears,
                same_net_clean_fn=_same_net_clean,
                cost_accepts_fn=_cost_accepts,
                segs_overlap_pour_fn=_segs_overlap_pour,
                pt_in_pour_fn=_pt_in_pour,
                pour_polys_by_layer=pour_polys_by_layer,
                local_route_fn=_local_single_layer_route,
                octolinear_bends_fn=_octolinear_bends,
                pts_to_segs_fn=_pts_to_segs,
                soft_joint_pairs_fn=_soft_joint_pairs,
                dangling_end_count_fn=_dangling_end_count,
                via_support_ok_fn=_via_support_ok,
                invalidate_caches_fn=_invalidate_caches,
            )
            hops_total += _th2_h
            vias_total += _th2_v
            nets_changed.update(_th2_nets)
            saved_bcu_mm += _th2_bcu

        # Cancel transient segments added in an earlier hop and removed in a later hop (Codex #2)
        if removed_routed_seg_ids and added_all:
            added_all = [s for s in added_all if id(s) not in removed_routed_seg_ids]

        # Sync writable results write-lists (never mutate is_existing_route rows -- Codex #1)
        if removed_routed_seg_ids or removed_routed_via_ids or added_all:
            for r in (results or ()):
                if r.get('is_existing_route'):
                    continue
                if removed_routed_seg_ids and r.get('new_segments'):
                    r['new_segments'] = [s for s in r['new_segments']
                                         if id(s) not in removed_routed_seg_ids]
                if removed_routed_via_ids and r.get('new_vias'):
                    r['new_vias'] = [v for v in r['new_vias']
                                     if id(v) not in removed_routed_via_ids]
            if added_all and results is not None:
                _target = next(
                    (r for r in results
                     if not r.get('is_existing_route') and r.get('new_segments') is not None),
                    None,
                )
                if _target is None and isinstance(results, list):
                    _target = {'cleanup': 'layer_hop', 'new_segments': [], 'new_vias': []}
                    results.append(_target)
                if _target is not None:
                    _target.setdefault('new_segments', []).extend(added_all)

        stats = {
            'hops': hops_total,
            'vias': vias_total,
            'nets': len(nets_changed),
            'saved_bcu_mm': round(saved_bcu_mm, 2),
        }
    return hops_total, vias_total, orig_segs_to_remove, orig_vias_to_remove, added_all, stats


def simplify_micro_arcs(results, pcb_data: PCBData, scope_net_ids=None,
                        clearance: float = 0.1,
                        keep_input_copper: bool = False,
                        net_clearances=None,
                        board_edge_clearance: float = 0.0,
                        config=None,
                        skip_net_ids=None,
                        max_seg_mm: float = 0.08):
    """Exact-clearance-gated chord simplification for micro-segment chains (R2-5).

    Passes like ``nudge_grazing_microshift`` and fine-grid rescue frequently emit
    10-14 tiny 18-60 um staircase/arc segments curving around circular vias or
    pads. This pass finds unpinned degree-2 same-layer, same-width polyline
    chains containing micro-segments (length <= ``max_seg_mm``) and greedily
    collapses sub-runs into minimal straight chords whenever each chord passes
    the exact clearance checker (+0.005 mm/side safety guard) and introduces no
    same-net self-crossing.

    Returns (segments_removed, nets_modified, original_segments_to_remove,
             added_segments).
    """
    from collections import defaultdict
    from check_drc import segments_cross

    clears = _make_exact_segment_clearance_checker(
        pcb_data, clearance=clearance, net_clearances=net_clearances,
        board_edge_clearance=board_edge_clearance, config=config)
    with _trust_foreign_seg_cache(pcb_data):

        routed_seg_ids = set()
        for r in (results or ()):
            if r.get('is_existing_route'):
                continue
            for s in r.get('new_segments') or []:
                routed_seg_ids.add(id(s))

        skip_set = set(skip_net_ids or ())
        if config is not None:
            skip_set |= set(getattr(config, 'net_layer_widths', None) or ())
            skip_set |= set(getattr(config, 'coplanar_net_ids', None) or ())
            skip_set |= set(getattr(config, 'diff_pair_net_ids', None) or ())

        # Index segments by net
        segs_by_net = defaultdict(list)
        for s in pcb_data.segments:
            if s.net_id == 0 or getattr(s, 'graphic', False):
                continue
            segs_by_net[s.net_id].append(s)

        vias_by_net = defaultdict(list)
        for v in pcb_data.vias:
            if v.net_id != 0:
                vias_by_net[v.net_id].append(v)

        def _pt_key(x, y):
            return (round(x, 4), round(y, 4))

        _SAFETY = 0.01  # +0.005mm per side
        total_removed = 0
        nets_modified = 0
        orig_to_remove: List[Segment] = []
        added_all: List[Segment] = []
        # Map id(orig_seg) -> replacement list (for routed segments in results)
        seg_replacements = {}
        removed_seg_ids = set()

        for net_id in sorted(segs_by_net.keys()):
            if scope_net_ids is not None and net_id not in scope_net_ids:
                continue
            if net_id in skip_set:
                continue
            net_segs = segs_by_net[net_id]
            # Quick pre-check: does this net even have any micro-segment?
            has_micro = any(
                (not _locked(s))
                and (not keep_input_copper or id(s) in routed_seg_ids)
                and math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) <= max_seg_mm
                for s in net_segs
            )
            if not has_micro:
                continue

            pads = pcb_data.pads_by_net.get(net_id, [])
            vias = vias_by_net.get(net_id, [])

            # Group by layer
            by_layer = defaultdict(list)
            for s in net_segs:
                by_layer[s.layer].append(s)

            net_changed = False
            net_drop_ids = set()
            net_new_segs = []
            net_routed_map = {}

            for layer, lsegs in by_layer.items():
                # Build endpoint adjacency on this layer
                adj = defaultdict(list)  # pt_key -> [(seg_idx, other_key)]
                seg_keys = []
                seg_lens = []
                for idx, s in enumerate(lsegs):
                    ka = _pt_key(s.start_x, s.start_y)
                    kb = _pt_key(s.end_x, s.end_y)
                    seg_keys.append((ka, kb))
                    seg_lens.append(math.hypot(s.end_x - s.start_x, s.end_y - s.start_y))
                    adj[ka].append((idx, kb))
                    adj[kb].append((idx, ka))

                # Determine pinned vertices: pads, vias, degree != 2, width change, locked/immutable
                pinned = set()
                for pk, inc in adj.items():
                    if len(inc) != 2:
                        pinned.add(pk)
                        continue
                    s0 = lsegs[inc[0][0]]
                    s1 = lsegs[inc[1][0]]
                    if abs(s0.width - s1.width) > 1e-4:
                        pinned.add(pk)
                        continue
                    if _locked(s0) or _locked(s1):
                        pinned.add(pk)
                        continue
                    if keep_input_copper and (id(s0) not in routed_seg_ids or id(s1) not in routed_seg_ids):
                        pinned.add(pk)
                        continue
                    px, py = pk
                    # Pin any vertex near a pad or via of this net
                    if any(math.hypot(v.x - px, v.y - py) <= (v.size or 0.5) / 2.0 + 0.02 for v in vias):
                        pinned.add(pk)
                        continue
                    if any(
                        (getattr(p, 'drill', 0) > 0 or layer in (p.layers or ()) or '*.Cu' in (p.layers or ()))
                        and abs(p.global_x - px) <= max(p.size_x, p.size_y) / 2.0 + 0.02
                        and abs(p.global_y - py) <= max(p.size_x, p.size_y) / 2.0 + 0.02
                        for p in pads
                    ):
                        pinned.add(pk)
                        continue

                # Extract maximal unpinned degree-2 chains of mutable segments
                visited_seg = set()
                chains = []  # each: (node_coords_list, seg_indices_list, width)

                def _mutable_idx(i):
                    s = lsegs[i]
                    if _locked(s):
                        return False
                    if keep_input_copper and id(s) not in routed_seg_ids:
                        return False
                    return True

                # Start from pinned vertices first to capture open chains cleanly
                for pk in sorted(pinned):
                    for sidx, nxt in adj[pk]:
                        if sidx in visited_seg or not _mutable_idx(sidx):
                            continue
                        nodes = [pk]
                        s_list = []
                        cur_s = sidx
                        cur_v = pk
                        w_chain = lsegs[sidx].width
                        while True:
                            visited_seg.add(cur_s)
                            s_list.append(cur_s)
                            ka, kb = seg_keys[cur_s]
                            nxt_v = kb if cur_v == ka else ka
                            nodes.append(nxt_v)
                            if nxt_v in pinned:
                                break
                            inc = adj[nxt_v]
                            other_s = inc[0][0] if inc[1][0] == cur_s else inc[1][0]
                            if other_s in visited_seg or not _mutable_idx(other_s) or abs(lsegs[other_s].width - w_chain) > 1e-4:
                                break
                            cur_s = other_s
                            cur_v = nxt_v
                        if len(s_list) >= 2:
                            chains.append((nodes, s_list, w_chain))

                # Simplify each chain that contains at least one micro-segment
                for nodes, s_list, w_chain in chains:
                    # Only operate on sub-runs that actually involve micro-segments (<= max_seg_mm)
                    if not any(seg_lens[i] <= max_seg_mm for i in s_list):
                        continue

                    # Restrict simplification windows to contiguous micro-segment runs
                    # (extended by 1 neighbor segment on each side when short <= 0.35 mm)
                    # so long clean octolinear runs aren't needlessly turned non-octolinear.
                    m = len(s_list)
                    # Mark segments eligible for micro-arc simplification
                    elig = [seg_lens[i] <= max_seg_mm for i in s_list]
                    # Expand by 1 adjacent short bend segment (<= 0.25mm) on each side
                    # so transition micro-chords like 0.015 + 0.18 + 0.019 collapse cleanly
                    elig2 = list(elig)
                    for k in range(m):
                        if elig[k]:
                            if k > 0 and seg_lens[s_list[k - 1]] <= 0.25:
                                elig2[k - 1] = True
                            if k + 1 < m and seg_lens[s_list[k + 1]] <= 0.25:
                                elig2[k + 1] = True

                    # Process contiguous runs of True in elig2 with length >= 2
                    other_lsegs = [lsegs[i] for i in range(len(lsegs)) if i not in set(s_list)]
                    k = 0
                    while k < m:
                        if not elig2[k]:
                            k += 1
                            continue
                        k2 = k
                        while k2 < m and elig2[k2]:
                            k2 += 1
                        run_segs = s_list[k:k2]
                        if len(run_segs) < 2:
                            k = k2
                            continue
                        run_nodes = nodes[k:k2 + 1]
                        # Greedy farthest-reachable chord collapse on run_nodes
                        kept_pts = [run_nodes[0]]
                        pos = 0
                        end_idx = len(run_nodes) - 1
                        while pos < end_idx:
                            x0, y0 = run_nodes[pos]
                            best_j = pos + 1
                            # Scan from farthest down to pos + 2
                            for j in range(end_idx, pos + 1, -1):
                                xj, yj = run_nodes[j]
                                chord_len = math.hypot(xj - x0, yj - y0)
                                if chord_len < 1e-6:
                                    best_j = j
                                    break
                                sub_len = sum(seg_lens[run_segs[q]] for q in range(pos, j))
                                if chord_len > sub_len + 1e-4:
                                    continue
                                if not clears(x0, y0, xj, yj, layer, net_id, w_chain + _SAFETY):
                                    continue
                                # Guard against self-crossing with non-chain same-net segs
                                cand_seg = Segment(x0, y0, xj, yj, w_chain, layer, net_id)
                                if any(segments_cross(cand_seg, osg)[0] for osg in other_lsegs):
                                    continue
                                best_j = j
                                break
                            kept_pts.append(run_nodes[best_j])
                            pos = best_j

                        new_count = len(kept_pts) - 1
                        if new_count < len(run_segs):
                            repl = []
                            for p_i in range(new_count):
                                ax, ay = kept_pts[p_i]
                                bx, by = kept_pts[p_i + 1]
                                if math.hypot(bx - ax, by - ay) > 1e-6:
                                    repl.append(Segment(ax, ay, bx, by, w_chain, layer, net_id))
                            if len(repl) < len(run_segs):
                                orig_objs = [lsegs[idx] for idx in run_segs]
                                for osg in orig_objs:
                                    net_drop_ids.add(id(osg))
                                    if id(osg) not in routed_seg_ids and results is not None:
                                        orig_to_remove.append(osg)
                                net_new_segs.extend(repl)
                                # Anchor replacement list to first writable routed seg in run (if any);
                                # otherwise emit into added_all -> dedicated cleanup result entry (R3-2).
                                first_routed = next((id(osg) for osg in orig_objs if id(osg) in routed_seg_ids), None)
                                if first_routed is not None:
                                    net_routed_map[first_routed] = repl
                                elif results is not None:
                                    added_all.extend(repl)
                                total_removed += (len(run_segs) - len(repl))
                                net_changed = True
                        k = k2

            if net_changed:
                nets_modified += 1
                removed_seg_ids |= net_drop_ids
                seg_replacements.update(net_routed_map)
                pcb_data.segments = [s for s in pcb_data.segments if id(s) not in net_drop_ids]
                pcb_data.segments.extend(net_new_segs)
                if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                    pcb_data._foreign_seg_arr_cache = None
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                bump_copper_epoch(pcb_data)

        # Sync writable results write-lists (R3-2: never dump into is_existing_route or drop added_all)
        if removed_seg_ids or added_all:
            for r in (results or ()):
                if r.get('is_existing_route'):
                    continue
                ns = r.get('new_segments')
                if not ns:
                    continue
                out_ns = []
                changed_r = False
                for s in ns:
                    sid = id(s)
                    if sid in removed_seg_ids:
                        changed_r = True
                        if sid in seg_replacements:
                            out_ns.extend(seg_replacements[sid])
                    else:
                        out_ns.append(s)
                if changed_r:
                    r['new_segments'] = out_ns
            if added_all and results is not None:
                results.append({'new_segments': list(added_all), 'new_vias': [],
                                'cleanup': 'simplify_micro_arcs'})

    return total_removed, nets_modified, orig_to_remove, added_all


def restore_wide_net_widths(results, pcb_data: PCBData, scope_net_ids=None,
                            clearance: float = 0.1,
                            keep_input_copper: bool = False,
                            net_clearances=None,
                            board_edge_clearance: float = 0.0,
                            config=None,
                            skip_net_ids=None,
                            piece_mm: float = 0.5):
    """Piecewise exact-geometry restoration of wide/power net track widths (#193 #2).

    When a wide or power net necks down during routing or escalates in
    terminal_geometry_escalation, long clear sections of its trunk often remain
    stuck at the narrow floor width even though full width clears on the final
    board. For each unlocked, non-graphic, non-protected segment narrower than
    ``config.get_net_track_width(net_id, seg.layer)``, this pass tests the
    exact clearance kernels (pairwise netclass, .kicad_dru layer & track rules,
    NPTH/per-hole floor, board edge + NPTH slots, keepouts) with a small safety
    guard (+0.005mm per side):
      * If the whole segment clears at full target width, widen in place.
      * Otherwise split into ``piece_mm`` (~0.5mm) chunks, pick the widest
        clearing width from a stepped ladder (full -> intermediate -> current),
        and merge consecutive equal-width chunks.

    Widest-target nets are processed first, invalidating the foreign-segment
    cache after each net so neighbouring nets never widen into each other.

    Returns (segments_widened, nets_widened, original_segments_to_remove,
             added_segments, stats)."""
    if config is None or not hasattr(config, 'get_net_track_width'):
        return 0, 0, [], [], {'widened_mm': 0.0, 'full_mm': 0.0, 'nets': 0}

    from collections import defaultdict
    from kicad_parser import pour_zones

    clears = _make_exact_segment_clearance_checker(
        pcb_data, clearance=clearance, net_clearances=net_clearances,
        board_edge_clearance=board_edge_clearance, config=config)
    clears_stationary = _make_exact_segment_clearance_checker(
        pcb_data, clearance=clearance, net_clearances=net_clearances,
        board_edge_clearance=board_edge_clearance, config=config,
        kicad_epsilon=True)
    with _trust_foreign_seg_cache(pcb_data):

        routed_seg_ids = set()
        for r in (results or ()):
            if r.get('is_existing_route'):
                continue
            for s in r.get('new_segments') or []:
                routed_seg_ids.add(id(s))

        skip_set = set(skip_net_ids or ())
        # Never alter impedance-controlled or coplanar nets (exact width is spec)
        imp_nets = set(getattr(config, 'net_layer_widths', None) or ())
        imp_nets |= set(getattr(config, 'coplanar_net_ids', None) or ())
        skip_set |= imp_nets

        # Gather candidate nets that actually have a wide target above current segs
        segs_by_net = defaultdict(list)
        for s in pcb_data.segments:
            if scope_net_ids is not None and s.net_id not in scope_net_ids:
                continue
            if s.net_id == 0 or s.net_id in skip_set:
                continue
            if getattr(s, 'graphic', False) or _locked(s):
                continue
            if keep_input_copper and id(s) not in routed_seg_ids:
                continue
            tw = config.get_net_track_width(s.net_id, s.layer)
            if s.width < tw - 0.01:
                segs_by_net[s.net_id].append((s, tw))

        if not segs_by_net:
            return 0, 0, [], [], {'widened_mm': 0.0, 'full_mm': 0.0, 'nets': 0}

        # Widest-target nets first so power trunks reclaim space before narrower neighbors
        net_order = sorted(
            segs_by_net.keys(),
            key=lambda nid: (-max(tw for _, tw in segs_by_net[nid]), nid),
        )

        _SAFETY_MARGIN = 0.01  # +0.005mm per side against DRC quantization noise

        from check_drc import segments_cross as _rw_segs_cross

        def _width_ladder(cur_w, target_w):
            # Finer 0.05mm stepped rungs (R2-6) so a 0.64mm corridor gets 0.60-0.65mm
            # instead of falling all the way to a coarse midpoint.
            ladder = [round(target_w, 4)]
            span = target_w - cur_w
            if span >= 0.08:
                step = 0.05
                w = round(target_w - step, 4)
                while w > cur_w + 0.025:
                    w_r = round(w, 2)
                    if cur_w + 0.025 < w_r < target_w - 0.015 and w_r not in ladder:
                        ladder.append(w_r)
                    w = round(w - step, 4)
            return ladder

        def _clears_w(x1, y1, x2, y2, layer, net_id, w):
            return clears(x1, y1, x2, y2, layer, net_id, w + _SAFETY_MARGIN)

        def _clears_w_stationary(x1, y1, x2, y2, layer, net_id, w):
            # Stationary width restoration graded at KiCad's 500 nm DRC epsilon
            # on the actual written width (upstream bbee78f10); centerline
            # micro-shifts and bevels keep _clears_w's extra safety margin.
            return clears_stationary(x1, y1, x2, y2, layer, net_id, w)

        _SHIFT_OFFSETS = (0.03, -0.03, 0.06, -0.06, 0.09, -0.09, 0.12, -0.12, 0.15, -0.15)

        from check_drc import (segment_to_rect_distance as _rw_seg_rect_dist,
                               _into_pad_frame as _rw_into_pad_frame,
                               point_to_pad_distance as _rw_pt_pad_dist)
        from kicad_parser import pad_is_plated_through as _rw_pad_th
        from net_queries import expand_pad_layers as _rw_expand_layers
        _rw_cu_layers = list(
            getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
            or ['F.Cu', 'B.Cu']
        )

        def _rw_seg_pad_edge_dist(ax, ay, bx, by, pad):
            if getattr(pad, 'polygons', None):
                n_s = max(2, int(math.hypot(bx - ax, by - ay) / 0.05) + 1)
                return min(_rw_pt_pad_dist(ax + (bx - ax) * k / n_s,
                                           ay + (by - ay) * k / n_s, pad)
                           for k in range(n_s + 1))
            if pad.shape in ('circle', 'oval'):
                cr = min(pad.size_x, pad.size_y) / 2.0
            elif pad.shape == 'roundrect':
                cr = pad.roundrect_rratio * min(pad.size_x, pad.size_y)
            else:
                cr = 0.0
            p1x, p1y, p2x, p2y = ax, ay, bx, by
            if getattr(pad, 'rect_rotation', 0):
                rad = math.radians(pad.rect_rotation)
                c_r, s_r = math.cos(rad), math.sin(rad)
                p1x, p1y = _rw_into_pad_frame(ax, ay, pad, c_r, s_r)
                p2x, p2y = _rw_into_pad_frame(bx, by, pad, c_r, s_r)
            return _rw_seg_rect_dist(p1x, p1y, p2x, p2y,
                                     pad.global_x, pad.global_y,
                                     pad.size_x / 2.0, pad.size_y / 2.0, cr)[0]

        def _try_microshift_wide_run(x0, y0, x1, y1, layer, net_id, cur_w, target_w,
                                     ladder, same_net_other_segs):
            """When a wide chunk fails ``target_w`` on one side by <= 0.15mm, try
            shifting its centerline orthogonally away from the tightest obstacle
            with exact-clearance-gated 45-degree bevel transitions that preserve
            both endpoints verbatim AND preserve all interior same-net pad, via,
            and branch contacts (R2-6). Returns replacement list or None."""
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 0.45:
                return None
            # Reject micro-shifting across an interior same-net branch/body contact
            # (using sum of half-widths + segment-to-segment distance so touching
            # side-attached branches or conductive graphics cannot be pulled open).
            if same_net_other_segs:
                for osg in same_net_other_segs:
                    ow = osg.width or 0.0
                    contact_r = (cur_w + ow) / 2.0 + 0.02
                    # Only skip if osg meets this run EXCLUSIVELY at (x0,y0) or (x1,y1)
                    d_seg = _seg_seg_min_dist(x0, y0, x1, y1,
                                              osg.start_x, osg.start_y, osg.end_x, osg.end_y)
                    if d_seg <= contact_r:
                        end_a_ok = (math.hypot(osg.start_x - x0, osg.start_y - y0) <= 0.025
                                    or math.hypot(osg.start_x - x1, osg.start_y - y1) <= 0.025)
                        end_b_ok = (math.hypot(osg.end_x - x0, osg.end_y - y0) <= 0.025
                                    or math.hypot(osg.end_x - x1, osg.end_y - y1) <= 0.025)
                        if not (end_a_ok or end_b_ok):
                            return None
                        # Even if one end matches (x0,y0)/(x1,y1), check the other end doesn't touch interior
                        for (ep_x, ep_y, is_shared) in ((osg.start_x, osg.start_y, end_a_ok),
                                                        (osg.end_x, osg.end_y, end_b_ok)):
                            if not is_shared and point_to_segment_distance(ep_x, ep_y, x0, y0, x1, y1) <= contact_r:
                                return None

            # Collect same-net pads and vias touching the original run so we
            # never turn a touching/overlapping side-attached contact into an open.
            rx0, rx1 = min(x0, x1), max(x0, x1)
            ry0, ry1 = min(y0, y1), max(y0, y1)
            touching_pads = []
            for pad in pcb_data.pads_by_net.get(net_id, ()):
                if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                    continue
                if not _rw_pad_th(pad):
                    p_layers = _rw_expand_layers(getattr(pad, 'layers', None) or (), _rw_cu_layers)
                    if layer not in p_layers:
                        continue
                pm = math.hypot(pad.size_x, pad.size_y) / 2.0 + cur_w / 2.0 + 0.05
                if (pad.global_x < rx0 - pm or pad.global_x > rx1 + pm
                        or pad.global_y < ry0 - pm or pad.global_y > ry1 + pm):
                    continue
                d_orig = _rw_seg_pad_edge_dist(x0, y0, x1, y1, pad)
                if d_orig <= cur_w / 2.0 + 0.02:
                    touching_pads.append((pad, d_orig - cur_w / 2.0))

            touching_vias = []
            for v in pcb_data.vias:
                if v.net_id != net_id:
                    continue
                vr = (getattr(v, 'size', 0.6) or 0.6) / 2.0
                vm = vr + cur_w / 2.0 + 0.05
                if (v.x < rx0 - vm or v.x > rx1 + vm
                        or v.y < ry0 - vm or v.y > ry1 + vm):
                    continue
                d_orig = point_to_segment_distance(v.x, v.y, x0, y0, x1, y1)
                if d_orig <= vr + cur_w / 2.0 + 0.02:
                    touching_vias.append((v, vr, d_orig - vr - cur_w / 2.0))

            ux, uy = (x1 - x0) / L, (y1 - y0) / L
            nx, ny = -uy, ux
            bevel_widths = list(ladder) + [round(cur_w, 4)]
            for d in _SHIFT_OFFSETS:
                ad = abs(d)
                if L <= 2.0 * ad + 0.12:
                    continue
                p1x, p1y = x0 + ad * ux + d * nx, y0 + ad * uy + d * ny
                p2x, p2y = x1 - ad * ux + d * nx, y1 - ad * uy + d * ny
                if not _clears_w(p1x, p1y, p2x, p2y, layer, net_id, target_w):
                    continue
                # Pick widest clearing width >= cur_w for each 45-deg bevel
                bw1 = None
                for w_try in bevel_widths:
                    if _clears_w(x0, y0, p1x, p1y, layer, net_id, w_try):
                        bw1 = w_try
                        break
                if bw1 is None:
                    continue
                bw2 = None
                for w_try in bevel_widths:
                    if _clears_w(p2x, p2y, x1, y1, layer, net_id, w_try):
                        bw2 = w_try
                        break
                if bw2 is None:
                    continue
                cand = [
                    Segment(start_x=x0, start_y=y0, end_x=p1x, end_y=p1y,
                            width=bw1, layer=layer, net_id=net_id),
                    Segment(start_x=p1x, start_y=p1y, end_x=p2x, end_y=p2y,
                            width=target_w, layer=layer, net_id=net_id),
                    Segment(start_x=p2x, start_y=p2y, end_x=x1, end_y=y1,
                            width=bw2, layer=layer, net_id=net_id),
                ]
                # Guard against crossing another segment of the same net on this layer
                if same_net_other_segs and any(
                    _rw_segs_cross(cs, osg)[0]
                    for cs in cand for osg in same_net_other_segs
                ):
                    continue
                # Verify zero contact loss on every touching same-net pad and via
                contact_lost = False
                for pad, old_gap in touching_pads:
                    new_gap = min(
                        _rw_seg_pad_edge_dist(cs.start_x, cs.start_y, cs.end_x, cs.end_y, pad)
                        - cs.width / 2.0
                        for cs in cand
                    )
                    if old_gap <= 0.0:
                        if new_gap > min(0.0, old_gap + 1e-4):
                            contact_lost = True
                            break
                    elif new_gap > old_gap + 1e-4:
                        contact_lost = True
                        break
                if contact_lost:
                    continue
                for v, vr, old_gap in touching_vias:
                    new_gap = min(
                        point_to_segment_distance(v.x, v.y, cs.start_x, cs.start_y, cs.end_x, cs.end_y)
                        - vr - cs.width / 2.0
                        for cs in cand
                    )
                    if old_gap <= 0.0:
                        if new_gap > min(0.0, old_gap + 1e-4):
                            contact_lost = True
                            break
                    elif new_gap > old_gap + 1e-4:
                        contact_lost = True
                        break
                if contact_lost:
                    continue
                return cand
            return None

        segs_widened = 0
        nets_widened = 0
        widened_mm = 0.0
        full_mm = 0.0
        orig_to_remove: List[Segment] = []
        added_all: List[Segment] = []
        # Map old segment id -> replacement list (for split segments) or None (in-place)
        split_replacements = {}

        for net_id in net_order:
            items = segs_by_net[net_id]
            net_changed = False
            net_split_map = {}

            for seg, target_w in items:
                cur_w = seg.width
                L = math.hypot(seg.end_x - seg.start_x, seg.end_y - seg.start_y)
                if L < 1e-5:
                    continue

                # Fast path 1: whole segment clears at full target width!
                if _clears_w_stationary(seg.start_x, seg.start_y, seg.end_x, seg.end_y,
                                        seg.layer, net_id, target_w):
                    if id(seg) in routed_seg_ids or results is None:
                        seg.width = target_w
                    else:
                        # Input segment when not keep_input_copper: replace cleanly
                        ns = Segment(start_x=seg.start_x, start_y=seg.start_y,
                                     end_x=seg.end_x, end_y=seg.end_y,
                                     width=target_w, layer=seg.layer, net_id=net_id)
                        net_split_map[id(seg)] = (seg, [ns])
                    segs_widened += 1
                    widened_mm += L
                    full_mm += L
                    net_changed = True
                    continue

                # Fast path 2 (R2-6): try orthogonal centerline micro-shift (<= 0.15mm)
                # to fit FULL target_w on a straight trunk pinched on only one side!
                ladder = _width_ladder(cur_w, target_w)
                same_net_layer_others = [
                    osg for osg in pcb_data.segments
                    if osg is not seg and osg.net_id == net_id
                    and osg.layer == seg.layer
                ]
                shifted_whole = _try_microshift_wide_run(
                    seg.start_x, seg.start_y, seg.end_x, seg.end_y,
                    seg.layer, net_id, cur_w, target_w, ladder, same_net_layer_others)
                if shifted_whole is not None:
                    net_split_map[id(seg)] = (seg, shifted_whole)
                    segs_widened += 1
                    for ns in shifted_whole:
                        nl = math.hypot(ns.end_x - ns.start_x, ns.end_y - ns.start_y)
                        if ns.width > cur_w + 0.01:
                            widened_mm += nl
                            if ns.width >= target_w - 0.01:
                                full_mm += nl
                    net_changed = True
                    continue

                # Piecewise widening along 0.5mm chunks
                n_pcs = max(1, int(math.ceil(L / piece_mm)))
                if n_pcs == 1:
                    # Short segment: try intermediate stepped widths whole
                    best_w = cur_w
                    for w_try in ladder[1:]:
                        if _clears_w_stationary(seg.start_x, seg.start_y, seg.end_x, seg.end_y,
                                                seg.layer, net_id, w_try):
                            best_w = w_try
                            break
                    if best_w > cur_w + 0.01:
                        if id(seg) in routed_seg_ids or results is None:
                            seg.width = best_w
                        else:
                            ns = Segment(start_x=seg.start_x, start_y=seg.start_y,
                                         end_x=seg.end_x, end_y=seg.end_y,
                                         width=best_w, layer=seg.layer, net_id=net_id)
                            net_split_map[id(seg)] = (seg, [ns])
                        segs_widened += 1
                        widened_mm += L
                        net_changed = True
                    continue

                dx = (seg.end_x - seg.start_x) / n_pcs
                dy = (seg.end_y - seg.start_y) / n_pcs
                pts = [(seg.start_x + dx * k, seg.start_y + dy * k) for k in range(n_pcs)]
                pts.append((seg.end_x, seg.end_y))
                pc_widths = []
                for k in range(n_pcs):
                    x0, y0 = pts[k]
                    x1, y1 = pts[k + 1]
                    chosen_w = cur_w
                    for w_try in ladder:
                        if _clears_w_stationary(x0, y0, x1, y1, seg.layer, net_id, w_try):
                            chosen_w = w_try
                            break
                    pc_widths.append(chosen_w)

                # Suppress isolated single-chunk wide bumps sandwiched between two
                # narrower chunks so tight necks aren't chopped into 3 micro-pieces.
                if n_pcs >= 3:
                    for k in range(1, n_pcs - 1):
                        if pc_widths[k] > pc_widths[k - 1] + 1e-6 and pc_widths[k] > pc_widths[k + 1] + 1e-6:
                            pc_widths[k] = max(pc_widths[k - 1], pc_widths[k + 1])

                # Merge consecutive equal-width runs, upgrading any still-narrow run
                # via orthogonal centerline micro-shift when pinched on only one side (R2-6).
                merged = []
                any_improved = False
                i = 0
                while i < n_pcs:
                    j = i
                    while j < n_pcs and abs(pc_widths[j] - pc_widths[i]) < 1e-6:
                        j += 1
                    run_w = pc_widths[i]
                    rx0, ry0 = pts[i]
                    rx1, ry1 = pts[j]
                    run_len = math.hypot(rx1 - rx0, ry1 - ry0)
                    shifted_run = None
                    if run_w < target_w - 0.01 and run_len >= 0.45:
                        shifted_run = _try_microshift_wide_run(
                            rx0, ry0, rx1, ry1, seg.layer, net_id,
                            run_w, target_w, ladder, same_net_layer_others)
                    if shifted_run is not None:
                        merged.extend(shifted_run)
                        any_improved = True
                        for ns in shifted_run:
                            nl = math.hypot(ns.end_x - ns.start_x, ns.end_y - ns.start_y)
                            if ns.width > cur_w + 0.01:
                                widened_mm += nl
                                if ns.width >= target_w - 0.01:
                                    full_mm += nl
                    else:
                        run_seg = Segment(start_x=rx0, start_y=ry0,
                                          end_x=rx1, end_y=ry1,
                                          width=run_w, layer=seg.layer, net_id=net_id)
                        merged.append(run_seg)
                        if run_w > cur_w + 0.01:
                            any_improved = True
                            widened_mm += run_len
                            if run_w >= target_w - 0.01:
                                full_mm += run_len
                    i = j

                if not any_improved:
                    continue

                if len(merged) == 1 and (id(seg) in routed_seg_ids or results is None):
                    seg.width = merged[0].width
                else:
                    net_split_map[id(seg)] = (seg, merged)
                segs_widened += 1
                net_changed = True

            if net_changed:
                nets_widened += 1
                if net_split_map:
                    new_pcb_segs = []
                    for s in pcb_data.segments:
                        entry = net_split_map.get(id(s))
                        if entry is not None:
                            orig_s, repl_list = entry
                            new_pcb_segs.extend(repl_list)
                            if id(orig_s) in routed_seg_ids:
                                split_replacements[id(orig_s)] = repl_list
                            elif results is not None:
                                orig_to_remove.append(orig_s)
                                added_all.extend(repl_list)
                        else:
                            new_pcb_segs.append(s)
                    pcb_data.segments = new_pcb_segs
                # Invalidate foreign-segment cache immediately after each net!
                if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                    pcb_data._foreign_seg_arr_cache = None
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                bump_copper_epoch(pcb_data)

        # Sync writable results write-lists for split routed segments & added input replacements (R3-2)
        if split_replacements or added_all:
            for r in (results or ()):
                if r.get('is_existing_route'):
                    continue
                ns = r.get('new_segments')
                if ns and split_replacements:
                    out_ns = []
                    changed_r = False
                    for s in ns:
                        repl = split_replacements.get(id(s))
                        if repl is not None:
                            out_ns.extend(repl)
                            changed_r = True
                        else:
                            out_ns.append(s)
                    if changed_r:
                        r['new_segments'] = out_ns
            if added_all and results is not None:
                results.append({'new_segments': list(added_all), 'new_vias': [],
                                'cleanup': 'restore_wide_net_widths'})

        stats = {
            'widened_mm': round(widened_mm, 2),
            'full_mm': round(full_mm, 2),
            'nets': nets_widened,
        }
    return segs_widened, nets_widened, orig_to_remove, added_all, stats


def smooth_octolinear_chains(results, pcb_data: PCBData, scope_net_ids=None,
                             clearance: float = 0.1,
                             keep_input_copper: bool = False,
                             net_clearances=None,
                             board_edge_clearance: float = 0.0,
                             config=None,
                             skip_net_ids=None,
                             dry_run: bool = False,
                             min_gain: float = 0.01,
                             max_net_segs: int = 400,
                             max_chain_segs: int = 100):
    """Collapse grid-A* staircase micro-jogs into octolinear shortcuts (#536).

    Walks each net's simple track chains (split at junctions, same-net vias,
    pad landings, width changes, layer changes) and greedily replaces the
    farthest reachable sub-path with an octolinear connector -- the direct
    segment when the span is already on a 45-degree bearing, else a single
    diagonal+axis elbow (_octolinear_bends). Output stays STRICTLY octolinear;
    no arbitrary-angle chords. A span is only replaced when the connector

      * keeps clearance from all foreign copper (pads / segments / vias),
        NPTH holes at their higher floor, and the board edge -- with a
        .kicad_dru layer rule replacing the base clearance on ruled layers
        (#498, which the older graze passes never honored) and a .kicad_dru
        TRACK rule raising the seg-vs-seg term on top of it (#735);
      * is shorter than the copper it replaces by at least min_gain, or
        (#958, in a second greedy phase over the shortened chain, which
        also takes the strictly shorter connectors the first phase's new
        bends expose) equal in length to floating-point roundoff with
        strictly fewer emitted legs -- a jog that is already a shortest
        octolinear path loses its needless corner at the same length;
        min_gain is never an allowance to get longer;
      * strands no same-net copper: mid-span via taps, pad touches, and
        T/X-touching sibling tracks hold their span un-collapsed unless the
        touch sits at a kept endpoint.

    Per net, the result is committed only if check_net_connectivity does not
    grade it worse than the original. The guard runs WITHOUT pour credit:
    endpoints are preserved by construction, so the track/via/pad graph
    alone must not degrade -- raw zone-outline credit would mask a real
    track loss behind fill the refill may not produce.

    POURS the moving copper carves are deliberately not consulted -- the
    same pour-blind convention routing follows; the plane finalize /
    kicad-oracle recheck downstream owns that damage (see the comment at
    the clears() block). dry_run=True measures without mutating anything --
    the #536 "is it worth it on OUR output" instrument. Soft costs are
    deliberately not consulted (the router's corridors are a routing-time
    concept); callers gate this to the final chain step -- see
    cleanup_pipeline.

    Returns (changed_count, nets_changed, original_segments_to_remove,
    added_segments, stats)."""
    from collections import defaultdict
    from check_connected import check_net_connectivity
    from geometry_utils import segment_to_segment_closest_points, segments_intersect
    from single_ended_routing import (_seg_foreign_pad_dist, _seg_foreign_seg_dist,
                                      _seg_foreign_via_dist, _seg_foreign_hole_dist,
                                      _scan_window, _foreign_pad_arrays,
                                      _foreign_seg_arrays, _foreign_via_arrays,
                                      _foreign_hole_capsules)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from check_drc import (board_edge_geometry, _point_on_board,
                           _segment_to_rings_distance, point_to_pad_distance,
                           npth_slot_capsules, segment_to_npth_slots_distance)
    from connectivity import COINCIDENCE_TOL
    from obstacle_map import resolve_hole_clearance

    # #1038: the board's DECLARED copper-to-hole floor, not the flat 0.20. The
    # smoother CHOOSES where new copper goes (a shortcut replacing a staircase
    # the router already laid clear), so it is on the raise side of
    # resolve_hole_clearance's rule: refusing a connector costs nothing but the
    # shortcut -- the original copper stays. At the flat floor it collapsed
    # spans into the 0.20-0.25 band the router had kept clear (run 32, J5's
    # NPTH hole: 0.201 / 0.212 mm against the announced 0.25). `base_clearance`
    # (#760) also honours a hole pad's own override above that floor.
    npth_clr = max(clearance, NPTH_TO_TRACK_CLEARANCE,
                   resolve_hole_clearance(pcb_data, config))

    def eff_clr(nid):
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(nid, clearance))

    def pair_base(nid, layer):
        # #498: a .kicad_dru layer rule REPLACES the net/class value on its
        # layer (may relax below it); unruled layers keep class resolution.
        base = eff_clr(nid)
        if config is not None and hasattr(config, 'layer_clearance'):
            return config.layer_clearance(layer, base)
        return base

    # The track-scoped .kicad_dru channel (#735), {obstacle_net_id: mm}. It is
    # a seg-vs-seg rule (KiCad's Type=='track' binds tracks only), so it rides
    # the FOREIGN-SEGMENT term below and never the pad/via/hole ones. Without
    # it a shortcut that clears the class floor could still collapse a
    # staircase to inside the rule -- the router stamps the raise into its
    # obstacle map, then this pass hands the space straight back (measured on
    # the track-rule e2e fixture: 0.47 mm routed, 0.40 mm after smoothing, under a
    # 0.45 mm rule). Raise-only over the already-resolved pair value, exactly
    # like config.track_obstacle_clearance does at the stamp sites.
    _trk_clr = (getattr(config, 'track_clearances', None) or None
                if config is not None else None)
    _sm_rules = getattr(config, 'rules', None) if config is not None else None
    _sm_has_coupled = bool(
        _sm_rules is not None
        and ((callable(getattr(_sm_rules, 'has_coupled_rules', None)) and _sm_rules.has_coupled_rules())
             or bool(getattr(_sm_rules, 'rules', None)))
    )
    _sm_rule_clears = (
        _make_exact_segment_clearance_checker(
            pcb_data, clearance=clearance, net_clearances=net_clearances,
            board_edge_clearance=board_edge_clearance, config=config)
        if _sm_has_coupled else None
    )

    edge_rings, edge_outer, edge_cutouts = board_edge_geometry(pcb_data.board_info)
    board_bounds = pcb_data.board_info.board_bounds
    _edge_clr = max(clearance, board_edge_clearance)
    # An NPTH SLOT is milled board edge, not a drill (#448) -- KiCad grades
    # copper against a slot wall at copper_edge_clearance, which is normally
    # ABOVE the NPTH-to-track floor the hole term below applies. Edge.Cuts
    # rings do not contain these, so without this the only floor a slot got
    # here was the lower one, and a shortcut could legally sit inside the
    # clearance the grader enforces (sofle_pico SW25: straightened 0.1mm in,
    # legal at 0.325mm, graded at 0.425mm). Geometry comes from check_drc so
    # the two cannot disagree about what counts as an edge.
    _slot_caps = npth_slot_capsules(pcb_data)

    def edge_clears(x1, y1, x2, y2, w):
        required = _edge_clr + w / 2.0 - 1e-4
        if segment_to_npth_slots_distance(_slot_caps, x1, y1, x2, y2) < required:
            return False
        if edge_rings:
            if not _point_on_board(x1, y1, edge_outer, edge_cutouts) or \
               not _point_on_board(x2, y2, edge_outer, edge_cutouts):
                return False
            return _segment_to_rings_distance(x1, y1, x2, y2, edge_rings) >= required
        if board_bounds:
            min_x, min_y, max_x, max_y = board_bounds
            return all(min(x - min_x, max_x - x, y - min_y, max_y - y) >= required
                       for x, y in ((x1, y1), (x2, y2)))
        return True

    # FINE-PITCH PAD FIELDS, from the board's OWN helpers -- `detect_bga_pitch`
    # and `get_footprint_bounds`, the two `auto_detect_bga_exclusion_zones` is
    # itself built from. A dense field's inter-pad space is escape corridor: the
    # only way out for a pad that still needs one.
    #
    # Keyed on PITCH, not on the package name. `find_components_by_type('BGA')`
    # is the obvious reuse and it is the wrong set here: ft2232h_jtag's U4 --
    # the part whose corridor this fix exists for -- is
    # `Package_QFP:LQFP-64_10x10mm_P0.5mm`, so `detect_package_type` calls it
    # QFP and the BGA filter returns nothing. (Its log line "BGA Grid Analysis
    # for U4" is the FANOUT's grid analyser, which runs on any candidate and
    # finds a pitch in a QFP's peripheral rows.) What makes the space a corridor
    # is the pitch, not the ball/lead distinction, so a 0.5mm QFP and a 0.65mm
    # BGA both qualify and ottercast's 0.2mm QFN does too.
    #
    # A static REGION deliberately, not "pads that currently lack copper": that
    # set changes on every route pass, so a guard keyed on it fires differently
    # each lap. Measured -- an earlier cut keyed on waiting pads and
    # destabilised ottercast_audio's five-pass chain (2 -> 4 nets incomplete)
    # while fixing ft2232h_jtag. A package does not move between passes.
    _dense_boxes = []
    try:
        from kicad_parser import detect_bga_pitch, get_footprint_bounds
        for _fp in pcb_data.footprints.values():
            if not pad_field_is_corridor(
                    _fp, getattr(config, 'track_width', None) or 0.15,
                    clearance):
                continue
            _dense_boxes.append(get_footprint_bounds(_fp, margin=0.0))
    except Exception:
        _dense_boxes = []

    def _in_dense_field(x1, y1, x2, y2):
        for (bx0, by0, bx1, by1) in _dense_boxes:
            if (min(x1, x2) <= bx1 and max(x1, x2) >= bx0
                    and min(y1, y2) <= by1 and max(y1, y2) >= by0):
                return True
        return False

    # Foreign-net POURS are deliberately NOT consulted (same convention as
    # routing itself, which is pour-blind): a shortcut inside a foreign pour
    # is DRC-legal -- the refill carves around it -- but can sever the pour's
    # corridor to a pad (anyshake GNDA / C75+C76 class). That damage is the
    # SAME class standard routing inflicts, and the same machinery repairs
    # it: the in-run plane finalize / kicad-oracle recheck runs AFTER this
    # pass (cleanup -> write -> finalize) on both fronts and welds what the
    # refill actually broke. Two obligations follow: the step whose finalize
    # owns the pours must carry the plane nets in its --nets (the #562
    # doctrine -- true for the final chain step this knob is meant for), and
    # the fill-model caches are invalidated below so the oracle's zone
    # credit sees the smoothed copper, never a stale pre-smoothing fill.

    # KEEP-OUTS are different: the route detoured around them BY DESIGN, and
    # a shortcut through one is a hard DRC violation no later stage repairs
    # (the run_all rule-area gate caught exactly this on default-on). Both
    # kinds: native rule areas ((keepout (tracks not_allowed)), honored
    # unconditionally) and user-drawn keepouts (config.keepout_enabled, all
    # layers). Margin mirrors add_rule_area_keepout_obstacles: copper AND
    # clearance stay out (centreline >= clearance + w/2 from the boundary).
    from mask_artwork import routing_keepouts as _rk_pm2
    _keepout_areas = []          # (rings, bbox, layer_tokens_or_None, meta)
    for _ko in _rk_pm2(pcb_data):
        if _ko.get('tracks_allowed', True):
            continue
        _poly = _ko.get('polygon') or []
        if len(_poly) < 3:
            continue
        _rings = [_poly] + [h for h in (_ko.get('holes') or []) if len(h) >= 3]
        _kxs = [p[0] for r in _rings for p in r]
        _kys = [p[1] for r in _rings for p in r]
        _kls = _ko.get('layers') or set()
        _ko_meta = _ko if _ko.get('clearance') is not None else None
        _keepout_areas.append((_rings, (min(_kxs), min(_kys), max(_kxs), max(_kys)),
                               set(_kls) if _kls else None, _ko_meta))
    # Net-filtered keep-outs (net_keepouts.py) bind only some nets; the route
    # detoured around them for those nets, so a shortcut must not undo it.
    for _ko in (getattr(pcb_data, '_net_keepouts', None) or []):
        if _ko.get('tracks_allowed', True):
            continue
        _poly = _ko['polygon']
        _keepout_areas.append(([_poly] + [h for h in (_ko.get('holes') or []) if len(h) >= 3],
                               (min(p[0] for p in _poly), min(p[1] for p in _poly),
                                max(p[0] for p in _poly), max(p[1] for p in _poly)),
                               set(_ko.get('layers') or ()) or None, _ko))
    if getattr(config, 'keepout_enabled', False):
        for _kz in (getattr(pcb_data, 'keepout_zones', None) or []):
            if len(_kz.points) >= 3:
                _kxs = [p[0] for p in _kz.points]
                _kys = [p[1] for p in _kz.points]
                _keepout_areas.append(([list(_kz.points)],
                                       (min(_kxs), min(_kys), max(_kxs), max(_kys)),
                                       None, None))

    def _ko_on_layer(kls, layer):
        if kls is None:
            return True                     # empty layer list = all layers
        return (layer in kls or '*.Cu' in kls
                or (layer in ('F.Cu', 'B.Cu') and bool({'F&B.Cu', 'F&B'} & kls)))

    def keepout_clears(x1, y1, x2, y2, layer, w, net_id=None):
        if not _keepout_areas:
            return True
        from obstacle_map import point_in_polygon, point_to_polygon_edge_distance
        from net_keepouts import binds as _nk_binds
        base_margin = clearance + w / 2.0
        _nname = getattr(pcb_data.nets.get(net_id), 'name', '') if net_id is not None else ''
        for rings, (kx0, ky0, kx1, ky1), kls, nko in _keepout_areas:
            if not _ko_on_layer(kls, layer):
                continue
            _is_mask_ko = (nko is not None and nko.get('mask_artwork', False))
            if nko is not None and not _is_mask_ko and not (_nname and _nk_binds(nko, _nname)):
                continue
            if nko is not None and not _is_mask_ko and nko.get('keep_in', False):
                from net_keepouts import segment_violates_keep_in as _nk_ki_seg2
                if _nk_ki_seg2(x1, y1, x2, y2, w, nko):
                    return False
                continue
            margin = (float(nko['clearance']) + w / 2.0) if (_is_mask_ko and nko.get('clearance') is not None) else base_margin
            if (max(x1, x2) < kx0 - margin or min(x1, x2) > kx1 + margin or
                    max(y1, y2) < ky0 - margin or min(y1, y2) > ky1 + margin):
                continue
            n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.1) + 1)
            for q in range(n + 1):
                t = q / n
                px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
                inside = False
                for ring in rings:          # even-odd: holes un-block
                    if point_in_polygon(px, py, ring):
                        inside = not inside
                if inside:
                    return False
                if any(point_to_polygon_edge_distance(px, py, ring) < margin
                       for ring in rings):
                    return False
        return True

    import os as _665os
    _665trace = bool(_665os.environ.get('KICAD_665_TRACE'))

    def clears(x1, y1, x2, y2, layer, net_id, w):
        if _sm_rule_clears is not None:
            return _sm_rule_clears(x1, y1, x2, y2, layer, net_id, w)
        eff = pair_base(net_id, layer)
        win = _scan_window(pcb_data, eff + w / 2.0, net_clearances, _trk_clr)
        # Phase 2.5 Task 1 prefilter: if the per-stage field's lower bound over
        # the crossed cells already exceeds every threshold, the exact kernels
        # provably pass -- skip them. Any uncertainty (a dirty cell from an
        # intra-stage splice commit, or a bound below threshold) falls through
        # to the exact kernels unchanged.
        fld = None if _cf_disabled else _cf_fields.get(layer)
        if fld is not None:
            dirty, dminx, dminy, dres = _cf_dirty[layer]
            if not _cf_crosses_dirty(dirty, dminx, dminy, dres, x1, y1, x2, y2):
                win_all = max(win, _scan_window(pcb_data, npth_clr + w / 2.0))
                bnd = _cf_bound(fld, x1, y1, x2, y2)
                if bnd is not None and bnd >= win_all:
                    if _own_net_npth_hole_dist(pcb_data, net_id, x1, y1, x2, y2) >= npth_clr + w / 2.0 - 1e-4:
                        return True
                    return False
        if _rust_spatial_idx is not None and not _665trace:
            _rv = _rust_spatial_idx.fast_copper_verdict(
                net_id, layer, x1, y1, x2, y2, w, eff, win)
            if _rv is False:
                return False
            if _rv is True:
                hd = min(
                    _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                                           base_clearance=npth_clr),
                    _own_net_npth_hole_dist(pcb_data, net_id, x1, y1, x2, y2),
                )
                _ok_s = (hd >= npth_clr + w / 2.0 - 1e-4 and
                         edge_clears(x1, y1, x2, y2, w) and
                         keepout_clears(x1, y1, x2, y2, layer, w, net_id))
                if _ok_s and getattr(pcb_data, '_pairwise_clearances', None):
                    from clearance_core import segment_violates_pairwise_moats as _cc_moat_bad
                    if _cc_moat_bad(pcb_data, net_id, x1, y1, x2, y2, layer, w):
                        return False
                return _ok_s
        if _inc_seg_cache is not None:
            _inc_seg_cache.ensure_layer_cached(layer)
        pd = _seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                   base_clearance=eff, net_clearances=net_clearances,
                                   window=win)
        if pd < eff + w / 2.0 - 1e-4:
            return False
        d = min(pd,
                _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      net_clearances=net_clearances, base_clearance=eff,
                                      track_clearances=_trk_clr),  # dru track rules
                _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      net_clearances=net_clearances, base_clearance=eff))
        hd = min(
            _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                                   base_clearance=npth_clr),  # #1038, per-hole #760
            _own_net_npth_hole_dist(pcb_data, net_id, x1, y1, x2, y2),
        )
        ok = (d >= eff + w / 2.0 - 1e-4 and
              hd >= npth_clr + w / 2.0 - 1e-4 and
              edge_clears(x1, y1, x2, y2, w) and
              keepout_clears(x1, y1, x2, y2, layer, w, net_id))
        if ok and getattr(pcb_data, '_pairwise_clearances', None):
            from clearance_core import segment_violates_pairwise_moats as _cc_moat_bad
            if _cc_moat_bad(pcb_data, net_id, x1, y1, x2, y2, layer, w):
                ok = False
        if _665trace and ok:
            # #665 forensics: re-check the pad distance with a FRESH pad
            # array (cache detached); a disagreement = a stale/poisoned
            # cache at the exact acceptance moment.
            _saved = getattr(pcb_data, '_foreign_pad_arr_cache', None)
            if _saved is not None:
                del pcb_data._foreign_pad_arr_cache
            pd_fresh = _seg_foreign_pad_dist(
                pcb_data, net_id, x1, y1, x2, y2, layer,
                base_clearance=eff, net_clearances=net_clearances, window=win)
            if _saved is not None:
                pcb_data._foreign_pad_arr_cache = _saved
            if abs(pd_fresh - pd) > 1e-6:
                print(f"    [665] STALE PAD CACHE: net {net_id} "
                      f"({x1:.2f},{y1:.2f})-({x2:.2f},{y2:.2f}) {layer} "
                      f"w={w} cached_d={pd:.3f} fresh_d={pd_fresh:.3f}")
        return ok

    def _clears_batch(layer, net_id, w, segs, arrays=None):
        """Vectorized clears() over a set of legs (same net/layer/width). Returns
        a numpy bool array of per-leg pass flags -- bit-for-bit the same verdict
        as calling clears() once per leg -- with edge + keepout checks applied
        per leg.

        C1 (#bulk-profile): when ``arrays`` is not None it carries PRE-WINDOWED
        foreign-array subsets -- ``(pad_arrs_or_None_or_empty,
        seg_arrs_or_empty_or_full...)`` -- computed once per CHAIN from its
        bounding box (+ scan windows). Each subset provably contains every
        obstacle whose bbox can reach within its scan window of ANY candidate
        leg in that chain -- a superset of every per-leg ``near`` mask -- so
        passing it into the batch kernels yields bit-for-bit identical verdicts
        while shrinking the matrix ops from full-layer to chain-local."""
        import numpy as np
        if _sm_rule_clears is not None:
            return np.array([_sm_rule_clears(s[0], s[1], s[2], s[3], layer, net_id, w) for s in segs], dtype=bool)
        eff = pair_base(net_id, layer)
        win = _scan_window(pcb_data, eff + w / 2.0, net_clearances, _trk_clr)
        hwin = _scan_window(pcb_data, npth_clr + w / 2.0)
        x1s = np.array([s[0] for s in segs]); y1s = np.array([s[1] for s in segs])
        x2s = np.array([s[2] for s in segs]); y2s = np.array([s[3] for s in segs])
        nids = [net_id] * len(segs)
        if arrays is None:
            pd = _cf_pad_b(pcb_data, nids, x1s, y1s, x2s, y2s, layer,
                           base_clearance=eff,
                           net_clearances=net_clearances,
                           window=win)
            sd = _cf_seg_b(pcb_data, nids, x1s, y1s, x2s, y2s, layer,
                           net_clearances=net_clearances,
                           base_clearance=eff,
                           track_clearances=_trk_clr,
                           window=win)
            vd = _cf_via_b(pcb_data, nids, x1s, y1s, x2s, y2s,
                           layer,
                           net_clearances=net_clearances,
                           base_clearance=eff,
                           window=win)
            hd = _cf_hole_b(pcb_data,
                            nids,
                            x1s,
                            y1s,
                            x2s,
                            y2s,
                            window=hwin)
        else:
            pw_pad_, pw_seg_, pw_via_, pw_hole_ = arrays
            pd = (_cf_pad_b(pcb_data,
                            nids,
                            x1s,
                            y1s,
                            x2s,
                            y2s,
                            layer,
                            base_clearance=eff,
                            net_clearances=net_clearances,
                            window=win,
                            arrays=pw_pad_) if pw_pad_
                  else np.full(len(segs), 1e9))
            sd = (_cf_seg_b(pcb_data,
                            nids,
                            x1s,
                            y1s,
                            x2s,
                            y2s,
                            layer,
                            net_clearances=net_clearances,
                            base_clearance=eff,
                            track_clearances=_trk_clr,
                            window=win,
                            arrays=pw_seg_) if pw_seg_
                  else np.full(len(segs), 1e9))
            vd = (_cf_via_b(pcb_data,
                            nids,
                            x1s,
                            y1s,
                            x2s,
                            y2s,
                            layer,
                            net_clearances=net_clearances,
                            base_clearance=eff,
                            window=win,
                            arrays=pw_via_) if pw_via_
                  else np.full(len(segs), 1e9))
            hd = (_cf_hole_b(pcb_data,
                             nids,
                             x1s,
                             y1s,
                             x2s,
                             y2s,
                             window=hwin,
                             arrays=pw_hole_) if pw_hole_
                  else np.full(len(segs), 1e9))
        ok = ((pd >= eff + w / 2.0 - 1e-4) &
              (sd >= eff + w / 2.0 - 1e-4) &
              (vd >= eff + w / 2.0 - 1e-4) &
              (hd >= npth_clr + w / 2.0 - 1e-4))
        _has_pw_b = bool(getattr(pcb_data, '_pairwise_clearances', None))
        if _has_pw_b:
            from clearance_core import segment_violates_pairwise_moats as _cc_moat_bad_b
        for _k, (_x1, _y1, _x2, _y2) in enumerate(segs):
            if ok[_k] and (
                not (
                    _own_net_npth_hole_dist(pcb_data, net_id, _x1, _y1, _x2, _y2) >= npth_clr + w / 2.0 - 1e-4
                    and edge_clears(_x1, _y1, _x2, _y2, w)
                    and keepout_clears(_x1, _y1, _x2, _y2, layer, w, net_id)
                )
                or (_has_pw_b and _cc_moat_bad_b(pcb_data, net_id, _x1, _y1, _x2, _y2, layer, w))
            ):
                ok[_k] = False
        return ok

    # C1 (#bulk-profile): pre-window the foreign arrays once per CHAIN instead
    # of scanning the full-layer arrays in every batch-kernel call. Every
    # candidate leg of a chain lies inside the chain's bounding box (_bb), so an
    # obstacle whose own bbox cannot reach within its scan window of _bb cannot
    # reach within that window of ANY candidate leg -- dropping it is provably
    # verdict-preserving (it is a superset of every per-leg ``near`` mask). The
    # returned tuple is (pad_arrs, seg_arrs, via_arrs, hole_arrs) where each is
    # either None (nothing on this layer / nothing to window) or the matching
    # pre-windowed array tuple for the batch kernels. Gated by
    # KICAD_SMOOTH_PREWINDOW (default ON; '0' restores the full-array scan for
    # A/B equivalence testing).
    import os as _pw_os
    _pw_enabled = (_pw_os.environ.get('KICAD_SMOOTH_PREWINDOW', '1').strip().lower()
                   not in ('0', 'false', 'off', 'no'))

    def _prewindow_arrays(layer, net_id, w, bb):
        """Return pre-windowed foreign-array subsets for one chain (its bbox
        ``bb`` = (min_x, min_y, max_x, max_y)) or None when disabled. See the
        C1 note above for the exactness argument."""
        if not _pw_enabled:
            return None
        import numpy as np
        eff = pair_base(net_id, layer)
        win = _scan_window(pcb_data, eff + w / 2.0, net_clearances, _trk_clr)
        hwin = _scan_window(pcb_data, npth_clr + w / 2.0)
        bx0, by0, bx1, by1 = bb
        out = []
        # Pads: keep a pad when its global-axis bbox (centre +/- ext) can reach
        # within ``win`` of the chain bbox.
        nids_pad, cx, cy, hx, hy, crr_, rc_, rs_, ex_, ey_, plc_, custom = \
            _foreign_pad_arrays(pcb_data, layer)
        # CUSTOM (polygon) pads live in a separate list that the ``keep`` mask
        # cannot filter; they must ALWAYS ride along (the batch kernel checks
        # them per-segment via _custom_pad_min_dist). So when any custom pad
        # exists we must return a pad tuple even if the regular-pad subset is
        # empty -- returning None would skip the custom checks entirely.
        if cx.size or custom:
            keep = ((cx + ex_ >= bx0 - win) & (cx - ex_ <= bx1 + win) &
                    (cy + ey_ >= by0 - win) & (cy - ey_ <= by1 + win))
            if keep.any() or custom:
                out.append((nids_pad[keep], cx[keep], cy[keep], hx[keep],
                            hy[keep], crr_[keep], rc_[keep], rs_[keep],
                            ex_[keep], ey_[keep], plc_[keep], custom))
            else:
                out.append(None)
        else:
            out.append(None)
        # Segments (+ vias folded in): keep a seg when its bbox (min/max +/-
        # half-width) can reach within ``win`` of the chain bbox.
        nid_fs_, fax_, fay_, fbx_, fby_, fhw_ = _foreign_seg_arrays(pcb_data, layer)
        if nid_fs_.size:
            fminx = np.minimum(fax_, fbx_) - fhw_
            fmaxx = np.maximum(fax_, fbx_) + fhw_
            fminy = np.minimum(fay_, fby_) - fhw_
            fmaxy = np.maximum(fay_, fby_) + fhw_
            keep = ((fmaxx >= bx0 - win) & (fminx <= bx1 + win) &
                    (fmaxy >= by0 - win) & (fminy <= by1 + win))
            if keep.any():
                out.append((nid_fs_[keep], fax_[keep], fay_[keep],
                            fbx_[keep], fby_[keep], fhw_[keep]))
            else:
                out.append(None)
        else:
            out.append(None)
        # Vias: keep a via when its centre can reach within ``win`` of the chain
        # bbox (radius folded into the window).
        nids_via_, cx_, cy_, rad_ = _foreign_via_arrays(pcb_data)
        if cx_.size:
            keep = ((cx_ >= bx0 - win - rad_) & (cx_ <= bx1 + win + rad_) &
                    (cy_ >= by0 - win - rad_) & (cy_ <= by1 + win + rad_))
            if keep.any():
                out.append((nids_via_[keep], cx_[keep], cy_[keep], rad_[keep]))
            else:
                out.append(None)
        else:
            out.append(None)
        # NPTH holes: keep a hole when its capsule bbox can reach within ``hwin``
        # of the chain bbox.
        nid_h_, hax_, hay_, hbx_, hby_, hr_ = _foreign_hole_capsules(pcb_data)
        if nid_h_.size:
            hminx = np.minimum(hax_, hbx_) - hr_
            hmaxx = np.maximum(hax_, hbx_) + hr_
            hminy = np.minimum(hay_, hby_) - hr_
            hmaxy = np.maximum(hay_, hby_) + hr_
            keep = ((hmaxx >= bx0 - hwin) & (hminx <= bx1 + hwin) &
                    (hmaxy >= by0 - hwin) & (hminy <= by1 + hwin))
            if keep.any():
                out.append((nid_h_[keep], hax_[keep], hay_[keep],
                            hbx_[keep], hby_[keep], hr_[keep]))
            else:
                out.append(None)
        else:
            out.append(None)
        return tuple(out)

    def vk(x, y):
        return (round(x, 3), round(y, 3))

    def worse(before, after):
        return ((before.get('connected') and not after.get('connected')) or
                len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or
                (after.get('num_components') or 1) > (before.get('num_components') or 1))

    routed_seg_result = {}
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_result[id(s)] = r

    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if s.net_id and (scope_net_ids is None or s.net_id in scope_net_ids):
            segs_by_net[s.net_id].append(s)

    skip_net_ids = set(skip_net_ids or ())

    removed_ids = set()
    original_to_remove = []
    added_segments = []
    nets_changed = 0
    stats = {'nets': 0, 'nets_skipped_large': 0, 'chains': 0, 'spans': 0,
             'segs_removed': 0, 'segs_added': 0, 'saved_mm': 0.0,
             'chains_reverted': 0}

    # Phase 2.5 Task 1: per-layer all-copper clearance field built once per
    # stage, plus dirty-region tracking so intra-stage splice commits never make
    # the prefilter unsafe (any candidate crossing a dirty cell falls through to
    # exact). The field is a valid lower bound on FOREIGN distance everywhere
    # (own copper only ever lowers it), so pruning is safe whenever it fires.
    from clearance_field import (build_field as _cf_build,
                                 field_lower_bound as _cf_bound,
                                 new_dirty_grid as _cf_new_dirty,
                                 stamp_dirty as _cf_stamp_dirty,
                                 segment_crosses_dirty as _cf_crosses_dirty)
    from clearance_batch import (_seg_foreign_pad_dist_batch as _cf_pad_b,
                                 _seg_foreign_seg_dist_batch as _cf_seg_b,
                                 _seg_foreign_via_dist_batch as _cf_via_b,
                                 _seg_foreign_hole_dist_batch as _cf_hole_b,
                                 _seg_foreign_seg_dist_batch,
                                 IncrementalForeignSegCache as _IncForeignSegCache,
                                 SpatialClearanceAdapter as _SpatialClearanceAdapter)
    import os as _cfo2
    _cf_disabled = bool(_cfo2.environ.get('KICAD_CF_DISABLE'))
    _cf_fields = {}   # layer -> LayerField (built lazily, once per stage)
    _cf_dirty = {}    # layer -> (dirty_grid, minx, miny, res)
    _CF_GROUP = 10    # j-values per batched clears group (Task 2)

    def _cf_get(layer):
        f = _cf_fields.get(layer)
        if f is None:
            f = _cf_build(pcb_data, layer)
            _cf_fields[layer] = f
            _cf_dirty[layer] = _cf_new_dirty(pcb_data, layer)
        return f

    # This pass edits copper only by SPLICING pcb_data.segments, and drops
    # the foreign-segment cache at every splice below, so between its own
    # invalidations the cache is trusted (no per-query O(segments) digest,
    # see _foreign_seg_arrays); the flag is cleared on every exit path.
    _inc_seg_cache = None
    _rust_spatial_idx = None
    _so_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
        _inc_seg_cache = _IncForeignSegCache(pcb_data)
        _rust_spatial_idx = _SpatialClearanceAdapter(
            pcb_data, net_clearances=net_clearances, track_clearances=_trk_clr,
            base_clearance=clearance, config=config)
        if not _rust_spatial_idx.available:
            _rust_spatial_idx = None
        for net_id in sorted(segs_by_net.keys()):
            if net_id in skip_net_ids:
                continue
            net_segs = segs_by_net[net_id]
            if len(net_segs) < 2:
                continue
            if len(net_segs) > max_net_segs:
                stats['nets_skipped_large'] += 1
                continue
            stats['nets'] += 1
            net_pads = pcb_data.pads_by_net.get(net_id, [])
            net_vias = vias_by_net.get(net_id, [])

            candidates = [s for s in net_segs
                          if not getattr(s, 'graphic', False)
                          and (not keep_input_copper or id(s) in routed_seg_result)
                          and math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) > 1e-6]
            if len(candidates) < 2:
                continue

            # Endpoint incidence over ALL same-net segments (any layer/width): an
            # interior chain vertex must be touched by exactly its two chain
            # segments -- a third endpoint there (other width, other layer via a
            # barrel, a tee) makes it an anchor.
            inc = defaultdict(int)
            for s in net_segs:
                inc[vk(s.start_x, s.start_y)] += 1
                inc[vk(s.end_x, s.end_y)] += 1
            via_pts = {vk(v.x, v.y) for v in net_vias}

            def pad_reach(pad):
                return math.hypot(pad.size_x, pad.size_y) / 2.0

            def pad_on_layer(pad, layer):
                return layer in pad.layers or any('*' in L for L in pad.layers)

            groups = defaultdict(list)
            for s in candidates:
                groups[(s.layer, round(s.width, 4))].append(s)

            before = None
            net_changed = False
            for (layer, w), gsegs in sorted(groups.items()):
                if len(gsegs) < 2:
                    continue
                gadj = defaultdict(list)
                for s in gsegs:
                    gadj[vk(s.start_x, s.start_y)].append(s)
                    gadj[vk(s.end_x, s.end_y)].append(s)

                def pad_anchored(x, y):
                    for pad in net_pads:
                        if not pad_on_layer(pad, layer):
                            continue
                        r = pad_reach(pad) + w / 2.0 + COINCIDENCE_TOL
                        if abs(x - pad.global_x) > r or abs(y - pad.global_y) > r:
                            continue
                        if point_to_pad_distance(x, y, pad) <= w / 2.0 + COINCIDENCE_TOL:
                            return True
                    return False

                def interior(v):
                    return (len(gadj[v]) == 2 and inc[v] == 2 and v not in via_pts
                            and not pad_anchored(v[0], v[1]))

                anchors = [v for v in gadj if not interior(v)]
                used = set()
                for start_key in anchors:
                    for seg0 in list(gadj[start_key]):
                        if id(seg0) in used:
                            continue
                        # Walk from this anchor to the next anchor, carrying the
                        # ACTUAL endpoint coordinates (keys are only adjacency).
                        chain = []
                        if vk(seg0.start_x, seg0.start_y) == start_key:
                            vpts = [(seg0.start_x, seg0.start_y)]
                        else:
                            vpts = [(seg0.end_x, seg0.end_y)]
                        cur_key = start_key
                        s = seg0
                        while True:
                            used.add(id(s))
                            chain.append(s)
                            if vk(s.start_x, s.start_y) == cur_key:
                                nxt_pt = (s.end_x, s.end_y)
                            else:
                                nxt_pt = (s.start_x, s.start_y)
                            vpts.append(nxt_pt)
                            cur_key = vk(*nxt_pt)
                            if cur_key == start_key:
                                break                     # ring
                            if not interior(cur_key) or len(chain) >= max_chain_segs:
                                break
                            nxt = [t for t in gadj[cur_key] if id(t) not in used]
                            if not nxt:
                                break
                            s = nxt[0]
                        if cur_key == start_key or len(chain) < 2:
                            continue
                        stats['chains'] += 1
                        n = len(chain)
                        cum = [0.0]
                        for k in range(n):
                            cum.append(cum[-1] + math.hypot(vpts[k + 1][0] - vpts[k][0],
                                                            vpts[k + 1][1] - vpts[k][1]))

                        # Same-net copper touching the chain mid-body: each touch
                        # pins its span unless the touch sits at a kept endpoint.
                        # (touch_x, touch_y, chain_seg_index, reach)
                        chain_ids = {id(s) for s in chain}
                        _cxs = [p[0] for p in vpts]
                        _cys = [p[1] for p in vpts]
                        _bb = (min(_cxs), min(_cys), max(_cxs), max(_cys))
                        touches = []
                        for v in net_vias:
                            r = getattr(v, 'size', 0.0) / 2.0 + w / 2.0 + COINCIDENCE_TOL
                            for k in range(n):
                                if _pt_seg_dist(v.x, v.y, vpts[k][0], vpts[k][1],
                                                vpts[k + 1][0], vpts[k + 1][1]) < r:
                                    touches.append((v.x, v.y, k, r))
                        pad_touches = []  # (pad, chain_seg_index)
                        for pad in net_pads:
                            if not pad_on_layer(pad, layer):
                                continue
                            r = pad_reach(pad) + w / 2.0 + COINCIDENCE_TOL
                            for k in range(n):
                                if _pt_seg_dist(pad.global_x, pad.global_y,
                                                vpts[k][0], vpts[k][1],
                                                vpts[k + 1][0], vpts[k + 1][1]) < r:
                                    pad_touches.append((pad, k))
                        for o in net_segs:
                            if id(o) in chain_ids or o.layer != layer:
                                continue
                            r = (o.width + w) / 2.0 + COINCIDENCE_TOL
                            # bbox prefilter: sibling nowhere near the chain
                            if (max(o.start_x, o.end_x) < _bb[0] - r or
                                    min(o.start_x, o.end_x) > _bb[2] + r or
                                    max(o.start_y, o.end_y) < _bb[1] - r or
                                    min(o.start_y, o.end_y) > _bb[3] + r):
                                continue
                            _obb = (min(o.start_x, o.end_x) - r,
                                    min(o.start_y, o.end_y) - r,
                                    max(o.start_x, o.end_x) + r,
                                    max(o.start_y, o.end_y) + r)
                            for k in range(n):
                                if (max(vpts[k][0], vpts[k + 1][0]) < _obb[0] or
                                        min(vpts[k][0], vpts[k + 1][0]) > _obb[2] or
                                        max(vpts[k][1], vpts[k + 1][1]) < _obb[1] or
                                        min(vpts[k][1], vpts[k + 1][1]) > _obb[3]):
                                    continue
                                # Mid-body X-crossings connect copper too (#162
                                # self-crossings exist) but have no close endpoint
                                # pair -- take the true crossing point; collinear
                                # overlaps pin at the sibling's midpoint.
                                if segments_intersect(vpts[k][0], vpts[k][1],
                                                      vpts[k + 1][0], vpts[k + 1][1],
                                                      o.start_x, o.start_y,
                                                      o.end_x, o.end_y):
                                    xp = _seg_cross_point(vpts[k][0], vpts[k][1],
                                                          vpts[k + 1][0], vpts[k + 1][1],
                                                          o.start_x, o.start_y,
                                                          o.end_x, o.end_y)
                                    if xp is None:
                                        xp = ((o.start_x + o.end_x) / 2.0,
                                              (o.start_y + o.end_y) / 2.0)
                                    touches.append((xp[0], xp[1], k, r))
                                    continue
                                d, pt_on_chain, _pt2 = segment_to_segment_closest_points(
                                    Segment(start_x=vpts[k][0], start_y=vpts[k][1],
                                            end_x=vpts[k + 1][0], end_y=vpts[k + 1][1],
                                            width=w, layer=layer, net_id=net_id), o)
                                if d < r:
                                    touches.append((pt_on_chain[0], pt_on_chain[1], k, r))

                        # Greedy farthest-reachable-vertex shortcutting, in TWO
                        # phases (#536, #958). Phase 1 is the original rule --
                        # accept a connector only when it saves at least min_gain
                        # -- and is unchanged, so it saves exactly the copper it
                        # saved before. Phase 2 walks the phase-1 polyline again
                        # under the same rule -- so a strictly shorter connector
                        # that a phase-1 elbow exposes is taken too -- and ALSO
                        # accepts a connector of EQUAL length (floating-point
                        # roundoff only; min_gain is never a growth allowance)
                        # when it emits strictly fewer legs: a grid jog that is
                        # already a shortest octolinear path (diag / axis / diag)
                        # collapses to one bend at the same length. The
                        # tie-break must not ride in phase 1: taken farthest-first
                        # it commits an equal-length prefix and its end vertex,
                        # pre-empting a strictly shorter span that starts inside
                        # it (a shortest-path detour around a pad: joint pass 3
                        # legs at 10.24 mm, two phases 3 legs at 9.66 mm --
                        # tests/test_958_smoother_equal_length.py).
                        #
                        # Same-net touches were found on the ORIGINAL legs. On a
                        # later polyline a touch pins the leg its original leg
                        # maps to (when that leg was kept) plus every leg within
                        # its reach -- the rule the list was built with -- so a
                        # touch phase 1 left at a kept endpoint pins the legs
                        # around that vertex in phase 2.
                        _tl = {}
                        for tx, ty, k, r in touches:
                            _tl.setdefault((tx, ty, r), set()).add(k)
                        touch_list = [(tx, ty, r, ks) for (tx, ty, r), ks in _tl.items()]
                        _pl = {}
                        for pad, k in pad_touches:
                            _pl.setdefault(id(pad), (pad, set()))[1].add(k)
                        pad_list = list(_pl.values())

                        def _legsets(poly, leg_pos):
                            m = len(poly) - 1
                            tl, pl = [], []
                            for tx, ty, r, ks in touch_list:
                                legs = {leg_pos[k] for k in ks if leg_pos[k] is not None}
                                for p in range(m):
                                    if _pt_seg_dist(tx, ty, poly[p][0], poly[p][1],
                                                    poly[p + 1][0], poly[p + 1][1]) < r:
                                        legs.add(p)
                                tl.append((tx, ty, r, legs))
                            for pad, ks in pad_list:
                                legs = {leg_pos[k] for k in ks if leg_pos[k] is not None}
                                r = pad_reach(pad) + w / 2.0 + COINCIDENCE_TOL
                                for p in range(m):
                                    if _pt_seg_dist(pad.global_x, pad.global_y,
                                                    poly[p][0], poly[p][1],
                                                    poly[p + 1][0], poly[p + 1][1]) < r:
                                        legs.add(p)
                                pl.append((pad, legs))
                            return tl, pl

                        # clears() is a function of FOREIGN copper only, which
                        # nothing inside this chain's evaluation changes (the
                        # commit comes after both phases), and phase 2 re-asks
                        # phase 1's blocked probes -- same endpoints, same bends
                        # -- so one memo per chain makes the second phase cost
                        # only its genuinely new legs (measured on splitflap's
                        # signal step: 5128 probes / 2.3 s before #958, 8525 /
                        # 3.7 s with a bare second phase, 4666 / 2.1 s memoised).
                        _cmemo = {}

                        def clears_m(x1, y1, x2, y2):
                            key = (x1, y1, x2, y2)
                            v = _cmemo.get(key)
                            if v is None:
                                v = _cmemo[key] = clears(x1, y1, x2, y2, layer, net_id, w)
                            return v

                        def collapse(poly, leg_pos, allow_tie):
                            """One greedy pass over polyline poly -> {i: (j, pts)}."""
                            m = len(poly) - 1
                            pcum = [0.0]
                            for p in range(m):
                                pcum.append(pcum[-1] + math.hypot(poly[p + 1][0] - poly[p][0],
                                                                  poly[p + 1][1] - poly[p][1]))
                            tl, pl = _legsets(poly, leg_pos)

                            def span_free(i, j):
                                ax, ay = poly[i]
                                bx, by = poly[j]
                                for tx, ty, r, legs in tl:
                                    if any(i <= p < j for p in legs):
                                        if math.hypot(tx - ax, ty - ay) >= r and \
                                           math.hypot(tx - bx, ty - by) >= r:
                                            return False
                                # Pad touches are exempt only when the pad EXACTLY
                                # touches a kept endpoint's capsule end -- a bounding-
                                # radius "near the endpoint" test waived mid-span pad
                                # contacts on big rect pads (anyshake GNDA: C75/C76
                                # stranded, masked in-pass by pour outline credit).
                                for pad, legs in pl:
                                    if any(i <= p < j for p in legs):
                                        if point_to_pad_distance(ax, ay, pad) > w / 2.0 + COINCIDENCE_TOL and \
                                           point_to_pad_distance(bx, by, pad) > w / 2.0 + COINCIDENCE_TOL:
                                            return False
                                return True

                            out = {}
                            i = 0
                            while i < m:
                                found = None
                                for j in range(m, i + 1, -1):
                                    sub_len = pcum[j] - pcum[i]
                                    if not allow_tie and sub_len <= min_gain:
                                        break             # closer spans only shrink
                                    if not span_free(i, j):
                                        continue
                                    A, B = poly[i], poly[j]
                                    for inter in _octolinear_bends(A, B):
                                        pts = [A] + inter + [B]
                                        lengths = [math.hypot(b[0] - a[0], b[1] - a[1])
                                                   for a, b in zip(pts, pts[1:])]
                                        new_len = sum(lengths)
                                        _is_tie = (allow_tie
                                                   and abs(new_len - sub_len) <= _SMOOTH_TIE_TOL
                                                   and sum(d > _SMOOTH_DEGENERATE_LEG
                                                           for d in lengths) < j - i)
                                        if new_len > sub_len - min_gain and not _is_tie:
                                            continue
                                        # No EQUAL-LENGTH rearrangement inside a
                                        # FINE-PITCH pad field (#958 + this).
                                        #
                                        # Straightening does not add copper -- it
                                        # MOVES it. A staircase hugs its own
                                        # corner; the diagonal replacing it cuts
                                        # across, sweeping through the space the
                                        # steps left open. Between 0.5mm-pitch
                                        # balls that space is the escape corridor
                                        # for a pad that still needs one, and
                                        # BOTH variants are DRC-legal, so
                                        # clears() cannot choose between them. A
                                        # tie buys one fewer leg; it must not buy
                                        # it there.
                                        #
                                        # Measured on ft2232h_jtag, +1V8 under
                                        # U4's 18x18 0.5mm BGA -- 3.8728mm either
                                        # way, 3 legs vs 2:
                                        #   run at y=102.900  ->  run at y=102.600
                                        # 0.15mm from where /OSCI's #666
                                        # bare-ball escape drops its via. The
                                        # dogbone failed, the rescue failed, and
                                        # /OSCI shipped in two pieces.
                                        #
                                        # Strictly-shorter collapses are
                                        # untouched, inside the field as well --
                                        # those pay real length for the space,
                                        # the trade #536 has always made.
                                        if _is_tie and _dense_boxes and any(
                                                _in_dense_field(pts[q][0], pts[q][1],
                                                                pts[q + 1][0], pts[q + 1][1])
                                                for q in range(len(pts) - 1)):
                                            continue
                                        if all(clears_m(pts[q][0], pts[q][1],
                                                        pts[q + 1][0], pts[q + 1][1])
                                               for q in range(len(pts) - 1)):
                                            found = (j, pts)
                                            break
                                    if found:
                                        break
                                if found:
                                    out[i] = found
                                    i = found[0]
                                else:
                                    i += 1
                            return out

                        def apply(tagged, out):
                            """Splice accepted spans into a tagged polyline
                            [(x, y, original_vertex_or_None)]. A bend within a
                            hair of its span endpoint (near-diagonal spans put it
                            there) is dropped and the endpoint kept exact, so no
                            sliver leg is emitted; the gap is far below
                            SOFT_JOINT_MIN_GAP."""
                            res = []
                            k = 0
                            while k < len(tagged):
                                if k in out:
                                    j, pts = out[k]
                                    res.append(tagged[k])
                                    for x, y in pts[1:-1]:
                                        if (math.hypot(x - pts[0][0], y - pts[0][1])
                                                > _SMOOTH_DEGENERATE_LEG and
                                                math.hypot(x - pts[-1][0], y - pts[-1][1])
                                                > _SMOOTH_DEGENERATE_LEG):
                                            res.append((x, y, None))
                                    k = j
                                else:
                                    res.append(tagged[k])
                                    k += 1
                            return res

                        tagged = [(x, y, k) for k, (x, y) in enumerate(vpts)]
                        tagged = apply(tagged, collapse(vpts, list(range(n)), False))
                        pos = {t[2]: p for p, t in enumerate(tagged) if t[2] is not None}
                        leg_pos = [pos[k] if (k in pos and pos.get(k + 1) == pos[k] + 1)
                                   else None for k in range(n)]
                        tagged = apply(tagged, collapse([(t[0], t[1]) for t in tagged],
                                                        leg_pos, True))

                        # Back onto ORIGINAL vertex indices: each run between two
                        # surviving original vertices that is not the untouched
                        # original leg is one span (its pts may hold 2+ legs).
                        spans = {}
                        p = 0
                        while p < len(tagged) - 1:
                            a = tagged[p][2]
                            q = p + 1
                            while tagged[q][2] is None:
                                q += 1
                            b = tagged[q][2]
                            if not (q == p + 1 and b == a + 1):
                                pts = [(t[0], t[1]) for t in tagged[p:q + 1]]
                                new_len = sum(math.hypot(pts[r + 1][0] - pts[r][0],
                                                         pts[r + 1][1] - pts[r][1])
                                              for r in range(len(pts) - 1))
                                spans[a] = (b, pts, max(0.0, cum[b] - cum[a] - new_len))
                            p = q
                        if not spans:
                            continue

                        new_chain_segs = []
                        removed_chain = []
                        gain = 0.0
                        k = 0
                        while k < n:
                            if k in spans:
                                j, pts, g = spans[k]
                                gain += g
                                for q in range(len(pts) - 1):
                                    # Drop degenerate elbow legs (near-diagonal
                                    # spans put the bend within a hair of an
                                    # endpoint); the sub-writer-precision gap is
                                    # far below SOFT_JOINT_MIN_GAP.
                                    if math.hypot(pts[q + 1][0] - pts[q][0],
                                                  pts[q + 1][1] - pts[q][1]) > _SMOOTH_DEGENERATE_LEG:
                                        new_chain_segs.append(Segment(
                                            start_x=pts[q][0], start_y=pts[q][1],
                                            end_x=pts[q + 1][0], end_y=pts[q + 1][1],
                                            width=w, layer=layer, net_id=net_id))
                                removed_chain.extend(chain[k:j])
                                k = j
                            else:
                                k += 1
                        # NO pour credit in the guard (deliberate, unlike the graze
                        # nudge): raw zone-OUTLINE credit overstates the real fill
                        # (clearance carving), so it can bless a chain whose
                        # removed span was the only REAL path to a pad (anyshake
                        # GNDA). Endpoints are preserved by construction, so
                        # requiring the track/via/pad graph alone not to degrade
                        # costs nothing on genuinely pour-served nets.
                        if before is None:
                            before = check_net_connectivity(net_id, net_segs, net_vias,
                                                            net_pads, [],
                                                            pcb_data=pcb_data)
                        _rm = {id(s) for s in removed_chain}
                        trial = [s for s in net_segs if id(s) not in _rm] + new_chain_segs
                        if worse(before, check_net_connectivity(net_id, trial, net_vias,
                                                                net_pads, [],
                                                                pcb_data=pcb_data)):
                            stats['chains_reverted'] += 1
                            continue

                        stats['spans'] += len(spans)
                        stats['segs_removed'] += len(removed_chain)
                        stats['segs_added'] += len(new_chain_segs)
                        stats['saved_mm'] += gain
                        if dry_run:
                            continue

                        res = None
                        for s in removed_chain:
                            if id(s) in routed_seg_result:
                                removed_ids.add(id(s))
                                res = res or routed_seg_result[id(s)]
                            else:
                                original_to_remove.append(s)
                        if res is None:
                            res = {'new_segments': [], 'new_vias': [],
                                   'cleanup': 'smooth_octolinear'}
                            results.append(res)
                        res['new_segments'] = list(res.get('new_segments') or []) + new_chain_segs
                        added_segments.extend(new_chain_segs)
                        # Splice pcb_data NOW, per commit (#508 finding 5): later
                        # chains/nets must see this one's copper at its new place.
                        pcb_data.segments = [s for s in pcb_data.segments
                                             if id(s) not in _rm] + new_chain_segs
                        bump_copper_epoch(pcb_data)
                        _inc_seg_cache.apply_splice(removed_chain, new_chain_segs)
                        if _rust_spatial_idx is not None:
                            _rust_spatial_idx.apply_splice(removed_chain, new_chain_segs)
                        # Stamp the clearance field's dirty grid (#1067). The
                        # field is built ONCE per stage from the copper present
                        # at the start, and `clears()` trusts it whenever the
                        # candidate crosses no dirty cell -- so a splice that
                        # is not stamped leaves the prefilter reading a stale
                        # field and accepting a shortcut that grazes copper
                        # added earlier in this same stage. `stamp_dirty` was
                        # imported for exactly this and never called: the grid
                        # was created all-False and stayed all-False, so
                        # `_cf_crosses_dirty` always returned False and the
                        # guard was dead. Reviving it is inert on the board
                        # that led here (glasgow_revC at --via-cost 40: the
                        # prefilter's bound on the offending segment is -0.234,
                        # far below threshold, so it never fired) -- kept as a
                        # correctness fix for the case it was written for, not
                        # as a fix for that board.
                        for _ns in new_chain_segs:
                            _dg = _cf_dirty.get(_ns.layer)
                            if _dg is not None:
                                _cf_stamp_dirty(_dg[0], _dg[1], _dg[2], _dg[3],
                                                _ns.start_x, _ns.start_y,
                                                _ns.end_x, _ns.end_y)
                        net_segs = trial
                        net_changed = True
            if net_changed:
                nets_changed += 1
    finally:
        _exit_trust_foreign_caches(pcb_data, _so_trust_tok)
    if removed_ids:
        for r in results:
            segs = r.get('new_segments')
            if segs:
                r['new_segments'] = [s for s in segs if id(s) not in removed_ids]
    if not dry_run:
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    if not dry_run and (removed_ids or original_to_remove):
        # Added copper carves pours the cached fill models don't know about;
        # a stale model OVER-credits fill for every later consumer (zone
        # credit, oracle skip gates). Removal-only passes may skip this
        # (stale = under-credit = conservative); an adding pass must not.
        try:
            delattr(pcb_data, '_plane_fill_models')
        except AttributeError:
            pass
        try:
            import plane_fill_model as _pfm
            _pfm._MODELS_BY_ZONE_ID.clear()
        except Exception:
            pass

    stats['saved_mm'] = round(stats['saved_mm'], 4)
    return (len(removed_ids) + len(original_to_remove) + len(added_segments),
            nets_changed, original_to_remove, added_segments, stats)


def _geometric_collapse(vpts, max_deviation: float, forced=()):
    """Indices of the vertices that survive a pure-geometry collinear collapse.

    Deviation is measured from the vertex to the line joining the LAST KEPT
    point and the next one -- not to its immediate neighbours -- so the error
    of a 3+ piece run is bounded against the segment that will actually be
    emitted, instead of accumulating one hop at a time.

    A vertex that doubles back (the two legs point opposite ways) is always
    kept: the union of those two capsules is SHORTER than the joined span, so
    collapsing it would ADD copper. That case is same-net overlapping copper
    (issue #606), which this pass deliberately leaves alone.
    """
    kept = [0]
    for i in range(1, len(vpts) - 1):
        if i in forced:
            kept.append(i)
            continue
        ax, ay = vpts[kept[-1]]
        bx, by = vpts[i]
        cx, cy = vpts[i + 1]
        abx, aby = bx - ax, by - ay
        bcx, bcy = cx - bx, cy - by
        if math.hypot(abx, aby) <= 0.0 or math.hypot(bcx, bcy) <= 0.0:
            kept.append(i)
            continue
        if abx * bcx + aby * bcy <= 0.0:          # doubles back -- never merge
            kept.append(i)
            continue
        acx, acy = cx - ax, cy - ay
        L = math.hypot(acx, acy)
        dev = abs(acx * (ay - by) - (ax - bx) * acy) / L if L > 0.0 else 0.0
        if dev > max_deviation:
            kept.append(i)
    kept.append(len(vpts) - 1)
    return kept


def _collapse_collinear_vertices(vpts, max_deviation: float, pad_cover=None):
    """The collinear collapse of a chain's vertices, with PAD CUSTODY held.

    Geometry alone would let every collinear vertex go -- the merged capsule is
    the union of the ones it replaces, so the copper is identical and any pad
    the chain physically touched, it still touches. But connectivity is not
    graded on the copper: ``check_connected`` credits a pad at a segment
    ENDPOINT (``connectivity.endpoint_reaches_pad``), not at its closest point
    the way ``_pad_touches_copper_group`` does. Dropping a vertex that sits in a
    pad can therefore lose that pad's credit in the MODEL while the board is
    unchanged -- a phantom open that the downstream repair passes would then
    "fix" by adding copper nobody needed.

    So a vertex is droppable only when every same-net pad covering it also
    covers a vertex that SURVIVES. Re-solved to a fixpoint (each round forces
    the orphaned vertices back and recollapses) because forcing one vertex back
    changes which line the others are measured against.

    ``pad_cover`` is a callable (x, y) -> frozenset of pad ids, NOT a
    precomputed list: it is consulted only once the cheap geometric pass has
    found something to merge. Most chains on a board have no collinear joint at
    all, and pad_cover is the expensive part (a scan of the net's pads per
    vertex), so paying it per chain up front made the pass several times
    dearer for no result. None disables the custody rule entirely.
    """
    kept_idx = _geometric_collapse(vpts, max_deviation)
    if len(kept_idx) == len(vpts) or pad_cover is None:
        return [vpts[i] for i in kept_idx]

    pad_sets = [pad_cover(px, py) for (px, py) in vpts]
    if not any(pad_sets):
        return [vpts[i] for i in kept_idx]

    forced = set()
    while True:
        keep_set = set(kept_idx)
        covered = set()
        for i in kept_idx:
            covered |= pad_sets[i]
        orphaned = [i for i in range(len(vpts))
                    if i not in keep_set and not (pad_sets[i] <= covered)]
        if not orphaned:
            return [vpts[i] for i in kept_idx]
        forced.update(orphaned)
        kept_idx = _geometric_collapse(vpts, max_deviation, forced)


def merge_collinear_segments(results, pcb_data: PCBData, scope_net_ids=None,
                             keep_input_copper: bool = False,
                             max_deviation: float = 1e-6,
                             max_net_segs: int = 4000,
                             max_chain_segs: int = 1000,
                             dry_run: bool = False):
    """Join collinear same-net/same-layer/same-width track pieces (#811).

    ``simplify_path`` collapses collinear points at PATH level, before copper is
    emitted. Everything after that can re-introduce a collinear joint, and until
    this pass nothing joined them back, so a dead-straight track shipped as two
    or three separate segments. Measured sources, per-pass instrumented on
    splitflap_driver (25 joints at the end of the pipeline):

      * ``smooth_octolinear_chains``  +10 -- the elbow it substitutes lands
        collinear with the neighbouring kept segment, a joint it never revisits;
      * route emission                 11 -- terminal exact-pad stubs that
        ``_merge_terminal_to_exact`` declined (the merged span would graze), and
        multipoint links whose paths are simplified INDEPENDENTLY then joined;
      * ``prune_redundant_cycles``     +4 -- dropping a cycle branch turns a
        degree-3 junction into a collinear degree-2 joint;
      * ``close_soft_joints``          +1 -- its bridge is collinear with the
        two ends it joins, by construction.

    Denser boards carry proportionally more: kicad_files/routed_output.kicad_pcb
    ships 322 removable segments of 1701 (19%), with 78 straight tracks broken
    into three pieces.

    THE PASS MOVES NO COPPER. A joint is merged only when the shared vertex lies
    within ``max_deviation`` of the line joining its neighbours AND the two legs
    point the same way, so the merged capsule is the union of the originals. The
    default 1e-6 mm is KiCad's own internal unit (1 nm) -- below the board's
    coordinate resolution, so the copper polygon is unchanged, not merely close.
    That is not a guess at what is safe: the real population is bit-exactly
    collinear (deviation <= 1e-12 mm on every one of 322/25/81 joints measured
    across three boards), while genuine sub-degree KINKS sit at 1.2-2.4 um and
    are correctly left alone. Because nothing moves, this pass needs none of the
    clearance/connectivity guards the shape passes carry, and it is the one
    copper pass that may run AFTER ``close_soft_joints``: merging a bridge into
    its neighbours keeps the joint closed rather than reopening it.

    Merge eligibility comes from smooth_octolinear_chains' anchor model, with
    one deliberate difference. A vertex is interior only when the two chain
    segments are the ONLY same-net copper touching it (any layer, any width)
    and no same-net via sits there -- our connectivity model joins segments and
    barrels at ENDPOINTS, so merging across a tee or a barrel would strand that
    branch in the model even though the board is unchanged. A same-net PAD over
    the vertex does NOT veto the merge, because this pass keeps the copper the
    pad touches; instead the pad's custody is carried per vertex and a vertex is
    dropped only when every pad covering it also covers a surviving vertex (see
    _collapse_collinear_vertices). That distinction matters: pad-covered joints
    are 15 of the 25 on splitflap_driver -- the terminal exact-pad stubs that
    are the issue's own screenshot -- so vetoing them outright would have left
    the reported case unfixed. KiCad-locked segments are never merged at all:
    the user pinned that exact track.

    Overlapping (rather than merely touching) same-net copper is a different
    defect with a different fix -- see issue #606; this pass does not address it.

    Returns (merged_count, nets_changed, original_segments_to_remove,
    added_segments, stats)."""
    from collections import defaultdict
    from check_drc import point_to_pad_distance
    from connectivity import COINCIDENCE_TOL

    def vk(x, y):
        return (round(x, 3), round(y, 3))

    routed_seg_result = {}
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_result[id(s)] = r

    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if s.net_id and (scope_net_ids is None or s.net_id in scope_net_ids):
            segs_by_net[s.net_id].append(s)

    removed_ids = set()
    original_to_remove = []
    added_segments = []
    nets_changed = 0
    stats = {'nets': 0, 'nets_skipped_large': 0, 'chains': 0, 'joints': 0,
             'segs_removed': 0, 'segs_added': 0}

    for net_id in sorted(segs_by_net.keys()):
        net_segs = segs_by_net[net_id]
        if len(net_segs) < 2:
            continue
        if len(net_segs) > max_net_segs:
            stats['nets_skipped_large'] += 1
            continue
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        net_vias = vias_by_net.get(net_id, [])

        candidates = [s for s in net_segs
                      if not getattr(s, 'graphic', False)
                      and not _locked(s)
                      and (not keep_input_copper or id(s) in routed_seg_result)
                      and math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) > 1e-9]
        if len(candidates) < 2:
            continue
        stats['nets'] += 1

        # Endpoint incidence over ALL same-net segments (any layer/width): a
        # third endpoint at a vertex (other width, other layer via a barrel, a
        # tee) makes it an anchor, not an interior point.
        inc = defaultdict(int)
        for s in net_segs:
            inc[vk(s.start_x, s.start_y)] += 1
            inc[vk(s.end_x, s.end_y)] += 1
        via_pts = {vk(v.x, v.y) for v in net_vias}

        groups = defaultdict(list)
        for s in candidates:
            groups[(s.layer, round(s.width, 4))].append(s)

        net_changed = False
        for (layer, w), gsegs in sorted(groups.items()):
            if len(gsegs) < 2:
                continue
            gadj = defaultdict(list)
            for s in gsegs:
                gadj[vk(s.start_x, s.start_y)].append(s)
                gadj[vk(s.end_x, s.end_y)].append(s)

            def pad_cover(x, y, _layer=layer, _w=w):
                """Ids of the same-net pads whose copper covers this point --
                the vertex's pad CUSTODY, which the collapse must not orphan.
                Same geometry smooth_octolinear_chains anchors on; here it is
                carried per vertex instead of vetoing the vertex outright."""
                out = set()
                for pad in net_pads:
                    if not (_layer in pad.layers or any('*' in L for L in pad.layers)):
                        continue
                    r = math.hypot(pad.size_x, pad.size_y) / 2.0 + _w / 2.0 + COINCIDENCE_TOL
                    if abs(x - pad.global_x) > r or abs(y - pad.global_y) > r:
                        continue
                    if point_to_pad_distance(x, y, pad) <= _w / 2.0 + COINCIDENCE_TOL:
                        out.add(id(pad))
                return frozenset(out)

            def interior(v):
                # A pad-covered vertex is NOT vetoed here (unlike smoothing,
                # which moves copper and so must not shortcut across a pad):
                # the merge keeps the copper, and pad custody is enforced per
                # vertex in _collapse_collinear_vertices instead. A third
                # same-net endpoint (inc > 2) and a via DO veto: our
                # connectivity model joins those at endpoints, so merging
                # across one would strand the third branch in the model.
                return len(gadj[v]) == 2 and inc[v] == 2 and v not in via_pts

            anchors = [v for v in gadj if not interior(v)]
            used = set()
            for start_key in anchors:
                for seg0 in list(gadj[start_key]):
                    if id(seg0) in used:
                        continue
                    # Walk anchor -> anchor, carrying the ACTUAL endpoint
                    # coordinates (the vk() keys are adjacency only).
                    chain = []
                    if vk(seg0.start_x, seg0.start_y) == start_key:
                        vpts = [(seg0.start_x, seg0.start_y)]
                    else:
                        vpts = [(seg0.end_x, seg0.end_y)]
                    cur_key = start_key
                    s = seg0
                    while True:
                        used.add(id(s))
                        chain.append(s)
                        if vk(s.start_x, s.start_y) == cur_key:
                            nxt_pt = (s.end_x, s.end_y)
                        else:
                            nxt_pt = (s.start_x, s.start_y)
                        vpts.append(nxt_pt)
                        cur_key = vk(*nxt_pt)
                        if cur_key == start_key:
                            break                     # ring
                        if not interior(cur_key) or len(chain) >= max_chain_segs:
                            break
                        nxt = [t for t in gadj[cur_key] if id(t) not in used]
                        if not nxt:
                            break
                        s = nxt[0]
                    if cur_key == start_key or len(chain) < 2:
                        continue
                    stats['chains'] += 1

                    kept = _collapse_collinear_vertices(vpts, max_deviation,
                                                        pad_cover)
                    if len(kept) == len(vpts):
                        continue

                    new_chain_segs = [
                        Segment(start_x=kept[q][0], start_y=kept[q][1],
                                end_x=kept[q + 1][0], end_y=kept[q + 1][1],
                                width=w, layer=layer, net_id=net_id)
                        for q in range(len(kept) - 1)]
                    stats['joints'] += len(vpts) - len(kept)
                    stats['segs_removed'] += len(chain)
                    stats['segs_added'] += len(new_chain_segs)
                    if dry_run:
                        continue

                    res = None
                    for s in chain:
                        if id(s) in routed_seg_result:
                            removed_ids.add(id(s))
                            res = res or routed_seg_result[id(s)]
                        else:
                            original_to_remove.append(s)
                    if res is None:
                        res = {'new_segments': [], 'new_vias': [],
                               'cleanup': 'merge_collinear'}
                        results.append(res)
                    res['new_segments'] = list(res.get('new_segments') or []) + new_chain_segs
                    added_segments.extend(new_chain_segs)
                    # Splice pcb_data NOW, per chain (#508 finding 5), so the
                    # board and the write-list never disagree mid-pass.
                    _rm = {id(s) for s in chain}
                    pcb_data.segments = [s for s in pcb_data.segments
                                         if id(s) not in _rm] + new_chain_segs
                    net_changed = True
        if net_changed:
            nets_changed += 1

    if removed_ids:
        for r in results:
            segs = r.get('new_segments')
            if segs:
                r['new_segments'] = [s for s in segs if id(s) not in removed_ids]
    if not dry_run:
        if hasattr(pcb_data, '_foreign_seg_arr_cache'):
            pcb_data._foreign_seg_arr_cache = None
        pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
    # NO fill-model invalidation, unlike the shape passes: the copper polygon is
    # unchanged, so every cached pour model stays exactly as valid as it was.
    return (stats['segs_removed'] - stats['segs_added'], nets_changed,
            original_to_remove, added_segments, stats)


def _seg_worst_offender(pcb_data, net_id, s, clearance, net_clearances=None,
                        config=None):
    """The single worst foreign-copper offender below clearance of segment `s`:
    returns (shortfall_mm, t, away_x, away_y) or None. t is the parameter of the
    closest approach along `s`; (away_x, away_y) is the unit direction that
    increases the distance. Distances are edge-to-centreline, sampled like the
    _seg_foreign_*_dist trio (pads as their board-axis rect).

    #436: `clearance` should be the moving net's own floor (max(global, own
    class)); when `net_clearances` (net_id -> class clr) is given, each foreign
    element's class EXCESS over `clearance` is subtracted from its distance, so
    the shortfall ranking and the away-shift honor KiCad's pairwise max(own,
    foreign) per offender (e.g. a signal grazing an SMA-class trace is ranked by
    its 0.35 shortfall, not the 0.1 global).

    #617: `config` is optional and used only for `resolve_hole_clearance`'s
    explicit `config.hole_clearance` override -- the board read itself is
    driven by `pcb_data.source_path`, so a caller with no config in hand still
    gets the board's declared floor."""
    import numpy as np
    from single_ended_routing import (_foreign_pad_arrays, _foreign_seg_arrays,
                                      _foreign_via_arrays, _foreign_hole_capsules)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from obstacle_map import resolve_hole_clearance

    def _excess(fnids):
        # per-foreign class clearance above `clearance` (the moving net's floor)
        if not net_clearances:
            return np.zeros(len(fnids), dtype=float)
        return np.array([max(0.0, net_clearances.get(int(f), clearance) - clearance)
                         for f in fnids], dtype=float)
    required = clearance + s.width / 2.0
    # NPTH mounting/mechanical holes carry no copper, so the pad/seg/via terms
    # miss them; a track crossing one is graded at the higher NPTH-to-track floor
    # (issue #308, urti GND vs J3's hole). Their required clearance differs from
    # the copper terms, so the worst offender is chosen by SHORTFALL, not raw
    # edge distance (a hole 0.15 away can out-rank a via 0.12 away).
    # #617: the board's own min_hole_clearance raises this floor too, so the
    # shortfall ranking sees the same band check_drc grades at. This is a
    # DETECTOR -- raising it can only make a real violation visible to the
    # micro-shift, never refuse a repair.
    # #760: the hole PAD's own local_clearance is the remaining term. check_drc
    # grades copper-to-hole at max(npth_clr, lc) (#326/#505), so a hole carrying
    # an override above the fab floor was ranked below what the grader requires.
    # It is per-hole, not board-wide, so it is folded into the DISTANCE as a
    # class-style excess (like the pad/seg/via terms' #436 _excess) and the
    # scalar `hole_required` still names the flat floor.
    hole_floor = max(clearance, NPTH_TO_TRACK_CLEARANCE,
                     resolve_hole_clearance(pcb_data, config))
    hole_required = hole_floor + s.width / 2.0
    # The per-hole excess also has to be SEEABLE: the sampling window `R`
    # below is sized from the requirement, so an override wider than it would
    # window out the very hole it applies to. Widen by the largest excess on
    # the board (cached with the capsules, so this costs nothing).
    _hcaps = _foreign_hole_capsules(pcb_data)
    hole_excess_max = (float(np.maximum(0.0, _hcaps[6] - hole_floor).max())
                       if _hcaps[6].size else 0.0)
    x1, y1, x2, y2 = s.start_x, s.start_y, s.end_x, s.end_y
    n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.005) + 1)
    ts = np.linspace(0.0, 1.0, n + 1)
    sx = x1 + (x2 - x1) * ts
    sy = y1 + (y2 - y1) * ts
    R = max(required, hole_required + hole_excess_max) + 0.2
    best = None  # (shortfall, t, qx, qy)

    def consider(dist, i, qx, qy, req=required):
        nonlocal best
        sf = req - dist
        if best is None or sf > best[0]:
            best = (sf, float(ts[i]), float(qx), float(qy))

    nids, cx, cy, hx, hy, cr, rc, rs, ex, ey, plc, _custom = \
        _foreign_pad_arrays(pcb_data, s.layer)
    # CUSTOM (polygon) pads are kept out of the rounded-rect arrays and get the
    # exact check_drc outline distance instead (the bbox model both manufactured
    # phantom grazes and mis-sized real ones). The away direction is from the
    # nearest point of the polygons' copper (upstream b1ba6647a): for a pad
    # drawn off its anchor, the anchor-centered bbox held the grazing track
    # itself and produced a zero-length direction.
    _sminx = x1 if x1 < x2 else x2
    _smaxx = x2 if x1 < x2 else x1
    _sminy = y1 if y1 < y2 else y2
    _smaxy = y2 if y1 < y2 else y1
    _TILE_CELLS = 65536
    if _custom:
        from check_drc import point_to_pad_distance as _p2pd, _nearest_point_on_polys
        for _cnid, _cpad in _custom:
            if _cnid == net_id:
                continue
            _exc = max((getattr(_cpad, 'local_clearance', 0.0) or 0.0) - clearance, 0.0)
            _bx0, _by0, _bx1, _by1 = _pad_copper_bbox(_cpad)
            _rc = R + _exc
            if _bx1 < _sminx - _rc or _bx0 > _smaxx + _rc or _by1 < _sminy - _rc or _by0 > _smaxy + _rc:
                continue
            for _i in range(len(sx)):
                _d = _p2pd(float(sx[_i]), float(sy[_i]), _cpad) - _exc
                if best is None or (required - _d) > best[0]:
                    _qx, _qy = _nearest_point_on_polys(float(sx[_i]), float(sy[_i]),
                                                       _cpad.polygons)
                    consider(_d, _i, _qx, _qy)
    if cx.size:
        # Per-pad local/footprint clearance overrides (#326): widen the window
        # by the largest excess and subtract each pad's excess from its
        # distance ("effective distance"), so the shortfall ranking and the
        # computed shift honor the pad's own required clearance.
        Rp = R + max(0.0, float(plc.max()) - clearance) if plc.size else R
        near = ((cx + ex >= _sminx - Rp) & (cx - ex <= _smaxx + Rp) &
                (cy + ey >= _sminy - Rp) & (cy - ey <= _smaxy + Rp) &
                (nids != net_id))
        if near.any():
            fcx, fcy, fhx, fhy, fcr = cx[near], cy[near], hx[near], hy[near], cr[near]
            frc, frs = rc[near], rs[near]
            fexc = np.maximum(plc[near] - clearance, 0.0) + _excess(nids[near])  # +#436 class
            fihx = fhx - fcr
            fihy = fhy - fcr
            rows = max(1, _TILE_CELLS // max(1, fcx.size))
            best_p = None  # (d, i, qx, qy)
            for r0 in range(0, sx.size, rows):
                sxc = sx[r0:r0 + rows]
                syc = sy[r0:r0 + rows]
                ddx = sxc[:, None] - fcx[None, :]
                ddy = syc[:, None] - fcy[None, :]
                plx = ddx * frc[None, :] + ddy * frs[None, :]
                ply = -ddx * frs[None, :] + ddy * frc[None, :]
                qlxi = np.clip(plx, -fihx[None, :], fihx[None, :])
                qlyi = np.clip(ply, -fihy[None, :], fihy[None, :])
                vx = plx - qlxi; vy = ply - qlyi
                vlen = np.hypot(vx, vy)
                d = vlen - fcr[None, :] - fexc[None, :]
                ic, jc = np.unravel_index(int(np.argmin(d)), d.shape)
                dv = float(d[ic, jc])
                if best_p is None or dv < best_p[0]:
                    vl = float(vlen[ic, jc])
                    safe_v = vl if vl > 1e-12 else 1.0
                    qlx_v = float(qlxi[ic, jc]) + float(fcr[jc]) * float(vx[ic, jc]) / safe_v
                    qly_v = float(qlyi[ic, jc]) + float(fcr[jc]) * float(vy[ic, jc]) / safe_v
                    qx_v = float(fcx[jc]) + qlx_v * float(frc[jc]) - qly_v * float(frs[jc])
                    qy_v = float(fcy[jc]) + qlx_v * float(frs[jc]) + qly_v * float(frc[jc])
                    best_p = (dv, r0 + ic, qx_v, qy_v)
            if best_p is not None:
                consider(best_p[0], best_p[1], best_p[2], best_p[3])

    fnid, fax, fay, fbx, fby, fhw = _foreign_seg_arrays(pcb_data, s.layer)
    if fnid.size:
        near = ((np.maximum(fax, fbx) + fhw >= _sminx - R) &
                (np.minimum(fax, fbx) - fhw <= _smaxx + R) &
                (np.maximum(fay, fby) + fhw >= _sminy - R) &
                (np.minimum(fay, fby) - fhw <= _smaxy + R) & (fnid != net_id))
        if near.any():
            ax, ay, bx, by, hw = fax[near], fay[near], fbx[near], fby[near], fhw[near]
            abx, aby = bx - ax, by - ay
            L2 = np.where(abx * abx + aby * aby > 0, abx * abx + aby * aby, 1.0)
            fexc_s = _excess(fnid[near])
            rows = max(1, _TILE_CELLS // max(1, ax.size))
            best_s = None
            for r0 in range(0, sx.size, rows):
                sxc = sx[r0:r0 + rows]
                syc = sy[r0:r0 + rows]
                tt = np.clip(((sxc[:, None] - ax[None, :]) * abx[None, :] +
                              (syc[:, None] - ay[None, :]) * aby[None, :]) / L2[None, :], 0.0, 1.0)
                qx = ax[None, :] + tt * abx[None, :]
                qy = ay[None, :] + tt * aby[None, :]
                d = np.hypot(sxc[:, None] - qx, syc[:, None] - qy) - hw[None, :] - fexc_s[None, :]
                ic, jc = np.unravel_index(int(np.argmin(d)), d.shape)
                dv = float(d[ic, jc])
                if best_s is None or dv < best_s[0]:
                    best_s = (dv, r0 + ic, float(qx[ic, jc]), float(qy[ic, jc]))
            if best_s is not None:
                consider(best_s[0], best_s[1], best_s[2], best_s[3])

    vnid, vx, vy, vr = _foreign_via_arrays(pcb_data)
    if vx.size:
        _scx = (_sminx + _smaxx) * 0.5
        _scy = (_sminy + _smaxy) * 0.5
        _shx = (_smaxx - _sminx) * 0.5 + R
        _shy = (_smaxy - _sminy) * 0.5 + R
        near = ((np.abs(vx - _scx) <= _shx + vr) &
                (np.abs(vy - _scy) <= _shy + vr) &
                (vnid != net_id))
        if near.any():
            fcx, fcy, fr = vx[near], vy[near], vr[near]
            fexc_v = _excess(vnid[near])
            rows = max(1, _TILE_CELLS // max(1, fcx.size))
            best_v = None
            for r0 in range(0, sx.size, rows):
                sxc = sx[r0:r0 + rows]
                syc = sy[r0:r0 + rows]
                d = np.hypot(sxc[:, None] - fcx[None, :], syc[:, None] - fcy[None, :]) - fr[None, :] - fexc_v[None, :]
                ic, jc = np.unravel_index(int(np.argmin(d)), d.shape)
                dv = float(d[ic, jc])
                if best_v is None or dv < best_v[0]:
                    best_v = (dv, r0 + ic, float(fcx[jc]), float(fcy[jc]))
            if best_v is not None:
                consider(best_v[0], best_v[1], best_v[2], best_v[3])

    hnid, hax, hay, hbx, hby, hr, hlc = _hcaps
    if hnid.size:
        near = ((np.maximum(hax, hbx) + hr >= _sminx - R) &
                (np.minimum(hax, hbx) - hr <= _smaxx + R) &
                (np.maximum(hay, hby) + hr >= _sminy - R) &
                (np.minimum(hay, hby) - hr <= _smaxy + R) & (hnid != net_id))
        if near.any():
            ax, ay, bx, by, rr = hax[near], hay[near], hbx[near], hby[near], hr[near]
            # #760 per-hole override excess over the flat floor (see hole_floor)
            hex_ = np.maximum(0.0, hlc[near] - hole_floor)
            abx, aby = bx - ax, by - ay
            L2 = np.where(abx * abx + aby * aby > 0, abx * abx + aby * aby, 1.0)
            rows = max(1, _TILE_CELLS // max(1, ax.size))
            best_h = None
            for r0 in range(0, sx.size, rows):
                sxc = sx[r0:r0 + rows]
                syc = sy[r0:r0 + rows]
                tt = np.clip(((sxc[:, None] - ax[None, :]) * abx[None, :] +
                              (syc[:, None] - ay[None, :]) * aby[None, :]) / L2[None, :], 0.0, 1.0)
                qx = ax[None, :] + tt * abx[None, :]
                qy = ay[None, :] + tt * aby[None, :]
                d = np.hypot(sxc[:, None] - qx, syc[:, None] - qy) - rr[None, :] - hex_[None, :]
                ic, jc = np.unravel_index(int(np.argmin(d)), d.shape)
                dv = float(d[ic, jc])
                if best_h is None or dv < best_h[0]:
                    best_h = (dv, r0 + ic, float(qx[ic, jc]), float(qy[ic, jc]))
            if best_h is not None:
                consider(best_h[0], best_h[1], best_h[2], best_h[3], hole_required)

    if best is None or best[0] <= 1e-4:
        return None
    shortfall, t, qx, qy = best
    px, py = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
    norm = math.hypot(px - qx, py - qy)
    if norm < 1e-6:
        return None  # centreline inside the offender: an overlap, not a graze
    return (shortfall, t, (px - qx) / norm, (py - qy) / norm)


def nudge_grazing_microshift(results, pcb_data: PCBData, scope_net_ids=None,
                             clearance: float = 0.1,
                             max_shift: float = 0.025,
                             keep_input_copper: bool = False,
                             net_clearances=None,
                             board_edge_clearance: float = 0.0,
                             config=None) -> Tuple[int, int, List[Segment], List[Segment]]:
    """Micro-shift copper that still grazes after prune / re-bend / neck (#276).

    Complements nudge_grazing_octolinear, which keeps a jog's anchor endpoints
    FIXED -- useless when the closest approach IS an anchor (a terminal joint
    vertex 8-16um inside the required clearance, e.g. ottercast C58.1) or when
    the only fix is a tiny sideways bow mid-segment (butterstick CATG vs a
    foreign via). Two moves, each by the measured shortfall plus a hair -- the
    minimum copper displacement that restores clearance:

      * VERTEX shift (closest approach at/near an endpoint): move that endpoint
        -- and every same-net same-layer segment sharing the exact vertex --
        directly away from the offender. Terminal joints have slack: their
        endpoint sits inside an adjoining stub's copper body, so a tiny slide
        keeps the copper-overlap join; the connectivity gate proves it. A
        vertex carrying a via never moves (layer-stack alignment).
      * BOW (closest approach mid-segment): split at the approach and offset a
        short middle section perpendicular, away from the offender.

    Every candidate is verified to clear ALL foreign copper (pad/track/via)
    and the board edge at its own width, and to not worsen the net's
    connectivity, before it replaces the original geometry -- the pass can only
    remove a graze, never introduce one or disconnect a net. A graze that no
    candidate clears is left for the DRC report.

    ``max_shift`` HARD-caps how far any copper may move (callers pass half the
    routing grid step): this pass is strictly a micrometre-scale touch-up, so a
    graze needing more than that is genuinely mis-routed and must stay visible
    in the DRC report rather than be papered over with a wild move.

    Returns (segments_changed, nets_changed, original_segments_to_remove,
    added_segments) -- same contract as nudge_grazing_octolinear.

    #617: `config` is optional and only feeds `resolve_hole_clearance`'s
    explicit `config.hole_clearance` override; the board's declared
    min_hole_clearance is read off `pcb_data.source_path` either way."""
    from collections import defaultdict
    from check_connected import check_net_connectivity
    from single_ended_routing import (_seg_foreign_pad_dist, _seg_foreign_seg_dist,
                                      _seg_foreign_via_dist, _seg_foreign_hole_dist,
                                      _scan_window)
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from obstacle_map import resolve_hole_clearance

    # NPTH (no-copper) drill holes are graded at the higher NPTH-to-track floor,
    # and the copper distance terms don't see them (issue #308, urti GND vs J3).
    # #617: raised to the board's own min_hole_clearance when it declares one
    # above that floor. This pass MOVES copper by the measured shortfall, so
    # raising the floor both makes it SEE a declared-band graze it used to miss
    # and stops it "fixing" other copper INTO that band. Raise-only.
    #
    # DELIBERATE TRADE the raised floor makes: the same term sits in the
    # candidate-acceptance clears() below, so on a DECLARING board a copper-
    # graze repair whose only escape direction points at a hole is REFUSED
    # outright when every candidate would land inside the declared band --
    # the graze stays. That is the right side of the trade (check_drc grades
    # the declared band as a real violation since #616, so "fixing" the graze
    # would manufacture a counted DRC hit), but it is a trade, not a free
    # win: on a silent board the same repair proceeds.
    # tests/test_617_pcb_modification_hole_clearance.py pins both arms.
    #
    # #760: `npth_clr` is the board-wide floor; the hole PAD's own
    # local_clearance is per-hole, so it is folded into the DISTANCE by passing
    # `base_clearance=npth_clr` to _seg_foreign_hole_dist (excess over the floor
    # is subtracted, #436 style) rather than into this scalar -- otherwise ONE
    # overriding hole would raise the floor for every hole on the board. The
    # same term goes to the fast pre-filter below AND to the candidate-
    # acceptance clears(); splitting them would be worse than leaving both flat,
    # since a graze the pre-filter cannot see is never offered a repair.
    # This inherits #617's trade in full: on a board declaring an override, a
    # repair whose only escape points at that hole is now REFUSED rather than
    # made, which is the right side of the trade (check_drc counts the declared
    # band) but is a trade. Corpus scope: ulx3s AUDIO1 only (2 pads, 0.400 over
    # the 0.20 floor); the other 35 NPTH pads on the 22 tracked boards carry no
    # binding override, so this is numerically inert on all of them.
    #
    # The IDENTICAL clears() block in nudge_grazing_octolinear (~:3687) is one
    # of the sites #617 left flat and stays flat -- match by function, not text.
    npth_clr = max(clearance, NPTH_TO_TRACK_CLEARANCE,
                   resolve_hole_clearance(pcb_data, config))

    def eff_clr(nid):
        # #436: the moving net's own clearance floor = max(global, its netclass).
        # Foreign-net class EXCESS above this is folded in by the distance
        # functions / _seg_worst_offender when net_clearances is passed.
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(nid, clearance))

    routed_seg_result = {}
    for r in results:
        for s in r.get('new_segments') or []:
            routed_seg_result[id(s)] = r

    from check_drc import (board_edge_geometry, _point_on_board, _segment_to_rings_distance,
                           npth_slot_capsules, segment_to_npth_slots_distance)
    edge_rings, edge_outer, edge_cutouts = board_edge_geometry(pcb_data.board_info)
    board_bounds = pcb_data.board_info.board_bounds
    _edge_clr = max(clearance, board_edge_clearance)  # #438 honor board edge rule
    # An NPTH SLOT is milled board edge, not a drill (#448): KiCad grades copper
    # against a slot wall at copper_edge_clearance, ABOVE the NPTH-to-track floor
    # the hole term applies, and Edge.Cuts rings do not contain these. Geometry
    # and distance both come from check_drc so a copper-moving pass and the
    # checker cannot disagree about what counts as an edge (sofle_pico SW25).
    _slot_caps = npth_slot_capsules(pcb_data)

    def edge_clears(x1, y1, x2, y2, w):
        required = _edge_clr + w / 2.0 - 1e-4
        if segment_to_npth_slots_distance(_slot_caps, x1, y1, x2, y2) < required:
            return False
        if edge_rings:
            if not _point_on_board(x1, y1, edge_outer, edge_cutouts) or \
               not _point_on_board(x2, y2, edge_outer, edge_cutouts):
                return False
            return _segment_to_rings_distance(x1, y1, x2, y2, edge_rings) >= required
        if board_bounds:
            min_x, min_y, max_x, max_y = board_bounds
            return all(min(x - min_x, max_x - x, y - min_y, max_y - y) >= required
                       for x, y in ((x1, y1), (x2, y2)))
        return True

    from single_ended_routing import _foreign_hole_capsules as _ms_hole_caps
    _ms_win_base = [None]
    _ms_hcaps = _ms_hole_caps(pcb_data)
    _ms_h_nids = _ms_hcaps[0]
    _ms_h_grid = defaultdict(list)
    _MS_HCELL = 2.0
    _ms_h_max_reach = 0.0
    if _ms_h_nids.size:
        _hnid_a, _hax_a, _hay_a, _hbx_a, _hby_a, _hr_a, _hlc_a = _ms_hcaps
        for _hi in range(_hnid_a.size):
            _hexc = max(0.0, float(_hlc_a[_hi]) - npth_clr)
            _hr_i = float(_hr_a[_hi])
            _rch = _hr_i + _hexc
            if _rch > _ms_h_max_reach:
                _ms_h_max_reach = _rch
            _ax_i, _ay_i = float(_hax_a[_hi]), float(_hay_a[_hi])
            _bx_i, _by_i = float(_hbx_a[_hi]), float(_hby_a[_hi])
            _hx0 = (_ax_i if _ax_i < _bx_i else _bx_i) - _rch
            _hx1 = (_bx_i if _ax_i < _bx_i else _ax_i) + _rch
            _hy0 = (_ay_i if _ay_i < _by_i else _by_i) - _rch
            _hy1 = (_by_i if _ay_i < _by_i else _ay_i) + _rch
            _ent = (int(_hnid_a[_hi]), _hx0, _hy0, _hx1, _hy1)
            for _gx in range(int(math.floor(_hx0 / _MS_HCELL)), int(math.floor(_hx1 / _MS_HCELL)) + 1):
                for _gy in range(int(math.floor(_hy0 / _MS_HCELL)), int(math.floor(_hy1 / _MS_HCELL)) + 1):
                    _ms_h_grid[(_gx, _gy)].append(_ent)

    def _may_hit_hole(net_id, x1, y1, x2, y2, thr):
        if not _ms_h_grid:
            return False
        _sx0 = (x1 if x1 < x2 else x2) - thr
        _sx1 = (x2 if x1 < x2 else x1) + thr
        _sy0 = (y1 if y1 < y2 else y2) - thr
        _sy1 = (y2 if y1 < y2 else y1) + thr
        for _gx in range(int(math.floor(_sx0 / _MS_HCELL)), int(math.floor(_sx1 / _MS_HCELL)) + 1):
            for _gy in range(int(math.floor(_sy0 / _MS_HCELL)), int(math.floor(_sy1 / _MS_HCELL)) + 1):
                for _hn, _hx0, _hy0, _hx1, _hy1 in _ms_h_grid.get((_gx, _gy), ()):
                    if _hn != net_id and _hx1 >= _sx0 and _hx0 <= _sx1 and _hy1 >= _sy0 and _hy0 <= _sy1:
                        return True
        return False

    def clears(x1, y1, x2, y2, layer, net_id, w):
        eff = eff_clr(net_id)  # #436 own-net floor; foreign class excess folded in
        wb = _ms_win_base[0]
        win = (eff + w / 2.0 + wb) if wb is not None else _scan_window(pcb_data, eff + w / 2.0, net_clearances)
        d = min(_seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      base_clearance=eff, net_clearances=net_clearances,
                                      window=win),
                _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      net_clearances=net_clearances, base_clearance=eff,
                                      window=win),
                _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                                      net_clearances=net_clearances, base_clearance=eff))
        hole_thr = npth_clr + w / 2.0 - 1e-4
        hd = (_seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                                     base_clearance=npth_clr)
              if _may_hit_hole(net_id, x1, y1, x2, y2, hole_thr + 0.05) else 1e9)  # #760
        return (d >= eff + w / 2.0 - 1e-4 and
                hd >= hole_thr and
                edge_clears(x1, y1, x2, y2, w))

    def vk(x, y):
        return (round(x, 3), round(y, 3))

    def worse(before, after):
        return ((before.get('connected') and not after.get('connected')) or
                len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or
                (after.get('num_components') or 1) > (before.get('num_components') or 1))

    zones_by_net = defaultdict(list)
    for z in (getattr(pcb_data, 'zones', []) or []):
        zones_by_net[z.net_id].append(z)
    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            segs_by_net[s.net_id].append(s)

    MARGIN = 0.004   # displacement beyond the exact shortfall
    removed_ids = set()
    original_to_remove = []
    added_segments = []
    added_ids = set()  # segments THIS pass created (a later round may replace one)
    nets_changed = 0

    _ms_pad_win_base = [None]

    def grazes(s):
        # Cheap 0.02-sampled prefilter (incl. foreign TRACKS -- cynthion's
        # offender is a track); the precise 0.005-sampled offender scan runs
        # only on the handful that fail this.
        eff = eff_clr(s.net_id)  # #436 own floor; foreign class excess folded in
        thr = eff + s.width / 2.0 - 1e-4
        wb = _ms_win_base[0]
        win = (eff + s.width / 2.0 + wb) if wb is not None else _scan_window(pcb_data, eff + s.width / 2.0, net_clearances)
        pwb = _ms_pad_win_base[0]
        pwin = (eff + s.width / 2.0 + pwb) if pwb is not None else None
        # C3: the pad term uses the exactness-preserving prefiltered check
        # (same verdict as _seg_foreign_pad_dist, ~1.4x faster on dense boards).
        # NOTE: matches the original microshift pad call exactly -- it does NOT
        # fold foreign class excess (only seg/via do), so no net_clearances here.
        if (_pad_grazes_fast(pcb_data, s.net_id, s.start_x, s.start_y,
                             s.end_x, s.end_y, s.layer, s.width,
                             base_clearance=eff, window=pwin) or
                _seg_foreign_seg_dist(pcb_data, s.net_id, s.start_x, s.start_y,
                                      s.end_x, s.end_y, s.layer,
                                      net_clearances=net_clearances, base_clearance=eff,
                                      window=win) < thr or
                _seg_foreign_via_dist(pcb_data, s.net_id, s.start_x, s.start_y,
                                      s.end_x, s.end_y, s.layer,
                                      net_clearances=net_clearances, base_clearance=eff,
                                      window=win) < thr):
            return True
        # NPTH-hole graze uses the higher NPTH-to-track floor (issue #308),
        # with each hole's own override folded into the distance (#760).
        hole_thr = npth_clr + s.width / 2.0 - 1e-4
        if not _may_hit_hole(s.net_id, s.start_x, s.start_y, s.end_x, s.end_y, hole_thr + 0.05):
            return False
        return _seg_foreign_hole_dist(pcb_data, s.net_id, s.start_x, s.start_y,
                                      s.end_x, s.end_y,
                                      base_clearance=npth_clr) < hole_thr

    MAX_ROUNDS = 3   # a fixed worst offender can expose the second-worst

    _ms_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
      _ms_win_base[0] = _fast_scan_window_base(pcb_data, net_clearances)
      _ms_pad_win_base[0] = _fast_scan_window_base(pcb_data, None)
      for net_id, net_segs in segs_by_net.items():
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        net_vias = vias_by_net.get(net_id, [])
        net_zones = zones_by_net.get(net_id, [])
        via_keys = {vk(v.x, v.y) for v in net_vias}
        before = None
        net_changed = False
        # Within a net, foreign copper is static across rounds, so surviving
        # unchanged segments keep identical grazes() and _seg_worst_offender().
        _grazes_memo = {}
        _offender_memo = {}
        # Ordered 3-decimal cross-layer vertex incidence map (built lazily on first graze).
        _vk_inc = None
        _live_net_ids = {id(g) for g in net_segs}

        def _ensure_vk_inc():
            nonlocal _vk_inc
            if _vk_inc is None:
                _vk_inc = defaultdict(list)
                for _g in net_segs:
                    _ka = vk(_g.start_x, _g.start_y)
                    _kb = vk(_g.end_x, _g.end_y)
                    _vk_inc[_ka].append(_g)
                    if _kb != _ka:
                        _vk_inc[_kb].append(_g)

        # Rounds re-scan the net's own moved copper (fixing the worst offender
        # can expose the second-worst on the same segment); foreign copper is
        # static during the pass.
        for _round in range(MAX_ROUNDS):
            grazing = []
            for s in net_segs:
                if (keep_input_copper and id(s) not in routed_seg_result
                        and id(s) not in added_ids) or _locked(s):
                    continue
                sid = id(s)
                gr = _grazes_memo.get(sid)
                if gr is None:
                    gr = grazes(s)
                    _grazes_memo[sid] = gr
                if gr:
                    grazing.append(s)
            offenders = []
            _eff_n = eff_clr(net_id)
            for s in grazing:
                sid = id(s)
                if sid in _offender_memo:
                    o = _offender_memo[sid]
                else:
                    o = _seg_worst_offender(pcb_data, net_id, s, _eff_n,
                                            net_clearances=net_clearances,
                                            config=config)
                    _offender_memo[sid] = o
                if o is not None:
                    offenders.append((s, o))
            if not offenders:
                break
            if before is None:
                before = check_net_connectivity(net_id, net_segs, net_vias,
                                                net_pads, net_zones,
                                                pcb_data=pcb_data)
            _ensure_vk_inc()
            round_changed = False

            for s, (shortfall, t, awx, awy) in offenders:
                if id(s) not in _live_net_ids:
                    continue  # replaced while fixing an earlier graze
                seg_len = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                required = clearance + s.width / 2.0
                candidates = []  # (old_segs, new_segs)

                def vertex_candidates(px, py):
                    vkey = vk(px, py)
                    if vkey in via_keys:
                        return  # never slide a via off its layer stack
                    incident = [g for g in _vk_inc.get(vkey, ()) if id(g) in _live_net_ids]
                    if any(g.layer != s.layer for g in incident):
                        return  # cross-layer joint without a recorded via: leave it
                    if any(_locked(g) for g in incident) or (keep_input_copper and any(
                            id(g) not in routed_seg_result and id(g) not in added_ids
                            for g in incident)):
                        return  # a vertex move rewrites every incident segment;
                                # read-only input copper (and KiCad-locked
                                # copper, #1261) pins this joint in place
                    for m in (1.0, 1.8, 3.0):
                        d = (shortfall + MARGIN) * m
                        if d > max_shift:
                            continue
                        nx, ny = round(px + awx * d, 4), round(py + awy * d, 4)
                        new = [Segment(
                            start_x=nx if vk(g.start_x, g.start_y) == vk(px, py) else g.start_x,
                            start_y=ny if vk(g.start_x, g.start_y) == vk(px, py) else g.start_y,
                            end_x=nx if vk(g.end_x, g.end_y) == vk(px, py) else g.end_x,
                            end_y=ny if vk(g.end_x, g.end_y) == vk(px, py) else g.end_y,
                            width=g.width, layer=g.layer, net_id=net_id)
                            for g in incident]
                        candidates.append((incident, new))

                def bow_candidates():
                    # Clamp the bow inside the segment: a graze near one end
                    # (butterstick's t=0.15 next to its launch via) still gets
                    # a bow when the near vertex can't move.
                    if seg_len < 1e-6 or not (0.02 < t < 0.98):
                        return
                    half = min(max(required, 0.15),
                               t * seg_len * 0.9, (1.0 - t) * seg_len * 0.9)
                    if half < 0.02:
                        return
                    dxu = (s.end_x - s.start_x) / seg_len
                    dyu = (s.end_y - s.start_y) / seg_len
                    cxp = s.start_x + (s.end_x - s.start_x) * t
                    cyp = s.start_y + (s.end_y - s.start_y) * t
                    for m in (1.0, 1.8, 3.0):
                        h = (shortfall + MARGIN) * m
                        if h > max_shift:
                            continue
                        q1 = (round(cxp - dxu * half + awx * h, 4),
                              round(cyp - dyu * half + awy * h, 4))
                        q2 = (round(cxp + dxu * half + awx * h, 4),
                              round(cyp + dyu * half + awy * h, 4))
                        pts = [(s.start_x, s.start_y), q1, q2, (s.end_x, s.end_y)]
                        new = [Segment(start_x=pts[i][0], start_y=pts[i][1],
                                       end_x=pts[i + 1][0], end_y=pts[i + 1][1],
                                       width=s.width, layer=s.layer, net_id=net_id)
                               for i in range(3)
                               if (pts[i][0], pts[i][1]) != (pts[i + 1][0], pts[i + 1][1])]
                        candidates.append(([s], new))

                # Preference: slide the endpoint nearest the approach, then a
                # bow, then the far endpoint (a short segment may rotate a hair).
                near_v = (s.start_x, s.start_y) if t <= 0.5 else (s.end_x, s.end_y)
                far_v = (s.end_x, s.end_y) if t <= 0.5 else (s.start_x, s.start_y)
                if t <= 0.3 or t >= 0.7:
                    vertex_candidates(*near_v)
                    bow_candidates()
                else:
                    bow_candidates()
                    vertex_candidates(*near_v)
                if seg_len <= 2 * required:
                    vertex_candidates(*far_v)

                for old, new in candidates:
                    if not all(clears(g.start_x, g.start_y, g.end_x, g.end_y,
                                      g.layer, net_id, g.width) for g in new):
                        continue
                    trial = [g for g in net_segs if g not in old] + new
                    if worse(before, check_net_connectivity(net_id, trial, net_vias,
                                                            net_pads, net_zones,
                                                            pcb_data=pcb_data)):
                        continue
                    res = None
                    for g in old:
                        if id(g) in added_ids:
                            # a segment this pass created in an earlier round:
                            # drop it entirely (strip from its res list below,
                            # never splice it into pcb_data)
                            removed_ids.add(id(g))
                            added_ids.discard(id(g))
                            # by IDENTITY, not value (#508 finding 18):
                            # Segment is a plain dataclass, so list.remove()
                            # matches the first VALUE-equal element -- a
                            # look-alike same-net segment from another round
                            # could be removed while g stayed live.
                            added_segments[:] = [x for x in added_segments
                                                 if x is not g]
                        elif id(g) in routed_seg_result:
                            removed_ids.add(id(g))
                            res = res or routed_seg_result[id(g)]
                        else:
                            original_to_remove.append(g)
                    if res is None:
                        res = {'new_segments': [], 'new_vias': []}
                        results.append(res)
                    res['new_segments'] = list(res.get('new_segments') or []) + new
                    added_segments.extend(new)
                    added_ids.update(id(g) for g in new)
                    # #508 finding 5 (microshift twin of the octolinear fix):
                    # splice pcb_data per commit -- later nets' clears() reads
                    # foreign copper from pcb_data, and a deferred splice let
                    # two nets shift into the same pocket.
                    _old_ids = {id(g) for g in old}
                    pcb_data.segments = [g for g in pcb_data.segments
                                         if id(g) not in _old_ids] + new
                    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                        pcb_data._foreign_seg_arr_cache = None
                    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                    bump_copper_epoch(pcb_data)
                    _live_net_ids -= _old_ids
                    for _ng in new:
                        _live_net_ids.add(id(_ng))
                        _ka = vk(_ng.start_x, _ng.start_y)
                        _kb = vk(_ng.end_x, _ng.end_y)
                        _vk_inc[_ka].append(_ng)
                        if _kb != _ka:
                            _vk_inc[_kb].append(_ng)
                    net_segs = trial
                    net_changed = True
                    round_changed = True
                    break

            if not round_changed:
                break
        if net_changed:
            nets_changed += 1
    finally:
        _exit_trust_foreign_caches(pcb_data, _ms_trust_tok)

    if removed_ids:
        for r in results:
            segs = r.get('new_segments')
            if segs:
                r['new_segments'] = [s for s in segs if id(s) not in removed_ids]
    # pcb_data was spliced per commit above (#508 finding 5); final cache
    # flush only.
    if hasattr(pcb_data, '_foreign_seg_arr_cache'):
        pcb_data._foreign_seg_arr_cache = None
    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1

    return (len(removed_ids) + len(original_to_remove) + len(added_segments),
            nets_changed, original_to_remove, added_segments)


def nudge_grazing_vias(results, pcb_data: PCBData, scope_net_ids=None,
                       clearance: float = 0.1, hole_to_hole: float = 0.20,
                       max_shift: float = 0.025,
                       allowed_via_ids=None,
                       net_clearances=None,
                       board_edge_clearance: float = 0.0,
                       # #581: > 0 -> a nudge candidate must also keep this
                       # edge-to-edge clearance from SAME-net SMD pads (the
                       # sub-grid move must not trade a foreign graze for a
                       # same-net pad one).
                       same_net_pad_clearance: float = -1.0,
                       config=None) -> Tuple[int, int, List[Tuple]]:
    """Sub-grid nudge for a VIA that grazes foreign copper or a drill (#280).

    Two vias snapped to the routing grid can land a few µm inside clearance
    (usb_sniffer: a GND plane-stitch via 7µm short of a signal via). Tracks
    have the microshift pass; vias had nothing -- the microshift deliberately
    never moves a via vertex. This pass moves the VIA ALONE (no segment is
    touched) by the measured shortfall plus a hair, away from the worst
    offender: the attached track ends stay buried deep inside the via body
    (the move is far below the via radius), so KiCad's copper-overlap
    connectivity is untouched, and check_net_connectivity joins a segment end
    to a via within via_size/4 -- exactly the move cap.

    Guardrails (why this is safe where the removed in-routing nudge_grazes was
    not, #147/#70/#130):
      * post-route and via-only -- nothing is ripped, re-routed, or dragged;
      * the move is hard-capped at min(``max_shift``, via_size/4) (callers
        pass grid_step/2): a via needing more is genuinely mis-placed and
        stays visible in DRC;
      * a candidate is committed only when the via clears EVERY foreign
        object at its new spot (segment/via/pad body, drill hole-to-hole
        incl. same-net, via COPPER to an unplated NPTH hole at the pad's
        clearance (#441), and the board edge) -- strictly fewer grazes, never
        a new one;
      * connectivity is re-checked per net and the move reverted if worse.

    Only vias CREATED BY THIS RUN may move: the writers re-emit this run's
    new vias but keep the input file's text for pre-existing ones, so moving
    an input via would silently revert in the output. Candidates come from
    ``results[*]['new_vias']`` (or ``allowed_via_ids``, a set of id(via), for
    the plane wrapper whose results list is empty).

    Returns (vias_moved, nets_changed, moves) with moves =
    [(net_id, old_x, old_y, new_x, new_y)] so plane-script callers can mirror
    the new position into their via write-list dicts.
    """
    from collections import defaultdict
    from check_connected import check_net_connectivity
    from single_ended_routing import (_seg_foreign_pad_dist, _seg_foreign_seg_dist,
                                      _seg_foreign_via_dist, _scan_window)
    from check_drc import (board_edge_geometry, _point_on_board,
                           _point_to_rings_distance)
    from geometry_utils import point_to_segment_distance

    board_info = getattr(pcb_data, 'board_info', None)
    copper_layers = list(getattr(board_info, 'copper_layers', None) or
                         ['F.Cu', 'B.Cu'])
    edge_rings, edge_outer, edge_cutouts = board_edge_geometry(board_info)
    board_bounds = getattr(board_info, 'board_bounds', None)
    MARGIN = 0.002
    WINDOW = 2.0     # local object window around a flagged via (mm)
    _edge_clr = max(clearance, board_edge_clearance)  # #438 honor board edge rule

    from net_queries import expand_pad_layers as _vn_epl
    _vn_layer_clrs = dict(getattr(config, 'layer_clearances', None) or {}) if config is not None else {}
    if config is not None and hasattr(config, 'layer_clearance'):
        for _cl_k in copper_layers:
            _lc_k = float(config.layer_clearance(_cl_k, clearance) or 0.0)
            if _lc_k > float(_vn_layer_clrs.get(_cl_k, 0.0) or 0.0):
                _vn_layer_clrs[_cl_k] = _lc_k
    _vn_max_layer_clr = max((float(val) for val in _vn_layer_clrs.values() if val is not None), default=0.0)
    _vn_has_pair_fn = (config is not None and hasattr(config, 'pair_clearance'))
    _vn_pair_takes_layer = [False]
    import numbers as _vn_numbers
    if _vn_has_pair_fn:
        import inspect as _vn_inspect
        try:
            _vn_psig = _vn_inspect.signature(config.pair_clearance)
            _vn_pair_takes_layer[0] = (
                'layer' in _vn_psig.parameters
                or any(p.kind == _vn_inspect.Parameter.VAR_KEYWORD for p in _vn_psig.parameters.values())
            )
        except (ValueError, TypeError):
            _vn_pair_takes_layer[0] = None
    _vn_has_unbounded_custom = bool(
        config is not None
        and (getattr(config, 'custom_rules', None) or getattr(config, 'design_rules', None))
        and not _vn_has_pair_fn
    )
    _vn_pair_cache = {}
    _vn_all_nids = set(getattr(pcb_data, 'nets', {}).keys()) | {s.net_id for s in pcb_data.segments} | {o.net_id for o in pcb_data.vias} | set(pcb_data.pads_by_net.keys())
    _vn_max_pair_by_net = {}

    class _VnCustomRuleError(Exception):
        pass

    def eff_clr(nid):
        # #436: moving net's own floor = max(global, its netclass).
        if not net_clearances:
            return clearance
        return max(clearance, net_clearances.get(nid, clearance))

    def _query_pair_cfg(own_nid, foreign_nid, lyr=None):
        if not _vn_has_pair_fn:
            return 0.0
        ck = (own_nid, foreign_nid, lyr)
        cached = _vn_pair_cache.get(ck)
        if cached is not None:
            return cached
        try:
            if _vn_pair_takes_layer[0] is True:
                pc = config.pair_clearance(own_nid, foreign_nid, layer=lyr)
            elif _vn_pair_takes_layer[0] is False:
                pc = config.pair_clearance(own_nid, foreign_nid)
            else:
                try:
                    pc = config.pair_clearance(own_nid, foreign_nid, layer=lyr)
                    _vn_pair_takes_layer[0] = True
                except TypeError as _te:
                    if _te.__traceback__ is not None and _te.__traceback__.tb_next is None:
                        pc = config.pair_clearance(own_nid, foreign_nid)
                        _vn_pair_takes_layer[0] = False
                    else:
                        raise
        except Exception as _exc:
            raise _VnCustomRuleError(str(_exc))
        val = float(pc) if (isinstance(pc, _vn_numbers.Real) and not isinstance(pc, bool)) else 0.0
        if not math.isfinite(val):
            raise _VnCustomRuleError("non-finite pair_clearance")
        _vn_pair_cache[ck] = val
        return val

    def pair_clr(own, foreign_nid, own_nid=None, layer=None):
        # #436 + config layer/pair rules: pairwise requirement max(own floor, foreign class, layer/pair rule).
        c = own if not net_clearances else max(own, net_clearances.get(foreign_nid, clearance))
        if layer is not None and _vn_layer_clrs:
            _lc = _vn_layer_clrs.get(layer)
            if _lc is not None and float(_lc) > c:
                c = float(_lc)
        elif layer is None and _vn_max_layer_clr > c:
            c = _vn_max_layer_clr
        if _vn_has_pair_fn and own_nid is not None:
            if layer is not None:
                pc = _query_pair_cfg(own_nid, foreign_nid, layer)
                if pc > c:
                    c = pc
            else:
                for _cl in copper_layers:
                    pc = _query_pair_cfg(own_nid, foreign_nid, _cl)
                    if pc > c:
                        c = pc
        if own_nid is not None and getattr(pcb_data, '_pairwise_clearances', None):
            from pairwise_clearances import pair_min_clearance as _vn_pw_clr
            pw = _vn_pw_clr(pcb_data, own_nid, foreign_nid, layer)
            if pw > c:
                c = pw
        return c

    def _max_pair_reach(own_nid):
        if own_nid in _vn_max_pair_by_net:
            return _vn_max_pair_by_net[own_nid]
        m = _vn_max_layer_clr
        if _vn_has_pair_fn:
            for _fn in _vn_all_nids:
                if _fn == own_nid:
                    continue
                for _cl in copper_layers:
                    pc = _query_pair_cfg(own_nid, _fn, _cl)
                    if pc > m:
                        m = pc
        _vn_max_pair_by_net[own_nid] = m
        return m

    def worse(before, after):
        return ((before.get('connected') and not after.get('connected')) or
                len(after.get('disconnected_pads') or []) > len(before.get('disconnected_pads') or []) or
                (after.get('num_components') or 1) > (before.get('num_components') or 1))

    # Every drill hole on the board (vias + through-hole pads, ANY net --
    # hole-to-hole is a fab rule, not an electrical one).
    # Stored as exact capsules [hid, ax, ay, bx, by, hr, orig_idx] so slotted
    # drills measure exact point-to-segment distance with zero circle-sampling gap!
    from kicad_parser import pad_drill_capsule as _vn_dcap
    _VN_CELL = 2.0
    _INV_VN = 1.0 / _VN_CELL

    def _pt_cap_dist_closest(px, py, ax, ay, bx, by):
        if ax == bx and ay == by:
            return math.hypot(px - ax, py - ay), ax, ay
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        if l2 <= 1e-18:
            return math.hypot(px - ax, py - ay), ax, ay
        t = ((px - ax) * dx + (py - ay) * dy) / l2
        if t < 0.0:
            t = 0.0
        elif t > 1.0:
            t = 1.0
        cx, cy = ax + t * dx, ay + t * dy
        return math.hypot(px - cx, py - cy), cx, cy

    hole_list = []
    hole_grid = defaultdict(list)
    long_holes = []
    via_hole_rec = {}
    max_hole_r = 0.0
    for v in pcb_data.vias:
        _dr = (getattr(v, 'drill', 0) or 0) / 2.0
        if _dr > 0:
            if _dr > max_hole_r:
                max_hole_r = _dr
            rec = [id(v), v.x, v.y, v.x, v.y, _dr, len(hole_list)]
            hole_list.append(rec)
            via_hole_rec[id(v)] = rec
            hole_grid[(int(math.floor(v.x * _INV_VN)), int(math.floor(v.y * _INV_VN)))].append(rec)
    for fp in pcb_data.footprints.values():
        for p in fp.pads:
            if (p.drill or 0) > 0 or (getattr(p, 'drill_w', 0) or 0) > 0 or (getattr(p, 'drill_h', 0) or 0) > 0:
                (ax, ay), (bx, by), hr = _vn_dcap(p)
                if hr <= 0:
                    continue
                if hr > max_hole_r:
                    max_hole_r = hr
                rec = [id(p), ax, ay, bx, by, hr, len(hole_list)]
                hole_list.append(rec)
                gx0 = int(math.floor((min(ax, bx) - hr) * _INV_VN))
                gx1 = int(math.floor((max(ax, bx) + hr) * _INV_VN))
                gy0 = int(math.floor((min(ay, by) - hr) * _INV_VN))
                gy1 = int(math.floor((max(ay, by) + hr) * _INV_VN))
                if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                    long_holes.append(rec)
                else:
                    for _gx in range(gx0, gx1 + 1):
                        for _gy in range(gy0, gy1 + 1):
                            hole_grid[(_gx, _gy)].append(rec)

    # Unplated (NPTH) pad holes carry a COPPER-to-hole clearance (#441, Issue #13):
    # fold the board's resolved min_hole_clearance into `pc` so vias are never
    # nudged below the board's declared NPTH hole_clearance (e.g. 0.25mm).
    _vn_hole_clr = 0.0
    try:
        from obstacle_map import resolve_hole_clearance as _vn_res_hclr
        _vn_hole_clr = float(_vn_res_hclr(pcb_data, config) or 0.0)
    except Exception:
        _vn_hole_clr = 0.0
    npth_holes = []
    npth_grid = defaultdict(list)
    long_npth = []
    max_npth_reach = 0.0
    for fp in pcb_data.footprints.values():
        for p in fp.pads:
            if getattr(p, 'pad_type', '') != 'np_thru_hole':
                continue
            if not ((p.drill or 0) > 0 or (getattr(p, 'drill_w', 0) or 0) > 0 or (getattr(p, 'drill_h', 0) or 0) > 0):
                continue
            pc = max(float(getattr(p, 'local_clearance', 0.0) or 0.0), _vn_hole_clr)
            (ax, ay), (bx, by), hr = _vn_dcap(p)
            if hr <= 0:
                continue
            if hr + pc > max_npth_reach:
                max_npth_reach = hr + pc
            rec = (ax, ay, bx, by, hr, pc, len(npth_holes))
            npth_holes.append(rec)
            gx0 = int(math.floor((min(ax, bx) - hr) * _INV_VN))
            gx1 = int(math.floor((max(ax, bx) + hr) * _INV_VN))
            gy0 = int(math.floor((min(ay, by) - hr) * _INV_VN))
            gy1 = int(math.floor((max(ay, by) + hr) * _INV_VN))
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                long_npth.append(rec)
            else:
                for _gx in range(gx0, gx1 + 1):
                    for _gy in range(gy0, gy1 + 1):
                        npth_grid[(_gx, _gy)].append(rec)

    # Pass-local spatial grids for segments (physical copper extents + long-seg fallback),
    # vias (mutable), and pads (exact copper/polygon/slot bbox).
    seg_grid = defaultdict(list)
    long_segs = []
    for _si, s in enumerate(pcb_data.segments):
        hw = (s.width or 0.0) * 0.5
        sx0 = (s.start_x if s.start_x < s.end_x else s.end_x) - hw
        sx1 = (s.end_x if s.start_x < s.end_x else s.start_x) + hw
        sy0 = (s.start_y if s.start_y < s.end_y else s.end_y) - hw
        sy1 = (s.end_y if s.start_y < s.end_y else s.start_y) + hw
        _ent = (_si, s, sx0, sy0, sx1, sy1)
        gx0 = int(math.floor(sx0 * _INV_VN))
        gx1 = int(math.floor(sx1 * _INV_VN))
        gy0 = int(math.floor(sy0 * _INV_VN))
        gy1 = int(math.floor(sy1 * _INV_VN))
        if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
            long_segs.append(_ent)
        else:
            for _gx in range(gx0, gx1 + 1):
                for _gy in range(gy0, gy1 + 1):
                    seg_grid[(_gx, _gy)].append(_ent)

    via_grid = defaultdict(list)
    via_cell = {}
    via_orig_idx = {}
    max_via_r = 0.0
    for _vi, o in enumerate(pcb_data.vias):
        _vr_o = (getattr(o, 'size', 0.0) or 0.0) * 0.5
        if _vr_o > max_via_r:
            max_via_r = _vr_o
        c = (int(math.floor(o.x * _INV_VN)), int(math.floor(o.y * _INV_VN)))
        via_orig_idx[id(o)] = _vi
        via_cell[id(o)] = c
        via_grid[c].append((_vi, o))

    pad_grid = defaultdict(list)
    long_pads = []
    max_pad_loc_clr = 0.0
    _pi_ctr = 0
    for pads in pcb_data.pads_by_net.values():
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            _plc = float(getattr(p, 'local_clearance', 0.0) or 0.0)
            if _plc > max_pad_loc_clr:
                max_pad_loc_clr = _plc
            bx0, by0, bx1, by1 = _pad_copper_bbox(p)
            _ent = (_pi_ctr, p, bx0, by0, bx1, by1)
            _pi_ctr += 1
            gx0 = int(math.floor(bx0 * _INV_VN))
            gx1 = int(math.floor(bx1 * _INV_VN))
            gy0 = int(math.floor(by0 * _INV_VN))
            gy1 = int(math.floor(by1 * _INV_VN))
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) > 64:
                long_pads.append(_ent)
            else:
                for _gx in range(gx0, gx1 + 1):
                    for _gy in range(gy0, gy1 + 1):
                        pad_grid[(_gx, _gy)].append(_ent)

    _paste_cache = {}
    vias_by_net = defaultdict(list)
    for v in pcb_data.vias:
        vias_by_net[v.net_id].append(v)
    segs_by_net = defaultdict(list)
    for s in pcb_data.segments:
        segs_by_net[s.net_id].append(s)
    zones_by_net = defaultdict(list)
    for z in (getattr(pcb_data, 'zones', []) or []):
        zones_by_net[z.net_id].append(z)

    _vn_win_base = [None]

    def copper_flagged(v):
        """Cheap prefilter: via body sub-clearance to any foreign copper."""
        eff = eff_clr(v.net_id)
        eff_v = max(eff, _vn_max_layer_clr)
        thr_v = eff_v + v.size / 2.0 - 1e-4
        wb = _vn_win_base[0]
        win_v = (eff_v + v.size / 2.0 + (wb if wb is not None else _scan_window(pcb_data, 0.0, net_clearances)))
        if _seg_foreign_via_dist(pcb_data, v.net_id, v.x, v.y, v.x, v.y,
                                 copper_layers[0], base_clearance=eff_v,
                                 net_clearances=net_clearances, window=win_v) < thr_v:
            return True
        for lyr in copper_layers:
            _leff = max(eff, float(_vn_layer_clrs.get(lyr, 0.0) or 0.0))
            _lthr = _leff + v.size / 2.0 - 1e-4
            _lwin = (_leff + v.size / 2.0 + (wb if wb is not None else _scan_window(pcb_data, 0.0, net_clearances)))
            if _seg_foreign_seg_dist(pcb_data, v.net_id, v.x, v.y, v.x, v.y,
                                     lyr, base_clearance=_leff,
                                     net_clearances=net_clearances, window=_lwin) < _lthr:
                return True
            if _seg_foreign_pad_dist(pcb_data, v.net_id, v.x, v.y, v.x, v.y,
                                     lyr, base_clearance=_leff,
                                     net_clearances=net_clearances, window=_lwin) < _lthr:
                return True
        return False

    def hole_flagged(v):
        vd = (getattr(v, 'drill', 0) or 0) / 2.0
        if vd <= 0 or not hole_list:
            return False
        vx, vy, me = v.x, v.y, id(v)
        reach = vd + max_hole_r + hole_to_hole
        gx0, gx1 = int(math.floor((vx - reach) * _INV_VN)), int(math.floor((vx + reach) * _INV_VN))
        gy0, gy1 = int(math.floor((vy - reach) * _INV_VN)), int(math.floor((vy + reach) * _INV_VN))
        seen_h = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for hid, ax, ay, bx, by, hr, hidx in hole_grid.get((gx, gy), ()):
                    if hid == me or hidx in seen_h:
                        continue
                    seen_h.add(hidx)
                    lim = vd + hr + hole_to_hole - 1e-4
                    if vx < min(ax, bx) - lim or vx > max(ax, bx) + lim or vy < min(ay, by) - lim or vy > max(ay, by) + lim:
                        continue
                    if _pt_cap_dist_closest(vx, vy, ax, ay, bx, by)[0] < lim:
                        return True
        for hid, ax, ay, bx, by, hr, hidx in long_holes:
            if hid == me or hidx in seen_h:
                continue
            lim = vd + hr + hole_to_hole - 1e-4
            if _pt_cap_dist_closest(vx, vy, ax, ay, bx, by)[0] < lim:
                return True
        return False

    def edge_flagged(v):
        """Via copper sub-clearance to the board edge (#526)."""
        if edge_rings:
            if not _point_on_board(v.x, v.y, edge_outer, edge_cutouts):
                return True
            return (_point_to_rings_distance(v.x, v.y, edge_rings)
                    - (v.size / 2.0 + _edge_clr)) < -1e-4
        if board_bounds:
            bx0, by0, bx1, by1 = board_bounds
            return (min(v.x - bx0, bx1 - v.x, v.y - by0, by1 - v.y)
                    - (v.size / 2.0 + _edge_clr)) < -1e-4
        return False

    def npth_copper_flagged(v):
        """Via COPPER sub-clearance to an unplated (NPTH) hole edge (#441)."""
        if not npth_holes:
            return False
        vx, vy = v.x, v.y
        own = eff_clr(v.net_id)
        vr = v.size / 2.0
        reach = vr + max(own, 0.0) + max_npth_reach
        gx0, gx1 = int(math.floor((vx - reach) * _INV_VN)), int(math.floor((vx + reach) * _INV_VN))
        gy0, gy1 = int(math.floor((vy - reach) * _INV_VN)), int(math.floor((vy + reach) * _INV_VN))
        seen_n = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for ax, ay, bx, by, hr, pc, nidx in npth_grid.get((gx, gy), ()):
                    if nidx in seen_n:
                        continue
                    seen_n.add(nidx)
                    lim = vr + hr + (pc if pc > own else own) - 1e-4
                    if vx < min(ax, bx) - lim or vx > max(ax, bx) + lim or vy < min(ay, by) - lim or vy > max(ay, by) + lim:
                        continue
                    if _pt_cap_dist_closest(vx, vy, ax, ay, bx, by)[0] < lim:
                        return True
        for ax, ay, bx, by, hr, pc, nidx in long_npth:
            if nidx in seen_n:
                continue
            lim = vr + hr + (pc if pc > own else own) - 1e-4
            if _pt_cap_dist_closest(vx, vy, ax, ay, bx, by)[0] < lim:
                return True
        return False

    def gather_near(v):
        """Foreign copper + all holes within physical reach of the via (covering
        via radius + move cap + rounding + clearance + foreign copper/drill extent)."""
        x, y, me, vnid = v.x, v.y, id(v), v.net_id
        vr_v = (getattr(v, 'size', 0.0) or 0.0) * 0.5
        vd_v = (getattr(v, 'drill', 0.0) or 0.0) * 0.5
        own_v = eff_clr(vnid)
        max_nc_v = max((float(val) for val in (net_clearances or {}).values() if val is not None), default=0.0)
        cap_v = min(max_shift, vr_v * 0.5) + 0.05
        clr_hi = max(own_v, max_nc_v, _max_pair_reach(vnid))

        w_seg = max(WINDOW, vr_v + cap_v + clr_hi + 0.05)
        sx0_q, sx1_q = int(math.floor((x - w_seg) * _INV_VN)), int(math.floor((x + w_seg) * _INV_VN))
        sy0_q, sy1_q = int(math.floor((y - w_seg) * _INV_VN)), int(math.floor((y + w_seg) * _INV_VN))
        seen_s = set()
        near_s_pairs = []
        for gx in range(sx0_q, sx1_q + 1):
            for gy in range(sy0_q, sy1_q + 1):
                for si, s, sx0, sy0, sx1, sy1 in seg_grid.get((gx, gy), ()):
                    if si in seen_s or s.net_id == vnid:
                        continue
                    seen_s.add(si)
                    if sx0 - w_seg <= x <= sx1 + w_seg and sy0 - w_seg <= y <= sy1 + w_seg:
                        near_s_pairs.append((si, s))
        for si, s, sx0, sy0, sx1, sy1 in long_segs:
            if si in seen_s or s.net_id == vnid:
                continue
            seen_s.add(si)
            if sx0 - w_seg <= x <= sx1 + w_seg and sy0 - w_seg <= y <= sy1 + w_seg:
                near_s_pairs.append((si, s))
        near_s_pairs.sort(key=lambda t: t[0])
        near_segs = [s for _, s in near_s_pairs]

        w_via = max(WINDOW, vr_v + max_via_r + cap_v + clr_hi + 0.05)
        vx0_q, vx1_q = int(math.floor((x - w_via) * _INV_VN)), int(math.floor((x + w_via) * _INV_VN))
        vy0_q, vy1_q = int(math.floor((y - w_via) * _INV_VN)), int(math.floor((y + w_via) * _INV_VN))
        near_v_pairs = []
        for gx in range(vx0_q, vx1_q + 1):
            for gy in range(vy0_q, vy1_q + 1):
                for vi, o in via_grid.get((gx, gy), ()):
                    if id(o) == me or o.net_id == vnid:
                        continue
                    if abs(o.x - x) <= w_via and abs(o.y - y) <= w_via:
                        near_v_pairs.append((vi, o))
        near_v_pairs.sort(key=lambda t: t[0])
        near_vias = [o for _, o in near_v_pairs]

        w_pad = max(WINDOW, vr_v + cap_v + max(clr_hi, max_pad_loc_clr, same_net_pad_clearance) + 0.05)
        px0_q, px1_q = int(math.floor((x - w_pad) * _INV_VN)), int(math.floor((x + w_pad) * _INV_VN))
        py0_q, py1_q = int(math.floor((y - w_pad) * _INV_VN)), int(math.floor((y + w_pad) * _INV_VN))
        seen_p = set()
        near_p_pairs = []
        for gx in range(px0_q, px1_q + 1):
            for gy in range(py0_q, py1_q + 1):
                for pi, p, bx0, by0, bx1, by1 in pad_grid.get((gx, gy), ()):
                    if pi in seen_p:
                        continue
                    seen_p.add(pi)
                    if p.net_id == vnid and not (
                            same_net_pad_clearance > 0 and not getattr(p, 'drill', 0)):
                        continue
                    if bx0 - w_pad <= x <= bx1 + w_pad and by0 - w_pad <= y <= by1 + w_pad:
                        near_p_pairs.append((pi, p))
        for pi, p, bx0, by0, bx1, by1 in long_pads:
            if pi in seen_p:
                continue
            seen_p.add(pi)
            if p.net_id == vnid and not (
                    same_net_pad_clearance > 0 and not getattr(p, 'drill', 0)):
                continue
            if bx0 - w_pad <= x <= bx1 + w_pad and by0 - w_pad <= y <= by1 + w_pad:
                near_p_pairs.append((pi, p))
        near_p_pairs.sort(key=lambda t: t[0])
        near_pads = [p for _, p in near_p_pairs]

        # #962: under #581 the via's own net's paste OPENINGS count too
        if same_net_pad_clearance > 0:
            aps = _paste_cache.get(vnid)
            if aps is None:
                try:
                    from obstacle_map import paste_keepout_apertures
                    aps = list(paste_keepout_apertures(pcb_data, vnid))
                except ImportError:
                    aps = []
                _paste_cache[vnid] = aps
            for ap in aps:
                b = ap.bounds
                if b[0] - w_pad <= x <= b[2] + w_pad and b[1] - w_pad <= y <= b[3] + w_pad:
                    near_pads.append(ap)

        w_hole = max(WINDOW, vd_v + max_hole_r + hole_to_hole + cap_v + 0.05)
        hx0_q, hx1_q = int(math.floor((x - w_hole) * _INV_VN)), int(math.floor((x + w_hole) * _INV_VN))
        hy0_q, hy1_q = int(math.floor((y - w_hole) * _INV_VN)), int(math.floor((y + w_hole) * _INV_VN))
        seen_h = set()
        near_h_pairs = []
        for gx in range(hx0_q, hx1_q + 1):
            for gy in range(hy0_q, hy1_q + 1):
                for hid, ax, ay, bx, by, hr, hidx in hole_grid.get((gx, gy), ()):
                    if hid == me or hidx in seen_h:
                        continue
                    seen_h.add(hidx)
                    if min(ax, bx) - hr - w_hole <= x <= max(ax, bx) + hr + w_hole and min(ay, by) - hr - w_hole <= y <= max(ay, by) + hr + w_hole:
                        near_h_pairs.append((hidx, (ax, ay, bx, by, hr)))
        for hid, ax, ay, bx, by, hr, hidx in long_holes:
            if hid == me or hidx in seen_h:
                continue
            seen_h.add(hidx)
            if min(ax, bx) - hr - w_hole <= x <= max(ax, bx) + hr + w_hole and min(ay, by) - hr - w_hole <= y <= max(ay, by) + hr + w_hole:
                near_h_pairs.append((hidx, (ax, ay, bx, by, hr)))
        near_h_pairs.sort(key=lambda t: t[0])
        near_holes = [h for _, h in near_h_pairs]

        w_npth = max(WINDOW, vr_v + max_npth_reach + own_v + cap_v + 0.05)
        nx0_q, nx1_q = int(math.floor((x - w_npth) * _INV_VN)), int(math.floor((x + w_npth) * _INV_VN))
        ny0_q, ny1_q = int(math.floor((y - w_npth) * _INV_VN)), int(math.floor((y + w_npth) * _INV_VN))
        seen_n = set()
        near_n_pairs = []
        for gx in range(nx0_q, nx1_q + 1):
            for gy in range(ny0_q, ny1_q + 1):
                for ax, ay, bx, by, hr, pc, nidx in npth_grid.get((gx, gy), ()):
                    if nidx in seen_n:
                        continue
                    seen_n.add(nidx)
                    if min(ax, bx) - hr - w_npth <= x <= max(ax, bx) + hr + w_npth and min(ay, by) - hr - w_npth <= y <= max(ay, by) + hr + w_npth:
                        near_n_pairs.append((nidx, (ax, ay, bx, by, hr, pc)))
        for ax, ay, bx, by, hr, pc, nidx in long_npth:
            if nidx in seen_n:
                continue
            seen_n.add(nidx)
            if min(ax, bx) - hr - w_npth <= x <= max(ax, bx) + hr + w_npth and min(ay, by) - hr - w_npth <= y <= max(ay, by) + hr + w_npth:
                near_n_pairs.append((nidx, (ax, ay, bx, by, hr, pc)))
        near_n_pairs.sort(key=lambda t: t[0])
        near_npth = [n for _, n in near_n_pairs]
        return near_segs, near_vias, near_pads, near_holes, near_npth

    def worst_gap(x, y, v, near):
        """(gap, ux, uy): most negative clearance surplus at (x, y) and the unit
        direction AWAY from that offender. Positive gap = fully clear."""
        near_segs, near_vias, near_pads, near_holes, near_npth = near
        r = v.size / 2.0
        vd = (getattr(v, 'drill', 0) or 0) / 2.0
        own = eff_clr(v.net_id)  # #436 moving via's own floor
        best = (float('inf'), 1.0, 0.0)

        def consider(gap, ox, oy):
            nonlocal best
            if gap < best[0]:
                d = math.hypot(x - ox, y - oy)
                if d > 1e-9:
                    best = (gap, (x - ox) / d, (y - oy) / d)
                else:
                    best = (gap, 1.0, 0.0)

        # #436 + config layer/pair rules: each foreign object's required clearance
        # is max(own floor, foreign class, layer/pair custom rule).
        for s in near_segs:
            d, t = _pt_seg_dist_t(x, y, s)
            consider(d - (r + s.width / 2.0 + pair_clr(own, s.net_id, own_nid=v.net_id, layer=s.layer)),
                     s.start_x + t * (s.end_x - s.start_x),
                     s.start_y + t * (s.end_y - s.start_y))
        for o in near_vias:
            d = math.hypot(x - o.x, y - o.y)
            consider(d - (r + o.size / 2.0 + pair_clr(own, o.net_id, own_nid=v.net_id, layer=None)), o.x, o.y)
        for p in near_pads:
            if getattr(p, 'source', None) is not None:     # #962 paste opening
                from paste_apertures import aperture_distance as _apd
                g = _apd(x, y, p)
                b = p.bounds
                consider(g - (r + same_net_pad_clearance),
                         (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
                continue
            tp, g = _nearest_pad_copper_point(x, y, p, layer=None)
            if p.net_id == v.net_id:
                _need = same_net_pad_clearance  # #581 (only gathered when > 0)
            else:
                _pls = _vn_epl(getattr(p, 'layers', None) or (), copper_layers)
                _pclr = max((pair_clr(own, p.net_id, own_nid=v.net_id, layer=_pl) for _pl in _pls),
                            default=pair_clr(own, p.net_id, own_nid=v.net_id, layer=None))
                _need = max(_pclr, getattr(p, 'local_clearance', 0.0) or 0.0)
            consider(g - (r + _need), tp[0], tp[1])
        if vd > 0:
            for ax, ay, bx, by, hr in near_holes:
                d, cx, cy = _pt_cap_dist_closest(x, y, ax, ay, bx, by)
                consider(d - (vd + hr + hole_to_hole), cx, cy)
        # #441: via COPPER vs unplated (NPTH) hole edge at max(own, pad clearance)
        # -- the copper-to-hole rule an NPTH pad enforces without any copper.
        for ax, ay, bx, by, hr, pc in near_npth:
            d, cx, cy = _pt_cap_dist_closest(x, y, ax, ay, bx, by)
            consider(d - (r + hr + max(own, pc)), cx, cy)
        # board edge: include in the gap so a candidate never trades a copper
        # graze for an edge one. When the edge IS the worst offender (#526:
        # edge-triggered vias, h3 SWE 0.010mm over the top edge), the nudge
        # direction must point INTERIOR -- finite-difference gradient of the
        # ring distance gives it without a nearest-point-on-rings helper.
        if edge_rings:
            if not _point_on_board(x, y, edge_outer, edge_cutouts):
                best = (min(best[0], -1.0), best[1], best[2])
            else:
                eg = _point_to_rings_distance(x, y, edge_rings) - (r + _edge_clr)
                if eg < best[0]:
                    e = 0.01
                    gx = (_point_to_rings_distance(x + e, y, edge_rings)
                          - _point_to_rings_distance(x - e, y, edge_rings)) / (2 * e)
                    gy = (_point_to_rings_distance(x, y + e, edge_rings)
                          - _point_to_rings_distance(x, y - e, edge_rings)) / (2 * e)
                    n = math.hypot(gx, gy)
                    if n > 1e-9:
                        best = (eg, gx / n, gy / n)
                    else:
                        best = (eg, best[1], best[2])
        elif board_bounds:
            # bbox fallback (no parsed outline): four half-plane edges,
            # inward unit direction per side.
            bx0, by0, bx1, by1 = board_bounds
            for eg2, ex, ey in ((x - bx0 - (r + _edge_clr), 1.0, 0.0),
                                (bx1 - x - (r + _edge_clr), -1.0, 0.0),
                                (y - by0 - (r + _edge_clr), 0.0, 1.0),
                                (by1 - y - (r + _edge_clr), 0.0, -1.0)):
                if eg2 < best[0]:
                    best = (eg2, ex, ey)
        return best

    moved = 0
    nets_changed_set = set()
    moves = []

    own_ids = set(allowed_via_ids or ())
    for r in results:
        for v in r.get('new_vias') or []:
            own_ids.add(id(v))
    scoped = [v for v in pcb_data.vias
              if id(v) in own_ids
              and (scope_net_ids is None or v.net_id in scope_net_ids)]
    _vn_trust_tok = _enter_trust_foreign_caches(pcb_data)
    try:
      _vn_win_base[0] = _fast_scan_window_base(pcb_data, net_clearances)
      for v in scoped:
        if _vn_has_unbounded_custom:
            continue
        if not (copper_flagged(v) or hole_flagged(v) or npth_copper_flagged(v)
                or edge_flagged(v)):
            continue
        try:
            near = gather_near(v)
            gap, ux, uy = worst_gap(v.x, v.y, v, near)
        except _VnCustomRuleError:
            continue
        if gap >= -1e-4:
            continue    # prefilter false positive
        shortfall = -gap
        cap = min(max_shift, v.size / 4.0)
        if shortfall + MARGIN > cap:
            continue    # genuinely mis-placed: leave it visible in DRC

        net_segs = segs_by_net.get(v.net_id, [])
        net_pads = pcb_data.pads_by_net.get(v.net_id, [])
        net_vias = vias_by_net.get(v.net_id, [])
        net_zones = zones_by_net.get(v.net_id, [])
        before = None

        for ang in (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0):
            a = math.radians(ang)
            ca = math.cos(a)
            if ca <= 0.1:
                continue
            dx, dy = (ux * math.cos(a) - uy * math.sin(a),
                      ux * math.sin(a) + uy * math.cos(a))
            dist = (shortfall + MARGIN) / ca
            if dist > cap:
                continue
            nx, ny = round(v.x + dx * dist, 4), round(v.y + dy * dist, 4)
            try:
                if worst_gap(nx, ny, v, near)[0] < -1e-6:
                    continue
            except _VnCustomRuleError:
                continue

            # Defer baseline connectivity until first geometrically valid angle
            if before is None:
                before = check_net_connectivity(v.net_id, net_segs, net_vias, net_pads,
                                                net_zones, pcb_data=pcb_data)

            # apply, verify connectivity, revert on regression or exception
            old_x, old_y = v.x, v.y
            _vn_committed = False
            try:
                v.x, v.y = nx, ny
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                after = check_net_connectivity(v.net_id, net_segs, net_vias, net_pads,
                                               net_zones, pcb_data=pcb_data)
                if not worse(before, after):
                    _vn_committed = True
            finally:
                if not _vn_committed:
                    v.x, v.y = old_x, old_y
                    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if not _vn_committed:
                continue
            # Atomically update copper (via_grid) and drill (hole_grid/hole_list) indexes!
            _vid = id(v)
            _old_c = via_cell.get(_vid)
            _new_c = (int(math.floor(nx * _INV_VN)), int(math.floor(ny * _INV_VN)))
            if _old_c != _new_c:
                if _old_c is not None:
                    via_grid[_old_c] = [it for it in via_grid[_old_c] if id(it[1]) != _vid]
                via_grid[_new_c].append((via_orig_idx.get(_vid, 0), v))
                via_cell[_vid] = _new_c
            _hrec = via_hole_rec.get(_vid)
            if _hrec is not None:
                _ohc = (int(math.floor(_hrec[1] * _INV_VN)), int(math.floor(_hrec[2] * _INV_VN)))
                _hrec[1] = nx
                _hrec[2] = ny
                _hrec[3] = nx
                _hrec[4] = ny
                if _ohc != _new_c:
                    hole_grid[_ohc] = [r for r in hole_grid[_ohc] if r is not _hrec]
                    hole_grid[_new_c].append(_hrec)
            moved += 1
            nets_changed_set.add(v.net_id)
            moves.append((v.net_id, old_x, old_y, nx, ny))
            # position changed: drop the numpy caches + bump copper epoch
            pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            pcb_data._foreign_via_arr_cache = None
            bump_copper_epoch(pcb_data)
            break
    finally:
        _exit_trust_foreign_caches(pcb_data, _vn_trust_tok)

    return moved, len(nets_changed_set), moves


def _pt_seg_dist_t(x, y, s):
    """(distance, t) from a point to segment s."""
    dx, dy = s.end_x - s.start_x, s.end_y - s.start_y
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return math.hypot(x - s.start_x, y - s.start_y), 0.0
    t = max(0.0, min(1.0, ((x - s.start_x) * dx + (y - s.start_y) * dy) / L2))
    return math.hypot(x - (s.start_x + t * dx), y - (s.start_y + t * dy)), t


def merge_close_same_net_vias(all_new_vias, all_new_segments, pcb_data,
                              hole_to_hole_clearance, verbose: bool = True,
                              clearance: Optional[float] = None,
                              net_clearances=None,
                              board_edge_clearance: float = 0.0,
                              config=None):
    """Merge newly-placed plane vias that violate hole-to-hole clearance against a
    SAME-NET via into the existing/kept one (REUSE), reconnecting attached segments
    to the survivor. Returns the number of vias merged away.

    Same-net copper is not an obstacle, so the per-net via-placement map's
    hole-to-hole block (block_via_position) never fires between two same-net vias.
    Independently-routed plane taps / region joins can therefore drop two same-net
    vias a single grid cell apart, overlapping their drills -- e.g. hackrf VCC at
    decoupling cap C133.1: two F.Cu-B.Cu through-vias 0.05mm apart, a check_drc
    via-drill-hole overlap KiCad net-unifies and hides. A via must respect
    hole-to-hole ALWAYS, even same-net; when a same-net via already sits within
    range, reuse it instead of shipping an overlapping duplicate.

    A NEW via is dropped in favor of a survivor of the SAME net when
        center_dist < drill_a/2 + drill_b/2 + hole_to_hole_clearance
    AND the survivor's layer span covers the dropped via's span (so connectivity is
    preserved). The survivor is preferentially a pre-existing pcb_data via, else an
    earlier-kept new via. Segment endpoints coincident with a dropped via are moved
    onto the survivor. Same-net violators whose span the survivor does NOT cover are
    left in place and warned (can't reuse without dropping a layer connection).
    """
    if not all_new_vias:
        return 0
    EPS = 1e-4

    def _span(layers):
        return frozenset(layers or [])

    def _via_get(nv, key, default=None):
        # Duck-typed via access: the plane fronts pass dicts, the cleanup
        # pipeline passes real Via objects (results[].new_vias). Both must
        # merge identically.
        if isinstance(nv, dict):
            return nv.get(key, default)
        return getattr(nv, key, default)

    def _seg_ends(s):
        if isinstance(s, dict):
            return s.get('start'), s.get('end')
        return (s.start_x, s.start_y), (s.end_x, s.end_y)

    def _set_end(s, which, xy):
        if isinstance(s, dict):
            s[which] = xy
        elif which == 'start':
            s.start_x, s.start_y = xy
        else:
            s.end_x, s.end_y = xy

    # Build an explicit 1-to-1 mapping from write-list entries `all_new_vias` to
    # stamped board vias in `pcb_data.vias` BEFORE selecting survivors (Codex #7):
    # - Prefers object identity, then UUID, then unambiguous full signature
    #   (net, x, y, size, drill, via_type, copper span).
    # - Unmatched board vias (including an existing via coincident with a new via!)
    #   remain existing survivors.
    # - Write-only entries map to None so removing them never deletes a keeper from pcb_data.vias.
    from geometry_utils import via_copper_layers, _copper_order
    _cu_layers = list(getattr(getattr(pcb_data, 'board_info', None),
                              'copper_layers', None) or [])
    if not _cu_layers:
        _cu_layers = sorted({'F.Cu', 'B.Cu'}
                            | {ln for v in pcb_data.vias for ln in (v.layers or ())}
                            | {ln for nv in all_new_vias
                               for ln in (_via_get(nv, 'layers') or ())},
                            key=_copper_order)

    def _nv_has(obj, field):
        return (field in obj and obj[field] is not None) if isinstance(obj, dict) else (getattr(obj, field, None) is not None)

    nv_to_board = [None] * len(all_new_vias)
    claimed_board_ids = set()
    board_vias_list = list(pcb_data.vias)
    from kicad_parser import is_immutable_copper as _merge_imm_early
    # Pass 1: exact object identity (never claim a locked/immutable board via -- Codex D)
    for _idx_nv, nv in enumerate(all_new_vias):
        if not isinstance(nv, dict):
            if _merge_imm_early(nv) or getattr(nv, 'locked', False):
                continue
            for pv in board_vias_list:
                if (pv is nv and id(pv) not in claimed_board_ids
                        and not _merge_imm_early(pv) and not getattr(pv, 'locked', False)):
                    nv_to_board[_idx_nv] = pv
                    claimed_board_ids.add(id(pv))
                    break
    # Pass 2: exact UUID AND geometric identity agreement (Codex D & P78-H5:
    # never claim an unrelated existing board via just because a candidate reused its UUID!)
    for _idx_nv, nv in enumerate(all_new_vias):
        if nv_to_board[_idx_nv] is not None:
            continue
        nuuid = _via_get(nv, 'uuid', None)
        if nuuid:
            _nuuid_c = str(nuuid).strip()
            if len(_nuuid_c) == 36 and all(
                (_ch == '-' if _idx in (8, 13, 18, 23) else _ch in '0123456789abcdefABCDEF')
                for _idx, _ch in enumerate(_nuuid_c)
            ):
                _nuuid_c = _nuuid_c.lower()
            _nid_p2 = _via_get(nv, 'net_id')
            _nx_p2 = round(float(_via_get(nv, 'x')), 6)
            _ny_p2 = round(float(_via_get(nv, 'y')), 6)
            _ns_p2 = round(float(_via_get(nv, 'size', 0.0) or 0.0), 6)
            _nd_p2 = round(float(_via_get(nv, 'drill', 0.0) or 0.0), 6)
            _nt_p2 = str(_via_get(nv, 'via_type', 'through') or 'through').strip() or 'through'
            _nspan_p2 = _span(via_copper_layers(nv, _cu_layers))
            for pv in board_vias_list:
                _pt_p2 = str(getattr(pv, 'via_type', 'through') or 'through').strip() or 'through'
                _pvu_p2 = str(getattr(pv, 'uuid', None) or '').strip()
                if len(_pvu_p2) == 36 and all(
                    (_ch == '-' if _idx in (8, 13, 18, 23) else _ch in '0123456789abcdefABCDEF')
                    for _idx, _ch in enumerate(_pvu_p2)
                ):
                    _pvu_p2 = _pvu_p2.lower()
                if (id(pv) not in claimed_board_ids
                        and not _merge_imm_early(pv) and not getattr(pv, 'locked', False)
                        and _pvu_p2 == _nuuid_c
                        and pv.net_id == _nid_p2
                        and round(float(pv.x), 6) == _nx_p2
                        and round(float(pv.y), 6) == _ny_p2
                        and round(float(getattr(pv, 'size', 0.0) or 0.0), 6) == _ns_p2
                        and round(float(getattr(pv, 'drill', 0.0) or 0.0), 6) == _nd_p2
                        and _pt_p2 == _nt_p2
                        and _span(via_copper_layers(pv, _cu_layers)) == _nspan_p2):
                    nv_to_board[_idx_nv] = pv
                    claimed_board_ids.add(id(pv))
                    break
    # Pass 3: full signature match (net, XY, span, drill, optional size & via_type).
    # NEVER claim locked/immutable board vias or vias with a contradictory UUID (Codex D).
    for _idx_nv, nv in enumerate(all_new_vias):
        if nv_to_board[_idx_nv] is not None:
            continue
        nid_nv = _via_get(nv, 'net_id')
        nx_nv, ny_nv = _via_get(nv, 'x'), _via_get(nv, 'y')
        nd_nv = float(_via_get(nv, 'drill', 0.0) or 0.0)
        nuuid_nv = _via_get(nv, 'uuid', None)
        ns_has = _nv_has(nv, 'size')
        ns_nv = float(_via_get(nv, 'size', 0.0) or 0.0) if ns_has else None
        nt_has = _nv_has(nv, 'via_type')
        nt_nv = str(_via_get(nv, 'via_type', '') or '') if nt_has else None
        nspan_nv = _span(via_copper_layers(nv, _cu_layers))
        cands_pv = []
        for pv in board_vias_list:
            if id(pv) in claimed_board_ids:
                continue
            if _merge_imm_early(pv) or getattr(pv, 'locked', False):
                continue
            pv_u = getattr(pv, 'uuid', None)
            # Codex P80-M4: Pass 2 already handled ALL exact-UUID + exact-6-decimal matches;
            # NEVER let Pass 3's EPS/1e-3 tolerances bypass Pass 2 for ANY UUID-bearing pair
            # (whether mismatched UUID or same UUID rejected by Pass 2 for geometry/size/drill drift)!
            if nuuid_nv and pv_u:
                continue
            if pv.net_id != nid_nv:
                continue
            if abs(pv.x - nx_nv) >= EPS or abs(pv.y - ny_nv) >= EPS:
                continue
            if abs(float(getattr(pv, 'drill', 0.0) or 0.0) - nd_nv) > 1e-3:
                continue
            if _span(via_copper_layers(pv, _cu_layers)) != nspan_nv:
                continue
            if ns_has and abs(float(getattr(pv, 'size', 0.0) or 0.0) - ns_nv) > 1e-3:
                continue
            if nt_has and str(getattr(pv, 'via_type', '') or '') != nt_nv:
                continue
            cands_pv.append(pv)
        if cands_pv:
            nouuid_cands = [pv for pv in cands_pv if not getattr(pv, 'uuid', None)]
            if not nuuid_nv and nouuid_cands:
                chosen_pv = nouuid_cands[-1]
                nv_to_board[_idx_nv] = chosen_pv
                claimed_board_ids.add(id(chosen_pv))
            elif len(cands_pv) == 1:
                chosen_pv = cands_pv[0]
                nv_to_board[_idx_nv] = chosen_pv
                claimed_board_ids.add(id(chosen_pv))
            # If multiple distinct-UUID unlocked vias match a UUID-less dict entry,
            # ownership is ambiguous: leave all of them unclaimed as survivors (Codex D).

    survivors_by_net = {}  # net_id -> [(x, y, drill, span, size)]
    for v in board_vias_list:
        if id(v) in claimed_board_ids:
            continue
        vsz = float(getattr(v, 'size', 0.0) or 0.0) or float(v.drill or 0.3) * 2.0
        survivors_by_net.setdefault(v.net_id, []).append(
            (v.x, v.y, v.drill, _span(via_copper_layers(v, _cu_layers)), vsz))
    # #479 reuse-audit gap 3: plated THT PAD barrels are reuse targets too --
    # they span every copper layer, and a new via within hole-to-hole of one
    # is the U12.10 class (KiCad's hole_to_hole is net-independent, so the
    # pair ships as a real DRC hit our via-only survivor set never saw).
    # Anchor at the HOLE position (h2h-correct for offset-hole pads); the
    # annular ring carries re-anchored segment endpoints on every layer.
    from kicad_parser import pad_is_plated_through
    _all_cu = _span(getattr(getattr(pcb_data, 'board_info', None),
                            'copper_layers', None) or ['F.Cu', 'B.Cu'])
    for _pads in getattr(pcb_data, 'pads_by_net', {}).values():
        for _p in _pads:
            if pad_is_plated_through(_p):
                survivors_by_net.setdefault(_p.net_id, []).append(
                    (_p.hole_x if _p.hole_x is not None else _p.global_x,
                     _p.hole_y if _p.hole_y is not None else _p.global_y,
                     _p.drill, _all_cu,
                     float(min(getattr(_p, 'size_x', 0.0), getattr(_p, 'size_y', 0.0)) if (getattr(_p, 'size_x', 0.0) and getattr(_p, 'size_y', 0.0)) else (_p.drill or 0.3))))

    # Build exact clearance checker once (lazily on first merge candidate) so
    # re-anchored tracks can never sweep across foreign copper/pads/vias/edge.
    from check_connected import check_net_connectivity as _merge_check_conn
    _clr = clearance
    if _clr is None and config is not None:
        _clr = getattr(config, 'clearance', None)
    if _clr is None:
        try:
            from design_rules import board_min_clearance_cached
            _clr = board_min_clearance_cached(pcb_data)
        except Exception:
            _clr = None
    if _clr is None or _clr <= 0:
        _clr = 0.1
    _nc_map = net_clearances if net_clearances is not None else (
        getattr(config, 'net_clearances', None) if config is not None else None
    )
    _bec = board_edge_clearance
    if not _bec and config is not None:
        _bec = float(getattr(config, 'board_edge_clearance', 0.0) or 0.0)
    _clears_cache = [None]

    from kicad_parser import is_immutable_copper as _merge_imm

    # Detect whether pcb_data is a full PCBData (has footprints + board_info + segments)
    # vs a lightweight unit-test mock (_PCB without footprints/segments).
    _has_full_pcb = (
        hasattr(pcb_data, 'segments')
        and hasattr(pcb_data, 'board_info')
        and hasattr(pcb_data, 'footprints')
    )

    def _get_clears():
        if not _has_full_pcb:
            return None
        if _clears_cache[0] is None:
            _clears_cache[0] = _make_exact_segment_clearance_checker(
                pcb_data, clearance=_clr, net_clearances=_nc_map,
                board_edge_clearance=_bec, config=config)
        return _clears_cache[0]

    def _seg_meta(s):
        if isinstance(s, dict):
            return s.get('net_id'), s.get('layer'), float(s.get('width') or 0.2)
        return (getattr(s, 'net_id', None),
                getattr(s, 'layer', None),
                float(getattr(s, 'width', 0.2) or 0.2))

    def _build_and_verify_merge_plan(nid, nx, ny, survivor, mapped_pv=None, nv_size=0.6, nv_layers=None, surv_size=0.6):
        """Build a unified edit plan over all_new_segments and pcb_data.segments,
        rejecting locked/immutable moves, checking exact clearance (including
        write-list-only foreign segments) and connectivity, and dropping any
        segments that collapse to zero length."""
        sx, sy = survivor
        new_seg_edits = []     # (seg, hit_a, hit_b, is_degenerate)
        pcb_seg_edits = []     # (seg, hit_a, hit_b, is_degenerate)
        staged_specs = []
        seen_keys = set()

        for s in (all_new_segments or ()):
            snid, slayer, sw = _seg_meta(s)
            if snid is not None and snid != nid:
                continue
            a, b = _seg_ends(s)
            if not a or not b:
                continue
            hit_a = abs(a[0] - nx) < EPS and abs(a[1] - ny) < EPS
            hit_b = abs(b[0] - nx) < EPS and abs(b[1] - ny) < EPS
            if not (hit_a or hit_b):
                continue
            if not isinstance(s, dict) and (getattr(s, 'graphic', False) or _merge_imm(s)):
                return None
            na = (sx, sy) if hit_a else a
            nb = (sx, sy) if hit_b else b
            is_deg = math.hypot(nb[0] - na[0], nb[1] - na[1]) < 1e-5
            new_seg_edits.append((s, hit_a, hit_b, is_deg))
            if not is_deg and slayer:
                key = (round(na[0], 5), round(na[1], 5),
                       round(nb[0], 5), round(nb[1], 5), slayer, round(sw, 4))
                if key not in seen_keys:
                    seen_keys.add(key)
                    staged_specs.append((na[0], na[1], nb[0], nb[1], slayer, sw))

        from collections import Counter as _MCounter
        _pcb_seg_ids = {id(ps) for ps in (getattr(pcb_data, 'segments', None) or ())}
        _new_edit_ids = {id(s) for s, _ha, _hb, _dg in new_seg_edits}
        _new_edit_uuids = _MCounter()
        _new_edit_geom = _MCounter()
        for s, _ha, _hb, _dg in new_seg_edits:
            if id(s) in _pcb_seg_ids:
                continue  # already paired 1-to-1 by object identity; must not also authorize a second copy (Codex E)
            ea, eb = _seg_ends(s)
            _sn, _sl, _sw = _seg_meta(s)
            _su = s.get('uuid') if isinstance(s, dict) else getattr(s, 'uuid', None)
            if _su:
                _new_edit_uuids[_su] += 1
            elif ea and eb:
                pa_k = (round(ea[0], 6), round(ea[1], 6))
                pb_k = (round(eb[0], 6), round(eb[1], 6))
                _new_edit_geom[(min(pa_k, pb_k), max(pa_k, pb_k), _sl, round(_sw, 6))] += 1

        nv_r = float(nv_size or 0.6) / 2.0
        surv_r = float(surv_size or 0.6) / 2.0
        nv_lset = set(nv_layers) if nv_layers is not None else None

        # Check non-coincident segments in all_new_segments that physically touch removed via barrel (Codex E)
        for s in (all_new_segments or ()):
            if id(s) in _new_edit_ids:
                continue
            snid, slayer, sw = _seg_meta(s)
            if snid is not None and snid != nid:
                continue
            if nv_lset is not None and slayer and slayer not in nv_lset:
                continue
            a, b = _seg_ends(s)
            if not a or not b:
                continue
            if _pt_seg(nx, ny, a[0], a[1], b[0], b[1]) <= nv_r + sw / 2.0 + 0.01:
                if _pt_seg(sx, sy, a[0], a[1], b[0], b[1]) > surv_r + sw / 2.0 - 1e-4:
                    return None

        for ps in (getattr(pcb_data, 'segments', None) or ()):
            if getattr(ps, 'net_id', None) != nid:
                continue
            hit_a = abs(ps.start_x - nx) < EPS and abs(ps.start_y - ny) < EPS
            hit_b = abs(ps.end_x - nx) < EPS and abs(ps.end_y - ny) < EPS
            if not (hit_a or hit_b):
                ps_layer = getattr(ps, 'layer', None)
                if nv_lset is None or not ps_layer or ps_layer in nv_lset:
                    psw = float(getattr(ps, 'width', 0.2) or 0.2)
                    if _pt_seg(nx, ny, ps.start_x, ps.start_y, ps.end_x, ps.end_y) <= nv_r + psw / 2.0 + 0.01:
                        if _pt_seg(sx, sy, ps.start_x, ps.start_y, ps.end_x, ps.end_y) > surv_r + psw / 2.0 - 1e-4:
                            return None
                continue
            if getattr(ps, 'graphic', False) or _merge_imm(ps):
                return None
            # Reject mutating an untracked original board segment when caller's write-list
            # does not own it (unless coincident merge has zero endpoint motion) (Codex E).
            if math.hypot(sx - nx, sy - ny) >= EPS:
                if id(ps) not in _new_edit_ids:
                    _psu = getattr(ps, 'uuid', None)
                    if _psu:
                        if _new_edit_uuids[_psu] > 0:
                            _new_edit_uuids[_psu] -= 1
                        else:
                            return None
                    else:
                        _pa_k = (round(ps.start_x, 6), round(ps.start_y, 6))
                        _pb_k = (round(ps.end_x, 6), round(ps.end_y, 6))
                        _ps_g = (min(_pa_k, _pb_k), max(_pa_k, _pb_k),
                                 getattr(ps, 'layer', None), round(float(getattr(ps, 'width', 0.2) or 0.2), 6))
                        if _new_edit_geom[_ps_g] > 0:
                            _new_edit_geom[_ps_g] -= 1
                        else:
                            return None
            nax, nay = (sx, sy) if hit_a else (ps.start_x, ps.start_y)
            nbx, nby = (sx, sy) if hit_b else (ps.end_x, ps.end_y)
            is_deg = math.hypot(nbx - nax, nby - nay) < 1e-5
            pcb_seg_edits.append((ps, hit_a, hit_b, is_deg))
            slayer = getattr(ps, 'layer', None)
            sw = float(getattr(ps, 'width', 0.2) or 0.2)
            if not is_deg and slayer:
                key = (round(nax, 5), round(nay, 5),
                       round(nbx, 5), round(nby, 5), slayer, round(sw, 4))
                if key not in seen_keys:
                    seen_keys.add(key)
                    staged_specs.append((nax, nay, nbx, nby, slayer, sw))

        if staged_specs:
            clears_fn = _get_clears()
            if clears_fn is not None:
                for ax, ay, bx, by, slayer, sw in staged_specs:
                    if not clears_fn(ax, ay, bx, by, slayer, nid, sw):
                        return None
            # Also check write-list-only foreign segments (dicts not stamped into pcb_data)
            from geometry_utils import segments_intersect as _m_si
            eff = max(_clr, _nc_map.get(nid, _clr)) if _nc_map else _clr
            for fs in (all_new_segments or ()):
                fnid, flayer, fw = _seg_meta(fs)
                if fnid is None or fnid == nid or not flayer:
                    continue
                fa, fb = _seg_ends(fs)
                if not fa or not fb:
                    continue
                freq = max(eff, _nc_map.get(fnid, _clr) if _nc_map else _clr)
                for ax, ay, bx, by, slayer, sw in staged_specs:
                    if slayer != flayer:
                        continue
                    req = freq + (sw + fw) / 2.0
                    if (_m_si(ax, ay, bx, by, fa[0], fa[1], fb[0], fb[1])
                            or _seg_seg_min_dist(ax, ay, bx, by, fa[0], fa[1], fb[0], fb[1]) < req - 1e-4):
                        return None

        # Connectivity gate when full PCBData with >= 2 pads is present
        net_pads = (getattr(pcb_data, 'pads_by_net', None) or {}).get(nid, ())
        if _has_full_pcb and len(net_pads) >= 2:
            pcb_segs = [ps for ps in (getattr(pcb_data, 'segments', None) or ()) if ps.net_id == nid]
            pcb_vias = [pv for pv in (getattr(pcb_data, 'vias', None) or ()) if pv.net_id == nid]
            pcb_zones = [z for z in (getattr(pcb_data, 'zones', None) or ()) if z.net_id == nid] or None
            before = _merge_check_conn(nid, pcb_segs, pcb_vias, net_pads, pcb_zones, pcb_data=pcb_data)
            if mapped_pv is not None:
                trial_vias = [pv for pv in pcb_vias if pv is not mapped_pv]
            else:
                trial_vias = list(pcb_vias)
            deg_pcb_ids = {id(ps) for ps, _ha, _hb, is_deg in pcb_seg_edits if is_deg}
            edit_pcb_map = {id(ps): (ha, hb) for ps, ha, hb, is_deg in pcb_seg_edits if not is_deg}
            trial_segs = []
            for ps in pcb_segs:
                if id(ps) in deg_pcb_ids:
                    continue
                if id(ps) in edit_pcb_map:
                    ha, hb = edit_pcb_map[id(ps)]
                    nax, nay = (sx, sy) if ha else (ps.start_x, ps.start_y)
                    nbx, nby = (sx, sy) if hb else (ps.end_x, ps.end_y)
                    trial_segs.append(Segment(start_x=nax, start_y=nay,
                                              end_x=nbx, end_y=nby,
                                              width=ps.width, layer=ps.layer,
                                              net_id=ps.net_id))
                else:
                    trial_segs.append(ps)
            after = _merge_check_conn(nid, trial_segs, trial_vias, net_pads, pcb_zones, pcb_data=pcb_data)
            b_disc = len(before.get('disconnected_pads') or [])
            a_disc = len(after.get('disconnected_pads') or [])
            b_comp = before.get('num_components') or 1
            a_comp = after.get('num_components') or 1
            if (a_disc > b_disc or a_comp > b_comp
                    or (before.get('connected') and not after.get('connected'))):
                return None

        return (new_seg_edits, pcb_seg_edits)

    kept, merged, unmergeable = [], 0, 0
    for _idx_nv, nv in enumerate(all_new_vias):
        mapped_pv = nv_to_board[_idx_nv]
        nid = _via_get(nv, 'net_id')
        nx, ny = _via_get(nv, 'x'), _via_get(nv, 'y')
        ndrill = _via_get(nv, 'drill', 0.0)
        nspan = _span(via_copper_layers(nv, _cu_layers))
        nv_sz = float(_via_get(nv, 'size', 0.0) or 0.0) or float(ndrill or 0.3) * 2.0
        # Never merge/delete a locked or immutable via even if passed in all_new_vias (Codex D)
        if ((not isinstance(nv, dict) and (_merge_imm_early(nv) or getattr(nv, 'locked', False)))
                or (isinstance(nv, dict) and nv.get('locked'))
                or (mapped_pv is not None and (_merge_imm_early(mapped_pv) or getattr(mapped_pv, 'locked', False)))):
            kept.append(nv)
            survivors_by_net.setdefault(nid, []).append((nx, ny, ndrill, nspan, nv_sz))
            continue
        survivor = None
        plan = None
        blocked = False
        nv_layers_list = via_copper_layers(nv, _cu_layers)
        for (sx, sy, sdrill, sspan, ssize) in survivors_by_net.get(nid, []):
            if math.hypot(nx - sx, ny - sy) < (ndrill + sdrill) / 2 + hole_to_hole_clearance - EPS:
                if nspan <= sspan:
                    p_cand = _build_and_verify_merge_plan(
                        nid, nx, ny, (sx, sy), mapped_pv=mapped_pv,
                        nv_size=nv_sz, nv_layers=nv_layers_list, surv_size=ssize)
                    if p_cand is not None:
                        survivor = (sx, sy)
                        plan = p_cand
                        break
                    blocked = True  # swept track failed clearance, immutability, or connectivity gate
                else:
                    blocked = True  # within range but survivor doesn't cover our layers
        if survivor is not None and plan is not None:
            new_seg_edits, pcb_seg_edits = plan
            deg_new_ids = {id(s) for s, _ha, _hb, is_deg in new_seg_edits if is_deg}
            deg_pcb_ids = {id(ps) for ps, _ha, _hb, is_deg in pcb_seg_edits if is_deg}
            for s, hit_a, hit_b, is_deg in new_seg_edits:
                if is_deg:
                    continue
                if hit_a:
                    _set_end(s, 'start', survivor)
                if hit_b:
                    _set_end(s, 'end', survivor)
            if deg_new_ids and isinstance(all_new_segments, list):
                all_new_segments[:] = [s for s in all_new_segments if id(s) not in deg_new_ids]
            # #508 finding 12 / Codex #7: remove ONLY the exact mapped board via (if any);
            # removing a write-only via leaves pcb_data.vias untouched.
            if mapped_pv is not None:
                for _vi, pv in enumerate(pcb_data.vias):
                    if pv is mapped_pv:
                        del pcb_data.vias[_vi]
                        break
            for ps, hit_a, hit_b, is_deg in pcb_seg_edits:
                if is_deg:
                    continue
                if hit_a:
                    ps.start_x, ps.start_y = survivor
                if hit_b:
                    ps.end_x, ps.end_y = survivor
            if deg_pcb_ids and hasattr(pcb_data, 'segments') and isinstance(pcb_data.segments, list):
                pcb_data.segments[:] = [ps for ps in pcb_data.segments if id(ps) not in deg_pcb_ids]
            if hasattr(pcb_data, '_foreign_seg_arr_cache'):
                pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            if hasattr(pcb_data, '_foreign_via_arr_cache'):
                pcb_data._foreign_via_arr_cache = None
            bump_copper_epoch(pcb_data)
            _clears_cache[0] = None
            merged += 1
            continue
        if blocked:
            unmergeable += 1
        kept.append(nv)
        survivors_by_net.setdefault(nid, []).append((nx, ny, ndrill, nspan, nv_sz))

    if merged:
        all_new_vias[:] = kept
        if verbose:
            print(f"  Via reuse: merged {merged} same-net via(s) within hole-to-hole "
                  f"clearance ({hole_to_hole_clearance}mm) onto an existing same-net via")
    if unmergeable and verbose:
        print(f"  WARNING: {unmergeable} same-net via(s) violate hole-to-hole but the "
              f"nearby via does not span their layers -- left in place (needs a nudge)")
    return merged


def cleanup_plane_taps_grazing(pcb_data: PCBData, all_new_segments: List[Dict],
                               scope_net_ids=None, clearance: float = 0.1,
                               max_shift: float = 0.025,
                               all_new_vias: Optional[List[Dict]] = None,
                               hole_to_hole: float = 0.20,
                               protected_pads=None,
                               same_net_pad_clearance: float = -1.0):  # #581
    """Apply prune_grazing_segments + nudge_grazing_octolinear + sweep_dead_ends to a
    PLANE script's write-list (issue #224).

    route_planes / repair_planes carry their new copper as
    {'start','end','width','layer','net_id'} DICTS in `all_new_segments` (not the
    route.py `results` list of Segment objects), so the passes -- which operate on
    pcb_data and the route.py results -- are driven here with an empty results list
    and their Segment-level removals/additions are mirrored back into the dict list
    by coordinate signature.

    The plane scripts have no other cleanup of their own copper (route.py excludes
    the plane nets), so this is their only chance to drop bad taps:
      * grazing prune with ``check_foreign_segments`` -- a tap laid through the
        obstacle-exempt endpoint region can sit sub-clearance to a neighbouring
        signal TRACK, not just a pad/via (glasgow +3V3 tap grazing the Y2 track);
      * dead-end sweep -- a superseded/failed reuse-tap (the fill-aware re-check
        force-via path leaves the abandoned tap copper behind) is a dangling
        appendix that never reaches the plane.
    Both are connectivity-gated WITH the pour (check_net_connectivity sees the
    zones), so a load-bearing tap that actually carries a pad to the plane is kept
    and only genuinely redundant/dead copper goes.

    Returns (all_new_segments, n_removed, n_nudged, n_swept, input_strips).
    input_strips (#508 finding 2): removed segments that matched NO write-list
    dict are INPUT-board copper -- the passes delete them from pcb_data, but
    the writer re-emits input text (and the GUI board still holds them), so
    the caller must forward these to its strip channel or board != file.
    """
    def sig(sx, sy, ex, ey, layer):
        a, b = (round(sx, 3), round(sy, 3)), (round(ex, 3), round(ey, 3))
        return (min(a, b), max(a, b), layer)

    input_strips: List = []

    def strip(segs, removed):
        if not removed:
            return segs, 0
        rm = {sig(s.start_x, s.start_y, s.end_x, s.end_y, s.layer) for s in removed}
        matched = {sig(d['start'][0], d['start'][1], d['end'][0], d['end'][1],
                       d['layer'])
                   for d in segs
                   if sig(d['start'][0], d['start'][1], d['end'][0], d['end'][1],
                          d['layer']) in rm}
        out = [d for d in segs
               if sig(d['start'][0], d['start'][1], d['end'][0], d['end'][1], d['layer']) not in rm]
        input_strips.extend(
            s for s in removed
            if sig(s.start_x, s.start_y, s.end_x, s.end_y, s.layer)
            not in matched)
        return out, len(segs) - len(out)

    # Copper protection for pads the repair ITSELF proved fill-unreachable
    # (Andy's bitaxe: the graze prune's connectivity gate credits the pour
    # OUTLINE, so it graded Q2's fresh GND taps 'redundant' and shredded
    # them into 0.05mm fragments -- the fill never reaches Q2; that is WHY
    # they were tapped). The zone-less connected component of each protected
    # pad -- its tap trace and via -- is off-limits to REMOVAL here; nudges
    # (which preserve connectivity) remain allowed.
    _prot_ids = set()
    if protected_pads:
        from collections import defaultdict as _dd
        from check_connected import check_net_connectivity as _cnc
        from geometry_utils import UnionFind as _UF
        _by_net = _dd(list)
        for _p in protected_pads:
            _by_net[_p.net_id].append(_p)
        for _nid, _plist in _by_net.items():
            _segs = [s for s in pcb_data.segments if s.net_id == _nid]
            _vias = [v for v in pcb_data.vias if v.net_id == _nid]
            _pads = pcb_data.pads_by_net.get(_nid, [])
            _r = _cnc(_nid, _segs, _vias, _pads, [], return_graph=True)
            _g = _r.get('graph')
            if not _g:
                continue
            _uf = _UF()
            for _a, _b in _g.get('edges', []):
                _uf.union(_a, _b)
            _prot_pad_keys = {(round(_p.global_x, 3), round(_p.global_y, 3))
                              for _p in _plist}
            _roots = set()
            for _i, _pd in enumerate(_pads):
                if (round(_pd.global_x, 3), round(_pd.global_y, 3)) \
                        in _prot_pad_keys and _i in _g.get('pad_index_repr', {}):
                    _roots.add(_uf.find(_g['pad_index_repr'][_i]))
            for _i, _s in enumerate(_segs):
                if _uf.find(2 * _i) in _roots:
                    _prot_ids.add(id(_s))
            for _j, _v in enumerate(_vias):
                _rep = _g.get('via_index_repr', {}).get(_j)
                if _rep is not None and _uf.find(_rep) in _roots:
                    _prot_ids.add(id(_v))

    def _veto(removed_list):
        """Restore protected removals to pcb_data; return the survivors."""
        if not _prot_ids or not removed_list:
            return removed_list
        vetoed = [s for s in removed_list if id(s) in _prot_ids]
        if vetoed:
            pcb_data.segments.extend(vetoed)
        return [s for s in removed_list if id(s) not in _prot_ids]

    # Drop redundant grazing taps -- against a foreign pad/via OR a foreign track.
    _, _, removed = prune_grazing_segments([], pcb_data, scope_net_ids, clearance,
                                           check_foreign_segments=True)
    removed = _veto(removed)
    all_new_segments, n_removed = strip(all_new_segments, removed)

    # Re-bend the load-bearing ones around the pad.
    _, n_nudged, nudge_removed, nudge_added = nudge_grazing_octolinear(
        [], pcb_data, scope_net_ids, clearance)
    all_new_segments, _ = strip(all_new_segments, nudge_removed)
    for s in nudge_added:
        all_new_segments.append({'start': (s.start_x, s.start_y), 'end': (s.end_x, s.end_y),
                                 'width': s.width, 'layer': s.layer, 'net_id': s.net_id})

    # Micro-shift what the re-bend can't reach (#276): a graze whose closest
    # approach IS an anchor vertex, or one needing only a tiny mid-segment bow.
    _, n_shifted, ms_removed, ms_added = nudge_grazing_microshift(
        [], pcb_data, scope_net_ids, clearance, max_shift=max_shift)
    n_nudged += n_shifted
    all_new_segments, _ = strip(all_new_segments, ms_removed)
    for s in ms_added:
        all_new_segments.append({'start': (s.start_x, s.start_y), 'end': (s.end_x, s.end_y),
                                 'width': s.width, 'layer': s.layer, 'net_id': s.net_id})

    # Sub-grid via nudge (#280): a grid-snapped stitch/tap via a few um inside
    # clearance of a foreign via/track/hole moves by its shortfall. The via
    # moves ALONE (capped at min(max_shift, via_size/4), so the tap segments
    # still end inside its body); mirror the new position into the plane via
    # write-list by old-coordinate signature.
    def _pt(px, py):
        return (round(px, 3), round(py, 3))
    new_via_pts = {_pt(d['x'], d['y']) for d in (all_new_vias or [])
                   if isinstance(d, dict)}
    allowed = {id(v) for v in pcb_data.vias if _pt(v.x, v.y) in new_via_pts}
    n_via_moved, _, via_moves = nudge_grazing_vias(
        [], pcb_data, scope_net_ids, clearance,
        hole_to_hole=hole_to_hole, max_shift=max_shift,
        allowed_via_ids=allowed,
        same_net_pad_clearance=same_net_pad_clearance)  # #581
    if via_moves:
        n_nudged += n_via_moved
        moved_pts = {(net, _pt(ox, oy)): (nx, ny)
                     for net, ox, oy, nx, ny in via_moves}
        for d in (all_new_vias or []):
            if not isinstance(d, dict):
                continue
            hit = moved_pts.get((d.get('net_id'), _pt(d['x'], d['y'])))
            if hit is not None:
                d['x'], d['y'] = hit

    # Sweep dead-end appendices left by a superseded reuse-tap -- but ONLY this
    # run's tap copper is a candidate: the rest of each plane net anchors it. A big
    # pour has hundreds of pre-existing pad taps that look like geometric dead ends
    # (they land on the fill), and validating each against the whole-net union-find
    # is the sweep's dominant cost (~0.5s x hundreds). Restricting candidates to the
    # copper we just added -- the only copper that can be a fresh orphan -- cuts that
    # to the handful of new taps while the anchors keep every real connection intact.
    from collections import defaultdict
    new_sigs = {sig(d['start'][0], d['start'][1], d['end'][0], d['end'][1], d['layer'])
                for d in all_new_segments}
    all_zones = getattr(pcb_data, 'zones', []) or []
    net_segs = defaultdict(list)
    for s in pcb_data.segments:
        if scope_net_ids is None or s.net_id in scope_net_ids:
            net_segs[s.net_id].append(s)
    de_removed = []
    for net_id, segs in net_segs.items():
        prunable = [s for s in segs
                    if sig(s.start_x, s.start_y, s.end_x, s.end_y, s.layer) in new_sigs]
        if not prunable:
            continue
        p_ids = {id(s) for s in prunable}
        anchor = [s for s in segs if id(s) not in p_ids]
        _zones_n = [z for z in all_zones if z.net_id == net_id]
        _zcv3 = None
        _zfa3 = None
        if _zones_n:
            from check_connected import make_real_fill_validator
            _fvb3 = {}
            _zcv3 = make_real_fill_validator(pcb_data, net_id,
                                             shared_buckets=_fvb3)
            _zfa3 = make_model_fill_anchor(
                pcb_data, net_id,
                fallback=make_real_fill_validator(pcb_data, net_id,
                                                  margin=0.02,
                                                  shared_buckets=_fvb3))
        _, removed = _safe_prune_net(
            net_id, prunable,
            [v for v in pcb_data.vias if v.net_id == net_id],
            pcb_data.pads_by_net.get(net_id, []),
            _zones_n,
            anchor_segments=anchor, aggressive=True,
            zone_credit_validator=_zcv3,
            fill_anchor_validator=_zfa3,
            pcb_data=pcb_data)
        de_removed.extend(removed)
    de_removed = _veto(de_removed)
    all_new_segments, n_swept = strip(all_new_segments, de_removed)
    if de_removed:
        rm_ids = {id(s) for s in de_removed}
        pcb_data.segments = [s for s in pcb_data.segments if id(s) not in rm_ids]

    return all_new_segments, n_removed, n_nudged, n_swept, input_strips


def swap_pad_nets_in_pcb_data(pcb_data: PCBData, pad_a, pad_b) -> None:
    """Swap the net assignments of two pads in pcb_data (net_id, net_name, and
    membership in pads_by_net / Net.pads).

    Used by polarity fixes and target swaps so the in-memory state matches the
    swap that is later applied to the output file or live board.
    """
    net_a, net_b = pad_a.net_id, pad_b.net_id
    pad_a.net_id, pad_b.net_id = net_b, net_a
    pad_a.net_name, pad_b.net_name = pad_b.net_name, pad_a.net_name

    for pad, old_net, new_net in ((pad_a, net_a, net_b), (pad_b, net_b, net_a)):
        old_list = pcb_data.pads_by_net.get(old_net)
        if old_list and pad in old_list:
            old_list.remove(pad)
        pcb_data.pads_by_net.setdefault(new_net, []).append(pad)

        old_net_obj = pcb_data.nets.get(old_net)
        if old_net_obj and pad in old_net_obj.pads:
            old_net_obj.pads.remove(pad)
        new_net_obj = pcb_data.nets.get(new_net)
        if new_net_obj is not None:
            new_net_obj.pads.append(pad)

    # Invalidate pad-net-derived caches (foreign pad arrays, chip pad memos)
    # so trusted pad caches never retain pre-swap net_ids (Wave 17 audit fix).
    for _attr in (
        '_foreign_pad_arr_cache',
        '_board_pad_bounds_meta',
        '_chip_pad_meta_memo', '_chip_pad_meta_rs_memo',
        '_chip_active_pads_memo',
        '_chip_nids_memo',
        '_moat_pad_grid_cache',
        '_moat_copper_grid_cache',
        '_pfm_static_sig_cache',
        '_pfm_init_pk_cache',
        '_stub_free_ends_memo',
        '_pairwise_static_masks',
        '_pairwise_dyn_masks',
        '_pairwise_clearance_spans',
        '_pairwise_static_geom',
        '_pairwise_mask_span_memo',
        '_pairwise_baked_masks',
        '_pairwise_clearance_cells',
        '_pairwise_max_clip_area',
        '_ground_domains',
        '_wt4_ref_plane_meta',
        '_wt4_ref_static_voids',
        '_wt4_ref_pours_meta',
        '_wt4_ref_seg_runs_cache',
        '_wt4_ref_seg_gruns_cache',
        '_wt4_ref_static_voids_pf',
        '_wt4_ref_dyn_sig_cache',
        '_wt4_ref_dyn_poured_cache',
        '_wt4_ref_dyn_sig_pf_cache',
        '_wt4_ref_dyn_poured_pf_cache',
        '_wt4_ref_dyn_sig_bcache',
        '_wt4_ref_dyn_poured_bcache',
        '_prc_pad_grid_cache',
        '_pfm_copper_grid_cache', '_moat_domain_grids', '_domain_sig_trust_cache',
        '_tap_bi_elem_memo',
        '_paste_net_index', '_paste_shape_index', '_paste_own_pad_lift',
        '_paste_ap_id_to_nets', '_paste_net_index_parent',
    ):
        if hasattr(pcb_data, _attr):
            try:
                delattr(pcb_data, _attr)
            except Exception:
                setattr(pcb_data, _attr, None)
    if '_copper_trust_gen' in getattr(pcb_data, '__dict__', ()):
        pcb_data._copper_trust_gen = pcb_data._copper_trust_gen + 1
    try:
        pcb_data._paste_assoc_rev = getattr(pcb_data, '_paste_assoc_rev', 0) + 1
    except Exception:
        pass
    # Keep pad-backed PasteAperture.net_id synchronized with swapped pad ownership (Codex Wave 83 H2)
    _paps = getattr(pcb_data, 'paste_apertures', None)
    if _paps:
        _swap_map = {
            (getattr(pad_a, 'component_ref', ''), getattr(pad_a, 'pad_number', '')): pad_a.net_id,
            (getattr(pad_b, 'component_ref', ''), getattr(pad_b, 'pad_number', '')): pad_b.net_id,
        }
        for _ap in _paps:
            if getattr(_ap, 'source', None) == 'pad':
                _ak = (getattr(_ap, 'owner_ref', ''), getattr(_ap, 'pad_number', ''))
                if _ak in _swap_map:
                    _ap.net_id = _swap_map[_ak]
                    _sp = getattr(_ap, 'shape_pad', None)
                    if _sp is not None and hasattr(_sp, 'net_id'):
                        _sp.net_id = _swap_map[_ak]
    bump_copper_epoch(pcb_data)


def bump_copper_epoch(pcb_data) -> None:
    """Mark pcb_data's copper as changed.

    Memos that cache work derived from the copper key on this counter:
    net_rescue's pristine rescue maps, the chip-pad escape memo
    (net_queries._attach_pts_memo), the block-id geometry and via-placement
    failure memos. add/remove_route_to_pcb_data bump it; a pass that edits
    pcb_data.segments / .vias any other way -- in place, or by replacing the
    lists -- must call this, or a later lookup serves work derived from copper
    that no longer exists."""
    pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1


def add_route_to_pcb_data(pcb_data: PCBData, result: dict, debug_lines: bool = False,
                          trace_event: str = 'route') -> None:
    """Add routed segments and vias to PCB data for subsequent routes to see.

    ``trace_event`` labels the commit for the route trace (#482): 'route' for a
    normal/initial commit, 'restore' when re-adding ripped copper. Inert unless
    a RouteTrace is attached at ``pcb_data._route_trace`` (KICAD_ROUTE_TRACE=1).
    """
    new_segments = result['new_segments']
    if not new_segments:
        return
    # #658 in-run river packing: pack the FRESH route's runs against
    # committed sibling runs BEFORE this copper becomes an obstacle.
    # trace_event 'route' only -- a RESTORE must re-land the original
    # geometry byte-faithfully, and rescue/weld copper commits are too
    # short for the min-run filter to matter anyway.
    _pi658 = getattr(pcb_data, '_pack_inline', None)
    if _pi658 and trace_event == 'route':
        try:
            from pack_river import pack_result_segments
            for _nid658 in {s.net_id for s in new_segments}:
                _sib658 = _pi658['members'].get(_nid658)
                if _sib658:
                    _nm658 = pack_result_segments(
                        pcb_data, new_segments,
                        result.get('new_vias') or [], _nid658, _sib658,
                        _pi658['clearance'],
                        _pi658.get('net_clearances'))
                    if _nm658:
                        print(f"    in-run pack: {_nm658} run(s) packed "
                              f"(net {_nid658})")
        except Exception as _pe658:
            print(f"    (in-run pack error: {_pe658})")
    # Copper epoch (rescue map cache, 2026-08-14 profiling): every commit
    # through this choke point invalidates cached pristine obstacle maps.
    pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1

    # Get all unique net_ids from new segments
    net_ids = set(s.net_id for s in new_segments)

    # Get new vias for appendix checking
    new_vias = result.get('new_vias', [])

    # Process each net separately for same-net cleanup
    cleaned_segments = []
    for net_id in net_ids:
        net_segs = [s for s in new_segments if s.net_id == net_id]
        existing_segments = [s for s in pcb_data.segments if s.net_id == net_id]
        # Include both new vias and existing vias for this net
        net_vias = [v for v in new_vias if v.net_id == net_id]
        net_vias.extend([v for v in pcb_data.vias if v.net_id == net_id])
        # Include pads for this net
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        # Per-commit self-intersection clean (fix_self_intersections /
        # collapse_appendices) removed: it "fixed" same-net crossings by extending a
        # segment to a far off-grid endpoint, creating long non-orthonormal diagonals
        # that crossed foreign copper (#159). prune_redundant_cycles + sweep_dead_ends
        # cover connectivity; the residual cosmetic self-crossings are tracked in #162.
        cleaned_segments.extend(net_segs)

    # Filter out very short (degenerate) segments. A dropped segment whose BOTH
    # ends touch other segments is a micro-bridge (sub-grid geometry like
    # bisector offsets can produce um-scale bridges between a connector and the
    # parallel path) - weld its neighbors together at the midpoint so no gap is
    # left behind. One-ended micro-stubs (e.g. collapsed appendices) are
    # dropped as before, without disturbing the junction they hang off.
    def seg_len(s):
        return math.sqrt((s.end_x - s.start_x)**2 + (s.end_y - s.start_y)**2)

    def touching(seg, ax, ay):
        """Other segments with an endpoint at (ax, ay)."""
        result = []
        for other in cleaned_segments:
            if other is seg or other.net_id != seg.net_id or other.layer != seg.layer:
                continue
            if ((abs(other.start_x - ax) < 0.005 and abs(other.start_y - ay) < 0.005) or
                    (abs(other.end_x - ax) < 0.005 and abs(other.end_y - ay) < 0.005)):
                result.append(other)
        return result

    kept_segments = []
    for seg in cleaned_segments:
        if seg_len(seg) > 0.01:
            kept_segments.append(seg)
            continue
        start_touch = touching(seg, seg.start_x, seg.start_y)
        end_touch = touching(seg, seg.end_x, seg.end_y)
        if len(start_touch) != 1 or len(end_touch) != 1 or start_touch[0] is end_touch[0]:
            # Not a simple chain bridge (dangling micro-stub, junction, or
            # T-tap) - drop it without disturbing the neighbors
            continue
        mid_x = (seg.start_x + seg.end_x) / 2
        mid_y = (seg.start_y + seg.end_y) / 2
        for ax, ay, others in ((seg.start_x, seg.start_y, start_touch),
                               (seg.end_x, seg.end_y, end_touch)):
            for other in others:
                if abs(other.start_x - ax) < 0.005 and abs(other.start_y - ay) < 0.005:
                    other.start_x, other.start_y = mid_x, mid_y
                if abs(other.end_x - ax) < 0.005 and abs(other.end_y - ay) < 0.005:
                    other.end_x, other.end_y = mid_x, mid_y
    cleaned_segments = kept_segments

    # Per-commit dead-end prune (issue #84): drop this route's own dead-end spurs
    # so the dead copper is not left on the board to block following routes. Only
    # the segments being added are prunable; the net's copper already on the board
    # anchors junctions/escapes but is not removed here (the final sweep handles
    # board-wide settle). collapse_appendices above now only fixes
    # self-intersections (#148); this unwinds dead-end spurs and chains via
    # prune_dead_end_segments.
    all_zones = getattr(pcb_data, 'zones', []) or []
    pruned_segments = []
    for net_id in net_ids:
        net_new = [s for s in cleaned_segments if s.net_id == net_id]
        if not net_new:
            continue
        anchor = [s for s in pcb_data.segments if s.net_id == net_id]
        net_vias = [v for v in new_vias if v.net_id == net_id]
        net_vias.extend([v for v in pcb_data.vias if v.net_id == net_id])
        net_pads = pcb_data.pads_by_net.get(net_id, [])
        net_zones = [z for z in all_zones if z.net_id == net_id]
        _zcv2 = None
        _zfa2 = None
        if net_zones:
            from check_connected import make_real_fill_validator
            _fvb2 = {}
            _zcv2 = make_real_fill_validator(pcb_data, net_id,
                                             shared_buckets=_fvb2)
            _zfa2 = make_model_fill_anchor(
                pcb_data, net_id,
                fallback=make_real_fill_validator(pcb_data, net_id,
                                                  margin=0.02,
                                                  shared_buckets=_fvb2))
        kept_net, _ = _safe_prune_net(net_id, net_new, net_vias, net_pads, net_zones,
                                      zone_credit_validator=_zcv2,
                                      fill_anchor_validator=_zfa2,
                                      anchor_segments=anchor, aggressive=False,
                                      pcb_data=pcb_data)
        pruned_segments.extend(kept_net)
    cleaned_segments = pruned_segments

    # A result's copper must appear on the board EXACTLY ONCE. This is the one
    # choke point every path uses to commit a result (initial route, retry,
    # swap, and rip_up_reroute's trace_event='restore'), and the restore/retry
    # paths hand back a saved result whose objects can still be on the board --
    # appending them again puts the SAME object in the list twice. That is
    # always a bug: the write model holds the object once, so the BOARD ledger
    # reports phantom board-only copper; obstacles get double-stamped (the
    # #208/#309 ref-count class); and gates treating pcb_data.segments as a
    # node set are defeated (#195). ulx3s shipped it -- FPDI_D0+ with a
    # tripled segment entry and GN27 with a tripled via -- alongside "Dropped 2
    # superseded rip-reroute result(s) from the write-list".
    # Identity, not geometry: two DISTINCT objects of equal geometry are two
    # real pieces of copper and both belong.
    _have_s = {id(s) for s in pcb_data.segments}
    for seg in cleaned_segments:
        if id(seg) in _have_s:
            continue
        _have_s.add(id(seg))
        pcb_data.segments.append(seg)
    _have_v = {id(v) for v in pcb_data.vias}
    for via in result['new_vias']:
        if id(via) in _have_v:
            continue
        _have_v.add(id(via))
        pcb_data.vias.append(via)
    # Update result so output file also gets cleaned segments
    result['new_segments'] = cleaned_segments

    _rt = getattr(pcb_data, '_route_trace', None)
    if _rt is not None:
        _record_copper_trace(_rt, pcb_data, cleaned_segments,
                             result.get('new_vias') or [], result, trace_event,
                             added=True)


def drop_phantom_copper(results, pcb_data: PCBData,
                        original_segment_ids=None,
                        original_via_ids=None) -> Tuple[int, int]:
    """Reconcile the write-list and the board in BOTH directions (issue #133 /
    #319 restructure).

    Direction 1 -- write-list entries not on the board ("phantoms"): a result's
    ``new_segments`` / ``new_vias`` hold the SAME objects that
    ``add_route_to_pcb_data`` appended to ``pcb_data``; ``remove_route_from_pcb_data``
    drops those objects when a net is ripped. But a result snapshot taken before a
    rip-reroute can keep referencing copper that was later ripped and not restored
    (e.g. a multipoint net's ``completed_result``, built before ``try_phase3_ripup``
    ripped that net's own main route out from under it, is still committed). The
    output is written from these results, so the phantom copper lands on the board --
    including a DIFFERENT-net via at a cell another net legitimately took while this
    net was ripped, an un-manufacturable drill-on-drill short (issue #133:
    EPHY_TX_N / EPHY_RX_P escape vias).

    Direction 2 -- board copper this run created that no result references
    ("orphans", only when ``original_segment_ids``/``original_via_ids`` identify
    the input-file copper): rip/reroute and superseded-result drops can leave a
    routed sliver in pcb_data whose result was discarded, so it will never be
    written. Passes and connectivity gates reading pcb_data would reason about
    copper the file won't have (the glasgow P1 phantom-success class; surfaced
    by the KICAD_BOARD_LEDGER audit as a board-only /DRAM_VDDQ sliver on
    sechzig). Remove it from pcb_data so board == write model.

    Membership is by object identity, so a re-cleaned or re-placed object (same
    position, different object) is never confused with the ripped one, and live
    copper is never dropped. Mutates results and pcb_data in place; returns
    ``(phantom_segments_dropped, phantom_vias_dropped)``.
    """
    board_segs = {id(s) for s in pcb_data.segments}
    board_vias = {id(v) for v in pcb_data.vias}
    phantom_segs = phantom_vias = 0
    for r in results:
        segs = r.get('new_segments')
        if segs:
            kept = [s for s in segs if id(s) in board_segs]
            phantom_segs += len(segs) - len(kept)
            r['new_segments'] = kept
        vias = r.get('new_vias')
        if vias:
            kept = [v for v in vias if id(v) in board_vias]
            phantom_vias += len(vias) - len(kept)
            r['new_vias'] = kept

    if original_segment_ids is not None:
        emitted = {id(s) for r in results for s in (r.get('new_segments') or [])}
        orphan = [s for s in pcb_data.segments
                  if id(s) not in original_segment_ids and id(s) not in emitted]
        if orphan:
            _oids = {id(s) for s in orphan}
            pcb_data.segments = [s for s in pcb_data.segments if id(s) not in _oids]
            print(f"Dropped {len(orphan)} orphan routed segment(s) from the board "
                  f"(rip/reroute copper no result references)")
    if original_via_ids is not None:
        emitted_v = {id(v) for r in results for v in (r.get('new_vias') or [])}
        orphan_v = [v for v in pcb_data.vias
                    if id(v) not in original_via_ids and id(v) not in emitted_v]
        if orphan_v:
            _ovids = {id(v) for v in orphan_v}
            pcb_data.vias = [v for v in pcb_data.vias if id(v) not in _ovids]
            print(f"Dropped {len(orphan_v)} orphan routed via(s) from the board")
    return phantom_segs, phantom_vias


def _seg_rip_sig(seg):
    p1 = (round(seg.start_x, POSITION_DECIMALS), round(seg.start_y, POSITION_DECIMALS))
    p2 = (round(seg.end_x, POSITION_DECIMALS), round(seg.end_y, POSITION_DECIMALS))
    if p1 > p2:
        p1, p2 = p2, p1
    return (p1, p2, seg.layer, seg.net_id)


def _via_rip_sig(via):
    return (round(via.x, POSITION_DECIMALS), round(via.y, POSITION_DECIMALS), via.net_id)


def _record_copper_trace(rt, pcb_data, segments, vias, result, event, added):
    """Feed one add/remove event to the route trace (#482). net_id/name are
    resolved from the result dict, else the first segment. Best-effort: any
    failure here must never disturb routing."""
    try:
        nid = result.get('net_id') if isinstance(result, dict) else None
        if nid is None and segments:
            nid = segments[0].net_id
        nm = ''
        nets = getattr(pcb_data, 'nets', None) or {}
        if nid in nets:
            nm = nets[nid].name
        if added:
            rt.record_add(segments, vias, net_id=nid, net_name=nm, event=event)
        else:
            rt.record_remove(segments, vias, net_id=nid, net_name=nm, event=event)
    except Exception:
        pass


def remove_route_from_pcb_data(pcb_data: PCBData, result: dict,
                               trace_event: str = 'rip') -> None:
    """Remove routed segments and vias from PCB data (for rip-up and reroute).

    Removal is by OBJECT IDENTITY: a result's ``new_segments``/``new_vias``
    hold the same objects ``add_route_to_pcb_data`` appended, and removing by
    geometry signature instead destroyed INPUT-file originals whenever a
    reroute retraced an existing span exactly (grid twins). Ripping such a net
    then severed its pre-existing copper for good -- the #134-refused restore
    never returned it, and the #220 stale strip mirrored the loss into the
    output (issue #389: neo6502 GPIO5's input branch, leaving its U7 island
    stranded behind a grazing partial reroute).

    For robustness against callers holding copies, any to-remove object NOT
    found on the board by identity falls back to a signature match -- bounded
    to ONE removal per requested object (never every twin) and scanned
    newest-first, so this-run copper is preferred over an input original.
    """
    # Copper epoch (rescue map cache): rips invalidate cached maps too.
    pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
    segments_to_remove = result.get('new_segments', [])
    vias_to_remove = result.get('new_vias', [])

    if not segments_to_remove and not vias_to_remove:
        return

    _rt = getattr(pcb_data, '_route_trace', None)
    if _rt is not None:
        _record_copper_trace(_rt, pcb_data, segments_to_remove, vias_to_remove,
                             result, trace_event, added=False)

    if segments_to_remove:
        remove_ids = {id(s) for s in segments_to_remove}
        found_ids = set()
        kept = []
        for seg in pcb_data.segments:
            if id(seg) in remove_ids:
                found_ids.add(id(seg))
            else:
                kept.append(seg)
        missing = [s for s in segments_to_remove if id(s) not in found_ids]
        if missing:
            want = {}
            for s in missing:
                sig = _seg_rip_sig(s)
                want[sig] = want.get(sig, 0) + 1
            kept_rev = []
            for seg in reversed(kept):
                sig = _seg_rip_sig(seg)
                # a look-alike never stands in for KiCad-locked copper (#1261)
                if want.get(sig, 0) > 0 and not _locked(seg):
                    want[sig] -= 1
                else:
                    kept_rev.append(seg)
            kept = kept_rev[::-1]
        pcb_data.segments = kept

    if vias_to_remove:
        remove_via_ids = {id(v) for v in vias_to_remove}
        found_via_ids = set()
        kept_vias = []
        for via in pcb_data.vias:
            if id(via) in remove_via_ids:
                found_via_ids.add(id(via))
            else:
                kept_vias.append(via)
        missing_vias = [v for v in vias_to_remove if id(v) not in found_via_ids]
        if missing_vias:
            want_v = {}
            for v in missing_vias:
                sig = _via_rip_sig(v)
                want_v[sig] = want_v.get(sig, 0) + 1
            kept_rev = []
            for via in reversed(kept_vias):
                sig = _via_rip_sig(via)
                if want_v.get(sig, 0) > 0 and not _locked(via):
                    want_v[sig] -= 1
                else:
                    kept_rev.append(via)
            kept_vias = kept_rev[::-1]
        pcb_data.vias = kept_vias


def remove_net_from_pcb_data(pcb_data: PCBData, net_id: int) -> Tuple[List[Segment], List[Via]]:
    """Remove all segments and vias for a net from pcb_data.

    This is a simpler alternative to remove_route_from_pcb_data() when you want
    to remove an entire net rather than specific segments/vias.

    Args:
        pcb_data: PCB data structure to modify
        net_id: Net ID to remove

    Returns:
        (removed_segments, removed_vias) - the removed elements for potential restoration
    """
    # Copper GRAPHICS (#337) are immutable input copper: the writer cannot
    # strip a gr_line from the file, so ripping them from pcb_data would break
    # board==file and a later restore would DUPLICATE them as (segment) copies.
    removed_segments = [s for s in pcb_data.segments
                        if s.net_id == net_id and not getattr(s, 'graphic', False)]
    removed_vias = [v for v in pcb_data.vias if v.net_id == net_id]

    pcb_data.segments = [s for s in pcb_data.segments
                         if s.net_id != net_id or getattr(s, 'graphic', False)]
    pcb_data.vias = [v for v in pcb_data.vias if v.net_id != net_id]

    return removed_segments, removed_vias


def restore_net_to_pcb_data(pcb_data: PCBData, segments: List[Segment], vias: List[Via]) -> None:
    """Restore previously removed segments and vias to pcb_data.

    Args:
        pcb_data: PCB data structure to modify
        segments: Segments to restore
        vias: Vias to restore
    """
    pcb_data.segments.extend(segments)
    pcb_data.vias.extend(vias)

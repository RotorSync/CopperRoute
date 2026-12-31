"""Net-filtered copper keep-outs: a region some nets may cross and others may not.

A KiCad rule area has no net dimension, so a design that says "only GND and the
four RF nets may run tracks or vias through this corridor" is drawn as a NAMED
rule area plus a custom rule in the board's .kicad_dru:

    (rule "corridor" (constraint disallow track via)
          (condition "A.intersectsArea('corridor') && !(A.NetName == 'GND' || ...)"))

The resolver (design_rules) cannot evaluate an area predicate, so it reported
such a rule as NOT honoured and the router laid the filtered nets straight
through the region; KiCad's DRC then reported `items_not_allowed`.

`derive_area_keepouts` reads those rules -- the board's own .kicad_dru is the
single source of truth (as for #498's layer clearances: no flag, no GUI
control) -- into regions: one per rule area a `disallow` rule names, carrying
the polygon, the layers, which items it forbids and the set of nets it BINDS.
It is called by design_rules.install_design_rules, which every routing engine
passes through, so both front-ends get it from the shared engine. The bound
nets come from the resolver's own evaluator (NetName, NetClass, Type, layer
predicates ...), separately for tracks and for vias; a rule it cannot model
completely stays reported as NOT honoured rather than half-applied.

A region is stamped into the obstacle map only while a net it binds routes:
`stamp()` wraps the single-ended and diff-pair route entries, adds the cells
(the same rasterisation and clearance band `add_rule_area_keepout_obstacles`
uses for a native keep-out) and removes exactly those cells on exit, so refcounts
balance and an exempt net routes through the region as if it were not there.
Existing copper is never touched: copper already inside the region is an ordinary
obstacle, and nothing rips it.

Coverage is the route entries that stamp: route_net_with_obstacles,
route_multipoint_main / _taps (and with them net_rescue, stub-swap and terminal
escalation, which call them -- a rescue window is a shallow copy that carries
the regions), and on the diff-pair side the pair route (its centreline map at
`centerline_config`, its connectors' base map plain), the hybrid coupled middle
and its legs (`stamping`). Copper laid by anything else -- the plane finalize's
taps and region joins, which have their own A*, and post-route passes such as
meanders -- does not see a region, so the run ends with `audit()` of the board
it ships: bound-net copper found inside a region is printed and reported as
JSON_SUMMARY / --json-out `net_keepouts`, never shipped silently. KiCad's DRC of
the rule stays the authority.
"""
from __future__ import annotations

import math

import contextlib
from itertools import combinations
from types import SimpleNamespace
from typing import Dict, FrozenSet, Iterable, List, Optional, Tuple

import numpy as np

#: `disallow` item tokens naming copper the router lays, by the kind it lays.
#: The router's vias are through vias; KiCad's other tokens (blind_via,
#: micro_via, buried_via, pad, zone, text, graphic, hole, footprint) name
#: nothing a routing step places, so they are left to KiCad's DRC.
_ROUTED_TOKENS = {'track': 'track', 'via': 'via', 'through_via': 'via'}

#: A condition naming more rule areas than this is not modelled: the union
#: check below walks every subset of them.
_MAX_AREAS = 6


class _NotAKeepout(Exception):
    """The rule cannot be honoured as a union of net-filtered regions."""


def _area_names(node, out: set) -> set:
    """Every rule-area name an areas=True condition AST mentions."""
    if isinstance(node, tuple) and node:
        if node[0] == 'area':
            out.add(node[3])
        else:
            for x in node[1:]:
                _area_names(x, out)
    return out


def _area_fns(node, out: set) -> set:
    """The area predicates (lower-cased) an areas=True AST uses."""
    if isinstance(node, tuple) and node:
        if node[0] == 'area':
            out.add(node[2])
        else:
            for x in node[1:]:
                _area_fns(x, out)
    return out


def _layer_dependent(node) -> bool:
    """Does the condition's answer depend on the copper layer?"""
    if not isinstance(node, tuple) or not node:
        return False
    if node[0] == 'L' or (node[0] == 'prop' and node[2] == 'layer'):
        return True
    if node[0] == 'call' and node[2] in ('onlayer', 'existsonlayer'):
        return True
    return any(_layer_dependent(x) for x in node[1:])


def _expand_layers(tokens, copper: List[str]) -> List[str]:
    """A rule area's layer tokens as board copper layers, in board order (no
    token = every layer; the composites the keep-out rasteriser expands)."""
    if not tokens:
        return list(copper)
    toks = set(tokens)
    return [l for l in copper
            if l in toks or '*.Cu' in toks
            or (l in ('F.Cu', 'B.Cu') and bool({'F&B.Cu', 'F&B'} & toks))]


def derive_area_keepouts(rules, pcb_data) -> List[dict]:
    """The net-filtered keep-outs the board's `disallow` rules on named rule
    areas define, as region dicts (the extract_keepouts shape plus `nets`,
    the frozenset of net names the region binds, and `rule`). Sets
    `rule.honoured` on each rule it honours, or a specific `rule.unsupported`
    reason on one it cannot, so the resolver's report says which.

    A rule is honoured when ALL of this holds; otherwise it stays NOT honoured
    (nothing of it is applied):
    - its only constraint is `disallow` and its condition parses with the
      area predicates (design_rules.parse_condition(areas=True));
    - it disallows `track`, `via` or `through_via` (other tokens alone: not
      copper the router lays);
    - for every net and item kind, the condition is false outside every
      named area (else it forbids the item everywhere -- not a keep-out),
      and the areas it names combine as a union (`a || b`, not `a && b`);
    - at least one area it names exists on the board (a name the board does
      not have is disclosed either way).
    `enclosedByArea` (KiCad: the item lies wholly inside) is read as
    `intersectsArea`, which keeps out more than KiCad requires; the report
    says so."""
    from dataclasses import replace
    from design_rules import Unsupported, _eval
    areas: Dict[str, List[dict]] = {}
    for ko in getattr(pcb_data.board_info, 'keepouts', None) or []:
        if ko.get('name'):
            areas.setdefault(ko['name'], []).append(ko)
    copper = list(getattr(pcb_data.board_info, 'copper_layers', None)
                  or rules.copper_layers or [])
    nets = {nid: n.name for nid, n in pcb_data.nets.items() if nid and n.name}
    regions: List[dict] = []
    for rule in rules.rules:
        ast = getattr(rule, 'area_condition', None)
        if ast is None:
            continue
        rule.honoured = None
        if set(rule.constraints) != {'disallow'}:
            continue          # keeps its condition reason: the rest is not modelled
        tokens = set(rule.constraints['disallow'].get('disallow', ()))
        kinds = sorted({_ROUTED_TOKENS[t] for t in tokens if t in _ROUTED_TOKENS})
        if not kinds:
            rule.unsupported = (f"disallow {', '.join(sorted(tokens)) or 'nothing'} on a "
                                f"rule area: nothing the router lays")
            continue
        names = sorted(_area_names(ast, set()))
        missing = [n for n in names if n not in areas]
        if len(names) > _MAX_AREAS:
            rule.unsupported = (f"condition names {len(names)} rule areas "
                                f"(more than {_MAX_AREAS} is not modelled)")
            continue
        if len(missing) == len(names):
            rule.unsupported = (f"names rule area(s) {', '.join(repr(n) for n in missing)}, "
                                f"which the board does not have")
            continue
        rule_layers = rule.layers_for(copper)
        rule_layers = list(copper) if rule_layers is None else rule_layers
        eval_layers = rule_layers if _layer_dependent(ast) else [None]
        subsets = [frozenset(c) for k in range(2, len(names) + 1)
                   for c in combinations(names, k)]
        area_fns = _area_fns(ast, set())
        bound: Dict[Tuple[str, str], Dict[str, set]] = {}
        bound_in: Dict[Tuple[Tuple[str, ...], str], Dict[str, set]] = {}
        try:
            for kind in kinds:
                facts = {'via_type': 'through'} if kind == 'via' else {}
                for nid, net in nets.items():
                    for layer in eval_layers:
                        item = rules.item_for_net(nid, kind, layer, **facts)

                        def ev(inside, item=item, layer=layer):
                            return bool(_eval(ast, replace(item, areas=inside), None, layer))

                        outside_forbidden = ev(frozenset())
                        single = {a: ev(frozenset([a])) for a in names}
                        if outside_forbidden:
                            # Keep-in containment rule: only !A.enclosedByArea(...) is true
                            # copper containment in KiCad (!A.intersectsArea allows a track to
                            # leave the area as long as one point touches it).
                            if 'enclosedbyarea' not in area_fns:
                                raise _NotAKeepout(f"forbids {kind}s of {net} outside every "
                                                   f"named area: not a keep-out")
                            allowed = tuple(sorted(a for a in names if not single[a]))
                            if not allowed:
                                raise _NotAKeepout(f"forbids {kind}s of {net} outside every "
                                                   f"named area: not a keep-out")
                            missing_allowed = [a for a in allowed if a not in areas]
                            if missing_allowed:
                                raise _NotAKeepout(
                                    f"contains {kind}s of {net} within missing rule area(s) "
                                    f"{', '.join(repr(a) for a in missing_allowed)}")
                            allowed_set = set(allowed)
                            for s in subsets:
                                if ev(s) != (not any(a in allowed_set for a in s)):
                                    raise _NotAKeepout(
                                        f"combines rule areas {', '.join(sorted(s))} other "
                                        f"than as a union: not modelled")
                            bound_in.setdefault((allowed, kind), {}).setdefault(net, set()).update(
                                rule_layers if layer is None else [layer])
                        else:
                            for s in subsets:
                                if ev(s) != any(single[a] for a in s):
                                    raise _NotAKeepout(
                                        f"combines rule areas {', '.join(sorted(s))} other "
                                        f"than as a union: not modelled")
                            for a, hit in single.items():
                                if hit and a in areas:
                                    bound.setdefault((a, kind), {}).setdefault(net, set()).update(
                                        rule_layers if layer is None else [layer])
        except _NotAKeepout as e:
            rule.unsupported = str(e)
            continue
        except Unsupported as e:
            rule.unsupported = f"condition: {e}"
            continue
        # One region per (area polygon, bound nets, layers), tracks and vias
        # merged where they bind the same nets on the same layers.
        groups: Dict[Tuple[str, FrozenSet[str], FrozenSet[str]], set] = {}
        for (a, kind), by_net in bound.items():
            by_layers: Dict[FrozenSet[str], set] = {}
            for net, lays in by_net.items():
                by_layers.setdefault(frozenset(lays), set()).add(net)
            for lays, nset in by_layers.items():
                groups.setdefault((a, frozenset(nset), lays), set()).add(kind)
        kept_out: set = set()
        for (a, nset, lays), ks in sorted(groups.items(), key=lambda g: (g[0][0], sorted(g[0][1]))):
            for ko in areas[a]:
                layers = [l for l in _expand_layers(ko.get('layers'), copper) if l in lays]
                if not layers:
                    continue
                kept_out |= nset
                regions.append({
                    'name': a, 'rule': rule.name,
                    'polygon': ko['polygon'], 'holes': list(ko.get('holes') or []),
                    'layers': set(layers),
                    'tracks_allowed': 'track' not in ks, 'vias_allowed': 'via' not in ks,
                    'nets': nset, 'keep_in': False})
        # Keep-in regions: copper of bound nets must stay enclosed within the union
        # of the allowed rule area polygons on the matching layers.
        groups_in: Dict[Tuple[Tuple[str, ...], FrozenSet[str], FrozenSet[str]], set] = {}
        for (allowed, kind), by_net in bound_in.items():
            by_layers_in: Dict[FrozenSet[str], set] = {}
            for net, lays in by_net.items():
                by_layers_in.setdefault(frozenset(lays), set()).add(net)
            for lays, nset in by_layers_in.items():
                groups_in.setdefault((allowed, frozenset(nset), lays), set()).add(kind)
        kept_in: set = set()
        for (allowed, nset, lays), ks in sorted(groups_in.items(), key=lambda g: (g[0][0], sorted(g[0][1]))):
            layer_polys: Dict[str, List[Tuple[list, list]]] = {}
            for a in allowed:
                for ko in areas[a]:
                    for l in _expand_layers(ko.get('layers'), copper):
                        if l in lays:
                            layer_polys.setdefault(l, []).append(
                                (ko['polygon'], list(ko.get('holes') or [])))
            if not layer_polys:
                continue
            by_pset: Dict[Tuple, set] = {}
            for l, plist in layer_polys.items():
                pkey = tuple((tuple(tuple(p) for p in poly),
                              tuple(tuple(tuple(p) for p in h) for h in hs))
                             for poly, hs in plist)
                by_pset.setdefault(pkey, set()).add(l)
            kept_in |= nset
            for _pkey, lset in by_pset.items():
                plist = layer_polys[next(iter(lset))]
                first_poly, first_holes = plist[0]
                regions.append({
                    'name': '+'.join(allowed), 'rule': rule.name,
                    'polygon': first_poly, 'holes': list(first_holes),
                    'polygons': plist,
                    'layers': set(lset),
                    'tracks_allowed': 'track' not in ks, 'vias_allowed': 'via' not in ks,
                    'nets': nset, 'keep_in': True})
        present = [n for n in names if n in areas]
        if kept_in and not kept_out:
            what = (f"honoured as a net-filtered keep-in: {len(kept_in)} of {len(nets)} "
                    f"net(s) contained within {', '.join(repr(n) for n in present)} "
                    f"({', '.join(k + 's' for k in kinds)})")
        elif kept_in and kept_out:
            what = (f"honoured as net-filtered keep-out/keep-in: {len(kept_out)} kept out, "
                    f"{len(kept_in)} contained in {', '.join(repr(n) for n in present)} "
                    f"({', '.join(k + 's' for k in kinds)})")
        else:
            what = (f"honoured as a net-filtered keep-out: {len(kept_out)} of {len(nets)} "
                    f"net(s) kept out of {', '.join(repr(n) for n in present)} "
                    f"({', '.join(k + 's' for k in kinds)})")
        if missing:
            what += (f"; names rule area(s) {', '.join(repr(n) for n in missing)}, "
                     f"which the board does not have")
        if 'enclosedbyarea' in area_fns and not (kept_in and not kept_out):
            what += "; enclosedByArea read as intersectsArea (keeps out more)"
        rule.honoured = what
    return regions


def binds(ko: dict, net_name: str) -> bool:
    """True when keep-out `ko` forbids its items to net `net_name`."""
    return net_name in ko.get('nets', ())


def attach(pcb_data, keepouts: Optional[List[dict]]) -> None:
    """Record the run's net-filtered keep-outs on `pcb_data`. None or [] CLEARS
    any a previous run attached: the GUI hands every run the same long-lived
    PCBData, so a run on a board whose rule was removed (or a tab whose run
    reads no rule) must not keep stamping the previous run's regions."""
    pcb_data._net_keepouts_gen = int(getattr(pcb_data, '_net_keepouts_gen', 0) or 0) + 1
    if not keepouts:
        pcb_data.__dict__.pop('_net_keepouts', None)
        pcb_data.__dict__.pop('_net_keepout_cells', None)
        pcb_data.__dict__.pop('_net_keepout_spans', None)
        pcb_data.__dict__.pop('_net_keepout_bboxes', None)
        return
    pcb_data._net_keepouts = list(keepouts)
    pcb_data._net_keepout_cells = {}
    pcb_data._net_keepout_spans = {}
    pcb_data._net_keepout_bboxes = {}


class _Recorder:
    """Captures what add_rule_area_keepout_obstacles would stamp, so the keep-out
    rasterisation stays single-sourced."""

    def __init__(self):
        self.cells: List[np.ndarray] = []
        self.vias: List[np.ndarray] = []

    def add_blocked_cells_batch(self, arr):
        """Record (N, 3) track cells."""
        self.cells.append(np.asarray(arr, dtype=np.int32))

    def add_blocked_vias_batch(self, arr):
        """Record (N, 2) via cells."""
        self.vias.append(np.asarray(arr, dtype=np.int32))


class _SpanRecorder:
    """Captures vertical spans directly from add_rule_area_keepout_obstacles via
    the Rust exact scanline polygon stamper and 2D-mask span converter, avoiding
    million-point intermediate cell arrays and sorting on 0.025mm rescue grids."""

    def __init__(self, kp_spans_fn, m2s_fn, cc2s_fn, merge_fn, ki_spans_fn=None):
        self._kp_spans = kp_spans_fn
        self._ki_spans = ki_spans_fn
        self._m2s = m2s_fn
        self._cc2s = cc2s_fn
        self._merge = merge_fn
        self.cell_spans: List[np.ndarray] = []
        self.via_spans: List[np.ndarray] = []
        if ki_spans_fn is not None:
            self.stamp_keepin_polygon = self._stamp_keepin_polygon

    def stamp_keepout_polygon(
        self, outer_poly, holes, track_clear, via_clear,
        grid_step, tie_eps, layer_idxs, block_tracks, block_vias, clip=None,
    ):
        cs, vs = self._kp_spans(
            outer_poly, holes, track_clear, via_clear, grid_step, tie_eps,
            [int(li) for li in layer_idxs], bool(block_tracks), bool(block_vias), clip,
        )
        if len(cs):
            self.cell_spans.append(cs)
        if len(vs):
            self.via_spans.append(vs)

    def _stamp_keepin_polygon(
        self, polys_with_holes, in_track_clear, in_via_clear, wall,
        grid_step, tie_eps, layer_idxs, block_tracks, block_vias, clip=None,
    ):
        cs, vs = self._ki_spans(
            polys_with_holes, in_track_clear, in_via_clear, wall, grid_step, tie_eps,
            [int(li) for li in layer_idxs], bool(block_tracks), bool(block_vias), clip,
        )
        if len(cs):
            self.cell_spans.append(cs)
        if len(vs):
            self.via_spans.append(vs)

    def add_blocked_2d_mask(self, mask2d, gx0, gy0, layer_idxs, is_via=False):
        m = np.ascontiguousarray(mask2d, dtype=bool)
        if is_via:
            vs = self._m2s(m, int(gx0), int(gy0), -1, 0)
            if len(vs):
                self.via_spans.append(vs)
        else:
            for li in layer_idxs:
                cs = self._m2s(m, int(gx0), int(gy0), int(li), 0)
                if len(cs):
                    self.cell_spans.append(cs)

    def add_blocked_cells_batch(self, arr):
        a = np.asarray(arr, dtype=np.int32)
        if len(a):
            self.cell_spans.append(self._cc2s([a], 3))

    def add_blocked_vias_batch(self, arr):
        a = np.asarray(arr, dtype=np.int32)
        if len(a):
            self.via_spans.append(self._cc2s([a], 2))

    def finish(self):
        if not self.cell_spans:
            c_out = np.empty((0, 4), dtype=np.int32)
        elif len(self.cell_spans) == 1:
            c_out = self.cell_spans[0]
        else:
            c_out = self._merge(self.cell_spans, 4)
        if not self.via_spans:
            v_out = np.empty((0, 3), dtype=np.int32)
        elif len(self.via_spans) == 1:
            v_out = self.via_spans[0]
        else:
            v_out = self._merge(self.via_spans, 3)
        return c_out, v_out


def _ko_geom_sig(ko):
    poly = ko.get('polygon') or ()
    holes = ko.get('holes') or ()
    polys = ko.get('polygons') or ()
    return (
        tuple((float(pt[0]), float(pt[1])) for pt in poly),
        tuple(tuple((float(pt[0]), float(pt[1])) for pt in h) for h in holes),
        tuple(
            (tuple((float(pt[0]), float(pt[1])) for pt in p),
             tuple(tuple((float(pt[0]), float(pt[1])) for pt in h) for h in (hs or ())))
            for p, hs in polys
        ),
        ko.get('clearance'),
        ko.get('tracks_allowed'),
        ko.get('vias_allowed'),
        ko.get('keep_in'),
        tuple(sorted(ko.get('layers'))) if isinstance(ko.get('layers'), set) else ko.get('layers'),
    )


def _ko_bbox(pcb_data, ko) -> Tuple[float, float, float, float]:
    """Cached polygon bbox stored on `pcb_data` (never mutates shared keepout dicts),
    pinned by object identity and validated against current polygon vertices."""
    bmap = pcb_data.__dict__.setdefault('_net_keepout_bboxes', {})
    kid = id(ko)
    poly = ko.get('polygon') or ()
    psig = tuple((float(pt[0]), float(pt[1])) for pt in poly)
    ent = bmap.get(kid)
    if ent is not None and ent[0] is ko and ent[1] == psig:
        return ent[2]
    xs = [pt[0] for pt in poly]
    ys = [pt[1] for pt in poly]
    bb = (min(xs), min(ys), max(xs), max(ys))
    bmap[kid] = (ko, psig, bb)
    return bb


def _binding(pcb_data, net_ids: Iterable[int]) -> Tuple[int, ...]:
    """Indices of the keep-outs that bind any of `net_ids`."""
    kos = getattr(pcb_data, '_net_keepouts', None) or []
    names = [getattr(pcb_data.nets.get(nid), 'name', '') for nid in set(net_ids) if nid]
    return tuple(i for i, ko in enumerate(kos)
                 if any(n and binds(ko, n) for n in names))


def _stamper(pcb_data, idx: Tuple[int, ...]):
    """`stamp(map, config)` that rasterises keep-outs `idx` into `map` with
    the native keep-out pass, so the rasterisation stays single-sourced."""
    from obstacle_map import add_rule_area_keepout_obstacles
    kos = pcb_data._net_keepouts
    shim = SimpleNamespace(board_info=SimpleNamespace(
        keepouts=[kos[i] for i in idx],
        board_bounds=getattr(pcb_data.board_info, 'board_bounds', None)))
    return lambda sink, cfg: add_rule_area_keepout_obstacles(sink, shim, cfg)


def _clip_encloses(outer, inner) -> bool:
    if outer is None:
        return True
    if inner is None:
        return False
    return (outer[0] <= inner[0] and outer[1] <= inner[1]
            and outer[2] >= inner[2] and outer[3] >= inner[3])


def _slice_cells_to_clip(cells: np.ndarray, vias: np.ndarray, clip, step: float):
    from routing_config import GridCoord
    coord = GridCoord(step)
    gx_lo, gy_lo = coord.to_grid(clip[0], clip[1])
    gx_hi, gy_hi = coord.to_grid(clip[2], clip[3])
    if len(cells):
        m = ((cells[:, 0] >= gx_lo) & (cells[:, 0] <= gx_hi)
             & (cells[:, 1] >= gy_lo) & (cells[:, 1] <= gy_hi))
        c_out = np.ascontiguousarray(cells[m])
    else:
        c_out = cells
    if len(vias):
        mv = ((vias[:, 0] >= gx_lo) & (vias[:, 0] <= gx_hi)
              & (vias[:, 1] >= gy_lo) & (vias[:, 1] <= gy_hi))
        v_out = np.ascontiguousarray(vias[mv])
    else:
        v_out = vias
    return c_out, v_out


def _slice_spans_to_clip(c_spans: np.ndarray, v_spans: np.ndarray, clip, step: float):
    from routing_config import GridCoord
    coord = GridCoord(step)
    gx_lo, gy_lo = coord.to_grid(clip[0], clip[1])
    gx_hi, gy_hi = coord.to_grid(clip[2], clip[3])
    if len(c_spans):
        mx = (c_spans[:, 0] >= gx_lo) & (c_spans[:, 0] <= gx_hi)
        sub = c_spans[mx]
        if len(sub):
            lo = np.maximum(sub[:, 1], gy_lo)
            hi = np.minimum(sub[:, 2], gy_hi)
            ok = lo <= hi
            if ok.any():
                c_out = sub[ok].copy()
                c_out[:, 1] = lo[ok]
                c_out[:, 2] = hi[ok]
            else:
                c_out = np.empty((0, 4), dtype=np.int32)
        else:
            c_out = np.empty((0, 4), dtype=np.int32)
    else:
        c_out = c_spans
    if len(v_spans):
        mx = (v_spans[:, 0] >= gx_lo) & (v_spans[:, 0] <= gx_hi)
        sub = v_spans[mx]
        if len(sub):
            lo = np.maximum(sub[:, 1], gy_lo)
            hi = np.minimum(sub[:, 2], gy_hi)
            ok = lo <= hi
            if ok.any():
                v_out = sub[ok].copy()
                v_out[:, 1] = lo[ok]
                v_out[:, 2] = hi[ok]
            else:
                v_out = np.empty((0, 3), dtype=np.int32)
        else:
            v_out = np.empty((0, 3), dtype=np.int32)
    else:
        v_out = v_spans
    return c_out, v_out


def _to_vertical_spans(cells: np.ndarray, vias: np.ndarray):
    try:
        from grid_router import cells_to_vertical_spans_rs as _c2s
    except Exception:
        _c2s = None
    if _c2s is None:
        return None, None
    c_sp = _c2s(np.ascontiguousarray(cells, dtype=np.int32)) if len(cells) else np.empty((0, 4), dtype=np.int32)
    v_sp = _c2s(np.ascontiguousarray(vias, dtype=np.int32)) if len(vias) else np.empty((0, 3), dtype=np.int32)
    return c_sp, v_sp


def _has_keep_in(pcb_data, idx: Tuple[int, ...]) -> bool:
    kos = getattr(pcb_data, '_net_keepouts', None) or ()
    return any(kos[ki].get('keep_in') for ki in idx if 0 <= ki < len(kos))


def _keep_in_slice_safe(pcb_data, idx: Tuple[int, ...], config, parent_clip, clip) -> bool:
    """Return True iff slicing cached spans for `parent_clip` down to `clip` is
    bit-exact for every keep-in keepout in `idx`.

    For a keep-in keepout, `compute_keepin_polygon_spans` / `add_rule_area_keepout_obstacles`
    only differs from slicing a wider cached result when `clip` is completely
    disjoint from the keep-in's wall-expanded union bbox (triggering the full-clip
    block branch) while `parent_clip` overlapped it (normal wall-band branch).
    """
    import math as _math
    kos = getattr(pcb_data, '_net_keepouts', None) or ()
    step = float(config.grid_step)
    if not (_math.isfinite(step) and step > 0.0):
        return False
    in_track_clear = float(config.track_width) / 2.0 + 0.5 * step
    in_via_clear = float(config.via_size) / 2.0
    wall = max(in_track_clear, in_via_clear) + max(0.8, 6.0 * step)
    if not _math.isfinite(wall):
        return False
    try:
        cx0, cy0, cx1, cy1 = (float(clip[0]), float(clip[1]), float(clip[2]), float(clip[3]))
    except (TypeError, ValueError, IndexError):
        return False
    if not (_math.isfinite(cx0) and _math.isfinite(cy0) and _math.isfinite(cx1) and _math.isfinite(cy1)):
        return False
    p_clip = None
    if parent_clip is not None:
        try:
            p_clip = (float(parent_clip[0]), float(parent_clip[1]),
                      float(parent_clip[2]), float(parent_clip[3]))
        except (TypeError, ValueError, IndexError):
            return False
        if not all(_math.isfinite(v) for v in p_clip):
            return False
    for ki in idx:
        if not (0 <= ki < len(kos)):
            continue
        ko = kos[ki]
        if not ko.get('keep_in'):
            continue
        poly = ko.get('polygon') or ()
        if len(poly) < 3:
            continue
        block_tracks = not ko.get('tracks_allowed', True)
        block_vias = not ko.get('vias_allowed', True)
        if not (block_tracks or block_vias):
            continue
        poly_list = ko.get('polygons') or [(poly, ko.get('holes') or ())]
        all_min_x = float('inf')
        all_min_y = float('inf')
        all_max_x = float('-inf')
        all_max_y = float('-inf')
        has_pts = False
        for p, _ in poly_list:
            if len(p) < 3:
                continue
            for pt in p:
                try:
                    px = float(pt[0])
                    py = float(pt[1])
                except (TypeError, ValueError, IndexError):
                    return False
                if not (_math.isfinite(px) and _math.isfinite(py)):
                    return False
                if px < all_min_x: all_min_x = px
                if px > all_max_x: all_max_x = px
                if py < all_min_y: all_min_y = py
                if py > all_max_y: all_max_y = py
                has_pts = True
        if not has_pts:
            continue
        ki_ux0 = (all_min_x - wall) - step
        ki_uy0 = (all_min_y - wall) - step
        ki_ux1 = (all_max_x + wall) + step
        ki_uy1 = (all_max_y + wall) + step
        c_disjoint = (
            max(ki_ux0, cx0) > min(ki_ux1, cx1)
            or max(ki_uy0, cy0) > min(ki_uy1, cy1)
        )
        if c_disjoint:
            if p_clip is None:
                return False
            p_disjoint = (
                max(ki_ux0, p_clip[0]) > min(ki_ux1, p_clip[2])
                or max(ki_uy0, p_clip[1]) > min(ki_uy1, p_clip[3])
            )
            if not p_disjoint:
                return False
    return True


def _cells_for(pcb_data, idx: Tuple[int, ...], config) -> Tuple[np.ndarray, np.ndarray]:
    """(track cells (N, 3), via cells (M, 2)) keep-outs `idx` stamp at the
    run's geometry. Cached per (binding set, geometry, clip) on pcb_data.

    The clip (board_bounds) is part of the key because the rasteriser clips
    to it and a rescue window (plane_pad_tap.make_local_window) is a SHALLOW
    copy that shares this cache dict with the whole board: keyed on geometry
    alone, a window's clipped cells would be handed to a whole-board route
    at the same geometry, which would then see only part of the region."""
    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    _kos_ref = getattr(pcb_data, '_net_keepouts', None) or ()
    _geom_sig = tuple(_ko_geom_sig(_kos_ref[ki]) for ki in idx if 0 <= ki < len(_kos_ref))
    base_key = (idx, _geom_sig, config.grid_step, config.track_width, config.clearance,
                config.via_size, config.via_drill, tuple(config.layers))
    key = base_key + (clip,)
    cache: Dict = pcb_data.__dict__.setdefault('_net_keepout_cells', {})
    if key not in cache:
        # Sub-window fast path: if a wider clip for the exact same (idx, geometry)
        # is already cached on pcb_data, slice directly instead of re-rasterizing.
        has_ki = _has_keep_in(pcb_data, idx)
        if clip is not None and not has_ki:
            # Check own cache first, then parent board's read-only cache (make_local_window)
            _parent_nk = getattr(pcb_data, '_parent_pcb_data', None)
            _search_caches = [cache]
            if (_parent_nk is not None
                    and getattr(_parent_nk, '_net_keepouts', None) is getattr(pcb_data, '_net_keepouts', None)):
                _pc = _parent_nk.__dict__.get('_net_keepout_cells')
                if _pc:
                    _search_caches.append(_pc)
            for _sc in _search_caches:
                for k_ex, val_ex in _sc.items():
                    if k_ex[:-1] == base_key and _clip_encloses(k_ex[-1], clip):
                        c_sl, v_sl = _slice_cells_to_clip(val_ex[0], val_ex[1], clip, config.grid_step)
                        if len(cache) > 128:
                            for kd in [kd for kd in list(cache.keys()) if kd[-1] is not None and not _clip_encloses(kd[-1], clip)]:
                                cache.pop(kd, None)
                                if len(cache) <= 96:
                                    break
                        cache[key] = (c_sl, v_sl)
                        return c_sl, v_sl
        # Bbox-prefilter keepouts against `clip` before rasterizing: most local
        # rescue windows do not intersect distant guard keep-out polygons at all.
        if clip is not None and not has_ki:
            kos_all = pcb_data._net_keepouts
            max_m = max(config.clearance, 0.0) + max(config.track_width, config.via_size) * 0.5 + config.grid_step
            cx0, cy0, cx1, cy1 = clip
            active_idx = []
            for ki in idx:
                ko = kos_all[ki]
                poly = ko.get('polygon') or ()
                if len(poly) < 3:
                    continue
                ko_ov = ko.get('clearance')
                km = (max(float(ko_ov), 0.0) + max(config.track_width, config.via_size) * 0.5 + config.grid_step) if ko_ov is not None else max_m
                bb = _ko_bbox(pcb_data, ko)
                if bb[2] + km >= cx0 and bb[0] - km <= cx1 and bb[3] + km >= cy0 and bb[1] - km <= cy1:
                    active_idx.append(ki)
            if not active_idx:
                empty_res = (np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32))
                if len(cache) < 256:
                    cache[key] = empty_res
                return empty_res
            eff_idx = tuple(active_idx)
        else:
            eff_idx = idx
        rec = _Recorder()
        _stamper(pcb_data, eff_idx)(rec, config)
        try:
            from grid_router import concat_dedup_i32_rows_rs as _dedup_rs
        except Exception:
            _dedup_rs = None
        if _dedup_rs is not None:
            cells = _dedup_rs(rec.cells, 3) if rec.cells else np.empty((0, 3), dtype=np.int32)
            vias = _dedup_rs(rec.vias, 2) if rec.vias else np.empty((0, 2), dtype=np.int32)
        else:
            cells = (np.unique(np.vstack(rec.cells), axis=0) if rec.cells
                     else np.empty((0, 3), dtype=np.int32))
            vias = (np.unique(np.vstack(rec.vias), axis=0) if rec.vias
                    else np.empty((0, 2), dtype=np.int32))
        cache[key] = (cells, vias)
    return cache[key]


def _spans_for(pcb_data, idx: Tuple[int, ...], config):
    """Return cached (cell_spans (M, 4), via_spans (K, 3)) vertical spans for
    keep-outs `idx`, slicing from a wider cached span entry when `clip` is a
    local rescue sub-window."""
    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    _kos_ref = getattr(pcb_data, '_net_keepouts', None) or ()
    _geom_sig = tuple(_ko_geom_sig(_kos_ref[ki]) for ki in idx if 0 <= ki < len(_kos_ref))
    base_key = (idx, _geom_sig, config.grid_step, config.track_width, config.clearance,
                config.via_size, config.via_drill, tuple(config.layers))
    key = base_key + (clip,)
    scache: Dict = pcb_data.__dict__.setdefault('_net_keepout_spans', {})
    hit = scache.get(key)
    if hit is not None:
        return hit
    has_ki = _has_keep_in(pcb_data, idx)
    if clip is not None:
        _parent_nk = getattr(pcb_data, '_parent_pcb_data', None)
        _search_scaches = [scache]
        if (_parent_nk is not None
                and getattr(_parent_nk, '_net_keepouts', None) is getattr(pcb_data, '_net_keepouts', None)):
            _psc = _parent_nk.__dict__.get('_net_keepout_spans')
            if _psc:
                _search_scaches.append(_psc)
        for _ssc in _search_scaches:
            for k_ex, val_ex in _ssc.items():
                if (k_ex[:-1] == base_key
                        and _clip_encloses(k_ex[-1], clip)
                        and (not has_ki or _keep_in_slice_safe(pcb_data, idx, config, k_ex[-1], clip))):
                    if val_ex[0] is not None:
                        res = _slice_spans_to_clip(val_ex[0], val_ex[1], clip, config.grid_step)
                        if len(scache) > 128:
                            for kd in [kd for kd in list(scache.keys()) if kd[-1] is not None and not _clip_encloses(kd[-1], clip)]:
                                scache.pop(kd, None)
                                if len(scache) <= 96:
                                    break
                        scache[key] = res
                        return res
    try:
        from grid_router import (
            concat_cells_to_vertical_spans_rs as _cc2s,
            keepout_polygon_vertical_spans_rs as _kp2s,
            keepin_polygon_vertical_spans_rs as _ki2s,
            mask2d_to_vertical_spans_rs as _m2s,
            merge_vertical_spans_rs as _mvs,
        )
    except Exception:
        _kp2s = None
        _ki2s = None
        _m2s = None
        _mvs = None
        try:
            from grid_router import concat_cells_to_vertical_spans_rs as _cc2s
        except Exception:
            _cc2s = None
    if _cc2s is not None:
        if clip is not None and not has_ki:
            kos_all = pcb_data._net_keepouts
            max_m = max(config.clearance, 0.0) + max(config.track_width, config.via_size) * 0.5 + config.grid_step
            cx0, cy0, cx1, cy1 = clip
            active_idx = []
            for ki in idx:
                ko = kos_all[ki]
                poly = ko.get('polygon') or ()
                if len(poly) < 3:
                    continue
                ko_ov = ko.get('clearance')
                km = (max(float(ko_ov), 0.0) + max(config.track_width, config.via_size) * 0.5 + config.grid_step) if ko_ov is not None else max_m
                bb = _ko_bbox(pcb_data, ko)
                if bb[2] + km >= cx0 and bb[0] - km <= cx1 and bb[3] + km >= cy0 and bb[1] - km <= cy1:
                    active_idx.append(ki)
            if not active_idx:
                res = (np.empty((0, 4), dtype=np.int32), np.empty((0, 3), dtype=np.int32))
                if len(scache) < 256:
                    scache[key] = res
                return res
            eff_idx = tuple(active_idx)
        else:
            eff_idx = idx
        if _kp2s is not None and _m2s is not None and _mvs is not None:
            srec = _SpanRecorder(_kp2s, _m2s, _cc2s, _mvs, ki_spans_fn=_ki2s)
            _stamper(pcb_data, eff_idx)(srec, config)
            res = srec.finish()
        else:
            rec = _Recorder()
            _stamper(pcb_data, eff_idx)(rec, config)
            c_sp = _cc2s(rec.cells, 3) if rec.cells else np.empty((0, 4), dtype=np.int32)
            v_sp = _cc2s(rec.vias, 2) if rec.vias else np.empty((0, 3), dtype=np.int32)
            res = (c_sp, v_sp)
        if len(scache) > 128 and clip is not None:
            for kd in [kd for kd in list(scache.keys()) if kd[-1] is not None and not _clip_encloses(kd[-1], clip)]:
                scache.pop(kd, None)
                if len(scache) <= 96:
                    break
        scache[key] = res
        return res
    cells, vias = _cells_for(pcb_data, idx, config)
    res = _to_vertical_spans(cells, vias)
    scache[key] = res
    return res


@contextlib.contextmanager
def stamp(obstacles, pcb_data, net_ids: Iterable[int], config):
    """Temporarily block the net-filtered keep-outs (and pairwise isolation
    moats) binding any of `net_ids` on `obstacles`, then remove them on exit.

    Ref-counted, so a cell that is also blocked by a pad or another route
    stays blocked after exit. Every non-zero rung is stamped at its own via
    diameter (parity with add_rule_area_keepout_obstacles on the static map).
    """
    has_pw = bool(getattr(pcb_data, '_pairwise_clearances', None))
    if obstacles is None or (not getattr(pcb_data, '_net_keepouts', None) and not has_pw):
        yield
        return
    idx = _binding(pcb_data, net_ids) if getattr(pcb_data, '_net_keepouts', None) else ()
    if not idx:
        if has_pw:
            from pairwise_clearances import stamp as _pw_stamp
            with _pw_stamp(obstacles, pcb_data, net_ids, config):
                yield
        else:
            yield
        return

    from obstacle_map import _rung_small_armed, _stamp_rungs_at_own_via
    small = _rung_small_armed() and hasattr(obstacles, 'add_blocked_vias_small_batch')

    use_spans = (
        hasattr(obstacles, 'add_blocked_cell_spans_batch')
        and hasattr(obstacles, 'remove_blocked_cell_spans_batch')
        and hasattr(obstacles, 'add_blocked_via_spans_batch')
        and hasattr(obstacles, 'remove_blocked_via_spans_batch')
        and (not small or (
            hasattr(obstacles, 'add_blocked_via_spans_rung_batch')
            and hasattr(obstacles, 'remove_blocked_via_spans_rung_batch')
        ))
    )
    c_spans = v_spans = None
    if use_spans:
        c_spans, v_spans = _spans_for(pcb_data, idx, config)
        if c_spans is None:
            use_spans = False

    if use_spans:
        if len(c_spans):
            obstacles.add_blocked_cell_spans_batch(c_spans)
        if len(v_spans):
            obstacles.add_blocked_via_spans_batch(v_spans)
            if small:
                obstacles.add_blocked_via_spans_rung_batch(1, v_spans)
    else:
        cells, vias = _cells_for(pcb_data, idx, config)
        if len(cells):
            obstacles.add_blocked_cells_batch(cells)
        if len(vias):
            obstacles.add_blocked_vias_batch(vias)
            if small:
                obstacles.add_blocked_vias_small_batch(vias)
    has_vias = (len(v_spans) > 0) if use_spans else (len(vias) > 0)
    rungs = bool(has_vias and hasattr(obstacles, 'rung_count'))
    if rungs:
        _stamp_rungs_at_own_via(obstacles, config, _stamper(pcb_data, idx))
    try:
        if has_pw:
            from pairwise_clearances import stamp as _pw_stamp
            with _pw_stamp(obstacles, pcb_data, net_ids, config):
                yield
        else:
            yield
    finally:
        if use_spans:
            if len(c_spans):
                obstacles.remove_blocked_cell_spans_batch(c_spans)
            if len(v_spans):
                obstacles.remove_blocked_via_spans_batch(v_spans)
                if small:
                    obstacles.remove_blocked_via_spans_rung_batch(1, v_spans)
        else:
            if len(cells):
                obstacles.remove_blocked_cells_batch(cells)
            if len(vias):
                obstacles.remove_blocked_vias_batch(vias)
                if small:
                    obstacles.remove_blocked_vias_small_batch(vias)
        if rungs:
            _stamp_rungs_at_own_via(obstacles, config, _stamper(pcb_data, idx),
                                    remove=True)


def centerline_config(config):
    """The geometry a diff-pair CENTRELINE map is stamped at. The members run
    (track_width + diff_pair_gap) / 2 either side of the centreline, so the
    band a region keeps the centreline out of grows by that offset -- the
    extra clearance route_diff builds every other obstacle of that map with.
    Stamped at the plain run geometry, a member could come up to
    (track_width + diff_pair_gap) / 2 - clearance INTO the region
    (lvds_converter_dualclk /CLK+: its copper over the edge by 0.5 um)."""
    from dataclasses import replace
    extra = (config.track_width + config.diff_pair_gap) / 2
    return replace(config, clearance=config.clearance + extra)


def stamping(net_ids_of, maps_of, centerline: bool = False):
    """Decorator for a route function that reaches the A* on its own maps:
    for the duration of each call, stamp the keep-outs binding
    ``net_ids_of(args)`` into every distinct map ``maps_of(args)`` names
    (``args`` = the call's bound arguments by parameter name; the function
    takes ``pcb_data`` and ``config``), at the centreline geometry
    (`centerline_config`) when the function lays a diff pair's centreline.
    Inert, beyond one getattr, on a board with no net-filtered keep-out.

    The body is called through ``__wrapped__`` at call time, so a test can
    swap in a probe and see what the A* would see."""
    def deco(fn):
        import functools
        import inspect
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def run(*args, **kwargs):
            pcb_data = args[0] if args else kwargs.get('pcb_data')
            if not (getattr(pcb_data, '_net_keepouts', None)
                    or getattr(pcb_data, '_pairwise_clearances', None)):
                return run.__wrapped__(*args, **kwargs)
            a = sig.bind(*args, **kwargs).arguments
            nets, seen = tuple(net_ids_of(a)), []
            cfg = centerline_config(a['config']) if centerline else a['config']
            with contextlib.ExitStack() as stack:
                for m in maps_of(a):
                    if m is not None and not any(m is s for s in seen):
                        seen.append(m)
                        stack.enter_context(stamp(m, pcb_data, nets, cfg))
                return run.__wrapped__(*args, **kwargs)
        return run
    return deco


def _on_layer(ko_layers, layer: str) -> bool:
    """Does a region on `ko_layers` exist on copper layer `layer`? The
    composite tokens are the ones the keep-out rasteriser expands."""
    return (layer in ko_layers or '*.Cu' in ko_layers
            or (layer in ('F.Cu', 'B.Cu') and bool({'F&B.Cu', 'F&B'} & set(ko_layers))))


def _via_layers(via, copper: List[str]) -> List[str]:
    """The copper layers a via's barrel spans, in board order (a through via:
    all of them)."""
    ends = [l for l in (getattr(via, 'layers', None) or ()) if l in copper]
    if len(ends) < 2:
        return list(copper)
    i, j = sorted((copper.index(ends[0]), copper.index(ends[-1])))
    return copper[i:j + 1]


def audit(pcb_data, segments, vias,
          keepouts: Optional[List[dict]] = None) -> Optional[List[dict]]:
    """The copper of `segments` / `vias` that a net-filtered keep-out forbids
    and that INTERSECTS its region (the polygon minus its holes) -- what
    KiCad's DRC reports as items_not_allowed for the rule. One row per
    (region, net): {'region', 'net', 'tracks', 'vias'}, sorted; [] when the
    copper is clean, None when the run has no net-filtered keep-out.

    It reads only geometry, so it sees copper from every path, including the
    ones stamp() does not reach (the plane finalize's taps and joins, post-route
    meanders) and copper the input already had inside a region.

    `pcb_data` supplies the net names and copper layers of the copper given,
    and the keep-outs unless `keepouts` names them (a re-parsed output board
    carries none of its own)."""
    from geometry_utils import segment_to_segment_distance
    from obstacle_map import point_in_polygon, point_to_polygon_edge_distance
    kos = keepouts if keepouts is not None else getattr(pcb_data, '_net_keepouts', None)
    if not kos:
        return None
    names = {nid: n.name for nid, n in pcb_data.nets.items() if nid and n.name}
    copper = list(getattr(pcb_data.board_info, 'copper_layers', None) or [])
    eps = 1e-6
    rows: Dict[Tuple[str, str], List[int]] = {}
    for ko in kos:
        is_keep_in = bool(ko.get('keep_in', False))
        poly_list = ko.get('polygons') or [(ko['polygon'], list(ko.get('holes') or []))]
        ring_groups = [
            ([poly] + [h for h in holes if len(h) >= 3])
            for poly, holes in poly_list if len(poly) >= 3
        ]
        if not ring_groups:
            continue
        group_meta = []
        for rgs in ring_groups:
            edges = [e for rg in rgs for e in zip(rg, rg[1:] + rg[:1])]
            x0 = min(p[0] for p in rgs[0])
            y0 = min(p[1] for p in rgs[0])
            x1 = max(p[0] for p in rgs[0])
            y1 = max(p[1] for p in rgs[0])
            group_meta.append((rgs, edges, x0, y0, x1, y1))

        def _inside_group(x, y, rgs):
            return sum(point_in_polygon(x, y, rg) for rg in rgs) % 2 == 1

        def _near_group(x, y, r, rgs):
            return any(point_to_polygon_edge_distance(x, y, rg) < r - eps for rg in rgs)

        def _hit_out(xa, ya, xb, yb, r):
            for rgs, edges, x0, y0, x1, y1 in group_meta:
                if (max(xa, xb) < x0 - r or min(xa, xb) > x1 + r
                        or max(ya, yb) < y0 - r or min(ya, yb) > y1 + r):
                    continue
                if _inside_group(xa, ya, rgs) or _inside_group(xb, yb, rgs):
                    return True
                if any(segment_to_segment_distance(xa, ya, xb, yb, a[0], a[1], b[0], b[1])
                       < r - eps for a, b in edges):
                    return True
            return False

        def _violates_in_seg(xa, ya, xb, yb, r):
            for rgs, edges, x0, y0, x1, y1 in group_meta:
                if (min(xa, xb) < x0 + r - eps or max(xa, xb) > x1 - r + eps
                        or min(ya, yb) < y0 + r - eps or max(ya, yb) > y1 - r + eps):
                    continue
                if not (_inside_group(xa, ya, rgs) and _inside_group(xb, yb, rgs)):
                    continue
                if any(segment_to_segment_distance(xa, ya, xb, yb, a[0], a[1], b[0], b[1])
                       < r - eps for a, b in edges):
                    continue
                return False
            return True

        def _violates_in_via(vx, vy, r):
            for rgs, _edges, x0, y0, x1, y1 in group_meta:
                if vx < x0 + r - eps or vx > x1 - r + eps or vy < y0 + r - eps or vy > y1 - r + eps:
                    continue
                if _inside_group(vx, vy, rgs) and not _near_group(vx, vy, r, rgs):
                    return False
            return True

        def row(nid):
            name = names.get(nid)
            if not name or not binds(ko, name):
                return None
            return rows.setdefault((ko['name'], name), [0, 0])

        if not ko.get('tracks_allowed', True):
            for s in segments:
                if getattr(s, 'graphic', False) or not _on_layer(ko['layers'], s.layer):
                    continue
                r = row(s.net_id)
                if r is None:
                    continue
                bad = (_violates_in_seg(s.start_x, s.start_y, s.end_x, s.end_y, s.width / 2)
                       if is_keep_in else
                       _hit_out(s.start_x, s.start_y, s.end_x, s.end_y, s.width / 2))
                if bad:
                    r[0] += 1
        if not ko.get('vias_allowed', True):
            for v in vias:
                if not any(_on_layer(ko['layers'], l) for l in _via_layers(v, copper)):
                    continue
                r = row(v.net_id)
                if r is None:
                    continue
                if is_keep_in:
                    bad = _violates_in_via(v.x, v.y, v.size / 2)
                else:
                    bad = any(_inside_group(v.x, v.y, rgs) or _near_group(v.x, v.y, v.size / 2, rgs)
                              for rgs, *_ in group_meta)
                if bad:
                    r[1] += 1
    return [{'region': k[0], 'net': k[1], 'tracks': t, 'vias': n}
            for k, (t, n) in sorted(rows.items()) if t or n]


def format_audit(found: List[dict], where: str) -> str:
    """One line for the console: what `audit` found on `where`."""
    if not found:
        return f"Net-filtered keep-outs: no bound-net copper inside a region on {where}"
    items = sum(r['tracks'] + r['vias'] for r in found)
    parts = '; '.join(f"{r['region']}: {r['net']} "
                      f"({r['tracks']} track(s), {r['vias']} via(s))" for r in found)
    return (f"WARNING: net-filtered keep-outs: {items} bound-net item(s) inside a "
            f"region on {where} (KiCad reports them as items_not_allowed): {parts}")


def _line_in_poly_intervals(ax: float, ay: float, bx: float, by: float,
                            rgs: list) -> List[Tuple[float, float]]:
    """Exact 1D parameter intervals `[t0, t1] subset [0, 1]` where the line
    segment `A + t*(B - A)` lies inside the even-odd polygon `rgs` (outer +
    holes). Zero sampling; detects arbitrarily narrow gaps."""
    from obstacle_map import point_in_polygon
    dx = bx - ax
    dy = by - ay
    ts = [0.0, 1.0]
    for rg in rgs:
        n = len(rg)
        for i in range(n):
            cx, cy = rg[i - 1]
            ex, ey = rg[i]
            rx = ex - cx
            ry = ey - cy
            denom = dx * ry - dy * rx
            if abs(denom) > 1e-12:
                qpx = cx - ax
                qpy = cy - ay
                t = (qpx * ry - qpy * rx) / denom
                u = (qpx * dy - qpy * dx) / denom
                if -1e-9 <= t <= 1.0 + 1e-9 and -1e-9 <= u <= 1.0 + 1e-9:
                    ts.append(max(0.0, min(1.0, t)))
            else:
                # Collinear: project edge endpoints onto segment
                l2 = dx * dx + dy * dy
                if l2 > 1e-18:
                    for px, py in ((cx, cy), (ex, ey)):
                        if abs((px - ax) * dy - (py - ay) * dx) <= 1e-9 * math.sqrt(l2):
                            tp = ((px - ax) * dx + (py - ay) * dy) / l2
                            if 0.0 <= tp <= 1.0:
                                ts.append(tp)
    ts.sort()
    # Deduplicate close breakpoints
    uniq = [ts[0]]
    for tv in ts[1:]:
        if tv - uniq[-1] > 1e-10:
            uniq.append(tv)
    out = []
    for k in range(len(uniq) - 1):
        t0, t1 = uniq[k], uniq[k + 1]
        tm = 0.5 * (t0 + t1)
        mx = ax + dx * tm
        my = ay + dy * tm
        if sum(point_in_polygon(mx, my, rg) for rg in rgs) % 2 == 1:
            if out and t0 <= out[-1][1] + 1e-9:
                out[-1] = (out[-1][0], t1)
            else:
                out.append((t0, t1))
    return out


def _union_covers_unit(intervals: List[Tuple[float, float]], eps_t: float = 1e-7) -> bool:
    if not intervals:
        return False
    ivs = sorted(intervals)
    if ivs[0][0] > eps_t:
        return False
    reach = ivs[0][1]
    for a, b in ivs[1:]:
        if a > reach + eps_t:
            return False
        if b > reach:
            reach = b
    return reach >= 1.0 - eps_t


def segment_violates_keep_in(x1: float, y1: float, x2: float, y2: float,
                             width: float, ko: dict,
                             eps: float = 1e-4) -> bool:
    """Return True iff segment (x1,y1)-(x2,y2) of width leaves keep-in region ko.

    Supports both single-polygon and multi-polygon keep-in unions using exact
    1D clipped-interval union + exact exterior-boundary intrusion checking
    (no finite sampling gaps; Codex P4-H2, P72-M1)."""
    from geometry_utils import segment_to_segment_distance, point_to_segment_distance
    from obstacle_map import point_in_polygon
    r = (width / 2.0) + max(0.0, float(ko.get('clearance', 0.0) or 0.0))
    poly_list = ko.get('polygons') or [(ko['polygon'], list(ko.get('holes') or []))]
    for poly, holes in poly_list:
        if len(poly) < 3:
            continue
        rgs = [poly] + [h for h in holes if len(h) >= 3]
        x0 = min(p[0] for p in poly)
        y0 = min(p[1] for p in poly)
        x1b = max(p[0] for p in poly)
        y1b = max(p[1] for p in poly)
        if (min(x1, x2) < x0 + r - eps or max(x1, x2) > x1b - r + eps
                or min(y1, y2) < y0 + r - eps or max(y1, y2) > y1b - r + eps):
            continue
        in1 = sum(point_in_polygon(x1, y1, rg) for rg in rgs) % 2 == 1
        in2 = sum(point_in_polygon(x2, y2, rg) for rg in rgs) % 2 == 1
        if not (in1 and in2):
            continue
        edges = [e for rg in rgs for e in zip(rg, rg[1:] + rg[:1])]
        if any(segment_to_segment_distance(x1, y1, x2, y2, a[0], a[1], b[0], b[1])
               < r - eps for a, b in edges):
            continue
        return False

    if len(poly_list) <= 1:
        return True

    valid_rgs = [
        ([poly] + [h for h in holes if len(h) >= 3])
        for poly, holes in poly_list if len(poly) >= 3
    ]
    if not valid_rgs:
        return True

    def _in_union(px: float, py: float) -> bool:
        for rgs_u in valid_rgs:
            if sum(point_in_polygon(px, py, rg) for rg in rgs_u) % 2 == 1:
                return True
        return False

    r_chk = max(0.0, r - eps)
    slen = math.hypot(x2 - x1, y2 - y1)
    if slen < 1e-9:
        if not _in_union(x1, y1):
            return True
        if r_chk > 1e-5:
            for k in range(16):
                ang = (2.0 * math.pi * k) / 16.0
                if not _in_union(x1 + r_chk * math.cos(ang), y1 + r_chk * math.sin(ang)):
                    return True
    else:
        ux, uy = (x2 - x1) / slen, (y2 - y1) / slen
        nx_v, ny_v = -uy, ux
        # 1. Exact 1D interval cover of centerline AND +-r_chk offset rails
        lines = [(x1, y1, x2, y2)]
        if r_chk > 1e-5:
            lines.append((x1 + nx_v * r_chk, y1 + ny_v * r_chk, x2 + nx_v * r_chk, y2 + ny_v * r_chk))
            lines.append((x1 - nx_v * r_chk, y1 - ny_v * r_chk, x2 - nx_v * r_chk, y2 - ny_v * r_chk))
        for lx1, ly1, lx2, ly2 in lines:
            all_ivs: List[Tuple[float, float]] = []
            for rgs_u in valid_rgs:
                all_ivs.extend(_line_in_poly_intervals(lx1, ly1, lx2, ly2, rgs_u))
            if not _union_covers_unit(all_ivs, eps_t=min(1e-7, 1e-6 / max(slen, 1.0))):
                return True
        # 2. End-cap semicircular perimeter points (8 points per cap)
        if r_chk > 1e-5:
            for ex, ey, sgn in ((x1, y1, -1.0), (x2, y2, 1.0)):
                base_ang = math.atan2(sgn * uy, sgn * ux)
                for k in range(-4, 5):
                    ang = base_ang + (math.pi * 0.5) * (k / 4.0)
                    if not _in_union(ex + r_chk * math.cos(ang), ey + r_chk * math.sin(ang)):
                        return True

    # 3. Exact exterior-boundary intrusion check: if ANY edge of any polygon/hole
    # comes within < r_chk of the segment AND any part of that edge inside the
    # r_chk tube is NOT strictly covered in the interior of another allowed polygon,
    # then an exterior boundary or hole intrudes into the track capsule -> VIOLATION!
    if r_chk > 1e-5:
        for p_idx, rgs_u in enumerate(valid_rgs):
            other_rgs = [valid_rgs[j] for j in range(len(valid_rgs)) if j != p_idx]
            for rg in rgs_u:
                n_rg = len(rg)
                for i in range(n_rg):
                    ax, ay = rg[i - 1]
                    bx, by = rg[i]
                    if segment_to_segment_distance(x1, y1, x2, y2, ax, ay, bx, by) >= r_chk:
                        continue
                    # Compute exact sub-interval(s) of edge (A, B) whose distance to
                    # segment S is < r_chk; any uncovered portion means an exterior
                    # edge intrudes into the capsule!
                    edx, edy = bx - ax, by - ay
                    elen = math.hypot(edx, edy)
                    if elen < 1e-12:
                        if not any(sum(point_in_polygon(ax, ay, r_o) for r_o in or_u) % 2 == 1 for or_u in other_rgs):
                            return True
                        continue
                    # Shift edge slightly into its exterior/both sides by 1e-5: an internal
                    # seam of the union is covered by OTHER polygons on BOTH sides!
                    enx, eny = -edy / elen, edx / elen
                    # Find exact sub-intervals of edge (A, B) NOT covered by other_rgs on both sides
                    ivs_pos: List[Tuple[float, float]] = []
                    ivs_neg: List[Tuple[float, float]] = []
                    for or_u in other_rgs:
                        ivs_pos.extend(_line_in_poly_intervals(
                            ax + enx * 1e-5, ay + eny * 1e-5, bx + enx * 1e-5, by + eny * 1e-5, or_u))
                        ivs_neg.extend(_line_in_poly_intervals(
                            ax - enx * 1e-5, ay - eny * 1e-5, bx - enx * 1e-5, by - eny * 1e-5, or_u))
                    if _union_covers_unit(ivs_pos) and _union_covers_unit(ivs_neg):
                        continue  # entire edge is strictly interior to the union!
                    # Otherwise find the closest point on edge (A, B) to S and check its exact coverage
                    # plus endpoints & edge/tube crossings
                    pts_chk = [0.0, 1.0]
                    if slen > 1e-12:
                        # Project S endpoints onto edge (A, B)
                        el2 = edx * edx + edy * edy
                        for sx_e, sy_e in ((x1, y1), (x2, y2)):
                            t_p = max(0.0, min(1.0, ((sx_e - ax) * edx + (sy_e - ay) * edy) / el2))
                            pts_chk.append(t_p)
                        # Exact segment-edge intersection
                        den = (x2 - x1) * edy - (y2 - y1) * edx
                        if abs(den) > 1e-12:
                            u_i = ((ax - x1) * (y2 - y1) - (ay - y1) * (x2 - x1)) / den
                            if 0.0 <= u_i <= 1.0:
                                pts_chk.append(u_i)
                    # Add breakpoints of ivs_pos / ivs_neg
                    for iv_a, iv_b in ivs_pos + ivs_neg:
                        pts_chk.extend((iv_a, iv_b))
                    pts_chk = sorted(set(pts_chk))
                    for k in range(len(pts_chk)):
                        for t_c in (pts_chk[k], 0.5 * (pts_chk[k] + pts_chk[min(k + 1, len(pts_chk) - 1)])):
                            qx, qy = ax + edx * t_c, ay + edy * t_c
                            if point_to_segment_distance(qx, qy, x1, y1, x2, y2) < r_chk:
                                p_ok = _in_union(qx + enx * 1e-5, qy + eny * 1e-5)
                                n_ok = _in_union(qx - enx * 1e-5, qy - eny * 1e-5)
                                if not (p_ok and n_ok):
                                    return True
    return False

def via_violates_net_keepouts(pcb_data, net_id: int, vx: float, vy: float,
                              via_size: float,
                              layers: Optional[Iterable[str]] = None,
                              eps: float = 1e-4) -> bool:
    """Return True iff placing a via of net_id at (vx, vy) violates any
    net-filtered keep-out or keep-in region on pcb_data (Codex P72-M1)."""
    kos = getattr(pcb_data, '_net_keepouts', None) or ()
    if not kos:
        return False
    nobj = pcb_data.nets.get(net_id)
    nname = getattr(nobj, 'name', '') if nobj is not None else ''
    if not nname:
        return False
    from obstacle_map import point_in_polygon, point_to_polygon_edge_distance
    r = (via_size or 0.0) / 2.0
    cu_layers = list(layers) if layers is not None else list(
        getattr(pcb_data.board_info, 'copper_layers', None) or ())
    for ko in kos:
        if ko.get('vias_allowed', True) or not binds(ko, nname):
            continue
        if cu_layers and not any(_on_layer(ko['layers'], l) for l in cu_layers):
            continue
        ko_margin = r + max(0.0, float(ko.get('clearance', 0.0) or 0.0))
        poly_list = ko.get('polygons') or [(ko['polygon'], list(ko.get('holes') or []))]
        if ko.get('keep_in', False):
            enclosed = False
            for poly, holes in poly_list:
                if len(poly) < 3:
                    continue
                rgs = [poly] + [h for h in holes if len(h) >= 3]
                if sum(point_in_polygon(vx, vy, rg) for rg in rgs) % 2 != 1:
                    continue
                if any(point_to_polygon_edge_distance(vx, vy, rg) < ko_margin - eps for rg in rgs):
                    continue
                enclosed = True
                break
            if not enclosed and len(poly_list) > 1:
                # Codex P73-M6: multi-polygon keep_in union containment for vias
                # (e.g. via centered on shared boundary between adjacent keep_in rectangles).
                _u_ok = False
                try:
                    from shapely.geometry import Point as _ShPt, Polygon as _ShPoly
                    from shapely.ops import unary_union as _sh_union
                    _sh_polys = []
                    for _up, _uh in poly_list:
                        if len(_up) >= 3:
                            _sp = _ShPoly(_up, [h for h in _uh if len(h) >= 3])
                            if not _sp.is_valid:
                                _sp = _sp.buffer(0)
                            if not _sp.is_empty:
                                _sh_polys.append(_sp)
                    if _sh_polys:
                        _u = _sh_union(_sh_polys)
                        _pt = _ShPt(vx, vy)
                        if _u.covers(_pt) and float(_u.boundary.distance(_pt)) >= ko_margin - eps:
                            _u_ok = True
                except Exception:
                    # Pure-Python fallback via zero-length segment_violates_keep_in
                    if not segment_violates_keep_in(vx, vy, vx, vy, via_size or 0.0, ko, eps=eps):
                        _u_ok = True
                enclosed = _u_ok
            if not enclosed:
                return True
        else:
            for poly, holes in poly_list:
                if len(poly) < 3:
                    continue
                rgs = [poly] + [h for h in holes if len(h) >= 3]
                if sum(point_in_polygon(vx, vy, rg) for rg in rgs) % 2 == 1:
                    return True
                if any(point_to_polygon_edge_distance(vx, vy, rg) < ko_margin - eps for rg in rgs):
                    return True
    return False


def stamp_plane_obstacles(obstacles, pcb_data, config, net_id: int,
                          layers: List[str], *,
                          tracks: bool = True, vias: bool = True,
                          track_width: Optional[float] = None) -> None:
    """Permanently stamp net-filtered keep-outs/keep-ins and pairwise isolation-moat
    clearances binding net_id into a dedicated per-net plane-finalize obstacle map."""
    if obstacles is None:
        return
    if getattr(pcb_data, '_pairwise_clearances', None):
        from pairwise_clearances import stamp_plane_obstacles as _pw_plane
        _pw_plane(obstacles, pcb_data, config, net_id, layers,
                  tracks=tracks, vias=vias, track_width=track_width)
    if not getattr(pcb_data, '_net_keepouts', None):
        return
    idx = _binding(pcb_data, (net_id,))
    if not idx:
        return
    from dataclasses import replace
    from obstacle_map import add_rule_area_keepout_obstacles
    kos = [dict(pcb_data._net_keepouts[i]) for i in idx]
    if not tracks:
        for k in kos:
            k['tracks_allowed'] = True
    if not vias:
        for k in kos:
            k['vias_allowed'] = True
    cfg = config
    if track_width is not None and track_width != getattr(config, 'track_width', None):
        cfg = replace(config, track_width=track_width)
    shim = SimpleNamespace(board_info=SimpleNamespace(
        keepouts=kos,
        board_bounds=getattr(pcb_data.board_info, 'board_bounds', None)))
    add_rule_area_keepout_obstacles(obstacles, shim, cfg, layers=list(layers))


def ensure_attached(pcb_data, board_path: str, config=None) -> None:
    """Ensure _net_keepouts from board_path sibling .kicad_dru are attached to
    pcb_data (used by plane finalize / oracle passes that re-parse from disk)."""
    if (pcb_data is None
            or (getattr(pcb_data, '_net_keepouts', None) is not None
                and getattr(pcb_data, '_pairwise_clearances', None) is not None)):
        return
    if not board_path:
        return
    import os
    dru_path = os.path.splitext(board_path)[0] + '.kicad_dru'
    if not os.path.isfile(dru_path):
        return
    try:
        from design_rules import install_design_rules
        from pairwise_clearances import attach as _pw_attach
        rules_host = config if config is not None else SimpleNamespace(rules=None)
        if getattr(rules_host, 'rules', None) is None:
            install_design_rules(rules_host, board_path, pcb_data, net_keepouts=True)
        if getattr(pcb_data, '_net_keepouts', None) is None:
            attach(pcb_data, getattr(getattr(rules_host, 'rules', None), 'net_keepouts', None))
        if getattr(pcb_data, '_pairwise_clearances', None) is None:
            _pw_attach(pcb_data, getattr(getattr(rules_host, 'rules', None), 'pairwise_clearances', None))
    except Exception:
        pass

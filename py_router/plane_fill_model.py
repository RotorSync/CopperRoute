"""Flow-aware zone fill model (validator parity with KiCad's filler).

KiCad fills a zone by subtracting every foreign object's clearance from the
outline, enforcing min_thickness (a morphological opening: copper thinner
than the minimum evaporates), and PRUNING isolated islands -- fill fragments
not contiguously connected to the zone's anchored copper are deleted. Our
old zone-credit validator was POINTWISE ("is there room for copper at this
spot?"), which credits exactly those pruned islands: a dogbone via deep in a
BGA field always has a clear ring around its own barrel, but no
min_thickness-wide channel connects that ring to the plane (ottercast: 7
balls graded plane-connected by us, open at fab by KiCad -- and step8's
repair, trusting the same validator, skipped all of them).

This model answers the flow question: rasterize the zone at cell =
min_thickness/2, block cells within the clearance of foreign copper (and
within the hole clearance of a foreign drill, #1608) and cells inside
copperpour-banned keep-out rule areas (#477), take KiCad's min-thickness
opening -- the deflated fill sampled exactly at points half a cell apart,
re-inflated -- and label its connected components (scipy when available; a
vectorized run union-find otherwise). Two items are fill-connected iff they
touch the same component. A zone also gives way to the fill every
higher-priority pour of another net on its layer KEEPS (kept_fill), as
KiCad's filler does; a same-priority neighbour does not carve it (#483).

Perf contract (review requirement: "not much slower / can use more
memory"): built LAZILY per (zone net, layer) only when zone credit is
actually consulted, cached on the PCBData object; a build is numpy-
vectorized over the zone bbox (a full-board plane at 0.05mm cell is ~2M
uint8 cells, a few MB); queries after the build are O(1) array lookups --
cheaper than the old per-query bucket scan.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import weakref
from collections import OrderedDict
from typing import Optional

import numpy as np

import env_knobs
import routing_defaults as defaults
from kicad_parser import pad_drill_capsule
from geometry_utils import via_on_layer

try:
    from scipy import ndimage as _ndi
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False

try:
    from grid_router import (
        fill_carve_segments as _rust_fill_carve_segments,
        fill_and_fine as _rust_fill_and_fine,
        fill_dilate_disc as _rust_fill_dilate_disc,
        fill_near_resample_dilate_and_rs as _rust_fill_near_resample,
        fill_spread_labels as _rust_fill_spread_labels,
        fill_label_components as _rust_fill_label_components,
        fill_find_round_pinch_bridges as _rust_fill_find_round_pinch_bridges,
    )
except ImportError:
    _rust_fill_carve_segments = None
    _rust_fill_and_fine = None
    _rust_fill_dilate_disc = None
    _rust_fill_near_resample = None
    _rust_fill_spread_labels = None
    _rust_fill_label_components = None
    _rust_fill_find_round_pinch_bridges = None

try:
    from grid_router import fill_carve_rects as _rust_fill_carve_rects
except ImportError:
    _rust_fill_carve_rects = None


def _is_exact_f64_scalar(v) -> bool:
    t = type(v)
    return (
        t is float
        or t is np.float64
        or (t is int and -9007199254740992 <= v <= 9007199254740992)
    )

_STATIC_BASE_CACHE_LIMIT = 192
_STATIC_BASE_CACHE_MAX_BYTES = 256 * 1024 * 1024
_STATIC_BASE_CACHE = OrderedDict()
_STATIC_BASE_CACHE_BYTES = 0
_GIVE_WAY_CACHE_LIMIT = 512
_GIVE_WAY_CACHE_MAX_BYTES = 128 * 1024 * 1024
_GIVE_WAY_CACHE = OrderedDict()
_GIVE_WAY_CACHE_BYTES = 0
_RING_NEAR_CACHE_LIMIT = 512
_RING_NEAR_CACHE_MAX_BYTES = 64 * 1024 * 1024
_RING_NEAR_CACHE = OrderedDict()
_RING_NEAR_CACHE_BYTES = 0


def _sb_entry_bytes(entry):
    f, c = entry[0], entry[1]
    return (f.nbytes if f is not None else 0) + (c.nbytes if c is not None else 0)


def _gw_entry_bytes(entry):
    total = 0
    for item in entry:
        if item is not None and item[4] is not None:
            total += item[4].nbytes
    return total

_CACHE_ATTR = '_plane_fill_models'

# Board-level per-net class clearance map ({net_id: mm}), published by
# whichever consumer resolved it (route_planes, the repair passes) and read by
# EVERY model built for that board -- see set_board_net_clearances. It is a
# board property rather than a constructor argument on purpose: models are
# CACHED and shared across consumers (_CACHE_ATTR), and two of the six build
# sites (check_connected's zone credit, pcb_modification's fill anchors) carry
# no config at all, so a per-call argument would hand one consumer a model
# stamped at a different clearance than the next consumer assumes.
_NC_ATTR = '_plane_fill_net_clearances'
_PAIR_NC_ATTR = '_plane_fill_pair_net_clearances'
_VIA_NC_ATTR = '_plane_fill_via_net_clearances'
_TRK_NC_ATTR = '_plane_fill_track_net_clearances'
_PAD_NC_ATTR = '_plane_fill_pad_net_clearances'
_ZONE_NC_ATTR = '_plane_fill_zone_net_clearances'
_PAD_OBJ_NC_ATTR = '_plane_fill_pad_obj_net_clearances'
_VIA_OBJ_NC_ATTR = '_plane_fill_via_obj_net_clearances'
_HOLE_OBJ_NC_ATTR = '_plane_fill_hole_obj_clearances'
_ZONE_EDGE_ATTR = '_plane_fill_zone_edge_clearances'


def _scoped_zone_nc(pcb_data, attr_name: str, zone):
    """Resolve a target-zone-scoped clearance map `{(zone_net_id, zone_layer): {obs_nid: clr}}`
    for `zone` ONLY, preventing coupled/pairwise overrides for one foreign zone from
    leaking into unrelated higher-priority zones during recursive `_resolve_higher`
    (Codex P11-H1). Also accepts a flat `{obs_nid: clr}` dict for legacy callers."""
    if env_knobs.NO_FILL_NETCLASS:
        return None
    raw = getattr(pcb_data, attr_name, None)
    if not raw:
        return None
    zk = (getattr(zone, 'net_id', None), getattr(zone, 'layer', None))
    sub = raw.get(zk)
    if sub is not None:
        return sub
    # Legacy flat {int_net_id: float} fallback only if keys are ints (not (nid, layer) tuples)
    for k in raw:
        if isinstance(k, tuple):
            return None
        break
    return raw


def _effective_zone_nc(pcb_data, zone, net_clearances=None):
    """Canonical per-net clearance map for `zone`: base board/explicit map merged
    with target-zone-scoped `_PAIR_NC_ATTR` clearances (Codex P12-H1, P13-M1).
    Shared across `_higher_pours`, `_resolve_higher`, and `ZoneFillModel.__init__`
    so higher-pour dependency discovery and construction never diverge."""
    if env_knobs.NO_FILL_NETCLASS:
        return {}
    _nc = net_clearances if net_clearances is not None else (getattr(pcb_data, _NC_ATTR, None) or {})
    _pair_nc_z = _scoped_zone_nc(pcb_data, _PAIR_NC_ATTR, zone)
    if _pair_nc_z:
        _nc = dict(_nc)
        for _pk_n, _pv_n in _pair_nc_z.items():
            if _pv_n > _nc.get(_pk_n, 0.0):
                _nc[_pk_n] = _pv_n
    return _nc


def _scoped_layer_sig(pcb_data, attr_name: str, layer):
    raw = getattr(pcb_data, attr_name, None)
    if not raw:
        return ()
    items = []
    for k, v in raw.items():
        if isinstance(k, tuple) and len(k) == 2:
            if k[1] == layer and v:
                items.append((k, tuple(sorted(v.items()))))
        elif not isinstance(k, tuple):
            items.append((k, v))
    items.sort()
    return tuple(items)

# Zone-identity lookup: models built via get_zone_model/get_fill_models are
# ALSO registered here, so consumers that only have the zone object (the
# ~20 removal-pass call sites in pcb_modification that never carried
# pcb_data) still get component-aware credit once any primary consumer
# (grader, oracle, skip gate, repair) has built the model for that board.
# Entries are ordered by most recent registration or zone-only lookup.
_MODEL_REGISTRY_LIMIT = 256
_MODEL_REGISTRY_MAX_BYTES = 256 * 1024 * 1024
_ZONE_OWNER_LIMIT = 4096
_MODEL_REGISTRY_LOCK = threading.RLock()
_MODELS_BY_ZONE_ID = OrderedDict()
# Lightweight zone-identity -> (zone_weakref_or_none, board_weakref_or_obj)
# association kept independently of the heavy-model byte LRU (Codex H2):
# evicting or clearing heavy ZoneFillModel arrays never causes zone-only
# consumers (`lookup_zone_model`) to fall back to permissive polygon-outline
# credit while the owning board is still alive.
_ZONE_OWNER_BY_ID = OrderedDict()


def _model_entry_bytes(model) -> int:
    total = 0
    labels = getattr(model, 'labels', None)
    if labels is not None:
        total += int(getattr(labels, 'nbytes', 0))
    km = getattr(model, '_kept_memo', None)
    if isinstance(km, tuple) and len(km) >= 2 and km[1] is not None:
        total += int(getattr(km[1], 'nbytes', 0))
    return total


def _enforce_model_registry_budget_locked(keep_key=None) -> None:
    """Prune dead weakref owners first, then enforce entry and byte caps (M4/M5)."""
    for old_key, (owner, _) in list(_MODELS_BY_ZONE_ID.items()):
        if old_key == keep_key:
            continue
        _owner_dead = isinstance(owner, weakref.ReferenceType) and owner() is None
        _z_ent = _ZONE_OWNER_BY_ID.get(old_key)
        _z_dead = (
            _z_ent is not None
            and isinstance(_z_ent[0], weakref.ReferenceType)
            and _z_ent[0]() is None
        )
        if _owner_dead or _z_dead:
            _MODELS_BY_ZONE_ID.pop(old_key, None)
            if _owner_dead or _z_dead:
                _ZONE_OWNER_BY_ID.pop(old_key, None)
    while len(_MODELS_BY_ZONE_ID) > _MODEL_REGISTRY_LIMIT:
        _MODELS_BY_ZONE_ID.popitem(last=False)
    if len(_MODELS_BY_ZONE_ID) > 1:
        _total_bytes = sum(_model_entry_bytes(_m) for _, _m in _MODELS_BY_ZONE_ID.values())
        while len(_MODELS_BY_ZONE_ID) > 1 and _total_bytes > _MODEL_REGISTRY_MAX_BYTES:
            _ek, (_, _em) = _MODELS_BY_ZONE_ID.popitem(last=False)
            _total_bytes -= _model_entry_bytes(_em)


def clear_fill_model_caches(*, clear_static_base: bool = True) -> None:
    """Clear heavy module-level ZoneFillModel arrays and intermediate caches
    while retaining lightweight live-board owner links for zone-only readers
    (GitHub #42/#45, Codex H2/M5)."""
    global _STATIC_BASE_CACHE_BYTES, _GIVE_WAY_CACHE_BYTES, _RING_NEAR_CACHE_BYTES
    with _MODEL_REGISTRY_LOCK:
        _MODELS_BY_ZONE_ID.clear()
        for _zk, (_zref, _bref) in list(_ZONE_OWNER_BY_ID.items()):
            _z_dead = isinstance(_zref, weakref.ReferenceType) and _zref() is None
            _b_dead = isinstance(_bref, weakref.ReferenceType) and _bref() is None
            if _z_dead or _b_dead:
                _ZONE_OWNER_BY_ID.pop(_zk, None)
    _GIVE_WAY_CACHE.clear()
    _GIVE_WAY_CACHE_BYTES = 0
    _RING_NEAR_CACHE.clear()
    _RING_NEAR_CACHE_BYTES = 0
    if clear_static_base:
        _STATIC_BASE_CACHE.clear()
        _STATIC_BASE_CACHE_BYTES = 0


def _label_components(free, eight=False):
    """4-connected (8-connected with `eight`) component labeling of a boolean
    grid, scipy-free. Returns (labels int32 array, n_components) matching
    ndimage.label semantics (labels 1..n, 0 = background): the same
    components, though not necessarily the same label numbers.

    Vectorized over runs: every maximal free run along y of each x-slice is
    a node, runs of neighbouring slices that overlap (diagonally too with
    `eight`) are edges, and a hook-and-shortcut union-find joins them in a
    few whole-array rounds rather than one Python step per run."""
    nx, ny = free.shape
    reach = 1 if eight else 0
    pad = np.zeros((nx, ny + 2), dtype=np.int8)    # slice i = row
    pad[:, 1:-1] = free
    d = np.diff(pad, axis=1)
    sr, sc = np.nonzero(d == 1)                    # run starts, row-major
    er, ec = np.nonzero(d == -1)                   # run ends (exclusive)
    k = sr.size
    if k == 0:
        return np.zeros((nx, ny), dtype=np.int32), 0
    W = ny + 3                                     # row stride of the keys
    skey = sr.astype(np.int64) * W + sc
    ekey = er.astype(np.int64) * W + ec
    # Run b (row r+1) touches the runs a of row r with
    # e_a > s_b - reach and s_a < e_b + reach: one index range per b.
    b_idx = np.nonzero(sr > 0)[0]
    base_key = (sr[b_idx].astype(np.int64) - 1) * W
    lo = np.searchsorted(ekey, base_key + sc[b_idx] - reach, side='right')
    hi = np.searchsorted(skey, base_key + ec[b_idx] + reach, side='left')
    cnt = np.maximum(hi - lo, 0)
    parent = np.arange(k, dtype=np.int64)
    if cnt.sum():
        u = np.repeat(b_idx, cnt)
        first = np.repeat(lo, cnt)
        off = np.arange(u.size) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        v = first + off
        while True:
            pu, pv = parent[u], parent[v]
            m = pu != pv
            if not m.any():
                break
            # hook each root onto the smallest root it touches, then
            # shortcut until every run points straight at its root
            np.minimum.at(parent, np.maximum(pu[m], pv[m]),
                          np.minimum(pu[m], pv[m]))
            while True:
                pp = parent[parent]
                if np.array_equal(pp, parent):
                    break
                parent = pp
    roots, comp = np.unique(parent, return_inverse=True)
    lab_run = (comp + 1).astype(np.int32)
    lens = ec - sc
    flat_start = sr.astype(np.int64) * ny + sc
    offsets = flat_start - (np.cumsum(lens) - lens)
    idx = np.repeat(offsets, lens) + np.arange(int(lens.sum()))
    out = np.zeros(nx * ny, dtype=np.int32)
    out[idx] = np.repeat(lab_run, lens)
    return out.reshape(nx, ny), int(roots.size)


#: The longest piece a capsule keep-out is stamped in, mm: a window per piece,
#: so a long diagonal edge does not pay for its whole bounding box.
_CAPSULE_PIECE = 1.0

#: The default model samples its core this many times finer than its fill
#: grid in each axis (#1608).
_CORE_SUB = 2


def _spread_labels(labels, radius_cells):
    """Each cell takes the largest label within `radius_cells` (a disc) of it,
    its own included: a grey dilation by shifted maxima, identical with or
    without scipy so both fronts read the same fill."""
    if (_rust_fill_spread_labels is not None
            and getattr(labels, 'ndim', 0) == 2
            and 0.0 <= radius_cells <= 128.0):
        return _rust_fill_spread_labels(
            np.ascontiguousarray(labels, dtype=np.int32), float(radius_cells))
    out = labels.copy()
    nx, ny = labels.shape
    k = int(math.floor(radius_cells))
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            if (di == 0 and dj == 0) or di * di + dj * dj > radius_cells ** 2:
                continue
            if abs(di) >= nx or abs(dj) >= ny:
                continue
            src = labels[max(0, di):nx + min(0, di), max(0, dj):ny + min(0, dj)]
            dst = out[max(0, -di):nx + min(0, -di), max(0, -dj):ny + min(0, -dj)]
            np.maximum(dst, src, out=dst)
    return out


def _npth_flashes(p) -> bool:
    """Whether KiCad flashes copper for an NPTH pad (PAD::FlashLayer): not
    when a round or oval pad is no larger than its drill and centred on it."""
    if getattr(p, 'shape', '') not in ('circle', 'oval'):
        return True
    if getattr(p, 'hole_x', None) is not None:
        return True
    # Codex P63-H1: compare X and Y axes directly (in the pad's local frame)
    # without sorting, so cross-oriented ovals (e.g. size 1x3.5 over drill 3.5x1)
    # are recognized as flashing protruding copper!
    dw = float(getattr(p, 'drill_w', 0.0) or (p.drill or 0.0))
    dh = float(getattr(p, 'drill_h', 0.0) or (p.drill or 0.0))
    return float(p.size_x) > dw + 1e-9 or float(p.size_y) > dh + 1e-9


#: Round-knock-out pinches whose neck is within this much (mm) above the
#: min-thickness are checked exactly (_bridge_round_pinches); a wider neck
#: holds core samples of its own.
_PINCH_BAND = 0.06
#: How far (mm) a bridged pinch reaches along its waist for the sampled core.
_PINCH_REACH = 0.25
#: KiCad's fill of a pinch between round knock-outs runs a few um narrower
#: than exact geometry (its polygonised arcs and offsets, 0.005 mm arc
#: error). Measured on KiCad 10.0.3 via-pair pinches, as the knock-out
#: growth that reproduces each threshold: 2.6-3.1 um at min_thickness 0.1,
#: 1.8-2.8 at 0.2, 0-1.7 at 0.25. At 3 um the model and KiCad differ only
#: on necks within ~5 um of KiCad's threshold, mostly a join the model
#: misses (one of 252 measured pinches the other way, 1 um under it).
_KICAD_ARC_SURPLUS = 0.003


def _dilate_disc(mask, radius_cells):
    """`mask` grown by a disc of `radius_cells` (shifted ORs: the same with
    or without scipy)."""
    if (_rust_fill_dilate_disc is not None
            and getattr(mask, 'ndim', 0) == 2
            and 0.0 <= radius_cells <= 128.0):
        return _rust_fill_dilate_disc(
            np.ascontiguousarray(mask, dtype=np.bool_), float(radius_cells))
    out = mask.copy()
    n_i, n_j = mask.shape
    k = int(math.floor(radius_cells))
    for di in range(-k, k + 1):
        for dj in range(-k, k + 1):
            if (di == 0 and dj == 0) or di * di + dj * dj > radius_cells ** 2:
                continue
            if abs(di) >= n_i or abs(dj) >= n_j:
                continue        # (shifted past the mask: it adds nothing)
            src = mask[max(0, di):n_i + min(0, di), max(0, dj):n_j + min(0, dj)]
            dst = out[max(0, -di):n_i + min(0, -di), max(0, -dj):n_j + min(0, -dj)]
            dst |= src
    return out


def _bridge_round_pinches(links, carves, clips, outer_rings, x0, y0, fc, er):
    """Join the fill across the pinches between two ROUND knock-outs (vias,
    round pads, drill holes, track ends) that KiCad's opening keeps open
    (#1608).

    KiCad's fill is its deflated fill re-inflated by min_thickness/2: a union
    of discs of that radius over the deflated region C. Between two round
    knock-outs, grown by the deflate `er` (and KiCad's arc error,
    _KICAD_ARC_SURPLUS) to radii ra, rb, C either keeps a
    waist (the grown circles do not meet) or splits into two cusps whose
    tips, where the circles cross, are 2 y* apart; the inflate rejoins them
    when 2 y* <= 2 er. Neither shows in a sampled C: at exactly min_thickness
    -- 0.8 mm dogbone vias, 0.2 mm drill, hole clearance 0.25, min_thickness
    0.1 -- the waist is a point, and the sampled core was missing 0.8 mm
    BGA-field joins KiCad makes.

    So each such pair is solved exactly. With P on the centre line where the
    waist is (or where the circles cross), the line through P across the
    centre line is KiCad fill for |t| <= reach when P is inside the zone and
    the board and every OTHER knock-out keeps a slack of at least reach (and
    of at least y*) at P: beyond the tips the two discs only recede, nothing
    else can come nearer than its slack allows, and between the tips the
    line lies within er of a tip. A knock-out round about one of the two
    centres counts as that disc only where its nearest point to P is the
    centre (a track whose end it is, pointing away; a via's hole), so a track
    running past P is an OTHER. That line is painted into `links` (the
    dilated core the labelling reads), where it meets the sampled fill on
    both sides, so every join it adds is one KiCad's fill makes."""
    if _rust_fill_find_round_pinch_bridges is not None and carves:
        seg_rows = []
        rect_rows = []
        _rust_ok = True
        for g, _bx0, _by0, _bx1, _by1, R in carves:
            kind = g[0]
            if kind == 's':
                seg_rows.append((g[1], g[2], g[3], g[4], 1.0 if g[5] else 0.0, R))
            elif kind == 'r':
                rect_rows.append((g[1], g[2], g[3], g[4], g[5], g[6], R))
            else:
                _rust_ok = False
                break
        if _rust_ok:
            if not seg_rows:
                return
            seg_arr = np.asarray(seg_rows, dtype=np.float64)
            rect_arr = (np.asarray(rect_rows, dtype=np.float64)
                        if rect_rows else np.empty((0, 7), dtype=np.float64))
            bridges = _rust_fill_find_round_pinch_bridges(
                seg_arr, rect_arr, float(er), float(_PINCH_BAND),
                float(_PINCH_REACH), float(_KICAD_ARC_SURPLUS))
            if not bridges:
                return
            from obstacle_map import _scanline_inside_rows

            def _prep_edges(rings):
                arrs = [np.asarray(r, dtype=np.float64) for r in rings if len(r) >= 3]
                if not arrs:
                    return None
                return tuple(np.concatenate(v) for v in zip(*[
                    (q[:, 0], q[:, 1], np.roll(q[:, 0], -1), np.roll(q[:, 1], -1))
                    for q in arrs]))

            outer_edges = [_prep_edges([o]) for o in outer_rings] if outer_rings else ()
            clip_edges = [(_prep_edges(rings), keep, cx0, cy0, cx1, cy1)
                          for rings, keep, cx0, cy0, cx1, cy1 in clips]
            px_a = np.empty(1, dtype=np.float64)
            py_a = np.empty(1, dtype=np.float64)

            def _in_edges(px, py, edges):
                if edges is None:
                    return False
                px_a[0] = px
                py_a[0] = py
                return bool(_scanline_inside_rows(px_a, py_a, *edges)[0, 0])

            n_i, n_j = links.shape
            for px, py, ux, uy, reach in bridges:
                if outer_edges and not any(_in_edges(px, py, oe) for oe in outer_edges):
                    continue
                if clip_edges and not all(
                        _in_edges(px, py, ce) == keep
                        if cx0 <= px <= cx1 and cy0 <= py <= cy1 else not keep
                        for ce, keep, cx0, cy0, cx1, cy1 in clip_edges):
                    continue
                n = max(1, int(math.ceil(2.0 * reach / (fc / 2.0))))
                for k in range(n + 1):
                    t = -reach + 2.0 * reach * k / n
                    i = int((px - uy * t - x0) / fc)
                    j = int((py + ux * t - y0) / fc)
                    if 0 <= i < n_i and 0 <= j < n_j:
                        links[i, j] = True
            return

    discs = {}
    pieces = set()
    for g, _bx0, _by0, _bx1, _by1, R in carves:
        if g[0] != 's' or not g[5]:
            continue
        ka = (round(g[1], 6), round(g[2], 6))
        kb = (round(g[3], 6), round(g[4], 6))
        for key in (ka, kb):
            if R > discs.get(key, -1.0):
                discs[key] = R
        if ka != kb:
            pieces.add((ka, kb))
            pieces.add((kb, ka))
    if len(discs) < 2:
        return
    keys = list(discs)
    rad = [discs[q] + er + _KICAD_ARC_SURPLUS for q in keys]
    # Pairs within reach of each other: the common small discs through a
    # grid of their own size, the few large ones (mounting holes) against
    # everything near them.
    rcut = float(np.percentile(rad, 90))
    G = 2.0 * rcut + _PINCH_BAND
    grid = {}
    big = []
    for n, (x, y) in enumerate(keys):
        if rad[n] > rcut:
            big.append(n)
        else:
            grid.setdefault((int(math.floor(x / G)), int(math.floor(y / G))),
                            []).append(n)
    pairs = []
    for (gx, gy), members in grid.items():
        for dx, dy in ((0, 0), (1, -1), (1, 0), (1, 1), (0, 1)):
            others = grid.get((gx + dx, gy + dy))
            if not others:
                continue
            for a in members:
                for b in others:
                    if (dx, dy) != (0, 0) or b > a:
                        pairs.append((a, b))
    rmax = max(rad)
    # The large ones against each other through a grid of their own: "large"
    # is the top tenth, which is 30 000 discs on a board with 89 000 art
    # strokes, and testing every pair of them was 117 M distances. A pair
    # within reach sits in adjacent cells (reach <= GB), and each disc's
    # partners are taken in index order, so `pairs` is what the all-pairs
    # scan built.
    GB = 2.0 * rmax + _PINCH_BAND
    bgrid = {}
    for j, b in enumerate(big):
        bgrid.setdefault((int(math.floor(keys[b][0] / GB)),
                          int(math.floor(keys[b][1] / GB))), []).append(j)
    for i, a in enumerate(big):
        xa, ya = keys[a]
        k = int(math.ceil((rad[a] + rcut + _PINCH_BAND) / G))
        gx, gy = int(math.floor(xa / G)), int(math.floor(ya / G))
        for ix in range(gx - k, gx + k + 1):
            for iy in range(gy - k, gy + k + 1):
                pairs.extend((a, b) for b in grid.get((ix, iy), ()))
        bx, by = int(math.floor(xa / GB)), int(math.floor(ya / GB))
        near = sorted(j for ix in (bx - 1, bx, bx + 1) for iy in (by - 1, by, by + 1)
                      for j in bgrid.get((ix, iy), ()) if j > i)
        pairs.extend((a, big[j]) for j in near
                     if math.hypot(keys[big[j]][0] - xa, keys[big[j]][1] - ya)
                     < rad[a] + rmax + _PINCH_BAND)
    cands = []
    for a, b in pairs:
        xa, ya = keys[a]
        xb, yb = keys[b]
        ra, rb = rad[a], rad[b]
        d = math.hypot(xb - xa, yb - ya)
        if d <= abs(ra - rb) or d >= ra + rb + _PINCH_BAND:
            continue
        if (keys[a], keys[b]) in pieces:
            continue                          # one track's two ends
        if d >= ra + rb:                      # a waist: P mid-gap
            xs, ys = ra + (d - ra - rb) / 2.0, 0.0
        else:                                 # two cusps: P between tips
            xs = (d * d + ra * ra - rb * rb) / (2.0 * d)
            ys = math.sqrt(max(0.0, ra * ra - xs * xs))
            if ys >= er:
                continue
        cands.append((a, b, d, xs, ys))
    if not cands:
        return
    # every knock-out within _PINCH_REACH of a cell, for the exact slack
    cg = 1.0
    index = {}
    for k, (_g, bx0, by0, bx1, by1, R) in enumerate(carves):
        m = R + er + _PINCH_REACH
        for ix in range(int(math.floor((bx0 - m) / cg)),
                        int(math.floor((bx1 + m) / cg)) + 1):
            for iy in range(int(math.floor((by0 - m) / cg)),
                            int(math.floor((by1 + m) / cg)) + 1):
                index.setdefault((ix, iy), []).append(k)
    from obstacle_map import _scanline_inside_rows

    def inside(px, py, rings):
        arrs = [np.asarray(r, dtype=np.float64) for r in rings if len(r) >= 3]
        if not arrs:
            return False
        e = [np.concatenate(v) for v in zip(*[
            (q[:, 0], q[:, 1], np.roll(q[:, 0], -1), np.roll(q[:, 1], -1))
            for q in arrs])]
        return bool(_scanline_inside_rows(np.array([px]), np.array([py]),
                                          *e)[0, 0])

    n_i, n_j = links.shape
    for a, b, d, xs, ys in cands:
        (xa, ya), (xb, yb) = keys[a], keys[b]
        ux, uy = (xb - xa) / d, (yb - ya) / d
        px, py = xa + ux * xs, ya + uy * xs
        # A capsule (a disc is one of length 0) ending at one of the two
        # centres, whose nearest point to P is that centre, lies within that
        # disc's knock-out where it matters: its distance only grows across
        # the centre line. Every other knock-out bounds `slack`.
        da = math.hypot(px - xa, py - ya)
        db = math.hypot(px - xb, py - yb)
        slack = _PINCH_REACH
        for k in index.get((int(math.floor(px / cg)),
                            int(math.floor(py / cg))), ()):
            g, _bx0, _by0, _bx1, _by1, R = carves[k]
            gd = _geom_dist(g, px, py)
            sk = gd - R - er
            if sk >= slack:
                continue
            if g[0] == 's' and g[5]:
                ea = ((abs(g[1] - xa) < 1e-6 and abs(g[2] - ya) < 1e-6)
                      or (abs(g[3] - xa) < 1e-6 and abs(g[4] - ya) < 1e-6))
                eb = ((abs(g[1] - xb) < 1e-6 and abs(g[2] - yb) < 1e-6)
                      or (abs(g[3] - xb) < 1e-6 and abs(g[4] - yb) < 1e-6))
                if (ea and gd >= da - 1e-9) or (eb and gd >= db - 1e-9):
                    continue
            slack = sk
            if slack <= ys:
                break
        reach = slack
        if reach <= ys:
            continue
        if outer_rings and not any(inside(px, py, [o]) for o in outer_rings):
            continue
        if not all(inside(px, py, rings) == keep
                   if cx0 <= px <= cx1 and cy0 <= py <= cy1 else not keep
                   for rings, keep, cx0, cy0, cx1, cy1 in clips):
            continue
        n = max(1, int(math.ceil(2.0 * reach / (fc / 2.0))))
        for k in range(n + 1):
            t = -reach + 2.0 * reach * k / n
            i = int((px - uy * t - x0) / fc)
            j = int((py + ux * t - y0) / fc)
            if 0 <= i < n_i and 0 <= j < n_j:
                links[i, j] = True


def _geom_d2(g, X, Y):
    """Squared distance from the points (X column, Y row) to a recorded
    knock-out's geometry (see _geom_dist), as arrays: the one expression
    every stamp of that knock-out is made with, whatever window it is
    evaluated on."""
    if g[0] == 's':
        ax, ay = g[1], g[2]
        ux, uy = g[3] - ax, g[4] - ay
        l2 = ux * ux + uy * uy
        return _seg_d2_many(ax, ay, ux, uy, l2, X, Y, l2 > 0)
    _k, px, py, hx, hy, ca, sa = g
    if ca == 1.0 and sa == 0.0:
        ox = np.maximum(np.abs(X - px) - hx, 0.0)
        oy = np.maximum(np.abs(Y - py) - hy, 0.0)
    else:
        dx = X - px
        dy = Y - py
        ox = np.maximum(np.abs(dx * ca + dy * sa) - hx, 0.0)
        oy = np.maximum(np.abs(-dx * sa + dy * ca) - hy, 0.0)
    return ox * ox + oy * oy


def _seg_d2_many(ax, ay, ux, uy, l2, X, Y, along):
    """`_geom_d2` of segment knock-outs (`along`: those with l2 > 0, the
    rest are points), the same expression element for element: their
    parameters as scalars with X a column and Y a row, or as (K, 1, 1)
    arrays with X (K, h, 1) and Y (K, 1, w) for K knock-outs at once."""
    dx = X - ax
    dy = Y - ay
    if along:
        t = np.clip((dx * ux + dy * uy) / l2, 0.0, 1.0)
        dx = dx - t * ux
        dy = dy - t * uy
    return dx * dx + dy * dy


#: Fewer knock-outs than this are carved one by one, not batched.
_CARVE_BATCH_MIN = 32
#: Cells of distance arrays measured at once (bounds the temporaries).
_CARVE_BATCH_CELLS = 1 << 20


def _capsule_ops(x1, y1, x2, y2, R, round_ends=True):
    """The knock-outs ``(geom, bx0, by0, bx1, by1, R)`` of a capsule kept R
    away: pieces of at most _CAPSULE_PIECE mm, so a long diagonal does not
    pay for its whole bounding box."""
    L = math.hypot(x2 - x1, y2 - y1)
    n = max(1, int(math.ceil(L / _CAPSULE_PIECE)))
    out = []
    for k in range(n):
        ax = x1 + (x2 - x1) * k / n
        ay = y1 + (y2 - y1) * k / n
        bx = x1 + (x2 - x1) * (k + 1) / n
        by = y1 + (y2 - y1) * (k + 1) / n
        out.append((('s', ax, ay, bx, by, round_ends), min(ax, bx),
                    min(ay, by), max(ax, bx), max(ay, by), R))
    return out


def _copper_geo(it):
    """What a foreign via or track is stamped from, as a value: an item
    changed in place since it was stamped reads as a different one."""
    if hasattr(it, 'start_x'):
        return ('s', it.start_x, it.start_y, it.end_x, it.end_y, it.width,
                getattr(it, 'graphic_ring', None),
                (getattr(it, 'graphic_circle', None)
                 if getattr(it, 'graphic_kind', '') == 'circle' else None),
                it.net_id)
    return ('v', it.x, it.y, it.size, getattr(it, 'drill', 0) or 0,
            it.net_id)


def _foreign_ops(geo, guard_base, nc, hc, cm, via_nc=None, track_nc=None, item_clr=0.0, item_hc=0.0):
    """The knock-outs of one foreign via or track (`geo`, see _copper_geo):
    the copper at max(the zone's side, its net's class, optional item-typed
    via_nc/track_nc and per-object item_clr override), a via's drill at
    max(that clearance, the hole clearance `hc`, optional per-object `item_hc`);
    `cm` is the core margin."""
    nid = geo[-1]
    if geo[0] == 's':
        guard = max(guard_base, nc.get(nid, 0.0),
                    track_nc.get(nid, 0.0) if track_nc else 0.0, item_clr)
        return _capsule_ops(geo[1], geo[2], geo[3], geo[4],
                            geo[5] / 2.0 + guard + cm)
    guard = max(guard_base, nc.get(nid, 0.0),
                via_nc.get(nid, 0.0) if via_nc else 0.0, item_clr)
    x, y = geo[1], geo[2]
    ops = [(('s', x, y, x, y, True), x, y, x, y, geo[3] / 2.0 + guard + cm)]
    if geo[4] > 0:
        ops.append((('s', x, y, x, y, True), x, y, x, y,
                    geo[4] / 2.0 + max(hc, guard, item_hc) + cm))
    return ops


def _zone_poly_bbox(zone):
    poly = getattr(zone, 'polygon', None)
    if not poly:
        return None
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def _zone_foreign_bounds(pcb_data, zone, net_clearances=None,
                         conservative=False, hole_clearance=None):
    """Exact (x0, y0, gx1, gy1, margin) outside which no foreign segment/via
    can affect `zone`'s fill, core, or pinch-bridge records."""
    zc = zone.clearance if zone.clearance is not None else defaults.PLANE_ZONE_CLEARANCE
    mth = zone.min_thickness if zone.min_thickness is not None else defaults.PLANE_MIN_THICKNESS
    grid = _zone_grid(zone, mth)
    if grid is None:
        return None
    x0, y0, cell, nx, ny = grid
    gx1 = x0 + nx * cell
    gy1 = y0 + ny * cell
    _nc = net_clearances if net_clearances is not None else (getattr(pcb_data, _NC_ATTR, None) or {})
    if env_knobs.NO_FILL_NETCLASS:
        _nc = {}
    _pnc_b = _scoped_zone_nc(pcb_data, _PAIR_NC_ATTR, zone)
    _vnc_b = _scoped_zone_nc(pcb_data, _VIA_NC_ATTR, zone)
    _tnc_b = _scoped_zone_nc(pcb_data, _TRK_NC_ATTR, zone)
    _padnc_b = _scoped_zone_nc(pcb_data, _PAD_NC_ATTR, zone)
    _znc_b = _scoped_zone_nc(pcb_data, _ZONE_NC_ATTR, zone)
    _ponc_b = _scoped_zone_nc(pcb_data, _PAD_OBJ_NC_ATTR, zone)
    _vonc_b = _scoped_zone_nc(pcb_data, _VIA_OBJ_NC_ATTR, zone)
    _honc_b = _scoped_zone_nc(pcb_data, _HOLE_OBJ_NC_ATTR, zone)
    max_nc = max(
        max(_nc.values(), default=0.0) if _nc else 0.0,
        max(_pnc_b.values(), default=0.0) if _pnc_b else 0.0,
        max(_vnc_b.values(), default=0.0) if _vnc_b else 0.0,
        max(_tnc_b.values(), default=0.0) if _tnc_b else 0.0,
        max(_padnc_b.values(), default=0.0) if _padnc_b else 0.0,
        max(_znc_b.values(), default=0.0) if _znc_b else 0.0,
        max(_ponc_b.values(), default=0.0) if _ponc_b else 0.0,
        max(_vonc_b.values(), default=0.0) if _vonc_b else 0.0,
        max(_honc_b.values(), default=0.0) if _honc_b else 0.0,
    )
    guard_max = max(zc, _nc.get(zone.net_id, 0.0), max_nc)
    _hc = float(kicad_fill_hole_clearance(pcb_data) if hole_clearance is None else (hole_clearance or 0.0))
    _cm = (mth / 2.0 + cell / 2.0 + 0.01) if conservative else 0.0
    _er = 0.0 if conservative else max(0.0, mth / 2.0 - 0.0005)
    margin = max(guard_max, _hc) + _cm + _er + _PINCH_REACH + cell + 0.1
    return (x0, y0, gx1, gy1, margin)


def _higher_pours(pcb_data, zone, net_clearances=None):
    """The pours of other nets on `zone`'s layer that KiCad fills before it
    and whose outline+clearance can reach `zone`'s bounding box, highest
    priority first."""
    prio = getattr(zone, 'priority', 0) or 0
    zbb = _zone_poly_bbox(zone)
    if zbb is None:
        return []
    zx0, zy0, zx1, zy1 = zbb
    zc = zone.clearance if zone.clearance is not None else defaults.PLANE_ZONE_CLEARANCE
    mth = zone.min_thickness if zone.min_thickness is not None else defaults.PLANE_MIN_THICKNESS
    _nc = _effective_zone_nc(pcb_data, zone, net_clearances=net_clearances)
    _znc_h = _scoped_zone_nc(pcb_data, _ZONE_NC_ATTR, zone)
    z_guard = max(zc, _nc.get(zone.net_id, 0.0))
    base_pad = mth + 0.5
    out = []
    for o in getattr(pcb_data, 'zones', None) or ():
        if (o is zone or getattr(o, 'layer', None) != zone.layer
                or (zone.net_id and o.net_id == zone.net_id)
                or (getattr(o, 'priority', 0) or 0) <= prio):
            continue
        opoly = getattr(o, 'polygon', None)
        if not opoly or len(opoly) < 3:
            continue
        oxs = [p[0] for p in opoly]
        oys = [p[1] for p in opoly]
        oc = getattr(o, 'clearance', None)
        ogap = max(z_guard, oc if oc is not None else defaults.PLANE_ZONE_CLEARANCE,
                   _nc.get(o.net_id, 0.0),
                   (_znc_h.get(o.net_id, 0.0) if _znc_h else 0.0))
        pad = ogap + base_pad
        if (max(oxs) + pad < zx0 or min(oxs) - pad > zx1
                or max(oys) + pad < zy0 or min(oys) - pad > zy1):
            continue
        out.append(o)
    out.sort(key=lambda o: -(getattr(o, 'priority', 0) or 0))
    return out


def _rings_sig(rings):
    return tuple(tuple((q[0], q[1]) for q in r) for r in rings or ())


def _geom_dist(g, x, y):
    """Distance from (x, y) to a recorded knock-out's geometry: ('s', ax, ay,
    bx, by, round_ends) a segment (a point when its ends meet; round_ends
    False for an outline's edge, whose ends are corners), ('r', cx, cy, hx,
    hy, c, s) a rectangle of half-sizes hx, hy turned by (cos, sin) =
    (c, s)."""
    if g[0] == 's':
        _k, ax, ay, bx, by = g[:5]
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / l2))
        return math.hypot(x - ax - t * dx, y - ay - t * dy)
    _k, cx, cy, hx, hy, c, s_ = g
    lx = (x - cx) * c + (y - cy) * s_
    ly = -(x - cx) * s_ + (y - cy) * c
    return math.hypot(max(abs(lx) - hx, 0.0), max(abs(ly) - hy, 0.0))


#: The most raster cells one zone model holds.
_MAX_CELLS = 30_000_000


def _zone_grid(zone, mth):
    """``(x0, y0, cell, nx, ny)``: the raster a zone model is built on, or
    None when the zone gets no model.

    The cell is half the zone's minimum fill width, held to 0.04-0.08 mm. A
    zone over `_MAX_CELLS` at that cell -- a 450 x 480 mm panel's whole-board
    plane is 33.6 M cells at 0.08 mm -- is rastered at the finest cell that
    fits, as long as that still resolves half its minimum width (the
    resolution the rule above already accepts for a coarse zone); past that
    it gets no model. Without one, the router saw no fill on such a plane: no
    pad was launched into it and none tapped to it (#2020), so a plane net's
    pads were joined by a surface tree across the board."""
    xs = [p[0] for p in zone.polygon]
    ys = [p[1] for p in zone.polygon]
    if not xs:
        return None
    cell = min(0.08, max(0.04, mth / 2.0))

    def grid(c):
        x0, y0 = min(xs) - c, min(ys) - c
        return (x0, y0, c, int((max(xs) - x0) / c) + 2,
                int((max(ys) - y0) / c) + 2)

    g = grid(cell)
    if g[3] * g[4] > _MAX_CELLS:
        c = max(cell, math.sqrt((max(xs) - min(xs)) * (max(ys) - min(ys))
                                / _MAX_CELLS))
        g = grid(c)
        while g[3] * g[4] > _MAX_CELLS:
            c *= 1.002
            g = grid(c)
        if c > mth / 2.0:
            return None
    if g[3] <= 2 or g[4] <= 2:
        return None
    return g


def _rings_inside_rows(sub_x, ys, rings):
    """Even-odd inside test of the (ys x sub_x) sub-grid against the
    union of `rings` (outer + holes concatenated), via the #546
    scanline kernel (#556). Bit-identical to the per-row crossing
    loops it replaces: same strict-straddle condition, the same
    intercept expression up to commutative float ops, and the same
    strict `x < xc` count parity (searchsorted side='right' excludes
    ties exactly like the old `sub_x < xc`). O(rows x edges)
    vectorized instead of a Python loop per row -- a whole-board
    keep-out or outline paid rows x edges Python iterations here.
    Returns (len(ys), len(sub_x)) bool."""
    from obstacle_map import _scanline_inside_rows
    arrs = [np.asarray(r, dtype=np.float64) for r in rings if len(r) >= 3]
    if not arrs:
        return np.zeros((len(ys), len(sub_x)), dtype=bool)
    ex1 = np.concatenate([a[:, 0] for a in arrs])
    ey1 = np.concatenate([a[:, 1] for a in arrs])
    ex2 = np.concatenate([np.roll(a[:, 0], -1) for a in arrs])
    ey2 = np.concatenate([np.roll(a[:, 1], -1) for a in arrs])
    return _scanline_inside_rows(np.asarray(sub_x, dtype=np.float64),
                                 np.asarray(ys, dtype=np.float64),
                                 ex1, ey1, ex2, ey2)


class ZoneFillModel:
    """Reached-fill bitmap for one zone (net + layer + outline)."""

    def __init__(self, pcb_data, zone, net_clearances=None,
                 conservative=False, hole_clearance=None, *, _higher_models=None):
        self.ok = False
        self.conservative = bool(conservative)
        net_id = zone.net_id
        layer = zone.layer
        # Per-net class clearances (#483 item 5). Explicit arg wins (tests /
        # one-off probes); otherwise the board-level map. Absent net => 0.0,
        # i.e. inert -- net_clearance_map_by_id records only NON-Default
        # classes, and the Default class is already inside `zc`.
        # Codex P12-H1, P13-M1: merge target-zone-scoped pairwise clearances BEFORE
        # static pad carving, static base cache key, filled graphics, dynamic copper,
        # and higher-pour discovery (matching `_higher_pours` identically).
        _nc = _effective_zone_nc(pcb_data, zone, net_clearances=net_clearances)
        zc = zone.clearance if zone.clearance is not None \
            else defaults.PLANE_ZONE_CLEARANCE
        mth = zone.min_thickness if zone.min_thickness is not None \
            else defaults.PLANE_MIN_THICKNESS
        grid = _zone_grid(zone, mth)
        if grid is None:
            return
        x0, y0, cell, nx, ny = grid
        self.x0, self.y0, self.cell = x0, y0, cell
        self.nx, self.ny = nx, ny
        # CONSERVATIVE mode (#1581): every keep-out grows by `_cm` and the
        # opening is skipped, so a free cell is a CORE cell -- its centre at
        # least (clearance + min_thickness/2 + cell/2) from every foreign
        # edge, the zone outline and the board edge. Every point of the
        # segment between two 4-adjacent core centres then lies at least
        # (clearance + min_thickness/2) from foreign copper, so KiCad's
        # deflate-then-inflate fill holds a min_thickness-wide strip along
        # it: a core path IS fill KiCad pours, whatever the channel's angle.
        # The slack covers KiCad's arc approximation.
        _cm = (mth / 2.0 + cell / 2.0 + 0.01) if self.conservative else 0.0
        # Plated holes take the larger of the copper and hole clearances.
        # An NPTH takes the hole clearance, including an explicitly declared zero.
        _hc = float(kicad_fill_hole_clearance(pcb_data)
                    if hole_clearance is None else (hole_clearance or 0.0))

        # Two masks, stamped together (#1608). `free`: the cell centre is at
        # least the clearance from every foreign edge and inside the outline
        # -- where fill may lie. `core`: at least clearance + min_thickness/2
        # -- KiCad's DEFLATED fill, the erosion half of its min-thickness
        # opening, computed exactly at each of its sample points (half a
        # cell apart) from the same distances rather than by a raster
        # structuring element. The old raster opening (1-cell plus at
        # min_thickness 0.1) passed a 45-degree channel down to ~0.08 mm and
        # missed axis-aligned ones up to ~0.14 mm. The deflate stops 0.5 um
        # short of min_thickness/2: KiCad 10.0.3 keeps a neck 1 um under
        # min_thickness and drops one 2 um under. A conservative model has
        # no separate core: its `free` already is one.
        _er = 0.0 if self.conservative else max(0.0, mth / 2.0 - 0.0005)
        free = np.ones((nx, ny), dtype=bool)
        core = None if self.conservative else True   # allocated below
        # `guard` is the clearance the CURRENT object is stamped at. Base =
        # max(zone clearance, THIS zone's net class) -- the zone's own side of
        # every pair, so each loop below only has to add the foreign side.
        # Each loop raises it per-object to KiCad's real pairwise rule
        # (#483 item 5 / audit H2), mirroring _neck_plane_segments'
        # _pair_clearance: max(zc, class(zone net), class(foreign net),
        # pad override). Two live per-object terms:
        #   - pad local override (#326): a 0.8mm fiducial keep-clear stamped
        #     at a flat 0.2 zc over-credits fill the refill carves away.
        #   - foreign NET CLASS: on honor-classes chains (no --clearance
        #     ceiling) a foreign net with a LOOSER class carves more than the
        #     zone clearance alone, so the model predicted fill KiCad does not
        #     produce. Inert on clamped chains, where the ceiling caps the map.
        guard_base = max(zc, _nc.get(net_id, 0.0))
        guard = guard_base

        cxs = x0 + (np.arange(nx) + 0.5) * cell   # cell-center coords
        cys = y0 + (np.arange(ny) + 0.5) * cell
        # The core is sampled `sub` times finer than the fill grid: a channel
        # a little wider than min_thickness holds core only in a strip
        # narrower than a cell, which a grid of cell spacing can miss.
        sub = _CORE_SUB if core is not None else 1
        fc = cell / sub
        fnx, fny = nx * sub, ny * sub
        fxs = x0 + (np.arange(fnx) + 0.5) * fc
        fys = y0 + (np.arange(fny) + 0.5) * fc
        if core is not None:
            core = np.ones((fnx, fny), dtype=bool)
        _carves, _clips, _outer_rings = [], [], []
        gx1, gy1 = x0 + nx * cell, y0 + ny * cell

        def _win(lo_x, hi_x, lo_y, hi_y, step, n_x, n_y):
            return (max(0, int((lo_x - x0) / step)),
                    min(n_x, int((hi_x - x0) / step) + 2),
                    max(0, int((lo_y - y0) / step)),
                    min(n_y, int((hi_y - y0) / step) + 2))

        _defer_stamps = False
        _can_defer_grid = (
            _is_exact_f64_scalar(x0) and _is_exact_f64_scalar(y0)
            and _is_exact_f64_scalar(cell) and _is_exact_f64_scalar(_er)
        )
        _defer_seg_rows = []
        _defer_rect_rows = []

        def _carve(geom, bx0, by0, bx1, by1, R):
            """Keep-out of the object `geom` (see _geom_dist), whose extent
            is the box bx0..bx1 x by0..by1: `free` loses the cells within R
            of it, the core those within R + the deflate. Recorded for the
            pinch bridge."""
            if core is not None:
                m = R + _er + _PINCH_REACH      # near enough to matter
                if (bx1 + m >= x0 and bx0 - m <= gx1
                        and by1 + m >= y0 and by0 - m <= gy1):
                    _carves.append((geom, bx0, by0, bx1, by1, R))
            if _defer_stamps and _can_defer_grid and _is_exact_f64_scalar(R) and R >= 0.0 and math.isfinite(R):
                _gk = geom[0]
                if _gk == 's' and _rust_fill_carve_segments is not None:
                    _g1, _g2, _g3, _g4 = geom[1], geom[2], geom[3], geom[4]
                    if (_is_exact_f64_scalar(_g1) and _is_exact_f64_scalar(_g2)
                            and _is_exact_f64_scalar(_g3) and _is_exact_f64_scalar(_g4)):
                        _defer_seg_rows.append((_g1, _g2, _g3, _g4, R))
                        return
                if _gk == 'r' and _rust_fill_carve_rects is not None:
                    _g1, _g2, _g3, _g4, _g5, _g6 = (
                        geom[1], geom[2], geom[3], geom[4], geom[5], geom[6]
                    )
                    if (_is_exact_f64_scalar(_g1) and _is_exact_f64_scalar(_g2)
                            and _is_exact_f64_scalar(_g3) and _is_exact_f64_scalar(_g4)
                            and _is_exact_f64_scalar(_g5) and _is_exact_f64_scalar(_g6)
                            and _is_exact_f64_scalar(bx0) and _is_exact_f64_scalar(by0)
                            and _is_exact_f64_scalar(bx1) and _is_exact_f64_scalar(by1)):
                        _defer_rect_rows.append((
                            _g1, _g2, _g3, _g4, _g5, _g6,
                            bx0, by0, bx1, by1, R,
                        ))
                        return
            _stamp_ko(geom, bx0, by0, bx1, by1, R)

        def _stamp_ko(geom, bx0, by0, bx1, by1, R, coarse=True, fine=True):
            """`_carve`'s stamps: `coarse`, the fill-grid one (`free`, where
            the core is sampled finer or there is none); `fine`, the core
            grid's (the core, and `free` too where the grids are one)."""
            def d2f(X, Y):
                return _geom_d2(geom, X, Y)
            if core is None or sub > 1:
                if coarse:
                    i0, i1, j0, j1 = _win(bx0 - R, bx1 + R, by0 - R, by1 + R,
                                          cell, nx, ny)
                    if i0 < i1 and j0 < j1:
                        free[i0:i1, j0:j1] &= \
                            d2f(cxs[i0:i1, None], cys[None, j0:j1]) >= R * R
                if core is None:
                    return
            if not fine:
                return
            Rc = R + _er
            i0, i1, j0, j1 = _win(bx0 - Rc, bx1 + Rc, by0 - Rc, by1 + Rc,
                                  fc, fnx, fny)
            if i0 >= i1 or j0 >= j1:
                return
            d2 = d2f(fxs[i0:i1, None], fys[None, j0:j1])
            core[i0:i1, j0:j1] &= d2 >= Rc * Rc
            if sub == 1:
                free[i0:i1, j0:j1] &= d2 >= R * R

        def _carve_many(ops):
            """`_carve` of each op of `ops`: the same records, in order, and
            the same stamps. A stamp ANDs a window of a mask, so the order
            the stamps land in changes nothing; so segment knock-outs (every
            foreign via and track is one) whose windows have one shape are
            measured together (`_seg_d2_many`, element for element the
            arithmetic of `_geom_d2`), not in a small numpy round each --
            on a board of 10^5 tracks and vias that round was most of a
            build. Fewer than _CARVE_BATCH_MIN ops are carved one by one."""
            if not ops:
                return
            if _rust_fill_carve_segments is not None:
                seg_rows = []
                for op in ops:
                    geom, bx0, by0, bx1, by1, R = op
                    if geom[0] != 's':
                        _carve(*op)
                        continue
                    if core is not None:
                        m = R + _er + _PINCH_REACH
                        if (bx1 + m >= x0 and bx0 - m <= gx1
                                and by1 + m >= y0 and by0 - m <= gy1):
                            _carves.append((geom, bx0, by0, bx1, by1, R))
                    seg_rows.append((geom[1], geom[2], geom[3], geom[4], R))
                if seg_rows:
                    seg_arr = np.asarray(seg_rows, dtype=np.float64)
                    _rust_fill_carve_segments(
                        free, core, float(x0), float(y0), float(cell),
                        int(sub), float(_er), seg_arr)
                return
            if len(ops) < _CARVE_BATCH_MIN:
                for op in ops:
                    _carve(*op)
                return
            jobs = {}
            for op in ops:
                geom, bx0, by0, bx1, by1, R = op
                if geom[0] != 's':
                    _carve(*op)
                    continue
                if core is not None:
                    m = R + _er + _PINCH_REACH      # (as _carve records)
                    if (bx1 + m >= x0 and bx0 - m <= gx1
                            and by1 + m >= y0 and by0 - m <= gy1):
                        _carves.append((geom, bx0, by0, bx1, by1, R))
                ax, ay = geom[1], geom[2]
                ux, uy = geom[3] - ax, geom[4] - ay
                prm = (ax, ay, ux, uy, ux * ux + uy * uy)
                along = prm[4] > 0
                if core is None or sub > 1:
                    i0, i1, j0, j1 = _win(bx0 - R, bx1 + R, by0 - R, by1 + R,
                                          cell, nx, ny)
                    if i0 < i1 and j0 < j1:
                        jobs.setdefault((False, i1 - i0, j1 - j0, along),
                                        []).append((i0, j0, prm, R * R, None,
                                                    op))
                    if core is None:
                        continue
                Rc = R + _er
                i0, i1, j0, j1 = _win(bx0 - Rc, bx1 + Rc, by0 - Rc, by1 + Rc,
                                      fc, fnx, fny)
                if i0 >= i1 or j0 >= j1:
                    continue
                jobs.setdefault((True, i1 - i0, j1 - j0, along), []).append(
                    (i0, j0, prm, Rc * Rc, R * R if sub == 1 else None, op))
            for (fine, h, w, along), lst in jobs.items():
                xs, ys = (fxs, fys) if fine else (cxs, cys)
                tgt = core if fine else free
                if len(lst) == 1:
                    _stamp_ko(*lst[0][5], coarse=not fine, fine=fine)
                    continue
                ah, aw = np.arange(h), np.arange(w)
                step = max(1, _CARVE_BATCH_CELLS // (h * w))
                for c in range(0, len(lst), step):
                    part = lst[c:c + step]
                    i0s = np.fromiter((p[0] for p in part), np.int64, len(part))
                    j0s = np.fromiter((p[1] for p in part), np.int64, len(part))
                    prm = np.array([p[2] for p in part], dtype=np.float64)
                    k3 = (slice(None), None, None)
                    d2 = _seg_d2_many(
                        prm[:, 0][k3], prm[:, 1][k3], prm[:, 2][k3],
                        prm[:, 3][k3], prm[:, 4][k3],
                        xs[i0s[:, None] + ah][:, :, None],
                        ys[j0s[:, None] + aw][:, None, :], along)
                    rr = np.fromiter((p[3] for p in part), np.float64,
                                     len(part))
                    hit = d2 >= rr[k3]
                    for k, (i0, j0, _p, _r, rr2, _o) in enumerate(part):
                        tgt[i0:i0 + h, j0:j0 + w] &= hit[k]
                        if rr2 is not None:
                            free[i0:i0 + h, j0:j0 + w] &= d2[k] >= rr2

        def _and_fine(mask, i0=0, j0=0):
            """core &= `mask` (a fill-grid window at i0, j0) at the core's
            resolution. Exact for an even-odd clip: a core sample its fill
            cell misjudges lies within 0.36 cell of the ring, and the ring's
            own band stamp (the deflate reaches further) removes it from the
            core either way."""
            if _rust_fill_and_fine is not None:
                _rust_fill_and_fine(
                    core, np.ascontiguousarray(mask, dtype=np.bool_),
                    int(i0), int(j0), int(sub))
                return
            n_i, n_j = mask.shape
            for a in range(sub):
                for b in range(sub):
                    core[i0 * sub + a:(i0 + n_i) * sub:sub,
                         j0 * sub + b:(j0 + n_j) * sub:sub] &= mask

        def _clip(rings, keep_inside, box=None):
            """`free` and the core keep only the cells inside (keep_inside)
            or outside the even-odd union of `rings`, within `box`
            (lo_x, hi_x, lo_y, hi_y; None = the whole grid). The caller
            stamps the rings' band."""
            if box is None:
                i0, i1, j0, j1 = 0, nx, 0, ny
            else:
                i0, i1, j0, j1 = _win(*box, cell, nx, ny)
            if i0 >= i1 or j0 >= j1:
                return
            ins = _rings_inside_rows(cxs[i0:i1], cys[j0:j1], rings).T
            if not keep_inside:
                ins = ~ins
            free[i0:i1, j0:j1] &= ins
            if core is not None:
                _and_fine(ins, i0, j0)
                _clips.append((rings, keep_inside,
                               min(q[0] for r in rings for q in r),
                               min(q[1] for r in rings for q in r),
                               max(q[0] for r in rings for q in r),
                               max(q[1] for r in rings for q in r)))

        def _stamp_disc(px, py, r):
            _carve(('s', px, py, px, py, True), px, py, px, py,
                   r + guard + _cm)

        def _stamp_rect(px, py, hx, hy, r_extra=0.0):
            # rounded-rect keep-out: distance from cell center to the rect
            _carve(('r', px, py, hx, hy, 1.0, 0.0),
                   px - hx, py - hy, px + hx, py + hy, r_extra + guard + _cm)

        def _stamp_capsule(x1, y1, x2, y2, r, round_ends=True):
            # Exact capsule keep-out (distance to the segment), in pieces of
            # at most _CAPSULE_PIECE mm so a long diagonal does not pay for
            # its whole bounding box. It used to be a disc every 0.9 cell:
            # ~1 um under the capsule and one Python call per disc.
            for op in _capsule_ops(x1, y1, x2, y2, r + guard + _cm,
                                   round_ends):
                _carve(*op)

        def _stamp_hole(p, g):
            # A pad's drill (a slot is a capsule) kept `g` away: KiCad's hole
            # knock-out. `guard` is restored after.
            nonlocal guard
            _g0 = guard
            guard = g
            (ax, ay), (bx, by), hr = pad_drill_capsule(p)
            _stamp_capsule(ax, ay, bx, by, hr)
            guard = _g0

        def _stamp_poly(ring):
            """Polygon keep-out: block cell centers inside the ring (even-odd)
            or within `guard` of an edge -- the same rule the copperpour
            keep-out stamp uses, applied to a custom pad's real outline."""
            rxs = [q[0] for q in ring]
            rys = [q[1] for q in ring]
            _clip([ring], False, (min(rxs), max(rxs), min(rys), max(rys)))
            for k in range(len(ring)):
                rx1, ry1 = ring[k]
                rx2, ry2 = ring[(k + 1) % len(ring)]
                _stamp_capsule(rx1, ry1, rx2, ry2, 0.0, False)

        def _stamp_ring_band(ring):
            """Keep-out BAND along a ring's boundary, interior untouched (#505).

            For a milled inner contour the copper is routed away along the LINE,
            so the pour pulls back from it on BOTH sides -- but the inside is
            still board (these contours enclose pads by definition), so the
            even-odd interior pass _stamp_poly does would wrongly erase the whole
            plane. Only the guard band is stamped."""
            for k in range(len(ring)):
                rx1, ry1 = ring[k]
                rx2, ry2 = ring[(k + 1) % len(ring)]
                _stamp_capsule(rx1, ry1, rx2, ry2, 0.0, False)

        def _stamp_rot_rect(px, py, hx, hy, ang_deg):
            # exact rotated-rect keep-out: rotate cell centers into the
            # pad frame, then the same rounded-rect distance as _stamp_rect
            rad = math.radians(ang_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            reach = math.hypot(hx, hy)
            _carve(('r', px, py, hx, hy, ca, sa),
                   px - reach, py - reach, px + reach, py + reach,
                   guard + _cm)

        def _stamp_pad(p):
            """Shape-faithful pad keep-out. The old bounding-RECT stamp
            carved phantom corners on round pads -- a 3.3mm circle mounting
            pad grew ~2.75mm^2 of false carve, and rings of those squares
            walled off 9.4% of quickfeather's real In1.Cu fill (the pinch
            false-negatives that drove phantom pad repairs, doubled vias,
            and the /PDM.DATA rip). Circle -> disc, oval -> capsule (along
            the pad's long axis, honoring rect_rotation), rect/roundrect ->
            rect (rotated when rect_rotation is set; roundrect's corner
            radius over-carves only micro-slivers). Custom pads keep the
            bbox rect: their true outline is not modeled here (mic-ring
            class) -- a documented over-approximation."""
            _lsm_p = getattr(p, '_layer_specs', None)
            if _lsm_p and layer in _lsm_p:
                px, py, _lsx, _lsy, rot, _psh, _prr = _lsm_p[layer]
                hx, hy = _lsx / 2.0, _lsy / 2.0
            else:
                px, py = p.global_x, p.global_y
                hx, hy = p.size_x / 2.0, p.size_y / 2.0
                rot = getattr(p, 'rect_rotation', 0.0) or 0.0
                _psh = p.shape
            _lpm_p = getattr(p, '_layer_polygons', None)
            if _lpm_p and layer in _lpm_p:
                polys = _lpm_p[layer]
            elif _lsm_p and layer in _lsm_p and _psh == 'trapezoid':
                from kicad_parser import pad_copper_polygons as _pfm_pcp
                polys = _pfm_pcp(p, layer=layer)
            elif _lsm_p and layer in _lsm_p and _psh != 'custom':
                polys = None
            else:
                polys = getattr(p, 'polygons', None)
            if polys:
                for ring in polys:
                    if len(ring) >= 3:
                        _stamp_poly(ring)
                return
            if _psh == 'circle' or (_psh == 'oval'
                                    and abs(hx - hy) < 1e-9):
                _stamp_disc(px, py, max(hx, hy))
            elif _psh == 'oval':
                r = min(hx, hy)
                ex, ey = (hx - r, 0.0) if hx >= hy else (0.0, hy - r)
                if rot:
                    rad = math.radians(rot)
                    ca, sa = math.cos(rad), math.sin(rad)
                    ex, ey = ex * ca - ey * sa, ex * sa + ey * ca
                _stamp_capsule(px - ex, py - ey, px + ex, py + ey, r)
            elif rot:
                _stamp_rot_rect(px, py, hx, hy, rot)
            else:
                _stamp_rect(px, py, hx, hy)

        # Static base-grid snapshot (pads, keepouts, board outline/cutouts/edge-contours,
        # zone polygon/holes). Boolean AND stamps and carve records are commutative, so
        # building the static base once per exact structural key and copying it before
        # stamping dynamic foreign tracks/vias/filled-graphics/higher-pours is bit-exact.
        _bi = pcb_data.board_info
        _outers = _outer_rings_for_board(_bi)
        _pbn_init = pcb_data.pads_by_net
        _n_pads_init = sum(len(pl) for pl in _pbn_init.values())
        _pk_layer_ov = tuple(
            (id(p),
             tuple(sorted((getattr(p, '_layer_specs', None) or {}).items())),
             tuple((_lk, _rings_sig(_lv)) for _lk, _lv in sorted((getattr(p, '_layer_polygons', None) or {}).items())))
            for plist in _pbn_init.values() for p in plist
            if getattr(p, '_layer_specs', None) or getattr(p, '_layer_polygons', None)
        )
        _pk_key = (id(_pbn_init), _n_pads_init, _pk_layer_ov)
        _pk_cache = getattr(pcb_data, '_pfm_init_pk_cache', None)
        if (_pk_cache is not None and _pk_cache[0] == _pk_key
                and getattr(pcb_data, '_foreign_pad_arr_trust', False)):
            _pads_snap = _pk_cache[1]
        else:
            _pads_snap = tuple(
                (p.net_id, p.global_x, p.global_y, p.size_x, p.size_y,
                 p.shape, p.pad_type, p.drill, tuple(p.layers),
                 getattr(p, 'rect_rotation', 0), getattr(p, 'local_clearance', 0),
                 getattr(p, 'hole_x', None), getattr(p, 'hole_y', None),
                 getattr(p, 'drill_w', 0), getattr(p, 'drill_h', 0),
                 getattr(p, 'rotation', 0), _rings_sig(getattr(p, 'polygons', None)),
                 tuple(sorted((getattr(p, '_layer_specs', None) or {}).items())),
                 tuple((_lk, _rings_sig(_lv)) for _lk, _lv in sorted((getattr(p, '_layer_polygons', None) or {}).items())))
                for plist in _pbn_init.values() for p in plist)
            try:
                setattr(pcb_data, '_pfm_init_pk_cache', (_pk_key, _pads_snap))
            except (AttributeError, TypeError):
                pass
        _keepouts_snap = tuple(
            (tuple(sorted(ko.get('layers') or ())),
             _rings_sig([ko.get('polygon') or []] + list(ko.get('holes') or [])))
            for ko in getattr(_bi, 'keepouts', None) or ()
            if not ko.get('copper_pour_allowed', True))
        _outers_sig = _rings_sig(_outers)
        _cutouts_sig = _rings_sig(getattr(_bi, 'board_cutouts', None))
        _edge_sig = _rings_sig(getattr(_bi, 'board_edge_contours', None))
        _pad_nc = _scoped_zone_nc(pcb_data, _PAD_NC_ATTR, zone)
        _pad_obj_nc = _scoped_zone_nc(pcb_data, _PAD_OBJ_NC_ATTR, zone)
        _hole_obj_nc = _scoped_zone_nc(pcb_data, _HOLE_OBJ_NC_ATTR, zone)
        _z_edge_map = getattr(pcb_data, _ZONE_EDGE_ATTR, None) or {}
        _z_edge_ov = float(_z_edge_map.get((net_id, layer), 0.0) or 0.0)
        _eff_edge_gap = max(_edge_gap(pcb_data, guard_base), _z_edge_ov)
        _static_snap_key = (
            _zone_sig(zone), _pads_snap, _keepouts_snap, _outers_sig,
            _cutouts_sig, _edge_sig,
            _eff_edge_gap, _hc, self.conservative, _cm, _er,
            guard_base, sub, tuple(sorted(_nc.items())),
            tuple(sorted(_pad_nc.items())) if _pad_nc else (),
            tuple(sorted(_pad_obj_nc.items())) if _pad_obj_nc else (),
            tuple(sorted(_hole_obj_nc.items())) if _hole_obj_nc else (),
        )
        _snap = _STATIC_BASE_CACHE.get(_static_snap_key)
        if _snap is not None:
            _STATIC_BASE_CACHE.move_to_end(_static_snap_key)
            _s_free, _s_core, _s_carves, _s_clips, _s_outer_rings = _snap
            free = _s_free.copy()
            core = _s_core.copy() if _s_core is not None else None
            _carves = list(_s_carves)
            _clips = list(_s_clips)
            _outer_rings = list(_s_outer_rings)
        else:
            _defer_stamps = (_rust_fill_carve_segments is not None or _rust_fill_carve_rects is not None)
            for plist in pcb_data.pads_by_net.values():
                for p in plist:
                    if net_id and p.net_id == net_id:
                        continue
                    is_th = p.drill and p.drill > 0
                    on_layer = (layer in p.layers or '*.Cu' in p.layers)
                    if not is_th and not on_layer:
                        continue
                    guard = max(guard_base, _nc.get(p.net_id, 0.0),
                                (_pad_nc.get(p.net_id, 0.0) if _pad_nc else 0.0),
                                (_pad_obj_nc.get(id(p), 0.0) if _pad_obj_nc else 0.0),
                                getattr(p, 'local_clearance', 0.0) or 0.0)
                    _p_hc = max(_hc, (_hole_obj_nc.get(id(p), 0.0) if _hole_obj_nc else 0.0))
                    if p.pad_type == 'np_thru_hole':
                        # Codex P61-H2: non-round NPTH milled slots are board edges to KiCad (#448),
                        # so apply zone-specific `_eff_edge_gap` to NPTH slots while keeping round
                        # NPTH drills in the hole_clearance domain (matching npth_slot_capsules).
                        _p1_n, _p2_n, _ = pad_drill_capsule(p)
                        _is_npth_slot = math.hypot(_p2_n[0] - _p1_n[0], _p2_n[1] - _p1_n[1]) > 1e-9
                        _stamp_hole(p, max(_p_hc, _eff_edge_gap) if _is_npth_slot else _p_hc)
                        if on_layer and _npth_flashes(p):
                            _stamp_pad(p)
                        continue
                    if is_th and not on_layer:
                        _stamp_hole(p, max(_p_hc, guard))
                        continue
                    if is_th:
                        _stamp_hole(p, max(_p_hc, guard))
                    _stamp_pad(p)
            guard = guard_base

            rim = _cm
            for ko in (getattr(_bi, 'keepouts', None) or []):
                if ko.get('copper_pour_allowed', True):
                    continue
                kls = ko.get('layers') or set()
                if kls and layer not in kls and '*.Cu' not in kls and                         not (layer in ('F.Cu', 'B.Cu') and
                             ({'F&B.Cu', 'F&B'} & kls)):
                    continue
                rings = [ko.get('polygon') or []] + list(ko.get('holes') or [])
                rings = [r for r in rings if len(r) >= 3]
                if not rings:
                    continue
                kxs = [p[0] for r in rings for p in r]
                kys = [p[1] for r in rings for p in r]
                _clip(rings, False, (min(kxs), max(kxs), min(kys), max(kys)))
                if rim + _er > 0:
                    guard = 0.0
                    for r in rings:
                        for k in range(len(r)):
                            rx1, ry1 = r[k]
                            rx2, ry2 = r[(k + 1) % len(r)]
                            _stamp_capsule(rx1, ry1, rx2, ry2, 0.0, False)
                    guard = guard_base

            guard = _eff_edge_gap
            if _outers:
                _on_board = np.zeros((ny, nx), dtype=bool)
                for _o in _outers:
                    _on_board |= _rings_inside_rows(cxs, cys, [_o])
                free &= _on_board.T
                if core is not None:
                    _and_fine(_on_board.T)
                    _outer_rings.extend(_outers)
                for _o in _outers:
                    _stamp_ring_band(_o)

            for _cut in (getattr(_bi, 'board_cutouts', None) or []):
                if len(_cut) >= 3:
                    _stamp_poly(_cut)
            for _ec in (getattr(_bi, 'board_edge_contours', None) or []):
                if len(_ec) >= 3:
                    _stamp_ring_band(_ec)
            guard = guard_base

            _clip([zone.polygon] + list(getattr(zone, 'holes', None) or ()), True)
            if self.conservative or core is not None:
                guard = 0.0
                for _r in [zone.polygon] + list(getattr(zone, 'holes', None) or ()):
                    if len(_r) >= 3:
                        _stamp_ring_band(_r)
                guard = guard_base

            _defer_stamps = False
            if _defer_seg_rows:
                try:
                    _rust_fill_carve_segments(
                        free, core, float(x0), float(y0), float(cell),
                        int(sub), float(_er), np.asarray(_defer_seg_rows, dtype=np.float64),
                    )
                except (ValueError, TypeError):
                    for _ax, _ay, _bx, _by, _rr in _defer_seg_rows:
                        _stamp_ko(('s', _ax, _ay, _bx, _by, True),
                                  min(_ax, _bx), min(_ay, _by), max(_ax, _bx), max(_ay, _by), _rr)
                _defer_seg_rows.clear()
            if _defer_rect_rows:
                try:
                    _rust_fill_carve_rects(
                        free, core, float(x0), float(y0), float(cell),
                        int(sub), float(_er), np.asarray(_defer_rect_rows, dtype=np.float64),
                    )
                except (ValueError, TypeError):
                    for _px, _py, _hx, _hy, _ca, _sa, _bx0, _by0, _bx1, _by1, _rr in _defer_rect_rows:
                        _stamp_ko(('r', _px, _py, _hx, _hy, _ca, _sa),
                                  _bx0, _by0, _bx1, _by1, _rr)
                _defer_rect_rows.clear()

            global _STATIC_BASE_CACHE_BYTES
            _sb_val = (
                free.copy(),
                core.copy() if core is not None else None,
                tuple(_carves),
                tuple(_clips),
                tuple(_outer_rings),
            )
            _sb_sz = _sb_entry_bytes(_sb_val)
            if _sb_sz <= _STATIC_BASE_CACHE_MAX_BYTES:
                _old_sb = _STATIC_BASE_CACHE.pop(_static_snap_key, None)
                if _old_sb is not None:
                    _STATIC_BASE_CACHE_BYTES -= _sb_entry_bytes(_old_sb)
                _STATIC_BASE_CACHE[_static_snap_key] = _sb_val
                _STATIC_BASE_CACHE_BYTES += _sb_sz
                while (len(_STATIC_BASE_CACHE) > _STATIC_BASE_CACHE_LIMIT
                       or _STATIC_BASE_CACHE_BYTES > _STATIC_BASE_CACHE_MAX_BYTES):
                    _, _ev_sb = _STATIC_BASE_CACHE.popitem(last=False)
                    _STATIC_BASE_CACHE_BYTES -= _sb_entry_bytes(_ev_sb)

        # Dynamic copper: foreign tracks/vias and filled graphic shapes
        _via_nc = _scoped_zone_nc(pcb_data, _VIA_NC_ATTR, zone)
        _trk_nc = _scoped_zone_nc(pcb_data, _TRK_NC_ATTR, zone)
        _via_obj_nc = _scoped_zone_nc(pcb_data, _VIA_OBJ_NC_ATTR, zone)
        _max_nc_init = max(
            max(_nc.values(), default=0.0) if _nc else 0.0,
            max(_via_nc.values(), default=0.0) if _via_nc else 0.0,
            max(_trk_nc.values(), default=0.0) if _trk_nc else 0.0,
            max(_via_obj_nc.values(), default=0.0) if _via_obj_nc else 0.0,
            max(_hole_obj_nc.values(), default=0.0) if _hole_obj_nc else 0.0,
        )
        _fc_margin = max(guard_base, _max_nc_init, _hc) + _cm + _er + _PINCH_REACH + cell + 0.1
        ops = []
        for items in _foreign_copper(pcb_data, net_id, layer,
                                     bbox=(x0, y0, gx1, gy1), margin=_fc_margin):
            for item in items:
                _is_via_it = not hasattr(item, 'start_x')
                _it_clr = (_via_obj_nc.get(id(item), 0.0) if (_via_obj_nc and _is_via_it) else 0.0)
                _it_hc = (_hole_obj_nc.get(id(item), 0.0) if (_hole_obj_nc and _is_via_it) else 0.0)
                ops.extend(_foreign_ops(_copper_geo(item), guard_base, _nc, _hc, _cm,
                                        via_nc=_via_nc, track_nc=_trk_nc,
                                        item_clr=_it_clr, item_hc=_it_hc))
        _carve_many(ops)
        del ops
        from check_drc import filled_graphic_shapes
        for shape in filled_graphic_shapes(pcb_data):
            if shape.layer != layer or (net_id and shape.net_id == net_id):
                continue
            guard = max(guard_base, _nc.get(shape.net_id, 0.0))
            if shape.circle is None:
                _stamp_poly(shape.ring)
            else:
                cx, cy, radius = shape.circle
                _stamp_disc(cx, cy, radius + max(s.width for s in shape.members) / 2.0)
        guard = guard_base

        # KiCad removes isolated islands from a higher-priority pour before
        # using its remaining fill to carve the lower pour.
        _gave_way = []          # (fine window, mask) the bridge must not cross

        def _give_way(kept, om, rings, gap):
            """`free` and the core lose the points within `gap` (+ the deflate
            for the core) of the higher pour's kept fill: `kept`, a mask on
            `om`'s grid, its cells grown by half a cell (a cell whose centre
            is not fill may still hold fill up to it, so the grown cells hold
            all of it), and within the gap of the pour's outline `rings`,
            measured exactly -- where the pour fills to its outline, as a
            split plane's island does, its edge IS the outline, and a neck of
            this zone beside it is as wide as KiCad's. `kept` None: the pour
            fills its whole outline (a teardrop), and the outline alone is
            given way to."""
            if kept is None:
                bx0 = min(x for x, _ in rings[0])
                bx1 = max(x for x, _ in rings[0])
                by0 = min(y for _, y in rings[0])
                by1 = max(y for _, y in rings[0])
            else:
                ii, jj = np.nonzero(kept)
                if ii.size == 0:
                    return
                bx0 = om.x0 + ii.min() * om.cell
                bx1 = om.x0 + (ii.max() + 1) * om.cell
                by0 = om.y0 + jj.min() * om.cell
                by1 = om.y0 + (jj.max() + 1) * om.cell

            _rings_key = _rings_sig(rings)

            def _ring_near(xs_, ys_, R):
                """Within R of the pour's outline: inside it (even-odd), or
                within R of an edge. Memoized by static (rings, grid axes, R)."""
                global _RING_NEAR_CACHE_BYTES
                if len(xs_) == 0 or len(ys_) == 0:
                    return np.zeros((len(xs_), len(ys_)), dtype=bool)
                rk = (_rings_key, float(xs_[0]), float(xs_[-1]), len(xs_),
                      float(ys_[0]), float(ys_[-1]), len(ys_), float(R))
                rhit = _RING_NEAR_CACHE.get(rk)
                if rhit is not None:
                    _RING_NEAR_CACHE.move_to_end(rk)
                    return rhit
                ring_in = _rings_inside_rows(xs_, ys_, rings).T
                R2 = R * R
                for ring in rings:
                    for q in range(len(ring)):
                        ax, ay = ring[q - 1]
                        ex, ey = ring[q]
                        a0 = np.searchsorted(xs_, min(ax, ex) - R)
                        a1 = np.searchsorted(xs_, max(ax, ex) + R, 'right')
                        b0 = np.searchsorted(ys_, min(ay, ey) - R)
                        b1 = np.searchsorted(ys_, max(ay, ey) + R, 'right')
                        if a0 >= a1 or b0 >= b1:
                            continue
                        ux, uy = ex - ax, ey - ay
                        l2 = ux * ux + uy * uy
                        X = xs_[a0:a1, None] - ax
                        Y = ys_[None, b0:b1] - ay
                        t = np.clip((X * ux + Y * uy) / l2, 0.0, 1.0) \
                            if l2 > 0 else 0.0
                        ring_in[a0:a1, b0:b1] |= \
                            (X - t * ux) ** 2 + (Y - t * uy) ** 2 < R2
                ring_in.setflags(write=False)
                _RING_NEAR_CACHE[rk] = ring_in
                _RING_NEAR_CACHE_BYTES += ring_in.nbytes
                while ((len(_RING_NEAR_CACHE) > _RING_NEAR_CACHE_LIMIT
                        or _RING_NEAR_CACHE_BYTES > _RING_NEAR_CACHE_MAX_BYTES)
                       and _RING_NEAR_CACHE):
                    _, _ev = _RING_NEAR_CACHE.popitem(last=False)
                    _RING_NEAR_CACHE_BYTES -= _ev.nbytes
                return ring_in

            def near(xs_, ys_, step, R):
                ring_in = _ring_near(xs_, ys_, R)
                if kept is None:
                    return ring_in
                rad = (R + om.cell / 2.0) / step
                n_x, n_y = len(xs_), len(ys_)
                if (_rust_fill_near_resample is not None
                        and n_x > 0 and n_y > 0
                        and math.isfinite(rad) and 0.0 <= rad <= 128.0
                        and math.isfinite(om.x0) and math.isfinite(om.y0)
                        and math.isfinite(om.cell) and om.cell > 0.0
                        and math.isfinite(step) and step > 0.0
                        and math.isfinite(float(xs_[0])) and math.isfinite(float(ys_[0]))
                        and getattr(kept, 'ndim', 0) == 2
                        and kept.shape == (om.nx, om.ny)
                        and getattr(ring_in, 'ndim', 0) == 2
                        and ring_in.shape == (n_x, n_y)):
                    return _rust_fill_near_resample(
                        np.ascontiguousarray(kept, dtype=np.bool_),
                        float(om.x0), float(om.y0), float(om.cell),
                        float(xs_[0]), float(ys_[0]), float(step),
                        int(n_x), int(n_y), float(rad),
                        np.ascontiguousarray(ring_in, dtype=np.bool_),
                    )
                pad = int(math.floor(rad)) + 1
                xp = xs_[0] + step * np.arange(-pad, n_x + pad)
                yp = ys_[0] + step * np.arange(-pad, n_y + pad)
                io = np.floor((xp - om.x0) / om.cell).astype(np.int64)
                jo = np.floor((yp - om.y0) / om.cell).astype(np.int64)
                vi = (io >= 0) & (io < om.nx)
                vj = (jo >= 0) & (jo < om.ny)
                k = np.zeros((len(xp), len(yp)), dtype=bool)
                if vi.any() and vj.any():
                    vi_idx = np.flatnonzero(vi)
                    vj_idx = np.flatnonzero(vj)
                    iv = io[vi_idx]
                    jv = jo[vj_idx]
                    if (abs(om.cell - step) <= 1e-12
                            and vi_idx[-1] - vi_idx[0] + 1 == len(vi_idx)
                            and vj_idx[-1] - vj_idx[0] + 1 == len(vj_idx)
                            and iv[-1] - iv[0] + 1 == len(iv)
                            and jv[-1] - jv[0] + 1 == len(jv)
                            and (len(iv) < 2 or iv[1] == iv[0] + 1)
                            and (len(jv) < 2 or jv[1] == jv[0] + 1)):
                        k[vi_idx[0]:vi_idx[-1] + 1, vj_idx[0]:vj_idx[-1] + 1] = \
                            kept[iv[0]:iv[-1] + 1, jv[0]:jv[-1] + 1]
                    else:
                        k[np.ix_(vi_idx, vj_idx)] = kept[np.ix_(iv, jv)]
                k = _dilate_disc(k, rad)[pad:pad + n_x, pad:pad + n_y]
                return k & ring_in
            _gw_kv = getattr(om, '_kept_version', None) if (kept is not None and om is not None) else None
            _gw_key = (
                x0, y0, cell, nx, ny, sub, self.conservative, _cm, _er, gap,
                _rings_sig(rings),
                _gw_kv if kept is not None else False,
                (om.x0, om.y0, om.cell, om.nx, om.ny) if (kept is not None and om is not None) else None,
            )
            _gw_hit = _GIVE_WAY_CACHE.get(_gw_key) if (_gw_kv is not None or kept is None) else None
            if _gw_hit is not None:
                _GIVE_WAY_CACHE.move_to_end(_gw_key)
                _f_entry, _c_entry, _g_entry = _gw_hit
                if _f_entry is not None:
                    fi0, fi1, fj0, fj1, fmask = _f_entry
                    free[fi0:fi1, fj0:fj1] &= fmask
                if core is None:
                    return
                if _c_entry is not None:
                    ci0, ci1, cj0, cj1, cmask = _c_entry
                    core[ci0:ci1, cj0:cj1] &= cmask
                if _g_entry is not None:
                    _gave_way.append(_g_entry)
                return

            R = gap + _cm
            i0, i1, j0, j1 = _win(bx0 - R, bx1 + R, by0 - R, by1 + R,
                                  cell, nx, ny)
            _f_entry = None
            if i0 < i1 and j0 < j1:
                _fkeep = ~near(cxs[i0:i1], cys[j0:j1], cell, R)
                free[i0:i1, j0:j1] &= _fkeep
                _f_entry = (i0, i1, j0, j1, _fkeep)
            _c_entry = None
            _g_entry = None
            if core is not None:
                Rc = gap + _er
                ci0, ci1, cj0, cj1 = _win(bx0 - Rc, bx1 + Rc, by0 - Rc, by1 + Rc,
                                          fc, fnx, fny)
                if ci0 < ci1 and cj0 < cj1:
                    _ckeep = ~near(fxs[ci0:ci1], fys[cj0:cj1], fc, Rc)
                    core[ci0:ci1, cj0:cj1] &= _ckeep
                    _c_entry = (ci0, ci1, cj0, cj1, _ckeep)
                    _g_entry = (ci0, ci1, cj0, cj1,
                                near(fxs[ci0:ci1], fys[cj0:cj1], fc, gap))
                    _gave_way.append(_g_entry)
            if _gw_kv is not None or kept is None:
                global _GIVE_WAY_CACHE_BYTES
                _gw_val = (_f_entry, _c_entry, _g_entry)
                _gw_sz = _gw_entry_bytes(_gw_val)
                if _gw_sz <= _GIVE_WAY_CACHE_MAX_BYTES:
                    _old_gw = _GIVE_WAY_CACHE.pop(_gw_key, None)
                    if _old_gw is not None:
                        _GIVE_WAY_CACHE_BYTES -= _gw_entry_bytes(_old_gw)
                    _GIVE_WAY_CACHE[_gw_key] = _gw_val
                    _GIVE_WAY_CACHE_BYTES += _gw_sz
                    while (len(_GIVE_WAY_CACHE) > _GIVE_WAY_CACHE_LIMIT
                           or _GIVE_WAY_CACHE_BYTES > _GIVE_WAY_CACHE_MAX_BYTES):
                        _, _ev_gw = _GIVE_WAY_CACHE.popitem(last=False)
                        _GIVE_WAY_CACHE_BYTES -= _gw_entry_bytes(_ev_gw)

        higher = _higher_pours(pcb_data, zone, net_clearances=_nc)
        if higher and _higher_models is None:
            _higher_models = _resolve_higher(pcb_data, higher, hole_clearance=hole_clearance)
        _znc_c = _scoped_zone_nc(pcb_data, _ZONE_NC_ATTR, zone)
        for o in higher:
            rings = ([list(o.polygon)] + [list(h) for h in
                                          (getattr(o, 'holes', None) or ())
                                          if len(h) >= 3])
            oc = getattr(o, 'clearance', None)
            ogap = max(guard_base, oc if oc is not None else defaults.PLANE_ZONE_CLEARANCE,
                       _nc.get(o.net_id, 0.0),
                       (_znc_c.get(o.net_id, 0.0) if _znc_c else 0.0))
            if getattr(o, 'teardrop', False):
                # a teardrop fills its own small outline: given way to as
                # that outline, with no model of its own -- a board carries
                # them by the thousand, each a model of the whole board
                _give_way(None, None, rings, ogap)
                continue
            om, kept = _higher_models[id(o)]
            if not om.ok:
                # Unknown fill can occupy the entire outline, excluding holes.
                _give_way(None, None, rings, ogap)
            elif kept is not None:
                _give_way(kept, om, rings, ogap)

        # Label the fill into components. Two items are fill-connected iff
        # they touch the SAME component -- the whole parity fix. (No
        # anchor/flood step: seeding from the net's own copper is circular --
        # an isolated via's island contains the via.) Without scipy (KiCad's
        # bundled Python has none: the GUI's grader) a row-run union-find
        # labels the same components.
        if core is None:
            # conservative: `free` is already the core, 4-connected
            if _rust_fill_label_components is not None:
                self.labels, self._n = _rust_fill_label_components(
                    np.ascontiguousarray(free, dtype=np.bool_), False)
            elif _HAS_SCIPY:
                self.labels, self._n = _ndi.label(free)
            else:
                self.labels, self._n = _label_components(free)
            self._largest_comp = None
            self.ok = True
            return
        # Min-thickness OPENING (KiCad parity, #1608): KiCad's fill is the
        # core inflated by min_thickness/2, i.e. a union of discs of that
        # radius centred on the core, and two discs touch iff their centres
        # are within min_thickness. So two core cells are joined when they
        # are 8-adjacent (a diagonal step is cell*sqrt(2) <= min_thickness at
        # the model's cell = min_thickness/2; a coarser cell falls back to
        # 4-adjacency), and every join the labelling makes is one KiCad's
        # fill makes. A channel only slightly wider than min_thickness can
        # still hold no core cell centre (a missed join, never a false one).
        # The inflate joins two pieces of deflated fill whose discs overlap,
        # i.e. whose points are within 2 * deflate: the core grown by
        # (deflate - half a sample diagonal) touches 8-adjacently only then,
        # so the labelling of the grown core makes only joins KiCad makes.
        # Without room for that (a min_thickness under ~0.07) the core is
        # labelled as it is.
        rho = _er - fc * math.sqrt(2.0) / 2.0
        if rho > 0:
            links = _dilate_disc(core, rho / fc)
            eight = True
        else:
            links = core
            eight = fc * math.sqrt(2.0) <= 2.0 * _er + 1e-9
        _bridge_round_pinches(links, _carves, _clips, _outer_rings,
                              x0, y0, fc, _er)
        # (a pinch the bridge joins never runs through a higher pour's fill)
        for i0, i1, j0, j1, gm in _gave_way:
            links[i0:i1, j0:j1] &= ~gm
        if _rust_fill_label_components is not None:
            labels, self._n = _rust_fill_label_components(
                np.ascontiguousarray(links, dtype=np.bool_), bool(eight), int(sub))
        else:
            if _HAS_SCIPY:
                labels, self._n = _ndi.label(
                    links, structure=np.ones((3, 3), dtype=bool) if eight else None)
            else:
                labels, self._n = _label_components(links, eight=eight)
            if sub > 1:
                # a fill cell carries the largest core label among its samples
                _c = labels[0::sub, 0::sub].copy()
                for _a in range(sub):
                    for _b in range(sub):
                        if _a or _b:
                            np.maximum(_c, labels[_a::sub, _b::sub], out=_c)
                labels = _c
        # The inflate half: each fill cell within min_thickness/2 (plus half
        # a cell of sampling slack) of a core cell carries that core's label,
        # so a query at an item's edge still finds the fill lapping it. A
        # free cell no core cell reaches is a sliver KiCad's opening removes.
        labels = _spread_labels(labels, (mth / 2.0) / cell + 0.5)
        labels[~free] = 0
        self.labels = labels
        self._largest_comp_box = [1 if self._n == 1 else None]
        self.ok = True

    def largest_component(self) -> int:
        """Label id of the biggest fill component (the plane proper); 0 if none."""
        if not self.ok or self._n == 0:
            return 0
        box = getattr(self, '_largest_comp_box', None)
        if box is not None and box[0] is not None:
            return box[0]
        if self._n == 1:
            if box is not None:
                box[0] = 1
            return 1
        counts = np.bincount(self.labels.ravel())
        counts[0] = 0
        best = int(counts.argmax())
        if box is not None:
            box[0] = best
        else:
            self._largest_comp_box = [best]
        return best

    def query_component(self, x, y, size: float = 0.0) -> Optional[int]:
        """Fill component id at (x, y): >0 = a component, 0 = no fill there,
        None = outside this model's coverage (caller falls back). `size`
        widens the probe: an item of that diameter touches a component if
        any cell within size/2 (+1 cell slack) carries its label -- a via
        barrel whose CENTER cell is eroded still touches the fill that laps
        its edge; the nearest such cell answers. A CONSERVATIVE model ignores
        `size` and answers for the point's own cell: the nearest labelled
        cell in a widened window may be a component across a wall from the
        point."""
        if not self.ok:
            return None
        i = int((x - self.x0) / self.cell)
        j = int((y - self.y0) / self.cell)
        if not (0 <= i < self.nx and 0 <= j < self.ny):
            return None
        if getattr(self, 'conservative', False):
            size = 0.0
        r = int(math.ceil((size / 2.0) / self.cell)) + 1 if size > 0 else 0
        own = int(self.labels[i, j])
        if r == 0 or own:
            return own          # a labelled cell is its own nearest
        i0, i1 = max(0, i - r), min(self.nx, i + r + 1)
        j0, j1 = max(0, j - r), min(self.ny, j + r + 1)
        win = self.labels[i0:i1, j0:j1]
        ii, jj = np.nonzero(win)
        if ii.size == 0:
            return 0
        # the nearest labelled cell wins, ties to the smallest label
        # (deterministic). It used to be the smallest label in the window
        # (#1608): a pad in a pocket walled off from the flood took the
        # flood's label whenever the flood came within the window.
        d2 = (ii + i0 - i) ** 2 + (jj + j0 - j) ** 2
        near = d2 == d2.min()
        return int(win[ii[near], jj[near]].min())

    def nearest_component_point(self, x, y, comp, max_r_mm):
        """Board coords of the nearest cell carrying label `comp` within
        `max_r_mm` of (x, y). Returns (px, py, dist_mm) or None. Used by the
        fanout near-miss pour-track (#652): find where the plane's main fill
        component actually is, so a ball the fill stops short of can reach it
        with a short track instead of a via."""
        if not self.ok or comp <= 0:
            return None
        i = int((x - self.x0) / self.cell)
        j = int((y - self.y0) / self.cell)
        r = int(math.ceil(max_r_mm / self.cell)) + 1
        i0, i1 = max(0, i - r), min(self.nx, i + r + 1)
        j0, j1 = max(0, j - r), min(self.ny, j + r + 1)
        if i0 >= i1 or j0 >= j1:
            return None
        win = self.labels[i0:i1, j0:j1] == comp
        if not win.any():
            return None
        ii, jj = np.nonzero(win)
        px = self.x0 + (i0 + ii + 0.5) * self.cell
        py = self.y0 + (j0 + jj + 0.5) * self.cell
        d2 = (px - x) ** 2 + (py - y) ** 2
        # rounded before the argmin: a ball at a corner of the fill is
        # EQUALLY near two cells in exact arithmetic, and the last bit of
        # the squared distance otherwise chose its pour-direct stub (the
        # same board shifted in memory tapped the other way, #622 pose
        # gate 2026-09-08); equal stays equal and raster order decides
        k = int(np.round(d2, 9).argmin())
        d = math.sqrt(float(d2[k]))
        if d > max_r_mm:
            return None
        return (float(px[k]), float(py[k]), d)


def _net_pads(pcb_data, net):
    # A pad can be reassigned in place before the board rebuilds its net index.
    return (p for plist in pcb_data.pads_by_net.values() for p in plist
            if p.net_id == net)


def kept_fill(pcb_data, zone, m):
    """Memoize the islands kept by this geometry and the current net anchors."""
    if m is None or not m.ok:
        return None
    net, layer = zone.net_id, zone.layer
    anchors = (
        tuple((_copper_geo(v), via_on_layer(v, layer))
              for v in pcb_data.vias if v.net_id == net),
        tuple(_copper_geo(s) for s in pcb_data.segments
              if s.layer == layer and s.net_id == net),
        tuple((p.global_x, p.global_y, p.size_x, p.size_y, p.pad_type,
               p.drill, tuple(p.layers))
              for p in _net_pads(pcb_data, net)),
        tuple(_rings_sig([o.polygon] + list(getattr(o, 'holes', None) or ()))
              for o in (getattr(pcb_data, 'zones', None) or ())
              if o is not zone and o.layer == layer and o.net_id == net),
        getattr(zone, 'island_removal_mode', 0), getattr(zone, 'island_area_min', 0))
    memo = getattr(m, '_kept_memo', None)
    if memo is None or memo[0] != anchors:
        _kf_res = _kept_fill(pcb_data, zone, m)
        if _kf_res is None:
            m._kept_memo = (anchors, None)
            m._kept_version = ('none', m.x0, m.y0, m.cell, m.nx, m.ny)
        else:
            _kf_ro = np.ascontiguousarray(_kf_res, dtype=np.bool_)
            _kf_ro.setflags(write=False)
            m._kept_memo = (anchors, _kf_ro)
            m._kept_version = (
                'mask', m.x0, m.y0, m.cell, m.nx, m.ny,
                _kf_ro.shape,
                hashlib.blake2b(memoryview(_kf_ro), digest_size=16).digest(),
            )
        _zk_m = id(zone)
        with _MODEL_REGISTRY_LOCK:
            if _zk_m in _MODELS_BY_ZONE_ID:
                _MODELS_BY_ZONE_ID.move_to_end(_zk_m)
                _enforce_model_registry_budget_locked(keep_key=_zk_m)
    return m._kept_memo[1]


def _kept_fill(pcb_data, zone, m):
    """kept_fill, computed.

    KiCad removes an island of a pour that no item of its net touches
    (island_removal_mode 0, its default; mode 2 keeps one of at least
    island_area_min; mode 1 keeps all). Islands are the 8-connected
    pieces of the model's fill CELLS, not its core components: the core
    labelling misses a join at a pinch (never makes a false one), and an
    island split there would read as two, one of them touching nothing. Read
    this way such a piece is kept whole when KiCad keeps it; an island kept
    wrongly only takes more fill away from a pour below it. An island
    touching another pour of the same net on the layer is kept too."""
    if m is None or not getattr(m, 'ok', False):
        return None
    fill = m.labels > 0
    if not fill.any():
        return None
    mode = getattr(zone, 'island_removal_mode', 0) or 0
    # A no-net pour has no electrical anchors. KiCad skips island removal
    # when every polygon is isolated, including in minimum-area mode.
    if mode == 1 or zone.net_id == 0:
        return fill
    if _rust_fill_label_components is not None:
        lab, n = _rust_fill_label_components(
            np.ascontiguousarray(fill, dtype=np.bool_), True)
    elif _HAS_SCIPY:
        lab, n = _ndi.label(fill, structure=np.ones((3, 3), dtype=bool))
    else:
        lab, n = _label_components(fill, eight=True)
    if n == 0:
        return None
    hit = np.zeros(n + 1, dtype=bool)
    cell, x0, y0, nx, ny = m.cell, m.x0, m.y0, m.nx, m.ny

    def touch(bx0, by0, bx1, by1):
        i0 = max(0, int((bx0 - cell - x0) / cell))
        i1 = min(nx, int((bx1 + cell - x0) / cell) + 1)
        j0 = max(0, int((by0 - cell - y0) / cell))
        j1 = min(ny, int((by1 + cell - y0) / cell) + 1)
        if i0 < i1 and j0 < j1:
            hit[np.unique(lab[i0:i1, j0:j1])] = True
    nid, layer = zone.net_id, zone.layer
    for p in _net_pads(pcb_data, nid):
        if getattr(p, 'pad_type', '') == 'np_thru_hole':
            continue
        if not ((getattr(p, 'drill', 0) or 0) > 0
                or layer in (p.layers or ()) or '*.Cu' in (p.layers or ())):
            continue
        r = max(p.size_x, p.size_y) / 2.0
        touch(p.global_x - r, p.global_y - r, p.global_x + r, p.global_y + r)
    for v in getattr(pcb_data, 'vias', None) or ():
        if v.net_id == nid and via_on_layer(v, layer):
            r = v.size / 2.0
            touch(v.x - r, v.y - r, v.x + r, v.y + r)
    for s in getattr(pcb_data, 'segments', None) or ():
        if s.net_id != nid or s.layer != layer:
            continue
        n_ = max(1, int(math.ceil(math.hypot(s.end_x - s.start_x,
                                             s.end_y - s.start_y) / cell)))
        r = s.width / 2.0
        for k in range(n_ + 1):
            px = s.start_x + (s.end_x - s.start_x) * k / n_
            py = s.start_y + (s.end_y - s.start_y) * k / n_
            touch(px - r, py - r, px + r, py + r)
    for o in getattr(pcb_data, 'zones', None) or ():
        if (o is not zone and getattr(o, 'net_id', None) == nid
                and getattr(o, 'layer', None) == layer
                and len(getattr(o, 'polygon', None) or ()) >= 3):
            xs = [q[0] for q in o.polygon]
            ys = [q[1] for q in o.polygon]
            i0 = max(0, int((min(xs) - x0) / cell))
            i1 = min(nx, int((max(xs) - x0) / cell) + 2)
            j0 = max(0, int((min(ys) - y0) / cell))
            j1 = min(ny, int((max(ys) - y0) / cell) + 2)
            if i0 < i1 and j0 < j1:
                rings = [o.polygon] + list(getattr(o, 'holes', None) or ())
                cx_ = x0 + (np.arange(i0, i1) + 0.5) * cell
                cy_ = y0 + (np.arange(j0, j1) + 0.5) * cell
                ins = _rings_inside_rows(cx_, cy_, rings).T
                hit[np.unique(lab[i0:i1, j0:j1][ins])] = True
    if mode == 2:
        area_min = getattr(zone, 'island_area_min', 0.0) or 0.0
        hit |= np.bincount(lab.ravel(), minlength=n + 1) * cell * cell \
            >= area_min
    hit[0] = False
    kept = hit[lab]
    return kept if kept.any() else None


def board_edge_rule(pcb_data) -> float:
    """The copper-to-Edge.Cuts rule KiCad fills this board's zones at: the
    live board's declared `min_copper_edge_clearance` when PCBData was built
    from one (the #1187 channel, `live_rules_provider`, asked now: mid-plan
    the GUI's writeback pins it in pcbnew's memory and the file beside the
    board is still the original, as `kicad_fill_hole_clearance` reads the
    hole rule), else the board file's sibling .kicad_pro, the project KiCad's
    own refill reads: a declared 0 is 0 (KiCad pours to the edge), and a
    project that leaves the key out, or no project at all, is pcbnew's
    factory 0.5 (probed on kicad-cli 10.0.6, #1643). A PCBData with neither
    a source path nor a live board is no KiCad board, and reads 0.0."""
    path = getattr(pcb_data, 'source_path', '') or ''
    _live_v = None
    provider = getattr(pcb_data, 'live_rules_provider', None)
    if callable(provider):
        try:
            v = (provider() or {}).get('min_copper_edge_clearance')
        except Exception:                                       # noqa: BLE001
            v = None
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            try:
                _lv = float(v)
                if math.isfinite(_lv):
                    _live_v = max(0.0, _lv)
            except (TypeError, ValueError, OverflowError):
                pass
    # Codex P62-H4 & P63-H2: when an immutable destination project snapshot is
    # actively pinned on pcb_data, retain max(pinned_floor, live_floor) so
    # neither a weaker live provider (file publication) nor a weaker/absent
    # disk project (GUI live board) can lower the stricter applicable floor!
    try:
        from kicad_dru import get_pinned_project_snapshot as _pfm_pin
        _ps = _pfm_pin(pcb_data)
        if _ps is not None:
            _v = (_ps.get('board_rules') or {}).get('min_copper_edge_clearance')
            if isinstance(_v, (int, float)) and not isinstance(_v, bool):
                _pin_v = max(0.0, float(_v))
            else:
                _pin_v = KICAD_FACTORY_EDGE_CLEARANCE
            return max(_pin_v, _live_v) if _live_v is not None else _pin_v
    except Exception:
        pass
    if _live_v is not None:
        return _live_v
    if not path:
        return 0.0
    from fix_kicad_drc_settings import find_project
    try:
        with open(find_project(path), encoding='utf-8') as fh:
            rules = (((json.load(fh).get('board') or {}).get('design_settings') or {})
                     .get('rules') or {})
    except (OSError, ValueError, AttributeError):
        rules = {}
    v = rules.get('min_copper_edge_clearance')
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return max(0.0, float(v))
    return KICAD_FACTORY_EDGE_CLEARANCE


#: pcbnew's factory ``m_CopperEdgeClearance``: probed on kicad-cli 10.0.6, a
#: board whose project leaves ``min_copper_edge_clearance`` out (or that has
#: no project) fills 0.5 mm from Edge.Cuts.
KICAD_FACTORY_EDGE_CLEARANCE = 0.5


def _edge_gap(pcb_data, guard_base):
    # File-backed and live boards declare their edge rules independently.
    # Synthetic boards retain the fork's zone-clearance band around cutouts.
    if getattr(pcb_data, 'source_path', '') or callable(
            getattr(pcb_data, 'live_rules_provider', None)):
        return board_edge_rule(pcb_data)
    return guard_base


def _outer_rings_for_board(board_info):
    from check_drc import board_edge_geometry
    rings = board_edge_geometry(board_info)[1]
    if rings:
        return rings
    bounds = (getattr(board_info, 'parent_board_bounds', None)
              or getattr(board_info, 'board_bounds', None))
    if not bounds:
        return []
    x0, y0, x1, y1 = bounds
    return [[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]]


def set_board_net_clearances(pcb_data, net_clearances):
    """Publish the per-net class clearance map every fill model for this board
    should stamp at (#483 item 5).

    Call this once from whichever consumer resolved the map (route_planes and
    the repair entry points do), BEFORE any model is built. Models are cached
    and shared across consumers, so the map has to be a board property: two
    build sites (check_connected's zone credit, pcb_modification's fill
    anchors) have no config to thread it from, and they must not be handed a
    model stamped under different rules than the one that built it assumed.

    Changing an already-published map drops the model cache -- a model built
    under the old clearances predicts the wrong fill. Publishing the same map
    twice is free, so callers may call it unconditionally.
    """
    nc = {int(k): float(v) for k, v in (net_clearances or {}).items()
          if v}
    if (getattr(pcb_data, _NC_ATTR, None) or {}) == nc:
        return
    try:
        setattr(pcb_data, _NC_ATTR, nc)
    except Exception:
        return          # slotted/frozen board object: models stay flat-zc
    try:
        # Assign a fresh cache so a delegating CopperView keeps its own.
        setattr(pcb_data, _CACHE_ATTR, {})
        setattr(pcb_data, '_pfm_static_sig_cache', None)
    except (AttributeError, TypeError):
        pass
    if not getattr(pcb_data, '_isolated_fill', False):
        with _MODEL_REGISTRY_LOCK:
            for key, (owner, _) in list(_MODELS_BY_ZONE_ID.items()):
                if owner is pcb_data or (isinstance(owner, weakref.ReferenceType)
                                         and owner() is pcb_data):
                    _MODELS_BY_ZONE_ID.pop(key, None)
            for key, (_zref, owner) in list(_ZONE_OWNER_BY_ID.items()):
                if owner is pcb_data or (isinstance(owner, weakref.ReferenceType)
                                         and owner() is pcb_data):
                    _ZONE_OWNER_BY_ID.pop(key, None)


_PFM_GRID_CELL = 4.0


import contextlib as _pfm_contextlib


@_pfm_contextlib.contextmanager
def _pin_pfm_copper_grid(pcb_data):
    """Re-entrant read-only pin for `_get_pfm_copper_grid`: runs a fresh
    `fast_copper_geom_digest` on the FIRST lookup inside the outermost read-only
    call (`get_fill_models` / `get_zone_model` / `lookup_zone_model`) and reuses
    that verified grid for all nested zone/dependency lookups while list identity,
    lengths, tail, and `_copper_epoch` stay unchanged."""
    _d = getattr(pcb_data, '__dict__', None)
    if _d is None or _d.get('_pfm_digest_pin') is not None:
        yield
        return
    token = [None, None, None]  # [0]=(base_sig, grid_res), [1]=(base_sig, copper_digest), [2]=(pbn_sig, pad_grid_res)
    _d['_pfm_digest_pin'] = token
    try:
        yield
    finally:
        if _d.get('_pfm_digest_pin') is token:
            _d.pop('_pfm_digest_pin', None)


try:
    from grid_router import fast_copper_geom_digest as _PFM_FAST_COPPER_GEOM_DIGEST
    from grid_router import build_pfm_copper_grid_rs as _PFM_BUILD_COPPER_GRID_RS
    from grid_router import fast_pads_by_net_geom_digest as _PFM_FAST_PADS_DIGEST
except Exception:
    _PFM_FAST_COPPER_GEOM_DIGEST = None
    _PFM_BUILD_COPPER_GRID_RS = None
    _PFM_FAST_PADS_DIGEST = None
try:
    from grid_router import fast_foreign_copper_digest as _PFM_FAST_FOREIGN_COPPER_DIGEST
except Exception:
    _PFM_FAST_FOREIGN_COPPER_DIGEST = None
_PFM_FFCD_SUPPORTS_BBOX = False
if _PFM_FAST_FOREIGN_COPPER_DIGEST is not None:
    try:
        _PFM_FAST_FOREIGN_COPPER_DIGEST([], [], 0, '', None)
        _PFM_FFCD_SUPPORTS_BBOX = True
    except TypeError:
        _PFM_FFCD_SUPPORTS_BBOX = False
    except Exception:
        _PFM_FFCD_SUPPORTS_BBOX = False


def _pfm_copper_base_sig(pcb_data):
    segs = pcb_data.segments
    vias = pcb_data.vias
    stail = segs[-1] if segs else None
    vtail = vias[-1] if vias else None
    _pd = getattr(pcb_data, '__dict__', None)
    _tgen = _pd.get('_copper_trust_gen') if _pd is not None else None
    return (
        id(segs), len(segs), id(vias), len(vias),
        getattr(pcb_data, '_copper_epoch', 0), _tgen,
        (stail.start_x, stail.start_y, stail.end_x, stail.end_y,
         stail.layer, stail.width, stail.net_id,
         getattr(stail, 'graphic', False), getattr(stail, 'graphic_filled', False),
         getattr(stail, 'graphic_kind', None), getattr(stail, 'graphic_circle', None),
         getattr(stail, 'owner_ref', None)) if stail is not None else None,
        (vtail.x, vtail.y, vtail.size, getattr(vtail, 'drill', 0.0),
         vtail.net_id, getattr(vtail, 'via_type', None)) if vtail is not None else None,
    )


def _get_pfm_copper_digest(pcb_data, base_sig=None):
    """Return exact `fast_copper_geom_digest(segs, vias)` for `pcb_data`,
    reusing the pinned digest inside `_pin_pfm_copper_grid` (and the verified
    trust-scoped digest inside `_foreign_seg_arr_trust`) in O(1) so nested
    `_cached_model` / `_resolve_higher` / `_get_pfm_copper_grid` calls scan
    the board's copper at most ONCE."""
    _fcgd = _PFM_FAST_COPPER_GEOM_DIGEST
    if _fcgd is None:
        return None
    if base_sig is None:
        base_sig = _pfm_copper_base_sig(pcb_data)
    _pd = getattr(pcb_data, '__dict__', None)
    pin = _pd.get('_pfm_digest_pin') if _pd is not None else None
    if pin is not None and len(pin) >= 2 and pin[1] is not None and pin[1][0] == base_sig:
        return pin[1][1]
    _tgen = _pd.get('_copper_trust_gen') if _pd is not None else None
    _trust = bool(_pd.get('_foreign_seg_arr_trust', False)) if _pd is not None else False
    _trust = _trust and (_tgen is not None)
    if _trust:
        _tc = _pd.get('_pfm_digest_trust_cache')
        if _tc is not None and _tc[0] == base_sig and _tc[1] == _tgen:
            if pin is not None and len(pin) >= 2:
                pin[1] = (base_sig, _tc[2])
            return _tc[2]
    _cd = _fcgd(pcb_data.segments, pcb_data.vias)
    if _cd is not None:
        if pin is not None and len(pin) >= 2:
            pin[1] = (base_sig, _cd)
        if _trust:
            try:
                _pd['_pfm_digest_trust_cache'] = (base_sig, _tgen, _cd)
            except Exception:
                pass
    return _cd


def _get_pfm_copper_grid(pcb_data):
    """Cached 4mm spatial grid over pcb_data.segments (by layer) and pcb_data.vias,
    validated with exact geometry digest on top-level calls and reused O(1) inside
    synchronized `_foreign_seg_arr_trust` scopes via `_copper_trust_gen`."""
    segs = pcb_data.segments
    vias = pcb_data.vias
    base_sig = _pfm_copper_base_sig(pcb_data)
    _pd = getattr(pcb_data, '__dict__', None)
    pin = _pd.get('_pfm_digest_pin') if _pd is not None else None
    if pin is not None and pin[0] is not None and pin[0][0] == base_sig:
        return pin[0][1]
    cached = _pd.get('_pfm_copper_grid_cache') if _pd is not None else getattr(pcb_data, '_pfm_copper_grid_cache', None)
    _tgen = _pd.get('_copper_trust_gen') if _pd is not None else None
    _trust = (bool(_pd.get('_foreign_seg_arr_trust', False)) if _pd is not None else False) and (_tgen is not None)
    if _trust and cached is not None and len(cached) >= 4 and cached[0] == base_sig and cached[3] == _tgen:
        if pin is not None:
            pin[0] = (base_sig, cached[1])
        return cached[1]
    _fcgd = _PFM_FAST_COPPER_GEOM_DIGEST
    if _fcgd is not None:
        _cd = _get_pfm_copper_digest(pcb_data, base_sig)
        full_sig = base_sig + (_cd,) if _cd is not None else None
    else:
        full_sig = base_sig + (
            tuple((s.net_id, s.layer, s.start_x, s.start_y, s.end_x, s.end_y, s.width) for s in segs),
            tuple((v.net_id, v.x, v.y, v.size, getattr(v, 'drill', 0.0)) for v in vias),
        )
    if full_sig is not None and cached is not None and cached[2] == full_sig:
        if _trust:
            try:
                pcb_data._pfm_copper_grid_cache = (base_sig, cached[1], full_sig, _tgen)
            except Exception:
                pass
        if pin is not None:
            pin[0] = (base_sig, cached[1])
        return cached[1]

    res = (_PFM_BUILD_COPPER_GRID_RS(segs, vias, _PFM_GRID_CELL)
           if _PFM_BUILD_COPPER_GRID_RS is not None else None)
    if res is None:
        inv = 1.0 / _PFM_GRID_CELL
        _floor = math.floor
        seg_grid = {}
        via_grid = {}
        max_sr = 0.0
        max_vr = 0.0
        for idx, s in enumerate(segs):
            sr = max(0.0, (s.width or 0.0) * 0.5)
            if sr > max_sr:
                max_sr = sr
            x1, x2 = s.start_x, s.end_x
            y1, y2 = s.start_y, s.end_y
            sx0, sx1 = (x1, x2) if x1 <= x2 else (x2, x1)
            sy0, sy1 = (y1, y2) if y1 <= y2 else (y2, y1)
            rec = (idx, s, s.net_id, sx0, sx1, sy0, sy1, sr)
            sl = s.layer
            for cx in range(_floor((sx0 - sr) * inv), _floor((sx1 + sr) * inv) + 1):
                for cy in range(_floor((sy0 - sr) * inv), _floor((sy1 + sr) * inv) + 1):
                    seg_grid.setdefault((sl, cx, cy), []).append(rec)
        for idx, v in enumerate(vias):
            vr = max(0.0, v.size or 0.0, getattr(v, 'drill', 0.0) or 0.0) * 0.5
            if vr > max_vr:
                max_vr = vr
            vx, vy = v.x, v.y
            rec = (idx, v, v.net_id, vx, vy, vr)
            for cx in range(_floor((vx - vr) * inv), _floor((vx + vr) * inv) + 1):
                for cy in range(_floor((vy - vr) * inv), _floor((vy + vr) * inv) + 1):
                    via_grid.setdefault((cx, cy), []).append(rec)
        res = (seg_grid, via_grid, max_sr, max_vr)
    try:
        pcb_data._pfm_copper_grid_cache = (base_sig, res, full_sig, _tgen if full_sig is not None else None)
    except Exception:
        pass
    if pin is not None:
        pin[0] = (base_sig, res)
    return res


def _foreign_copper(pcb_data, net_id, layer, bbox=None, margin=0.0):
    """Foreign vias and tracks with copper on the zone's layer, optionally
    filtered to items whose copper/drill extent + `margin` can intersect `bbox`."""
    if bbox is None:
        return ([v for v in pcb_data.vias if (not net_id or v.net_id != net_id) and via_on_layer(v, layer)],
                [s for s in pcb_data.segments
                 if (not net_id or s.net_id != net_id) and s.layer == layer])
    bx0, by0, bx1, by1 = bbox
    m = margin
    seg_grid, via_grid, max_sr, max_vr = _get_pfm_copper_grid(pcb_data)
    inv = 1.0 / _PFM_GRID_CELL
    _floor = math.floor

    v_hits = []
    if via_grid:
        vx0 = _floor((bx0 - m - max_vr) * inv)
        vx1 = _floor((bx1 + m + max_vr) * inv)
        vy0 = _floor((by0 - m - max_vr) * inv)
        vy1 = _floor((by1 + m + max_vr) * inv)
        seen_v = set() if (vx1 > vx0 or vy1 > vy0) else None
        for cx in range(vx0, vx1 + 1):
            for cy in range(vy0, vy1 + 1):
                bucket = via_grid.get((cx, cy))
                if not bucket:
                    continue
                for idx, v, vnid, vx, vy, vr0 in bucket:
                    if net_id and vnid == net_id:
                        continue
                    if seen_v is not None:
                        if idx in seen_v:
                            continue
                        seen_v.add(idx)
                    vr = vr0 + m
                    if vx + vr < bx0 or vx - vr > bx1 or vy + vr < by0 or vy - vr > by1:
                        continue
                    if not via_on_layer(v, layer):
                        continue
                    v_hits.append((idx, v))
        if len(v_hits) > 1:
            v_hits.sort(key=lambda t: t[0])
    vias_out = [v for _, v in v_hits]

    s_hits = []
    if seg_grid:
        sx0_c = _floor((bx0 - m - max_sr) * inv)
        sx1_c = _floor((bx1 + m + max_sr) * inv)
        sy0_c = _floor((by0 - m - max_sr) * inv)
        sy1_c = _floor((by1 + m + max_sr) * inv)
        seen_s = set() if (sx1_c > sx0_c or sy1_c > sy0_c) else None
        for cx in range(sx0_c, sx1_c + 1):
            for cy in range(sy0_c, sy1_c + 1):
                bucket = seg_grid.get((layer, cx, cy))
                if not bucket:
                    continue
                for idx, s, snid, sx0, sx1, sy0, sy1, sr0 in bucket:
                    if net_id and snid == net_id:
                        continue
                    if seen_s is not None:
                        if idx in seen_s:
                            continue
                        seen_s.add(idx)
                    sr = sr0 + m
                    if sx1 + sr < bx0 or sx0 - sr > bx1 or sy1 + sr < by0 or sy0 - sr > by1:
                        continue
                    s_hits.append((idx, s))
        if len(s_hits) > 1:
            s_hits.sort(key=lambda t: t[0])
    segs_out = [s for _, s in s_hits]
    return (vias_out, segs_out)


def _zone_sig(zone):
    return (zone.net_id, zone.layer, zone.clearance, zone.min_thickness,
            getattr(zone, 'priority', 0), getattr(zone, 'teardrop', False),
            getattr(zone, 'island_removal_mode', 0), getattr(zone, 'island_area_min', 0),
            _rings_sig([zone.polygon] + list(getattr(zone, 'holes', None) or ())))


def _static_sig(pcb_data, zone):
    """Immutable snapshots of the rules, pads, outlines and keepouts."""
    bi = pcb_data.board_info
    _zsig = _zone_sig(zone)
    _nc_base = tuple(sorted((getattr(pcb_data, _NC_ATTR, None) or {}).items()))
    _z_lyr_sig = getattr(zone, 'layer', None)
    _pnc_s = _scoped_layer_sig(pcb_data, _PAIR_NC_ATTR, _z_lyr_sig)
    _vnc_s = _scoped_layer_sig(pcb_data, _VIA_NC_ATTR, _z_lyr_sig)
    _tnc_s = _scoped_layer_sig(pcb_data, _TRK_NC_ATTR, _z_lyr_sig)
    _padnc_s = _scoped_layer_sig(pcb_data, _PAD_NC_ATTR, _z_lyr_sig)
    _znc_s = _scoped_layer_sig(pcb_data, _ZONE_NC_ATTR, _z_lyr_sig)
    _ponc_s = _scoped_layer_sig(pcb_data, _PAD_OBJ_NC_ATTR, _z_lyr_sig)
    _vonc_s = _scoped_layer_sig(pcb_data, _VIA_OBJ_NC_ATTR, _z_lyr_sig)
    _honc_s = _scoped_layer_sig(pcb_data, _HOLE_OBJ_NC_ATTR, _z_lyr_sig)
    _nc_items = (
        (_nc_base, _pnc_s, _vnc_s, _tnc_s, _padnc_s, _znc_s, _ponc_s, _vonc_s, _honc_s)
        if (_pnc_s or _vnc_s or _tnc_s or _padnc_s or _znc_s or _ponc_s or _vonc_s or _honc_s) else _nc_base
    )
    _z_edge_c1 = float((getattr(pcb_data, _ZONE_EDGE_ATTR, None) or {}).get((getattr(zone, 'net_id', None), _z_lyr_sig), 0.0) or 0.0)
    _eg_raw1 = _edge_gap(pcb_data, None)
    _eg = _eg_raw1 if _z_edge_c1 <= 0.0 else (max(_eg_raw1, _z_edge_c1) if _eg_raw1 is not None else _z_edge_c1)
    _hc = kicad_fill_hole_clearance(pcb_data)
    _pbn = pcb_data.pads_by_net
    _n_pads = sum(len(pl) for pl in _pbn.values())
    _bb_skey = getattr(bi, 'board_bounds', None)
    _ko_len = len(getattr(bi, 'keepouts', None) or ())
    # Codex P91-M1 & P91-H6: include per-layer padstack overrides (`_layer_specs` and
    # `_layer_polygons`) in EVERY static signature and fast-cache key!
    _pad_layer_ov_sig = tuple(
        (net, idx_p,
         tuple(sorted((getattr(p, '_layer_specs', None) or {}).items())),
         tuple((_lk, _rings_sig(_lv)) for _lk, _lv in sorted((getattr(p, '_layer_polygons', None) or {}).items())))
        for net, plist in _pbn.items()
        for idx_p, p in enumerate(plist)
        if getattr(p, '_layer_specs', None) or getattr(p, '_layer_polygons', None)
    )
    _pd_ss = getattr(pcb_data, '__dict__', None)
    if _pd_ss is not None and _pd_ss.get('_pfm_immutable_view', False):
        _imm_key = (id(bi), id(_pbn), _n_pads, _bb_skey, _eg, _hc,
                    env_knobs.NO_FILL_NETCLASS, _nc_items, _ko_len, _pad_layer_ov_sig)
        _imm_c = _pd_ss.get('_pfm_imm_static_sig')
        if _imm_c is not None and _imm_c[0] == _imm_key:
            return (_zsig,) + _imm_c[1]
    else:
        _imm_key = None
    _pdig = (_PFM_FAST_PADS_DIGEST(_pbn) if _PFM_FAST_PADS_DIGEST is not None else None)
    _skey = (id(bi), id(_pbn), _n_pads, _pdig, _bb_skey, _eg, _hc,
             env_knobs.NO_FILL_NETCLASS, _nc_items, _ko_len, _pad_layer_ov_sig) if _pdig is not None else None
    _scache = getattr(pcb_data, '_pfm_static_sig_cache', None)
    if _skey is not None and _scache is not None and _scache[0] == _skey:
        _base_static = _scache[1]
    else:
        pads = tuple(
            (net, p.net_id, p.global_x, p.global_y, p.size_x, p.size_y,
             p.shape, p.pad_type, p.drill, tuple(p.layers),
             getattr(p, 'rect_rotation', 0), getattr(p, 'local_clearance', 0),
             getattr(p, 'hole_x', None), getattr(p, 'hole_y', None),
             getattr(p, 'drill_w', 0), getattr(p, 'drill_h', 0),
             getattr(p, 'rotation', 0), _rings_sig(getattr(p, 'polygons', None)),
             tuple(sorted((getattr(p, '_layer_specs', None) or {}).items())),
             tuple((_lk, _rings_sig(_lv)) for _lk, _lv in sorted((getattr(p, '_layer_polygons', None) or {}).items())))
            for net, plist in _pbn.items() for p in plist)
        keepouts = tuple(
            (tuple(sorted(ko.get('layers') or ())),
             _rings_sig([ko.get('polygon') or []] + list(ko.get('holes') or [])))
            for ko in getattr(bi, 'keepouts', None) or ()
            if not ko.get('copper_pour_allowed', True))
        _base_static = (pads, keepouts, _rings_sig(_outer_rings_for_board(bi)),
                        _rings_sig(getattr(bi, 'board_cutouts', None)),
                        _rings_sig(getattr(bi, 'board_edge_contours', None)),
                        _eg, _hc, env_knobs.NO_FILL_NETCLASS, _nc_items)
        try:
            setattr(pcb_data, '_pfm_static_sig_cache', (_skey, _base_static))
        except (AttributeError, TypeError):
            pass
    if _imm_key is not None and _pd_ss is not None:
        _pd_ss['_pfm_imm_static_sig'] = (_imm_key, _base_static)
    return (_zsig,) + _base_static


def _static_sig_legacy_unused(pcb_data, zone):
    bi = pcb_data.board_info
    pads = tuple(
        (net, p.net_id, p.global_x, p.global_y, p.size_x, p.size_y,
         p.shape, p.pad_type, p.drill, tuple(p.layers),
         getattr(p, 'rect_rotation', 0), getattr(p, 'local_clearance', 0),
         getattr(p, 'hole_x', None), getattr(p, 'hole_y', None),
         getattr(p, 'drill_w', 0), getattr(p, 'drill_h', 0),
         getattr(p, 'rotation', 0), _rings_sig(getattr(p, 'polygons', None)))
        for net, plist in pcb_data.pads_by_net.items() for p in plist)
    keepouts = tuple(
        (tuple(sorted(ko.get('layers') or ())),
         _rings_sig([ko.get('polygon') or []] + list(ko.get('holes') or [])))
        for ko in getattr(bi, 'keepouts', None) or ()
        if not ko.get('copper_pour_allowed', True))
    return (_zone_sig(zone), pads, keepouts, _rings_sig(_outer_rings_for_board(bi)),
            _rings_sig(getattr(bi, 'board_cutouts', None)),
            _rings_sig(getattr(bi, 'board_edge_contours', None)),
            (_edge_gap(pcb_data, None), float((getattr(pcb_data, _ZONE_EDGE_ATTR, None) or {}).get((getattr(zone, 'net_id', None), getattr(zone, 'layer', None)), 0.0) or 0.0)), kicad_fill_hole_clearance(pcb_data),
            env_knobs.NO_FILL_NETCLASS,
            tuple(sorted((getattr(pcb_data, _NC_ATTR, None) or {}).items())))


def _resolve_higher(pcb_data, higher, *, register=True, hole_clearance=None):
    """Build the transitive pour dependencies highest first, once per zone."""
    needed = {}
    pending = list(higher)
    while pending:
        other = pending.pop()
        if id(other) in needed or getattr(other, 'teardrop', False):
            continue
        needed[id(other)] = other
        pending.extend(_higher_pours(pcb_data, other))
    resolved = {}
    with _pin_pfm_copper_grid(pcb_data):
        for other in sorted(needed.values(), key=lambda z: z.priority, reverse=True):
            model = _cached_model(pcb_data, other, resolved, register=register, hole_clearance=hole_clearance)
            resolved[id(other)] = (model, kept_fill(pcb_data, other, model))
    return resolved


def _cached_model(pcb_data, zone, resolved=None, *, register=True, hole_clearance=None):
    cache = getattr(pcb_data, _CACHE_ATTR, None)
    if cache is None:
        cache = {}
        try:
            setattr(pcb_data, _CACHE_ATTR, cache)
        except (AttributeError, TypeError):
            pass
    higher = _higher_pours(pcb_data, zone)
    if higher and resolved is None:
        resolved = _resolve_higher(pcb_data, higher, register=register, hole_clearance=hole_clearance)
    # A changed island/anchor can alter lower pours even if their own
    # foreign copper stayed put. Each new kept mask gets a new version.
    deps = tuple((_zone_sig(o), None if getattr(o, 'teardrop', False)
                  else getattr(resolved[id(o)][0], '_kept_version', None))
                 for o in higher)
    _hc_key = None if hole_clearance is None else round(float(hole_clearance), 6)
    key = (zone.net_id, zone.layer, id(zone)) if _hc_key is None else (zone.net_id, zone.layer, id(zone), ('hc', _hc_key))
    model = cache.get(key)
    _ssig = _static_sig(pcb_data, zone)
    if _hc_key is not None:
        _ssig = (_ssig, ('hc', _hc_key))
    _fast_sig = None
    _skip_cold_digest = (
        model is None
        and getattr(pcb_data, '_isolated_fill', False)
        and not getattr(pcb_data, '_pfm_immutable_view', False)
    )
    if not _skip_cold_digest and _PFM_FAST_COPPER_GEOM_DIGEST is not None:
        _cd = _get_pfm_copper_digest(pcb_data)
        if _cd is not None:
            _fast_sig = (_ssig, _cd, deps)
            if model is not None and getattr(model, '_fast_board_sig', None) == _fast_sig:
                return model
    # Wave 40C: Per-(zone_net_id, zone_layer) Rust foreign-copper structural digest.
    # Same-net edits and off-layer segment edits leave this digest invariant, avoiding
    # _get_pfm_copper_grid + _foreign_copper + tuple(_copper_geo) on both PCBData and CopperView.
    # C1 guard: only enter for exact Python int net_ids in signed 64-bit range (or None -> 0);
    # never coerce non-int or >i64 net_ids.
    _zfb = _zone_foreign_bounds(pcb_data, zone, hole_clearance=hole_clearance)
    _ff_sig = None
    if _PFM_FAST_FOREIGN_COPPER_DIGEST is not None:
        _raw_znid = zone.net_id
        if _raw_znid is None:
            _znid = 0
        elif type(_raw_znid) is int and -9223372036854775808 <= _raw_znid <= 9223372036854775807:
            _znid = _raw_znid
        else:
            _znid = None
        _zlyr = zone.layer
        if _znid is not None and type(_zlyr) is str:
            if _PFM_FFCD_SUPPORTS_BBOX:
                try:
                    _fcd = _PFM_FAST_FOREIGN_COPPER_DIGEST(
                        pcb_data.segments, pcb_data.vias, _znid, _zlyr, _zfb
                    )
                    _fcd_zfb = _zfb
                except TypeError:
                    _fcd = _PFM_FAST_FOREIGN_COPPER_DIGEST(
                        pcb_data.segments, pcb_data.vias, _znid, _zlyr
                    )
                    _fcd_zfb = None
            else:
                _fcd = _PFM_FAST_FOREIGN_COPPER_DIGEST(
                    pcb_data.segments, pcb_data.vias, _znid, _zlyr
                )
                _fcd_zfb = None
            if _fcd is not None:
                _ff_sig = (_ssig, _fcd_zfb, _fcd, deps)
                if model is not None and getattr(model, '_foreign_fast_sig', None) == _ff_sig:
                    if _fast_sig is not None:
                        model._fast_board_sig = _fast_sig
                    return model
                if model is None:
                    _cur = getattr(pcb_data, '_base', None)
                    _seen_bases = {id(pcb_data)}
                    _hops = 0
                    while _cur is not None and id(_cur) not in _seen_bases and _hops < 8:
                        _seen_bases.add(id(_cur))
                        _hops += 1
                        _bcache = getattr(_cur, _CACHE_ATTR, None)
                        if _bcache is not None:
                            _cand = _bcache.get(key)
                            if _cand is not None and getattr(_cand, '_foreign_fast_sig', None) == _ff_sig:
                                _reused = _shallow_copy_model(_cand, zone, getattr(_cand, '_signature', None))
                                _reused._foreign_fast_sig = _ff_sig
                                if _fast_sig is not None:
                                    _reused._fast_board_sig = _fast_sig
                                cache[key] = _reused
                                return _reused
                        _cur = getattr(_cur, '_base', None)
    if _zfb is not None:
        _fc_items = _foreign_copper(pcb_data, zone.net_id, zone.layer,
                                    bbox=_zfb[:4], margin=_zfb[4])
    else:
        _fc_items = _foreign_copper(pcb_data, zone.net_id, zone.layer)
    foreign = tuple(_copper_geo(it) for items in _fc_items for it in items)
    # C2: Include foreign filled graphic shapes on zone.layer even when their perimeter
    # segments lie outside the zone's expanded bounding box.
    from check_drc import filled_graphic_shapes as _fg_shapes
    _fg_sig = tuple(
        (sh.net_id, sh.ring, sh.circle, tuple(s.width for s in sh.members))
        for sh in _fg_shapes(pcb_data)
        if sh.layer == zone.layer and (not zone.net_id or sh.net_id != zone.net_id)
    )
    sig = (_ssig, foreign, deps, _fg_sig)
    if model is not None and getattr(model, '_signature', None) == sig:
        if _fast_sig is not None:
            model._fast_board_sig = _fast_sig
        if _ff_sig is not None:
            model._foreign_fast_sig = _ff_sig
    if model is None or getattr(model, '_signature', None) != sig:
        # Read-only signature-verified read-through across CopperView._base:
        # reuses the immutable labels grid via an isolated shallow wrapper so
        # the view never mutates _base's cache, _kept_memo/_kept_version, or
        # the zone-identity registry (_isolated_fill remains intact).
        _reused = None
        _cur = getattr(pcb_data, '_base', None)
        _seen_bases = {id(pcb_data)}
        _hops = 0
        while _cur is not None and id(_cur) not in _seen_bases and _hops < 8:
            _seen_bases.add(id(_cur))
            _hops += 1
            _bcache = getattr(_cur, _CACHE_ATTR, None)
            if _bcache is not None:
                _cand = _bcache.get(key)
                if _cand is not None and getattr(_cand, '_signature', None) == sig:
                    _reused = _shallow_copy_model(_cand, zone, sig)
                    break
            _cur = getattr(_cur, '_base', None)
        if _reused is not None:
            model = _reused
            if _fast_sig is not None:
                model._fast_board_sig = _fast_sig
            if _ff_sig is not None:
                model._foreign_fast_sig = _ff_sig
            cache[key] = model
        else:
            model = (ZoneFillModel(pcb_data, zone, _higher_models=resolved)
                     if hole_clearance is None else
                     ZoneFillModel(pcb_data, zone, _higher_models=resolved, hole_clearance=hole_clearance))
            model._signature = sig
            if _fast_sig is not None:
                model._fast_board_sig = _fast_sig
            if _ff_sig is not None:
                model._foreign_fast_sig = _ff_sig
            model._zone = zone  # keep the registry's identity key valid
            cache[key] = model
            if register:
                with _MODEL_REGISTRY_LOCK:
                    _is_reg = (id(zone) in _MODELS_BY_ZONE_ID or id(zone) in _ZONE_OWNER_BY_ID)
                if _is_reg:
                    _register_model(pcb_data, zone, model)
    return model


def _shallow_copy_model(src, zone, sig):
    """Lightweight isolated view of an immutable ZoneFillModel sharing its
    read-only `labels` array while keeping independent `_kept_memo`/`_kept_version`
    slots (reassigned, never mutated in place by `kept_fill`)."""
    m = ZoneFillModel.__new__(ZoneFillModel)
    m.ok = src.ok
    m.conservative = src.conservative
    if src.ok:
        m.x0 = src.x0
        m.y0 = src.y0
        m.cell = src.cell
        m.nx = src.nx
        m.ny = src.ny
        m.labels = src.labels
        m._n = src._n
        box = getattr(src, '_largest_comp_box', None)
        if box is None:
            box = [getattr(src, '_largest_comp', None)]
            src._largest_comp_box = box
        m._largest_comp_box = box
    _km = getattr(src, '_kept_memo', None)
    if _km is not None:
        m._kept_memo = _km
        m._kept_version = getattr(src, '_kept_version', None)
    m._signature = sig
    m._zone = zone
    return m


def get_fill_models(pcb_data, net_id):
    """Cached ZoneFillModels for a net's zones, keyed on the PCBData object.
    Returns {} when the net has no zones. A cached model is rebuilt when the
    board's foreign copper has changed since it was stamped
    (including changes in place), or its rules or pour dependencies change."""
    out = {}
    zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
             if z.net_id == net_id and z.polygon]
    with _pin_pfm_copper_grid(pcb_data):
        for z in zones:
            m = _cached_model(pcb_data, z)
            if m.ok:
                out.setdefault(z.layer, []).append(m)
    return out


class CopperView:
    """`base` read through another copper set, with fill models of its own.

    Models are cached ON the board object (`_CACHE_ATTR`) and built from
    whatever copper the board carries when a zone is first consulted. So two
    grades of one board in different copper states, "before" and "after" a
    run, would share one fill: the first state's. A view carries its own
    `segments`, `vias` and model cache; everything else (nets, pads, zones,
    board_info) is the base board's. Its models are not registered for the
    zone-object lookup (`lookup_zone_model`) either, so grading a view never
    changes what a later consumer of the real board reads."""

    _isolated_fill = True

    def __init__(self, base, segments, vias):
        self._base = base
        self.segments = list(segments)
        self.vias = list(vias)
        setattr(self, _CACHE_ATTR, {})
        self._wave86_pin_owner = getattr(base, '_wave86_pin_owner', None) or base

    def __getattr__(self, name):
        return getattr(self._base, name)


def _register_model(pcb_data, zone, model):
    if getattr(pcb_data, '_isolated_fill', False):
        return
    # Keep the original board available to the zone-only reader without
    # retaining an entire parsed board for the lifetime of the registry.
    try:
        board_ref = weakref.ref(pcb_data)
    except TypeError:
        # Lightweight board adapters (e.g. SimpleNamespace) cannot be weak-referenced;
        # hold a bounded LRU reference so lookup_zone_model still refreshes on edits.
        board_ref = pcb_data
    try:
        zone_ref = weakref.ref(zone)
    except TypeError:
        zone_ref = None
    key = id(zone)
    with _MODEL_REGISTRY_LOCK:
        _ZONE_OWNER_BY_ID[key] = (zone_ref, board_ref)
        _ZONE_OWNER_BY_ID.move_to_end(key)
        if len(_ZONE_OWNER_BY_ID) > _ZONE_OWNER_LIMIT:
            for _zk, (_zr, _br) in list(_ZONE_OWNER_BY_ID.items()):
                if _zk == key:
                    continue
                if ((isinstance(_zr, weakref.ReferenceType) and _zr() is None)
                        or (isinstance(_br, weakref.ReferenceType) and _br() is None)):
                    _ZONE_OWNER_BY_ID.pop(_zk, None)
            while len(_ZONE_OWNER_BY_ID) > _ZONE_OWNER_LIMIT:
                _ZONE_OWNER_BY_ID.popitem(last=False)
        _MODELS_BY_ZONE_ID[key] = (board_ref, model)
        _MODELS_BY_ZONE_ID.move_to_end(key)
        _enforce_model_registry_budget_locked(keep_key=key)


def get_zone_model(pcb_data, zone, hole_clearance=None):
    """Cached ZoneFillModel for ONE zone object (see get_fill_models)."""
    with _pin_pfm_copper_grid(pcb_data):
        if hole_clearance is None:
            m = _cached_model(pcb_data, zone)
            _register_model(pcb_data, zone, m)
        else:
            m = _cached_model(pcb_data, zone, register=False, hole_clearance=hole_clearance)
    return m if m.ok else None


#: pcbnew's factory ``m_HoleClearance`` (probed on 10.0.3: a fresh BOARD()
#: reads 0.25), which KiCad fills and grades at when the project leaves
#: ``min_hole_clearance`` out.
KICAD_FACTORY_HOLE_CLEARANCE = 0.25


def kicad_fill_hole_clearance(pcb_data) -> float:
    """The copper-to-hole clearance KiCad's filler keeps from a foreign drill
    on this board, as KiCad reads it (#1608): the live board's declared rule,
    else the sibling project's ``rules.min_hole_clearance`` -- a declared 0
    is 0, KiCad pours to the hole wall -- else pcbnew's factory 0.25 (a board
    with no project, or a project that leaves the key out). Probed on
    10.0.3. The default ZoneFillModel stamps at it."""
    try:
        from obstacle_map import _live_hole_rule, _file_hole_floor
        live = _live_hole_rule(pcb_data)
        if live is not None:
            return max(0.0, float(live))
        path = getattr(pcb_data, 'source_path', '') or ''
        try:
            from kicad_dru import get_pinned_project_snapshot as _pfm_pin_h
            _ps_h = _pfm_pin_h(pcb_data, path)
            if _ps_h is not None:
                _hv = (_ps_h.get('board_rules') or {}).get('min_hole_clearance')
                if isinstance(_hv, (int, float)) and not isinstance(_hv, bool):
                    return max(0.0, float(_hv))
                return KICAD_FACTORY_HOLE_CLEARANCE
        except Exception:
            pass
        if path:
            rule, _origin = _file_hole_floor(path)
            if rule is not None:
                return max(0.0, float(rule))
    except Exception:                                           # noqa: BLE001
        pass
    return KICAD_FACTORY_HOLE_CLEARANCE


def channel_fill_model(pcb_data, zone, margin):
    """`zone`'s fill as it would be with one more route beside every foreign
    item: each foreign net carved `margin` wider than its rule (a removal
    pass gives the route's half-width plus its clearance), so a neck between
    two foreign items a single later track could sever reads as cut. Built
    for `pcb_data`'s copper, never cached on the board. None when no model
    can be built (the caller then has no such reading)."""
    if not margin or margin <= 0:
        return None
    base = dict(getattr(pcb_data, _NC_ATTR, None) or {})
    zc = zone.clearance if zone.clearance is not None \
        else defaults.PLANE_ZONE_CLEARANCE
    own = zone.net_id
    nc = {nid: max(zc, base.get(nid, 0.0)) + margin
          for nid in list((getattr(pcb_data, 'nets', None) or {}).keys()) + [0]
          if nid != own}
    if own in base:
        nc[own] = base[own]
    m = ZoneFillModel(pcb_data, zone, net_clearances=nc)
    return m if m.ok else None


def lookup_zone_model(zone):
    """Read a registered zone, refreshing or rebuilding its model while its
    owning board is live even after heavy-model eviction/clearing (Codex H2/M5)."""
    key = id(zone)
    board_ref = None
    model = None
    with _MODEL_REGISTRY_LOCK:
        entry = _MODELS_BY_ZONE_ID.get(key)
        if entry is not None:
            board_ref, model = entry
            _MODELS_BY_ZONE_ID.move_to_end(key)
        else:
            owner_ent = _ZONE_OWNER_BY_ID.get(key)
            if owner_ent is not None:
                zref, bref = owner_ent
                if isinstance(zref, weakref.ReferenceType):
                    if zref() is zone:
                        board_ref = bref
                        _ZONE_OWNER_BY_ID.move_to_end(key)
                    else:
                        _ZONE_OWNER_BY_ID.pop(key, None)
                else:
                    cand_board = bref() if isinstance(bref, weakref.ReferenceType) else bref
                    if cand_board is not None and any(
                        z is zone for z in (getattr(cand_board, 'zones', None) or ())
                    ):
                        board_ref = bref
                        _ZONE_OWNER_BY_ID.move_to_end(key)
                    elif cand_board is None:
                        _ZONE_OWNER_BY_ID.pop(key, None)
    if board_ref is None and model is None:
        return None
    board = board_ref() if isinstance(board_ref, weakref.ReferenceType) else board_ref
    if board is not None:
        with _pin_pfm_copper_grid(board):
            model = _cached_model(board, zone)
            _register_model(board, zone, model)
    return model if (model is not None and model.ok) else None

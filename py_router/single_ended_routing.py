"""
Single-ended net routing functions.

Routes individual nets using A* pathfinding on a grid obstacle map.
"""
from __future__ import annotations

import env_knobs

# Runtime CLI override for parallel dual-frontier A* (GitHub #22).
# None = defer to KICAD_PARALLEL_FRONTIERS env var (default enabled).
_PARALLEL_FRONTIERS_OVERRIDE = None


def set_parallel_frontiers_override(enabled):
    """Set CLI override for parallel dual-frontier A* (True/False/None)."""
    global _PARALLEL_FRONTIERS_OVERRIDE
    _PARALLEL_FRONTIERS_OVERRIDE = None if enabled is None else bool(enabled)


def _parallel_frontiers_enabled() -> bool:
    if _PARALLEL_FRONTIERS_OVERRIDE is not None:
        return bool(_PARALLEL_FRONTIERS_OVERRIDE)
    return os.environ.get('KICAD_PARALLEL_FRONTIERS', '1') != '0'


def resolve_parallel_frontiers(parallel_flag=None, workers_flag=None):
    """Resolve (enabled: bool, source: str, max_threads: int, note: str) from
    CLI flags (--parallel/--no-parallel/--workers) and KICAD_PARALLEL_FRONTIERS."""
    if workers_flag is not None and workers_flag < 1:
        raise ValueError("--workers must be >= 1")
    if parallel_flag is False and workers_flag is not None and workers_flag >= 2:
        raise ValueError("--no-parallel conflicts with --workers >= 2")
    if parallel_flag is True and workers_flag == 1:
        raise ValueError("--parallel conflicts with --workers 1")

    if parallel_flag is False:
        return False, "--no-parallel", 1, ""
    if workers_flag == 1:
        return False, "--workers 1", 1, ""
    if parallel_flag is True:
        note = ""
        if workers_flag is not None and workers_flag > 2:
            note = f"; --workers {workers_flag} capped at 2 for dual-frontier search"
        return True, "--parallel", 2, note
    if workers_flag is not None:
        note = f"; capped at 2 for dual-frontier search" if workers_flag > 2 else ""
        return True, f"--workers {workers_flag}", 2, note

    raw = os.environ.get('KICAD_PARALLEL_FRONTIERS')
    if raw == '0':
        return False, "KICAD_PARALLEL_FRONTIERS=0", 1, ""
    if raw is not None and raw != '':
        return True, f"KICAD_PARALLEL_FRONTIERS={raw}", 2, ""
    return True, "default", 2, ""


def parallel_frontiers_status_line(parallel_flag=None, workers_flag=None) -> str:
    enabled, source, max_threads, note = resolve_parallel_frontiers(parallel_flag, workers_flag)
    if enabled:
        return f"Parallel dual-frontier A*: enabled ({source}; up to {max_threads} threads{note})"
    return f"Parallel dual-frontier A*: disabled ({source})"
import math
import time
import numpy as np
from contextlib import contextmanager
from operator import attrgetter
from typing import Dict, List, Optional, Set, Tuple
from terminal_colors import YELLOW, GREEN, RESET
from routing_defaults import PAD_ENTRY_NECK_MM

from routing_config import fast_replace_config as replace
from kicad_parser import PCBData, Segment, Via, pad_is_plated_through
from routing_config import GridRouteConfig, GridCoord
from routing_utils import build_layer_map, pad_rect_halfspan
from connectivity import (
    get_net_endpoints,
    get_multipoint_net_pads,
    get_copper_connected_terminal_groups,
    compute_component_mst_edges,
)
from obstacle_map import get_same_net_through_hole_positions, same_net_partial_via_spans
from bresenham_utils import walk_line
from geometry_utils import simplify_path

# Import Rust router
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'rust_router')))
import rust_alloc  # noqa: E402,F401  # issue #419: set MIMALLOC_PURGE_DELAY before grid_router loads

try:
    from grid_router import GridObstacleMap, GridRouter
except ImportError:
    GridObstacleMap = None
    GridRouter = None

try:
    from grid_router import (
        fast_copper_list_digest as _fast_copper_list_digest,
        extract_foreign_seg_arrays_rs as _extract_foreign_seg_arrays_rs,
        fast_pads_by_net_geom_digest as _fast_pads_by_net_geom_digest,
        seg_foreign_seg_min_dist as _seg_foreign_seg_min_dist,
        seg_foreign_seg_min_dist_pair as _seg_foreign_seg_min_dist_pair,
        seg_foreign_pad_min_dist as _seg_foreign_pad_min_dist,
    )
except ImportError:
    _fast_copper_list_digest = None
    _extract_foreign_seg_arrays_rs = None
    _fast_pads_by_net_geom_digest = None
    _seg_foreign_seg_min_dist = None
    _seg_foreign_seg_min_dist_pair = None
    _seg_foreign_pad_min_dist = None

try:
    from grid_router import (
        seg_foreign_via_min_dist as _seg_foreign_via_min_dist,
        seg_foreign_hole_min_dist as _seg_foreign_hole_min_dist,
    )
except ImportError:
    _seg_foreign_via_min_dist = None
    _seg_foreign_hole_min_dist = None

def _unblock_debug() -> bool:
    """KICAD_UNBLOCK_DEBUG, from the read-once env_knobs cache.

    History: a module-level constant frozen at import (stale for a GUI process
    that set the var after load), then a per-call os.environ read (#382 E10) --
    which put an environ lookup inside hot per-via-record emit paths. The
    cache is the resolution of that tension: hot paths read a Python
    attribute, and an in-process setter calls env_knobs.refresh() to be seen
    (children spawned with a modified environment re-read at import).
    """
    return env_knobs.UNBLOCK_DEBUG


# Pads farther than this from a query point can't change a neck/merge decision:
# every caller thresholds the distance against a clearance/track-width margin that
# is well under a millimetre. Windowing to this radius keeps the result identical
# where it matters (the exact min for anything closer) while letting the numpy
# kernels skip the bulk of the board's pads. Generous (~10x the largest realistic
# margin) so routing stays byte-for-byte identical.
_FOREIGN_PAD_WINDOW = 5.0  # mm
_LAYER_OF = attrgetter('layer')
# KICAD_SEG_DIST_EXACT=1 replaces the sampled sweep in _seg_foreign_seg_dist
# with the exact segment-to-segment distance. Default OFF (2026-09-19): the
# sweep is main's behaviour, and the exact distance changes copper on every
# board, so it stays opt-in until a corpus A/B has graded it.
_SEG_DIST_EXACT = os.environ.get('KICAD_SEG_DIST_EXACT', '1') != '0'
# The sample-by-foreign sweeps below (_seg_foreign_pad_dist,
# _seg_foreign_seg_dist) run in ROW CHUNKS so that no matrix exceeds this
# many elements (512 KB of float64). Every element is computed from its own
# sample and its own foreign item, and the result is the min, so the chunked
# sweep is bit-identical to one matrix; what changes is what the allocator
# keeps. Each call's matrix was a different size, and macOS's malloc keeps a
# freed large block for reuse only by a block of its own size: a braid's
# smoother (41,000 calls) left 230 MB of freed matrices resident, and a
# probe of 300 sweep-shaped calls left 636 MB (random sizes) against 39 MB
# at this cap -- and ran faster (1.9 s vs 2.1 s; 64 KB chunks: 3.1 s).
# A call under the cap takes exactly the one-matrix path it always did.
_SWEEP_CHUNK = 65536


def _pad_geom_sig(pbn):
    """Exact structural signature over `pads_by_net` geometry (Rust fast path
    with full Python fallback)."""
    _d = _fast_pads_by_net_geom_digest(pbn) if _fast_pads_by_net_geom_digest is not None else None
    if _d is not None:
        return (id(pbn), 'rs', _d)
    return (id(pbn), 'py', tuple(
        (nid, tuple(
            (id(pad), pad.global_x, pad.global_y, pad.size_x, pad.size_y,
             getattr(pad, 'shape', None), tuple(pad.layers or ()),
             getattr(pad, 'rotation', 0.0), getattr(pad, 'rect_rotation', 0.0),
             getattr(pad, 'drill', 0.0), getattr(pad, 'drill_w', 0.0),
             getattr(pad, 'drill_h', 0.0), getattr(pad, 'hole_x', 0.0),
             getattr(pad, 'hole_y', 0.0), getattr(pad, 'pad_type', None),
             getattr(pad, 'roundrect_rratio', 0.0),
             getattr(pad, 'local_clearance', 0.0),
             tuple(tuple((pt[0], pt[1]) for pt in poly)
                   for poly in (getattr(pad, 'polygons', None) or ())))
            for pad in pads
        ))
        for nid, pads in pbn.items()
    ))


def _ensure_pad_bounds_meta(pcb_data, _sig=None):
    """Return `(local_max, extent_max)` validated against current pad geometry."""
    pbn = pcb_data.pads_by_net
    meta = getattr(pcb_data, '_board_pad_bounds_meta', None)
    if (getattr(pcb_data, '_foreign_pad_arr_trust', False)
            and isinstance(meta, tuple) and meta[0][0] == id(pbn)):
        return meta[1], meta[2]
    sig = _sig if _sig is not None else _pad_geom_sig(pbn)
    if isinstance(meta, tuple) and meta[0] == sig:
        return meta[1], meta[2]
    mx_lc = 0.0
    mx_ext = 0.0
    for pads in pbn.values():
        for p in pads:
            lc = getattr(p, 'local_clearance', 0.0) or 0.0
            if lc > mx_lc:
                mx_lc = lc
            e = max(getattr(p, 'size_x', 0.0) or 0.0,
                    getattr(p, 'size_y', 0.0) or 0.0) / 2.0
            if e > mx_ext:
                mx_ext = e
    pcb_data._board_pad_bounds_meta = (sig, mx_lc, mx_ext)
    pcb_data._board_pad_local_max = mx_lc
    pcb_data._board_pad_extent_max = mx_ext
    return mx_lc, mx_ext


def _board_pad_local_max(pcb_data):
    """Cached board-wide maximum pad local/footprint clearance override (mm)."""
    return _ensure_pad_bounds_meta(pcb_data)[0]


def _board_pad_extent_max(pcb_data):
    """Cached board-wide maximum pad half-extent (mm)."""
    return _ensure_pad_bounds_meta(pcb_data)[1]


def _scan_window(pcb_data, threshold, net_clearances=None, track_clearances=None):
    """Per-call effective scan window for a clearance check against foreign
    copper: the largest distance at which the check could still fail.

    A caller's check `dist >= threshold` (threshold = own clearance + w/2, or
    the NPTH floor + w/2) fails when the ADJUSTED distance drops below it, and
    each foreign object's netclass/pad-local EXCESS over the moving net's base
    is folded into its adjusted distance. So a check can fail at a raw distance
    up to `threshold + max_excess`. This returns that bound -- never smaller
    than `threshold` -- so the numpy kernels skip every obstacle that cannot
    affect the result while never missing one that could.

    `net_clearances` (#436, net_id -> class clearance mm) bounds the netclass
    excess term; `track_clearances` (#549, {obstacle_net_id: mm}) bounds the
    seg-vs-seg track-rule term; pad-local overrides are bounded by the cached
    board maximum.
    """
    cap, _pad_ext = _ensure_pad_bounds_meta(pcb_data)
    if net_clearances:
        m = max(float(v) for v in net_clearances.values()) if net_clearances else 0.0
        if m > cap:
            cap = m
    if track_clearances:
        m = max(float(v) for v in track_clearances.values()) if track_clearances else 0.0
        if m > cap:
            cap = m
    # The pad kernels window on the pad's BBOX (centre +/- half-extent), so a
    # pad whose EDGE is inside the window is kept even when its CENTRE is far
    # outside it. A window of `threshold` alone therefore misses every pad
    # wider than the threshold: flat_hierarchy's VCC_PIC re-bend sat 0.575mm
    # from a 1.6mm VCC pad's edge while the window was 0.45mm, so the kernel
    # reported "no foreign pad" and the re-bend shipped a 0.075mm overlap.
    # Reach at least the largest pad half-extent on the board.
    cap += _pad_ext
    return threshold + cap


def _pad_corner_radius(pad):
    """Corner radius that turns a pad's local rect (half_x, half_y) into an
    accurate rounded-rect model for the foreign-pad distance kernels:

      * circle / oval -> min(half) : the rect becomes a capsule/circle, so the
        distance to a round BGA ball is exact (not the rect corner, which sticks
        out ~half the ball diameter past the copper and manufactures phantom
        pad grazes -- butterstick DQ5 vs the round DQ6 ball).
      * roundrect      -> roundrect_rratio * min(size) : KiCad's rounded corners.
      * rect / custom  -> 0 : plain bounding rect (custom pads keep the
        conservative over-approximation; their real outline is a polygon).

    Valid for rotated pads too: the kernels evaluate the SDF in the pad's LOCAL
    frame (rotating each query point by -rect_rotation), so the radius applies
    to the true tilted outline. The old board-axis fallback kept the UNROTATED
    rect for tilted pads -- which under-covers a tilted oval by up to half its
    long axis (issue #356, bfo9000 SW_A2.2 at -48 deg) -- it was never a bbox."""
    sx = pad.size_x; sy = pad.size_y
    shape = getattr(pad, 'shape', 'rect')
    if shape in ('circle', 'oval'):
        return min(sx, sy) / 2.0
    if shape == 'roundrect':
        rr = getattr(pad, 'roundrect_rratio', 0.0) or 0.0
        return rr * min(sx, sy)
    return 0.0


def _foreign_pad_arrays(pcb_data, layer):
    """Cached per-layer numpy arrays (net_id, cx, cy, half_x, half_y, corner_r,
    rot_cos, rot_sin, ext_x, ext_y) for every pad on `layer`. Pads never change
    during a route, so this is built once per board and reused across the
    millions of foreign-pad distance queries (the terminal graze/merge checks).
    `corner_r` makes the distance kernels model the pad as a rounded rect
    (accurate for circle/oval/roundrect, exact rect at r=0). `rot_cos`/`rot_sin`
    are the pad's rect_rotation (issue #356: kernels rotate query points into the
    pad's local frame, so tilted pads use their TRUE outline -- the old
    board-axis rect under-covered a tilted oval by up to half its long axis and
    the nudge passes re-bent tracks INTO the pad). `ext_x`/`ext_y` are the
    global-axis half-extents of the (possibly tilted) rect for windowing; equal
    to half_x/half_y for axis-aligned pads. Returns ten parallel arrays."""
    # #665: version the cache on the pads_by_net IDENTITY (+ pad count).
    # The docstring's "pads never change" was true of the FULL board, but a
    # windowed shallow copy (plane_pad_tap) REBINDS pads_by_net to a subset
    # while SHARING this cache dict -- its per-layer rebuild then poisoned
    # the parent's cache with window-only pad arrays, and later full-board
    # clearance checks (the cleanup passes' clears()) accepted copper
    # STRAIGHT THROUGH the invisible pads (the 24 pad-segment violations on
    # the iteration boards). Mirror the seg/via caches: signature tuple +
    # setattr REBIND on mismatch, so each pcb_data view owns its arrays.
    pbn = pcb_data.pads_by_net
    cache = getattr(pcb_data, '_foreign_pad_arr_cache', None)
    if (getattr(pcb_data, '_foreign_pad_arr_trust', False)
            and isinstance(cache, tuple) and cache[0][0] == id(pbn)):
        pass
    else:
        _sig = _pad_geom_sig(pbn)
        if cache is None or not isinstance(cache, tuple) or cache[0] != _sig:
            cache = (_sig, {})
            pcb_data._foreign_pad_arr_cache = cache
            pcb_data._board_pad_bounds_meta = None
    cache = cache[1]
    arr = cache.get(layer)
    if arr is None:
        # #1046: a pad's layer list keeps KiCad's `F&B.Cu` token as written,
        # which is neither `layer` nor `*.Cu`, so the old membership test left
        # every such pad (a through-hole pad on F and B only) out of every
        # sampled foreign-pad check. Expanding against [layer] alone keeps the
        # old answer for `*.Cu` (every copper layer, so this one) and needs no
        # board layer list, which a hand-built PCBData may not carry.
        from net_queries import expand_pad_layers
        nids, cx, cy, hx, hy, cr = [], [], [], [], [], []
        rc, rs, ex, ey, lc = [], [], [], [], []
        custom = []  # (net_id, pad) -- exact-outline pads handled per-pad
        for nid, pads in pcb_data.pads_by_net.items():
            for pad in pads:
                if layer in expand_pad_layers(pad.layers, [layer]):
                    if getattr(pad, 'polygons', None):
                        # CUSTOM pad with real polygon outline(s): the rounded
                        # rect model would use its bounding box, which both
                        # over-blocks gating (phantom grazes, #232 family) and
                        # blinds remediation -- the re-bend/prune passes saw a
                        # 59um "deficit" where KiCad measures 1.5um and could
                        # not find any clearing bend (orangecrab U9). These
                        # pads are rare; they get the exact check_drc distance
                        # in the query kernels instead.
                        custom.append((nid, pad))
                        continue
                    nids.append(nid)
                    cx.append(pad.global_x); cy.append(pad.global_y)
                    half_x = pad.size_x / 2.0; half_y = pad.size_y / 2.0
                    hx.append(half_x); hy.append(half_y)
                    cr.append(_pad_corner_radius(pad))
                    rot = getattr(pad, 'rect_rotation', 0.0) or 0.0
                    if rot:
                        c = math.cos(math.radians(rot)); s = math.sin(math.radians(rot))
                        rc.append(c); rs.append(s)
                        ex.append(abs(half_x * c) + abs(half_y * s))
                        ey.append(abs(half_x * s) + abs(half_y * c))
                    else:
                        rc.append(1.0); rs.append(0.0)
                        ex.append(half_x); ey.append(half_y)
                    lc.append(getattr(pad, 'local_clearance', 0.0) or 0.0)
        arr = (np.asarray(nids, dtype=np.int64),
               np.asarray(cx, dtype=np.float64), np.asarray(cy, dtype=np.float64),
               np.asarray(hx, dtype=np.float64), np.asarray(hy, dtype=np.float64),
               np.asarray(cr, dtype=np.float64), np.asarray(rc, dtype=np.float64),
               np.asarray(rs, dtype=np.float64), np.asarray(ex, dtype=np.float64),
               np.asarray(ey, dtype=np.float64), np.asarray(lc, dtype=np.float64),
               custom)
        cache[layer] = arr
    return arr


def _custom_pad_min_dist(custom, net_id, pts, base_clearance=None,
                         net_clearances=None,
                         window=_FOREIGN_PAD_WINDOW):
    """Exact min edge distance from sample points to the CUSTOM pads of other
    nets (check_drc.point_to_pad_distance -- the model kicad-cli agrees with to
    ~0.1um). Windowed by each pad's bbox + _FOREIGN_PAD_WINDOW; same
    base_clearance local-override and #436 net-class excess adjustments as
    the vectorized kernels."""
    if not custom:
        return 1e9
    from check_drc import point_to_pad_distance
    R = window
    best = 1e9
    for nid, pad in custom:
        if nid == net_id:
            continue
        ex = pad.size_x / 2.0
        ey = pad.size_y / 2.0
        adj = 0.0
        if base_clearance is not None:
            adj = max((getattr(pad, 'local_clearance', 0.0) or 0.0) - base_clearance, 0.0)
            if net_clearances:
                adj = max(adj, float(net_clearances.get(nid, base_clearance))
                          - base_clearance)
        # Branch-and-bound prune (exact-result-preserving): the polygons are
        # stored in GLOBAL coordinates, so the distance from a sample point to
        # the polygon's bounding BOX is a valid lower bound on its edge
        # distance (a bbox is tighter than a bounding radius on the elongated
        # connector/thermal polygons that dominate real boards). Points are
        # visited lowest-bound first; once the bound can no longer beat
        # `best`, no later point can either. Cuts the exact polygon walk from
        # every windowed sample point (the 5mm window is generous) to the few
        # that matter -- it dominated the #536 smoothing pass.
        _polys_cur = getattr(pad, 'polygons', None) or ()
        _pbb_key = (tuple(tuple((v[0], v[1]) for v in poly) for poly in _polys_cur),
                    pad.global_x, pad.global_y, ex, ey)
        bb = getattr(pad, '_poly_bbox', None)
        if bb is None or getattr(pad, '_poly_bbox_key', None) != _pbb_key:
            vs = [v for poly in _polys_cur for v in poly]
            if vs:
                bb = (min(v[0] for v in vs), min(v[1] for v in vs),
                      max(v[0] for v in vs), max(v[1] for v in vs))
            else:
                bb = (pad.global_x - ex, pad.global_y - ey,
                      pad.global_x + ex, pad.global_y + ey)
            try:
                pad._poly_bbox = bb
                pad._poly_bbox_key = _pbb_key
            except Exception:
                pass
        cand = []
        for (px, py) in pts:
            if abs(px - pad.global_x) > R + ex or abs(py - pad.global_y) > R + ey:
                continue
            lo = math.hypot(max(bb[0] - px, px - bb[2], 0.0),
                            max(bb[1] - py, py - bb[3], 0.0))
            cand.append((lo, px, py))
        cand.sort()
        for lo, px, py in cand:
            if lo - adj >= best:
                break
            d = point_to_pad_distance(px, py, pad) - adj
            if d < best:
                best = d
    return best


def _pt_foreign_pad_dist(pcb_data, net_id, x, y, layer, base_clearance=None,
                         net_clearances=None, window=_FOREIGN_PAD_WINDOW):
    """Min edge distance from point (x,y) on `layer` to any pad of a DIFFERENT net.
    The pad is modelled as a rounded rect (accurate for circle/oval/roundrect,
    exact rect at corner_r=0), so a round BGA ball is not over-approximated by its
    bounding-box corner. Vectorized + windowed (see `window`); exact for any
    distance within the window, which is all the callers ever look at.

    `base_clearance` (#326 B6): the clearance the CALLER will compare against
    (its config.clearance). When given, each pad's local/footprint clearance
    override above that base is SUBTRACTED from its distance, so the caller's
    unchanged `dist >= base + X` threshold enforces the pad's own requirement
    (an "effective distance"). Overrides are bounded well below the window, so
    windowing stays exact.

    `net_clearances` (#436, net_id -> class clearance mm): folds each foreign
    pad's netclass EXCESS over `base_clearance` into the effective distance the
    same way local_clearance is (whichever is larger wins), so a caller check
    `dist >= base_clearance + w/2` enforces KiCad's pairwise max(base, classF)
    against a pad in a wider (e.g. controlled-impedance) class. Inert when None.

    `window` (mm): the scan radius -- the largest distance at which a caller's
    check could still fail. Callers pass a per-call effective window
    (clearance + w/2 + max relevant obstacle half-width / netclass excess) so
    the numpy kernels skip the bulk of the board's pads; the default keeps the
    historical generous 5mm for callers that don't pass one."""
    nids, cx, cy, hx, hy, cr, rc, rs, ex, ey, plc, custom = \
        _foreign_pad_arrays(pcb_data, layer)
    best_custom = _custom_pad_min_dist(custom, net_id, ((x, y),), base_clearance,
                                       net_clearances)
    if cx.size == 0:
        return best_custom
    R = window
    # Expand the window by each pad's own half-extent (global axes, so tilted
    # pads window by their true bbox): a large pad's EDGE can be within R even
    # when its centre is past R. Then min edge distance is exact for anything
    # <= R (any excluded pad is > R away, beyond every caller's margin).
    near = (np.abs(cx - x) <= R + ex) & (np.abs(cy - y) <= R + ey) & (nids != net_id)
    if not near.any():
        return best_custom
    fcr = cr[near]
    # Rotate the query offset into each pad's local frame (R(-rot)); identity
    # for axis-aligned pads (cos=1, sin=0), exact tilted outline otherwise.
    ddx = x - cx[near]; ddy = y - cy[near]
    frc, frs = rc[near], rs[near]
    lx = np.abs(ddx * frc + ddy * frs)
    ly = np.abs(-ddx * frs + ddy * frc)
    dx = np.maximum(lx - (hx[near] - fcr), 0.0)
    dy = np.maximum(ly - (hy[near] - fcr), 0.0)
    d = np.hypot(dx, dy) - fcr
    if base_clearance is not None:
        excess = np.maximum(plc[near] - base_clearance, 0.0)
        if net_clearances:
            fcls = np.array([max(0.0, float(net_clearances.get(int(f), base_clearance)) - base_clearance)
                             for f in nids[near]], dtype=float)
            excess = np.maximum(excess, fcls)
        d = d - excess
    return min(float(np.min(d)), best_custom)


def _custom_pad_seg_min_dist(custom, net_id, x1, y1, x2, y2,
                             base_clearance, net_clearances, window):
    """Exact continuous min distance from segment (x1,y1)-(x2,y2) to foreign custom polygon pads."""
    if not custom:
        return math.inf
    from check_connected import point_in_polygon
    from check_drc import point_to_pad_distance
    from geometry_utils import segment_to_segment_distance
    sminx = (x2 if x2 < x1 else x1) - window
    smaxx = (x2 if x2 > x1 else x1) + window
    sminy = (y2 if y2 < y1 else y1) - window
    smaxy = (y2 if y2 > y1 else y1) + window
    best = math.inf
    for nid, pad in custom:
        if nid == net_id:
            continue
        _polys_cur = getattr(pad, 'polygons', None) or ()
        has_v = False
        if _polys_cur:
            # Direct min/max bbox scan seeded from the first vertex (matches Python
            # min/max NaN semantics without allocating nested tuples per call).
            for poly in _polys_cur:
                for v in poly:
                    vx, vy = v[0], v[1]
                    if not has_v:
                        bb_x0 = bb_x1 = vx
                        bb_y0 = bb_y1 = vy
                        has_v = True
                    else:
                        if vx < bb_x0:
                            bb_x0 = vx
                        if vx > bb_x1:
                            bb_x1 = vx
                        if vy < bb_y0:
                            bb_y0 = vy
                        if vy > bb_y1:
                            bb_y1 = vy
        if not has_v:
            ex = pad.size_x * 0.5
            ey = pad.size_y * 0.5
            bb_x0 = pad.global_x - ex
            bb_x1 = pad.global_x + ex
            bb_y0 = pad.global_y - ey
            bb_y1 = pad.global_y + ey
        if bb_x1 < sminx or bb_x0 > smaxx or bb_y1 < sminy or bb_y0 > smaxy:
            continue
        adj = 0.0
        if base_clearance is not None:
            adj = max((getattr(pad, 'local_clearance', 0.0) or 0.0) - base_clearance, 0.0)
            if net_clearances:
                adj = max(adj, max(0.0, float(net_clearances.get(nid, base_clearance)) - base_clearance))
        polys = _polys_cur
        if not polys:
            d = min(point_to_pad_distance(x1, y1, pad), point_to_pad_distance(x2, y2, pad)) - adj
            if d < best:
                best = d
            continue
        pad_d = math.inf
        for poly in polys:
            n_p = len(poly)
            if n_p < 3:
                continue
            if point_in_polygon(x1, y1, poly) or point_in_polygon(x2, y2, poly):
                pad_d = 0.0
                break
            px1, py1 = poly[0]
            for px2, py2 in poly[1:]:
                d_edge = segment_to_segment_distance(x1, y1, x2, y2, px1, py1, px2, py2)
                if d_edge < pad_d:
                    pad_d = d_edge
                    if pad_d == 0.0:
                        break
                px1, py1 = px2, py2
            if pad_d != 0.0:
                px2, py2 = poly[0]
                d_edge = segment_to_segment_distance(x1, y1, x2, y2, px1, py1, px2, py2)
                if d_edge < pad_d:
                    pad_d = d_edge
            if pad_d == 0.0:
                break
        eff = pad_d - adj
        if eff < best:
            best = eff
    return best


def _seg_to_rounded_rect_scalar(x1, y1, x2, y2, cx, cy, hx, hy, cr, rc, rs) -> float:
    """Exact scalar continuous distance from segment (x1,y1)-(x2,y2) to one rotated rounded rect."""
    dx1 = x1 - cx; dy1 = y1 - cy
    dx2 = x2 - cx; dy2 = y2 - cy
    ax = dx1 * rc + dy1 * rs
    ay = -dx1 * rs + dy1 * rc
    bx = dx2 * rc + dy2 * rs
    by = -dx2 * rs + dy2 * rc
    ihx = hx - cr if hx > cr else 0.0
    ihy = hy - cr if hy > cr else 0.0
    sdx = bx - ax
    sdy = by - ay

    t0 = 0.0
    t1 = 1.0
    hit = True
    for p_val, q_val in (
        (-sdx, ax + ihx),
        (sdx, ihx - ax),
        (-sdy, ay + ihy),
        (sdy, ihy - ay),
    ):
        if abs(p_val) <= 1e-15:
            if q_val < 0.0:
                hit = False
                break
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t0:
                    t0 = r
            else:
                if r < t1:
                    t1 = r
    if hit and t0 <= t1:
        return -cr

    ex_a = abs(ax) - ihx
    ey_a = abs(ay) - ihy
    d_inner = math.hypot(ex_a if ex_a > 0.0 else 0.0, ey_a if ey_a > 0.0 else 0.0)
    ex_b = abs(bx) - ihx
    ey_b = abs(by) - ihy
    db = math.hypot(ex_b if ex_b > 0.0 else 0.0, ey_b if ey_b > 0.0 else 0.0)
    if db < d_inner:
        d_inner = db

    seg_len2 = sdx * sdx + sdy * sdy
    if seg_len2 > 0.0:
        inv_l2 = 1.0 / seg_len2
        for px in (-ihx, ihx):
            for py in (-ihy, ihy):
                tt = ((px - ax) * sdx + (py - ay) * sdy) * inv_l2
                if tt < 0.0:
                    tt = 0.0
                elif tt > 1.0:
                    tt = 1.0
                dc = math.hypot(px - (ax + tt * sdx), py - (ay + tt * sdy))
                if dc < d_inner:
                    d_inner = dc
    return d_inner - cr


def _seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                          base_clearance=None, net_clearances=None,
                          window=_FOREIGN_PAD_WINDOW):
    """Min foreign-pad edge distance from a segment -- EXACT continuous geometry.

    No point sampling: plain pads use exact rotated rounded-rect Liang-Barsky
    distance (scalar fast path for 1 candidate, vectorized for >=2); custom
    polygon pads use exact segment-to-polygon edge/containment distance.
    """
    nids, cx, cy, hx, hy, cr, rc, rs, ex, ey, plc, custom = \
        _foreign_pad_arrays(pcb_data, layer)
    R = window
    best_custom = (_custom_pad_seg_min_dist(custom, net_id, x1, y1, x2, y2,
                                            base_clearance, net_clearances, R)
                   if custom else 1e9); best_custom = min(1e9, best_custom)
    if cx.size == 0:
        return best_custom
    if _seg_foreign_pad_min_dist is not None:
        d_rs = _seg_foreign_pad_min_dist(
            float(x1), float(y1), float(x2), float(y2),
            int(net_id), float(R),
            nids, cx, cy, hx, hy, cr, rc, rs, ex, ey, plc,
            float(base_clearance) if base_clearance is not None else None,
            net_clearances if net_clearances else None,
        )
        if d_rs is not None:
            return d_rs if d_rs < best_custom else best_custom
    sminx = (x1 if x1 < x2 else x2) - R
    smaxx = (x2 if x1 < x2 else x1) + R
    sminy = (y1 if y1 < y2 else y2) - R
    smaxy = (y2 if y1 < y2 else y1) + R
    near = ((cx + ex >= sminx) & (cx - ex <= smaxx) &
            (cy + ey >= sminy) & (cy - ey <= smaxy) & (nids != net_id))
    near_idx = np.flatnonzero(near)
    n_near = near_idx.size
    if n_near == 0:
        return best_custom
    if n_near == 1:
        k = int(near_idx[0])
        d_val = _seg_to_rounded_rect_scalar(
            x1, y1, x2, y2,
            float(cx[k]), float(cy[k]), float(hx[k]), float(hy[k]),
            float(cr[k]), float(rc[k]), float(rs[k]),
        )
        if base_clearance is not None:
            ex_c = max(float(plc[k]) - base_clearance, 0.0)
            if net_clearances:
                ex_c = max(ex_c, max(0.0, float(net_clearances.get(int(nids[k]), base_clearance)) - base_clearance))
            d_val -= ex_c
        return d_val if d_val < best_custom else best_custom

    fcx, fcy, fhx, fhy, fcr = cx[near_idx], cy[near_idx], hx[near_idx], hy[near_idx], cr[near_idx]
    frc, frs = rc[near_idx], rs[near_idx]
    excess = None
    if base_clearance is not None:
        excess = np.maximum(plc[near_idx] - base_clearance, 0.0)
        if net_clearances:
            fcls = np.array([max(0.0, float(net_clearances.get(int(f), base_clearance)) - base_clearance)
                             for f in nids[near_idx]], dtype=float)
            excess = np.maximum(excess, fcls)
    ax = (x1 - fcx) * frc + (y1 - fcy) * frs
    ay = -(x1 - fcx) * frs + (y1 - fcy) * frc
    bx = (x2 - fcx) * frc + (y2 - fcy) * frs
    by = -(x2 - fcx) * frs + (y2 - fcy) * frc
    ihx = np.maximum(fhx - fcr, 0.0)
    ihy = np.maximum(fhy - fcr, 0.0)
    sdx = bx - ax
    sdy = by - ay
    seg_len2 = sdx * sdx + sdy * sdy
    safe_len2 = np.where(seg_len2 > 0.0, seg_len2, 1.0)

    da = np.hypot(np.maximum(np.abs(ax) - ihx, 0.0), np.maximum(np.abs(ay) - ihy, 0.0))
    db = np.hypot(np.maximum(np.abs(bx) - ihx, 0.0), np.maximum(np.abs(by) - ihy, 0.0))
    d_inner = np.minimum(da, db)

    for sx_sign in (-1.0, 1.0):
        px = sx_sign * ihx
        for sy_sign in (-1.0, 1.0):
            py = sy_sign * ihy
            tt = np.where(seg_len2 > 0.0,
                          np.clip(((px - ax) * sdx + (py - ay) * sdy) / safe_len2, 0.0, 1.0),
                          0.0)
            dc = np.hypot(px - (ax + tt * sdx), py - (ay + tt * sdy))
            d_inner = np.minimum(d_inner, dc)

    t0 = np.zeros_like(ax)
    t1 = np.ones_like(ax)
    hit = np.ones(ax.shape, dtype=bool)
    for p_arr, q_arr in (
        (-sdx, ax + ihx),
        (sdx, ihx - ax),
        (-sdy, ay + ihy),
        (sdy, ihy - ay),
    ):
        zero_p = np.abs(p_arr) <= 1e-15
        hit &= ~(zero_p & (q_arr < 0.0))
        safe_p = np.where(zero_p, 1.0, p_arr)
        r = np.where(zero_p, 0.0, q_arr / safe_p)
        t0 = np.where((~zero_p) & (p_arr < 0.0), np.maximum(t0, r), t0)
        t1 = np.where((~zero_p) & (p_arr > 0.0), np.minimum(t1, r), t1)
    hit &= (t0 <= t1)
    d_inner = np.where(hit, 0.0, d_inner)

    d = d_inner - fcr
    if excess is not None:
        d = d - excess
    best = float(np.min(d))
    return min(best, best_custom)


def _foreign_seg_arrays(pcb_data, layer):
    """Cached per-layer numpy arrays (net_id, x1, y1, x2, y2, half_width) for every
    routed SEGMENT on `layer`, plus every VIA folded in as a degenerate (zero-length)
    segment of half_width = via radius. Unlike pads, copper changes as nets route, so
    the cache is keyed on the (segment, via) counts and rebuilt when they change.
    Counts alone go stale across rip-reroute (#339: a ripped net re-adds the SAME
    number of segments at new coordinates -- cynthion's refit judged a via against
    MEZZANINE5's OLD track), so the tail elements' geometry joins the signature."""
    # #803: count + TAIL is not enough either. It cannot see an IN-PLACE field
    # mutation of a segment ALREADY in the list -- apply_stub_layer_switch
    # rewrites seg.layer in place ("segments will be modified in place", see
    # stub_layer_switching), which changes which layer's array a segment belongs
    # to while leaving lengths and the tail object identical. It also omitted
    # end_y, layer and width outright. This cache feeds _seg_foreign_seg_dist,
    # hence _unblock_via_refit, which decides the SIZE of a shipped via -- the
    # #339 failure it was hardened against ("cynthion's refit judged a via
    # against MEZZANINE5's OLD track") in a form the #339 fix still admits.
    # Fold the mutable geometry of the tail in, and a cheap whole-list digest of
    # the fields the arrays are BUILT from, so an in-place edit moves the
    # signature.
    segs, vias = pcb_data.segments, pcb_data.vias
    tail = segs[-1] if segs else None
    vtail = vias[-1] if vias else None
    base_sig = (len(segs), len(vias), id(segs), id(vias),
                getattr(pcb_data, '_copper_epoch', 0),
                (tail.start_x, tail.start_y, tail.end_x, tail.end_y,
                 tail.layer, tail.width, tail.net_id) if tail is not None else None,
                (vtail.x, vtail.y, vtail.size, vtail.net_id) if vtail is not None else None)
    _trust_fsa = getattr(pcb_data, '_foreign_seg_arr_trust', False)
    cache = getattr(pcb_data, '_foreign_seg_arr_cache', None)
    if _trust_fsa and cache is not None and len(cache) >= 3 and cache[2] == base_sig:
        per_layer = cache[1]
    else:
        sig = base_sig
        _bypass_cache = False
        if not _trust_fsa:
            if _fast_copper_list_digest is not None:
                _cd = _fast_copper_list_digest(segs, vias)
                if _cd is not None:
                    sig = base_sig + _cd
                else:
                    # Declined non-exact layer subclass: bypass cache (never reuse stale entry).
                    _bypass_cache = True
                    sig = base_sig + (object(),)
            else:
                sig = base_sig + (sum(map(id, segs)), sum(map(id, vias)),
                                  hash(tuple(map(_LAYER_OF, segs))))
        _sig_hit = (
            not _bypass_cache
            and cache is not None
            and (
                cache[0] == sig
                or (_trust_fsa and len(cache[0]) >= len(base_sig) and cache[0][:len(base_sig)] == base_sig)
            )
        )
        if not _sig_hit:
            _rs_ext = None
            if _extract_foreign_seg_arrays_rs is not None:
                try:
                    _rs_ext = _extract_foreign_seg_arrays_rs(segs, vias)
                except Exception:
                    _rs_ext = None
            if _rs_ext is not None:
                _rs_layers, _rs_via_only = _rs_ext
                cache = (sig, {}, base_sig, '__rust__', _rs_layers, _rs_via_only)
            else:
                # Bucket segments by layer in one pass and extract via vectors once
                # (eliminates 8x full-board segment & via scans on 8L boards).
                _by_layer = {}
                for s in segs:
                    _sl = s.layer
                    _bkt = _by_layer.get(_sl)
                    if _bkt is None:
                        _by_layer[_sl] = [s]
                    else:
                        _bkt.append(s)
                _v_nid, _v_x, _v_y, _v_hw = [], [], [], []
                for v in vias:
                    _vs = getattr(v, 'size', 0)
                    _r = (_vs if _vs and _vs > 0 else 0.0) / 2.0
                    _v_nid.append(v.net_id); _v_x.append(v.x); _v_y.append(v.y); _v_hw.append(_r)
                cache = (sig, {}, base_sig, _by_layer, (_v_nid, _v_x, _v_y, _v_hw))
            pcb_data._foreign_seg_arr_cache = cache
        per_layer = cache[1]
    arr = per_layer.get(layer)
    if arr is None:
        if len(cache) >= 6 and cache[3] == '__rust__':
            _entry = cache[4].get(layer)
            if _entry is None:
                _entry = cache[5]
            arr, _bbox, _raw_grows, _raw_gids = _entry
            if _raw_grows:
                _own_pad_nets = _cached_own_pad_nets(pcb_data)
                _g_rows, _g_nets = [], []
                for _ri, _gid in zip(_raw_grows, _raw_gids):
                    _lift = _own_pad_nets.get(_gid)
                    if _lift:
                        _g_rows.append(_ri); _g_nets.append(_lift)
                per_layer[(layer, 'giftrows')] = (_g_rows, _g_nets)
            else:
                per_layer[(layer, 'giftrows')] = ([], [])
            per_layer[layer] = arr
            per_layer[(layer, 'bbox')] = _bbox
        else:
            _own_pad_nets = _cached_own_pad_nets(pcb_data)
            if len(cache) >= 5:
                _row_segs = cache[3].get(layer, ())
                _v_nid, _v_x, _v_y, _v_hw = cache[4]
                nid = [s.net_id for s in _row_segs]
                ax = [s.start_x for s in _row_segs]
                ay = [s.start_y for s in _row_segs]
                bx = [s.end_x for s in _row_segs]
                by = [s.end_y for s in _row_segs]
                hw = [(s.width if s.width > 0 else 0.0) * 0.5 for s in _row_segs]
                if _v_nid:
                    nid.extend(_v_nid); ax.extend(_v_x); ay.extend(_v_y)
                    bx.extend(_v_x); by.extend(_v_y); hw.extend(_v_hw)
            else:
                nid, ax, ay, bx, by, hw = [], [], [], [], [], []
                _row_segs = []
                for s in segs:
                    if s.layer == layer:
                        _row_segs.append(s)
                        nid.append(s.net_id); ax.append(s.start_x); ay.append(s.start_y)
                        bx.append(s.end_x); by.append(s.end_y)
                        hw.append((s.width if s.width > 0 else 0.0) / 2.0)
                for v in vias:
                    r = (v.size if getattr(v, 'size', 0) and v.size > 0 else 0.0) / 2.0
                    nid.append(v.net_id); ax.append(v.x); ay.append(v.y)
                    bx.append(v.x); by.append(v.y); hw.append(r)
            # #908: which rows are a FOOTPRINT'S OWN copper, and which nets that
            # copper is the intended conductor for. A net tie's bridge is net 0, so
            # the plain `nid != net_id` test below calls it foreign to the very
            # nets it exists to join -- and the terminal SHORT gate then rejects
            # every rescue that lands on the tie pad ("terminal copper would
            # OVERLAP a foreign track/via"). Recorded here so the mask is built
            # once per (layer, net) and dies with these arrays.
            _g_rows, _g_nets = [], []
            for _i, _s in enumerate(_row_segs):
                if getattr(_s, 'graphic', False):
                    _lift = _own_pad_nets.get(id(_s))
                    if _lift:
                        _g_rows.append(_i); _g_nets.append(_lift)
            per_layer[(layer, 'giftrows')] = (_g_rows, _g_nets)
            arr = (np.asarray(nid, dtype=np.int64), np.asarray(ax, dtype=float),
                   np.asarray(ay, dtype=float), np.asarray(bx, dtype=float),
                   np.asarray(by, dtype=float), np.asarray(hw, dtype=float))
            per_layer[layer] = arr
            # the per-item bounding boxes _seg_foreign_seg_dist windows on,
            # once per rebuild instead of four array ops per query (23.6k
            # queries per braid smoothing pass, 2026-09-06)
            _n, _ax, _ay, _bx, _by, _hw = arr
            per_layer[(layer, 'bbox')] = (np.minimum(_ax, _bx) - _hw,
                                          np.maximum(_ax, _bx) + _hw,
                                          np.minimum(_ay, _by) - _hw,
                                          np.maximum(_ay, _by) + _hw)
    return arr


def _cached_own_pad_nets(pcb_data):
    """`graphic_own_pad_nets` memoised on pcb_data, keyed with the segment
    cache signature so it dies exactly when that does."""
    sig = getattr(pcb_data, '_foreign_seg_arr_cache', (None,))[0]
    hit = getattr(pcb_data, '_gopn_cache', None)
    if hit is not None and hit[0] == sig:
        return hit[1]
    try:
        from check_drc import graphic_own_pad_nets
        out = graphic_own_pad_nets(pcb_data)
    except Exception:
        out = {}
    pcb_data._gopn_cache = (sig, out)
    return out


def _foreign_seg_exempt(pcb_data, layer, net_id, n_rows, validated=False):
    """Boolean mask of foreign-array rows that are NOT foreign to `net_id`.

    #908: a footprint's own copper carries no net, so it is foreign to every
    net including the pad it was drawn around -- and for a NET TIE it is the
    conductor between the two nets it ties. Overlapping it is the intended
    connection, not a short. The obstacle map already lifts it; this is the
    same exemption for the geometric terminal-graze / short gate, which reads
    copper directly rather than the map. Foreign nets are untouched: a row is
    exempt only for the nets its own footprint's pads put on it.

    `validated`: the caller called _foreign_seg_arrays for this layer just
    now, so the cache is current and its signature need not be recomputed.
    """
    if not validated:
        _foreign_seg_arrays(pcb_data, layer)
    per_layer = pcb_data._foreign_seg_arr_cache[1]
    key = (layer, 'exempt', net_id)
    hit = per_layer.get(key)
    if hit is not None and len(hit) == n_rows:
        return hit
    rows, nets = per_layer.get((layer, 'giftrows'), ([], []))
    if not rows:
        ekey = (layer, 'empty_exempt')
        emask = per_layer.get(ekey)
        if emask is None or len(emask) != n_rows:
            emask = np.zeros(n_rows, dtype=bool)
            emask.setflags(write=False)
            per_layer[ekey] = emask
        per_layer[key] = emask
        return emask
    matched = [_i for _i, _lift in zip(rows, nets) if _i < n_rows and net_id in _lift]
    if not matched:
        ekey = (layer, 'empty_exempt')
        emask = per_layer.get(ekey)
        if emask is None or len(emask) != n_rows:
            emask = np.zeros(n_rows, dtype=bool)
            emask.setflags(write=False)
            per_layer[ekey] = emask
        per_layer[key] = emask
        return emask
    mask = np.zeros(n_rows, dtype=bool)
    for _i in matched:
        mask[_i] = True
    mask.setflags(write=False)
    per_layer[key] = mask
    return mask


def _foreign_seg_bboxes(pcb_data, layer, validated=False):
    """(min_x, max_x, min_y, max_y) arrays of the foreign segments+vias
    on `layer`, built with -- and valid exactly as long as -- the arrays
    of _foreign_seg_arrays. `validated` as in _foreign_seg_exempt."""
    if not validated:
        _foreign_seg_arrays(pcb_data, layer)
    return pcb_data._foreign_seg_arr_cache[1][(layer, 'bbox')]


def _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                          net_clearances=None, base_clearance=0.0,
                          track_clearances=None, window=_FOREIGN_PAD_WINDOW,
                          exact=None):
    """Min edge distance from a (short, terminal) segment to any OTHER-net segment or
    via on `layer` -- the segment analogue of _seg_foreign_pad_dist. Distance is from
    the terminal centreline to the foreign copper EDGE (true segment-to-segment
    distance to the foreign centreline minus the foreign half-width), EXACT -- no
    sampling. A negative result (centreline inside foreign copper) is returned as-is
    so the caller necks to the floor.

    #436: when `net_clearances` (net_id -> class clearance mm) is given, each
    foreign segment's netclass EXCESS over `base_clearance` (max(0, classF -
    base)) is SUBTRACTED from its distance, so a uniform caller check
    `dist >= base_clearance + w/2` enforces KiCad's pairwise max(base, classF)
    per foreign net. base_clearance should be the moving net's own floor
    (max(global, own class)). Inert when net_clearances is None.

    #735: `track_clearances` (config.track_clearances, {obstacle_net_id: mm})
    folds the SAME way, raise-only on top of the class value -- this channel is
    seg-vs-seg ONLY, which is exactly what this helper measures, so a caller
    passing it here must NOT pass it to the pad/via helpers (KiCad's
    Type=='track' binds tracks to tracks). Inert when the map is empty.

    Exactness: the old kernel SAMPLED the terminal at 0.02mm pitch and took the
    min point-to-segment distance over the samples. Sampling can MISS a narrow
    violation that falls between samples; exact geometry cannot. This computes
    the true min over the whole segment via _seg_capsule_axis_dist (min of the
    four endpoint-to-other-segment distances, 0 on proper crossing), then
    subtracts each foreign half-width."""
    nid, fax, fay, fbx, fby, fhw = _foreign_seg_arrays(pcb_data, layer)
    if nid.size == 0:
        return 1e9
    n = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.02) + 1)
    R = window if window is not None else _FOREIGN_PAD_WINDOW
    # The arrays were validated just above; the helpers would each pay the
    # cache signature again (two thirds of a query's time, 2026-10-08).
    fminx, fmaxx, fminy, fmaxy = _foreign_seg_bboxes(pcb_data, layer, validated=True)
    _use_exact = (_SEG_DIST_EXACT if exact is None else bool(exact))
    if _use_exact and _seg_foreign_seg_min_dist is not None:
        _exempt = _foreign_seg_exempt(pcb_data, layer, net_id, nid.size, validated=True)
        d_rs = _seg_foreign_seg_min_dist(
            float(x1), float(y1), float(x2), float(y2),
            int(net_id), float(R),
            nid, fax, fay, fbx, fby, fhw,
            fminx, fmaxx, fminy, fmaxy, _exempt,
            float(base_clearance),
            net_clearances if net_clearances else None,
            track_clearances if track_clearances else None,
        )
        if d_rs is not None:
            return d_rs
    near = ((fmaxx >= min(x1, x2) - R) & (fminx <= max(x1, x2) + R) &
            (fmaxy >= min(y1, y2) - R) & (fminy <= max(y1, y2) + R) & (nid != net_id))
    near &= ~_foreign_seg_exempt(pcb_data, layer, net_id, nid.size, validated=True)
    if not near.any():
        return 1e9
    ax, ay, bx, by, hw = fax[near], fay[near], fbx[near], fby[near], fhw[near]
    abx = bx - ax; aby = by - ay                      # (M,)
    L2 = abx * abx + aby * aby                         # (M,)
    safe_L2 = np.where(L2 > 0, L2, 1.0)
    excess = None
    if net_clearances or track_clearances:
        # #436: fold each foreign net's class-excess into its distance.
        # The track-rule value raises the same per-foreign requirement (#735).
        fnid = nid[near]
        _nc = net_clearances or {}
        _tc = track_clearances or {}
        excess = np.array([max(0.0,
                               max(float(_nc.get(int(f), base_clearance)),
                                   float(_tc.get(int(f), 0.0))) - base_clearance)
                           for f in fnid], dtype=float)
    if (_SEG_DIST_EXACT if exact is None else bool(exact)):
        # The exact segment-to-segment distance (2026-09-11): the minimum
        # between two segments is attained at an endpoint of one of them
        # unless they cross, so four point-to-segment distances over the
        # M foreign segments replace the (n + 1) x M sampled sweep -- the
        # sampled minimum was never below the truth by more than the
        # 0.02 mm step, this one IS the truth (so it can only be tighter).
        # Profiled: 27,900 calls, 25 s of a 149 s K41 braid at write time.
        def _p2ab(px, py):
            pax_ = px - ax; pay_ = py - ay
            tt_ = np.where(L2 > 0, np.clip((pax_ * abx + pay_ * aby) / safe_L2, 0.0, 1.0), 0.0)
            return np.hypot(px - (ax + tt_ * abx), py - (ay + tt_ * aby))
        d = np.minimum(_p2ab(x1, y1), _p2ab(x2, y2))
        ux, uy = x2 - x1, y2 - y1
        UL2 = ux * ux + uy * uy
        if UL2 > 0:
            for qx, qy in ((ax, ay), (bx, by)):
                tt_ = np.clip(((qx - x1) * ux + (qy - y1) * uy) / UL2, 0.0, 1.0)
                d = np.minimum(d, np.hypot(qx - (x1 + tt_ * ux), qy - (y1 + tt_ * uy)))
            # a proper crossing: distance zero
            c1 = ux * (ay - y1) - uy * (ax - x1)
            c2 = ux * (by - y1) - uy * (bx - x1)
            c3 = abx * (y1 - ay) - aby * (x1 - ax)
            c4 = abx * (y2 - ay) - aby * (x2 - ax)
            d = np.where((c1 * c2 < 0) & (c3 * c4 < 0), 0.0, d)
        dist = d - hw
        if excess is not None:
            dist = dist - excess
        return float(np.min(dist))
    t = np.linspace(0.0, 1.0, n + 1)
    sx = x1 + (x2 - x1) * t
    sy = y1 + (y2 - y1) * t
    rows = max(1, _SWEEP_CHUNK // ax.size)      # see _SWEEP_CHUNK
    best = math.inf
    for r0 in range(0, sx.size, rows):
        sxc, syc = sx[r0:r0 + rows], sy[r0:r0 + rows]
        pax = sxc[:, None] - ax[None, :]                   # (rows, M)
        pay = syc[:, None] - ay[None, :]
        tt = (pax * abx[None, :] + pay * aby[None, :]) / safe_L2[None, :]
        tt = np.where(L2[None, :] > 0, np.clip(tt, 0.0, 1.0), 0.0)
        projx = ax[None, :] + tt * abx[None, :]
        projy = ay[None, :] + tt * aby[None, :]
        dist = np.hypot(sxc[:, None] - projx, syc[:, None] - projy) - hw[None, :]
        if excess is not None:
            dist = dist - excess[None, :]
        best = min(best, float(np.min(dist)))
    return best


def _foreign_via_arrays(pcb_data):
    """Cached (net_id, x, y, radius) numpy arrays for every via on the board. Vias
    are treated as present on ALL layers (a through-hole conservative over-
    approximation, matching the obstacle map / _foreign_seg_arrays). Rebuilt when
    the via count OR tail via changes (count alone goes stale across rip-reroute,
    #339)."""
    vt = pcb_data.vias[-1] if pcb_data.vias else None
    sig = (len(pcb_data.vias), (vt.x, vt.y, vt.net_id, getattr(vt, 'size', 0)) if vt is not None else None, getattr(pcb_data, '_copper_epoch', 0))
    cache = getattr(pcb_data, '_foreign_via_arr_cache', None)
    if cache is None or cache[0] != sig:
        nids, cx, cy, rad = [], [], [], []
        for v in pcb_data.vias:
            nids.append(v.net_id)
            cx.append(v.x); cy.append(v.y)
            rad.append((v.size if getattr(v, 'size', 0) and v.size > 0 else 0.0) / 2.0)
        cache = (sig, (np.asarray(nids, dtype=np.int64), np.asarray(cx, dtype=float),
                       np.asarray(cy, dtype=float), np.asarray(rad, dtype=float)))
        pcb_data._foreign_via_arr_cache = cache
    return cache[1]


def _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                          net_clearances=None, base_clearance=0.0,
                          window=_FOREIGN_PAD_WINDOW):
    """Min edge distance from a segment to any OTHER-net VIA (body), exact point-to-
    segment minus via radius. The via analogue of _seg_foreign_pad_dist; a negative
    result (centreline inside the via) is returned as-is. #436: `net_clearances`
    subtracts each foreign via's netclass excess over `base_clearance` (see
    _seg_foreign_seg_dist). `window` (mm): per-call scan radius."""
    nids, cx, cy, rad = _foreign_via_arrays(pcb_data)
    if cx.size == 0:
        return 1e9
    R = window
    if _seg_foreign_via_min_dist is not None:
        d_rs = _seg_foreign_via_min_dist(
            x1, y1, x2, y2,
            net_id, R,
            nids, cx, cy, rad,
            base_clearance,
            net_clearances if net_clearances else None,
        )
        if d_rs is not None:
            return d_rs
    mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    near = ((np.abs(cx - mx) <= R + abs(x2 - x1) / 2.0 + rad) &
            (np.abs(cy - my) <= R + abs(y2 - y1) / 2.0 + rad) & (nids != net_id))
    if not near.any():
        return 1e9
    fcx, fcy, fr = cx[near], cy[near], rad[near]
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 <= 0.0:
        d = np.hypot(fcx - x1, fcy - y1) - fr
    else:
        tt = np.clip(((fcx - x1) * dx + (fcy - y1) * dy) / l2, 0.0, 1.0)
        d = np.hypot(fcx - (x1 + tt * dx), fcy - (y1 + tt * dy)) - fr
    if net_clearances:
        fnid = nids[near]
        excess = np.array([max(0.0, float(net_clearances.get(int(f), base_clearance)) - base_clearance)
                           for f in fnid], dtype=float)
        d = d - excess
    return float(np.min(d))


def _foreign_hole_capsules(pcb_data):
    """Cached EXPOSED drill capsules: (net_id, ax, ay, bx, by, r, lc) numpy
    arrays, one row per pad whose drill is not covered by its own copper ring.
    Two populations:

      * no copper at all -- np_thru_hole mechanical / mounting holes, or a pad
        declaring no copper layer; and
      * #441 RING-UNCOVERED PLATED pads, whose copper ring is SMALLER than their
        drill (vfo_ctrl's U4 "MH": 0.001mm of copper over a 2.5mm drill). These
        have copper, so `_pad_has_no_copper` is False and the copper distance
        functions "see" them -- as a ~1um speck that keeps nothing off the real
        2.5mm hole. They were therefore invisible to every caller of this
        function: measured on vfo_ctrl, a board with FOUR 2.5mm mounting holes
        reported 0 foreign-hole capsules, and a track through a hole centre
        scored 1e9. Three tracks crossed U4.MH at v0.22.0 (one by 0.857mm,
        clean through) and four at HEAD. check_drc grades this population
        (its copper-to-hole branch names this pad) and
        add_drill_hole_obstacles stamps it; this list is the third consumer and
        was the one that did not, so the passes that MOVE copper could put it
        back over a hole the router had kept clear.

    The pad / segment / via distance trio all measure to COPPER, so they never
    see these holes; but a track crossing one is a real fab short (check_drc's
    track-hole rule, issue #233), gated by the higher NPTH-to-track floor. Holes
    are through, so the distance is layer-agnostic. Round drills degenerate to a
    zero-length capsule (a=b). Rebuilt when the board's pad count changes (pads
    are static during routing, so this almost never refires).

    `lc` is the hole pad's OWN resolved `local_clearance` (#760). check_drc
    grades this same geometry at `max(npth_clr, lc)` (#326/#505), so a consumer
    that prices every hole at one flat floor decides below what the grader
    requires on a pad carrying an override above the fab floor (corpus: ulx3s
    AUDIO1, drill 1.700, override 0.400 vs the 0.20 floor). Callers opt in via
    `_seg_foreign_hole_dist(..., base_clearance=...)`; the array is inert for
    the 0.0 that every other corpus NPTH pad carries."""
    pbn = pcb_data.pads_by_net
    cache = getattr(pcb_data, '_foreign_hole_cap_cache', None)
    trust = getattr(pcb_data, '_foreign_pad_arr_trust', False)
    pad_rev = (getattr(pcb_data, '_paste_assoc_rev', 0), getattr(pcb_data, '_pad_geom_rev', 0))
    trust_key = None
    if trust:
        _meta = getattr(pcb_data, '_board_pad_bounds_meta', None)
        if isinstance(_meta, tuple) and isinstance(_meta[0], tuple) and _meta[0][0] == id(pbn):
            trust_key = (_meta[0], pad_rev)
            if (cache is not None and len(cache) == 4
                    and cache[2] is pbn and cache[1] == trust_key):
                return cache[3]
    sig = (sum(len(p) for p in pbn.values()), pad_rev, getattr(pcb_data, '_copper_epoch', 0))
    # Codex Wave 84 M1/L5: require identical pbn container (prevents id() reuse),
    # and NEVER promote stale arrays when a validated trust_key differs!
    if (cache is not None and len(cache) == 4
            and cache[2] is pbn and cache[0] == sig
            and (trust_key is None or cache[1] is None or cache[1] == trust_key)):
        if trust_key is not None and cache[1] is None:
            # Verify live pad geometry matches trust_key before sealing
            if _pad_geom_sig(pbn) == trust_key[0]:
                pcb_data._foreign_hole_cap_cache = (sig, trust_key, pbn, cache[3])
                return cache[3]
        else:
            return cache[3]
    from check_drc import _pad_has_no_copper
    from kicad_parser import pad_drill_capsule
    nid, ax, ay, bx, by, r, lc = [], [], [], [], [], [], []
    for pad_net, pads in pbn.items():
        for pad in pads:
            if (getattr(pad, 'drill', 0) or 0) <= 0:
                continue
            # #441: ring-uncovered PLATED pads join the no-copper ones --
            # same test add_drill_hole_obstacles and check_drc use, so the
            # map, the grader and the movers agree on what an exposed drill
            # is.
            if not (_pad_has_no_copper(pad)
                    or max(pad.size_x, pad.size_y) < pad.drill):
                continue
            (p1x, p1y), (p2x, p2y), hr = pad_drill_capsule(pad)
            nid.append(pad_net)
            ax.append(p1x); ay.append(p1y); bx.append(p2x); by.append(p2y)
            r.append(hr)
            lc.append(getattr(pad, 'local_clearance', 0.0) or 0.0)
    arrays = (np.asarray(nid, dtype=np.int64), np.asarray(ax, dtype=float),
              np.asarray(ay, dtype=float), np.asarray(bx, dtype=float),
              np.asarray(by, dtype=float), np.asarray(r, dtype=float),
              np.asarray(lc, dtype=float))
    pcb_data._foreign_hole_cap_cache = (sig, trust_key, pbn, arrays)
    return arrays


def _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                           window=_FOREIGN_PAD_WINDOW, base_clearance=None):
    """Min edge distance from a segment to any OTHER-net NPTH drill hole (the
    hole analogue of _seg_foreign_via_dist). Exact segment-to-capsule distance
    minus the hole radius; a negative result (segment over the hole) is returned
    as-is. Own-net holes are excluded (a track legitimately reaches its own
    mounting-hole pad). 1e9 when there are no foreign holes.

    #760: with `base_clearance` (the caller's flat NPTH floor), each hole's own
    `local_clearance` EXCESS over that floor is subtracted from its distance --
    the same trick #436 uses for foreign net-class clearance, so the single
    returned number stays directly comparable against the flat floor while
    honoring check_drc's per-hole `max(npth_clr, lc)`. Omitted (the default)
    keeps every existing caller bit-identical, so the sites #617 deliberately
    left flat stay flat."""
    nid, hax, hay, hbx, hby, hr, hlc = _foreign_hole_capsules(pcb_data)
    if nid.size == 0:
        return 1e9
    R = window
    if _seg_foreign_hole_min_dist is not None:
        d_rs = _seg_foreign_hole_min_dist(
            x1, y1, x2, y2,
            net_id, R,
            nid, hax, hay, hbx, hby, hr, hlc,
            base_clearance,
        )
        if d_rs is not None:
            return d_rs
    hminx = np.minimum(hax, hbx) - hr; hmaxx = np.maximum(hax, hbx) + hr
    hminy = np.minimum(hay, hby) - hr; hmaxy = np.maximum(hay, hby) + hr
    near = ((hmaxx >= min(x1, x2) - R) & (hminx <= max(x1, x2) + R) &
            (hmaxy >= min(y1, y2) - R) & (hminy <= max(y1, y2) + R) & (nid != net_id))
    if not near.any():
        return 1e9
    ax, ay, bx, by, rr = hax[near], hay[near], hbx[near], hby[near], hr[near]
    d = _seg_capsule_axis_dist(x1, y1, x2, y2, ax, ay, bx, by) - rr
    if base_clearance is not None:
        d = d - np.maximum(0.0, hlc[near] - base_clearance)
    return float(np.min(d))


def _seg_capsule_axis_dist(x1, y1, x2, y2, ax, ay, bx, by):
    """Exact distance from segment (x1,y1)-(x2,y2) to each capsule AXIS segment
    (ax,ay)-(bx,by) (vectorized over the capsule arrays), returned per capsule.
    Segment-to-segment distance = min of the four endpoint-to-other-segment
    distances, or 0 where the two segments properly cross -- the same measure
    check_drc uses for track-hole."""
    def pt_to_seg(px, py, qx1, qy1, qx2, qy2):
        dx = qx2 - qx1; dy = qy2 - qy1
        L2 = dx * dx + dy * dy
        safe = np.where(L2 > 0, L2, 1.0)
        t = np.clip(((px - qx1) * dx + (py - qy1) * dy) / safe, 0.0, 1.0)
        return np.hypot(px - (qx1 + t * dx), py - (qy1 + t * dy))
    d = np.minimum(pt_to_seg(ax, ay, x1, y1, x2, y2),
                   pt_to_seg(bx, by, x1, y1, x2, y2))
    d = np.minimum(d, pt_to_seg(x1, y1, ax, ay, bx, by))
    d = np.minimum(d, pt_to_seg(x2, y2, ax, ay, bx, by))
    # Proper crossing -> distance 0 (orientation sign test, per capsule).
    sdx, sdy = x2 - x1, y2 - y1
    hdx, hdy = bx - ax, by - ay
    o1 = sdx * (ay - y1) - sdy * (ax - x1)
    o2 = sdx * (by - y1) - sdy * (bx - x1)
    o3 = hdx * (y1 - ay) - hdy * (x1 - ax)
    o4 = hdx * (y2 - ay) - hdy * (x2 - ax)
    crossing = (o1 * o2 < 0) & (o3 * o4 < 0)
    return np.where(crossing, 0.0, d)


def _pair_floor(config, net_id, layer=None):
    """`(base_clearance, net_clearances)` for the foreign-distance helpers
    above, so a caller's uniform `dist >= base + w/2` check enforces the
    clearance check_drc grades each pair at (#1136): the moving net's own
    floor (`pair_clearance(net, net)`, max(clearance, its class)) with each
    foreign net's class excess folded in by the helper; on a layer a
    .kicad_dru rule governs, the rule REPLACES the pair value, so the base is
    the rule and no class excess is folded. With nothing declared this is
    `(config.clearance, None)`, the arguments these callers always passed."""
    pc = getattr(config, 'pair_clearance', None)
    if pc is None:
        return config.clearance, None
    own = pc(net_id, net_id)
    rules = getattr(config, 'layer_clearances', None) or {}
    if layer is not None and layer in rules:
        return config.layer_clearance(layer, own), None
    return own, (getattr(config, 'net_clearances', None) or None)


def _unblock_via_refit(pcb_data, net_id, x, y, rec, config):
    """Re-validate a registered #189 unblock via against CURRENT copper (#339).

    The registration was validated against the copper of ITS moment; a later
    rip-reroute cascade can move foreign copper closer (cynthion: MEZZANINE5's
    re-route landed 0.35mm from a cell registered when it was legal, and the
    emitted 0.45 via grazed it by 39um). Try the registered size first, then
    the fab-floor ladder's smaller vias (shrink-to-fit, same spirit as #189's
    escalation); return the first that clears foreign copper mm-exactly, or
    None when nothing fits (caller keeps the registered size -- honest DRC).

    Each foreign item is priced at the clearance check_drc grades the pair at
    (#1136, `_pair_floor`): per copper layer against tracks and pads, the
    stack against vias. A board that declares no class and no .kicad_dru
    rule reads `config.clearance` throughout."""
    from fab_tiers import escalation_rungs
    import routing_defaults as defaults
    eps = defaults.UNBLOCK_REFIT_MARGIN_MM
    layers = [l for l in (pcb_data.board_info.copper_layers or []) if l.endswith('.Cu')]
    ncu = len(layers) or 2
    cands = [rec]
    # escalation_rungs, not the ladder: empty under --escalation off, raised
    # to the board's own minimums under board (#857) and the net's rule
    # minimums (#530).
    for f in escalation_rungs(ncu, extra_floors=config.rule_floors(net_id)):
        pair = (round(f['via_diameter'], 3), round(f['via_drill'], 3))
        if pair[0] < rec[0] - 1e-9 and pair not in cands:
            cands.append(pair)
    _own, _ncl = _pair_floor(config, net_id)
    _stack = (config.stack_clearance(_own)
              if hasattr(config, 'stack_clearance') else _own)
    _per_layer = {layer: _pair_floor(config, net_id, layer) for layer in layers}
    # Validate _foreign_seg_arrays ONCE across this read-only multi-layer loop
    # (saves up to 24x repeated cache-digest checks per refit on 8L boards).
    _prev_trust = getattr(pcb_data, '_foreign_seg_arr_trust', False)
    _prev_pad_trust = getattr(pcb_data, '_foreign_pad_arr_trust', False)
    try:
        if layers and not _prev_trust:
            _foreign_seg_arrays(pcb_data, layers[0])
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            pcb_data._foreign_seg_arr_trust = True
        if layers and not _prev_pad_trust:
            _foreign_pad_arrays(pcb_data, layers[0])
            _fpa_c = getattr(pcb_data, '_foreign_pad_arr_cache', None)
            _ensure_pad_bounds_meta(pcb_data, _sig=_fpa_c[0] if _fpa_c is not None else None)
            pcb_data._foreign_pad_arr_trust = True
        for vs, dr in cands:
            ok = True
            for layer in layers:
                _base, _lncl = _per_layer[layer]
                need = vs / 2.0 + _base - eps
                if _seg_foreign_seg_dist(pcb_data, net_id, x, y, x, y, layer,
                                         net_clearances=_lncl,
                                         base_clearance=_base) < need:
                    ok = False
                    break
                if _pt_foreign_pad_dist(pcb_data, net_id, x, y, layer,
                                        base_clearance=_base,
                                        net_clearances=_lncl) < need:
                    ok = False
                    break
            if ok and _seg_foreign_via_dist(
                    pcb_data, net_id, x, y, x, y,
                    layers[0] if layers else 'F.Cu', net_clearances=_ncl,
                    base_clearance=_stack) < vs / 2.0 + _stack - eps:
                ok = False
            # #671: _seg_foreign_via_dist is FOREIGN-only, and copper clearance
            # should be -- two same-net barrels may touch. The DRILL hole-to-hole
            # minimum may not: it is a mechanical fab rule that applies to every
            # pair of holes regardless of net (_via_drill_exclusion_radius:
            # "same-net vias may touch copper but not drills"). Without this a
            # shrunk via-in-pad could be approved inside hole-to-hole of its own
            # net's via -- the class #671 reports.
            if ok:
                _h2h = getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0
                if _h2h > 0:
                    for _v in (pcb_data.vias or ()):
                        if _v.net_id != net_id:
                            continue          # foreign handled above, at clearance
                        if math.hypot(_v.x - x, _v.y - y) < \
                                dr / 2.0 + (_v.drill or 0.0) / 2.0 + _h2h:
                            ok = False
                            break
            if ok:
                return (vs, dr)
        return None
    finally:
        if not _prev_trust:
            pcb_data._foreign_seg_arr_trust = False
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if not _prev_pad_trust:
            pcb_data._foreign_pad_arr_trust = False


def _emit_via_size(pcb_data, gx, gy, config, net_id=None, x=None, y=None):
    """(size, drill) for a via the route conversion emits at cell (gx, gy). If a #189
    via-in-pad unblock placed a DRC-legal shrunk via here, return THAT size so the
    emitted via matches it -- a full config.via_size via at the same cell would graze
    the neighbouring foreign pad the shrunk via was sized to clear (issue #212).
    With net_id + mm coords, the registered size is RE-VALIDATED against current
    copper and shrunk to fit (#339) -- registrations go stale across rip-reroute.
    Otherwise return the configured via size."""
    sizes = getattr(pcb_data, '_unblock_via_sizes', None)
    rec = sizes.get((gx, gy)) if sizes is not None else None
    if rec is None:
        rec = (config.via_size, config.via_drill)
    # Re-validate EVERY emitted via against current copper (#339): the #189
    # unblock retry's allowed-cell window lets A* place a via on a cell whose
    # via-blocking says no (that is the window's purpose -- reaching a boxed
    # pad), and rip-reroute can move foreign copper toward any cell after its
    # blocking was computed. A via that would ship grazing shrinks to the
    # largest fab-ladder size that clears; clean vias return unchanged (the
    # first candidate fits). If even the smallest grazes, ship rec -- honest.
    if net_id is not None and x is not None and y is not None:
        refit = _unblock_via_refit(pcb_data, net_id, x, y, rec, config)
        if _unblock_debug():
            print(f"      EMIT-REFIT: cell=({gx},{gy}) {rec} -> {refit} net={net_id} at ({x},{y})")
        if refit is not None:
            return refit
    return rec


def _fab_track_floor(pcb_data) -> float:
    """Smallest manufacturable track width for this board (issue #176): the JLC
    fab minimum for the board's copper-layer count (0.0889 mm on 4+ layers,
    0.127 mm on 2). Necking a grazing terminal must not emit copper below this --
    the old 0.05 mm grid-step floor produced sub-fab tracks that pass our
    clearance-only DRC but would fail KiCad's built-in track-width rule."""
    from list_nets import fab_floors
    n = 2
    try:
        n = len(pcb_data.board_info.copper_layers) or 2
    except (AttributeError, TypeError):
        pass
    return fab_floors(n)['track_width']


#: An edge gap within this of the rule is AT the rule (#1159). 1 nm: the writer
#: emits coordinates to 1 nm, so nothing finer survives into the file.
NECK_GRAZE_TOL = 1e-6


def _hard_terminal_why(entry):
    """What a `_neck_terminal_grazes` hard entry is, for the refusal message.

    An entry is ``(segment, raw edge distance, short_by)``: `short_by` is None
    for a physical overlap and the clearance shortfall (mm) for a graze that
    only a narrower terminal could clear under ``--escalation off`` (#1159 --
    a 0.5 mm gap is not an overlap)."""
    s, d_raw, short_by = entry
    if short_by is None:
        return (f"terminal copper on {s.layer} would OVERLAP a foreign track/via "
                f"(edge dist {d_raw:.3f}mm < floor half-width)", "a short")
    return (f"terminal copper on {s.layer} is {short_by * 1000:.1f}um inside a "
            f"foreign object's clearance and --escalation off forbids necking it",
            "a clearance violation")


def _neck_terminal_grazes(segments, term_pts, pcb_data, net_id, config, floor=None):
    """Neck a TERMINAL-connection segment that grazes foreign copper, down to `floor`.

    A route's terminal connects to an off-grid pad / fanout escape: the
    exact-endpoint stub and the first/last on-grid leg are laid geometrically and
    the endpoint region is obstacle-exempt (so the net can reach its own pad), so a
    full-width terminal can sit sub-clearance to NEIGHBOURING foreign copper -- a pad
    (#157, e.g. tigard Net-(R7-Pad2) grazing the VREG pad by 8um) OR another net's
    track/via (#212: a +1V2 terminal into a cap pad grazing a wide +3V3 trace by
    ~15um). Narrowing the offending terminal segment restores clearance without
    moving the centreline, so connectivity is preserved; a graze the floor width
    still can't clear is left for the DRC report. Only segments touching a terminal
    point are considered (the A* body keep-outs already enforce clearance mid-route).

    Returns ``(necked, hard)``; each `hard` entry is ``(segment, raw edge
    distance, short_by)`` (see `_hard_terminal_why`). `hard` lists terminal segments whose RAW
    geometric centreline sits closer than floor/2 to foreign track/via copper:
    even at the fab-floor width the copper physically OVERLAPS the foreign net
    -- a shipped SHORT no neck can fix (ux pf8/pf9: a GND terminal bridge into
    C61 slashed across SDRAM_A2's In1.Cu trunk; the neck took it to the 0.0889
    floor and the crossing shipped). Callers at route-attempt boundaries treat
    a non-empty `hard` as route failure -- an honest failure beats a shipped
    short -- while clearance-only grazes stay in the neck regime. The hard test
    uses RAW distances (no #436 class excess, no #326 pad-override adjustment):
    those model CLEARANCE rules, and folding them in would reject legal copper
    that merely violates clearance (which stays a visible DRC flag).

    `floor` defaults to the board's fab track-width minimum (issue #176): necking
    to the grid step (0.05 mm) used to emit sub-fab-floor copper."""
    if floor is None:
        # #530: the fab floor raised to this net's own rule / board minimum.
        floor = config.track_floor(net_id, None, _fab_track_floor(pcb_data)) \
            if hasattr(config, 'track_floor') else _fab_track_floor(pcb_data)
    # #436: neck against the moving net's own class floor, folding each foreign
    # object's class excess, so a terminal grazing a wider (controlled-impedance)
    # neighbour necks to the pairwise max(classOwn, classForeign), not the flat
    # global clearance. Inert on an all-Default board.
    nc = getattr(config, 'net_clearances', None) or None
    if hasattr(config, 'pair_clearance'):
        own = config.pair_clearance(net_id, net_id)
    elif hasattr(config, 'obstacle_clearance'):
        own = config.obstacle_clearance(net_id)
    else:
        own = config.clearance
    def touches(s):
        for tx, ty in term_pts:
            if (abs(s.start_x - tx) < 1e-6 and abs(s.start_y - ty) < 1e-6) or \
               (abs(s.end_x - tx) < 1e-6 and abs(s.end_y - ty) < 1e-6):
                return True
        return False
    necked = 0
    hard = []
    touching = [s for s in segments if touches(s)]
    if not touching:
        return necked, hard
    from sense_branch import terminal_sense_dist
    _prev_trust = getattr(pcb_data, '_foreign_seg_arr_trust', False)
    _prev_pad_trust = getattr(pcb_data, '_foreign_pad_arr_trust', False)
    try:
        if not _prev_trust:
            _foreign_seg_arrays(pcb_data, touching[0].layer)
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            pcb_data._foreign_seg_arr_trust = True
        if not _prev_pad_trust:
            _foreign_pad_arrays(pcb_data, touching[0].layer)
            _fpa_c = getattr(pcb_data, '_foreign_pad_arr_cache', None)
            _ensure_pad_bounds_meta(pcb_data, _sig=_fpa_c[0] if _fpa_c is not None else None)
            pcb_data._foreign_pad_arr_trust = True
        for s in touching:
            # Nearest foreign EDGE on this layer -- pad or track/via, whichever is
            # closer. Pad distances are override-adjusted (#326): a pad's local/
            # footprint clearance above the base is subtracted, so the allowed_half
            # below necks to the pad's OWN required clearance.
            # #498: a .kicad_dru layer rule replaces the pair clearance on s.layer.
            own_l = (config.layer_clearance(s.layer, own)
                     if hasattr(config, 'layer_clearance') else own)
            win = _scan_window(pcb_data, own_l + s.width / 2.0, nc)
            d_pad = _seg_foreign_pad_dist(
                pcb_data, net_id, s.start_x, s.start_y, s.end_x, s.end_y, s.layer,
                base_clearance=own_l, net_clearances=nc, window=win)
            d_seg_raw = None
            if _SEG_DIST_EXACT and _seg_foreign_seg_min_dist_pair is not None:
                _nid, _fax, _fay, _fbx, _fby, _fhw = _foreign_seg_arrays(pcb_data, s.layer)
                if _nid.size == 0:
                    d_seg_adj, d_seg_raw = 1e9, 1e9
                else:
                    _fminx, _fmaxx, _fminy, _fmaxy = _foreign_seg_bboxes(pcb_data, s.layer, validated=True)
                    _exempt = _foreign_seg_exempt(pcb_data, s.layer, net_id, _nid.size, validated=True)
                    _pair_res = _seg_foreign_seg_min_dist_pair(
                        float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y),
                        int(net_id), float(_FOREIGN_PAD_WINDOW), float(win),
                        _nid, _fax, _fay, _fbx, _fby, _fhw,
                        _fminx, _fmaxx, _fminy, _fmaxy, _exempt,
                        float(own_l), nc if nc else None, None,
                    )
                    if _pair_res is not None:
                        d_seg_adj, d_seg_raw = _pair_res
                    else:
                        d_seg_adj = _seg_foreign_seg_dist(
                            pcb_data, net_id, s.start_x, s.start_y, s.end_x, s.end_y,
                            s.layer, net_clearances=nc, base_clearance=own_l)
            else:
                d_seg_adj = _seg_foreign_seg_dist(
                    pcb_data, net_id, s.start_x, s.start_y, s.end_x, s.end_y, s.layer,
                    net_clearances=nc, base_clearance=own_l)
            d = d_pad if d_pad < d_seg_adj else d_seg_adj
            # #1279: the net's own protected sense copper is foreign here too,
            # except where the terminal lies on the branch's join pad.
            _sense_d = terminal_sense_dist(pcb_data, net_id, s.start_x, s.start_y,
                                           s.end_x, s.end_y, s.layer, s.width / 2.0)
            if _sense_d < d:
                d = _sense_d
            # #1159: a graze is an edge gap BELOW the rule. Copper exactly at the
            # rule is legal (the writer emits 1 nm coordinates, so 1 nm is the
            # only tolerance the test needs); the 1e-4 margin belongs to the neck
            # TARGET, once a real graze exists, and never to the trigger.
            short_by = own_l - (d - s.width / 2.0)
            if short_by > NECK_GRAZE_TOL:
                allowed_half = d - own_l - 1e-4  # 1e-4: stay just inside the rule
                # Hard test BEFORE necking, on the RAW track/via distance: a
                # centreline within floor/2 of a foreign copper EDGE overlaps it
                # at any emittable width -- a physical short, not a graze.
                if d_seg_raw is None:
                    d_seg_raw = _seg_foreign_seg_dist(
                        pcb_data, net_id, s.start_x, s.start_y, s.end_x, s.end_y,
                        s.layer, window=win)
                d_raw = d_seg_raw if d_seg_raw < _sense_d else _sense_d
                if d_raw < floor / 2.0 - 1e-6:
                    hard.append((s, d_raw, None))
                    continue
                new_w = max(floor, 2.0 * allowed_half)
                if new_w < s.width - 1e-9:
                    # --escalation off: a graze that only a narrower terminal can
                    # clear is a refusal, not narrower copper. It joins the hard
                    # list so the caller fails the route and reports it (#842),
                    # carrying how far short of the rule it is (#1159): it is a
                    # clearance graze, not a short.
                    from fab_tiers import may_narrow, note_narrowing
                    if not may_narrow():
                        hard.append((s, d_raw, short_by))
                        continue
                    note_narrowing(net_id, 'track_width', s.width, new_w, 'terminal neck')
                    s.width = round(new_w, 4)
                    pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                    necked += 1
    finally:
        if not _prev_trust:
            pcb_data._foreign_seg_arr_trust = False
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
        if not _prev_pad_trust:
            pcb_data._foreign_pad_arr_trust = False
        if necked > 0:
            pcb_data._foreign_seg_arr_cache = None
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            pcb_data._gopn_cache = None
    return necked, hard


def _neck_route_terminal_grazes(segments, path, coord, start_original, end_original,
                                pcb_data, net_id, config):
    """Run _neck_terminal_grazes for a converted multipoint edge/tap, recomputing the
    terminal points from the path endpoints + original pad positions. Called AFTER
    _apply_neckdown_widths / uniform_width so the graze-neck is authoritative: those
    passes rebuild every width from the pad-distance taper and would otherwise restore
    a grazing terminal to full/base width, undoing the neck (issue #212).

    Returns the `hard` list from _neck_terminal_grazes: terminal copper that
    physically OVERLAPS a foreign track/via even at the fab floor. Callers must
    treat a non-empty return as edge/route FAILURE (shipped-short class, ux
    pf9) -- the neck alone cannot fix a crossing."""
    if pcb_data is None or not path:
        return []
    term_pts = [coord.to_float(path[0][0], path[0][1]),
                coord.to_float(path[-1][0], path[-1][1])]
    if start_original:
        term_pts.append((start_original[0], start_original[1]))
    if end_original:
        term_pts.append((end_original[0], end_original[1]))
    _necked, _hard = _neck_terminal_grazes(segments, term_pts, pcb_data,
                                           net_id, config)
    return _hard


def _merge_terminal_to_exact(path, term_idx, neighbor_idx, original, pts,
                             pcb_data, net_id, config, layer_names):
    """#4: route.py is on-grid, but a route's TERMINAL connects to an off-grid pad
    or fanout escape. When the terminal grid cell lands inside a foreign pad's
    clearance (a quantised stand-in for the real, off-grid endpoint) but the EXACT
    endpoint -- and the segment from the neighbour point to it -- clear that pad,
    replace pts[term_idx] with the exact endpoint so the terminal segment runs to
    the clean point and the grazing grid-cell vertex disappears. Returns True if
    merged (caller then skips the separate connection stub). Uses explicit path
    indices, not coordinate matching, so float noise can't pick the wrong segment."""
    if original is None or len(path) < 2:
        return False
    if path[term_idx][2] != path[neighbor_idx][2]:
        return False  # via at the very endpoint -> leave it on grid
    ox, oy, ol = original
    if layer_names[path[term_idx][2]] != ol:
        return False
    fx, fy = pts[term_idx]
    if abs(ox - fx) < 1e-9 and abs(oy - fy) < 1e-9:
        return False  # exact endpoint already is the grid cell
    # #1136: each foreign pad at the clearance check_drc grades the pair at
    # on this layer (the base, with the foreign class excess folded per pad).
    _base, _ncl = _pair_floor(config, net_id, ol)
    margin = _base + config.get_net_track_width(net_id, ol) / 2.0
    if _pt_foreign_pad_dist(pcb_data, net_id, fx, fy, ol,
                            base_clearance=_base,
                            net_clearances=_ncl) >= margin:
        return False  # grid cell already clear -> nothing to fix
    if _pt_foreign_pad_dist(pcb_data, net_id, ox, oy, ol,
                            base_clearance=_base,
                            net_clearances=_ncl) < margin:
        return False  # exact endpoint also too close (placement) -> can't fix here
    nx, ny = pts[neighbor_idx]
    # Only relocate the endpoint of a SHORT terminal segment. simplify_path (caller,
    # before this) collapses collinear runs, so the terminal segment can be long;
    # moving its far end to an off-grid point would tilt the whole run into a long
    # diagonal that cuts across cells reserved for other copper (keks #158). When the
    # terminal segment is longer than ~1 grid cell, keep the grid endpoint and let the
    # caller's short connecting stub run out to the exact point instead.
    if math.hypot(nx - fx, ny - fy) > 1.5 * config.grid_step:
        return False  # long terminal segment -> keep grid end + short stub
    if _seg_foreign_pad_dist(pcb_data, net_id, ox, oy, nx, ny, ol,
                             base_clearance=_base,
                             net_clearances=_ncl) < margin - 1e-6:
        return False  # merged terminal segment would graze -> keep grid + stub
    pts[term_idx] = (ox, oy)
    return True


def compute_pad_exit_direction(pad, pcb_data=None) -> Optional[Tuple[int, int]]:
    """Preferred 8-connected outward exit direction (dx, dy) for a rectangular SMD pad.

    Uses the KiCad parser's board-frame dimensions (``size_x``, ``size_y`` already
    rotated for 90/270-deg pads) plus residual ``rect_rotation`` (diagonal tilt) so
    orthogonal rotated pads are never double-rotated.
    """
    if pad is None or getattr(pad, 'shape', '') == 'circle':
        return None
    sx = float(getattr(pad, 'size_x', 0.0) or 0.0)
    sy = float(getattr(pad, 'size_y', 0.0) or 0.0)
    if min(sx, sy) <= 0.0 or max(sx, sy) / min(sx, sy) < 1.2:
        return None
    # Parser already folded 90/270-deg rotations into size_x/size_y; rect_rotation
    # holds only the remaining non-orthogonal tilt (if any).
    tilt = float(getattr(pad, 'rect_rotation', 0.0) or 0.0)
    if sy >= sx:
        long_rad = math.radians((tilt + 90.0) % 180.0)
    else:
        long_rad = math.radians(tilt % 180.0)
    lx, ly = math.cos(long_rad), math.sin(long_rad)
    fx, fy = -ly, lx  # face normal

    # Determine outward vector from footprint centroid if available
    ox, oy = 0.0, 0.0
    ref = getattr(pad, 'component_ref', None)
    if pcb_data is not None and ref:
        fp = (getattr(pcb_data, 'footprints', None) or {}).get(ref)
        fp_pads = getattr(fp, 'pads', None) if fp is not None else None
        if fp_pads and len(fp_pads) >= 2:
            cx = sum(getattr(p, 'global_x', 0.0) for p in fp_pads) / len(fp_pads)
            cy = sum(getattr(p, 'global_y', 0.0) for p in fp_pads) / len(fp_pads)
            ox = getattr(pad, 'global_x', 0.0) - cx
            oy = getattr(pad, 'global_y', 0.0) - cy

    olen = math.hypot(ox, oy)
    if olen > 1e-4:
        ox /= olen
        oy /= olen
        dot_long = ox * lx + oy * ly
        dot_face = ox * fx + oy * fy
        if abs(dot_long) >= abs(dot_face):
            vx, vy = (lx, ly) if dot_long >= 0.0 else (-lx, -ly)
        else:
            vx, vy = (fx, fy) if dot_face >= 0.0 else (-fx, -fy)
    else:
        vx, vy = lx, ly

    # Quantize unit vector to nearest 8-connected direction
    ang = math.atan2(vy, vx)
    octant = int(round(ang / (math.pi / 4.0))) % 8
    _OCT_DIRS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
    return _OCT_DIRS[octant]


def _create_grid_router(config, net_id, attraction_path=None, **kwargs):
    """Instantiate GridRouter, forwarding off-lane pricing kwargs when supported,
    and return `(router, lane_terms_configured)`."""
    lane_configured = False
    if attraction_path:
        from bus_corridor import lane_router_init_kwargs
        lane_kw = lane_router_init_kwargs(GridRouter, config, net_id, attraction_path)
        if lane_kw:
            try:
                return GridRouter(**kwargs, **lane_kw), True
            except TypeError:
                pass
    return GridRouter(**kwargs), lane_configured


from contextlib import contextmanager as _se_contextmanager
from contextvars import ContextVar as _se_ContextVar

_FINE_GRID_RESCUE_SEARCH = _se_ContextVar("_wt5_fine_grid_rescue_search", default=False)


def in_fine_grid_rescue_search() -> bool:
    """True inside per-net fine-parameter rescue searches (net_rescue.py)."""
    return bool(_FINE_GRID_RESCUE_SEARCH.get())


@_se_contextmanager
def fine_grid_rescue_search(enabled: bool = True):
    """Mark searches launched from net_rescue so bidirectional weighted-A* is skipped."""
    if not enabled:
        yield
        return
    token = _FINE_GRID_RESCUE_SEARCH.set(True)
    try:
        yield
    finally:
        _FINE_GRID_RESCUE_SEARCH.reset(token)


def _board_via_economy_meta(pcb_data):
    """Cached (pour_nets_by_layer, th_pad_ratio, f_smd_cnt, b_smd_cnt) for via-economy."""
    if pcb_data is None:
        return {}, 0.0, 0, 0
    zones = getattr(pcb_data, 'zones', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    sig = (len(zones), len(pads_by_net))
    cached = getattr(pcb_data, '_wt7_via_econ_meta_cache', None)
    if cached is not None and cached[0] == sig:
        return cached[1], cached[2], cached[3], cached[4]
    from kicad_parser import pour_zones, pad_is_plated_through
    pour_nets_by_layer = {}
    for z in pour_zones(zones):
        zl = getattr(z, 'layer', None)
        if zl:
            pour_nets_by_layer.setdefault(zl, set()).add(getattr(z, 'net_id', 0))
    total_pads = 0
    th_pads = 0
    f_smd = 0
    b_smd = 0
    for pads in pads_by_net.values():
        for p in pads:
            if getattr(p, 'pad_type', '') == 'np_thru_hole':
                continue
            total_pads += 1
            if pad_is_plated_through(p):
                th_pads += 1
            else:
                pls = getattr(p, 'layers', None) or ()
                if 'F.Cu' in pls:
                    f_smd += 1
                if 'B.Cu' in pls:
                    b_smd += 1
    th_ratio = (th_pads / total_pads) if total_pads > 0 else 0.0
    pcb_data._wt7_via_econ_meta_cache = (sig, pour_nets_by_layer, th_ratio, f_smd, b_smd)
    return pour_nets_by_layer, th_ratio, f_smd, b_smd


def _layer_has_foreign_pour(pcb_data, layer_name: str, net_id: int) -> bool:
    pour_nets_by_layer, _, _, _ = _board_via_economy_meta(pcb_data)
    pnids = pour_nets_by_layer.get(layer_name)
    if not pnids:
        return False
    return any(pn != net_id for pn in pnids)


def _effective_layer_costs(pcb_data, config, net_id):
    try:
        from si_enforce import effective_ref_plane_layer_costs
        costs = list(effective_ref_plane_layer_costs(pcb_data, config, net_id))
    except Exception:
        costs = list(config.get_layer_costs())
    # Pro-PCB 2L unpoured calibration:
    # On 2-layer boards with NO pour zones on B.Cu and default [1.0, 3.0]:
    # 1. If the board is B.Cu-SMD-dominant (e.g. components placed on bottom side:
    #    b_smd >= 20 and b_smd >= 2 * f_smd, and no pours on F.Cu either),
    #    treat B.Cu as the primary layer (1.0x) and F.Cu as gentle secondary (1.8x).
    # 2. Otherwise if the board has substantial TH pad ratio (>= 20%), soften B.Cu
    #    from 3.0x to 1.8x (default KICAD_UNPOURED_2L_BCU_COST=1.8) so both layers
    #    work as clean routing planes without 3.0x pop-up thrashing.
    # Never touches poured 2L boards or explicit non-default caller layer_costs!
    _binfo = getattr(pcb_data, 'board_info', None) if pcb_data is not None else None
    _phys_cu = set(getattr(_binfo, 'copper_layers', None) or ()) if _binfo is not None else set()
    _cfg_cu = set(config.layers or ())
    if (pcb_data is not None
            and len(costs) == 2
            and len(config.layers) == 2
            and _cfg_cu == {'F.Cu', 'B.Cu'}
            and (not _phys_cu or _phys_cu == {'F.Cu', 'B.Cu'})):
        _raw_bcu = os.environ.get('KICAD_UNPOURED_2L_BCU_COST', '3.0').strip()
        try:
            _target_bcu = float(_raw_bcu)
        except ValueError:
            _target_bcu = 3.0
        _f_idx = config.layers.index('F.Cu')
        _b_idx = config.layers.index('B.Cu')
        if costs[_f_idx] == 1000 and costs[_b_idx] == 3000:
            pour_nets_by_layer, th_ratio, f_smd, b_smd = _board_via_economy_meta(pcb_data)
            if not pour_nets_by_layer.get('B.Cu'):
                if (os.environ.get('KICAD_FLIP_BSMD_2L', '0') == '1'
                        and not pour_nets_by_layer.get('F.Cu')
                        and b_smd >= 20 and b_smd >= 2 * max(f_smd, 1)):
                    costs[_b_idx] = 1000
                    _flip_sec = _target_bcu if 1.0 <= _target_bcu < 2.99 else 1.8
                    costs[_f_idx] = int(round(_flip_sec * 1000))
                elif 1.0 <= _target_bcu < 2.99 and th_ratio >= 0.20:
                    costs[_b_idx] = int(round(_target_bcu * 1000))
    return costs


def _configure_pro_router_features(router, config: GridRouteConfig,
                                   pcb_data=None, net_id: int = -1,
                                   track_margin=0.0) -> None:
    """Feature-detected wiring for Track 1 Rust Pro-PCB primitives.

    No-op on binaries without these optional methods; activates automatically
    when Track 1's GridRouter extensions are compiled in.
    """
    from routing_config import REFERENCE_GRID_STEP
    gs = float(getattr(config, 'grid_step', 0.1) or 0.1)
    # 1. Soft short-dip via penalty: 4.5 mm / 0.75x on unpoured 2L TH-rich or
    #    B.Cu-SMD boards (curbs short TH-board hops), 3.5 mm / 0.50x elsewhere.
    if hasattr(router, 'set_via_short_dip_penalty'):
        _dip_mm, _dip_mult = 3.5, 0.50
        if pcb_data is not None and set(getattr(config, 'layers', None) or ()) == {'F.Cu', 'B.Cu'}:
            _bi_d = getattr(pcb_data, 'board_info', None)
            _pcu_d = set(getattr(_bi_d, 'copper_layers', None) or ()) if _bi_d is not None else set()
            if not _pcu_d or _pcu_d == {'F.Cu', 'B.Cu'}:
                _dpours, _dth, _dfsmd, _dbsmd = _board_via_economy_meta(pcb_data)
                if not _dpours.get('B.Cu') and (
                    _dth >= 0.20 or (not _dpours.get('F.Cu') and _dbsmd >= 20 and _dbsmd >= 2 * max(_dfsmd, 1))
                ):
                    _dip_mm, _dip_mult = 4.5, 0.75
        min_span_cells = max(1, int(round(_dip_mm / gs)))
        dip_pen = max(0, int(round(config.via_cost_units() * _dip_mult)))
        try:
            router.set_via_short_dip_penalty(min_span_cells, dip_pen)
        except TypeError:
            pass
    # Note: two-zone set_neck_zone is deliberately NOT armed here so initial
    # full-width attempts always enforce full track_margin end-to-end (#35 §1.1).
    # It is passed per-call only on width-aware necked retries in _route_main_connection.
    # 2. Soft pad-exit direction penalty (strictly soft; never hard goal veto)
    if hasattr(router, 'set_direction_soft_penalty'):
        soft_pen = int(400 * (REFERENCE_GRID_STEP / gs))
        try:
            router.set_direction_soft_penalty(soft_pen)
        except TypeError:
            pass


def _exact_seg_clear_pro(pcb_data, net_id: int, x1: float, y1: float,
                         x2: float, y2: float, layer: str, w: float,
                         config: GridRouteConfig) -> bool:
    """Strict exact clearance check for a candidate terminal entry segment.

    Enforces foreign pads/tracks/vias (incl. .kicad_dru track_clearances &
    per-layer rules), NPTH & per-hole local overrides, board outline / cutouts /
    NPTH slots, track keepout zones, and protected same-net sense copper.
    """
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE
    from obstacle_map import resolve_hole_clearance
    from check_drc import (board_edge_geometry, _point_on_board,
                           _segment_to_rings_distance, npth_slot_capsules,
                           segment_to_npth_slots_distance)
    base_clr, ncl = _pair_floor(config, net_id, layer)
    tcl = getattr(config, 'track_clearances', None) or None
    req = base_clr + w / 2.0 + 1e-4
    win = _scan_window(pcb_data, req + 0.05, net_clearances=ncl, track_clearances=tcl)
    if _seg_foreign_pad_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                             base_clearance=base_clr,
                             net_clearances=ncl, window=win) < req:
        return False
    if _seg_foreign_seg_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                             base_clearance=base_clr,
                             net_clearances=ncl, track_clearances=tcl,
                             window=win, exact=True) < req:
        return False
    if _seg_foreign_via_dist(pcb_data, net_id, x1, y1, x2, y2, layer,
                             base_clearance=base_clr,
                             net_clearances=ncl, window=win) < req:
        return False
    npth_clr = max(base_clr, NPTH_TO_TRACK_CLEARANCE,
                   resolve_hole_clearance(pcb_data, config))
    npth_req = npth_clr + w / 2.0 + 1e-4
    if _seg_foreign_hole_dist(pcb_data, net_id, x1, y1, x2, y2,
                              base_clearance=npth_clr,
                              window=_scan_window(pcb_data, npth_req + 0.05)) < npth_req:
        return False

    # Protected same-net sense copper (#1279)
    if getattr(pcb_data, 'sense_branches', None):
        from sense_branch import terminal_sense_dist
        if terminal_sense_dist(pcb_data, net_id, x1, y1, x2, y2, layer, w / 2.0) < req:
            return False

    # Board outline, cutouts, and NPTH slots
    edge_clr = max(base_clr, float(getattr(config, 'board_edge_clearance', 0.0) or 0.0))
    edge_req = edge_clr + w / 2.0 + 1e-4
    board_info = getattr(pcb_data, 'board_info', None)
    edge_rings, outer, cutouts = board_edge_geometry(board_info)
    if outer:
        if not (_point_on_board(x1, y1, outer, cutouts)
                and _point_on_board(x2, y2, outer, cutouts)):
            return False
    else:
        _bb = getattr(board_info, 'board_bounds', None)
        if _bb is not None and len(_bb) == 4:
            _bx0, _by0, _bx1, _by1 = _bb
            if (min(x1, x2) < _bx0 + edge_req or max(x1, x2) > _bx1 - edge_req
                    or min(y1, y2) < _by0 + edge_req or max(y1, y2) > _by1 - edge_req):
                return False
        if cutouts:
            from check_connected import point_in_polygon as _pip_cut
            mx_c, my_c = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            for _cut in cutouts:
                if (_pip_cut(x1, y1, _cut) or _pip_cut(x2, y2, _cut)
                        or _pip_cut(mx_c, my_c, _cut)):
                    return False
    if edge_rings and _segment_to_rings_distance(x1, y1, x2, y2, edge_rings) < edge_req:
        return False
    slots = npth_slot_capsules(pcb_data)
    if slots and segment_to_npth_slots_distance(slots, x1, y1, x2, y2) < edge_req:
        return False

    # Track keepout areas: native KiCad board_info.keepouts, per-net _net_keepouts,
    # and user-drawn keepout_zones (gated on config.keepout_enabled).
    ko_entries = []  # (outer_poly, holes, layers_set_or_None, net_ko_dict_or_None)
    for _ko in (getattr(board_info, 'keepouts', None) or ()):
        if _ko.get('tracks_allowed', True):
            continue
        _poly = _ko.get('polygon') or ()
        if len(_poly) < 3:
            continue
        _holes = [h for h in (_ko.get('holes') or ()) if len(h) >= 3]
        _kls = set(_ko.get('layers') or ()) or None
        ko_entries.append((_poly, _holes, _kls, None))
    for _ko in (getattr(pcb_data, '_net_keepouts', None) or ()):
        if _ko.get('tracks_allowed', True):
            continue
        _poly = _ko.get('polygon') or ()
        if len(_poly) < 3:
            continue
        _holes = [h for h in (_ko.get('holes') or ()) if len(h) >= 3]
        _kls = set(_ko.get('layers') or ()) or None
        ko_entries.append((_poly, _holes, _kls, _ko))
    if getattr(config, 'keepout_enabled', False):
        for _kz in (getattr(pcb_data, 'keepout_zones', None) or ()):
            if not getattr(_kz, 'no_tracks', True):
                continue
            _poly = getattr(_kz, 'polygon', None) or getattr(_kz, 'points', None) or ()
            if len(_poly) < 3:
                continue
            _holes = [h for h in (getattr(_kz, 'holes', None) or ()) if len(h) >= 3]
            _kls = set(getattr(_kz, 'layers', None) or ()) or None
            ko_entries.append((_poly, _holes, _kls, None))

    if ko_entries:
        from check_connected import point_in_polygon
        from geometry_utils import point_to_segment_distance, segments_intersect
        from net_keepouts import binds as _nk_binds
        _net_obj = getattr(pcb_data, 'nets', {}).get(net_id)
        _net_name = getattr(_net_obj, 'name', '') if _net_obj is not None else ''
        ko_req = base_clr + w / 2.0 + 1e-4
        sminx, smaxx = min(x1, x2) - ko_req, max(x1, x2) + ko_req
        sminy, smaxy = min(y1, y2) - ko_req, max(y1, y2) + ko_req
        mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        for _poly, _holes, _kls, _nko in ko_entries:
            if _kls is not None:
                if not (layer in _kls or '*.Cu' in _kls
                        or (layer in ('F.Cu', 'B.Cu') and ('F&B.Cu' in _kls or 'F&B' in _kls))):
                    continue
            if _nko is not None and not _nk_binds(_nko, _net_name):
                continue
            if _nko is not None and _nko.get('keep_in', False):
                from net_keepouts import segment_violates_keep_in as _nk_ki_ser
                if _nk_ki_ser(x1, y1, x2, y2, w, _nko):
                    return True
                continue
            rings = [_poly] + _holes
            kxs = [pt[0] for r in rings for pt in r]
            kys = [pt[1] for r in rings for pt in r]
            if max(kxs) < sminx or min(kxs) > smaxx or max(kys) < sminy or min(kys) > smaxy:
                continue
            def _in_ko(qx, qy):
                if not point_in_polygon(qx, qy, _poly):
                    return False
                return not any(point_in_polygon(qx, qy, h) for h in _holes)
            if _in_ko(x1, y1) or _in_ko(x2, y2) or _in_ko(mx, my):
                return False
            for r in rings:
                n_p = len(r)
                for idx_p in range(n_p):
                    px1, py1 = r[idx_p]
                    px2, py2 = r[(idx_p + 1) % n_p]
                    if segments_intersect(x1, y1, x2, y2, px1, py1, px2, py2):
                        return False
                    if (point_to_segment_distance(px1, py1, x1, y1, x2, y2) < ko_req
                            or point_to_segment_distance(x1, y1, px1, py1, px2, py2) < ko_req
                            or point_to_segment_distance(x2, y2, px1, py1, px2, py2) < ko_req):
                        return False

    # Mechanical mounting-hole screw-head keepout rings (Deliverable 1)
    try:
        from si_enforce import mounting_hole_keepouts_enabled, _cached_mounting_holes
        if mounting_hole_keepouts_enabled():
            _mholes = _cached_mounting_holes(pcb_data)
            if _mholes:
                from mounting_holes import reach as _mh_reach
                from geometry_utils import point_to_segment_distance as _p2s_mh
                for _mh in _mholes:
                    if net_id in _mh.nets:
                        continue
                    _mh_far = _mh_reach(_mh.drill)
                    _mh_req = _mh_far + w / 2.0 + 1e-4
                    if _p2s_mh(_mh.x, _mh.y, x1, y1, x2, y2) < _mh_req:
                        # Only exempt a segment escaping from a PRE-EXISTING own-net pad
                        # already situated inside the screw ring, and NEVER allow the other
                        # (newly proposed) endpoint to step inward into the ring!
                        _d1 = math.hypot(x1 - _mh.x, y1 - _mh.y)
                        _d2 = math.hypot(x2 - _mh.x, y2 - _mh.y)
                        from check_drc import pad_copper_layers as _pcl_mh
                        _cu_lays = list(getattr(getattr(pcb_data, "board_info", None), "copper_layers", None)
                                        or getattr(config, "layers", None) or (layer,))
                        _own_pads_in_ring = [
                            _op for _op in pcb_data.pads_by_net.get(net_id, [])
                            if layer in _pcl_mh(_op, _cu_lays)
                               and math.hypot(_op.global_x - _mh.x, _op.global_y - _mh.y) < _mh_req
                               + max(float(getattr(_op, "size_x", 0.0) or 0.0),
                                     float(getattr(_op, "size_y", 0.0) or 0.0)) / 2.0
                        ]
                        if not _own_pads_in_ring:
                            return False
                        from check_drc import point_to_pad_distance as _p2p_mh
                        def _ring_pad_hit(qx, qy):
                            for _op in _own_pads_in_ring:
                                if _p2p_mh(qx, qy, _op) <= 0.05:
                                    return _op
                            return None
                        _p1_op = _ring_pad_hit(x1, y1)
                        _p2_op = _ring_pad_hit(x2, y2)
                        if _p1_op is not None and _p2_op is None:
                            # Monotonically outward: segment must never dip closer to hole center than (x1, y1)
                            if (x2 - x1) * (x1 - _mh.x) + (y2 - y1) * (y1 - _mh.y) < -1e-6 or _d2 < _d1 - 1e-4:
                                return False
                        elif _p2_op is not None and _p1_op is None:
                            if (x1 - x2) * (x2 - _mh.x) + (y1 - y2) * (y2 - _mh.y) < -1e-6 or _d1 < _d2 - 1e-4:
                                return False
                        elif _p1_op is not None and _p2_op is not None:
                            # Only exempt two-pad segment inside ring if BOTH endpoints are on the SAME pad!
                            if _p1_op is not _p2_op:
                                return False
                        else:
                            return False
    except Exception:
        pass
    return True


def _snap_terminal_octolinear_entry(
    path, term_idx: int, neighbor_idx: int, original, pts,
    pcb_data, net_id: int, config: GridRouteConfig, layer_names: List[str]
) -> Tuple[bool, Optional[Tuple[float, float]]]:
    """Eliminate off-grid quantization micro-stubs at pad birth.

    Returns ``(handled, knee_pt)``:
      * ``(True, None)``  -- ``pts`` was updated in place (zero-bend axis shift
                             or exact merge); caller emits NO extra stub.
      * ``(True, (kx,ky))`` -- caller emits strictly octolinear ``orig -> knee``
                             and updates ``pts[term_idx] = knee`` so the leg
                             starts at ``knee`` with a clean 45-deg landing.
      * ``(False, None)`` -- neither cleared; caller falls back to standard stub.
    """
    if original is None or pcb_data is None or len(path) < 2:
        return False, None
    if path[term_idx][2] != path[neighbor_idx][2]:
        return False, None  # via at very endpoint
    ox, oy, ol = original
    layer_name = layer_names[path[term_idx][2]]
    if layer_name != ol:
        return False, None
    fx, fy = pts[term_idx]
    off_d = math.hypot(ox - fx, oy - fy)
    if off_d <= 0.001:
        return False, None  # already exact on grid
    if off_d > 0.85 * config.grid_step:
        return False, None  # not a sub-grid quantization offset

    # 1. Existing grazing-terminal exact merge (preserves #4 fix), gated on full
    #    edge/keepout/track/hole/sense clearance before mutating pts.
    _saved_pt = pts[term_idx]
    if _merge_terminal_to_exact(path, term_idx, neighbor_idx, original, pts,
                                pcb_data, net_id, config, layer_names):
        _w_m = config.get_net_track_width(net_id, layer_name)
        if _exact_seg_clear_pro(pcb_data, net_id, pts[term_idx][0], pts[term_idx][1],
                                pts[neighbor_idx][0], pts[neighbor_idx][1],
                                layer_name, _w_m, config):
            return True, None
        pts[term_idx] = _saved_pt

    if _bridge_inside_own_through_via(pcb_data, net_id, config, layer_name,
                                      (ox, oy), (fx, fy)):
        return False, None

    nx, ny = pts[neighbor_idx]
    ldx = nx - fx
    ldy = ny - fy
    leg_len = math.hypot(ldx, ldy)
    if leg_len < 1e-4:
        return False, None
    w = config.get_net_track_width(net_id, layer_name)

    # 2. Zero-bend orthogonal axis shift when first leg is H or V and neighbor
    #    continues on the same layer (no via at neighbor_idx) at 90 or 45 deg.
    is_h = abs(ldy) < 1e-6 and abs(ldx) > 1e-4
    is_v = abs(ldx) < 1e-6 and abs(ldy) > 1e-4
    # Skip snapping if exact endpoint already touches an existing same-net segment
    # (e.g. a multipoint tap starting mid-trunk -- shifting/kneeing it creates micro-loops).
    from geometry_utils import point_to_segment_distance as _pt_seg_d_pro
    # Cached (net_id, layer) -> list[Segment] index keyed on the validated
    # _foreign_seg_arr_cache signature (eliminates O(total_board_segs) scans on
    # 8k-segment boards like oskirby_logicbone).
    _foreign_seg_arrays(pcb_data, layer_name)
    _fsa_cache = getattr(pcb_data, '_foreign_seg_arr_cache', None)
    if _fsa_cache is not None:
        _per_layer = _fsa_cache[1]
        _by_nl = _per_layer.get('__snap_net_seg_idx__')
        if _by_nl is None:
            _by_nl = {}
            for _es in pcb_data.segments:
                _by_nl.setdefault((_es.net_id, _es.layer), []).append(_es)
            _per_layer['__snap_net_seg_idx__'] = _by_nl
        _net_segs = _by_nl.get((net_id, layer_name), ())
    else:
        _net_segs = (_es for _es in pcb_data.segments
                     if _es.net_id == net_id and _es.layer == layer_name)
    for _es in _net_segs:
        if (ox >= min(_es.start_x, _es.end_x) - 0.03
                and ox <= max(_es.start_x, _es.end_x) + 0.03
                and oy >= min(_es.start_y, _es.end_y) - 0.03
                and oy <= max(_es.start_y, _es.end_y) + 0.03):
            if _pt_seg_d_pro(ox, oy, _es.start_x, _es.start_y, _es.end_x, _es.end_y) <= 0.025:
                return False, None

    next2_idx = neighbor_idx + (1 if neighbor_idx > term_idx else -1)
    # Require len(path) >= 4 for axis-shift so start-side and end-side snaps can
    # never both mutate the same middle vertex pts[1].
    if (is_h or is_v) and len(path) >= 4 and 0 <= next2_idx < len(path):
        if path[next2_idx][2] == path[neighbor_idx][2]:
            n2x, n2y = pts[next2_idx]
            d2x, d2y = n2x - nx, n2y - ny
            d2len = math.hypot(d2x, d2y)
            if d2len > 1e-4:
                new_n = None
                if is_h and abs(oy - fy) <= 0.6 * config.grid_step:
                    # Shifted horizontal line is y = oy; intersect with neighbor->next2
                    if abs(d2y) > 1e-4:
                        t2 = (oy - ny) / d2y
                        cand_nx = nx + t2 * d2x
                        cand_ny = oy
                        # Check octolinear preservation & non-inversion
                        if (abs(cand_nx - ox) > 0.01
                                and (cand_nx - ox) * ldx > 0
                                and t2 < 0.95 and t2 > -0.5):
                            # Only accept if leg2 is vertical (d2x==0) or 45-deg (|d2x|==|d2y|)
                            if abs(d2x) < 1e-6 or abs(abs(d2x) - abs(d2y)) < 1e-4:
                                new_n = (cand_nx, cand_ny)
                elif is_v and abs(ox - fx) <= 0.6 * config.grid_step:
                    # Shifted vertical line is x = ox; intersect with neighbor->next2
                    if abs(d2x) > 1e-4:
                        t2 = (ox - nx) / d2x
                        cand_nx = ox
                        cand_ny = ny + t2 * d2y
                        if (abs(cand_ny - oy) > 0.01
                                and (cand_ny - oy) * ldy > 0
                                and t2 < 0.95 and t2 > -0.5):
                            if abs(d2y) < 1e-6 or abs(abs(d2x) - abs(d2y)) < 1e-4:
                                new_n = (cand_nx, cand_ny)
                if new_n is not None:
                    if (_exact_seg_clear_pro(pcb_data, net_id, ox, oy, new_n[0], new_n[1], layer_name, w, config)
                            and _exact_seg_clear_pro(pcb_data, net_id, new_n[0], new_n[1], n2x, n2y, layer_name, w, config)):
                        pts[term_idx] = (ox, oy)
                        pts[neighbor_idx] = new_n
                        return True, None

    # 3. Exact 45-degree landing knee onto first leg (when H/V and leg is long enough)
    if is_h:
        dy_off = abs(oy - fy)
        if dy_off < 1e-6:
            # Already collinear on y = fy!
            if ((nx - ox) * ldx > 0
                    and _exact_seg_clear_pro(pcb_data, net_id, ox, oy, nx, ny, layer_name, w, config)):
                pts[term_idx] = (ox, oy)
                return True, None
        elif dy_off <= 0.6 * config.grid_step:
            sx = 1.0 if ldx > 0 else -1.0
            kx = ox + sx * dy_off
            ky = fy
            if ((nx - kx) * sx > 0.01 and abs(kx - ox) > 1e-4
                    and _exact_seg_clear_pro(pcb_data, net_id, ox, oy, kx, ky, layer_name, w, config)
                    and _exact_seg_clear_pro(pcb_data, net_id, kx, ky, nx, ny, layer_name, w, config)):
                pts[term_idx] = (kx, ky)
                return True, (kx, ky)
    elif is_v:
        dx_off = abs(ox - fx)
        if dx_off < 1e-6:
            if ((ny - oy) * ldy > 0
                    and _exact_seg_clear_pro(pcb_data, net_id, ox, oy, nx, ny, layer_name, w, config)):
                pts[term_idx] = (ox, oy)
                return True, None
        elif dx_off <= 0.6 * config.grid_step:
            sy = 1.0 if ldy > 0 else -1.0
            kx = fx
            ky = oy + sy * dx_off
            if ((ny - ky) * sy > 0.01 and abs(ky - oy) > 1e-4
                    and _exact_seg_clear_pro(pcb_data, net_id, ox, oy, kx, ky, layer_name, w, config)
                    and _exact_seg_clear_pro(pcb_data, net_id, kx, ky, nx, ny, layer_name, w, config)):
                pts[term_idx] = (kx, ky)
                return True, (kx, ky)
    elif abs(abs(ldx) - abs(ldy)) < 1e-4 and abs(ldx) > 1e-4:
        # 4. Exact H or V landing knee onto a 45-degree diagonal first leg
        sx = 1.0 if ldx > 0 else -1.0
        sy = 1.0 if ldy > 0 else -1.0
        # Parameter t along diagonal: (fx + sx*t, fy + sy*t), 0 <= t < abs(ldx)
        # Candidate H lead (y = oy): sy*t = oy - fy -> t_h = (oy - fy) * sy
        # Candidate V lead (x = ox): sx*t = ox - fx -> t_v = (ox - fx) * sx
        t_max = abs(ldx)
        cand_knees = []
        for t_cand in ((oy - fy) * sy, (ox - fx) * sx):
            if 0.0 <= t_cand <= t_max - 0.01:
                kx = fx + sx * t_cand
                ky = fy + sy * t_cand
                kdist = math.hypot(kx - ox, ky - oy)
                if kdist <= 1e-6:
                    # Exact collinear on the diagonal!
                    if _exact_seg_clear_pro(pcb_data, net_id, ox, oy, nx, ny, layer_name, w, config):
                        pts[term_idx] = (ox, oy)
                        return True, None
                elif kdist <= 0.85 * config.grid_step:
                    cand_knees.append((kdist, kx, ky))
        cand_knees.sort(key=lambda c: c[0])
        for _kd, kx, ky in cand_knees:
            if (_exact_seg_clear_pro(pcb_data, net_id, ox, oy, kx, ky, layer_name, w, config)
                    and _exact_seg_clear_pro(pcb_data, net_id, kx, ky, nx, ny, layer_name, w, config)):
                pts[term_idx] = (kx, ky)
                return True, (kx, ky)

    return False, None


def print_route_stats(stats: dict, print_prefix: str = "  "):
    """Print A* routing statistics in a readable format.

    Args:
        stats: Dictionary of statistics from route_multi_with_stats
        print_prefix: Prefix for each line (default: "  ")
    """
    print(f"{print_prefix}A* Search Statistics:")
    print(f"{print_prefix}  Cells expanded:  {int(stats.get('cells_expanded', 0)):,} (popped from open set)")
    print(f"{print_prefix}  Cells pushed:    {int(stats.get('cells_pushed', 0)):,} (added to open set)")
    print(f"{print_prefix}  Cells revisited: {int(stats.get('cells_revisited', 0)):,} (path improvements)")
    print(f"{print_prefix}  Duplicate skips: {int(stats.get('duplicate_skips', 0)):,} (already in closed)")
    print(f"{print_prefix}  Path length:     {int(stats.get('path_length', 0)):,} grid steps")
    print(f"{print_prefix}  Path cost:       {int(stats.get('path_cost', 0)):,}")
    print(f"{print_prefix}  Via count:       {int(stats.get('via_count', 0)):,}")
    print(f"{print_prefix}  Initial h:       {int(stats.get('initial_h', 0)):,}")
    print(f"{print_prefix}  Final g:         {int(stats.get('final_g', 0)):,}")
    print(f"{print_prefix}  Open set size:   {int(stats.get('open_set_size', 0)):,} (at termination)")
    print(f"{print_prefix}  Closed set size: {int(stats.get('closed_set_size', 0)):,} (unique visited)")

    # Computed ratios
    h_ratio = stats.get('heuristic_ratio', 0)
    if h_ratio > 0:
        # Note: h_ratio > 1.0 is expected when using weighted A* (h_weight > 1.0)
        # The heuristic is multiplied by h_weight to trade optimality for speed
        if abs(h_ratio - 1.0) < 0.01:
            quality = "perfect heuristic"
        elif h_ratio < 1.0:
            quality = "admissible (underestimate)"
        else:
            quality = f"weighted A* (h_weight ~{h_ratio:.1f})"
        print(f"{print_prefix}  Heuristic ratio: {h_ratio:.3f} (h/g, {quality})")

    exp_ratio = stats.get('expansion_ratio', 0)
    if exp_ratio > 0:
        quality = "excellent" if exp_ratio < 2 else "good" if exp_ratio < 5 else "poor" if exp_ratio < 20 else "very poor"
        print(f"{print_prefix}  Expansion ratio: {exp_ratio:.1f}x path length ({quality})")

    revisit_ratio = stats.get('revisit_ratio', 0)
    if revisit_ratio >= 0:
        print(f"{print_prefix}  Revisit ratio:   {revisit_ratio:.3f} (path improvements / expanded)")

    skip_ratio = stats.get('skip_ratio', 0)
    if skip_ratio >= 0:
        print(f"{print_prefix}  Skip ratio:      {skip_ratio:.3f} (duplicates / total pops)")


def _print_obstacle_map(obstacles: 'GridObstacleMap', center_gx: int, center_gy: int, layer: int, radius: int = 20, print_prefix: str = ""):
    """Print a visual map of blocking around a center point."""
    print(f"{print_prefix}  Obstacle map around ({center_gx}, {center_gy}) layer={layer} (radius={radius}):")
    for dy in range(-radius, radius + 1):
        row = []
        for dx in range(-radius, radius + 1):
            cx, cy = center_gx + dx, center_gy + dy
            if dx == 0 and dy == 0:
                row.append('T')
            elif obstacles.is_blocked(cx, cy, layer):
                row.append('#')
            else:
                row.append('.')
        print(f"{print_prefix}    {''.join(row)}")


def _identify_blocking_obstacles(
    blocked_positions: List[Tuple[int, int, int]],
    pcb_data: PCBData,
    config: GridRouteConfig,
    current_net_id: int = -1
) -> Dict[int, Tuple[str, int]]:
    """Identify which nets are blocking specific grid positions; net_id -> (name, count).

    The per-cell neighbourhood scan over every foreign segment/via/pad is done in
    Rust (grid_router.identify_blocking_obstacles, 0.16.1+). We build the
    grid-integer arrays for the foreign geometry and call it. There is no Python
    fallback: rebuild the router if the loaded binary predates 0.16.1."""
    try:
        import grid_router
        rust_fn = grid_router.identify_blocking_obstacles
    except (ImportError, AttributeError) as e:
        raise RuntimeError(
            "grid_router.identify_blocking_obstacles is unavailable -- rebuild the "
            "Rust router to 0.16.1+ (python build_router.py --from-source)") from e

    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)
    num_layers = len(config.layers)
    expansion_grid = max(1, coord.to_grid_dist(config.track_width + config.clearance))
    via_expansion_grid = max(1, coord.to_grid_dist(
        config.via_size / 2 + config.track_width / 2 + config.clearance))

    blocked = np.asarray(blocked_positions, dtype=np.int64) if blocked_positions \
        else np.empty((0, 3), dtype=np.int64)

    # Geometry-array memo (2026-08-14 profiling: 4,522 calls / 53s, each
    # rebuilding these arrays from a full board scan). The ALL-NETS arrays
    # depend only on (copper epoch, grid, layers, clearance/track/via
    # geometry); the per-call net exclusion is a STABLE boolean filter, so
    # the filtered arrays hold the same rows in the same order as the
    # original per-call build -- byte-identical inputs to the Rust scan.
    # (pad.net_id == 0 is excluded unconditionally in the base arrays,
    # exactly as the original loop did.)
    _gkey = (getattr(pcb_data, '_copper_epoch', 0), config.grid_step,
             tuple(config.layers), config.track_width, config.clearance,
             config.via_size)
    _gmemo = getattr(pcb_data, '_blockid_geom_memo', None)
    if _gmemo is not None and _gmemo[0] == _gkey:
        segs_all, vias_all, pads_all = _gmemo[1], _gmemo[2], _gmemo[3]
    else:
        _packed_cu = None
        _pack_fn = getattr(grid_router, 'pack_blocking_copper_rs', None)
        if _pack_fn is not None:
            from kicad_parser import Segment as _IboSeg, Via as _IboVia
            _packed_cu = _pack_fn(
                pcb_data.segments, pcb_data.vias, _IboSeg, _IboVia, layer_map, coord.inv_step
            )
        if _packed_cu is not None:
            segs_all, vias_all = _packed_cu
        else:
            seg_rows = []
            for seg in pcb_data.segments:
                li = layer_map.get(seg.layer)
                if li is None:
                    continue
                gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
                gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)
                seg_rows.append((gx1, gy1, gx2, gy2, li, seg.net_id))
            segs_all = (np.asarray(seg_rows, dtype=np.int64) if seg_rows
                        else np.empty((0, 6), dtype=np.int64))

            via_rows = []
            for via in pcb_data.vias:
                gx, gy = coord.to_grid(via.x, via.y)
                via_rows.append((gx, gy, via.net_id))
            vias_all = (np.asarray(via_rows, dtype=np.int64) if via_rows
                        else np.empty((0, 3), dtype=np.int64))

        _fp_fast_sig = None
        if hasattr(grid_router, 'fast_tap_window_items_digest'):
            from kicad_parser import Pad as _IboPad
            _fp_parts = []
            _fp_ok = True
            for _ref, _fp in pcb_data.footprints.items():
                _d = grid_router.fast_tap_window_items_digest(_fp.pads, _IboPad, 2, True)
                if _d is None:
                    _fp_ok = False
                    break
                _fp_parts.append((_ref, _d))
            if _fp_ok:
                _fp_fast_sig = tuple(_fp_parts)
        if _fp_fast_sig is not None:
            _pkey = (config.grid_step, tuple(config.layers), config.track_width,
                     config.clearance, 'rust', _fp_fast_sig)
        else:
            _pad_digest = tuple(
                (id(pad), pad.net_id, pad.global_x, pad.global_y,
                 getattr(pad, 'size_x', 0.0), getattr(pad, 'size_y', 0.0),
                 getattr(pad, 'rotation', 0.0), getattr(pad, 'rect_rotation', 0.0),
                 getattr(pad, 'drill', 0.0),
                 tuple(pad.layers))
                for fp in pcb_data.footprints.values()
                for pad in fp.pads
                if pad.net_id != 0
            )
            _pkey = (config.grid_step, tuple(config.layers), config.track_width,
                     config.clearance, hash(_pad_digest), len(_pad_digest))
        _pmemo = getattr(pcb_data, '_blockid_pads_memo', None)
        if _pmemo is not None and _pmemo[0] == _pkey:
            pads_all = _pmemo[1]
        else:
            pad_rows = []
            for ref, footprint in pcb_data.footprints.items():
                for pad in footprint.pads:
                    if pad.net_id == 0:
                        continue
                    gx, gy = coord.to_grid(pad.global_x, pad.global_y)
                    if hasattr(pad, 'size_x'):
                        pad_half_x, pad_half_y = pad_rect_halfspan(pad)
                    else:
                        pad_half_x = pad_half_y = 0.5
                    ex_x = max(1, coord.to_grid_dist(pad_half_x + config.clearance + config.track_width / 2))
                    ex_y = max(1, coord.to_grid_dist(pad_half_y + config.clearance + config.track_width / 2))
                    if pad.drill and pad.drill > 0:
                        mask = (1 << min(num_layers, 64)) - 1  # through-hole: all layers up to 64-bit mask
                    else:
                        mask = 0
                        for layer_name in pad.layers:
                            if layer_name in layer_map:
                                _li_p = layer_map[layer_name]
                                if 0 <= _li_p < 64:
                                    mask |= 1 << _li_p
                    if mask:
                        # Rust interprets pad mask as u64 bits; wrap bit 63 into signed int64.
                        if mask >= (1 << 63):
                            mask -= (1 << 64)
                        pad_rows.append((gx, gy, ex_x, ex_y, pad.net_id, mask))
            pads_all = (np.asarray(pad_rows, dtype=np.int64) if pad_rows
                        else np.empty((0, 6), dtype=np.int64))
            pcb_data._blockid_pads_memo = (_pkey, pads_all)
        pcb_data._blockid_geom_memo = (_gkey, segs_all, vias_all, pads_all)

    # Wave 65: Single-pass Rust split scan (builds blocked bitset ONCE and
    # filters current_net_id in Rust without 3 NumPy boolean mask copies).
    _split_fn = getattr(grid_router, 'identify_blocking_obstacles_split_rs', None)
    if (_split_fn is not None
            and type(current_net_id) is int
            and -(1 << 63) <= current_net_id < (1 << 63)):
        counts_copper, counts_pads = _split_fn(
            blocked, segs_all, vias_all, pads_all,
            current_net_id, int(expansion_grid), int(via_expansion_grid),
            int(num_layers),
        )
    else:
        segs = segs_all[segs_all[:, 5] != current_net_id] if len(segs_all) \
            else segs_all
        vias = vias_all[vias_all[:, 2] != current_net_id] if len(vias_all) \
            else vias_all
        pads = pads_all[pads_all[:, 4] != current_net_id] if len(pads_all) \
            else pads_all

        _no_segs = np.empty((0, 6), dtype=np.int64)
        _no_vias = np.empty((0, 3), dtype=np.int64)
        _no_pads = np.empty((0, 6), dtype=np.int64)
        counts_copper = rust_fn(blocked, segs, vias, _no_pads,
                                int(expansion_grid), int(via_expansion_grid),
                                int(num_layers))
        counts_pads = rust_fn(blocked, _no_segs, _no_vias, pads,
                              int(expansion_grid), int(via_expansion_grid),
                              int(num_layers))
    blockers: Dict[int, Tuple[str, int, int, int]] = {}
    for nid in set(counts_copper) | set(counts_pads):
        net_name = pcb_data.nets[nid].name if nid in pcb_data.nets else f"net_{nid}"
        tc = int(counts_copper.get(nid, 0))
        pc = int(counts_pads.get(nid, 0))
        blockers[nid] = (net_name, tc + pc, tc, pc)
    return blockers


# --- deferred search diagnostics ---------------------------------------------
# The blocked-start dump and the probe/stuck chatter explain why an A* search
# STALLED. A stall is usually recovered moments later (neck-down retry, the
# other direction, rip-up), so these lines mostly narrate nets that route fine:
# over a 15-board corpus run, ~35% of these bytes sat on nets that ended in
# SUCCESS, and the category as a whole was ~50% of all routing output.
#
# So buffer them for the duration of one net's routing attempt and emit only if
# that net actually fails -- which is the moment they are worth reading, and
# where they now appear, directly above the FAILED line. `--verbose` streams
# them live as before.
_DEFERRED_DIAG: Optional[List[str]] = None


def _diag(msg: str) -> None:
    """Emit a search diagnostic: live, or into the active per-net capture."""
    if _DEFERRED_DIAG is None:
        print(msg)
    else:
        _DEFERRED_DIAG.append(msg)


@contextmanager
def deferred_diagnostics(config: GridRouteConfig = None):
    """Capture search diagnostics for one net instead of printing them.

    Yields the buffer (a list of lines), or None when diagnostics stream live --
    under `--verbose`, or when an outer capture is already active and owns them.
    The buffer stays readable after the block exits; pass it to
    `flush_diagnostics()` on the failure path.
    """
    global _DEFERRED_DIAG
    if (config is not None and getattr(config, 'verbose', False)) or _DEFERRED_DIAG is not None:
        yield None
        return
    buf: List[str] = []
    _DEFERRED_DIAG = buf
    try:
        yield buf
    finally:
        _DEFERRED_DIAG = None


def flush_diagnostics(buf: Optional[List[str]]) -> None:
    """Print diagnostics captured by `deferred_diagnostics` (no-op if empty).

    Repeated attempts on one net (wide then neck-down, the #189 via-unblock
    retry) re-run the same probe and re-report the same stall, verbatim. An
    exactly identical line says nothing new the second time, so identical lines
    collapse to their first occurrence, tagged with a repeat count.
    """
    if not buf:
        return
    counts: Dict[str, int] = {}
    order: List[str] = []
    for line in buf:
        if line in counts:
            counts[line] += 1
        else:
            counts[line] = 1
            order.append(line)
    for line in order:
        n = counts[line]
        print(f"{line}  [x{n}]" if n > 1 else line)
    del buf[:]


def _diagnose_blocked_start(obstacles: 'GridObstacleMap', cells: List, label: str, print_prefix: str = "", track_margin=0,
                            pcb_data: PCBData = None, config: GridRouteConfig = None, current_net_id: int = -1):
    """
    Diagnose why routing couldn't start from the given cells.

    Checks blocking status of start cells and their immediate neighbors.
    If pcb_data and config are provided, also identifies which nets are blocking.
    """
    if not cells:
        _diag(f"{print_prefix}  {label}: no cells to check")
        return

    # Check a sample of cells. One is enough to characterize a boxed-in
    # endpoint -- the sampled cells are neighbors of each other and report
    # near-identical blockage; --verbose keeps the wider sample.
    sample_n = 3 if (config is not None and getattr(config, 'verbose', False)) else 1
    sample_cells = cells[:sample_n]

    for gx, gy, layer in sample_cells:
        # Diagnostic sweep radius: the layer's margin, rounded UP to whole cells
        # (#156 margins are fractional and possibly per-layer; ceil is fine for
        # a why-blocked report)
        cell_margin = int(math.ceil(_margin_at(track_margin, layer)))
        # Check if the cell itself is blocked
        cell_blocked = obstacles.is_blocked(gx, gy, layer)

        # Check neighbors (8-connected)
        blocked_neighbors = 0
        total_neighbors = 0
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                if dx == 0 and dy == 0:
                    continue
                total_neighbors += 1
                # Check with margin if specified
                if cell_margin > 0:
                    neighbor_blocked = False
                    for mx in range(-cell_margin, cell_margin + 1):
                        for my in range(-cell_margin, cell_margin + 1):
                            if obstacles.is_blocked(gx + dx + mx, gy + dy + my, layer):
                                neighbor_blocked = True
                                break
                        if neighbor_blocked:
                            break
                else:
                    neighbor_blocked = obstacles.is_blocked(gx + dx, gy + dy, layer)
                if neighbor_blocked:
                    blocked_neighbors += 1

        status = "BLOCKED" if cell_blocked else "ok"
        margin_str = f" (margin={cell_margin})" if cell_margin > 0 else ""
        _diag(f"{print_prefix}  {label} cell ({gx}, {gy}, layer={layer}): {status}, {blocked_neighbors}/{total_neighbors} neighbors blocked{margin_str}")
        # The individual blocked-neighbor coordinates used to be listed here,
        # but only when ALL of them were blocked -- i.e. exactly when they are
        # the eight neighbors of the cell just printed, and so derivable from
        # it. That line alone was 18% of all routing output.

        # Identify what's blocking if pcb_data and config are provided
        if blocked_neighbors > 0 and pcb_data is not None and config is not None:
            # Collect blocked neighbor positions
            blocked_positions = []
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue
                    if cell_margin > 0:
                        for mx in range(-cell_margin, cell_margin + 1):
                            for my in range(-cell_margin, cell_margin + 1):
                                if obstacles.is_blocked(gx + dx + mx, gy + dy + my, layer):
                                    blocked_positions.append((gx + dx + mx, gy + dy + my, layer))
                    else:
                        if obstacles.is_blocked(gx + dx, gy + dy, layer):
                            blocked_positions.append((gx + dx, gy + dy, layer))

            if blocked_positions:
                blockers = _identify_blocking_obstacles(blocked_positions, pcb_data, config, current_net_id)
                if blockers:
                    # Sort by count descending; say WHICH KIND of copper blocks.
                    # "GPIO7(1 pad)" is not a rip candidate; "GPIO7(2 track)"
                    # is -- the merged count used to read identically.
                    sorted_blockers = sorted(blockers.items(),
                                             key=lambda x: x[1][1], reverse=True)
                    blocker_strs = []
                    for _bnid, (name, _tot, tc, pc) in sorted_blockers[:5]:
                        parts = ([f"{tc} track"] if tc else []) \
                            + ([f"{pc} pad"] if pc else [])
                        blocker_strs.append(f"{name}({', '.join(parts) or 0})")
                    _diag(f"{print_prefix}    Blocking obstacles: {', '.join(blocker_strs)}")
                    # NOTE (1a903195, reverted here): this used to ALSO feed the
                    # track-blocking identities into `pcb_data._stuck_wall_blame`,
                    # which phase3_routing.try_phase3_ripup consumes as
                    # validator-named blockers -- and those sort ahead of every
                    # frontier-inferred tier. That made a DIAGNOSTIC pass a live
                    # input to rip VICTIM SELECTION, which is why the commit
                    # titled "diagnostics:" changed routing.
                    #
                    # Measured on neo6502 (set1): promoting stuck-probe walls
                    # left 8 nets disconnected (+3.3V, /A8, /D7, /D6, /D0, /A1,
                    # /A4, GND -- mostly one stranded pad each) where main
                    # finished clean, and the final --rip-existing-nets '*' step
                    # then repaired NONE of them, against 4-of-4 on main.
                    # It did buy 1 DRC violation -> 0. Keep the split-by-kind
                    # DIAGNOSTICS above (a pad is not a rip candidate, and the
                    # merged count hid that); drop only the rip-cascade feed.


def _via_drill_exclusion_radius(config: 'GridRouteConfig') -> int:
    """Grid-cell radius for the Rust router's same-path via-spacing guard, sized
    from the DRILL hole-to-hole minimum (same-net vias may touch copper but not
    drills). The router's check blocks Chebyshev dist <= 2*radius (issue #230)."""
    if config.hole_to_hole_clearance <= 0 or config.grid_step <= 0:
        return 0
    return max(1, int(math.ceil(
        (config.via_drill + config.hole_to_hole_clearance) / config.grid_step / 2.0)))


def _path_has_close_vias(path: Optional[List], config: 'GridRouteConfig') -> bool:
    """True if the path drops two of its OWN vias closer than the drill hole-to-hole
    minimum (a same-net VIA-DRILL-HOLE the obstacle map can't prevent within one
    A* path). A via is a layer change at a fixed (gx, gy)."""
    if not path or config.hole_to_hole_clearance <= 0:
        return False
    via_cells = []
    for i in range(1, len(path)):
        if path[i][0] == path[i - 1][0] and path[i][1] == path[i - 1][1] \
                and path[i][2] != path[i - 1][2]:
            via_cells.append((path[i][0], path[i][1]))
    if len(via_cells) < 2:
        return False
    min_cc = (config.via_drill + config.hole_to_hole_clearance) / config.grid_step
    min_cc_sq = min_cc * min_cc
    seen = set()
    for gx, gy in via_cells:
        if (gx, gy) in seen:
            continue
        seen.add((gx, gy))
        for ox, oy in seen:
            if (ox, oy) != (gx, gy) and (gx - ox) ** 2 + (gy - oy) ** 2 < min_cc_sq:
                return True
    return False


# #529 absolute ceiling for dynamic iteration extension: bounds the open-set
# heap (~24-32 B/push) and wall clock even when every tranche keeps earning.
DYNAMIC_ITERATIONS_CEILING = 10_000_000


def _dynamic_iterations(config: 'GridRouteConfig') -> Tuple[int, dict]:
    """#529 dynamic iterations (DEFAULT ON; KICAD_DYNAMIC_ITERATIONS=0 reverts to
    static caps): (effective_base, kwargs) for a FULL search. The base is
    min(config.max_iterations, KICAD_DYNAMIC_ITERATIONS_CLAMP) -- CLAMP defaults
    to 1e7, i.e. no clamping (corpus: -29 incomplete nets over 150 boards); set
    CLAMP=200000 as the deliberate speed-over-completion dial. The search may then
    earn +1x base tranches while its closest approach (best_h, tracked in the Rust
    core) keeps improving, up to a flat 1e7 ceiling.
    Scope: probe-scale budgets never extend -- fast-fail retry configs clone the
    config with max_iterations = (2x) max_probe_iterations (5k default) precisely
    to give up early, so any base at or below 10k keeps its static cap. Oracle,
    plane, and pose (diff-pair centerline) searches don't go through this helper
    at all.
    With the knob OFF no kwarg is passed, so such runs are byte-identical to the
    pre-#529 caps and predate-0.19.2 grid_router binaries keep working."""
    if (not env_knobs.DYNAMIC_ITERATIONS
            or not getattr(config, 'allow_dynamic_iterations', True)
            or config.max_iterations <= 10_000):
        return config.max_iterations, {}
    base = min(config.max_iterations, env_knobs.DYNAMIC_ITERATIONS_CLAMP)
    cfg_ceil = int(getattr(config, 'dynamic_iter_ceiling', 0) or 0)
    ceiling = (min(env_knobs.DYNAMIC_ITERATIONS_CEILING, cfg_ceil)
               if cfg_ceil > 0 else env_knobs.DYNAMIC_ITERATIONS_CEILING)
    if ceiling <= base:
        return base, {}
    kwargs = {'max_iterations_ceiling': ceiling}
    # Quantum/grace dials (#529 A/B): only pass when non-default (they
    # postdate the ceiling kwarg; older binaries lack them).
    cells = env_knobs.DYNAMIC_ITERATIONS_QUANTUM_CELLS
    pct = env_knobs.DYNAMIC_ITERATIONS_QUANTUM_PCT
    if cells != 2.0 or pct != 2.0:
        kwargs['quantum_cells'] = cells
        kwargs['quantum_pct'] = pct
    if env_knobs.DYNAMIC_ITERATIONS_GRACE > 0:
        kwargs['grace_tranches'] = env_knobs.DYNAMIC_ITERATIONS_GRACE
    # C2 fruitless-cap: only pass when non-zero (postdates the ceiling
    # kwarg; older binaries lack it).
    if env_knobs.DYNAMIC_ITERATIONS_FRUITLESS_PCT > 0.0:
        kwargs['fruitless_pct'] = env_knobs.DYNAMIC_ITERATIONS_FRUITLESS_PCT
    # Lane A adaptive fruitless cap (rate-of-improvement rule): only pass when
    # the window is non-zero (postdates the fruitless kwarg; older binaries
    # lack it). Default OFF -- the gates decide whether it becomes the default.
    if env_knobs.DYNAMIC_ITERATIONS_RATE_WINDOW > 0:
        kwargs['rate_window'] = env_knobs.DYNAMIC_ITERATIONS_RATE_WINDOW
        kwargs['rate_cells'] = env_knobs.DYNAMIC_ITERATIONS_RATE_CELLS
        kwargs['rate_pct'] = env_knobs.DYNAMIC_ITERATIONS_RATE_PCT
    return base, kwargs


def _note_dynamic_extension(iters: int, base: int,
                            print_prefix: str = "") -> None:
    """One line of attribution when a full search ran past the static cap."""
    if iters > base:
        _diag(f"{print_prefix}dynamic iterations (#529): search extended to "
              f"{iters} (base {base})")


def _directional_reachability_symmetry(
    obstacles,
    forward_sources: List,
    forward_targets: List,
    track_margin,
    config: 'GridRouteConfig',
    single_direction: bool,
    via_exclusion_radius: int,
    neck_zone=None,
    router=None,
) -> Tuple[bool, bool]:
    """Return `(fwd_exh_proves_bwd_unreach, bwd_exh_proves_fwd_unreach)`.

    Interior track edges, via transitions, and two-zone NeckZone (`contains_either`
    with symmetric anchor selection in `NeckZone::build`) are 100% undirected.
    The ONLY source of reachability asymmetry on an undirected interior graph is
    a blocked endpoint: a search seeded at a blocked start cell can step out
    (margin == 0) or take a via out (any margin), whereas the reverse search
    cannot enter a blocked goal cell. Therefore:
    - If ALL target cells are unblocked at their effective margin, every valid
      backward path T -> S reverses to a valid forward path S -> T; hence
      forward exhaustion proves backward unreachable (`fwd_exh_proves_bwd_unreach`).
    - Symmetrically, if ALL source cells are unblocked at their effective margin,
      backward exhaustion proves forward unreachable (`bwd_exh_proves_fwd_unreach`).
    """
    if (single_direction
            or env_knobs.COLLINEAR_VIAS
            or via_exclusion_radius != 0
            or (neck_zone is None and bool(getattr(router, 'has_neck_zone', False)))):
        return False, False
    if any(c < 0 for c in config.get_layer_costs()):
        return False, False

    _nm = -1.0
    _nr_sq = 0
    _anchors = ()
    if neck_zone is not None:
        _nm_raw, _nr_raw, _na_raw = neck_zone
        _nm = float(_nm_raw)
        _nr = int(_nr_raw)
        if _nm >= 0.0 and _nr > 0:
            _nr_sq = _nr * _nr
            if _na_raw:
                _anchors = tuple({(int(ax), int(ay)) for ax, ay in _na_raw})
            else:
                _s_xy = list({(s[0], s[1]) for s in forward_sources})
                _t_xy = list({(t[0], t[1]) for t in forward_targets})
                if len(_s_xy) > 64 and len(_t_xy) <= 32:
                    _anchors = tuple(_t_xy)
                elif len(_t_xy) > 64 and len(_s_xy) <= 32:
                    _anchors = tuple(_s_xy)
                else:
                    _anchors = tuple(set(_s_xy) | set(_t_xy))

    def _ep_eff_m(ep):
        _lm = _margin_at(track_margin, ep[2])
        if _anchors and _lm > _nm:
            _ex, _ey = ep[0], ep[1]
            for _ax, _ay in _anchors:
                _dx = _ex - _ax
                _dy = _ey - _ay
                if _dx * _dx + _dy * _dy <= _nr_sq:
                    return _nm
        return _lm

    if obstacles is None or not hasattr(obstacles, 'segment_blocked'):
        return True, True

    _all_targets_open = True
    for _ep in forward_targets:
        _em = _ep_eff_m(_ep)
        if obstacles.segment_blocked(_ep[0], _ep[1], _ep[0], _ep[1], _ep[2], _em):
            _all_targets_open = False
            break

    _all_sources_open = True
    for _ep in forward_sources:
        _em = _ep_eff_m(_ep)
        if obstacles.segment_blocked(_ep[0], _ep[1], _ep[0], _ep[1], _ep[2], _em):
            _all_sources_open = False
            break

    return _all_targets_open, _all_sources_open


def _search_is_symmetric(
    obstacles,
    forward_sources: List,
    forward_targets: List,
    track_margin,
    config: 'GridRouteConfig',
    single_direction: bool,
    via_exclusion_radius: int,
    neck_zone=None,
    router=None,
) -> bool:
    """True iff forward and backward searches traverse the exact same reachable graph."""
    _fwd_proves_bwd, _bwd_proves_fwd = _directional_reachability_symmetry(
        obstacles, forward_sources, forward_targets, track_margin,
        config, single_direction, via_exclusion_radius,
        neck_zone=neck_zone, router=router)
    return _fwd_proves_bwd and _bwd_proves_fwd


def _endpoint_pad_exit_dirs(
    pcb_data: Optional[PCBData],
    net_id: int,
    forward_sources: List,
    forward_targets: List,
    config: 'GridRouteConfig',
) -> Tuple[Optional[Tuple[int, int]], Optional[Tuple[int, int]]]:
    """Compute outward (dx, dy) pad-exit directions for single-pad SMD endpoints."""
    if pcb_data is None or net_id <= 0 or not forward_sources or not forward_targets:
        return None, None
    src_xys = {(s[0], s[1]) for s in forward_sources}
    tgt_xys = {(t[0], t[1]) for t in forward_targets}
    coord = GridCoord(config.grid_step)
    src_dir = None
    tgt_dir = None
    if len(src_xys) == 1:
        sp = _net_pad_near(pcb_data, net_id, forward_sources, coord)
        if sp is not None:
            src_dir = compute_pad_exit_direction(sp, pcb_data)
    if len(tgt_xys) == 1:
        tp = _net_pad_near(pcb_data, net_id, forward_targets, coord)
        if tp is not None:
            tgt_dir = compute_pad_exit_direction(tp, pcb_data)
    return src_dir, tgt_dir


def _probe_route_with_frontier(
    router: 'GridRouter',
    obstacles: 'GridObstacleMap',
    forward_sources: List,
    forward_targets: List,
    config: 'GridRouteConfig',
    print_prefix: str = "",
    direction_labels: Tuple[str, str] = ("forward", "backward"),
    track_margin=0,
    pcb_data: PCBData = None,
    current_net_id: int = -1,
    single_direction: bool = False,
    has_attraction: bool = False,
    neck_zone=None,
) -> Tuple[Optional[List], int, List, List, bool, int, int]:
    """Two-pass wrapper: route with the same-path via-spacing guard OFF (fast),
    and only re-route the same leg with the guard ON if the result actually drops
    two same-net vias closer than the drill floor (#230). The vast majority of
    legs never trip it, so they pay nothing; only the rare offender pays one extra
    route. Falls back to the first (DRC-flawed but connected) path if the guarded
    re-route fails to connect at all."""
    result = _probe_route_with_frontier_once(
        router, obstacles, forward_sources, forward_targets, config,
        print_prefix, direction_labels, track_margin, pcb_data, current_net_id,
        single_direction, via_exclusion_radius=0,
        has_attraction=has_attraction, neck_zone=neck_zone)
    path = result[0]
    if path is not None and _path_has_close_vias(path, config):
        ver = _via_drill_exclusion_radius(config)
        if ver > 0:
            retry = _probe_route_with_frontier_once(
                router, obstacles, forward_sources, forward_targets, config,
                print_prefix, direction_labels, track_margin, pcb_data, current_net_id,
                single_direction, via_exclusion_radius=ver,
                has_attraction=has_attraction, neck_zone=neck_zone)
            if retry[0] is not None:
                return retry  # re-routed with manufacturable via spacing
    return result


def _probe_route_with_frontier_once(
    router: 'GridRouter',
    obstacles: 'GridObstacleMap',
    forward_sources: List,
    forward_targets: List,
    config: 'GridRouteConfig',
    print_prefix: str = "",
    direction_labels: Tuple[str, str] = ("forward", "backward"),
    track_margin=0,
    pcb_data: PCBData = None,
    current_net_id: int = -1,
    single_direction: bool = False,
    via_exclusion_radius: int = 0,
    has_attraction: bool = False,
    neck_zone=None,
) -> Tuple[Optional[List], int, List, List, bool, int, int]:
    """
    Probe routing with fail-fast on stuck directions.

    Uses bidirectional probing to detect if either endpoint is blocked early,
    avoiding expensive full searches that will fail anyway.

    Args:
        router: GridRouter instance
        obstacles: Obstacle map
        forward_sources: Source cells for forward direction
        forward_targets: Target cells for forward direction
        config: Routing configuration
        print_prefix: Prefix for print messages (e.g., "  " or "      ")
        direction_labels: Names for forward/backward directions
        track_margin: Extra FRACTIONAL margin in grid cells for wide tracks
            (power/impedance widths); scalar or per-layer list (#156)
        pcb_data: Optional PCB data for blocking obstacle identification
        current_net_id: Current net ID (for excluding from blocking analysis)
        single_direction: If True, only try forward direction (for bus routing)

    Returns:
        (path, total_iterations, forward_blocked, backward_blocked, reversed_path, forward_iters, backward_iters)
        - path: The found path or None
        - total_iterations: Total iterations used
        - forward_blocked: Blocked cells from forward direction (for rip-up analysis)
        - backward_blocked: Blocked cells from backward direction (for rip-up analysis)
        - reversed_path: Whether path was found going backwards
        - forward_iters: Iterations used in forward direction
        - backward_iters: Iterations used in backward direction
    """
    first_label, second_label = direction_labels
    probe_iterations = config.max_probe_iterations
    _ver = via_exclusion_radius
    # #568: rung-aware via legality for THIS search only (set via a config
    # clone by the escalation retry; 0 = baseline, byte-identical in Rust).
    _vrung = getattr(config, 'via_rung', 0)

    # Track iterations per direction (first/second maps to forward/backward based on labels)
    first_total_iters = 0
    second_total_iters = 0

    # Pro-PCB single-layer planar-first probe: when all sources & targets share
    # ONE non-forbidden copper layer and the board has >= 2 routing layers, try
    # a fast bounded 0-via planar search before opening vias. Accepts only a
    # clean detour (<= 1.55x Manhattan + 6.0 mm) so we never wrap around the
    # board or harm completion, while eliminating unnecessary 2-via layer dips
    # on single-layer SMD nets.
    # Soft pad-exit guidance (ONLY when router supports soft direction penalty --
    # NEVER hard goal veto!). Reversed cleanly for backward searches.
    _soft_dir_ok = (hasattr(router, 'set_direction_soft_penalty')
                    and not getattr(config, 'plan_probe', False)
                    and os.environ.get('KICAD_PAD_EXIT_SOFT', '1') != '0')
    _src_exit, _tgt_exit = (_endpoint_pad_exit_dirs(pcb_data, current_net_id,
                                                    forward_sources, forward_targets, config)
                            if _soft_dir_ok else (None, None))
    _fwd_dir_kw = {}
    _bwd_dir_kw = {}
    if _soft_dir_ok and (_src_exit is not None or _tgt_exit is not None):
        if _src_exit is not None:
            _fwd_dir_kw['start_direction'] = _src_exit
            _bwd_dir_kw['end_direction'] = (float(-_src_exit[0]), float(-_src_exit[1]))
        if _tgt_exit is not None:
            _fwd_dir_kw['end_direction'] = (float(-_tgt_exit[0]), float(-_tgt_exit[1]))
            _bwd_dir_kw['start_direction'] = _tgt_exit

    _neck_kw = {}
    if neck_zone is not None and hasattr(router, 'set_neck_zone'):
        _nm, _nr, _na = neck_zone
        _neck_kw['neck_margin'] = float(_nm)
        _neck_kw['neck_radius_cells'] = int(_nr)
        if _na:
            _neck_kw['neck_anchors'] = list(_na)

    _planar_iters_spent = 0
    if (not getattr(config, 'plan_probe', False)
            and not single_direction
            and not (has_attraction or bool(getattr(router, 'has_attraction_path', False)))
            and neck_zone is None
            and not bool(getattr(router, 'has_neck_zone', False))
            and not getattr(config, 'guide_corridor_enabled', False)
            and len(config.layers) >= 2
            and forward_sources and forward_targets
            and not (set(forward_sources) & set(forward_targets))
            and os.environ.get('KICAD_PLANAR_FIRST', '1') != '0'):
        _lc_all = _effective_layer_costs(pcb_data, config, current_net_id)
        _routable_cnt = sum(1 for _c in _lc_all if _c >= 0)
        _pf_pours, _pf_th_r, _pf_fsmd, _pf_bsmd = _board_via_economy_meta(pcb_data)
        _pf_2l_th_or_bsmd = (
            _routable_cnt == 2
            and not _pf_pours.get('B.Cu')
            and (_pf_th_r >= 0.20 or (not _pf_pours.get('F.Cu') and _pf_bsmd >= 20 and _pf_bsmd >= 2 * max(_pf_fsmd, 1)))
        )
        _pf_allow_mp = (
            os.environ.get('KICAD_PLANAR_MULTIPOINT', '1') != '0'
            and (_routable_cnt >= 3 or _pf_2l_th_or_bsmd)
        )
        _pf_allow_ml = (
            os.environ.get('KICAD_PLANAR_MULTI_LAYER', '1') != '0'
            and _routable_cnt >= 3
        )
        _pf_max_terms = 256 if _pf_allow_mp else 16
        _pf_is_mp = (len(forward_sources) > 16 or len(forward_targets) > 16)
        if (_routable_cnt >= 2
                and len(forward_sources) <= _pf_max_terms
                and len(forward_targets) <= _pf_max_terms):
            _src_layers = {s[2] for s in forward_sources if s[2] < len(_lc_all) and _lc_all[s[2]] >= 0}
            _tgt_layers = {t[2] for t in forward_targets if t[2] < len(_lc_all) and _lc_all[t[2]] >= 0}
            _common = sorted(_src_layers & _tgt_layers, key=lambda _i: (_lc_all[_i], _i))
            if _common:
                # Build ordered planar candidate layers:
                # 1. Always try the cheapest common unpoured layer (or _common[0]).
                # 2. On unpoured 2L boards (TH-to-TH or multipoint B.Cu taps),
                #    if F.Cu planar fails, ALSO try 0-via planar on B.Cu before
                #    opening vias! Never try a foreign-poured secondary layer.
                _pl_candidates = []
                _min_common_cost = _lc_all[_common[0]]
                for _ci in _common:
                    _lname = config.layers[_ci] if _ci < len(config.layers) else ''
                    _fpour = _layer_has_foreign_pour(pcb_data, _lname, current_net_id)
                    _is_cheapest = (_ci == _common[0] or _lc_all[_ci] <= _min_common_cost)
                    _cost_ok = (
                        _is_cheapest
                        or (_routable_cnt == 2 and _lc_all[_ci] <= 3500)
                        or (_routable_cnt >= 3 and _lc_all[_ci] <= 1500)
                    )
                    if not _pl_candidates:
                        if not _fpour and _cost_ok:
                            _pl_candidates.append((_ci, True))
                    elif (_pf_allow_ml
                          and not _fpour
                          and _cost_ok
                          and len(_pl_candidates) < 2):
                        _pl_candidates.append((_ci, False))
                # If every common layer is foreign-poured, only probe _common[0] when
                # it is the sole common layer; never promote a steep-cost layer (>3500)
                # past a foreign-poured primary (fall through to weighted multilayer A*).
                if not _pl_candidates and len(_common) == 1:
                    _pl_candidates = [(_common[0], True)]

                # Exact Manhattan lower bound over ALL eligible (source, target) pairs
                # (never stride/drop pairs, which could overestimate min distance).
                if _pl_candidates:
                    _n_s, _n_t = len(forward_sources), len(forward_targets)
                    if _n_s * _n_t <= 4096:
                        _best_any_manh = min(
                            (abs(t[0] - s[0]) + abs(t[1] - s[1])) * config.grid_step
                            for s in forward_sources for t in forward_targets
                        )
                    else:
                        import numpy as _np_pf
                        _sa = _np_pf.asarray([(s[0], s[1]) for s in forward_sources], dtype=_np_pf.int32)
                        _ta = _np_pf.asarray([(t[0], t[1]) for t in forward_targets], dtype=_np_pf.int32)
                        _md = _np_pf.abs(_sa[:, None, 0] - _ta[None, :, 0]) + _np_pf.abs(_sa[:, None, 1] - _ta[None, :, 1])
                        _best_any_manh = float(_md.min()) * config.grid_step
                else:
                    _best_any_manh = 0.0

                _caller_cap = int(getattr(config, 'max_iterations', 200000) or 200000)
                _base_pl_budget = min(12000, max(1, min(probe_iterations * 2, _caller_cap // 4)))

                for _pl_idx, _is_primary in _pl_candidates:
                    _pl_src = [s for s in forward_sources if s[2] == _pl_idx]
                    _pl_tgt = [t for t in forward_targets if t[2] == _pl_idx]
                    if not _pl_src or not _pl_tgt:
                        continue
                    _pl_costs = [(_lc_all[_i] if _i == _pl_idx else -1)
                                 for _i in range(len(_lc_all))]
                    _pl_router = GridRouter(
                        via_cost=config.via_cost_units(),
                        h_weight=config.heuristic_weight,
                        turn_cost=config.turn_cost_units(),
                        via_proximity_cost=config.via_proximity_cost_int(),
                        layer_costs=_pl_costs,
                        direction_preference_cost=0,
                    )
                    if _soft_dir_ok and hasattr(_pl_router, 'set_direction_soft_penalty'):
                        from routing_config import REFERENCE_GRID_STEP
                        _pl_router.set_direction_soft_penalty(
                            int(400 * (REFERENCE_GRID_STEP / float(config.grid_step or 0.1))))
                    _pl_budget = _base_pl_budget if _is_primary else min(8000, _base_pl_budget)
                    _pl_path, _pl_iters, _ = _pl_router.route_with_frontier(
                        obstacles, _pl_src, _pl_tgt, _pl_budget,
                        track_margin=track_margin, via_exclusion_radius=0,
                        via_rung=_vrung, collinear_vias=False, **_fwd_dir_kw)
                    _planar_iters_spent += int(_pl_iters)
                    if _pl_path is not None and len(_pl_path) >= 2:
                        _pl_len = _path_length_mm(_pl_path, config.grid_step)
                        if _pf_is_mp:
                            # Tight non-blocking detour bound for multi-point Phase 3 taps:
                            # accept clean direct 0-via taps, never wide wrap-around walls!
                            _len_ok = _pl_len <= _best_any_manh * 1.20 + 2.5
                        elif _routable_cnt == 2:
                            _len_ok = (_pl_len <= _best_any_manh * 1.65 + 8.0) if _is_primary else (_pl_len <= _best_any_manh * 1.25 + 2.5)
                        else:
                            _len_ok = _pl_len <= _best_any_manh * 1.50 + 5.0
                        if _len_ok:
                            total_iterations = _planar_iters_spent
                            return _pl_path, total_iterations, [], [], False, 0, 0
            elif (not _common
                  and _routable_cnt >= 3
                  and len(_src_layers) == 1
                  and len(_tgt_layers) == 1
                  and not _pf_is_mp
                  and os.environ.get('KICAD_ONE_VIA_TWO_LAYER', '1') != '0'):
                # 4L+ 1-via direct probe: when an SMD net spans two distinct
                # unpoured outer/routable layers (e.g. F.Cu -> B.Cu), try a fast
                # bounded 2-layer search on ONLY {L_s, L_t} first and accept if
                # it achieves the theoretical minimum of exactly 1 via cleanly
                # (prevents 2-via F.Cu -> In1.Cu -> B.Cu detours on 4L boards).
                _ls_idx = next(iter(_src_layers))
                _lt_idx = next(iter(_tgt_layers))
                _ls_name = config.layers[_ls_idx] if _ls_idx < len(config.layers) else ''
                _lt_name = config.layers[_lt_idx] if _lt_idx < len(config.layers) else ''
                if (_lc_all[_ls_idx] <= 1500
                        and _lc_all[_lt_idx] <= 1500
                        and not _layer_has_foreign_pour(pcb_data, _ls_name, current_net_id)
                        and not _layer_has_foreign_pour(pcb_data, _lt_name, current_net_id)):
                    _best_any_manh = min(
                        (abs(t[0] - s[0]) + abs(t[1] - s[1])) * config.grid_step
                        for s in forward_sources for t in forward_targets
                    )
                    _2l_costs = [(_lc_all[_i] if _i in (_ls_idx, _lt_idx) else -1)
                                 for _i in range(len(_lc_all))]
                    _2l_router = GridRouter(
                        via_cost=config.via_cost_units(),
                        h_weight=config.heuristic_weight,
                        turn_cost=config.turn_cost_units(),
                        via_proximity_cost=config.via_proximity_cost_int(),
                        layer_costs=_2l_costs,
                        direction_preference_cost=min(config.effective_direction_preference_cost(), 75),
                    )
                    _configure_pro_router_features(_2l_router, config, pcb_data=pcb_data, net_id=current_net_id)
                    _caller_cap = int(getattr(config, 'max_iterations', 200000) or 200000)
                    _2l_budget = min(10000, max(1, min(probe_iterations * 2, _caller_cap // 4)))
                    _2l_path, _2l_iters, _ = _2l_router.route_with_frontier(
                        obstacles, forward_sources, forward_targets, _2l_budget,
                        track_margin=track_margin, via_exclusion_radius=_ver,
                        via_rung=_vrung, collinear_vias=env_knobs.COLLINEAR_VIAS, **_fwd_dir_kw)
                    _planar_iters_spent += int(_2l_iters)
                    if _2l_path is not None and len(_2l_path) >= 2:
                        _2l_vias = sum(
                            1 for _k in range(len(_2l_path) - 1)
                            if _2l_path[_k][2] != _2l_path[_k + 1][2]
                        )
                        if _2l_vias <= 1:
                            _2l_len = _path_length_mm(_2l_path, config.grid_step)
                            if _2l_len <= _best_any_manh * 1.45 + 6.0:
                                total_iterations = _planar_iters_spent
                                return _2l_path, total_iterations, [], [], False, 0, 0

    # Probe forward direction (keep first_probe_iters & first_total_iters strictly
    # multilayer-only so _route_with_via_unblock's boxed-pad detector is never
    # masked by _planar_iters_spent; total_iterations still accounts for both!)
    _can_resume = hasattr(router, 'start_frontier_search')
    _dyn_base, _dyn_kw = _dynamic_iterations(config)
    _fwd_handle = None
    _bwd_handle = None
    if _can_resume:
        _fwd_handle = router.start_frontier_search(
            obstacles, forward_sources, forward_targets, _dyn_base,
            track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
            collinear_vias=env_knobs.COLLINEAR_VIAS, **_fwd_dir_kw, **_neck_kw)
        path, _d_fwd, iterations, blocked_cells, _fwd_probe_ex = _fwd_handle.run(
            router, obstacles, probe_iterations, collect_blocked=False)
    else:
        path, iterations, blocked_cells = router.route_with_frontier(
            obstacles, forward_sources, forward_targets, probe_iterations,
            track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
            collinear_vias=env_knobs.COLLINEAR_VIAS, **_fwd_dir_kw, **_neck_kw)
    first_probe_iters = iterations
    first_total_iters = first_probe_iters
    first_blocked = blocked_cells
    total_iterations = _planar_iters_spent + first_probe_iters
    reversed_path = False

    forward_blocked = first_blocked
    backward_blocked = []

    def get_fwd_bwd_out():
        if first_label == "forward":
            return forward_blocked, backward_blocked, first_total_iters, second_total_iters
        else:
            return backward_blocked, forward_blocked, second_total_iters, first_total_iters

    if path is not None:
        forward_blocked = []
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return path, total_iterations, fb_out, bb_out, reversed_path, fwd_iters, bwd_iters

    if single_direction:
        first_reached_max = first_probe_iters >= probe_iterations
        if not first_reached_max:
            if _fwd_handle is not None and not forward_blocked:
                forward_blocked = _fwd_handle.get_blocked()
            _diag(f"{print_prefix}{first_label} stuck ({first_probe_iters} < {probe_iterations}) [single-direction bus mode]")
            _diagnose_blocked_start(obstacles, forward_sources, first_label, print_prefix, track_margin,
                                    pcb_data=pcb_data, config=config, current_net_id=current_net_id)
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

        _diag(f"{print_prefix}Probe: {first_label}={first_probe_iters} iters [single-direction bus mode], trying full iterations...")
        _dyn_base, _dyn_kw = _dynamic_iterations(config)
        if _fwd_handle is not None:
            path, _delta_f, _tot_f, full_blocked, _ = _fwd_handle.run(
                router, obstacles, _dyn_base, **_dyn_kw, collect_blocked=True)
            _note_dynamic_extension(_tot_f, _dyn_base, print_prefix)
            first_total_iters += _delta_f
            total_iterations += _delta_f
        else:
            path, full_iters, full_blocked = router.route_with_frontier(
                obstacles, forward_sources, forward_targets, _dyn_base,
                track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
                collinear_vias=env_knobs.COLLINEAR_VIAS, **_fwd_dir_kw, **_neck_kw, **_dyn_kw)
            _note_dynamic_extension(full_iters, _dyn_base, print_prefix)
            first_total_iters += full_iters
            total_iterations += full_iters

        if path is not None:
            forward_blocked = []
        else:
            forward_blocked = full_blocked
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

    # Probe backward direction (bidirectional mode)
    if _can_resume:
        _bwd_handle = router.start_frontier_search(
            obstacles, forward_targets, forward_sources, _dyn_base,
            track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
            collinear_vias=env_knobs.COLLINEAR_VIAS, **_bwd_dir_kw, **_neck_kw)
        path, _d_bwd, iterations, blocked_cells, _bwd_probe_ex = _bwd_handle.run(
            router, obstacles, probe_iterations, collect_blocked=False)
    else:
        path, iterations, blocked_cells = router.route_with_frontier(
            obstacles, forward_targets, forward_sources, probe_iterations,
            track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
            collinear_vias=env_knobs.COLLINEAR_VIAS, **_bwd_dir_kw, **_neck_kw)
    second_probe_iters = iterations
    second_total_iters = second_probe_iters
    second_blocked = blocked_cells
    total_iterations += second_probe_iters
    backward_blocked = second_blocked

    if path is not None:
        backward_blocked = []
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return path, total_iterations, fb_out, bb_out, True, fwd_iters, bwd_iters

    first_reached_max = first_probe_iters >= probe_iterations
    second_reached_max = second_probe_iters >= probe_iterations
    _fwd_exh_proves_bwd, _bwd_exh_proves_fwd = _directional_reachability_symmetry(
        obstacles, forward_sources, forward_targets, track_margin,
        config, single_direction, _ver, neck_zone=neck_zone, router=router)
    _symmetric_search = _fwd_exh_proves_bwd and _bwd_exh_proves_fwd

    # Short-probe exhaustion gate (#35 §1.3): if BOTH exhausted, neither side can
    # reach; if only ONE exhausted while the other hit probe_iterations, only
    # shortcut when the graph is certified symmetric (asymmetry like NeckZone or
    # blocked target cells can let the open direction reach the other end!).
    if not first_reached_max and not second_reached_max:
        if _fwd_handle is not None and not forward_blocked:
            forward_blocked = _fwd_handle.get_blocked()
        if _bwd_handle is not None and not backward_blocked:
            backward_blocked = _bwd_handle.get_blocked()
        _diag(f"{print_prefix}Both directions stuck ({first_label}={first_probe_iters}, {second_label}={second_probe_iters} < {probe_iterations})")
        _diagnose_blocked_start(obstacles, forward_sources, first_label, print_prefix, track_margin,
                                pcb_data=pcb_data, config=config, current_net_id=current_net_id)
        _diagnose_blocked_start(obstacles, forward_targets, second_label, print_prefix, track_margin,
                                pcb_data=pcb_data, config=config, current_net_id=current_net_id)
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

    if ((not first_reached_max and _fwd_exh_proves_bwd)
            or (not second_reached_max and _bwd_exh_proves_fwd)):
        if _fwd_handle is not None and not forward_blocked:
            forward_blocked = _fwd_handle.get_blocked()
        if _bwd_handle is not None and not backward_blocked:
            backward_blocked = _bwd_handle.get_blocked()
        if not first_reached_max:
            _diag(f"{print_prefix}{first_label} stuck ({first_probe_iters} < {probe_iterations}), {second_label}={second_probe_iters}")
            _diagnose_blocked_start(obstacles, forward_sources, first_label, print_prefix, track_margin,
                                    pcb_data=pcb_data, config=config, current_net_id=current_net_id)
        else:
            _diag(f"{print_prefix}{second_label} stuck ({second_probe_iters} < {probe_iterations}), {first_label}={first_probe_iters}")
            _diagnose_blocked_start(obstacles, forward_targets, second_label, print_prefix, track_margin,
                                    pcb_data=pcb_data, config=config, current_net_id=current_net_id)
            if forward_targets and config.debug_lines:
                tgt = forward_targets[0]
                _print_obstacle_map(obstacles, tgt[0], tgt[1], tgt[2], radius=15, print_prefix=print_prefix)
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

    _dyn_base, _dyn_kw = _dynamic_iterations(config)
    full_iters = 0
    # Track 4A feature-detected hook: deterministic meet-in-the-middle bidirectional A*
    # activates automatically when Rust GridRouter exposes `route_bidirectional` on
    # symmetric hard searches where both probes hit max_probe_iterations.
    # Weighted bidirectional A* (h_weight > 1.0) with non-uniform effective
    # layer costs cannot satisfy Rust's best_mu <= min(top_f_f, top_f_b)
    # stopping bound on higher-cost layer detours (since heuristic uses
    # min_layer_cost), burning the full 1.5M iteration budget. Similarly,
    # fine-grid local rescue windows carry dense proximity/fragility fields
    # where greedy directional A* is much faster and cleaner.
    _supports_w_bidir = bool(getattr(router, 'supports_weighted_bidir', False))
    _bidir_eff_lc = (
        _effective_layer_costs(pcb_data, config, current_net_id)
        if pcb_data is not None else list(config.get_layer_costs())
    )
    _bidir_pos_lc = [c for c in _bidir_eff_lc if c >= 0]
    _bidir_pos_min = min(_bidir_pos_lc) if _bidir_pos_lc else 1000
    _bidir_pos_max = max(_bidir_pos_lc) if _bidir_pos_lc else 1000
    _bidir_weighted_nonuniform = (
        float(getattr(config, 'heuristic_weight', 1.0) or 1.0) > 1.0
        and len(set(_bidir_pos_lc)) > 1
    )
    # Strong ref-plane layer-cost ratio (>1.5x, e.g. 3.5x poured GND plane) in
    # weighted greedy mode can cause bidirectional search to meet early on the
    # 3.5x plane before a 0-via 1.0x detour finishes, adding vias/splitting pours.
    # Directional A* (now accelerated by Rust 64x64 BitsetReachability at 8k iters)
    # preserves 0-via planar routing there; mild non-uniformity (<=1.5x), uniform,
    # and admissible (h_weight <= 1.0) searches use fixed weighted route_bidirectional.
    _bidir_steep_plane_weighted = (
        float(getattr(config, 'heuristic_weight', 1.0) or 1.0) > 1.0
        and _bidir_pos_min > 0
        and _bidir_pos_max > _bidir_pos_min * 1.5
    )
    # Avoid invoking route_bidirectional when Rust would delegate straight to
    # forward search (collinear_vias, via_exclusion_radius > 0, or attraction
    # path) -- otherwise a budget hit falls through and repeats the exact same
    # full forward search a second time (Codex Audit 2 #1).
    _has_attr = getattr(router, 'has_attraction_path', False)
    _has_attr = bool(_has_attr()) if callable(_has_attr) else bool(_has_attr)
    _bidir_delegates_fwd = (
        bool(env_knobs.COLLINEAR_VIAS)
        or _ver > 0
        or _has_attr
    )
    _use_bidir = (
        hasattr(router, 'route_bidirectional')
        and _symmetric_search
        and first_reached_max
        and second_reached_max
        and not single_direction
        and not _bidir_delegates_fwd
        and not _FINE_GRID_RESCUE_SEARCH.get()
        and not _bidir_weighted_nonuniform
        and os.environ.get('KICAD_BIDIR_SEARCH', '1').strip().lower()
        not in ('0', 'false', 'off', 'no')
    )
    if _use_bidir:
        _diag(f"{print_prefix}Probe: {first_label}={first_probe_iters}, {second_label}={second_probe_iters} iters, trying bidirectional search...")
        path, full_iters, full_blocked = router.route_bidirectional(
            obstacles, forward_sources, forward_targets, _dyn_base,
            track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
            collinear_vias=env_knobs.COLLINEAR_VIAS, **_fwd_dir_kw, **_neck_kw, **_dyn_kw)
        _note_dynamic_extension(full_iters, _dyn_base, print_prefix)
        first_total_iters += full_iters
        total_iterations += full_iters
        if path is not None:
            forward_blocked = []
            backward_blocked = []
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
        forward_blocked = full_blocked
        _bidir_exhausted = (
            bool(router.last_search_exhausted())
            if hasattr(router, 'last_search_exhausted')
            else (full_iters < _dyn_base)
        )
        if _bidir_exhausted:
            if _symmetric_search or not second_reached_max:
                if _bwd_handle is not None and not backward_blocked:
                    backward_blocked = _bwd_handle.get_blocked()
                _diag(f"{print_prefix}Bidirectional search exhausted open set ({full_iters} < {_dyn_base}); skipping redundant fallback")
                fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
            # Asymmetric graph (e.g. blocked target where forward cannot enter
            # target, but reverse search seeded at target can leave it): skip
            # redundant forward search and fall straight to reverse retry.
            _diag(f"{print_prefix}Bidirectional search exhausted forward-legal graph ({full_iters}); trying asymmetric {second_label} fallback...")
            first_reached_max = False
        # When the requested budget + ceiling does not exceed the probe cap
        # already spent in both directions, re-running directional probes is
        # an exact duplicate of the failed probes above.
        _dyn_ceil = int(_dyn_kw.get('max_iterations_ceiling', 0) or 0)
        if max(_dyn_base, _dyn_ceil) <= probe_iterations:
            if _bwd_handle is not None and not backward_blocked:
                backward_blocked = _bwd_handle.get_blocked()
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
        _diag(f"{print_prefix}Bidirectional search hit budget ({full_iters} >= {_dyn_base}); continuing with directional fallback...")

    # Interleaved resumable frontier checkpoints: when both directions hit the
    # short probe cap and we hold resumable handles, advance them in geometric
    # tranches (25k, 80k) before committing a full 200k-1.5M budget to one side.
    # Preserves exact forward path for all searches <= 25k iters, while solving
    # or proving unreachable asymmetric pockets 6-20x faster.
    _fwd_done = not first_reached_max
    _bwd_done = not second_reached_max
    _cached_bwd_path = None
    _has_pours = bool(getattr(pcb_data, 'zones', None))
    _parallel_pair_fn = None
    _can_parallel = False
    if (_parallel_frontiers_enabled()
            and _fwd_handle is not None and _bwd_handle is not None):
        try:
            from grid_router import (
                run_frontier_pair_parallel as _parallel_pair_fn,
                FrontierSearch as _RustFrontierSearch,
            )
            _can_parallel = (
                _fwd_handle is not _bwd_handle
                and isinstance(_fwd_handle, _RustFrontierSearch)
                and isinstance(_bwd_handle, _RustFrontierSearch)
            )
        except ImportError:
            _parallel_pair_fn = None
            _can_parallel = False

    if (first_reached_max and second_reached_max
            and _fwd_handle is not None and _bwd_handle is not None
            and _dyn_base >= 150_000
            and os.environ.get('KICAD_INTERLEAVE_FRONTIERS', '1') != '0'):
        _is_fine_rescue = bool(_FINE_GRID_RESCUE_SEARCH.get())
        if not _has_pours and (len(config.layers) <= 2 or _is_fine_rescue):
            if _is_fine_rescue and (len(config.layers) > 2 or len(getattr(pcb_data, 'nets', None) or ()) >= 60):
                _checkpoints = [c for c in (80_000, 220_000, 450_000) if probe_iterations < c < _dyn_base]
            else:
                _t1 = max(60_000, probe_iterations * 5)
                _checkpoints = [c for c in (_t1, 140_000) if probe_iterations < c < _dyn_base]
            for _cap in _checkpoints:
                if _can_parallel and not _fwd_done and not _bwd_done:
                    _f_res, _b_res, _ = _parallel_pair_fn(
                        _fwd_handle, _bwd_handle, router, obstacles,
                        _cap, _cap,
                        fwd_collect_blocked=False,
                        bwd_collect_blocked=False,
                        cancel_bwd_on_fwd_found=True,
                        cancel_bwd_on_fwd_exhausted=bool(_fwd_exh_proves_bwd),
                    )
                    path, _df, _tf, _, _fex = _f_res
                    first_total_iters += _df
                    total_iterations += _df
                    full_iters = _tf
                    if path is not None:
                        forward_blocked = []
                        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                        return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                    if _fex:
                        _fwd_done = True
                        forward_blocked = _fwd_handle.get_blocked()
                        if _fwd_exh_proves_bwd:
                            if not backward_blocked:
                                backward_blocked = _bwd_handle.get_blocked()
                            _diag(f"{print_prefix}Forward search exhausted open set ({_tf} < {_dyn_base}); skipping symmetric {second_label} search")
                            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                    path, _db, _tb, _, _bex = _b_res
                    second_total_iters += _db
                    total_iterations += _db
                    if path is not None:
                        backward_blocked = []
                        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                        return path, total_iterations, fb_out, bb_out, True, fwd_iters, bwd_iters
                    if _bex:
                        _bwd_done = True
                        backward_blocked = _bwd_handle.get_blocked()
                        if _bwd_exh_proves_fwd:
                            if not forward_blocked:
                                forward_blocked = _fwd_handle.get_blocked()
                            _diag(f"{print_prefix}Backward search exhausted open set ({_tb} < {_dyn_base}); skipping symmetric {first_label} search")
                            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                else:
                    if not _fwd_done:
                        path, _df, _tf, _, _fex = _fwd_handle.run(
                            router, obstacles, _cap, collect_blocked=False)
                        first_total_iters += _df
                        total_iterations += _df
                        full_iters = _tf
                        if path is not None:
                            forward_blocked = []
                            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                            return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                        if _fex:
                            _fwd_done = True
                            forward_blocked = _fwd_handle.get_blocked()
                            if _fwd_exh_proves_bwd:
                                if not backward_blocked:
                                    backward_blocked = _bwd_handle.get_blocked()
                                _diag(f"{print_prefix}Forward search exhausted open set ({_tf} < {_dyn_base}); skipping symmetric {second_label} search")
                                fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                                return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                    if not _bwd_done:
                        path, _db, _tb, _, _bex = _bwd_handle.run(
                            router, obstacles, _cap, collect_blocked=False)
                        second_total_iters += _db
                        total_iterations += _db
                        if path is not None:
                            backward_blocked = []
                            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                            return path, total_iterations, fb_out, bb_out, True, fwd_iters, bwd_iters
                        if _bex:
                            _bwd_done = True
                            backward_blocked = _bwd_handle.get_blocked()
                            if _bwd_exh_proves_fwd:
                                if not forward_blocked:
                                    forward_blocked = _fwd_handle.get_blocked()
                                _diag(f"{print_prefix}Backward search exhausted open set ({_tb} < {_dyn_base}); skipping symmetric {first_label} search")
                                fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                                return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                if _fwd_done and _bwd_done:
                    if not forward_blocked:
                        forward_blocked = _fwd_handle.get_blocked()
                    if not backward_blocked:
                        backward_blocked = _bwd_handle.get_blocked()
                    fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                    return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
        elif _bwd_exh_proves_fwd:
            # Poured-plane boards: bit-exact exhaustion-probe interleaving.
            # Advance forward to 80k first (preserving exact forward paths);
            # if still open, probe backward to 20k ONLY to prove unreachability
            # early (saving 170k-1.47M doomed iterations with ZERO path changes).
            # If backward finds a path, cache it as fallback so forward still
            # gets its full budget to avoid pour-splitting detours.
            _f_cap = max(80_000, probe_iterations * 8)
            _b_cap = max(20_000, probe_iterations * 4)
            if probe_iterations < _f_cap < _dyn_base:
                if _can_parallel and _fwd_exh_proves_bwd:
                    _f_res, _b_res, _ = _parallel_pair_fn(
                        _fwd_handle, _bwd_handle, router, obstacles,
                        _f_cap, _b_cap,
                        fwd_collect_blocked=False,
                        bwd_collect_blocked=False,
                        cancel_bwd_on_fwd_found=True,
                        cancel_bwd_on_fwd_exhausted=True,
                    )
                    path, _df, _tf, _, _fex = _f_res
                    first_total_iters += _df
                    total_iterations += _df
                    full_iters = _tf
                    if path is not None:
                        forward_blocked = []
                        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                        return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                    if _fex:
                        _fwd_done = True
                        forward_blocked = _fwd_handle.get_blocked()
                        if not backward_blocked:
                            backward_blocked = _bwd_handle.get_blocked()
                        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                        return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                    _bp, _db, _tb, _, _bex = _b_res
                    second_total_iters += _db
                    total_iterations += _db
                    if _bp is not None:
                        _cached_bwd_path = _bp
                        _bwd_done = True
                    elif _bex:
                        _bwd_done = True
                        backward_blocked = _bwd_handle.get_blocked()
                        if not forward_blocked:
                            forward_blocked = _fwd_handle.get_blocked()
                        _diag(f"{print_prefix}Backward exhaustion probe ({_tb} < {_dyn_base}) proved unreachable; skipping doomed {first_label} search")
                        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                        return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                else:
                    path, _df, _tf, _, _fex = _fwd_handle.run(
                        router, obstacles, _f_cap, collect_blocked=False)
                    first_total_iters += _df
                    total_iterations += _df
                    full_iters = _tf
                    if path is not None:
                        forward_blocked = []
                        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                        return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                    if _fex:
                        _fwd_done = True
                        forward_blocked = _fwd_handle.get_blocked()
                        if _fwd_exh_proves_bwd:
                            if not backward_blocked:
                                backward_blocked = _bwd_handle.get_blocked()
                            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters
                    else:
                        _bp, _db, _tb, _, _bex = _bwd_handle.run(
                            router, obstacles, _b_cap, collect_blocked=False)
                        second_total_iters += _db
                        total_iterations += _db
                        if _bp is not None:
                            _cached_bwd_path = _bp
                            _bwd_done = True
                        elif _bex:
                            _bwd_done = True
                            backward_blocked = _bwd_handle.get_blocked()
                            if not forward_blocked:
                                forward_blocked = _fwd_handle.get_blocked()
                            _diag(f"{print_prefix}Backward exhaustion probe ({_tb} < {_dyn_base}) proved unreachable; skipping doomed {first_label} search")
                            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
                            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

    # Phase 3 parallel dual-frontier full-budget search (Wave 23): when both
    # forward and backward handles remain open, run fwd (with full dynamic
    # ceiling) and bwd (up to base _dyn_base) simultaneously on 2 OS threads
    # with GIL released and bit-exact early cancellation. If fwd fails without
    # proving bwd unreachable and bwd still has remaining dynamic ceiling,
    # resume bwd from _dyn_base with exact _rem_ceil.
    if (first_reached_max and not _fwd_done
            and second_reached_max and not _bwd_done
            and _cached_bwd_path is None
            and _can_parallel):
        _diag(f"{print_prefix}Probe: {first_label}={first_probe_iters}, {second_label}={second_probe_iters} iters, trying {first_label} with full iterations...")
        _fwd_ceil = int(_dyn_kw.get('max_iterations_ceiling', 0) or 0)
        _f_res, _b_res, _ = _parallel_pair_fn(
            _fwd_handle, _bwd_handle, router, obstacles,
            _dyn_base, _dyn_base,
            fwd_ceiling=_fwd_ceil,
            bwd_ceiling=0,
            quantum_cells=float(_dyn_kw.get('quantum_cells', 2.0)),
            quantum_pct=float(_dyn_kw.get('quantum_pct', 2.0)),
            grace_tranches=int(_dyn_kw.get('grace_tranches', 0)),
            fruitless_pct=float(_dyn_kw.get('fruitless_pct', 0.0)),
            rate_window=int(_dyn_kw.get('rate_window', 0)),
            rate_cells=float(_dyn_kw.get('rate_cells', 0.0)),
            rate_pct=float(_dyn_kw.get('rate_pct', 0.0)),
            fwd_collect_blocked=True,
            bwd_collect_blocked=False,
            cancel_bwd_on_fwd_found=True,
            cancel_bwd_on_fwd_exhausted=bool(_fwd_exh_proves_bwd),
        )
        path, _delta_f, full_iters, full_blocked, _fwd_exhausted = _f_res
        _note_dynamic_extension(full_iters, _dyn_base, print_prefix)
        first_total_iters += _delta_f
        total_iterations += _delta_f

        if path is not None:
            forward_blocked = []
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

        forward_blocked = full_blocked
        if _fwd_exh_proves_bwd and _fwd_exhausted:
            if not backward_blocked:
                backward_blocked = _bwd_handle.get_blocked()
            _diag(f"{print_prefix}Forward search exhausted open set ({full_iters} < {_dyn_base}); skipping symmetric {second_label} search")
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

        _bwd_dyn_kw = dict(_dyn_kw)
        if _bwd_dyn_kw.get('max_iterations_ceiling', 0) > 0 and full_iters > _dyn_base:
            _rem_ceil = max(_dyn_base, int(_bwd_dyn_kw['max_iterations_ceiling']) - int(full_iters))
            _bwd_dyn_kw['max_iterations_ceiling'] = _rem_ceil

        _diag(f"{print_prefix}No route found after {full_iters} iterations ({first_label}), trying {second_label}...")
        path, _delta_b, backward_full_iters, _, _bwd_exh = _b_res
        second_total_iters += _delta_b
        total_iterations += _delta_b
        if (path is None and not _bwd_exh
                and int(_bwd_dyn_kw.get('max_iterations_ceiling', 0) or 0) > _dyn_base):
            path, _delta_b2, backward_full_iters, backward_full_blocked, _ = _bwd_handle.run(
                router, obstacles, _dyn_base, **_bwd_dyn_kw, collect_blocked=True)
            second_total_iters += _delta_b2
            total_iterations += _delta_b2
        else:
            backward_full_blocked = [] if path is not None else _bwd_handle.get_blocked()
        _note_dynamic_extension(backward_full_iters, _dyn_base, print_prefix)

        if path is not None:
            backward_blocked = []
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return path, total_iterations, fb_out, bb_out, True, fwd_iters, bwd_iters

        backward_blocked = backward_full_blocked
        if not forward_blocked:
            forward_blocked = _fwd_handle.get_blocked()
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

    if first_reached_max and not _fwd_done:
        _eff_fwd_base = _dyn_base
        _eff_fwd_dyn_kw = _dyn_kw
        if _cached_bwd_path is not None and not _has_pours and (bool(_FINE_GRID_RESCUE_SEARCH.get()) or len(getattr(pcb_data, 'nets', None) or ()) >= 60):
            _eff_fwd_base = min(_dyn_base, 160_000)
            _eff_fwd_dyn_kw = {}
        _diag(f"{print_prefix}Probe: {first_label}={first_probe_iters}, {second_label}={second_probe_iters} iters, trying {first_label} with full iterations...")
        if _fwd_handle is not None:
            path, _delta_f, full_iters, full_blocked, _fwd_exhausted = _fwd_handle.run(
                router, obstacles, _eff_fwd_base, **_eff_fwd_dyn_kw, collect_blocked=True)
            _note_dynamic_extension(full_iters, _dyn_base, print_prefix)
            first_total_iters += _delta_f
            total_iterations += _delta_f
        else:
            path, full_iters, full_blocked = router.route_with_frontier(
                obstacles, forward_sources, forward_targets, _dyn_base,
                track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
                collinear_vias=env_knobs.COLLINEAR_VIAS, **_fwd_dir_kw, **_neck_kw, **_dyn_kw)
            _note_dynamic_extension(full_iters, _dyn_base, print_prefix)
            first_total_iters += full_iters
            total_iterations += full_iters
            _fwd_exhausted = (
                bool(router.last_search_exhausted())
                if hasattr(router, 'last_search_exhausted')
                else (full_iters < _dyn_base)
            )

        if path is not None:
            forward_blocked = []
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return path, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

        forward_blocked = full_blocked
        if _fwd_exh_proves_bwd and _fwd_exhausted:
            if _bwd_handle is not None and not backward_blocked:
                backward_blocked = _bwd_handle.get_blocked()
            _diag(f"{print_prefix}Forward search exhausted open set ({full_iters} < {_dyn_base}); skipping symmetric {second_label} search")
            fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
            return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

    if _cached_bwd_path is not None:
        backward_blocked = []
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return _cached_bwd_path, total_iterations, fb_out, bb_out, True, fwd_iters, bwd_iters

    if not second_reached_max or _bwd_done:
        if _fwd_handle is not None and not forward_blocked:
            forward_blocked = _fwd_handle.get_blocked()
        if _bwd_handle is not None and not backward_blocked:
            backward_blocked = _bwd_handle.get_blocked()
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters

    _bwd_dyn_kw = dict(_dyn_kw)
    if _bwd_dyn_kw.get('max_iterations_ceiling', 0) > 0 and full_iters > _dyn_base:
        _rem_ceil = max(_dyn_base, int(_bwd_dyn_kw['max_iterations_ceiling']) - int(full_iters))
        _bwd_dyn_kw['max_iterations_ceiling'] = _rem_ceil

    _diag(f"{print_prefix}No route found after {full_iters} iterations ({first_label}), trying {second_label}...")

    if _bwd_handle is not None:
        path, _delta_b, backward_full_iters, backward_full_blocked, _ = _bwd_handle.run(
            router, obstacles, _dyn_base, **_bwd_dyn_kw, collect_blocked=True)
        _note_dynamic_extension(backward_full_iters, _dyn_base, print_prefix)
        second_total_iters += _delta_b
        total_iterations += _delta_b
    else:
        path, backward_full_iters, backward_full_blocked = router.route_with_frontier(
            obstacles, forward_targets, forward_sources, _dyn_base,
            track_margin=track_margin, via_exclusion_radius=_ver, via_rung=_vrung,
            collinear_vias=env_knobs.COLLINEAR_VIAS, **_bwd_dir_kw, **_neck_kw, **_bwd_dyn_kw)
        _note_dynamic_extension(backward_full_iters, _dyn_base, print_prefix)
        second_total_iters += backward_full_iters
        total_iterations += backward_full_iters

    if path is not None:
        backward_blocked = []
        fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
        return path, total_iterations, fb_out, bb_out, True, fwd_iters, bwd_iters

    backward_blocked = backward_full_blocked
    if _fwd_handle is not None and not forward_blocked:
        forward_blocked = _fwd_handle.get_blocked()
    fb_out, bb_out, fwd_iters, bwd_iters = get_fwd_bwd_out()
    return None, total_iterations, fb_out, bb_out, False, fwd_iters, bwd_iters


def _free_on_pad_cells(pad, layer_idx, config, obstacles, coord,
                       skip_cell=None):
    """Grid cells on `pad`'s copper that are FREE for tracks on `layer_idx`,
    keeping the whole track cross-section inside the copper (half-dims minus
    track/2) so a landing there adds no copper edge nearer any obstacle than
    the pad itself already has. Non-axis-aligned (rect_rotation) pads yield
    nothing. Part of the #479 blocked-terminal seeding (see callers)."""
    # The landing rule is shared with placement's keep-out channel (#1031),
    # which must not accept a pose this function would find no cell on.
    from net_queries import pad_landing_extent
    _land_w = config.track_width
    _pnid = getattr(pad, 'net_id', 0) or 0
    _layers = getattr(config, 'layers', None) or ()
    if _pnid > 0 and 0 <= layer_idx < len(_layers) and hasattr(config, 'get_net_track_width'):
        _land_w = max(_land_w, config.get_net_track_width(_pnid, _layers[layer_idx]))
    # getattr: connectivity._EndpointStub (zero size, no `shape`) reaches
    # here from the end-of-run reconciliation; it must yield no cells, not
    # raise.
    _ext = pad_landing_extent(pad.size_x, pad.size_y,
                              getattr(pad, 'shape', None),
                              getattr(pad, 'rect_rotation', 0.0),
                              _land_w)
    if _ext is None:
        return []
    half_x, half_y, round_outline = _ext
    gx0, gy0 = coord.to_grid(pad.global_x - half_x, pad.global_y - half_y)
    gx1, gy1 = coord.to_grid(pad.global_x + half_x, pad.global_y + half_y)
    cells = []
    for cgx in range(gx0, gx1 + 1):
        cx = cgx * coord.grid_step
        if abs(cx - pad.global_x) > half_x:
            continue
        for cgy in range(gy0, gy1 + 1):
            if skip_cell is not None and (cgx, cgy) == skip_cell:
                continue
            cy = cgy * coord.grid_step
            if abs(cy - pad.global_y) > half_y:
                continue
            if round_outline:
                rx = max(half_x, 1e-9)
                ry = max(half_y, 1e-9)
                if (((cx - pad.global_x) / rx) ** 2
                        + ((cy - pad.global_y) / ry) ** 2) > 1.0:
                    continue
            if obstacles.is_blocked(cgx, cgy, layer_idx):
                continue
            cells.append((cgx, cgy))
    return cells


def _augment_blocked_pad_terminals(endpoints, pcb_data, net_id, config,
                                   obstacles):
    """#479 (kbic65 stabilizer NPTH): when a PAD endpoint's grid cell is
    hard-blocked -- a foreign NPTH keep-out reaching over the pad centre --
    add the pad's FREE on-copper cells as extra endpoint cells, so the route
    can terminate on copper it is allowed to touch instead of failing at an
    unsteppable start. No-op for the overwhelmingly common case of a free
    endpoint cell. Endpoint rows are (gx, gy, layer_idx, orig_x, orig_y)."""
    coord = GridCoord(config.grid_step)
    out = list(endpoints)
    seen = set()
    for ep in endpoints:
        gx, gy, layer_idx, ox, oy = ep[0], ep[1], ep[2], ep[3], ep[4]
        try:
            if not obstacles.is_blocked(gx, gy, layer_idx):
                continue
        except Exception:
            continue
        for pad in pcb_data.pads_by_net.get(net_id, []):
            if abs(pad.global_x - ox) > 1e-3 or abs(pad.global_y - oy) > 1e-3:
                continue
            key = (round(pad.global_x, 4), round(pad.global_y, 4), layer_idx)
            if key not in seen:
                seen.add(key)
                free = _free_on_pad_cells(pad, layer_idx, config, obstacles,
                                          coord, skip_cell=(gx, gy))
                if free:
                    print(f"    endpoint cell blocked for {pad.component_ref}."
                          f"{pad.pad_number} -- seeded {len(free)} free "
                          f"on-pad cell(s)")
                    out.extend((cgx, cgy, layer_idx,
                                cgx * coord.grid_step, cgy * coord.grid_step)
                               for cgx, cgy in free)
            break
    return out


def _augment_all_blocked_pad_side(cells, pad, config, obstacles):
    """Multipoint-edge variant of the #479 blocked-terminal seeding: `cells`
    is one side's (gx, gy, layer_idx) set for a pad (possibly island-widened).
    Only when EVERY cell is blocked -- the route cannot start anywhere -- seed
    the pad's free on-copper cells on each candidate layer."""
    if pad is None or not cells:
        return cells
    try:
        if any(not obstacles.is_blocked(gx, gy, li) for gx, gy, li in cells):
            return cells
    except Exception:
        return cells
    coord = GridCoord(config.grid_step)
    extra = []
    for li in sorted({li for _, _, li in cells}):
        extra.extend((cgx, cgy, li) for cgx, cgy in
                     _free_on_pad_cells(pad, li, config, obstacles, coord))
    if extra:
        print(f"    endpoint cell blocked for {pad.component_ref}."
              f"{pad.pad_number} -- seeded {len(extra)} free on-pad cell(s)")
        return list({*cells, *extra})
    return cells


def route_oracle_links(pcb_data: PCBData, net_id: int, config: GridRouteConfig,
                       obstacles: GridObstacleMap, links,
                       attraction_path=None) -> Optional[dict]:
    """Route the plane-finalize oracle's EXACT remaining links (#572, fix
    direction 2). `links` are remaining_links-shaped endpoint pairs
    ((ax, ay, layer, kind), (bx, by, layer, kind)) whose coordinates are
    KiCad's own exact-fill nearest-approach anchors: (ax,ay) sits on cluster
    A's copper (pad/track) or fill ('zone'), likewise (bx,by), so copper
    welded to those floats joins the true clusters. Endpoint derivation is
    deliberately NOT used: the fill-model zone credit merges the two
    clusters into one component, which made every net-level retry of an
    oracle-punted link vacuously "succeed" with zero copper (measured on
    ghoul GND). Each link routes point-to-point via sources/targets
    overrides; a failure is returned VERBATIM (its blocked_cells_* feed the
    caller's frontier analysis, so the standard rip ladder aims at the real
    wall and retries re-enter here) -- which is why this lives in the main
    loop rather than the oracle's own (authority-less) link router.

    Returns a merged result dict over all links, or a failed result on the
    first link that cannot route. A 0-copper "success" is refused as failed:
    on an exact-fill-OPEN link it is the #572 false-weld fingerprint."""
    coord = GridCoord(config.grid_step)
    layer_idx = {name: i for i, name in enumerate(config.layers)}
    merged = None
    def _resolve_ep_layers(ex, ey, el, ek):
        if el is not None:
            li = layer_idx.get(el)
            return [li] if li is not None else []
        from geometry_utils import via_copper_layers
        from kicad_parser import pad_is_plated_through
        from net_queries import expand_pad_layers
        resolved = set()
        for v in (getattr(pcb_data, 'vias', None) or ()):
            if v.net_id != net_id:
                continue
            vr = max((getattr(v, 'size', 0.6) or 0.6) * 0.5, 0.15) + 0.05
            if abs(v.x - ex) <= vr and abs(v.y - ey) <= vr and math.hypot(v.x - ex, v.y - ey) <= vr:
                for lyr in via_copper_layers(v, config.layers):
                    if lyr in layer_idx:
                        resolved.add(layer_idx[lyr])
        if not resolved:
            for p in (getattr(pcb_data, 'pads_by_net', None) or {}).get(net_id, ()):
                if getattr(p, 'pad_type', '') == 'np_thru_hole':
                    continue
                pr = max(p.size_x or 0.0, p.size_y or 0.0, getattr(p, 'drill', 0.0) or 0.0) * 0.5 + 0.1
                if abs(p.global_x - ex) <= pr and abs(p.global_y - ey) <= pr and math.hypot(p.global_x - ex, p.global_y - ey) <= pr:
                    plys = (list(config.layers) if pad_is_plated_through(p)
                            else expand_pad_layers(list(getattr(p, 'layers', None) or ()), config.layers))
                    for lyr in plys:
                        if lyr in layer_idx:
                            resolved.add(layer_idx[lyr])
        if not resolved and ek in ('via', 'pad', 'pth', None):
            resolved.update(range(len(config.layers)))
        return sorted(resolved)

    for link in links:
        (ax, ay, al, _ak), (bx, by, bl, _bk) = link
        las = _resolve_ep_layers(ax, ay, al, _ak)
        lbs = _resolve_ep_layers(bx, by, bl, _bk)
        if not las or not lbs:
            print(f"    forced link endpoint layer not in the routing stack "
                  f"({al} / {bl}) -- link unroutable here")
            uncommit_dropped_result(pcb_data, merged)
            return {'failed': True, 'iterations': 0}
        gax, gay = coord.to_grid(ax, ay)
        gbx, gby = coord.to_grid(bx, by)
        al_disp = al if al is not None else '*'
        bl_disp = bl if bl is not None else '*'
        print(f"    forced oracle link: ({ax:.3f},{ay:.3f})[{al_disp}] <-> "
              f"({bx:.3f},{by:.3f})[{bl_disp}]")
        result = route_net_with_obstacles(
            pcb_data, net_id, config, obstacles,
            attraction_path=attraction_path,
            sources_override=[(gax, gay, li, ax, ay) for li in las],
            targets_override=[(gbx, gby, li, bx, by) for li in lbs])
        if not result or result.get('failed'):
            if merged and merged.get('new_segments'):
                print(f"    ({len(merged['new_segments'])} segment(s) from "
                      f"earlier forced link(s) discarded with this failure; "
                      f"a retry re-routes every link)")
            # ...and so is their #189 unblock copper, already in pcb_data.
            uncommit_dropped_result(pcb_data, merged)
            return result if result else {'failed': True, 'iterations': 0}
        if not (result.get('new_segments') or result.get('new_vias')):
            print(f"    forced link claimed success with ZERO copper -- "
                  f"refused (#572 false-weld fingerprint)")
            uncommit_dropped_result(pcb_data, merged)
            result['failed'] = True
            return result
        if merged is None:
            merged = result
        else:
            merged['new_segments'].extend(result.get('new_segments') or [])
            merged['new_vias'].extend(result.get('new_vias') or [])
            merged['iterations'] = (merged.get('iterations', 0)
                                    + result.get('iterations', 0))
            if result.get('path'):
                merged['path'] = (merged.get('path') or []) + result['path']
    return merged


def _per_net_via_config(config: GridRouteConfig, pcb_data, net_id: int) -> GridRouteConfig:
    """#530 decision 4: the config this net is searched and emitted with --
    its own via geometry (config.net_via_sizes) and the obstacle map's
    via-legality rung for that geometry (obstacle_cache.rung_for_net). The
    run config is returned untouched for a net at the run's via."""
    sizes = getattr(config, 'net_via_sizes', None)
    if not sizes or net_id not in sizes:
        return config
    try:
        from obstacle_cache import rung_for_net
        d, h = sizes[net_id]
        return replace(config, via_size=float(d), via_drill=float(h),
                       via_rung=rung_for_net(config, pcb_data, net_id),
                       run_via=(getattr(config, 'run_via', None)
                                or (config.via_size, config.via_drill)))
    except Exception:                                          # noqa: BLE001
        return config


from contextlib import contextmanager as _bga_cm


@_bga_cm
def _bga_ball_column_exempt(obstacles, net_id: int):
    """Exempt `net_id` from its own bare BGA ball via-column soft penalties."""
    fn = getattr(obstacles, 'set_bga_ball_exempt_net', None)
    if fn is None or not getattr(obstacles, 'has_bga_ball_columns', lambda: False)():
        yield
        return
    prev = fn(int(net_id))
    try:
        yield
    finally:
        fn(prev)


def route_net_with_obstacles(pcb_data: PCBData, net_id: int, config: GridRouteConfig,
                              obstacles: GridObstacleMap, *args, **kwargs) -> Optional[dict]:
    """Route a single net on `obstacles`; see `_route_net_with_obstacles_impl`.

    Net-filtered keep-outs binding this net are stamped for the
    duration of the route and removed afterwards (`net_keepouts.stamp`)."""
    from net_keepouts import stamp as _nk_stamp
    from si_enforce import mounting_hole_keepout_stamp as _mh_stamp
    with _nk_stamp(obstacles, pcb_data, (net_id,), config):
        with _mh_stamp(obstacles, pcb_data, net_id, config):
            with _bga_ball_column_exempt(obstacles, net_id):
                return _route_net_with_obstacles_impl(pcb_data, net_id, config, obstacles,
                                                      *args, **kwargs)


def _route_net_with_obstacles_impl(pcb_data: PCBData, net_id: int, config: GridRouteConfig,
                              obstacles: GridObstacleMap,
                              attraction_path: Optional[List[Tuple[int, int, int]]] = None,
                              reverse_direction: bool = False,
                              bounds: Optional[Tuple[int, int, int, int]] = None,
                              sources_override: Optional[List[Tuple]] = None,
                              targets_override: Optional[List[Tuple]] = None, _thermal_retry: bool = False) -> Optional[dict]:
    """Route a single net using pre-built obstacles (for incremental routing).

    Args:
        pcb_data: PCB data
        net_id: Net ID to route
        config: Routing configuration
        obstacles: Pre-built obstacle map
        attraction_path: Optional path to attract to (for bus routing).
                        List of (gx, gy, layer) tuples from a previously routed neighbor.
        reverse_direction: If True, swap sources and targets (route from targets to sources).
                          Used for bus routing when the clique was formed by targets.
        bounds: Optional (gmin_x, gmin_y, gmax_x, gmax_y) grid-cell window the route
                must stay inside (the scoped net_rescue window, #396). When set,
                endpoints outside it are dropped (a long trunk segment pulled into a
                small window contributes a free end OUTSIDE the window bounds, and
                routing to it drags the A* through the un-modelled exterior), and the
                source/target overrides below are never stamped outside it -- so the
                window fence stays SOLID instead of being punched at the exempt cell.
        sources_override/targets_override: When BOTH are given, use them as the
                route's two sides instead of deriving them (get_net_endpoints
                row shape). The scoped rescue passes an anchor split here: the
                window crop severs copper, and the standard largest-two-groups
                derivation then aims at two fragments of the same trunk while
                the rescued island is dropped entirely.
    """
    # #530 decision 4: this net's own via geometry + legality rung.
    config = _per_net_via_config(config, pcb_data, net_id)
    # Find endpoints (segments or pads)
    if sources_override is not None and targets_override is not None:
        sources, targets, error = list(sources_override), list(targets_override), None
    else:
        sources, targets, error = get_net_endpoints(pcb_data, net_id, config)
    if error:
        print(f"  {error}")
        return None

    if not sources or not targets:
        print(f"  No valid source/target endpoints found")
        return None

    # Swap source/target for bus routing from clustered targets
    if reverse_direction:
        sources, targets = targets, sources

    # #479 (kbic65): a PAD endpoint whose own grid cell is hard-blocked -- a
    # neighboring footprint's stabilizer-NPTH keep-out reaching over the pad
    # centre -- can never take the first step, though free routable cells
    # exist ON the pad's own copper outside the keep-out (the human route
    # lands there). Seed those free on-pad cells as extra endpoint cells: the
    # route terminates on pad copper (a real connection, credited by
    # endpoint-in-pad / mid-span / KiCad alike) without laying copper through
    # the keep-out band. No-op when the endpoint cell is free.
    sources = _augment_blocked_pad_terminals(sources, pcb_data, net_id,
                                             config, obstacles)
    targets = _augment_blocked_pad_terminals(targets, pcb_data, net_id,
                                             config, obstacles)

    # Clamp endpoints to the scoped window: nothing outside the fence may be a
    # source/target, so the A* is never pulled past the fence into un-modelled space.
    if bounds is not None:
        bgx0, bgy0, bgx1, bgy1 = bounds
        sources = [s for s in sources if bgx0 <= s[0] <= bgx1 and bgy0 <= s[1] <= bgy1]
        targets = [t for t in targets if bgx0 <= t[0] <= bgx1 and bgy0 <= t[1] <= bgy1]
        if not sources or not targets:
            return None

    coord = GridCoord(config.grid_step)

    # #544: 2-pad fill anchors -- offer the far side's proven fill regions as
    # extra near-side terminal rows so a pour-covered partner doesn't force a
    # full-span route (the deriver above is fill-blind). Added BEFORE the
    # exemption/allowed/source-target marking so anchors flow through every
    # downstream consumer as ordinary endpoint rows; the start/end-original
    # lookup then welds to the anchor's own fill float (sub-cell bridge).
    # Scoped rescue keeps its exact override split untouched.
    if sources_override is None:
        _pl_src, _pl_tgt = _pour_launch_pair_anchors(
            pcb_data, net_id, sources, targets, config.layers, coord,
            config, bounds)
        if _pl_src or _pl_tgt:
            print(f"  POUR-LAUNCH pair anchors: +{len(_pl_src)} source, "
                  f"+{len(_pl_tgt)} target fill cells")
            sources = sources + _pl_src
            targets = targets + _pl_tgt

    # Endpoint stub-proximity exemption (soft-knobs C5): a target that sits
    # beside ANOTHER net's stub paid full stub cost on the final approach
    # cells; exempt a one-track disk around each endpoint, mirroring the
    # diff-pair caller. Cleared per net in prepare/restore_obstacles_inplace.
    _exempt_r = coord.to_grid_dist(config.track_width + config.clearance)
    obstacles.set_endpoint_exempt(
        [(s0[0], s0[1]) for s0 in sources] + [(t0[0], t0[1]) for t0 in targets],
        _exempt_r)
    layer_names = config.layers

    sources_grid = [(s[0], s[1], s[2]) for s in sources]
    targets_grid = [(t[0], t[1], t[2]) for t in targets]

    # Get stub free ends for proximity zone checking (where routing actually starts/ends)
    free_end_sources, free_end_targets, _ = get_net_endpoints(pcb_data, net_id, config, use_stub_free_ends=True)
    if free_end_sources:
        prox_check_sources = [(s[0], s[1], s[2]) for s in free_end_sources]
    else:
        prox_check_sources = sources_grid
    if free_end_targets:
        prox_check_targets = [(t[0], t[1], t[2]) for t in free_end_targets]
    else:
        prox_check_targets = targets_grid

    # Add source and target positions as allowed cells to override BGA zone blocking
    # This only affects BGA zone blocking, not regular obstacle blocking (tracks, stubs, pads)
    # When a window `bounds` is given, never exempt a cell in/beyond the fence: the
    # allowed/source-target overrides are the only thing that can breach the fence, so
    # keeping them strictly inside the window keeps the fence solid (#396).
    def _exempt_ok(gx, gy):
        return bounds is None or (bounds[0] <= gx <= bounds[2] and bounds[1] <= gy <= bounds[3])
    allow_radius = 10
    # The exemption block is a rectangle and `bounds` is a rectangle, so CLIP the
    # ranges once per terminal instead of testing every cell. Same cells in the
    # same order -- the predicate was a pure bounds test, so intersecting the
    # ranges admits exactly the set it admitted -- but it removes one Python call
    # per cell. Measured on rp2350: 510,339,830 _exempt_ok calls, 48.6 s, against
    # 723 s for the whole route; the 21x21 block per terminal is what makes it
    # the largest per-cell cost left after the underpad work (#786).
    for gx, gy, _ in sources_grid + targets_grid:
        if bounds is None:
            lo_x, hi_x = gx - allow_radius, gx + allow_radius
            lo_y, hi_y = gy - allow_radius, gy + allow_radius
        else:
            lo_x = gx - allow_radius
            if lo_x < bounds[0]:
                lo_x = bounds[0]
            hi_x = gx + allow_radius
            if hi_x > bounds[2]:
                hi_x = bounds[2]
            lo_y = gy - allow_radius
            if lo_y < bounds[1]:
                lo_y = bounds[1]
            hi_y = gy + allow_radius
            if hi_y > bounds[3]:
                hi_y = bounds[3]
        # #800: ONE crossing for the whole clipped block. The ranges above are
        # already the exact cell set the per-cell loop admitted, and
        # add_allowed_rect is inclusive of both bounds and no-ops on an
        # inverted range -- so a terminal clipped wholly outside `bounds`
        # still adds nothing. 509,109,266 crossings per route on rp2350 became
        # one per terminal.
        obstacles.add_allowed_rect(lo_x, lo_y, hi_x, hi_y)

    # Mark exact source/target cells so routing can start/end there even if blocked by
    # adjacent track expansion (but NOT blocked by BGA zones - use allowed_cells for that)
    # NOTE: Must pass layer to only allow override on the specific layer of the endpoint
    for gx, gy, layer in sources_grid + targets_grid:
        if _exempt_ok(gx, gy):
            obstacles.add_source_target_cell(gx, gy, layer)

    # Calculate vertical attraction parameters
    attraction_radius_grid = coord.to_grid_dist(config.vertical_attraction_radius) if config.vertical_attraction_radius > 0 else 0
    attraction_bonus = config.cell_cost(config.vertical_attraction_cost) if config.vertical_attraction_cost > 0 else 0

    # Check which proximity zones the stub free ends are in for precise heuristic estimate
    src_in_stub = any(obstacles.get_stub_proximity_cost(gx, gy) > 0 for gx, gy, _ in prox_check_sources)
    src_in_bga = any(obstacles.is_in_bga_proximity(gx, gy) for gx, gy, _ in prox_check_sources)
    tgt_in_stub = any(obstacles.get_stub_proximity_cost(gx, gy) > 0 for gx, gy, _ in prox_check_targets)
    tgt_in_bga = any(obstacles.is_in_bga_proximity(gx, gy) for gx, gy, _ in prox_check_targets)
    prox_h_cost = config.get_proximity_heuristic_for_zones(src_in_stub, src_in_bga, tgt_in_stub, tgt_in_bga)
    if config.verbose:
        zones = []
        if src_in_stub: zones.append("src:stub")
        if src_in_bga: zones.append("src:bga")
        if tgt_in_stub: zones.append("tgt:stub")
        if tgt_in_bga: zones.append("tgt:bga")
        print(f"  proximity_heuristic_cost={prox_h_cost} zones=[{', '.join(zones) if zones else 'none'}]")

    # Calculate bus attraction parameters
    bus_attraction_radius_grid = coord.to_grid_dist(config.bus_attraction_radius) if config.bus_attraction_radius > 0 else 0
    bus_attraction_bonus = config.scaled_cell_units(config.bus_attraction_bonus) if config.bus_attraction_bonus > 0 else 0

    # Cross-layer fraction of the bus attraction bonus (#296 R9 phase B):
    # keeps a planned corridor guiding a member across via transitions.
    # Experimental default 35% when bus routing is on; override with
    # KICAD_BUS_XLAYER_PCT (0 = legacy same-layer-only attraction).
    bus_xlayer_pct = 0
    # #589 owner attraction: plan corridors change layers (~1 via/net in a
    # negotiated plan), so cross-layer pull must arm for plan-attracted
    # nets too, not only bus members.
    if bus_attraction_bonus > 0 and (getattr(config, 'bus_enabled', False)
                                     or env_knobs.GLOBAL_PLAN.get('attract')):
        try:
            bus_xlayer_pct = env_knobs.BUS_XLAYER_PCT
        except ValueError:
            bus_xlayer_pct = 35

    router, _lane_ctor_ok = _create_grid_router(
        config, net_id, attraction_path=attraction_path,
        via_cost=config.via_cost_units(), h_weight=config.heuristic_weight,
        turn_cost=config.turn_cost_units(), via_proximity_cost=config.via_proximity_cost_int(),
        vertical_attraction_radius=attraction_radius_grid,
        vertical_attraction_bonus=attraction_bonus,
        layer_costs=_effective_layer_costs(pcb_data, config, net_id),
        proximity_heuristic_cost=prox_h_cost,
        layer_direction_preferences=config.get_layer_direction_preferences(),
        direction_preference_cost=config.effective_direction_preference_cost(),
        attraction_radius=bus_attraction_radius_grid,
        attraction_bonus=bus_attraction_bonus,
        attraction_cross_layer_pct=bus_xlayer_pct,
        attraction_potential=env_knobs.GLOBAL_PLAN.get('attract_potential', 0))
    _configure_pro_router_features(router, config, pcb_data=pcb_data, net_id=net_id)

    # Set attraction / lane path for bus routing (if provided)
    if attraction_path:
        from bus_corridor import apply_router_lane_or_attraction
        apply_router_lane_or_attraction(
            router, config, net_id, attraction_path,
            verbose=config.verbose, lane_terms_configured=_lane_ctor_ok)

    # Per-layer fractional track margins (#156): the net's extra half-width --
    # power override OR impedance layer width -- over what the obstacle stamps
    # reserved, exact (no ceil, no +1; the swept capsule covers diagonals).
    track_margin = config.track_margins_for_net(net_id)

    # Determine direction order (always deterministic)
    start_backwards = config.direction_order in ("backwards", "backward")

    # Set up forward/backward based on direction preference
    if start_backwards:
        forward_sources, forward_targets = targets_grid, sources_grid
        direction_labels = ("backward", "forward")
    else:
        forward_sources, forward_targets = sources_grid, targets_grid
        direction_labels = ("forward", "backward")

    # Use probe routing helper
    # For bus routing with reverse_direction, use single-direction mode to ensure
    # routes start from the clustered endpoints (where attraction can guide them)
    use_single_direction = reverse_direction
    if config.verbose:
        print(f"    GridRouter sources: {forward_sources[:3]}{'...' if len(forward_sources) > 3 else ''}")
        print(f"    GridRouter targets: {forward_targets[:3]}{'...' if len(forward_targets) > 3 else ''}")
        if use_single_direction:
            print(f"    Bus routing: single-direction mode (start from clustered endpoints)")
    (path, total_iterations, forward_blocked, backward_blocked, reversed_path,
     fwd_iters, bwd_iters, necked_down, uniform_width, unblock_vias,
     unblock_segments) = _route_with_via_unblock(
        router, obstacles, config, forward_sources, forward_targets, track_margin,
        pcb_data, net_id, print_prefix="", direction_labels=direction_labels,
        single_direction=use_single_direction,
        has_attraction=bool(attraction_path)
    )

    # Adjust reversed_path based on start direction
    if start_backwards and path is not None:
        reversed_path = not reversed_path

    if path is None:
        dir_msg = "single direction" if use_single_direction else "both directions"
        _diag(f"No route found after {total_iterations} iterations ({dir_msg})")
        return {
            'failed': True,
            'iterations': total_iterations,
            'blocked_cells_forward': forward_blocked,
            'blocked_cells_backward': backward_blocked,
            'iterations_forward': fwd_iters,
            'iterations_backward': bwd_iters,
        }

    _diag(f"Route found in {total_iterations} iterations, path length: {len(path)}")

    # Collect and print stats if enabled
    if config.collect_stats:
        # Re-run with stats collection on the same direction that succeeded
        # Use the actual source/target that worked
        if reversed_path:
            stats_sources, stats_targets = forward_targets, forward_sources
        else:
            stats_sources, stats_targets = forward_sources, forward_targets
        _stats_base, _stats_kw = _dynamic_iterations(config)
        _, _, stats = router.route_multi(
            obstacles, stats_sources, stats_targets, _stats_base, track_margin=track_margin,
            collinear_vias=env_knobs.COLLINEAR_VIAS, **_stats_kw)
        print_route_stats(stats)

    if reversed_path:
        sources, targets = targets, sources

    path_start = path[0]
    path_end = path[-1]

    start_original = None
    for s in sources:
        if s[0] == path_start[0] and s[1] == path_start[1] and s[2] == path_start[2]:
            start_original = (s[3], s[4], layer_names[s[2]])
            break

    end_original = None
    for t in targets:
        if t[0] == path_end[0] and t[1] == path_end[1] and t[2] == path_end[2]:
            end_original = (t[3], t[4], layer_names[t[2]])
            break

    # Get through-hole pad positions for this net (layer transitions without via)
    through_hole_positions = get_same_net_through_hole_positions(pcb_data, net_id, config)
    # ...and the net's blind/micro vias, which carry a layer change only
    # between layers they span.
    partial_spans = same_net_partial_via_spans(pcb_data, net_id, config)

    # Simplify path by removing collinear intermediate points
    path = simplify_path(path)
    path_start = path[0]
    path_end = path[-1]

    new_segments = []
    new_vias = []

    pts = [coord.to_float(p[0], p[1]) for p in path]
    snap_start, start_knee = False, None
    snap_end, end_knee = False, None
    if not getattr(config, 'plan_probe', False):
        snap_start, start_knee = _snap_terminal_octolinear_entry(
            path, 0, 1, start_original, pts, pcb_data, net_id, config, layer_names)
        snap_end, end_knee = _snap_terminal_octolinear_entry(
            path, len(path) - 1, len(path) - 2, end_original, pts, pcb_data, net_id, config, layer_names)

    if start_original:
        orig_x, orig_y, orig_layer = start_original
        if snap_start and start_knee is not None:
            new_segments.append(Segment(
                start_x=orig_x, start_y=orig_y,
                end_x=start_knee[0], end_y=start_knee[1],
                width=config.get_net_track_width(net_id, orig_layer),
                layer=orig_layer,
                net_id=net_id
            ))
        elif not snap_start:
            first_grid_x, first_grid_y = pts[0]
            if abs(orig_x - first_grid_x) > 0.001 or abs(orig_y - first_grid_y) > 0.001:
                new_segments.append(Segment(
                    start_x=orig_x, start_y=orig_y,
                    end_x=first_grid_x, end_y=first_grid_y,
                    width=config.get_net_track_width(net_id, orig_layer),
                    layer=orig_layer,
                    net_id=net_id
                ))

    for i in range(len(path) - 1):
        gx1, gy1, layer1 = path[i]
        gx2, gy2, layer2 = path[i + 1]

        x1, y1 = pts[i]
        x2, y2 = pts[i + 1]

        if layer1 != layer2:
            # Check if layer change is at an existing through-hole pad
            # If so, skip creating a via - the pad provides the layer transition
            if ((gx1, gy1) not in through_hole_positions
                    and not {layer_names[layer1], layer_names[layer2]}
                    <= partial_spans.get((gx1, gy1), frozenset())):
                vx, vy = coord.to_float(gx1, gy1)
                _vsz, _vdr = _emit_via_size(pcb_data, gx1, gy1, config,
                                            net_id=net_id, x=vx, y=vy)
                via = Via(
                    x=vx, y=vy,
                    size=_vsz,
                    drill=_vdr,
                    layers=["F.Cu", "B.Cu"],  # Always through-hole
                    net_id=net_id
                )
                new_vias.append(via)
        else:
            if (x1, y1) != (x2, y2):
                layer_name = layer_names[layer1]
                seg = Segment(
                    start_x=x1, start_y=y1,
                    end_x=x2, end_y=y2,
                    width=config.get_net_track_width(net_id, layer_name),
                    layer=layer_name,
                    net_id=net_id
                )
                new_segments.append(seg)

    if end_original:
        orig_x, orig_y, orig_layer = end_original
        if snap_end and end_knee is not None:
            new_segments.append(Segment(
                start_x=end_knee[0], start_y=end_knee[1],
                end_x=orig_x, end_y=orig_y,
                width=config.get_net_track_width(net_id, orig_layer),
                layer=orig_layer,
                net_id=net_id
            ))
        elif not snap_end:
            last_grid_x, last_grid_y = pts[-1]
            if abs(orig_x - last_grid_x) > 0.001 or abs(orig_y - last_grid_y) > 0.001:
                new_segments.append(Segment(
                    start_x=last_grid_x, start_y=last_grid_y,
                    end_x=orig_x, end_y=orig_y,
                    width=config.get_net_track_width(net_id, orig_layer),
                    layer=orig_layer,
                    net_id=net_id
                ))

    # Both endpoints are pads: a neck-down necks the start side too.
    new_segments = _assign_wide_route_widths(
        new_segments, config, net_id, obstacles, coord, layer_names,
        track_margin, necked_down, uniform_width, neck_start=True)

    # Neck any terminal-connection segment that grazes a foreign pad (#157): the
    # endpoint stub is laid geometrically with the endpoint region obstacle-exempt,
    # so a full-width terminal can sit sub-clearance to a neighbouring foreign pad.
    # The returned `hard` list is the terminal-bridge SHORT gate (ux pf8/pf9):
    # terminal copper whose centreline overlaps a foreign track/via even at the
    # fab floor is a shipped short no neck can fix -- fail the route instead,
    # so callers (rescue rungs, reroutes, rip ladders) fall to their next
    # option. Clearance-only grazes stay in the neck regime.
    term_pts = [pts[0], pts[-1], coord.to_float(path[0][0], path[0][1]), coord.to_float(path[-1][0], path[-1][1])]
    if start_original:
        term_pts.append((start_original[0], start_original[1]))
    if end_original:
        term_pts.append((end_original[0], end_original[1]))
    if start_knee is not None:
        term_pts.append(start_knee)
    if end_knee is not None:
        term_pts.append(end_knee)
    _necked157, _hard157 = _neck_terminal_grazes(new_segments, term_pts,
                                                 pcb_data, net_id, config)
    # #589: a plan probe's result is a hint, never shipped copper -- its
    # terminals legitimately overlap future nets' stubs (the probe map
    # excluded them), so the short gate must not veto the prediction.
    if _hard157 and not config.plan_probe:
        _why, _ships = _hard_terminal_why(_hard157[0])
        print(f"  {YELLOW}{_why} -- rejecting the route rather than shipping "
              f"{_ships}{RESET}")
        # The rejected route's #189 unblock copper goes with it: it is already
        # in pcb_data (#803) and no result will carry it, so the net's next
        # route landed on it as the pad's own via, which the file never gets
        # (found reviewing #1273).
        _uncommit_unblock_copper(pcb_data, unblock_vias, unblock_segments)
        return {
            'failed': True,
            'iterations': total_iterations,
            'blocked_cells_forward': [],
            'blocked_cells_backward': [],
            'iterations_forward': fwd_iters,
            'iterations_backward': bwd_iters,
        }

    # Same-net drill hole-to-hole gate (#468 doctrine, writer-gap findings
    # 2026-09-01): the A* prices no spacing between the path own vias or
    # against the net committed barrels (same-net copper is deliberately
    # not an obstacle; the hole-to-hole floor is net-blind). Reject like the
    # #157 short gate above so callers fall to their next option. Plan
    # probes are hints, never shipped copper (#589) -- exempt.
    if not config.plan_probe:
        _h2h_se = _same_net_via_drill_pairs(
            new_vias, [_bv for _bv in pcb_data.vias if _bv.net_id == net_id],
            config)
        if _h2h_se:
            _bv, _bo, _bd, _bneed = _h2h_se[0]
            print(f"  {YELLOW}same-net via pair would violate drill "
                  f"hole-to-hole: ({_bv.x:.2f},{_bv.y:.2f}) {_bd:.3f}mm from "
                  f"({_bo.x:.2f},{_bo.y:.2f}), need {_bneed:.3f}mm -- "
                  f"rejecting the route rather than shipping it{RESET}")
            _uncommit_unblock_copper(pcb_data, unblock_vias, unblock_segments)
            return {
                'failed': True,
                'iterations': total_iterations,
                'blocked_cells_forward': [],
                'blocked_cells_backward': [],
                'iterations_forward': fwd_iters,
                'iterations_backward': bwd_iters,
            }

    # Fab-floor via dropped inside a boxed source/target pad to unblock this route
    # (issue #189); connects the inner-layer path end to the pad by copper overlap.
    new_vias = list(new_vias) + unblock_vias
    # #535 off-pad escape rung: the pad->via stub ships with its via.
    new_segments = list(new_segments) + unblock_segments

    # GitHub #40: prevent a signal route's vias or inner-layer tracks from
    # starving or isolating a foreign inner-layer thermal-relieved PTH pad
    # (e.g. U45.49 or FH21.1). Inert when no inner thermal PTH pads exist or
    # when the route touches no inner poured layer / via.
    if (not _thermal_retry
            and not config.plan_probe
            and os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') != '0'
            and (new_vias or any(getattr(sg, 'layer', None) not in ('F.Cu', 'B.Cu') for sg in new_segments))):
        from plane_fragility import (
            find_starved_foreign_thermals_by_route as _se_find_st,
            hard_block_thermal_pad_collars as _se_hb_collars,
            thermal_geom_frozen as _se_tgf,
        )
        # Evaluate both original and detour against the EXACT same baseline
        # pcb_data (with this attempt's unblock copper uncommitted; Codex H7/M6).
        _had_unblock = bool(unblock_vias or unblock_segments)
        _has_uv_sizes = hasattr(pcb_data, '_unblock_via_sizes')
        _orig_uv_sizes = (
            dict(pcb_data._unblock_via_sizes)
            if _has_uv_sizes and getattr(pcb_data, '_unblock_via_sizes', None) is not None
            else None
        )
        if _had_unblock:
            _uncommit_unblock_copper(pcb_data, unblock_vias, unblock_segments)
            # Prune original unblock_vias' size registrations so an accepted detour
            # never retains discarded via-size entries (Codex M6; restored on reject).
            _uv_map = getattr(pcb_data, '_unblock_via_sizes', None)
            if isinstance(_uv_map, dict) and unblock_vias:
                for _uv in unblock_vias:
                    _uv_map.pop(coord.to_grid(_uv.x, _uv.y), None)
        _base_v_len = len(pcb_data.vias)
        _base_s_len = len(pcb_data.segments)
        _accepted_detour = False
        try:
            with _se_tgf(pcb_data):
                _se_end = _se_find_st(pcb_data, new_segments, new_vias, {net_id}, check_isolated_islands=True)
                if _se_end:
                    def _se_dmg(el):
                        return (
                            sum(1 for e in el if e.get('after_spokes', 0) == 0),
                            len(el),
                            sum(max(0, e.get('before_spokes', 0) - e.get('after_spokes', 0)) for e in el),
                        )
                    _orig_rank = _se_dmg(_se_end)
                    _lmap_se = {lyr: idx for idx, lyr in enumerate(config.layers)}
                    _d_obs = obstacles.clone_fresh()
                    # Preserve BGA ball column net exemption on detour clone (Codex M7)
                    if (getattr(_d_obs, 'set_bga_ball_exempt_net', None) is not None
                            and getattr(_d_obs, 'has_bga_ball_columns', lambda: False)()):
                        _d_obs.set_bga_ball_exempt_net(int(net_id))
                    _eff_w_se = max((float(sg.width or 0.0) for sg in new_segments), default=float(config.track_width))
                    _se_hb_collars(_d_obs, _se_end, _lmap_se, coord, config, _eff_w_se)
                    # If an offending via used a free-via override, clear free vias
                    # on the detour clone and restore legitimate own-net free vias
                    # outside the newly blocked collars (Codex M7).
                    if (hasattr(_d_obs, 'is_free_via') and hasattr(_d_obs, 'clear_free_vias')
                            and any(_d_obs.is_free_via(*coord.to_grid(v.x, v.y)) for v in new_vias)):
                        _d_obs.clear_free_vias()
                        if hasattr(_d_obs, 'add_free_via') and hasattr(_d_obs, 'is_via_blocked'):
                            from kicad_parser import pad_is_plated_through as _se_is_pth
                            for _op in (pcb_data.pads_by_net.get(net_id) or ()):
                                if _se_is_pth(_op):
                                    _ogx, _ogy = coord.to_grid(_op.global_x, _op.global_y)
                                    if not _d_obs.is_via_blocked(_ogx, _ogy):
                                        _d_obs.add_free_via(_ogx, _ogy)
                            for _ov in (pcb_data.vias or ()):
                                if _ov.net_id == net_id:
                                    _ogx, _ogy = coord.to_grid(_ov.x, _ov.y)
                                    if not _d_obs.is_via_blocked(_ogx, _ogy):
                                        _d_obs.add_free_via(_ogx, _ogy)
                    _det = _route_net_with_obstacles_impl(
                        pcb_data, net_id, config, _d_obs,
                        attraction_path=attraction_path,
                        reverse_direction=reverse_direction,
                        bounds=bounds,
                        sources_override=sources_override,
                        targets_override=targets_override,
                        _thermal_retry=True,
                    )
                    # Capture and temporarily uncommit any detour unblock copper
                    # so _det is scored against the exact same baseline pcb_data.
                    _det_extra_v = list(pcb_data.vias[_base_v_len:])
                    _det_extra_s = list(pcb_data.segments[_base_s_len:])
                    if _det_extra_v or _det_extra_s:
                        _uncommit_unblock_copper(pcb_data, _det_extra_v, _det_extra_s)
                    if _det and not _det.get('failed'):
                        _det_end = _se_find_st(
                            pcb_data, _det.get('new_segments') or (), _det.get('new_vias') or (),
                            {net_id}, check_isolated_islands=True,
                        )
                        if _se_dmg(_det_end) < _orig_rank:
                            if _det_extra_v:
                                pcb_data.vias.extend(_det_extra_v)
                            if _det_extra_s:
                                pcb_data.segments.extend(_det_extra_s)
                            if _det_extra_v or _det_extra_s:
                                pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
                            _det['iterations'] = total_iterations + int(_det.get('iterations', 0) or 0)
                            _accepted_detour = True
                            return _det
        finally:
            if not _accepted_detour:
                # Roll back any stray detour copper (e.g. if an exception occurred)
                _stray_v = list(pcb_data.vias[_base_v_len:])
                _stray_s = list(pcb_data.segments[_base_s_len:])
                if _stray_v or _stray_s:
                    _uncommit_unblock_copper(pcb_data, _stray_v, _stray_s)
                if _had_unblock:
                    if unblock_vias:
                        pcb_data.vias.extend(unblock_vias)
                    if unblock_segments:
                        pcb_data.segments.extend(unblock_segments)
                    pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
                if _has_uv_sizes:
                    pcb_data._unblock_via_sizes = _orig_uv_sizes
                elif hasattr(pcb_data, '_unblock_via_sizes'):
                    delattr(pcb_data, '_unblock_via_sizes')

    return {
        'new_segments': new_segments,
        'new_vias': new_vias,
        'iterations': total_iterations,
        'path_length': len(path),
        'path': path,
    }


# ---------------------------------------------------------------------------
# Guide corridor (waypoint) routing (issue #7)
# ---------------------------------------------------------------------------

def build_corridor_waypoints(pcb_data: PCBData, config: GridRouteConfig) -> List[Tuple[int, int]]:
    """Convert user-drawn guide polylines into ordered grid waypoint cells.

    By default the waypoints are just the endpoints of each drawn line segment
    (the polyline vertices); A* routes near-straight between them, hugging the
    drawn line. If guide_corridor_spacing > 0, long segments are subdivided so
    no two consecutive waypoints are farther apart than that spacing (useful to
    follow a curve more tightly). Returns [] when no guide paths are present.
    """
    if not getattr(config, 'guide_corridor_enabled', False) or not pcb_data.guide_paths:
        return []

    coord = GridCoord(config.grid_step)
    spacing_mm = getattr(config, 'guide_corridor_spacing', 0.0) or 0.0
    spacing = coord.to_grid_dist(spacing_mm) if spacing_mm > 0 else 0

    cells: List[Tuple[int, int]] = []
    for gp in pcb_data.guide_paths:
        pts = list(gp.points)
        if gp.is_closed and len(pts) >= 2:
            pts.append(pts[0])
        for (x1, y1), (x2, y2) in zip(pts, pts[1:]):
            g1 = coord.to_grid(x1, y1)
            g2 = coord.to_grid(x2, y2)
            cells.append(g1)
            # Optionally subdivide a long segment into intermediate waypoints.
            if spacing > 0:
                seg_len = max(abs(g2[0] - g1[0]), abs(g2[1] - g1[1]))
                n = seg_len // spacing
                for k in range(1, int(n) + 1):
                    t = (k * spacing) / seg_len if seg_len else 0
                    if t >= 1.0:
                        break
                    cells.append((round(g1[0] + t * (g2[0] - g1[0])),
                                  round(g1[1] + t * (g2[1] - g1[1]))))
        cells.append(coord.to_grid(*pts[-1]))  # final vertex of this chain

    # Drop consecutive duplicates
    out: List[Tuple[int, int]] = []
    for c in cells:
        if not out or out[-1] != c:
            out.append(c)
    return out


def _cell_margin_clear(obstacles, x, y, layer, margin):
    """True if (x, y) and every cell within `margin` (Chebyshev) is unblocked on layer."""
    if margin <= 0:
        return not obstacles.is_blocked(x, y, layer)
    for ox in range(-margin, margin + 1):
        for oy in range(-margin, margin + 1):
            if obstacles.is_blocked(x + ox, y + oy, layer):
                return False
    return True


def _nearest_free_cell(obstacles, gx, gy, num_layers, max_radius=80, margin=0):
    """BFS for the nearest (gx, gy) unblocked on at least one layer.

    When margin > 0, the cell only qualifies if every cell within `margin`
    (Chebyshev) is also unblocked on that layer, so a track centered there
    clears nearby obstacles instead of clipping them (grid quantization).
    Falls back to margin=0 if no clearer cell is found, so it never fails to
    return when something is free. Returns (gx, gy, layer) or None.
    """
    from collections import deque

    def clear_on_layer(x, y, layer):
        return _cell_margin_clear(obstacles, x, y, layer, margin)

    q = deque([(gx, gy)])
    seen = {(gx, gy)}
    fallback = None  # nearest cell free at margin=0, used if no margin-clear cell exists
    while q:
        x, y = q.popleft()
        for layer in range(num_layers):
            if not obstacles.is_blocked(x, y, layer):
                if fallback is None:
                    fallback = (x, y, layer)
                if clear_on_layer(x, y, layer):
                    return (x, y, layer)
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nx, ny = x + dx, y + dy
            if (nx, ny) not in seen and abs(nx - gx) + abs(ny - gy) <= max_radius:
                seen.add((nx, ny))
                q.append((nx, ny))
    return fallback


def _route_leg(router, obstacles, config, sources, targets, track_margin, pcb_data, net_id,
               has_attraction=False, neck_zone=None):
    """Route one leg (sources -> targets). Returns (path, iterations).

    The path is normalized to run from a source to a target (the bidirectional
    probe may return it reversed), so legs chain correctly end-to-start.
    """
    path, iters, _fb, _bb, reversed_path, _fi, _bi = _probe_route_with_frontier(
        router, obstacles, sources, targets, config,
        print_prefix="      ", track_margin=track_margin,
        pcb_data=pcb_data, current_net_id=net_id,
        has_attraction=has_attraction, neck_zone=neck_zone)
    if path is not None and reversed_path:
        path = path[::-1]
    return path, iters


def _point_segment_dist2(px, py, ax, ay, bx, by):
    """Squared distance from point (px,py) to segment (ax,ay)-(bx,by)."""
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return (px - ax) ** 2 + (py - ay) ** 2
    t = ((px - ax) * dx + (py - ay) * dy) / float(dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def assign_waypoints_to_mst_edges(waypoints, pad_grid, mst_edges):
    """Bucket corridor waypoints onto the MST edge each is nearest to (issue #7).

    Each MST segment then follows the contiguous run of waypoints "in its middle";
    a waypoint lands in exactly one bucket, so once a segment uses it the others
    need not care. Corridor order is preserved within each bucket.

    Args:
        waypoints: ordered list of (gx, gy) grid waypoints.
        pad_grid: list of (gx, gy) grid positions indexed by pad index.
        mst_edges: list of (idx_a, idx_b, dist) MST edges.

    Returns:
        dict mapping frozenset({idx_a, idx_b}) -> ordered list of (gx, gy).
    """
    buckets = {frozenset((ia, ib)): [] for ia, ib, _ in mst_edges}
    if not mst_edges:
        return buckets
    for (wx, wy) in waypoints:
        best_key, best_d = None, None
        for ia, ib, _ in mst_edges:
            ax, ay = pad_grid[ia]
            bx, by = pad_grid[ib]
            d = _point_segment_dist2(wx, wy, ax, ay, bx, by)
            if best_d is None or d < best_d:
                best_d, best_key = d, frozenset((ia, ib))
        buckets[best_key].append((wx, wy))
    return buckets


# Issue #180: a SHORT power-net connection (span <= this, ~max_search_radius) that
# can't fit the full power width is routed at the widest width that DOES fit --
# full -> /2 -> /4 -> ... -> fab floor -- instead of failing. This lets a power
# ball daisy-chain to an adjacent same-net ball with a thin escape, while long
# trunks keep the full power width (current capacity).
SHORT_POWER_EDGE_MM = 10.0


# A wide net entering a pad narrower than its class cannot keep its width for
# the last stretch: a 2 mm rail meets a 0.2 mm connector pin. Under
# ``--escalation off`` only that pad-entry stretch may neck; a rail that needs
# to be narrow for longer fails and is reported instead. The bound,
# PAD_ENTRY_NECK_MM, lives in routing_defaults (imported at the top), shared
# with the tap router (route_planes._bound_tap_neck).


def _path_length_mm(path, grid_step):
    """Copper length of an A* cell path in mm (layer changes add nothing)."""
    total = 0.0
    for a, b in zip(path, path[1:]):
        total += math.hypot(a[0] - b[0], a[1] - b[1]) * grid_step
    return total


def _neck_path_ok(path, grid_step):
    """Under ``--escalation off`` a necked edge may only be a pad-entry stretch:
    its routed LENGTH must stay within PAD_ENTRY_NECK_MM, not just the span
    between its endpoints (a short span can be routed as a long detour)."""
    from fab_tiers import may_narrow
    if may_narrow():
        return True
    return _path_length_mm(path, grid_step) <= PAD_ENTRY_NECK_MM + 1e-9


def _neckdown_allowed(config, span_mm=None):
    """May a wide (power or impedance) net's failed full-width edge retry
    narrower? The config knob is the caller's choice. ``--escalation off``
    (fab_tiers.may_narrow) confines necking to a pad-entry stretch of at most
    PAD_ENTRY_NECK_MM (``span_mm`` is the edge's source->target span; None
    means unknown, i.e. a trunk) -- this ladder was the one descent site that
    never asked, and cm5-io shipped 95 of 115 mm of a 1 mm rail at 0.15 mm
    under a policy that promised exact sizes."""
    from fab_tiers import may_narrow
    if not config.power_tap_neckdown:
        return False
    if may_narrow():
        return True
    return span_mm is not None and span_mm <= PAD_ENTRY_NECK_MM + 1e-9


def _impedance_neckdown_allowed():
    """#156 follow-up: may an impedance-width net neck down to the NOMINAL
    track width when its full-width route fails? Completion-first default:
    ALLOW (a nominal-width segment with slightly-off impedance beats a failed
    net). Set KICAD_IMPEDANCE_NECKDOWN=0 to forbid (strict impedance: the net
    fails instead of narrowing). Env-gated experiment -- flag promotion is
    tracked on #465."""
    return env_knobs.IMPEDANCE_NECKDOWN


def _track_margin_for_width(width, layer_width, grid_step):
    """Extra FRACTIONAL grid-cell margin the A* needs for a track of `width`
    over the map's reserved `layer_width` (#156): the exact extra half-width.
    Callers add the #268 stamp-shell quantization guard on top.

    Deliberately NOT lattice-snapped, unlike the single-ended margin
    (routing_config._snap_to_lattice_reach). The snap was tried here (#505) and
    reverted on evidence: this margin feeds the PLANE width-upgrade ladders in
    plane_region_connector / kicad_oracle, where `wide_route_clear` re-checks
    the widened route against the real geometry before accepting it -- so the
    margin is a search heuristic, not the correctness gate. Snapping raised it
    by up to +3 cells on wide straps and bought nothing: sechzig's plane repair
    graded IDENTICALLY (8 kicad / 6 check_drc / 9 connection_width) while
    losing trunk copper (2.0mm straps 9 -> 4, 1.6mm 8 -> 6, absorbed into
    0.8mm). Pure cost. The single-ended path has no such re-check, which is why
    the snap belongs there and not here."""
    extra_half = (width - layer_width) / 2
    return extra_half / grid_step if extra_half > 0 else 0.0


def _margin_at(track_margin, layer_idx):
    """Per-layer value of a track margin that may be a scalar (uniform) or a
    per-layer list (#156 impedance widths)."""
    if isinstance(track_margin, (list, tuple)):
        return track_margin[layer_idx] if 0 <= layer_idx < len(track_margin) else 0.0
    return float(track_margin)


def _power_width_ladder(net_width, layer_width):
    """Widths BELOW the full power width to try, descending: 0.75*net (when gap
    is meaningful), net/2, net/4, ... down to the fab floor (layer_width).
    The full width is tried first by the caller."""
    floor = layer_width
    out = []
    if net_width - floor >= 0.20:
        w75 = round(net_width * 0.75, 4)
        if w75 > floor + 0.05 and w75 < net_width - 0.05:
            out.append(w75)
    w = net_width / 2
    while w > floor + 1e-9:
        if not out or abs(w - out[-1]) > 0.02:
            out.append(w)
        w /= 2
    if net_width > floor + 1e-9:
        out.append(floor)
    return out


# _via_rung_retry REMOVED 2026-08-05: the mid-retry "Via rung retry" that
# re-searched a failing wide-net edge with a one-step-smaller via at floor
# width. Measured on a full set5 wave (ab_rip0805/new4 _replay.log): 459
# firings, ~2 wins (<~1% hit rate), with attempts concentrated on the slow
# tail boards (ecp5 236, sechzig 220) where each firing was an expensive
# doomed re-search. Terminal geometry escalation in batch_route (the
# post-rescue whole-net width+via ladder toward the fab floor) replaces it
# at the only point it ever paid: a net that would otherwise ship failed or
# open. The boxed-endpoint rung search below (_rung_search_pair /
# _register_rung_path_vias, #568/#189) is a DIFFERENT mechanism and stays.


def _register_rung_path_vias(pcb_data, obstacles, path, vs, dr, own_rung: int = 0):
    """#568: register the small (dia, drill) for the path's via cells where
    the FULL size is blocked -- those transitions exist only by rung-1
    legality, so emission must ship the small rung (#339 re-validates).
    Cells legal at full size are NOT registered (they ship the configured
    via; registering small there would shrink vias needlessly).

    "Full size" is the via the net ships, judged at ITS rung (#1226): for a
    net at its own #530 via that is `own_rung`, not rung 0 -- the run's via
    is smaller, so a cell legal for it but not for the net's own via was
    left unregistered and shipped full size after only a rung-1 check."""
    sizes = getattr(pcb_data, '_unblock_via_sizes', None)
    if sizes is None:
        sizes = pcb_data._unblock_via_sizes = {}
    for a, b in zip(path, path[1:]):
        if a[2] != b[2] and obstacles.is_via_blocked_rung(a[0], a[1], own_rung):
            sizes.setdefault((a[0], a[1]), (vs, dr))


def _rung_search_pair(config, pcb_data):
    """The (dia, drill) a via_rung=1 search would ship, or None when rust
    mode (KICAD_VIA_RUNG=2) is off or no smaller fab rung exists. Shared
    selection rule with the obstacle-cache dual stamping by construction.

    #1226: on a net's own-via clone (#530, `config.run_via` set) rung 1 is
    still the small rung of the RUN's via -- that is what the map stamped --
    so the pair is derived from the run's via, and a retry is offered only
    when it is smaller than the net's own. Deriving it from the net's via
    shipped, say, a 0.45 via that had been checked only at the 0.30 the map
    holds; and with no small slot at all (the run via is the smallest fab
    via) rung 1 is another net class's rung, not a smaller via."""
    from obstacle_cache import _small_via_pair
    run = getattr(config, 'run_via', None)
    if not run:
        return _small_via_pair(config, pcb_data)
    pair = _small_via_pair(replace(config, via_size=run[0], via_drill=run[1]),
                           pcb_data)
    if pair is None or pair[0] >= config.via_size - 1e-9:
        return None
    return pair


def _edge_span_mm(sources, targets, grid_step):
    """Min source->target span (mm): a cheap 'is this a short escape vs a trunk' proxy."""
    if len(sources) == 0 or len(targets) == 0:
        return float('inf')
    if len(sources) * len(targets) > 256:
        # Keep larger array on outer chunked axis (256 rows at a time -> <= 512 KB temp)
        a, b = (sources, targets) if len(sources) >= len(targets) else (targets, sources)
        ba = np.asarray([(p[0], p[1]) for p in b], dtype=np.float64)
        best_sq = float('inf')
        _BCHUNK = 256
        for _i in range(0, len(a), _BCHUNK):
            aa = np.asarray([(p[0], p[1]) for p in a[_i:_i + _BCHUNK]], dtype=np.float64)
            for _j in range(0, len(ba), _BCHUNK):
                bb = ba[_j:_j + _BCHUNK]
                dx = aa[:, 0:1] - bb[None, :, 0]
                dy = aa[:, 1:2] - bb[None, :, 1]
                cur = float(np.min(dx * dx + dy * dy))
                if cur < best_sq:
                    best_sq = cur
        return math.sqrt(best_sq) * grid_step
    best_sq = float('inf')
    for s in sources:
        sx, sy = float(s[0]), float(s[1])
        for t in targets:
            dx = sx - float(t[0])
            dy = sy - float(t[1])
            d2 = dx * dx + dy * dy
            if d2 < best_sq:
                best_sq = d2
    return math.sqrt(best_sq) * grid_step


def _place_shrunk_via_in_pad(pad_obj, obstacles, config, pcb_data, net_id,
                             coord, layer_names, same_net_inprogress_vias=None):
    """FAILURE-ONLY memo over the #189 in-pad via placement (2026-08-14
    profiling: 2,693 attempts x a windowed plane-map build each, ~95s --
    the same boxed pads re-fail across rescue rungs and rounds).

    Only None results are cached, which is monotone-safe: a geometric
    "no via fits" is pure in (pad, net, via geometry, copper epoch) -- rips
    that could un-fail it bump the epoch -- and the _via_unblock_failed set
    only ever ADDS Nones, so it cannot invalidate a cached failure.
    Successes are never cached (they carry mutable Via/Segment objects and
    the tap path's note_clearance_used side effect -- the exact two hazards
    that sank the full-result memo, reverted same day). Bails to the impl
    when phase-3 in-flight copper is pending: pending copper changes
    placement legality WITHOUT an epoch bump, so a failure under inflight
    state must not be trusted later."""
    from plane_pad_tap import (
        inflight_copper_dicts,
        _ITEM_MARGIN as _TAP_ITEM_MARGIN,
        _WINDOW_MARGIN as _TAP_WINDOW_MARGIN,
    )
    _iv, _isg = inflight_copper_dicts(pcb_data)
    _near_snv = False
    if same_net_inprogress_vias and pad_obj is not None:
        _esc_r = max(0.0, env_knobs.ESCAPE_STUB_RADIUS)
        _off_pad_half = (_esc_r + _TAP_WINDOW_MARGIN) if _esc_r > 0.0 else 0.0
        _in_pad_half = (
            max(getattr(pad_obj, 'size_x', 0.0), getattr(pad_obj, 'size_y', 0.0)) * 0.5
            + config.via_size + config.clearance + 2.0 * config.grid_step
        )
        _win_lim = max(_off_pad_half, _in_pad_half) + _TAP_ITEM_MARGIN + 1e-6
        _px0, _py0 = pad_obj.global_x, pad_obj.global_y
        for _v in same_net_inprogress_vias:
            if abs(_v.x - _px0) <= _win_lim and abs(_v.y - _py0) <= _win_lim:
                _near_snv = True
                break
    _inflight = bool(_iv) or bool(_isg) or _near_snv
    _memo = None
    if not _inflight:
        _memo = getattr(pcb_data, '_via_place_fail_memo', None)
        if _memo is None:
            _memo = pcb_data._via_place_fail_memo = set()
        _mkey = (net_id, pad_obj.component_ref, pad_obj.pad_number,
                 pad_obj.global_x, pad_obj.global_y,
                 getattr(pcb_data, '_copper_epoch', 0),
                 config.via_size, config.via_drill, config.clearance,
                 config.board_edge_clearance, config.same_net_pad_clearance,
                 tuple(layer_names))
        if _mkey in _memo:
            return None
    r = _place_shrunk_via_in_pad_impl(pad_obj, obstacles, config, pcb_data,
                                      net_id, coord, layer_names,
                                      same_net_inprogress_vias=same_net_inprogress_vias)
    if r is None and _memo is not None:
        _memo.add(_mkey)
    return r


def _place_shrunk_via_in_pad_impl(pad_obj, obstacles, config, pcb_data, net_id,
                                  coord, layer_names,
                                  same_net_inprogress_vias=None):
    """Issue #189: drop a DRC-legal fab-floor via INSIDE a boxed-in SMD pad so a
    stuck A* can reach the pad on an inner layer. Returns
    (Via, (gx, gy), pad_layer_idx, stub_segments) or None; stub_segments is
    [] for an in-pad via.

    Escalation rung (PR #535's idea): when no in-pad via fits -- or #581's
    same-net pad via clearance forbids via-in-pad entirely -- search
    KICAD_ESCAPE_STUB_RADIUS mm (default 1.0; 0 disables) around the pad for
    the first spot where a through-via is legal on every layer and inject a
    pad->via escape stub. Same tap machinery, nonzero search radius: the tap
    routes the pad->via trace at fine grid / capped clearance, and its via map
    honors #581 automatically (the off-pad via keeps the required distance
    from same-net pads while the TRACE may leave the pad).

    Uses the dedicated local via-obstacle map at EXACT clearance (the ae2069
    plane-tap machinery), NOT the big routing grid, which carries an extra search
    margin and over-blocks a via that is actually fab-legal. Escalates the via
    down the fab floors (deduped by diameter -- the dimension that decides the
    fit) so a tighter pad still gets the largest via that fits. Failures are
    memoised per (net, pad) on pcb_data so a genuinely-boxed pad pays the
    (windowed) board scan at most once per run instead of every reroute pass.
    """
    # SMD pads only: a through-hole pad already reaches every layer, so a stuck
    # route there is not a layer-access problem a via-in-pad would fix.
    if pad_obj is None or getattr(pad_obj, 'drill', 0):
        return None
    # #581: an active (> 0) same-net pad via clearance PREFERS the off-pad
    # escape-stub arm below -- it is tried first, so a pad with room beside it
    # gets a via there. The in-pad arm is kept as the LAST rung rather than
    # deleted: a 0402 resistor-network pad (0.50 x 0.40mm) has no room for a
    # 0.5mm via beside it, and forbidding the in-pad arm outright left 14 nets
    # unrouted on tigard. "Keep vias out of pads where it can easily" is a
    # preference, not a prohibition -- the flag's job is to spend the easy
    # sites off-pad, not to refuse the hard ones.
    _prefer_off_pad = getattr(config, 'same_net_pad_clearance', -1.0) > 0
    _allow_in_pad = not _prefer_off_pad
    _escape_radius = max(0.0, env_knobs.ESCAPE_STUB_RADIUS)
    if not _allow_in_pad and _escape_radius <= 0:
        # #907 filed this as "no fallback by design". There IS a fallback --
        # the off-pad escape-stub rung below -- and this is the one
        # configuration that has none: the flag forbids the in-pad arm and
        # KICAD_ESCAPE_STUB_RADIUS=0 turns off the compliant replacement. Say
        # so; a bare `return None` here reads as "no site fits", which sends
        # the reader looking at geometry instead of at two settings.
        print("    (no via-in-pad rescue: --same-net-pad-clearance forbids "
              "the in-pad arm and KICAD_ESCAPE_STUB_RADIUS=0 disables the "
              "off-pad escape stub that replaces it)")
        return None
    if hasattr(pad_obj, 'layers') and '*.Cu' in pad_obj.layers:
        return None
    pad_layer = next((l for l in pad_obj.layers
                      if l.endswith('.Cu') and not l.startswith('*')), None)
    if pad_layer is None or pad_layer not in layer_names:
        return None

    cache = getattr(pcb_data, '_via_unblock_failed', None)
    if cache is None:
        cache = set()
        pcb_data._via_unblock_failed = cache
    key = (net_id, round(pad_obj.global_x, 3), round(pad_obj.global_y, 3))
    if key in cache:
        return None

    from plane_pad_tap import tap_pad_with_escalation, inflight_copper_dicts, _tap_spatial_index
    from list_nets import fab_floor_ladder, warn_fab_escalation

    # Board-edge floor for the in-pad via (#448): the old blanket
    # board_edge_clearance=0.0 let the via ring land closer to the milled
    # outline than even the pad's own copper (crkbd rJ1 VBUSR: ring 0.141mm
    # from the edge, sub-fab). Demand the normal edge clearance, RELAXED to
    # the pad's own copper-to-outline distance when the pad itself overhangs
    # the band -- the via then never adds edge exposure beyond what the
    # placed (edge-exempt) pad already establishes.
    _edge_eff = (config.board_edge_clearance if config.board_edge_clearance > 0
                 else config.clearance)
    try:
        from check_drc import (board_edge_geometry, _point_to_rings_distance,
                               _pad_perimeter_points)
        _rings, _, _ = board_edge_geometry(pcb_data.board_info)
        if _rings:
            _pad_edge_d = min(_point_to_rings_distance(px, py, _rings)
                              for px, py in _pad_perimeter_points(pad_obj))
            _edge_eff = min(_edge_eff, max(0.0, _pad_edge_d))
    except Exception:  # noqa: BLE001 -- fall back to the plain edge clearance
        pass
    # Copper stamped in the working obstacle map but not yet committed to
    # pcb_data (phase-3 tap rip-up windows) must block this via too, or it is
    # drilled straight through a pending foreign track (#310, snapdragon
    # ETH_ISOLATEB via on PCIE1_WAKE_N In2.Cu).
    inflight_vias, inflight_segments = inflight_copper_dicts(pcb_data)
    _has_transient_inflight = bool(inflight_vias or inflight_segments)
    # hw sweep 2026-08-31 finding 5: earlier tap edges of THIS net place vias that are not yet in
    # pcb_data (they live in route_multipoint_taps' all_vias) and not in any
    # inflight window -- so try_tap_pad's local via obstacle map never sees
    # them and can drop a #189 unblock via within hole-to-hole of one (the
    # VIN_PROT-family same-net drill spacing DRC: /~{ALERT} vias at (76.2,90.3)
    # and (75.915,90.3), 0.285mm apart vs 0.4mm needed). Thread them in as
    # extra_vias so the local map blocks cells within hole-to-hole of them.
    if same_net_inprogress_vias:
        _snv = [{'x': v.x, 'y': v.y, 'size': v.size,
                 'drill': getattr(v, 'drill', 0) or 0,
                 'layers': list(getattr(v, 'layers', ['F.Cu', 'B.Cu'])),
                 'net_id': v.net_id}
                for v in same_net_inprogress_vias]
        inflight_vias = list(inflight_vias or []) + _snv
    ncu = len([l for l in layer_names if l.endswith('.Cu')]) or 2
    # Forced last-resort via sizes, largest first: the configured via, then the
    # rungs the escalation policy allows (nominal floor, then any escalation
    # rung; nothing under --escalation off; raised to the board's own minimums
    # under board). The advanced rung is the more-costly small via 'auto'
    # escalates to (#237/#857).
    from fab_tiers import escalation_rungs, note_narrowing
    ladder = escalation_rungs(ncu, extra_floors=config.rule_floors(net_id))
    candidates = [(config.via_size, config.via_drill, False)]
    candidates += [(f['via_diameter'], f['via_drill'], i > 0)
                   for i, f in enumerate(ladder)]
    # Pure side-effect-free deduplication of rungs that collapse to the exact
    # same clamped via size on fine-pitch/BGA pads (mirrors clamp_via_to_pad
    # without calling note_narrowing during candidate filtering).
    _pad_cu_layers = len(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None) or ()) or ncu
    _pad_ladder = escalation_rungs(_pad_cu_layers, extra_floors=config.rule_floors(getattr(pad_obj, 'net_id', 0) or 0))
    _pad_min = min(pad_obj.size_x, pad_obj.size_y)

    def _pure_clamped_via(vs, vr):
        if vs <= _pad_min + 1e-9 or not _pad_ladder:
            return (round(vs, 3), round(vr, 3))
        for _fab in _pad_ladder:
            _fd = _fab['via_diameter']
            _fdr = _fab['via_drill']
            if _pad_min < _fd - 1e-9:
                continue
            _ns = round(_pad_min, 4)
            _nd = max(min(vr, _ns - (_fd - _fdr)), _fdr)
            return (round(_ns, 3), round(_nd, 3)) if _ns < vs - 1e-9 else (round(vs, 3), round(vr, 3))
        _fd_deep = _pad_ladder[-1]['via_diameter']
        _fdr_deep = _pad_ladder[-1]['via_drill']
        if _fd_deep < vs - 1e-9:
            return (round(_fd_deep, 3), round(_fdr_deep, 3))
        return (round(vs, 3), round(vr, 3))

    via_pairs, seen_dia, seen_eff, escalated_pair = [], set(), set(), set()
    for vd, dr, is_esc in candidates:
        vd, dr = round(vd, 3), round(dr, 3)
        if dr < vd <= config.via_size + 1e-9 and vd not in seen_dia:
            seen_dia.add(vd)
            eff_pair = _pure_clamped_via(vd, dr)
            if eff_pair in seen_eff:
                continue
            seen_eff.add(eff_pair)
            via_pairs.append((vd, dr))
            if is_esc:
                escalated_pair.add((vd, dr))
    # Rung order: in-pad (radius 0, unless #581 forbids it), then the off-pad
    # escape stub (PR #535) at KICAD_ESCAPE_STUB_RADIUS. The off-pad rung runs
    # the SAME fab ladder -- a tighter pocket may only fit the smaller via.
    # Order: off-pad first when the flag asks for it, in-pad last.
    _radii = ([_escape_radius] if _escape_radius > 0 else []) + \
             ([0.0] if _allow_in_pad else [])
    tap_res = None
    _used_radius = 0.0
    _attempted_cfgs = []
    _unblock_sidx = _tap_spatial_index(pcb_data)
    _unblock_local_cache = {}
    for _radius in _radii:
        _post_tap_rejected = False
        for vd, dr in via_pairs:
            # try_default=False: skip the default-parameter pass and go straight to
            # the fine (grid 0.05 / capped clearance) placement. Each pass builds via
            # + routing obstacle maps (the profiled bottleneck, ~0.5s each in Rust);
            # the default pass is redundant here -- fine uses min(grid)/min(clearance)
            # so it is strictly >= permissive, and a via-in-pad needs no via->pad
            # trace, so the fine pass never fails where the default would succeed.
            tap_res = tap_pad_with_escalation(
                pad_obj, pad_layer, net_id, pcb_data,
                replace(config, via_size=vd, via_drill=dr,
                        board_edge_clearance=_edge_eff),
                max_search_radius=_radius, via_size=vd, via_drill=dr,
                same_net_pad_clearance=config.same_net_pad_clearance,
                extra_vias=inflight_vias, extra_segments=inflight_segments,
                try_default=False, fine_for_all=True,
                distant_trace_radius=0.0, disable_reuse=True,
                _attempted_configs_out=_attempted_cfgs,
                _spatial_idx=_unblock_sidx, _local_cache=_unblock_local_cache, _cache_via_map=False)
            if tap_res.success and tap_res.via is not None:
                # mm-exact re-check at FULL clearance vs CURRENT copper (#339): the
                # tap's fine pass places at capped clearance, which approved a 0.45
                # via 39um short of a fellow-ripped net's fresh track (cynthion
                # MEZZANINE6 vs MEZZANINE5). A graze at this size falls through to
                # the next (smaller) ladder rung, whose tap may also relocate it.
                _tv = tap_res.via
                from si_enforce import via_violates_mounting_hole, segment_violates_mounting_hole
                if via_violates_mounting_hole(pcb_data, net_id, _tv['x'], _tv['y'], _tv['size'], config):
                    tap_res = None
                    _post_tap_rejected = True
                    continue
                _esc_mh_bad = False
                for _es in (getattr(tap_res, 'segments', None) or ()):
                    _sx1 = _es['start'][0] if isinstance(_es, dict) else _es.start_x
                    _sy1 = _es['start'][1] if isinstance(_es, dict) else _es.start_y
                    _sx2 = _es['end'][0] if isinstance(_es, dict) else _es.end_x
                    _sy2 = _es['end'][1] if isinstance(_es, dict) else _es.end_y
                    _sw = _es.get('width', config.track_width) if isinstance(_es, dict) else _es.width
                    _sl = _es.get('layer', pad_layer) if isinstance(_es, dict) else _es.layer
                    if segment_violates_mounting_hole(pcb_data, net_id, _sx1, _sy1, _sx2, _sy2, _sw, _sl, config):
                        _esc_mh_bad = True
                        break
                if _esc_mh_bad:
                    tap_res = None
                    _post_tap_rejected = True
                    continue
                if _unblock_via_refit(pcb_data, net_id, _tv['x'], _tv['y'],
                                      (_tv['size'], _tv['drill']), config) != (_tv['size'], _tv['drill']):
                    tap_res = None
                    _post_tap_rejected = True
                    continue
                if (vd, dr) in escalated_pair:
                    warn_fab_escalation(f"last-resort via for net {net_id} ({vd}/{dr}mm)")
                note_narrowing(net_id, 'via_diameter', config.via_size, vd,
                               'last-resort via-in-pad')
                _used_radius = _radius
                break
        if tap_res is not None and tap_res.success and tap_res.via is not None:
            break
        if _radius > 0.0 and not _prefer_off_pad and not _post_tap_rejected:
            break
    # "Keep vias out of pads where it can EASILY": when the off-pad rungs found
    # nothing, ask whether this flag's own keep-out is what sealed the pad. If
    # it is, the in-pad site is the only one there is, and refusing it turns a
    # via-in-pad into an unrouted net -- measured on tigard, where 14 nets went
    # unrouted on 0402 resistor-network pads (0.50 x 0.40mm) that have no room
    # for a 0.5mm via beside them. The probe is the same one the #907 seal
    # diagnosis uses: lift this flag's cells, ask if a site appears, put them
    # back. Only a pad the flag ALONE seals falls through; one sealed by real
    # copper keeps its honest failure.
    # #9: when config.same_net_pad_clearance > 0, treat it as a hard prohibition:
    # do NOT invoke snpc_seal_probe to lift same_net_pad_clearance=-1.0 and drop an in-pad via.
    if tap_res is None or not tap_res.success or tap_res.via is None:
        _is_bga_ball = False
        _fp_ref = getattr(pad_obj, 'component_ref', None)
        if _fp_ref:
            _fp_obj = (getattr(pcb_data, 'footprints', None) or {}).get(_fp_ref)
            if _fp_obj is not None:
                from bga_fanout.grid import detect_true_bga_pitch
                _is_bga_ball = detect_true_bga_pitch(_fp_obj) is not None
        # Don't memoise a failure caused (possibly) by TRANSIENT foreign
        # in-flight copper: once that window closes the pad may be genuinely
        # tappable. For genuine 2D BGA balls, same_net_inprogress_vias is NOT
        # transient foreign copper (so check _has_transient_inflight instead of
        # inflight_vias, avoiding silent suppression of _via_unblock_blame on
        # multi-ball power/signal nets). For non-BGA pads, keep the legacy gate
        # so QFN/resistor-network pads do not trigger unnecessary multipoint rips.
        # Separate failure-memo caching from blocker attribution: pending
        # same-net in-progress vias can be rolled back later, so NEVER memoise
        # a failure when ANY in-flight or pending same-net copper participated.
        if not (inflight_vias or inflight_segments):
            cache.add(key)
        _allow_blame = (not _has_transient_inflight) if _is_bga_ball else (not (inflight_vias or inflight_segments))
        if _allow_blame:
            # #331 item 3 (#189): name the committed copper that boxed this
            # pad. The A* frontier never reaches copper directly under the
            # pad (the ottercast SDC0_D3 In1 trace), so frontier attribution
            # blames adjacent bystanders while the decisive blocker stays
            # invisible. The rip-up ladder consumes this to rip the keystone.
            _blamers = set()
            if _is_bga_ball and (_attempted_cfgs or via_pairs):
                # For boxed 2D BGA balls, collect EVERY foreign COPPER track/via
                # intruding on the smallest actually-attempted via-in-pad rung at
                # pad center using that exact attempted rung's per-layer/pairwise/stack
                # clearance rules (never blaming non-copper layers or unattempted rungs).
                if _attempted_cfgs:
                    _att_cfg = min(_attempted_cfgs, key=lambda c: (c.via_size, c.clearance))
                    _min_vd, _min_dr = _att_cfg.via_size, _att_cfg.via_drill
                else:
                    _min_vd, _min_dr = min(via_pairs, key=lambda p: p[0])
                    _min_vd, _min_dr = _pure_clamped_via(_min_vd, _min_dr)
                    _att_cfg = replace(config, via_size=_min_vd, via_drill=_min_dr,
                                       board_edge_clearance=_edge_eff)
                _vr = _min_vd / 2.0
                _hr = _min_dr / 2.0
                _px, _py = pad_obj.global_x, pad_obj.global_y
                _h2h_b = float(getattr(_att_cfg, 'hole_to_hole_clearance', 0.0) or 0.0)
                _copper_set = set(
                    getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None)
                    or layer_names
                )
                for _s in (pcb_data.segments or ()):
                    _snid = _s.net_id
                    if _snid == 0 or _snid == net_id or _snid in _blamers:
                        continue
                    _slayer = getattr(_s, 'layer', None)
                    if _slayer not in _copper_set:
                        continue
                    _sw = (_s.width if getattr(_s, 'width', 0) > 0 else _att_cfg.track_width) / 2.0
                    _sclr = _att_cfg.pair_clearance(net_id, _snid, layer=_slayer, kind='layer')
                    _req = _vr + _sw + _sclr + 1e-6
                    if (max(_s.start_x, _s.end_x) + _req < _px
                            or min(_s.start_x, _s.end_x) - _req > _px
                            or max(_s.start_y, _s.end_y) + _req < _py
                            or min(_s.start_y, _s.end_y) - _req > _py):
                        continue
                    _dx = _s.end_x - _s.start_x
                    _dy = _s.end_y - _s.start_y
                    _l2 = _dx * _dx + _dy * _dy
                    if _l2 <= 0.0:
                        _d2 = (_px - _s.start_x) ** 2 + (_py - _s.start_y) ** 2
                    else:
                        _t = ((_px - _s.start_x) * _dx + (_py - _s.start_y) * _dy) / _l2
                        if _t < 0.0:
                            _t = 0.0
                        elif _t > 1.0:
                            _t = 1.0
                        _d2 = (_px - (_s.start_x + _t * _dx)) ** 2 + (_py - (_s.start_y + _t * _dy)) ** 2
                    if _d2 < _req * _req:
                        _blamers.add(_snid)
                for _v in (pcb_data.vias or ()):
                    _vnid = _v.net_id
                    if _vnid == 0 or _vnid == net_id or _vnid in _blamers:
                        continue
                    _vclr = _att_cfg.pair_clearance(net_id, _vnid, kind='stack')
                    _req_c = _vr + (getattr(_v, 'size', 0) or _att_cfg.via_size) / 2.0 + _vclr + 1e-6
                    _req_h = (_hr + (getattr(_v, 'drill', 0) or 0.0) / 2.0 + _h2h_b + 1e-6) if _h2h_b > 0 else 0.0
                    _req = max(_req_c, _req_h)
                    if abs(_v.x - _px) <= _req and abs(_v.y - _py) <= _req:
                        if (_v.x - _px) ** 2 + (_v.y - _py) ** 2 < _req * _req:
                            _blamers.add(_vnid)
            else:
                from plane_blocker_detection import find_via_position_blocker
                blocker = find_via_position_blocker(
                    pad_obj.global_x, pad_obj.global_y, pcb_data, config,
                    net_id, protected_net_ids={0}, quiet=True)
                if blocker is not None:
                    _blamers.add(blocker)
            if _blamers:
                blame = getattr(pcb_data, '_via_unblock_blame', None)
                if blame is None:
                    blame = {}
                    pcb_data._via_unblock_blame = blame
                blame.setdefault(net_id, set()).update(_blamers)
        return None
    v = tap_res.via
    via = Via(x=v['x'], y=v['y'], size=v['size'], drill=v['drill'],
              layers=v.get('layers', ['F.Cu', 'B.Cu']), net_id=net_id)
    vgx, vgy = coord.to_grid(v['x'], v['y'])
    # Record this cell's DRC-legal shrunk via size so route conversion emits THAT
    # size (not the full config.via_size) if the path later changes layer here
    # through the registered free via. The free via is what lets the boxed pad
    # connect; a full via at the cell grazes a neighbouring foreign pad (only the
    # shrunk via fits) -- issue #212, glasgow_revC Z5 via vs RN4.6.
    # #589 probe hygiene: plan probes route on a throwaway map and emit no
    # copper, but this registry lives on pcb_data and steers the REAL run's
    # via emission -- seq probes place ~10x more unblock vias than blind
    # ones and the leak measurably changed routing (oc null-control 37 vs
    # 33 with the plan off). Probes keep the unblock via for their own
    # path; they just must not leave a persistent size registration.
    if not getattr(config, 'plan_probe', False):
        sizes = getattr(pcb_data, '_unblock_via_sizes', None)
        if sizes is None:
            sizes = {}
            pcb_data._unblock_via_sizes = sizes
        sizes[(vgx, vgy)] = (v['size'], v['drill'])
    # Off-pad rung: the tap's pad->via trace is the escape stub -- it ships
    # with the via (both kept or both dropped by the caller's used-via check).
    stub_segments = []
    if _used_radius > 0:
        for sd in (tap_res.segments or []):
            stub_segments.append(Segment(
                start_x=sd['start'][0], start_y=sd['start'][1],
                end_x=sd['end'][0], end_y=sd['end'][1],
                width=sd['width'], layer=sd['layer'], net_id=net_id))
    return via, (vgx, vgy), layer_names.index(pad_layer), stub_segments


def _pad_via_conflict_cells(pcb_data, pad, config, coord, layer_names):
    """Frontier-style blocked cells ON the foreign copper that vetoes a
    fab-floor via in `pad` (#424 rip-integrated terminal access).

    The placement validator computes exactly which copper conflicts with the
    via ring -- micron-accurate -- then throws the identity away and returns
    None. Emit synthetic (gx, gy, layer) cells on that copper so the EXISTING
    tap rip-up attribution names and rips the hugging net; the retry re-runs
    the pad-via rung, where placement then succeeds in the freed space. The
    frontier report can't provide this: in a saturated pocket the search dies
    against the first wall, not the copper touching the pad."""
    from list_nets import fab_floor_min
    li_of = {l: i for i, l in enumerate(layer_names)}
    ncu = (len(pcb_data.board_info.copper_layers)
           if pcb_data.board_info.copper_layers else len(layer_names))
    try:
        vmin = fab_floor_min(ncu)['via_diameter']
    except Exception:
        vmin = config.via_size
    need = vmin / 2.0 + config.clearance
    px, py = pad.global_x, pad.global_y
    cells = []
    pnid = pad.net_id
    for s in pcb_data.segments:
        if s.net_id == pnid:
            continue
        li = li_of.get(s.layer)
        if li is None:
            continue
        lim = need + (s.width or 0.0) * 0.5
        sx1, sy1, sx2, sy2 = s.start_x, s.start_y, s.end_x, s.end_y
        if ((sx1 < px - lim and sx2 < px - lim)
                or (sx1 > px + lim and sx2 > px + lim)
                or (sy1 < py - lim and sy2 < py - lim)
                or (sy1 > py + lim and sy2 > py + lim)):
            continue
        dx, dy = sx2 - sx1, sy2 - sy1
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 <= 0 else max(0.0, min(1.0, ((px - sx1) * dx
                                                   + (py - sy1) * dy) / L2))
        cx, cy = sx1 + dx * t, sy1 + dy * t
        if math.hypot(px - cx, py - cy) < lim:
            g = coord.to_grid(cx, cy)
            cells.append((g[0], g[1], li))
    for v in pcb_data.vias:
        if v.net_id == pnid:
            continue
        lim = need + v.size * 0.5
        if abs(v.x - px) >= lim or abs(v.y - py) >= lim:
            continue
        if math.hypot(v.x - px, v.y - py) < lim:
            g = coord.to_grid(v.x, v.y)
            cells.extend((g[0], g[1], li) for li in range(len(layer_names)))
    return cells


def _net_pad_near(pcb_data, net_id, cells, coord):
    """The net's SMD pad that one of the grid `cells` sits inside (a boxed
    endpoint), or None. Tight in-pad test so a tap source on a mid-trace point
    (not a pad) returns None and never gets a spurious via.

    Scans EVERY endpoint cell, not just cells[0]: a boxed side often lists a
    stub tip first (ottercast Net-(C61-Pad1): tip at (114.3, 90.0), 0.1mm
    OUTSIDE the U6.20 pad), and the cells[0]-only lookup returned None there --
    so the #189 via-in-pad unblock silently never fired for a pad the
    placement machinery could in fact tap (a hand-routed 0.45/0.2 via-in-pad
    connects it trivially)."""
    pads = _net_pads_near(pcb_data, net_id, cells, coord)
    return pads[0] if pads else None


def _net_pads_near(pcb_data, net_id, cells, coord):
    """All of the net's SMD pads that some grid cell in `cells` sits inside,
    nearest-first. The via-in-pad second rung iterates these: the closest pad
    (e.g. a cap pad crowded by its neighbours) may refuse a via while another
    endpoint pad of the same side (ottercast C69.1) accepts one."""
    if not cells:
        return []
    raw_pads = pcb_data.pads_by_net.get(net_id)
    if not raw_pads:
        return []
    smd_pads = [
        (p, p.global_x, p.global_y, p.size_x * 0.5 + 0.05, p.size_y * 0.5 + 0.05)
        for p in raw_pads if not getattr(p, 'drill', 0)
    ]
    if not smd_pads:
        return []
    step = coord.grid_step
    inv_step = 1.0 / step
    uniq_xy = {(c[0], c[1]) for c in cells}
    found = {}
    if len(uniq_xy) * len(smd_pads) <= 512:
        for gx, gy in uniq_xy:
            x = gx * step
            y = gy * step
            for p, px, py, hx, hy in smd_pads:
                dx = abs(px - x)
                if dx <= hx:
                    dy = abs(py - y)
                    if dy <= hy:
                        d = dx + dy
                        pid = id(p)
                        prev = found.get(pid)
                        if prev is None or d < prev[0]:
                            found[pid] = (d, p)
    else:
        import math as _m_npn
        for p, px, py, hx, hy in smd_pads:
            gx0 = _m_npn.ceil((px - hx) * inv_step - 1e-12)
            gx1 = _m_npn.floor((px + hx) * inv_step + 1e-12)
            gy0 = _m_npn.ceil((py - hy) * inv_step - 1e-12)
            gy1 = _m_npn.floor((py + hy) * inv_step + 1e-12)
            if gx0 > gx1 or gy0 > gy1:
                continue
            if (gx1 - gx0 + 1) * (gy1 - gy0 + 1) <= len(uniq_xy):
                best_d = None
                for gx in range(gx0, gx1 + 1):
                    dx = abs(px - gx * step)
                    if dx > hx:
                        continue
                    for gy in range(gy0, gy1 + 1):
                        if (gx, gy) in uniq_xy:
                            dy = abs(py - gy * step)
                            if dy <= hy:
                                d = dx + dy
                                if best_d is None or d < best_d:
                                    best_d = d
                if best_d is not None:
                    found[id(p)] = (best_d, p)
            else:
                best_d = None
                for gx, gy in uniq_xy:
                    dx = abs(px - gx * step)
                    if dx <= hx:
                        dy = abs(py - gy * step)
                        if dy <= hy:
                            d = dx + dy
                            if best_d is None or d < best_d:
                                best_d = d
                if best_d is not None:
                    found[id(p)] = (best_d, p)
    return [p for _d, p in sorted(found.values(),
                                  key=lambda t: (t[0], t[1].global_x, t[1].global_y,
                                                 str(t[1].pad_number)))]


# _SCOPE_OVERRIDES_NOTE. A source/target override is the one thing that lets
# the A* into a cell another net's copper blocks (an allowed cell only lifts a
# BGA zone), and the multipoint main loop and the tap loop route every edge of
# a net on ONE map. Overrides used to accumulate there: an earlier edge's
# endpoints, and its #189 unblock via -- overridden on EVERY layer, and still
# committed to the board after the edge failed -- stayed open for every later
# edge, which could then pass THROUGH them. Measured on esp_prog: /+3.3V's tap
# into U2.3 failed the short check, and the fallback retry reached the
# leftover unblock via on B.Cu through /RTS's clearance, changed layer there,
# and shipped a 0.3 mm approach 0.200 mm from /RTS -- an interior point of the
# retry, so neither the terminal neck nor the short check saw it. Each edge
# (each main-edge attempt) now clears the overrides before marking its own;
# an unblock via registered DURING the edge stays for that edge's retry.


def _register_unblock_via(obstacles, vgx, vgy, layer_names, via=None,
                          net_id=None, config=None, coord=None, rings=None):
    """Expose a placed via cell on every layer and let the router transit/place a
    free via there (so the retry A* can reach the pad through it).

    With ``via`` (and net_id/config/coord) it also holds the retry searches
    hole-to-hole off the via's drill: the via is in neither pcb_data nor
    any via map until its route commits, so nothing else keeps the retry's
    OWN layer-change vias away from it. mod_bme280 (set3): SJ1.1 is walled
    in by its own tied bridge, the in-pad unblock drops a 0.25/0.15 via at
    the pad corner, and the retry A* came up beside it with a 0.45/0.3 via
    0.18 mm away -- drills overlapping against a 0.25 hole-to-hole rule.
    The ring is the one a tap edge's in-progress via gets
    (inprogress_via_ring_cells: the via's own cell stays open, so the retry
    can still end there), stamped ref-counted into the via map and every
    populated rung, and appended to ``rings`` for
    _release_unblock_via_rings, which the caller runs on every exit."""
    obstacles.add_free_via(vgx, vgy)
    for li in range(len(layer_names)):
        obstacles.add_source_target_cell(vgx, vgy, li)
    obstacles.add_allowed_rect(vgx - 5, vgy - 5, vgx + 5, vgy + 5)   # #800
    if via is None or rings is None:
        return
    cells = inprogress_via_ring_cells(via, net_id, config, coord)
    if not cells:
        return
    arr = np.array(cells, dtype=np.int32)
    try:
        from obstacle_map import populated_via_rungs
        rungs = tuple(populated_via_rungs(obstacles))
    except ImportError:
        rungs = ()
    obstacles.add_blocked_vias_batch(arr)
    for r in rungs:
        obstacles.add_blocked_vias_rung_batch(r, arr)
    rings.append((arr, rungs))


def _release_unblock_via_rings(obstacles, rings) -> None:
    """Take the rings _register_unblock_via stamped back off `obstacles`,
    from exactly the rungs each was stamped into. A via the route keeps gets
    its lasting keep-out from its caller (a tap edge's in-progress ring, or
    the net's same-net ring once it is in pcb_data)."""
    while rings:
        arr, rungs = rings.pop()
        obstacles.remove_blocked_vias_batch(arr)
        for r in rungs:
            obstacles.remove_blocked_vias_rung_batch(r, arr)


def _route_with_via_unblock(router, obstacles, config, sources, targets, track_margin,
                            pcb_data, net_id, print_prefix="",
                            direction_labels=("forward", "backward"), single_direction=False,
                            waypoints=None, same_net_inprogress_vias=None,
                            has_attraction=False):
    """_route_main_connection plus a via-in-pad unblock (issue #189), generic over
    single-ended, multipoint-main and tap routes.

    If the route fails because an ENDPOINT pad is boxed in -- its probe frontier
    is exhausted BELOW the probe limit (the "stuck (N < 5000)" signal), meaning
    the A* walled itself in at that pad rather than running out of budget -- drop
    a DRC-legal fab-floor via INSIDE that pad so the SAME A* can reach it on an
    open inner layer, and retry. Returns _route_main_connection's 9-tuple plus a
    trailing list of the vias actually used (to append to the caller's output).
    """
    res = _route_main_connection(router, obstacles, config, sources, targets, track_margin,
                                 pcb_data, net_id, print_prefix, direction_labels,
                                 single_direction, waypoints,
                                 has_attraction=has_attraction)
    if res[0] is not None:
        return res + ([], [])
    layer_names = config.layers
    if len(layer_names) < 2:
        return res + ([], [])
    fwd_i, bwd_i = res[5], res[6]
    lim = config.max_probe_iterations
    coord = GridCoord(config.grid_step)

    # #568 rust mode: before COMMITTING copper (the #189 pre-placed in-pad
    # via), let the search itself try the small rung -- a boxed pad is often
    # boxed only at the configured via reserve, and a rung-1 via the A* places
    # where it wants beats a forced in-pad via (no free-via cost softness, no
    # windowed board scan, no IPC-4761 via-in-pad note). Capped at the probe
    # budget, same fail-fast rationale as the placement retry below.
    # Pre-placement remains the fallback for genuinely small-rung-boxed pads.
    # #1228: only when rung 1 itself holds copper. An empty rung 1 falls back
    # to rung 0 -- the search that just failed -- and a rung 1 holding only
    # in-progress via rings would let the search through every foreign
    # track. (get_stats()[7] sums EVERY rung, so a populated per-net rung
    # used to wave this through on an empty small rung.)
    try:
        _rung1_held = obstacles.rung_len(1) > 0
    except (AttributeError, TypeError):
        _rung1_held = obstacles.get_stats()[7] > 0
    if (((bwd_i and bwd_i < lim) or (fwd_i and fwd_i < lim))
            and _rung1_held):
        _rp = _rung_search_pair(config, pcb_data)
        if _rp is not None:
            _rcfg = replace(config, via_rung=1,
                            max_iterations=config.max_probe_iterations)
            _r1 = _route_main_connection(
                router, obstacles, _rcfg, sources, targets, track_margin,
                pcb_data, net_id, print_prefix, direction_labels,
                single_direction, waypoints,
                has_attraction=has_attraction)
            if _r1[0] is not None:
                print(f"{print_prefix}{GREEN}Boxed endpoint unblocked by "
                      f"rung-{_rp[0]}/{_rp[1]} via search (no pre-placed "
                      f"via){RESET}")
                # #589 probe hygiene: no persistent registration from plan
                # probes (see _place_shrunk_via_in_pad_impl).
                if not getattr(config, 'plan_probe', False):
                    _register_rung_path_vias(pcb_data, obstacles, _r1[0],
                                             _rp[0], _rp[1],
                                             own_rung=getattr(config, 'via_rung', 0))
                return _r1 + ([], [])

    # Each placed unblock via holds the retry searches hole-to-hole off its
    # drill (_register_unblock_via); the rings come off on every exit.
    rings = []
    try:
        _dbg = _unblock_debug()
        placed = []  # (via, vgx, vgy, pad_layer_idx)
        new_sources, new_targets = sources, targets
        # Map logical (fwd_i, bwd_i) back to attempt order (sources vs targets)
        # when direction_labels[0] != "forward" (backward-first calls swap lists).
        if direction_labels and direction_labels[0] != "forward":
            src_probe_i, tgt_probe_i = bwd_i, fwd_i
        else:
            src_probe_i, tgt_probe_i = fwd_i, bwd_i
        # probe from targets exhausted -> the TARGET pad is boxed
        if tgt_probe_i and tgt_probe_i < lim:
            pad = _net_pad_near(pcb_data, net_id, targets, coord)
            if _dbg:
                print(f"      UNBLOCK: bwd stuck ({bwd_i}<{lim}), target pad="
                      f"{pad.component_ref}.{pad.pad_number}" if pad else
                      f"      UNBLOCK: bwd stuck ({bwd_i}<{lim}), NO pad at targets")
            r = (_place_shrunk_via_in_pad(pad, obstacles, config, pcb_data, net_id, coord, layer_names,
                                          same_net_inprogress_vias=same_net_inprogress_vias)
                 if pad is not None else None)
            if _dbg and pad is not None:
                print(f"      UNBLOCK: placement {'OK ' + str(r[0]) if r else 'DECLINED'}")
            if r is not None:
                via, (vgx, vgy), pli, stub_segs = r
                _register_unblock_via(obstacles, vgx, vgy, layer_names, via,
                                      net_id, config, coord, rings)
                new_targets = list(targets) + [(vgx, vgy, li) for li in range(len(layer_names))]
                placed.append((via, vgx, vgy, pli, pad, stub_segs))
        # probe from sources exhausted -> the SOURCE pad is boxed
        if src_probe_i and src_probe_i < lim:
            pad = _net_pad_near(pcb_data, net_id, sources, coord)
            r = (_place_shrunk_via_in_pad(pad, obstacles, config, pcb_data, net_id, coord, layer_names,
                                          same_net_inprogress_vias=same_net_inprogress_vias)
                 if pad is not None else None)
            if r is not None:
                via, (vgx, vgy), pli, stub_segs = r
                _register_unblock_via(obstacles, vgx, vgy, layer_names, via,
                                      net_id, config, coord, rings)
                new_sources = list(sources) + [(vgx, vgy, li) for li in range(len(layer_names))]
                placed.append((via, vgx, vgy, pli, pad, stub_segs))
        if not placed:
            return res + ([], [])

        # Cap the retry's full A* at the same budget as the stuck threshold we trigger
        # on (max_probe_iterations): if dropping the via opened the pad, the inner
        # layer beside it is clear and the route is found within the probe budget;
        # if it isn't, grinding to the full max_iterations (1e6 at grid 0.05) just to
        # fail again is wasted -- fail fast and report the pad honestly.
        if _dbg:
            for (via, vgx, vgy, pli, pad, _ss) in placed:
                for li in range(len(layer_names)):
                    nb = sum(1 for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (dx or dy)
                             and obstacles.is_blocked(vgx + dx, vgy + dy, li))
                    print(f"      UNBLOCK map: via@({vgx},{vgy}) {layer_names[li]}: "
                          f"cell_blocked={obstacles.is_blocked(vgx, vgy, li)} neighbors_blocked={nb}/8")
        retry_config = replace(config, max_iterations=config.max_probe_iterations)
        res2 = _route_main_connection(router, obstacles, retry_config, new_sources, new_targets, track_margin,
                                      pcb_data, net_id, print_prefix, direction_labels,
                                      single_direction, waypoints, has_attraction=has_attraction)
        if res2[0] is None:
            # Second rung: the stuck side got its via but the retry still failed --
            # the OTHER side often needs layer access too. Its probe burns the full
            # budget wandering the walled outer layer ("forward=5000", not stuck),
            # so it never qualifies above; if it terminates on an SMD pad, via it
            # as well and retry once at a doubled budget. ottercast Net-(C61-Pad1):
            # the hand-routed fix is exactly a via in C69.1 AND U6.20 joined on an
            # inner layer -- one-ended unblock can never find that route.
            second = []
            if new_sources is sources:  # source side never got a via
                side_cells, is_source = sources, True
            elif new_targets is targets:  # target side never got a via
                side_cells, is_source = targets, False
            else:
                side_cells = None
            if side_cells is not None:
                for pad2 in _net_pads_near(pcb_data, net_id, side_cells, coord):
                    r2 = _place_shrunk_via_in_pad(pad2, obstacles, config, pcb_data,
                                                  net_id, coord, layer_names,
                                                  same_net_inprogress_vias=same_net_inprogress_vias)
                    if _dbg:
                        print(f"      UNBLOCK rung2: {'source' if is_source else 'target'} "
                              f"pad {pad2.component_ref}.{pad2.pad_number} -> "
                              f"{'OK' if r2 else 'DECLINED'}")
                    if r2 is None:
                        continue
                    via2, (vgx2, vgy2), pli2, stub_segs2 = r2
                    _register_unblock_via(obstacles, vgx2, vgy2, layer_names,
                                          via2, net_id, config, coord, rings)
                    ext = [(vgx2, vgy2, li) for li in range(len(layer_names))]
                    if is_source:
                        new_sources = list(side_cells) + ext
                    else:
                        new_targets = list(side_cells) + ext
                    placed.append((via2, vgx2, vgy2, pli2, pad2, stub_segs2))
                    second.append(via2)
                    break
            if second:
                retry_config = replace(config, max_iterations=2 * config.max_probe_iterations)
                res2 = _route_main_connection(router, obstacles, retry_config, new_sources, new_targets,
                                              track_margin, pcb_data, net_id, print_prefix,
                                              direction_labels, single_direction, waypoints,
                                              has_attraction=has_attraction)
        if res2[0] is None:
            # The via placed but didn't rescue the route. Memoise the pad as failed so
            # route_multipoint_taps' next rip-reroute pass doesn't redo the expensive
            # placement + retry for it -- without this the unblock is re-attempted
            # every pass for a pad it can't help (the cap above makes that more likely).
            cache = pcb_data._via_unblock_failed
            for (_v, _gx, _gy, _pli, pad, _ss) in placed:
                cache.add((net_id, round(pad.global_x, 3), round(pad.global_y, 3)))
            return res + ([], [])  # unblock didn't help; report the original failure
        # Keep only the vias the retry actually used: the new path must terminate on
        # the via cell at a NON-pad layer (it reached the pad through the via). Drop
        # any the route didn't need, so no floating copper is added.
        p2 = res2[0]
        ends = (p2[0], p2[-1])
        used, used_stub_segs, n_offpad = [], [], 0
        for (via, vgx, vgy, pli, pad, stub_segs) in placed:
            if any(e[0] == vgx and e[1] == vgy and (e[2] != pli or stub_segs)
                   for e in ends):
                used.append(via)
                used_stub_segs.extend(stub_segs)
                if stub_segs:
                    n_offpad += 1
        # #803: COMMIT the kept unblock copper to pcb_data now.
        #
        # _register_unblock_via is purely permissive (free-via + a source/target
        # override on every layer + an 11x11 allowed block) and the via was not in
        # pcb_data, because a multipoint tap result is deferred. Until that result
        # commits the barrel therefore blocks NOBODY. Measured on glasgow_revC at
        # the moment a phase-3 ripped net re-routes:
        #     in_pcb_data=0  via_blocked=True  cells=T,F,F,F   (only the PAD blocks)
        #     in_pcb_data=1  via_blocked=True  cells=T,T,T,T   (committed)
        # so a foreign track routes straight through it on an inner/back layer --
        # /RD over /~{ALERT}'s 0.30/0.15 via, 0.100mm centre-to-axis against 0.250mm
        # to touch, four contact violations.
        #
        # Commit rather than STAMP. A raw add_vias_list_as_obstacles stamp is not
        # net-aware: the obstacle map cannot tell the via's owner from a stranger,
        # so the stamp blocks the net that placed it (its own later MST edges), and
        # it double-counts when the caller's commit recomputes the net's cache --
        # measured, +10588 blocked_cells unaccounted and a broken net. #309's
        # in-progress rings say the same thing in their docstring: the rings are
        # per-route scaffolding because "the committed route's vias get their real
        # keep-outs from the net's recomputed obstacle cache". The cache IS the
        # net-aware channel -- prepare_obstacles_inplace lifts the owner's own
        # copper and leaves it for everyone else -- so put the via where the cache
        # will find it.
        #
        # Safe against double-add: add_route_to_pcb_data dedupes by id() (#195), so
        # the caller's later commit skips objects already present.
        if used and not getattr(config, 'plan_probe', False):
            # plan_probe: probes route on a throwaway map and must emit no copper
            # (the same rule the _unblock_via_sizes registry above obeys -- a leak
            # there measurably changed routing, oc null-control 37 vs 33).
            _have_v = {id(v) for v in pcb_data.vias}
            for _v in used:
                if id(_v) not in _have_v:
                    pcb_data.vias.append(_v)
            _have_s = {id(sg) for sg in pcb_data.segments}
            for _sg in used_stub_segs:
                if id(_sg) not in _have_s:
                    pcb_data.segments.append(_sg)
            pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
        if used:
            _off = (f" ({n_offpad} off-pad escape stub(s), #535)" if n_offpad else "")
            print(f"{print_prefix}{GREEN}Via-in-pad unblock: dropped {len(used)} fab-floor "
                  f"via(s) to reach a boxed endpoint{_off}{RESET}")
        return res2 + (used, used_stub_segs)
    finally:
        _release_unblock_via_rings(obstacles, rings)


def _uncommit_unblock_copper(pcb_data, vias, segments) -> None:
    """Take back the unblock copper _route_with_via_unblock committed to
    pcb_data (#803) for a route its caller then DISCARDS. By identity only:
    a plan probe committed nothing, and a look-alike is not this route's."""
    on_v = {id(v) for v in pcb_data.vias}
    on_s = {id(s) for s in pcb_data.segments}
    drop_v = {id(v) for v in vias or () if id(v) in on_v}
    drop_s = {id(s) for s in segments or () if id(s) in on_s}
    if not drop_v and not drop_s:
        return
    pcb_data.vias[:] = [v for v in pcb_data.vias if id(v) not in drop_v]
    pcb_data.segments[:] = [s for s in pcb_data.segments if id(s) not in drop_s]
    pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1


def uncommit_dropped_result(pcb_data, dropped, kept=None) -> None:
    """A caller DROPPING a routing result it never committed (a probe, a
    rejected retry, a result another one replaces) takes back the #189
    unblock copper the router committed for it ahead of time (#803). Left
    in pcb_data that copper is never written -- the writer reads results
    -- yet every later route of the net reads it as the net's own (found
    reviewing #1273).

    A never-committed result's only copper already in pcb_data is that
    unblock copper, EXCEPT what it shares with a committed result: a tap
    result carries its main route as a prefix. So a dropped tap result
    names the result kept in its place (``kept``), whose copper is spared;
    a result built fresh by route_net_with_obstacles needs none."""
    if not dropped:
        return
    spare = set()
    if kept:
        spare = ({id(v) for v in kept.get('new_vias') or ()}
                 | {id(s) for s in kept.get('new_segments') or ()})
    _uncommit_unblock_copper(
        pcb_data,
        [v for v in dropped.get('new_vias') or () if id(v) not in spare],
        [s for s in dropped.get('new_segments') or () if id(s) not in spare])


def _route_main_connection(router, obstacles, config, sources, targets, track_margin,
                           pcb_data, net_id, print_prefix="",
                           direction_labels=("forward", "backward"), single_direction=False,
                           waypoints=None, has_attraction=False):
    """Route sources->targets; wide routes that fail retry narrow (issue #72/#180).

    "Wide" covers POWER-configured nets (neck floor = the layer routing width)
    and, when KICAD_IMPEDANCE_NECKDOWN allows (default yes, #465),
    IMPEDANCE-width nets (neck floor = the nominal track width).

    Same return shape as _route_connection_at_margin plus a trailing
    (necked_down, uniform_width):
      - necked_down=True (long trunk): the wide route failed and it re-routed at the
        neck floor; the caller necks down the segments near the pad
        (_neck_width_for_net picks the floor per net class).
      - uniform_width=W (short edge, necked_down=False): a short wide edge routed
        at width W (full -> /2 -> ... -> neck floor); the caller sets EVERY segment
        to W so the trace -- and the obstacle map (which reads seg.width) and the
        written output -- is genuinely that width, not the configured width.
      - both None/False: full width, no rewidthing.
    """
    result = _route_connection_at_margin(
        router, obstacles, config, sources, targets, track_margin,
        pcb_data, net_id, print_prefix, direction_labels, single_direction, waypoints,
        has_attraction=has_attraction)
    # Two net classes may enter the neck-down ladder when the full-width route
    # fails (#156):
    #   - POWER-wide nets (configured wider than the layer's routing width):
    #     neck toward the LAYER width, exactly as before.
    #   - IMPEDANCE-width nets (layer width above the nominal track_width):
    #     neck toward the NOMINAL width -- completion over strict impedance;
    #     default ALLOW, forbid with KICAD_IMPEDANCE_NECKDOWN=0 (#465).
    # Gate on width comparisons, not margin>0 (#156 gives impedance nets a
    # nonzero track_margin too).
    net_w = config.get_net_track_width(net_id, config.layers[0])
    layer_w = config.get_track_width(config.layers[0])
    power_wide = net_w > layer_w + 1e-9
    imp_wide = (not power_wide and net_w > config.track_width + 1e-9
                and _impedance_neckdown_allowed())
    if result[0] is not None or not (power_wide or imp_wide):
        return result + (False, None)
    span_mm = _edge_span_mm(sources, targets, config.grid_step)
    if not _neckdown_allowed(config, span_mm):
        return result + (False, None)
    neck_floor = layer_w if power_wide else config.track_width

    _layer_floors = [_neck_width_for_net(config, net_id, _L) for _L in config.layers]

    def _per_layer_margins_for(w_cand):
        _out_m = []
        for _li, _lf in enumerate(_layer_floors):
            _eff_w = max(w_cand, _lf)
            _tm_w = config.track_margins_for_width(_eff_w)
            _out_m.append(_tm_w[_li] if isinstance(_tm_w, (list, tuple)) else _tm_w)
        return _out_m

    if span_mm <= SHORT_POWER_EDGE_MM:
        # Short edge: step the width down (respecting per-layer floors), widest-that-fits wins; segments use it.
        total_iters = result[1]
        for w in _power_width_ladder(net_w, neck_floor):
            tm = _per_layer_margins_for(w)
            r = _route_connection_at_margin(
                router, obstacles, config, sources, targets, tm,
                pcb_data, net_id, print_prefix, direction_labels, single_direction, waypoints,
                has_attraction=has_attraction)
            total_iters += r[1]
            if r[0] is not None and not _neck_path_ok(r[0], config.grid_step):
                # A 2 mm span routed as a 12 mm detour is a narrow trunk, not a
                # pad entry (cm5-io USBH1_VBUS 0.2 mm x 12.1 mm, USB30_DN half
                # width on In2 under --escalation off). Refuse it; the edge
                # fails honestly at the requested width.
                print(f"{print_prefix}{YELLOW}Neck-down at {w:.4f}mm rejected: path "
                      f"{_path_length_mm(r[0], config.grid_step):.1f}mm exceeds the "
                      f"{PAD_ENTRY_NECK_MM:g}mm pad-entry allowance{RESET}")
                continue
            if r[0] is not None:
                print(f"{print_prefix}{YELLOW}Wide {'power' if power_wide else 'impedance'} route blocked - routed short edge at "
                      f"{w:.4f}mm (down from {net_w:.4f}){RESET}")
                return (r[0], total_iters) + r[2:] + (False, w)
        # (The mid-retry _via_rung_retry that used to fire here was removed
        # 2026-08-05 -- see the note above _rung_search_pair.)
        return (result[0], total_iters) + result[2:] + (False, None)

    # Long trunk: for wide POWER nets, step down through intermediate widths
    # (_power_width_ladder) BEFORE collapsing to the narrow signal floor, so a
    # 0.7-1.0 mm rail claims a wide 0.5-0.75 mm corridor at birth instead of
    # threading a 0.2 mm hairline between signal tracks. _assign_wide_route_widths
    # still restores FULL net_w on every wide-clear piece and necks only to `w`.
    total_iters = result[1]
    if power_wide:
        # 1. Two-zone endpoint-only necked full-trunk attempt (#35 §1.1):
        #    ONLY runs after full-width failed, preserves neckdown_length == 0
        #    as disabled, passes explicit physical PAD anchors (never multipoint
        #    trunk cells), and returns necked_down=True so _assign_wide_route_widths
        #    validates & assigns exact per-segment widths inside the neck disk.
        _raw_nl = getattr(config, 'neckdown_length', 0.0)
        _neck_len_mm = 0.0 if _raw_nl is None else float(_raw_nl)
        _base_m = config.base_track_margins()
        _base_m_list = list(_base_m) if isinstance(_base_m, (list, tuple)) else [float(_base_m)]
        # Skip scalar neck_margin=0.0 when any layer has a positive base margin
        # (e.g. thicker inner/impedance layer floor), so search never runs narrower
        # than the minimum emitted copper width.
        if (_neck_len_mm > 0.0 and not any(m > 1e-9 for m in _base_m_list)
                and hasattr(router, 'set_neck_zone') and pcb_data is not None):
            from check_drc import point_to_pad_distance
            from kicad_parser import pad_is_plated_through
            from net_queries import expand_pad_layers
            _coord_nk = GridCoord(config.grid_step)
            _eps_all = list(sources) + list(targets)
            _pad_anchors = []
            _tol_mm = 1e-6
            for _pd in (pcb_data.pads_by_net.get(net_id, ()) or ()):
                _pgx, _pgy = _coord_nk.to_grid(_pd.global_x, _pd.global_y)
                _p_layers = list(getattr(_pd, 'layers', None) or ())
                _is_th = pad_is_plated_through(_pd)
                _cu_layers = set(config.layers) if _is_th else set(expand_pad_layers(_p_layers, list(config.layers)))
                for _ex, _ey, _el in _eps_all:
                    if not (0 <= _el < len(config.layers) and config.layers[_el] in _cu_layers):
                        continue
                    if point_to_pad_distance(_ex * config.grid_step, _ey * config.grid_step, _pd) <= _tol_mm:
                        if (_pgx, _pgy) not in _pad_anchors:
                            _pad_anchors.append((_pgx, _pgy))
                        break
            if _pad_anchors:
                _neck_r = max(1, int(round(_neck_len_mm * _coord_nk.inv_step)))
                _nz = _route_connection_at_margin(
                    router, obstacles, config, sources, targets, track_margin,
                    pcb_data, net_id, print_prefix, direction_labels, single_direction,
                    waypoints, has_attraction=has_attraction,
                    neck_zone=(0.0, _neck_r, _pad_anchors))
                total_iters += _nz[1]
                if _nz[0] is not None:
                    print(f"{print_prefix}{YELLOW}Wide power route blocked at pad - routed full-width "
                          f"trunk with {_neck_len_mm:.1f}mm endpoint neck zone{RESET}")
                    return (_nz[0], total_iters) + _nz[2:] + (True, None)

        # 2. Stepped intermediate power width ladder (clamped per layer floor).
        # During fine-grid rescue, skip intermediate width steps to avoid burning
        # 5M-7M iterations per failed rescue rung (_assign_wide_route_widths still
        # restores full width on every wide-clear segment of the floor retry).
        _mid_widths = ([] if _FINE_GRID_RESCUE_SEARCH.get() else
                       [w for w in _power_width_ladder(net_w, neck_floor)
                        if w > neck_floor + 0.04])
        for w in _mid_widths:
            r = _route_connection_at_margin(
                router, obstacles, config, sources, targets, _per_layer_margins_for(w),
                pcb_data, net_id, print_prefix, direction_labels, single_direction,
                waypoints, has_attraction=has_attraction)
            total_iters += r[1]
            if r[0] is not None:
                print(f"{print_prefix}{YELLOW}Wide power route blocked - routed trunk at stepped "
                      f"{w:.4f}mm (down from {net_w:.4f}, full width restored where clear){RESET}")
                return (r[0], total_iters) + r[2:] + (False, w)

    # Fallback: single wide->narrow retry + endpoint neck-down.
    # Power necks to the LAYER width (base_track_margins: the impedance extra
    # on impedance runs, 0 on plain runs); an impedance net necks to the
    # NOMINAL width (its margins vs the stamps' reserve, usually all-zero).
    print(f"{print_prefix}{YELLOW}Wide route blocked - retrying at default track width (neck-down){RESET}")
    retry_margins = [
        (config.track_margins_for_width(_lf)[_li]
         if isinstance(config.track_margins_for_width(_lf), (list, tuple))
         else config.track_margins_for_width(_lf))
        for _li, _lf in enumerate(_layer_floors)
    ]
    retry = _route_connection_at_margin(
        router, obstacles, config, sources, targets, retry_margins,
        pcb_data, net_id, print_prefix, direction_labels, single_direction, waypoints,
        has_attraction=has_attraction)
    total_iters += retry[1]
    if retry[0] is None:
        # Keep the WIDE attempt's frontier for rip-up analysis: blockers found
        # by the narrow frontier only help a narrow route, but ripped nets
        # re-route at their own wide width and can fail entirely.
        return (result[0], total_iters) + result[2:] + (False, None)
    return (retry[0], total_iters) + retry[2:] + (True, None)


def _route_connection_at_margin(router, obstacles, config, sources, targets, track_margin,
                                pcb_data, net_id, print_prefix="",
                                direction_labels=("forward", "backward"), single_direction=False,
                                waypoints=None, has_attraction=False, neck_zone=None):
    """Route sources->targets, steering through the guide corridor (issue #7).

    A drop-in replacement for _probe_route_with_frontier with the SAME return
    shape. When a guide corridor is configured (config.corridor_waypoints) it
    routes sources -> waypoints -> targets as concatenated A* legs; otherwise it
    behaves exactly like _probe_route_with_frontier.

    The waypoints only steer the path BETWEEN the given sources and targets -
    endpoint/pad/MST selection is the caller's and is left untouched. It is
    strictly best-effort: a waypoint that can't be reached (or that would strand
    the target) is dropped, and if no waypoints can be followed it falls back to
    the direct sources->targets route. So a corridor can never make a connection
    fail that would otherwise route, and the worst it can do is be ignored.
    """
    def direct():
        return _probe_route_with_frontier(
            router, obstacles, sources, targets, config,
            print_prefix=print_prefix, direction_labels=direction_labels,
            track_margin=track_margin, pcb_data=pcb_data, current_net_id=net_id,
            single_direction=single_direction,
            has_attraction=has_attraction, neck_zone=neck_zone)

    # `waypoints` may be a per-segment bucket (multi-point MST edge); when not
    # given, fall back to the whole corridor (single-segment / 2-pad nets).
    if waypoints is None:
        waypoints = getattr(config, 'corridor_waypoints', None)
    # Bus routing (single_direction) has its own neighbor attraction; leave it be.
    if not waypoints or single_direction or not sources or not targets:
        return direct()

    # Legs use the SAME track_margin the direct route would - inflating it can make
    # a leg unroutable where a direct route succeeds, violating "a corridor never
    # makes a route worse than no corridor".
    num_layers = len(config.layers)
    net_track_width = config.get_net_track_width(net_id, config.layers[0])
    snap_margin = max(1, int(math.ceil((net_track_width / 2 + config.clearance) / config.grid_step)))

    # Orient waypoints to enter at the end nearest the sources.
    def d2(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2
    s0 = sources[0]
    wp = list(waypoints)
    if d2(s0, wp[0]) > d2(s0, wp[-1]):
        wp.reverse()

    # Drop waypoints sitting essentially on this segment's own endpoints. The user
    # usually draws the guide starting/ending at the pads, but a waypoint right next
    # to a pad is redundant (the route reaches the pad anyway) and, because the pad's
    # clearance halo blocks the current layer there, can force a needless via/detour.
    endpoint_cells = list(sources) + list(targets)
    skip_d = 2 * snap_margin
    wp = [(wx, wy) for (wx, wy) in wp
          if not any(abs(wx - c[0]) + abs(wy - c[1]) <= skip_d for c in endpoint_cells)]
    if not wp:
        return direct()

    def _waypoint_cells(wgx, wgy, prefer_layer):
        """Candidate target cell(s) for a waypoint.

        Each leg is an independent A* that can't see the via cost at a leg
        boundary, so switching layers between waypoints would leave spurious
        vias. Once the route is committed to a layer we therefore only steer to a
        waypoint that's clear on THAT layer; if it isn't, we skip the waypoint
        (return []) rather than change layers - the leg to the next waypoint still
        follows the corridor, and a leg only vias when it genuinely must. Before a
        layer is committed (e.g. a through-hole start spanning layers) we pick any
        clear layer, snapping to the nearest clear cell if the vertex isn't clear.
        """
        if prefer_layer is not None:
            if _cell_margin_clear(obstacles, wgx, wgy, prefer_layer, snap_margin):
                return [(wgx, wgy, prefer_layer)]
            return []
        free = [(wgx, wgy, L) for L in range(num_layers)
                if _cell_margin_clear(obstacles, wgx, wgy, L, snap_margin)]
        if free:
            return free
        nf = _nearest_free_cell(obstacles, wgx, wgy, num_layers, margin=snap_margin)
        return [nf] if nf is not None else []

    spine: List[Tuple[int, int, int]] = []
    total = 0
    current = list(sources)
    # checkpoints[i] = (len(spine), current_sources) after accepting i waypoints.
    checkpoints = [(0, list(sources))]

    def _extend(path):
        if spine and spine[-1] == path[0]:
            spine.extend(path[1:])
        else:
            spine.extend(path)

    for (wgx, wgy) in wp:
        # The committed layer is the one all current sources share (a single cell,
        # or e.g. tap points all on the same track layer); None until committed
        # (a through-hole start spans both). _waypoint_cells keeps the route on the
        # committed layer (skipping waypoints not clear there) to avoid boundary vias.
        cur_layers = set(c[2] for c in current)
        prefer_layer = next(iter(cur_layers)) if len(cur_layers) == 1 else None
        tgts = _waypoint_cells(wgx, wgy, prefer_layer)
        if not tgts:
            continue
        path, iters = _route_leg(router, obstacles, config, current, tgts,
                                 track_margin, pcb_data, net_id,
                                 has_attraction=has_attraction, neck_zone=neck_zone)
        total += iters
        if path is None:
            continue  # waypoint unreachable from here -> drop it
        _extend(path)
        current = [path[-1]]
        checkpoints.append((len(spine), current))

    if len(checkpoints) == 1:
        # No waypoints could be placed/followed -> behave exactly like no corridor.
        return direct()

    # Reach the targets, backing off trailing waypoints if the approach is stranded.
    while True:
        path, iters = _route_leg(router, obstacles, config, current, targets,
                                 track_margin, pcb_data, net_id,
                                 has_attraction=has_attraction, neck_zone=neck_zone)
        total += iters
        if path is not None:
            _extend(path)
            break
        if len(checkpoints) > 1:
            checkpoints.pop()
            trunc, current = checkpoints[-1]
            del spine[trunc:]
            continue
        # No waypoints could be followed to the target; use the authoritative
        # direct route (also returns blocking info the caller needs for rip-up).
        return direct()

    kept = len(checkpoints) - 1
    dropped = len(wp) - kept
    if dropped > 0:
        print(f"{print_prefix}Guide corridor: followed {kept}/{len(wp)} waypoints "
              f"(dropped {dropped} that would have blocked this segment)")
    elif kept > 0:
        print(f"{print_prefix}Guide corridor: following {kept} waypoint(s)")

    return (spine, total, [], [], False, total, 0)


def _pad_all_layer_reach(pcb_data: PCBData, pad_obj) -> bool:
    """True when the pad is reachable on EVERY routing layer: a through-hole
    pad ('*.Cu'), or an SMD pad with a same-net via whose barrel covers the
    pad center (a stub-layer-switch or via-in-pad escape via). Arriving at
    that cell on ANY layer lands the connection -- if the target set does
    not say so, a route ending on the via under the pad reads as a miss and
    the pad stays 'failed' with its own escape sitting right there."""
    if pad_obj is None or not hasattr(pad_obj, 'layers'):
        return False
    if '*.Cu' in pad_obj.layers:
        return True
    nid = getattr(pad_obj, 'net_id', None)
    if not nid:
        return False
    px, py = pad_obj.global_x, pad_obj.global_y
    for v in pcb_data.vias:
        if v.net_id == nid and \
                math.hypot(v.x - px, v.y - py) <= (v.size or 0) / 2 + 1e-3:
            return True
    return False


def _dense_fanout_refs(pcb_data: PCBData) -> set:
    """References of high-density fanned-out packages (BGA/QFN/QFP with a
    real ball/pin field). Computed once per board and cached on pcb_data --
    package classification walks every footprint's pads."""
    refs = getattr(pcb_data, '_dense_fanout_refs', None)
    if refs is None:
        from kicad_parser import detect_package_type
        refs = {ref for ref, fp in pcb_data.footprints.items()
                if len(fp.pads) >= 16
                and detect_package_type(fp) in ('BGA', 'QFN', 'QFP')}
        pcb_data._dense_fanout_refs = refs
    return refs


def _track_forbidden_layers(config, layer_names):
    """Indices into layer_names of the layers `config` forbids track on (a
    negative layer cost: outside --layers, or a per-net power override). The
    route stands on such a layer only at a via or a through-hole pad."""
    routable = set(config.routable_layers())
    return frozenset(i for i, name in enumerate(layer_names)
                     if name in config.layers and name not in routable)


def _pour_launch_region_cells(pcb_data, net_id, pad_info, pad_components,
                              layer_names, coord, island_cells, config):
    """#544/#562 POUR-LAUNCH ladder v3: per-REGION fill launch cells.

    Every pad-covered fill REGION of this net's zones contributes laddered
    launch cells keyed to the component its covered pads belong to. The
    fill-aware grouping (check_net_connectivity) already unioned those pads
    with their region, so the keying is exact -- no majority vote, no
    cross-region credit: attaching to a region unions you with THAT
    region's component only, and the MST plans the region's own join edge.

    Regions covering NO terminal follow the zone's own island policy:
    under island_removal_mode 0 (KiCad's default, remove isolated) they
    are phantom copper -- never a node, never attach surface. Modes 1/2
    keep them at fill time; their pseudo-terminal nodehood is deferred
    (counted + noted, not offered).

    Per straggler, expanding rungs (1/2.5/6/15 mm); candidates = the
    region's fill cells scored dist + fragility (strait/boundary attach
    pays up to _FRAG_MM; fill deeper than _DEEP_MM is free) plus, when
    KICAD_POUR_LAUNCH_COPPER=1, the owning component's existing copper
    cells (no fragility penalty); first rung with any candidate wins,
    best _NBEST kept.

    A cell's weld point is its fill float, so the converter's sub-cell
    terminal bridge lands ON fill copper -- except on a layer the config
    forbids track on (#1292). The route reaches such a cell only by a via at
    the grid point, whose copper covers the fill point a sub-cell away, so
    the weld point is the grid point and no bridge is drawn: one would be a
    20-56 um track on a layer left out of --layers.

    Returns {component_id: {(gx, gy, layer_idx): (fx, fy)}} for the caller
    to merge into its island-cell map (Phase 1's _island_cells AND Phase
    3's _p3_island_cells -- v2 only fed Phase 1, so the straggler edges
    Phase 3 routes never saw fill targets at all). Default ON;
    KICAD_POUR_LAUNCH=0 disables; {} when off or unavailable.
    """
    import os as _os
    if not env_knobs.POUR_LAUNCH:
        return {}
    # Same-invocation memo: Phase 1 and Phase 3 call this back-to-back with
    # the IDENTICAL pad_components object (main_result carries it), and every
    # rescue reroute of a big plane net repeats the pair -- the scan is pure
    # in (net, grouping), so keying on (net_id, id(pad_components), #pads)
    # halves the ladder cost per invocation and per reroute. The forbidden
    # layers join the key because they change the weld points, and Phase 3's
    # per-net power config can forbid a layer Phase 1 allowed.
    _forbid = _track_forbidden_layers(config, layer_names)
    _mk = (net_id, id(pad_components), len(pad_info), _forbid)
    _memo = getattr(pcb_data, '_pour_launch_memo', None)
    # The memo HOLDS pad_components (id() alone is unsafe: a freed dict's id
    # can be reused by a different grouping -- the memo's strong ref pins it).
    if (_memo is not None and _memo[0] == _mk
            and _memo[1] is pad_components):
        return _memo[2]
    try:
        from plane_fill_model import get_zone_model
        from plane_fragility import _erode_depth
        import numpy as _np
    except Exception:
        return {}
    _RUNGS = (1.0, 2.5, 6.0, 15.0)   # mm
    _NBEST = 12
    try:
        _FRAG_MM = env_knobs.POUR_LAUNCH_FRAG
    except ValueError:
        _FRAG_MM = 1.0
    _COPPER_RUNGS = env_knobs.POUR_LAUNCH_COPPER
    _DEEP_MM = 0.5
    # Content memo behind the one above (2026-10-08): every reroute of a plane
    # net builds a NEW grouping object, so the identity memo missed on calls
    # whose inputs were unchanged -- 57 s of zynq_ad9364's route step. The key
    # is everything the scan reads: the terminals' positions, each one's
    # component, the layers and grid, and this net's zones with their fill
    # models. A model is replaced, not mutated, when fills are invalidated, and
    # the entry holds the zones and models so their ids cannot be reused.
    # Skipped under POUR_LAUNCH_COPPER, which also reads the caller's island
    # cells.
    _ck = _models = None
    if not _COPPER_RUNGS:
        try:
            _zs = [z for z in (pcb_data.zones or []) if z.net_id == net_id
                   and z.layer in layer_names]
            _models = [(z, get_zone_model(pcb_data, z)) for z in _zs]
            _ck = (net_id, tuple(layer_names),
                   tuple(sorted(vars(coord).items())), _FRAG_MM,
                   tuple((_i[3], _i[4]) for _i in pad_info),
                   tuple(pad_components.get(_j, _j)
                         for _j in range(len(pad_info))),
                   tuple((id(z), id(m)) for z, m in _models),
                   _forbid)
            _lru = getattr(pcb_data, '_pour_launch_lru', None)
            _hit = _lru.get(_ck) if _lru is not None else None
            if _hit is not None:
                _lru.move_to_end(_ck)
                pcb_data._pour_launch_memo = (_mk, pad_components, _hit[0])
                return _hit[0]
        except Exception:
            _ck = None
    out = {}
    _bare_kept = 0
    try:
        _zones = [z for z in (pcb_data.zones or []) if z.net_id == net_id
                  and z.layer in layer_names]
        for _z in _zones:
            _m = get_zone_model(pcb_data, _z)
            if _m is None:
                continue
            _li = layer_names.index(_z.layer)
            # region -> covered terminal indices
            _cov = {}
            for _idx, _info in enumerate(pad_info):
                _c = _m.query_component(_info[3], _info[4])
                if _c and _c > 0:
                    _cov.setdefault(_c, []).append(_idx)
            # bare-region census (island policy; nodehood deferred)
            _labels = set(int(x) for x in _np.unique(_m.labels) if x > 0)
            for _lb in _labels - set(_cov):
                if getattr(_z, 'island_removal_mode', 0) in (1, 2):
                    _bare_kept += 1
            for _lb, _idxs in _cov.items():
                from collections import Counter as _Ctr
                _comp = _Ctr(pad_components.get(_i, _i)
                             for _i in _idxs).most_common(1)[0][0]
                _cells_out = out.setdefault(_comp, {})
                _copper = []
                if _COPPER_RUNGS:
                    _copper = [(_fx, _fy, _k[2]) for _k, (_fx, _fy) in
                               (island_cells.get(_comp) or {}).items()]
                _stragglers = [(_info[3], _info[4])
                               for _i, _info in enumerate(pad_info)
                               if pad_components.get(_i, _i) != _comp]
                _dc = max(1, int(round(_DEEP_MM / _m.cell)))
                _depth_cache = {}
                for _sx, _sy in _stragglers:
                    _found = []
                    for _r in _RUNGS:
                        for _fx, _fy, _fl in _copper:
                            _d2 = (_fx - _sx) ** 2 + (_fy - _sy) ** 2
                            if _d2 <= _r * _r:
                                _found.append((_d2 ** 0.5, _fx, _fy, _fl))
                        _i0 = max(0, int((_sx - _r - _m.x0) / _m.cell) - _dc)
                        _i1 = min(_m.nx, int((_sx + _r - _m.x0) / _m.cell) + 1 + _dc)
                        _j0 = max(0, int((_sy - _r - _m.y0) / _m.cell) - _dc)
                        _j1 = min(_m.ny, int((_sy + _r - _m.y0) / _m.cell) + 1 + _dc)
                        if _i0 < _i1 and _j0 < _j1:
                            _ck = (_i0, _i1, _j0, _j1)
                            _dep = _depth_cache.get(_ck)
                            _win = _m.labels[_i0:_i1, _j0:_j1]
                            if _dep is None:
                                _dep = _erode_depth(_win == _lb, _dc)
                                _depth_cache[_ck] = _dep
                            # labels is [x, y] (query_component's indexing)
                            _xi, _yi = _np.nonzero(_win == _lb)
                            if len(_xi):
                                if (_np.isfinite(_sx) and _np.isfinite(_sy)
                                        and _np.isfinite(_r) and _np.isfinite(_m.cell)
                                        and _np.isfinite(_m.x0) and _np.isfinite(_m.y0)):
                                    _fx_a = _m.x0 + (_xi + _i0).astype(_np.float64) * _m.cell
                                    _fy_a = _m.y0 + (_yi + _j0).astype(_np.float64) * _m.cell
                                    _d2_a = (_fx_a - _sx) ** 2 + (_fy_a - _sy) ** 2
                                    _keep = _d2_a <= (_r * _r)
                                    if _keep.any():
                                        _kidx = _np.flatnonzero(_keep)
                                        _d2_k = _d2_a[_kidx]
                                        _dmm_k = _dep[_xi[_kidx], _yi[_kidx]].astype(_np.float64) * _m.cell
                                        _frag_k = _np.maximum(0.0, 1.0 - _dmm_k / _DEEP_MM)
                                        _sc_k = _np.sqrt(_d2_k) + _FRAG_MM * _frag_k
                                        if len(_sc_k) > _NBEST:
                                            _part = _np.argpartition(_sc_k, _NBEST - 1)
                                            _cut = float(_sc_k[_part[_NBEST - 1]])
                                            # Generous 1e-13 margin so 1-ULP sqrt vs **0.5 diff
                                            # can never drop a true top-_NBEST candidate.
                                            _cut_hi = _cut * (1.0 + 1e-13) + 1e-13
                                            _sel = _np.flatnonzero(_sc_k <= _cut_hi)
                                            _d2_s = _d2_k[_sel].tolist()
                                            _dmm_s = _dmm_k[_sel].tolist()
                                            _fx_s = _fx_a[_kidx[_sel]].tolist()
                                            _fy_s = _fy_a[_kidx[_sel]].tolist()
                                        else:
                                            _d2_s = _d2_k.tolist()
                                            _dmm_s = _dmm_k.tolist()
                                            _fx_s = _fx_a[_kidx].tolist()
                                            _fy_s = _fy_a[_kidx].tolist()
                                        # Recompute final scores with exact Python ** 0.5 semantics
                                        # on the tiny survivor set (bit-exact with scalar loop).
                                        for _d2_v, _dmm_v, _fx_v, _fy_v in zip(_d2_s, _dmm_s, _fx_s, _fy_s):
                                            _frag_v = max(0.0, 1.0 - _dmm_v / _DEEP_MM)
                                            _found.append(
                                                (_d2_v ** 0.5 + _FRAG_MM * _frag_v,
                                                 _fx_v, _fy_v, _li))
                                else:
                                    for _a, _b in zip(_xi, _yi):
                                        _fx = _m.x0 + float(_a + _i0) * _m.cell
                                        _fy = _m.y0 + float(_b + _j0) * _m.cell
                                        _d2 = (_fx - _sx) ** 2 + (_fy - _sy) ** 2
                                        if _d2 > _r * _r:
                                            continue
                                        _dmm = float(_dep[_a, _b]) * _m.cell
                                        _frag = max(0.0, 1.0 - _dmm / _DEEP_MM)
                                        _found.append(
                                            (_d2 ** 0.5 + _FRAG_MM * _frag,
                                             _fx, _fy, _li))
                        if _found:
                            break
                    _found.sort()
                    for _sc, _fx, _fy, _fl in _found[:_NBEST]:
                        _g = coord.to_grid(_fx, _fy)
                        _k = (_g[0], _g[1], _fl)
                        if _k not in _cells_out:
                            _cells_out[_k] = (coord.to_float(_g[0], _g[1])
                                              if _fl in _forbid
                                              else (_fx, _fy))
    except Exception as _e:
        print(f"  POUR-LAUNCH unavailable ({_e})")
        return {}
    if _bare_kept:
        print(f"  POUR-LAUNCH: {_bare_kept} bare fill region(s) kept by the "
              f"zone island policy are not yet nodes (deferred)")
    pcb_data._pour_launch_memo = (_mk, pad_components, out)
    if _ck is not None:
        from collections import OrderedDict as _OD
        _lru = getattr(pcb_data, '_pour_launch_lru', None)
        if _lru is None:
            _lru = pcb_data._pour_launch_lru = _OD()
        _lru[_ck] = (out, _models)
        while len(_lru) > 128:
            _lru.popitem(last=False)
    return out


def _pour_launch_pair_anchors(pcb_data, net_id, sources, targets,
                              layer_names, coord, config, bounds=None):
    """#544: fill anchors for the 2-group endpoint path.

    The endpoint deriver is fill-blind: a route to a pad that already sits
    on this net's pour crosses the whole span even though reaching the
    pour's fill ANYWHERE would connect it. Offer laddered cells of the FAR
    side's fill regions as extra terminal rows for the near side,
    region-honest like the multipoint ladder: a region is offered only when
    a far-side terminal provably touches it, probed exactly like the
    fill-aware checker (query_component at the terminal float, size = the
    pad's copper for pad rows -- a thermal-relieved pad's centre cell is
    eroded but its spokes within the radius prove contact -- else the track
    width for stub rows). Each anchor row carries the fill cell's own float
    as its weld point, so the terminal bridge the converter draws is
    sub-cell and lands ON fill copper -- never the any-angle slash back to
    the distant pad that the multipoint owner map exists to prevent. On a
    layer the config forbids track on, the row carries the grid point
    instead and no bridge is drawn (#1292, see _pour_launch_region_cells).

    When both sides carry regions, a route may weld anchor to anchor: a
    short region-to-region joint connecting the pads through their pours.

    Returns (extra_source_rows, extra_target_rows) in the get_net_endpoints
    row shape (gx, gy, layer_idx, fx, fy). Default ON; KICAD_POUR_LAUNCH=0
    disables; ([], []) when off, no zones, or unavailable.
    """
    import os as _os
    if not env_knobs.POUR_LAUNCH:
        return [], []
    try:
        from plane_fill_model import get_zone_model
        from plane_fragility import _erode_depth
        import numpy as _np
    except Exception:
        return [], []
    _zones = [z for z in (getattr(pcb_data, 'zones', None) or [])
              if z.net_id == net_id and z.layer in layer_names]
    if not _zones:
        return [], []
    _RUNGS = (1.0, 2.5, 6.0, 15.0)   # mm, same ladder as the multipoint side
    _NBEST = 12
    try:
        _FRAG_MM = env_knobs.POUR_LAUNCH_FRAG
    except ValueError:
        _FRAG_MM = 1.0
    _DEEP_MM = 0.5
    _models = []
    for _z in _zones:
        try:
            _models.append(get_zone_model(pcb_data, _z))
        except Exception:
            _models.append(None)
    if not any(_m is not None for _m in _models):
        return [], []
    _net_pads = pcb_data.pads_by_net.get(net_id, [])
    _forbid = _track_forbidden_layers(config, layer_names)

    def _probe_size(fx, fy):
        for _p in _net_pads:
            if abs(_p.global_x - fx) < 0.01 and abs(_p.global_y - fy) < 0.01:
                return max(_p.size_x, _p.size_y)
        return config.track_width

    def _regions(rows):
        got = set()
        for _zi, _m in enumerate(_models):
            if _m is None:
                continue
            for _row in rows:
                _c = _m.query_component(_row[3], _row[4],
                                        size=_probe_size(_row[3], _row[4]))
                if _c and _c > 0:
                    got.add((_zi, _c))
        return got

    def _scan(near_rows, far_regions, taken):
        if not far_regions or not near_rows:
            return []
        _cx = sum(r[3] for r in near_rows) / len(near_rows)
        _cy = sum(r[4] for r in near_rows) / len(near_rows)
        _found = []
        for _r in _RUNGS:
            for _zi, _lb in far_regions:
                _m = _models[_zi]
                if _m is None:
                    continue
                _li = layer_names.index(_zones[_zi].layer)
                _dc = max(1, int(round(_DEEP_MM / _m.cell)))
                _i0 = max(0, int((_cx - _r - _m.x0) / _m.cell) - _dc)
                _i1 = min(_m.nx, int((_cx + _r - _m.x0) / _m.cell) + 1 + _dc)
                _j0 = max(0, int((_cy - _r - _m.y0) / _m.cell) - _dc)
                _j1 = min(_m.ny, int((_cy + _r - _m.y0) / _m.cell) + 1 + _dc)
                if _i0 >= _i1 or _j0 >= _j1:
                    continue
                _win = _m.labels[_i0:_i1, _j0:_j1]
                _mask = _win == _lb
                if not _mask.any():
                    continue
                _dep = _erode_depth(_mask, _dc)
                # labels is [x, y] (query_component's indexing)
                _xi, _yi = _np.nonzero(_mask)
                for _a, _b in zip(_xi, _yi):
                    _fx = _m.x0 + float(_a + _i0) * _m.cell
                    _fy = _m.y0 + float(_b + _j0) * _m.cell
                    _d2 = (_fx - _cx) ** 2 + (_fy - _cy) ** 2
                    if _d2 > _r * _r:
                        continue
                    _dmm = float(_dep[_a, _b]) * _m.cell
                    _frag = max(0.0, 1.0 - _dmm / _DEEP_MM)
                    _found.append((_d2 ** 0.5 + _FRAG_MM * _frag,
                                   _fx, _fy, _li))
            if _found:
                break
        _found.sort()
        _out = []
        for _sc, _fx, _fy, _li in _found:
            _g = coord.to_grid(_fx, _fy)
            _k = (_g[0], _g[1], _li)
            if _k in taken:
                continue
            if bounds is not None and not (
                    bounds[0] <= _g[0] <= bounds[2]
                    and bounds[1] <= _g[1] <= bounds[3]):
                continue
            taken.add(_k)
            if _li in _forbid:
                _fx, _fy = coord.to_float(_g[0], _g[1])
            _out.append((_g[0], _g[1], _li, _fx, _fy))
            if len(_out) >= _NBEST:
                break
        return _out

    try:
        _src_regions = _regions(sources)
        _tgt_regions = _regions(targets)
        _taken = set((r[0], r[1], r[2]) for r in sources)
        _taken.update((r[0], r[1], r[2]) for r in targets)
        _extra_t = _scan(sources, _tgt_regions, _taken)
        _extra_s = _scan(targets, _src_regions, _taken)
        return _extra_s, _extra_t
    except Exception as _e:
        print(f"  POUR-LAUNCH pair anchors unavailable ({_e})")
        return [], []


def _select_multipoint_main_edge(pcb_data, pad_info, pad_components,
                                 mst_edges, attraction_path):
    """Pick which MST edge Phase 1 routes NOW; the rest defer to Phase 3.

    Phase 3 runs after every other net's main route, so the deferred
    terminals route into whatever copper the neighbors left -- WHICH edge
    goes first decides which terminal still has open ground around it.
    Longest-first is the historical default. Two overrides, in priority
    order:

    1. Bus members with an attraction path: the main edge must SPAN the
       corridor. The spanning terminal pair is re-realized from the
       corridor's two endpoints (the MST realizes each component link by
       its CLOSEST pair, which for a BGA-to-chip bus net is typically
       pull-up-resistor-to-trunk -- leaving the dense-ball tap deferred
       until its own siblings seal the ball field). Only off-corridor
       taps stay in Phase 3. Disable with KICAD_BUS_MULTIPOINT_SPAN=0.
    2. KICAD_MULTIPOINT_DENSE_FIRST=1 (experimental): edges landing on a
       fanned-out high-density package (BGA/QFN/QFP) go first -- the same
       seal risk exists without a bus corridor.

    Returns the reordered edge list; element 0 is the main-edge candidate.
    """
    if not mst_edges:
        return mst_edges

    def comp(i):
        return pad_components.get(i, i)

    if attraction_path and env_knobs.BUS_MULTIPOINT_SPAN:
        p0 = attraction_path[0]
        p1 = attraction_path[-1]
        # Best cross-component terminal pair bridging the corridor's ends
        # (orientation-free score, grid Manhattan like the MST itself).
        best = None
        n = len(pad_info)
        for i in range(n):
            gxi, gyi = pad_info[i][0], pad_info[i][1]
            di0 = abs(gxi - p0[0]) + abs(gyi - p0[1])
            di1 = abs(gxi - p1[0]) + abs(gyi - p1[1])
            for j in range(i + 1, n):
                if comp(j) == comp(i):
                    continue
                gxj, gyj = pad_info[j][0], pad_info[j][1]
                dj0 = abs(gxj - p0[0]) + abs(gyj - p0[1])
                dj1 = abs(gxj - p1[0]) + abs(gyj - p1[1])
                score = min(di0 + dj1, di1 + dj0)
                if best is None or score < best[0]:
                    best = (score, i, j)
        if best is not None:
            _, si, sj = best
            span_comps = {comp(si), comp(sj)}
            for pos, (a, b, _d) in enumerate(mst_edges):
                if {comp(a), comp(b)} != span_comps:
                    continue
                dist = (abs(pad_info[si][3] - pad_info[sj][3])
                        + abs(pad_info[si][4] - pad_info[sj][4]))
                if {a, b} != {si, sj}:
                    pa = pad_info[si][5] if len(pad_info[si]) > 5 else None
                    pb = pad_info[sj][5] if len(pad_info[sj]) > 5 else None

                    def _nm(p, k):
                        # Terminal may be a Pad or an _EndpointStub free end
                        ref = getattr(p, 'component_ref', None)
                        return (f"{ref}.{getattr(p, 'pad_number', '?')}"
                                if ref else f"terminal {k}")
                    print(f"  Bus corridor: main edge re-realized to span the"
                          f" corridor ({_nm(pa, si)} <-> {_nm(pb, sj)},"
                          f" length={dist:.2f}mm); off-corridor taps deferred")
                    # The ORIGINAL closest-pair realization stays behind the
                    # span edge as the Phase-1 ladder's next candidate (a
                    # boxed span terminal must not forfeit the trunk route
                    # the closest pair could still win -- USB_D_P). The
                    # duplicate component link is inert in Phase 3: the tap
                    # loop only picks edges with exactly one routed side.
                    return ([(si, sj, dist), (a, b, _d)] + mst_edges[:pos]
                            + mst_edges[pos + 1:])
                if pos != 0:
                    print(f"  Bus corridor: corridor-spanning MST edge"
                          f" promoted to main (was #{pos + 1} by length)")
                return ([(si, sj, dist)] + mst_edges[:pos]
                        + mst_edges[pos + 1:])
            # The spanning components join through intermediates: no single
            # edge to re-realize; promote the best corridor-scoring edge.
            def span_score(e):
                a, b = e[0], e[1]
                da0 = abs(pad_info[a][0] - p0[0]) + abs(pad_info[a][1] - p0[1])
                da1 = abs(pad_info[a][0] - p1[0]) + abs(pad_info[a][1] - p1[1])
                db0 = abs(pad_info[b][0] - p0[0]) + abs(pad_info[b][1] - p0[1])
                db1 = abs(pad_info[b][0] - p1[0]) + abs(pad_info[b][1] - p1[1])
                return min(da0 + db1, da1 + db0)
            # Tie-break on the edge's pad indices, not on position in the list.
            pos = min(range(len(mst_edges)),
                      key=lambda k: (span_score(mst_edges[k]),
                                     mst_edges[k][0], mst_edges[k][1]))
            if pos != 0:
                print(f"  Bus corridor: promoted corridor-nearest MST edge"
                      f" to main (was #{pos + 1} by length)")
                return ([mst_edges[pos]] + mst_edges[:pos]
                        + mst_edges[pos + 1:])
            return mst_edges

    if env_knobs.MULTIPOINT_DENSE_FIRST:
        dense_refs = _dense_fanout_refs(pcb_data)
        if dense_refs:
            def on_dense(i):
                p = pad_info[i][5] if len(pad_info[i]) > 5 else None
                return (p is not None
                        and getattr(p, 'component_ref', None) in dense_refs)
            dense_edges, other = [], []
            for e in mst_edges:
                (dense_edges if on_dense(e[0]) or on_dense(e[1])
                 else other).append(e)
            if dense_edges and other and mst_edges[0] is not dense_edges[0]:
                print(f"  Dense-first: {len(dense_edges)} MST edge(s) on a"
                      f" fanned-out package promoted ahead of {len(other)}")
            if dense_edges:
                return dense_edges + other

    return mst_edges


def _draw_at_own_via(vias, pcb_data, net_id: int, config, obstacles) -> None:
    """#530 decision 4 for a multipoint net: draw each via it just placed at
    the net's OWN via (config.net_via_sizes) wherever that is legal at the
    net's own via-legality rung.

    A multipoint net is SEARCHED at the run's via, so its paths -- and
    whether it completes -- are what they would be with no class via; only
    the vias change. A via whose cell is legal for the class via is drawn at
    it; the rest keep the run's via and are disclosed as a descent in the
    design_rules ledger. A via another mechanism already sized (an in-pad or
    rung-1 shrink) keeps its size."""
    sizes = getattr(config, 'net_via_sizes', None) or {}
    own = sizes.get(net_id)
    if not own or not vias:
        return
    own = (float(own[0]), float(own[1]))
    if abs(own[0] - config.via_size) < 1e-9 and abs(own[1] - config.via_drill) < 1e-9:
        return
    try:
        from obstacle_cache import rung_for_net
        rung = rung_for_net(config, pcb_data, net_id)
    except Exception:                                          # noqa: BLE001
        return
    if not rung:
        return
    coord = GridCoord(config.grid_step)
    kept = 0
    for v in vias:
        if getattr(v, 'net_id', net_id) != net_id:
            continue
        if abs(v.size - config.via_size) > 1e-9 or abs(v.drill - config.via_drill) > 1e-9:
            continue                      # sized by another mechanism, or already drawn
        gx, gy = coord.to_grid(v.x, v.y)
        if obstacles.is_via_blocked_rung(gx, gy, rung):
            kept += 1
        else:
            v.size, v.drill = own
    if kept:
        from fab_tiers import note_narrowing
        note_narrowing(net_id, 'via_diameter', own[0], config.via_size,
                       'multipoint via kept at the run size', count=kept)


def route_multipoint_main(pcb_data: PCBData, net_id: int, config: GridRouteConfig,
                          obstacles: 'GridObstacleMap', *args, **kwargs) -> Optional[dict]:
    """Phase 1 of multi-point routing; see `_route_multipoint_main_impl`.

    Net-filtered keep-outs binding this net are stamped for the
    duration of the route and removed afterwards (`net_keepouts.stamp`)."""
    from net_keepouts import stamp as _nk_stamp
    from si_enforce import mounting_hole_keepout_stamp as _mh_stamp
    with _nk_stamp(obstacles, pcb_data, (net_id,), config):
        with _mh_stamp(obstacles, pcb_data, net_id, config):
            with _bga_ball_column_exempt(obstacles, net_id):
                return _route_multipoint_main_impl(pcb_data, net_id, config, obstacles,
                                                   *args, **kwargs)


def _route_multipoint_main_impl(
    pcb_data: PCBData,
    net_id: int,
    config: GridRouteConfig,
    obstacles: 'GridObstacleMap',
    pad_info: List[Tuple],
    attraction_path: Optional[List[Tuple[int, int, int]]] = None,
    state=None,
    _stub_switch_round: bool = False,
    _deferred_main_edges: frozenset = frozenset(),
    _thermal_retry: bool = False,
) -> Optional[dict]:
    """
    Route only the main (longest MST segment) connection of a multi-point net.

    This is Phase 1 of multi-point routing. It computes an MST between all pads
    and routes the longest segment first, creating a clean 2-point route
    suitable for length matching.

    After length matching is applied, call route_multipoint_taps() to
    complete the remaining connections using the remaining MST edges.

    Args:
        pcb_data: PCB data
        net_id: Net ID to route
        config: Grid routing configuration
        obstacles: Pre-built obstacle map
        pad_info: List of (gx, gy, layer_idx, orig_x, orig_y, pad) from get_multipoint_net_pads()
        attraction_path: Optional bus-corridor centerline (grid coords). The
            main edge is chosen to SPAN it (see _select_multipoint_main_edge)
            and the router attracts toward it, exactly as in
            route_net_with_obstacles -- multipoint bus members used to route
            their main edge blind.

    Returns:
        Routing result dict with:
        - 'new_segments', 'new_vias', 'iterations', 'path_length', 'path'
        - 'is_multipoint': True (flag for Phase 3)
        - 'multipoint_pad_info': Full pad_info list for Phase 3
        - 'routed_pad_indices': Set of indices already routed (the longest MST edge)
        - 'mst_edges': List of (idx_a, idx_b, length) for all MST edges
        Or {'failed': True, 'iterations': N} on failure
    """
    if GridRouter is None:
        print("  GridRouter not available")
        return None

    if len(pad_info) < 3:
        print(f"  Multi-point routing requires 3+ pads, got {len(pad_info)}")
        return None

    coord = GridCoord(config.grid_step)
    layer_names = config.layers

    # Extract pad positions for MST computation
    pad_positions = [(info[3], info[4]) for info in pad_info]  # (orig_x, orig_y)

    # Component-based multipoint (issue #317): group the terminals by the
    # net's EXISTING copper using the authoritative overlap-aware definition
    # (check_net_connectivity -- cap overlap, T-junctions, zones, pad
    # outlines), then span the COMPONENTS with an MST realized by the nearest
    # terminal pair between each pair of components. N components take
    # exactly N-1 routed connections; copper the checker already grades
    # connected is never re-tapped (the old pad-position MST + 0.02mm
    # coincidence filter routed redundant loops between overlap-joined
    # escapes -- butterstick DQ5).
    # Island-wide launch sets (KICAD_ISLAND_LAUNCH=0 disables): Phase 1 used
    # to launch each edge from TERMINAL cells only (pad centers / stub free
    # ends), so a route needing its own via 0.9mm behind the launch point
    # paid for fresh copper alongside its own stub to physically reach it
    # (WL_SDIO_D1 retraced its In1 escape with a parallel twin to get to the
    # ball via). Seeding each component's launch set with ALL of its copper
    # -- sampled segment points plus the island's vias on every layer, the
    # same machinery Phase 3 taps already use -- lets the route start at the
    # best point of the island (e.g. directly at the via on B.Cu), and the
    # dead-end sweep then retires whatever stub the route no longer uses.
    from connectivity import get_terminal_component_info
    pad_components, _isl_copper, _segs_by_comp, _vias_by_comp = \
        get_terminal_component_info(pcb_data, net_id, pad_info)
    _island_cells = None
    if env_knobs.ISLAND_LAUNCH:
        _island_cells = {}
        for _cid, _segs in _segs_by_comp.items():
            # #545 F9: the island's vias come from the connectivity graph's
            # own membership (vias_by_component), not a rounded-endpoint-key
            # equality match -- which missed a via 5um across a 0.01-rounding
            # bucket boundary (the COINCIDENCE_TOL soft-joint class the
            # checker grades connected) and every via T-tapped into a
            # segment's MIDDLE (stitching vias, prior tap junctions). Those
            # islands' cells existed only on one layer, so the route paid a
            # fresh via to reach copper the island already spans.
            _vs = _vias_by_comp.get(_cid, [])
            _pts = get_all_segment_tap_points(_segs, coord, layer_names,
                                              vias=_vs)
            # Keyed by cell, valued by the OWNER float point of that cell --
            # the conversion below welds the route to the owner of the cell
            # the router actually launched from (Phase 3's tap_point_map
            # contract). Discarding the owners and welding to the terminal
            # anchor drew a 1.5mm any-angle slash from the anchor to a route
            # that started elsewhere on the island (SDC0_CMD, busstop7).
            _island_cells[_cid] = {(p[0], p[1], p[2]): (p[3], p[4])
                                   for p in _pts}

        # POUR AS LAUNCH SURFACE (KICAD_POUR_LAUNCH=1), ladder v3: shared
        # per-region builder (_pour_launch_region_cells); Phase 3 merges the
        # same cells into ITS map -- v2 fed only this phase-1 map, so the
        # straggler edges Phase 3 routes never saw fill targets.
        _pl_cells = _pour_launch_region_cells(
            pcb_data, net_id, pad_info, pad_components, layer_names, coord,
            _island_cells, config)
        _pl_added = 0
        for _cid, _cmap in _pl_cells.items():
            _cells = _island_cells.setdefault(_cid, {})
            for _k, _v in _cmap.items():
                if _k not in _cells:
                    _cells[_k] = _v
                    _pl_added += 1
        if _pl_added:
            print(f"  POUR-LAUNCH v3: +{_pl_added} region-laddered target(s) "
                  f"across {len(_pl_cells)} component(s) (phase 1)")
    num_components = len(set(pad_components.values()))
    if num_components < len(pad_info):
        print(f"  Existing copper joins {len(pad_info)} terminals into "
              f"{num_components} group(s)")
    if net_id in (getattr(pcb_data, '_zone_blob_fallback_nets', None) or ()):
        # strict view: the grouping above fell back to zone-outline credit
        # for a zone with no fill model (scipy absent / oversize) -- the
        # fragment view for this net is DEGRADED, disclose it.
        print("  (fragment view degraded to zone-outline credit: no fill "
              "model for a zone on this net)")
    # #479 multi-board: never ATTEMPT an MST edge between two board outlines
    # -- no copper can join them (grading exempts them, and
    # filter_already_routed skips the net entirely once each outline is
    # internally connected). Run the component MST per outline so every
    # edge stays on one board; cross-board "links" are simply not edges.
    _outs = getattr(pcb_data.board_info, 'board_outlines', None) or []
    if len(_outs) >= 2:
        from check_connected import point_in_polygon as _pip

        def _oid(_pt):
            for _i, _poly in enumerate(_outs):
                if _pip(_pt[0], _pt[1], _poly):
                    return _i
            return None
        _by_out: Dict = {}
        for _i, _pt in enumerate(pad_positions):
            _by_out.setdefault(_oid(_pt), []).append(_i)
        mst_edges = []
        for _idxs in _by_out.values():
            if len(_idxs) < 2:
                continue
            _sub_pos = [pad_positions[_i] for _i in _idxs]
            _sub_comp = {_j: pad_components.get(_idxs[_j], _idxs[_j])
                         for _j in range(len(_idxs))}
            mst_edges.extend(
                (_idxs[_a], _idxs[_b], _d) for _a, _b, _d in
                compute_component_mst_edges(_sub_pos, _sub_comp))
    else:
        mst_edges = compute_component_mst_edges(pad_positions, pad_components)

    if not mst_edges:
        print(f"  All pads already connected by existing copper - nothing to route")
        return {
            'new_segments': [],
            'new_vias': [],
            'iterations': 0,
            'path_length': 0,
            'path': [],
            'is_multipoint': True,
            'multipoint_pad_info': pad_info,
            'routed_pad_indices': set(range(len(pad_info))),
            'pad_components': pad_components,
            'original_segments': [],
            'mst_edges': [],
            'waypoint_buckets': {},
            'already_connected': True,
            'tap_edges_routed': 0,
            'tap_edges_failed': 0,
            'tap_pads_connected': len(pad_info),
            'tap_pads_total': len(pad_info),
            # #578: the STRICT component count behind this verdict --
            # with the planner on the strict view, an "already connected"
            # return now really means one fragment per outline.
            'strict_fragments': num_components,
        }

    # Sort MST edges by length (longest first), then let the corridor /
    # dense-first overrides pick which edge Phase 1 actually routes now
    # (everything else waits for Phase 3, AFTER all other nets' mains).
    # Tie-break on the pad indices, not on input order. Sorting by length alone
    # is STABLE, so equal-length edges kept whatever order
    # compute_component_mst_edges produced -- which follows pad/segment order,
    # and the GUI and CLI hold copper in different orders. Measured on eth_tap:
    # two edges both 2.10mm, one front picked "pads 0 and 3", the other
    # "pads 3 and 1", and the whole multi-point route diverged from there.
    # Pad indices are a stable geometric identity here (pads_by_net order is
    # verified identical across fronts), so this is deterministic without
    # changing which edge wins on length.
    mst_edges = sorted(mst_edges, key=lambda e: (-e[2], e[0], e[1]))
    _edges_before = list(mst_edges)
    mst_edges = _select_multipoint_main_edge(pcb_data, pad_info,
                                             pad_components, mst_edges,
                                             attraction_path)
    # A main edge whose terminal copper overlapped foreign copper on an earlier
    # pass goes to the back, not away: Phase 1 tries the next edge first and
    # Phase 3 still routes this one as a tap.
    _selected_front = mst_edges[0] if mst_edges else None
    if _deferred_main_edges:
        mst_edges = ([e for e in mst_edges if (e[0], e[1]) not in _deferred_main_edges]
                     + [e for e in mst_edges if (e[0], e[1]) in _deferred_main_edges])
    # Net-story note: how the main edge was chosen (longest-first default,
    # corridor-span re-realization/promotion, dense-first reorder, or the
    # terminal gate deferring the edge that would have gone first).
    if mst_edges and _edges_before and mst_edges[0] != _edges_before[0]:
        _sel_note = {'mode': ('terminal-gate-deferred'
                              if mst_edges[0] != _selected_front
                              else 'corridor-span' if attraction_path
                              else 'dense-first'),
                     'main_edge': list(mst_edges[0][:2]),
                     'displaced_longest': list(_edges_before[0][:2])}
    else:
        _sel_note = {'mode': 'longest-first',
                     'main_edge': list(mst_edges[0][:2]) if mst_edges else None}
    if _deferred_main_edges:
        _sel_note['deferred_by_terminal_gate'] = sorted(
            list(e) for e in _deferred_main_edges)

    # Distribute guide-corridor waypoints across the MST edges: each waypoint
    # steers the edge it's nearest to, so the net follows the drawn line across
    # its whole topology, not just one edge (issue #7). Buckets are passed to the
    # main edge here and to the tap edges in route_multipoint_taps.
    pad_grid = [(info[0], info[1]) for info in pad_info]
    waypoint_buckets = assign_waypoints_to_mst_edges(
        getattr(config, 'corridor_waypoints', None) or [], pad_grid, mst_edges)

    # Get stub free ends for proximity zone checking
    free_end_sources, free_end_targets, _ = get_net_endpoints(pcb_data, net_id, config, use_stub_free_ends=True)
    # Fallback to the net's pad grid positions when there are no stub free ends
    # (a multipoint net with no prior copper, e.g. a fresh all-pad power net).
    # The old code referenced undefined locals `sources`/`targets` here, which
    # crashed route_multipoint_main with UnboundLocalError on exactly those
    # nets (stress test: confirmed on 5+ boards). pad_info rows are
    # (gx, gy, layer_idx, orig_x, orig_y, endpoint_obj).
    pad_prox = [(info[0], info[1], info[2]) for info in pad_info]
    if free_end_sources:
        prox_check_sources = [(s[0], s[1], s[2]) for s in free_end_sources]
    else:
        prox_check_sources = pad_prox
    if free_end_targets:
        prox_check_targets = [(t[0], t[1], t[2]) for t in free_end_targets]
    else:
        prox_check_targets = pad_prox

    # Calculate vertical attraction parameters
    attraction_radius_grid = coord.to_grid_dist(config.vertical_attraction_radius) if config.vertical_attraction_radius > 0 else 0
    attraction_bonus = config.cell_cost(config.vertical_attraction_cost) if config.vertical_attraction_cost > 0 else 0

    # Check which proximity zones the stub free ends are in for precise heuristic estimate
    src_in_stub = any(obstacles.get_stub_proximity_cost(gx, gy) > 0 for gx, gy, _ in prox_check_sources)
    src_in_bga = any(obstacles.is_in_bga_proximity(gx, gy) for gx, gy, _ in prox_check_sources)
    tgt_in_stub = any(obstacles.get_stub_proximity_cost(gx, gy) > 0 for gx, gy, _ in prox_check_targets)
    tgt_in_bga = any(obstacles.is_in_bga_proximity(gx, gy) for gx, gy, _ in prox_check_targets)
    prox_h_cost = config.get_proximity_heuristic_for_zones(src_in_stub, src_in_bga, tgt_in_stub, tgt_in_bga)
    if config.verbose:
        zones = []
        if src_in_stub: zones.append("src:stub")
        if src_in_bga: zones.append("src:bga")
        if tgt_in_stub: zones.append("tgt:stub")
        if tgt_in_bga: zones.append("tgt:bga")
        print(f"  proximity_heuristic_cost={prox_h_cost} zones=[{', '.join(zones) if zones else 'none'}]")

    # Bus attraction parameters -- same math as route_net_with_obstacles
    # (multipoint members' mains used to skip this entirely, so a bus net
    # whose topology was multipoint routed its trunk OFF the corridor).
    bus_attraction_radius_grid = coord.to_grid_dist(config.bus_attraction_radius) if config.bus_attraction_radius > 0 else 0
    bus_attraction_bonus = config.scaled_cell_units(config.bus_attraction_bonus) if config.bus_attraction_bonus > 0 else 0
    bus_xlayer_pct = 0
    # #589 owner attraction: plan corridors change layers (~1 via/net in a
    # negotiated plan), so cross-layer pull must arm for plan-attracted
    # nets too, not only bus members.
    if bus_attraction_bonus > 0 and (getattr(config, 'bus_enabled', False)
                                     or env_knobs.GLOBAL_PLAN.get('attract')):
        try:
            bus_xlayer_pct = env_knobs.BUS_XLAYER_PCT
        except ValueError:
            bus_xlayer_pct = 35

    # Route farthest pair with probe routing (same as single-ended)
    router, _lane_ctor_ok = _create_grid_router(
        config, net_id, attraction_path=attraction_path,
        via_cost=config.via_cost_units(), h_weight=config.heuristic_weight,
        turn_cost=config.turn_cost_units(), via_proximity_cost=config.via_proximity_cost_int(),
        vertical_attraction_radius=attraction_radius_grid,
        vertical_attraction_bonus=attraction_bonus,
        layer_costs=_effective_layer_costs(pcb_data, config, net_id),
        proximity_heuristic_cost=prox_h_cost,
        layer_direction_preferences=config.get_layer_direction_preferences(),
        direction_preference_cost=config.effective_direction_preference_cost(),
        attraction_radius=bus_attraction_radius_grid,
        attraction_bonus=bus_attraction_bonus,
        attraction_cross_layer_pct=bus_xlayer_pct,
        attraction_potential=env_knobs.GLOBAL_PLAN.get('attract_potential', 0))
    _configure_pro_router_features(router, config, pcb_data=pcb_data, net_id=net_id)

    # Set attraction / lane path for bus routing (if provided)
    if attraction_path:
        from bus_corridor import apply_router_lane_or_attraction
        apply_router_lane_or_attraction(
            router, config, net_id, attraction_path,
            verbose=config.verbose, lane_terms_configured=_lane_ctor_ok)

    # Per-layer fractional track margins (#156): exact extra half-width over
    # the stamps' reserve, no ceil, no +1 (see track_margins_for_net).
    track_margin = config.track_margins_for_net(net_id)

    # Route the main edge: try MST edges longest-first until one routes.
    # Issue #101: one boxed pad must not abandon the whole net - the old code
    # gave up entirely when the single longest edge failed, zeroing 55-pad
    # power nets whose other 54 pads had clear connections. A failed edge now
    # falls through to the next candidate; Phase 3 later handles every
    # remaining edge individually with honest failed-pad reporting.
    max_main_attempts = min(len(mst_edges), 8)
    path = None
    total_iterations = 0
    cumulative_iterations = 0
    last_failure = None
    routed_edge_pos = None
    for attempt in range(max_main_attempts):
        idx_a, idx_b, edge_len = mst_edges[attempt]
        if attempt:
            label = f"retrying with next MST edge ({attempt + 1}/{max_main_attempts})"
        elif _deferred_main_edges:
            label = (f"routing the next MST edge ({len(_deferred_main_edges)} "
                     f"deferred by the terminal gate)")
        else:
            label = "routing longest MST edge"
        print(f"  Multi-point net Phase 1: {label} (pads {idx_a} and {idx_b}, length={edge_len:.2f}mm)")

        # Build source/target for this pad pair
        pad_a = pad_info[idx_a]
        pad_b = pad_info[idx_b]

        # For through-hole pads, create sources/targets on ALL layers (router
        # can reach any layer) - avoids unnecessary vias
        pad_a_obj = pad_a[5] if len(pad_a) > 5 else None
        pad_b_obj = pad_b[5] if len(pad_b) > 5 else None

        if _pad_all_layer_reach(pcb_data, pad_a_obj):
            sources = [(pad_a[0], pad_a[1], layer_idx) for layer_idx in range(len(layer_names))]
        else:
            sources = [(pad_a[0], pad_a[1], pad_a[2])]  # (gx, gy, layer_idx)

        if _pad_all_layer_reach(pcb_data, pad_b_obj):
            targets = [(pad_b[0], pad_b[1], layer_idx) for layer_idx in range(len(layer_names))]
        else:
            targets = [(pad_b[0], pad_b[1], pad_b[2])]

        # Island-wide launch: every cell of each endpoint's copper island is
        # a legal start/land (its stubs, trunks, and vias on all layers) --
        # the route begins at the island's best point instead of paying
        # duplicate copper to walk back to its own via.
        if _island_cells is not None:
            _isl = _island_cells.get(pad_components.get(idx_a, idx_a))
            if _isl:
                sources = list({*sources, *_isl})
            _isl = _island_cells.get(pad_components.get(idx_b, idx_b))
            if _isl:
                targets = list({*targets, *_isl})

        # #479: a pad centre hard-blocked on every candidate layer (foreign
        # stabilizer-NPTH keep-out over the pad) cannot take the first step;
        # seed the pad's free on-copper cells as extra terminals.
        sources = _augment_all_blocked_pad_side(sources, pad_a_obj, config,
                                                obstacles)
        targets = _augment_all_blocked_pad_side(targets, pad_b_obj, config,
                                                obstacles)

        # Mark source/target cells -- THIS attempt's only. An override lets
        # the A* enter a cell another net's clearance blocks, so it belongs to
        # the endpoints it was made for; left on the map it is a hole a later
        # attempt can route THROUGH, as interior copper the terminal neck and
        # short check never examine (_SCOPE_OVERRIDES_NOTE).
        obstacles.clear_source_target_cells()
        for gx, gy, layer in sources + targets:
            obstacles.add_source_target_cell(gx, gy, layer)

        # Use probe routing helper, steered through this edge's bucket of
        # corridor waypoints (tap edges follow their own buckets later).
        (path, total_iterations, forward_blocked, backward_blocked, reversed_path,
         fwd_iters, bwd_iters, necked_down, uniform_width, main_unblock_vias,
         main_unblock_segments) = _route_with_via_unblock(
            router, obstacles, config, sources, targets, track_margin,
            pcb_data, net_id, print_prefix="  ", direction_labels=("forward", "backward"),
            waypoints=waypoint_buckets.get(frozenset((idx_a, idx_b)), []),
            has_attraction=bool(attraction_path),
        )
        cumulative_iterations += total_iterations

        if path is not None:
            routed_edge_pos = attempt
            break

        print(f"  Phase 1 edge (pads {idx_a},{idx_b}) failed after {total_iterations} iterations"
              + (" - trying next MST edge" if attempt + 1 < max_main_attempts else ""))
        last_failure = {
            'failed': True,
            'blocked_cells_forward': forward_blocked,
            'blocked_cells_backward': backward_blocked,
            'iterations_forward': fwd_iters,
            'iterations_backward': bwd_iters,
        }

    if path is None and state is not None and not _stub_switch_round \
            and env_knobs.MULTIPOINT_STUB_SWITCH:
        # Stub layer switch retry for the main edge (for a bus member, the
        # corridor-SPANNING edge -- the leg that must route first) when a
        # terminal's escape stub is walled in on its own layer. Move the
        # stubs at the first edges' endpoints to an open layer (the pad via
        # sizes itself down the fab ladder) and re-run Phase 1 once on
        # freshly-derived terminals. Kept only when the retry routes real
        # main copper; reverted exactly otherwise. Default ON
        # (KICAD_MULTIPOINT_STUB_SWITCH=0 disables); the original gate-off
        # defect was the create_routing_state `or []` alias break dropping
        # the kept switch from the written file, not this retry itself.
        from stub_layer_switching import (switch_boxed_stub_near,
                                          revert_stub_layer_switch)
        from connectivity import get_multipoint_net_pads
        switched = []
        seen_xy = set()
        moved_tips = set()
        for (ia, ib, _elen) in mst_edges[:2]:
            for idx in (ia, ib):
                x, y = pad_info[idx][3], pad_info[idx][4]
                key = (round(x, 2), round(y, 2))
                if key in seen_xy:
                    continue
                seen_xy.add(key)
                sw = switch_boxed_stub_near(pcb_data, net_id, config, x, y,
                                            moved_tips=moved_tips)
                if sw is not None:
                    switched.append(sw)
        if switched:
            new_pad_info = get_multipoint_net_pads(pcb_data, net_id, config)
            retry = None
            if new_pad_info:
                retry = route_multipoint_main(
                    pcb_data, net_id, config, obstacles, new_pad_info,
                    attraction_path=attraction_path, state=state,
                    _stub_switch_round=True)
            if retry and not retry.get('failed') and retry.get('path'):
                print(f"  MULTIPOINT STUB SWITCH: main edge routed after "
                      f"moving {len(switched)} stub(s)")
                for _mods, _vias, _f, _d in switched:
                    state.all_segment_modifications.extend(_mods)
                    state.all_swap_vias.extend(_vias)
                retry['iterations'] = retry.get('iterations', 0) + cumulative_iterations
                return retry
            for _mods, _vias, _f, _d in reversed(switched):
                revert_stub_layer_switch(pcb_data, _mods, _vias)

    if path is None:
        # #348 (ottercast RESETn): every main-edge attempt launches from PAD
        # cells, so a terminal boxed in by static obstacles fails Phase 1
        # outright even when its ISLAND has open copper (a free inner-layer
        # stub end) a human routes from in seconds. When existing copper
        # already joins terminals into fewer groups, don't fail the net:
        # hand Phase 3 a synthetic empty main result rooted at the LARGEST
        # copper-joined component -- its tap loop seeds sources from the
        # island's copper (get_all_segment_tap_points over the existing base
        # copper, see route_multipoint_taps) and has the orphan-pad fallback.
        _has_copper = any(s.net_id == net_id for s in pcb_data.segments) or \
            any(v.net_id == net_id for v in pcb_data.vias)
        if _has_copper:
            # Base = the component whose island carries the most existing
            # copper (RESETn: three 1-terminal components, each its own
            # island -- terminal count can't break the tie, copper can).
            # Stub terminals resolve inside the helper.
            from connectivity import get_terminal_component_info
            _comps, _copper, _, _ = get_terminal_component_info(
                pcb_data, net_id, pad_info)
            # Tie-break geometrically: equal-copper components fell back to
            # the first pad index, i.e. to pad walk order.
            _best = max(range(len(pad_info)),
                        key=lambda i: (_copper.get(_comps.get(i), 0),
                                       -pad_info[i][0], -pad_info[i][1]))
            _best_copper = _copper.get(_comps.get(_best), 0)
            _base_comp = _comps.get(_best)
            _base_idx = [i for i in range(len(pad_info))
                         if _comps.get(i) == _base_comp]
            if _base_idx and mst_edges and _best_copper > 0:
                print(f"  Phase 1 exhausted from the pads; deferring "
                      f"{len(mst_edges)} edge(s) to Phase 3's island-copper "
                      f"sources (base component: {len(_base_idx)} terminal(s))")
                _dummy = (_base_idx[0], _base_idx[0], 0.0)
                return {
                    'new_segments': [],
                    'new_vias': [],
                    'iterations': cumulative_iterations,
                    'path_length': 0,
                    'path': [],
                    'is_multipoint': True,
                    'multipoint_pad_info': pad_info,
                    'routed_pad_indices': set(_base_idx),
                    'pad_components': pad_components,
                    'original_segments': [],
                    'mst_edges': [_dummy] + mst_edges,
                    'edge_selection_note': _sel_note,
                    'waypoint_buckets': waypoint_buckets,
                    'phase1_exhausted': True,
                    'tap_edges_routed': 0,
                    'tap_edges_failed': 0,
                }
        print(f"  Failed to route a main edge after {cumulative_iterations} iterations "
              f"({max_main_attempts} edge(s) tried)")
        # Name pre-existing blockers (#103) for MULTIPOINT failures too: the
        # single-ended loop records this event for the reconciliation's rip
        # escalation, but multipoint edge failures never did -- so a custody
        # plane net (GND-class, always multipoint) could not feed the
        # plane-weld escalation round (0804-wave finding).
        if state is not None and last_failure:
            try:
                from routing_diagnostics import preexisting_blocker_hint
                from routing_state import record_net_event as _rne103
                _cells103 = (
                    (last_failure.get('blocked_cells_forward') or [])
                    + (last_failure.get('blocked_cells_backward') or []))
                _h103, _b103 = preexisting_blocker_hint(
                    _cells103, config, pcb_data, net_id,
                    routed_net_ids=state.routed_net_ids, return_names=True)
                if _h103:
                    from routing_diagnostics import condense_hint as _ch
                    _c103 = _ch(_h103)
                    if _c103:
                        print(f"  {_c103}")
                    _rne103(state, net_id, "preexisting_blockers",
                            {"hint": _h103, "blockers": _b103})
            except Exception:
                pass
        failure = dict(last_failure or {'failed': True})
        failure['iterations'] = cumulative_iterations
        return failure

    # Phase 3 assumes mst_edges[0] is the edge Phase 1 routed - move the
    # successful edge to the front when a fallback edge won.
    if routed_edge_pos:
        mst_edges = ([mst_edges[routed_edge_pos]] + mst_edges[:routed_edge_pos]
                     + mst_edges[routed_edge_pos + 1:])
    total_iterations = cumulative_iterations

    # If path was found in reverse direction, swap pad_a/pad_b for segment generation
    if reversed_path:
        pad_a, pad_b = pad_b, pad_a
        idx_a, idx_b = idx_b, idx_a

    # Get through-hole pad positions for this net (layer transitions without via)
    through_hole_positions = get_same_net_through_hole_positions(pcb_data, net_id, config)

    # Convert path to segments/vias. The originals default to the terminal
    # anchors, but with island-wide launch the route may begin/end at ANY
    # cell of the terminal's island -- weld to the owner point of the cell
    # actually used (Phase 3's tap_point_map contract), never across the
    # island back to the anchor.
    _start_orig = (pad_a[3], pad_a[4], layer_names[pad_a[2]])
    _end_orig = (pad_b[3], pad_b[4], layer_names[pad_b[2]])
    if _island_cells is not None and path:
        _own = _island_cells.get(pad_components.get(idx_a, idx_a), {}).get(tuple(path[0]))
        if _own is not None:
            _start_orig = (_own[0], _own[1], layer_names[path[0][2]])
        _own = _island_cells.get(pad_components.get(idx_b, idx_b), {}).get(tuple(path[-1]))
        if _own is not None:
            _end_orig = (_own[0], _own[1], layer_names[path[-1][2]])
    # Barrel-in-fill completion (#562), Phase-1 parity with the tap edges.
    path, _fill_end = _trim_after_fill_via(path, coord, layer_names,
                                           pcb_data, net_id)
    if _fill_end is not None:
        _end_orig = _fill_end
    segments, vias = _path_to_segments_vias(
        path, coord, layer_names, net_id, config,
        _start_orig,
        _end_orig,
        through_hole_positions,
        pcb_data
    )
    # Only force endpoint necks on endpoints that actually survived on physical pad copper.
    _mp_neck_start = _point_touches_own_pad(pcb_data, net_id, _start_orig, routing_layers=layer_names)
    _mp_neck_end = _point_touches_own_pad(pcb_data, net_id, _end_orig, routing_layers=layer_names)
    segments = _assign_wide_route_widths(
        segments, config, net_id, obstacles, coord, layer_names,
        track_margin, necked_down, uniform_width,
        neck_start=_mp_neck_start, neck_end=_mp_neck_end)
    # Re-neck terminal grazes AFTER width assignment (#212): the neckdown/uniform
    # passes above rebuild widths and would otherwise restore a grazing terminal leg
    # to base/power width, undoing the graze-neck applied during conversion.
    _hard_p1 = _neck_route_terminal_grazes(segments, path, coord,
                                           _start_orig[:2], _end_orig[:2],
                                           pcb_data, net_id, config)
    if _hard_p1:
        # Terminal-bridge SHORT gate (ux pf9): the main edge's terminal copper
        # overlaps a foreign track/via at any width -- fail the edge so the
        # rip/retry ladder finds another approach instead of shipping a short.
        _why, _ships = _hard_terminal_why(_hard_p1[0])
        print(f"  {YELLOW}Phase 1 {_why} -- failing the edge rather than "
              f"shipping {_ships}{RESET}")
        # The discarded attempt's #189 unblock copper goes with it: it was
        # COMMITTED to pcb_data already (#803) and no result carries it now,
        # so left there it is never written, yet the retry below reads it as
        # the net's own copper.
        _uncommit_unblock_copper(pcb_data, main_unblock_vias,
                                 main_unblock_segments)
        # #101 holds here too: one overlapping terminal must not abandon the
        # whole net. Defer this edge (keyed as mst_edges holds it, not by the
        # possibly-reversed idx_a/idx_b) and rerun Phase 1 on the next one,
        # under the edge loop's own cap. An already-deferred edge means every
        # other candidate failed first: nothing is left to try.
        _edge = (mst_edges[0][0], mst_edges[0][1])
        _deferred = _deferred_main_edges | {_edge}
        if _edge not in _deferred_main_edges and len(_deferred) < min(len(mst_edges), 8):
            print(f"  Deferring MST edge (pads {_edge[0]},{_edge[1]}) to Phase 3; "
                  f"Phase 1 tries the next edge")
            retry = route_multipoint_main(
                pcb_data, net_id, config, obstacles, pad_info,
                attraction_path=attraction_path, state=state,
                _stub_switch_round=_stub_switch_round,
                _deferred_main_edges=frozenset(_deferred),
                _thermal_retry=_thermal_retry)
            if retry is not None:
                retry['iterations'] = retry.get('iterations', 0) + total_iterations
            return retry
        return {'failed': True, 'iterations': total_iterations}
    # Fab-floor via dropped inside a boxed main-edge pad to unblock it (#189);
    # a #535 off-pad escape ships its pad->via stub alongside.
    vias = list(vias) + main_unblock_vias
    segments = list(segments) + main_unblock_segments

    # Same-net drill hole-to-hole gate (#468 doctrine, writer-gap findings
    # 2026-09-01): the path own vias and the net committed barrels are
    # unpriced by the A* (same-net copper is deliberately not an obstacle,
    # but the hole-to-hole floor is net-blind). Decline the edge like the
    # terminal-bridge gate above -- Phase 3 island machinery retries it
    # with its own gate (which blocks the cell and re-asks) rather than
    # shipping a fab defect.
    _h2h_p1 = _same_net_via_drill_pairs(
        vias, [_bv for _bv in pcb_data.vias if _bv.net_id == net_id], config)
    if _h2h_p1:
        _bv, _bo, _bd, _bneed = _h2h_p1[0]
        print(f"  {YELLOW}Phase 1 same-net via pair would violate drill "
              f"hole-to-hole: ({_bv.x:.2f},{_bv.y:.2f}) {_bd:.3f}mm from "
              f"({_bo.x:.2f},{_bo.y:.2f}), need {_bneed:.3f}mm -- failing "
              f"the edge rather than shipping it{RESET}")
        return {'failed': True, 'iterations': total_iterations}

    # Codex M6: finalize net-own via sizing BEFORE thermal scoring so both
    # original and detour candidates are evaluated at their shipped via dimensions.
    _draw_at_own_via(vias, pcb_data, net_id, config, obstacles)

    # GitHub #40/#51: extend thermal spoke / isolated-island guard to Phase 1
    # multi-point main edges so signal vias or inner-layer tracks detour around
    # foreign inner-layer thermal-relieved PTH pads.
    if (not _thermal_retry
            and not config.plan_probe
            and os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') != '0'
            and (vias or any(getattr(sg, 'layer', None) not in ('F.Cu', 'B.Cu') for sg in segments))):
        from plane_fragility import (
            find_starved_foreign_thermals_by_route as _p1_find_st,
            hard_block_thermal_pad_collars as _p1_hb_collars,
            thermal_geom_frozen as _p1_tgf,
        )
        _had_p1_ub = bool(main_unblock_vias or main_unblock_segments)
        _has_p1_uv = hasattr(pcb_data, '_unblock_via_sizes')
        _orig_p1_uv = (
            dict(pcb_data._unblock_via_sizes)
            if _has_p1_uv and getattr(pcb_data, '_unblock_via_sizes', None) is not None
            else None
        )
        # Codex M5: snapshot unblock failure/blame caches before any collar-blocked retry
        _has_p1_vuf = hasattr(pcb_data, '_via_unblock_failed')
        _cur_p1_vuf = getattr(pcb_data, '_via_unblock_failed', None)
        _orig_p1_vuf = set(_cur_p1_vuf) if _cur_p1_vuf is not None else None
        _has_p1_vub = hasattr(pcb_data, '_via_unblock_blame')
        _cur_p1_vub = getattr(pcb_data, '_via_unblock_blame', None)
        _orig_p1_vub = None if _cur_p1_vub is None else dict(_cur_p1_vub)
        if _had_p1_ub:
            _uncommit_unblock_copper(pcb_data, main_unblock_vias, main_unblock_segments)
            _uv_map = getattr(pcb_data, '_unblock_via_sizes', None)
            if isinstance(_uv_map, dict) and main_unblock_vias:
                for _uv in main_unblock_vias:
                    _uv_map.pop(coord.to_grid(_uv.x, _uv.y), None)
        _base_v_len = len(pcb_data.vias)
        _base_s_len = len(pcb_data.segments)
        _accepted_p1_det = False
        try:
            with _p1_tgf(pcb_data):
                _p1_end = _p1_find_st(pcb_data, segments, vias, {net_id}, check_isolated_islands=True)
                if _p1_end:
                    def _p1_dmg(el):
                        return (
                            sum(1 for e in el if e.get('after_spokes', 0) == 0),
                            len(el),
                            sum(max(0, e.get('before_spokes', 0) - e.get('after_spokes', 0)) for e in el),
                        )
                    _orig_rank = _p1_dmg(_p1_end)
                    _lmap_p1 = {lyr: idx for idx, lyr in enumerate(config.layers)}
                    _d_obs = obstacles.clone_fresh()
                    if (getattr(_d_obs, 'set_bga_ball_exempt_net', None) is not None
                            and getattr(_d_obs, 'has_bga_ball_columns', lambda: False)()):
                        _d_obs.set_bga_ball_exempt_net(int(net_id))
                    _eff_w_p1 = max((float(sg.width or 0.0) for sg in segments), default=float(config.track_width))
                    _p1_hb_collars(_d_obs, _p1_end, _lmap_p1, coord, config, _eff_w_p1)
                    if (hasattr(_d_obs, 'is_free_via') and hasattr(_d_obs, 'clear_free_vias')
                            and any(_d_obs.is_free_via(*coord.to_grid(v.x, v.y)) for v in vias)):
                        _d_obs.clear_free_vias()
                        if hasattr(_d_obs, 'add_free_via') and hasattr(_d_obs, 'is_via_blocked'):
                            from kicad_parser import pad_is_plated_through as _p1_is_pth
                            for _op in (pcb_data.pads_by_net.get(net_id) or ()):
                                if _p1_is_pth(_op):
                                    _ogx, _ogy = coord.to_grid(_op.global_x, _op.global_y)
                                    if not _d_obs.is_via_blocked(_ogx, _ogy):
                                        _d_obs.add_free_via(_ogx, _ogy)
                            for _ov in (pcb_data.vias or ()):
                                if _ov.net_id == net_id:
                                    _ogx, _ogy = coord.to_grid(_ov.x, _ov.y)
                                    if not _d_obs.is_via_blocked(_ogx, _ogy):
                                        _d_obs.add_free_via(_ogx, _ogy)
                    _det = _route_multipoint_main_impl(
                        pcb_data, net_id, config, _d_obs, pad_info,
                        attraction_path=attraction_path,
                        state=None,
                        _stub_switch_round=_stub_switch_round,
                        _deferred_main_edges=_deferred_main_edges,
                        _thermal_retry=True,
                    )
                    _det_extra_v = list(pcb_data.vias[_base_v_len:])
                    _det_extra_s = list(pcb_data.segments[_base_s_len:])
                    if _det_extra_v or _det_extra_s:
                        _uncommit_unblock_copper(pcb_data, _det_extra_v, _det_extra_s)
                    if _det and not _det.get('failed'):
                        # _det already finalized via sizes inside _route_multipoint_main_impl (M6)
                        _det_end = _p1_find_st(
                            pcb_data, _det.get('new_segments') or (), _det.get('new_vias') or (),
                            {net_id}, check_isolated_islands=True,
                        )
                        if _p1_dmg(_det_end) < _orig_rank:
                            if _det_extra_v:
                                pcb_data.vias.extend(_det_extra_v)
                            if _det_extra_s:
                                pcb_data.segments.extend(_det_extra_s)
                            if _det_extra_v or _det_extra_s:
                                pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
                            # Codex H5: if original attempt registered main_unblock_vias as
                            # free vias on `obstacles`, rebuild free vias so discarded unblock
                            # cells never survive as phantom free vias!
                            if main_unblock_vias and hasattr(obstacles, 'clear_free_vias'):
                                obstacles.clear_free_vias()
                                if hasattr(obstacles, 'add_free_via') and hasattr(obstacles, 'is_via_blocked'):
                                    from kicad_parser import pad_is_plated_through as _p1_is_pth2
                                    for _op in (pcb_data.pads_by_net.get(net_id) or ()):
                                        if _p1_is_pth2(_op):
                                            _ogx, _ogy = coord.to_grid(_op.global_x, _op.global_y)
                                            if not obstacles.is_via_blocked(_ogx, _ogy):
                                                obstacles.add_free_via(_ogx, _ogy)
                                    for _ov in (pcb_data.vias or ()):
                                        if _ov.net_id == net_id:
                                            _ogx, _ogy = coord.to_grid(_ov.x, _ov.y)
                                            obstacles.add_free_via(_ogx, _ogy)
                            _det['iterations'] = total_iterations + int(_det.get('iterations', 0) or 0)
                            _accepted_p1_det = True
                            return _det
        finally:
            if not _accepted_p1_det:
                _stray_v = list(pcb_data.vias[_base_v_len:])
                _stray_s = list(pcb_data.segments[_base_s_len:])
                if _stray_v or _stray_s:
                    _uncommit_unblock_copper(pcb_data, _stray_v, _stray_s)
                if _had_p1_ub:
                    if main_unblock_vias:
                        pcb_data.vias.extend(main_unblock_vias)
                    if main_unblock_segments:
                        pcb_data.segments.extend(main_unblock_segments)
                    pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
                if _has_p1_uv:
                    pcb_data._unblock_via_sizes = _orig_p1_uv
                elif hasattr(pcb_data, '_unblock_via_sizes'):
                    delattr(pcb_data, '_unblock_via_sizes')
                if _has_p1_vuf:
                    pcb_data._via_unblock_failed = _orig_p1_vuf
                elif hasattr(pcb_data, '_via_unblock_failed'):
                    delattr(pcb_data, '_via_unblock_failed')
                if _has_p1_vub:
                    pcb_data._via_unblock_blame = _orig_p1_vub
                elif hasattr(pcb_data, '_via_unblock_blame'):
                    delattr(pcb_data, '_via_unblock_blame')

    print(f"  Phase 1 routed in {total_iterations} iterations, {len(segments)} segments")

    return {
        'new_segments': segments,
        'new_vias': vias,
        'iterations': total_iterations,
        'path_length': len(path),
        'path': path,
        'is_multipoint': True,
        'multipoint_pad_info': pad_info,
        'routed_pad_indices': {idx_a, idx_b},
        'pad_components': pad_components,  # Zone-connected component for each pad
        # Store main pad positions for Phase 3 tap filtering
        'main_pad_a': (pad_a[3], pad_a[4]),  # (orig_x, orig_y) of first main pad
        'main_pad_b': (pad_b[3], pad_b[4]),  # (orig_x, orig_y) of second main pad
        # Store original segments for identifying meanders in Phase 3
        'original_segments': segments,
        # Store MST edges for Phase 3 (sorted longest first)
        'mst_edges': mst_edges,
        'edge_selection_note': _sel_note,
        # Per-edge guide-corridor waypoint buckets (issue #7), for Phase 3 taps
        'waypoint_buckets': waypoint_buckets,
        # Initial tap stats (Phase 1 connects 2 pads via 1 edge)
        'tap_edges_routed': 1,
        'tap_edges_failed': 0,
        'tap_pads_connected': 2,
        'tap_pads_total': len(pad_info),
    }


def _add_segment_tap_points_incremental(
    tap_points: dict,
    segments: List[Segment],
    coord: GridCoord,
    layer_map: dict,
    num_layers: int,
    vias: List = None,
) -> bool:
    """Incrementally add grid tap points for `segments` and `vias` into `tap_points`.

    Returns True iff any new key was inserted into `tap_points`.
    """
    changed = False
    to_grid = coord.to_grid
    to_float = coord.to_float
    grid_step = coord.grid_step
    for seg in segments:
        layer_idx = layer_map.get(seg.layer, 0)
        sx = seg.start_x
        sy = seg.start_y
        dx = seg.end_x - sx
        dy = seg.end_y - sy
        length = (dx*dx + dy*dy) ** 0.5

        if length < 0.001:
            gx, gy = to_grid(sx, sy)
            key = (gx, gy, layer_idx)
            if key not in tap_points:
                tap_points[key] = (sx, sy)
                changed = True
        else:
            g0 = to_grid(sx, sy)
            g1 = to_grid(seg.end_x, seg.end_y)
            gdx, gdy = g1[0] - g0[0], g1[1] - g0[1]
            f0, f1 = to_float(*g0), to_float(*g1)
            if ((gdx == 0 or gdy == 0 or abs(gdx) == abs(gdy))
                    and abs(sx - f0[0]) <= 1e-6
                    and abs(sy - f0[1]) <= 1e-6
                    and abs(seg.end_x - f1[0]) <= 1e-6
                    and abs(seg.end_y - f1[1]) <= 1e-6):
                num_steps = max(1, abs(gdx), abs(gdy))
            else:
                num_steps = max(1, int(length / grid_step))
            for i in range(num_steps + 1):
                t = i / num_steps
                x = sx + t * dx
                y = sy + t * dy
                gx, gy = to_grid(x, y)
                key = (gx, gy, layer_idx)
                if key not in tap_points:
                    tap_points[key] = (x, y)
                    changed = True

    if vias:
        from geometry_utils import via_copper_layers as _tap_via_cu_layers
        _idx_to_layer = [None] * num_layers
        for _ln, _li in layer_map.items():
            if 0 <= _li < num_layers:
                _idx_to_layer[_li] = _ln
        _ordered_cu = [L for L in _idx_to_layer if L is not None]
        for via in vias:
            gx, gy = to_grid(via.x, via.y)
            vx, vy = via.x, via.y
            if _ordered_cu and getattr(via, 'layers', None):
                _vspan = _tap_via_cu_layers(via, _ordered_cu)
                _v_idxs = [layer_map[L] for L in _vspan if L in layer_map]
            else:
                _v_idxs = list(range(num_layers))
            for layer_idx in _v_idxs:
                key = (gx, gy, layer_idx)
                if key not in tap_points:
                    tap_points[key] = (vx, vy)
                    changed = True
    return changed


def get_all_segment_tap_points(
    segments: List[Segment],
    coord: GridCoord,
    layer_names: List[str],
    vias: List = None
) -> List[Tuple[int, int, int, float, float]]:
    """
    Get all grid points along existing segments and vias as potential tap sources.

    Returns list of (gx, gy, layer_idx, orig_x, orig_y) for each point.
    Points are sampled at grid resolution along each segment; an axial or
    45-degree segment between grid points yields its cells' exact grid
    points (#1291).
    Vias are added on ALL layers (they connect all copper layers).
    Sorted by grid coordinates for deterministic iteration.
    """
    tap_points = {}
    layer_map = build_layer_map(layer_names)
    _add_segment_tap_points_incremental(
        tap_points, segments, coord, layer_map, len(layer_names), vias=vias)
    return sorted([(gx, gy, layer_idx, ox, oy)
                   for (gx, gy, layer_idx), (ox, oy) in tap_points.items()])


def _free_via_cells_on_entry(obstacles, pcb_data, net_id: int, config,
                             main_result: dict) -> Optional[List[Tuple[int, int]]]:
    """The free-via cells `obstacles` holds as route_multipoint_taps starts,
    or None when they cannot all be named.

    Free vias are a plain set with no remove, so the only undo is
    clear_free_vias() and re-adding what was there: the entry set must be
    known exactly. A map handed to this call gets its free vias from the net's
    plated holes and existing vias (_add_free_via_positions, at build or
    prepare time) and from its main route's vias, so those cells are probed,
    and the answer is trusted only when they account for EVERY free via the
    map holds (get_stats()[6]). One more -- a leftover of an earlier route on
    the same map -- and the set cannot be put back in place."""
    coord = GridCoord(config.grid_step)
    cand = set()
    for pad in pcb_data.pads_by_net.get(net_id, []):
        if pad.drill and pad.drill > 0:
            cand.add(coord.to_grid(pad.global_x, pad.global_y))
            hx, hy = getattr(pad, 'hole_x', None), getattr(pad, 'hole_y', None)
            if hx is not None and hy is not None:
                cand.add(coord.to_grid(hx, hy))
    for v in pcb_data.vias:
        if v.net_id == net_id:
            cand.add(coord.to_grid(v.x, v.y))
    for v in main_result.get('new_vias') or ():
        cand.add(coord.to_grid(v.x, v.y))
    held = [c for c in sorted(cand) if obstacles.is_free_via(c[0], c[1])]
    _fvc = obstacles.free_via_count() if hasattr(obstacles, 'free_via_count') else obstacles.get_stats()[6]
    return held if len(held) == _fvc else None


def _restore_tap_scaffolding(obstacles,
                             free_vias: Optional[List[Tuple[int, int]]]) -> None:
    """Take route_multipoint_taps' per-route state off `obstacles` (see its
    contract): the overrides, allowed rects and endpoint exemption are
    emptied, the free-via set is put back to `free_vias`. None = the taps
    routed on a scoped copy, which took their free vias with it; the map's
    own are left as they were."""
    obstacles.clear_source_target_cells()
    obstacles.clear_endpoint_exempt()
    obstacles.clear_allowed_cells()
    if free_vias is None:
        return
    _fvc = obstacles.free_via_count() if hasattr(obstacles, 'free_via_count') else obstacles.get_stats()[6]
    if (_fvc != len(free_vias)
            or not all(obstacles.is_free_via(gx, gy) for gx, gy in free_vias)):
        obstacles.clear_free_vias()
        if free_vias:
            obstacles.add_free_vias_batch(free_vias)


def route_multipoint_taps(
    pcb_data: PCBData,
    net_id: int,
    config: GridRouteConfig,
    obstacles: 'GridObstacleMap',
    main_result: dict,
    global_offset: int = 0,
    global_total: int = 0,
    global_failed: int = 0
) -> Optional[dict]:
    """Phase 3 of a multipoint net (_route_multipoint_taps_impl), with a
    contract on the map: nothing the tap edges stamp on `obstacles` for their
    own searches survives the call, on any exit path, so a caller may route
    anything else on it afterwards, or hand it to a second call, and inherit
    nothing.

    The tap edges route on `obstacles` itself. Each stamp comes off again here:
      * the in-progress via rings (#309), in rung 0 and every populated rung:
        removed exactly, cell by cell. They matter most on the PERSISTENT
        working map (reroute_loop's in-place mode), where
        restore_obstacles_inplace removes only its own same-net-via cells;
      * free vias -- every in-progress via and every #189 unblock via. A free
        via is a zero-cost layer change that also overrides the via-blocked
        veto (router.rs), so one left where no barrel is lets a later search
        drill there through any keep-out. The set is put back to what it held
        on entry;
      * the source/target overrides, the terminal allowed-cell rects (#800)
        and the endpoint exemption: per-route scaffolding that no map builder
        adds (prepare/restore_obstacles_inplace empty them on the working map),
        so they are EMPTY on return;
      * the #908 own-pad lift and the net keep-outs: released.
    Until this, the free vias, the allowed rects and the last edge's overrides
    stayed behind: the Phase-3 stub-switch retry, while it was handed the first
    pass's map, started from that pass's leftovers.

    When the entry free-via set cannot be named (_free_via_cells_on_entry),
    the taps route on a scoped copy instead -- exact by construction, at the
    price of one map clone -- and the map's own free vias are left as they
    were; the scaffolding above is still emptied. The routes themselves are
    the same either way. Measured on glasgow_revC's release chain: 5 of 399
    calls took the copy, each a reroute whose main route had run the #189
    via-in-pad unblock on the same map (an unblock via registered there and
    not committed to pcb_data is a free via no probe here can name)."""
    ring_cells: list = []
    # Ledger-only (KICAD_OBSTACLE_LEDGER=1): checks the contract above on
    # whatever map this is, which the ref-count ledger cannot (it books only
    # the working map, and only ref-counted cells).
    from obstacle_cache import ledger_scaffold_begin, ledger_scaffold_end
    _audit = ledger_scaffold_begin(obstacles)
    # #908: Phase 3 routes on a map built elsewhere, which had neither
    # prepare's lift nor the single-net bake -- so a footprint's own copper
    # sealed the pad it was drawn around here even when every other path was
    # correct. Idempotent, and released on every exit beside the via rings.
    from routing_context import ensure_own_pad_lift, release_own_pad_lift
    _oplift = ensure_own_pad_lift(obstacles, pcb_data, net_id)
    # #1228: the via rungs the rings reach -- those that already hold copper,
    # snapshotted once so the removal below hits exactly what was stamped.
    # An EMPTY rung (the #568 small rung of a map with no net cache) falls
    # back to rung 0, which carries the rings; stamping the rings into it
    # made them its ONLY entries, and a rung-1 search then saw no foreign
    # copper at all.
    try:
        from obstacle_map import populated_via_rungs
        ring_rungs = tuple(populated_via_rungs(obstacles))
    except ImportError:
        ring_rungs = ()
    free_vias = _free_via_cells_on_entry(obstacles, pcb_data, net_id, config,
                                         main_result)
    result = None
    # Net-filtered keep-outs binding this net, removed on every exit.
    from net_keepouts import stamp as _nk_stamp
    from si_enforce import mounting_hole_keepout_stamp as _mh_stamp
    try:
        with _nk_stamp(obstacles, pcb_data, (net_id,), config), _mh_stamp(obstacles, pcb_data, net_id, config), _bga_ball_column_exempt(obstacles, net_id):
            # The scoped copy is taken AFTER the lift and the keep-outs: the
            # #977 lift registry is keyed by map, so a copy taken first would
            # be lifted a second time.
            work = obstacles if free_vias is not None else obstacles.clone()
            result = _route_multipoint_taps_impl(
                pcb_data, net_id, config, work, main_result,
                global_offset, global_total, global_failed, ring_cells, ring_rungs)
            return result
    finally:
        release_own_pad_lift(obstacles, net_id, _oplift)
        if ring_cells and free_vias is not None:   # in place (a copy took its rings with it)
            _rc = np.array(ring_cells, dtype=np.int32)
            obstacles.remove_blocked_vias_batch(_rc)
            for _r in ring_rungs:   # the same rungs the rings were stamped into
                obstacles.remove_blocked_vias_rung_batch(_r, _rc)
        _restore_tap_scaffolding(obstacles, free_vias)
        ledger_scaffold_end(_audit, obstacles, pcb_data, net_id, config,
                            result or main_result)


def inprogress_via_ring_cells(v, net_id: int, config: GridRouteConfig,
                              coord: GridCoord) -> List[Tuple[int, int]]:
    """Via-block cells around an IN-PROGRESS via `v` of `net_id` (a via this
    net's main route or an earlier tap edge just placed, not yet in pcb_data),
    so a later edge of the same net cannot drop a second via too close to it.

    The radius is ``obstacle_map.same_net_via_ring_mm``: the larger of the
    copper via-via spacing and the drill hole-to-hole minimum (#1070 -- the
    copper term alone is SMALLER on fine vias: 0.25/0.15, clearance 0.09,
    h2h 0.3 gives 0.34 vs 0.45), grown by the via's sub-grid offset so the
    spacing holds from its TRUE centre, not its rounded cell (#70). The via's
    own cell is left out so a later edge can still REUSE the barrel."""
    from obstacle_map import same_net_via_ring_mm
    vgx, vgy = coord.to_grid(v.x, v.y)
    off_cells = math.hypot(v.x - vgx * coord.grid_step,
                           v.y - vgy * coord.grid_step) / coord.grid_step
    radius = (same_net_via_ring_mm(config, net_id, getattr(v, 'drill', 0.0) or 0.0)
              * coord.inv_step) + off_cells
    rng = int(math.ceil(radius))
    radius_sq = radius * radius
    return [(vgx + ex, vgy + ey)
            for ex in range(-rng, rng + 1) for ey in range(-rng, rng + 1)
            if 0 < ex * ex + ey * ey <= radius_sq]


def _route_multipoint_taps_impl(
    pcb_data: PCBData,
    net_id: int,
    config: GridRouteConfig,
    obstacles: 'GridObstacleMap',
    main_result: dict,
    global_offset: int = 0,
    global_total: int = 0,
    global_failed: int = 0,
    _ring_cells: list = None,
    _ring_rungs: tuple = ()
) -> Optional[dict]:
    """
    Route the remaining MST edges for a multi-point net.

    This is Phase 3 of multi-point routing - called AFTER length matching
    has been applied to the main route. It routes the remaining MST edges
    in order of length (longest first), connecting unrouted pads to the
    growing routed network.

    Args:
        pcb_data: PCB data
        net_id: Net ID to route
        config: Grid routing configuration
        obstacles: Pre-built obstacle map (should include length-matched segments)
        main_result: Result from route_multipoint_main() with meanders applied

    Returns:
        Updated result dict with tap segments/vias added, or None on failure
    """
    if GridRouter is None:
        print("  GridRouter not available")
        return None

    # #658 power discipline: Phase-3 tap/MST-edge routing is the bulk of a
    # power net's copper (measured: 65 of 82 segments) and previously
    # bypassed the SE loop's per-net config chain -- the leak that kept
    # power trunks on forbidden layers. Same soft override as the loop.
    from global_plan import power_layer_config
    config = power_layer_config(config, config, net_id)
    # Layer-suggestion seam (Phase B 3.3): same soft per-net layer-cost tax
    # as the SE loop, so tap edges also prefer the plan's suggested layer.
    from global_planner.layer_suggestion import apply_layer_suggestion
    config = apply_layer_suggestion(config, config, net_id)

    pad_info = main_result['multipoint_pad_info']
    routed_indices = set(main_result['routed_pad_indices'])
    mst_edges = main_result.get('mst_edges', [])
    pad_components = main_result.get('pad_components', {i: i for i in range(len(pad_info))})
    waypoint_buckets = main_result.get('waypoint_buckets', {})  # per-edge corridor waypoints

    # Build set of "routed components" - components with at least one explicitly routed pad
    # Pads in zone-connected components are effectively routed if any pad in that component is routed
    routed_components = {pad_components.get(idx, idx) for idx in routed_indices}

    # Get the current segments (which may have meanders from length matching)
    all_segments = list(main_result['new_segments'])
    all_vias = list(main_result.get('new_vias', []))
    _tap_layer_map = build_layer_map(config.layers)
    _incr_seg_taps = {}
    _incr_via_taps = {}
    _incr_seg_n = 0
    _incr_via_n = 0
    _incr_sorted_taps = []
    _incr_base_sources = []
    _incr_base_map = {}

    coord = GridCoord(config.grid_step)
    layer_names = config.layers

    # Cells needing NO new via on a layer change: same-net through-hole pads and
    # same-net vias (each already connects all layers). Seeding with the net's
    # current vias (the main edge + pre-existing) and updating it as each tap edge
    # places vias lets a later edge REUSE a via the main edge already dropped at
    # the same cell, instead of stacking a second coincident one (EPHY_TX_N).
    through_hole_positions = set(get_same_net_through_hole_positions(pcb_data, net_id, config))
    from obstacle_map import via_stops_short
    for _v in pcb_data.vias:
        if _v.net_id == net_id and not via_stops_short(_v, pcb_data):
            through_hole_positions.add(coord.to_grid(_v.x, _v.y))

    # In-progress vias (this net's main + earlier tap edges) are NOT yet in
    # pcb_data, so the per-net obstacle clone doesn't know about them. Register
    # each one in the live map so a LATER edge (1) REUSES it as a zero-cost free
    # via when its path lands on the cell, and (2) cannot drop a SECOND via within
    # hole-to-hole of it. Without this, a later branch dropped a via a sub-mm away
    # -- the VTT multipoint junction double-via (hole_to_hole DRC). The ring skips
    # the via's own cell so reuse stays open (sized by inprogress_via_ring_cells).
    # Both are for THIS call's edges only: route_multipoint_taps takes the free
    # vias and the rings off the map again on return.

    def _register_inprogress_via(v):
        vgx, vgy = coord.to_grid(v.x, v.y)
        obstacles.add_free_via(vgx, vgy)
        for cgx, cgy in inprogress_via_ring_cells(v, net_id, config, coord):
            obstacles.add_blocked_via(cgx, cgy)
            # #568/#530 MIRROR: a search at rung r >= 1 trusts ONLY that
            # rung's map for dynamic copper, so without this it could drop a
            # via inside the ring of a via this very net just placed -- a
            # real same-net hole-to-hole violation. Only the rungs that hold
            # copper (the wrapper's snapshot, #1228); the wrapper's finally
            # removes from exactly those (#309).
            for _r in _ring_rungs:
                obstacles.add_blocked_via_rung(_r, cgx, cgy)
            # Ref-counted raw add: the wrapper removes these on exit so they
            # can't leak into a persistent working map (#309).
            if _ring_cells is not None:
                _ring_cells.append((cgx, cgy))

    for _v in all_vias:
        _register_inprogress_via(_v)

    # #545 F1/F2: Phase 3 gets the SAME island machinery Phase 1 has. Tap
    # sources used to be only the copper Phase 1 just created plus the single
    # src_pad cell -- every pre-existing fanout stub, prior-pass partial
    # route and existing via of the routed islands was invisible, so taps
    # re-walked copper that already exists (the WL_SDIO_D1 class; the
    # island-launch fix at Phase 1 was never applied here). Tap TARGETS were
    # one cell on one layer -- a tap landing on an existing island could only
    # hit its representative point. Per-component cell->owner maps, computed
    # once (the same get_all_segment_tap_points machinery Phase 1 uses; vias
    # from the graph's authoritative membership, #545 F9). Sources take only
    # ROUTED components' islands (#189: launching from an unconnected island
    # would join the target to that island and mark it routed while the base
    # stays split); targets take exactly the TARGET pad's own island. This
    # subsumes the old phase-1-exhausted-only seeding (#348) -- the islands
    # are seeded on that branch unconditionally, as before.
    from connectivity import get_terminal_component_info
    _p3_comps, _p3_copper, _p3_segs_by_comp, _p3_vias_by_comp = \
        get_terminal_component_info(pcb_data, net_id, pad_info)
    _p3_island_cells: Dict[int, Dict] = {}
    for _cid, _segs in _p3_segs_by_comp.items():
        _pts = get_all_segment_tap_points(_segs, coord, layer_names,
                                          vias=_p3_vias_by_comp.get(_cid, []))
        # Keyed by cell, valued by the OWNER float point (Phase 3's
        # tap_point_map / end-weld contract: weld to the owner of the cell
        # the router actually used, never to a distant anchor).
        _p3_island_cells[_cid] = {(p[0], p[1], p[2]): (p[3], p[4])
                                  for p in _pts}
    # POUR-LAUNCH ladder v3 (#544/#562): fill-region launch cells, keyed by
    # the SAME component-id space the lookups below use -- which in Phase 3
    # is the FRESH labeling (_p3_comps), NOT Phase 1's pad_components.
    # Component ids are union-find roots over graph point ids, so committing
    # Phase-1 copper rewrites the whole id space; keying these cells with the
    # stale map made them either invisible here (every lookup below goes
    # through _p3_comps) or, on a numeric collision, attached to the WRONG
    # island -- the df55059 class, one function over. Sources union across
    # routed_components as the tree grows (#545 F1), so a joined region's
    # fill becomes launchable for every later edge.
    _pl_cells = _pour_launch_region_cells(
        pcb_data, net_id, pad_info, _p3_comps, layer_names, coord,
        _p3_island_cells, config)
    _pl_added = 0
    for _cid, _cmap in _pl_cells.items():
        _cells = _p3_island_cells.setdefault(_cid, {})
        for _k, _v in _cmap.items():
            if _k not in _cells:
                _cells[_k] = _v
                _pl_added += 1
    if _pl_added:
        print(f"  POUR-LAUNCH v3: +{_pl_added} region-laddered target(s) "
              f"across {len(_pl_cells)} component(s) (phase 3)")
    _p3_use_islands = bool(_p3_island_cells) and (
        env_knobs.ISLAND_LAUNCH or main_result.get('phase1_exhausted'))
    if _p3_use_islands and main_result.get('phase1_exhausted'):
        _n_cells = sum(len(_m) for _c, _m in _p3_island_cells.items())
        print(f"  Seeding tap sources from the base island's existing "
              f"copper ({_n_cells} cell(s) across "
              f"{len(_p3_island_cells)} island(s))")

    # Get remaining MST edges (skip the first one which was routed in Phase 1)
    # MST edges are already sorted longest-first
    remaining_edges = mst_edges[1:] if len(mst_edges) > 1 else []

    if not remaining_edges:
        print(f"  No remaining MST edges to route in Phase 3")
        return main_result

    print(f"  Multi-point net Phase 3: routing {len(remaining_edges)} remaining MST edges (longest first)")

    # Calculate vertical attraction parameters
    attraction_radius_grid = coord.to_grid_dist(config.vertical_attraction_radius) if config.vertical_attraction_radius > 0 else 0
    attraction_bonus = config.cell_cost(config.vertical_attraction_cost) if config.vertical_attraction_cost > 0 else 0

    router = GridRouter(via_cost=config.via_cost_units(), h_weight=config.heuristic_weight,
                        turn_cost=config.turn_cost_units(), via_proximity_cost=config.via_proximity_cost_int(),
                        vertical_attraction_radius=attraction_radius_grid,
                        vertical_attraction_bonus=attraction_bonus,
                        layer_costs=_effective_layer_costs(pcb_data, config, net_id),
                        proximity_heuristic_cost=0,  # Set per-route below
                        layer_direction_preferences=config.get_layer_direction_preferences(),
                        direction_preference_cost=config.effective_direction_preference_cost())
    _configure_pro_router_features(router, config, pcb_data=pcb_data, net_id=net_id)

    # Per-layer fractional track margins (#156): exact extra half-width over
    # the stamps' reserve, no ceil, no +1 (see track_margins_for_net).
    track_margin = config.track_margins_for_net(net_id)

    total_iterations = 0

    # Route remaining MST edges in order (longest first)
    # Each edge connects a routed pad to an unrouted pad
    edges_routed = 0
    failed_edges = set()  # Track edges that failed to route
    failed_edge_blocking = {}  # edge_key -> (blocked_cells, tgt_xy, {'fwd','bwd','extra'} dir split)
    _h2h_declines = {}  # edge_key -> same-net drill-gate retries (#468 gate below)
    fallback_attempted = set()  # Pads attempted directly after their MST edge chain failed
    max_passes = len(remaining_edges) * 2 + len(pad_info)  # Safety limit

    # Precompute loop-invariant Phase-3 layer lookup structures & cached per-pad
    # layer indices (avoids O(E * P * V) rescanning of pcb_data.vias on 100-300 pad nets).
    from net_queries import expand_pad_layers as _p3_expand_pad_layers
    from geometry_utils import via_copper_layers as _p3_via_copper_layers
    _p3_lc = _effective_layer_costs(pcb_data, config, net_id)
    _p3_board_cu = list(
        getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', None) or layer_names
    )
    _p3_layer_to_idx = {L: i for i, L in enumerate(layer_names)}
    _p3_pad_base_names = {}
    _p3_via_sig = None
    _p3_net_vias = []
    _p3_pad_idx_cache = {}

    def _p3_refresh_net_vias():
        nonlocal _p3_via_sig, _p3_net_vias
        _pv_list = getattr(pcb_data, 'vias', None) or ()
        _sig = (len(_pv_list), len(all_vias), getattr(pcb_data, '_copper_epoch', 0))
        if _sig != _p3_via_sig:
            _p3_via_sig = _sig
            _p3_net_vias = [v for v in _pv_list if v.net_id == net_id] + list(all_vias)
            _p3_pad_idx_cache.clear()

    def _exact_pad_layer_indices(pad_obj, fallback_idx):
        _ckey = (id(pad_obj), fallback_idx)
        _hit = _p3_pad_idx_cache.get(_ckey)
        if _hit is not None:
            return _hit
        reach_names = set()
        if pad_obj is not None:
            _base = _p3_pad_base_names.get(id(pad_obj))
            if _base is None:
                if pad_is_plated_through(pad_obj):
                    _base = frozenset(_p3_expand_pad_layers(getattr(pad_obj, 'layers', None) or ('*.Cu',), _p3_board_cu))
                else:
                    _base = frozenset(_p3_expand_pad_layers(getattr(pad_obj, 'layers', None) or (), _p3_board_cu))
                _p3_pad_base_names[id(pad_obj)] = _base
            reach_names.update(_base)
            # Add exact physical span ONLY for a same-net via centered at
            # the pad center (<= 0.05mm, matching _pad_all_layer_reach).
            _px, _py = pad_obj.global_x, pad_obj.global_y
            for _pv in _p3_net_vias:
                if abs(_pv.x - _px) <= 0.05 and abs(_pv.y - _py) <= 0.05:
                    if math.hypot(_pv.x - _px, _pv.y - _py) <= 0.05:
                        _vspan = set(_p3_via_copper_layers(_pv, _p3_board_cu))
                        if _vspan & reach_names:
                            reach_names.update(_vspan)
        idxs = []
        for _ln in reach_names:
            _li = _p3_layer_to_idx.get(_ln)
            if _li is not None and not (_li < len(_p3_lc) and _p3_lc[_li] < 0):
                idxs.append(_li)
        if not idxs and fallback_idx is not None and 0 <= fallback_idx < len(layer_names):
            if not (fallback_idx < len(_p3_lc) and _p3_lc[fallback_idx] < 0):
                idxs.append(fallback_idx)
        res = sorted(set(idxs))
        _p3_pad_idx_cache[_ckey] = res
        return res

    mst_attempts = 0
    for pass_num in range(max_passes):
        if len(routed_indices) == len(pad_info):
            break  # All pads connected

        # Find an edge that connects routed to unrouted (skip failed edges)
        edge_to_route = None
        is_fallback_edge = False
        for edge in remaining_edges:
            idx_a, idx_b, length = edge
            edge_key = (min(idx_a, idx_b), max(idx_a, idx_b))
            if edge_key in failed_edges:
                continue

            # Check if pad is effectively routed (either explicitly or via zone-connected component)
            a_component = pad_components.get(idx_a, idx_a)
            b_component = pad_components.get(idx_b, idx_b)
            a_routed = idx_a in routed_indices or a_component in routed_components
            b_routed = idx_b in routed_indices or b_component in routed_components

            if a_routed and not b_routed:
                edge_to_route = (idx_a, idx_b, length)  # Route from a to b
                break
            elif b_routed and not a_routed:
                edge_to_route = (idx_b, idx_a, length)  # Route from b to a
                break

        if edge_to_route is None:
            # Fallback: a failed MST edge orphans its entire downstream
            # subtree - those pads' edges are never eligible because their
            # source side never becomes routed. Since tap routing launches
            # from ALL existing copper anyway (the MST edge is only an
            # ordering), attempt each orphaned pad directly once. Even when
            # the attempt fails, its blocked frontier feeds the Phase 3
            # rip-up analysis with the pads' ACTUAL blockers (issues
            # #101/#103: previously a walled-off region produced no frontier
            # data at all, so nothing was ever ripped).
            best = None
            for i in range(len(pad_info)):
                if i in routed_indices or pad_components.get(i, i) in routed_components:
                    continue
                if i in fallback_attempted:
                    continue
                xi, yi = pad_info[i][3], pad_info[i][4]
                for j in routed_indices:
                    d = abs(xi - pad_info[j][3]) + abs(yi - pad_info[j][4])
                    if best is None or d < best[2]:
                        best = (j, i, d)
            if best is not None:
                fallback_attempted.add(best[1])
                edge_to_route = best
                is_fallback_edge = True
                print(f"    Fallback: attempting orphaned pad {best[1]} directly from connected copper")

        if edge_to_route is None:
            # Count effectively unrouted pads (not in routed_indices AND not in a routed component)
            unrouted_pads = sum(1 for i in range(len(pad_info))
                               if i not in routed_indices and pad_components.get(i, i) not in routed_components)
            if unrouted_pads > 0:
                print(f"  {YELLOW}Warning: {unrouted_pads} pad(s) not connected ({len(failed_edges)} MST edge(s) failed){RESET}")
            break

        src_idx, tgt_idx, edge_len = edge_to_route

        src_pad = pad_info[src_idx]
        tgt_pad = pad_info[tgt_idx]

        # Show progress: [current/total] with failure count (global across all nets).
        # Fallback orphaned-pad attempts are labeled separately so the MST numerator
        # never exceeds global_total (GitHub #5).
        total_failed = global_failed + len(failed_edges)
        fail_str = f" ({total_failed} failed)" if total_failed > 0 else ""
        if is_fallback_edge:
            print(f"    [fallback #{len(fallback_attempted)}]{fail_str} Routing orphaned pad: pad {src_idx} -> pad {tgt_idx} (length={edge_len:.2f}mm) target=({tgt_pad[3]:.2f}, {tgt_pad[4]:.2f})")
        else:
            mst_attempts += 1
            current_global = min(global_offset + mst_attempts, global_total) if global_total > 0 else (global_offset + mst_attempts)
            print(f"    [{current_global}/{global_total}]{fail_str} Routing MST edge: pad {src_idx} -> pad {tgt_idx} (length={edge_len:.2f}mm) target=({tgt_pad[3]:.2f}, {tgt_pad[4]:.2f})")

        # Get target pad coordinates
        tgt_x, tgt_y = tgt_pad[3], tgt_pad[4]

        # Incrementally update tap points along newly added segments/vias
        # (bit-identical to get_all_segment_tap_points, avoiding O(N^2) rescanning
        # on 100+ pad nets).
        if len(all_segments) < _incr_seg_n or len(all_vias) < _incr_via_n:
            _incr_seg_taps.clear()
            _incr_via_taps.clear()
            _incr_seg_n = 0
            _incr_via_n = 0
            _incr_sorted_taps = []
            _incr_base_sources = []
            _incr_base_map = {}
        if len(all_segments) > _incr_seg_n or len(all_vias) > _incr_via_n:
            _seg_dirty = _add_segment_tap_points_incremental(
                _incr_seg_taps,
                all_segments[_incr_seg_n:],
                coord,
                _tap_layer_map,
                len(layer_names),
                vias=None,
            ) if len(all_segments) > _incr_seg_n else False
            _via_dirty = _add_segment_tap_points_incremental(
                _incr_via_taps,
                [],
                coord,
                _tap_layer_map,
                len(layer_names),
                vias=all_vias[_incr_via_n:],
            ) if len(all_vias) > _incr_via_n else False
            _incr_seg_n = len(all_segments)
            _incr_via_n = len(all_vias)
            if _seg_dirty or _via_dirty:
                # Segment tap points strictly take precedence over vias (exact
                # parity with get_all_segment_tap_points which scans all segments
                # before any vias).
                _merged_taps = dict(_incr_via_taps)
                _merged_taps.update(_incr_seg_taps)
                _incr_sorted_taps = sorted(
                    [(gx, gy, layer_idx, ox, oy)
                     for (gx, gy, layer_idx), (ox, oy) in _merged_taps.items()]
                )
                _incr_base_sources = [
                    (gx, gy, layer_idx) for gx, gy, layer_idx, _, _ in _incr_sorted_taps
                ]
                _incr_base_map = {
                    (gx, gy, layer_idx): (ox, oy, layer_names[layer_idx])
                    for gx, gy, layer_idx, ox, oy in _incr_sorted_taps
                }

        # Always include the designated source pad position as a potential source
        # This is critical for zone-connected pads that have no segments to them yet
        src_x, src_y = src_pad[3], src_pad[4]
        src_gx, src_gy = coord.to_grid(src_x, src_y)
        src_pad_obj = src_pad[5]

        # Build initial tap point map from segment/via tap points
        if _incr_base_sources:
            sources = list(_incr_base_sources)
            tap_point_map = dict(_incr_base_map)
        else:
            sources = []
            tap_point_map = {}

        # Refresh cached per-net via list only when board/tap vias changed
        _p3_refresh_net_vias()

        # Add source pad position on its exact reachable routable layers
        for layer_idx in _exact_pad_layer_indices(src_pad_obj, src_pad[2]):
            key = (src_gx, src_gy, layer_idx)
            if key not in tap_point_map:
                sources.append(key)
                tap_point_map[key] = (src_x, src_y, layer_names[layer_idx])

        # Also expose EVERY already-routed multi-layer pad (plated TH or pad
        # with contacting same-net via) on its EXACT reachable routable layers
        # as a 0-via tap launch/landing point!
        for _ridx in sorted(routed_indices):
            if _ridx == src_idx:
                continue
            _rpad = pad_info[_ridx]
            _r_idxs = _exact_pad_layer_indices(_rpad[5], _rpad[2])
            if len(_r_idxs) < 2:
                continue
            _rgx, _rgy, _, _rx, _ry, _ = _rpad
            for layer_idx in _r_idxs:
                key = (_rgx, _rgy, layer_idx)
                if key not in tap_point_map:
                    sources.append(key)
                    tap_point_map[key] = (_rx, _ry, layer_names[layer_idx])

        # #545 F1: every cell of every ROUTED component's existing island is
        # a legal launch (its stubs, trunks, vias on all layers), exactly
        # like Phase 1's island-wide launch. Restricted to routed components
        # (#189). sorted() for GUI/CLI order-independence.
        # The ids MUST come from the same labeling that keys
        # _p3_island_cells: `routed_components` is Phase-1's labeling, and
        # get_terminal_component_info renumbers densely after Phase-1 copper
        # merges pads -- indexing the fresh map with the stale ids collided
        # a routed pad's old singleton label with an UNROUTED island's fresh
        # label, seeding sources on the target's own island. A* then popped
        # a source that was the goal on iteration 1 and credited a
        # zero-length phantom "routed" edge -- the exact #189 violation this
        # branch guards against (test_432 scenario C: 2/0 edges where the
        # truth was 1/1, and on real boards a suppressed failure record).
        if _p3_use_islands:
            for _cid in sorted({_p3_comps.get(i, i) for i in routed_indices}):
                _isl = _p3_island_cells.get(_cid)
                if not _isl:
                    continue
                for _cell, _owner in _isl.items():
                    if _cell not in tap_point_map:
                        sources.append(_cell)
                        tap_point_map[_cell] = (_owner[0], _owner[1],
                                                layer_names[_cell[2]])

        if not sources:
            print(f"      ERROR: No sources available for routing")
            continue

        # Targets on the pad's exact reachable routable layers (handles TH,
        # SMD, and blind/micro vias accurately -- Codex R1 P1 #1)
        tgt_gx, tgt_gy = tgt_pad[0], tgt_pad[1]
        tgt_pad_obj = tgt_pad[5]
        _tgt_l_idxs = _exact_pad_layer_indices(tgt_pad_obj, tgt_pad[2])
        if _tgt_l_idxs:
            targets = [(tgt_gx, tgt_gy, layer_idx) for layer_idx in _tgt_l_idxs]
        else:
            targets = [(tgt_gx, tgt_gy, tgt_pad[2])]

        # #545 F2: the TARGET pad's whole island is a legal landing -- a tap
        # reaching any cell of the island connects the component (the pad is
        # on it by the graph's own membership). The old single-cell,
        # single-layer target made the rip ladder rip neighbours a better
        # landing set would never have needed. The end-weld below maps a
        # landing cell back to ITS owner point, never the distant pad centre.
        _tgt_isl = {}
        if _p3_use_islands:
            # Same ID-space rule as the source seeding above: look the
            # target's island up through the FRESH labeling, not Phase-1's
            # pad_components (the stale id usually missed entirely, so #545
            # F2 target-island landing silently never worked).
            _tgt_isl = _p3_island_cells.get(
                _p3_comps.get(tgt_idx, tgt_idx), {})
            if _tgt_isl:
                _tset = set(targets)
                for _cell in _tgt_isl:
                    if _cell not in _tset:
                        targets.append(_cell)
                        _tset.add(_cell)

        # Mark source/target cells -- THIS edge's only (_SCOPE_OVERRIDES_NOTE).
        if hasattr(obstacles, 'set_source_target_cells_batch'):
            obstacles.set_source_target_cells_batch(sources + targets)
        else:
            obstacles.clear_source_target_cells()
            for gx, gy, layer in sources + targets:
                obstacles.add_source_target_cell(gx, gy, layer)

        # Add allowed cells around target to escape blocked areas
        allow_radius = 5
        tgt_gx, tgt_gy = tgt_pad[0], tgt_pad[1]
        obstacles.add_allowed_rect(tgt_gx - allow_radius, tgt_gy - allow_radius,
                                   tgt_gx + allow_radius, tgt_gy + allow_radius)  # #800

        # Check which proximity zones the endpoints are in for precise heuristic estimate
        if hasattr(obstacles, 'check_zones_batch'):
            src_in_stub, src_in_bga = obstacles.check_zones_batch(sources)
            tgt_in_stub, tgt_in_bga = obstacles.check_zones_batch(targets)
        else:
            src_in_stub = any(obstacles.get_stub_proximity_cost(gx, gy) > 0 for gx, gy, _ in sources)
            src_in_bga = any(obstacles.is_in_bga_proximity(gx, gy) for gx, gy, _ in sources)
            tgt_in_stub = any(obstacles.get_stub_proximity_cost(gx, gy) > 0 for gx, gy, _ in targets)
            tgt_in_bga = any(obstacles.is_in_bga_proximity(gx, gy) for gx, gy, _ in targets)
        prox_h_cost = config.get_proximity_heuristic_for_zones(src_in_stub, src_in_bga, tgt_in_stub, tgt_in_bga)
        router.set_proximity_heuristic_cost(prox_h_cost)
        if config.verbose:
            zones = []
            if src_in_stub: zones.append("src:stub")
            if src_in_bga: zones.append("src:bga")
            if tgt_in_stub: zones.append("tgt:stub")
            if tgt_in_bga: zones.append("tgt:bga")
            print(f"      proximity_heuristic_cost={prox_h_cost} zones=[{', '.join(zones) if zones else 'none'}]")

        # Route from ANY tap point to target - router finds shortest path
        # Use probe routing helper to detect stuck directions early
        tap_start_time = time.time()

        _via_conflict_extra = []
        # C5 parity for taps (#424): the tap edge's TARGET pad pays full stub
        # proximity on its final approach cells if a foreign stub sits beside
        # it -- single-ended routes got the endpoint exemption, tap edges
        # never did. Replaced per edge; cleared after the loop.
        obstacles.set_endpoint_exempt(
            [(t[0], t[1]) for t in targets[:8]],
            coord.to_grid_dist(config.track_width + config.clearance))

        # Hold this edge's search diagnostics until its outcome is known:
        # the via-in-pad rescue below often turns a stalled edge into a
        # routed one, and then nothing needs explaining.
        with deferred_diagnostics(config) as _edge_diag:
            (path, tap_iterations, forward_blocked, backward_blocked, reversed_tap_path,
             _, _, necked_down, uniform_width, unblock_vias,
             unblock_segments) = _route_with_via_unblock(
                router, obstacles, config, sources, targets, track_margin,
                pcb_data, net_id, print_prefix="      ", direction_labels=("forward", "backward"),
                waypoints=waypoint_buckets.get(frozenset((src_idx, tgt_idx)), []),
                same_net_inprogress_vias=all_vias
            )

            if path is None:
                # Multipoint parity rung (#424): the #189 unblock inside the
                # wrapper fires only on the walled-in signature (probe stuck
                # BELOW its limit); a CONGESTION failure burns the full budget
                # and is never offered the via a human would drop (ottercast
                # R86: both pads of a series resistor stranded in the U1 pocket
                # while the net routes fine alone). Place a validated fab-floor
                # via in the target pad UNCONDITIONALLY and retry once at the
                # probe budget; the memoisation cache in _place_shrunk_via_in_pad
                # keeps repeated failures cheap.
                _pad_obj = pad_info[tgt_idx][5] if len(pad_info[tgt_idx]) > 5 else None
                # Real pads only: tap targets can be _EndpointStub pseudo-pads
                # (mid-trace tap points) -- no copper of their own to via into.
                if getattr(_pad_obj, 'component_ref', None) is None:
                    _pad_obj = None
                _r189 = (_place_shrunk_via_in_pad(_pad_obj, obstacles, config,
                                                  pcb_data, net_id, coord, layer_names)
                         if _pad_obj is not None and not getattr(_pad_obj, 'drill', 0)
                         else None)
                if _unblock_debug():
                    _pname = (f"{_pad_obj.component_ref}.{_pad_obj.pad_number}"
                              if _pad_obj is not None else "NO-PAD-OBJ")
                    print(f"      TAP-RESCUE rung: tgt {_pname} -> "
                          f"{'placed' if _r189 else 'DECLINED'}")
                if _r189 is None and _pad_obj is not None:
                    # Rip-integrated terminal access (#424): name the copper the
                    # validator saw and feed it to the rip cascade as synthetic
                    # frontier cells (see _pad_via_conflict_cells).
                    _via_conflict_extra = _pad_via_conflict_cells(
                        pcb_data, _pad_obj, config, coord, layer_names)
                    if _unblock_debug() and _via_conflict_extra:
                        print(f"      TAP-RESCUE rung: {len(_via_conflict_extra)} "
                              f"conflict cell(s) fed to rip attribution")
                if _r189 is not None:
                    _via189, (_vgx, _vgy), _pli, _stub189 = _r189
                    _rings189 = []
                    _register_unblock_via(obstacles, _vgx, _vgy, layer_names,
                                          _via189, net_id, config, coord,
                                          _rings189)
                    _retry_cfg = replace(config, max_iterations=config.max_probe_iterations)
                    _tgts2 = list(targets) + [(_vgx, _vgy, li)
                                              for li in range(len(layer_names))]
                    try:
                        (path, _it2, _fb2, _bb2, reversed_tap_path, _, _,
                         necked_down, uniform_width) = _route_main_connection(
                            router, obstacles, _retry_cfg, sources, _tgts2,
                            track_margin, pcb_data, net_id, print_prefix="      ")
                    finally:
                        # A kept via gets its lasting ring as this edge's
                        # in-progress via (_register_inprogress_via below).
                        _release_unblock_via_rings(obstacles, _rings189)
                    total_iterations += _it2
                    if path is not None:
                        unblock_vias = list(unblock_vias) + [_via189]
                        unblock_segments = list(unblock_segments) + _stub189
                        # #803: same as the _route_with_via_unblock keep-path --
                        # commit the kept copper to pcb_data NOW. _register_
                        # unblock_via above is purely permissive, and this via is
                        # not in pcb_data until the tap result commits, so until
                        # then it blocks nobody and a foreign track routes
                        # through it. add_route_to_pcb_data dedupes by id()
                        # (#195), so the caller's later commit skips these.
                        if not getattr(config, 'plan_probe', False):
                            _hv = {id(v) for v in pcb_data.vias}
                            if id(_via189) not in _hv:
                                pcb_data.vias.append(_via189)
                            _hs = {id(sg) for sg in pcb_data.segments}
                            for _sg in _stub189:
                                if id(_sg) not in _hs:
                                    pcb_data.segments.append(_sg)
                            pcb_data._copper_epoch = getattr(
                                pcb_data, '_copper_epoch', 0) + 1
                        print(f"      {GREEN}TAP PAD-VIA RESCUE: edge routed after "
                              f"unconditional via-in-pad at "
                              f"{_pad_obj.component_ref}.{_pad_obj.pad_number}{RESET}")

        # If path was found in reverse direction, reverse it so it goes sources -> targets
        if path is not None and reversed_tap_path:
            path = list(reversed(path))

        # Combine blocked cells from both directions for rip-up analysis
        blocked_cells = forward_blocked + backward_blocked

        tap_elapsed = time.time() - tap_start_time
        total_iterations += tap_iterations

        if path is None:
            flush_diagnostics(_edge_diag)
            print(f"      {YELLOW}Failed to route MST edge after {tap_iterations} iterations ({tap_elapsed:.2f}s){RESET}")
            edge_key = (min(src_idx, tgt_idx), max(src_idx, tgt_idx))
            failed_edges.add(edge_key)
            # Store blocking info for potential rip-up analysis; the synthetic
            # via-conflict cells ride along so the cascade can name the
            # pad-hugging copper the frontier never reaches (#424).
            blocked_cells = list(blocked_cells) + _via_conflict_extra
            if blocked_cells:
                # Element 2 keeps the directions SEPARATE (audit #2ii): the
                # backward probe from a walled-in pad drains in dozens of
                # iterations and its frontier is precisely the pocket wall --
                # pooling buried it under the forward flood. The cascade
                # picks the tighter side per edge; 'extra' carries the
                # synthetic via-conflict cells either way.
                failed_edge_blocking[edge_key] = (
                    blocked_cells, (tgt_x, tgt_y),
                    {'fwd': list(forward_blocked), 'bwd': list(backward_blocked),
                     'extra': list(_via_conflict_extra)})
            continue

        print(f"      Routed in {tap_iterations} iterations ({tap_elapsed:.2f}s)")

        # Get the actual tap point used (first point of path)
        path_start = path[0]  # (gx, gy, layer_idx)
        if path_start in tap_point_map:
            tap_x, tap_y, tap_layer = tap_point_map[path_start]
        else:
            # Fallback: convert grid coords back to original
            tap_x, tap_y = coord.to_float(path_start[0], path_start[1])
            tap_layer = layer_names[path_start[2]]

        # Convert path to segments/vias
        # Use the actual end layer from the path (router may reach through-hole pad on any layer)
        path_end_layer = layer_names[path[-1][2]]
        # #545 F2 end-weld: a path that landed on a cell of the target's
        # island welds to THAT cell's owner float point -- welding an island
        # landing to the pad centre would draw a long any-angle slash to a
        # route that ended elsewhere on the island (the SDC0_CMD class,
        # tap_point_map contract mirrored on the target side).
        if path[-1] in _tgt_isl:
            _ex, _ey = _tgt_isl[path[-1]]
            end_original = (_ex, _ey, path_end_layer)
        else:
            end_original = (tgt_x, tgt_y, path_end_layer)
        # Barrel-in-fill completion (#562): the edge is done at the first via
        # piercing the landing region -- truncate the tail before emission.
        path, _fill_end = _trim_after_fill_via(path, coord, layer_names,
                                               pcb_data, net_id)
        if _fill_end is not None:
            end_original = _fill_end
            path_end_layer = _fill_end[2]
        segments, vias = _path_to_segments_vias(
            path, coord, layer_names, net_id, config,
            (tap_x, tap_y, tap_layer),  # start_original (actual tap point used)
            end_original,
            through_hole_positions,
            pcb_data
        )
        _tap_neck_start = _point_touches_own_pad(pcb_data, net_id, (tap_x, tap_y, tap_layer), routing_layers=layer_names)
        _tap_neck_end = _point_touches_own_pad(pcb_data, net_id, end_original, routing_layers=layer_names)
        segments = _assign_wide_route_widths(
            segments, config, net_id, obstacles, coord, layer_names,
            track_margin, necked_down, uniform_width,
            neck_start=_tap_neck_start, neck_end=_tap_neck_end)
        # Re-neck terminal grazes AFTER width assignment (#212): the neckdown/uniform
        # passes rebuild widths and would otherwise restore a grazing terminal leg to
        # base/power width, undoing the graze-neck applied during conversion.
        _hard_tap = _neck_route_terminal_grazes(segments, path, coord,
                                                (tap_x, tap_y), (end_original[0], end_original[1]),
                                                pcb_data, net_id, config)
        if _hard_tap:
            # Terminal-bridge SHORT gate (ux pf9: GND's tap edge into C61 --
            # the anchor cell was blocked, the A* ended a cell short, and the
            # bridge slashed across SDRAM_A2's In1.Cu trunk; the #157 neck
            # took it to the fab floor and the crossing SHIPPED). Terminal
            # copper overlapping a foreign track/via at any width is a short
            # no neck can fix: fail the edge like an unroutable one so the
            # rip/retry ladder finds another approach.
            _why, _ships = _hard_terminal_why(_hard_tap[0])
            print(f"      {YELLOW}{_why} -- failing the MST edge rather than "
                  f"shipping {_ships}{RESET}")
            # The edge's #189 unblock copper (and a pad-via rescue's) goes
            # with it: it is already in pcb_data (#803) and no result will
            # carry it. Left there, the orphan fallback below landed on it as
            # the pad's own via and reported the pad connected while the file
            # had no via there (found reviewing #1273). Its free-via
            # registration stays: a later edge that changes layer on that cell
            # emits its own via, refit-checked (#339).
            _uncommit_unblock_copper(pcb_data, unblock_vias, unblock_segments)
            edge_key = (min(src_idx, tgt_idx), max(src_idx, tgt_idx))
            failed_edges.add(edge_key)
            blocked_cells = list(blocked_cells) + _via_conflict_extra
            if blocked_cells:
                failed_edge_blocking[edge_key] = (
                    blocked_cells, (tgt_x, tgt_y),
                    {'fwd': list(forward_blocked),
                     'bwd': list(backward_blocked),
                     'extra': list(_via_conflict_extra)})
            continue
        # Any fab-floor via dropped INSIDE the boxed target pad to unblock this
        # edge (issue #189) -- it connects the inner-layer path end to the pad by
        # copper overlap, no extra trace needed. A #535 off-pad escape via
        # instead ships its pad->via stub alongside.
        # Same-net drill hole-to-hole gate (#468 doctrine, writer-gap findings
        # 2026-09-01): nothing prices the spacing between a path own vias or
        # against the net committed barrels (same-net copper is deliberately
        # not an A* obstacle, but the hole-to-hole floor is net-blind).
        # Exact-check the emitted vias; on a violation block the offending
        # cell and RETRY the edge -- the block forces the next search to
        # space its transitions -- and DECLINE the edge after repeated
        # violations rather than ship a fab defect.
        _h2h_bad = _same_net_via_drill_pairs(
            vias, all_vias + [_bv for _bv in pcb_data.vias
                              if _bv.net_id == net_id], config)
        if _h2h_bad:
            _uncommit_unblock_copper(pcb_data, unblock_vias, unblock_segments)
            edge_key = (min(src_idx, tgt_idx), max(src_idx, tgt_idx))
            _n_dec = _h2h_declines.get(edge_key, 0) + 1
            _h2h_declines[edge_key] = _n_dec
            for _bv, _bo, _bd, _bneed in _h2h_bad:
                _bgx, _bgy = coord.to_grid(_bv.x, _bv.y)
                if _ring_cells is not None:
                    _ring_cells.append((_bgx, _bgy))
                obstacles.add_blocked_via(_bgx, _bgy)
                for _r in _ring_rungs:
                    obstacles.add_blocked_via_rung(_r, _bgx, _bgy)
            _bv, _bo, _bd, _bneed = _h2h_bad[0]
            _act = ('retrying the edge with the cell blocked'
                    if _n_dec <= 2 else 'declining the edge')
            print(f"      {YELLOW}same-net via pair would violate drill "
                  f"hole-to-hole: ({_bv.x:.2f},{_bv.y:.2f}) {_bd:.3f}mm from "
                  f"({_bo.x:.2f},{_bo.y:.2f}), need {_bneed:.3f}mm -- "
                  f"{_act}{RESET}")
            if _n_dec <= 2:
                continue  # neither routed nor failed: same edge re-selected
            failed_edges.add(edge_key)
            blocked_cells = list(blocked_cells) + _via_conflict_extra
            if blocked_cells:
                failed_edge_blocking[edge_key] = (
                    blocked_cells, (tgt_x, tgt_y),
                    {'fwd': list(forward_blocked),
                     'bwd': list(backward_blocked),
                     'extra': list(_via_conflict_extra)})
            continue
        vias = list(vias) + unblock_vias
        segments = list(segments) + unblock_segments

        # GitHub #40/#51: prevent a Phase 3 multi-point tap's vias or inner-layer
        # tracks from starving or isolating a foreign inner-layer thermal-relieved
        # PTH pad (e.g. J_SRV12.1, J_SS2.8, FH21.1). Evaluates cumulative uncommitted
        # copper (`all_segments + segments`, `all_vias + vias`; Codex H7), retries
        # this single tap edge once on a fresh obstacle clone with offending thermal
        # collars hard-blocked, and cleanly restores obstacle/cache state (Codex H5/H6/M4/M5).
        if (not config.plan_probe
                and os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') != '0'
                and (vias or any(getattr(sg, 'layer', None) not in ('F.Cu', 'B.Cu') for sg in segments))):
            from plane_fragility import (
                find_starved_foreign_thermals_by_route as _tap_find_st,
                hard_block_thermal_pad_collars as _tap_hb_collars,
                thermal_geom_frozen as _tap_tgf,
            )
            _had_tap_ub = bool(unblock_vias or unblock_segments)
            _has_tap_uv = hasattr(pcb_data, '_unblock_via_sizes')
            _orig_tap_uv = (
                dict(pcb_data._unblock_via_sizes)
                if _has_tap_uv and getattr(pcb_data, '_unblock_via_sizes', None) is not None
                else None
            )
            _has_tap_vuf = hasattr(pcb_data, '_via_unblock_failed')
            _cur_tap_vuf = getattr(pcb_data, '_via_unblock_failed', None)
            _orig_tap_vuf = set(_cur_tap_vuf) if _cur_tap_vuf is not None else None
            _has_tap_vub = hasattr(pcb_data, '_via_unblock_blame')
            _cur_tap_vub = getattr(pcb_data, '_via_unblock_blame', None)
            _orig_tap_vub = None if _cur_tap_vub is None else dict(_cur_tap_vub)
            if _had_tap_ub:
                _uncommit_unblock_copper(pcb_data, unblock_vias, unblock_segments)
                _uv_map = getattr(pcb_data, '_unblock_via_sizes', None)
                if isinstance(_uv_map, dict) and unblock_vias:
                    for _uv in unblock_vias:
                        _uv_map.pop(coord.to_grid(_uv.x, _uv.y), None)
            _base_v_len = len(pcb_data.vias)
            _base_s_len = len(pcb_data.segments)
            _accepted_tap_det = False
            try:
                with _tap_tgf(pcb_data):
                    # Wave 78 (GitHub #56): scan touched pads ONLY from this tap's
                    # new copper while treating prior uncommitted taps of this net as
                    # base copper (avoids repeated rasterization/re-blaming of distant
                    # pads touched only by already-accepted earlier taps).
                    _tap_end = _tap_find_st(
                        pcb_data, segments, vias, {net_id},
                        check_isolated_islands=True,
                        extra_base_segs=all_segments,
                        extra_base_vias=all_vias,
                    )
                    if _tap_end:
                        def _tap_dmg(el):
                            return (
                                sum(1 for e in el if e.get('after_spokes', 0) == 0),
                                len(el),
                                sum(max(0, e.get('before_spokes', 0) - e.get('after_spokes', 0)) for e in el),
                            )
                        _orig_rank = _tap_dmg(_tap_end)
                        _d_obs = obstacles.clone_fresh()
                        if (getattr(_d_obs, 'set_bga_ball_exempt_net', None) is not None
                                and getattr(_d_obs, 'has_bga_ball_columns', lambda: False)()):
                            _d_obs.set_bga_ball_exempt_net(int(net_id))
                        if hasattr(_d_obs, 'add_source_target_cell'):
                            for _sgx, _sgy, _sl in sources + targets:
                                _d_obs.add_source_target_cell(_sgx, _sgy, _sl)
                        _eff_w_tap = max((float(sg.width or 0.0) for sg in segments), default=float(config.track_width))
                        _lmap_tap = {lyr: idx for idx, lyr in enumerate(layer_names)}
                        _tap_hb_collars(_d_obs, _tap_end, _lmap_tap, coord, config, _eff_w_tap)
                        # Always strip original unblock_vias from _d_obs free vias too (Codex H5)
                        if (hasattr(_d_obs, 'is_free_via') and hasattr(_d_obs, 'clear_free_vias')
                                and (unblock_vias or any(_d_obs.is_free_via(*coord.to_grid(v.x, v.y)) for v in vias))):
                            _d_obs.clear_free_vias()
                            if hasattr(_d_obs, 'add_free_via') and hasattr(_d_obs, 'is_via_blocked'):
                                from kicad_parser import pad_is_plated_through as _tap_is_pth
                                for _op in (pcb_data.pads_by_net.get(net_id) or ()):
                                    if _tap_is_pth(_op):
                                        _ogx, _ogy = coord.to_grid(_op.global_x, _op.global_y)
                                        if not _d_obs.is_via_blocked(_ogx, _ogy):
                                            _d_obs.add_free_via(_ogx, _ogy)
                                for _ov in (list(pcb_data.vias or ()) + list(all_vias)):
                                    if _ov.net_id == net_id:
                                        _ogx, _ogy = coord.to_grid(_ov.x, _ov.y)
                                        if not _d_obs.is_via_blocked(_ogx, _ogy):
                                            _d_obs.add_free_via(_ogx, _ogy)
                        with deferred_diagnostics(config):
                            (_d_path, _d_iters, _, _, _d_rev,
                             _, _, _d_necked, _d_unif, _d_ub_v,
                             _d_ub_s) = _route_with_via_unblock(
                                router, _d_obs, config, sources, targets, track_margin,
                                pcb_data, net_id, print_prefix="      ",
                                direction_labels=("forward", "backward"),
                                waypoints=waypoint_buckets.get(frozenset((src_idx, tgt_idx)), []),
                                same_net_inprogress_vias=all_vias,
                            )
                        total_iterations += int(_d_iters or 0)
                        _det_extra_v = list(pcb_data.vias[_base_v_len:])
                        _det_extra_s = list(pcb_data.segments[_base_s_len:])
                        if _det_extra_v or _det_extra_s:
                            _uncommit_unblock_copper(pcb_data, _det_extra_v, _det_extra_s)
                        if _d_path is not None:
                            if _d_rev:
                                _d_path = list(reversed(_d_path))
                            _dps = _d_path[0]
                            if _dps in tap_point_map:
                                _dtx, _dty, _dtl = tap_point_map[_dps]
                            else:
                                _dtx, _dty = coord.to_float(_dps[0], _dps[1])
                                _dtl = layer_names[_dps[2]]
                            _dpel = layer_names[_d_path[-1][2]]
                            if _d_path[-1] in _tgt_isl:
                                _dex, _dey = _tgt_isl[_d_path[-1]]
                                _d_end_orig = (_dex, _dey, _dpel)
                            else:
                                _d_end_orig = (tgt_x, tgt_y, _dpel)
                            _d_path, _d_fe = _trim_after_fill_via(_d_path, coord, layer_names, pcb_data, net_id)
                            if _d_fe is not None:
                                _d_end_orig = _d_fe
                            # Codex M4: include detour unblock via cells in through_hole_positions
                            # so `_path_to_segments_vias` reuses them instead of emitting duplicate vias!
                            _d_th_pos = (
                                through_hole_positions | {coord.to_grid(_uv.x, _uv.y) for _uv in _d_ub_v}
                                if _d_ub_v else through_hole_positions
                            )
                            _d_segs, _d_vias = _path_to_segments_vias(
                                _d_path, coord, layer_names, net_id, config,
                                (_dtx, _dty, _dtl), _d_end_orig,
                                _d_th_pos, pcb_data,
                            )
                            _d_ns = _point_touches_own_pad(pcb_data, net_id, (_dtx, _dty, _dtl), routing_layers=layer_names)
                            _d_ne = _point_touches_own_pad(pcb_data, net_id, _d_end_orig, routing_layers=layer_names)
                            _d_segs = _assign_wide_route_widths(
                                _d_segs, config, net_id, _d_obs, coord, layer_names,
                                track_margin, _d_necked, _d_unif,
                                neck_start=_d_ns, neck_end=_d_ne,
                            )
                            # Codex H6: pass actual `_d_end_orig[:2]`, not nominal `(tgt_x, tgt_y)`
                            _d_hard = _neck_route_terminal_grazes(
                                _d_segs, _d_path, coord, (_dtx, _dty), (_d_end_orig[0], _d_end_orig[1]),
                                pcb_data, net_id, config,
                            )
                            # Deduplicate any coincident detour via already carried by `_d_ub_v` (Codex M4)
                            _ub_v_keys = {(round(_v.x, 4), round(_v.y, 4)) for _v in _d_ub_v}
                            _d_all_v = [
                                _v for _v in _d_vias
                                if (round(_v.x, 4), round(_v.y, 4)) not in _ub_v_keys
                            ] + list(_d_ub_v)
                            _d_all_s = list(_d_segs) + list(_d_ub_s)
                            _d_h2h = (
                                _same_net_via_drill_pairs(
                                    _d_all_v,
                                    all_vias + [_bv for _bv in pcb_data.vias if _bv.net_id == net_id],
                                    config,
                                )
                                if not _d_hard else True
                            )
                            if not _d_hard and not _d_h2h:
                                _det_end = _tap_find_st(
                                    pcb_data,
                                    _d_all_s,
                                    _d_all_v,
                                    {net_id}, check_isolated_islands=True,
                                    extra_base_segs=all_segments,
                                    extra_base_vias=all_vias,
                                )
                                if _tap_dmg(_det_end) < _orig_rank:
                                    if _det_extra_v:
                                        pcb_data.vias.extend(_det_extra_v)
                                    if _det_extra_s:
                                        pcb_data.segments.extend(_det_extra_s)
                                    if _det_extra_v or _det_extra_s:
                                        pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
                                    # Codex H5: rebuild `obstacles` free vias when original unblock_vias
                                    # were replaced so discarded unblock cells never remain free!
                                    if unblock_vias and hasattr(obstacles, 'clear_free_vias'):
                                        obstacles.clear_free_vias()
                                        if hasattr(obstacles, 'add_free_via') and hasattr(obstacles, 'is_via_blocked'):
                                            from kicad_parser import pad_is_plated_through as _tap_is_pth2
                                            for _op in (pcb_data.pads_by_net.get(net_id) or ()):
                                                if _tap_is_pth2(_op):
                                                    _ogx, _ogy = coord.to_grid(_op.global_x, _op.global_y)
                                                    if not obstacles.is_via_blocked(_ogx, _ogy):
                                                        obstacles.add_free_via(_ogx, _ogy)
                                            for _ov in (list(pcb_data.vias or ()) + list(all_vias) + _d_all_v):
                                                if _ov.net_id == net_id:
                                                    _ogx, _ogy = coord.to_grid(_ov.x, _ov.y)
                                                    obstacles.add_free_via(_ogx, _ogy)
                                    segments = _d_all_s
                                    vias = _d_all_v
                                    _accepted_tap_det = True
            finally:
                if not _accepted_tap_det:
                    _stray_v = list(pcb_data.vias[_base_v_len:])
                    _stray_s = list(pcb_data.segments[_base_s_len:])
                    if _stray_v or _stray_s:
                        _uncommit_unblock_copper(pcb_data, _stray_v, _stray_s)
                    if _had_tap_ub:
                        if unblock_vias:
                            pcb_data.vias.extend(unblock_vias)
                        if unblock_segments:
                            pcb_data.segments.extend(unblock_segments)
                        pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1
                    if _has_tap_uv:
                        pcb_data._unblock_via_sizes = _orig_tap_uv
                    elif hasattr(pcb_data, '_unblock_via_sizes'):
                        delattr(pcb_data, '_unblock_via_sizes')
                    if _has_tap_vuf:
                        pcb_data._via_unblock_failed = _orig_tap_vuf
                    elif hasattr(pcb_data, '_via_unblock_failed'):
                        delattr(pcb_data, '_via_unblock_failed')
                    if _has_tap_vub:
                        pcb_data._via_unblock_blame = _orig_tap_vub
                    elif hasattr(pcb_data, '_via_unblock_blame'):
                        delattr(pcb_data, '_via_unblock_blame')

        # A tap edge that launches from an off-grid tap point an earlier edge
        # already bridged re-emits that edge's endpoint connector (path[0]
        # maps through tap_point_map back to the sampled copper's ORIGINAL
        # float point, and _path_to_segments_vias bridges original->grid
        # again). Emit only copper the net does not already have, so no
        # duplicate coincident segment ships to the output. Runs last, after
        # the width passes above, since the twin key includes seg.width.
        segments = _drop_segments_already_present(segments, all_segments)
        all_segments.extend(segments)
        all_vias.extend(vias)
        # Make this edge's vias reusable by later edges of the same net, so a
        # later edge changing layers at one of these cells reuses the via, and
        # block a hole-to-hole ring so a later edge can't drop a via beside it.
        for _v in vias:
            through_hole_positions.add(coord.to_grid(_v.x, _v.y))
            _register_inprogress_via(_v)

        # Note: We don't add segments as obstacles since they're the same net
        # and future tap routes can overlap with our own traces

        # Mark target pad as routed and its component as routed
        routed_indices.add(tgt_idx)
        tgt_component = pad_components.get(tgt_idx, tgt_idx)
        routed_components.add(tgt_component)
        remaining_edges = [e for e in remaining_edges if not (
            (e[0] == src_idx and e[1] == tgt_idx) or (e[0] == tgt_idx and e[1] == src_idx)
        )]
        edges_routed += 1

    # C5 parity cleanup: no stale endpoint disks on the shared map.
    obstacles.clear_endpoint_exempt()

    # Count pads that are effectively connected (either explicitly routed or zone-connected to a routed pad)
    pads_connected = sum(1 for i in range(len(pad_info))
                         if i in routed_indices or pad_components.get(i, i) in routed_components)
    pads_total = len(pad_info)
    pads_failed = pads_total - pads_connected

    # Collect detailed info about failed (unconnected) pads
    failed_pads_info = []
    for i in range(len(pad_info)):
        if i not in routed_indices and pad_components.get(i, i) not in routed_components:
            pad = pad_info[i]
            pad_obj = pad[5] if len(pad) > 5 else None
            failed_pads_info.append({
                'pad_idx': i,
                'x': pad[3],  # orig_x
                'y': pad[4],  # orig_y
                'component_ref': getattr(pad_obj, 'component_ref', '?') if pad_obj else '?',
                'pad_number': getattr(pad_obj, 'pad_number', '?') if pad_obj else '?',
            })

    print(f"  Phase 3 routing complete: {edges_routed} edges, {len(all_segments)} total segments, {len(all_vias)} total vias")

    _draw_at_own_via(all_vias, pcb_data, net_id, config, obstacles)
    # Update result - preserve original fields, update segments/vias
    updated_result = dict(main_result)
    updated_result['new_segments'] = all_segments
    updated_result['new_vias'] = all_vias
    updated_result['iterations'] = main_result['iterations'] + total_iterations
    updated_result['routed_pad_indices'] = routed_indices
    # Tap routing stats (add Phase 3 to Phase 1 counts)
    updated_result['tap_edges_routed'] = main_result.get('tap_edges_routed', 0) + edges_routed
    updated_result['tap_edges_failed'] = main_result.get('tap_edges_failed', 0) + len(failed_edges)
    updated_result['tap_pads_connected'] = pads_connected
    updated_result['tap_pads_total'] = pads_total
    # Detailed info about unconnected pads (for summary)
    updated_result['failed_pads_info'] = failed_pads_info
    # Blocking info for failed edges (for rip-up analysis)
    updated_result['failed_edge_blocking'] = failed_edge_blocking

    return updated_result


def _drop_segments_already_present(segments: List[Segment],
                                   existing: List[Segment]) -> List[Segment]:
    """Drop segments that exactly duplicate one already in ``existing``
    (same endpoints in either orientation, same layer, width and net).

    The Phase-3 tap flow launches from points ON the net's existing copper
    (get_all_segment_tap_points). When the A* start cell maps back through
    tap_point_map to an off-grid original point that an earlier edge already
    bridged to that same grid cell, _path_to_segments_vias re-emits the
    identical endpoint connector -- a second coincident copy of a tiny
    (~0.02 mm) segment at the stub tip. A geometric twin adds no copper, so
    dropping it changes neither connectivity nor DRC.
    """
    def _key(s):
        return ((round(s.start_x, 6), round(s.start_y, 6)),
                (round(s.end_x, 6), round(s.end_y, 6)),
                s.layer, round(s.width, 6), s.net_id)

    existing_keys = set()
    for s in existing:
        k = _key(s)
        existing_keys.add(k)
        existing_keys.add((k[1], k[0]) + k[2:])
    return [s for s in segments if _key(s) not in existing_keys]


def _terminal_copper_on_layer(pcb_data, net_id, x, y, layer) -> bool:
    """True if this net already has copper at (x, y) on `layer`.

    The terminal connectors below project the ORIGINAL endpoint XY onto the
    layer the A* actually finished on. That is correct for a plated-through
    pad or a via -- the barrel carries own-net copper on every layer it spans,
    so the stub lands on real copper. It is a fabrication when the terminal
    only exists on its own layer: the projected stub then joins nothing, and
    because terminal cells are obstacle-EXEMPT it can be stamped straight
    through foreign copper (#505 cparti_fpga: a +3V3 plane-repair stub laid
    along an FPGA_CFG_D3 track on In2.Cu, a dead short at 0.000mm).
    """
    if pcb_data is None:
        return False
    tol = 1e-6
    pads = (getattr(pcb_data, 'pads_by_net', None) or {}).get(net_id) or ()
    for p in pads:
        if not pad_is_plated_through(p):
            continue
        hw = (getattr(p, 'size_x', 0) or 0) / 2.0
        hh = (getattr(p, 'size_y', 0) or 0) / 2.0
        if abs(x - p.global_x) <= hw + tol and abs(y - p.global_y) <= hh + tol:
            return True
    copper_layers = list(getattr(pcb_data.board_info, 'copper_layers', None) or [])
    for v in pcb_data.vias:
        if v.net_id != net_id or len(v.layers or ()) < 2:
            continue
        radius = max((getattr(v, 'size', 0) or 0) / 2.0, tol)
        if math.hypot(x - v.x, y - v.y) > radius + tol:
            continue
        span = list(v.layers)
        if copper_layers and span[0] in copper_layers and span[1] in copper_layers:
            i, j = copper_layers.index(span[0]), copper_layers.index(span[1])
            spanned = copper_layers[min(i, j):max(i, j) + 1]
        else:
            spanned = span
        if layer in spanned:
            return True
    return False


def _bridge_inside_own_through_via(pcb_data, net_id, config, layer, a, b) -> bool:
    """True when a terminal bridge a->b would be a track on `layer`, a layer
    `config` forbids track on, and both ends lie in the copper of ONE through
    via of this net (#1294).

    The route stands on a forbidden layer only at a barrel, and a one-cell
    path does so with no copper of its own: the source island and the
    target share that cell, both offered on every layer because a via spans
    every layer (glasgow_revC's plane taps: the via a pad-via rescue just
    dropped in U4.1, and the target pad that via sits in; C57.2, D21.5,
    D21.10, D23.10 and U30.D6 alike). Each bridge was then a 50-100 um track
    on the plane layer, inside the via. A through via's disc is on every
    copper layer, so it already overlaps the copper at both ends wherever
    that copper is, and the bridge joins nothing it does not. A blind or
    micro via, or an end outside the disc, keeps its bridge."""
    if pcb_data is None or layer not in config.layers \
            or layer in config.routable_layers():
        return False
    from geometry_utils import via_on_layer
    tol = 1e-6
    for v in pcb_data.vias:
        if v.net_id != net_id:
            continue
        radius = (getattr(v, 'size', 0) or 0) / 2.0
        if radius <= 0:
            continue
        if (math.hypot(a[0] - v.x, a[1] - v.y) > radius + tol
                or math.hypot(b[0] - v.x, b[1] - v.y) > radius + tol):
            continue
        if all(via_on_layer(v, name) for name in config.layers):
            return True
    return False


def _trim_after_fill_via(path, coord, layer_names, pcb_data, net_id):
    """#562 barrel-in-fill completion (the U2-class tail trim).

    A weld edge is electrically complete at the first VIA whose barrel
    pierces the same surviving fill region its landing cell lies in -- the
    barrel spans every layer, so fill contact at the via IS the connection
    (#424 pour-direct's economy, mirrored on the route side). Without this,
    the A* must run on to stand on an explicit sampled ladder cell, paying
    ~2mm + a second via per affected weld (measured on an SDRAM rail
    cluster). Truncate the path just after that via and weld the end to the
    via's own float point.

    Only fires with pour-launch enabled (default ON; KICAD_POUR_LAUNCH=0
    disables) and only when the path's end cell
    resolves to a fill region of this net (i.e. this IS a pour-launch weld);
    the trim keeps the via pair itself, and the same-region requirement
    keeps completion honest (piercing an unrelated island is not arrival).
    Returns (possibly-truncated path, end_original override or None).
    """
    import os as _os
    if not env_knobs.POUR_LAUNCH or len(path) < 4:
        return path, None
    try:
        from plane_fill_model import get_fill_models
        models = get_fill_models(pcb_data, net_id)
    except Exception:
        return path, None
    if not models:
        return path, None
    egx, egy, eli = path[-1]
    ex, ey = coord.to_float(egx, egy)
    end_model = end_label = None
    for _m in models.get(layer_names[eli], []):
        _c = _m.query_component(ex, ey) or 0
        if _c > 0:
            end_model, end_label = _m, _c
            break
    if end_model is None:
        return path, None
    for i in range(len(path) - 2):
        a, b = path[i], path[i + 1]
        # A via is emitted on ANY consecutive layer change, placed at the
        # FIRST node's cell (_path_to_segments_vias contract) -- the path
        # never duplicates a cell across the transition.
        if a[2] != b[2]:
            vx, vy = coord.to_float(a[0], a[1])
            if (end_model.query_component(vx, vy) or 0) == end_label:
                print(f"      barrel-in-fill: weld complete at via "
                      f"({vx:.2f},{vy:.2f}); trimmed {len(path) - i - 2} "
                      f"tail node(s)")
                return path[:i + 2], (vx, vy, layer_names[b[2]])
    return path, None


def _reusable_same_net_via(pcb_data, net_id, x, y, new_drill, config,
                           layers=None):
    """An existing same-net via this path can RIDE instead of drilling beside it
    (#671), or None.

    Two conditions, and both matter:

      1. A new drill here would be ILLEGAL against it -- centres closer than
         (new_drill + its_drill)/2 + hole_to_hole. Outside that, a fresh via is
         perfectly legal and reusing would silently move the transition.
      2. The path point still lands on its COPPER (dist <= its_size/2), so the
         track that meets here is actually connected to the barrel.

    Condition 2 is the one the issue does not state and the one that keeps this
    from trading a DRC violation for an OPEN: an offset large enough to clear
    the pad would leave the track ending in space beside a via it never touches.

    #671: the iteration/weld and tap passes re-place a same-net via a few tens
    of um from a surviving copy instead of reusing it, and the writer's dedup
    cannot merge them -- its key is exact ON PURPOSE, because two barrels with
    different drill/size are not interchangeable and dropping either would be a
    silent geometry change. So the merge has to happen HERE, at emission, where
    the alternative (ride the existing barrel) is still available.
    Measured on glasgow_revC: /~{ALERT} 0.28/0.18 at (73.80,96.70) and 0.25/0.15
    at (73.85,96.75) -- 0.071mm apart, from two separate phase-3 tap passes,
    against a 0.25mm hole-to-hole rule.
    """
    if pcb_data is None or not getattr(pcb_data, 'vias', None):
        return None
    from geometry_utils import via_on_layer
    h2h = getattr(config, 'hole_to_hole_clearance', 0.25) or 0.25
    best = None
    for v in pcb_data.vias:
        if v.net_id != net_id:
            continue
        # `layers`: the two layers this transition joins. A blind/micro
        # barrel that misses either joins nothing here (found reviewing #1268).
        if layers and not all(via_on_layer(v, name) for name in layers):
            continue
        d = math.hypot(v.x - x, v.y - y)
        if d >= (new_drill + (v.drill or 0.0)) / 2.0 + h2h:
            continue                      # a fresh drill here is legal
        if d > (v.size or 0.0) / 2.0:
            continue                      # too far to be connected by its pad
        if best is None or d < best[0]:
            best = (d, v)
    return best[1] if best else None


def _path_to_segments_vias(
    path: List[Tuple[int, int, int]],
    coord: GridCoord,
    layer_names: List[str],
    net_id: int,
    config: GridRouteConfig,
    start_original: Tuple[float, float, str],
    end_original: Tuple[float, float, str],
    through_hole_positions: Set[Tuple[int, int]] = None,
    pcb_data: PCBData = None
) -> Tuple[List[Segment], List[Via]]:
    """
    Convert a grid path to Segment and Via objects.

    Args:
        path: List of (gx, gy, layer_idx) grid points
        coord: Grid coordinate converter
        layer_names: List of layer names
        net_id: Net ID for segments/vias
        config: Routing config with track width, via size
        start_original: (x, y, layer) of path start in float coords
        end_original: (x, y, layer) of path end in float coords
        through_hole_positions: Optional set of (gx, gy) positions where through-hole
            pads exist on this net. Layer changes at these positions don't need a
            new via since the existing through-hole provides the layer transition.

    Returns:
        (segments, vias): Lists of Segment and Via objects
    """
    segments = []
    vias = []

    if not path:
        return segments, vias

    # Simplify path by removing collinear intermediate points
    path = simplify_path(path)

    path_start = path[0]
    path_end = path[-1]
    # The net's blind/micro vias carry a layer change only between layers
    # they span (found reviewing #1268).
    partial_spans = (same_net_partial_via_spans(pcb_data, net_id, config)
                     if pcb_data is not None else {})

    # Per-point float positions. Route the two TERMINAL segments to the EXACT
    # off-grid endpoint instead of its grid-cell stand-in when that cell grazes a
    # foreign pad but the exact endpoint clears it (#4 off-grid connection graze).
    pts = [coord.to_float(p[0], p[1]) for p in path]
    merge_start = merge_end = False
    start_knee = end_knee = None
    _p2s_has_trust = pcb_data is not None
    _prev_fsa_trust = getattr(pcb_data, '_foreign_seg_arr_trust', False) if _p2s_has_trust else False
    _prev_fpa_trust = getattr(pcb_data, '_foreign_pad_arr_trust', False) if _p2s_has_trust else False
    try:
        if _p2s_has_trust:
            if not _prev_fsa_trust:
                _foreign_seg_arrays(pcb_data, layer_names[path_start[2]])
                pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
                pcb_data._foreign_seg_arr_trust = True
            if not _prev_fpa_trust:
                _foreign_pad_arrays(pcb_data, layer_names[path_start[2]])
                _fpa_c = getattr(pcb_data, '_foreign_pad_arr_cache', None)
                _ensure_pad_bounds_meta(pcb_data, _sig=_fpa_c[0] if _fpa_c is not None else None)
                pcb_data._foreign_pad_arr_trust = True
            if not getattr(config, 'plan_probe', False):
                merge_start, start_knee = _snap_terminal_octolinear_entry(
                    path, 0, 1, start_original, pts, pcb_data, net_id, config, layer_names)
                merge_end, end_knee = _snap_terminal_octolinear_entry(
                    path, len(path) - 1, len(path) - 2, end_original, pts, pcb_data, net_id, config, layer_names)

        # Add connecting segment from original start to first path point if needed
        # (skipped when merged; if a 45-deg knee was solved, emit orig -> knee)
        if start_original and merge_start and start_knee is not None:
            orig_x, orig_y, _ = start_original
            path_start_layer = layer_names[path_start[2]]
            segments.append(Segment(
                start_x=orig_x, start_y=orig_y,
                end_x=start_knee[0], end_y=start_knee[1],
                width=config.get_net_track_width(net_id, path_start_layer),
                layer=path_start_layer,
                net_id=net_id
            ))
        elif start_original and not merge_start:
            first_grid_x, first_grid_y = pts[0]
            orig_x, orig_y, orig_layer = start_original
            # Use the actual path layer, not the original pad layer
            # (through-hole pads may have orig_layer=F.Cu but router chose In1.Cu)
            path_start_layer = layer_names[path_start[2]]
            # ...but only when the terminal really has copper there (#505): a
            # layer-specific target projected onto a layer the A* merely ended on
            # joins nothing and can short whatever occupies that layer.
            if ((abs(orig_x - first_grid_x) > 0.001 or abs(orig_y - first_grid_y) > 0.001)
                    and (orig_layer == path_start_layer or pcb_data is None
                         or _terminal_copper_on_layer(pcb_data, net_id, orig_x, orig_y,
                                                      path_start_layer))
                    and not _bridge_inside_own_through_via(
                        pcb_data, net_id, config, path_start_layer,
                        (orig_x, orig_y), (first_grid_x, first_grid_y))):
                seg = Segment(
                    start_x=orig_x, start_y=orig_y,
                    end_x=first_grid_x, end_y=first_grid_y,
                    width=config.get_net_track_width(net_id, path_start_layer),
                    layer=path_start_layer,
                    net_id=net_id
                )
                segments.append(seg)

        # Convert path points to segments and vias
        for i in range(len(path) - 1):
            gx1, gy1, layer1 = path[i]
            gx2, gy2, layer2 = path[i + 1]

            x1, y1 = pts[i]
            x2, y2 = pts[i + 1]

            if layer1 != layer2:
                # Check if layer change is at an existing through-hole pad
                # If so, skip creating a via - the pad provides the layer transition
                if through_hole_positions and (gx1, gy1) in through_hole_positions:
                    # No via needed - existing through-hole pad connects all layers
                    pass
                elif {layer_names[layer1], layer_names[layer2]} <= \
                        partial_spans.get((gx1, gy1), frozenset()):
                    pass    # a blind/micro via of the net spans both layers
                else:
                    vx, vy = coord.to_float(gx1, gy1)  # via stays on the grid cell
                    _vsz, _vdr = _emit_via_size(pcb_data, gx1, gy1, config,
                                                net_id=net_id, x=vx, y=vy)
                    # #671: ride an existing same-net barrel rather than drilling a
                    # second one a few tens of um away. Same idea as the
                    # through_hole_positions skip above -- an existing conductor
                    # already provides this transition.
                    _reuse = _reusable_same_net_via(pcb_data, net_id, vx, vy,
                                                    _vdr, config,
                                                    (layer_names[layer1],
                                                     layer_names[layer2]))
                    if _reuse is not None:
                        if os.environ.get('KICAD_VIA_REUSE_DEBUG') == '1':
                            print(f"      via reuse (#671): net {net_id} rides the "
                                  f"existing via at ({_reuse.x:.3f},{_reuse.y:.3f}) "
                                  f"instead of drilling at ({vx:.3f},{vy:.3f}) "
                                  f"({math.hypot(_reuse.x - vx, _reuse.y - vy)*1000:.0f} um)")
                    else:
                        via = Via(
                            x=vx, y=vy,
                            size=_vsz,
                            drill=_vdr,
                            layers=["F.Cu", "B.Cu"],  # Always through-hole
                            net_id=net_id
                        )
                        vias.append(via)
            else:
                if (x1, y1) != (x2, y2):
                    layer_name = layer_names[layer1]
                    seg = Segment(
                        start_x=x1, start_y=y1,
                        end_x=x2, end_y=y2,
                        width=config.get_net_track_width(net_id, layer_name),
                        layer=layer_name,
                        net_id=net_id
                    )
                    segments.append(seg)

        # Add connecting segment from last path point to original end if needed
        # (skipped when merged; if a 45-deg knee was solved, emit knee -> orig)
        if end_original and merge_end and end_knee is not None:
            orig_x, orig_y, _ = end_original
            path_end_layer = layer_names[path_end[2]]
            segments.append(Segment(
                start_x=end_knee[0], start_y=end_knee[1],
                end_x=orig_x, end_y=orig_y,
                width=config.get_net_track_width(net_id, path_end_layer),
                layer=path_end_layer,
                net_id=net_id
            ))
        elif end_original and not merge_end:
            last_grid_x, last_grid_y = pts[-1]
            orig_x, orig_y, orig_layer = end_original
            # Use the actual path layer, not the original pad layer
            path_end_layer = layer_names[path_end[2]]
            # ...but only when the terminal really has copper there (#505) -- see
            # the start-side note above.
            if ((abs(orig_x - last_grid_x) > 0.001 or abs(orig_y - last_grid_y) > 0.001)
                    and (orig_layer == path_end_layer or pcb_data is None
                         or _terminal_copper_on_layer(pcb_data, net_id, orig_x, orig_y,
                                                      path_end_layer))
                    and not _bridge_inside_own_through_via(
                        pcb_data, net_id, config, path_end_layer,
                        (last_grid_x, last_grid_y), (orig_x, orig_y))):
                seg = Segment(
                    start_x=last_grid_x, start_y=last_grid_y,
                    end_x=orig_x, end_y=orig_y,
                    width=config.get_net_track_width(net_id, path_end_layer),
                    layer=path_end_layer,
                    net_id=net_id
                )
                segments.append(seg)

        # Neck any terminal-connection segment that grazes a foreign pad (#157): the
        # exact-endpoint stub / first-last leg is obstacle-exempt at the endpoint, so a
        # full-width terminal can sit sub-clearance to a neighbouring foreign pad.
        if pcb_data is not None:
            term_pts = [pts[0], pts[-1]]
            if start_original:
                term_pts.append((start_original[0], start_original[1]))
            if end_original:
                term_pts.append((end_original[0], end_original[1]))
            # Neck-only here (hard overlaps deliberately not consumed): this
            # converter cannot fail a route, and every caller re-runs the neck via
            # _neck_route_terminal_grazes AFTER its width passes -- THAT call is
            # the authoritative short gate.
            _neck_terminal_grazes(segments, term_pts, pcb_data, net_id, config)

    finally:
        if _p2s_has_trust:
            pcb_data._foreign_seg_arr_trust = _prev_fsa_trust
            pcb_data._copper_trust_gen = getattr(pcb_data, '_copper_trust_gen', 0) + 1
            pcb_data._foreign_pad_arr_trust = _prev_fpa_trust

    return segments, vias


def _seg_length(seg) -> float:
    return math.hypot(seg.end_x - seg.start_x, seg.end_y - seg.start_y)


def _split_segment_at(seg, dist_from_end: float):
    """Split a segment at dist_from_end mm before its end point.

    Returns (near_part, far_part) where far_part is the dist_from_end-long
    piece touching seg's end. Returns (None, seg) if the segment is shorter
    than dist_from_end.
    """
    length = _seg_length(seg)
    if length <= dist_from_end:
        return None, seg
    t = 1.0 - dist_from_end / length
    mx = seg.start_x + (seg.end_x - seg.start_x) * t
    my = seg.start_y + (seg.end_y - seg.start_y) * t
    near = Segment(start_x=seg.start_x, start_y=seg.start_y, end_x=mx, end_y=my,
                   width=seg.width, layer=seg.layer, net_id=seg.net_id)
    far = Segment(start_x=mx, start_y=my, end_x=seg.end_x, end_y=seg.end_y,
                  width=seg.width, layer=seg.layer, net_id=seg.net_id)
    return near, far


def _segment_fits_wide(seg, obstacles, coord: GridCoord, layer_idx: int, margin: float) -> bool:
    """True if the segment's swept body clears the wide-track margin (#156:
    fractional, checked with the same Euclidean capsule the A* uses -- the old
    per-cell Chebyshev walk both over-covered corners and missed the swept
    body of diagonal segments)."""
    gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
    gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)
    if margin > 0:
        return not obstacles.segment_blocked(gx1, gy1, gx2, gy2, layer_idx, float(margin))
    # Zero margin (base-width): segment_blocked's r<=0 fast path only checks the
    # endpoint, so keep the per-cell walk for whole-line coverage.
    for gx, gy in walk_line(gx1, gy1, gx2, gy2):
        if obstacles.is_blocked(gx, gy, layer_idx):
            return False
    return True


def _flip_segments(segments):
    """Reverse a connected segment run end-to-end (order and direction)."""
    return [Segment(start_x=s.end_x, start_y=s.end_y, end_x=s.start_x, end_y=s.start_y,
                    width=s.width, layer=s.layer, net_id=s.net_id)
            for s in reversed(segments)]


def _point_touches_own_pad(pcb_data, net_id: int, pt, tol_mm: float = 1e-6,
                           routing_layers=None) -> bool:
    """True iff (x, y, layer) lands on physical copper of a pad belonging to net_id."""
    if pcb_data is None or pt is None or net_id <= 0:
        return True
    from check_drc import point_to_pad_distance
    from kicad_parser import pad_is_plated_through
    from net_queries import expand_pad_layers
    px, py = float(pt[0]), float(pt[1])
    pl = pt[2] if len(pt) >= 3 else None
    r_layers = list(routing_layers) if routing_layers is not None else ([pl] if pl is not None else [])
    for pd in (pcb_data.pads_by_net.get(net_id, ()) or ()):
        if pl is not None:
            if not pad_is_plated_through(pd):
                p_layers = list(getattr(pd, 'layers', None) or ())
                if pl not in expand_pad_layers(p_layers, r_layers):
                    continue
        if point_to_pad_distance(px, py, pd) <= tol_mm:
            return True
    return False


def _assign_wide_route_widths(segments, config: GridRouteConfig, net_id: int,
                              obstacles, coord: GridCoord, layer_names,
                              track_margin, necked_down, uniform_width,
                              neck_start: bool, neck_end: bool = True):
    """Give a wide (power / impedance) route its final widths (#1033).

    `necked_down` (a long trunk re-routed at the neck floor) goes through
    _apply_neckdown_widths, which necks the pad ends and keeps the net's width
    wherever it fits. `uniform_width` (a short edge that only routed at a
    stepped-down width, #180) is laid at the net's own width and necked to
    `uniform_width` only where the full width does not fit. Anything else is
    returned unchanged.

    It records nothing in the `design_rules` ledger: it runs per routing
    ATTEMPT (retries, rescues), so a row here would count attempts rather
    than shipped copper. route.py records one
    row per power net from the shipped board instead
    (fab_tiers.replace_power_track_rows).
    """
    if necked_down:
        segments = _apply_neckdown_widths(segments, config, net_id, obstacles,
                                          coord, layer_names, track_margin,
                                          neck_start=neck_start, neck_end=neck_end)
    elif uniform_width is not None:
        # #1033: the stepped-down width is the width the WHOLE edge could be
        # routed at, not the width every piece of it needs. Lay it at the
        # net's own width and let the neck pass narrow only where the full
        # width does not fit -- the same rule as a long trunk, with the neck
        # at `uniform_width` instead of the layer width. Every piece it keeps
        # wide has passed the same swept-capsule check against the obstacle
        # map that the long-trunk widen-back uses.
        for _s in segments:
            _s.width = config.get_net_track_width(net_id, _s.layer)
        segments = _apply_neckdown_widths(segments, config, net_id, obstacles,
                                          coord, layer_names, track_margin,
                                          neck_start=neck_start,
                                          neck_w=uniform_width)
    return segments


def _neck_width_for_net(config: GridRouteConfig, net_id: int, layer: str) -> float:
    """The width a neck-down narrows to on `layer` for this net: a POWER net
    (configured wider than the layer routing width) necks to the LAYER width,
    exactly as always; an IMPEDANCE-width net (layer width above nominal) necks
    to the NOMINAL track width only when _impedance_neckdown_allowed() is True,
    otherwise preserves the layer's configured impedance width."""
    lw = config.get_track_width(layer)
    if config.get_net_track_width(net_id, layer) > lw + 1e-9:
        return lw
    if lw > config.track_width + 1e-9 and not _impedance_neckdown_allowed():
        return lw
    return min(lw, config.track_width)


# #1033: granularity of the piecewise widen-back. A segment that does not fit
# at full width along its whole length is cut into pieces of about this
# length and each piece is tested on its own; consecutive pieces with the
# same verdict are merged back, so a straight run costs at most one extra
# segment per pinch it crosses.
_WIDEN_PIECE_MM = 0.5
# Fit-check guard, in cells, for a piece whose endpoints are NOT grid points:
# rounding an endpoint to its cell can move it by up to sqrt(0.5) ~ 0.7071
# cell (diagonally), so the guard must cover that whole displacement. 0.5 was
# measured insufficient (12/4804 any-angle on-grid and 11/4904 off-grid pieces
# still outside the cell-centre model, worst 0.158 cell); 0.7072 measured 0.
_OFFGRID_FIT_GUARD = 0.7072


def _widen_fitting_pieces(seg, fits, narrow_w, coord=None):
    """`seg` (at its wide width) as a list of collinear pieces: wide where the
    wide body fits, `narrow_w` where it does not, in start->end order.

    Before #1033 the verdict was per SEGMENT, so one pinch anywhere along a
    long straight segment narrowed all of it: a 22 mm pad-to-pad run through
    a single 0.4 mm gap shipped entirely at the 0.127 neck width, and run 32's
    +3V3 carried pad-to-pad runs up to 59 mm at the signal width.

    The fit check rounds endpoints to cells, so:

    * the WHOLE segment is checked unguarded only when both endpoints are
      grid points (then it is tested exactly); an off-grid segment (a pad
      stub, the neck-boundary split) is checked with `_OFFGRID_FIT_GUARD`
      cells of extra margin -- unguarded, 149 of 1516 kept wide were up to
      0.487 cell outside the cell-centre model;
    * a segment running grid point to grid point on an octolinear bearing
      (every A* path segment) is cut only at grid points along it, so each
      piece is tested exactly, unguarded;
    * anything else is cut into equal pieces, each checked with the guard.
      A half-cell guard was not enough (a rounded endpoint can move
      sqrt(0.5) cell); see _OFFGRID_FIT_GUARD."""
    L = _seg_length(seg)
    on_grid = False
    ga = gb = None
    if coord is not None:
        ga = coord.to_grid(seg.start_x, seg.start_y)
        gb = coord.to_grid(seg.end_x, seg.end_y)
        fa = coord.to_float(*ga)
        fb = coord.to_float(*gb)
        on_grid = (abs(fa[0] - seg.start_x) < 1e-6 and abs(fa[1] - seg.start_y) < 1e-6
                   and abs(fb[0] - seg.end_x) < 1e-6 and abs(fb[1] - seg.end_y) < 1e-6)
    if fits(seg, 0.0 if on_grid else _OFFGRID_FIT_GUARD):
        return [seg]
    wide_w = seg.width
    pts = None
    guard = 0.0
    if coord is not None and L > 0:
        dgx, dgy = gb[0] - ga[0], gb[1] - ga[1]
        steps = max(abs(dgx), abs(dgy))
        if on_grid and steps > 1 and (dgx == 0 or dgy == 0 or abs(dgx) == abs(dgy)):
            k = max(1, int(round(_WIDEN_PIECE_MM / (L / steps))))
            ux, uy = dgx // steps, dgy // steps
            idx = list(range(0, steps, k)) + [steps]
            pts = [coord.to_float(ga[0] + ux * i, ga[1] + uy * i) for i in idx]
    if pts is None:
        n = int(math.ceil(L / _WIDEN_PIECE_MM)) if L > 0 else 1
        if n <= 1:
            seg.width = narrow_w
            return [seg]
        dx = (seg.end_x - seg.start_x) / n
        dy = (seg.end_y - seg.start_y) / n
        pts = [(seg.start_x + dx * i, seg.start_y + dy * i) for i in range(n)]
        pts.append((seg.end_x, seg.end_y))
        guard = _OFFGRID_FIT_GUARD
    n = len(pts) - 1
    if n <= 1:
        seg.width = narrow_w
        return [seg]
    flags = [fits(Segment(start_x=pts[i][0], start_y=pts[i][1],
                          end_x=pts[i + 1][0], end_y=pts[i + 1][1],
                          width=wide_w, layer=seg.layer, net_id=seg.net_id),
                  guard)
             for i in range(n)]
    out = []
    i = 0
    while i < n:
        j = i
        while j < n and flags[j] == flags[i]:
            j += 1
        out.append(Segment(start_x=pts[i][0], start_y=pts[i][1],
                           end_x=pts[j][0], end_y=pts[j][1],
                           width=wide_w if flags[i] else narrow_w,
                           layer=seg.layer, net_id=seg.net_id))
        i = j
    return out


def _neck_pass(segments, config: GridRouteConfig, obstacles, coord: GridCoord,
               layer_map: Dict[str, int], track_margin, net_id: int,
               neck_w=None, neck_len_override=None):
    """Narrow the last neckdown_length mm of the run (the pad is at the list
    END); beyond that, keep the wide width only where the wide clearance
    fits -- piece by piece (#1033), not all-or-nothing per segment. Never
    re-widens an already-narrow segment (so a second pass from the other end
    preserves the first pass's neck). track_margin may be a scalar or a
    per-layer list (#156). `neck_w` overrides the neck width (the short-edge
    path necks to the width its edge routed at, #1033)."""
    def fits(s, guard=0.0):
        li = layer_map.get(s.layer, 0)
        return _segment_fits_wide(s, obstacles, coord, li,
                                  _margin_at(track_margin, li) + guard)

    _eff_nl = config.neckdown_length if neck_len_override is None else float(neck_len_override)
    out = []  # built in reverse (pad-first)
    cum = 0.0
    for seg in reversed(segments):
        _layer_floor = _neck_width_for_net(config, net_id, seg.layer)
        narrow_w = max(neck_w, _layer_floor) if neck_w is not None else _layer_floor
        length = _seg_length(seg)
        if seg.width <= narrow_w:
            out.append(seg)
        elif cum >= _eff_nl:
            out.extend(reversed(_widen_fitting_pieces(seg, fits, narrow_w, coord)))
        elif cum + length > _eff_nl:
            # Straddles the neck boundary: split there (the far piece,
            # touching the pad side, is _eff_nl - cum long)
            near, far = _split_segment_at(seg, _eff_nl - cum)
            far.width = narrow_w
            out.append(far)
            out.extend(reversed(_widen_fitting_pieces(near, fits, narrow_w, coord)))
        else:
            seg.width = narrow_w
            out.append(seg)
        cum += length
    out.reverse()
    return out


def _apply_neckdown_widths(segments, config: GridRouteConfig, net_id: int,
                           obstacles, coord: GridCoord, layer_names: List[str],
                           track_margin, neck_start: bool = False,
                           neck_w=None, neck_end: bool = True):
    """Assign widths to a neck-down route (issue #72).

    The path was routed at the layer's default width because the power width
    did not fit. Segments within config.neckdown_length of the target pad
    (the END of the list; also the start when neck_start is set, for routes
    that end on pads at both ends) stay narrow; farther segments return to
    the power width wherever the wide clearance fits, with an optional
    stepped taper at each narrow->wide transition.

    Returns a new segment list (segments may be split for the taper).
    """
    layer_map = {name: i for i, name in enumerate(layer_names)}

    def _nw(layer):
        _floor = _neck_width_for_net(config, net_id, layer)
        return max(neck_w, _floor) if neck_w is not None else _floor

    out = _neck_pass(segments, config, obstacles, coord, layer_map, track_margin,
                     net_id, neck_w=neck_w,
                     neck_len_override=None if neck_end else 0.0)
    if neck_start:
        out = _flip_segments(_neck_pass(_flip_segments(out), config, obstacles,
                                        coord, layer_map, track_margin, net_id,
                                        neck_w=neck_w))
    wide_flags = [s.width > _nw(s.layer) for s in out]

    # Suppress short wide islands (a wide run between narrow pinches that is
    # barely longer than its tapers just adds notch noise)
    min_island = 2 * config.neckdown_taper_length
    i = 0
    while i < len(out):
        if not wide_flags[i]:
            i += 1
            continue
        j = i
        run_len = 0.0
        while j < len(out) and wide_flags[j]:
            run_len += _seg_length(out[j])
            j += 1
        is_island = i > 0 and j < len(out)  # narrow (or pad) on both sides
        if is_island and run_len <= min_island:
            for k in range(i, j):
                out[k].width = _nw(out[k].layer)
                wide_flags[k] = False
        i = j

    if config.neckdown_taper_length <= 0:
        return out

    # Stepped taper wherever a wide segment meets a narrow one on the same
    # layer: carve the wide segment's adjoining end into width steps
    TAPER_STEPS = 4

    def _taper_pieces(seg, narrow_end: str):
        """Split seg into [body + taper steps]; narrow_end is 'start' or 'end'."""
        narrow_w = _nw(seg.layer)
        wide_w = seg.width
        taper_len = min(config.neckdown_taper_length, _seg_length(seg) / 3)
        if taper_len <= 0:
            return [seg]
        flipped = narrow_end == 'start'
        if flipped:  # work as if the narrow side is at the end
            seg = Segment(start_x=seg.end_x, start_y=seg.end_y,
                          end_x=seg.start_x, end_y=seg.start_y,
                          width=seg.width, layer=seg.layer, net_id=seg.net_id)
        body, taper = _split_segment_at(seg, taper_len)
        if body is None:
            return [seg]
        pieces = [body]
        step_len = taper_len / TAPER_STEPS
        remaining = taper
        for s in range(TAPER_STEPS):
            if s < TAPER_STEPS - 1 and _seg_length(remaining) > step_len:
                piece, remaining = _split_segment_at(remaining, _seg_length(remaining) - step_len)
            else:
                piece, remaining = remaining, None
            piece.width = wide_w + (narrow_w - wide_w) * (s + 1) / (TAPER_STEPS + 1)
            pieces.append(piece)
            if remaining is None:
                break
        if flipped:  # restore original direction and order
            pieces = [Segment(start_x=p.end_x, start_y=p.end_y,
                              end_x=p.start_x, end_y=p.start_y,
                              width=p.width, layer=p.layer, net_id=p.net_id)
                      for p in reversed(pieces)]
        return pieces

    tapered = []
    for i, seg in enumerate(out):
        if not wide_flags[i]:
            tapered.append(seg)
            continue
        narrow_after = (i + 1 < len(out) and not wide_flags[i + 1]
                        and out[i + 1].layer == seg.layer)
        narrow_before = (i > 0 and not wide_flags[i - 1]
                         and out[i - 1].layer == seg.layer)
        pieces = [seg]
        if narrow_after:
            pieces = _taper_pieces(seg, 'end')
        if narrow_before:
            head = _taper_pieces(pieces[0], 'start')
            pieces = head + pieces[1:]
        tapered.extend(pieces)
    return tapered

def _same_net_via_drill_pairs(new_vias, other_vias, config):
    """Same-net via pairs among/against `new_vias` violating the fab drill
    hole-to-hole floor: [(new_via, other_via, dist_mm, need_mm), ...].

    KiCad's hole-to-hole rule is net-independent, but the A* deliberately
    does not price same-net copper -- so nothing spaces a path's own vias
    (a dive under an obstacle that pops back up 1-2 cells later), and the
    writer-gap findings 2026-09-01 measured shipped pairs (carrier GNDA
    0.224mm apart vs 0.40 needed). `new_vias` are checked against
    `other_vias` AND against each other, earlier-first, so for an own-path
    pair the SECOND via is the reported new_via (the one to block/decline).
    Coincident barrels (< 1um) are the reuse/stacked case, handled by via
    dedup -- exempt here."""
    h2h = getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0
    if h2h <= 0 or not new_vias:
        return []
    out = []
    pool = list(other_vias)
    for v in new_vias:
        for o in pool:
            if o.net_id != v.net_id or o is v:
                continue
            d = math.hypot(o.x - v.x, o.y - v.y)
            if d < 1e-6:
                continue
            need = ((getattr(v, 'drill', 0) or config.via_drill) / 2.0
                    + (getattr(o, 'drill', 0) or config.via_drill) / 2.0 + h2h)
            if d < need:
                out.append((v, o, d, need))
        pool.append(v)
    return out

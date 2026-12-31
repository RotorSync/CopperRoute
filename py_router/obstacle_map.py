"""
Obstacle map building functions for PCB routing.

Builds GridObstacleMap objects from PCB data, adding obstacles for segments,
vias, pads, BGA exclusion zones, and routed paths.
"""
from __future__ import annotations

from typing import List, Optional, Tuple, Dict, Set, Union
from dataclasses import dataclass, field
import env_knobs
import numpy as np
from collections import OrderedDict
import math

from kicad_parser import PCBData, Segment, Via, Pad, pad_drill_circles, pad_drill_capsule, pad_copper_polygons
from routing_config import GridRouteConfig, GridCoord
import routing_defaults as defaults
from routing_utils import build_layer_map, iter_pad_blocked_cells, pad_blocked_cells_array, \
    circle_offsets, segment_blocked_cells_array, segment_blocked_spans, GRID_TIE_EPS
from net_queries import expand_pad_layers

# Import Rust router
import sys
import os
import time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'rust_router')))
import rust_alloc  # noqa: E402,F401  # issue #419: set MIMALLOC_PURGE_DELAY before grid_router loads
from geometry_utils import via_span_layer_indices

try:
    from grid_router import GridObstacleMap
except ImportError:
    # Will fail at runtime if not available
    GridObstacleMap = None

try:
    from grid_router import fast_copper_geom_digest as _rust_copper_geom_digest
    from grid_router import snapshot_window_copper_maps_rs as _rust_snapshot_window_copper_maps
    from grid_router import fast_tap_spatial_digest as _rust_tap_spatial_digest
    from grid_router import fast_tap_window_items_digest as _rust_tap_window_items_digest
    from grid_router import fast_window_value_digest as _rust_window_value_digest
    from grid_router import drill_via_spans as _rust_drill_via_spans
    from grid_router import points_to_vertical_spans as _rust_points_to_vertical_spans
    import grid_router as _gr_mod
    _CopperDiffTracker = getattr(_gr_mod, 'CopperDiffTracker', None)
    _edge_pads_sig_rs = getattr(_gr_mod, 'edge_pads_sig_rs', None)
    _rust_pads_by_net_geom_digest = getattr(_gr_mod, 'fast_pads_by_net_geom_digest', None)
    _rust_pad_blocked_spans_rel = getattr(_gr_mod, 'pad_blocked_spans_rel_rs', None)
    try:
        _rust_tap_window_items_digest([], Pad, 2, True)
        _RUST_WIN_DIGEST_HAS_NESTED = True
    except TypeError:
        _RUST_WIN_DIGEST_HAS_NESTED = False
except ImportError:
    _rust_copper_geom_digest = None
    _rust_snapshot_window_copper_maps = None
    _rust_tap_spatial_digest = None
    _rust_tap_window_items_digest = None
    _rust_window_value_digest = None
    _rust_drill_via_spans = None
    _rust_points_to_vertical_spans = None
    _CopperDiffTracker = None
    _edge_pads_sig_rs = None
    _rust_pads_by_net_geom_digest = None
    _rust_pad_blocked_spans_rel = None
    _RUST_WIN_DIGEST_HAS_NESTED = False

_OM_WVD_FAST_TAG = object()
_OM_WVD_PY_TAG = object()


def _safe_dict_sig(d):
    if not d:
        return ()
    out = []
    for k, v in sorted(d.items(), key=lambda kv: str(kv[0])):
        if isinstance(v, dict):
            v = _safe_dict_sig(v)
        elif isinstance(v, list):
            v = tuple(v)
        elif isinstance(v, set):
            v = frozenset(v)
        out.append((k, v))
    return tuple(out)


class _ReplayStampProxy:
    """Records exact obstacle-map add calls so static board-edge/keepout
    stamps can be replayed verbatim onto future builds with identical geometry."""
    __slots__ = ('_real', 'ops')

    def __init__(self, real):
        self._real = real
        self.ops = []

    def add_blocked_cells_batch(self, cells):
        arr = np.ascontiguousarray(cells, dtype=np.int32)
        if len(arr):
            self.ops.append(('cb', arr.copy()))
        self._real.add_blocked_cells_batch(cells)

    def add_blocked_cells_layer_batch(self, cells_xy, layer):
        arr = np.ascontiguousarray(cells_xy, dtype=np.int32)
        if len(arr):
            self.ops.append(('clb', (arr.copy(), int(layer))))
        self._real.add_blocked_cells_layer_batch(cells_xy, layer)

    def add_blocked_cell_spans_batch(self, spans):
        arr = np.ascontiguousarray(spans, dtype=np.int32)
        if len(arr):
            self.ops.append(('cs', arr.copy()))
        self._real.add_blocked_cell_spans_batch(spans)

    def add_blocked_vias_batch(self, vias):
        arr = np.ascontiguousarray(vias, dtype=np.int32)
        if len(arr):
            self.ops.append(('vb', arr.copy()))
        self._real.add_blocked_vias_batch(vias)

    def add_blocked_via_spans_batch(self, spans):
        arr = np.ascontiguousarray(spans, dtype=np.int32)
        if len(arr):
            self.ops.append(('vs', arr.copy()))
        self._real.add_blocked_via_spans_batch(spans)

    def add_blocked_cell(self, gx, gy, layer):
        self.ops.append(('c1', (int(gx), int(gy), int(layer))))
        self._real.add_blocked_cell(gx, gy, layer)

    def add_blocked_via(self, gx, gy):
        self.ops.append(('v1', (int(gx), int(gy))))
        self._real.add_blocked_via(gx, gy)

    def add_static_blocked_cells_batch(self, cells):
        arr = np.ascontiguousarray(cells, dtype=np.int32)
        if len(arr):
            self.ops.append(('scb', arr.copy()))
        self._real.add_static_blocked_cells_batch(cells)

    def add_static_blocked_cells_layer_batch(self, cells_xy, layer):
        arr = np.ascontiguousarray(cells_xy, dtype=np.int32)
        if len(arr):
            self.ops.append(('sclb', (arr.copy(), int(layer))))
        self._real.add_static_blocked_cells_layer_batch(cells_xy, layer)

    def add_static_blocked_cell_spans_batch(self, spans):
        arr = np.ascontiguousarray(spans, dtype=np.int32)
        if len(arr):
            self.ops.append(('scs', arr.copy()))
        self._real.add_static_blocked_cell_spans_batch(spans)

    def add_static_blocked_vias_batch(self, vias):
        arr = np.ascontiguousarray(vias, dtype=np.int32)
        if len(arr):
            self.ops.append(('svb', arr.copy()))
        self._real.add_static_blocked_vias_batch(vias)

    def add_static_blocked_via_spans_batch(self, spans):
        arr = np.ascontiguousarray(spans, dtype=np.int32)
        if len(arr):
            self.ops.append(('svs', arr.copy()))
        self._real.add_static_blocked_via_spans_batch(spans)

    def add_static_blocked_cell(self, gx, gy, layer):
        self.ops.append(('sc1', (int(gx), int(gy), int(layer))))
        self._real.add_static_blocked_cell(gx, gy, layer)

    def add_static_blocked_via(self, gx, gy):
        self.ops.append(('sv1', (int(gx), int(gy))))
        self._real.add_static_blocked_via(gx, gy)

    def stamp_keepout_polygon(self, outer, holes, track_clear, via_clear,
                              grid_step, tie_eps, layer_idxs,
                              block_tracks, block_vias, clip=None):
        # Issue #8: record native Rust rule-area keepout stamps so cached
        # static replays (later nets + final reconciliation) never drop them!
        args = (
            list(outer), [list(h) for h in holes],
            float(track_clear), float(via_clear),
            float(grid_step), float(tie_eps),
            list(layer_idxs), bool(block_tracks), bool(block_vias),
            tuple(clip) if clip is not None else None,
        )
        self.ops.append(('kp', args))
        self._real.stamp_keepout_polygon(*args)

    def stamp_rect_edge_band(self, gmin_x, gmin_y, gmax_x, gmax_y,
                             track_expand, via_expand, edge_expand,
                             layer_exempt=None):
        le_copy = ({int(k): set(v) for k, v in layer_exempt.items()}
                   if layer_exempt else None)
        args = (
            int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
            int(track_expand), int(via_expand), int(edge_expand),
            le_copy,
        )
        self.ops.append(('reb', args))
        self._real.stamp_rect_edge_band(*args)

    def stamp_polygon_edge_band(self, rings, grid_step,
                                track_edge_clearance, via_edge_clearance,
                                gmin_x, gmin_y, gmax_x, gmax_y,
                                track_expand, via_expand, layer_exempt=None):
        rings_copy = [[(float(pt[0]), float(pt[1])) for pt in r] for r in rings]
        le_copy = ({int(k): set(v) for k, v in layer_exempt.items()}
                   if layer_exempt else None)
        args = (
            rings_copy, float(grid_step),
            float(track_edge_clearance), float(via_edge_clearance),
            int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
            int(track_expand), int(via_expand),
            le_copy,
        )
        self.ops.append(('peb', args))
        self._real.stamp_polygon_edge_band(*args)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _replay_ops(obstacles, ops):
    for kind, data in ops:
        if kind == 'cb':
            obstacles.add_blocked_cells_batch(data)
        elif kind == 'clb':
            obstacles.add_blocked_cells_layer_batch(data[0], data[1])
        elif kind == 'cs':
            obstacles.add_blocked_cell_spans_batch(data)
        elif kind == 'vb':
            obstacles.add_blocked_vias_batch(data)
        elif kind == 'vs':
            obstacles.add_blocked_via_spans_batch(data)
        elif kind == 'c1':
            obstacles.add_blocked_cell(data[0], data[1], data[2])
        elif kind == 'v1':
            obstacles.add_blocked_via(data[0], data[1])
        elif kind == 'scb':
            obstacles.add_static_blocked_cells_batch(data)
        elif kind == 'sclb':
            obstacles.add_static_blocked_cells_layer_batch(data[0], data[1])
        elif kind == 'scs':
            obstacles.add_static_blocked_cell_spans_batch(data)
        elif kind == 'svb':
            obstacles.add_static_blocked_vias_batch(data)
        elif kind == 'svs':
            obstacles.add_static_blocked_via_spans_batch(data)
        elif kind == 'sc1':
            obstacles.add_static_blocked_cell(data[0], data[1], data[2])
        elif kind == 'sv1':
            obstacles.add_static_blocked_via(data[0], data[1])
        elif kind == 'kp':
            obstacles.stamp_keepout_polygon(*data)
        elif kind == 'reb':
            obstacles.stamp_rect_edge_band(*data)
        elif kind == 'peb':
            obstacles.stamp_polygon_edge_band(*data)


def _remove_recorded_ops(obstacles, ops):
    for kind, data in ops:
        if kind == 'cb':
            obstacles.remove_blocked_cells_batch(data)
        elif kind == 'clb':
            cells_xy, layer = data
            rows = np.empty((len(cells_xy), 3), dtype=np.int32)
            rows[:, :2] = cells_xy
            rows[:, 2] = layer
            obstacles.remove_blocked_cells_batch(rows)
        elif kind == 'cs':
            obstacles.remove_blocked_cell_spans_batch(data)
        elif kind == 'vb':
            obstacles.remove_blocked_vias_batch(data)
        elif kind == 'vs':
            obstacles.remove_blocked_via_spans_batch(data)
        elif kind == 'c1':
            obstacles.remove_blocked_cell(data[0], data[1], data[2])
        elif kind == 'v1':
            obstacles.remove_blocked_via(data[0], data[1])


_EDGE_KEEPOUT_CACHE: "OrderedDict[tuple, list]" = OrderedDict()
_EDGE_KEEPOUT_CACHE_CAP = 64

_BASE_MAP_TEMPLATE_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_BASE_MAP_TEMPLATE_CACHE_CAP = 16
_BASE_MAP_WINDOW_TEMPLATE_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_BASE_MAP_WINDOW_TEMPLATE_CACHE_CAP = 4
_BASE_MAP_SEEN_KEYS: "OrderedDict[tuple, None]" = OrderedDict()
_BASE_MAP_SEEN_KEYS_CAP = 32
_BASE_MAP_CHEAP_SEEN: "OrderedDict[tuple, None]" = OrderedDict()
_BASE_MAP_CHEAP_SEEN_CAP = 64

_PAD_CELLS_CACHE: Dict[tuple, "np.ndarray"] = {}
_PAD_CELLS_CACHE_CAP = 65536
_PAD_CELLS_CACHE_BYTES = 0
_PAD_CELLS_CACHE_BYTE_CAP = 64 * 1024 * 1024
_PAD_SPANS_CACHE: Dict[tuple, "np.ndarray"] = {}
_PAD_SPANS_CACHE_CAP = 32768
_PAD_SPANS_CACHE_BYTES = 0
_PAD_SPANS_CACHE_BYTE_CAP = 64 * 1024 * 1024


def _pad_blocked_cells_cached(gx, gy, half_width, half_height, margin,
                              grid_step, corner_radius, corner_buffer,
                              off_x, off_y, rotation_deg):
    global _PAD_CELLS_CACHE_BYTES
    key = (gx, gy, half_width, half_height, margin, grid_step,
           corner_radius, corner_buffer, off_x, off_y, rotation_deg)
    arr = _PAD_CELLS_CACHE.get(key)
    if arr is not None:
        return arr
    arr = pad_blocked_cells_array(
        gx, gy, half_width, half_height, margin, grid_step,
        corner_radius, corner_buffer, off_x, off_y, rotation_deg=rotation_deg)
    _nb = int(getattr(arr, 'nbytes', 0))
    # Codex L4/L6: reject oversized entries BEFORE deciding whether to flush
    # existing cache contents, and keep _PAD_CELLS_CACHE_BYTES accurate on
    # external clears or concurrent same-key inserts.
    if not _PAD_CELLS_CACHE:
        _PAD_CELLS_CACHE_BYTES = 0
    if _nb <= _PAD_CELLS_CACHE_BYTE_CAP:
        if key not in _PAD_CELLS_CACHE:
            if (len(_PAD_CELLS_CACHE) >= _PAD_CELLS_CACHE_CAP
                    or _PAD_CELLS_CACHE_BYTES + _nb > _PAD_CELLS_CACHE_BYTE_CAP):
                _PAD_CELLS_CACHE.clear()
                _PAD_CELLS_CACHE_BYTES = 0
            _PAD_CELLS_CACHE[key] = arr
            _PAD_CELLS_CACHE_BYTES += _nb
    return arr


def _pad_blocked_spans_rel_cached(half_width, half_height, margin,
                                  grid_step, corner_radius, corner_buffer,
                                  off_x, off_y, rotation_deg):
    """Cached `(M, 3)` int32 relative vertical spans `(dx, dy_lo, dy_hi)` for
    `pad_blocked_cells_array(0, 0, ...)`, bit-identical under integer `(gx, gy)` shift."""
    global _PAD_SPANS_CACHE_BYTES
    if corner_buffer is None:
        corner_buffer = grid_step / 2
    off_x = round(off_x, 9)
    off_y = round(off_y, 9)
    key = (half_width, half_height, margin, grid_step,
           corner_radius, corner_buffer, off_x, off_y, rotation_deg)
    sp = _PAD_SPANS_CACHE.get(key)
    if sp is not None:
        return sp
    sp = None
    if (_rust_pad_blocked_spans_rel is not None
            and type(half_width) in (int, float)
            and type(half_height) in (int, float)
            and type(margin) in (int, float)
            and type(grid_step) in (int, float)
            and type(corner_radius) in (int, float)
            and type(corner_buffer) in (int, float)
            and type(off_x) in (int, float)
            and type(off_y) in (int, float)
            and type(rotation_deg) in (int, float)):
        rotated = abs(rotation_deg) > 1e-9 and abs(abs(rotation_deg) - 180.0) > 1e-9
        if rotated:
            _rrad = math.radians(rotation_deg)
            _rc, _rs = math.cos(_rrad), math.sin(_rrad)
            gext_x = abs(half_width * _rc) + abs(half_height * _rs)
            gext_y = abs(half_width * _rs) + abs(half_height * _rc)
        else:
            _rc, _rs = 1.0, 0.0
            gext_x, gext_y = half_width, half_height
        try:
            expand_x = int(math.ceil((gext_x + margin + corner_buffer) / grid_step)) + 1
            expand_y = int(math.ceil((gext_y + margin + corner_buffer) / grid_step)) + 1
        except (OverflowError, ValueError, ZeroDivisionError):
            expand_x = -1
            expand_y = -1
        if 0 <= expand_x <= 100_000 and 0 <= expand_y <= 100_000:
            sp = _rust_pad_blocked_spans_rel(
                float(half_width), float(half_height), float(margin),
                float(grid_step), float(corner_radius), float(corner_buffer),
                float(off_x), float(off_y), rotated, float(_rc), float(_rs),
                expand_x, expand_y,
            )
    if sp is None:
        rel = pad_blocked_cells_array(
            0, 0, half_width, half_height, margin, grid_step,
            corner_radius, corner_buffer, off_x, off_y, rotation_deg=rotation_deg)
        sp = _rust_points_to_vertical_spans(rel)
    sp.setflags(write=False)
    _nb_sp = int(getattr(sp, 'nbytes', 0))
    if not _PAD_SPANS_CACHE:
        _PAD_SPANS_CACHE_BYTES = 0
    if _nb_sp <= _PAD_SPANS_CACHE_BYTE_CAP:
        if key not in _PAD_SPANS_CACHE:
            if (len(_PAD_SPANS_CACHE) >= _PAD_SPANS_CACHE_CAP
                    or _PAD_SPANS_CACHE_BYTES + _nb_sp > _PAD_SPANS_CACHE_BYTE_CAP):
                _PAD_SPANS_CACHE.clear()
                _PAD_SPANS_CACHE_BYTES = 0
            _PAD_SPANS_CACHE[key] = sp
            _PAD_SPANS_CACHE_BYTES += _nb_sp
    return sp


def clear_obstacle_map_caches(*, clear_templates: bool = True, clear_pad_caches: bool = False) -> None:
    """Clear module-level obstacle_map template and raster caches (GitHub #42/#45, Codex M6)."""
    global _PAD_CELLS_CACHE_BYTES, _PAD_SPANS_CACHE_BYTES, _POLY_RASTER_BYTES
    global _POLY_PAD_CELLS_BYTES, _POLY_TRACK_MORE_BYTES, _INTERIOR_RUNS_ROWS
    if clear_templates:
        _BASE_MAP_TEMPLATE_CACHE.clear()
        _BASE_MAP_WINDOW_TEMPLATE_CACHE.clear()
        _EDGE_KEEPOUT_CACHE.clear()
        _BASE_MAP_SEEN_KEYS.clear()
        _BASE_MAP_CHEAP_SEEN.clear()
    if clear_pad_caches:
        _PAD_CELLS_CACHE.clear()
        _PAD_CELLS_CACHE_BYTES = 0
        _PAD_SPANS_CACHE.clear()
        _PAD_SPANS_CACHE_BYTES = 0
        _POLY_RASTER_CACHE.clear()
        _POLY_RASTER_BYTES = 0
        _POLY_PAD_CELLS_CACHE.clear()
        _POLY_PAD_CELLS_BYTES = 0
        _POLY_TRACK_MORE.clear()
        _POLY_TRACK_MORE_BYTES = 0
        _INTERIOR_RUNS.clear()
        _INTERIOR_RUNS_ROWS = 0


def _poly_sig(poly):
    if not poly:
        return ()
    if isinstance(poly, dict):
        return _safe_dict_sig({k: _poly_sig(v) if isinstance(v, (list, tuple, dict, set)) else v
                               for k, v in poly.items()})
    if isinstance(poly, set):
        return frozenset(_poly_sig(p) if isinstance(p, (list, tuple, dict, set)) else p for p in poly)
    if isinstance(poly, (list, tuple)):
        out = []
        for p in poly:
            if isinstance(p, (list, tuple)) and len(p) == 2 and isinstance(p[0], (int, float)) and isinstance(p[1], (int, float)):
                out.append((float(p[0]), float(p[1])))
            elif isinstance(p, (list, tuple, dict, set)):
                out.append(_poly_sig(p))
            elif isinstance(p, float):
                out.append(float(p))
            else:
                out.append(p)
        return tuple(out)
    return poly


def _edge_keepout_cache_key(pcb_data: PCBData, config: GridRouteConfig,
                            extra_clearance: float):
    """Exact signature of every board-geometry, keepout, edge-band pad, and
    config parameter consulted by add_board_edge_obstacles,
    add_user_keepout_obstacles, and add_rule_area_keepout_obstacles."""
    bi = pcb_data.board_info
    bounds = tuple(bi.board_bounds) if bi.board_bounds else None
    parent_bounds = (tuple(bi.parent_board_bounds)
                     if getattr(bi, 'parent_board_bounds', None) else None)
    outline = _poly_sig(getattr(bi, 'board_outline', None))
    outlines = tuple(_poly_sig(o) for o in (getattr(bi, 'board_outlines', None) or ()))
    cutouts = tuple(_poly_sig(c) for c in (getattr(bi, 'board_cutouts', None) or ()))
    contours = tuple(_poly_sig(c) for c in (getattr(bi, 'board_edge_contours', None) or ()))
    from mask_artwork import routing_keepouts as _rk_key
    keepouts = tuple(
        _poly_sig({kk: vv for kk, vv in k.items() if kk != '_rust_poly_cache'} if isinstance(k, dict) else k)
        for k in _rk_key(pcb_data)
    )
    kz_raw = getattr(pcb_data, 'keepout_zones', None) or ()
    kz_sig = tuple(
        (tuple(getattr(z, 'layers', ()) or ()),
         bool(getattr(z, 'no_tracks', False)),
         bool(getattr(z, 'no_vias', False)),
         bool(getattr(z, 'no_copperpour', False)),
         _poly_sig(getattr(z, 'points', None)),
         _poly_sig(getattr(z, 'polygon', None)))
        for z in kz_raw
    )
    edge_clr = (config.board_edge_clearance
                if config.board_edge_clearance > 0 else config.clearance)
    # Exact edge-band footprint pad signature for _edge_band_pad_layer_exemption
    edge_pads_sig = ('py', ())
    if bounds is not None:
        min_x, min_y, max_x, max_y = bounds
        has_non_rect = bool(outline or outlines or cutouts or contours)
        fps = getattr(pcb_data, 'footprints', None)
        _rs_done = False
        if not fps:
            edge_pads_sig = ('rs', b'', ())
            _rs_done = True
        elif _edge_pads_sig_rs is not None:
            _rs_res = _edge_pads_sig_rs(
                fps, float(min_x), float(min_y), float(max_x), float(max_y),
                float(edge_clr), has_non_rect,
            )
            if _rs_res is not None:
                _raw_b, _cust_list = _rs_res
                _cust_sig = []
                for _ord_i, pad in _cust_list:
                    polys = pad_copper_polygons(pad)
                    if has_non_rect:
                        psig = tuple(_poly_sig(p) for p in polys) if polys else ()
                        _cust_sig.append((
                            _ord_i,
                            pad.global_x, pad.global_y, pad.size_x, pad.size_y,
                            pad.shape, tuple(pad.layers), pad.rect_rotation,
                            pad.roundrect_rratio, psig,
                        ))
                    else:
                        half = math.hypot(pad.size_x * 0.5, pad.size_y * 0.5)
                        if polys:
                            for poly in polys:
                                for px, py in poly:
                                    half = max(half, abs(px - pad.global_x), abs(py - pad.global_y))
                        if (pad.global_x - half < min_x + edge_clr
                                or pad.global_x + half > max_x - edge_clr
                                or pad.global_y - half < min_y + edge_clr
                                or pad.global_y + half > max_y - edge_clr):
                            psig = tuple(_poly_sig(p) for p in polys) if polys else ()
                            _cust_sig.append((
                                _ord_i,
                                pad.global_x, pad.global_y, pad.size_x, pad.size_y,
                                pad.shape, tuple(pad.layers), pad.rect_rotation,
                                pad.roundrect_rratio, psig,
                            ))
                edge_pads_sig = ('rs', _raw_b, tuple(_cust_sig))
                _rs_done = True
        if not _rs_done:
            edge_pads = []
            for fp in (fps or {}).values():
                for pad in fp.pads:
                    if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                        continue
                    _is_cust = (pad.shape in ('custom', 'trapezoid') or bool(getattr(pad, 'polygons', None)) or bool(getattr(pad, 'trapezoid_layer_specs', None)) or bool(getattr(pad, 'trapezoid_polygons', None)))
                    polys = pad_copper_polygons(pad) if _is_cust else None
                    if has_non_rect:
                        psig = tuple(_poly_sig(p) for p in polys) if polys else ()
                        edge_pads.append((
                            pad.global_x, pad.global_y, pad.size_x, pad.size_y,
                            pad.shape, tuple(pad.layers), pad.rect_rotation,
                            pad.roundrect_rratio, psig,
                        ))
                    else:
                        half = math.hypot(pad.size_x * 0.5, pad.size_y * 0.5)
                        if polys:
                            for poly in polys:
                                for px, py in poly:
                                    half = max(half, abs(px - pad.global_x), abs(py - pad.global_y))
                        if (pad.global_x - half < min_x + edge_clr
                                or pad.global_x + half > max_x - edge_clr
                                or pad.global_y - half < min_y + edge_clr
                                or pad.global_y + half > max_y - edge_clr):
                            psig = tuple(_poly_sig(p) for p in polys) if polys else ()
                            edge_pads.append((
                                pad.global_x, pad.global_y, pad.size_x, pad.size_y,
                                pad.shape, tuple(pad.layers), pad.rect_rotation,
                                pad.roundrect_rratio, psig,
                            ))
            edge_pads_sig = ('py', tuple(edge_pads))
    layers = tuple(config.layers)
    _rules = getattr(config, 'rules', None)
    _rules_bm_min_clr = float(
        (getattr(_rules, 'board_min', None) or {}).get('min_clearance', 0.0) or 0.0
    )
    return (
        bounds, parent_bounds, outline, outlines, cutouts, contours, keepouts, kz_sig,
        bool(getattr(config, 'keepout_enabled', True)),
        edge_pads_sig,
        config.grid_step, layers,
        tuple(config.route_reserve_width(L) for L in layers),
        config.track_width, config.via_size,
        config.board_edge_clearance, extra_clearance, config.clearance,
        tuple(config.layer_clearance(L, config.clearance) for L in layers),
        getattr(config, 'min_clearance', None),
        _rules_bm_min_clr,
        id(getattr(config, 'design_rules', None)),
    )


def _stamp_edges_and_keepouts_cached(obstacles, pcb_data: PCBData,
                                     config: GridRouteConfig, coord: GridCoord,
                                     num_layers: int, extra_clearance: float,
                                     report, edge_key=None):
    """Run add_board_edge_obstacles + add_user_keepout_obstacles +
    add_rule_area_keepout_obstacles with an exact recorded-op replay cache."""
    if (isinstance(obstacles, _RungViaSink)
            or (edge_key is None
                and getattr(pcb_data, '_isolated_fill', False)
                and type(obstacles) is GridObstacleMap
                and hasattr(obstacles, 'stamp_polygon_edge_band'))):
        if not getattr(pcb_data, '_skip_rect_edge_band', False):
            report("board edge", 0, 0, force=True)
            add_board_edge_obstacles(obstacles, pcb_data, config, extra_clearance,
                                     progress=report)
        report("keepouts", 0, 0, force=True)
        add_user_keepout_obstacles(obstacles, pcb_data, config, coord, num_layers,
                                   extra_clearance)
        add_rule_area_keepout_obstacles(obstacles, pcb_data, config,
                                        extra_clearance=extra_clearance)
        return
    if edge_key is None:
        edge_key = _edge_keepout_cache_key(pcb_data, config, extra_clearance)
    _can_native_edge = (
        type(obstacles) is GridObstacleMap
        and hasattr(obstacles, 'stamp_rect_edge_band')
        and hasattr(obstacles, 'stamp_polygon_edge_band')
    )
    _cache_key = (edge_key, _can_native_edge)
    ops = _EDGE_KEEPOUT_CACHE.get(_cache_key)
    if ops is not None:
        _EDGE_KEEPOUT_CACHE.move_to_end(_cache_key)
        _replay_ops(obstacles, ops)
        return
    rec = _ReplayStampProxy(obstacles)
    report("board edge", 0, 0, force=True)
    add_board_edge_obstacles(rec, pcb_data, config, extra_clearance,
                             progress=report)
    report("keepouts", 0, 0, force=True)
    add_user_keepout_obstacles(rec, pcb_data, config, coord, num_layers,
                               extra_clearance)
    add_rule_area_keepout_obstacles(rec, pcb_data, config,
                                    extra_clearance=extra_clearance)
    if len(_EDGE_KEEPOUT_CACHE) >= _EDGE_KEEPOUT_CACHE_CAP:
        _EDGE_KEEPOUT_CACHE.popitem(last=False)
    _EDGE_KEEPOUT_CACHE[_cache_key] = rec.ops


def _extract_bga_ball_columns_meta(pcb_data: PCBData):
    """Return cached list of `(x_mm, y_mm, pitch_mm, pad_layer_name, net_id)` for
    SMD balls on BGA footprints (>=16 SMD pads with a detected BGA grid pitch)
    belonging to multi-pad nets. Cached on pcb_data by footprint dict identity."""
    fps = getattr(pcb_data, 'footprints', None)
    if not fps:
        return ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    _fast_ck = (id(fps), len(fps), id(pads_by_net), len(pads_by_net))
    if getattr(pcb_data, '_foreign_seg_arr_trust', False) or getattr(pcb_data, '_isolated_fill', False):
        _fc = getattr(pcb_data, '_bga_ball_col_fast', None)
        if _fc is not None and _fc[0] == _fast_ck:
            return _fc[1]
    multi_nets = frozenset(nid for nid, ps in pads_by_net.items() if nid != 0 and len(ps) >= 2)
    _bga_sig = tuple(
        (
            ref,
            tuple(
                (p.global_x, p.global_y, p.size_x, p.size_y,
                 getattr(p, 'drill', 0.0), getattr(p, 'net_id', 0),
                 getattr(p, 'pad_type', ''), tuple(getattr(p, 'layers', None) or ()))
                for p in pads
            ),
        )
        for ref, fp in fps.items()
        for pads in (getattr(fp, 'pads', None) or (),)
        if len(pads) >= 16
    )
    mkey = (len(fps), multi_nets, _bga_sig)
    cached = getattr(pcb_data, '_bga_ball_col_meta', None)
    if cached is not None and cached[0] == mkey:
        return cached[1]
    from bga_fanout.grid import detect_true_bga_pitch
    if not multi_nets:
        pcb_data._bga_ball_col_meta = (mkey, ())
        try:
            pcb_data._bga_ball_col_fast = (_fast_ck, ())
        except Exception:
            pass
        return ()
    out = []
    for fp in fps.values():
        pads = getattr(fp, 'pads', None) or ()
        if len(pads) < 16:
            continue
        pitch = detect_true_bga_pitch(fp)
        # Only protect BGA arrays whose pitch physically admits an inner-layer
        # routing channel between ball via columns (>= 0.65mm, e.g. 0.8mm/1.0mm
        # BGAs). On ultra-fine 0.4mm WLCSP there is no inter-ball inner channel.
        if pitch is None or pitch < 0.65 or pitch > 1.35:
            continue
        smd_pads = [p for p in pads if not getattr(p, 'drill', 0)]
        if len(smd_pads) < 16:
            continue
        for p in smd_pads:
            nid = getattr(p, 'net_id', 0) or 0
            if nid not in multi_nets:
                continue
            pl = next((l for l in (getattr(p, 'layers', None) or ())
                       if l.endswith('.Cu') and not l.startswith('*')), None)
            if pl is None:
                continue
            out.append((float(p.global_x), float(p.global_y), float(pitch), pl, int(nid)))
    res = tuple(out)
    pcb_data._bga_ball_col_meta = (mkey, res)
    try:
        pcb_data._bga_ball_col_fast = (_fast_ck, res)
    except Exception:
        pass
    return res


def _attach_bga_ball_columns(obstacles, pcb_data: PCBData, config: GridRouteConfig,
                             coord: GridCoord, layer_map: Dict[str, int]) -> None:
    """Attach Arc-shared BGA bare-ball via-column soft penalties on >=6L boards."""
    if (len(config.layers) < 6
            or not hasattr(obstacles, 'set_bga_ball_columns')
            or os.environ.get('KICAD_BGA_COLUMN_PROTECT', '1') == '0'):
        return
    meta = _extract_bga_ball_columns_meta(pcb_data)
    if not meta:
        return
    min_via_r = min(float(config.via_size), 0.25) * 0.5
    base_pad_r = min_via_r + float(config.track_width) * 0.5 + float(config.clearance)
    inv_step = coord.inv_step
    rows = []
    for x, y, pitch, pl, nid in meta:
        li = layer_map.get(pl)
        if li is None:
            continue
        r_mm = min(base_pad_r, pitch * 0.42)
        r_cells = min(64, max(1, int(round(r_mm * inv_step))))
        gx, gy = coord.to_grid(x, y)
        rows.append((gx, gy, r_cells, li, nid))
    if not rows:
        return
    col_cost = max(1000, int(round(0.6 * inv_step * 1000.0)))
    obstacles.set_bga_ball_columns(np.asarray(rows, dtype=np.int32), col_cost)


class _RungTargetProxy:
    """Routes via-only obstacle adds directly into rung `r` of a target GridObstacleMap."""
    __slots__ = ('_real', '_rung')

    def __init__(self, real, rung: int):
        self._real = real
        self._rung = int(rung)

    def add_blocked_via(self, gx, gy):
        self._real.add_blocked_via_rung(self._rung, gx, gy)

    def add_static_blocked_via(self, gx, gy):
        self._real.add_blocked_via_rung(self._rung, gx, gy)

    def add_blocked_vias_batch(self, vias):
        self._real.add_blocked_vias_rung_batch(self._rung, vias)

    def add_static_blocked_vias_batch(self, vias):
        self._real.add_blocked_vias_rung_batch(self._rung, vias)

    def add_blocked_via_spans_batch(self, spans):
        self._real.add_blocked_via_spans_rung_batch(self._rung, spans)

    def add_static_blocked_via_spans_batch(self, spans):
        self._real.add_blocked_via_spans_rung_batch(self._rung, spans)

    def add_blocked_cell(self, gx, gy, layer):
        pass

    def add_blocked_cells_batch(self, cells):
        pass

    def add_blocked_cells_layer_batch(self, cells_xy, layer):
        pass

    def add_blocked_cell_spans_batch(self, spans):
        pass

    def add_static_blocked_cell(self, gx, gy, layer):
        pass

    def add_static_blocked_cells_batch(self, cells):
        pass

    def add_static_blocked_cells_layer_batch(self, cells_xy, layer):
        pass

    def add_static_blocked_cell_spans_batch(self, spans):
        pass

    def add_offset_span_groups(self, groups, layer):
        pass

    def add_via_offset_span_groups(self, groups):
        # Route (ox, oy, spans_nx3) offset-span via groups into self._rung atomically.
        validated = []
        for ox, oy, spans in groups:
            if (isinstance(ox, bool) or not isinstance(ox, (int, np.integer))
                    or isinstance(oy, bool) or not isinstance(oy, (int, np.integer))):
                raise ValueError("add_via_offset_span_groups: ox/oy must be integers")
            ox_i = int(ox)
            oy_i = int(oy)
            if not (-2147483648 <= ox_i <= 2147483647 and -2147483648 <= oy_i <= 2147483647):
                raise ValueError("add_via_offset_span_groups: ox/oy out of i32 range")
            raw = np.asarray(spans)
            if raw.ndim != 2 or raw.shape[1] != 3:
                raise ValueError("add_via_offset_span_groups: expected (N, 3) spans")
            if raw.dtype.kind not in ('i', 'u'):
                raise ValueError("add_via_offset_span_groups: spans must have integer dtype")
            if raw.shape[0] == 0:
                continue
            if int(raw.min()) < -2147483648 or int(raw.max()) > 2147483647:
                raise ValueError("add_via_offset_span_groups: span operand out of i32 range")
            arr = raw.astype(np.int64, copy=False)
            shifted = np.empty_like(arr)
            shifted[:, 0] = arr[:, 0] + ox_i
            shifted[:, 1] = arr[:, 1] + oy_i
            shifted[:, 2] = arr[:, 2] + oy_i
            if (int(shifted.min()) < -2147483648) or (int(shifted.max()) > 2147483647):
                raise ValueError("add_via_offset_span_groups: span coordinate overflows i32")
            validated.append(np.ascontiguousarray(shifted, dtype=np.int32))
        for arr_i32 in validated:
            self._real.add_blocked_via_spans_rung_batch(self._rung, arr_i32)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _remove_recorded_ops_rung(obstacles, rung: int, ops):
    for kind, data in ops:
        if kind in ('vb', 'svb'):
            obstacles.remove_blocked_vias_rung_batch(rung, data)
        elif kind in ('vs', 'svs'):
            obstacles.remove_blocked_via_spans_rung_batch(rung, data)
        elif kind in ('v1', 'sv1'):
            obstacles.remove_blocked_via_rung(rung, data[0], data[1])


def _build_or_clone_single_net_template(
    pcb_data: PCBData, config: GridRouteConfig, excluded_nid: int,
    extra_clearance: float, net_clearances: dict, effective_clearance: float,
    coord: GridCoord, num_layers: int, layer_map: Dict[str, int],
    _obstacle_clearance,
    window_gx_bbox: Optional[Tuple[int, int, int, int]] = None,
):
    """Build or reuse an ALL-NETS dynamic GridObstacleMap template on pcb_data
    for single-net builds (`len(nets_to_route) == 1`, `excluded_nid != 0`,
    `static_base=False`, `_rung_pass=False`).

    Returns a fresh independent `.clone()` with ONLY `excluded_nid`'s exact
    recorded stamps removed, or None to fall back to the normal build path.
    """
    if (excluded_nid == 0
            or _rust_copper_geom_digest is None
            or _rust_tap_window_items_digest is None
            or len(pcb_data.pads_by_net) < 12
            or getattr(pcb_data, 'sense_branches', None)
            or getattr(config, 'pour_barriers', None)
            or any(getattr(s, 'graphic', False) and getattr(s, 'owner_ref', '')
                   for s in pcb_data.segments)
            or os.environ.get('KICAD_BASE_MAP_TEMPLATE', '1') == '0'):
        return None
    from obstacle_cache import via_rungs as _via_rungs, _small_via_pair
    _all_rungs = tuple(_via_rungs(config, pcb_data))
    _env_small = _small_via_pair(config, pcb_data)
    _active_rungs = tuple(
        (_r, (_d, _h)) for _r, (_d, _h) in enumerate(_all_rungs, 1)
        if not (_env_small is not None and _r == 1)
    )
    if _active_rungs and (
            not hasattr(GridObstacleMap, 'remove_blocked_via_spans_rung_batch')
            or not hasattr(GridObstacleMap, 'normalize_via_rung_counts')):
        return None

    # Fast 1-shot cheap pre-filter: every element of `cheap_key` is a pure
    # deterministic function of `tpl_key`, so if `cheap_key` has never been seen
    # before, `tpl_key` CANNOT be in cache or `_BASE_MAP_SEEN_KEYS`. Skips
    # expensive per-net pad digests & net-tie scans on 1-shot rescue windows.
    edge_key = _edge_keepout_cache_key(pcb_data, config, extra_clearance)
    is_window = bool(getattr(pcb_data, '_isolated_fill', False))
    _cheap_key = (
        is_window, 0 if is_window else getattr(pcb_data, '_copper_epoch', 0),
        edge_key,
        len(pcb_data.segments), len(pcb_data.vias), len(pcb_data.pads_by_net),
        effective_clearance, _obstacle_clearance(0),
        config.via_drill, config.hole_to_hole_clearance,
        _active_rungs,
    )
    if window_gx_bbox is None:
        if _cheap_key not in _BASE_MAP_CHEAP_SEEN:
            while len(_BASE_MAP_CHEAP_SEEN) >= _BASE_MAP_CHEAP_SEEN_CAP:
                _BASE_MAP_CHEAP_SEEN.popitem(last=False)
            _BASE_MAP_CHEAP_SEEN[_cheap_key] = None
            return None
        _BASE_MAP_CHEAP_SEEN.move_to_end(_cheap_key)
    elif not hasattr(GridObstacleMap, 'clone_window'):
        return None

    # Bail out on boards with net-tie corridors or #441 plated-under-drill pads
    _tie_corridors = _compute_net_tie_corridors(pcb_data, config, coord)
    if _tie_corridors:
        return None
    for _ps in pcb_data.pads_by_net.values():
        for _p in _ps:
            if (_p.drill > 0 and _pad_has_copper(_p)
                    and max(_p.size_x, _p.size_y) < _p.drill):
                return None
    copper_sig = _rust_copper_geom_digest(pcb_data.segments, pcb_data.vias)
    if copper_sig is None:
        return None
    _ps_parts = []
    _win_val_fn = None
    for _nid, _ps in sorted(pcb_data.pads_by_net.items()):
        if not _ps:
            _ps_parts.append((_nid, 0))
        else:
            if _RUST_WIN_DIGEST_HAS_NESTED:
                _d = _rust_tap_window_items_digest(_ps, Pad, 2, True)
            else:
                _d = _rust_tap_window_items_digest(_ps, Pad, 2)
            if _d is None:
                # Exact structural fallback for custom/trapezoid pad nets so
                # boards with custom pads (e.g. USB-C shields) still hit template cache.
                if _rust_window_value_digest is not None:
                    _wvd = _rust_window_value_digest(_ps)
                    if _wvd is not None:
                        _d = (_OM_WVD_FAST_TAG, _wvd[0], tuple(_wvd[1]))
                if _d is None:
                    if _win_val_fn is None:
                        from plane_pad_tap import _window_value as _win_val_fn
                    _d = (_OM_WVD_PY_TAG, tuple(_win_val_fn(_p) for _p in _ps))
            _ps_parts.append((_nid, _d))
    pads_sig = tuple(_ps_parts)
    bga_zones_sig = tuple(tuple(z[:4]) for z in (config.bga_exclusion_zones or ()))
    hole_clr = resolve_hole_clearance(pcb_data, config)
    tpl_key = (
        copper_sig, pads_sig, edge_key, effective_clearance,
        _obstacle_clearance(0),
        config.via_drill, config.hole_to_hole_clearance, hole_clr,
        config.bga_proximity_radius, config.bga_proximity_cost,
        bga_zones_sig,
        defaults.DIAGONAL_MARGIN, defaults.NPTH_TO_TRACK_CLEARANCE,
        _safe_dict_sig(getattr(config, 'layer_widths', None)),
        _safe_dict_sig(getattr(config, 'layer_clearances', None)),
        bool(getattr(config, 'reserve_layer_widths', False)),
        _safe_dict_sig(getattr(config, 'track_clearances', None)),
        _active_rungs,
        (_extract_bga_ball_columns_meta(pcb_data)
         if (len(config.layers) >= 6
             and os.environ.get('KICAD_BGA_COLUMN_PROTECT', '1') != '0')
         else ()),
    )

    cache = _BASE_MAP_WINDOW_TEMPLATE_CACHE if is_window else _BASE_MAP_TEMPLATE_CACHE
    if is_window:
        cache_cap = _BASE_MAP_WINDOW_TEMPLATE_CACHE_CAP
    else:
        _bb_tcap = getattr(getattr(pcb_data, 'board_info', None), 'board_bounds', None)
        _bcells_tcap = 0.0
        if _bb_tcap and len(_bb_tcap) >= 4:
            try:
                _gs_tcap = float(getattr(config, 'grid_step', 0.1) or 0.1)
                _dx_tcap = abs(float(_bb_tcap[2]) - float(_bb_tcap[0]))
                _dy_tcap = abs(float(_bb_tcap[3]) - float(_bb_tcap[1]))
                if _gs_tcap > 0.0 and math.isfinite(_gs_tcap) and math.isfinite(_dx_tcap) and math.isfinite(_dy_tcap):
                    _bcells_tcap = (_dx_tcap / _gs_tcap) * (_dy_tcap / _gs_tcap)
            except (TypeError, ValueError):
                _bcells_tcap = 0.0
        cache_cap = 2 if _bcells_tcap > 2_000_000 else _BASE_MAP_TEMPLATE_CACHE_CAP
    entry = cache.get(tpl_key)
    _diff_nids = ()
    if entry is not None:
        _c_nc = entry[4]
        _all_c_nids = entry[5]
        _check_nids = (set(_c_nc) | set(net_clearances)) & _all_c_nids
        _diffs = []
        for _dn in _check_nids:
            if _dn == excluded_nid:
                continue
            if _c_nc.get(_dn, effective_clearance) != _obstacle_clearance(_dn):
                _diffs.append(_dn)
                if len(_diffs) > 4:
                    break
        if (len(_diffs) > 4
                or (_diffs and _active_rungs)
                or (_diffs and (excluded_nid in entry[2] or excluded_nid in entry[3]))):
            entry = None
        else:
            _diff_nids = tuple(_diffs)
    if entry is None:
        # Codex M3: evict down to cache_cap - 1 BEFORE allocating a new heavy template
        while len(cache) >= cache_cap:
            cache.popitem(last=False)
        # Record tpl_key in _BASE_MAP_SEEN_KEYS for observability; 2-touch
        # admission was already enforced by _BASE_MAP_CHEAP_SEEN above.
        if tpl_key not in _BASE_MAP_SEEN_KEYS:
            while len(_BASE_MAP_SEEN_KEYS) >= _BASE_MAP_SEEN_KEYS_CAP:
                _BASE_MAP_SEEN_KEYS.popitem(last=False)
            _BASE_MAP_SEEN_KEYS[tpl_key] = None
        else:
            _BASE_MAP_SEEN_KEYS.move_to_end(tpl_key)
        # Build ALL-NETS dynamic obstacle map once, recording exact per-net stamps
        tpl_map = GridObstacleMap(num_layers)
        bga_prox_radius_grid = (coord.to_grid_dist(config.bga_proximity_radius)
                                if config.bga_proximity_cost > 0 else 0)
        tpl_map.set_bga_proximity_radius(bga_prox_radius_grid)
        for zone in config.bga_exclusion_zones:
            min_x, min_y, max_x, max_y = zone[:4]
            gmin_x, gmin_y = coord.to_grid(min_x, min_y)
            gmax_x, gmax_y = coord.to_grid(max_x, max_y)
            tpl_map.set_bga_zone(gmin_x, gmin_y, gmax_x, gmax_y)

        _own_pad_nets = {}
        if any(getattr(s, 'graphic', False) and getattr(s, 'owner_ref', '')
               for s in pcb_data.segments):
            from check_drc import graphic_own_pad_nets
            _own_pad_nets = graphic_own_pad_nets(pcb_data)
        _own_pad_rows: Dict[int, list] = {}
        _own_pad_via_rows: Dict[int, list] = {}

        # Per-net exact removal buckets (only for nid != 0)
        net_cell_spans: Dict[int, list] = {}
        net_via_spans: Dict[int, list] = {}
        net_cell_pts: Dict[int, Dict[int, list]] = {}
        net_via_pts: Dict[int, list] = {}
        net_extra_ops: Dict[int, list] = {}

        _seg_cell_batch: Dict[int, list] = {}
        _seg_via_batch: list = []

        for seg in pcb_data.segments:
            snid = seg.net_id
            _lift_nets = _own_pad_nets.get(id(seg)) if _own_pad_nets else None
            layer_idx = layer_map.get(seg.layer)
            if layer_idx is None:
                if seg.layer.endswith('.Cu'):
                    seg_width = seg.width if getattr(seg, 'width', 0) > 0 else config.track_width
                    seg_clearance = config.layer_clearance(seg.layer, _obstacle_clearance(snid))
                    via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance + extra_clearance
                    vias_arr = segment_blocked_spans(
                        seg.start_x, seg.start_y, seg.end_x, seg.end_y,
                        via_block_mm, coord.grid_step)
                    if len(vias_arr):
                        _seg_via_batch.append(vias_arr)
                        if snid != 0:
                            net_via_spans.setdefault(snid, []).append(vias_arr)
                continue
            reserve_width = config.route_reserve_width(seg.layer)
            seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
            seg_clearance = config.layer_clearance(seg.layer, _obstacle_clearance(snid))
            trk_clearance = config.track_obstacle_clearance(snid, seg_clearance)
            expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
            via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance + extra_clearance
            cells_arr = segment_blocked_spans(
                seg.start_x, seg.start_y, seg.end_x, seg.end_y,
                expansion_mm, coord.grid_step)
            if len(cells_arr):
                _seg_cell_batch.setdefault(layer_idx, []).append(cells_arr)
                if _lift_nets or snid != 0:
                    _rows = np.empty((len(cells_arr), 4), dtype=np.int32)
                    _rows[:, :3] = cells_arr
                    _rows[:, 3] = layer_idx
                    if _lift_nets:
                        for _ln in _lift_nets:
                            _own_pad_rows.setdefault(_ln, []).append(_rows)
                    if snid != 0:
                        net_cell_spans.setdefault(snid, []).append(_rows)
            vias_arr = segment_blocked_spans(
                seg.start_x, seg.start_y, seg.end_x, seg.end_y,
                via_block_mm, coord.grid_step)
            if len(vias_arr):
                _seg_via_batch.append(vias_arr)
                if _lift_nets:
                    for _ln in _lift_nets:
                        _own_pad_via_rows.setdefault(_ln, []).append(vias_arr)
                if snid != 0:
                    net_via_spans.setdefault(snid, []).append(vias_arr)

        for _li, _arrs in sorted(_seg_cell_batch.items()):
            _sp = np.concatenate(_arrs) if len(_arrs) > 1 else _arrs[0]
            _rows = np.empty((len(_sp), 4), dtype=np.int32)
            _rows[:, :3] = _sp
            _rows[:, 3] = _li
            tpl_map.add_blocked_cell_spans_batch(np.ascontiguousarray(_rows))
        if _seg_via_batch:
            _vall = np.concatenate(_seg_via_batch) if len(_seg_via_batch) > 1 else _seg_via_batch[0]
            tpl_map.add_blocked_via_spans_batch(np.ascontiguousarray(_vall.astype(np.int32)))

        # Filled graphic shapes
        from check_drc import filled_graphic_shapes, filled_graphic_lift_nets
        _filled = filled_graphic_shapes(pcb_data)
        if _filled:
            _clip = getattr(pcb_data.board_info, 'board_bounds', None)
            _fps = getattr(pcb_data, 'footprints', None) or {}
            fg_cells = []
            fg_vias = []
            for _sh in _filled:
                _vrows = filled_graphic_interior_runs(pcb_data, coord, _sh, _clip)
                if not len(_vrows):
                    continue
                _lift = (filled_graphic_lift_nets(_sh, _own_pad_nets, _fps)
                         if _own_pad_nets else frozenset())
                _li = layer_map.get(_sh.layer)
                if _li is not None:
                    _rows = _interior_run_rows(_vrows, _li)
                    fg_cells.append(_rows)
                    for _ln in _lift:
                        _own_pad_rows.setdefault(_ln, []).append(_rows)
                    if _sh.net_id != 0:
                        net_cell_spans.setdefault(_sh.net_id, []).append(_rows)
                fg_vias.append(_vrows)
                for _ln in _lift:
                    _own_pad_via_rows.setdefault(_ln, []).append(_vrows)
                if _sh.net_id != 0:
                    net_via_spans.setdefault(_sh.net_id, []).append(_vrows)
            if fg_cells:
                tpl_map.add_blocked_cell_spans_batch(np.concatenate(fg_cells))
            if fg_vias:
                tpl_map.add_blocked_via_spans_batch(np.concatenate(fg_vias))

        # Vias (batched + recorded per net)
        _via_cell_sink: Dict[int, list] = {}
        _via_via_sink: list = []
        _via_exp_cache: Dict[tuple, list] = {}
        for via in pcb_data.vias:
            vnid = via.net_id
            via_size = via.size if hasattr(via, 'size') and via.size > 0 else config.via_size
            via_clearance = _obstacle_clearance(vnid)
            ekey = (via_size, via_clearance)
            via_track_expansion_grid = _via_exp_cache.get(ekey)
            if via_track_expansion_grid is None:
                via_track_expansion_grid = _via_track_expansion_per_layer(
                    via_size, config, coord, via_clearance, extra_clearance)
                _via_exp_cache[ekey] = via_track_expansion_grid
            via_via_mm = via_size / 2 + config.via_size / 2 + config.stack_clearance(via_clearance)
            via_via_expansion_grid = max(1.0, via_via_mm * coord.inv_step)
            if vnid != 0:
                nc_sink = net_cell_pts.setdefault(vnid, {})
                nv_sink = net_via_pts.setdefault(vnid, [])
                _add_via_obstacle(
                    tpl_map, via, coord, num_layers, via_track_expansion_grid,
                    via_via_expansion_grid, diagonal_margin=defaults.DIAGONAL_MARGIN,
                    routing_layers=config.layers, cell_sink=nc_sink, via_sink=nv_sink)
            else:
                _add_via_obstacle(
                    tpl_map, via, coord, num_layers, via_track_expansion_grid,
                    via_via_expansion_grid, diagonal_margin=defaults.DIAGONAL_MARGIN,
                    routing_layers=config.layers, cell_sink=_via_cell_sink, via_sink=_via_via_sink)
        _flush_cell_sink(tpl_map, _via_cell_sink)
        _flush_via_sink(tpl_map, _via_via_sink)

        # Pads (batched + recorded per net)
        _pad_cell_sink: Dict[int, list] = {}
        _pad_via_sink: list = []
        for nid, pads in pcb_data.pads_by_net.items():
            clr_ov = _obstacle_clearance(nid)
            if nid != 0:
                nc_sink = net_cell_pts.setdefault(nid, {})
                nv_sink = net_via_pts.setdefault(nid, [])
                for pad in pads:
                    if pad_copper_polygons(pad):
                        rec = _ReplayStampProxy(tpl_map)
                        _add_pad_obstacle(rec, pad, coord, layer_map, config,
                                          extra_clearance, clearance_override=clr_ov)
                        if rec.ops:
                            net_extra_ops.setdefault(nid, []).extend(rec.ops)
                    else:
                        _add_pad_obstacle(tpl_map, pad, coord, layer_map, config,
                                          extra_clearance, clearance_override=clr_ov,
                                          cell_sink=nc_sink, via_sink=nv_sink)
            else:
                for pad in pads:
                    _add_pad_obstacle(tpl_map, pad, coord, layer_map, config,
                                      extra_clearance, clearance_override=clr_ov,
                                      cell_sink=_pad_cell_sink, via_sink=_pad_via_sink)
        _flush_cell_sink(tpl_map, _pad_cell_sink)
        _flush_via_sink(tpl_map, _pad_via_sink)

        # Flush & compact all per-net dynamic stamps into tpl_map AND build compact removal arrays
        per_net_remove: Dict[int, tuple] = {}
        all_nids = set(net_cell_spans) | set(net_via_spans) | set(net_cell_pts) | set(net_via_pts) | set(net_extra_ops)
        all_cpts_by_layer: Dict[int, list] = {}
        all_vpts: list = []
        for nid in all_nids:
            cs_list = net_cell_spans.get(nid)
            cs_arr = (np.ascontiguousarray(np.concatenate(cs_list) if len(cs_list) > 1 else cs_list[0])
                      if cs_list else None)
            vs_list = net_via_spans.get(nid)
            vs_arr = (np.ascontiguousarray((np.concatenate(vs_list) if len(vs_list) > 1 else vs_list[0]).astype(np.int32))
                      if vs_list else None)
            cpts_dict = net_cell_pts.get(nid)
            cp_rows_list = []
            if cpts_dict:
                for li, arrs in sorted(cpts_dict.items()):
                    cells = np.concatenate(arrs) if len(arrs) > 1 else arrs[0]
                    all_cpts_by_layer.setdefault(li, []).append(cells)
                    rows = np.empty((len(cells), 3), dtype=np.int32)
                    rows[:, :2] = cells
                    rows[:, 2] = li
                    cp_rows_list.append(rows)
            cp_arr = (np.ascontiguousarray(np.concatenate(cp_rows_list) if len(cp_rows_list) > 1 else cp_rows_list[0])
                      if cp_rows_list else None)
            vp_list = net_via_pts.get(nid)
            if vp_list:
                vcat = np.concatenate(vp_list) if len(vp_list) > 1 else vp_list[0]
                vp_arr = np.ascontiguousarray(vcat.astype(np.int32))
                all_vpts.append(vp_arr)
            else:
                vp_arr = None
            ex_ops = net_extra_ops.get(nid)
            per_net_remove[nid] = (cs_arr, vs_arr, cp_arr, vp_arr, ex_ops)
        _flush_cell_sink(tpl_map, all_cpts_by_layer)
        _flush_via_sink(tpl_map, all_vpts)

        # Board edges, keepouts (replay cached!), and net-independent drill holes
        _noop_report = _obstacle_progress_reporter(None)
        _stamp_edges_and_keepouts_cached(
            tpl_map, pcb_data, config, coord, num_layers, extra_clearance,
            _noop_report, edge_key=edge_key)
        add_drill_hole_obstacles(tpl_map, pcb_data, config, set(), extra_clearance)

        own_pad_lift = {
            _nid: np.ascontiguousarray(np.concatenate(_rws))
            for _nid, _rws in _own_pad_rows.items() if _rws}
        own_pad_via_lift = {
            _nid: np.ascontiguousarray(np.concatenate(_rws))
            for _nid, _rws in _own_pad_via_rows.items() if _rws}

        all_source_nids = set(all_nids)
        for _s in pcb_data.segments:
            if _s.net_id != 0:
                all_source_nids.add(_s.net_id)
        for _v in pcb_data.vias:
            if _v.net_id != 0:
                all_source_nids.add(_v.net_id)
        for _pnid, _pps in pcb_data.pads_by_net.items():
            if _pnid != 0 and _pps:
                all_source_nids.add(_pnid)
        cached_nc_map = {
            _nid: _obstacle_clearance(_nid)
            for _nid in all_source_nids
            if _obstacle_clearance(_nid) != effective_clearance
        }
        per_rung_remove: Dict[int, Dict[int, tuple]] = {}
        if _active_rungs:
            from dataclasses import replace as _dc_replace
            for _r, (_rd, _rh) in _active_rungs:
                _rcfg = _dc_replace(config, via_size=_rd, via_drill=_rh)
                _r_proxy = _RungTargetProxy(tpl_map, _r)
                _r_vs: Dict[int, list] = {}
                _r_vp: Dict[int, list] = {}
                _r_ops: Dict[int, list] = {}
                _r_seg_vb: list = []
                for _seg in pcb_data.segments:
                    _snid = _seg.net_id
                    if not _seg.layer.endswith('.Cu'):
                        continue
                    _sw = _seg.width if getattr(_seg, 'width', 0) > 0 else (
                        _rcfg.get_track_width(_seg.layer) if _seg.layer in layer_map else _rcfg.track_width)
                    _sc = _rcfg.layer_clearance(_seg.layer, _obstacle_clearance(_snid))
                    _vb = _rcfg.via_size / 2 + _sw / 2 + _sc + extra_clearance
                    _va = segment_blocked_spans(
                        _seg.start_x, _seg.start_y, _seg.end_x, _seg.end_y,
                        _vb, coord.grid_step)
                    if len(_va):
                        _r_seg_vb.append(_va)
                        if _snid != 0:
                            _r_vs.setdefault(_snid, []).append(_va)
                if _r_seg_vb:
                    _vall = np.concatenate(_r_seg_vb) if len(_r_seg_vb) > 1 else _r_seg_vb[0]
                    tpl_map.add_blocked_via_spans_rung_batch(_r, np.ascontiguousarray(_vall.astype(np.int32)))
                if _filled:
                    _r_fgv = []
                    for _sh in _filled:
                        _vr = filled_graphic_interior_runs(pcb_data, coord, _sh, _clip)
                        if len(_vr):
                            _r_fgv.append(_vr)
                            if _sh.net_id != 0:
                                _r_vs.setdefault(_sh.net_id, []).append(_vr)
                    if _r_fgv:
                        tpl_map.add_blocked_via_spans_rung_batch(_r, np.concatenate(_r_fgv))
                _r_vpts_all: list = []
                for _via in pcb_data.vias:
                    _vnid = _via.net_id
                    _vs = _via.size if hasattr(_via, 'size') and _via.size > 0 else _rcfg.via_size
                    _vc = _obstacle_clearance(_vnid)
                    _vvg = max(1.0, (_vs / 2 + _rcfg.via_size / 2 + _rcfg.stack_clearance(_vc)) * coord.inv_step)
                    _vsink = _r_vp.setdefault(_vnid, []) if _vnid != 0 else _r_vpts_all
                    _add_via_obstacle(
                        _r_proxy, _via, coord, num_layers, [1] * num_layers,
                        _vvg, diagonal_margin=defaults.DIAGONAL_MARGIN,
                        routing_layers=_rcfg.layers, cell_sink={}, via_sink=_vsink)
                for _nid, _pads in pcb_data.pads_by_net.items():
                    _clr_ov = _obstacle_clearance(_nid)
                    _vsink = _r_vp.setdefault(_nid, []) if _nid != 0 else _r_vpts_all
                    for _pad in _pads:
                        if pad_copper_polygons(_pad):
                            _rec = _ReplayStampProxy(_r_proxy)
                            _add_pad_obstacle(_rec, _pad, coord, layer_map, _rcfg,
                                              extra_clearance, clearance_override=_clr_ov)
                            if _rec.ops and _nid != 0:
                                _r_ops.setdefault(_nid, []).extend(_rec.ops)
                        else:
                            _add_pad_obstacle(_r_proxy, _pad, coord, layer_map, _rcfg,
                                              extra_clearance, clearance_override=_clr_ov,
                                              cell_sink={}, via_sink=_vsink)
                _r_rem: Dict[int, tuple] = {}
                for _nid in set(_r_vs) | set(_r_vp) | set(_r_ops):
                    _vsl = _r_vs.get(_nid)
                    _vsa = (np.ascontiguousarray((np.concatenate(_vsl) if len(_vsl) > 1 else _vsl[0]).astype(np.int32))
                            if _vsl else None)
                    _vpl = _r_vp.get(_nid)
                    if _vpl:
                        _vpa = np.ascontiguousarray((np.concatenate(_vpl) if len(_vpl) > 1 else _vpl[0]).astype(np.int32))
                        _r_vpts_all.append(_vpa)
                    else:
                        _vpa = None
                    _r_rem[_nid] = (_vsa, _vpa, _r_ops.get(_nid))
                if _r_vpts_all:
                    _vcat = np.concatenate(_r_vpts_all) if len(_r_vpts_all) > 1 else _r_vpts_all[0]
                    tpl_map.add_blocked_vias_rung_batch(_r, np.ascontiguousarray(_vcat.astype(np.int32)))
                _r_edge_key = _edge_keepout_cache_key(pcb_data, _rcfg, extra_clearance)
                _stamp_edges_and_keepouts_cached(
                    _r_proxy, pcb_data, _rcfg, coord, num_layers, extra_clearance,
                    _noop_report, edge_key=_r_edge_key)
                add_drill_hole_obstacles(_r_proxy, pcb_data, _rcfg, set(), extra_clearance)
                per_rung_remove[_r] = _r_rem

        _attach_bga_ball_columns(tpl_map, pcb_data, config, coord, layer_map)
        entry = (tpl_map, per_net_remove, own_pad_lift, own_pad_via_lift,
                 cached_nc_map, frozenset(all_source_nids), per_rung_remove)
        while len(cache) >= cache_cap:
            cache.popitem(last=False)
        cache[tpl_key] = entry
    else:
        cache.move_to_end(tpl_key)
        # Codex M3: enforce adaptive reduced cap on large-board hits as well
        while len(cache) > cache_cap:
            cache.popitem(last=False)

    tpl_map, per_net_remove, own_pad_lift, own_pad_via_lift, _c_nc_unused, _all_nids_unused, per_rung_remove = entry
    if window_gx_bbox is not None:
        out = tpl_map.clone_window(int(window_gx_bbox[0]), int(window_gx_bbox[1]),
                                   int(window_gx_bbox[2]), int(window_gx_bbox[3]))
    else:
        out = tpl_map.clone()

    def _unstamp_net(_nid_u):
        _rem = per_net_remove.get(_nid_u)
        if _rem is not None:
            cs_arr, vs_arr, cp_arr, vp_arr, ex_ops = _rem
            if cs_arr is not None and len(cs_arr):
                out.remove_blocked_cell_spans_batch(cs_arr)
            if vs_arr is not None and len(vs_arr):
                out.remove_blocked_via_spans_batch(vs_arr)
            if cp_arr is not None and len(cp_arr):
                out.remove_blocked_cells_batch(cp_arr)
            if vp_arr is not None and len(vp_arr):
                out.remove_blocked_vias_batch(vp_arr)
            if ex_ops:
                _remove_recorded_ops(out, ex_ops)
        for _rr, _rdict in per_rung_remove.items():
            _rrem = _rdict.get(_nid_u)
            if _rrem is not None:
                _rvs, _rvp, _rops = _rrem
                if _rvs is not None and len(_rvs):
                    out.remove_blocked_via_spans_rung_batch(_rr, _rvs)
                if _rvp is not None and len(_rvp):
                    out.remove_blocked_vias_rung_batch(_rr, _rvp)
                if _rops:
                    _remove_recorded_ops_rung(out, _rr, _rops)

    _unstamp_net(excluded_nid)
    if _active_rungs:
        for _r, _ in _active_rungs:
            out.normalize_via_rung_counts(_r)
    if _diff_nids:
        _diff_set = set(_diff_nids)
        for _dn in _diff_nids:
            _unstamp_net(_dn)
        # Re-stamp the <=4 nets whose per-net clearance differed (e.g. net_rescue
        # dropping the previous rescued net's entry from rung_clearances).
        _d_seg_cells: Dict[int, list] = {}
        _d_seg_vias: list = []
        for _seg in pcb_data.segments:
            if _seg.net_id not in _diff_set:
                continue
            _snid = _seg.net_id
            _li = layer_map.get(_seg.layer)
            if _li is None:
                if _seg.layer.endswith('.Cu'):
                    _sw = _seg.width if getattr(_seg, 'width', 0) > 0 else config.track_width
                    _sc = config.layer_clearance(_seg.layer, _obstacle_clearance(_snid))
                    _vb = config.via_size / 2 + _sw / 2 + _sc + extra_clearance
                    _va = segment_blocked_spans(_seg.start_x, _seg.start_y, _seg.end_x, _seg.end_y, _vb, coord.grid_step)
                    if len(_va):
                        _d_seg_vias.append(_va)
                continue
            _rw = config.route_reserve_width(_seg.layer)
            _sw = _seg.width if hasattr(_seg, 'width') and _seg.width > 0 else config.get_track_width(_seg.layer)
            _sc = config.layer_clearance(_seg.layer, _obstacle_clearance(_snid))
            _tc = config.track_obstacle_clearance(_snid, _sc)
            _em = _rw / 2 + _sw / 2 + _tc + extra_clearance
            _vb = config.via_size / 2 + _sw / 2 + _sc + extra_clearance
            _ca = segment_blocked_spans(_seg.start_x, _seg.start_y, _seg.end_x, _seg.end_y, _em, coord.grid_step)
            if len(_ca):
                _d_seg_cells.setdefault(_li, []).append(_ca)
            _va = segment_blocked_spans(_seg.start_x, _seg.start_y, _seg.end_x, _seg.end_y, _vb, coord.grid_step)
            if len(_va):
                _d_seg_vias.append(_va)
        for _li, _arrs in sorted(_d_seg_cells.items()):
            _sp = np.concatenate(_arrs) if len(_arrs) > 1 else _arrs[0]
            _rows = np.empty((len(_sp), 4), dtype=np.int32)
            _rows[:, :3] = _sp
            _rows[:, 3] = _li
            out.add_blocked_cell_spans_batch(np.ascontiguousarray(_rows))
        if _d_seg_vias:
            _vall = np.concatenate(_d_seg_vias) if len(_d_seg_vias) > 1 else _d_seg_vias[0]
            out.add_blocked_via_spans_batch(np.ascontiguousarray(_vall.astype(np.int32)))
        from check_drc import filled_graphic_shapes as _fgs_d
        _filled_d = [sh for sh in _fgs_d(pcb_data) if sh.net_id in _diff_set]
        if _filled_d:
            _clip_d = getattr(pcb_data.board_info, 'board_bounds', None)
            _fgc, _fgv = [], []
            for _sh in _filled_d:
                _vr = filled_graphic_interior_runs(pcb_data, coord, _sh, _clip_d)
                if not len(_vr):
                    continue
                _li = layer_map.get(_sh.layer)
                if _li is not None:
                    _fgc.append(_interior_run_rows(_vr, _li))
                _fgv.append(_vr)
            if _fgc:
                out.add_blocked_cell_spans_batch(np.concatenate(_fgc))
            if _fgv:
                out.add_blocked_via_spans_batch(np.concatenate(_fgv))
        _d_vc: Dict[int, list] = {}
        _d_vv: list = []
        for _via in pcb_data.vias:
            if _via.net_id not in _diff_set:
                continue
            _vs = _via.size if hasattr(_via, 'size') and _via.size > 0 else config.via_size
            _vc = _obstacle_clearance(_via.net_id)
            _vte = _via_track_expansion_per_layer(_vs, config, coord, _vc, extra_clearance)
            _vvg = max(1.0, (_vs / 2 + config.via_size / 2 + config.stack_clearance(_vc)) * coord.inv_step)
            _add_via_obstacle(out, _via, coord, num_layers, _vte, _vvg,
                              diagonal_margin=defaults.DIAGONAL_MARGIN,
                              routing_layers=config.layers, cell_sink=_d_vc, via_sink=_d_vv)
        _flush_cell_sink(out, _d_vc)
        _flush_via_sink(out, _d_vv)
        _d_pc: Dict[int, list] = {}
        _d_pv: list = []
        for _dn in _diff_nids:
            _co = _obstacle_clearance(_dn)
            for _pad in pcb_data.pads_by_net.get(_dn, ()):
                if pad_copper_polygons(_pad):
                    _add_pad_obstacle(out, _pad, coord, layer_map, config,
                                      extra_clearance, clearance_override=_co)
                else:
                    _add_pad_obstacle(out, _pad, coord, layer_map, config,
                                      extra_clearance, clearance_override=_co,
                                      cell_sink=_d_pc, via_sink=_d_pv)
        _flush_cell_sink(out, _d_pc)
        _flush_via_sink(out, _d_pv)

    pcb_data._net_tie_lift = {}
    pcb_data._net_tie_price = {}
    pcb_data._graphic_own_pad_lift = {k: v.copy() for k, v in own_pad_lift.items()}
    pcb_data._graphic_own_pad_via_lift = {k: v.copy() for k, v in own_pad_via_lift.items()}
    return out


def build_windowed_single_net_from_template(
    pcb_data: PCBData,
    config: GridRouteConfig,
    excluded_nid: int,
    net_clearances: Optional[dict],
    window_gx_bbox: Tuple[int, int, int, int],
    extra_clearance: float = 0.0,
) -> Optional[GridObstacleMap]:
    """Serve a windowed single-net obstacle map from the cached full-board all-nets
    template via Rust `clone_window()` (<0.05ms), avoiding O(N_windows) full window
    stamping during net_rescue. Returns None when template eligibility declines so
    the caller can fall back to the local window build."""
    if net_clearances is None:
        net_clearances = {}
    coord = GridCoord(config.grid_step)
    num_layers = len(config.layers)
    layer_map = build_layer_map(config.layers)
    max_net_clearance = net_clearances.get(excluded_nid, 0.0)
    effective_clearance = max(config.clearance, max_net_clearance)

    def _obstacle_clearance(net_id):
        return max(effective_clearance, net_clearances.get(net_id, config.clearance))

    return _build_or_clone_single_net_template(
        pcb_data, config, excluded_nid,
        extra_clearance, net_clearances, effective_clearance,
        coord, num_layers, layer_map, _obstacle_clearance,
        window_gx_bbox=window_gx_bbox,
    )


class _StaticStampProxy:
    """#422: transparent wrapper that redirects every blocked-cell/via ADD to the
    permanent static keep-out bitmap (``add_static_blocked_*``) instead of the
    refcount hashmaps. Used to build a BASE obstacle map whose cells are all
    permanent for the run (non-target, non-rippable copper + board geometry; base
    is never mutated after construction, and target/rippable nets live in the
    per-net caches added to a CLONE of base). Stamping straight to the bitmap
    avoids ever materialising the multi-million-entry dynamic hashmap for base,
    so its later working clone carries base as ~1 bit/cell. All other methods
    (cost maps, BGA zones, source/target, is_blocked, ...) pass through unchanged.
    Byte-identical: is_blocked/is_via_blocked OR the static bitmap, so a
    statically stamped cell blocks exactly as a refcount entry would."""
    __slots__ = ("_real",)

    def __init__(self, real):
        object.__setattr__(self, "_real", real)

    def unwrap(self):
        return self._real

    def add_blocked_cell(self, gx, gy, layer):
        self._real.add_static_blocked_cell(gx, gy, layer)

    def add_blocked_via(self, gx, gy):
        self._real.add_static_blocked_via(gx, gy)

    def add_blocked_cells_batch(self, cells):
        self._real.add_static_blocked_cells_batch(cells)

    def add_blocked_cells_layer_batch(self, cells_xy, layer):
        if hasattr(self._real, "add_static_blocked_cells_layer_batch"):
            self._real.add_static_blocked_cells_layer_batch(cells_xy, layer)
        elif len(cells_xy):
            rows = np.empty((len(cells_xy), 3), dtype=np.int32)
            rows[:, :2] = cells_xy
            rows[:, 2] = layer
            self._real.add_static_blocked_cells_batch(rows)

    def add_blocked_vias_batch(self, vias):
        self._real.add_static_blocked_vias_batch(vias)

    def add_blocked_cell_spans_batch(self, spans):
        self._real.add_static_blocked_cell_spans_batch(spans)

    def add_blocked_via_spans_batch(self, spans):
        self._real.add_static_blocked_via_spans_batch(spans)

    def __getattr__(self, name):
        return getattr(self._real, name)


class _RungPassStampProxy:
    """#1226: the map of a #530 rung sub-build. The sub-build's DYNAMIC via
    cells are what get copied into rung r, but the board edge, cutout and
    milled-contour bands stamp the STATIC bitmap directly -- and a rung-r
    query reads the PARENT's static bitmap, stamped at the run via. A larger
    per-net via could then sit (rung - run)/2 inside the edge clearance. Here
    every static VIA add lands in the dynamic map instead, so the copy carries
    the band at the rung's own via (track cells do not depend on the via and
    stay static)."""
    __slots__ = ("_real",)

    def __init__(self, real):
        object.__setattr__(self, "_real", real)

    def add_static_blocked_via(self, gx, gy):
        self._real.add_blocked_via(gx, gy)

    def add_static_blocked_vias_batch(self, vias):
        self._real.add_blocked_vias_batch(vias)

    def add_static_blocked_via_spans_batch(self, spans):
        self._real.add_blocked_via_spans_batch(spans)

    def add_blocked_cell(self, gx, gy, layer):
        pass

    def add_blocked_cells_batch(self, cells):
        pass

    def add_blocked_cells_layer_batch(self, cells_xy, layer):
        pass

    def add_blocked_cell_spans_batch(self, spans):
        pass

    def add_static_blocked_cell(self, gx, gy, layer):
        pass

    def add_static_blocked_cells_batch(self, cells):
        pass

    def add_static_blocked_cells_layer_batch(self, cells_xy, layer):
        pass

    def add_static_blocked_cell_spans_batch(self, spans):
        pass

    def add_offset_span_groups(self, groups, layer):
        pass

    def __getattr__(self, name):
        return getattr(self._real, name)


#: Shared empty set for the #908 own-pad lift lookup, so the hot segment
#: loop allocates nothing per row.
_EMPTY_NETS = frozenset()

def _obstacle_progress_reporter(progress_callback):
    """Throttled sub-phase progress for the base obstacle build (#556).

    Returns ``report(phase, i, n, force=False)``: forwards to
    ``progress_callback(i, n, "Obstacles: <phase>")`` at most ~4x/s (the GUI
    renders (i, n) as a percentage and the repeated calls keep its gauge
    alive), and prints a throttled log line at most every ~5s so a
    minutes-long build is visibly progressing in the logfile without
    spamming fast builds (sub-second builds print nothing). Reporting only:
    the map contents are untouched."""
    t0 = time.time()
    last_cb = [0.0]
    last_print = [t0]

    def report(phase: str, i: int, n: int, force: bool = False):
        now = time.time()
        if progress_callback and (force or now - last_cb[0] >= 0.25):
            last_cb[0] = now
            progress_callback(i, n, f"Obstacles: {phase}")
        if now - last_print[0] >= 5.0:
            last_print[0] = now
            print(f"  obstacles: {phase} {i}/{n} ({now - t0:.0f}s elapsed)",
                  flush=True)
    return report



# ---------------------------------------------------------------------------
# Wave 14: Incremental Rust-built full-board rescue template + clone_window
# ---------------------------------------------------------------------------
_INC_RESCUE_TPL_CAP = 12
_INC_RESCUE_PROMOTE_HITS = 3
_INC_RESCUE_SEEN_CAP = 64


def _inc_rescue_tpl_cap(board_cells: float, board_area_mm2: Optional[float] = None) -> int:
    """Adaptive incremental rescue template cap bounded for large boards (GitHub #42/#45).

    Compact boards (<= 10,000 mm^2, e.g. 35x44mm) have sparse tiled maps even on
    0.025mm fine escalation rungs (~1-3 MB/template), so keeping the full cap avoids
    LRU thrashing across rungs while still capping large boards (> 10,000 mm^2, e.g.
    176x97mm or 250x175mm where each template holds 25-100 MB of dense tiles).
    """
    base_cap = max(0, int(_INC_RESCUE_TPL_CAP))
    try:
        bc = float(board_cells)
    except (TypeError, ValueError):
        return min(base_cap, 2)
    if not math.isfinite(bc):
        return min(base_cap, 2)
    if board_area_mm2 is not None:
        try:
            area = float(board_area_mm2)
        except (TypeError, ValueError):
            return min(base_cap, 2)
        if not math.isfinite(area):
            return min(base_cap, 2)
        if area > 20_000.0 and bc > 1_500_000.0:
            return min(base_cap, 2)
        if area > 10_000.0:
            if bc > 2_000_000.0:
                return min(base_cap, 2)
            if bc > 1_200_000.0:
                return min(base_cap, 4)
            return base_cap
        if bc > 4_000_000.0:
            return min(base_cap, 6)
        return base_cap
    if bc > 2_000_000.0:
        return min(base_cap, 2)
    if bc > 1_200_000.0:
        return min(base_cap, 6)
    return base_cap


def _apply_drill_via_spans(obstacles, holes_list, via_drill: float,
                           hole_to_hole_clearance: float, grid_step: float,
                           remove: bool = False, via_rung: int = 0):
    """Exact inverse-capable drill h2h via stamper matching block_via_cells_near_drills."""
    if hole_to_hole_clearance <= 0 or not holes_list or _rust_drill_via_spans is None:
        return
    spans = _rust_drill_via_spans(
        holes_list, float(via_drill), float(hole_to_hole_clearance),
        float(grid_step), float(GRID_TIE_EPS))
    if not len(spans):
        return
    if via_rung == 0:
        if remove:
            obstacles.remove_blocked_via_spans_batch(spans)
        else:
            obstacles.add_blocked_via_spans_batch(spans)
    else:
        if remove:
            obstacles.remove_blocked_via_spans_rung_batch(via_rung, spans)
        else:
            obstacles.add_blocked_via_spans_rung_batch(via_rung, spans)


def _pcb_static_rescue_eligible(parent_pcb) -> bool:
    """O(1) cached static eligibility check for incremental full-board rescue templates."""
    segs = parent_pcb.segments
    _ck = (id(segs), len(segs), id(segs[0]) if segs else 0, id(segs[-1]) if segs else 0)
    cached = getattr(parent_pcb, '_inc_rescue_static_elig', None)
    if cached is not None and cached[0] == _ck:
        return cached[1]
    ok = True
    if getattr(parent_pcb, 'sense_branches', None):
        ok = False
    else:
        # Check #441 plated-under-drill pads (static across routing)
        _pud = getattr(parent_pcb, '_inc_rescue_has_pud', None)
        if _pud is None:
            _pud = False
            for _ps in parent_pcb.pads_by_net.values():
                for _p in _ps:
                    if (_p.drill > 0 and _pad_has_copper(_p)
                            and max(_p.size_x, _p.size_y) < _p.drill):
                        _pud = True
                        break
                if _pud:
                    break
            try:
                parent_pcb._inc_rescue_has_pud = _pud
            except Exception:
                pass
        if _pud:
            ok = False
    try:
        parent_pcb._inc_rescue_static_elig = (_ck, ok)
    except Exception:
        pass
    return ok


class _IncrementalRescueTemplate:
    """Full-board ALL-NETS dynamic GridObstacleMap kept synced incrementally across
    _copper_epoch mutations via Rust stamp/unstamp_*_direct, serving any local
    rescue window in ~0.3ms via Rust clone_window + single-net direct unstamp."""
    __slots__ = (
        'tpl_map', 'epoch', 'coord', 'config', 'num_layers', 'layer_map',
        'effective_clearance', 'full_nc', 'active_rungs', 'seg_via_size', 'rung_seg_via_sizes',
        'res_ws', 'trk_ws', 'lc_dict', 'tc_dict', 'mlc',
        'copper_tracker', 'seg_map', 'via_map', 'segs_by_net', 'vias_by_net',
        'pad_removal_by_net', 'pad_rung_removal_by_net',
        'fg_removal_by_net', 'fg_rung_removal_by_net',
        'own_pad_lift', 'own_pad_via_lift',
        'invalidated',
    )

    def __init__(self, parent_pcb, config: GridRouteConfig,
                 effective_clearance: float, full_nc: dict,
                 active_rungs: tuple):
        from dataclasses import replace as _dc_replace
        self.invalidated = False
        self.config = config
        self.coord = GridCoord(config.grid_step)
        self.num_layers = len(config.layers)
        self.layer_map = build_layer_map(config.layers)
        self.effective_clearance = float(effective_clearance)
        self.full_nc = dict(full_nc) if full_nc else {}
        self.active_rungs = active_rungs
        _hole_clr_t = resolve_hole_clearance(parent_pcb, config)
        self.seg_via_size = float(max(
            float(config.via_size),
            float(config.via_drill) + 2.0 * (_hole_clr_t - self.effective_clearance),
        ))
        self.rung_seg_via_sizes = {
            _r: float(max(
                float(_d),
                float(_h) + 2.0 * (_hole_clr_t - self.effective_clearance),
            ))
            for _r, (_d, _h) in active_rungs
        }
        self.res_ws = [float(config.route_reserve_width(l)) for l in config.layers]
        self.trk_ws = [float(config.get_track_width(l)) for l in config.layers]
        self.lc_dict = getattr(config, 'layer_clearances', None) or None
        self.tc_dict = getattr(config, 'track_clearances', None) or None
        self.mlc = float(max(self.lc_dict.values())) if self.lc_dict else None

        coord = self.coord
        num_layers = self.num_layers
        layer_map = self.layer_map
        nc_arg = self.full_nc if self.full_nc else None

        def _obs_clr(nid):
            return max(self.effective_clearance, self.full_nc.get(nid, config.clearance))

        tpl_map = GridObstacleMap(num_layers)
        bga_prox_radius_grid = (coord.to_grid_dist(config.bga_proximity_radius)
                                if config.bga_proximity_cost > 0 else 0)
        tpl_map.set_bga_proximity_radius(bga_prox_radius_grid)
        for zone in config.bga_exclusion_zones:
            min_x, min_y, max_x, max_y = zone[:4]
            gmin_x, gmin_y = coord.to_grid(min_x, min_y)
            gmax_x, gmax_y = coord.to_grid(max_x, max_y)
            tpl_map.set_bga_zone(gmin_x, gmin_y, gmax_x, gmax_y)

        # 1. Stamp ALL segments directly in Rust
        skipped_segs = tpl_map.stamp_segments_direct(
            parent_pcb.segments, [], list(config.layers),
            self.res_ws, self.trk_ws, float(config.track_width),
            float(config.clearance), self.effective_clearance,
            self.lc_dict, nc_arg, self.tc_dict,
            0.0, self.seg_via_size, float(coord.grid_step),
            float(GRID_TIE_EPS), False, None, 0,
        )
        if skipped_segs:
            self.invalidated = True
            return

        # 1b. #908 footprint own-pad graphic lifts & #1181 filled graphic interiors
        _own_pad_nets = {}
        if any(getattr(_sg, 'graphic', False) and getattr(_sg, 'owner_ref', '')
               for _sg in parent_pcb.segments):
            from check_drc import graphic_own_pad_nets as _inc_gopn
            _own_pad_nets = _inc_gopn(parent_pcb)
        _own_pad_rows: Dict[int, list] = {}
        _own_pad_via_rows: Dict[int, list] = {}
        if _own_pad_nets:
            for _gseg in parent_pcb.segments:
                _lift_nets = _own_pad_nets.get(id(_gseg))
                if not _lift_nets:
                    continue
                _gli = layer_map.get(_gseg.layer)
                if _gli is None:
                    continue
                _gsnid = _gseg.net_id
                _grw = config.route_reserve_width(_gseg.layer)
                _gsw = _gseg.width if hasattr(_gseg, 'width') and _gseg.width > 0 else config.get_track_width(_gseg.layer)
                _gsc = config.layer_clearance(_gseg.layer, _obs_clr(_gsnid))
                _gtc = config.track_obstacle_clearance(_gsnid, _gsc)
                _gem = _grw / 2 + _gsw / 2 + _gtc
                _gvb = self.seg_via_size / 2 + _gsw / 2 + _gsc
                _gca = segment_blocked_spans(
                    _gseg.start_x, _gseg.start_y, _gseg.end_x, _gseg.end_y,
                    _gem, coord.grid_step)
                if len(_gca):
                    _gr4 = np.empty((len(_gca), 4), dtype=np.int32)
                    _gr4[:, :3] = _gca
                    _gr4[:, 3] = _gli
                    for _ln in _lift_nets:
                        if _ln != _gsnid:
                            _own_pad_rows.setdefault(_ln, []).append(_gr4)
                _gva = segment_blocked_spans(
                    _gseg.start_x, _gseg.start_y, _gseg.end_x, _gseg.end_y,
                    _gvb, coord.grid_step)
                if len(_gva):
                    for _ln in _lift_nets:
                        if _ln != _gsnid:
                            _own_pad_via_rows.setdefault(_ln, []).append(_gva)

        from check_drc import filled_graphic_shapes as _inc_fgs, filled_graphic_lift_nets as _inc_fgln
        _filled = _inc_fgs(parent_pcb)
        fg_removal_by_net: Dict[int, tuple] = {}
        _filled_runs = []
        if _filled:
            _fg_clip = getattr(parent_pcb.board_info, 'board_bounds', None)
            _fg_fps = getattr(parent_pcb, 'footprints', None) or {}
            _fg_cells = []
            _fg_vias = []
            _fg_rem_c: Dict[int, list] = {}
            _fg_rem_v: Dict[int, list] = {}
            for _sh in _filled:
                _vrows = filled_graphic_interior_runs(parent_pcb, coord, _sh, _fg_clip)
                if not len(_vrows):
                    continue
                _filled_runs.append((_sh, _vrows))
                _lift = (_inc_fgln(_sh, _own_pad_nets, _fg_fps)
                         if _own_pad_nets else frozenset())
                _fli = layer_map.get(_sh.layer)
                if _fli is not None:
                    _frows = _interior_run_rows(_vrows, _fli)
                    _fg_cells.append(_frows)
                    for _ln in _lift:
                        if _ln != _sh.net_id:
                            _own_pad_rows.setdefault(_ln, []).append(_frows)
                    if _sh.net_id != 0:
                        _fg_rem_c.setdefault(_sh.net_id, []).append(_frows)
                _fg_vias.append(_vrows)
                for _ln in _lift:
                    if _ln != _sh.net_id:
                        _own_pad_via_rows.setdefault(_ln, []).append(_vrows)
                if _sh.net_id != 0:
                    _fg_rem_v.setdefault(_sh.net_id, []).append(_vrows)
            if _fg_cells:
                tpl_map.add_blocked_cell_spans_batch(np.ascontiguousarray(np.concatenate(_fg_cells)))
            if _fg_vias:
                tpl_map.add_blocked_via_spans_batch(np.ascontiguousarray(np.concatenate(_fg_vias)))
            for _fnid in set(_fg_rem_c) | set(_fg_rem_v):
                _fc = np.ascontiguousarray(np.concatenate(_fg_rem_c[_fnid])) if _fnid in _fg_rem_c else None
                _fv = np.ascontiguousarray(np.concatenate(_fg_rem_v[_fnid])) if _fnid in _fg_rem_v else None
                fg_removal_by_net[_fnid] = (_fc, _fv)

        # 2. Stamp ALL vias directly in Rust
        skipped_vias = tpl_map.stamp_vias_direct(
            parent_pcb.vias, [], list(config.layers),
            float(config.via_size), self.res_ws,
            float(config.clearance), self.effective_clearance,
            self.lc_dict, nc_arg, self.mlc,
            0.0, float(defaults.DIAGONAL_MARGIN), float(coord.grid_step),
            None, 0,
        )
        if skipped_vias:
            self.invalidated = True
            return

        # 3. Stamp ALL pads via relative vertical spans (_pad_blocked_spans_rel_cached,
        #    40x fewer rows + cross-pad span reuse) & record per-net removal arrays.
        pad_removal_by_net: Dict[int, tuple] = {}
        _use_span_pads = (_rust_points_to_vertical_spans is not None)
        _has_layer_clr_p = bool(self.lc_dict) or bool(getattr(config, 'rules', None))
        _pad_exp_cache: Dict[tuple, tuple] = {}
        _all_pad_c_spans: Dict[int, list] = {}
        _all_pad_v_spans: list = []
        _all_pad_c_pts: Dict[int, list] = {}
        _all_pad_v_pts: list = []

        def _shift_rel_spans(sp, pgx, pgy):
            sh64 = sp.astype(np.int64, copy=True)
            sh64[:, 0] += int(pgx)
            sh64[:, 1] += int(pgy)
            sh64[:, 2] += int(pgy)
            if int(sh64.min()) < -2147483648 or int(sh64.max()) > 2147483647:
                raise OverflowError("shifted pad span exceeds int32 bounds")
            return np.ascontiguousarray(sh64, dtype=np.int32)

        for nid, pads in parent_pcb.pads_by_net.items():
            if not pads:
                continue
            clr_ov = _obs_clr(nid)
            nc_sink: Dict[int, list] = {}
            nv_sink: list = []
            for pad in pads:
                if _use_span_pads and not pad_copper_polygons(pad):
                    _pgx, _pgy = coord.to_grid(pad.global_x, pad.global_y)
                    _ox = pad.global_x - _pgx * coord.grid_step
                    _oy = pad.global_y - _pgy * coord.grid_step
                    _hw = pad.size_x * 0.5
                    _hh = pad.size_y * 0.5
                    _sh = pad.shape
                    if _sh in ('circle', 'oval'):
                        _cr = _hw if _hw < _hh else _hh
                    elif _sh == 'roundrect':
                        _cr = pad.roundrect_rratio * (pad.size_x if pad.size_x < pad.size_y else pad.size_y)
                    else:
                        _cr = 0
                    _pl_key = tuple(pad.layers) if pad.layers else ()
                    _exp_info = _pad_exp_cache.get(_pl_key)
                    if _exp_info is None:
                        _el = expand_pad_layers(pad.layers, config.layers)
                        _el_idxs = tuple((l, layer_map[l]) for l in _el if l in layer_map)
                        _el_cu = tuple(l for l in _el if l.endswith('.Cu'))
                        _exp_info = (_el_idxs, _el_cu)
                        _pad_exp_cache[_pl_key] = _exp_info
                    _el_idxs, _el_cu = _exp_info
                    _lc = getattr(pad, 'local_clearance', 0.0) or 0.0
                    _clr_eff = _lc if _lc > clr_ov else clr_ov
                    if not _has_layer_clr_p and _lc <= 0.0:
                        if _el_idxs:
                            _sp = _pad_blocked_spans_rel_cached(
                                _hw, _hh, config.track_width * 0.5 + _clr_eff,
                                coord.grid_step, _cr, None, _ox, _oy, pad.rect_rotation)
                            if len(_sp):
                                _sh_sp = _shift_rel_spans(_sp, _pgx, _pgy)
                                for _, _li in _el_idxs:
                                    nc_sink.setdefault(_li, []).append(_sh_sp)
                        if _el_cu:
                            _vsp = _pad_blocked_spans_rel_cached(
                                _hw, _hh, config.via_size * 0.5 + _clr_eff,
                                coord.grid_step, _cr, None, _ox, _oy, pad.rect_rotation)
                            if len(_vsp):
                                nv_sink.append(_shift_rel_spans(_vsp, _pgx, _pgy))
                    else:
                        _cgroups: Dict[float, list] = {}
                        for _ln, _li in _el_idxs:
                            _rc = config.pad_override_clearance(
                                config.layer_clearance(_ln, _clr_eff), pad)
                            _cgroups.setdefault(_rc, []).append(_li)
                        for _gc, _gidxs in _cgroups.items():
                            _sp = _pad_blocked_spans_rel_cached(
                                _hw, _hh, config.track_width * 0.5 + _gc,
                                coord.grid_step, _cr, None, _ox, _oy, pad.rect_rotation)
                            if len(_sp):
                                _sh_sp = _shift_rel_spans(_sp, _pgx, _pgy)
                                for _li in _gidxs:
                                    nc_sink.setdefault(_li, []).append(_sh_sp)
                        if _el_cu:
                            _vc = max(
                                (config.pad_override_clearance(
                                    config.layer_clearance(_ln, _clr_eff), pad)
                                 for _ln in _el_cu),
                                default=_clr_eff,
                            )
                            _vsp = _pad_blocked_spans_rel_cached(
                                _hw, _hh, config.via_size * 0.5 + _vc,
                                coord.grid_step, _cr, None, _ox, _oy, pad.rect_rotation)
                            if len(_vsp):
                                nv_sink.append(_shift_rel_spans(_vsp, _pgx, _pgy))
                else:
                    _add_pad_obstacle(
                        tpl_map, pad, coord, layer_map, config, 0.0,
                        clearance_override=clr_ov,
                        cell_sink=nc_sink, via_sink=nv_sink)

            _c_rows = []
            for _li, _arrs in sorted(nc_sink.items()):
                if not _arrs:
                    continue
                _c_sp = [a for a in _arrs if len(a) and a.ndim == 2 and a.shape[1] == 3]
                _c_pt = [a for a in _arrs if len(a) and a.ndim == 2 and a.shape[1] == 2]
                if _c_sp:
                    _sp = np.concatenate(_c_sp) if len(_c_sp) > 1 else _c_sp[0]
                    _r4 = np.empty((len(_sp), 4), dtype=np.int32)
                    _r4[:, :3] = _sp
                    _r4[:, 3] = _li
                    _r4 = np.ascontiguousarray(_r4)
                    _all_pad_c_spans.setdefault(_li, []).append(_r4)
                    if nid != 0:
                        _c_rows.append(('s', _r4))
                if _c_pt:
                    _pt = np.concatenate(_c_pt) if len(_c_pt) > 1 else _c_pt[0]
                    _r3 = np.empty((len(_pt), 3), dtype=np.int32)
                    _r3[:, :2] = _pt
                    _r3[:, 2] = _li
                    _r3 = np.ascontiguousarray(_r3)
                    _all_pad_c_pts.setdefault(_li, []).append(_r3)
                    if nid != 0:
                        _c_rows.append(('p', _r3))
            _v_rows = []
            if nv_sink:
                _v_sp = [a for a in nv_sink if len(a) and a.ndim == 2 and a.shape[1] == 3]
                _v_pt = [a for a in nv_sink if len(a) and a.ndim == 2 and a.shape[1] == 2]
                if _v_sp:
                    _va = np.ascontiguousarray(
                        (np.concatenate(_v_sp) if len(_v_sp) > 1 else _v_sp[0]).astype(np.int32))
                    _all_pad_v_spans.append(_va)
                    if nid != 0:
                        _v_rows.append(('s', _va))
                if _v_pt:
                    _vp = np.ascontiguousarray(
                        (np.concatenate(_v_pt) if len(_v_pt) > 1 else _v_pt[0]).astype(np.int32))
                    _all_pad_v_pts.append(_vp)
                    if nid != 0:
                        _v_rows.append(('p', _vp))
            if nid != 0 and (_c_rows or _v_rows):
                pad_removal_by_net[nid] = (_c_rows, _v_rows)

        for _li, _lst in sorted(_all_pad_c_spans.items()):
            tpl_map.add_blocked_cell_spans_batch(
                np.ascontiguousarray(np.concatenate(_lst) if len(_lst) > 1 else _lst[0]))
        for _li, _lst in sorted(_all_pad_c_pts.items()):
            tpl_map.add_blocked_cells_batch(
                np.ascontiguousarray(np.concatenate(_lst) if len(_lst) > 1 else _lst[0]))
        if _all_pad_v_spans:
            tpl_map.add_blocked_via_spans_batch(
                np.ascontiguousarray(np.concatenate(_all_pad_v_spans) if len(_all_pad_v_spans) > 1 else _all_pad_v_spans[0]))
        if _all_pad_v_pts:
            tpl_map.add_blocked_vias_batch(
                np.ascontiguousarray(np.concatenate(_all_pad_v_pts) if len(_all_pad_v_pts) > 1 else _all_pad_v_pts[0]))

        # 4. Edges/keepouts, drill holes, BGA columns
        _stamp_edges_and_keepouts_cached(
            tpl_map, parent_pcb, config, coord, num_layers, 0.0, lambda *a, **kw: None)
        add_drill_hole_obstacles(tpl_map, parent_pcb, config, set(), 0.0)
        _attach_bga_ball_columns(tpl_map, parent_pcb, config, coord, layer_map)

        # 5. Via rungs (if any) stamped directly in Rust + per-net pad & filled-graphic rung removal
        pad_rung_removal_by_net: Dict[int, Dict[int, list]] = {}
        fg_rung_removal_by_net: Dict[int, Dict[int, np.ndarray]] = {}
        import copy as _inc_copy
        _static_drill_pcb = None
        _init_via_drills = [(v.x, v.y, v.drill) for v in parent_pcb.vias if v.drill > 0]
        if active_rungs:
            _static_drill_pcb = _inc_copy.copy(parent_pcb)
            _static_drill_pcb.vias = []
        for _r, (_d, _h) in active_rungs:
            _rcfg = _dc_replace(config, via_size=_d, via_drill=_h)
            _r_svs = self.rung_seg_via_sizes[_r]
            _sk_rs = tpl_map.stamp_segments_via_only_direct(
                parent_pcb.segments, [], list(config.layers),
                self.res_ws, self.trk_ws, float(config.track_width),
                float(config.clearance), self.effective_clearance,
                self.lc_dict, nc_arg, self.tc_dict,
                0.0, _r_svs, float(coord.grid_step),
                float(GRID_TIE_EPS), False, None, _r,
            )
            if _sk_rs:
                self.invalidated = True
                return
            _sk_rv = tpl_map.stamp_vias_via_only_direct(
                parent_pcb.vias, [], list(config.layers),
                float(_d), self.res_ws,
                float(config.clearance), self.effective_clearance,
                self.lc_dict, nc_arg, self.mlc,
                0.0, float(defaults.DIAGONAL_MARGIN), float(coord.grid_step),
                None, _r,
            )
            if _sk_rv:
                self.invalidated = True
                return
            if _filled_runs:
                _r_fgv = []
                _r_fg_by_n: Dict[int, list] = {}
                for _sh, _vrows in _filled_runs:
                    _r_fgv.append(_vrows)
                    if _sh.net_id != 0:
                        _r_fg_by_n.setdefault(_sh.net_id, []).append(_vrows)
                if _r_fgv:
                    tpl_map.add_blocked_via_spans_rung_batch(_r, np.ascontiguousarray(np.concatenate(_r_fgv)))
                for _fnid, _flst in _r_fg_by_n.items():
                    fg_rung_removal_by_net.setdefault(_fnid, {})[_r] = np.ascontiguousarray(
                        np.concatenate(_flst) if len(_flst) > 1 else _flst[0]
                    )
            # Stamp static rung edges/keepouts + static pad drills into _sub_tmp,
            # and stamp dynamic via drills directly into tpl_map rung _r with exact refcounts (Codex H4).
            _sub_tmp = GridObstacleMap(num_layers)
            _sub_proxy = _RungPassStampProxy(_sub_tmp)
            _stamp_edges_and_keepouts_cached(
                _sub_proxy, parent_pcb, _rcfg, coord, num_layers, 0.0, lambda *a, **kw: None)
            add_drill_hole_obstacles(_sub_proxy, _static_drill_pcb, _rcfg, set(), 0.0)
            if _init_via_drills and config.hole_to_hole_clearance > 0:
                _apply_drill_via_spans(
                    tpl_map, _init_via_drills, _h,
                    config.hole_to_hole_clearance, float(coord.grid_step),
                    remove=False, via_rung=_r,
                )
            _r_all_vsp = []
            _r_all_vpt = []
            for _pnid, _ppads in parent_pcb.pads_by_net.items():
                if not _ppads:
                    continue
                _pclr = _obs_clr(_pnid)
                _rv_sink: list = []
                for _pp in _ppads:
                    if _use_span_pads and not pad_copper_polygons(_pp):
                        _pl_key = tuple(_pp.layers) if _pp.layers else ()
                        _exp_info = _pad_exp_cache.get(_pl_key)
                        if _exp_info is None:
                            _el = expand_pad_layers(_pp.layers, config.layers)
                            _el_idxs = tuple((l, layer_map[l]) for l in _el if l in layer_map)
                            _el_cu = tuple(l for l in _el if l.endswith('.Cu'))
                            _exp_info = (_el_idxs, _el_cu)
                            _pad_exp_cache[_pl_key] = _exp_info
                        _el_cu = _exp_info[1]
                        if _el_cu:
                            _pgx, _pgy = coord.to_grid(_pp.global_x, _pp.global_y)
                            _ox = _pp.global_x - _pgx * coord.grid_step
                            _oy = _pp.global_y - _pgy * coord.grid_step
                            _hw = _pp.size_x * 0.5
                            _hh = _pp.size_y * 0.5
                            _sh = _pp.shape
                            if _sh in ('circle', 'oval'):
                                _cr = _hw if _hw < _hh else _hh
                            elif _sh == 'roundrect':
                                _cr = _pp.roundrect_rratio * (_pp.size_x if _pp.size_x < _pp.size_y else _pp.size_y)
                            else:
                                _cr = 0
                            _lc = getattr(_pp, 'local_clearance', 0.0) or 0.0
                            _clr_eff = _lc if _lc > _pclr else _pclr
                            if not _has_layer_clr_p and _lc <= 0.0:
                                _vc = _clr_eff
                            else:
                                _vc = max(
                                    (_rcfg.pad_override_clearance(
                                        _rcfg.layer_clearance(_ln, _clr_eff), _pp)
                                     for _ln in _el_cu),
                                    default=_clr_eff,
                                )
                            _vsp = _pad_blocked_spans_rel_cached(
                                _hw, _hh, _rcfg.via_size * 0.5 + _vc,
                                coord.grid_step, _cr, None, _ox, _oy, _pp.rect_rotation)
                            if len(_vsp):
                                _rv_sink.append(_shift_rel_spans(_vsp, _pgx, _pgy))
                    else:
                        _add_pad_obstacle(
                            _sub_proxy, _pp, coord, layer_map, _rcfg, 0.0,
                            clearance_override=_pclr, cell_sink=None, via_sink=_rv_sink)
                if _rv_sink:
                    _v_sp = [a for a in _rv_sink if len(a) and a.ndim == 2 and a.shape[1] == 3]
                    _v_pt = [a for a in _rv_sink if len(a) and a.ndim == 2 and a.shape[1] == 2]
                    _ent = []
                    if _v_sp:
                        _va = np.ascontiguousarray(
                            (np.concatenate(_v_sp) if len(_v_sp) > 1 else _v_sp[0]).astype(np.int32))
                        _r_all_vsp.append(_va)
                        _ent.append(('s', _va))
                    if _v_pt:
                        _vp = np.ascontiguousarray(
                            (np.concatenate(_v_pt) if len(_v_pt) > 1 else _v_pt[0]).astype(np.int32))
                        _r_all_vpt.append(_vp)
                        _ent.append(('p', _vp))
                    if _pnid != 0 and _ent:
                        pad_rung_removal_by_net.setdefault(_pnid, {})[_r] = _ent
            if _r_all_vsp:
                tpl_map.add_blocked_via_spans_rung_batch(
                    _r, np.ascontiguousarray(np.concatenate(_r_all_vsp) if len(_r_all_vsp) > 1 else _r_all_vsp[0]))
            if _r_all_vpt:
                tpl_map.add_blocked_vias_rung_batch(
                    _r, np.ascontiguousarray(np.concatenate(_r_all_vpt) if len(_r_all_vpt) > 1 else _r_all_vpt[0]))
            _sub_cells = _sub_tmp.blocked_via_cells_at_rung(0)
            if _sub_cells:
                tpl_map.add_blocked_vias_rung_batch(_r, np.asarray(_sub_cells, dtype=np.int32))

        self.tpl_map = tpl_map
        self.pad_removal_by_net = pad_removal_by_net
        self.pad_rung_removal_by_net = pad_rung_removal_by_net
        self.fg_removal_by_net = fg_removal_by_net
        self.fg_rung_removal_by_net = fg_rung_removal_by_net
        self.own_pad_lift = {
            k: np.ascontiguousarray(np.concatenate(v) if len(v) > 1 else v[0])
            for k, v in _own_pad_rows.items() if v
        }
        self.own_pad_via_lift = {
            k: np.ascontiguousarray((np.concatenate(v) if len(v) > 1 else v[0]).astype(np.int32))
            for k, v in _own_pad_via_rows.items() if v
        }

        # Record current copper snapshot for O(N) incremental delta sync
        segs_by_net: Dict[int, list] = {}
        vias_by_net: Dict[int, list] = {}
        tracker = (_CopperDiffTracker.build(parent_pcb.segments, parent_pcb.vias)
                   if _CopperDiffTracker is not None else None)
        if tracker is not None:
            for sg in parent_pcb.segments:
                segs_by_net.setdefault(sg.net_id, []).append(sg)
            for v in parent_pcb.vias:
                vias_by_net.setdefault(v.net_id, []).append(v)
            self.copper_tracker = tracker
            self.seg_map = None
            self.via_map = None
        else:
            seg_map = {}
            for sg in parent_pcb.segments:
                _gr_raw = getattr(sg, 'graphic_ring', None)
                _gr_sig = tuple((float(pt[0]), float(pt[1])) for pt in _gr_raw) if _gr_raw else None
                _gc_raw = getattr(sg, 'graphic_circle', None)
                _gc_sig = tuple(float(c) for c in _gc_raw) if _gc_raw else None
                sig = (sg.net_id, sg.start_x, sg.start_y, sg.end_x, sg.end_y, sg.width, sg.layer,
                       bool(getattr(sg, 'graphic', False)), getattr(sg, 'owner_ref', ''),
                       _gr_sig, _gc_sig)
                seg_map[id(sg)] = (sg, sig)
                segs_by_net.setdefault(sg.net_id, []).append(sg)
            via_map = {}
            for v in parent_pcb.vias:
                vsig = (v.net_id, v.x, v.y, v.size, v.drill,
                        tuple(v.layers) if getattr(v, 'layers', None) else None,
                        getattr(v, 'via_type', '') or '')
                via_map[id(v)] = (v, vsig)
                vias_by_net.setdefault(v.net_id, []).append(v)
            if len(seg_map) != len(parent_pcb.segments) or len(via_map) != len(parent_pcb.vias):
                self.invalidated = True
                return
            self.copper_tracker = None
            self.seg_map = seg_map
            self.via_map = via_map
        self.segs_by_net = segs_by_net
        self.vias_by_net = vias_by_net
        self.epoch = getattr(parent_pcb, '_copper_epoch', 0)

    def sync_copper(self, parent_pcb) -> bool:
        """Incrementally sync segment/via additions & removals into tpl_map in Rust."""
        if self.invalidated:
            return False
        cur_epoch = getattr(parent_pcb, '_copper_epoch', 0)
        tracker = self.copper_tracker
        if tracker is not None:
            if (cur_epoch == self.epoch
                    and len(parent_pcb.segments) == tracker.seg_count()
                    and len(parent_pcb.vias) == tracker.via_count()):
                return True
            diff = tracker.prepare_sync(parent_pcb.segments, parent_pcb.vias)
            if diff is None:
                self.invalidated = True
                return False
            (added_segs, removed_segs, touched_seg_nets,
             added_vias, removed_vias, touched_via_nets,
             pure_append_segs, pure_append_vias) = diff
            new_seg_map = None
            new_via_map = None
        else:
            if (cur_epoch == self.epoch
                    and len(parent_pcb.segments) == len(self.seg_map)
                    and len(parent_pcb.vias) == len(self.via_map)):
                return True

            old_seg_map = self.seg_map
            old_seg_len = len(old_seg_map)
            new_seg_map = {}
            added_segs = []
            touched_seg_nets = set()
            pure_append_segs = True
            _seg_type = Segment
            for _idx, sg in enumerate(parent_pcb.segments):
                sid = id(sg)
                prev = old_seg_map.get(sid)
                _gr_raw = getattr(sg, 'graphic_ring', None)
                _gr_sig = tuple((float(pt[0]), float(pt[1])) for pt in _gr_raw) if _gr_raw else None
                _gc_raw = getattr(sg, 'graphic_circle', None)
                _gc_sig = tuple(float(c) for c in _gc_raw) if _gc_raw else None
                if prev is not None:
                    ps = prev[1]
                    _is_g = bool(sg.graphic) if type(sg) is _seg_type else bool(getattr(sg, 'graphic', False))
                    _own_r = sg.owner_ref if type(sg) is _seg_type else getattr(sg, 'owner_ref', '')
                    if (sg.net_id == ps[0] and sg.start_x == ps[1] and sg.start_y == ps[2]
                            and sg.end_x == ps[3] and sg.end_y == ps[4]
                            and sg.width == ps[5] and sg.layer == ps[6]
                            and _is_g == ps[7] and _own_r == ps[8]
                            and _gr_sig == ps[9] and _gc_sig == ps[10]):
                        new_seg_map[sid] = prev
                        continue
                    self.invalidated = True
                    return False
                _is_g = bool(sg.graphic) if type(sg) is _seg_type else bool(getattr(sg, 'graphic', False))
                if _is_g or _gr_sig is not None or _gc_sig is not None:
                    self.invalidated = True
                    return False
                if _idx < old_seg_len:
                    pure_append_segs = False
                _own_r = sg.owner_ref if type(sg) is _seg_type else getattr(sg, 'owner_ref', '')
                sig = (sg.net_id, sg.start_x, sg.start_y, sg.end_x, sg.end_y, sg.width, sg.layer, False, _own_r, None, None)
                added_segs.append(sg)
                touched_seg_nets.add(sg.net_id)
                new_seg_map[sid] = (sg, sig)
            if len(new_seg_map) != len(parent_pcb.segments):
                self.invalidated = True
                return False
            removed_segs = []
            if len(old_seg_map) + len(added_segs) != len(new_seg_map):
                pure_append_segs = False
                for sid, (old_sg, old_sig) in old_seg_map.items():
                    if sid not in new_seg_map:
                        if old_sig[7] or old_sig[9] is not None or old_sig[10] is not None:
                            self.invalidated = True
                            return False
                        _ogr_raw = getattr(old_sg, 'graphic_ring', None)
                        _ogr_sig = tuple((float(pt[0]), float(pt[1])) for pt in _ogr_raw) if _ogr_raw else None
                        _ogc_raw = getattr(old_sg, 'graphic_circle', None)
                        _ogc_sig = tuple(float(c) for c in _ogc_raw) if _ogc_raw else None
                        live_sig = (old_sg.net_id, old_sg.start_x, old_sg.start_y,
                                    old_sg.end_x, old_sg.end_y, old_sg.width, old_sg.layer,
                                    bool(getattr(old_sg, 'graphic', False)), getattr(old_sg, 'owner_ref', ''),
                                    _ogr_sig, _ogc_sig)
                        if live_sig != old_sig:
                            self.invalidated = True
                            return False
                        removed_segs.append(old_sg)
                        touched_seg_nets.add(old_sig[0])

            old_via_map = self.via_map
            old_via_len = len(old_via_map)
            new_via_map = {}
            added_vias = []
            touched_via_nets = set()
            pure_append_vias = True
            for _idx, v in enumerate(parent_pcb.vias):
                vid = id(v)
                prev = old_via_map.get(vid)
                _vl = getattr(v, 'layers', None)
                _vlt = tuple(_vl) if _vl else None
                _vt = getattr(v, 'via_type', '') or ''
                if prev is not None:
                    ps = prev[1]
                    if (v.net_id == ps[0] and v.x == ps[1] and v.y == ps[2]
                            and v.size == ps[3] and v.drill == ps[4] and _vlt == ps[5] and _vt == ps[6]):
                        new_via_map[vid] = prev
                        continue
                    self.invalidated = True
                    return False
                if _idx < old_via_len:
                    pure_append_vias = False
                vsig = (v.net_id, v.x, v.y, v.size, v.drill, _vlt, _vt)
                added_vias.append(v)
                touched_via_nets.add(v.net_id)
                new_via_map[vid] = (v, vsig)
            if len(new_via_map) != len(parent_pcb.vias):
                self.invalidated = True
                return False
            removed_vias = []
            if len(old_via_map) + len(added_vias) != len(new_via_map):
                pure_append_vias = False
                for vid, (old_v, old_vsig) in old_via_map.items():
                    if vid not in new_via_map:
                        _ovl = getattr(old_v, 'layers', None)
                        live_vsig = (old_v.net_id, old_v.x, old_v.y, old_v.size, old_v.drill,
                                     tuple(_ovl) if _ovl else None, getattr(old_v, 'via_type', '') or '')
                        if live_vsig != old_vsig:
                            self.invalidated = True
                            return False
                        removed_vias.append(old_v)
                        touched_via_nets.add(old_vsig[0])

        cfg = self.config
        nc_arg = self.full_nc if self.full_nc else None
        gstep = float(self.coord.grid_step)
        lyrs = list(cfg.layers)
        tpl_map = self.tpl_map

        try:
            if removed_segs:
                sk = tpl_map.unstamp_segments_direct(
                    removed_segs, [], lyrs, self.res_ws, self.trk_ws,
                    float(cfg.track_width), float(cfg.clearance), self.effective_clearance,
                    self.lc_dict, nc_arg, self.tc_dict, 0.0, self.seg_via_size,
                    gstep, float(GRID_TIE_EPS), False, None, 0)
                if sk:
                    self.invalidated = True
                    if tracker is not None:
                        tracker.abort_sync()
                    return False
                for _r, (_d, _h) in self.active_rungs:
                    sk_r = tpl_map.unstamp_segments_via_only_direct(
                        removed_segs, [], lyrs, self.res_ws, self.trk_ws,
                        float(cfg.track_width), float(cfg.clearance), self.effective_clearance,
                        self.lc_dict, nc_arg, self.tc_dict, 0.0, self.rung_seg_via_sizes[_r],
                        gstep, float(GRID_TIE_EPS), False, None, _r)
                    if sk_r:
                        self.invalidated = True
                        if tracker is not None:
                            tracker.abort_sync()
                        return False

            if added_segs:
                sk = tpl_map.stamp_segments_direct(
                    added_segs, [], lyrs, self.res_ws, self.trk_ws,
                    float(cfg.track_width), float(cfg.clearance), self.effective_clearance,
                    self.lc_dict, nc_arg, self.tc_dict, 0.0, self.seg_via_size,
                    gstep, float(GRID_TIE_EPS), False, None, 0)
                if sk:
                    self.invalidated = True
                    if tracker is not None:
                        tracker.abort_sync()
                    return False
                for _r, (_d, _h) in self.active_rungs:
                    sk_r = tpl_map.stamp_segments_via_only_direct(
                        added_segs, [], lyrs, self.res_ws, self.trk_ws,
                        float(cfg.track_width), float(cfg.clearance), self.effective_clearance,
                        self.lc_dict, nc_arg, self.tc_dict, 0.0, self.rung_seg_via_sizes[_r],
                        gstep, float(GRID_TIE_EPS), False, None, _r)
                    if sk_r:
                        self.invalidated = True
                        if tracker is not None:
                            tracker.abort_sync()
                        return False

            if removed_vias:
                sk = tpl_map.unstamp_vias_direct(
                    removed_vias, [], lyrs, float(cfg.via_size), self.res_ws,
                    float(cfg.clearance), self.effective_clearance,
                    self.lc_dict, nc_arg, self.mlc, 0.0,
                    float(defaults.DIAGONAL_MARGIN), gstep, None, 0)
                if sk:
                    self.invalidated = True
                    if tracker is not None:
                        tracker.abort_sync()
                    return False
                rem_drills = [(v.x, v.y, v.drill) for v in removed_vias if v.drill > 0]
                if rem_drills and cfg.hole_to_hole_clearance > 0:
                    _apply_drill_via_spans(tpl_map, rem_drills, cfg.via_drill,
                                           cfg.hole_to_hole_clearance, gstep, remove=True, via_rung=0)
                for _r, (_d, _h) in self.active_rungs:
                    sk_r = tpl_map.unstamp_vias_via_only_direct(
                        removed_vias, [], lyrs, float(_d), self.res_ws,
                        float(cfg.clearance), self.effective_clearance,
                        self.lc_dict, nc_arg, self.mlc, 0.0,
                        float(defaults.DIAGONAL_MARGIN), gstep, None, _r)
                    if sk_r:
                        self.invalidated = True
                        if tracker is not None:
                            tracker.abort_sync()
                        return False
                    if rem_drills and cfg.hole_to_hole_clearance > 0:
                        _apply_drill_via_spans(tpl_map, rem_drills, _h,
                                               cfg.hole_to_hole_clearance, gstep, remove=True, via_rung=_r)

            if added_vias:
                sk = tpl_map.stamp_vias_direct(
                    added_vias, [], lyrs, float(cfg.via_size), self.res_ws,
                    float(cfg.clearance), self.effective_clearance,
                    self.lc_dict, nc_arg, self.mlc, 0.0,
                    float(defaults.DIAGONAL_MARGIN), gstep, None, 0)
                if sk:
                    self.invalidated = True
                    if tracker is not None:
                        tracker.abort_sync()
                    return False
                add_drills = [(v.x, v.y, v.drill) for v in added_vias if v.drill > 0]
                if add_drills and cfg.hole_to_hole_clearance > 0:
                    _apply_drill_via_spans(tpl_map, add_drills, cfg.via_drill,
                                           cfg.hole_to_hole_clearance, gstep, remove=False, via_rung=0)
                for _r, (_d, _h) in self.active_rungs:
                    sk_r = tpl_map.stamp_vias_via_only_direct(
                        added_vias, [], lyrs, float(_d), self.res_ws,
                        float(cfg.clearance), self.effective_clearance,
                        self.lc_dict, nc_arg, self.mlc, 0.0,
                        float(defaults.DIAGONAL_MARGIN), gstep, None, _r)
                    if sk_r:
                        self.invalidated = True
                        if tracker is not None:
                            tracker.abort_sync()
                        return False
                    if add_drills and cfg.hole_to_hole_clearance > 0:
                        _apply_drill_via_spans(tpl_map, add_drills, _h,
                                               cfg.hole_to_hole_clearance, gstep, remove=False, via_rung=_r)
        except Exception:
            self.invalidated = True
            if tracker is not None:
                tracker.abort_sync()
            raise

        if tracker is not None:
            tracker.commit_sync()
        else:
            self.seg_map = new_seg_map
            self.via_map = new_via_map
        if touched_seg_nets:
            if pure_append_segs and not removed_segs:
                for sg in added_segs:
                    self.segs_by_net.setdefault(sg.net_id, []).append(sg)
            else:
                _tsn = set(touched_seg_nets)
                for tn in _tsn:
                    self.segs_by_net.pop(tn, None)
                for sg in parent_pcb.segments:
                    if sg.net_id in _tsn:
                        self.segs_by_net.setdefault(sg.net_id, []).append(sg)
        if touched_via_nets:
            if pure_append_vias and not removed_vias:
                for v in added_vias:
                    self.vias_by_net.setdefault(v.net_id, []).append(v)
            else:
                _tvn = set(touched_via_nets)
                for tn in _tvn:
                    self.vias_by_net.pop(tn, None)
                for v in parent_pcb.vias:
                    if v.net_id in _tvn:
                        self.vias_by_net.setdefault(v.net_id, []).append(v)
        self.epoch = cur_epoch
        return True

    def clone_window_for_net(
        self, window_bounds, excluded_nid: int
    ) -> Optional[GridObstacleMap]:
        """Clone cropped window in Rust (~0.2ms) and unstamp ONLY excluded_nid."""
        wx0, wy0, wx1, wy1 = window_bounds
        coord = self.coord
        cfg = self.config
        gx0, gy0 = coord.to_grid(wx0, wy0)
        gx1, gy1 = coord.to_grid(wx1, wy1)
        if gx0 > gx1:
            gx0, gx1 = gx1, gx0
        if gy0 > gy1:
            gy0, gy1 = gy1, gy0
        pad_mm = max(cfg.via_size, cfg.track_width) + self.effective_clearance + 1.0
        pad_cells = max(16, int(math.ceil(pad_mm / coord.grid_step)))
        clip = (gx0 - pad_cells, gy0 - pad_cells, gx1 + pad_cells, gy1 + pad_cells)

        obs = self.tpl_map.clone_window(clip[0], clip[1], clip[2], clip[3])
        # Round clip outward to exact 16x16 tile boundaries that clone_window retained
        tclip = (
            (clip[0] >> 4) << 4,
            (clip[1] >> 4) << 4,
            ((clip[2] >> 4) << 4) + 15,
            ((clip[3] >> 4) << 4) + 15,
        )
        nc_arg = self.full_nc if self.full_nc else None
        gstep = float(coord.grid_step)
        lyrs = list(cfg.layers)

        net_segs = self.segs_by_net.get(excluded_nid)
        if net_segs:
            if obs.unstamp_segments_direct(
                    net_segs, [], lyrs, self.res_ws, self.trk_ws,
                    float(cfg.track_width), float(cfg.clearance), self.effective_clearance,
                    self.lc_dict, nc_arg, self.tc_dict, 0.0, self.seg_via_size,
                    gstep, float(GRID_TIE_EPS), False, tclip, 0):
                return None
            for _r, (_d, _h) in self.active_rungs:
                if obs.unstamp_segments_via_only_direct(
                        net_segs, [], lyrs, self.res_ws, self.trk_ws,
                        float(cfg.track_width), float(cfg.clearance), self.effective_clearance,
                        self.lc_dict, nc_arg, self.tc_dict, 0.0, self.rung_seg_via_sizes[_r],
                        gstep, float(GRID_TIE_EPS), False, tclip, _r):
                    return None

        net_vias = self.vias_by_net.get(excluded_nid)
        if net_vias:
            if obs.unstamp_vias_direct(
                    net_vias, [], lyrs, float(cfg.via_size), self.res_ws,
                    float(cfg.clearance), self.effective_clearance,
                    self.lc_dict, nc_arg, self.mlc, 0.0,
                    float(defaults.DIAGONAL_MARGIN), gstep, tclip, 0):
                return None
            for _r, (_d, _h) in self.active_rungs:
                if obs.unstamp_vias_via_only_direct(
                        net_vias, [], lyrs, float(_d), self.res_ws,
                        float(cfg.clearance), self.effective_clearance,
                        self.lc_dict, nc_arg, self.mlc, 0.0,
                        float(defaults.DIAGONAL_MARGIN), gstep, tclip, _r):
                    return None

        pad_rem = self.pad_removal_by_net.get(excluded_nid)
        if pad_rem is not None:
            _c_rows, _v_rows = pad_rem
            for kind, arr in _c_rows:
                if kind == 's':
                    obs.remove_blocked_cell_spans_batch(arr)
                else:
                    obs.remove_blocked_cells_batch(arr)
            for kind, arr in _v_rows:
                if kind == 's':
                    obs.remove_blocked_via_spans_batch(arr)
                else:
                    obs.remove_blocked_vias_batch(arr)

        pad_rung_rem = self.pad_rung_removal_by_net.get(excluded_nid)
        if pad_rung_rem is not None:
            for _r, _ents in pad_rung_rem.items():
                for kind, arr in _ents:
                    if kind == 's':
                        obs.remove_blocked_via_spans_rung_batch(_r, arr)
                    else:
                        obs.remove_blocked_vias_rung_batch(_r, arr)

        fg_rem = self.fg_removal_by_net.get(excluded_nid)
        if fg_rem is not None:
            _fc, _fv = fg_rem
            if _fc is not None and len(_fc):
                obs.remove_blocked_cell_spans_batch(_fc)
            if _fv is not None and len(_fv):
                obs.remove_blocked_via_spans_batch(_fv)

        fg_rung_rem = self.fg_rung_removal_by_net.get(excluded_nid)
        if fg_rung_rem is not None:
            for _r, _fv_r in fg_rung_rem.items():
                if len(_fv_r):
                    obs.remove_blocked_via_spans_rung_batch(_r, _fv_r)


        if self.active_rungs and hasattr(obs, 'normalize_via_rung_counts'):
            for _r, _ in self.active_rungs:
                obs.normalize_via_rung_counts(_r)

        _op_c = self.own_pad_lift.get(excluded_nid)
        if _op_c is not None and len(_op_c):
            obs.remove_blocked_cell_spans_batch(_op_c)
        _op_v = self.own_pad_via_lift.get(excluded_nid)
        if _op_v is not None and len(_op_v):
            obs.remove_blocked_via_spans_batch(_op_v)

        return obs


def build_incremental_rescue_window_map(
    parent_pcb: PCBData,
    window_board: PCBData,
    config: GridRouteConfig,
    excluded_nid: int,
    net_clearances: dict = None,
) -> Optional[GridObstacleMap]:
    """Serve a local rescue window from an incrementally maintained full-board
    Rust GridObstacleMap template on `parent_pcb`, or return None to fall back."""
    _cfg_rules = getattr(config, 'rules', None)
    if (excluded_nid == 0
            or not getattr(window_board, '_skip_rect_edge_band', False)
            or os.environ.get('KICAD_RESCUE_INC_TEMPLATE', '1') == '0'
            or not hasattr(GridObstacleMap, 'clone_window')
            or not hasattr(GridObstacleMap, 'unstamp_segments_direct')
            or not hasattr(GridObstacleMap, 'unstamp_vias_direct')
            or getattr(config, 'pour_barriers', None)
            or (_cfg_rules is not None
                and hasattr(_cfg_rules, 'has_custom_hole_clearance_rules')
                and _cfg_rules.has_custom_hole_clearance_rules())
            or not _pcb_static_rescue_eligible(parent_pcb)):
        return None

    wbb = getattr(getattr(window_board, 'board_info', None), 'board_bounds', None)
    if not wbb or len(wbb) != 4:
        return None
    pbb = getattr(getattr(parent_pcb, 'board_info', None), 'board_bounds', None)
    if not pbb or len(pbb) != 4:
        return None
    _board_area_mm2 = abs(pbb[2] - pbb[0]) * abs(pbb[3] - pbb[1])
    _board_cells = (abs(pbb[2] - pbb[0]) / config.grid_step) * (abs(pbb[3] - pbb[1]) / config.grid_step)
    if _board_cells > 6_000_000:
        return None

    # Check net-tie corridors once statically on parent_pcb
    _has_ties = getattr(parent_pcb, '_inc_rescue_has_ties', None)
    if _has_ties is None:
        _has_ties = bool(_compute_net_tie_corridors(parent_pcb, config, GridCoord(config.grid_step)))
        try:
            parent_pcb._inc_rescue_has_ties = _has_ties
        except Exception:
            pass
    if _has_ties:
        return None

    from obstacle_cache import via_rungs as _via_rungs, _small_via_pair
    _all_rungs = tuple(_via_rungs(config, parent_pcb))
    _env_small = _small_via_pair(config, parent_pcb)
    _active_rungs = tuple(
        (_r, (_d, _h)) for _r, (_d, _h) in enumerate(_all_rungs, 1)
        if not (_env_small is not None and _r == 1)
    )
    if _active_rungs and (
            not hasattr(GridObstacleMap, 'remove_blocked_via_spans_rung_batch')
            or not hasattr(GridObstacleMap, 'add_blocked_via_spans_rung_batch')):
        return None

    nc = net_clearances or {}
    eff_clr = max(config.clearance, nc.get(excluded_nid, config.clearance))
    # Canonical foreign-net clearance signature (values strictly above eff_clr)
    _nc_sig = tuple(sorted(
        (int(k), float(v)) for k, v in nc.items()
        if int(k) != excluded_nid and float(v) > eff_clr
    ))
    hole_clr = resolve_hole_clearance(parent_pcb, config)
    # Codex H3: when copper-to-hole floor exceeds copper clearance, add_drill_hole_obstacles
    # stamps net-dependent plated-via keepouts around foreign vias only. Fall back cleanly.
    if hole_clr > config.clearance + 1e-9:
        return None
    # Codex H11: make_local_window gathers nearby copper within _ITEM_MARGIN (2.0mm).
    # If any net clearance / copper half-width could reach across that margin, fall back.
    _max_nc_clr = max((v for _, v in _nc_sig), default=eff_clr)
    _max_r_via = max((_d for _, (_d, _) in _active_rungs), default=float(config.via_size))
    _max_reach = max(eff_clr, _max_nc_clr) + max(float(config.track_width), float(config.via_size), _max_r_via) * 0.5 + float(config.grid_step)
    if _max_reach >= 1.9:
        return None
    # Codex M4: on 6L+ BGA boards, parent vs filtered window pad populations can disagree
    # on BGA column protection membership; verify exact match or fall back.
    _bga_cols = (
        _extract_bga_ball_columns_meta(parent_pcb)
        if (len(config.layers) >= 6
            and os.environ.get('KICAD_BGA_COLUMN_PROTECT', '1') != '0')
        else ()
    )
    if _bga_cols and _extract_bga_ball_columns_meta(window_board) != _bga_cols:
        return None
    # Codex M5: live pad-geometry + net-assignment digest catches any in-place interior pad move.
    _pads_sig = (_rust_pads_by_net_geom_digest(parent_pcb.pads_by_net)
                 if _rust_pads_by_net_geom_digest is not None else None)
    if _pads_sig is None:
        _pads_sig = tuple(
            (int(nid), tuple(
                (p.global_x, p.global_y, p.size_x, p.size_y, p.shape, tuple(p.layers),
                 p.rect_rotation, p.roundrect_rratio, getattr(p, 'local_clearance', 0.0),
                 p.drill, getattr(p, 'pad_type', ''),
                 tuple(_poly_sig(poly) for poly in (pad_copper_polygons(p) or ())))
                for p in ps
            ))
            for nid, ps in sorted(parent_pcb.pads_by_net.items())
        )

    edge_key = _edge_keepout_cache_key(parent_pcb, config, 0.0)
    bga_zones_sig = tuple(tuple(z[:4]) for z in (config.bga_exclusion_zones or ()))
    gkey = (
        edge_key,
        _pads_sig,
        float(config.grid_step),
        float(config.clearance),
        float(eff_clr),
        float(config.track_width),
        float(config.via_size),
        float(config.via_drill),
        float(config.hole_to_hole_clearance),
        float(hole_clr),
        float(config.bga_proximity_radius),
        float(config.bga_proximity_cost),
        bga_zones_sig,
        tuple(config.layers),
        _safe_dict_sig(getattr(config, 'layer_widths', None)),
        _safe_dict_sig(getattr(config, 'layer_clearances', None)),
        bool(getattr(config, 'reserve_layer_widths', False)),
        _safe_dict_sig(getattr(config, 'track_clearances', None)),
        _active_rungs,
        _nc_sig,
        _bga_cols,
    )

    store = getattr(parent_pcb, '_inc_rescue_templates', None)
    if store is None:
        store = OrderedDict()
        try:
            parent_pcb._inc_rescue_templates = store
        except Exception:
            return None

    _inc_cap = _inc_rescue_tpl_cap(_board_cells, board_area_mm2=_board_area_mm2)
    tpl = store.get(gkey)
    if tpl is not None:
        try:
            _sync_ok = tpl.sync_copper(parent_pcb)
        except Exception:
            store.pop(gkey, None)
            raise
        if not _sync_ok:
            del store[gkey]
            tpl = None
        else:
            store.move_to_end(gkey)
            while len(store) > _inc_cap:
                store.popitem(last=False)
    if tpl is None:
        # Codex M6 & M7: small boards (<=500k cells) promote on first hit; fine-grid
        # full-board maps require _INC_RESCUE_PROMOTE_HITS using a bounded lightweight key.
        _min_hits = _INC_RESCUE_PROMOTE_HITS if _board_cells > 500_000 else 1
        if _min_hits > 1:
            seen_cnt = getattr(parent_pcb, '_inc_rescue_seen_counts', None)
            if seen_cnt is None:
                seen_cnt = OrderedDict()
                try:
                    parent_pcb._inc_rescue_seen_counts = seen_cnt
                except Exception:
                    pass
            _seen_k = (
                float(config.grid_step), float(config.clearance), float(eff_clr),
                float(config.track_width), float(config.via_size), float(config.via_drill),
                _active_rungs, len(_nc_sig),
            )
            _hits = seen_cnt.get(_seen_k, 0) + 1
            seen_cnt[_seen_k] = _hits
            if hasattr(seen_cnt, 'move_to_end'):
                seen_cnt.move_to_end(_seen_k)
                while len(seen_cnt) > _INC_RESCUE_SEEN_CAP:
                    seen_cnt.popitem(last=False)
            if _hits < _min_hits:
                return None
        # Evict BEFORE allocating a new heavy full-board template so transient
        # RSS never peaks at (_inc_cap + 1) full-board maps (GitHub #42/#45, Codex L1).
        if _inc_cap <= 0:
            store.clear()
            return None
        while len(store) >= _inc_cap:
            store.popitem(last=False)
        # Build template using only the canonical foreign clearances (> eff_clr) so
        # every net k != excluded_nid has exact clearance max(eff_clr, nc.get(k, cfg.clearance))
        # and excluded_nid itself is stamped & unstamped with the exact same dict.
        full_nc = dict(_nc_sig)
        try:
            tpl = _IncrementalRescueTemplate(parent_pcb, config, eff_clr, full_nc, _active_rungs)
        except OverflowError:
            return None
        if tpl.invalidated:
            return None
        store[gkey] = tpl
        while len(store) > _inc_cap:
            store.popitem(last=False)

    return tpl.clone_window_for_net(wbb, excluded_nid)



def sync_pristine_window_map_incremental(
    pristine_map: GridObstacleMap,
    old_seg_map: dict,
    old_via_map: dict,
    window_board: PCBData,
    config: GridRouteConfig,
    excluded_nid: int,
    net_clearances: dict = None,
    via_rungs_unnormalized: bool = False,
) -> Optional[Tuple[dict, dict]]:
    """Incrementally update a cached local-window pristine GridObstacleMap when
    `_copper_epoch` changes (e.g. during rescue_with_blocker_rip) by applying
    ONLY the delta segments/vias inside the window via Rust direct stamp/unstamp.
    Returns updated `(new_seg_map, new_via_map)`, or None if full rebuild needed."""
    if (not hasattr(pristine_map, 'unstamp_segments_direct')
            or not hasattr(pristine_map, 'unstamp_vias_direct')
            or getattr(config, 'pour_barriers', None)):
        return None
    nc = net_clearances or {}
    eff_clr = max(config.clearance, nc.get(excluded_nid, config.clearance))
    nc_arg = nc if nc else None
    coord = GridCoord(config.grid_step)
    gstep = float(coord.grid_step)
    lyrs = list(config.layers)
    res_ws = [float(config.route_reserve_width(l)) for l in lyrs]
    trk_ws = [float(config.get_track_width(l)) for l in lyrs]
    lc_dict = getattr(config, 'layer_clearances', None) or None
    tc_dict = getattr(config, 'track_clearances', None) or None
    mlc = float(max(lc_dict.values())) if lc_dict else None

    seg_clip = None
    if getattr(window_board, '_isolated_fill', False):
        _wbb = getattr(getattr(window_board, 'board_info', None), 'board_bounds', None)
        if _wbb and len(_wbb) == 4:
            _cgx0, _cgy0 = coord.to_grid(_wbb[0], _wbb[1])
            _cgx1, _cgy1 = coord.to_grid(_wbb[2], _wbb[3])
            _cpad = max(8, int(math.ceil(2.0 / gstep)))
            seg_clip = (
                min(_cgx0, _cgx1) - _cpad, min(_cgy0, _cgy1) - _cpad,
                max(_cgx0, _cgx1) + _cpad, max(_cgy0, _cgy1) + _cpad,
            )

    new_seg_map = {}
    added_segs = []
    for sg in window_board.segments:
        if sg.net_id == excluded_nid:
            continue
        if getattr(sg, 'graphic', False):
            return None
        sid = id(sg)
        sig = (sg.net_id, sg.start_x, sg.start_y, sg.end_x, sg.end_y, sg.width, sg.layer)
        prev = old_seg_map.get(sid)
        if prev is None:
            added_segs.append(sg)
        elif prev[1] != sig:
            return None
        new_seg_map[sid] = (sg, sig)
    removed_segs = [old_sg for sid, (old_sg, _) in old_seg_map.items() if sid not in new_seg_map]

    new_via_map = {}
    added_vias = []
    for v in window_board.vias:
        vid = id(v)
        vsig = (v.net_id, v.x, v.y, v.size, v.drill, tuple(v.layers) if getattr(v, 'layers', None) else None)
        prev = old_via_map.get(vid)
        if prev is None:
            added_vias.append(v)
        elif prev[1] != vsig:
            return None
        new_via_map[vid] = (v, vsig)
    removed_vias = [old_v for vid, (old_v, _) in old_via_map.items() if vid not in new_via_map]

    if not added_segs and not removed_segs and not added_vias and not removed_vias:
        return new_seg_map, new_via_map

    from obstacle_cache import via_rungs as _via_rungs, _small_via_pair
    _all_rungs = tuple(_via_rungs(config, window_board))
    _env_small = _small_via_pair(config, window_board)
    _active_rungs = tuple(
        (_r, (_d, _h)) for _r, (_d, _h) in enumerate(_all_rungs, 1)
        if not (_env_small is not None and _r == 1)
    )

    if (removed_segs or removed_vias) and _active_rungs and not via_rungs_unnormalized:
        return None

    if removed_segs:
        sk = pristine_map.unstamp_segments_direct(
            removed_segs, [excluded_nid], lyrs, res_ws, trk_ws,
            float(config.track_width), float(config.clearance), float(eff_clr),
            lc_dict, nc_arg, tc_dict, 0.0, float(config.via_size),
            gstep, float(GRID_TIE_EPS), False, seg_clip, 0)
        if sk:
            return None
        for _r, (_d, _h) in _active_rungs:
            if pristine_map.unstamp_segments_via_only_direct(
                removed_segs, [excluded_nid], lyrs, res_ws, trk_ws,
                float(config.track_width), float(config.clearance), float(eff_clr),
                lc_dict, nc_arg, tc_dict, 0.0, float(_d),
                gstep, float(GRID_TIE_EPS), False, seg_clip, _r):
                return None

    if added_segs:
        sk = pristine_map.stamp_segments_direct(
            added_segs, [excluded_nid], lyrs, res_ws, trk_ws,
            float(config.track_width), float(config.clearance), float(eff_clr),
            lc_dict, nc_arg, tc_dict, 0.0, float(config.via_size),
            gstep, float(GRID_TIE_EPS), False, seg_clip, 0)
        if sk:
            return None
        for _r, (_d, _h) in _active_rungs:
            if pristine_map.stamp_segments_via_only_direct(
                added_segs, [excluded_nid], lyrs, res_ws, trk_ws,
                float(config.track_width), float(config.clearance), float(eff_clr),
                lc_dict, nc_arg, tc_dict, 0.0, float(_d),
                gstep, float(GRID_TIE_EPS), False, seg_clip, _r):
                return None

    if removed_vias:
        rem_foreign = [v for v in removed_vias if v.net_id != excluded_nid]
        if rem_foreign:
            if pristine_map.unstamp_vias_direct(
                rem_foreign, [excluded_nid], lyrs, float(config.via_size), res_ws,
                float(config.clearance), float(eff_clr), lc_dict, nc_arg, mlc, 0.0,
                float(defaults.DIAGONAL_MARGIN), gstep, None, 0):
                return None
            for _r, (_d, _h) in _active_rungs:
                if pristine_map.unstamp_vias_via_only_direct(
                    rem_foreign, [excluded_nid], lyrs, float(_d), res_ws,
                    float(config.clearance), float(eff_clr), lc_dict, nc_arg, mlc, 0.0,
                    float(defaults.DIAGONAL_MARGIN), gstep, None, _r):
                    return None
        rem_drills = [(v.x, v.y, v.drill) for v in removed_vias if v.drill > 0]
        if rem_drills and config.hole_to_hole_clearance > 0:
            _apply_drill_via_spans(pristine_map, rem_drills, config.via_drill,
                                   config.hole_to_hole_clearance, gstep, remove=True, via_rung=0)
            for _r, (_d, _h) in _active_rungs:
                _apply_drill_via_spans(pristine_map, rem_drills, _h,
                                       config.hole_to_hole_clearance, gstep, remove=True, via_rung=_r)

    if added_vias:
        add_foreign = [v for v in added_vias if v.net_id != excluded_nid]
        if add_foreign:
            if pristine_map.stamp_vias_direct(
                add_foreign, [excluded_nid], lyrs, float(config.via_size), res_ws,
                float(config.clearance), float(eff_clr), lc_dict, nc_arg, mlc, 0.0,
                float(defaults.DIAGONAL_MARGIN), gstep, None, 0):
                return None
            for _r, (_d, _h) in _active_rungs:
                if pristine_map.stamp_vias_via_only_direct(
                    add_foreign, [excluded_nid], lyrs, float(_d), res_ws,
                    float(config.clearance), float(eff_clr), lc_dict, nc_arg, mlc, 0.0,
                    float(defaults.DIAGONAL_MARGIN), gstep, None, _r):
                    return None
        add_drills = [(v.x, v.y, v.drill) for v in added_vias if v.drill > 0]
        if add_drills and config.hole_to_hole_clearance > 0:
            _apply_drill_via_spans(pristine_map, add_drills, config.via_drill,
                                   config.hole_to_hole_clearance, gstep, remove=False, via_rung=0)
            for _r, (_d, _h) in _active_rungs:
                _apply_drill_via_spans(pristine_map, add_drills, _h,
                                       config.hole_to_hole_clearance, gstep, remove=False, via_rung=_r)

    return new_seg_map, new_via_map


def snapshot_window_copper_maps(window_board: PCBData, excluded_nid: int):
    if _rust_snapshot_window_copper_maps is not None and (
        excluded_nid is None
        or (type(excluded_nid) is int and -(1 << 63) <= excluded_nid <= (1 << 63) - 1)
    ):
        _rs = _rust_snapshot_window_copper_maps(
            window_board.segments, window_board.vias, excluded_nid
        )
        if _rs is not None:
            return _rs
    seg_map = {}
    for sg in window_board.segments:
        if sg.net_id == excluded_nid:
            continue
        if getattr(sg, 'graphic', False):
            return None, None
        seg_map[id(sg)] = (sg, (sg.net_id, sg.start_x, sg.start_y, sg.end_x, sg.end_y, sg.width, sg.layer))
    via_map = {}
    for v in window_board.vias:
        via_map[id(v)] = (v, (v.net_id, v.x, v.y, v.size, v.drill, tuple(v.layers) if getattr(v, 'layers', None) else None))
    return seg_map, via_map

def build_base_obstacle_map(pcb_data: PCBData, config: GridRouteConfig,
                            nets_to_route: List[int],
                            extra_clearance: float = 0.0,
                            net_clearances: dict = None,
                            static_base: bool = False,
                            progress_callback=None,
                            _rung_pass: bool = False) -> GridObstacleMap:
    """Build base obstacle map with static obstacles (BGA zones, pads, pre-existing tracks/vias).

    Excludes all nets that will be routed (nets_to_route) - their stubs will be added
    per-net in the routing loop (excluding the current net being routed).

    Args:
        extra_clearance: Additional clearance to add for routing (e.g., for diff pair centerline routing)
        net_clearances: Optional dict mapping net_id to that net's net-class clearance (mm).
            KiCad's pairwise clearance between nets of different classes is max(classA, classB),
            so each pre-placed obstacle is priced at max(the routing-side clearance floor, the
            obstacle net's own class clearance). The floor maxes over the ROUTED nets only, so a
            foreign class cannot inflate it (that would over-block every routed net). An empty/
            absent map reproduces plain config.clearance behaviour exactly.
    """
    if net_clearances is None:
        net_clearances = {}
    coord = GridCoord(config.grid_step)
    num_layers = len(config.layers)
    layer_map = build_layer_map(config.layers)
    nets_to_route_set = set(nets_to_route)

    # Cross-class clearance (KiCad semantics): the required spacing between two nets of
    # different net classes is max(classA, classB). effective_clearance is the routing-side
    # (classA) floor: the largest clearance among the nets being routed in THIS call. Obstacles
    # of OTHER classes must not inflate that floor (it would over-block every routed net), so the
    # max is taken over the ROUTED nets only; per obstacle we then raise it to that obstacle net's
    # own class clearance via _obstacle_clearance() below.
    _routed_clearances = [net_clearances[nid] for nid in nets_to_route_set if nid in net_clearances]
    max_net_clearance = max(_routed_clearances) if _routed_clearances else config.clearance
    effective_clearance = max(config.clearance, max_net_clearance)

    def _obstacle_clearance(net_id):
        # KiCad pairwise clearance: max(routing-side floor classA, this obstacle net's own class
        # clearance classB). A net not in the map falls back to config.clearance, so an EMPTY map
        # reproduces the prior behaviour exactly (inert until a per-net clearance map is supplied).
        return max(effective_clearance, net_clearances.get(net_id, config.clearance))

    # Fast All-Nets Template Clone for single-net builds (e.g. net_rescue._pristine_rescue_map):
    # builds the all-nets dynamic map once per (copper_digest, board_geom, rung_config) and
    # serves every net via a ~1ms Rust clone() minus that net's exact recorded stamps.
    if (not static_base and not _rung_pass and progress_callback is None
            and len(nets_to_route_set) == 1
            and not getattr(pcb_data, '_skip_single_net_template', False)):
        _tpl_out = _build_or_clone_single_net_template(
            pcb_data, config, next(iter(nets_to_route_set)),
            extra_clearance, net_clearances, effective_clearance,
            coord, num_layers, layer_map, _obstacle_clearance,
        )
        if _tpl_out is not None:
            return _tpl_out

    _real_obstacles = GridObstacleMap(num_layers)
    # #422: when static_base, stamp every base blocked cell/via into the permanent
    # static bitmap (they are all immutable for the run) via a transparent proxy,
    # so the multi-million-entry dynamic hashmap is never materialised for base.
    # Guarded by hasattr so an older Rust binary (no static API) falls back to the
    # normal dynamic path. Byte-identical either way.
    obstacles = (_StaticStampProxy(_real_obstacles)
                 if static_base and hasattr(_real_obstacles, "add_static_blocked_cells_batch")
                 else _real_obstacles)
    if _rung_pass:
        obstacles = _RungPassStampProxy(_real_obstacles)

    # Set BGA proximity radius for is_in_bga_proximity() checks -- armed only
    # when the COST knob is on, so --bga-proximity-cost 0 is a real off-switch.
    # (This used to arm unconditionally; with the old pose-router binary via
    # cliff keyed on the radius alone, zeroing the cost silently left a 10x
    # via multiplier active across the whole 7mm ring for diff pairs.)
    bga_prox_radius_grid = (coord.to_grid_dist(config.bga_proximity_radius)
                            if config.bga_proximity_cost > 0 else 0)
    obstacles.set_bga_proximity_radius(bga_prox_radius_grid)

    # Set BGA exclusion zones - block vias AND tracks on ALL layers.
    # set_bga_zone alone enforces this in Rust (is_blocked / is_via_blocked
    # both block in-zone cells unless in allowed_cells). Do NOT also stamp the
    # rectangle into blocked_cells: blocked_cells takes precedence over
    # allowed_cells, so the hard stamp made every allowed-cells window (the
    # +/-10 endpoint windows, the #189 via-in-pad unblock's +/-5) dead code --
    # a boxed pad INSIDE a QFN/BGA zone could never be rescued even with a
    # legally-placed via in it (ottercast Net-(C61-Pad1) under U6).
    for zone in config.bga_exclusion_zones:
        min_x, min_y, max_x, max_y = zone[:4]
        gmin_x, gmin_y = coord.to_grid(min_x, min_y)
        gmax_x, gmax_y = coord.to_grid(max_x, max_y)
        obstacles.set_bga_zone(gmin_x, gmin_y, gmax_x, gmax_y)

    # Add BGA proximity costs (penalize routing near BGA edges)
    # BGA proximity costs are NOT stamped here anymore (soft-knobs review
    # B1): the base-map stub_proximity stamp was wiped by
    # prepare_obstacles_inplace before every single-ended net. They now
    # live in track_proximity_cache[BGA_PROXIMITY_CACHE_KEY] (registered
    # by the batch flows) and re-merge on every prepare in every path.

    # Net-tie corridors (Kelvin shunts / net-tie parts, see
    # _compute_net_tie_corridors): per tied net, the cells where the tied
    # net's copper may pass its PARTNER PAD. Only the partner PAD's stamp is
    # recorded and lifted -- the partner NET's trunk tracks are never exempt
    # (kicad-cli flags track-track contact between tied nets), and blocking
    # from sibling routes / third nets stays intact, which a query-time
    # overlay cannot express (measured: an overlay let two sense routes
    # short each other). An enclosed sense tab cannot be exited without pad
    # contact -- the human-routed originals carry the same one-per-shunt
    # kicad shorting_items, which grading treats as the accepted net-tie
    # class (like #408's edge-band items).
    _tie_corridors = _compute_net_tie_corridors(pcb_data, config, coord)
    _tie_partner_pad_ids = {pid for c in _tie_corridors.values()
                            for pid in c['partner_pad_ids']}
    _tie_recorded: List[tuple] = []  # ('pad', pad_id, cells array)

    # #556: sub-phase progress (GUI percentage + throttled log lines) so a
    # minutes-long build on a big board is distinguishable from a hang.
    _report = _obstacle_progress_reporter(progress_callback)

    # Add segments as obstacles (excluding nets we'll route - their stubs added per-net)
    # Use actual segment width for obstacle, and layer-specific width for routing track
    _seg_cell_batch: Dict[int, list] = {}
    _seg_via_batch: list = []
    # #908: rows that the own-pad lift may later REMOVE must be stamped into
    # the DYNAMIC refcount map, never the #422 static bitmap. `_StaticStampProxy`
    # redirects add_blocked_* to add_static_blocked_* but leaves remove_blocked_*
    # passing through to the dynamic layer, so a statically stamped cell can be
    # added and never taken away -- the lift called remove, removed nothing, and
    # reported success. Measured on cparti_fpga: a 9x9 window on F.Cu around a
    # net-tie pad was solid blocked AFTER the lift, while the same window on the
    # same board with the polys demoted off copper was open. These batches are
    # tiny (16 segments there), so the #422 memory win is untouched.
    _lift_cell_batch: Dict[int, list] = {}
    _lift_via_batch: list = []
    # #908: copper a FOOTPRINT draws (an SOT89 tab, a solder-jumper bridge, a
    # PCB antenna) carries no net, so it is foreign copper to every net --
    # including the net of the pad it was drawn around. Stamped whole, U2's tab
    # SEALS esp_prog pad 2, which is #907's failure mode manufactured by #908's
    # fix. The lift is per SEGMENT and own-footprint only: the edges that
    # actually touch the pad stop blocking that pad's net, the rest of the
    # shape keeps blocking everything. Never the whole cluster -- see
    # check_drc.graphic_own_pad_nets for why (watchy's antenna).
    #
    # It is PER NET, and the base map is built for a whole BATCH: skipping the
    # stamp when the lift net is anywhere in `nets_to_route_set` would drop the
    # copper for EVERY net in the run -- measured, on `route.py`'s default
    # all-nets call: tigard 4/4 and ulx3s 24/24 footprint-copper edges
    # unmodelled, i.e. #908 nullified on the shipping path. So the segment is
    # always stamped and its rows are RECORDED per net, for the single-net
    # shortcut below and for `prepare_obstacles_inplace` to lift and restore
    # exactly the way the net-tie corridor lift already does.
    _own_pad_nets = {}
    if any(getattr(s, 'graphic', False) and getattr(s, 'owner_ref', '')
           for s in pcb_data.segments):
        from check_drc import graphic_own_pad_nets
        # NOT wrapped: this decides whether a pad is REACHABLE, not what gets
        # printed. Losing it silently reinstates the seal it exists to prevent,
        # indistinguishable from a routing failure.
        _own_pad_nets = graphic_own_pad_nets(pcb_data)
    _own_pad_rows: Dict[int, list] = {}
    _own_pad_via_rows: Dict[int, list] = {}
    _n_segs = len(pcb_data.segments)
    _seg_iter_indices = None
    _seg_direct_fn = (
        getattr(_real_obstacles, 'stamp_segments_via_only_direct', None)
        if _rung_pass else
        getattr(_real_obstacles, 'stamp_segments_direct', None)
    )
    if ((type(obstacles) is GridObstacleMap or _rung_pass)
            and not _tie_corridors
            and progress_callback is None
            and _seg_direct_fn is not None):
        _res_ws = [float(config.route_reserve_width(l)) for l in config.layers]
        _trk_ws = [float(config.get_track_width(l)) for l in config.layers]
        _lc_dict = getattr(config, 'layer_clearances', None) or None
        _tc_dict = getattr(config, 'track_clearances', None) or None
        _seg_clip = None
        if getattr(pcb_data, '_isolated_fill', False):
            _wbb = getattr(getattr(pcb_data, 'board_info', None), 'board_bounds', None)
            if _wbb and len(_wbb) == 4:
                _cgx0, _cgy0 = coord.to_grid(_wbb[0], _wbb[1])
                _cgx1, _cgy1 = coord.to_grid(_wbb[2], _wbb[3])
                _cpad = max(8, int(math.ceil(2.0 / coord.grid_step)))
                _seg_clip = (
                    min(_cgx0, _cgx1) - _cpad, min(_cgy0, _cgy1) - _cpad,
                    max(_cgx0, _cgx1) + _cpad, max(_cgy0, _cgy1) + _cpad,
                )
        _skipped_segs = _seg_direct_fn(
            pcb_data.segments,
            list(nets_to_route_set),
            list(config.layers),
            _res_ws,
            _trk_ws,
            float(config.track_width),
            float(config.clearance),
            float(effective_clearance),
            _lc_dict,
            net_clearances if net_clearances else None,
            _tc_dict,
            float(extra_clearance),
            float(max(config.via_size,
                      (config.via_drill + 2.0 * (resolve_hole_clearance(pcb_data, config) - effective_clearance))
                      if (config.via_drill > 0 and resolve_hole_clearance(pcb_data, config) > 0) else 0.0)),
            float(coord.grid_step),
            float(GRID_TIE_EPS),
            bool(_own_pad_nets),
            _seg_clip,
        )
        _seg_iter_indices = _skipped_segs
    for _seg_i, seg in (((_i, pcb_data.segments[_i]) for _i in _seg_iter_indices)
                        if _seg_iter_indices is not None
                        else enumerate(pcb_data.segments)):
        if (_seg_i & 511) == 0:
            _report("copper", _seg_i, _n_segs)
        if seg.net_id in nets_to_route_set:
            continue
        _lift_nets = _own_pad_nets.get(id(seg)) if _own_pad_nets else None
        layer_idx = layer_map.get(seg.layer)
        if layer_idx is None:
            # Copper on a layer OUTSIDE config.layers (a 6/8-layer board routed
            # with a subset): tracks cannot go there, but a VIA spans the whole
            # stack and must still respect it -- without this, a rescue/retry
            # via lands straight on the unseen copper (butterstick DQ11: via on
            # In3 +3V3 tap copper, a real kicad clearance violation). Stamp the
            # via keep-out only.
            if seg.layer.endswith('.Cu'):
                seg_width = seg.width if getattr(seg, 'width', 0) > 0 else config.track_width
                # #498: the via meets this copper ON seg.layer, so a .kicad_dru
                # rule for that layer replaces the net/class value.
                seg_clearance = config.layer_clearance(seg.layer, _obstacle_clearance(seg.net_id))
                via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance + extra_clearance
                # SPANS, like the main loop below: both producers feed
                # _seg_via_batch and it is concatenated as one array, so a
                # cell (N,2) here beside a span (N,3) there is a hard
                # ValueError at the flush. Only reachable on a board with
                # copper on a layer OUTSIDE config.layers (a 6/8-layer board
                # routed with a subset), which is why the signal/plane boards
                # never tripped it and test_dru_layer_clearance_e2e did.
                vias_arr = segment_blocked_spans(
                    seg.start_x, seg.start_y, seg.end_x, seg.end_y,
                    via_block_mm, coord.grid_step)
                _seg_via_batch.append(vias_arr)
            continue
        # Compute expansion: routing-side reserve half-width (#156: nominal for
        # the single-ended engine -- impedance/power extra rides the per-net
        # track_margin; full layer width when reserve_layer_widths, diff engine)
        # + obstacle half-width + clearance
        reserve_width = config.route_reserve_width(seg.layer)
        seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
        # #498: a .kicad_dru layer rule REPLACES the pair clearance on seg.layer.
        seg_clearance = config.layer_clearance(seg.layer, _obstacle_clearance(seg.net_id))
        # A track-scoped DRU rule RAISES the seg-vs-seg requirement only (#735)
        # (the track capsule); via_block keeps the resolved value.
        trk_clearance = config.track_obstacle_clearance(seg.net_id, seg_clearance)
        expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
        # For via blocking by segments: via half-size + segment half-width + clearance
        via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance + extra_clearance
        # FFI batching (2026-08-14 profiling): one Rust call per segment was
        # 7.5M crossings / ~90s across a rescue-heavy step. Accumulate the
        # (memoized, read-only) cell arrays and stamp once per build below --
        # concatenation preserves the exact row multiset and order, and the
        # batch inserts process rows identically whether split or joined.
        cells_arr = segment_blocked_spans(
            seg.start_x, seg.start_y, seg.end_x, seg.end_y,
            expansion_mm, coord.grid_step)
        if len(cells_arr):
            (_lift_cell_batch if _lift_nets else _seg_cell_batch
             ).setdefault(layer_idx, []).append(cells_arr)
            if _lift_nets:
                # The exact rows this segment contributes, in the 4-column
                # (span + layer) form the flush below uses, so the lift is a
                # balanced remove/re-add of THIS copper's own stamp and can
                # never desync a refcount.
                _rows = np.empty((len(cells_arr), 4), dtype=np.int32)
                _rows[:, :3] = cells_arr
                _rows[:, 3] = layer_idx
                for _ln in _lift_nets:
                    _own_pad_rows.setdefault(_ln, []).append(_rows)
        vias_arr = segment_blocked_spans(
            seg.start_x, seg.start_y, seg.end_x, seg.end_y,
            via_block_mm, coord.grid_step)
        if len(vias_arr):
            (_lift_via_batch if _lift_nets else _seg_via_batch).append(vias_arr)
            if _lift_nets:
                # #908: the VIA half of the own-pad lift. The track half above
                # has been lifted since the original fix; this was stamped for
                # every net and lifted for none, so a footprint's own copper
                # kept a via keep-out (via/2 + seg/2 + clearance -- 0.465mm on
                # cparti_fpga's ties) sitting over the very pad it was drawn
                # around. A pad that needs a via to be reached was therefore
                # unreachable however clear the track layer was, which is why
                # lifting only the cells did not free the tie pads.
                for _ln in _lift_nets:
                    _own_pad_via_rows.setdefault(_ln, []).append(vias_arr)

    # Flush the accumulated segment stamps: one Rust call per layer for the
    # track keep-outs, one for the via keep-outs.
    for _li, _arrs in sorted(_seg_cell_batch.items()):
        _sp = np.concatenate(_arrs) if len(_arrs) > 1 else _arrs[0]
        _rows = np.empty((len(_sp), 4), dtype=np.int32)
        _rows[:, :3] = _sp
        _rows[:, 3] = _li
        obstacles.add_blocked_cell_spans_batch(np.ascontiguousarray(_rows))
    # The liftable rows go to the REAL map, bypassing the static proxy, so the
    # lift's remove_* can actually reach them. When static_base is off,
    # `obstacles is _real_obstacles` and this is the same call as above.
    for _li, _arrs in sorted(_lift_cell_batch.items()):
        _sp = np.concatenate(_arrs) if len(_arrs) > 1 else _arrs[0]
        _rows = np.empty((len(_sp), 4), dtype=np.int32)
        _rows[:, :3] = _sp
        _rows[:, 3] = _li
        _real_obstacles.add_blocked_cell_spans_batch(np.ascontiguousarray(_rows))
    if _lift_via_batch:
        _vl = (np.concatenate(_lift_via_batch)
               if len(_lift_via_batch) > 1 else _lift_via_batch[0])
        _real_obstacles.add_blocked_via_spans_batch(
            np.ascontiguousarray(_vl.astype(np.int32)))
    if _seg_via_batch:
        # Every producer must emit the SAME form (spans, 3 columns). Assert it
        # rather than let np.concatenate raise a dimension error three frames
        # away from the producer that disagreed.
        assert all(a.shape[1] == 3 for a in _seg_via_batch), (
            "_seg_via_batch mixes cell and span rows: "
            + repr(sorted({a.shape[1] for a in _seg_via_batch})))
        _vall = (np.concatenate(_seg_via_batch)
                 if len(_seg_via_batch) > 1 else _seg_via_batch[0])
        obstacles.add_blocked_via_spans_batch(
            np.ascontiguousarray(_vall.astype(np.int32)))

    # #1181: the INTERIOR of every filled copper graphic. The loop above
    # stamps only the perimeter, so a via wholly inside a filled shape touched
    # no obstacle (One-Air-Max USB1's shield, esp_prog U2's tab). Graphics are
    # immutable, so the interior is permanent -- except the rows a shape's ONE
    # own-pad net may lift, which are recorded beside the perimeter's own-pad
    # rows and stamped on the real map so the lift can reach them.
    from check_drc import filled_graphic_shapes, filled_graphic_lift_nets
    _filled = filled_graphic_shapes(pcb_data)
    if _filled:
        _clip = getattr(pcb_data.board_info, 'board_bounds', None)
        _fps = getattr(pcb_data, 'footprints', None) or {}
        # One stamp per target map and kind at the end, not two per shape:
        # the adds are refcount increments, so their order is immaterial.
        cell_batches = {}
        via_batches = {}
        for _sh in _filled:
            if _sh.net_id in nets_to_route_set:
                continue
            _vrows = filled_graphic_interior_runs(pcb_data, coord, _sh, _clip)
            if not len(_vrows):
                continue
            _lift = (filled_graphic_lift_nets(_sh, _own_pad_nets, _fps)
                     if _own_pad_nets else frozenset())
            _target = _real_obstacles if _lift else obstacles
            _li = layer_map.get(_sh.layer)
            if _li is not None:
                _rows = _interior_run_rows(_vrows, _li)
                cell_batches.setdefault(_target, []).append(_rows)
                for _ln in _lift:
                    _own_pad_rows.setdefault(_ln, []).append(_rows)
            via_batches.setdefault(_target, []).append(_vrows)
            for _ln in _lift:
                _own_pad_via_rows.setdefault(_ln, []).append(_vrows)
        for target, rows in cell_batches.items():
            target.add_blocked_cell_spans_batch(np.concatenate(rows))
        for target, rows in via_batches.items():
            target.add_blocked_via_spans_batch(np.concatenate(rows))

    # Add vias as obstacles (excluding nets we'll route) - batched per layer
    _n_vias = len(pcb_data.vias)
    _via_cell_sink: Dict[int, list] = {}
    _via_via_sink: list = []
    _via_exp_cache: Dict[tuple, list] = {}
    _via_iter_indices = None
    _via_direct_fn = (
        getattr(_real_obstacles, 'stamp_vias_via_only_direct', None)
        if _rung_pass else
        getattr(_real_obstacles, 'stamp_vias_direct', None)
    )
    if ((type(obstacles) is GridObstacleMap or _rung_pass)
            and not _tie_corridors
            and progress_callback is None
            and _via_direct_fn is not None):
        _v_res_ws = [float(config.route_reserve_width(l)) for l in config.layers]
        _v_lc = getattr(config, 'layer_clearances', None) or None
        _v_mlc = max(_v_lc.values()) if _v_lc else None
        _via_iter_indices = _via_direct_fn(
            pcb_data.vias,
            list(nets_to_route_set),
            list(config.layers),
            float(config.via_size),
            _v_res_ws,
            float(config.clearance),
            float(effective_clearance),
            _v_lc,
            net_clearances if net_clearances else None,
            float(_v_mlc) if _v_mlc is not None else None,
            float(extra_clearance),
            float(defaults.DIAGONAL_MARGIN),
            float(coord.grid_step),
        )
    for _via_i, via in (((_i, pcb_data.vias[_i]) for _i in _via_iter_indices)
                        if _via_iter_indices is not None
                        else enumerate(pcb_data.vias)):
        if (_via_i & 255) == 0:
            _report("vias", _via_i, _n_vias)
        if via.net_id in nets_to_route_set:
            continue
        # Compute expansion based on actual via size:
        via_size = via.size if hasattr(via, 'size') and via.size > 0 else config.via_size
        # Cross-class: price this obstacle via's keepout at max(routing-side clearance, this via's
        # own net-class clearance). A pre-placed POWER_HI via (0.25) that a Default net (0.15) is
        # routed past must keep 0.25, not 0.15, or a new via lands (0.25-0.15) too close (the
        # via-to-via cross-class clearance under-model).
        via_clearance = _obstacle_clearance(via.net_id)
        # For track blocking by vias: via half-size + max routing track half-width + clearance
        _ve_key = (via_size, via_clearance)
        via_track_expansion_grid = _via_exp_cache.get(_ve_key)
        if via_track_expansion_grid is None:
            via_track_expansion_grid = _via_track_expansion_per_layer(
                via_size, config, coord, via_clearance, extra_clearance)
            _via_exp_cache[_ve_key] = via_track_expansion_grid
        # For via-to-via: via size + routing via size + clearance. #498: two via
        # barrels meet on EVERY stack layer, so the requirement is the stack max.
        via_via_mm = via_size / 2 + config.via_size / 2 + config.stack_clearance(via_clearance)
        # True via-via clearance radius in cells as a FLOAT (no floor): the disc
        # threshold is radius**2, so this blocks exactly the cells within the real
        # clearance. Flooring (to_grid_dist) lost up to ~1 cell and let two vias sit
        # a diagonal cell-offset too close (e.g. (3,2) cells = 0.36mm when 0.39mm is
        # required) -- a real cross-net via-via DRC violation the router never saw.
        via_via_expansion_grid = max(1.0, via_via_mm * coord.inv_step)
        # diagonal_margin=DIAGONAL_MARGIN to MATCH the per-net cache (_collect_via_obstacles):
        # the base map holds the excluded nets' (GND/P3.3V) fanout vias, and without
        # the diagonal margin a 45deg track grazes them a sub-cell under clearance.
        _add_via_obstacle(obstacles, via, coord, num_layers, via_track_expansion_grid,
                          via_via_expansion_grid, diagonal_margin=defaults.DIAGONAL_MARGIN,
                          routing_layers=config.layers,
                          cell_sink=_via_cell_sink, via_sink=_via_via_sink)
    _flush_cell_sink(obstacles, _via_cell_sink)
    _flush_via_sink(obstacles, _via_via_sink)

    # Add pads as obstacles (excluding nets we'll route - their pads added per-net)
    # Priced per obstacle: max(routing-side clearance, the pad net's own class clearance)
    _n_pad_nets = len(pcb_data.pads_by_net)
    _pad_cell_sink: Dict[int, list] = {}
    _pad_via_sink: list = []
    _use_pad_span_groups = (
        (type(obstacles) is GridObstacleMap or _rung_pass)
        and _rust_points_to_vertical_spans is not None
        and hasattr(_real_obstacles, 'add_offset_span_groups')
    )
    _pad_span_groups: Dict[int, list] = {}
    _pad_via_span_groups: list = []
    _pad_exp_layers_cache: Dict[tuple, tuple] = {}
    _cbuf_pad = coord.grid_step * 0.75 if extra_clearance > 0 else None
    _cfg_layers_t = tuple(config.layers)
    _has_layer_clr = bool(getattr(config, 'layer_clearances', None))
    for _pn_i, (net_id, pads) in enumerate(pcb_data.pads_by_net.items()):
        if (_pn_i & 63) == 0:
            _report("pads", _pn_i, _n_pad_nets)
        if net_id in nets_to_route_set:
            continue
        _net_clr = _obstacle_clearance(net_id)
        for pad in pads:
            if id(pad) in _tie_partner_pad_ids:
                _rec = _RecordingObstacles(obstacles)
                _add_pad_obstacle(_rec, pad, coord, layer_map, config, extra_clearance,
                                  clearance_override=_net_clr)
                if _rec.cell_batches:
                    _tie_recorded.append(('pad', id(pad), _rec.merged_cells()))
                continue
            if _use_pad_span_groups and not pad_copper_polygons(pad):
                _pgx, _pgy = coord.to_grid(pad.global_x, pad.global_y)
                _ox = pad.global_x - _pgx * coord.grid_step
                _oy = pad.global_y - _pgy * coord.grid_step
                _hw = pad.size_x * 0.5
                _hh = pad.size_y * 0.5
                _sh = pad.shape
                if _sh == 'circle' or _sh == 'oval':
                    _cr = _hw if _hw < _hh else _hh
                elif _sh == 'roundrect':
                    _cr = pad.roundrect_rratio * (pad.size_x if pad.size_x < pad.size_y else pad.size_y)
                else:
                    _cr = 0
                _pl_key = tuple(pad.layers) if pad.layers else ()
                _exp_info = _pad_exp_layers_cache.get(_pl_key)
                if _exp_info is None:
                    _el = expand_pad_layers(pad.layers, config.layers)
                    _el_idxs = tuple((l, layer_map[l]) for l in _el if l in layer_map)
                    _el_cu = tuple(l for l in _el if l.endswith('.Cu'))
                    _exp_info = (_el_idxs, _el_cu)
                    _pad_exp_layers_cache[_pl_key] = _exp_info
                _el_idxs, _el_cu = _exp_info
                _lc = getattr(pad, 'local_clearance', 0.0) or 0.0
                _clr_eff = _lc if _lc > _net_clr else _net_clr
                if not _has_layer_clr and _lc <= 0.0:
                    if _el_idxs and not _rung_pass:
                        _sp = _pad_blocked_spans_rel_cached(
                            _hw, _hh, config.track_width * 0.5 + _clr_eff + extra_clearance,
                            coord.grid_step, _cr, _cbuf_pad, _ox, _oy, pad.rect_rotation)
                        if len(_sp):
                            _grp = (_pgx, _pgy, _sp)
                            for _, _li in _el_idxs:
                                _pad_span_groups.setdefault(_li, []).append(_grp)
                    if _el_cu:
                        _vsp = _pad_blocked_spans_rel_cached(
                            _hw, _hh, config.via_size * 0.5 + _clr_eff + extra_clearance,
                            coord.grid_step, _cr, _cbuf_pad, _ox, _oy, pad.rect_rotation)
                        if len(_vsp):
                            _pad_via_span_groups.append((_pgx, _pgy, _vsp))
                else:
                    if not _rung_pass:
                        _cgroups: Dict[float, list] = {}
                        for _ln, _li in _el_idxs:
                            _rc = config.pad_override_clearance(
                                config.layer_clearance(_ln, _clr_eff), pad)
                            _cgroups.setdefault(_rc, []).append(_li)
                        for _gc, _gidxs in _cgroups.items():
                            _sp = _pad_blocked_spans_rel_cached(
                                _hw, _hh, config.track_width * 0.5 + _gc + extra_clearance,
                                coord.grid_step, _cr, _cbuf_pad, _ox, _oy, pad.rect_rotation)
                            if len(_sp):
                                _grp = (_pgx, _pgy, _sp)
                                for _li in _gidxs:
                                    _pad_span_groups.setdefault(_li, []).append(_grp)
                    if _el_cu:
                        _vc = max(
                            (config.pad_override_clearance(
                                config.layer_clearance(_ln, _clr_eff), pad)
                             for _ln in _el_cu),
                            default=_clr_eff,
                        )
                        _vsp = _pad_blocked_spans_rel_cached(
                            _hw, _hh, config.via_size * 0.5 + _vc + extra_clearance,
                            coord.grid_step, _cr, _cbuf_pad, _ox, _oy, pad.rect_rotation)
                        if len(_vsp):
                            _pad_via_span_groups.append((_pgx, _pgy, _vsp))
                continue
            _add_pad_obstacle(obstacles, pad, coord, layer_map, config, extra_clearance,
                              clearance_override=_net_clr,
                              cell_sink=_pad_cell_sink, via_sink=_pad_via_sink)
    for _li, _grps in sorted(_pad_span_groups.items()):
        obstacles.add_offset_span_groups(_grps, _li)
    if _pad_via_span_groups:
        obstacles.add_via_offset_span_groups(_pad_via_span_groups)
    _flush_cell_sink(obstacles, _pad_cell_sink)
    _flush_via_sink(obstacles, _pad_via_sink)

    # #1279: a protected Kelvin sense branch of a net this map is built to
    # route is foreign copper to that net too, except on its join pad.
    from sense_branch import stamp_base_obstacles
    stamp_base_obstacles(obstacles, pcb_data, config, nets_to_route_set, coord,
                         layer_map, _obstacle_clearance, extra_clearance)

    # Intersect each tied net's corridor with the recorded tie-copper stamps:
    # the per-net lift arrays are EXACT subsets of what the base build added
    # for that copper, so prepare/restore's balanced remove/re-add can never
    # desync a refcount (pads are never ripped; partner trunk copper is
    # pre-existing and excluded from rip candidates while its stamps are
    # lifted only during the tied net's own route).
    pcb_data._net_tie_lift = _assemble_net_tie_lifts(
        _tie_corridors, _tie_recorded, layer_map)
    # #667: the priced band = corridor cells OFF the own pad (the waived
    # own-pad approach stays free -- the gradient IS the steering).
    pcb_data._net_tie_price = {
        nid: _unpack_tie_cells(e['priced'])
        for nid, e in _tie_corridors.items()}
    # NOTE (#908): this bake is UNGUARDED, so `prepare_obstacles_inplace`
    # lifts the same rows a second time when a base built for ONE net is then
    # prepared for that net. Left as it is deliberately -- fixing it changes
    # routing on net-tie boards and is owed its own measurement -- but do NOT
    # copy this shape onto a new lift. The own-pad lift below used to have the
    # same shape plus a marker to arbitrate the second lift; #977 deleted both
    # halves, which is the direction a fix here should take too.
    if len(nets_to_route_set) == 1:
        for _arr in pcb_data._net_tie_lift.get(next(iter(nets_to_route_set)), []):
            if len(_arr):
                obstacles.remove_blocked_cells_batch(_arr)

    # #908 own-pad lift rows, per net. A footprint's own copper carries no
    # net, so the loops above stamp it as foreign copper to EVERY net --
    # including the net of the pad it was drawn around. These are the rows
    # that have to come back off for that ONE net, on the map that net is
    # actually routed on.
    #
    # Recorded here and lifted NOWHERE here (#977). Every path that routes a
    # net lifts these rows on the map it routes on, and owns the undo:
    # `prepare_obstacles_inplace` (in place on the shared working map,
    # re-added by `restore_obstacles_inplace`), `build_single_ended_obstacles`
    # (on its own clone, discarded after the route),
    # `routing_context.ensure_own_pad_lift` (multipoint phase 3, released in a
    # finally) and `net_rescue._pristine_rescue_map` (on the clone it hands
    # out). ONE lift site per map, so there is nothing to arbitrate and no
    # marker to consult.
    #
    # This build used to lift them too, into the map it returns, whenever it
    # was built for a single net -- and then record WHICH net, so the four
    # sites above could skip their own lift rather than take a cell that two
    # obstacles blocked from 2 -> 0 instead of 2 -> 1. That record was keyed
    # by `id(map)`, which stops identifying a map the moment the map dies:
    # measured on macOS, twenty maps built and dropped in a row all landed on
    # ONE address, so a batch map built after a single-net map inherited
    # "already baked" and prepare then freed 0 of esp_prog U2.2's 310 own-pad
    # cells where a clean batch map frees 282 -- the pad sealed by its own
    # footprint, which is the #908 failure this lift exists to prevent. The
    # same record went missing in the other direction too (`clone_fresh()`,
    # 17 call sites, never carried it, and one of the three consumers read a
    # superseded marker on pcb_data instead), so the second lift it was meant
    # to suppress happened anyway. Deleting the bake deletes the question
    # instead of re-keying it; do not reintroduce either half.
    pcb_data._graphic_own_pad_lift = {
        _nid: np.ascontiguousarray(np.concatenate(_rws))
        for _nid, _rws in _own_pad_rows.items() if _rws}
    pcb_data._graphic_own_pad_via_lift = {
        _nid: np.ascontiguousarray(np.concatenate(_rws))
        for _nid, _rws in _own_pad_via_rows.items() if _rws}
    # Add board edge clearance, user-drawn keepouts, and KiCad native rule-area keepouts
    # (cached by exact geometry + edge-band pad + config signature for instant replay).
    _stamp_edges_and_keepouts_cached(
        obstacles, pcb_data, config, coord, num_layers, extra_clearance, _report)

    # Pour islands of out-of-scope nets that this run could only cut (#1260)
    add_pour_barrier_obstacles(obstacles, pcb_data, config, extra_clearance,
                               _obstacle_clearance)

    # Add hole-to-hole clearance blocking for existing drills
    _report("drill holes", 0, 0, force=True)
    add_drill_hole_obstacles(obstacles, pcb_data, config, nets_to_route_set,
                             extra_clearance)

    # #422: return the real map (never the stamp proxy) so downstream clone/
    # cache/rip-up all operate on the genuine GridObstacleMap with its normal
    # dynamic add/remove methods.
    # #530 decision 4: one via-legality rung per distinct per-net via geometry.
    # The base is rebuilt at that geometry (its blocked_vias are the cells a
    # via of THAT size may not sit on) and the result copied into rung r of
    # this map. Rung 0 stays this map's own blocked_vias / static bitmap; the
    # search consults rung r when routing a net at that size.
    if not _rung_pass:
        # The sub-builds below are handed THIS pcb_data, and every build
        # rebinds the per-build lift records on the board object it is given
        # -- so a sub-build's answer, computed at ITS via geometry, would be
        # what `prepare_obstacles_inplace` later lifts off the map THIS build
        # returns. Measured on esp_prog with one per-net via size: the parent
        # records 78 own-pad via rows at via 0.25 and the 0.6 rung left 93
        # behind, so prepare would have decremented 15 rows' worth of via
        # cells this map never stamped for that copper. Same defect class as
        # #977 -- a record that describes a different build than the map it is
        # read against -- so the same rule: the record a map is read with must
        # be that map's own.
        _build_records = {_k: getattr(pcb_data, _k, None) for _k in (
            '_net_tie_lift', '_net_tie_price',
            '_graphic_own_pad_lift', '_graphic_own_pad_via_lift')}
        try:
            from obstacle_cache import via_rungs as _via_rungs, _small_via_pair
            _rungs = _via_rungs(config, pcb_data)
            _env_small = _small_via_pair(config, pcb_data)
            for _r, (_d, _h) in enumerate(_rungs, 1):
                if _env_small is not None and _r == 1:
                    continue   # the #568 small rung keeps its base-less (static) discipline
                from dataclasses import replace as _dc_replace
                _sub = build_base_obstacle_map(
                    pcb_data, _dc_replace(config, via_size=_d, via_drill=_h),
                    nets_to_route, extra_clearance, net_clearances,
                    static_base=False, _rung_pass=True)
                if hasattr(_real_obstacles, 'copy_via_rung_from'):
                    _real_obstacles.copy_via_rung_from(_r, _sub, 0)
                else:
                    _cells = _sub.blocked_via_cells_at_rung(0)
                    if _cells:
                        _real_obstacles.add_blocked_vias_rung_batch(
                            _r, np.asarray(_cells, dtype=np.int32))
        except Exception as _re:                              # noqa: BLE001
            print(f"  WARNING: per-net via rungs not stamped on the base map ({_re}); "
                  f"nets with their own via size route at the run's via legality")
        finally:
            for _k, _v in _build_records.items():
                setattr(pcb_data, _k, _v)
        _attach_bga_ball_columns(_real_obstacles, pcb_data, config, coord, layer_map)
    return _real_obstacles


# Cap the size of the (points, edges) float64 broadcast temporaries used by the
# polygon kernels below. Without chunking, a many-vertex board outline times a
# fine grid wants gigabytes in one allocation (issue #81: 432-vertex keyboard
# outline x 2M cells = ~7 GB) and OOMs the machine before routing starts.
_POLY_CHUNK_BYTES = 32 * 1024 * 1024


def _poly_chunk_rows(n_edges: int) -> int:
    """Number of points per chunk so one (chunk, n_edges) float64 fits the cap."""
    return max(1024, _POLY_CHUNK_BYTES // (8 * max(n_edges, 1)))


def _points_inside_polygon(px, py, x1, y1, x2, y2):
    """Even-odd ray cast of points against polygon edges, chunked over points.

    px/py: (N,) point coords in mm. x1/y1/x2/y2: (E,) edge endpoint arrays.
    Returns (N,) bool.
    """
    n = px.shape[0]
    inside = np.empty(n, dtype=bool)
    safe_dy = np.where(y2 - y1 == 0, 1.0, y2 - y1)
    chunk = _poly_chunk_rows(x1.shape[0])
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        px_col = px[s:e, np.newaxis]
        py_col = py[s:e, np.newaxis]
        cond_y = (y1 > py_col) != (y2 > py_col)
        x_intercept = (x2 - x1) * (py_col - y1) / safe_dy + x1
        inside[s:e] = (np.sum(cond_y & (px_col < x_intercept), axis=1) % 2) == 1
    return inside


def _points_edge_distance(px, py, x1, y1, x2, y2):
    """Min distance from each point to any polygon edge, chunked over points.

    px/py: (N,) point coords in mm. x1/y1/x2/y2: (E,) edge endpoint arrays.
    Returns (N,) float64 distances (vertex distance for zero-length edges).
    """
    n = px.shape[0]
    out = np.empty(n, dtype=np.float64)
    dx_e, dy_e = x2 - x1, y2 - y1
    seg_len_sq = dx_e * dx_e + dy_e * dy_e
    safe_len_sq = np.where(seg_len_sq < 1e-10, 1.0, seg_len_sq)
    degen = seg_len_sq < 1e-10
    any_degen = bool(degen.any())
    chunk = _poly_chunk_rows(x1.shape[0])
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        px_col = px[s:e, np.newaxis]
        py_col = py[s:e, np.newaxis]
        t = np.clip(((px_col - x1) * dx_e + (py_col - y1) * dy_e) / safe_len_sq, 0.0, 1.0)
        closest_x = x1 + t * dx_e
        closest_y = y1 + t * dy_e
        dist_sq = (px_col - closest_x) ** 2 + (py_col - closest_y) ** 2
        if any_degen:
            degen_dist_sq = (px_col - x1) ** 2 + (py_col - y1) ** 2
            dist_sq = np.where(degen, degen_dist_sq, dist_sq)
        out[s:e] = np.sqrt(np.min(dist_sq, axis=1))
    return out


# Rows x max(columns, edges) up to which `_scanline_inside_rows` evaluates
# every row at once (a few int64 arrays of that size); larger polygons -- a
# whole-board ring keep-out -- keep the per-row scan.
_SCANLINE_DENSE_MAX = 4_000_000


try:
    from grid_router import (
        fill_scanline_inside_rows as _rust_fill_scanline_inside_rows,
        fill_banded_edge_distance_rows as _rust_fill_banded_edge_distance_rows,
    )
except ImportError:
    _rust_fill_scanline_inside_rows = None
    _rust_fill_banded_edge_distance_rows = None


def _scanline_inside_rows(px_axis, py_axis, x1, y1, x2, y2):
    """Even-odd inside test for a (rows x cols) cell grid, one scanline per
    row: O(rows x edges) instead of the dense (cells x edges) ray cast (#546
    -- crkbd's 12M-cell x ~500-edge maps put 97s of a 360s profile window in
    the broadcast kernel). Bit-identical to _points_inside_polygon at the
    same cell centres: per edge the x-intercept is the same expression on the
    same operands, and a point is inside iff the number of qualifying
    intercepts STRICTLY greater than its px is odd -- counted here with
    searchsorted on the sorted intercepts (side='right' counts xi <= px, so
    ties are excluded exactly like the kernel's strict `px < xi`).
    px_axis/py_axis must be ascending. Returns (ny, nx) bool."""
    nx = px_axis.size
    ny = py_axis.size
    if nx == 0 or ny == 0 or x1.size == 0:
        return np.zeros((ny, nx), dtype=bool)
    if (_rust_fill_scanline_inside_rows is not None
            and isinstance(px_axis, np.ndarray) and px_axis.ndim == 1 and px_axis.dtype == np.float64
            and isinstance(py_axis, np.ndarray) and py_axis.ndim == 1 and py_axis.dtype == np.float64
            and isinstance(x1, np.ndarray) and x1.ndim == 1 and x1.dtype == np.float64
            and isinstance(y1, np.ndarray) and y1.ndim == 1 and y1.dtype == np.float64
            and isinstance(x2, np.ndarray) and x2.ndim == 1 and x2.dtype == np.float64
            and isinstance(y2, np.ndarray) and y2.ndim == 1 and y2.dtype == np.float64):
        try:
            return _rust_fill_scanline_inside_rows(
                px_axis if px_axis.flags.c_contiguous else np.ascontiguousarray(px_axis),
                py_axis if py_axis.flags.c_contiguous else np.ascontiguousarray(py_axis),
                x1 if x1.flags.c_contiguous else np.ascontiguousarray(x1),
                y1 if y1.flags.c_contiguous else np.ascontiguousarray(y1),
                x2 if x2.flags.c_contiguous else np.ascontiguousarray(x2),
                y2 if y2.flags.c_contiguous else np.ascontiguousarray(y2),
            )
        except (ValueError, TypeError):
            pass
    out = np.zeros((ny, nx), dtype=bool)
    safe_dy = np.where(y2 - y1 == 0, 1.0, y2 - y1)
    if (ny * max(nx, x1.size) <= _SCANLINE_DENSE_MAX
            and (nx < 2 or not (px_axis[1:] < px_axis[:-1]).any())):
        # Every row at once instead of a Python loop per row (a pad array's
        # ~5 mm diamonds are ~100 rows each, 7,564 of them): the same
        # intercept expression per element; each qualifying intercept c is
        # placed at the first cell centre >= c, and a running sum along the
        # row counts the intercepts <= each centre, so `total - that` is the
        # count strictly greater -- what `size - searchsorted(side='right')`
        # counts below. Placing by searchsorted needs ascending centres; an
        # unsorted px_axis takes the loop, which never relied on it.
        pyc = py_axis[:, np.newaxis]
        cond = (y1 > pyc) != (y2 > pyc)                       # (ny, edges)
        xi = (x2 - x1) * (pyc - y1) / safe_dy + x1            # (ny, edges)
        rows, cols = np.nonzero(cond)
        first = np.searchsorted(px_axis, xi[rows, cols], side='left')
        le = np.bincount(rows * (nx + 1) + first,
                         minlength=ny * (nx + 1)).reshape(ny, nx + 1)
        le = np.cumsum(le[:, :nx], axis=1)
        gt = cond.sum(axis=1)[:, np.newaxis] - le
        return (gt & 1).astype(bool)
    for j in range(ny):
        py = py_axis[j]
        cond = (y1 > py) != (y2 > py)
        if not cond.any():
            continue
        xi = ((x2 - x1) * (py - y1) / safe_dy + x1)[cond]
        xi.sort()
        gt = xi.size - np.searchsorted(xi, px_axis, side='right')
        out[j] = (gt & 1).astype(bool)
    return out


def _banded_edge_distance_rows(px_axis, py_axis, x1, y1, x2, y2, threshold):
    """Min distance from each cell centre to the nearest polygon edge,
    computed only where it can be < `threshold` (#546): each edge stamps
    exact distances into the cells of its bbox expanded by threshold;
    everywhere else the result stays +inf. For a cell whose TRUE min distance
    is < threshold the value is bit-identical to _points_edge_distance -- the
    minimizing edge's expanded bbox necessarily contains the cell (the
    closest point lies on the segment, so |px - closest_x| <= dist <
    threshold bounds px inside bbox_x +- threshold, same for y), the
    per-element arithmetic is the same expression on the same operands, and
    min over the containing-edge subset equals min over all edges. For a cell
    at >= threshold the result is some value >= threshold (possibly inf), so
    every consumer comparison against a clearance <= threshold -- `< clr`
    and `>= clr` alike -- answers exactly like the dense kernel. Cost is
    O(perimeter-band cells) instead of (cells x edges).
    px_axis/py_axis must be ascending. Returns (ny, nx) float64."""
    ny, nx = py_axis.size, px_axis.size
    if nx == 0 or ny == 0 or x1.size == 0:
        return np.full((ny, nx), np.inf)
    if (_rust_fill_banded_edge_distance_rows is not None
            and isinstance(px_axis, np.ndarray) and px_axis.ndim == 1 and px_axis.dtype == np.float64
            and isinstance(py_axis, np.ndarray) and py_axis.ndim == 1 and py_axis.dtype == np.float64
            and isinstance(x1, np.ndarray) and x1.ndim == 1 and x1.dtype == np.float64
            and isinstance(y1, np.ndarray) and y1.ndim == 1 and y1.dtype == np.float64
            and isinstance(x2, np.ndarray) and x2.ndim == 1 and x2.dtype == np.float64
            and isinstance(y2, np.ndarray) and y2.ndim == 1 and y2.dtype == np.float64
            and type(threshold) in (float, int, np.float64)):
        try:
            return _rust_fill_banded_edge_distance_rows(
                px_axis if px_axis.flags.c_contiguous else np.ascontiguousarray(px_axis),
                py_axis if py_axis.flags.c_contiguous else np.ascontiguousarray(py_axis),
                x1 if x1.flags.c_contiguous else np.ascontiguousarray(x1),
                y1 if y1.flags.c_contiguous else np.ascontiguousarray(y1),
                x2 if x2.flags.c_contiguous else np.ascontiguousarray(x2),
                y2 if y2.flags.c_contiguous else np.ascontiguousarray(y2),
                float(threshold),
            )
        except (ValueError, TypeError):
            pass
    out_sq = np.full((ny, nx), np.inf)
    for k in range(x1.size):
        ex1, ey1, ex2, ey2 = x1[k], y1[k], x2[k], y2[k]
        i0 = int(np.searchsorted(px_axis, min(ex1, ex2) - threshold, side='left'))
        i1 = int(np.searchsorted(px_axis, max(ex1, ex2) + threshold, side='right'))
        j0 = int(np.searchsorted(py_axis, min(ey1, ey2) - threshold, side='left'))
        j1 = int(np.searchsorted(py_axis, max(ey1, ey2) + threshold, side='right'))
        if i0 >= i1 or j0 >= j1:
            continue
        pxw = px_axis[i0:i1][np.newaxis, :]
        pyw = py_axis[j0:j1][:, np.newaxis]
        dx_e = ex2 - ex1
        dy_e = ey2 - ey1
        seg_len_sq = dx_e * dx_e + dy_e * dy_e
        if seg_len_sq < 1e-10:
            dist_sq = (pxw - ex1) ** 2 + (pyw - ey1) ** 2
        else:
            t = np.clip(((pxw - ex1) * dx_e + (pyw - ey1) * dy_e) / seg_len_sq,
                        0.0, 1.0)
            closest_x = ex1 + t * dx_e
            closest_y = ey1 + t * dy_e
            dist_sq = (pxw - closest_x) ** 2 + (pyw - closest_y) ** 2
        np.minimum(out_sq[j0:j1, i0:i1], dist_sq, out=out_sq[j0:j1, i0:i1])
    return np.sqrt(out_sq)


# Exact-key memo for polygon rasterization (2026-08-14 orangecrab
# profiling: 123k calls / 52s -- the 830 rescue/escalation map builds
# re-rasterize every keepout/cutout polygon each time, and those polygons
# are net-independent, so escalation's board-global builds hit across ALL
# nets and reconcile laps). Keyed on the exact polygon bytes + grid +
# margin + clip (absolute-frame math, so translation canonicalization is
# NOT bit-safe -- the #493 class); a hit returns the identical arrays by
# construction, shared READ-ONLY (all consumers build masks / index; none
# mutate -- audited). LRU-evicted on a byte budget (a board-ring keepout
# at a fine grid is millions of cells).
#
# #818: the cache stores the BOX (gx_lo, gy_lo, nx, ny) plus the two
# per-cell arrays, NOT the per-cell gx/gy meshgrid. The meshgrid is a pure
# function of the box -- 8 of the old 17 bytes/cell were recomputable, and
# a glasgow route measured 15,318 misses of which 15,299 (99.9%) were
# evictions against only 11,122 distinct keys, i.e. 37.7% more
# rasterization than the keyspace requires. Consumers want the coordinates
# of the MASKED cells only, which `_box_masked_cells` derives by divmod --
# so the meshgrid is never materialized on the hot paths at all.
_POLY_RASTER_CACHE: "OrderedDict[tuple, tuple]" = OrderedDict()
_POLY_RASTER_BYTES = 0
_POLY_CELL_BYTES = 9    # inside bool + edist float64 (gx/gy derived from the box)
_POLY_EMPTY_BOX = (0, 0, 0, 0, None, None)


def _poly_raster_byte_budget() -> int:
    # 30% of the shared KICAD_RASTER_CACHE_MB budget (#815 rebalance: the three
    # raster memos sum to 100% -- capsule spans 65%, capsule cells 5%, here
    # 30%). Cut from 40% because this cache cannot use the memory: #818
    # measured it 58x oversubscribed, and DOUBLING it moved the hit rate 59.6%
    # -> 60.6% for +100 MB of RSS. The span memo it was given to was pinned at
    # exactly 100% of its budget for an entire route.
    # LRU-evicted, never wholesale-cleared.
    return int(env_knobs.RASTER_CACHE_MB * 0.30 * 1e6)


def _box_masked_cells(gx_lo: int, gy_lo: int, nx: int, mask):
    """Grid coordinates of the True cells of a box raster's `mask`.

    #818: the box raster is stored WITHOUT its gx/gy meshgrid, because the
    meshgrid is `gx_lo + idx % nx`, `gy_lo + idx // nx` under the flattened
    (ny, nx) layout `_rasterize_polygon_box` produces (gx fastest). Deriving
    only the masked cells is both exact and cheaper than materializing the
    full grid and then indexing it with the mask.
    """
    idx = np.flatnonzero(mask)
    gy_off, gx_off = np.divmod(idx, nx)
    return (gx_off.astype(np.int32) + np.int32(gx_lo),
            gy_off.astype(np.int32) + np.int32(gy_lo))


def _box_full_cells(gx_lo: int, gy_lo: int, nx: int, ny: int):
    """The full (gx_flat, gy_flat) meshgrid of a box raster (compat path)."""
    gx_grid, gy_grid = np.meshgrid(
        np.arange(gx_lo, gx_lo + nx, dtype=np.int32),
        np.arange(gy_lo, gy_lo + ny, dtype=np.int32))
    return gx_grid.ravel(), gy_grid.ravel()


def _rasterize_polygon_box(poly_points, coord: GridCoord, margin: float, clip_bounds=None):
    """Rasterize a closed polygon over its grid bounding box (expanded by `margin` mm).

    Returns ``(gx_lo, gy_lo, nx, ny, inside, edge_dist)`` -- the grid-space
    bounding box of the raster plus two flattened per-cell arrays in (ny, nx)
    row-major order with **gx fastest**, so cell ``i`` is
    ``(gx_lo + i % nx, gy_lo + i // nx)``. Use :func:`_box_masked_cells` to
    recover the coordinates of a masked subset.

    ``inside``   : bool, cell centre inside the polygon (even-odd ray cast)
    ``edge_dist``: float, mm distance from the cell centre to the nearest edge

    ``clip_bounds`` (min_x, min_y, max_x, max_y) restricts the rasterized region
    to the obstacle map's actual extent. Without it, a large polygon -- e.g. a
    whole-board ring keep-out -- rasterizes the entire board on EVERY build, even
    a tiny local-window build, dominating repair_planes and the
    via-in-pad unblock (the map only covers the window, so cells outside it are
    never blocked anyway). Clipping is a pure optimisation: no cell inside the map
    changes. A full-board build passes the board bounds, so nothing is clipped.

    Shared geometry kernel for the polygon obstacle passes (board cutouts, KiCad
    keep-out rule areas, and user-drawn keepout zones). Returns
    ``_POLY_EMPTY_BOX`` (``inside is None``) if the polygon is degenerate
    (< 3 points) or the bounding box is empty. Callers threshold ``edge_dist``
    by their own clearance to decide which cells to block.
    """
    global _POLY_RASTER_BYTES
    if len(poly_points) < 3:
        return _POLY_EMPTY_BOX
    poly = np.array(poly_points, dtype=np.float64)
    _mkey = (poly.tobytes(), coord.grid_step, margin,
             tuple(clip_bounds) if clip_bounds is not None else None)
    _mhit = _POLY_RASTER_CACHE.get(_mkey)
    if _mhit is not None:
        _POLY_RASTER_CACHE.move_to_end(_mkey)
        return _mhit
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(poly[:, 0], -1)
    y2 = np.roll(poly[:, 1], -1)

    cmin_x, cmax_x = poly[:, 0].min() - margin, poly[:, 0].max() + margin
    cmin_y, cmax_y = poly[:, 1].min() - margin, poly[:, 1].max() + margin
    if clip_bounds is not None:
        cmin_x = max(cmin_x, clip_bounds[0]); cmin_y = max(cmin_y, clip_bounds[1])
        cmax_x = min(cmax_x, clip_bounds[2]); cmax_y = min(cmax_y, clip_bounds[3])
        if cmin_x > cmax_x or cmin_y > cmax_y:
            _POLY_RASTER_CACHE[_mkey] = _POLY_EMPTY_BOX
            return _POLY_EMPTY_BOX  # polygon doesn't overlap the map
    gx_lo, gy_lo = coord.to_grid(cmin_x, cmin_y)
    gx_hi, gy_hi = coord.to_grid(cmax_x, cmax_y)
    gx_range = np.arange(gx_lo, gx_hi + 1, dtype=np.int32)
    gy_range = np.arange(gy_lo, gy_hi + 1, dtype=np.int32)
    if gx_range.size == 0 or gy_range.size == 0:
        _POLY_RASTER_CACHE[_mkey] = _POLY_EMPTY_BOX
        return _POLY_EMPTY_BOX

    # #546: row-scanline inside test + threshold-banded edge distance instead
    # of the dense (cells x edges) kernels. edge_dist is exact wherever the
    # true distance is < margin + grid_step and >= that bound (up to +inf)
    # elsewhere; every caller thresholds it against a clearance <= margin, so
    # the blocked sets are identical to the dense kernels'.
    px_axis = gx_range.astype(np.float64) * coord.grid_step
    py_axis = gy_range.astype(np.float64) * coord.grid_step
    inside = _scanline_inside_rows(px_axis, py_axis, x1, y1, x2, y2).ravel()
    edge_dist = _banded_edge_distance_rows(
        px_axis, py_axis, x1, y1, x2, y2, margin + coord.grid_step).ravel()

    result = (int(gx_lo), int(gy_lo), int(gx_range.size), int(gy_range.size),
              inside, edge_dist)
    inside.setflags(write=False)
    edge_dist.setflags(write=False)
    _POLY_RASTER_CACHE[_mkey] = result
    _POLY_RASTER_BYTES += inside.size * _POLY_CELL_BYTES
    budget = _poly_raster_byte_budget()
    while _POLY_RASTER_BYTES > budget and _POLY_RASTER_CACHE:
        _, old_res = _POLY_RASTER_CACHE.popitem(last=False)
        if old_res[4] is not None:
            _POLY_RASTER_BYTES -= old_res[4].size * _POLY_CELL_BYTES
    return result


def _polygon_convex_corners(poly) -> "np.ndarray":
    """(K, 2) float64: the vertices where a closed polygon's outline turns
    OUTWARD -- its convex corners (upstream 2b0a678d7)."""
    P = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    if len(P) == 0:
        return P
    P = P[np.any(P != np.roll(P, 1, axis=0), axis=1)]
    if len(P) < 3:
        return P
    x, y = P[:, 0], P[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if area2 == 0.0:
        return P
    e_in = P - np.roll(P, 1, axis=0)
    e_out = np.roll(P, -1, axis=0) - P
    turn = e_in[:, 0] * e_out[:, 1] - e_in[:, 1] * e_out[:, 0]
    return P[turn * area2 > 0.0]


def _steps_to_polygon_distance(ax, ay, bx, by, poly) -> "np.ndarray":
    """(K,) least distance from each segment (ax, ay)-(bx, by) to the closed
    polygon's outline: 0 where a segment crosses it (upstream 2b0a678d7).

    Chunked over both steps and polygon edges so large custom pads never
    allocate huge temporary broadcast buffers.
    """
    P = np.asarray(poly, dtype=np.float64).reshape(-1, 2)
    n_steps = len(ax)
    n_edges = len(P)
    if n_steps == 0 or n_edges == 0:
        return np.full(n_steps, np.inf, dtype=np.float64)
    Q = np.roll(P, -1, axis=0)
    out = np.full(n_steps, np.inf, dtype=np.float64)

    def _pt_seg(x, y, x1, y1, x2, y2):
        dx, dy = x2 - x1, y2 - y1
        ll = dx * dx + dy * dy
        t = ((x - x1) * dx + (y - y1) * dy) / np.where(ll > 0.0, ll, 1.0)
        t = np.clip(np.where(ll > 0.0, t, 0.0), 0.0, 1.0)
        return np.hypot(x - (x1 + t * dx), y - (y1 + t * dy))

    def _orient(x1, y1, x2, y2, x3, y3):
        return (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)

    _PAIR_BUDGET = 262144  # <= ~2 MiB per float64 temporary
    e_chunk = min(n_edges, 512)
    s_chunk = max(1, _PAIR_BUDGET // max(1, e_chunk))
    for s0 in range(0, n_steps, s_chunk):
        s1 = min(n_steps, s0 + s_chunk)
        a_x = ax[s0:s1, None]
        a_y = ay[s0:s1, None]
        b_x = bx[s0:s1, None]
        b_y = by[s0:s1, None]
        best = np.full(s1 - s0, np.inf, dtype=np.float64)
        for e0 in range(0, n_edges, e_chunk):
            e1 = min(n_edges, e0 + e_chunk)
            px = P[e0:e1, 0][None, :]
            py = P[e0:e1, 1][None, :]
            qx = Q[e0:e1, 0][None, :]
            qy = Q[e0:e1, 1][None, :]
            d = np.minimum(
                np.minimum(_pt_seg(a_x, a_y, px, py, qx, qy),
                           _pt_seg(b_x, b_y, px, py, qx, qy)),
                np.minimum(_pt_seg(px, py, a_x, a_y, b_x, b_y),
                           _pt_seg(qx, qy, a_x, a_y, b_x, b_y)),
            )
            crosses = (
                (_orient(a_x, a_y, b_x, b_y, px, py) * _orient(a_x, a_y, b_x, b_y, qx, qy) < 0.0)
                & (_orient(px, py, qx, qy, a_x, a_y) * _orient(px, py, qx, qy, b_x, b_y) < 0.0)
            )
            best = np.minimum(best, np.where(crosses, 0.0, d).min(axis=1))
        out[s0:s1] = best
    return out


_GRID_STEPS = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
_POLY_TRACK_MORE: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_POLY_TRACK_MORE_CAP = 16384
_POLY_TRACK_MORE_BYTES = 0
_POLY_TRACK_MORE_BYTE_CAP = 32 * 1024 * 1024  # 32 MiB ceiling on keys + index arrays


def _polygon_track_more(poly, g, margin, extra, band, gx_lo, gy_lo, nx, ny, mask, edist) -> "np.ndarray":
    """Raster indices closed past the exact keep-out ``mask`` around convex
    corners and intruding 8-connected grid steps (upstream 2b0a678d7)."""
    more = np.zeros(mask.size, dtype=bool)
    if extra > 0.0:
        ring = np.flatnonzero(~mask & (edist < margin + extra - GRID_TIE_EPS))
        corners = _polygon_convex_corners(poly) if ring.size else ()
        if len(corners):
            gy_off, gx_off = np.divmod(ring, nx)
            cx = (gx_off + gx_lo).astype(np.float64) * g
            cy = (gy_off + gy_lo).astype(np.float64) * g
            r2 = (margin + extra - GRID_TIE_EPS) ** 2
            near = np.zeros(ring.size, dtype=bool)
            for k in range(0, len(corners), 256):
                V = corners[k:k + 256]
                d2 = (cx[:, None] - V[None, :, 0]) ** 2 + (cy[:, None] - V[None, :, 1]) ** 2
                near |= (d2 < r2).any(axis=1)
            more[ring[near]] = True
    shut = mask | more
    cand = np.flatnonzero(~shut & (edist < band))
    if cand.size:
        cy_off, cx_off = np.divmod(cand, nx)
        for dx, dy in _GRID_STEPS:
            jx, jy = cx_off + dx, cy_off + dy
            ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
            i, j = cand[ok], jy[ok] * nx + jx[ok]
            ok = ~shut[j]
            i, j = i[ok], j[ok]
            if not i.size:
                continue
            iy, ix = np.divmod(i, nx)
            ax = (ix + gx_lo).astype(np.float64) * g
            ay = (iy + gy_lo).astype(np.float64) * g
            d = _steps_to_polygon_distance(ax, ay, ax + dx * g, ay + dy * g, poly)
            bad = d < margin - GRID_TIE_EPS
            more[i[bad & (edist[i] <= edist[j])]] = True
            more[j[bad & (edist[j] <= edist[i])]] = True
    idx = np.flatnonzero(more)
    idx.setflags(write=False)
    return idx


def polygon_pad_stamp_params(config: GridRouteConfig, via_clr: float,
                             extra_clearance: float) -> Tuple[float, float]:
    """Shared (poly_corner_buffer, via_margin) for custom-polygon pads across
    obstacle_map._add_pad_obstacle and obstacle_cache._collect_pad_obstacles."""
    poly_corner_buffer = config.grid_step * (0.75 if extra_clearance > 0 else 0.5)
    via_margin = config.via_size / 2 + via_clr + extra_clearance
    return poly_corner_buffer, via_margin


def polygon_pad_track_mask(poly, coord: GridCoord, margin: float, corner_buffer: float):
    """A custom pad polygon's TRACK keep-out on the grid: ``(gx_lo, gy_lo,
    nx, mask)`` in `_rasterize_polygon_box`'s layout, or None for an empty
    raster (upstream 2b0a678d7)."""
    g = coord.grid_step
    if corner_buffer <= 0.0:
        gx_lo, gy_lo, nx, _ny, inside, edist = _rasterize_polygon_box(poly, coord, margin)
        if inside is None:
            return None
        return gx_lo, gy_lo, nx, inside | (edist <= margin - GRID_TIE_EPS)
    extra = max(corner_buffer - 0.5 * g, 0.0)
    band = margin + extra + 0.75 * g
    reach = band + 1.5 * g
    gx_lo, gy_lo, nx, ny, inside, edist = _rasterize_polygon_box(poly, coord, reach)
    if inside is None:
        return None
    mask = inside | (edist <= margin - GRID_TIE_EPS)
    global _POLY_TRACK_MORE_BYTES
    key = (np.asarray(poly, dtype=np.float64).tobytes(), g, margin, corner_buffer)
    more = _POLY_TRACK_MORE.get(key)
    if more is None:
        more = _polygon_track_more(poly, g, margin, extra, band, gx_lo, gy_lo, nx, ny, mask, edist)
        entry_bytes = len(key[0]) + int(more.nbytes)
        if entry_bytes <= _POLY_TRACK_MORE_BYTE_CAP:
            _POLY_TRACK_MORE[key] = more
            _POLY_TRACK_MORE_BYTES += entry_bytes
            while (len(_POLY_TRACK_MORE) > _POLY_TRACK_MORE_CAP
                   or _POLY_TRACK_MORE_BYTES > _POLY_TRACK_MORE_BYTE_CAP):
                old_k, old_v = _POLY_TRACK_MORE.popitem(last=False)
                _POLY_TRACK_MORE_BYTES -= len(old_k[0]) + int(old_v.nbytes)
    else:
        _POLY_TRACK_MORE.move_to_end(key)
    if more.size:
        mask[more] = True
    return gx_lo, gy_lo, nx, mask


_POLY_PAD_CELLS_CACHE: "OrderedDict[tuple, Optional[tuple]]" = OrderedDict()
_POLY_PAD_CELLS_CAP = 4096
_POLY_PAD_CELLS_BYTES = 0
_POLY_PAD_CELLS_BYTE_CAP = 16 * 1024 * 1024


def _poly_pad_cells_cached(poly, coord: GridCoord, margin: float,
                           corner_buffer: Optional[float]):
    """Cached ``(gxs, gys, pts_nx2)`` int32 read-only arrays for a custom pad
    polygon (``corner_buffer is None`` => via pass; otherwise track pass),
    or ``None`` when the raster/mask is empty."""
    global _POLY_PAD_CELLS_BYTES
    if len(poly) < 3:
        return None
    poly_bytes = np.asarray(poly, dtype=np.float64).tobytes()
    key = (poly_bytes, coord.grid_step, margin, corner_buffer)
    if key in _POLY_PAD_CELLS_CACHE:
        _POLY_PAD_CELLS_CACHE.move_to_end(key)
        return _POLY_PAD_CELLS_CACHE[key]
    if corner_buffer is None:
        gx_lo, gy_lo, nx, _ny, inside, edist = _rasterize_polygon_box(poly, coord, margin)
        if inside is None:
            res = None
        else:
            mask = inside | (edist <= margin - GRID_TIE_EPS)
            res = (gx_lo, gy_lo, nx, mask) if mask.any() else None
    else:
        _raster = polygon_pad_track_mask(poly, coord, margin, corner_buffer)
        if _raster is None or not _raster[3].any():
            res = None
        else:
            res = _raster
    if res is not None:
        gx_lo, gy_lo, nx, mask = res
        gxs, gys = _box_masked_cells(gx_lo, gy_lo, nx, mask)
        pts = np.ascontiguousarray(np.column_stack([gxs, gys]), dtype=np.int32)
        gxs.setflags(write=False)
        gys.setflags(write=False)
        pts.setflags(write=False)
        val = (gxs, gys, pts)
        entry_bytes = len(poly_bytes) + int(gxs.nbytes) + int(gys.nbytes) + int(pts.nbytes)
    else:
        val = None
        entry_bytes = len(poly_bytes)
    if entry_bytes <= _POLY_PAD_CELLS_BYTE_CAP:
        _POLY_PAD_CELLS_CACHE[key] = val
        _POLY_PAD_CELLS_BYTES += entry_bytes
        while (len(_POLY_PAD_CELLS_CACHE) > _POLY_PAD_CELLS_CAP
               or _POLY_PAD_CELLS_BYTES > _POLY_PAD_CELLS_BYTE_CAP):
            old_k, old_v = _POLY_PAD_CELLS_CACHE.popitem(last=False)
            old_b = len(old_k[0]) + (
                int(old_v[0].nbytes) + int(old_v[1].nbytes) + int(old_v[2].nbytes)
                if old_v is not None else 0
            )
            _POLY_PAD_CELLS_BYTES -= old_b
    return val


def _rasterize_polygon(poly_points, coord: GridCoord, margin: float, clip_bounds=None):
    """Compat wrapper: :func:`_rasterize_polygon_box` with the gx/gy meshgrid
    materialized, as ``(gx_flat, gy_flat, inside, edge_dist)`` (or four ``None``
    for a degenerate/empty raster).

    #818: prefer the box form on hot paths -- this rebuilds 8 bytes/cell of
    coordinates the box already implies, and every in-tree consumer only needs
    the coordinates of its MASKED cells (see :func:`_box_masked_cells`).
    """
    gx_lo, gy_lo, nx, ny, inside, edge_dist = _rasterize_polygon_box(
        poly_points, coord, margin, clip_bounds=clip_bounds)
    if inside is None:
        return None, None, None, None
    gx_flat, gy_flat = _box_full_cells(gx_lo, gy_lo, nx, ny)
    return gx_flat, gy_flat, inside, edge_dist



def _block_cells_on_layers(obstacles: GridObstacleMap, gx_flat, gy_flat, mask, layer_idxs,
                           static: bool = False):
    """Block the masked (gx, gy) cells on each layer in `layer_idxs`.

    #422: with static=True the cells go into the permanent static keep-out bitmap
    (1 bit/cell) instead of the refcount hashmap -- used for board geometry
    (cutouts) that never changes during routing.
    """
    if not mask.any():
        return
    cells = np.column_stack([gx_flat[mask], gy_flat[mask]])
    add = (obstacles.add_static_blocked_cells_batch if static
           else obstacles.add_blocked_cells_batch)
    for li in layer_idxs:
        layer_col = np.full((cells.shape[0], 1), li, dtype=np.int32)
        add(np.hstack([cells, layer_col]))


def _block_cells_sel(obstacles: GridObstacleMap, gx_sel, gy_sel, layer_idxs,
                     static: bool = False):
    """:func:`_block_cells_on_layers` for cells already reduced by their mask
    (#818: the box raster derives only the masked coordinates)."""
    if gx_sel.size == 0:
        return
    cells = np.column_stack([gx_sel, gy_sel])
    add = (obstacles.add_static_blocked_cells_batch if static
           else obstacles.add_blocked_cells_batch)
    for li in layer_idxs:
        layer_col = np.full((cells.shape[0], 1), li, dtype=np.int32)
        add(np.hstack([cells, layer_col]))


def filled_graphic_interior_cells(pcb_data, coord: GridCoord, shape,
                                  clip_bounds=None):
    """``(gx, gy)`` int32 arrays: the cells a FILLED copper graphic's interior
    covers (#1181), minus the cells under its own footprint's pads.

    The perimeter segments already stamp a band around the outline; this is
    the rest of the copper, which was free to every net, so a via could sit
    wholly inside the shape. Cells under the owning part's pads are never
    stamped here: a pad lying inside its own tab is its own obstacle for every
    other net and its net's target, and stamping its cells would seal it --
    #907's failure mode, which #908's per-segment lift exists to avoid.
    """
    box = _filled_graphic_interior_box(pcb_data, coord, shape, clip_bounds)
    if box is None:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    gx_lo, gy_lo, nx, _ny, mask = box
    return _box_masked_cells(gx_lo, gy_lo, nx, mask)


def _filled_graphic_interior_box(pcb_data, coord: GridCoord, shape, clip_bounds=None):
    """`filled_graphic_interior_cells` as its raster box: ``(gx_lo, gy_lo,
    nx, ny, mask)`` (the flattened (ny, nx) layout of `_rasterize_polygon_box`),
    or None when the shape covers no cell centre."""
    from check_pads import pad_outline_polygon
    gx_lo, gy_lo, nx, ny, inside, _ = _rasterize_polygon_box(
        shape.ring, coord, 0.0, clip_bounds=clip_bounds)
    if inside is None or not inside.any():
        return None
    mask = inside
    fp = ((getattr(pcb_data, 'footprints', None) or {}).get(shape.owner_ref)
          if shape.owner_ref else None)
    if fp is not None:
        from net_queries import expand_pad_layers
        for pad in fp.pads:
            if shape.layer not in expand_pad_layers(pad.layers or [], [shape.layer]):
                continue
            for poly in (pad_copper_polygons(pad) or [pad_outline_polygon(pad)]):
                p_lo_x, p_lo_y, p_nx, _p_ny, p_in, _ = _rasterize_polygon_box(
                    poly, coord, 0.0, clip_bounds=clip_bounds)
                if p_in is None or not p_in.any():
                    continue
                pgx, pgy = _box_masked_cells(p_lo_x, p_lo_y, p_nx, p_in)
                sel = ((pgx >= gx_lo) & (pgx < gx_lo + nx)
                       & (pgy >= gy_lo) & (pgy < gy_lo + ny))
                if not sel.any():
                    continue
                if mask is inside:
                    mask = inside.copy()
                mask[(pgy[sel].astype(np.int64) - gy_lo) * nx
                     + (pgx[sel].astype(np.int64) - gx_lo)] = False
    return gx_lo, gy_lo, nx, ny, mask


def _box_column_runs(gx_lo: int, gy_lo: int, nx: int, ny: int, mask):
    """A box raster's True cells as maximal column runs, ``(K, 3)`` int32
    [gx, gy_lo, gy_hi] ordered by (gx, gy_lo) -- what
    `filled_graphic_interior_spans` makes of `_box_masked_cells`, without
    materializing a row per cell."""
    edges = np.zeros((nx, ny + 2), dtype=np.int8)
    edges[:, 1:-1] = np.asarray(mask, dtype=bool).reshape(ny, nx).T
    d = np.diff(edges, axis=1)
    s_col, s_row = np.nonzero(d == 1)        # run starts, by column then row
    _e_col, e_row = np.nonzero(d == -1)      # run ends (exclusive), same order
    return np.column_stack([s_col + gx_lo, s_row + gy_lo,
                            e_row - 1 + gy_lo]).astype(np.int32)


def filled_graphic_interior_spans(gx, gy, layer_idx=None):
    """Cells as SPAN rows (#815 form): ``(K, 3)`` [gx, gy_lo, gy_hi], or
    ``(K, 4)`` with the layer when `layer_idx` is given.

    Each column's consecutive cells are ONE row, so a map stamps exactly the
    cells it was given (the same multiset: a repeated cell stays its own row)
    in about a hundredth of the rows a one-cell-per-row form takes -- a board
    whose copper art covers most of its area is tens of millions of interior
    cells at a fine grid."""
    gx = np.asarray(gx, dtype=np.int32)
    gy = np.asarray(gy, dtype=np.int32)
    if len(gx):
        order = np.lexsort((gy, gx))
        gx, gy = gx[order], gy[order]
        brk = np.flatnonzero((np.diff(gx) != 0) | (np.diff(gy) != 1)) + 1
        lo = np.concatenate(([0], brk))
        hi = np.concatenate((brk, [len(gx)])) - 1
        gx, ylo, yhi = gx[lo], gy[lo], gy[hi]
    else:
        ylo = yhi = gy
    return _interior_run_rows(np.column_stack([gx, ylo, yhi]).astype(np.int32),
                              layer_idx)


def _interior_run_rows(runs, layer_idx=None):
    """``runs`` ((K, 3) [gx, gy_lo, gy_hi]) as a fresh contiguous span array
    (never the memo's own), with the layer column appended when `layer_idx`
    is given."""
    if layer_idx is None:
        return np.array(runs, dtype=np.int32, order='C', copy=True)
    out = np.empty((len(runs), 4), dtype=np.int32)
    out[:, :3] = runs
    out[:, 3] = layer_idx
    return out


# Interior runs of board-level filled graphics, memoized: a shape with no
# owning footprint has nothing to subtract, so its interior is a pure function
# of (ring, grid step, clip box), and every obstacle build of a run re-derives
# the same answer otherwise (a pad array of 7,564 filled shapes is ~10 s of
# rasterizing per build at 0.05 mm, and a route step builds dozens of maps).
# Shapes a footprint owns are computed every time (their pads are subtracted).
_INTERIOR_RUNS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_INTERIOR_RUNS_ROWS = 0
_INTERIOR_RUNS_MAX_ROWS = 8_000_000      # ~96 MB of int32 runs


def filled_graphic_interior_runs(pcb_data, coord: GridCoord, shape, clip_bounds=None,
                                 layer_idx=None):
    """`filled_graphic_interior_cells` as span rows (`filled_graphic_interior_spans`).
    Empty when the shape covers no cell centre."""
    global _INTERIOR_RUNS_ROWS
    key = None
    if not shape.owner_ref:
        key = (shape.ring, coord.grid_step,
               tuple(clip_bounds) if clip_bounds is not None else None)
        runs = _INTERIOR_RUNS.get(key)
        if runs is not None:
            _INTERIOR_RUNS.move_to_end(key)
            return _interior_run_rows(runs, layer_idx)
    box = _filled_graphic_interior_box(pcb_data, coord, shape, clip_bounds)
    runs = (_box_column_runs(*box) if box is not None
            else np.empty((0, 3), dtype=np.int32))
    if key is not None and 0 < len(runs) <= _INTERIOR_RUNS_MAX_ROWS:
        runs.setflags(write=False)
        _INTERIOR_RUNS[key] = runs
        _INTERIOR_RUNS_ROWS += len(runs)
        while _INTERIOR_RUNS_ROWS > _INTERIOR_RUNS_MAX_ROWS:
            _INTERIOR_RUNS_ROWS -= len(_INTERIOR_RUNS.popitem(last=False)[1])
    return _interior_run_rows(runs, layer_idx)


def _polygon_grid_cells(points_mm, coord: GridCoord):
    """Return the set of (gx, gy) grid cells whose centre is inside the polygon."""
    gx_lo, gy_lo, nx, ny, inside, _ = _rasterize_polygon_box(
        points_mm, coord, margin=0.0)
    if inside is None:
        return set()
    gx_sel, gy_sel = _box_masked_cells(gx_lo, gy_lo, nx, inside)
    return set(zip(gx_sel.tolist(), gy_sel.tolist()))


def add_user_keepout_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                               config: GridRouteConfig, coord: GridCoord, num_layers: int,
                               extra_clearance: float = 0.0):
    """Block all grid cells inside user-drawn keepout polygons on every copper layer.

    Keepout zones (issue #27) are hard blocks: routed tracks cannot enter them. The
    block applies to every net routed in the run. Because cells are blocked
    unconditionally, a zone drawn over a routed net's pad can make that net
    unroutable -- zones are meant for open board area, not over pads.

    ``extra_clearance`` (a diff-pair centreline map: the member offset) also
    blocks the cells within that distance of the polygon, so each member's
    centreline stays out as a single track's does. 0 leaves the cell set
    exactly the polygon's interior.
    """
    if not config.keepout_enabled or not pcb_data.keepout_zones:
        return

    all_cells = set()
    for zone in pcb_data.keepout_zones:
        all_cells |= _polygon_grid_cells(zone.points, coord)
        if extra_clearance > 0:
            gx_lo, gy_lo, nx, _ny, inside, edge_dist = _rasterize_polygon_box(
                zone.points, coord, extra_clearance + coord.grid_step)
            if inside is not None:
                band_x, band_y = _box_masked_cells(
                    gx_lo, gy_lo, nx, edge_dist < extra_clearance - GRID_TIE_EPS)
                all_cells |= set(zip(band_x.tolist(), band_y.tolist()))

    if not all_cells:
        return

    xy_arr = np.array(sorted(all_cells), dtype=np.int32)
    for layer_idx in range(num_layers):
        layer_col = np.full((xy_arr.shape[0], 1), layer_idx, dtype=np.int32)
        obstacles.add_blocked_cells_batch(np.hstack([xy_arr, layer_col]))
    # Block vias inside the zone too (vias span all layers)
    obstacles.add_blocked_vias_batch(xy_arr)


def point_in_polygon(x: float, y: float, polygon: List[Tuple[float, float]]) -> bool:
    """Test if a point is inside a polygon using ray casting algorithm.

    Args:
        x, y: Point coordinates
        polygon: List of (x, y) vertices defining the polygon

    Returns:
        True if point is inside the polygon
    """
    n = len(polygon)
    if n < 3:
        return False

    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]

        # Check if ray from point crosses this edge
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
            inside = not inside
        j = i

    return inside


def point_to_segment_distance(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    """Calculate minimum distance from point to line segment.

    Args:
        px, py: Point coordinates
        x1, y1, x2, y2: Line segment endpoints

    Returns:
        Minimum distance from point to the line segment
    """
    # Vector from p1 to p2
    dx = x2 - x1
    dy = y2 - y1

    # Handle degenerate case (segment is a point)
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq < 1e-10:
        return math.sqrt((px - x1) ** 2 + (py - y1) ** 2)

    # Project point onto line, clamping to segment
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / seg_len_sq))

    # Find closest point on segment
    closest_x = x1 + t * dx
    closest_y = y1 + t * dy

    return math.sqrt((px - closest_x) ** 2 + (py - closest_y) ** 2)


def point_to_polygon_edge_distance(x: float, y: float, polygon: List[Tuple[float, float]]) -> float:
    """Calculate minimum distance from point to any polygon edge.

    Args:
        x, y: Point coordinates
        polygon: List of (x, y) vertices

    Returns:
        Minimum distance to any edge
    """
    min_dist = float('inf')
    n = len(polygon)

    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        dist = point_to_segment_distance(x, y, x1, y1, x2, y2)
        min_dist = min(min_dist, dist)

    return min_dist


def add_rule_area_keepout_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                                    config: GridRouteConfig,
                                    layers: Optional[List[str]] = None,
                                    extra_clearance: float = 0.0):
    """Block tracks/vias inside KiCad keep-out rule areas.

    Each keepout (parsed from `(zone ... (keepout ...))`) blocks track cells on its
    listed copper layers where tracks are not allowed, and via placement where vias
    are not allowed. Mirrors _add_cutout_obstacles but is per-layer and gated on the
    keepout flags. A keepout with no layer list applies to all routing layers.

    Cells whose centre is inside the polygon are blocked, as are cells just outside
    whose track/via copper (half-width plus clearance) would intrude past the keep-out
    boundary, so the copper itself stays out of the region rather than just the centre.

    ``extra_clearance`` widens both bands, as it does every other obstacle: on a
    diff-pair CENTRELINE map it is the member offset, without which a member's
    copper reached into the area (lvds_converter_dualclk /CLK+: KiCad
    items_not_allowed; found reviewing #1278).
    """
    from mask_artwork import routing_keepouts as _rk_obs
    keepouts = _rk_obs(pcb_data)
    if not keepouts:
        return

    coord = GridCoord(config.grid_step)
    layer_list = layers if layers is not None else config.layers
    layer_map = build_layer_map(layer_list)
    track_clear = config.clearance + config.track_width / 2 + extra_clearance
    via_clear = config.clearance + config.via_size / 2 + extra_clearance
    # Restrict rasterization to the map's extent: on a local-window build a
    # whole-board ring keep-out would otherwise rasterize the entire board per
    # call (the dominant cost of repair_planes and the via-in-pad
    # unblock). Full-board builds set board_bounds to the whole board -> no clip.
    clip = getattr(pcb_data.board_info, 'board_bounds', None)

    for ko in keepouts:
        poly = ko.get('polygon') or []
        if len(poly) < 3:
            continue
        block_tracks = not ko.get('tracks_allowed', True)
        block_vias = not ko.get('vias_allowed', True)
        if not (block_tracks or block_vias):
            continue
        _ko_clr_ov = ko.get('clearance')
        if _ko_clr_ov is not None:
            _ko_track_clear = float(_ko_clr_ov) + config.track_width / 2 + extra_clearance
            _ko_via_clear = float(_ko_clr_ov) + config.via_size / 2 + extra_clearance
        else:
            _ko_track_clear = track_clear
            _ko_via_clear = via_clear

        ko_layers = ko.get('layers') or set()
        if ko_layers:
            # #369 A5: expand composite copper tokens -- KiCad writes rule
            # areas with (layers "*.Cu") or (layers F&B.Cu), and resolving
            # only literal layer names left layer_idxs empty, which DISABLED
            # track blocking below: the router routed straight through the
            # user's all-copper keep-out.
            resolved = set()
            for ln in ko_layers:
                if ln in layer_map:
                    resolved.add(layer_map[ln])
                elif ln == '*.Cu':
                    resolved.update(layer_map.values())
                elif ln in ('F&B.Cu', 'F&B'):
                    resolved.update(layer_map[l] for l in ('F.Cu', 'B.Cu')
                                    if l in layer_map)
            layer_idxs = sorted(resolved)
        else:
            layer_idxs = list(range(len(layer_list)))
        if block_tracks and not layer_idxs:
            block_tracks = False
        if not (block_tracks or block_vias):
            continue

        if ko.get('keep_in', False):
            # Keep-in containment region (e.g. !A.enclosedByArea('ISO-ISLAND')):
            # bound nets must keep all copper wholly inside the allowed polygon(s).
            # Stamp an unbroken exterior perimeter wall + inward copper-radius margin
            # (O(perimeter) cells, impenetrable to 8-connected A* and vias).
            in_track_clear = config.track_width / 2 + 0.5 * coord.grid_step + extra_clearance
            in_via_clear = config.via_size / 2 + extra_clearance
            wall = max(in_track_clear, in_via_clear) + max(0.8, 6.0 * coord.grid_step)
            poly_list = ko.get('polygons') or [(poly, list(ko.get('holes') or []))]
            valid_polys = [(p, hs) for p, hs in poly_list if len(p) >= 3]
            if not valid_polys:
                continue
            # Direct-attribute check so __getattr__ forwarding proxies
            # (_StaticStampProxy, _RungPassStampProxy, _RecordingObstacles, etc.)
            # do not bypass their wrappers and fall back to their wrapped span/mask APIs.
            _has_direct_ki = (
                'stamp_keepin_polygon' in getattr(obstacles, '__dict__', ())
                or any('stamp_keepin_polygon' in c.__dict__ for c in type(obstacles).__mro__)
            )
            if _has_direct_ki:
                _ki_polys = [
                    (
                        [(float(pt[0]), float(pt[1])) for pt in p_ring],
                        [[(float(pt[0]), float(pt[1])) for pt in h] for h in (p_holes or ()) if len(h) >= 3],
                    )
                    for p_ring, p_holes in valid_polys
                ]
                _clip_t = (float(clip[0]), float(clip[1]), float(clip[2]), float(clip[3])) if clip is not None else None
                try:
                    obstacles.stamp_keepin_polygon(
                        _ki_polys,
                        float(in_track_clear),
                        float(in_via_clear),
                        float(wall),
                        float(coord.grid_step),
                        float(GRID_TIE_EPS),
                        list(layer_idxs),
                        bool(block_tracks),
                        bool(block_vias),
                        _clip_t,
                    )
                    continue
                except ValueError:
                    pass
            # Union bounding box across allowed polygons expanded by wall
            all_xs = [pt[0] for p, _ in valid_polys for pt in p]
            all_ys = [pt[1] for p, _ in valid_polys for pt in p]
            ux0 = min(all_xs) - wall - coord.grid_step
            uy0 = min(all_ys) - wall - coord.grid_step
            ux1 = max(all_xs) + wall + coord.grid_step
            uy1 = max(all_ys) + wall + coord.grid_step
            if clip is not None:
                cx0, cy0, cx1, cy1 = clip
                ux0 = max(ux0, cx0)
                uy0 = max(uy0, cy0)
                ux1 = min(ux1, cx1)
                uy1 = min(uy1, cy1)
            if ux0 > ux1 or uy0 > uy1:
                # Local clip window is completely outside all allowed polygons.
                if clip is not None:
                    cx0, cy0, cx1, cy1 = clip
                    wgx0, wgy0 = coord.to_grid(cx0, cy0)
                    wgx1, wgy1 = coord.to_grid(cx1, cy1)
                    wnx = wgx1 - wgx0 + 1
                    wny = wgy1 - wgy0 + 1
                    if wnx > 0 and wny > 0:
                        if hasattr(obstacles, 'add_blocked_2d_mask'):
                            wmask2 = np.ones((wny, wnx), dtype=bool)
                            if block_tracks:
                                obstacles.add_blocked_2d_mask(wmask2, wgx0, wgy0, layer_idxs, is_via=False)
                            if block_vias:
                                obstacles.add_blocked_2d_mask(wmask2, wgx0, wgy0, None, is_via=True)
                        elif (hasattr(obstacles, 'add_blocked_cell_spans_batch')
                              and hasattr(obstacles, 'add_blocked_via_spans_batch')):
                            gxs = np.arange(wgx0, wgx1 + 1, dtype=np.int32)
                            base_sp = np.column_stack([gxs, np.full_like(gxs, wgy0), np.full_like(gxs, wgy1)])
                            if block_tracks:
                                for li in layer_idxs:
                                    col = np.full((len(gxs), 1), li, dtype=np.int32)
                                    obstacles.add_blocked_cell_spans_batch(np.hstack([base_sp, col]))
                            if block_vias:
                                obstacles.add_blocked_via_spans_batch(base_sp)
                        elif wnx * wny <= 250_000:
                            wmask = np.ones(wnx * wny, dtype=bool)
                            wgx, wgy = _box_masked_cells(wgx0, wgy0, wnx, wmask)
                            if block_tracks:
                                _block_cells_sel(obstacles, wgx, wgy, layer_idxs)
                            if block_vias:
                                obstacles.add_blocked_vias_batch(np.column_stack([wgx, wgy]))
                continue
            u_gx_lo, u_gy_lo = coord.to_grid(ux0, uy0)
            u_gx_hi, u_gy_hi = coord.to_grid(ux1, uy1)
            u_nx = u_gx_hi - u_gx_lo + 1
            u_ny = u_gy_hi - u_gy_lo + 1
            if u_nx <= 0 or u_ny <= 0:
                continue
            total_u = u_nx * u_ny
            allowed_track = np.zeros(total_u, dtype=bool)
            allowed_via = np.zeros(total_u, dtype=bool)
            near_or_in = np.zeros(total_u, dtype=bool)
            for p_ring, p_holes in valid_polys:
                r_gx_lo, r_gy_lo, r_nx, r_ny, r_in, r_ed = _rasterize_polygon_box(
                    p_ring, coord, wall + coord.grid_step, clip_bounds=(ux0, uy0, ux1, uy1))
                if r_in is None:
                    continue
                p_allow_t = r_in & (r_ed >= in_track_clear - GRID_TIE_EPS)
                p_allow_v = r_in & (r_ed >= in_via_clear - GRID_TIE_EPS)
                p_band = r_in | (r_ed <= wall)
                for hole in (p_holes or ()):
                    if len(hole) < 3:
                        continue
                    h_gx_lo, h_gy_lo, h_nx, h_ny, h_in, h_ed = _rasterize_polygon_box(
                        hole, coord, max(in_track_clear, in_via_clear),
                        clip_bounds=(ux0, uy0, ux1, uy1))
                    if h_in is None:
                        continue
                    h_blk_t = h_in | (h_ed < in_track_clear - GRID_TIE_EPS)
                    h_blk_v = h_in | (h_ed < in_via_clear - GRID_TIE_EPS)
                    h_any = h_blk_t | h_blk_v
                    if h_any.any():
                        hgx, hgy = _box_masked_cells(h_gx_lo, h_gy_lo, h_nx, h_any)
                        sel = ((hgx >= r_gx_lo) & (hgx < r_gx_lo + r_nx)
                               & (hgy >= r_gy_lo) & (hgy < r_gy_lo + r_ny))
                        if sel.any():
                            ridx = ((hgy[sel].astype(np.int64) - r_gy_lo) * r_nx
                                    + (hgx[sel].astype(np.int64) - r_gx_lo))
                            p_allow_t[ridx[h_blk_t[h_any][sel]]] = False
                            p_allow_v[ridx[h_blk_v[h_any][sel]]] = False
                # Map this polygon's raster back into union grid
                rgx, rgy = _box_masked_cells(r_gx_lo, r_gy_lo, r_nx, p_band)
                sel = ((rgx >= u_gx_lo) & (rgx < u_gx_lo + u_nx)
                       & (rgy >= u_gy_lo) & (rgy < u_gy_lo + u_ny))
                if sel.any():
                    uidx = ((rgy[sel].astype(np.int64) - u_gy_lo) * u_nx
                            + (rgx[sel].astype(np.int64) - u_gx_lo))
                    near_or_in[uidx] = True
                    allowed_track[uidx] |= p_allow_t[p_band][sel]
                    allowed_via[uidx] |= p_allow_v[p_band][sel]
            track_mask = near_or_in & (~allowed_track)
            via_mask = near_or_in & (~allowed_via)
            if hasattr(obstacles, 'add_blocked_2d_mask'):
                if block_tracks and track_mask.any():
                    obstacles.add_blocked_2d_mask(
                        track_mask.reshape((u_ny, u_nx)), u_gx_lo, u_gy_lo, layer_idxs, is_via=False)
                if block_vias and via_mask.any():
                    obstacles.add_blocked_2d_mask(
                        via_mask.reshape((u_ny, u_nx)), u_gx_lo, u_gy_lo, None, is_via=True)
            else:
                if block_tracks and track_mask.any():
                    t_gx, t_gy = _box_masked_cells(u_gx_lo, u_gy_lo, u_nx, track_mask)
                    _block_cells_sel(obstacles, t_gx, t_gy, layer_idxs)
                if block_vias and via_mask.any():
                    v_gx, v_gy = _box_masked_cells(u_gx_lo, u_gy_lo, u_nx, via_mask)
                    obstacles.add_blocked_vias_batch(np.column_stack([v_gx, v_gy]))
            continue

        # Fast Rust exact polygon keepout stamper (zero NumPy allocations; exact
        # scanline ray-cast + banded edge distance including holes).
        if hasattr(obstacles, "stamp_keepout_polygon"):
            _op_f = [(float(p[0]), float(p[1])) for p in poly]
            _hl_f = [[(float(p[0]), float(p[1])) for p in h] for h in (ko.get("holes") or []) if len(h) >= 3]
            _kcache = ko.get("_rust_poly_cache")
            if _kcache is None or _kcache[0] != _op_f or _kcache[1] != _hl_f:
                _xs_k = [p[0] for p in _op_f]
                _ys_k = [p[1] for p in _op_f]
                _kcache = (_op_f, _hl_f, min(_xs_k), max(_xs_k), min(_ys_k), max(_ys_k))
                ko["_rust_poly_cache"] = _kcache
            _op_f, _hl_f, _kx0, _kx1, _ky0, _ky1 = _kcache
            if clip is not None:
                _km = max(_ko_track_clear, _ko_via_clear) + coord.grid_step
                if _kx1 + _km < clip[0] or _kx0 - _km > clip[2] or _ky1 + _km < clip[1] or _ky0 - _km > clip[3]:
                    continue
            obstacles.stamp_keepout_polygon(
                _op_f,
                _hl_f,
                float(_ko_track_clear),
                float(_ko_via_clear),
                float(coord.grid_step),
                float(GRID_TIE_EPS),
                list(layer_idxs),
                bool(block_tracks),
                bool(block_vias),
                (float(clip[0]), float(clip[1]), float(clip[2]), float(clip[3])) if clip is not None else None,
            )
            continue

        # Bounding box gets a clearance margin so we also catch cells just outside
        # the polygon whose track/via copper would still intrude past the boundary.
        margin = max(_ko_track_clear, _ko_via_clear) + coord.grid_step
        o_gx_lo, o_gy_lo, o_nx, o_ny, inside, edge_dist = _rasterize_polygon_box(
            poly, coord, margin, clip_bounds=clip)
        if inside is None:
            continue

        # Boundary cells resolve OPEN (GRID_TIE_EPS): a cell centre sitting
        # EXACTLY at the clearance is decided by float rounding otherwise, and
        # since edge_dist is measured in absolute board coordinates the answer
        # varied with the polygon's POSITION (measured: 8 different cell sets
        # for one rectangle at clearance 0.2 on a 0.1 grid).
        track_mask = inside | (edge_dist < _ko_track_clear - GRID_TIE_EPS)
        via_mask = inside | (edge_dist < _ko_via_clear - GRID_TIE_EPS)

        # Holes: the keep-out is the outer polygon MINUS its holes (a ring).
        # Cells deep inside a hole (>= the relevant clearance from the hole
        # edge) are routable; cells in the ring, or in the hole but within
        # clearance of the ring copper, stay blocked (issue #95).
        # #556: evaluated on the HOLE's own raster (scanline inside + banded
        # edge distance, like every other polygon pass) and mapped back into
        # the outer meshgrid arithmetically. The previous dense
        # (_points_inside_polygon + _points_edge_distance over the whole OUTER
        # array) was the last cells-x-edges kernel in the build: a whole-board
        # ring keep-out paid outer_cells x hole_edges PER HOLE. Byte-identical:
        # a cell outside the hole raster has h_inside False (no mask change),
        # and inside it the banded distance is exact below the threshold while
        # values at/above it still satisfy `>= clear` exactly as the true
        # distance would (threshold strictly exceeds both clearances).
        holes = ko.get('holes') or []
        if holes:
            for hole in holes:
                if len(hole) < 3:
                    continue
                h_margin = max(_ko_track_clear, _ko_via_clear)
                h_gx_lo, h_gy_lo, h_nx, h_ny, h_inside, h_edge = _rasterize_polygon_box(
                    hole, coord, h_margin, clip_bounds=clip)
                if h_inside is None:
                    continue
                hgx, hgy = _box_masked_cells(h_gx_lo, h_gy_lo, h_nx, h_inside)
                sel = ((hgx >= o_gx_lo) & (hgx < o_gx_lo + o_nx)
                       & (hgy >= o_gy_lo) & (hgy < o_gy_lo + o_ny))
                if not sel.any():
                    continue
                idx = ((hgy[sel].astype(np.int64) - o_gy_lo) * o_nx
                       + (hgx[sel].astype(np.int64) - o_gx_lo))
                h_sel_edge = h_edge[h_inside][sel]
                # Complement of the blocking test above -- shift by the same
                # epsilon or a ring cell could be both blocked and unblocked.
                track_mask[idx[h_sel_edge >= _ko_track_clear - GRID_TIE_EPS]] = False
                via_mask[idx[h_sel_edge >= _ko_via_clear - GRID_TIE_EPS]] = False

        if block_tracks and track_mask.any():
            t_gx, t_gy = _box_masked_cells(o_gx_lo, o_gy_lo, o_nx, track_mask)
            _block_cells_sel(obstacles, t_gx, t_gy, layer_idxs)
        if block_vias and via_mask.any():
            v_gx, v_gy = _box_masked_cells(o_gx_lo, o_gy_lo, o_nx, via_mask)
            obstacles.add_blocked_vias_batch(np.column_stack([v_gx, v_gy]))


def add_pour_barrier_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                               config: GridRouteConfig,
                               extra_clearance: float = 0.0,
                               obstacle_clearance=None):
    """Block tracks and vias on the pour islands this run must not cut (#1260).

    `config.pour_barriers` (pour_guard.install_pour_barriers) holds the fill
    islands of zone nets outside the run that no routed net has a terminal
    inside. Each is stamped like the copper it is: track cells within half a
    track width plus the clearance of the fill, and via cells within half a
    via plus the clearance, on the island's layer, at the larger of the pair
    clearance and the zone's own clearance (KiCad grades the written fill
    against the zone's clearance). An empty list stamps nothing.

    Not filtered by the map's `nets_to_route`: the zone nets of a run's
    pours are always in it (tap relocation caches them per net), and the
    list already holds only nets the run does not route."""
    barriers = getattr(config, 'pour_barriers', None)
    if not barriers:
        return
    name_to_id = {n.name: nid for nid, n in pcb_data.nets.items()}
    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)
    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    for b in barriers:
        li = layer_map.get(b.get('layer'))
        if li is None:
            continue
        nid = name_to_id.get(b.get('net'))
        pair = (obstacle_clearance(nid)
                if obstacle_clearance is not None and nid is not None
                else config.clearance)
        clear = max(pair, b.get('clearance') or 0.0) + extra_clearance
        track_clear = clear + config.track_width / 2
        via_clear = clear + config.via_size / 2
        margin = max(track_clear, via_clear) + coord.grid_step
        for poly in b.get('polygons') or []:
            gx_lo, gy_lo, nx, _ny, inside, edge_dist = _rasterize_polygon_box(
                poly, coord, margin, clip_bounds=clip)
            if inside is None:
                continue
            # Boundary cells resolve OPEN, as the rule-area stamp does.
            track_mask = inside | (edge_dist < track_clear - GRID_TIE_EPS)
            via_mask = inside | (edge_dist < via_clear - GRID_TIE_EPS)
            if track_mask.any():
                t_gx, t_gy = _box_masked_cells(gx_lo, gy_lo, nx, track_mask)
                _block_cells_sel(obstacles, t_gx, t_gy, [li])
            if not b.get('tracks_only', False) and via_mask.any():
                v_gx, v_gy = _box_masked_cells(gx_lo, gy_lo, nx, via_mask)
                obstacles.add_blocked_vias_batch(np.column_stack([v_gx, v_gy]))


def add_board_edge_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                              config: GridRouteConfig, extra_clearance: float = 0.0,
                              layers: Optional[List[str]] = None,
                              track_width: Optional[float] = None,
                              progress=None):
    """Block tracks and vias near the board edge.

    Supports both rectangular and non-rectangular board outlines. For non-rectangular
    boards (defined by a polygon in board_outline), uses point-in-polygon testing
    to properly block areas outside the board shape.

    Args:
        obstacles: The obstacle map to add to
        pcb_data: PCB data containing board bounds and optional board_outline polygon
        config: Routing configuration
        extra_clearance: Additional clearance to add
        layers: Optional list of layer names (overrides config.layers if provided)
    """
    board_bounds = pcb_data.board_info.board_bounds
    if not board_bounds:
        return

    coord = GridCoord(config.grid_step)
    layer_list = layers if layers is not None else config.layers
    num_layers = len(layer_list)
    min_x, min_y, max_x, max_y = board_bounds

    # Use board_edge_clearance if set, otherwise use track clearance
    edge_clearance = config.board_edge_clearance if config.board_edge_clearance > 0 else config.clearance
    # Add track half-width to clearance (tracks need to stay away from edge).
    # #447: the edge band must use the width the map is STAMPED at -- build_base_obstacles
    # (repair_planes plane connections) stamps every obstacle at
    # min_track_width, wider than config.track_width, and routes the narrowest
    # connection with track_margin=0; a config.track_width band lets that wider copper
    # graze the outline sub-fab (crkbd/dilemma). Callers pass the stamped width here.
    _edge_tw = track_width if track_width is not None else config.track_width
    track_edge_clearance = edge_clearance + _edge_tw / 2 + extra_clearance
    via_edge_clearance = edge_clearance + config.via_size / 2 + extra_clearance

    # Convert to grid coordinates. Use to_grid_dist_safe (ceil) for the via
    # keep-out so grid quantization can't leave a via inside the edge clearance
    # (#170) - mirrors the via-clearance rounding in the obstacle cache.
    track_expand = coord.to_grid_dist(track_edge_clearance)
    via_expand = coord.to_grid_dist_safe(via_edge_clearance)

    # Get grid bounds
    gmin_x, gmin_y = coord.to_grid(min_x, min_y)
    gmax_x, gmax_y = coord.to_grid(max_x, max_y)

    # Check if we have a non-rectangular board outline. Multi-outline boards
    # (#304: split keyboards / panels carry several disjoint outer rings) pass
    # ALL outers so cells inside ANY of them stay routable.
    board_outlines = [o for o in (getattr(pcb_data.board_info, 'board_outlines', None) or [])
                      if len(o) >= 3]
    if not board_outlines:
        board_outline = pcb_data.board_info.board_outline
        if board_outline and len(board_outline) >= 3:
            board_outlines = [board_outline]
    # #441: a pad whose own copper reaches into the edge-clearance band (an edge
    # connector / edge-mounted part -- core1106_cam's U1, whose pads sit 0.05mm
    # from the edge) must stay landable, or every net on it becomes unroutable.
    # Exempt from the TRACK keep-out ONLY the pad's own copper cells, on the pad's
    # OWN layer, that lie ON the board (never a cell past the actual edge). This is
    # self-net-scoped: a foreign net on those cells would short the pad, so it
    # cannot ride the hole, and no edge-parallel corridor is exposed (the reach-
    # exemption disk that let chocofi's row0 hug the edge is gone).
    layer_exempt = _edge_band_pad_layer_exemption(
        pcb_data, coord, edge_clearance, layer_list, board_outlines, board_bounds)

    if board_outlines:
        # Use polygon-based blocking for non-rectangular boards
        _add_polygon_edge_obstacles(obstacles, board_outlines, coord, num_layers,
                                     track_edge_clearance, via_edge_clearance,
                                     gmin_x, gmin_y, gmax_x, gmax_y, track_expand, via_expand,
                                     layer_exempt=layer_exempt, progress=progress)
    else:
        # Use simple rectangular blocking
        _add_rectangular_edge_obstacles(obstacles, coord, num_layers,
                                         gmin_x, gmin_y, gmax_x, gmax_y,
                                         track_expand, via_expand,
                                         layer_exempt=layer_exempt)

    # Block areas inside board cutouts (e.g., connector/switch openings)
    board_cutouts = pcb_data.board_info.board_cutouts
    if board_cutouts:
        for cutout in board_cutouts:
            if len(cutout) >= 3:
                _add_cutout_obstacles(obstacles, cutout, coord, num_layers,
                                      track_edge_clearance, via_edge_clearance)

    # Milled inner contours (#505): Edge.Cuts boundaries that are neither holes
    # nor outer rings -- a pad-containing inner outline reclassified by
    # drop_pad_containing_cutouts. Only a BAND around the boundary is blocked,
    # never the interior: these enclose pads by definition (crkbd's encloses the
    # whole board), so a cutout-style `inside` fill would block everything.
    for contour in (getattr(pcb_data.board_info, 'board_edge_contours', None) or []):
        if len(contour) >= 3:
            _add_edge_contour_obstacles(obstacles, contour, coord, num_layers,
                                        track_edge_clearance, via_edge_clearance)


def _edge_band_pad_layer_exemption(pcb_data, coord: GridCoord, edge_clearance: float,
                                   layer_list, board_outlines, bounds):
    """Per-layer cells of an in-band pad's OWN copper that lie ON the board --
    exempt from the board-edge TRACK keep-out (#441). A pad whose copper reaches
    into the edge-clearance band (an edge connector / edge-mounted part) must stay
    landable, but ONLY the pad's own copper on ITS layer is opened, and never a
    cell past the actual board edge -- so a foreign net cannot ride the hole (it
    would short the pad) and no edge-parallel corridor is exposed. Returns
    ``{layer_idx: set(packed gx<<32 | gy&0xFFFFFFFF)}``; ``{}`` when no pad reaches
    the band (the common edge-honoring board)."""
    min_x, min_y, max_x, max_y = bounds
    layer_index = {name: i for i, name in enumerate(layer_list)}
    step = coord.grid_step
    rings = [np.asarray(o, dtype=np.float64) for o in (board_outlines or []) if len(o) >= 3]
    gmnx, gmny = coord.to_grid(min_x, min_y)
    gmxx, gmxy = coord.to_grid(max_x, max_y)
    exempt: Dict[int, set] = {}
    for fp in pcb_data.footprints.values():
        for pad in fp.pads:
            if getattr(pad, 'pad_type', '') == 'np_thru_hole':
                continue
            px, py = pad.global_x, pad.global_y
            hx, hy = pad.size_x / 2.0, pad.size_y / 2.0
            # Rotation-aware circumradius so 45-degree pads are never missed.
            half = math.hypot(hx, hy)
            _ep_polys = pad_copper_polygons(pad)
            if _ep_polys:
                for _poly in _ep_polys:
                    for _px, _py in _poly:
                        half = max(half, abs(_px - px), abs(_py - py))
            # Reject pads completely outside the board/window bbox (common on
            # rescue local windows where footprints still holds the whole board).
            outer_half = half + step
            if (px + outer_half < min_x or px - outer_half > max_x or
                    py + outer_half < min_y or py - outer_half > max_y):
                continue
            # Coarse pre-filter: only pads whose copper can reach the band matter.
            if not (px - half < min_x + edge_clearance or
                    px + half > max_x - edge_clearance or
                    py - half < min_y + edge_clearance or
                    py + half > max_y - edge_clearance):
                continue
            pad_layers = [layer_index[L] for L in expand_pad_layers(pad.layers, layer_list)
                          if L in layer_index]
            if not pad_layers:
                continue
            if _ep_polys:
                _ep_chunks = []
                for _ep_poly in _ep_polys:
                    _gx0, _gy0, _nx, _ny, _ins, _ed = _rasterize_polygon_box(
                        _ep_poly, coord, 0.0)
                    if _ins is not None:
                        _m = _ins | (_ed <= 1e-9)
                        if _m.any():
                            _gxs, _gys = _box_masked_cells(_gx0, _gy0, _nx, _m)
                            _ep_chunks.append(np.column_stack([_gxs, _gys]))
                cells = (np.concatenate(_ep_chunks) if _ep_chunks
                         else np.empty((0, 2), dtype=np.int32))
            else:
                pgx, pgy = coord.to_grid(pad.global_x, pad.global_y)
                cells = _pad_blocked_cells_cached(
                    pgx, pgy, hx, hy, 0.0, step, 0.0, None,
                    pad.global_x - pgx * step, pad.global_y - pgy * step,
                    getattr(pad, 'rect_rotation', 0.0) or 0.0)
            if len(cells) == 0:
                continue
            gx = cells[:, 0].astype(np.int64)
            gy = cells[:, 1].astype(np.int64)
            # ON-board only: a cell past the actual edge stays hard-blocked.
            if rings:
                onb = None
                px, py = gx * step, gy * step
                for r in rings:
                    ins = _points_inside_polygon(px, py, r[:, 0], r[:, 1],
                                                 np.roll(r[:, 0], -1), np.roll(r[:, 1], -1))
                    onb = ins if onb is None else (onb | ins)
            else:
                onb = (gx >= gmnx) & (gx <= gmxx) & (gy >= gmny) & (gy <= gmxy)
            keys = ((gx[onb] << 32) + (gy[onb] & 0xFFFFFFFF))
            if len(keys) == 0:
                continue
            kset = set(int(k) for k in keys)
            for li in pad_layers:
                exempt.setdefault(li, set()).update(kset)
    return exempt


# #423: max grid cells rasterized at once in the banded board-geometry keep-out
# passes (edge/off-board and cutouts). Bounds the transient numpy temporaries
# (px/py float64 + inside/edge_dist + where-index arrays) to roughly this many
# cells per band instead of the whole board, which on a large sparse board at a
# fine grid was ~2 GB. ~2M cells ≈ a few hundred MB of transient arrays per band;
# the whole bbox is covered in ceil(area/this) bands with byte-identical results.
_EDGE_BAND_CELLS = 2_000_000


def _rasterize_polygon_banded(poly_points, coord: GridCoord, margin: float,
                              clip_bounds=None, band_cells: int = _EDGE_BAND_CELLS):
    """Row-banded generator variant of :func:`_rasterize_polygon` (#423).

    Yields the same ``(gx_flat, gy_flat, inside, edge_dist)`` tuples, but one
    horizontal row-band at a time, so a whole-board-scale polygon never
    materialises tens of millions of cells of numpy temporaries at once. crkbd
    carries a 214x97 mm board-region cutout that rasterized to ~33 M cells
    (~1.2 GB) at grid_step 0.025 -- the dominant build peak after the edge pass.
    Byte-identical: the bands partition the bbox rows so every cell appears in
    exactly one band, with the same per-cell inside/edge_dist as the unbanded
    kernel. Yields nothing for a degenerate polygon or an empty/clipped bbox.
    """
    if len(poly_points) < 3:
        return
    poly = np.array(poly_points, dtype=np.float64)
    x1 = poly[:, 0]
    y1 = poly[:, 1]
    x2 = np.roll(poly[:, 0], -1)
    y2 = np.roll(poly[:, 1], -1)
    cmin_x, cmax_x = poly[:, 0].min() - margin, poly[:, 0].max() + margin
    cmin_y, cmax_y = poly[:, 1].min() - margin, poly[:, 1].max() + margin
    if clip_bounds is not None:
        cmin_x = max(cmin_x, clip_bounds[0]); cmin_y = max(cmin_y, clip_bounds[1])
        cmax_x = min(cmax_x, clip_bounds[2]); cmax_y = min(cmax_y, clip_bounds[3])
        if cmin_x > cmax_x or cmin_y > cmax_y:
            return
    gx_lo, gy_lo = coord.to_grid(cmin_x, cmin_y)
    gx_hi, gy_hi = coord.to_grid(cmax_x, cmax_y)
    gx_range = np.arange(gx_lo, gx_hi + 1, dtype=np.int32)
    nx = int(gx_range.size)
    if nx == 0 or gy_hi < gy_lo:
        return
    rows_per_band = max(1, band_cells // nx)
    px_axis = gx_range.astype(np.float64) * coord.grid_step
    for band_lo in range(gy_lo, gy_hi + 1, rows_per_band):
        band_hi = min(band_lo + rows_per_band - 1, gy_hi)
        gy_range = np.arange(band_lo, band_hi + 1, dtype=np.int32)
        gx_grid, gy_grid = np.meshgrid(gx_range, gy_range)
        gx_flat = gx_grid.ravel()
        gy_flat = gy_grid.ravel()
        # #546: scanline + threshold-banded kernels (see _rasterize_polygon);
        # both consumers threshold edge_dist against clearances < margin.
        py_axis = gy_range.astype(np.float64) * coord.grid_step
        inside = _scanline_inside_rows(px_axis, py_axis, x1, y1, x2, y2).ravel()
        edge_dist = _banded_edge_distance_rows(
            px_axis, py_axis, x1, y1, x2, y2,
            margin + coord.grid_step).ravel()
        yield gx_flat, gy_flat, inside, edge_dist


def _add_cutout_obstacles(obstacles: GridObstacleMap, cutout: List[Tuple[float, float]],
                          coord: GridCoord, num_layers: int,
                          track_edge_clearance: float, via_edge_clearance: float):
    """Block tracks and vias inside a board cutout and within clearance of its edges.

    Cells whose centre is inside the cutout polygon are blocked on all layers; cells
    just outside whose track/via copper would intrude past the edge are blocked too.
    #423: rasterized in row bands so a whole-board-scale cutout polygon does not
    spike memory (byte-identical to the unbanded stamp).
    """
    margin = max(track_edge_clearance, via_edge_clearance) + coord.grid_step
    for gx_flat, gy_flat, inside, edge_dist in _rasterize_polygon_banded(cutout, coord, margin):
        ring_track = (~inside) & (edge_dist < track_edge_clearance - GRID_TIE_EPS)
        ring_via = (~inside) & (edge_dist < via_edge_clearance - GRID_TIE_EPS)
        # #422: cutouts are permanent board geometry -> static keep-out bitmap.
        _block_cells_on_layers(obstacles, gx_flat, gy_flat,
                               inside | ring_track, range(num_layers), static=True)
        via_mask = inside | ring_via
        if via_mask.any():
            obstacles.add_static_blocked_vias_batch(
                np.column_stack([gx_flat[via_mask], gy_flat[via_mask]]))


def _add_edge_contour_obstacles(obstacles: GridObstacleMap, contour: List[Tuple[float, float]],
                                coord: GridCoord, num_layers: int,
                                track_edge_clearance: float, via_edge_clearance: float):
    """Block a clearance BAND on both sides of a milled inner contour (#505).

    Unlike :func:`_add_cutout_obstacles` this never blocks the polygon interior.
    These contours are pad-containing by construction -- that is exactly why
    drop_pad_containing_cutouts refused to treat them as holes -- so filling the
    inside would blank the board (crkbd's contour encloses all 870+ pads). What
    the geometry does demand is edge clearance: KiCad mills along the line and
    grades copper against it, so a track may not come within the edge clearance
    from EITHER side. `_points_edge_distance` is unsigned, so one distance test
    covers both sides.
    """
    margin = max(track_edge_clearance, via_edge_clearance) + coord.grid_step
    for gx_flat, gy_flat, _inside, edge_dist in _rasterize_polygon_banded(
            contour, coord, margin):
        band_track = edge_dist < track_edge_clearance - GRID_TIE_EPS
        band_via = edge_dist < via_edge_clearance - GRID_TIE_EPS
        # #422: board geometry is permanent -> static keep-out bitmap.
        _block_cells_on_layers(obstacles, gx_flat, gy_flat, band_track,
                               range(num_layers), static=True)
        if band_via.any():
            obstacles.add_static_blocked_vias_batch(
                np.column_stack([gx_flat[band_via], gy_flat[band_via]]))


def _add_rectangular_edge_obstacles(obstacles: GridObstacleMap, coord: GridCoord, num_layers: int,
                                     gmin_x: int, gmin_y: int, gmax_x: int, gmax_y: int,
                                     track_expand: int, via_expand: int, layer_exempt=None):
    """Add obstacles for simple rectangular board outline.

    The via keep-out band (via_expand) reaches FURTHER inboard than the track
    band (track_expand) because a via is wider than a track. Each edge sweep must
    therefore cover max(track_expand, via_expand) cells in from the edge and block
    track layers / vias per-cell: sweeping only track_expand (the old behaviour)
    never visited the inner via-only band, so route.py dropped vias up to
    (via_expand - track_expand) cells past the via keep-out, intruding into the
    board-edge clearance (#170). The track keep-out and the parallel corner
    handoff to the left/right sweeps are unchanged. ``layer_exempt`` (#441) keeps
    an in-band pad's own copper cells landable on its own layer.
    """
    _le = layer_exempt or {}
    edge_expand = max(track_expand, via_expand)
    grid_margin = edge_expand + 5

    # Sweep item 8 (#625 follow-up): the four edge sweeps called
    # add_static_blocked_cell/add_static_blocked_via once PER CELL per layer
    # (~300k+ FFI calls per build on a bbox-outline board). The bands are
    # rectangles, so each sweep is one meshgrid + the same per-axis masks,
    # exempt keys filtered with packed-int np.isin (the exact key packing the
    # scalar used, including the & 0xFFFFFFFF wrap), and two _batch calls.
    # The static bitmaps are idempotent sets, so equal cell sets = equal
    # state, regardless of add order.
    _real_rect_obs = obstacles._real if isinstance(obstacles, _ReplayStampProxy) else obstacles
    if type(_real_rect_obs) is GridObstacleMap and hasattr(_real_rect_obs, 'stamp_rect_edge_band'):
        obstacles.stamp_rect_edge_band(
            int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
            int(track_expand), int(via_expand), int(edge_expand),
            _le if _le else None,
        )
        return
    _le_packed = {li: np.sort(np.fromiter(s, dtype=np.int64, count=len(s)))
                  for li, s in _le.items() if s}

    def _sweep(gx_lo, gx_hi, gy_lo, gy_hi, track_mask_fn, via_mask_fn, by_x):
        xs = np.arange(gx_lo, gx_hi + 1, dtype=np.int64)
        ys = np.arange(gy_lo, gy_hi + 1, dtype=np.int64)
        if not len(xs) or not len(ys):
            return
        axis = xs if by_x else ys
        tmask = track_mask_fn(axis)
        vmask = via_mask_fn(axis)
        GX, GY = np.meshgrid(xs, ys, indexing='ij')
        gxf, gyf = GX.ravel(), GY.ravel()
        cell_t = np.repeat(tmask, len(ys)) if by_x else np.tile(tmask, len(xs))
        cell_v = np.repeat(vmask, len(ys)) if by_x else np.tile(vmask, len(xs))
        if cell_t.any():
            tx, ty = gxf[cell_t], gyf[cell_t]
            keys = (tx << 32) + (ty & 0xFFFFFFFF)
            for layer_idx in range(num_layers):
                ex = _le_packed.get(layer_idx)
                keep = ~np.isin(keys, ex) if ex is not None else slice(None)
                kx, ky = tx[keep], ty[keep]
                if len(kx):
                    obstacles.add_static_blocked_cells_batch(np.column_stack(
                        [kx, ky, np.full(len(kx), layer_idx, dtype=np.int64)]
                    ).astype(np.int32))
        if cell_v.any():
            obstacles.add_static_blocked_vias_batch(np.column_stack(
                [gxf[cell_v], gyf[cell_v]]).astype(np.int32))

    # Left edge (full height, so it also covers the via band at both left
    # corners); right edge (full height); top/bottom middle spans.
    _sweep(gmin_x - grid_margin, gmin_x + edge_expand,
           gmin_y - grid_margin, gmax_y + grid_margin,
           lambda gx: gx <= gmin_x + track_expand,
           lambda gx: gx < gmin_x + via_expand, True)
    _sweep(gmax_x - edge_expand, gmax_x + grid_margin,
           gmin_y - grid_margin, gmax_y + grid_margin,
           lambda gx: gx >= gmax_x - track_expand,
           lambda gx: gx > gmax_x - via_expand, True)
    _sweep(gmin_x + track_expand + 1, gmax_x - track_expand - 1,
           gmin_y - grid_margin, gmin_y + edge_expand,
           lambda gy: gy <= gmin_y + track_expand,
           lambda gy: gy < gmin_y + via_expand, False)
    _sweep(gmin_x + track_expand + 1, gmax_x - track_expand - 1,
           gmax_y - edge_expand, gmax_y + grid_margin,
           lambda gy: gy >= gmax_y - track_expand,
           lambda gy: gy > gmax_y - via_expand, False)


def _add_polygon_edge_obstacles(obstacles: GridObstacleMap, polygons,
                                 coord: GridCoord, num_layers: int,
                                 track_edge_clearance: float, via_edge_clearance: float,
                                 gmin_x: int, gmin_y: int, gmax_x: int, gmax_y: int,
                                 track_expand: int, via_expand: int, layer_exempt=None,
                                 progress=None):
    """Add obstacles for non-rectangular board outline using polygon testing.

    ``polygons`` is one outer ring or a LIST of outer rings (#304): a cell is
    on-board if inside ANY ring, and the edge distance is the minimum over all
    rings. For each grid cell in the bounding box area, checks if it's outside
    the board or too close to an edge (within clearance distance). Uses numpy
    vectorization for all geometry computations.
    """
    if polygons and isinstance(polygons[0], tuple):
        polygons = [polygons]
    _real_poly_obs = obstacles._real if isinstance(obstacles, _ReplayStampProxy) else obstacles
    _poly_nx_est = (int(gmax_x) - int(gmin_x)) + 2 * (max(int(track_expand), int(via_expand)) + 5) + 1
    if (type(_real_poly_obs) is GridObstacleMap
            and hasattr(_real_poly_obs, 'stamp_polygon_edge_band')
            and _poly_nx_est <= 2_000_000):
        rings_f = [[(float(pt[0]), float(pt[1])) for pt in poly] for poly in polygons]
        obstacles.stamp_polygon_edge_band(
            rings_f, float(coord.grid_step),
            float(track_edge_clearance), float(via_edge_clearance),
            int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
            int(track_expand), int(via_expand),
            layer_exempt if layer_exempt else None,
        )
        return
    grid_margin = max(track_expand, via_expand) + 5

    gx_lo = gmin_x - grid_margin
    gx_hi = gmax_x + grid_margin
    gy_lo = gmin_y - grid_margin
    gy_hi = gmax_y + grid_margin
    gx_range = np.arange(gx_lo, gx_hi + 1, dtype=np.int32)
    nx = int(gx_range.size)
    if nx == 0 or gy_hi < gy_lo:
        return

    # Per-ring edge arrays (computed once). on-board = inside ANY ring; edge
    # distance is the min over all rings' edges concatenated.
    ring_edges = []
    for polygon in polygons:
        poly_arr = np.array(polygon, dtype=np.float64)
        ring_edges.append((poly_arr[:, 0], poly_arr[:, 1],
                           np.roll(poly_arr[:, 0], -1), np.roll(poly_arr[:, 1], -1)))
    x1, y1, x2, y2 = (np.concatenate([e[i] for e in ring_edges]) for i in range(4))

    # #423: process the bounding box in horizontal ROW BANDS instead of one
    # whole-board array. On a large sparse board (split keyboard) the off-board
    # keep-out spans nearly the whole bbox, so the full-board (px, py, inside,
    # where-index) temporaries were ~2 GB of numpy at grid_step 0.025 -- the
    # dominant peak of the entire route (build_base_obstacle_map alone hit
    # ~1.8 GB). Banding bounds the transient set to ~_EDGE_BAND_CELLS cells and
    # is byte-identical: each cell falls in exactly one band and is stamped with
    # the same rule (outside -> all layers + via; inside within clearance ->
    # track/via), just in row-band order.
    rows_per_band = max(1, _EDGE_BAND_CELLS // nx)
    px_axis = gx_range.astype(np.float64) * coord.grid_step
    # #546: threshold for the banded distance kernel -- strictly above both
    # consumer clearances so their `<` comparisons are exact.
    _dist_thr = max(track_edge_clearance, via_edge_clearance) + coord.grid_step
    # #556: per-band progress (the edge pass is the long pole on complex
    # outlines; the band index gives the GUI a real percentage).
    _n_bands = (gy_hi - gy_lo) // rows_per_band + 1 if gy_hi >= gy_lo else 0
    for _band_i, band_lo in enumerate(range(gy_lo, gy_hi + 1, rows_per_band)):
        if progress is not None:
            progress("board edge", _band_i, _n_bands)
        band_hi = min(band_lo + rows_per_band - 1, gy_hi)
        gy_range = np.arange(band_lo, band_hi + 1, dtype=np.int32)
        gx_grid, gy_grid = np.meshgrid(gx_range, gy_range)  # (nband, nx)
        gx_flat = gx_grid.ravel()
        gy_flat = gy_grid.ravel()
        py_axis = gy_range.astype(np.float64) * coord.grid_step

        inside = None
        for (rx1, ry1, rx2, ry2) in ring_edges:
            ins = _scanline_inside_rows(px_axis, py_axis,
                                        rx1, ry1, rx2, ry2).ravel()
            inside = ins if inside is None else (inside | ins)

        outside_idx = np.where(~inside)[0]
        inside_idx = np.where(inside)[0]

        # Block all outside (off-board) points (all layers + vias). #422: board
        # geometry is PERMANENT, so stamp it into the static keep-out bitmap
        # (1 bit/cell). (A band-only variant that skips the deep off-board was
        # measured net-negative -- computing each cell's edge distance to decide
        # band membership cost more than the stamping it saved, and it perturbed
        # a few routes -- so the full off-board fill is kept.)
        if outside_idx.size > 0:
            out_cells = np.column_stack([gx_flat[outside_idx], gy_flat[outside_idx]])
            for layer_idx in range(num_layers):
                layer_col = np.full((out_cells.shape[0], 1), layer_idx, dtype=np.int32)
                obstacles.add_static_blocked_cells_batch(np.hstack([out_cells, layer_col]))
            obstacles.add_static_blocked_vias_batch(out_cells)

        # Compute edge distances for inside points (#546: banded kernel --
        # exact below _dist_thr, which caps both consumer clearances)
        if inside_idx.size > 0:
            min_dist = _banded_edge_distance_rows(
                px_axis, py_axis, x1, y1, x2, y2,
                _dist_thr).ravel()[inside_idx]
            in_gx = gx_flat[inside_idx]
            in_gy = gy_flat[inside_idx]

            # Block tracks if too close to edge
            track_mask = min_dist < track_edge_clearance
            if np.any(track_mask):
                track_gx = in_gx[track_mask]
                track_gy = in_gy[track_mask]
                track_cells = np.column_stack([track_gx, track_gy])
                # #441: keys for per-layer pad-own-copper exemption (see
                # _edge_band_pad_layer_exemption). Only layers with an exempt set
                # pay the filter; every other layer stamps the full band.
                _le = layer_exempt or {}
                track_keys = ((track_gx.astype(np.int64) << 32)
                              + (track_gy.astype(np.int64) & 0xFFFFFFFF)) if _le else None
                for layer_idx in range(num_layers):
                    ex = _le.get(layer_idx)
                    if ex:
                        keep = ~np.isin(track_keys, np.fromiter(ex, dtype=np.int64, count=len(ex)))
                        cells_L = track_cells[keep]
                    else:
                        cells_L = track_cells
                    if cells_L.shape[0] == 0:
                        continue
                    layer_col = np.full((cells_L.shape[0], 1), layer_idx, dtype=np.int32)
                    obstacles.add_static_blocked_cells_batch(np.hstack([cells_L, layer_col]))

            # Block vias if too close to edge
            via_mask = min_dist < via_edge_clearance
            if np.any(via_mask):
                via_gx = in_gx[via_mask]
                via_gy = in_gy[via_mask]
                obstacles.add_static_blocked_vias_batch(np.column_stack([via_gx, via_gy]))


def block_via_cells_near_drills(obstacles: GridObstacleMap,
                                 drill_holes, via_drill: float,
                                 hole_to_hole_clearance: float, grid_step: float):
    """Block via-placement cells within the hole-to-hole drill minimum of each
    drill hole.

    A via placed on the grid sits at its cell's real center; block the cell when
    that center is within the required center-to-center distance of the REAL
    drill center, tested in mm -- NOT as a floored/quantized integer-cell disk.
    Flooring the radius (or centering the disk on the quantized drill cell) lets
    a via land a sub-cell inside the hole-to-hole minimum (issue #70 / #125:
    PAD-DRILL-VIA-DRILL at the default 0.1mm grid). Being exact in mm avoids both
    the under-block (a real fab violation) and the over-block (lost routability).

    Shared by the signal router (add_drill_hole_obstacles) and route_planes
    (_add_drill_hole_via_obstacles) so both enforce the keepout identically.

    Args:
        obstacles: the obstacle map to add via-blocks to
        drill_holes: iterable of (x_mm, y_mm, drill_diameter_mm)
        via_drill: drill diameter of the via being placed (mm)
        hole_to_hole_clearance: minimum drill edge-to-edge clearance (mm)
        grid_step: grid resolution (mm)
    """
    if hole_to_hole_clearance <= 0:
        return
    if (_rust_drill_via_spans is not None
            and hasattr(obstacles, 'add_blocked_via_spans_batch')):
        holes_list = list(drill_holes)
        if not holes_list:
            return
        spans = _rust_drill_via_spans(
            holes_list, float(via_drill), float(hole_to_hole_clearance),
            float(grid_step), float(GRID_TIE_EPS))
        if len(spans):
            obstacles.add_blocked_via_spans_batch(spans)
        return
    coord = GridCoord(grid_step)
    chunks = []
    for hx, hy, drill_dia in drill_holes:
        # Required center-to-center distance = drill/2 + via_drill/2 + clearance.
        required_dist = drill_dia / 2.0 + via_drill / 2.0 + hole_to_hole_clearance
        # Boundary cells resolve OPEN (GRID_TIE_EPS): required_dist is often an
        # exact multiple of grid_step (drill 0.4 + via 0.2 + clearance 0.3 = 0.6
        # = 6 x a 0.1 grid), which put cell centres exactly on the disc edge and
        # made the blocked set depend on the hole's board position (measured: 8
        # different sets for one hole).
        req_sq = (required_dist - GRID_TIE_EPS) ** 2
        gx, gy = coord.to_grid(hx, hy)
        expand = coord.to_grid_dist_safe(required_dist) + 1  # ceil + 1-cell bbox margin
        # #546: vectorized disc (was a Python double loop per drill). Same
        # cell-center-in-mm test, same per-drill cell multiset.
        exs = np.arange(gx - expand, gx + expand + 1, dtype=np.int64)
        eys = np.arange(gy - expand, gy + expand + 1, dtype=np.int64)
        dx = exs.astype(np.float64) * grid_step - hx
        dy = eys.astype(np.float64) * grid_step - hy
        mask = (dx * dx)[:, np.newaxis] + (dy * dy)[np.newaxis, :] < req_sq
        ii, jj = np.nonzero(mask)
        if ii.size:
            chunks.append(np.column_stack([exs[ii], eys[jj]]).astype(np.int32))
    if chunks:
        obstacles.add_blocked_vias_batch(np.vstack(chunks))


def _pad_has_copper(pad) -> bool:
    """True if the pad has copper on any layer (so its track clearance is enforced
    by the copper-pad obstacle). NPTH mounting holes return False -- they need the
    separate drill track keep-out (issue #233). Most list only *.Mask/*.Paste, but
    some libraries write *.Cu on an np_thru_hole pad (hole keep-out), so trust the
    pad type first: an NPTH pad never carries a copper ring (issue #260)."""
    if getattr(pad, 'pad_type', '') == 'np_thru_hole':
        return False
    return any(l == '*.Cu' or l.endswith('.Cu') for l in pad.layers)


def block_track_cells_near_drills(obstacles: GridObstacleMap, drill_holes,
                                  track_width: float, clearance: float,
                                  grid_step: float, layer_idxs):
    """Block TRACK cells on each layer in ``layer_idxs`` within
    ``drill/2 + track/2 + clearance`` of every drill hole, so a routed track
    cannot cross an NPTH mounting hole or a foreign PTH barrel (issue #233).

    NPTH mounting holes parse as ``drill>0`` with only a ``*.Mask`` layer, so the
    copper-pad blocker (_add_pad_obstacle / the plane pad loop) stamps NO cell for
    them and nothing else stops a track running straight over the hole -- a real
    fab short, which the drill removes. This mirrors block_via_cells_near_drills
    (exact mm-distance disc, not a floored integer disk -- issue #70/#125) but
    stamps track cells on copper layers and uses the copper-to-hole ``clearance``
    rather than the hole-to-hole drill minimum. A drill goes through every layer,
    so the multi-layer signal map passes all copper layer indices; the single-layer
    plane map passes just its own.
    """
    if clearance < 0 or not layer_idxs:
        return
    coord = GridCoord(grid_step)
    chunks = []
    for hx, hy, drill_dia in drill_holes:
        # A track centerline must stay this far from the real drill centre.
        required_dist = drill_dia / 2.0 + track_width / 2.0 + clearance
        req_sq = (required_dist - GRID_TIE_EPS) ** 2   # tie -> OPEN, see above
        gx, gy = coord.to_grid(hx, hy)
        expand = coord.to_grid_dist_safe(required_dist) + 1  # ceil + 1-cell bbox margin
        # #546: vectorized disc (was a Python double loop per drill). Same
        # cell-center-in-mm test, same per-drill cell multiset.
        exs = np.arange(gx - expand, gx + expand + 1, dtype=np.int64)
        eys = np.arange(gy - expand, gy + expand + 1, dtype=np.int64)
        dx = exs.astype(np.float64) * grid_step - hx
        dy = eys.astype(np.float64) * grid_step - hy
        mask = (dx * dx)[:, np.newaxis] + (dy * dy)[np.newaxis, :] < req_sq
        ii, jj = np.nonzero(mask)
        if ii.size:
            chunks.append(np.column_stack([exs[ii], eys[jj]]).astype(np.int32))
    if not chunks:
        return
    arr = np.vstack(chunks)
    for li in layer_idxs:
        layer_col = np.full((arr.shape[0], 1), li, dtype=np.int32)
        obstacles.add_blocked_cells_batch(np.hstack([arr, layer_col]))


def override_pad_hole_track_cells(pcb_data: PCBData, track_width: float,
                                  base_clearance: float, grid_step: float,
                                  extra_clearance: float = 0.0,
                                  include_plated: bool = True) -> np.ndarray:
    """Grid cells a routed TRACK must stay out of around the drill holes of
    pads carrying a per-pad clearance OVERRIDE (``pad.local_clearance``) --
    the #326 residual hole_clearance class (ghoul).

    KiCad's hole-clearance rule is NET-INDEPENDENT and honors the pad's
    clearance override, so copper of ANY net -- including the pad's own --
    must stay ``local_clearance`` off the hole wall unless it actually lands
    on (connects to) the pad's copper. Two classes need cells beyond the
    normal keep-outs:

    * NPTH pads (no copper): the standard NPTH keep-out enforces only the
      fab floor (NPTH_TO_TRACK_CLEARANCE, 0.20); an override above that
      (ghoul's zero-ring switch holes carry 0.3) widens the required disc.
    * PTH pads (``include_plated``): own-net pads are skipped by the
      copper-pad blockers entirely (exclude_net_id), so nothing keeps a
      same-net track off the hole of a zero-annular-ring pad. Stamp the
      override radius, but leave cells whose center lies inside the pad
      copper (bounding-disc approximation, ``max(size)/2``) free so a
      direct landing on the pad stays routable -- KiCad exempts copper
      that touches the pad.

    Pads without an override (or whose override is already covered by the
    existing keep-outs) contribute nothing, so behavior for normal pads is
    unchanged. Returns an (N, 2) int32 array of (gx, gy) cells; callers
    stamp them on every routing layer -- a drill goes through the board.
    """
    coord = GridCoord(grid_step)
    npth_floor = max(base_clearance, defaults.NPTH_TO_TRACK_CLEARANCE)
    cells = []
    for pads in pcb_data.pads_by_net.values():
        for pad in pads:
            if pad.drill <= 0:
                continue
            lc = getattr(pad, 'local_clearance', 0.0) or 0.0
            has_copper = _pad_has_copper(pad)
            # Below this, the existing keep-outs (NPTH floor stamp / the
            # copper-pad blocker, whose disc always reaches past the hole
            # since size >= drill) already cover the requirement.
            already_covered = base_clearance if has_copper else npth_floor
            if lc <= already_covered:
                continue
            if has_copper and not include_plated:
                continue
            exempt_r_sq = None
            if has_copper:
                exempt_r = max(pad.size_x, pad.size_y) / 2.0
                # Note the SIGN: this radius exempts cells from being blocked,
                # so resolving its boundary tie OPEN means growing it, not
                # shrinking it like every other epsilon here. Both edges of this
                # predicate therefore move the same way -- toward fewer blocked
                # cells -- which is what "tie -> OPEN" means for the outcome.
                exempt_r_sq = (exempt_r + GRID_TIE_EPS) ** 2
            for hx, hy, drill_dia in pad_drill_circles(pad):
                required = drill_dia / 2.0 + track_width / 2.0 + lc + extra_clearance
                req_sq = (required - GRID_TIE_EPS) ** 2   # tie -> OPEN, see above
                gx, gy = coord.to_grid(hx, hy)
                expand = coord.to_grid_dist_safe(required) + 1
                for ex in range(-expand, expand + 1):
                    cx = (gx + ex) * grid_step
                    for ey in range(-expand, expand + 1):
                        cy = (gy + ey) * grid_step
                        if (cx - hx) ** 2 + (cy - hy) ** 2 >= req_sq:
                            continue
                        if exempt_r_sq is not None and \
                           (cx - pad.global_x) ** 2 + (cy - pad.global_y) ** 2 < exempt_r_sq:
                            continue
                        cells.append((gx + ex, gy + ey))
    if not cells:
        return np.zeros((0, 2), dtype=np.int32)
    return np.array(cells, dtype=np.int32)


def block_track_cells_near_override_pad_holes(obstacles: GridObstacleMap,
                                              pcb_data: PCBData, track_width: float,
                                              base_clearance: float, grid_step: float,
                                              layer_idxs, extra_clearance: float = 0.0,
                                              include_plated: bool = True):
    """Stamp override_pad_hole_track_cells on each layer in ``layer_idxs``."""
    arr = override_pad_hole_track_cells(pcb_data, track_width, base_clearance,
                                        grid_step, extra_clearance, include_plated)
    if arr.shape[0] == 0 or not layer_idxs:
        return
    for li in layer_idxs:
        layer_col = np.full((arr.shape[0], 1), li, dtype=np.int32)
        obstacles.add_blocked_cells_batch(np.hstack([arr, layer_col]))


_HOLE_CLR_CACHE = {}          # board path -> (project stamp, (rule, origin))
_HOLE_CLR_ANNOUNCED = set()   # (board path, floor) pairs already printed
_HOLE_CLR_ORIGIN = set()      # paths whose CURRENT floor came from
                              # fab_floor_origin, i.e. a later step's writeback
                              # had relaxed the rule below what the board declared


def _project_stamp(path: str):
    """What identifies the CONTENT of ``path``'s sibling ``.kicad_pro`` and of
    the board file without reading them: an ``(mtime_ns, size, inode)`` per
    file, or None when neither exists.

    The hole-clearance cache is keyed on this, not on the path alone. A path
    key served the FIRST value for the life of the process, and the GUI plugin
    is one process for a whole KiCad session: a user who saved a new Board
    Setup min hole clearance kept routing at the old one. The inode is in the
    stamp because every writer here replaces the project atomically
    (tmp + ``os.replace``), which gives the file a new inode even when the
    write lands in the same mtime tick at the same size.
    """
    out = []
    # The project, and the board file: the origin record may live on the
    # board itself (tool_records), where a GUI session's survives KiCad's save.
    # Not a sibling-copy list (copy_board.SIBLING_EXTS): exactly these two.
    stem = os.path.splitext(path)[0]
    for stamped in (stem + '.kicad_pro', stem + '.kicad_pcb'):
        try:
            st = os.stat(stamped)
            out.append((st.st_mtime_ns, getattr(st, 'st_ctime_ns', 0), st.st_size, st.st_ino, st.st_dev))
        except (OSError, ValueError, TypeError):
            out.append(None)
    return tuple(out) if any(out) else None


def _file_hole_floor(path: str, pcb_data=None):
    """``(rule, origin)`` the board's sibling project declares, in mm.

    ``rule`` is ``design_settings.rules.min_hole_clearance`` exactly as
    :func:`list_nets.board_constraint` reads it -- None when the project does
    not declare the key, a float (possibly 0.0) when it does -- and ``origin``
    is ``kicad_routing_tools.fab_floor_origin.min_hole_clearance``
    (:func:`fix_kicad_drc_settings.declared_fab_floor`, None when absent).

    Cached per path and re-read whenever the project's stamp changes. The read
    itself is not cheap enough to repeat: ``read_design_rules`` reads the whole
    ``.kicad_pcb`` to count its copper layers, measured 0.07-3.4 ms per call on
    the tracked boards (2.3 MB kit-dev-coldfire), and while a route step asks
    a handful of times, ``plane_region_connector.npth_floor_ok`` asks once per
    plane seed point. The stamp costs about 1 us.
    """
    # Codex P41-H1: consume pinned invocation snapshot before touching disk or
    # shared path cache so concurrent/mid-run .kicad_pro edits cannot mix rules!
    if path or pcb_data is not None:
        try:
            from kicad_dru import (
                get_pinned_project_snapshot as _om_pin,
                get_pinned_pcb_records as _om_pin_rec,
            )
            _ps = _om_pin(pcb_data=pcb_data, path=path)
            _pr = _om_pin_rec(pcb_data=pcb_data, path=path)
            if _ps is not None or (isinstance(_pr, dict) and _pr.get('pinned')):
                _eff_p_om = (
                    path
                    or (str(_ps.get('dst_path_abs') or _ps.get('pcb_source_abs') or '') if isinstance(_ps, dict) else '')
                    or (str(_pr.get('dst_path_abs') or _pr.get('pcb_source_abs') or '') if isinstance(_pr, dict) else '')
                )
                if _ps is not None:
                    _br = (_ps.get('board_rules') or {}).get('min_hole_clearance')
                    _rule_v = float(_br) if _br is not None else None
                elif _eff_p_om:
                    try:
                        from list_nets import board_constraint
                        _rule_v = board_constraint(_eff_p_om, 'min_hole_clearance')
                    except Exception:
                        _rule_v = None
                else:
                    _rule_v = None
                try:
                    import tool_records as _tr_om_ff
                    _ns_ff = _tr_om_ff.resolve_authoritative_namespace(
                        pcb_data=pcb_data, pcb_path=_eff_p_om, pro_snap=_ps,
                    )
                    _orig_v = _tr_om_ff.parse_positive_finite(
                        ((_ns_ff.get('fab_floor_origin') or {}).get('min_hole_clearance'))
                        if isinstance(_ns_ff, dict) else None
                    )
                except Exception:
                    _orig_v = None
                return (_rule_v, _orig_v)
        except Exception:
            pass
    if not path:
        return (None, None)
    stamp = _project_stamp(path)
    hit = _HOLE_CLR_CACHE.get(path)
    if hit is not None and hit[0] == stamp:
        return hit[1]
    try:
        from list_nets import board_constraint
        from fix_kicad_drc_settings import declared_fab_floor
        rec = (board_constraint(path, 'min_hole_clearance'),
               declared_fab_floor(path, 'min_hole_clearance'))
    except Exception:                                           # noqa: BLE001
        rec = (None, None)
    _HOLE_CLR_CACHE[path] = (stamp, rec)
    return rec


def _live_hole_rule(pcb_data):
    """The ``min_hole_clearance`` (mm) the LIVE board declares, when
    ``pcb_data`` was built from a pcbnew board (``build_pcb_data_from_board``)
    and the board declares one; else None, which leaves the file to decide.

    Read through ``PCBData.live_rules_provider`` -- the #1187 channel, asked
    NOW rather than captured at build, because mid-plan the floors the GUI's
    writers lowered live only in pcbnew's memory and a PCBData built before a
    step is still in use after it. The provider answers only DECLARED rules
    (``fix_kicad_drc_settings.live_declared_rules``): pcbnew holds a project-
    less board at a factory 0.25 that its file does not declare, and that
    stand-in is not a floor."""
    provider = getattr(pcb_data, 'live_rules_provider', None)
    if not callable(provider):
        return None
    try:
        live = provider()
    except Exception:                                           # noqa: BLE001
        return None
    v = (live or {}).get('min_hole_clearance')
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return None
    return float(v)


def declared_hole_clearance(pcb_data: PCBData, pcb_file: str = None):
    """``(floor_mm, source)``: the copper-to-HOLE floor this board declares.

    The computation behind :func:`resolve_hole_clearance` -- no explicit
    config override, no announcement -- shared with ``compare_pcb_data``, which
    checks that a board built from pcbnew and the same board parsed from its
    file declare the same floor. ``source`` is ``'fab_floor_origin'``,
    ``'live board'``, ``'project'`` or ``''`` (declares nothing, floor 0.0).

    THE FILE (every CLI, and any PCBData parsed from disk): the sibling
    project's ``rules.min_hole_clearance`` when positive, raised to its
    ``fab_floor_origin`` when that is larger -- exactly what this read before
    the live branch existed.

    THE LIVE BOARD (a PCBData from ``build_pcb_data_from_board``): the rule is
    pcbnew's in-memory ``m_HoleClearance`` when the live board DECLARES it
    (``fix_kicad_drc_settings.live_declared_rules``), so a Board Setup edit
    counts before it is saved and a board with no file at all (#1238) is
    still priced. pcbnew holds every project-less board -- 19 of the 22
    tracked boards -- at a factory 0.25 its file does not declare; pricing
    that would hold the GUI's tracks 0.25 off every NPTH wall and switch on
    the #1038 via keep-out, where the CLI, which reads no rule from the same
    file, holds tracks at the 0.20 fab floor (or the routing clearance, when
    larger) and lays no via keep-out. A board that declares no rule live
    reads the file, which then declares none either. The origin is the
    file's either way: it is a record in the project, which pcbnew's design
    settings do not carry.
    """
    path = pcb_file or getattr(pcb_data, 'source_path', "") or ""
    rule, origin = _file_hole_floor(path, pcb_data=pcb_data) if (path or pcb_data is not None) else (None, None)
    # A live board's records are its own (what the session wrote, saved or
    # not, and on a board with no file): prefer invocation-pinned immutable
    # live_records_snapshot when active (Codex P66-M3), else live_records_provider.
    _rec_ns = None
    _used_pin_rec = False
    try:
        from kicad_dru import get_pinned_pcb_records as _om_pin_rec
        _prec_om = _om_pin_rec(pcb_data=pcb_data, path=path)
        if isinstance(_prec_om, dict) and _prec_om.get('pinned'):
            if _prec_om.get('has_live_records_snapshot') and isinstance(_prec_om.get('live_records_snapshot'), dict):
                _rec_ns = _prec_om['live_records_snapshot']
                _used_pin_rec = True
            elif callable(getattr(pcb_data, 'live_records_provider', None)):
                # Provider was evaluated once at pin entry and returned non-dict/None
                _used_pin_rec = True
    except Exception:
        pass
    if not _used_pin_rec:
        _records = getattr(pcb_data, 'live_records_provider', None)
        if callable(_records):
            try:
                _lv_om = _records()
                if isinstance(_lv_om, dict):
                    _rec_ns = _lv_om
            except Exception:                                   # noqa: BLE001
                pass
    if isinstance(_rec_ns, dict):
        try:
            import tool_records as _tr_om_pf
            _o = ((_rec_ns.get('fab_floor_origin') or {}).get('min_hole_clearance'))
            origin = _tr_om_pf.parse_positive_finite(_o)
        except Exception:                                       # noqa: BLE001
            pass
    live = _live_hole_rule(pcb_data)
    if live is not None:
        v, src = (live, 'live board') if live > 0 else (0.0, '')
    else:
        v = float(rule) if rule and rule > 0 else 0.0
        src = 'project' if v > 0 else ''
    if origin and origin > v:
        v, src = float(origin), 'fab_floor_origin'
    return v, src


def resolve_hole_clearance(pcb_data: PCBData, config,
                           pcb_file: str = None) -> float:
    """The copper-to-HOLE floor this board declares, in mm (0.0 = none).

    Resolved ENGINE-SIDE off ``PCBData.source_path`` (the #498 mechanism built
    for exactly this), so both fronts inherit it with no wiring. An explicit
    ``config.hole_clearance`` wins and stops the read.

    ``pcb_file`` overrides the parsed ``source_path`` when a caller holds the
    authoritative path -- the #498 rule the rest of the toolchain follows,
    "the CALLER's path when it has one, else ``PCBData.source_path``". Added
    for #761: a board staged into a temp dir and parsed from there carries a
    ``source_path`` that is not the board the caller means, and
    ``grade_pad_legality``/``QuenchState`` already thread ``pcb_file`` to
    ``PadClearanceModel.for_board`` for exactly that reason. Default ``None``
    keeps every existing caller bit-identical.

    TWO sources, and the larger wins: ``design_settings.rules`` (what the
    project declares NOW) and ``kicad_routing_tools.fab_floor_origin`` (what it
    declared before this chain touched it). The second is needed because the
    first is not durable -- each writeback clamps the live rule down to the
    clearance that step routed at, so a chain ERASES the author's declaration
    after step 1. Measured on a tigard pour+route chain declaring 0.25: the
    pour left ``rules`` at 0.15 and the route step read 0.15, i.e. below the
    0.20 fab floor, and stopped honouring the board without saying anything.
    Reading the origin too makes the declaration survive the whole chain, which
    is the only reading under which "the board declares 0.25" means what a user
    would expect. See :func:`fix_kicad_drc_settings.declared_fab_floor`.

    WHO ACTUALLY INHERITS IT, precisely -- everything routed through
    ``add_drill_hole_obstacles`` (signal, diff pairs, BGA/QFN fanout, via
    ``build_base_obstacle_map``), plus ``plane_obstacle_builder`` which builds
    its own map and therefore needed the call adding separately. #617 added the
    call at every site that DECIDES WHERE COPPER GOES in the three engines this
    docstring used to name as uncovered: ``plane_region_connector``
    (``npth_floor_ok`` seeds, ``wide_route_clear`` legs, ``build_base_obstacles``
    stamps), ``pcb_modification`` (``_seg_worst_offender``'s shortfall ranking
    and ``nudge_grazing_microshift``'s detector + acceptance gate) and
    ``placement/fanout_clearance`` (``_Repair``'s NPTH keep-out rects). #1038
    added ``pcb_modification.smooth_octolinear_chains`` (a shortcut CHOOSES
    where copper goes; refusing one keeps the original copper) and the VIA-
    copper keep-out around NPTH holes in ``add_drill_hole_obstacles``. That
    one is NOT floored at the fab floor, so any value above 0 turns it on --
    including the ``min_hole_clearance`` route.py's writeback puts in each
    route step's output project (see the comment there).

    STILL AT THE FLAT ``NPTH_TO_TRACK_CLEARANCE``, and deliberately so -- read
    this before "finishing the job":

    * ``pcb_modification.close_soft_joints`` and ``_connector_clear`` gate a
      BRIDGE between two pieces of copper that already exist (a soft joint's
      caps already overlap; a stub snap spans at most 1.5 track widths). When
      such a bridge violates a declared floor the flanking copper almost always
      does too, so raising the gate drops the repair without removing the
      violation -- measured, 99.96% of the refusals it would add.
    * ``pcb_modification.nudge_grazing_octolinear`` and
      ``placement/fanout_clearance.nudge_vias_for_unresolved`` are all-or-
      nothing repairs: refusing their one clearing candidate abandons the
      defect they exist to fix (measured: a -0.1 mm net-to-net overlap left in
      place; a #130 pad-via graze left unrelocated) rather than routing around
      the hole.

      **This bullet survived #756, which tried to raise a floor there and
      found out why not.** That change wanted
      ``nudge_vias_for_unresolved``'s via-DRILL-to-via-DRILL floor to follow
      the board's ``min_hole_to_hole`` (a different key from this helper's --
      ``list_nets._FLOOR_SOURCES``' ``hole_to_hole`` rather than
      ``hole_clearance``), because ``check_drc`` ``_pin_up``s exactly that
      value and both of its drill arms add it, so the pass was emitting drill
      pairs its own grader then flagged.

      A ONE-RUNG RAISE WAS MEASURED AND REJECTED, by this bullet's own
      argument: a review swept 8673 configurations of that pass's rig shape and
      625 lost the repair at the shipped 0.6 mm budget, 13 of them abandoning a
      landing ``check_drc`` grades CLEAN. What shipped is a two-rung ladder --
      prefer the declared floor, re-sweep at the fab floor when nothing clears
      -- whose second rung is the pre-#756 behaviour exactly. So the site
      stopped being all-or-nothing for that floor rather than the rule being
      bent for it, and the copper-to-hole floors this helper serves are
      untouched and still flat.

      **The lesson to carry, and it cost two reviews to get right:** "the
      grader raises this floor too" is a reason to WANT a raise, never on its
      own a licence to take one here. The question this bullet asks -- what
      happens when the one candidate is refused -- still has to be answered,
      and a ladder is how you answer it without giving up either.
    * ``placement/legality.PartPads`` builds its NPTH keep-out radii from a bare
      ``fp``/``clearance`` pair with no board pointer in hand. **#761 threaded
      the parameter rather than the board**: ``legality.resolve_npth_floor``
      calls this helper ONCE in the caller and passes the resolved float down,
      so ``PartPads`` still holds no board pointer while the two call sites
      that read hole keep-outs (``grade_pad_legality``, ``QuenchState``) do
      carry the declared floor. The four that read only pad rects, extents or
      silk deliberately do not. This bullet is kept, corrected rather than
      deleted, because "it cannot reach here" was true for two issues and a
      reader who remembers it needs to see that it stopped being true.

    The rule the first three encode: raise this floor on passes that CHOOSE
    where new copper goes or that MOVE copper by a measured shortfall, not on
    passes whose only alternative to their one candidate is doing nothing.

    Why it exists: this keep-out was priced at a hardcoded
    ``max(clearance, NPTH_TO_TRACK_CLEARANCE)`` -- a flat 0.20 fab floor -- and
    never read the board, while `check_drc` DOES read `min_hole_clearance`
    (:2390). So on a board declaring 0.25 the router would route into a band its
    own checker then flagged. Measured: a route came within 0.2263 mm of BUS1's
    NPTH against a declared 0.25, a real 0.0237 mm violation, routing-introduced
    and confirmed independently by kicad-cli. It was the single DRC failure on
    that board.

    Where the value comes from -- the project file, or on the GUI the live
    board's design settings -- is :func:`declared_hole_clearance`. The file
    read is cached per path and re-read when the project changes
    (:func:`_project_stamp`): the obstacle map is rebuilt per net, and a
    path-only key kept a KiCad session on the first value it read.
    """
    explicit = getattr(config, 'hole_clearance', 0.0) or 0.0
    if explicit > 0:
        return float(explicit)
    path = pcb_file or getattr(pcb_data, 'source_path', "") or ""
    # The DECLARED floor outranks the CURRENT rule, because the rule is not
    # durable: every writeback clamps `rules.min_hole_clearance` down to the
    # clearance that step routed at, so from step 2 onward the author's
    # declaration is gone from the only place this used to look. Measured on a
    # tigard pour+route chain declaring 0.25 -- the pour's writeback left rules
    # at 0.15 and the route step then read 0.15, below the 0.20 fab floor, and
    # silently stopped honouring the board. The original survives in
    # `fab_floor_origin` (seeded at the first writeback, carried down with the
    # project), so declared_hole_clearance takes the larger of the two.
    # Raise-only, exactly like the rest of this helper: a board with no
    # origin, or an origin at or below the rule, is bit-identical.
    v, _source = declared_hole_clearance(pcb_data, pcb_file)
    if _source == 'fab_floor_origin':
        _HOLE_CLR_ORIGIN.add(path)
    else:
        _HOLE_CLR_ORIGIN.discard(path)
    if v > defaults.NPTH_TO_TRACK_CLEARANCE \
            and (path, v) not in _HOLE_CLR_ANNOUNCED:
        _HOLE_CLR_ANNOUNCED.add((path, v))
        _src = ("the floor the board ORIGINALLY declared, which a later step's "
                "writeback relaxed in the project"
                if _source == 'fab_floor_origin' else "the board's own "
                "min_hole_clearance")
        # #1217: the floor holds copper off NPTH walls only; a via drill and a
        # PTH barrel are held at copper clearance. Say so where the number is
        # announced, or it reads as a promise for every hole.
        print(f"Copper-to-hole {v:g}mm for NPTH holes (from {_src}, above the "
              f"{defaults.NPTH_TO_TRACK_CLEARANCE}mm fab floor); plated holes "
              f"and vias: copper clearance")
    return v


def add_drill_hole_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                              config: GridRouteConfig, nets_to_route_set: set,
                              extra_clearance: float = 0.0):
    """Keep routed copper off existing drill holes -- vias, PTH pad barrels, and
    NPTH mounting holes alike (excluding the net(s) being routed, which must still
    reach their own through-holes).

    Two keep-outs:
      - TRACK crossing of NPTH (no-copper) holes on ALL copper layers, uses
        ``config.clearance`` -- a track can't be routed across a mounting hole
        whose only layer is *.Mask (issue #233). PTH pads and vias carry copper,
        so their track clearance is already enforced by the pad/via copper
        obstacles (with the real pad shape, not a round-drill approximation);
      - VIA placement (hole-to-hole drill minimum) near EVERY drill, uses
        ``config.hole_to_hole_clearance``.

    Args:
        obstacles: The obstacle map to add to
        pcb_data: PCB data containing vias and pads with drills
        config: Routing configuration
        nets_to_route_set: Set of net IDs being routed (excluded from blocking)
    """
    # The board's own copper-to-hole floor, once per call (cached per board).
    _hole_clr = resolve_hole_clearance(pcb_data, config)

    drill_holes = []   # every drill -> via (hole-to-hole) keep-out
    npth_holes = []    # no-copper holes only -> track keep-out
    npth_slot_holes = []  # milled SLOT subset: board-edge clearance applies (#448)

    # Via drills. The hole-to-hole keep-out is NET-INDEPENDENT (#335): a drill
    # does not care about net membership, and the old own-net exemption let the
    # router drill a new via within h2h of its own fanout via (cparti SPIm_SCK/
    # MOSI, zynq). Ref-count safe: drill keep-outs live only in the static base
    # map -- per-net caches (precompute_net_obstacles) never stamp or remove
    # them. The exemption survives ONLY for the track keep-out below, which is
    # what "reach your own through-holes" actually needs.
    for via in pcb_data.vias:
        if via.drill > 0:
            drill_holes.append((via.x, via.y, via.drill))

    # Add pad drills (through-hole AND NPTH mounting pads carry drills)
    for net_id, pads in pcb_data.pads_by_net.items():
        for pad in pads:
            if pad.drill > 0:
                # Slot drills expand to circles along the slot axis (short-
                # dimension diameter) instead of one long-dimension disc --
                # a 30.2x1mm milled slot must not become a 30mm round keep-out.
                circles = pad_drill_circles(pad)
                drill_holes.extend(circles)
                if not _pad_has_copper(pad):
                    # NPTH holes have no copper: the track keep-out applies to
                    # every net -- including the pad's own nominal net (#328
                    # net-tied mounting holes; copper across one's "own" NPTH
                    # hole is just as cut by the drill).
                    npth_holes.extend(circles)
                    # Milled SLOTS are board edge to KiCad's DRC (#448):
                    # copper near a slot wall is graded at copper_edge_clearance,
                    # not the NPTH hole floor. Track them separately so the
                    # slot keep-out can grow to the edge clearance below.
                    (_c1, _c2, _r) = pad_drill_capsule(pad)
                    if abs(_c2[0] - _c1[0]) > 1e-9 or abs(_c2[1] - _c1[1]) > 1e-9:
                        npth_slot_holes.extend(circles)
                elif (max(pad.size_x, pad.size_y) < pad.drill
                      and net_id not in nets_to_route_set):
                    # #441: a PLATED pad whose copper ring does NOT span its drill
                    # (a near-zero annular mounting hole -- vfo_ctrl's U4 "MH":
                    # 0.001mm copper over a 2.5mm drill) leaves the hole exposed,
                    # so _pad_has_copper is True but the pad-copper obstacle is a
                    # ~1um speck that never keeps a track off the real 2.5mm drill.
                    # Treat it as NPTH for the TRACK keep-out too. Scoped to pads
                    # FOREIGN to the nets being routed so a genuinely reachable (if
                    # degenerate) signal pad is never made unroutable.
                    npth_holes.extend(circles)

    # Track keep-out for NPTH holes on every copper layer (issue #233). The
    # copper-to-NPTH-hole floor is the JLC "NPTH to Track" fab value, never below
    # the routing clearance.
    if npth_holes:
        # extra_clearance covers geometry offset from the routed centerline
        # (diff-pair P/N tracks ride +-(gap+width)/2 off it), matching how every
        # other obstacle in that base map is inflated (issue #268).
        # `_hole_clr` is the BOARD's own min_hole_clearance -- raise-only, so a
        # board declaring nothing is byte-identical (see resolve_hole_clearance).
        npth_clr = (max(config.clearance, defaults.NPTH_TO_TRACK_CLEARANCE,
                        _hole_clr) + extra_clearance)
        block_track_cells_near_drills(obstacles, npth_holes, config.track_width,
                                      npth_clr, config.grid_step,
                                      list(range(len(config.layers))))

    # Milled NPTH SLOTS are board edge to KiCad (#448): its DRC grades copper
    # proximity to the slot wall at copper_edge_clearance (sofle_pico SW25),
    # which is usually ABOVE the NPTH hole floor stamped above. Grow the slot
    # keep-out to the effective edge clearance for tracks, and keep via COPPER
    # (not just its drill) the same distance off the slot wall. No-op when the
    # edge clearance doesn't exceed the NPTH floor (byte-identical maps).
    if npth_slot_holes:
        edge_eff = (config.board_edge_clearance if config.board_edge_clearance > 0
                    else config.clearance)
        slot_clr = edge_eff + extra_clearance
        if slot_clr > max(config.clearance, defaults.NPTH_TO_TRACK_CLEARANCE,
                          _hole_clr) + extra_clearance:
            block_track_cells_near_drills(obstacles, npth_slot_holes,
                                          config.track_width, slot_clr,
                                          config.grid_step,
                                          list(range(len(config.layers))))
        # Via-copper edge band: block_via_cells_near_drills builds its radius as
        # hole_r + clearance + via_drill/2, so passing
        # edge_eff + (via_size - via_drill)/2 yields hole_r + edge_eff + via_size/2
        # -- the via COPPER edge held edge_eff off the slot wall.
        via_slot_clr = edge_eff + (config.via_size - config.via_drill) / 2.0
        if via_slot_clr > config.hole_to_hole_clearance:
            block_via_cells_near_drills(obstacles, npth_slot_holes, config.via_drill,
                                        via_slot_clr, config.grid_step)

    # NPTH holes whose pad carries a clearance OVERRIDE above the fab floor
    # (KiCad's hole_clearance honors it, #326 residual). Plated pads are left
    # to the copper-pad blockers here: stamping their hole annulus would make
    # zero-annular-ring pads unreachable for their own signal net.
    block_track_cells_near_override_pad_holes(
        obstacles, pcb_data, config.track_width, config.clearance,
        config.grid_step, list(range(len(config.layers))),
        extra_clearance=extra_clearance, include_plated=False)

    # Via keep-out (hole-to-hole drill minimum) near every drill.
    if config.hole_to_hole_clearance > 0 and drill_holes:
        block_via_cells_near_drills(obstacles, drill_holes, config.via_drill,
                                    config.hole_to_hole_clearance, config.grid_step)

    # #1038: via COPPER off an NPTH hole wall at the copper-to-hole floor. The
    # h2h stamp above holds the via's DRILL off the hole, which leaves its
    # annulus (via_size - via_drill)/2 closer: a 0.5/0.3 via at h2h 0.25 puts
    # copper 0.15 mm from the hole, inside the board's declared 0.25 that
    # check_drc's via-hole arm grades (run 32 routed_c3: J5 and J1). It reads
    # the same resolved floor as the TRACK keep-out above (but not its 0.20
    # fab floor, below), held by the same idiom as the #448/#505 via bands
    # (hole_r + clr + via_drill/2 == copper edge `clr` off the wall), and only
    # when it is wider than the h2h stamp already laid.
    #
    # It fires whenever `_hole_clr` > 0 -- an explicit config.hole_clearance,
    # the board's fab_floor_origin, or ANY `rules.min_hole_clearance` in its
    # project -- at max(clearance, that), which is what check_drc's via-hole
    # arm grades. NOT at the flat NPTH_TO_TRACK 0.20: that is a TRACK routing
    # policy, not a KiCad rule, and grading or stamping vias at it invents
    # phantoms (#505/crkbd).
    #
    # SCOPE, precisely: route.py's DRC writeback writes rules.min_hole_clearance
    # into each route step's output project (at the clearance the step routed
    # at), so from step 2 of any chain on, every board reads as declaring a
    # floor and this stamp holds via copper at least `clearance` off every NPTH
    # wall. Only a board with no project, or one declaring nothing -- in a
    # chain, step 1 of such a board -- keeps its pre-#1038 via map
    # byte-identical (test_505's no-override case pins that). `npth_holes`
    # also carries #441's ring-uncovered plated holes, which check_drc's via
    # arm does not grade.
    if npth_holes and _hole_clr > 0:
        # Issue #13: add a 5um safety cushion on the NPTH via-copper stamp so
        # coarse-grid quantization / tie-OPEN boundary rounding never lands a
        # via a few microns below the board's declared min_hole_clearance.
        _via_hole_clr = (max(config.clearance, _hole_clr)
                         + (config.via_size - config.via_drill) / 2.0
                         + 0.005)
        if _via_hole_clr > config.hole_to_hole_clearance + 1e-9:
            block_via_cells_near_drills(obstacles, npth_holes, config.via_drill,
                                        _via_hole_clr, config.grid_step)

    # VIA arm of the #326 override (#505). KiCad's hole_clearance holds a via's
    # COPPER -- not merely its drill -- `local_clearance` off the hole wall. For
    # an NPTH pad nothing enforced that: the pad has no copper, so the pad-copper
    # blocker never stamps it, and the only via keep-out is the hole-to-hole
    # DRILL minimum above, which is measured drill-to-drill at a much smaller
    # value. pinci shipped 5 vias 0.76-1.13mm from 0.9/1.3mm-override mounting
    # holes, every one satisfying h2h (1.427mm) while KiCad wanted 2.225/2.625mm.
    # Scoped to NPTH like the track arm: a plated pad's own copper obstacle
    # already keeps vias off, and stamping its annulus would strand
    # zero-annular-ring pads.
    # block_via_cells_near_drills builds hole_r + clearance + via_drill/2, so
    # passing lc + (via_size - via_drill)/2 yields hole_r + lc + via_size/2 --
    # the via COPPER edge held `lc` off the hole wall (same idiom as the #448
    # slot band above).
    _via_override: Dict[float, list] = {}
    for _pads in pcb_data.pads_by_net.values():
        for _pad in _pads:
            if _pad.drill <= 0 or _pad_has_copper(_pad):
                continue
            _lc = getattr(_pad, 'local_clearance', 0.0) or 0.0
            if _lc <= 0:
                continue
            _via_clr = _lc + (config.via_size - config.via_drill) / 2.0
            if _via_clr <= config.hole_to_hole_clearance:
                continue          # the h2h stamp already covers this override
            _via_override.setdefault(round(_via_clr, 9), []).extend(
                pad_drill_circles(_pad))
    for _clr, _circles in _via_override.items():
        block_via_cells_near_drills(obstacles, _circles, config.via_drill,
                                    _clr, config.grid_step)


    # GitHub #15 Bug 1: KiCad enforces min_hole_clearance from PLATED VIA DRILLS
    # to different-net copper (tracks and vias). When via.drill/2 + _hole_clr
    # exceeds via.size/2 + clearance (i.e. min_hole_clearance > clearance +
    # annular_ring), stamp the extra keep-out around foreign plated via drills.
    if _hole_clr > 0:
        _pvia_track_drills = []
        _pvia_via_drills = []
        _ann_new = max(0.0, (config.via_size - config.via_drill) / 2.0)
        for _v in pcb_data.vias:
            if _v.net_id in nets_to_route_set or not (_v.drill and _v.drill > 0):
                continue
            _vsz = _v.size if getattr(_v, 'size', 0.0) and _v.size > 0 else config.via_size
            _vann = max(0.0, (_vsz - _v.drill) / 2.0)
            if _hole_clr > config.clearance + _vann + 1e-9:
                _pvia_track_drills.append((_v.x, _v.y, _v.drill))
            _v_hclr = _hole_clr + _ann_new + 0.005
            if (_v_hclr > config.hole_to_hole_clearance + 1e-9
                    and _v.drill / 2.0 + _hole_clr > _vsz / 2.0 + config.clearance + 1e-9):
                _pvia_via_drills.append((_v.x, _v.y, _v.drill))
        if _pvia_track_drills:
            block_track_cells_near_drills(
                obstacles, _pvia_track_drills, config.track_width,
                _hole_clr + extra_clearance, config.grid_step,
                list(range(len(config.layers))),
            )
        if _pvia_via_drills:
            block_via_cells_near_drills(
                obstacles, _pvia_via_drills, config.via_drill,
                _hole_clr + _ann_new + 0.005, config.grid_step,
            )

    # GitHub #15 Bug 2: Custom .kicad_dru `hole_clearance` rules (including
    # Hole_Size_X / Hole_Size_Y slot rules, e.g. USB-C shield PTH slots >= 0.305mm).
    _rules15 = getattr(config, 'rules', None)
    if _rules15 is not None and getattr(_rules15, 'has_custom_hole_clearance_rules', lambda: False)():
        _dru_hc_tracks: Dict[float, list] = {}
        _dru_hc_vias: Dict[float, list] = {}
        _ann_new15 = max(0.0, (config.via_size - config.via_drill) / 2.0)
        for _nid15, _pads15 in pcb_data.pads_by_net.items():
            for _pad15 in _pads15:
                if not (_pad15.drill and _pad15.drill > 0):
                    continue
                _has_cu15 = _pad_has_copper(_pad15)
                if _has_cu15 and _nid15 in nets_to_route_set:
                    continue  # own-net copper must still connect to plated pad
                _rhc = _rules15.pad_custom_hole_clearance(_pad15)
                if _rhc <= 0.0:
                    continue
                _circs15 = pad_drill_circles(_pad15)
                if _rhc > config.clearance + 1e-9:
                    _dru_hc_tracks.setdefault(round(_rhc, 5), []).extend(_circs15)
                _vreq15 = _rhc + _ann_new15 + 0.005
                if _vreq15 > config.hole_to_hole_clearance + 1e-9:
                    _dru_hc_vias.setdefault(round(_vreq15, 5), []).extend(_circs15)
        for _hc_val, _holes_list in _dru_hc_tracks.items():
            block_track_cells_near_drills(
                obstacles, _holes_list, config.track_width,
                _hc_val + extra_clearance, config.grid_step,
                list(range(len(config.layers))),
            )
        for _vhc_val, _holes_list in _dru_hc_vias.items():
            block_via_cells_near_drills(
                obstacles, _holes_list, config.via_drill,
                _vhc_val, config.grid_step,
            )

def add_net_stubs_as_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                                net_id: int, config: GridRouteConfig,
                                extra_clearance: float = 0.0, _shapes=None):
    """Add a net's stub segments as obstacles to the map.

    ``_shapes`` (internal): this net's #1181 filled graphic shapes, handed to
    the #1226 rung re-run so it does not rescan the board for them."""
    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)
    # Cross-class clearance (PR392): price this net's stub copper at its own KiCad
    # pairwise clearance = max(routing-side floor, its netclass). obstacle_clearance
    # is a superset of #326 B5's per-net clearance (identical when the routing-side
    # floor isn't elevated), so a foreign routed net keeps max(classA, classB).
    obs_clearance = config.obstacle_clearance(net_id)

    # Add segments - use actual segment width and the routing-side reserve width (#156)
    # Wave 41B: direct Rust capsule-span stamping (zero capsule_cells / NumPy allocs);
    # falls back to batch arrays for _RungViaSink or older binaries.
    _via_only = isinstance(obstacles, _RungViaSink)   # #1226 rung re-run: vias only
    _use_direct_caps = (
        not _via_only
        and hasattr(obstacles, 'stamp_plane_seg_capsules_layer_direct')
        and hasattr(obstacles, 'stamp_plane_seg_capsules_via_direct')
    )
    _direct_caps_done = False
    if _use_direct_caps:
        from routing_utils import _is_f64_capsule_args
        _isfin = math.isfinite
        _step = coord.grid_step
        _direct_ok = _is_f64_capsule_args(_step) and _isfin(_step) and _step > 0.0
        _nb_cells_xyr: Dict[int, list] = {}
        _nb_vias_xyr: list = []
        if _direct_ok:
            for seg in pcb_data.segments:
                if seg.net_id != net_id:
                    continue
                layer_idx = layer_map.get(seg.layer)
                if layer_idx is None:
                    continue
                reserve_width = config.route_reserve_width(seg.layer)
                seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
                seg_clearance = config.layer_clearance(seg.layer, obs_clearance)
                trk_clearance = config.track_obstacle_clearance(seg.net_id, seg_clearance)
                expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
                via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance + extra_clearance
                sx1, sy1, sx2, sy2 = seg.start_x, seg.start_y, seg.end_x, seg.end_y
                if not (_is_f64_capsule_args(sx1, sy1, sx2, sy2, expansion_mm, via_block_mm)
                        and _isfin(sx1) and _isfin(sy1) and _isfin(sx2) and _isfin(sy2)
                        and _isfin(expansion_mm) and _isfin(via_block_mm)):
                    _direct_ok = False
                    break
                _nb_cells_xyr.setdefault(layer_idx, []).append(
                    (sx1, sy1, sx2, sy2, expansion_mm)
                )
                _nb_vias_xyr.append(
                    (sx1, sy1, sx2, sy2, via_block_mm)
                )
        if _direct_ok:
            for _li, _xyrs in sorted(_nb_cells_xyr.items()):
                obstacles.stamp_plane_seg_capsules_layer_direct(
                    _xyrs, _step, GRID_TIE_EPS, _li
                )
            if _nb_vias_xyr:
                obstacles.stamp_plane_seg_capsules_via_direct(
                    _nb_vias_xyr, _step, GRID_TIE_EPS
                )
            _direct_caps_done = True
    if not _direct_caps_done:
        _nb_cells: Dict[int, list] = {}
        _nb_vias: list = []
        for seg in pcb_data.segments:
            if seg.net_id != net_id:
                continue
            layer_idx = layer_map.get(seg.layer)
            if layer_idx is None:
                continue
            reserve_width = config.route_reserve_width(seg.layer)
            seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
            seg_clearance = config.layer_clearance(seg.layer, obs_clearance)
            trk_clearance = config.track_obstacle_clearance(seg.net_id, seg_clearance)
            expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
            via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance + extra_clearance
            if not _via_only:
                _c = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                                 seg.end_x, seg.end_y,
                                                 expansion_mm, coord.grid_step)
                if len(_c):
                    _nb_cells.setdefault(layer_idx, []).append(_c)
            _v = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                             seg.end_x, seg.end_y,
                                             via_block_mm, coord.grid_step)
            if len(_v):
                _nb_vias.append(_v)
        for _li, _arrs in sorted(_nb_cells.items()):
            _call = np.concatenate(_arrs) if len(_arrs) > 1 else _arrs[0]
            _rows = np.empty((len(_call), 3), dtype=np.int32)
            _rows[:, :2] = _call
            _rows[:, 2] = _li
            obstacles.add_blocked_cells_batch(np.ascontiguousarray(_rows))
        if _nb_vias:
            _vall = np.concatenate(_nb_vias) if len(_nb_vias) > 1 else _nb_vias[0]
            obstacles.add_blocked_vias_batch(np.ascontiguousarray(_vall.astype(np.int32)))
    # #1181: a net-tagged filled graphic of this net is copper inside too.
    if _shapes is None:
        from check_drc import filled_graphic_shapes
        _shapes = [_sh for _sh in filled_graphic_shapes(pcb_data) if _sh.net_id == net_id]
    cell_runs, via_runs = [], []
    for _sh in _shapes:
        _runs = filled_graphic_interior_runs(
            pcb_data, coord, _sh, getattr(pcb_data.board_info, 'board_bounds', None))
        if not len(_runs):
            continue
        _li = layer_map.get(_sh.layer)
        if _li is not None:
            cell_runs.append(_interior_run_rows(_runs, _li))
        via_runs.append(_runs)
    if cell_runs:
        obstacles.add_blocked_cell_spans_batch(np.concatenate(cell_runs))
    if via_runs:
        obstacles.add_blocked_via_spans_batch(np.concatenate(via_runs))
    # #1226: a net searched at its own via size reads only its rung, so this
    # copper must be there too, at that rung's via. These per-net adds build
    # the maps routing_context.build_single_ended_obstacles returns; without
    # this, every via of a routed net's search was legal on foreign copper.
    _stamp_rungs_at_own_via(obstacles, config, lambda s, c: add_net_stubs_as_obstacles(
        s, pcb_data, net_id, c, extra_clearance, _shapes=_shapes), populated_only=True)


def add_diff_pair_own_stubs_as_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                                          p_net_id: int, n_net_id: int,
                                          config: GridRouteConfig,
                                          exclude_endpoints: List[Tuple[float, float]] = None,
                                          extra_clearance: float = 0.0,
                                          exclude_cells: Set[Tuple[int, int]] = None):
    """Add a diff pair's own stub segments as obstacles to prevent centerline from crossing them.

    This is different from add_net_stubs_as_obstacles which adds OTHER nets' stubs.
    Here we add the SAME pair's stubs so the centerline route avoids crossing them,
    but we exclude the stub endpoints where we need to connect.

    Args:
        obstacles: The obstacle map to modify
        pcb_data: PCB data containing segments
        p_net_id: Net ID of P net
        n_net_id: Net ID of N net
        config: Routing configuration
        exclude_endpoints: List of (x, y) positions to exclude from blocking (stub connection points)
        extra_clearance: Additional clearance to add
        exclude_cells: Additional grid cells to exclude from blocking (e.g.
            connector corridors of a multi-point leg, so a previous leg's
            tracks at a shared terminal don't block the opposite-side setback)
    """
    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)

    # Convert exclude endpoints to grid coordinates with some radius
    # Use max track width for exclusion radius
    exclude_grid_cells = set(exclude_cells) if exclude_cells else set()
    max_track_width = config.get_max_track_width()
    exclude_radius = max(2, coord.to_grid_dist(max_track_width * 2))  # 2x track width radius
    if exclude_endpoints:
        for ex, ey in exclude_endpoints:
            gex, gey = coord.to_grid(ex, ey)
            for dx in range(-exclude_radius, exclude_radius + 1):
                for dy in range(-exclude_radius, exclude_radius + 1):
                    if dx*dx + dy*dy <= exclude_radius * exclude_radius:
                        exclude_grid_cells.add((gex + dx, gey + dy))

    # Add segments - use actual segment width and layer-specific routing track width
    for seg in pcb_data.segments:
        if seg.net_id != p_net_id and seg.net_id != n_net_id:
            continue
        layer_idx = layer_map.get(seg.layer)
        if layer_idx is None:
            continue

        # Compute expansion based on actual segment width and the routing-side reserve (#156)
        reserve_width = config.route_reserve_width(seg.layer)
        seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
        # #498: a .kicad_dru layer rule REPLACES the pair clearance on seg.layer.
        seg_clearance = config.layer_clearance(seg.layer, config.clearance)
        expansion_mm = reserve_width / 2 + seg_width / 2 + seg_clearance + extra_clearance
        via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance + extra_clearance
        _add_segment_obstacle_with_exclusion(
            obstacles, seg, coord, layer_idx, exclude_grid_cells, expansion_mm, via_block_mm
        )


def add_diff_pair_own_pads_as_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                                         p_net_id: int, n_net_id: int,
                                         config: GridRouteConfig,
                                         exempt_capsules: List[Tuple[float, float, float, float, float]] = None,
                                         extra_clearance: float = 0.0,
                                         exempt_pads: set = None):
    """Add a diff pair's own pads as obstacles for centerline routing.

    The diff pair's nets are excluded from the base obstacle map so the route can
    reach its own pads - but that also lets the centerline (and its offset P/N
    tracks) cross the partner polarity's pads mid-route, creating shorts. This
    blocks the pair's own pads everywhere EXCEPT inside the given exempt capsules,
    which carve out the connector corridors at the route endpoints (from the
    pad-pair center out past the setback position) where the route legitimately
    approaches and fans out to the pads.

    Args:
        obstacles: The obstacle map to modify
        pcb_data: PCB data containing pads
        p_net_id: Net ID of P net
        n_net_id: Net ID of N net
        config: Routing configuration
        exempt_capsules: List of (x1, y1, x2, y2, radius_mm) capsules in mm where
            pad blocking is skipped
        extra_clearance: Additional clearance to add (diff pair half-spacing)
        exempt_pads: Optional set of id(pad) allowed to be opened by the capsules.
            A capsule only carves out the corridor of the leg that built it, so on
            a multi-point pair another terminal's pad that happens to fall inside
            this corridor must stay fully blocked - otherwise the partner-polarity
            track grazes it (castor_pollux: J2's corridor clipped the bottom of
            J11's 4mm connector pad). When None, every own pad is exemptable
            (the old behavior, correct for a single-terminal corridor set).
    """
    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)

    # Convert capsules to grid units once
    capsules_grid = []
    for (x1, y1, x2, y2, radius_mm) in (exempt_capsules or []):
        ax, ay = coord.to_grid(x1, y1)
        bx, by = coord.to_grid(x2, y2)
        capsules_grid.append((ax, ay, bx, by, radius_mm / config.grid_step))

    def in_exempt_capsule(gx: int, gy: int) -> bool:
        for (ax, ay, bx, by, radius_grid) in capsules_grid:
            abx, aby = bx - ax, by - ay
            apx, apy = gx - ax, gy - ay
            ab_len_sq = abx * abx + aby * aby
            if ab_len_sq == 0:
                t = 0.0
            else:
                t = max(0.0, min(1.0, (apx * abx + apy * aby) / ab_len_sq))
            dx = apx - t * abx
            dy = apy - t * aby
            if dx * dx + dy * dy <= radius_grid * radius_grid:
                return True
        return False

    for net_id in (p_net_id, n_net_id):
        for pad in pcb_data.pads_by_net.get(net_id, []):
            # A foreign pad (one this leg's corridors don't serve) stays fully
            # blocked; only this leg's own terminal pads may be opened.
            skip = (in_exempt_capsule if (exempt_pads is None or id(pad) in exempt_pads)
                    else None)
            _add_pad_obstacle(obstacles, pad, coord, layer_map, config,
                              extra_clearance=extra_clearance,
                              skip_cell=skip)


def _add_segment_obstacle_with_exclusion(obstacles: GridObstacleMap, seg, coord: GridCoord,
                                          layer_idx: int, exclude_cells: Set[Tuple[int, int]],
                                          expansion_mm: float, via_block_mm: float):
    """Add a segment as obstacle (exact capsule keep-out from the true float
    segment), excluding certain grid cells (the stub-endpoint connection cells).
    Track keep-out at `expansion_mm`, via keep-out at `via_block_mm`."""
    for cgx, cgy in segment_blocked_cells_array(seg.start_x, seg.start_y,
                                                seg.end_x, seg.end_y, expansion_mm, coord.grid_step):
        c = (int(cgx), int(cgy))
        if c not in exclude_cells:
            obstacles.add_blocked_cell(c[0], c[1], layer_idx)
    for cgx, cgy in segment_blocked_cells_array(seg.start_x, seg.start_y,
                                                seg.end_x, seg.end_y, via_block_mm, coord.grid_step):
        c = (int(cgx), int(cgy))
        if c not in exclude_cells:
            obstacles.add_blocked_via(c[0], c[1])


def add_net_pads_as_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                               net_id: int, config: GridRouteConfig,
                               extra_clearance: float = 0.0):
    """Add a net's pads as obstacles to the map."""
    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)

    # Cross-class clearance (PR392): price this net's pads at its own KiCad
    # pairwise clearance so a foreign routed net keeps max(classA, classB).
    obs_clearance = config.obstacle_clearance(net_id)
    pads = pcb_data.pads_by_net.get(net_id, [])
    for pad in pads:
        _add_pad_obstacle(obstacles, pad, coord, layer_map, config, extra_clearance,
                          clearance_override=obs_clearance)
    # #1226: into each per-net via rung too, at that rung's via.
    _stamp_rungs_at_own_via(obstacles, config, lambda s, c: add_net_pads_as_obstacles(
        s, pcb_data, net_id, c, extra_clearance), populated_only=True)


def _via_h2h_cells(via, config: GridRouteConfig, coord: GridCoord):
    """int32 (N,2) cells of the net-INDEPENDENT drill hole-to-hole keepout around
    a via (#441): a future ROUTE via must clear this via's DRILL by the fab
    hole-to-hole floor, IN ADDITION to the copper via-via disc (which is
    copper-only). Float-centre, strict < -- mirrors block_via_cells_near_drills /
    the plane path exactly. Returns None when h2h is off or the via has no drill,
    so add/remove twins short-circuit identically and stay ref-count balanced."""
    h2h = getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0
    if h2h <= 0 or getattr(via, 'drill', 0) <= 0:
        return None
    gx, gy = coord.to_grid(via.x, via.y)
    req = via.drill / 2.0 + config.via_drill / 2.0 + h2h
    de = coord.to_grid_dist_safe(req) + 1  # ceil + 1-cell bbox margin
    off = np.arange(-de, de + 1)
    dxg, dyg = np.meshgrid(off, off, indexing="ij")
    cx = (gx + dxg) * config.grid_step
    cy = (gy + dyg) * config.grid_step
    # tie -> OPEN (GRID_TIE_EPS), like the three other implementations of this
    # same keep-out: block_via_cells_near_drills and obstacle_cache's two. All
    # four must agree cell-for-cell or the incremental via maps desync from a
    # fresh rebuild (that is exactly how test_shared_via_maps failed when only
    # one of them had the epsilon).
    dm = ((cx - via.x) ** 2 + (cy - via.y) ** 2) < (req - GRID_TIE_EPS) ** 2
    if not dm.any():
        return None
    return np.column_stack([(gx + dxg)[dm], (gy + dyg)[dm]]).astype(np.int32)


def add_net_vias_as_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                               net_id: int, config: GridRouteConfig,
                               extra_clearance: float = 0.0,
                               diagonal_margin: float = 0.0):
    """Add a net's vias as obstacles to the map.

    Args:
        diagonal_margin: Extra margin (in grid units) for track blocking to catch diagonal
                        segments that pass between grid points. Use 0.25 for single-ended routing.
    """
    coord = GridCoord(config.grid_step)
    num_layers = len(config.layers)

    # Cross-class clearance (PR392): price this net's vias at its own KiCad
    # pairwise clearance so a foreign routed net/via keeps max(classA, classB).
    obs_clearance = config.obstacle_clearance(net_id)

    # Add vias - use actual via size and max track width (vias span all layers).
    # obstacle_clearance carries this net's own netclass clearance (#326 B5) plus
    # PR392's routing-side cross-class floor.
    for via in pcb_data.vias:
        if via.net_id != net_id:
            continue
        via_size = via.size if hasattr(via, 'size') and via.size > 0 else config.via_size
        via_track_expansion_grid = _via_track_expansion_per_layer(via_size, config, coord, obs_clearance, extra_clearance)
        # #498: via barrels meet on every stack layer -> stack max.
        via_via_mm = via_size / 2 + config.via_size / 2 + config.stack_clearance(obs_clearance)
        # True via-via clearance radius in cells as a FLOAT (no floor): the disc
        # threshold is radius**2, so this blocks exactly the cells within the real
        # clearance. Flooring (to_grid_dist) lost up to ~1 cell and let two vias sit
        # a diagonal cell-offset too close (e.g. (3,2) cells = 0.36mm when 0.39mm is
        # required) -- a real cross-net via-via DRC violation the router never saw.
        via_via_expansion_grid = max(1.0, via_via_mm * coord.inv_step)
        _add_via_obstacle(obstacles, via, coord, num_layers, via_track_expansion_grid, via_via_expansion_grid, diagonal_margin, routing_layers=config.layers)
        # #441: net-independent drill hole-to-hole disc (add-only: every caller of
        # this fn stamps a fresh/clone map that is discarded, never rip-removed).
        _h2h = _via_h2h_cells(via, config, coord)
        if _h2h is not None:
            obstacles.add_blocked_vias_batch(_h2h)
    # #1226: into each per-net via rung too, at that rung's via and drill.
    _stamp_rungs_at_own_via(obstacles, config, lambda s, c: add_net_vias_as_obstacles(
        s, pcb_data, net_id, c, extra_clearance, diagonal_margin), populated_only=True)


def _ledger_bracket(obstacles):
    """(cells, vias) counts if the #309 obstacle ledger is armed for this map,
    else None. Zero cost when KICAD_OBSTACLE_LEDGER is off."""
    import obstacle_cache as _oc
    L = _oc._LEDGER
    if L is None or L.get("wid") != id(obstacles):
        return None
    st = obstacles.get_stats()
    return st[0], st[1]


def _ledger_close(obstacles, pre, tag: str):
    if isinstance(obstacles, _RungViaSink):
        return   # a #1226 rung re-run, not a map: nothing to account or watch
    import obstacle_cache as _oc
    # The cell watch is armed by its own env var and must see RAW ops too --
    # they are the other half of a cell's history -- so it runs before the
    # ledger's own early return.
    if _oc._CELL_WATCH != []:
        _oc.ledger_cell_watch(obstacles, f"raw {tag} @ "
                              + _oc._ledger_site(depth=3, frames=2))
    if pre is None:
        return
    st = obstacles.get_stats()
    site = _oc._ledger_site(depth=3, frames=2)
    _oc.ledger_raw_delta(obstacles, f"{tag} @ {site}", st[0] - pre[0], st[1] - pre[1])


def _per_net_rungs(obstacles) -> range:
    """#530: the PER-NET via-legality rungs the working map carries (empty on
    a single-rung map or a 0.21.x binary). Rung 0 is the run's via; when the
    #568 small map is armed it holds rung 1 (obstacle_cache.via_rungs keeps
    that slot for it) and its own mirror stamps it, so per-net rungs start at
    2 -- otherwise at 1. FOREIGN copper must not be copied this way: a
    per-net via is usually larger than the run via, so run-size cells leave
    it short of the copper (#1226) -- raw copper adds use
    _stamp_rungs_at_own_via instead.

    Armed is not the same as HAVING a small slot: with no fab via smaller
    than the run's (the run's is the ladder bottom, or --escalation off), a
    per-net rung sits in slot 1 and this range misses it. Where the layout
    matters, read it with _per_net_rung_geometry, as
    prepare_obstacles_inplace does."""
    try:
        n = int(obstacles.rung_count())
    except Exception:                                          # noqa: BLE001
        return range(0)
    return range(2 if _rung_small_armed() else 1, n)


def _mirror_rungs_add(obstacles, cells) -> None:
    rs = _per_net_rungs(obstacles)
    if len(rs) and len(cells):
        arr = np.asarray(cells, dtype=np.int32)
        for r in rs:
            obstacles.add_blocked_vias_rung_batch(r, arr)


def _mirror_rungs_remove(obstacles, cells) -> None:
    rs = _per_net_rungs(obstacles)
    if len(rs) and len(cells):
        arr = np.asarray(cells, dtype=np.int32)
        for r in rs:
            obstacles.remove_blocked_vias_rung_batch(r, arr)


class _RungViaSink:
    """#1226: the map a raw stamp is RE-RUN against to learn its via-block
    rows at another via geometry. Records every via-block row the stamp adds
    and drops every track-cell row (a track keep-out does not depend on the
    via size). Reports a single-rung map, so the re-run mirrors nothing of
    its own. A method not listed here raises, so a stamp that grows a new map
    call fails loudly instead of being silently left out of the rungs."""
    __slots__ = ('rows',)

    def __init__(self):
        self.rows = []

    def add_blocked_via(self, gx, gy):
        self.rows.append(np.array([[gx, gy]], dtype=np.int32))

    def add_blocked_vias_batch(self, vias):
        a = np.asarray(vias, dtype=np.int32).reshape(-1, 2)
        if len(a):
            self.rows.append(a.copy())

    def add_blocked_via_spans_batch(self, spans):
        from obstacle_cache import expand_via_spans
        a = np.asarray(spans, dtype=np.int32).reshape(-1, 3)
        if len(a):
            self.rows.append(np.asarray(expand_via_spans(a), dtype=np.int32).reshape(-1, 2))

    def add_blocked_cell(self, gx, gy, layer):
        pass

    def add_blocked_cells_batch(self, cells):
        pass

    def add_blocked_cell_spans_batch(self, spans):
        pass

    def add_blocked_vias_small_batch(self, vias):
        pass

    def rung_count(self):
        return 1

    def cells(self) -> np.ndarray:
        if not self.rows:
            return np.empty((0, 2), dtype=np.int32)
        return np.ascontiguousarray(
            self.rows[0] if len(self.rows) == 1 else np.concatenate(self.rows))


def _per_net_rung_geometry(obstacles, config) -> List[Tuple[int, float, float]]:
    """#1226: ``[(rung, via_size, via_drill)]`` for every per-net via rung
    (#530) the map carries, at the geometry a search at that rung places.

    A rung r >= 1 is read on its own (``is_via_blocked_rung`` never consults
    rung 0's dynamic map), so raw copper must be stamped into it at that
    rung's via, not the run's: a per-net via is usually LARGER than the run
    via, and run-size cells leave it (rung - run)/2 short of every edge.

    The layout comes from ``obstacle_cache.via_rungs``: the #568 small rung
    (armed by default) takes slot 1 when the board HAS a smaller fab via, and
    the per-net geometries follow, largest first. The raw adds see only
    (map, config) -- not the board the small pair is read from -- so the
    layout is recovered from the map's rung count:
      * n == len(per-net)     : no small slot, rungs 1..n are per-net;
      * n == len(per-net) + 1 : small slot at 1, per-net rungs 2..n.
    The first reading is ambiguous only when a per-net via is SMALLER than
    the run via, since that one may BE the small pair (via_rungs then merges
    it into slot 1). There, and on any count that fits neither reading, each
    rung is stamped at the largest geometry it could hold: every via keep-out
    grows with the via and its drill, so that is a superset -- it can
    over-block a rung, never under-block one. Rung 1 of the second reading
    is the small rung's own and is left to its own mirror."""
    try:
        n = int(obstacles.rung_count()) - 1
    except Exception:                                          # noqa: BLE001
        return []
    if n <= 0:
        return []
    run = (config.via_size, config.via_drill)
    # via_rungs sorts every net_via_sizes entry; the raw adds ask once per net
    # per stamp, so keep the answer on the config, keyed by what it reads.
    _nvs = getattr(config, 'net_via_sizes', None) or {}
    _key = (run, tuple(_nvs.items()))
    _memo = config.__dict__.get('_rung_layout_memo')
    if _memo is not None and _memo[0] == _key:
        per = _memo[1]
    else:
        from obstacle_cache import via_rungs
        per = via_rungs(config, None)
        config.__dict__['_rung_layout_memo'] = (_key, per)
    if n == len(per) + 1:
        return [(r, per[r - 2][0], per[r - 2][1]) for r in range(2, n + 1)]
    if n == len(per):
        cands = {r: [per[r - 1]] for r in range(1, n + 1)}
        for k, p in enumerate(per):
            if p[0] < run[0] - 1e-9:   # may be the #568 small pair, merged to slot 1
                rest = per[:k] + per[k + 1:]
                cands[1].append(p)
                for r in range(2, n + 1):
                    cands[r].append(rest[r - 2])
        return [(r, max(g[0] for g in cs), max(g[1] for g in cs))
                for r, cs in sorted(cands.items())]
    pool = per + [run]
    d, h = max(g[0] for g in pool), max(g[1] for g in pool)
    return [(r, d, h) for r in range(1, n + 1)]


def _stamp_rungs_at_own_via(obstacles, config, stamp, remove: bool = False,
                            populated_only: bool = False) -> None:
    """#1226: re-run ``stamp(sink, rung_config)`` once per per-net rung at that
    rung's own via geometry (see _per_net_rung_geometry) and add -- or, for a
    remove twin, remove -- the via-block rows it records to rung r. The same
    computation as precompute_net_obstacles' rung passes and
    build_base_obstacle_map's rung sub-builds, so raw copper reaches every
    rung exactly as cached copper does.

    A remove twin passes the ADD stamp, so both sides derive a rung's rows
    from one function at one geometry and stay ref-count balanced; such
    twins stamp every rung of the layout, a set that cannot change between
    the add and the remove.

    ``populated_only`` is for add-only stamps on a per-route CLONE (the
    per-net adds behind build_single_ended_obstacles): they reach only rungs
    that already hold copper (populated_via_rungs, the #1070 rule), and with
    it the #568 small rung, at the run's own via -- a superset for the
    smaller fab via, as the list twins' small mirror stamps it. An
    unpopulated rung falls back to rung 0 and already sees this copper there;
    populating it with this copper ALONE would hide the base's (the small
    rung of an unfrozen map holds no base copper at all)."""
    geos = _per_net_rung_geometry(obstacles, config)
    small = None
    if populated_only:
        pop = set(populated_via_rungs(obstacles))
        geos = [g for g in geos if g[0] in pop]
        if (1 in pop and _rung_small_armed() and not any(g[0] == 1 for g in geos)
                and not isinstance(obstacles, _RungViaSink)):
            small = (config.via_size, config.via_drill)
    if not geos and small is None:
        return
    from dataclasses import replace as _dc_replace
    rows_at = {}

    def _rows(d, h):
        if (d, h) not in rows_at:
            sink = _RungViaSink()
            stamp(sink, config if (d, h) == (config.via_size, config.via_drill)
                  else _dc_replace(config, via_size=d, via_drill=h))
            rows_at[(d, h)] = sink.cells()
        return rows_at[(d, h)]

    for r, d, h in geos:
        cells = _rows(d, h)
        if len(cells):
            if remove:
                obstacles.remove_blocked_vias_rung_batch(r, cells)
            else:
                obstacles.add_blocked_vias_rung_batch(r, cells)
    if small is not None:
        cells = _rows(*small)
        if len(cells):
            obstacles.add_blocked_vias_small_batch(cells)


def _rung_small_armed():
    """#568 rust mode (KICAD_VIA_RUNG=2): the working map carries a second
    via-legality map at the small fab rung. Raw (non-cache) copper adds must
    not be invisible to it -- a rung-1 search would treat their surroundings
    as small-legal. Raw adds mirror their FULL-size via cells into the small
    map (conservative over-blocking near raw copper; never wrong), and the
    remove twins mirror the same cells so refcounts balance per rung.

    Delegates to obstacle_cache.rung_small_armed() so the raw mirrors honor
    the SAME interlock the cache path does: arming on the env var alone let a
    run with an unfrozen base (the vis branch, which marks itself unsafe)
    stamp a small map containing ONLY raw copper, so rung-1 searches saw
    neither the base nor the caches -- under-blocking, the exact failure the
    interlock exists to prevent."""
    from obstacle_cache import rung_small_armed
    return rung_small_armed()


def _via_raw_block_cells(via, config, coord, num_layers, extra_clearance,
                         diagonal_margin):
    """The (gx, gy) via-block cells add_vias_list_as_obstacles stamps for one
    via (via-via disc + #441 h2h disc), rebuilt exactly like the remove twin.
    Used only for the #568 small-map mirror."""
    gx, gy = coord.to_grid(via.x, via.y)
    via_size = via.size if hasattr(via, 'size') and via.size > 0 else config.via_size
    via_clearance = config.obstacle_clearance(getattr(via, 'net_id', 0))
    via_via_mm = (via_size / 2 + config.via_size / 2
                  + config.stack_clearance(via_clearance))
    via_via_expansion_grid = max(1.0, via_via_mm * coord.inv_step)
    off_cells = math.hypot(via.x - gx * coord.grid_step,
                           via.y - gy * coord.grid_step) / coord.grid_step
    out = []
    via_radius = via_via_expansion_grid + off_cells
    vr_range = int(math.ceil(via_radius))
    vr_sq = via_radius * via_radius
    for ex in range(-vr_range, vr_range + 1):
        for ey in range(-vr_range, vr_range + 1):
            if ex * ex + ey * ey <= vr_sq:
                out.append((gx + ex, gy + ey))
    _h2h = _via_h2h_cells(via, config, coord)
    if _h2h is not None:
        out.extend((int(a), int(b)) for a, b in _h2h)
    return out


def add_vias_list_as_obstacles(obstacles: GridObstacleMap, vias: list,
                                config: GridRouteConfig,
                                extra_clearance: float = 0.0,
                                diagonal_margin: float = 0.0):
    """Add a list of Via objects as obstacles to the map.

    This is useful for adding vias from a route result before it's committed to pcb_data.

    Args:
        obstacles: The obstacle map to add to
        vias: List of Via objects to add as obstacles
        config: Routing configuration
        extra_clearance: Additional clearance to add (for diff pairs)
        diagonal_margin: Extra margin (in grid units) for track blocking
    """
    coord = GridCoord(config.grid_step)
    num_layers = len(config.layers)
    _pre = _ledger_bracket(obstacles)

    # Add vias - use actual via size and max track width (vias span all layers).
    # Cross-class clearance (PR392): price each via at ITS OWN net's KiCad pairwise
    # clearance (max(routing-side floor, that via net's class)); the REMOVE twin
    # derives the same per-via value from via.net_id so the ref-counts stay in sync.
    for via in vias:
        via_size = via.size if hasattr(via, 'size') and via.size > 0 else config.via_size
        via_clearance = config.obstacle_clearance(getattr(via, 'net_id', 0))
        via_track_expansion_grid = _via_track_expansion_per_layer(via_size, config, coord, via_clearance, extra_clearance)
        via_via_mm = (via_size / 2 + config.via_size / 2
                      + config.stack_clearance(via_clearance))  # #498 stack max
        # True via-via clearance radius in cells as a FLOAT (no floor): the disc
        # threshold is radius**2, so this blocks exactly the cells within the real
        # clearance. Flooring (to_grid_dist) lost up to ~1 cell and let two vias sit
        # a diagonal cell-offset too close (e.g. (3,2) cells = 0.36mm when 0.39mm is
        # required) -- a real cross-net via-via DRC violation the router never saw.
        via_via_expansion_grid = max(1.0, via_via_mm * coord.inv_step)
        _add_via_obstacle(obstacles, via, coord, num_layers, via_track_expansion_grid, via_via_expansion_grid, diagonal_margin, routing_layers=config.layers)
        # #441: net-independent drill hole-to-hole disc, MIRRORED in
        # remove_vias_list_from_obstacles so rip-up stays ref-count balanced.
        _h2h = _via_h2h_cells(via, config, coord)
        if _h2h is not None:
            obstacles.add_blocked_vias_batch(_h2h)
    # #568 small-map mirror (see _rung_small_armed): full-size cells, a
    # superset for the smaller fab via.
    if vias and _rung_small_armed() and not isinstance(obstacles, _RungViaSink):
        _small = []
        for via in vias:
            _small.extend(_via_raw_block_cells(via, config, coord, num_layers,
                                               extra_clearance, diagonal_margin))
        if _small:
            obstacles.add_blocked_vias_small_batch(np.array(_small, dtype=np.int32))
    # #530 per-net rungs, at each rung's OWN via and drill (#1226): run-size
    # cells left a larger per-net via (rung - run)/2 inside this copper.
    if vias:
        _stamp_rungs_at_own_via(obstacles, config, lambda s, c: add_vias_list_as_obstacles(
            s, vias, c, extra_clearance, diagonal_margin))
    _ledger_close(obstacles, _pre, "add_vias_list")


def add_segments_list_as_obstacles(obstacles: GridObstacleMap, segments: list,
                                    config: GridRouteConfig,
                                    extra_clearance: float = 0.0):
    """Add a list of Segment objects as obstacles to the map.

    This is useful for adding segments from a route result before it's committed to pcb_data.

    Args:
        obstacles: The obstacle map to add to
        segments: List of Segment objects to add as obstacles
        config: Routing configuration
        extra_clearance: Additional clearance to add (for diff pairs)
    """
    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)
    _pre = _ledger_bracket(obstacles)

    # Add segments - use actual segment width and layer-specific routing track width.
    # Cross-class clearance (PR392): price each segment at ITS OWN net's KiCad
    # pairwise clearance; the REMOVE twin recomputes the same value from seg.net_id.
    # FFI batching (2026-08-14): accumulate the memoized capsule arrays and
    # stamp once per layer after the loop (byte-identical: same rows, same
    # order, commuting inserts). The remove twin below was already batched.
    _via_only = isinstance(obstacles, _RungViaSink)   # #1226 rung re-run: vias only
    _cells_by_layer: Dict[int, list] = {}
    _via_arrs: list = []
    _small_arrs: list = []
    _use_direct_add = (
        not _via_only
        and hasattr(obstacles, 'stamp_plane_seg_capsules_layer_direct')
        and hasattr(obstacles, 'stamp_plane_seg_capsules_via_direct')
        and hasattr(obstacles, 'stamp_plane_seg_capsules_via_rung_direct')
    )
    _direct_add_done = False
    if _use_direct_add:
        from routing_utils import _is_f64_capsule_args
        _isfin = math.isfinite
        _step = coord.grid_step
        _direct_ok = _is_f64_capsule_args(_step) and _isfin(_step) and _step > 0.0
        _cells_xyr: Dict[int, list] = {}
        _vias_xyr: list = []
        _small_armed = _rung_small_armed()
        if _direct_ok:
            for seg in segments:
                layer_idx = layer_map.get(seg.layer)
                if layer_idx is not None:
                    reserve_width = config.route_reserve_width(seg.layer)
                    seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
                    seg_clearance = config.layer_clearance(
                        seg.layer, config.obstacle_clearance(getattr(seg, 'net_id', 0)))
                    trk_clearance = config.track_obstacle_clearance(
                        getattr(seg, 'net_id', 0), seg_clearance)
                    expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
                    via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance
                    sx1, sy1, sx2, sy2 = seg.start_x, seg.start_y, seg.end_x, seg.end_y
                    if not (_is_f64_capsule_args(sx1, sy1, sx2, sy2, expansion_mm, via_block_mm)
                            and _isfin(sx1) and _isfin(sy1) and _isfin(sx2) and _isfin(sy2)
                            and _isfin(expansion_mm) and _isfin(via_block_mm)):
                        _direct_ok = False
                        break
                    _cells_xyr.setdefault(layer_idx, []).append(
                        (sx1, sy1, sx2, sy2, expansion_mm)
                    )
                    _vias_xyr.append(
                        (sx1, sy1, sx2, sy2, via_block_mm)
                    )
        if _direct_ok:
            for _li, _xyrs in sorted(_cells_xyr.items()):
                obstacles.stamp_plane_seg_capsules_layer_direct(
                    _xyrs, _step, GRID_TIE_EPS, _li
                )
            if _vias_xyr:
                obstacles.stamp_plane_seg_capsules_via_direct(
                    _vias_xyr, _step, GRID_TIE_EPS
                )
                if _small_armed:
                    obstacles.stamp_plane_seg_capsules_via_rung_direct(
                        1, _vias_xyr, _step, GRID_TIE_EPS
                    )
            _direct_add_done = True
    if not _direct_add_done:
        for seg in segments:
            layer_idx = layer_map.get(seg.layer)
            if layer_idx is not None:
                reserve_width = config.route_reserve_width(seg.layer)
                seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
                seg_clearance = config.layer_clearance(
                    seg.layer, config.obstacle_clearance(getattr(seg, 'net_id', 0)))
                trk_clearance = config.track_obstacle_clearance(
                    getattr(seg, 'net_id', 0), seg_clearance)
                expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
                via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance
                if not _via_only:
                    _c = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                                     seg.end_x, seg.end_y,
                                                     expansion_mm, coord.grid_step)
                    if len(_c):
                        _cells_by_layer.setdefault(layer_idx, []).append(_c)
                _v = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                                 seg.end_x, seg.end_y,
                                                 via_block_mm, coord.grid_step)
                if len(_v):
                    _via_arrs.append(_v)
                if len(_v) and _rung_small_armed():
                    _small_arrs.append(_v)
        for _li, _arrs in sorted(_cells_by_layer.items()):
            _call = np.concatenate(_arrs) if len(_arrs) > 1 else _arrs[0]
            _rows = np.empty((len(_call), 3), dtype=np.int32)
            _rows[:, :2] = _call
            _rows[:, 2] = _li
            obstacles.add_blocked_cells_batch(np.ascontiguousarray(_rows))
        if _via_arrs:
            _vall = np.concatenate(_via_arrs) if len(_via_arrs) > 1 else _via_arrs[0]
            obstacles.add_blocked_vias_batch(np.ascontiguousarray(_vall.astype(np.int32)))
        if _small_arrs:
            _sall = (np.concatenate(_small_arrs) if len(_small_arrs) > 1
                     else _small_arrs[0])
            obstacles.add_blocked_vias_small_batch(np.asarray(_sall, dtype=np.int32))
    # #530 per-net rungs, at each rung's OWN via (#1226; see add_vias_list).
    if segments:
        _stamp_rungs_at_own_via(obstacles, config, lambda s, c: add_segments_list_as_obstacles(
            s, segments, c, extra_clearance))
    _ledger_close(obstacles, _pre, "add_segments_list")


def remove_segments_list_from_obstacles(obstacles: GridObstacleMap, segments: list,
                                         config: GridRouteConfig,
                                         extra_clearance: float = 0.0):
    """Remove a list of Segment objects from the obstacle map.

    This reverses the effect of add_segments_list_as_obstacles. It collects all cells
    that would be blocked and removes them using batch operations.

    Args:
        obstacles: The obstacle map to remove from
        segments: List of Segment objects to remove as obstacles
        config: Routing configuration
        extra_clearance: Additional clearance that was used when adding (for diff pairs)
    """
    coord = GridCoord(config.grid_step)
    layer_map = build_layer_map(config.layers)
    _pre = _ledger_bracket(obstacles)

    # Collect all cells and vias to remove
    cells_to_remove = []  # (gx, gy, layer_idx) tuples
    vias_to_remove = []   # (gx, gy) tuples

    # Remove segments - use actual segment width and layer-specific track width (same as add function)
    _use_direct_rm = (
        hasattr(obstacles, 'remove_plane_seg_capsules_layer_direct')
        and hasattr(obstacles, 'remove_plane_seg_capsules_via_direct')
        and hasattr(obstacles, 'remove_plane_seg_capsules_via_rung_direct')
    )
    _direct_rm_done = False
    if _use_direct_rm:
        from routing_utils import _is_f64_capsule_args
        _isfin = math.isfinite
        _step = coord.grid_step
        _direct_ok = _is_f64_capsule_args(_step) and _isfin(_step) and _step > 0.0
        _rm_cells_xyr: Dict[int, list] = {}
        _rm_vias_xyr: list = []
        _small_armed_rm = _rung_small_armed()
        if _direct_ok:
            for seg in segments:
                layer_idx = layer_map.get(seg.layer)
                if layer_idx is None:
                    continue
                reserve_width = config.route_reserve_width(seg.layer)
                seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
                seg_clearance = config.layer_clearance(
                    seg.layer, config.obstacle_clearance(getattr(seg, 'net_id', 0)))
                trk_clearance = config.track_obstacle_clearance(
                    getattr(seg, 'net_id', 0), seg_clearance)
                expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
                via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance
                sx1, sy1, sx2, sy2 = seg.start_x, seg.start_y, seg.end_x, seg.end_y
                if not (_is_f64_capsule_args(sx1, sy1, sx2, sy2, expansion_mm, via_block_mm)
                        and _isfin(sx1) and _isfin(sy1) and _isfin(sx2) and _isfin(sy2)
                        and _isfin(expansion_mm) and _isfin(via_block_mm)):
                    _direct_ok = False
                    break
                _rm_cells_xyr.setdefault(layer_idx, []).append(
                    (sx1, sy1, sx2, sy2, expansion_mm)
                )
                _rm_vias_xyr.append(
                    (sx1, sy1, sx2, sy2, via_block_mm)
                )
        if _direct_ok:
            for _li, _xyrs in sorted(_rm_cells_xyr.items()):
                obstacles.remove_plane_seg_capsules_layer_direct(
                    _xyrs, _step, GRID_TIE_EPS, _li
                )
            if _rm_vias_xyr:
                obstacles.remove_plane_seg_capsules_via_direct(
                    _rm_vias_xyr, _step, GRID_TIE_EPS
                )
                if _small_armed_rm:
                    obstacles.remove_plane_seg_capsules_via_rung_direct(
                        1, _rm_vias_xyr, _step, GRID_TIE_EPS
                    )
            _direct_rm_done = True
    if not _direct_rm_done:
        for seg in segments:
            layer_idx = layer_map.get(seg.layer)
            if layer_idx is None:
                continue
            reserve_width = config.route_reserve_width(seg.layer)
            seg_width = seg.width if hasattr(seg, 'width') and seg.width > 0 else config.get_track_width(seg.layer)
            seg_clearance = config.layer_clearance(
                seg.layer, config.obstacle_clearance(getattr(seg, 'net_id', 0)))
            trk_clearance = config.track_obstacle_clearance(
                getattr(seg, 'net_id', 0), seg_clearance)
            expansion_mm = reserve_width / 2 + seg_width / 2 + trk_clearance + extra_clearance
            via_block_mm = config.via_size / 2 + seg_width / 2 + seg_clearance

            cell_arr = segment_blocked_cells_array(
                seg.start_x, seg.start_y, seg.end_x, seg.end_y, expansion_mm, coord.grid_step)
            if len(cell_arr):
                cells_to_remove.append(np.column_stack(
                    [cell_arr.astype(np.int32),
                     np.full(len(cell_arr), layer_idx, dtype=np.int32)]))
            via_arr = segment_blocked_cells_array(
                seg.start_x, seg.start_y, seg.end_x, seg.end_y, via_block_mm, coord.grid_step)
            if len(via_arr):
                vias_to_remove.append(via_arr.astype(np.int32))

        if cells_to_remove:
            obstacles.remove_blocked_cells_batch(np.concatenate(cells_to_remove))
        if vias_to_remove:
            vias_array = np.concatenate(vias_to_remove)
            obstacles.remove_blocked_vias_batch(vias_array)
            if _rung_small_armed():
                obstacles.remove_blocked_vias_small_batch(vias_array)
    # #530 per-net rungs: the rows the ADD twin stamped at each rung's own via
    # (#1226), derived from the add itself so both sides agree by construction.
    if segments:
        _stamp_rungs_at_own_via(obstacles, config, lambda s, c: add_segments_list_as_obstacles(
            s, segments, c, extra_clearance), remove=True)
    _ledger_close(obstacles, _pre, "remove_segments_list")


def remove_vias_list_from_obstacles(obstacles: GridObstacleMap, vias: list,
                                     config: GridRouteConfig,
                                     extra_clearance: float = 0.0,
                                     diagonal_margin: float = 0.0):
    """Remove a list of Via objects from the obstacle map.

    This reverses the effect of add_vias_list_as_obstacles. It collects all cells
    that would be blocked and removes them using batch operations.

    Args:
        obstacles: The obstacle map to remove from
        vias: List of Via objects to remove as obstacles
        config: Routing configuration
        extra_clearance: Additional clearance that was used when adding (for diff pairs)
        diagonal_margin: Extra margin that was used when adding
    """
    coord = GridCoord(config.grid_step)
    num_layers = len(config.layers)
    _pre = _ledger_bracket(obstacles)

    # Collect all cells and vias to remove
    cells_to_remove = []  # (gx, gy, layer_idx) tuples
    vias_to_remove = []   # (gx, gy) tuples

    for via in vias:
        gx, gy = coord.to_grid(via.x, via.y)
        via_size = via.size if hasattr(via, 'size') and via.size > 0 else config.via_size

        # Mirror add_vias_list_as_obstacles EXACTLY: same per-via cross-class
        # clearance from via.net_id, or rip-up over/under-decrements the ref-counts.
        via_clearance = config.obstacle_clearance(getattr(via, 'net_id', 0))
        via_track_expansion_grid = _via_track_expansion_per_layer(via_size, config, coord, via_clearance, extra_clearance)
        via_via_mm = (via_size / 2 + config.via_size / 2
                      + config.stack_clearance(via_clearance))  # #498 stack max
        # True via-via clearance radius in cells as a FLOAT (no floor): the disc
        # threshold is radius**2, so this blocks exactly the cells within the real
        # clearance. Flooring (to_grid_dist) lost up to ~1 cell and let two vias sit
        # a diagonal cell-offset too close (e.g. (3,2) cells = 0.36mm when 0.39mm is
        # required) -- a real cross-net via-via DRC violation the router never saw.
        via_via_expansion_grid = max(1.0, via_via_mm * coord.inv_step)

        # Mirror _add_via_obstacle EXACTLY (incl. the sub-grid offset and float
        # radius) so rip-up removes precisely the cells the add placed -- otherwise
        # blocked cells leak across rip/reroute cycles and corrupt the map.
        off_cells = math.hypot(via.x - gx * coord.grid_step,
                               via.y - gy * coord.grid_step) / coord.grid_step

        # Track blocking - PER LAYER (mirror _add_via_obstacle's per-layer list).
        # Sweep item 2 (#625 follow-up): disc enumeration via a mask over the
        # integer offset grid. The threshold stays the scalar's `radius ** 2`
        # (libm pow -- radius*radius rounds 1 ULP apart on rare values and
        # would flip borderline cells); integer ex*ex+ey*ey against that
        # scalar is an exact comparison, so the cell multiset is identical.
        for layer_idx in via_span_layer_indices(via, config.layers, num_layers):
            radius = via_track_expansion_grid[layer_idx] + diagonal_margin + off_cells
            effective_track_block_sq = radius ** 2
            track_block_range = int(math.ceil(radius))
            ax = np.arange(-track_block_range, track_block_range + 1, dtype=np.int32)
            EX, EY = np.meshgrid(ax, ax, indexing='ij')
            m = EX * EX + EY * EY <= effective_track_block_sq
            if m.any():
                cells_to_remove.append(np.column_stack(
                    [EX[m] + gx, EY[m] + gy,
                     np.full(int(m.sum()), layer_idx, dtype=np.int32)]))

        # Via blocking cells
        via_radius = via_via_expansion_grid + off_cells
        vr_range = int(math.ceil(via_radius))
        vr_sq = via_radius * via_radius
        ax = np.arange(-vr_range, vr_range + 1, dtype=np.int32)
        EX, EY = np.meshgrid(ax, ax, indexing='ij')
        m = EX * EX + EY * EY <= vr_sq
        if m.any():
            vias_to_remove.append(np.column_stack([EX[m] + gx, EY[m] + gy]))

        # #441: mirror the drill hole-to-hole disc add_vias_list_as_obstacles
        # stamped (same _via_h2h_cells), so rip-up removes exactly what it added.
        _h2h = _via_h2h_cells(via, config, coord)
        if _h2h is not None and len(_h2h):
            vias_to_remove.append(np.asarray(_h2h, dtype=np.int64))

    # Batch remove cells and vias
    if cells_to_remove:
        cells_array = np.concatenate(cells_to_remove).astype(np.int32)
        obstacles.remove_blocked_cells_batch(cells_array)
    if vias_to_remove:
        vias_array = np.concatenate(vias_to_remove).astype(np.int32)
        obstacles.remove_blocked_vias_batch(vias_array)
        if _rung_small_armed():  # #568: mirror of the add-side small stamp
            obstacles.remove_blocked_vias_small_batch(vias_array)
    # #530 per-net rungs: the add twin's rows at each rung's own via (#1226).
    if vias:
        _stamp_rungs_at_own_via(obstacles, config, lambda s, c: add_vias_list_as_obstacles(
            s, vias, c, extra_clearance, diagonal_margin), remove=True)
    _ledger_close(obstacles, _pre, "remove_vias_list")


def _aperture_keepout_cells(ap, coord: "GridCoord", margin: float) -> "np.ndarray":
    """(N, 2) grid cells whose centre lies within `margin` mm of a paste
    opening (#962). The shape decides the rasteriser:
    - a pad opening uses the pad rasteriser the #581 pad branch uses, over
      the inflated pad;
    - a closed graphic uses `_rasterize_polygon_box`: its area when filled,
      plus a band of half the stroke;
    - a circle is exact;
    - an open stroke is rasterised by its segment distance.
    """
    from routing_utils import pad_blocked_cells_array
    step = coord.grid_step
    sp = ap.shape_pad
    if sp is not None:
        _sp_polys = pad_copper_polygons(sp)
        if _sp_polys:
            _ap_chunks = []
            for _poly in _sp_polys:
                _gx0, _gy0, _nx, _ny, _ins, _ed = _rasterize_polygon_box(
                    _poly, coord, margin)
                if _ins is not None:
                    _m = _ins | (_ed <= margin - GRID_TIE_EPS)
                    if _m.any():
                        _gxs, _gys = _box_masked_cells(_gx0, _gy0, _nx, _m)
                        _ap_chunks.append(np.column_stack([_gxs, _gys]))
            if not _ap_chunks:
                return np.empty((0, 2), dtype=np.int32)
            return np.concatenate(_ap_chunks).astype(np.int32)
        gx, gy = coord.to_grid(sp.global_x, sp.global_y)
        hw, hh = sp.size_x / 2, sp.size_y / 2
        if sp.shape in ('circle', 'oval'):
            cr = min(hw, hh)
        elif sp.shape == 'roundrect':
            cr = getattr(sp, 'roundrect_rratio', 0.25) * min(sp.size_x, sp.size_y)
        else:
            cr = 0
        return pad_blocked_cells_array(
            gx, gy, hw, hh, margin, step, cr,
            off_x=sp.global_x - gx * step, off_y=sp.global_y - gy * step,
            rotation_deg=getattr(sp, 'rect_rotation', 0.0) or 0.0)
    reach = margin + ap.width / 2.0
    if ap.circle is not None:
        cx, cy, r = ap.circle
        gx0, gy0 = coord.to_grid(cx - r - reach, cy - r - reach)
        gx1, gy1 = coord.to_grid(cx + r + reach, cy + r + reach)
        gxs, gys = np.meshgrid(np.arange(gx0, gx1 + 1, dtype=np.int32),
                               np.arange(gy0, gy1 + 1, dtype=np.int32))
        d = np.hypot(gxs * step - cx, gys * step - cy)
        edge = np.maximum(d - r, 0.0) if ap.filled else np.abs(d - r)
        m = edge < reach
        return np.stack([gxs[m], gys[m]], axis=1).astype(np.int32)
    chunks = []
    for ring in ap.rings:
        if ap.closed and len(ring) >= 3:
            gx_lo, gy_lo, nx, ny, inside, edge_dist = _rasterize_polygon_box(
                ring, coord, reach)
            if inside is None:
                continue
            mask = edge_dist < reach
            if ap.filled:
                mask = mask | inside
            cx_, cy_ = _box_masked_cells(gx_lo, gy_lo, nx, mask)
            if len(cx_):
                chunks.append(np.stack([cx_, cy_], axis=1))
        else:
            pts = np.asarray(ring, dtype=np.float64)
            xs, ys = pts[:, 0], pts[:, 1]
            gx0, gy0 = coord.to_grid(xs.min() - reach, ys.min() - reach)
            gx1, gy1 = coord.to_grid(xs.max() + reach, ys.max() + reach)
            gxs, gys = np.meshgrid(np.arange(gx0, gx1 + 1, dtype=np.int32),
                                   np.arange(gy0, gy1 + 1, dtype=np.int32))
            px, py = gxs * step, gys * step
            best = np.full(px.shape, np.inf)
            for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
                dx, dy = x2 - x1, y2 - y1
                L2 = dx * dx + dy * dy
                t = np.clip(((px - x1) * dx + (py - y1) * dy) / L2, 0, 1) if L2 > 0 else 0.0
                best = np.minimum(best, np.hypot(px - (x1 + t * dx), py - (y1 + t * dy)))
            m = best < reach
            if m.any():
                chunks.append(np.stack([gxs[m], gys[m]], axis=1))
    if not chunks:
        return np.empty((0, 2), dtype=np.int32)
    return np.concatenate(chunks).astype(np.int32)


def paste_keepout_apertures(pcb_data: PCBData, net_id: int):
    """The paste openings a net-`net_id` via must keep out of under
    `--same-net-pad-clearance` (#962).

    These are `paste_apertures.apertures_for_net` minus pad openings the pad
    keep-out already covers: a copper pad whose margin is <= 0 on both axes
    (its opening lies inside the pad), and a through-hole pad (exempt from
    #581, like its copper). What remains is the part the pad rectangle cannot
    see: graphic openings (esp_prog U2's tab), paste-only windowpanes, and a
    pad opening LARGER than its pad.
    """
    try:
        from paste_apertures import apertures_for_net
    except ImportError:
        return []
    out = []
    for ap in apertures_for_net(pcb_data, net_id):
        if ap.source == 'pad':
            sp = ap.shape_pad
            if getattr(sp, 'drill', 0):
                continue
            if max(ap.margin) <= 0:
                continue
        out.append(ap)
    return out


def _parse_valid_keepout_window(window):
    if not isinstance(window, (tuple, list)):
        return None
    try:
        if len(window) < 4:
            return None
        wx0, wy0, wx1, wy1 = float(window[0]), float(window[1]), float(window[2]), float(window[3])
    except (TypeError, ValueError, OverflowError, IndexError):
        return None
    if not (math.isfinite(wx0) and math.isfinite(wy0) and math.isfinite(wx1) and math.isfinite(wy1)):
        return None
    if wx0 > wx1 or wy0 > wy1:
        return None
    return (wx0, wy0, wx1, wy1)


def _pad_hits_window(pad, reach: float, win, polys=None) -> bool:
    wx0, wy0, wx1, wy1 = win
    if not math.isfinite(reach):
        return True
    if polys is None:
        polys = pad_copper_polygons(pad)
    if polys:
        px0 = math.inf
        py0 = math.inf
        px1 = -math.inf
        py1 = -math.inf
        for poly in polys:
            for pt in poly:
                try:
                    ppx, ppy = float(pt[0]), float(pt[1])
                except (TypeError, ValueError, IndexError):
                    return True
                if not (math.isfinite(ppx) and math.isfinite(ppy)):
                    return True
                if ppx < px0: px0 = ppx
                if ppx > px1: px1 = ppx
                if ppy < py0: py0 = ppy
                if ppy > py1: py1 = ppy
        if px0 > px1 or py0 > py1:
            return False
        return not (px1 + reach < wx0 or px0 - reach > wx1 or py1 + reach < wy0 or py0 - reach > wy1)
    try:
        pgx, pgy = float(pad.global_x), float(pad.global_y)
        hw, hh = abs(float(pad.size_x)) * 0.5, abs(float(pad.size_y)) * 0.5
        rot = getattr(pad, 'rect_rotation', 0.0) or 0.0
    except (TypeError, ValueError, AttributeError):
        return True
    if not (math.isfinite(pgx) and math.isfinite(pgy) and math.isfinite(hw) and math.isfinite(hh)):
        return True
    if rot:
        ex = ey = math.hypot(hw, hh)
    else:
        ex, ey = hw, hh
    return not (pgx + ex + reach < wx0 or pgx - ex - reach > wx1
                or pgy + ey + reach < wy0 or pgy - ey - reach > wy1)


def _aperture_hits_window(ap, margin: float, step: float, win) -> bool:
    wx0, wy0, wx1, wy1 = win
    sp = getattr(ap, 'shape_pad', None)
    if sp is not None:
        return _pad_hits_window(sp, margin + step + 1e-6, win)
    try:
        reach = margin + float(getattr(ap, 'width', 0.0) or 0.0) * 0.5 + step + 1e-6
    except (TypeError, ValueError):
        return True
    if not math.isfinite(reach):
        return True
    if ap.circle is not None:
        try:
            cx, cy, r = float(ap.circle[0]), float(ap.circle[1]), abs(float(ap.circle[2]))
        except (TypeError, ValueError, IndexError):
            return True
        if not (math.isfinite(cx) and math.isfinite(cy) and math.isfinite(r)):
            return True
        rad = r + reach
        return not (cx + rad < wx0 or cx - rad > wx1 or cy + rad < wy0 or cy - rad > wy1)
    rings = getattr(ap, 'rings', None)
    if not rings:
        return False
    rx0 = math.inf
    ry0 = math.inf
    rx1 = -math.inf
    ry1 = -math.inf
    for ring in rings:
        for pt in ring:
            try:
                px, py = float(pt[0]), float(pt[1])
            except (TypeError, ValueError, IndexError):
                return True
            if not (math.isfinite(px) and math.isfinite(py)):
                return True
            if px < rx0: rx0 = px
            if px > rx1: rx1 = px
            if py < ry0: ry0 = py
            if py > ry1: ry1 = py
    if rx0 > rx1 or ry0 > ry1:
        return False
    return not (rx1 + reach < wx0 or rx0 - reach > wx1 or ry1 + reach < wy0 or ry0 - reach > wy1)


def paste_aperture_keepout_cells(pcb_data: PCBData, net_id: int, config: GridRouteConfig,
                                 same_net_pad_clearance: float,
                                 apertures=None, window=None) -> "np.ndarray":
    """(N, 2) via-block cells over the paste openings a net's vias must keep
    out of, at via/2 + `same_net_pad_clearance` + grid/2 from the opening's edge.
    That is the same margin the #581 pad branch uses, so an opening and its
    pad are kept clear alike. `apertures` restricts the answer (the #907 seal
    diagnosis), and defaults to `paste_keepout_apertures`. Optional `window`
    (wx0, wy0, wx1, wy1) mm bounds skips openings that cannot reach the window."""
    if same_net_pad_clearance is None or same_net_pad_clearance < 0:
        return np.empty((0, 2), dtype=np.int32)
    coord = GridCoord(config.grid_step)
    margin = config.via_size / 2 + same_net_pad_clearance + config.grid_step / 2
    aps = paste_keepout_apertures(pcb_data, net_id) if apertures is None else apertures
    win = _parse_valid_keepout_window(window)
    if win is not None:
        step = float(config.grid_step)
        aps = [ap for ap in aps if _aperture_hits_window(ap, margin, step, win)]
    chunks = [c for c in (_aperture_keepout_cells(ap, coord, margin) for ap in aps) if len(c)]
    if not chunks:
        return np.empty((0, 2), dtype=np.int32)
    return np.concatenate(chunks)


def same_net_pad_via_keepout_cells(pcb_data: PCBData, net_id: int,
                                   config: GridRouteConfig,
                                   pads=None, apertures=None,
                                   window=None) -> "np.ndarray":
    """#581: (N, 2) via-block cells over the net's own SMD pads when an active
    (> 0) same_net_pad_clearance is on the config; empty otherwise.

    Blocks VIA placement only (never tracks) at pad-edge + via/2 + clearance,
    mirroring plane_obstacle_builder._add_pad_via_obstacle's geometry.
    Through-hole pads are exempt (their barrel is the layer transition, and
    the #581 concern is SMD reflow).

    `pads` restricts the answer to those pads (#907): the seal diagnosis needs
    to know which cells around ONE pad this flag is responsible for, without
    rebuilding or mutating the map. Defaults to every pad of the net, which is
    what the stampers ask for.

    #962: the net's solder-paste OPENINGS are kept clear too (see
    `paste_keepout_apertures`). The pad rectangle is not where solder goes:
    esp_prog U2's pad 2 is F.Cu-only inside a 4.5 x 1.6 mm F.Paste opening, and
    a via 0.55 mm off the pad still sat in the paste. `apertures` restricts
    that half the way `pads` restricts this one. With neither given, both
    halves are included; with only one given, only that half is."""
    snpc = getattr(config, 'same_net_pad_clearance', -1.0)
    if snpc is None or snpc <= 0:
        return np.empty((0, 2), dtype=np.int32)
    from routing_utils import pad_blocked_cells_array
    coord = GridCoord(config.grid_step)
    margin = config.via_size / 2 + snpc + config.grid_step / 2
    chunks = []
    if pads is None and apertures is not None:
        pads = []
    win = _parse_valid_keepout_window(window)
    _win_reach = (margin + float(config.grid_step) + 1e-6) if win is not None else 0.0
    if apertures is None and pads is None:
        _ap_cells = paste_aperture_keepout_cells(pcb_data, net_id, config, snpc, window=win)
    elif apertures:
        _ap_cells = paste_aperture_keepout_cells(pcb_data, net_id, config, snpc,
                                                 apertures=apertures, window=win)
    else:
        _ap_cells = np.empty((0, 2), dtype=np.int32)
    if len(_ap_cells):
        chunks.append(_ap_cells)
    for pad in (pcb_data.pads_by_net.get(net_id, []) if pads is None else pads):
        if getattr(pad, 'drill', 0):
            continue
        _sn_polys = pad_copper_polygons(pad)
        if win is not None and not _pad_hits_window(pad, _win_reach, win, polys=_sn_polys):
            continue
        if _sn_polys:
            for _poly in _sn_polys:
                _gx0, _gy0, _nx, _ny, _ins, _ed = _rasterize_polygon_box(
                    _poly, coord, margin)
                if _ins is not None:
                    _m = _ins | (_ed <= margin - GRID_TIE_EPS)
                    if _m.any():
                        _gxs, _gys = _box_masked_cells(_gx0, _gy0, _nx, _m)
                        chunks.append(np.column_stack([_gxs, _gys]))
            continue
        gx, gy = coord.to_grid(pad.global_x, pad.global_y)
        hw, hh = pad.size_x / 2, pad.size_y / 2
        if pad.shape in ('circle', 'oval'):
            cr = min(hw, hh)
        elif pad.shape == 'roundrect':
            cr = getattr(pad, 'roundrect_rratio', 0.25) * min(pad.size_x,
                                                              pad.size_y)
        else:
            cr = 0
        cells = pad_blocked_cells_array(
            gx, gy, hw, hh, margin, config.grid_step, cr,
            off_x=pad.global_x - gx * coord.grid_step,
            off_y=pad.global_y - gy * coord.grid_step,
            rotation_deg=getattr(pad, 'rect_rotation', 0.0) or 0.0)
        if len(cells):
            chunks.append(cells)
    if not chunks:
        return np.empty((0, 2), dtype=np.int32)
    return np.concatenate(chunks)


def same_net_new_via_drill(config: GridRouteConfig, net_id: int) -> float:
    """Drill of a NEW via a search for `net_id` may drop (#1070): the run's
    via, or the net's own #530 geometry (``config.net_via_sizes``) when that is
    larger. The larger of the two, because one same-net ring is stamped and
    then read at every rung the net searches at -- its own rung, rung 0 when
    that rung is unpopulated, and the smaller #568 fab rung -- so sizing it
    for the biggest drill it guards is exact for that drill and conservative
    (never under-blocking) for the others."""
    drill = config.via_drill
    sizes = getattr(config, 'net_via_sizes', None)
    if sizes:
        own = sizes.get(net_id)
        if own:
            drill = max(drill, float(own[1]))
    return drill


def same_net_via_ring_mm(config: GridRouteConfig, net_id: int,
                         existing_drill: float) -> float:
    """Centre-to-centre distance (mm) a NEW via of `net_id` must keep from an
    EXISTING via of the same net whose drill is `existing_drill` (#1070).

    Two rules, and the larger binds:
      * copper: ``via_size + clearance`` -- the same-net via-via spacing every
        same-net ring has always kept, left exactly as it was;
      * drill:  ``(existing_drill + new_drill) / 2 + hole_to_hole`` -- the
        fab's drill-to-drill minimum, which KiCad applies to every pair of
        holes whatever their nets.
    On standard vias the copper rule is the larger (0.5/0.3, clearance 0.2,
    h2h 0.25: 0.70 vs 0.55), so the rings are unchanged there. On fine vias
    it is not (0.25/0.15, clearance 0.09, h2h 0.3: 0.34 vs 0.45).
    """
    ring = config.via_size + config.clearance
    h2h = getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0
    if h2h > 0 and (existing_drill or 0.0) > 0:
        ring = max(ring, (existing_drill + same_net_new_via_drill(config, net_id)) / 2.0
                   + h2h)
    return ring


def same_net_via_ring_cells(vias, net_id: int, config: GridRouteConfig,
                            coord: Optional[GridCoord] = None) -> np.ndarray:
    """(N, 2) int32 via-block cells keeping a NEW via of `net_id` off every
    via of that net in `vias` by ``same_net_via_ring_mm`` (#1070), measured
    from each via's TRUE centre: the ring grows by the via's sub-grid offset
    (issue #70 -- otherwise a route via lands a sub-cell too close to an
    off-grid BGA fanout via-in-pad). A cell is blocked when its distance is
    <= the radius, centre included. Rows repeat across overlapping vias on
    purpose: callers stamp them ref-counted, one count per via."""
    if coord is None:
        coord = GridCoord(config.grid_step)
    chunks = []
    for via in vias:
        if via.net_id != net_id:
            continue
        gx, gy = coord.to_grid(via.x, via.y)
        ring_mm = same_net_via_ring_mm(config, net_id,
                                       getattr(via, 'drill', 0.0) or 0.0)
        expansion = max(1.0, ring_mm * coord.inv_step)
        off_cells = math.hypot(via.x - gx * coord.grid_step,
                               via.y - gy * coord.grid_step) / coord.grid_step
        radius = expansion + off_cells
        rng = int(math.ceil(radius))
        radius_sq = radius * radius
        # Sweep item 3 (#625): integer-mask disc, one array per via instead
        # of one FFI call per cell.
        ax = np.arange(-rng, rng + 1, dtype=np.int32)
        EX, EY = np.meshgrid(ax, ax, indexing='ij')
        m = EX * EX + EY * EY <= radius_sq
        if m.any():
            chunks.append(np.column_stack([EX[m] + gx, EY[m] + gy])
                          .astype(np.int32))
    if not chunks:
        return np.empty((0, 2), dtype=np.int32)
    return chunks[0] if len(chunks) == 1 else np.concatenate(chunks)


def add_same_net_via_clearance(obstacles: GridObstacleMap, pcb_data: PCBData,
                                net_id: int, config: GridRouteConfig):
    """Block via placement (never track routing) near the net's own existing
    vias, at the larger of the copper via-via spacing and the drill
    hole-to-hole minimum (#1070, see same_net_via_ring_mm).

    The ring is stamped into the run's via map and MIRRORED into every
    POPULATED rung map (the #568 small rung, the #530 per-net rungs; see
    populated_via_rungs): a search at another rung reads only that rung's map
    for dynamic copper, so without the mirror a net routed at its own via
    class saw no same-net ring at all. Callers stamp CLONED per-route maps, so
    nothing has to be removed afterwards.
    """
    coord = GridCoord(config.grid_step)

    # #581: keep every new via off this net's own SMD pads when the board
    # carries an active same-net pad via clearance. Callers of this function
    # stamp CLONED per-route maps (Phase 3 taps, the non-incremental builder),
    # so no balanced removal is needed. MIRROR into the small-rung map (#568):
    # a rung-1 search consults ONLY blocked_vias_small for dynamic copper, so
    # without the mirror it drops a small fab-rung via straight into the pad
    # this keep-out exists to protect (neo6502: 0.45mm vias in R14/U6 pads).
    _pad_cells = same_net_pad_via_keepout_cells(pcb_data, net_id, config)
    if len(_pad_cells):
        obstacles.add_blocked_vias_batch(_pad_cells)
        # #1226: each per-net rung at ITS via (the keep-out is sized by the
        # via that may land), and only rungs that hold copper -- the small
        # rung included, at the run's via. Mirroring it unconditionally
        # populated an unfrozen map's empty small rung with these cells ALONE,
        # and a rung-1 retry there then saw no base copper at all.
        try:
            _stamp_rungs_at_own_via(
                obstacles, config,
                lambda s, c: s.add_blocked_vias_batch(
                    same_net_pad_via_keepout_cells(pcb_data, net_id, c)),
                populated_only=True)
        except (AttributeError, NameError):
            pass

    # Same-net via spacing: only via placement is blocked (tracks may pass
    # through same-net vias).
    ring = same_net_via_ring_cells(pcb_data.vias, net_id, config, coord)
    if len(ring):
        obstacles.add_blocked_vias_batch(ring)
        for r in populated_via_rungs(obstacles):
            obstacles.add_blocked_vias_rung_batch(r, ring)


def populated_via_rungs(obstacles) -> List[int]:
    """The via-legality rungs >= 1 (the #568 small rung and the #530 per-net
    rungs) whose maps are POPULATED -- the only ones a same-net keep-out may
    be mirrored into (#1070).

    An unpopulated rung map is not "nothing blocked": is_via_blocked_rung
    falls back to rung 0 for it. Stamping a keep-out into one populates it
    with that keep-out ALONE, and a search at that rung then stops seeing every
    other via block the map carries (the net rescue's clone maps, for one,
    carry no small rung at all). A populated rung already carries the board's
    copper at its own via size, so the keep-out is added beside it. [] on a
    binary without the rung API (the rings then stay in rung 0 only)."""
    try:
        n = int(obstacles.rung_count())
    except Exception:                                          # noqa: BLE001
        return []
    out = []
    _has_active = hasattr(obstacles, 'rung_is_active')
    for r in range(1, n):
        try:
            if (_has_active and obstacles.rung_is_active(r)) or (not _has_active and obstacles.rung_len(r) > 0):
                out.append(r)
        except Exception:                                      # noqa: BLE001
            pass
    return out


def add_same_net_pad_drill_via_clearance(obstacles: GridObstacleMap, pcb_data: PCBData,
                                          net_id: int, config: GridRouteConfig):
    """Add via blocking near same-net pad drill holes (hole-to-hole clearance).

    This blocks via placement near through-hole pads on the same net,
    enforcing manufacturing hole-to-hole clearance even within a single net.
    New vias must maintain hole_to_hole_clearance from existing pad drill holes.

    IMPORTANT: The pad center itself is NOT blocked - the router can use existing
    through-hole pads for layer transitions without placing a new via. Only the
    area around the pad (within clearance distance) is blocked for new vias.
    """
    if config.hole_to_hole_clearance <= 0:
        return

    coord = GridCoord(config.grid_step)
    # #1070: the drill of the via this net's searches may drop (its own #530
    # geometry when larger than the run's), as the via ring above uses.
    new_drill = same_net_new_via_drill(config, net_id)

    pads = pcb_data.pads_by_net.get(net_id, [])
    for pad in pads:
        if pad.drill <= 0:
            continue  # SMD pad, no drill hole

        # Keep-out radius = (drill_radius) + (new_via_drill/2) + clearance, measured
        # to the drill's real CAPSULE axis (a milled slot is a capsule, not a round
        # hole -- pad.drill/2 as a plain circle mis-models it). mm-distance test (not
        # floored cells) so a via cannot land a sub-cell inside the hole-to-hole
        # minimum (issue #70 / #125). Round drills degenerate to the old centre test.
        (p1x, p1y), (p2x, p2y), prad = pad_drill_capsule(pad)
        required_dist = prad + new_drill / 2 + config.hole_to_hole_clearance
        gx, gy = coord.to_grid(pad.global_x, pad.global_y)  # pad centre = capsule midpoint
        step = config.grid_step
        half_len = math.hypot(p2x - p1x, p2y - p1y) / 2.0
        expand = coord.to_grid_dist_safe(required_dist + half_len) + 1  # ceil + 1-cell margin

        # Sweep item 3 (#625): broadcast the capsule distance over the offset
        # grid and batch the adds (was one scalar distance + one FFI call per
        # cell, per net per prepare). The multiply-squared kernel NOMINATES:
        # clearly-inside cells pass, cells within a few ULP of the strict
        # `< required_dist` boundary are re-judged with the scalar (its **2 =
        # libm pow rounds 1 ULP apart on rare values) -- identical cell set.
        ax = np.arange(-expand, expand + 1, dtype=np.int64)
        EX, EY = np.meshgrid(ax, ax, indexing='ij')
        exf, eyf = EX.ravel(), EY.ravel()
        cxs = (gx + exf) * step
        cys = (gy + eyf) * step
        dx_, dy_ = p2x - p1x, p2y - p1y
        len_sq = dx_ * dx_ + dy_ * dy_
        d2 = _pt_seg_d2_arr(cxs, cys, p1x, p1y, dx_, dy_, len_sq)
        req2 = required_dist * required_dist
        lo = req2 * (1 - 1e-12)
        hi = req2 * (1 + 1e-12)
        take = d2 < lo
        border = np.nonzero((d2 >= lo) & (d2 <= hi))[0]
        for i in border:
            take[i] = point_to_segment_distance(
                float(cxs[i]), float(cys[i]), p1x, p1y, p2x, p2y) < required_dist
        take &= ~((exf == 0) & (eyf == 0))  # keep the pad centre landable
        if take.any():
            _cells = np.column_stack([exf[take] + gx, eyf[take] + gy]).astype(np.int32)
            obstacles.add_blocked_vias_batch(_cells)
            # #1226: hole-to-hole is net-agnostic at the fab, and a net
            # searched at its own via reads only its rung -- mirror into the
            # POPULATED rungs as the same-net via ring above does (#1070).
            # Already sized for this net's own drill (new_drill), so the cells
            # are exact for its rung and conservative for any other.
            for _r in populated_via_rungs(obstacles):
                obstacles.add_blocked_vias_rung_batch(_r, _cells)


def get_same_net_through_hole_positions(pcb_data: PCBData, net_id: int,
                                        config: GridRouteConfig) -> Set[Tuple[int, int]]:
    """Get grid positions where this net already has a hole spanning all layers.

    A layer change at one of these cells needs NO new via: an existing through-hole
    pad OR an existing same-net via (fanout via-in-pad, a prior route's via, a board
    via) already connects the layers. The router reuses the hole (see the free-via
    override in the Rust router), and route conversion must SUPPRESS emitting its own
    via there -- otherwise it stacks a second, near-coincident via beside the existing
    one (an un-manufacturable hole-to-hole short). Each cell is to_grid(x, y), matching
    the free-via registration, so the suppressed cell is exactly where the router
    transitions.

    Args:
        pcb_data: PCB data with pads_by_net and vias
        net_id: Net ID to get hole positions for
        config: Grid routing config (for grid_step)

    Returns:
        Set of (gx, gy) grid coordinates where a same-net through-hole exists
    """
    coord = GridCoord(config.grid_step)
    positions = set()

    pads = pcb_data.pads_by_net.get(net_id, [])
    from kicad_parser import pad_is_plated_through
    for pad in pads:
        # pad_is_plated_through, NOT bare drill>0 (#328): a net-tied NPTH
        # mounting hole has no barrel -- suppressing a via there would ship a
        # broken layer transition.
        if pad_is_plated_through(pad):
            # Offset pads (#325): the reusable BARREL is at the hole anchor,
            # not the (possibly offset) copper centre.
            hx = getattr(pad, 'hole_x', None)
            hy = getattr(pad, 'hole_y', None)
            positions.add(coord.to_grid(hx if hx is not None else pad.global_x,
                                        hy if hy is not None else pad.global_y))
            # The COPPER-centre cell suppresses too (#335): endpoints -- and
            # therefore the router's layer transitions -- land on the copper
            # centre, and a plated pad's copper spans every layer, so a
            # transition there needs no via. For offset-drill pads the two
            # cells differ, and suppressing only the hole cell let the router
            # emit a via ON the pad copper within hole-to-hole of the offset
            # barrel (caravel U8.45 vdda / U8.36 UART8_RX).
            positions.add(coord.to_grid(pad.global_x, pad.global_y))

    # Existing same-net vias are reusable holes too (see free-via reuse). Without
    # this, only the multipoint tap path augmented the set, so the Phase-1 main edge
    # and single-ended routes dropped a duplicate via onto an existing via-in-pad.
    # NOT a blind/micro via whose copper stops short of the stack: a layer
    # change there joins only the layers it spans (same_net_partial_via_spans).
    for via in pcb_data.vias:
        if via.net_id == net_id and not via_stops_short(via, pcb_data):
            positions.add(coord.to_grid(via.x, via.y))

    return positions


def via_stops_short(via, pcb_data) -> bool:
    """Is this a via KiCad types blind/buried/micro whose copper misses at
    least one of the board's copper layers? Such a via is NOT a reusable hole
    for an arbitrary layer change (found reviewing #1268): the router rode an
    F.Cu->In1.Cu microvia to B.Cu at zero cost and emitted no via."""
    from geometry_utils import PARTIAL_VIA_TYPES, via_copper_layers
    if getattr(via, 'via_type', 'through') not in PARTIAL_VIA_TYPES:
        return False
    cu = list(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers',
                      None) or ['F.Cu', 'B.Cu'])
    return len(via_copper_layers(via, cu)) < len(cu)


def same_net_partial_via_spans(pcb_data, net_id: int,
                               config: GridRouteConfig) -> Dict[Tuple[int, int], frozenset]:
    """{(gx, gy): copper layer names} for this net's vias that stop short of
    the stack (`via_stops_short`). A layer change at such a cell rides the via
    only between two layers of its span; any other layer change there needs a
    via of its own. Stacked partial vias at one cell pool their spans."""
    from geometry_utils import via_copper_layers
    coord = GridCoord(config.grid_step)
    cu = list(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers',
                      None) or ['F.Cu', 'B.Cu'])
    spans: Dict[Tuple[int, int], frozenset] = {}
    for via in pcb_data.vias:
        if via.net_id == net_id and via_stops_short(via, pcb_data):
            cell = coord.to_grid(via.x, via.y)
            spans[cell] = spans.get(cell, frozenset()) | frozenset(
                via_copper_layers(via, cu))
    return spans


def _batch_cells_one_layer(obstacles, cells_xy: "np.ndarray", layer_idx: int,
                           blocked_cells=None, sink=None):
    """Block an (N, 2) array of cells on one layer via the batch API.

    ``sink`` (a {layer_idx: [arrays]} dict) DEFERS the Rust call: the caller
    accumulates every pad's cells and stamps once per layer at the end. Same
    row multiset per layer, so the refcounts land identically whether the rows
    arrive split or joined -- the argument the 2026-08-14 FFI batching pass
    already made for the segment and via loops. Pads were the loop it missed.
    """
    if len(cells_xy) == 0:
        return
    if sink is not None:
        sink.setdefault(layer_idx, []).append(cells_xy)
    elif ((type(obstacles) is GridObstacleMap or isinstance(obstacles, _StaticStampProxy))
          and isinstance(layer_idx, int) and 0 <= layer_idx < 0x7FFF_FFFF
          and hasattr(obstacles, 'add_blocked_cells_layer_batch')):
        obstacles.add_blocked_cells_layer_batch(
            np.ascontiguousarray(cells_xy, dtype=np.int32), int(layer_idx)
        )
    else:
        rows = np.empty((len(cells_xy), 3), dtype=np.int32)
        rows[:, :2] = cells_xy
        rows[:, 2] = layer_idx
        obstacles.add_blocked_cells_batch(np.ascontiguousarray(rows))
    if blocked_cells is not None:
        blocked_cells[layer_idx].update(map(tuple, cells_xy.tolist()))


def _flush_cell_sink(obstacles, sink):
    """Stamp everything a ``sink`` accumulated: one Rust call per layer."""
    use_layer_fast = (
        (type(obstacles) is GridObstacleMap or isinstance(obstacles, _StaticStampProxy))
        and hasattr(obstacles, 'add_blocked_cells_layer_batch')
    )
    for layer_idx, arrs in sorted(sink.items()):
        spans = [a for a in arrs if len(a) and a.ndim == 2 and a.shape[1] == 3]
        pts = [a for a in arrs if len(a) and a.ndim == 2 and a.shape[1] == 2]
        if spans:
            sp = np.concatenate(spans) if len(spans) > 1 else spans[0]
            rows4 = np.empty((len(sp), 4), dtype=np.int32)
            rows4[:, :3] = sp
            rows4[:, 3] = layer_idx
            obstacles.add_blocked_cell_spans_batch(np.ascontiguousarray(rows4))
        if pts:
            cells = np.concatenate(pts) if len(pts) > 1 else pts[0]
            if use_layer_fast:
                obstacles.add_blocked_cells_layer_batch(
                    np.ascontiguousarray(cells, dtype=np.int32), layer_idx)
            else:
                rows = np.empty((len(cells), 3), dtype=np.int32)
                rows[:, :2] = cells
                rows[:, 2] = layer_idx
                obstacles.add_blocked_cells_batch(np.ascontiguousarray(rows))
    sink.clear()


def _batch_vias(obstacles, vias_xy: "np.ndarray", blocked_vias=None, sink=None):
    """Block an (N, 2) array of via positions via the batch API.

    ``sink`` (a list) defers the Rust call -- see _batch_cells_one_layer."""
    if len(vias_xy) == 0:
        return
    if sink is not None:
        sink.append(vias_xy)
    else:
        obstacles.add_blocked_vias_batch(np.ascontiguousarray(vias_xy.astype(np.int32)))
    if blocked_vias is not None:
        blocked_vias.update(map(tuple, vias_xy.tolist()))


def _flush_via_sink(obstacles, sink):
    """Stamp everything a via ``sink`` accumulated: one Rust call."""
    if sink:
        allv = np.concatenate(sink) if len(sink) > 1 else sink[0]
        obstacles.add_blocked_vias_batch(np.ascontiguousarray(allv.astype(np.int32)))
        del sink[:]




def _add_segment_obstacle(obstacles: GridObstacleMap, seg, coord: GridCoord,
                          layer_idx: int, expansion_mm: float, via_block_mm: float,
                          blocked_cells: List[Set[Tuple[int, int]]] = None,
                          blocked_vias: Set[Tuple[int, int]] = None):
    """Add a segment as obstacle: an exact point-to-segment (capsule) keep-out
    measured from the TRUE float segment -- the track keep-out at `expansion_mm`
    and the via keep-out at `via_block_mm`. Matches the obstacle cache
    (`segment_blocked_cells_array`, issue #70/B); replaced the square/bresenham
    stamp that over-reached sqrt(2) in diagonal corners (#197) and under-covered
    off-grid lines (#173).

    Args:
        obstacles: The obstacle map to add to
        seg: Segment object with start_x, start_y, end_x, end_y
        coord: GridCoord for coordinate conversion
        layer_idx: Layer index for track blocking
        expansion_mm: track keep-out distance (mm) from the segment centreline
        via_block_mm: via keep-out distance (mm) from the segment centreline
        blocked_cells: Optional per-layer sets to collect blocked cells for visualization
        blocked_vias: Optional set to collect blocked via positions for visualization
    """
    cells = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                        seg.end_x, seg.end_y, expansion_mm, coord.grid_step)
    _batch_cells_one_layer(obstacles, cells, layer_idx, blocked_cells)

    vias = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                       seg.end_x, seg.end_y, via_block_mm, coord.grid_step)
    _batch_vias(obstacles, vias, blocked_vias)


def _via_track_expansion_per_layer(via_size: float, config: GridRouteConfig,
                                   coord: GridCoord, clearance: float,
                                   extra_clearance: float = 0.0):
    """Per-layer via->track keep-out radius (cells): a via blocks tracks on EACH
    layer at THAT layer's routing-side reserve width (#156: nominal for the
    single-ended engine, where impedance/power extra width rides the routed
    net's own track_margin; the full layer width for the diff engine). Replaces
    a single max_track_width value, which over-covered thinner layers and
    double-counted the router's per-net track_margin for wide nets. Matches the
    cache (_collect_via_obstacles) and the segment stamp.

    #498: `clearance` is the caller's net/class-resolved fallback; each layer
    a .kicad_dru rule covers uses the rule value instead (the via meets that
    layer's copper ON that layer). Add/remove twins share this helper, so the
    per-layer values cannot desync ref-counts."""
    return [max(1, coord.to_grid_dist_safe(
                via_size / 2 + config.route_reserve_width(layer) / 2
                + config.layer_clearance(layer, clearance) + extra_clearance))
            for layer in config.layers]


def _add_via_obstacle(obstacles: GridObstacleMap, via, coord: GridCoord,
                      num_layers: int, via_track_expansion_grid, via_via_expansion_grid: int,
                      diagonal_margin: float = 0.0,
                      blocked_cells: List[Set[Tuple[int, int]]] = None,
                      blocked_vias: Set[Tuple[int, int]] = None,
                      routing_layers=None,
                      cell_sink=None, via_sink=None):
    """Add a via as obstacle to the map.

    Args:
        via_track_expansion_grid: Either a single int (same for all layers) or a list of ints
                                 (per-layer expansion) for impedance-controlled routing.
        diagonal_margin: Extra margin (in grid units) for track blocking to catch diagonal
                        segments that pass between grid points. Use 0.25 for single-ended routing.
        blocked_cells: Optional per-layer sets to collect blocked cells for visualization
        blocked_vias: Optional set to collect blocked via positions for visualization
    """
    gx, gy = coord.to_grid(via.x, via.y)
    center = np.array([gx, gy], dtype=np.int32)

    # Sub-grid offset: an off-grid via (e.g. a BGA fanout via-in-pad whose ball
    # centre is not on the routing grid) has its blocked region centred on the
    # ROUNDED cell, so foreign copper that clears the rounded centre still grazes
    # the TRUE centre by up to the offset. Grow every blocking radius by this
    # offset (in cells) so the blocked disc covers the real via position. On-grid
    # vias (router-placed, at to_float of a cell) have offset ~0 and are unchanged,
    # so routability is barely perturbed -- only off-grid pre-existing vias expand.
    off_cells = math.hypot(via.x - gx * coord.grid_step,
                           via.y - gy * coord.grid_step) / coord.grid_step

    span = via_span_layer_indices(via, routing_layers, num_layers)
    # Batched rasterization (issue #35) - emits the same cell multiset as the
    # per-cell loops it replaces (each layer gets the full circle pattern).
    if isinstance(obstacles, _RungViaSink):
        pass   # #1226 rung re-run: via cells only (track cells do not depend on the via)
    elif isinstance(via_track_expansion_grid, list):
        # Per-layer blocking (impedance-controlled routing); reuse shifted cell
        # array across layers that share the same expansion (common 8L case).
        _cells_by_exp = {}
        for layer_idx in span:
            layer_expansion = via_track_expansion_grid[layer_idx]
            cells = _cells_by_exp.get(layer_expansion)
            if cells is None:
                radius = layer_expansion + diagonal_margin + off_cells
                effective_track_block_sq = radius ** 2
                track_block_range = int(math.ceil(radius))
                offs = circle_offsets(track_block_range, effective_track_block_sq)
                cells = center + offs
                _cells_by_exp[layer_expansion] = cells
            _batch_cells_one_layer(obstacles, cells, layer_idx, blocked_cells,
                                   sink=cell_sink)
    else:
        # Single value for all layers (legacy behavior)
        radius = via_track_expansion_grid + diagonal_margin + off_cells
        effective_track_block_sq = radius ** 2
        track_block_range = int(math.ceil(radius))
        offs = circle_offsets(track_block_range, effective_track_block_sq)
        cells = center + offs
        for layer_idx in span:
            _batch_cells_one_layer(obstacles, cells, layer_idx, blocked_cells,
                                   sink=cell_sink)

    # Block cells for via placement (also grown by the sub-grid offset).
    via_radius = via_via_expansion_grid + off_cells
    via_offs = circle_offsets(int(math.ceil(via_radius)), via_radius * via_radius)
    _batch_vias(obstacles, center + via_offs, blocked_vias, sink=via_sink)


class _RecordingObstacles:
    """Forwarding proxy that records the exact TRACK-cell batches a stamp
    adds to the map (via blocking passes through unrecorded). The recorded
    arrays are the precise multiset for a later balanced remove/re-add
    (net-tie corridor lift)."""

    def __init__(self, real):
        self._real = real
        self.cell_batches = []

    def add_blocked_cells_batch(self, cells):
        self.cell_batches.append(np.array(cells, copy=True))
        self._real.add_blocked_cells_batch(cells)

    def add_blocked_cell(self, gx, gy, layer):
        self.cell_batches.append(np.array([[gx, gy, layer]], dtype=np.int32))
        self._real.add_blocked_cell(gx, gy, layer)

    def merged_cells(self):
        if not self.cell_batches:
            return np.empty((0, 3), dtype=np.int32)
        return np.vstack(self.cell_batches).astype(np.int32)

    def __getattr__(self, name):
        return getattr(self._real, name)


# #625: cache of the expensive per-(own, partner) pad sampling below --
# the partner-minus-own bad region reduced to its boundary points. It is a
# pure function of the two pads' geometry (fine is a constant), yet it was
# recomputed inside EVERY build_base_obstacle_map call: ~48 s per pass on
# core64_logic's 14 custom-pad solder jumpers (2.16M point_to_pad_distance
# calls -> 134M segment distances), multiplied by every rescue-rung window,
# plane-finalize leg and reconcile sub-run rebuild -- hours of CPU on
# 1.5 mm jumpers. Keyed by pad identity + position + size so a GUI process
# that reloads an edited board never reuses stale samples. Value:
# (bad_x, bad_y, bad_keys) post-boundary-reduction, or None when the
# partner sampling found no in-pad points.
_TIE_PAIR_SAMPLE_CACHE: Dict[tuple, object] = {}


def _tie_pad_key(pad):
    polygons = tuple(tuple(map(tuple, poly)) for poly in (pad_copper_polygons(pad) or ()))
    return (pad.global_x, pad.global_y, pad.size_x, pad.size_y, pad.shape,
            pad.rect_rotation, getattr(pad, "roundrect_rratio", 0.0), polygons)


def _pt_seg_d2_arr(px, py, x1, y1, dx, dy, len_sq):
    """Squared point-to-segment distance over point arrays vs ONE segment --
    the point_to_segment_distance formula with its exact proj association
    (multiply-squared: nominate with it, judge borderline cells with the
    scalar, whose **2 is libm pow)."""
    if len_sq < 1e-10:
        ddx = px - x1
        ddy = py - y1
        return ddx * ddx + ddy * ddy
    t = np.clip(((px - x1) * dx + (py - y1) * dy) / len_sq, 0.0, 1.0)
    ddx = px - (x1 + t * dx)
    ddy = py - (y1 + t * dy)
    return ddx * ddx + ddy * ddy


def _pad_dist_le_batch(xs, ys, pad, tol):
    """Vectorized `point_to_pad_distance(x, y, pad) <= tol` over coordinate
    arrays -- the same geometry as check_drc's scalar (custom polygons,
    rounded/rect/circle/oval, rect_rotation frames), without the per-point
    Python. #625: the corridor sampler below ran the scalar ~2M times per
    cold pass (134M segment distances) -- ~44 s that this brings to ~1 s."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    polys = pad_copper_polygons(pad)
    if polys:
        out = np.zeros(xs.shape, dtype=bool)
        tol_sq = tol * tol
        for poly in polys:
            P = np.asarray(poly, dtype=np.float64)
            if len(P) < 2:
                continue
            x1, y1 = P[:, 0], P[:, 1]
            x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
            ex, ey = x2 - x1, y2 - y1
            len_sq = ex * ex + ey * ey
            # Chunk the (points x edges) broadcasts to bound temporaries.
            _B = 8192
            for s in range(0, xs.size, _B):
                px = xs[s:s + _B, None]
                py = ys[s:s + _B, None]
                # Even-odd ray cast, the scalar _point_in_poly comparisons
                # (its (i, j=i-1) vertex pairs are this same edge set).
                cond = (y1[None, :] > py) != (y2[None, :] > py)
                with np.errstate(divide='ignore', invalid='ignore'):
                    xint = ex[None, :] * (py - y1[None, :]) / (y2 - y1)[None, :] + x1[None, :]
                    crossing = cond & (px < xint)
                inside = (np.count_nonzero(crossing, axis=1) & 1).astype(bool)
                # Min point-segment distance over edges, the scalar
                # point_to_segment_distance formula (degenerate edge -> p1).
                apx = px - x1[None, :]
                apy = py - y1[None, :]
                with np.errstate(divide='ignore', invalid='ignore'):
                    t = np.clip((apx * ex[None, :] + apy * ey[None, :]) / len_sq[None, :],
                                0.0, 1.0)
                t = np.where(len_sq[None, :] < 1e-10, 0.0, t)
                ddx = apx - t * ex[None, :]
                ddy = apy - t * ey[None, :]
                d2 = (ddx * ddx + ddy * ddy).min(axis=1)
                out[s:s + _B] |= inside | (d2 <= tol_sq)
        return out
    # Rounded/rect/circle/oval path, the scalar point_to_pad_distance tail.
    if pad.shape in ('circle', 'oval'):
        corner_radius = min(pad.size_x, pad.size_y) / 2
    elif pad.shape == 'roundrect':
        corner_radius = pad.roundrect_rratio * min(pad.size_x, pad.size_y)
    else:
        corner_radius = 0.0
    x, y = xs, ys
    if pad.rect_rotation:
        rad = math.radians(pad.rect_rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        dx0 = xs - pad.global_x
        dy0 = ys - pad.global_y
        x = pad.global_x + dx0 * cos_r + dy0 * sin_r
        y = pad.global_y - dx0 * sin_r + dy0 * cos_r
    rel_x = np.abs(x - pad.global_x)
    rel_y = np.abs(y - pad.global_y)
    half_x, half_y = pad.size_x / 2, pad.size_y / 2
    dxe = np.maximum(0.0, rel_x - half_x)
    dye = np.maximum(0.0, rel_y - half_y)
    dist = np.sqrt(dxe * dxe + dye * dye)
    if corner_radius > 0:
        inner_x = half_x - corner_radius
        inner_y = half_y - corner_radius
        corner = (rel_x > inner_x) & (rel_y > inner_y)
        cdx = rel_x - inner_x
        cdy = rel_y - inner_y
        dist = np.where(
            corner,
            np.maximum(0.0, np.sqrt(cdx * cdx + cdy * cdy) - corner_radius),
            dist)
    return dist <= tol


_TIE_CORRIDOR_MEMO: "OrderedDict[tuple, dict]" = OrderedDict()


def _tie_corridor_key(pcb_data, config, coord):
    """Ordered tie members, geometry, and effective routing widths."""
    rows = []
    for fp in pcb_data.footprints.values():
        if not getattr(fp, 'net_tie_groups', None):
            continue
        by_num = {}
        for p in fp.pads:
            by_num.setdefault(p.pad_number, []).append(p)
        for group in fp.net_tie_groups:
            members = [p for num in group for p in by_num.get(num, [])]
            for own in members:
                if own.net_id == 0:
                    continue
                partners = [p for p in members if p.net_id not in (0, own.net_id)]
                if not partners:
                    continue
                half_w = (config.get_net_track_width(own.net_id, config.layers[0]) / 2
                          if hasattr(config, 'get_net_track_width')
                          else config.track_width / 2)
                rows.append((id(own), own.net_id, _tie_pad_key(own), half_w,
                             tuple((id(p), p.net_id, _tie_pad_key(p)) for p in partners)))
    return (tuple(rows), config.clearance, coord.grid_step)


def _compute_net_tie_corridors(pcb_data, config, coord):
    """Cache the packed lift and pricing masks for repeated rescue builds."""
    key = _tie_corridor_key(pcb_data, config, coord)
    hit = _TIE_CORRIDOR_MEMO.get(key)
    if hit is not None:
        _TIE_CORRIDOR_MEMO.move_to_end(key)
        return hit
    out = _compute_net_tie_corridors_impl(pcb_data, config, coord)
    for entry in out.values():
        entry['priced'] = _pack_tie_cells(entry['cells'] - entry.pop('safe_cells'))
        entry['cells'] = _pack_tie_cells(entry['cells'])
    _TIE_CORRIDOR_MEMO[key] = out
    while len(_TIE_CORRIDOR_MEMO) > 64:
        _TIE_CORRIDOR_MEMO.popitem(last=False)
    return out


def _pack_tie_cells(cells):
    """A corridor's (gx, gy) cells as sorted packed int64 keys."""
    return np.sort(np.fromiter(((gx << 32) + gy for gx, gy in cells),
                               dtype=np.int64, count=len(cells)))


def _unpack_tie_cells(keys):
    # Packing adds signed gy, so recover that low word before extracting gx.
    gy = keys.astype(np.int32).astype(np.int64)
    gx = (keys - gy) >> 32
    return list(zip(gx.tolist(), gy.tolist()))


def _compute_net_tie_corridors_impl(pcb_data, config, coord):
    """Per tied net: the (gx, gy) cells where KiCad's net-tie exemption lets
    that net's copper pass its PARTNER copper, plus the partner pad/net ids
    whose stamps the corridor may lift.

    KiCad (DRC_ENGINE::IsNetTieExclusion) waives a (track, partner) pair when
    the pair's deepest contact lies on the track's OWN pad of the group --
    shallower grazes of the same pair are then not re-flagged (the human
    cynthion escape leaves the sense tab with an 11um graze past the
    partner's edge, accepted by kicad-cli). Cell-level equivalent: a
    centerline cell is corridor-legal iff its copper disc cannot touch
    partner copper OUTSIDE the own pad --

        dist(cell, partner_minus_own_pad) >= track_half_width

    -- full overlap inside the own pad, graze-only passage beyond it, hard
    block anywhere the copper would reach partner copper off the own pad.
    The partner-minus-own region is sampled at 0.01mm (guard = one step).

    Returns {tied_net_id: {'cells': set[(gx,gy)], 'partner_pad_ids': set,
    'partner_net_ids': set}}.
    """
    corridors: Dict[int, dict] = {}
    fine = 0.01
    try:
        from check_drc import point_to_pad_distance
    except Exception:
        return corridors
    for fp in pcb_data.footprints.values():
        if not getattr(fp, 'net_tie_groups', None):
            continue
        by_num = {}
        for p in fp.pads:
            by_num.setdefault(p.pad_number, []).append(p)
        for group in fp.net_tie_groups:
            members = [p for num in group for p in by_num.get(num, [])]
            for own in members:
                if own.net_id == 0:
                    continue
                partners = [p for p in members if p.net_id not in (0, own.net_id)]
                if not partners:
                    continue
                half_w = (config.get_net_track_width(own.net_id, config.layers[0]) / 2
                          if hasattr(config, 'get_net_track_width')
                          else config.track_width / 2)
                entry = corridors.setdefault(
                    own.net_id, {'cells': set(), 'safe_cells': set(),
                                 'partner_pad_ids': set(),
                                 'partner_net_ids': set()})
                for partner in partners:
                    pex = partner.size_x / 2 + partner.size_y / 2
                    for _poly in (pad_copper_polygons(partner) or ()):
                        for _px, _py in _poly:
                            pex = max(pex, abs(_px - partner.global_x), abs(_py - partner.global_y))
                    x0, x1 = partner.global_x - pex, partner.global_x + pex
                    y0, y1 = partner.global_y - pex, partner.global_y + pex
                    # #625: the (bad_x, bad_y, bad_keys) sampling below is a
                    # pure function of the two pads -- serve repeat builds
                    # (rescue windows, finalize legs, reconcile sub-runs)
                    # from the cache instead of re-sampling ~63k points
                    # through custom-pad polygon distances every time.
                    _ck = (_tie_pad_key(own), _tie_pad_key(partner))
                    if _ck in _TIE_PAIR_SAMPLE_CACHE:
                        _cv = _TIE_PAIR_SAMPLE_CACHE[_ck]
                        if _cv is None:
                            continue
                        bad_x, bad_y, _bad_packed = _cv
                    else:
                        sx = np.arange(x0, x1 + fine, fine)
                        sy = np.arange(y0, y1 + fine, fine)
                        SX, SY = np.meshgrid(sx, sy)
                        SXf, SYf = SX.ravel(), SY.ravel()
                        in_p = _pad_dist_le_batch(SXf, SYf, partner, 1e-9)
                        if not in_p.any():
                            _TIE_PAIR_SAMPLE_CACHE[_ck] = None
                            continue
                        px, py = SXf[in_p], SYf[in_p]
                        out_o = ~_pad_dist_le_batch(px, py, own, 1e-9)
                        bad_x, bad_y = px[out_o], py[out_o]
                        # Memory: the dense cells x bad-points distance matrix hit
                        # GB-scale temporaries (a 1.5mm pad sampled at 0.01mm is
                        # ~20k points; 7GB footprint on hackrf's NT jumpers).
                        # Split the test: (a) a cell whose disc CENTER falls in
                        # the bad region fails by set membership (no distances
                        # needed); (b) for the rest, the nearest bad point is on
                        # the region BOUNDARY, so the distance matrix only needs
                        # boundary points -- identical results, ~100x smaller.
                        _bad_packed = None
                        if bad_x.size > 256:
                            _kx = np.round(bad_x / fine).astype(np.int64)
                            _ky = np.round(bad_y / fine).astype(np.int64)
                            # Interior = all 4 lattice neighbors present; test
                            # via packed int64 keys (np.isin) instead of 4 set
                            # probes per point. The packed key array replaces
                            # the old tuple set (item 13): its only other
                            # consumer, the center-in-region kill below, is
                            # an np.isin too.
                            _pk = (_kx << 32) + _ky
                            _bad_packed = np.sort(_pk)
                            _boundary = ~(np.isin(_pk + (1 << 32), _bad_packed)
                                          & np.isin(_pk - (1 << 32), _bad_packed)
                                          & np.isin(_pk + 1, _bad_packed)
                                          & np.isin(_pk - 1, _bad_packed))
                            bad_x, bad_y = bad_x[_boundary], bad_y[_boundary]
                        _TIE_PAIR_SAMPLE_CACHE[_ck] = (bad_x, bad_y, _bad_packed)
                    # Candidate cells: everything a stamp of this partner's
                    # copper could have blocked (bbox + keep-out reach + 1).
                    reach = half_w + config.clearance + coord.grid_step
                    gx0, gy0 = coord.to_grid(x0 - reach, y0 - reach)
                    gx1, gy1 = coord.to_grid(x1 + reach, y1 + reach)
                    xs = np.arange(gx0, gx1 + 1, dtype=np.int32)
                    ys = np.arange(gy0, gy1 + 1, dtype=np.int32)
                    GX, GY = np.meshgrid(xs, ys)
                    cxm = GX.ravel() * coord.grid_step
                    cym = GY.ravel() * coord.grid_step
                    if bad_x.size:
                        # Chunked min-distance: bounds the temporaries to
                        # ~chunk x boundary-points instead of one dense
                        # cells x points matrix.
                        thr = (half_w + fine) ** 2
                        ok = np.empty(cxm.shape, dtype=bool)
                        _B = 2048
                        for _s in range(0, cxm.size, _B):
                            d2 = ((cxm[_s:_s + _B, None] - bad_x[None, :]) ** 2 +
                                  (cym[_s:_s + _B, None] - bad_y[None, :]) ** 2).min(axis=1)
                            ok[_s:_s + _B] = d2 >= thr
                        if _bad_packed is not None:
                            # (a) center-in-region kill (boundary points alone
                            # under-measure distances for interior cells).
                            _ckx = np.round(cxm / fine).astype(np.int64)
                            _cky = np.round(cym / fine).astype(np.int64)
                            _inside = np.isin((_ckx << 32) + _cky, _bad_packed)
                            ok &= ~_inside
                    else:
                        ok = np.ones(cxm.shape, dtype=bool)
                    if not ok.any():
                        continue
                    entry['cells'].update(
                        zip(GX.ravel()[ok].tolist(), GY.ravel()[ok].tolist()))
                    # #667: cells whose CENTER lies on the OWN pad are the
                    # KiCad-waived approach (contact on the own pad); the
                    # rest of the corridor is the segment-level hazard band
                    # the #667 pricing steers away from. Uniform pricing was
                    # measured INERT (no gradient = no steering).
                    _on_own = _pad_dist_le_batch(cxm[ok], cym[ok], own, 1e-9)
                    if _on_own.any():
                        entry['safe_cells'].update(
                            zip(GX.ravel()[ok][_on_own].tolist(),
                                GY.ravel()[ok][_on_own].tolist()))
                    entry['partner_pad_ids'].add(id(partner))
                    entry['partner_net_ids'].add(partner.net_id)
    return {n: e for n, e in corridors.items() if e['cells']}


def _assemble_net_tie_lifts(corridors, recorded, layer_map):
    """{tied_net_id: [cell arrays]} -- for each tied net, the rows of the
    RECORDED tie-copper stamps (partner pads + partner nets' trunk copper)
    that fall inside that net's corridor. Exact subsets of what the base
    build added, so remove/re-add stays refcount-balanced."""
    lifts: Dict[int, List["np.ndarray"]] = {}
    if not corridors or not recorded:
        return lifts
    for net_id, entry in corridors.items():
        packed_cells = entry['cells']
        for kind, key, arr in recorded:
            if kind == 'pad' and key not in entry['partner_pad_ids']:
                continue
            if kind == 'net' and key not in entry['partner_net_ids']:
                continue
            if not len(arr):
                continue
            a = np.asarray(arr, dtype=np.int64)
            mask = np.isin((a[:, 0] << 32) + a[:, 1], packed_cells)
            if mask.any():
                lifts.setdefault(net_id, []).append(arr[mask])
    return lifts


def _add_pad_obstacle(obstacles: GridObstacleMap, pad, coord: GridCoord,
                      layer_map: Dict[str, int], config: GridRouteConfig,
                      extra_clearance: float = 0.0,
                      blocked_cells: List[Set[Tuple[int, int]]] = None,
                      blocked_vias: Set[Tuple[int, int]] = None,
                      clearance_override: float = None,
                      skip_cell=None,
                      cell_sink=None, via_sink=None):
    """Add a pad as obstacle to the map.

    Uses rectangular-with-rounded-corners pattern matching other pad blocking functions.

    Args:
        obstacles: The obstacle map to add to
        pad: Pad object with global_x, global_y, size_x, size_y, layers
        coord: GridCoord for coordinate conversion
        layer_map: Mapping of layer names to layer indices
        config: Routing configuration
        extra_clearance: Additional clearance to add
        blocked_cells: Optional per-layer sets to collect blocked cells for visualization
        blocked_vias: Optional set to collect blocked via positions for visualization
        clearance_override: If provided, use this clearance instead of config.clearance
        skip_cell: Optional (gx, gy) -> bool predicate; cells for which it returns
            True are left unblocked (used for connector-region exemptions)
    """
    gx, gy = coord.to_grid(pad.global_x, pad.global_y)
    # Sub-cell offset of the real pad center from its quantized cell, so blocking
    # is measured from the real center, not the grid cell (issue #70).
    off_x = pad.global_x - gx * coord.grid_step
    off_y = pad.global_y - gy * coord.grid_step
    half_width = pad.size_x / 2
    half_height = pad.size_y / 2
    clearance = clearance_override if clearance_override is not None else config.clearance
    # A pad's own local clearance (e.g. fiducial keep-clear rings) is a hard
    # keep-out floor -- honor it even when an inter-net effective-clearance
    # override was supplied (the main signal-routing loop always passes one),
    # so signal routes also stay outside it, not just plane copper.
    lc = getattr(pad, 'local_clearance', 0.0) or 0.0

    # #498 per-layer .kicad_dru rules: resolve the pair clearance PER LAYER (a
    # layer rule REPLACES the net/class fallback). A pad OVERRIDE then
    # REPLACES that, floored at rules.min_clearance -- KiCad returns before it
    # looks at a class or a rule (design_rules.override_clearance, measured on
    # KiCad 10). Layers sharing a resolved value share one rasterization, so a
    # board without rules or overrides takes exactly the old single-margin path.
    def _layer_clr(layer_name):
        return config.pad_override_clearance(
            config.layer_clearance(layer_name, clearance), pad)

    def _clr_groups(expanded):
        groups = {}
        for l in expanded:
            if l in layer_map:
                groups.setdefault(_layer_clr(l), []).append(layer_map[l])
        return groups

    def _via_clr(expanded):
        # A via barrel meets this pad's copper on every layer the pad carries
        # it -> stack max of the per-layer resolution.
        return max((_layer_clr(l) for l in expanded if l.endswith('.Cu')),
                   default=max(clearance, lc))

    if lc > clearance:
        clearance = lc

    # Custom comb/finger pads (issue #188): block the REAL copper polygon(s)
    # expanded by margin, leaving the finger channels open, instead of the
    # size_x x size_y bounding box (which fills the notches and the empty side of
    # an off-anchor pad, walling in the pads that route through them).
    pad_polys = pad_copper_polygons(pad)
    if pad_polys:
        expanded_layers = expand_pad_layers(pad.layers, config.layers)
        clr_groups = _clr_groups(expanded_layers)
        on_copper = any(l.endswith('.Cu') for l in expanded_layers)
        poly_corner_buffer, via_margin = polygon_pad_stamp_params(
            config, _via_clr(expanded_layers), extra_clearance)

        def _emit(poly, m, via_pass, layer_idxs=None):
            cached = _poly_pad_cells_cached(
                poly, coord, m, None if via_pass else poly_corner_buffer)
            if cached is None:
                return
            gxs, gys, pts = cached
            if skip_cell is not None:
                keep = np.fromiter(
                    (not skip_cell(int(gxs[i]), int(gys[i])) for i in range(gxs.size)),
                    dtype=bool, count=gxs.size)
                gxs = gxs[keep]; gys = gys[keep]
                if gxs.size == 0:
                    return
                pts = np.ascontiguousarray(np.column_stack([gxs, gys]), dtype=np.int32)
            if via_pass:
                _batch_vias(obstacles, pts, blocked_vias, sink=via_sink)
            else:
                if cell_sink is not None:
                    for li in layer_idxs:
                        cell_sink.setdefault(li, []).append(pts)
                else:
                    _block_cells_sel(obstacles, gxs, gys, layer_idxs)
                if blocked_cells is not None:
                    for li in layer_idxs:
                        if li < len(blocked_cells):
                            blocked_cells[li].update(zip(gxs.tolist(), gys.tolist()))

        if not (isinstance(obstacles, (_RungViaSink, _RungPassStampProxy)) and blocked_cells is None):   # #1226
            # Group copper layers by (resolved clearance, layer-specific polygons)
            # so single-spec pads share one rasterization while multilayer
            # trapezoid padstacks stamp each layer's own outline only on that layer.
            _track_groups = {}
            for _ln in expanded_layers:
                if _ln in layer_map:
                    _lpolys = pad_copper_polygons(pad, layer=_ln) or ()
                    _gkey = (_layer_clr(_ln), id(_lpolys))
                    _entry = _track_groups.get(_gkey)
                    if _entry is None:
                        _track_groups[_gkey] = [_layer_clr(_ln), _lpolys, [layer_map[_ln]]]
                    else:
                        _entry[2].append(layer_map[_ln])
            for _g_clr, _lpolys, _g_idxs in _track_groups.values():
                _tm = config.track_width / 2 + _g_clr + extra_clearance
                for poly in _lpolys:
                    _emit(poly, _tm, via_pass=False, layer_idxs=_g_idxs)
        if on_copper:
            for poly in pad_polys:
                _emit(poly, via_margin, via_pass=True)
        return

    # Compute corner radius based on pad shape:
    # - circle/oval: use min dimension to model as stadium/capsule shape
    # - roundrect: use the roundrect_rratio from pad
    # - rect: no rounding
    if pad.shape in ('circle', 'oval'):
        corner_radius = min(half_width, half_height)
    elif pad.shape == 'roundrect':
        corner_radius = pad.roundrect_rratio * min(pad.size_x, pad.size_y)
    else:
        corner_radius = 0

    # Expand wildcard layers like "*.Cu" to actual routing layers
    expanded_layers = expand_pad_layers(pad.layers, config.layers)

    # Diff pair routing (extra_clearance > 0) generates the P/N tracks as
    # sub-grid offsets from the centerline, which adds a few um of deviation
    # on top of grid discretization - use a larger corner buffer so diagonal
    # passes by round pads cannot shave below the clearance
    corner_buffer = config.grid_step * 0.75 if extra_clearance > 0 else None

    # Batched rasterization (issue #35): pad_blocked_cells_array produces the
    # exact cell set of iter_pad_blocked_cells (verified bit-identical). The
    # rare skip_cell path (per-cell Python predicate, used for connector
    # exemptions) filters the array with the same predicate.
    for g_clr, g_idxs in (() if (isinstance(obstacles, (_RungViaSink, _RungPassStampProxy)) and blocked_cells is None)   # #1226: vias only
                          else _clr_groups(expanded_layers).items()):
        cells = _pad_blocked_cells_cached(
            gx, gy, half_width, half_height,
            config.track_width / 2 + g_clr + extra_clearance,
            config.grid_step, corner_radius, corner_buffer,
            off_x, off_y, pad.rect_rotation)
        if skip_cell is not None and len(cells):
            keep = np.fromiter((not skip_cell(int(cx), int(cy)) for cx, cy in cells),
                               dtype=bool, count=len(cells))
            cells = cells[keep]
        for layer_idx in g_idxs:
            _batch_cells_one_layer(obstacles, cells, layer_idx, blocked_cells,
                                   sink=cell_sink)

    # Via blocking near pads - block vias if pad is on any copper layer
    if any(layer.endswith('.Cu') for layer in expanded_layers):
        via_margin = config.via_size / 2 + _via_clr(expanded_layers) + extra_clearance
        via_cells = _pad_blocked_cells_cached(
            gx, gy, half_width, half_height, via_margin,
            config.grid_step, corner_radius, corner_buffer,
            off_x, off_y, pad.rect_rotation)
        if skip_cell is not None and len(via_cells):
            keep = np.fromiter((not skip_cell(int(cx), int(cy)) for cx, cy in via_cells),
                               dtype=bool, count=len(via_cells))
            via_cells = via_cells[keep]
        _batch_vias(obstacles, via_cells, blocked_vias, sink=via_sink)


def _pad_via_keepout_cells(pad, coord: GridCoord, config: GridRouteConfig,
                           extra_clearance: float = 0.0):
    """The grid cells a via CENTER must avoid to clear `pad` (via half-size +
    clearance from the pad copper). Mirrors the via pass in _add_pad_obstacle so
    the keep-out geometry matches exactly. Returns an Nx2 int array, or None if the
    pad is on no copper layer (so it can't conflict with a through-via)."""
    expanded_layers = expand_pad_layers(pad.layers, config.layers)
    if not any(layer.endswith('.Cu') for layer in expanded_layers):
        return None
    gx, gy = coord.to_grid(pad.global_x, pad.global_y)
    off_x = pad.global_x - gx * coord.grid_step
    off_y = pad.global_y - gy * coord.grid_step
    half_width = pad.size_x / 2
    half_height = pad.size_y / 2
    # Cross-class clearance (PR392): price the keep-out at this pad net's KiCad
    # pairwise clearance. add/remove call this helper identically, so the derived
    # value is the same on both sides -> ref-counts stay balanced.
    clearance = config.obstacle_clearance(getattr(pad, 'net_id', 0))
    # #498: a via barrel meets the pad's copper on every layer it carries ->
    # stack max of the per-layer .kicad_dru resolution (fallback = the value
    # above on unruled layers).
    clearance = max((config.layer_clearance(l, clearance)
                     for l in expanded_layers if l.endswith('.Cu')),
                    default=clearance)
    # A pad override REPLACES the resolved value (floored at the board
    # minimum), it is not a floor on top of it -- KiCad semantics, measured.
    clearance = config.pad_override_clearance(clearance, pad)
    via_margin = config.via_size / 2 + clearance + extra_clearance
    pad_polys = pad_copper_polygons(pad)
    if pad_polys:
        chunks = []
        for poly in pad_polys:
            gx_lo, gy_lo, nx, ny, inside, edist = _rasterize_polygon_box(
                poly, coord, via_margin)
            if inside is None:
                continue
            mask = inside | (edist <= via_margin - GRID_TIE_EPS)
            if mask.any():
                gxs, gys = _box_masked_cells(gx_lo, gy_lo, nx, mask)
                chunks.append(np.column_stack([gxs, gys]))
        if not chunks:
            return np.empty((0, 2), dtype=np.int32)
        if len(chunks) == 1:
            return chunks[0]
        return np.unique(np.concatenate(chunks), axis=0)
    if pad.shape in ('circle', 'oval'):
        corner_radius = min(half_width, half_height)
    elif pad.shape == 'roundrect':
        corner_radius = pad.roundrect_rratio * min(pad.size_x, pad.size_y)
    else:
        corner_radius = 0
    corner_buffer = coord.grid_step * 0.75 if extra_clearance > 0 else None
    return pad_blocked_cells_array(gx, gy, half_width, half_height, via_margin,
                                   config.grid_step, corner_radius, corner_buffer,
                                   off_x, off_y, rotation_deg=pad.rect_rotation)


def add_pads_via_keepout(obstacles: GridObstacleMap, pads: list,
                         config: GridRouteConfig, extra_clearance: float = 0.0):
    """Stamp a VIA-ONLY keep-out (no track keep-out) around each pad, so the
    router won't DROP a via within clearance of it while tracks may still pass.

    Issue #241: the diff-pair obstacle map excludes BOTH pair nets, so a coupled
    pair's single-ended leg can't see the PARTNER net's pads and parks its
    layer-transition via on one (the /SYZYGY1.C2P_CLK leg via grazing C2P_CLK_N's
    J4.36 pad). Adding the partner pads as a via keep-out for the duration of leg
    routing makes the leg A* place that via clear of them, while the coupled trace
    still runs close. Ref-counted -> pair with remove_pads_via_keepout."""
    coord = GridCoord(config.grid_step)
    for pad in pads:
        cells = _pad_via_keepout_cells(pad, coord, config, extra_clearance)
        if cells is not None and len(cells):
            obstacles.add_blocked_vias_batch(np.ascontiguousarray(cells.astype(np.int32)))


def remove_pads_via_keepout(obstacles: GridObstacleMap, pads: list,
                            config: GridRouteConfig, extra_clearance: float = 0.0):
    """Undo add_pads_via_keepout (decrements the ref-counted via keep-out)."""
    coord = GridCoord(config.grid_step)
    for pad in pads:
        cells = _pad_via_keepout_cells(pad, coord, config, extra_clearance)
        if cells is not None and len(cells):
            obstacles.remove_blocked_vias_batch(np.ascontiguousarray(cells.astype(np.int32)))


# ============================================================================
# Line/clearance geometry helpers
# ============================================================================

def check_line_clearance(obstacles: GridObstacleMap,
                         x1: float, y1: float,
                         x2: float, y2: float,
                         layer_idx: int,
                         config: GridRouteConfig) -> bool:
    """Check if a line segment from (x1,y1) to (x2,y2) is clear of track obstacles on the given layer.

    Uses fine sampling (half grid step) to ensure complete coverage.
    Returns True if the path is clear, False if any cell is blocked.
    """
    coord = GridCoord(config.grid_step)

    dx = x2 - x1
    dy = y2 - y1
    length = (dx * dx + dy * dy) ** 0.5

    if length < 0.001:
        # Point check only
        gx, gy = coord.to_grid(x1, y1)
        return not obstacles.is_blocked(gx, gy, layer_idx)

    # Normalize direction
    dir_x = dx / length
    dir_y = dy / length

    # Sample at half grid step for better coverage
    step = config.grid_step / 2
    checked = set()

    dist = 0.0
    while dist <= length:
        x = x1 + dir_x * dist
        y = y1 + dir_y * dist
        gx, gy = coord.to_grid(x, y)

        if (gx, gy) not in checked:
            checked.add((gx, gy))
            if obstacles.is_blocked(gx, gy, layer_idx):
                return False

        dist += step

    return True


def add_connector_region_via_blocking(obstacles: GridObstacleMap,
                                       center_x: float, center_y: float,
                                       dir_x: float, dir_y: float,
                                       setback_distance: float,
                                       spacing_mm: float,
                                       config: GridRouteConfig,
                                       debug: bool = False):
    """Block vias in the connector region between stub center and setback position.

    The connector region extends from the stub center in the stub direction
    to the setback distance plus margin. This region needs to remain clear
    for the angled connector segments that will be added after routing.
    Vias in this region cause DRC errors due to conflicts with the turn segments.

    Args:
        obstacles: The obstacle map to add via blocking to
        center_x, center_y: Center point between P and N stubs (in mm)
        dir_x, dir_y: Normalized direction from stubs toward route
        setback_distance: Distance from stub center to route start (in mm)
        spacing_mm: Half-spacing between P and N tracks (in mm)
        config: Routing configuration
        debug: If True, print debug info about blocked region
    """
    coord = GridCoord(config.grid_step)

    # Block from stub center to setback + margin for via geometry
    # The margin accounts for via size and clearance requirements
    margin = config.via_size + config.clearance
    total_distance = setback_distance + margin

    # Corridor width should accommodate both P and N tracks plus clearance
    # The turn segments extend perpendicular to the stub direction
    corridor_half_width = spacing_mm + config.track_width / 2 + config.via_size / 2 + config.clearance

    # Perpendicular direction for corridor width
    perp_x = -dir_y
    perp_y = dir_x

    if debug:
        print(f"    Blocking corridor: center=({center_x:.2f},{center_y:.2f}), "
              f"dir=({dir_x:.2f},{dir_y:.2f}), dist={total_distance:.2f}mm, "
              f"half_width={corridor_half_width:.3f}mm")

    # Sample points along the connector region and block vias
    # Use half grid step for better coverage of diagonal corridors
    # (diagonal directions can miss grid cells when using full grid step)
    step = config.grid_step / 2
    dist = 0.0
    blocked_set = set()  # Track unique grid positions to avoid duplicates
    while dist <= total_distance:
        # Center of corridor at this distance
        cx = center_x + dir_x * dist
        cy = center_y + dir_y * dist

        # Block vias across the corridor width (also using half step for width)
        width_step = config.grid_step / 2
        width_steps = int(corridor_half_width / width_step) + 1
        for w in range(-width_steps, width_steps + 1):
            px = cx + perp_x * w * width_step
            py = cy + perp_y * w * width_step
            gx, gy = coord.to_grid(px, py)
            if (gx, gy) not in blocked_set:
                blocked_set.add((gx, gy))
                obstacles.add_blocked_via(gx, gy)

        dist += step

    if debug:
        print(f"    Blocked {len(blocked_set)} via positions")


def get_net_bounds(pcb_data: PCBData, net_ids: List[int], padding: float = 5.0) -> Tuple[float, float, float, float]:
    """Get bounding box around all the nets' components.

    Returns (min_x, min_y, max_x, max_y) in mm.
    """
    xs = []
    ys = []

    for net_id in net_ids:
        pads = pcb_data.pads_by_net.get(net_id, [])
        segments = [s for s in pcb_data.segments if s.net_id == net_id]

        for pad in pads:
            xs.append(pad.global_x)
            ys.append(pad.global_y)

        for seg in segments:
            xs.extend([seg.start_x, seg.end_x])
            ys.extend([seg.start_y, seg.end_y])

    if not xs or not ys:
        return (0, 0, 100, 100)

    return (min(xs) - padding, min(ys) - padding, max(xs) + padding, max(ys) + padding)


def draw_exclusion_zones_debug(config: GridRouteConfig,
                                unrouted_stubs: List[Tuple[float, float]] = None) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Get exclusion zone outline lines for User.5 layer debugging.

    Returns line segments for:
    - Circles around stub proximity zones
    - Rectangles around BGA exclusion zones (inner and outer with proximity radius)

    Args:
        config: Routing configuration with exclusion zone settings
        unrouted_stubs: List of (x, y) or (x, y, layer) tuples for stub positions

    Returns:
        List of ((x1, y1), (x2, y2)) line segment tuples
    """
    import math

    lines = []

    # Draw BGA exclusion zone rectangles and proximity rectangles
    prox_radius = config.bga_proximity_radius
    for zone in config.bga_exclusion_zones:
        min_x, min_y, max_x, max_y = zone[:4]
        # Draw inner rectangle (BGA zone itself)
        corners = [
            (min_x, min_y), (max_x, min_y),
            (max_x, max_y), (min_x, max_y)
        ]
        for i in range(4):
            x1, y1 = corners[i]
            x2, y2 = corners[(i + 1) % 4]
            lines.append(((x1, y1), (x2, y2)))

        # Draw outer rectangle (BGA zone expanded by proximity radius)
        if prox_radius > 0:
            outer_corners = [
                (min_x - prox_radius, min_y - prox_radius),
                (max_x + prox_radius, min_y - prox_radius),
                (max_x + prox_radius, max_y + prox_radius),
                (min_x - prox_radius, max_y + prox_radius)
            ]
            for i in range(4):
                x1, y1 = outer_corners[i]
                x2, y2 = outer_corners[(i + 1) % 4]
                lines.append(((x1, y1), (x2, y2)))

    # Draw stub proximity circles
    if unrouted_stubs and config.stub_proximity_radius > 0:
        radius = config.stub_proximity_radius
        num_segments = 16  # Circle approximation segments

        for stub in unrouted_stubs:
            cx, cy = stub[0], stub[1]

            # Draw circle as connected line segments
            for i in range(num_segments):
                angle1 = 2 * math.pi * i / num_segments
                angle2 = 2 * math.pi * (i + 1) / num_segments
                x1 = cx + radius * math.cos(angle1)
                y1 = cy + radius * math.sin(angle1)
                x2 = cx + radius * math.cos(angle2)
                y2 = cy + radius * math.sin(angle2)
                lines.append(((x1, y1), (x2, y2)))

    return lines

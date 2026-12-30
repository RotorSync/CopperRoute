"""
Obstacle map building for copper plane via placement and routing.

Provides functions to build obstacle maps for:
- Via placement (considering all layers)
- Single-layer routing (for via-to-pad traces)
"""
from __future__ import annotations

import math
from typing import List, Dict, Tuple, Optional

import numpy as np

from kicad_parser import PCBData, Pad, Segment
from net_queries import expand_pad_layers as _expand_pad_layers
from routing_config import GridRouteConfig, GridCoord
from routing_utils import iter_pad_blocked_cells, pad_blocked_cells_array, \
    segment_blocked_cells_array, segment_blocked_spans
from obstacle_map import (point_in_polygon, point_to_polygon_edge_distance,
                          add_user_keepout_obstacles, add_rule_area_keepout_obstacles,
                          block_via_cells_near_drills, block_track_cells_near_drills,
                          block_track_cells_near_override_pad_holes,
                          _pad_has_copper,
                          _rasterize_polygon_box, _box_masked_cells,
                          _scanline_inside_rows,
                          _banded_edge_distance_rows, _block_cells_on_layers,
                          _batch_cells_one_layer, _batch_vias, GRID_TIE_EPS)

import sys
import os
import routing_defaults as defaults
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'rust_router')))
import rust_alloc  # noqa: E402,F401  # issue #419: set MIMALLOC_PURGE_DELAY before grid_router loads
from grid_router import GridObstacleMap
try:
    from grid_router import (
        rasterize_cutout_cells_rs as _rasterize_cutout_cells_rs,
        board_edge_cell_mask_rs as _board_edge_cell_mask_rs,
        board_edge_blocked_cells_rs as _board_edge_blocked_cells_rs,
    )
except ImportError:
    _rasterize_cutout_cells_rs = None
    _board_edge_cell_mask_rs = None
    _board_edge_blocked_cells_rs = None
try:
    from grid_router import board_edge_blocked_spans_rs as _board_edge_blocked_spans_rs
except Exception:
    _board_edge_blocked_spans_rs = None
try:
    from grid_router import points_to_vertical_spans as _points_to_vertical_spans_rs
except Exception:
    _points_to_vertical_spans_rs = None


def _precompute_circle_offsets(radius_sq: float) -> np.ndarray:
    """Pre-compute circle offsets for a given squared radius.

    Returns numpy array of shape (N, 2) with (dx, dy) offsets.
    """
    radius_int = int(math.ceil(math.sqrt(radius_sq)))
    offsets = []
    for ex in range(-radius_int, radius_int + 1):
        for ey in range(-radius_int, radius_int + 1):
            if ex * ex + ey * ey <= radius_sq:
                offsets.append((ex, ey))
    return np.array(offsets, dtype=np.int32)


def _batch_block_circles_via(obstacles: GridObstacleMap, centers: List[Tuple[int, int]],
                              circle_offsets: np.ndarray):
    """Block via positions for multiple centers using batched operations."""
    if not centers:
        return
    if (type(obstacles) is GridObstacleMap
            and isinstance(circle_offsets, np.ndarray)
            and circle_offsets.ndim == 2 and circle_offsets.shape[1] == 2
            and circle_offsets.dtype == np.int32 and len(circle_offsets) > 0
            and hasattr(obstacles, 'add_blocked_vias_offsets_batch')):
        try:
            obstacles.add_blocked_vias_offsets_batch(
                centers, np.ascontiguousarray(circle_offsets)
            )
            return
        except (TypeError, OverflowError):
            pass
    centers_arr = np.array(centers, dtype=np.int32)  # (N, 2)
    # Broadcast: (N, 1, 2) + (1, K, 2) -> (N, K, 2) -> (N*K, 2)
    all_cells = (centers_arr[:, np.newaxis, :] + circle_offsets[np.newaxis, :, :]).reshape(-1, 2)
    obstacles.add_blocked_vias_batch(all_cells)


def _batch_block_circles_cell(obstacles: GridObstacleMap, centers: List[Tuple[int, int]],
                               circle_offsets: np.ndarray, layer_idx: int):
    """Block cells for multiple centers using batched operations."""
    if not centers:
        return
    if (type(obstacles) is GridObstacleMap
            and isinstance(layer_idx, int) and 0 <= layer_idx < 0x7FFF_FFFF
            and isinstance(circle_offsets, np.ndarray)
            and circle_offsets.ndim == 2 and circle_offsets.shape[1] == 2
            and circle_offsets.dtype == np.int32 and len(circle_offsets) > 0
            and hasattr(obstacles, 'add_blocked_circles_offsets_batch')):
        try:
            obstacles.add_blocked_circles_offsets_batch(
                centers, np.ascontiguousarray(circle_offsets), layer_idx
            )
            return
        except (TypeError, OverflowError):
            pass
    centers_arr = np.array(centers, dtype=np.int32)  # (N, 2)
    all_cells = (centers_arr[:, np.newaxis, :] + circle_offsets[np.newaxis, :, :]).reshape(-1, 2)
    layer_col = np.full((all_cells.shape[0], 1), layer_idx, dtype=np.int32)
    all_cells_3 = np.hstack([all_cells, layer_col])  # (N*K, 3)
    obstacles.add_blocked_cells_batch(all_cells_3)


def block_circle(obstacles: GridObstacleMap, cx: int, cy: int, radius_sq: float,
                 layer_idx: Optional[int] = None, via_mode: bool = False):
    """Block cells in a circular region.

    Args:
        obstacles: The obstacle map to update
        cx, cy: Center of the circle in grid coordinates
        radius_sq: Squared radius in grid units (avoids precision loss)
        layer_idx: Layer index for routing obstacles (ignored if via_mode=True)
        via_mode: If True, use add_blocked_via; if False, use add_blocked_cell
    """
    radius_int = int(math.ceil(math.sqrt(radius_sq)))
    for ex in range(-radius_int, radius_int + 1):
        for ey in range(-radius_int, radius_int + 1):
            if ex*ex + ey*ey <= radius_sq:
                if via_mode:
                    obstacles.add_blocked_via(cx + ex, cy + ey)
                else:
                    obstacles.add_blocked_cell(cx + ex, cy + ey, layer_idx)


def _point_in_pad_copper(pad: Pad, x: float, y: float, extra: float = 0.0) -> bool:
    """Return True if (x, y) lies within the pad's copper rectangle (rotation-aware).

    `extra` expands the pad bounds, e.g. by a via radius so that a via whose
    copper overlaps the pad edge still counts as touching.
    """
    dx = x - pad.global_x
    dy = y - pad.global_y
    # size_x/size_y are board-resolved; the rectangle's residual tilt is
    # rect_rotation (0 for orthogonal pads), not the total pad rotation.
    rot = math.radians(getattr(pad, 'rect_rotation', 0.0) or 0.0)
    cos_r = math.cos(rot)
    sin_r = math.sin(rot)
    lx = dx * cos_r + dy * sin_r
    ly = -dx * sin_r + dy * cos_r
    return (abs(lx) <= pad.size_x / 2 + extra and
            abs(ly) <= pad.size_y / 2 + extra)


def _points_in_pad_copper_mask(pad: Pad, xs, ys, extra=0.0):
    """Vectorized twin of _point_in_pad_copper: boolean mask over the point
    arrays (xs, ys). `extra` may be a scalar or a per-point array (e.g. via
    radius). Rotation-aware via the pad's residual rect_rotation."""
    dx = xs - pad.global_x
    dy = ys - pad.global_y
    rot = math.radians(getattr(pad, 'rect_rotation', 0.0) or 0.0)
    cos_r = math.cos(rot)
    sin_r = math.sin(rot)
    lx = dx * cos_r + dy * sin_r
    ly = -dx * sin_r + dy * cos_r
    return (np.abs(lx) <= pad.size_x / 2 + extra) & (np.abs(ly) <= pad.size_y / 2 + extra)


class _NetConnGraph:
    __slots__ = ("seg_adj", "via_at", "pad_at", "via_arrays", "seg_ends_by_layer")


# Cache of _NetConnGraph per net. _smd_pad_reaches_layer was rebuilding this
# whole same-net graph on EVERY call (794x / 22s on daisho); it depends only on
# (net_id, copper), so build it once and reuse across every pad of the net.
#
# #803: this had BOTH cache-invalidation bugs at once.
#
#   1. The token was COUNT-ONLY, justified by "copper only grows during routing,
#      so a count change is a real change". That is no longer true -- the
#      in-loop stub-debris trim REMOVES committed copper, and rip_up_net /
#      restore_net cycles do too. Remove k items and add k others and the token
#      is unchanged while the copper is completely different, so this returned a
#      graph describing copper that no longer exists. The same false assumption
#      in plane_pad_tap._tap_spatial_index put a rescue via through a foreign
#      track on glasgow_revC.
#   2. It was a MODULE-level dict keyed on id(pcb_data). CPython reuses ids
#      after GC, and make_local_window mints a short-lived PCBData per tap/
#      rescue, so a freed window's id is very likely to be handed to the next
#      one -- which then inherits its predecessor's graph. net_cost._cache_for
#      documents this exact hazard and the fix: hang the cache off the board,
#      so its lifetime is tied to the data it describes.
#
# Both are fixed below: the cache lives on the board, and the token is
# content-sensitive (summing element ids costs O(n), the same order as the
# rebuild it guards, and only replaces a hit that was silently wrong).


def _net_conn_graph(net_id: int, pcb_data: PCBData, inv_tol: float) -> "_NetConnGraph":
    segs, vias = pcb_data.segments, pcb_data.vias
    token = (len(segs), len(vias), inv_tol,
             id(segs), id(vias), sum(map(id, segs)), sum(map(id, vias)))
    store = getattr(pcb_data, '_net_graph_cache', None)
    if store is None:
        store = {}
        try:
            pcb_data._net_graph_cache = store
        except AttributeError:
            store = None          # slotted/exotic board: degrade to uncached
    hit = store.get(net_id) if store is not None else None
    if hit is not None and hit[0] == token:
        return hit[1]

    def pkey(x, y):
        return (round(x * inv_tol), round(y * inv_tol))

    if pcb_data.board_info and getattr(pcb_data.board_info, 'copper_layers', None):
        all_cu = [l for l in pcb_data.board_info.copper_layers if l.endswith('.Cu')]
    else:
        all_cu = ['F.Cu', 'B.Cu']

    # Segment adjacency + per-layer endpoint arrays (for vectorized pad seeding).
    seg_adj: Dict[Tuple, set] = {}
    seg_ends_tmp: Dict[str, Tuple[list, list, list]] = {}
    for s in pcb_data.segments:
        if s.net_id != net_id:
            continue
        k1 = (pkey(s.start_x, s.start_y), s.layer)
        k2 = (pkey(s.end_x, s.end_y), s.layer)
        seg_adj.setdefault(k1, set()).add(k2)
        seg_adj.setdefault(k2, set()).add(k1)
        xs, ys, ks = seg_ends_tmp.setdefault(s.layer, ([], [], []))
        xs.append(s.start_x); ys.append(s.start_y); ks.append(k1[0])
        xs.append(s.end_x);   ys.append(s.end_y);   ks.append(k2[0])

    def via_layers(v) -> List[str]:
        # Every layer for a through via whatever its pair; the run between the
        # ends of a typed blind/micro via (found reviewing #1268).
        from geometry_utils import via_copper_layers
        return via_copper_layers(v, all_cu) or all_cu

    via_at: Dict[Tuple, set] = {}
    vx, vy, vr, vkeys, vlayers = [], [], [], [], []
    for v in pcb_data.vias:
        if v.net_id != net_id:
            continue
        k = pkey(v.x, v.y)
        vl = via_layers(v)
        via_at.setdefault(k, set()).update(vl)
        vx.append(v.x); vy.append(v.y); vr.append(v.size / 2); vkeys.append(k); vlayers.append(vl)

    pad_at: Dict[Tuple, set] = {}
    for p in pcb_data.pads_by_net.get(net_id, []):
        k = pkey(p.global_x, p.global_y)
        if p.drill > 0:
            pad_at.setdefault(k, set()).update(all_cu)
        else:
            for pl in p.layers:
                if pl == '*.Cu':
                    pad_at.setdefault(k, set()).update(all_cu)
                elif pl.endswith('.Cu') and not pl.startswith('*'):
                    pad_at.setdefault(k, set()).add(pl)

    g = _NetConnGraph()
    g.seg_adj = seg_adj
    g.via_at = via_at
    g.pad_at = pad_at
    g.via_arrays = (np.asarray(vx, dtype=float), np.asarray(vy, dtype=float),
                    np.asarray(vr, dtype=float), vkeys, vlayers)
    g.seg_ends_by_layer = {
        L: (np.asarray(xs, dtype=float), np.asarray(ys, dtype=float), ks)
        for L, (xs, ys, ks) in seg_ends_tmp.items()
    }
    if store is not None:
        store[net_id] = (token, g)
    return g


def _smd_pad_reaches_layer(pad: Pad, target_layer: str, net_id: int,
                            pcb_data: PCBData, tolerance: float = 0.01) -> bool:
    """Return True if the SMD `pad` already has an electrical path to
    `target_layer` through existing same-net tracks, vias, and pads.

    Used by identify_target_pads to skip placing a stitching via for pads
    that the plane zone will already pick up via existing copper. The
    walk is over (position, layer) states:
      - Same-net segment endpoints connect their two states.
      - Same-net via positions connect all layers in the via's span.
      - Same-net through-hole pad positions connect all copper layers.

    The walk is seeded from the pad center AND from any same-net via or
    segment endpoint that lands inside the pad's copper (route_planes places
    in-pad stitching vias off-center, which previously went undetected and
    caused duplicate taps on re-runs, issue #104).
    """
    pad_layer = None
    for layer in pad.layers:
        if layer.endswith('.Cu') and not layer.startswith('*'):
            pad_layer = layer
            break
    if pad_layer is None:
        return False
    if pad_layer == target_layer:
        return True

    inv_tol = 1.0 / tolerance

    def pkey(x: float, y: float):
        return (round(x * inv_tol), round(y * inv_tol))

    # Same-net connectivity graph (built once per net + copper-state, cached).
    graph = _net_conn_graph(net_id, pcb_data, inv_tol)
    seg_adj = graph.seg_adj
    via_at = graph.via_at
    pad_at = graph.pad_at

    start = (pkey(pad.global_x, pad.global_y), pad_layer)
    visited = {start}
    queue = [start]

    # Seed from same-net copper that lands inside this pad's copper (vectorized):
    # - a via overlapping the pad connects the pad to all the via's layers
    # - a segment endpoint inside the pad (on the pad's layer) connects there
    vx, vy, vr, vkeys, vlayers = graph.via_arrays
    if len(vx):
        mask = _points_in_pad_copper_mask(pad, vx, vy, extra=vr)
        for i in np.nonzero(mask)[0]:
            for vl in vlayers[i]:
                state = (vkeys[i], vl)
                if state not in visited:
                    visited.add(state)
                    queue.append(state)
    seg_ends = graph.seg_ends_by_layer.get(pad_layer)
    if seg_ends is not None:
        ex, ey, ekeys = seg_ends
        mask = _points_in_pad_copper_mask(pad, ex, ey)
        for i in np.nonzero(mask)[0]:
            state = (ekeys[i], pad_layer)
            if state not in visited:
                visited.add(state)
                queue.append(state)

    while queue:
        pos, layer = queue.pop(0)
        if layer == target_layer:
            return True
        for nxt in seg_adj.get((pos, layer), ()):
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        for other_layer in via_at.get(pos, ()):
            nxt = (pos, other_layer)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
        for other_layer in pad_at.get(pos, ()):
            nxt = (pos, other_layer)
            if nxt not in visited:
                visited.add(nxt)
                queue.append(nxt)
    return False


def identify_target_pads(
    pcb_data: PCBData,
    net_id: int,
    plane_layer: str
) -> List[Dict]:
    """
    Identify pads that need via connections to the plane layer.

    Returns list of dicts with pad info and connection type:
    - "through_hole": Through-hole pad - can connect on any layer, no via needed
    - "direct": SMD pad on plane layer - zone connects directly, no via needed
    - "already_connected": SMD pad on another layer but already reaches the
       plane layer via existing tracks/vias/pads on the same net - no via needed
    - "via_needed": SMD pad on opposite layer with no existing path - needs via + trace
    """
    target_pads = []
    pads = pcb_data.pads_by_net.get(net_id, [])

    # A pad clearly outside the Edge.Cuts outline can never reach the plane
    # (the fill is clipped to the outline) and any via/trace drawn toward it
    # lands as board-edge DRC (issue #291, framework_dock GND). Classify it
    # off_board so no copper is drawn for it; callers report the count.
    from check_drc import make_off_board_test
    off_board = make_off_board_test(pcb_data.board_info)

    for pad in pads:
        if pad.sense:
            continue    # #1279: a sense pad joins its net at the join pad only
        if off_board is not None and off_board(pad.global_x, pad.global_y):
            target_pads.append({
                'pad': pad,
                'type': 'off_board',
                'needs_via': False,
                'needs_trace': False
            })
            continue
        # Check if pad has drill (through-hole)
        if pad.drill > 0:
            # Through-hole pad - directly connects to all layers including plane
            target_pads.append({
                'pad': pad,
                'type': 'through_hole',
                'needs_via': False,
                'needs_trace': False
            })
        elif plane_layer in _expand_pad_layers(pad.layers, [plane_layer]):
            # SMD pad on plane layer - direct zone connection
            target_pads.append({
                'pad': pad,
                'type': 'direct',
                'needs_via': False,
                'needs_trace': False
            })
        else:
            # SMD pad NOT on plane layer - needs via
            # Get the pad's actual layer for trace routing
            pad_layer = None
            for layer in pad.layers:
                if layer.endswith('.Cu') and not layer.startswith('*'):
                    pad_layer = layer
                    break

            # Skip placing a stitching via if the pad already has an
            # electrical path to the plane layer through existing same-net
            # tracks, vias, and through-hole pads.
            if _smd_pad_reaches_layer(pad, plane_layer, net_id, pcb_data):
                target_pads.append({
                    'pad': pad,
                    'type': 'already_connected',
                    'needs_via': False,
                    'needs_trace': False,
                    'pad_layer': pad_layer,
                })
            else:
                target_pads.append({
                    'pad': pad,
                    'type': 'via_needed',
                    'needs_via': True,
                    'needs_trace': True,  # May need trace if via can't be at pad center
                    'pad_layer': pad_layer
                })

    return target_pads


def _foreign_filled_graphic_interiors(pcb_data: PCBData, coord: GridCoord,
                                      exclude_net_id: int):
    """``[(layer, runs)]``: the interior cells of every FILLED copper
    graphic foreign to ``exclude_net_id`` (#1545), as the routing map stamps
    them (#1181, `obstacle_map.build_base_obstacle_map`) and in the form it
    stamps them: column runs ``(K, 3)`` [gx, gy_lo, gy_hi]
    (`obstacle_map.filled_graphic_interior_runs`, which keeps a board-level
    shape's runs between builds), a fresh array per shape.

    The perimeter is stamped with the other segments; the interior was free
    to these maps, so a tap or last-resort via landed wholly inside a filled
    graphic of another net. A shape is the net's own copper when it carries
    that net, or when its owner's own pads lift it for that net
    (`check_drc.filled_graphic_lift_nets`).
    """
    from check_drc import (filled_graphic_shapes, filled_graphic_lift_nets,
                           graphic_own_pad_nets)
    from obstacle_map import filled_graphic_interior_runs
    shapes = filled_graphic_shapes(pcb_data)
    if not shapes:
        return []
    fps = getattr(pcb_data, 'footprints', None) or {}
    own = (graphic_own_pad_nets(pcb_data)
           if any(sh.owner_ref for sh in shapes) else {})
    clip = getattr(pcb_data.board_info, 'board_bounds', None)
    out = []
    for sh in shapes:
        if sh.net_id and sh.net_id == exclude_net_id:
            continue
        if own and exclude_net_id in filled_graphic_lift_nets(sh, own, fps):
            continue
        runs = filled_graphic_interior_runs(pcb_data, coord, sh, clip)
        if len(runs):
            out.append((sh.layer, runs))
    return out


from clearance_core import effective_pair_clearance as _effective_pair_clearance


def _pair_or_obs_clr(config: GridRouteConfig, exclude_net_id: Optional[int],
                     other_net_id: int, layer: Optional[str] = None,
                     kind: str = 'layer', pcb_data: Optional[PCBData] = None) -> float:
    """Resolve foreign-item clearance via unified clearance_core."""
    return _effective_pair_clearance(
        config, pcb_data, exclude_net_id, other_net_id, layer=layer, kind=kind,
    )


def _pob_pad_cache_enabled() -> bool:
    import os as _os
    return str(_os.environ.get('KICAD_POB_PAD_CACHE', '1')).strip().lower() not in (
        '0', 'false', 'off', 'no',
    )


def _get_pob_pad_geom_cache(pcb_data, grid_step: float):
    """Per-grid-step static pad geometry cache stored on `pcb_data`.

    Returns None when disabled via `KICAD_POB_PAD_CACHE=0`.
    Each entry is keyed by `id(pad)` and validated against ALL live geometry
    fields (px, py, sx, sy, shape, rect_rotation, local_clearance,
    roundrect_rratio, layers), while pads with non-empty `polygons` always
    bypass the cache (Wave 53).
    """
    if not _pob_pad_cache_enabled():
        return None
    store = pcb_data.__dict__.get('_pob_pad_geom_cache')
    if not isinstance(store, dict):
        store = {}
        try:
            pcb_data._pob_pad_geom_cache = store
        except Exception:
            return None
    gcache = store.get(grid_step)
    if gcache is None:
        if len(store) >= 8:
            store.clear()
        gcache = {}
        store[grid_step] = gcache
    elif len(gcache) >= 16384:
        gcache.clear()
    return gcache


def build_via_obstacle_map(
    pcb_data: PCBData,
    config: GridRouteConfig,
    exclude_net_id: int,
    verbose: bool = True,
    same_net_pad_clearance: float = -1.0,
) -> GridObstacleMap:
    """
    Build obstacle map for via placement.

    Blocks:
    - Existing vias (all nets - via-via clearance)
    - Pads on all layers (except target net pads)
    - Tracks on all layers (except target net)
    - Board edge clearance
    - Through-hole pad drills (hole-to-hole clearance)

    Args:
        same_net_pad_clearance: If >= 0, also block target-net pads as via obstacles
            using this edge-to-edge clearance (in mm) in place of config.clearance.
            -1 (default) leaves same-net pads unblocked, allowing via-in-pad placement.
            When the caller leaves it negative, the config's own
            same_net_pad_clearance (#581: set from the route_planes flag or the
            persisted .kicad_pro record) applies — so every via map built from a
            config that carries the constraint honors it, including callers that
            never learned the parameter (repair_planes taps, the #562 finalize).
    """
    import time
    t_start = time.time()
    if same_net_pad_clearance is None or same_net_pad_clearance < 0:
        # #581 compat contract: only an ACTIVE (> 0) config value changes
        # behavior; an explicit caller-passed 0 above keeps its legacy meaning.
        _cfg_snpc = getattr(config, 'same_net_pad_clearance', -1.0)
        same_net_pad_clearance = _cfg_snpc if (_cfg_snpc is not None
                                               and _cfg_snpc > 0) else -1.0

    coord = GridCoord(config.grid_step)
    num_layers = len(config.layers)

    # Calculate grid dimensions for info
    board_bounds = pcb_data.board_info.board_bounds
    if board_bounds:
        min_x, min_y, max_x, max_y = board_bounds
        grid_w = int((max_x - min_x) / config.grid_step)
        grid_h = int((max_y - min_y) / config.grid_step)
        if verbose:
            print(f"  Grid: {grid_w} x {grid_h} = {grid_w * grid_h:,} cells (grid_step={config.grid_step}mm)")

    obstacles = GridObstacleMap(num_layers)

    # Half grid step cushion to account for grid discretization.
    grid_cushion = config.grid_step / 2

    # Add existing vias as obstacles (including same net - can't place a new via
    # too close to another). The via-to-via clearance is the EXISTING via's
    # radius + the NEW via's radius + clearance, so it must use each existing
    # via's ACTUAL size (issue #173, parity with route.py's add_vias_list_as_
    # obstacles). The old form used config.via_size for both radii, so a larger
    # existing via (e.g. a 0.5mm plane via vs a 0.3mm repair via) was under-
    # blocked and a new via could land within clearance of it. Group by actual
    # via size so each size gets its own keep-out disc.
    t0 = time.time()
    # #434: foreign vias are priced at config.obstacle_clearance(net_id) --
    # max(run clearance, their netclass clearance) -- so tap vias honor KiCad's
    # pairwise max(classA, classB); same-net vias keep the run clearance.
    # Group by (size, clearance); all-Default boards collapse to the old groups.
    # Rasterize around each existing via's TRUE float center (not its grid-
    # snapped cell) so diagonally off-grid vias cannot under-block by up to
    # grid_step/sqrt(2) - grid_step/2. Mirrors precompute_via_placement_obstacles
    # cell-for-cell so SharedViaMaps reference counting stays exact.
    # Wave 37D: Per-call memo for _pair_or_obs_clr (eliminates repeated net/layer clearance lookups).
    _has_lc = bool(getattr(config, "layer_clearances", None))
    _has_nc = bool(getattr(config, "net_clearances", None))
    _has_pw = bool(getattr(pcb_data, "_pairwise_clearances", None))
    _has_cp = bool(getattr(config, "coupled_pair_clearances", None))
    _has_tc = bool(getattr(config, "track_clearances", None))
    _ncf = getattr(config, "net_clearance_floor", None)
    _base_c = max(_ncf, config.clearance) if _ncf is not None else config.clearance
    _is_plain_cfg = (
        type(config) is GridRouteConfig
        and not _has_lc and not _has_nc and not _has_pw
        and not _has_cp and not _has_tc
    )
    _plain_clr = float(_base_c) if _is_plain_cfg else None

    _via_stack_clr_cache = {}
    _seg_layer_clr_cache = {}
    _same_net_stack_clr = float(config.clearance) if _is_plain_cfg else config.stack_clearance(config.clearance)

    def _cached_stack_clr(obs_nid: int) -> float:
        c = _via_stack_clr_cache.get(obs_nid)
        if c is None:
            c = _pair_or_obs_clr(config, exclude_net_id, obs_nid, kind='stack', pcb_data=pcb_data)
            _via_stack_clr_cache[obs_nid] = c
        return c

    def _cached_layer_clr(obs_nid: int, lyr: str) -> float:
        k = (obs_nid, lyr)
        c = _seg_layer_clr_cache.get(k)
        if c is None:
            c = _pair_or_obs_clr(config, exclude_net_id, obs_nid, layer=lyr, kind='layer', pcb_data=pcb_data)
            _seg_layer_clr_cache[k] = c
        return c

    if hasattr(obstacles, "stamp_plane_vias_exact"):
        _half_cfg_via = config.via_size / 2
        if _is_plain_cfg:
            _v_xyr = [
                (via.x, via.y,
                 via.size / 2 + _half_cfg_via + (
                     _same_net_stack_clr if via.net_id == exclude_net_id
                     else _plain_clr
                 ) + grid_cushion)
                for via in pcb_data.vias
            ]
        else:
            _v_xyr = [
                (via.x, via.y,
                 via.size / 2 + _half_cfg_via + (
                     _same_net_stack_clr if via.net_id == exclude_net_id
                     else _cached_stack_clr(via.net_id)
                 ) + grid_cushion)
                for via in pcb_data.vias
            ]
        if _v_xyr:
            obstacles.stamp_plane_vias_exact(_v_xyr, config.grid_step, GRID_TIE_EPS)
    else:
        _via_via_chunks = []
        for via in pcb_data.vias:
            _clr = (config.stack_clearance(config.clearance) if via.net_id == exclude_net_id
                    else _pair_or_obs_clr(config, exclude_net_id, via.net_id, kind='stack', pcb_data=pcb_data))
            gx, gy = coord.to_grid(via.x, via.y)
            r_mm = via.size / 2 + config.via_size / 2 + _clr + grid_cushion
            rg = coord.to_grid_dist_safe(r_mm) + 1
            r_sq = (r_mm - GRID_TIE_EPS) ** 2
            off = np.arange(-rg, rg + 1, dtype=np.int32)
            exg, eyg = np.meshgrid(off, off, indexing="ij")
            ddx = (gx + exg) * config.grid_step - via.x
            ddy = (gy + eyg) * config.grid_step - via.y
            mask = (ddx * ddx + ddy * ddy) <= r_sq
            if mask.any():
                _via_via_chunks.append(
                    np.column_stack([(gx + exg)[mask], (gy + eyg)[mask]]).astype(np.int32))
        if _via_via_chunks:
            _vv_all = (np.concatenate(_via_via_chunks) if len(_via_via_chunks) > 1
                       else _via_via_chunks[0])
            obstacles.add_blocked_vias_batch(np.ascontiguousarray(_vv_all, dtype=np.int32))
    if verbose:
        print(f"  Vias: {len(pcb_data.vias)} vias in {time.time() - t0:.2f}s")

    # Add existing segments as obstacles (via can't overlap with tracks on ANY layer)
    # Since vias span all layers, we must check segments on all copper layers, not just config.layers
    t0 = time.time()
    seg_count = 0
    if hasattr(obstacles, "stamp_plane_seg_capsules_via_direct"):
        _v_half = config.via_size / 2
        if not _has_lc and not _has_nc and not _has_pw:
            _s_xyr = [
                (s.start_x, s.start_y, s.end_x, s.end_y,
                 _v_half + s.width / 2 + _base_c + grid_cushion)
                for s in pcb_data.segments
                if s.net_id != exclude_net_id and s.layer.endswith(".Cu")
            ]
        else:
            _s_xyr = [
                (s.start_x, s.start_y, s.end_x, s.end_y,
                 _v_half + s.width / 2
                 + _cached_layer_clr(s.net_id, s.layer)
                 + grid_cushion)
                for s in pcb_data.segments
                if s.net_id != exclude_net_id and s.layer.endswith(".Cu")
            ]
        seg_count = len(_s_xyr)
        if _s_xyr:
            obstacles.stamp_plane_seg_capsules_via_direct(_s_xyr, coord.grid_step, GRID_TIE_EPS)
    else:
        _seg_via_arrs = []
        for seg in pcb_data.segments:
            if seg.net_id == exclude_net_id or not seg.layer.endswith(".Cu"):
                continue
            seg_expansion_mm = (config.via_size / 2 + seg.width / 2
                                + _pair_or_obs_clr(config, exclude_net_id, seg.net_id, layer=seg.layer, kind='layer', pcb_data=pcb_data)
                                + grid_cushion)
            _va = segment_blocked_spans(seg.start_x, seg.start_y,
                                        seg.end_x, seg.end_y,
                                        seg_expansion_mm, coord.grid_step)
            if len(_va):
                _seg_via_arrs.append(_va)
            seg_count += 1
        if _seg_via_arrs:
            _vall = (np.concatenate(_seg_via_arrs) if len(_seg_via_arrs) > 1
                     else _seg_via_arrs[0])
            obstacles.add_blocked_via_spans_batch(
                np.ascontiguousarray(_vall.astype(np.int32)))
    # #1545: a filled graphic's interior; a via spans the stack, so a shape
    # on any copper layer blocks it.
    for _layer, _runs in _foreign_filled_graphic_interiors(
            pcb_data, coord, exclude_net_id):
        if _layer.endswith('.Cu'):
            obstacles.add_blocked_via_spans_batch(_runs)
    if verbose:
        print(f"  Segments: {seg_count} tracks in {time.time() - t0:.2f}s")

    # Add pads as obstacles (excluding target net pads, unless same_net_pad_clearance >= 0)
    t0 = time.time()
    pad_count = 0
    if hasattr(obstacles, "stamp_plane_pads_exact"):
        _rust_pads = []
        _rp_append = _rust_pads.append
        _gstep = config.grid_step
        _inv_gs = coord.inv_step
        _v_half_p = config.via_size / 2
        _half_gs = _gstep / 2
        _round = round
        _gcache = _get_pob_pad_geom_cache(pcb_data, _gstep)
        _gcache_get = _gcache.get if _gcache is not None else None
        for net_id, pads in pcb_data.pads_by_net.items():
            is_target_net = (net_id == exclude_net_id)
            if is_target_net and same_net_pad_clearance < 0:
                continue
            pad_clearance = same_net_pad_clearance if is_target_net else None
            if pad_clearance is not None:
                _base_net_clr = pad_clearance
            elif _is_plain_cfg:
                _base_net_clr = _plain_clr
            else:
                _base_net_clr = _pair_or_obs_clr(config, exclude_net_id, net_id, pcb_data=pcb_data)
            _net_stack_clr = _plain_clr if _is_plain_cfg else None
            for pad in pads:
                pad_count += 1
                _lclr_p = getattr(pad, 'local_clearance', 0.0)
                _pl_raw = pad.layers or ()
                _has_polys = bool(getattr(pad, "polygons", None))
                if _has_polys:
                    clr = _base_net_clr
                    if pad_clearance is None:
                        if not _is_plain_cfg:
                            if _has_lc or _has_pw:
                                _pls = [l for l in _pl_raw if l.endswith(".Cu") and l != "*.Cu"]
                                if "*.Cu" in _pl_raw or not _pls:
                                    if _net_stack_clr is None:
                                        _net_stack_clr = _cached_stack_clr(net_id)
                                    clr = _net_stack_clr
                                else:
                                    clr = max(_cached_layer_clr(net_id, l) for l in _pls)
                            elif "*.Cu" in _pl_raw or not any(l.endswith(".Cu") for l in _pl_raw):
                                if _net_stack_clr is None:
                                    _net_stack_clr = _cached_stack_clr(net_id)
                                clr = _net_stack_clr
                        if _lclr_p:
                            clr = config.pad_override_clearance(clr, pad)
                    margin = _v_half_p + clr + _half_gs
                    _block_custom_pad_polys(obstacles, pad, coord, margin, via_mode=True)
                    continue

                px = pad.global_x
                py = pad.global_y
                sx = pad.size_x
                sy = pad.size_y
                sh = pad.shape
                _rot_p = pad.rect_rotation or 0.0
                _rr_p = (getattr(pad, 'roundrect_rratio', 0.0) or 0.0) if sh == "roundrect" else 0.0
                _pid = id(pad)
                _exact_nums_p = (
                    type(px) in (int, float) and type(py) in (int, float)
                    and type(sx) in (int, float) and type(sy) in (int, float)
                    and type(_rot_p) in (int, float) and type(_lclr_p) in (int, float)
                    and type(_rr_p) in (int, float)
                )
                _ent = _gcache_get(_pid) if (_gcache_get is not None and _exact_nums_p) else None
                if (_ent is not None
                        and _ent[0] == px and _ent[1] == py
                        and _ent[2] == sx and _ent[3] == sy
                        and _ent[4] == sh and _ent[5] == _rot_p
                        and _ent[6] == _lclr_p and _ent[7] == _rr_p
                        and _ent[8] == _pl_raw):
                    gx, gy, hw, hh, cr, _ox, _oy, _all_cu, _fb_cu, _via_cu, _rt_cu = (
                        _ent[9], _ent[10], _ent[11], _ent[12], _ent[13], _ent[14], _ent[15],
                        _ent[16], _ent[17], _ent[18], _ent[19]
                    )
                else:
                    gx = _round(px * _inv_gs)
                    gy = _round(py * _inv_gs)
                    hw = sx * 0.5
                    hh = sy * 0.5
                    if sh == "circle" or sh == "oval":
                        cr = hw if hw < hh else hh
                    elif sh == "roundrect":
                        cr = _rr_p * (sx if sx < sy else sy)
                    else:
                        cr = 0.0
                    _ox = _round(px - gx * _gstep, 9)
                    _oy = _round(py - gy * _gstep, 9)
                    _all_cu = False
                    _fb_cu = False
                    _via_list = []
                    _rt_list = []
                    _non_str = False
                    if type(_pl_raw) is list or type(_pl_raw) is tuple:
                        for _ly in _pl_raw:
                            if type(_ly) is not str:
                                _non_str = True
                                break
                            if _ly == "*.Cu":
                                _all_cu = True
                            elif _ly == "F&B.Cu":
                                _fb_cu = True
                                _via_list.append(_ly)
                            elif _ly == "F&B":
                                _fb_cu = True
                            elif _ly.endswith(".Cu"):
                                _via_list.append(_ly)
                                _rt_list.append(_ly)
                    else:
                        _non_str = True
                    _via_cu = None if _non_str else tuple(_via_list)
                    _rt_cu = None if _non_str else tuple(_rt_list)
                    if _gcache is not None and _exact_nums_p:
                        _gcache[_pid] = (
                            px, py, sx, sy, sh, _rot_p, _lclr_p, _rr_p,
                            list(_pl_raw) if type(_pl_raw) is list else _pl_raw,
                            gx, gy, hw, hh, cr, _ox, _oy,
                            _all_cu, _fb_cu, _via_cu, _rt_cu,
                        )
                clr = _base_net_clr
                if pad_clearance is None:
                    if not _is_plain_cfg:
                        if _via_cu is None:
                            if _has_lc or _has_pw:
                                _pls = [l for l in _pl_raw if l.endswith(".Cu") and l != "*.Cu"]
                                if "*.Cu" in _pl_raw or not _pls:
                                    if _net_stack_clr is None:
                                        _net_stack_clr = _cached_stack_clr(net_id)
                                    clr = _net_stack_clr
                                else:
                                    clr = max(_cached_layer_clr(net_id, l) for l in _pls)
                            elif "*.Cu" in _pl_raw or not any(l.endswith(".Cu") for l in _pl_raw):
                                if _net_stack_clr is None:
                                    _net_stack_clr = _cached_stack_clr(net_id)
                                clr = _net_stack_clr
                        else:
                            if _has_lc or _has_pw:
                                if _all_cu or not _via_cu:
                                    if _net_stack_clr is None:
                                        _net_stack_clr = _cached_stack_clr(net_id)
                                    clr = _net_stack_clr
                                else:
                                    clr = max(_cached_layer_clr(net_id, l) for l in _via_cu)
                            elif _all_cu or not _via_cu:
                                if _net_stack_clr is None:
                                    _net_stack_clr = _cached_stack_clr(net_id)
                                clr = _net_stack_clr
                    if _lclr_p:
                        clr = config.pad_override_clearance(clr, pad)
                margin = _v_half_p + clr + _half_gs
                _rp_append((gx, gy, hw, hh, margin, cr, _ox, _oy, _rot_p))
        if _rust_pads:
            obstacles.stamp_plane_pads_exact(_rust_pads, _gstep, None)
    else:
        for net_id, pads in pcb_data.pads_by_net.items():
            is_target_net = (net_id == exclude_net_id)
            if is_target_net and same_net_pad_clearance < 0:
                continue
            pad_clearance = same_net_pad_clearance if is_target_net else None
            for pad in pads:
                _add_pad_via_obstacle(obstacles, pad, coord, config, clearance_override=pad_clearance, exclude_net_id=exclude_net_id, pcb_data=pcb_data)
                pad_count += 1
    # #962: the target net's solder-paste OPENINGS, at the same clearance its
    # pads get. The pad loop above sees the declared pad; the opening can be
    # larger (esp_prog U2's F.Paste tab around an F.Cu-only pad 2) and a tap
    # or stitching via there sits in the paste. Only for a POSITIVE clearance,
    # as on the routing path (`same_net_pad_via_keepout_cells`): 0 keeps its
    # legacy meaning, the declared pad and nothing more.
    if exclude_net_id is not None and same_net_pad_clearance > 0:
        from obstacle_map import paste_aperture_keepout_cells
        _ap_cells = paste_aperture_keepout_cells(pcb_data, exclude_net_id, config,
                                                 same_net_pad_clearance)
        if len(_ap_cells):
            obstacles.add_blocked_vias_batch(np.ascontiguousarray(_ap_cells, dtype=np.int32))
    if verbose:
        print(f"  Pads: {pad_count} pads in {time.time() - t0:.2f}s")

    # Add board edge via blocking
    t0 = time.time()
    _add_board_edge_via_obstacles(obstacles, pcb_data, config)
    if verbose:
        print(f"  Board edge: {time.time() - t0:.2f}s")

    # Add hole-to-hole clearance blocking for existing drills
    t0 = time.time()
    _add_drill_hole_via_obstacles(obstacles, pcb_data, config, exclude_net_id)
    if verbose:
        print(f"  Drill holes: {time.time() - t0:.2f}s")

    # Keep stitching vias out of user-drawn keepouts (#27) and KiCad keep-out
    # rule areas (#25).
    add_user_keepout_obstacles(obstacles, pcb_data, config, coord, num_layers)
    add_rule_area_keepout_obstacles(obstacles, pcb_data, config)
    from net_keepouts import stamp_plane_obstacles as _nk_stamp_plane_v
    _nk_stamp_plane_v(obstacles, pcb_data, config, exclude_net_id,
                      list(config.layers), tracks=False, vias=True)
    # #1279: the target net's protected sense branches are foreign to it.
    from sense_branch import stamp_plane_obstacles
    stamp_plane_obstacles(obstacles, pcb_data, config, exclude_net_id,
                          config.layers, tracks=False)

    if verbose:
        print(f"  Total obstacle build: {time.time() - t_start:.2f}s")

    return obstacles


def _add_segment_via_obstacle(obstacles: GridObstacleMap, seg: Segment,
                               coord: GridCoord, expansion_mm: float):
    """Add a segment as via-blocking obstacle: an exact point-to-segment
    (capsule) keep-out from the TRUE float segment, shared with route.py's
    obstacle builder (issue #173). The previous bresenham stamp snapped the
    endpoints to the grid and walked integer cells, so an off-grid/diagonal
    segment's via keep-out under-covered sub-cell and a later via grazed it."""
    vias = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                       seg.end_x, seg.end_y, expansion_mm, coord.grid_step)
    _batch_vias(obstacles, vias)


from collections import OrderedDict as _POB_OrderedDict
_CUSTOM_PAD_POLY_CACHE = _POB_OrderedDict()
_CUSTOM_PAD_POLY_CACHE_MAX = 512
_CUSTOM_PAD_POLY_CACHE_MAX_BYTES = 8 * 1024 * 1024
_CUSTOM_PAD_POLY_CACHE_BYTES = [0]


def _block_custom_pad_polys(obstacles, pad, coord, margin, via_mode, layer_idx=None):
    """Block a custom comb/finger pad by its real copper polygon(s) expanded by
    `margin`, leaving the finger channels open instead of filling the bounding box
    (issue #188). Wave 38A: exact-float byte-budgeted LRU cache + single Rust batch stamp."""
    _step = float(coord.grid_step)
    _mkey = float(margin)
    for poly in pad.polygons:
        _pkey = (tuple((float(pt[0]), float(pt[1])) for pt in poly), _mkey, _step)
        pts = _CUSTOM_PAD_POLY_CACHE.get(_pkey)
        if pts is not None:
            _CUSTOM_PAD_POLY_CACHE.move_to_end(_pkey)
        else:
            gx_lo, gy_lo, nx, ny, inside, edist = _rasterize_polygon_box(poly, coord, margin)
            if inside is None:
                pts = np.empty((0, 2), dtype=np.int32)
            else:
                mask = inside | (edist <= margin - GRID_TIE_EPS)
                gxs, gys = _box_masked_cells(gx_lo, gy_lo, nx, mask)
                if len(gxs):
                    pts = np.ascontiguousarray(np.column_stack((gxs, gys)), dtype=np.int32)
                else:
                    pts = np.empty((0, 2), dtype=np.int32)
            pts.flags.writeable = False
            _nb = int(pts.nbytes)
            if _nb <= _CUSTOM_PAD_POLY_CACHE_MAX_BYTES:
                while (_CUSTOM_PAD_POLY_CACHE and (
                    len(_CUSTOM_PAD_POLY_CACHE) >= _CUSTOM_PAD_POLY_CACHE_MAX
                    or _CUSTOM_PAD_POLY_CACHE_BYTES[0] + _nb > _CUSTOM_PAD_POLY_CACHE_MAX_BYTES
                )):
                    _, _ev = _CUSTOM_PAD_POLY_CACHE.popitem(last=False)
                    _CUSTOM_PAD_POLY_CACHE_BYTES[0] = max(0, _CUSTOM_PAD_POLY_CACHE_BYTES[0] - int(_ev.nbytes))
                _CUSTOM_PAD_POLY_CACHE[_pkey] = pts
                _CUSTOM_PAD_POLY_CACHE_BYTES[0] += _nb
        if len(pts) == 0:
            continue
        if via_mode:
            if hasattr(obstacles, 'add_blocked_vias_batch'):
                obstacles.add_blocked_vias_batch(pts)
            else:
                for gx_i, gy_i in pts.tolist():
                    obstacles.add_blocked_via(gx_i, gy_i)
        else:
            if hasattr(obstacles, 'add_blocked_cells_layer_batch'):
                obstacles.add_blocked_cells_layer_batch(pts, layer_idx)
            else:
                for gx_i, gy_i in pts.tolist():
                    obstacles.add_blocked_cell(gx_i, gy_i, layer_idx)


def _add_pad_via_obstacle(obstacles: GridObstacleMap, pad: Pad,
                           coord: GridCoord, config: GridRouteConfig,
                           clearance_override: float = None,
                           exclude_net_id: Optional[int] = None,
                           pcb_data: Optional[PCBData] = None):
    """Add a pad as via blocking obstacle using rectangular shape with rounded corners.

    clearance_override: if not None, use this edge-to-edge clearance instead of
        config.clearance (used for same-net pads when same_net_pad_clearance is set).
    """
    gx, gy = coord.to_grid(pad.global_x, pad.global_y)
    half_width = pad.size_x / 2
    half_height = pad.size_y / 2
    # Add half grid step buffer to account for grid quantization errors.
    # Foreign pads are priced at their net's netclass clearance (#434).
    clearance = (_pair_or_obs_clr(config, exclude_net_id, pad.net_id, pcb_data=pcb_data)
                 if clearance_override is None else clearance_override)
    # #498: a via barrel meets the pad's copper on each layer the pad carries
    # it -> max over the per-layer resolution ('*.Cu' = the whole stack).
    # FOREIGN pads only: an explicit override (same-net pads) is not a KiCad
    # clearance pair and keeps its value.
    if clearance_override is None and (getattr(config, 'layer_clearances', None) or (pcb_data is not None and getattr(pcb_data, '_pairwise_clearances', None))):
        _pls = [l for l in (pad.layers or []) if l.endswith('.Cu') and l != '*.Cu']
        if '*.Cu' in (pad.layers or []) or not _pls:
            clearance = _pair_or_obs_clr(config, exclude_net_id, pad.net_id, kind='stack', pcb_data=pcb_data)
        else:
            clearance = max(_pair_or_obs_clr(config, exclude_net_id, pad.net_id, layer=l, kind='layer', pcb_data=pcb_data) for l in _pls)
    # Honor a per-pad local clearance override (fiducial keep-clear rings etc.)
    # unless an explicit same-net override was supplied.
    if clearance_override is None:
        # A pad override REPLACES the resolved value (KiCad, measured).
        clearance = config.pad_override_clearance(clearance, pad)
    margin = config.via_size / 2 + clearance + config.grid_step / 2
    if getattr(pad, 'polygons', None):
        _block_custom_pad_polys(obstacles, pad, coord, margin, via_mode=True)
        return
    # Corner radius based on pad shape (circle/oval use min dimension, roundrect uses rratio)
    if pad.shape in ('circle', 'oval'):
        corner_radius = min(half_width, half_height)
    elif pad.shape == 'roundrect':
        corner_radius = pad.roundrect_rratio * min(pad.size_x, pad.size_y)
    else:
        corner_radius = 0

    # Vectorized: pad_blocked_cells_array is the bit-identical twin of
    # iter_pad_blocked_cells (verified in tests/test_pad_offset_keepout.py), and
    # one add_blocked_vias_batch replaces a per-cell Python loop + per-cell Rust
    # call. This is the route.py obstacle-builder path (obstacle_map.py), which
    # the plane via map had not yet picked up (#225 -- ~38M scalar cell calls per
    # GND build on daisho).
    cells = pad_blocked_cells_array(gx, gy, half_width, half_height, margin,
                                    config.grid_step, corner_radius,
                                    off_x=pad.global_x - gx * coord.grid_step,
                                    off_y=pad.global_y - gy * coord.grid_step,
                                    rotation_deg=pad.rect_rotation)
    if len(cells):
        obstacles.add_blocked_vias_batch(cells)


def _is_rectangular_outline(board_outline: List[Tuple[float, float]],
                            board_bounds: Tuple[float, float, float, float],
                            tolerance: float = 0.1) -> bool:
    """Check if board outline is approximately rectangular.

    Returns True if every EDGE of the outline runs along one side of the
    bounding box (both of its endpoints within tolerance of that side).

    Testing the vertices alone (each on SOME side) passed every outline whose
    corners touch its box -- a trapezoid, a chamfered rectangle, a flat-top
    hexagon -- and its callers then stamped the rectangular edge band, which
    never models the slanted edges: the plane builders and every
    make_local_window map (net rescue, the oracle's straps, plane pad taps)
    routed a 72-degree trapezoid's copper up to and past the edge, while the
    main router's polygon band held --board-edge-clearance (#1290).
    """
    if not board_outline or len(board_outline) < 4:
        return False

    min_x, min_y, max_x, max_y = board_bounds
    sides = ((0, min_x), (0, max_x), (1, min_y), (1, max_y))
    n = len(board_outline)
    for i in range(n):
        a, b = board_outline[i], board_outline[(i + 1) % n]
        if not any(abs(a[axis] - v) < tolerance and abs(b[axis] - v) < tolerance
                   for axis, v in sides):
            return False
    return True


def _edge_band_grid(gmin_x: int, gmin_y: int, gmax_x: int, gmax_y: int, grid_margin: int):
    """Flattened (gx, gy) int32 arrays over the bounding box expanded by grid_margin."""
    gx_range = np.arange(gmin_x - grid_margin, gmax_x + grid_margin + 1, dtype=np.int32)
    gy_range = np.arange(gmin_y - grid_margin, gmax_y + grid_margin + 1, dtype=np.int32)
    gx_grid, gy_grid = np.meshgrid(gx_range, gy_range)
    return gx_grid.ravel(), gy_grid.ravel()


# #546 memory: entry caps for the two mask caches below. Both memoize pure
# functions of static geometry, so eviction is always safe -- an evicted key
# recomputes in milliseconds with the scanline/banded kernels. Before the
# caps, a full-board _edge_mask_cache entry stored ~108 MB (two 48 MB int32
# meshgrid flats that are pure functions of the window bounds, plus the 12 MB
# bool mask), and the clip-window-keyed cutout cache grew one entry set per
# distinct tap window for the whole run (crkbd: 172+ entries and climbing).
_EDGE_MASK_CACHE_MAX = 8       # masks (window grids shared separately)
_EDGE_GRID_CACHE_MAX = 2       # (gx_flat, gy_flat) meshgrids per window
_CUTOUT_CACHE_MAX = 512        # small per-cutout window entries
_CUTOUT_CACHE_MAX_BYTES = 128 * 1024 * 1024
# Wave 42A: Immutable-keyed bounded global read-only span caches shared across
# ephemeral `make_local_window` PCBData copies (eliminates per-window re-rasterization
# of static board outlines and cutouts across 1,000+ pad-tap windows).
_GLOBAL_EDGE_SPANS_LRU: Dict = {}
_GLOBAL_EDGE_SPANS_MAX = 32
_GLOBAL_EDGE_SPANS_MAX_BYTES = 16 * 1024 * 1024
_GLOBAL_CUTOUT_SPANS_LRU: Dict = {}
_GLOBAL_CUTOUT_SPANS_MAX = 64
_GLOBAL_CUTOUT_SPANS_MAX_BYTES = 16 * 1024 * 1024


def clear_pob_caches() -> None:
    """Clear module-level plane_obstacle_builder geometry/span caches (GitHub #42/#45)."""
    _CUSTOM_PAD_POLY_CACHE.clear()
    _CUSTOM_PAD_POLY_CACHE_BYTES[0] = 0
    _GLOBAL_EDGE_SPANS_LRU.clear()
    _GLOBAL_CUTOUT_SPANS_LRU.clear()


def _bounded_span_lru_put(cache: dict, key, arr, max_entries: int, max_bytes: int):
    if arr is not None:
        arr.setflags(write=False)
        if arr.nbytes > max_bytes:
            return
    _lru_put(cache, key, (arr,), max_entries)
    total = sum(v[0].nbytes for v in cache.values() if v[0] is not None)
    while total > max_bytes and cache:
        old_k = next(iter(cache))
        old_v = cache.pop(old_k)
        if old_v[0] is not None:
            total -= old_v[0].nbytes


def _rasterize_cutout_spans_cached(pcb_data, cutout_idx: int, cutout, coord: GridCoord,
                                   clearance: float, band_only: bool = False,
                                   clip_bounds=None):
    """Wave 42A: Immutable-keyed vertical-span twin of `_rasterize_cutout_cached`.
    Computes exact un-rounded geometry directly (never delegating to the rounded
    per-PCB cache) and returns read-only `(S, 3)` int32 `[gx, y_lo, y_hi]` spans."""
    if _points_to_vertical_spans_rs is None or len(cutout) < 3:
        return None
    try:
        poly_exact = tuple((float(pt[0]), float(pt[1])) for pt in cutout)
        cb_exact = (
            tuple(float(b) for b in clip_bounds)
            if clip_bounds is not None else None
        )
        key = (poly_exact, float(coord.grid_step), float(clearance), float(GRID_TIE_EPS),
               bool(band_only), cb_exact)
    except (TypeError, ValueError):
        return None
    hit = _lru_get(_GLOBAL_CUTOUT_SPANS_LRU, key)
    if hit is not None:
        return hit[0]
    cells = None
    _rs_ok = False
    if _rasterize_cutout_cells_rs is not None:
        try:
            cells = _rasterize_cutout_cells_rs(
                list(poly_exact), float(coord.grid_step), float(clearance),
                float(GRID_TIE_EPS), bool(band_only), cb_exact,
            )
            _rs_ok = True
        except (ValueError, TypeError, OverflowError):
            _rs_ok = False
    if not _rs_ok:
        c_gx_lo, c_gy_lo, c_nx, c_ny, c_inside, c_edge = _rasterize_polygon_box(
            cutout, coord, clearance, clip_bounds=clip_bounds)
        if c_inside is not None:
            _clr = clearance - GRID_TIE_EPS
            cmask = (c_edge < _clr) if band_only else (c_inside | (c_edge < _clr))
            cgx, cgy = _box_masked_cells(c_gx_lo, c_gy_lo, c_nx, cmask)
            cells = np.column_stack([cgx, cgy])
    if cells is None or len(cells) == 0:
        spans = np.empty((0, 3), dtype=np.int32)
    else:
        spans = _points_to_vertical_spans_rs(np.ascontiguousarray(cells, dtype=np.int32))
    _bounded_span_lru_put(
        _GLOBAL_CUTOUT_SPANS_LRU, key, spans,
        _GLOBAL_CUTOUT_SPANS_MAX, _GLOBAL_CUTOUT_SPANS_MAX_BYTES)
    return spans


def _lru_get(cache, key):
    """dict-as-LRU: move the hit to the ordered dict's end (most recent)."""
    hit = cache.get(key)
    if hit is not None and next(reversed(cache)) != key:
        del cache[key]
        cache[key] = hit
    return hit


def _lru_put(cache, key, value, cap):
    cache[key] = value
    while len(cache) > cap:
        del cache[next(iter(cache))]


def _edge_band_grid_cached(pcb_data, gmin_x, gmin_y, gmax_x, gmax_y,
                           grid_margin):
    """The flattened window meshgrid, shared across every edge-mask entry
    with the same window (it does not depend on outline or clearance)."""
    cache = getattr(pcb_data, '_edge_grid_cache', None)
    if cache is None:
        cache = {}
        pcb_data._edge_grid_cache = cache
    key = (gmin_x, gmin_y, gmax_x, gmax_y, grid_margin)
    hit = _lru_get(cache, key)
    if hit is None:
        hit = _edge_band_grid(gmin_x, gmin_y, gmax_x, gmax_y, grid_margin)
        _lru_put(cache, key, hit, _EDGE_GRID_CACHE_MAX)
    return hit


def _board_edge_cell_mask_cached(pcb_data, coord: GridCoord, board_outline,
                                 gmin_x: int, gmin_y: int, gmax_x: int,
                                 gmax_y: int, grid_margin: int,
                                 edge_clearance: float):
    """Memoized _board_edge_cell_mask, cached on pcb_data. The mask is a pure
    function of the (static) board outline, the grid, and the clearance band,
    yet every via/routing obstacle-map build re-rasterized it from scratch --
    171 identical ray-cast + edge-distance passes on scalenode_cm4's polygon
    outline (~1/3 of the whole route_planes step). Consumers only READ the
    returned arrays (boolean indexing / column_stack), so sharing is safe.

    #546 memory: the cache stores the MASK only (LRU-capped); the coordinate
    flats are a pure function of the window and come from the shared
    window-grid cache, so N clearance variants of one window no longer store
    N copies of the same 96 MB meshgrid."""
    cache = getattr(pcb_data, '_edge_mask_cache', None)
    if cache is None:
        cache = {}
        pcb_data._edge_mask_cache = cache
    # Outline identity in the key (same #490 lesson as _cutout_fingerprint):
    # the cache dict rides along on make_local_window's shallow copies, and
    # keys must never assume the caller's outline is the whole board's.
    if not board_outline:
        _ol_fp = None
    elif (len(board_outline[0]) > 0
          and isinstance(board_outline[0][0], (int, float, np.number))):
        _ol_fp = _cutout_fingerprint(board_outline)  # single ring
    else:
        _ol_fp = tuple(_cutout_fingerprint(o)        # #304 multi-outline
                       for o in board_outline)
    key = (_ol_fp, round(coord.grid_step, 9), gmin_x, gmin_y, gmax_x, gmax_y,
           grid_margin, round(edge_clearance, 9))
    gx_flat, gy_flat = _edge_band_grid_cached(
        pcb_data, gmin_x, gmin_y, gmax_x, gmax_y, grid_margin)
    mask = _lru_get(cache, key)
    if mask is None:
        _gx, _gy, mask = _board_edge_cell_mask(
            coord, board_outline, gmin_x, gmin_y, gmax_x, gmax_y,
            grid_margin, edge_clearance)
        _lru_put(cache, key, mask, _EDGE_MASK_CACHE_MAX)
    return gx_flat, gy_flat, mask


def _cutout_fingerprint(cutout):
    """Geometry identity for the cutout-mask cache key. NEVER key by list
    index: make_local_window FILTERS board_cutouts to the window, reindexing
    from 0, and the cache dict rides along on the shallow copy -- so window A
    cached cutout #56's mask under index 0 and window B (near cutout #12) hit
    that key and stamped the WRONG cutout's band, leaving its real cutout
    unguarded (crkbd: 105 tap grazes on the 72 key-switch cutouts, #490).

    Includes EVERY vertex (rounded to 1e-6 mm) so two polygons with the same
    length and endpoints/midpoint can never alias in the shared cache.
    """
    return tuple((round(float(pt[0]), 6), round(float(pt[1]), 6)) for pt in cutout)


def _rasterize_cutout_cached(pcb_data, cutout_idx: int, cutout, coord: GridCoord,
                             clearance: float, band_only: bool = False,
                             clip_bounds=None):
    """Memoized cutout rasterization (same rationale as the edge-mask cache):
    board cutouts are static, but each obstacle build re-rasterized every one
    per layer. Returns the (K, 2) int32 array of blocked cells (interior +
    clearance band, or band only) -- or None for a degenerate/clipped-away
    polygon. Keyed by geometry fingerprint, not list index (see
    _cutout_fingerprint).

    ``band_only`` (#505) drops the interior term, leaving just the clearance
    band around the boundary -- for a milled INNER contour, which is a mill line
    rather than an opening: its inside is still board (it encloses pads by
    definition), so blocking the interior would blank the plane.

    ``clip_bounds`` restricts rasterization to the map's real extent. A milled
    inner contour is typically BOARD-SIZED (crkbd's is the whole outline), and
    without clipping every local-window build would rasterize the entire board
    -- the exact cost _rasterize_polygon_box's own docstring warns about. Clipping
    is a pure optimisation: no cell inside the map changes."""
    cache = getattr(pcb_data, '_cutout_mask_cache', None)
    if cache is None:
        cache = {}
        pcb_data._cutout_mask_cache = cache
    key = (_cutout_fingerprint(cutout), round(coord.grid_step, 9),
           round(clearance, 9), band_only,
           tuple(round(b, 6) for b in clip_bounds) if clip_bounds else None)
    hit = _lru_get(cache, key)
    if hit is None:
        _rs_done = False
        if _rasterize_cutout_cells_rs is not None and len(cutout) >= 3:
            try:
                _poly_pts = [(float(pt[0]), float(pt[1])) for pt in cutout]
                _cb = (
                    (float(clip_bounds[0]), float(clip_bounds[1]),
                     float(clip_bounds[2]), float(clip_bounds[3]))
                    if clip_bounds is not None else None
                )
                _rs_cells = _rasterize_cutout_cells_rs(
                    _poly_pts, float(coord.grid_step), float(clearance),
                    float(GRID_TIE_EPS), bool(band_only), _cb,
                )
                hit = (_rs_cells,)
                _rs_done = True
            except (ValueError, TypeError, OverflowError):
                _rs_done = False
        if not _rs_done:
            c_gx_lo, c_gy_lo, c_nx, c_ny, c_inside, c_edge = _rasterize_polygon_box(
                cutout, coord, clearance, clip_bounds=clip_bounds)
            if c_inside is None:
                hit = (None,)
            else:
                _clr = clearance - GRID_TIE_EPS      # tie -> OPEN
                cmask = (c_edge < _clr) if band_only \
                    else (c_inside | (c_edge < _clr))
                # #546 memory: store the MASKED CELLS only -- every consumer
                # reduces the (cgx, cgy, cmask) triple to exactly this array,
                # and the triple for a board-clipped inner contour was ~7 MB
                # against ~1-2 MB of actual band cells (the recheck phase's
                # full-radius windows ballooned the old cache to gigabytes).
                cgx, cgy = _box_masked_cells(c_gx_lo, c_gy_lo, c_nx, cmask)
                hit = (np.column_stack([cgx, cgy]),)
        _lru_put(cache, key, hit, _CUTOUT_CACHE_MAX)
        # Byte budget on top of the entry cap: entries are usually small,
        # but a pathological board could still stack big ones.
        _bytes = sum(h[0].nbytes for h in cache.values()
                     if h[0] is not None)
        while _bytes > _CUTOUT_CACHE_MAX_BYTES and len(cache) > 1:
            _old = next(iter(cache))
            _oh = cache.pop(_old)
            if _oh[0] is not None:
                _bytes -= _oh[0].nbytes
    return hit[0]


def _normalize_outline_rings(board_outline):
    """Normalize single-ring or multi-ring board_outline into (rings_f, ol_fp).

    Returns (None, None) if empty or if any ring has fewer than 3 vertices so
    callers fall back to the Python reference for degenerate 2-point rings.
    """
    if not board_outline:
        return None, None
    first = board_outline[0]
    if (isinstance(first, tuple)
            or (isinstance(first, (list, np.ndarray))
                and len(first) == 2
                and isinstance(first[0], (int, float, np.number)))):
        rings_raw = [board_outline]
        single = True
    else:
        rings_raw = list(board_outline)
        single = False
    if not rings_raw or any(len(r) < 3 for r in rings_raw):
        return None, None
    rings_f = [[(float(pt[0]), float(pt[1])) for pt in r] for r in rings_raw]
    ol_fp = (_cutout_fingerprint(rings_raw[0]) if single
             else tuple(_cutout_fingerprint(r) for r in rings_raw))
    return rings_f, ol_fp


def _board_edge_cell_mask(coord: GridCoord, board_outline, gmin_x: int, gmin_y: int,
                          gmax_x: int, gmax_y: int, grid_margin: int, edge_clearance: float):
    """Cells to block for a polygon board outline: those whose centre is outside the
    board, or inside but within `edge_clearance` mm of an edge. Vectorized even-odd
    ray cast + edge-distance (the same kernels the signal router uses). Returns
    (gx_flat, gy_flat, mask)."""
    gx_flat, gy_flat = _edge_band_grid(gmin_x, gmin_y, gmax_x, gmax_y, grid_margin)
    if _board_edge_cell_mask_rs is not None and board_outline:
        try:
            _rings_f, _ = _normalize_outline_rings(board_outline)
            if _rings_f is not None:
                mask = _board_edge_cell_mask_rs(
                    _rings_f, int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                    int(grid_margin), float(coord.grid_step), float(edge_clearance),
                    float(GRID_TIE_EPS),
                )
                return gx_flat, gy_flat, mask
        except (ValueError, TypeError, OverflowError, IndexError):
            pass
    # #546: row-scanline inside test + threshold-banded edge distance (see
    # obstacle_map._scanline_inside_rows) -- the dense (cells x edges) kernels
    # made this the second-hottest call of the crkbd plane repair.
    gx_range = np.arange(gmin_x - grid_margin, gmax_x + grid_margin + 1,
                         dtype=np.int32)
    gy_range = np.arange(gmin_y - grid_margin, gmax_y + grid_margin + 1,
                         dtype=np.int32)
    px_axis = gx_range.astype(np.float64) * coord.grid_step
    py_axis = gy_range.astype(np.float64) * coord.grid_step

    # One outer ring or a LIST of them (#304): inside ANY ring is on-board,
    # edge distance is the minimum over all rings' edges.
    rings = [board_outline] if board_outline and isinstance(board_outline[0], tuple) \
        else list(board_outline)
    inside2d = None
    ex1, ey1, ex2, ey2 = [], [], [], []
    for ring in rings:
        poly = np.array(ring, dtype=np.float64)
        x1 = poly[:, 0]
        y1 = poly[:, 1]
        x2 = np.roll(poly[:, 0], -1)
        y2 = np.roll(poly[:, 1], -1)
        ex1.append(x1); ey1.append(y1); ex2.append(x2); ey2.append(y2)
        ins = _scanline_inside_rows(px_axis, py_axis, x1, y1, x2, y2)
        inside2d = ins if inside2d is None else (inside2d | ins)
    x1, y1 = np.concatenate(ex1), np.concatenate(ey1)
    x2, y2 = np.concatenate(ex2), np.concatenate(ey2)
    inside = inside2d.ravel()
    mask = ~inside
    in_idx = np.nonzero(inside)[0]
    if in_idx.size:
        edge_dist = _banded_edge_distance_rows(
            px_axis, py_axis, x1, y1, x2, y2,
            edge_clearance + coord.grid_step).ravel()[in_idx]
        mask[in_idx[edge_dist < edge_clearance - GRID_TIE_EPS]] = True
    return gx_flat, gy_flat, mask


def _add_board_edge_via_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                                    config: GridRouteConfig):
    """Block via placement near board edges.

    Supports both rectangular and non-rectangular board outlines.
    Optimized to only check cells near the boundary, not the entire grid.
    """
    board_bounds = pcb_data.board_info.board_bounds
    if not board_bounds:
        return

    coord = GridCoord(config.grid_step)
    min_x, min_y, max_x, max_y = board_bounds

    edge_clearance = config.board_edge_clearance if config.board_edge_clearance > 0 else config.clearance
    via_edge_clearance = edge_clearance + config.via_size / 2
    via_expand = coord.to_grid_dist_safe(via_edge_clearance)

    gmin_x, gmin_y = coord.to_grid(min_x, min_y)
    gmax_x, gmax_y = coord.to_grid(max_x, max_y)
    grid_margin = via_expand + 5

    # Check for non-rectangular board outline; multi-outline boards (#304)
    # pass ALL outer rings so both halves of a split board stay usable.
    board_outlines = [o for o in (getattr(pcb_data.board_info, 'board_outlines', None) or [])
                      if len(o) >= 3]
    board_outline = (board_outlines if len(board_outlines) > 1
                     else pcb_data.board_info.board_outline)
    single = board_outlines[0] if len(board_outlines) == 1 else pcb_data.board_info.board_outline
    use_polygon = bool(len(board_outlines) > 1 or
                       (single and len(single) >= 3
                        and not _is_rectangular_outline(single, board_bounds)))

    if use_polygon:
        # Wave 42A: Direct Rust span-fill (O(1) on interior local windows; cached
        # compact (S, 3) vertical spans on full-board outlines). Zero meshgrids.
        _vcells_done = False
        _parent_v = getattr(pcb_data.board_info, 'parent_board_bounds', None)
        if board_outline and (
                hasattr(obstacles, 'add_blocked_border_polygon_direct')
                or _board_edge_blocked_spans_rs is not None):
            try:
                _rings_f, _ = _normalize_outline_rings(board_outline)
                if _rings_f is not None:
                    if _parent_v is not None and hasattr(obstacles, 'add_blocked_border_polygon_direct'):
                        obstacles.add_blocked_border_polygon_direct(
                            _rings_f, int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                            int(grid_margin), float(coord.grid_step), float(via_edge_clearance),
                            float(GRID_TIE_EPS), None, 0, 0,
                        )
                        _vcells_done = True
                    elif _board_edge_blocked_spans_rs is not None and hasattr(obstacles, 'add_blocked_via_spans_batch'):
                        _rings_key = tuple(tuple(r) for r in _rings_f)
                        _sp_key = (_rings_key, int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                                   int(grid_margin), float(coord.grid_step), float(via_edge_clearance),
                                   float(GRID_TIE_EPS), 0, 0)
                        _hit = _lru_get(_GLOBAL_EDGE_SPANS_LRU, _sp_key)
                        if _hit is None:
                            _vspans = _board_edge_blocked_spans_rs(
                                _rings_f, int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                                int(grid_margin), float(coord.grid_step), float(via_edge_clearance),
                                float(GRID_TIE_EPS), 0, 0,
                            )
                            _bounded_span_lru_put(
                                _GLOBAL_EDGE_SPANS_LRU, _sp_key, _vspans,
                                _GLOBAL_EDGE_SPANS_MAX, _GLOBAL_EDGE_SPANS_MAX_BYTES)
                        else:
                            _vspans = _hit[0]
                        _ec_cache = getattr(pcb_data, '_edge_via_cells_cache', None)
                        if _ec_cache is None:
                            _ec_cache = {}
                            try:
                                pcb_data._edge_via_cells_cache = _ec_cache
                            except Exception:
                                pass
                        _lru_put(_ec_cache, _sp_key, _vspans, _EDGE_MASK_CACHE_MAX)
                        if len(_vspans):
                            obstacles.add_blocked_via_spans_batch(_vspans)
                        _vcells_done = True
            except (ValueError, TypeError, OverflowError, IndexError):
                _vcells_done = False
        if not _vcells_done:
            gx_flat, gy_flat, via_mask = _board_edge_cell_mask_cached(
                pcb_data, coord, board_outline, gmin_x, gmin_y, gmax_x, gmax_y,
                grid_margin, via_edge_clearance)
            if via_mask.any():
                obstacles.add_blocked_vias_batch(np.column_stack([gx_flat[via_mask], gy_flat[via_mask]]))
    else:
        # Rectangular board - direct Rust span-fill (Wave 40B; avoids 4M-cell meshgrid).
        if hasattr(obstacles, 'add_blocked_border_rect'):
            obstacles.add_blocked_border_rect(
                int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                int(grid_margin), int(via_expand),
            )
        else:
            gx_flat, gy_flat = _edge_band_grid(gmin_x, gmin_y, gmax_x, gmax_y, grid_margin)
            mask = ((gx_flat < gmin_x + via_expand) | (gx_flat > gmax_x - via_expand) |
                    (gy_flat < gmin_y + via_expand) | (gy_flat > gmax_y - via_expand))
            if mask.any():
                obstacles.add_blocked_vias_batch(np.column_stack([gx_flat[mask], gy_flat[mask]]))

    # Block vias inside board cutouts (Wave 42A: global span LRU + span-batch stamp)
    _has_vspans_api = hasattr(obstacles, 'add_blocked_via_spans_batch')
    for _ci, cutout in enumerate(pcb_data.board_info.board_cutouts):
        if len(cutout) < 3:
            continue
        _sp = (_rasterize_cutout_spans_cached(pcb_data, _ci, cutout, coord, via_edge_clearance)
               if _has_vspans_api else None)
        if _sp is not None:
            if len(_sp):
                obstacles.add_blocked_via_spans_batch(_sp)
        else:
            _cells = _rasterize_cutout_cached(
                pcb_data, _ci, cutout, coord, via_edge_clearance)
            if _cells is not None and len(_cells):
                obstacles.add_blocked_vias_batch(_cells)

    # Milled inner contours (#505): band only -- a mill line, not an opening.
    for _ei, _ec in enumerate(getattr(pcb_data.board_info,
                                      'board_edge_contours', None) or []):
        if len(_ec) < 3:
            continue
        _sp = (_rasterize_cutout_spans_cached(
                   pcb_data, _ei, _ec, coord, via_edge_clearance, band_only=True,
                   clip_bounds=pcb_data.board_info.board_bounds)
               if _has_vspans_api else None)
        if _sp is not None:
            if len(_sp):
                obstacles.add_blocked_via_spans_batch(_sp)
        else:
            _cells = _rasterize_cutout_cached(
                pcb_data, _ei, _ec, coord, via_edge_clearance, band_only=True,
                clip_bounds=pcb_data.board_info.board_bounds)
            if _cells is not None and len(_cells):
                obstacles.add_blocked_vias_batch(_cells)


def _add_board_edge_track_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                                     config: GridRouteConfig, layer_idx: int,
                                     track_width: Optional[float] = None):
    """Block track routing near board edges on a single layer.

    Supports both rectangular and non-rectangular board outlines.
    Optimized to only check cells near the boundary, not the entire grid.
    """
    board_bounds = pcb_data.board_info.board_bounds
    if not board_bounds:
        return

    coord = GridCoord(config.grid_step)
    min_x, min_y, max_x, max_y = board_bounds

    edge_clearance = config.board_edge_clearance if config.board_edge_clearance > 0 else config.clearance
    # #447: use the width the map is STAMPED at, not always config.track_width.
    # build_routing_obstacle_map stamps at the per-layer route_track_w (wider than
    # config.track_width on impedance boards); a config.track_width edge band would
    # let those wider tracks graze the outline sub-fab. Callers pass the stamp width.
    _edge_tw = track_width if track_width is not None else config.track_width
    track_edge_clearance = edge_clearance + _edge_tw / 2
    track_expand = coord.to_grid_dist_safe(track_edge_clearance)

    gmin_x, gmin_y = coord.to_grid(min_x, min_y)
    gmax_x, gmax_y = coord.to_grid(max_x, max_y)
    grid_margin = track_expand + 5

    # Check for non-rectangular board outline; multi-outline boards (#304)
    # pass ALL outer rings so both halves of a split board stay usable.
    board_outlines = [o for o in (getattr(pcb_data.board_info, 'board_outlines', None) or [])
                      if len(o) >= 3]
    board_outline = (board_outlines if len(board_outlines) > 1
                     else pcb_data.board_info.board_outline)
    single = board_outlines[0] if len(board_outlines) == 1 else pcb_data.board_info.board_outline
    use_polygon = bool(len(board_outlines) > 1 or
                       (single and len(single) >= 3
                        and not _is_rectangular_outline(single, board_bounds)))

    if use_polygon:
        # Wave 42A: Direct Rust span-fill (O(1) on interior local windows; cached
        # compact (S, 3) vertical spans on full-board outlines). Zero meshgrids,
        # zero (K, 3) pair arrays. Eliminates 165s / 16.2% hotspot in repair_planes.
        parent = getattr(pcb_data.board_info, 'parent_board_bounds', None)
        _fmask = 0
        if parent:
            if min_x > parent[0]:
                _fmask |= 1
            if min_y > parent[1]:
                _fmask |= 2
            if max_x < parent[2]:
                _fmask |= 4
            if max_y < parent[3]:
                _fmask |= 8
        _tcells_done = False
        if board_outline and layer_idx >= 0 and (
                hasattr(obstacles, 'add_blocked_border_polygon_direct')
                or (_board_edge_blocked_spans_rs is not None
                    and hasattr(obstacles, 'add_blocked_cell_spans_layer_batch'))):
            try:
                _rings_f, _ = _normalize_outline_rings(board_outline)
                if _rings_f is not None:
                    if parent is not None and hasattr(obstacles, 'add_blocked_border_polygon_direct'):
                        obstacles.add_blocked_border_polygon_direct(
                            _rings_f, int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                            int(grid_margin), float(coord.grid_step), float(track_edge_clearance),
                            float(GRID_TIE_EPS), int(layer_idx), int(track_expand), int(_fmask),
                        )
                        _tcells_done = True
                    elif (_board_edge_blocked_spans_rs is not None
                          and hasattr(obstacles, 'add_blocked_cell_spans_layer_batch')):
                        _rings_key = tuple(tuple(r) for r in _rings_f)
                        _sp_key = (_rings_key, int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                                   int(grid_margin), float(coord.grid_step), float(track_edge_clearance),
                                   float(GRID_TIE_EPS), int(track_expand), int(_fmask))
                        _hit = _lru_get(_GLOBAL_EDGE_SPANS_LRU, _sp_key)
                        if _hit is None:
                            _tspans = _board_edge_blocked_spans_rs(
                                _rings_f, int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                                int(grid_margin), float(coord.grid_step), float(track_edge_clearance),
                                float(GRID_TIE_EPS), int(track_expand), int(_fmask),
                            )
                            _bounded_span_lru_put(
                                _GLOBAL_EDGE_SPANS_LRU, _sp_key, _tspans,
                                _GLOBAL_EDGE_SPANS_MAX, _GLOBAL_EDGE_SPANS_MAX_BYTES)
                        else:
                            _tspans = _hit[0]
                        if len(_tspans):
                            obstacles.add_blocked_cell_spans_layer_batch(int(layer_idx), _tspans)
                        _tcells_done = True
            except (ValueError, TypeError, OverflowError, IndexError):
                _tcells_done = False
        if not _tcells_done:
            gx_flat, gy_flat, cell_mask = _board_edge_cell_mask_cached(
                pcb_data, coord, board_outline, gmin_x, gmin_y, gmax_x, gmax_y,
                grid_margin, track_edge_clearance)
            if parent:
                fence = np.zeros_like(cell_mask)
                if min_x > parent[0]:
                    fence |= gx_flat < gmin_x + track_expand
                if min_y > parent[1]:
                    fence |= gy_flat < gmin_y + track_expand
                if max_x < parent[2]:
                    fence |= gx_flat > gmax_x - track_expand
                if max_y < parent[3]:
                    fence |= gy_flat > gmax_y - track_expand
                cell_mask = cell_mask | fence
            _block_cells_on_layers(obstacles, gx_flat, gy_flat, cell_mask, [layer_idx])
    else:
        # Rectangular board - direct Rust span-fill (Wave 40B; avoids 4M-cell meshgrid).
        if hasattr(obstacles, 'add_blocked_border_rect') and layer_idx >= 0:
            obstacles.add_blocked_border_rect(
                int(gmin_x), int(gmin_y), int(gmax_x), int(gmax_y),
                int(grid_margin), int(track_expand), int(layer_idx),
            )
        else:
            gx_flat, gy_flat = _edge_band_grid(gmin_x, gmin_y, gmax_x, gmax_y, grid_margin)
            mask = ((gx_flat < gmin_x + track_expand) | (gx_flat > gmax_x - track_expand) |
                    (gy_flat < gmin_y + track_expand) | (gy_flat > gmax_y - track_expand))
            _block_cells_on_layers(obstacles, gx_flat, gy_flat, mask, [layer_idx])

    # Block tracks inside board cutouts (Wave 42A: global span LRU + span-batch stamp)
    _has_cspans_api = layer_idx >= 0 and hasattr(obstacles, 'add_blocked_cell_spans_layer_batch')
    for _ci, cutout in enumerate(pcb_data.board_info.board_cutouts):
        if len(cutout) < 3:
            continue
        _sp = (_rasterize_cutout_spans_cached(pcb_data, _ci, cutout, coord, track_edge_clearance)
               if _has_cspans_api else None)
        if _sp is not None:
            if len(_sp):
                obstacles.add_blocked_cell_spans_layer_batch(int(layer_idx), _sp)
        else:
            _cells = _rasterize_cutout_cached(
                pcb_data, _ci, cutout, coord, track_edge_clearance)
            if _cells is not None and len(_cells):
                _lcol = np.full((_cells.shape[0], 1), layer_idx, dtype=np.int32)
                obstacles.add_blocked_cells_batch(np.hstack([_cells, _lcol]))

    # Milled inner contours (#505): band only -- a mill line, not an opening.
    for _ei, _ec in enumerate(getattr(pcb_data.board_info,
                                      'board_edge_contours', None) or []):
        if len(_ec) < 3:
            continue
        _sp = (_rasterize_cutout_spans_cached(
                   pcb_data, _ei, _ec, coord, track_edge_clearance, band_only=True,
                   clip_bounds=pcb_data.board_info.board_bounds)
               if _has_cspans_api else None)
        if _sp is not None:
            if len(_sp):
                obstacles.add_blocked_cell_spans_layer_batch(int(layer_idx), _sp)
        else:
            _cells = _rasterize_cutout_cached(
                pcb_data, _ei, _ec, coord, track_edge_clearance, band_only=True,
                clip_bounds=pcb_data.board_info.board_bounds)
            if _cells is not None and len(_cells):
                _lcol = np.full((_cells.shape[0], 1), layer_idx, dtype=np.int32)
                obstacles.add_blocked_cells_batch(np.hstack([_cells, _lcol]))


def _add_drill_hole_via_obstacles(obstacles: GridObstacleMap, pcb_data: PCBData,
                                    config: GridRouteConfig, exclude_net_id: int):
    """Block via placement near existing drill holes."""
    from kicad_parser import pad_drill_circles
    _h2h = max(0.0, float(getattr(config, 'hole_to_hole_clearance', 0.0) or 0.0))

    if _h2h > 0.0:
        # Collect drill holes
        drill_holes = []

        for via in pcb_data.vias:
            drill_holes.append((via.x, via.y, via.drill))

        # Hole-to-hole is a physical drill-to-drill minimum, independent of net, so
        # include the plane net's OWN through-hole pads too (exclude_net_id is NOT
        # skipped here). Otherwise a stitching via can land within the fab
        # hole-to-hole minimum of a same-net TH pad -- issue #125
        # (PAD-DRILL-VIA-DRILL-SAME-NET). A same-net TH pad already reaches the
        # plane through its own barrel, so blocking vias around it costs nothing.
        for net_id, pads in pcb_data.pads_by_net.items():
            for pad in pads:
                if pad.drill > 0:
                    # slot-aware (see pad_drill_circles): a milled slot blocks along
                    # its axis at its short dimension, not as a long-dimension disc
                    drill_holes.extend(pad_drill_circles(pad))

        # Enforce the keepout by REAL mm distance from each drill centre (shared with
        # the signal router) rather than a disk centred on the quantized drill cell,
        # so a stitching via cannot land a sub-cell inside the minimum (issue #70).
        block_via_cells_near_drills(obstacles, drill_holes, config.via_drill,
                                    _h2h, config.grid_step)

    # Wave 16B: enforce NPTH copper-to-via hole clearance & pad.local_clearance
    # overrides even when hole_to_hole_clearance <= 0 (parity with
    # obstacle_map.add_drill_hole_obstacles).
    from obstacle_map import resolve_hole_clearance as _pob_res_hclr
    _hole_clr = float(_pob_res_hclr(pcb_data, config) or 0.0)
    _npth_base_clr = max(config.clearance, _hole_clr) if _hole_clr > 0.0 else 0.0
    npth_holes = []
    npth_ov_by_clr = {}
    for _nid_p, _pads_p in pcb_data.pads_by_net.items():
        for _pad_p in _pads_p:
            if getattr(_pad_p, 'pad_type', '') != 'np_thru_hole':
                continue
            if not ((_pad_p.drill or 0) > 0 or (getattr(_pad_p, 'drill_w', 0) or 0) > 0 or (getattr(_pad_p, 'drill_h', 0) or 0) > 0):
                continue
            _dc = list(pad_drill_circles(_pad_p))
            if not _dc:
                continue
            npth_holes.extend(_dc)
            _plc = float(getattr(_pad_p, 'local_clearance', 0.0) or 0.0)
            if _plc > _npth_base_clr + 1e-9:
                npth_ov_by_clr.setdefault(_plc, []).extend(_dc)
    if npth_holes and _hole_clr > 0.0:
        _via_hole_clr = _npth_base_clr + (config.via_size - config.via_drill) / 2.0 + 0.005
        if _via_hole_clr > _h2h + 1e-9:
            block_via_cells_near_drills(obstacles, npth_holes, config.via_drill,
                                        _via_hole_clr, config.grid_step)
    for _plc, _dc_list in npth_ov_by_clr.items():
        _ov_clr = _plc + (config.via_size - config.via_drill) / 2.0 + 0.005
        if _ov_clr > _h2h + 1e-9:
            block_via_cells_near_drills(obstacles, _dc_list, config.via_drill,
                                        _ov_clr, config.grid_step)


def block_via_position(obstacles: GridObstacleMap, via_x: float, via_y: float,
                        coord: GridCoord, hole_to_hole_clearance: float, via_drill: float,
                        via_size: float = None, clearance: float = None):
    """Block the area around a newly placed via so the next same-net via clears it.

    A second via must clear this one on BOTH measures: drill hole-to-hole AND
    via-ring copper-to-copper. Blocking only the drill distance
    (via_drill + hole_to_hole) is smaller than the copper distance
    (via_size + clearance) for these planes, so it let the pour drop a second
    stitching via close enough to trip same-net via-via copper DRC (the GND/+3V3
    overlaps). When via_size/clearance are given, block the larger of the two.

    Args:
        obstacles: The obstacle map to update
        via_x, via_y: Position of the placed via
        coord: Grid coordinate converter
        hole_to_hole_clearance: Minimum clearance between drill holes
        via_drill: Drill diameter of the via
        via_size: Via outer (copper) diameter; with clearance, also enforce via-via copper clearance
        clearance: Copper-to-copper clearance
    """
    gx, gy = coord.to_grid(via_x, via_y)
    # Drill hole-to-hole: (this_drill/2)+(other_drill/2)+clearance = via_drill + clearance
    required_dist = via_drill + hole_to_hole_clearance
    # Via-ring copper-to-copper (same-size vias): (size/2)+(size/2)+clearance = via_size + clearance
    if via_size is not None and clearance is not None:
        required_dist = max(required_dist, via_size + clearance)
    radius_sq = (required_dist / coord.grid_step) ** 2
    block_circle(obstacles, gx, gy, radius_sq, via_mode=True)


def build_routing_obstacle_map(
    pcb_data: PCBData,
    config: GridRouteConfig,
    exclude_net_id: int,
    route_layer: str,
    skip_pad_blocking: bool = False,
    verbose: bool = True,
    track_width: Optional[float] = None,
) -> GridObstacleMap:
    """
    Build obstacle map for A* routing on a specific layer.

    Blocks:
    - Pads on the route layer (except target net pads) - skipped if skip_pad_blocking
    - Segments on the route layer (except target net)
    - Vias (they occupy space on all layers)

    Args:
        skip_pad_blocking: If True, don't block based on pad clearances.
                          Use this for plane via connections where DRC is lenient.
        verbose: If True, print timing information for each step.
    """
    import time
    t_start = time.time()

    coord = GridCoord(config.grid_step)
    # Single layer routing
    num_layers = 1
    layer_idx = 0
    # Use THIS layer's routing width for keep-out math (issue #173 parity with
    # route.py's per-layer via/track expansion); == config.track_width unless
    # per-layer widths are set (impedance routing).
    route_track_w = track_width if track_width is not None else config.get_track_width(route_layer)

    # Calculate grid dimensions for info
    board_bounds = pcb_data.board_info.board_bounds
    if board_bounds and verbose:
        min_x, min_y, max_x, max_y = board_bounds
        grid_w = int((max_x - min_x) / config.grid_step)
        grid_h = int((max_y - min_y) / config.grid_step)
        print(f"  Routing grid ({route_layer}): {grid_w} x {grid_h} = {grid_w * grid_h:,} cells")

    obstacles = GridObstacleMap(num_layers)

    # Add pads on this layer as obstacles (excluding target net)
    # Skip this entirely for plane connections where we're more lenient
    t0 = time.time()
    pad_count = 0
    # FFI batching, same pattern the SEGMENT loop below already uses (and the
    # via loop above it): accumulate the per-pad cell arrays and stamp once,
    # instead of one Rust call per pad. The 2026-08-14 batching pass fixed the
    # segment and via loops here and missed this one -- measured on glasgow,
    # add_blocked_cells_batch was entered 1,483,841 times per route, ~299 per
    # build_routing_obstacle_map call, i.e. once per pad. Bit-identical:
    # concatenation preserves the exact row multiset, and the batch insert
    # refcounts a given cell the same number of times whether the rows arrive
    # split or joined.
    _rt_has_lc = bool(getattr(config, "layer_clearances", None))
    _rt_has_nc = bool(getattr(config, "net_clearances", None))
    _rt_has_pw = bool(getattr(pcb_data, "_pairwise_clearances", None))
    _rt_has_cp = bool(getattr(config, "coupled_pair_clearances", None))
    _rt_has_tc = bool(getattr(config, "track_clearances", None))
    _rt_ncf = getattr(config, "net_clearance_floor", None)
    _rt_base_c = max(_rt_ncf, config.clearance) if _rt_ncf is not None else config.clearance
    _rt_is_plain_cfg = (
        type(config) is GridRouteConfig
        and not _rt_has_lc and not _rt_has_nc and not _rt_has_pw
        and not _rt_has_cp and not _rt_has_tc
    )
    _rt_plain_clr = float(_rt_base_c) if _rt_is_plain_cfg else None

    _pad_cell_arrs = []
    _pca_append = _pad_cell_arrs.append
    _has_rust_pads = hasattr(obstacles, "stamp_plane_pads_exact")
    _rt_layer_clr_cache = {}
    def _cached_rt_layer_clr(obs_nid: int) -> float:
        if _rt_is_plain_cfg:
            return _rt_plain_clr
        c = _rt_layer_clr_cache.get(obs_nid)
        if c is None:
            c = _pair_or_obs_clr(config, exclude_net_id, obs_nid, layer=route_layer, kind='layer', pcb_data=pcb_data)
            _rt_layer_clr_cache[obs_nid] = c
        return c

    if not skip_pad_blocking:
        _gstep_rt = config.grid_step
        _inv_gs_rt = coord.inv_step
        _half_rtw_p = route_track_w / 2
        _half_gs_rt = _gstep_rt / 2
        _round = round
        _is_fb_rt = route_layer in ('F.Cu', 'B.Cu')
        _route_is_cu = route_layer.endswith('.Cu')
        _gcache_rt = _get_pob_pad_geom_cache(pcb_data, _gstep_rt)
        _gcache_rt_get = _gcache_rt.get if _gcache_rt is not None else None
        for net_id, pads in pcb_data.pads_by_net.items():
            if net_id == exclude_net_id:
                continue
            _net_lay_clr = _rt_plain_clr if _rt_is_plain_cfg else None
            for pad in pads:
                px = pad.global_x
                py = pad.global_y
                sx = pad.size_x
                sy = pad.size_y
                sh = pad.shape
                _rot_p = pad.rect_rotation or 0.0
                _lclr_p = getattr(pad, 'local_clearance', 0.0)
                _rr_p = (getattr(pad, 'roundrect_rratio', 0.0) or 0.0) if sh == 'roundrect' else 0.0
                _pls_p = pad.layers or ()
                _has_polys_rt = bool(getattr(pad, 'polygons', None))
                _pid = id(pad)
                _exact_nums_rt = (
                    type(px) in (int, float) and type(py) in (int, float)
                    and type(sx) in (int, float) and type(sy) in (int, float)
                    and type(_rot_p) in (int, float) and type(_lclr_p) in (int, float)
                    and type(_rr_p) in (int, float)
                )
                _ent = (
                    _gcache_rt_get(_pid)
                    if (_gcache_rt_get is not None and not _has_polys_rt and _exact_nums_rt)
                    else None
                )
                if (_ent is not None
                        and _ent[0] == px and _ent[1] == py
                        and _ent[2] == sx and _ent[3] == sy
                        and _ent[4] == sh and _ent[5] == _rot_p
                        and _ent[6] == _lclr_p and _ent[7] == _rr_p
                        and _ent[8] == _pls_p):
                    _all_cu, _fb_cu, _rt_cu = _ent[16], _ent[17], _ent[19]
                    if _rt_cu is None:
                        _on_rl = route_layer in _expand_pad_layers(_pls_p, [route_layer])
                    else:
                        _on_rl = (_all_cu
                                  or (_fb_cu and _is_fb_rt)
                                  or (_route_is_cu and route_layer in _rt_cu))
                    if not _on_rl:
                        continue
                    gx, gy, half_width, half_height, corner_radius, _ox_rt, _oy_rt = (
                        _ent[9], _ent[10], _ent[11], _ent[12], _ent[13], _ent[14], _ent[15]
                    )
                else:
                    # Fast exact single-layer membership check matching _expand_pad_layers(pad.layers, [route_layer])
                    # Check layer membership BEFORE rounding coordinates so off-layer
                    # pads with NaN coords skip cleanly without raising (Audit L2).
                    _all_cu = False
                    _fb_cu = False
                    _via_list = []
                    _rt_list = []
                    _non_str = False
                    if type(_pls_p) is list or type(_pls_p) is tuple:
                        for _ly in _pls_p:
                            if type(_ly) is not str:
                                _non_str = True
                                break
                            if _ly == '*.Cu':
                                _all_cu = True
                            elif _ly == 'F&B.Cu':
                                _fb_cu = True
                                _via_list.append(_ly)
                            elif _ly == 'F&B':
                                _fb_cu = True
                            elif _ly.endswith('.Cu'):
                                _via_list.append(_ly)
                                _rt_list.append(_ly)
                    else:
                        _non_str = True
                    _via_cu = None if _non_str else tuple(_via_list)
                    _rt_cu = None if _non_str else tuple(_rt_list)
                    if _rt_cu is None:
                        _on_rl = route_layer in _expand_pad_layers(_pls_p, [route_layer])
                    else:
                        _on_rl = (_all_cu
                                  or (_fb_cu and _is_fb_rt)
                                  or (_route_is_cu and route_layer in _rt_cu))
                    if not _on_rl:
                        continue
                    if _has_polys_rt:
                        if _net_lay_clr is None:
                            _net_lay_clr = _cached_rt_layer_clr(net_id)
                        pad_clr = (config.pad_override_clearance(_net_lay_clr, pad)
                                   if _lclr_p else _net_lay_clr)
                        margin = _half_rtw_p + pad_clr + _half_gs_rt
                        _block_custom_pad_polys(obstacles, pad, coord, margin,
                                                via_mode=False, layer_idx=layer_idx)
                        pad_count += 1
                        continue
                    gx = _round(px * _inv_gs_rt)
                    gy = _round(py * _inv_gs_rt)
                    half_width = sx * 0.5
                    half_height = sy * 0.5
                    if sh == 'circle' or sh == 'oval':
                        corner_radius = half_height if half_height < half_width else half_width
                    elif sh == 'roundrect':
                        corner_radius = _rr_p * (sy if sy < sx else sx)
                    else:
                        corner_radius = 0.0
                    _ox_rt = _round(px - gx * _gstep_rt, 9)
                    _oy_rt = _round(py - gy * _gstep_rt, 9)
                    if _gcache_rt is not None and _exact_nums_rt:
                        _gcache_rt[_pid] = (
                            px, py, sx, sy, sh, _rot_p, _lclr_p, _rr_p,
                            list(_pls_p) if type(_pls_p) is list else _pls_p,
                            gx, gy, half_width, half_height, corner_radius,
                            _ox_rt, _oy_rt,
                            _all_cu, _fb_cu, _via_cu, _rt_cu,
                        )
                if _net_lay_clr is None:
                    _net_lay_clr = _cached_rt_layer_clr(net_id)
                pad_clr = (config.pad_override_clearance(_net_lay_clr, pad)
                           if _lclr_p else _net_lay_clr)
                margin = _half_rtw_p + pad_clr + _half_gs_rt
                if _has_rust_pads:
                    _pca_append((
                        gx, gy, half_width, half_height, margin, corner_radius,
                        _ox_rt, _oy_rt, _rot_p,
                    ))
                else:
                    cells = pad_blocked_cells_array(gx, gy, half_width, half_height, margin,
                                                    _gstep_rt, corner_radius,
                                                    off_x=px - gx * _gstep_rt,
                                                    off_y=py - gy * _gstep_rt,
                                                    rotation_deg=_rot_p)
                    if len(cells):
                        _pca_append(cells)
                pad_count += 1
    if _pad_cell_arrs:
        if _has_rust_pads:
            obstacles.stamp_plane_pads_exact(_pad_cell_arrs, config.grid_step, layer_idx)
        else:
            _pall = (np.concatenate(_pad_cell_arrs) if len(_pad_cell_arrs) > 1
                     else _pad_cell_arrs[0])
            _rows = np.empty((len(_pall), 3), dtype=np.int32)
            _rows[:, :2] = _pall
            _rows[:, 2] = layer_idx
            obstacles.add_blocked_cells_batch(np.ascontiguousarray(_rows))
    if verbose:
        print(f"  Pads: {pad_count} pads in {time.time() - t0:.2f}s")

    # Add segments on this layer as obstacles (excluding target net)
    # Use actual segment width for proper clearance calculation
    t0 = time.time()
    seg_count = 0
    if hasattr(obstacles, "stamp_plane_seg_capsules_layer_direct"):
        _tw_half = route_track_w / 2
        if _rt_is_plain_cfg:
            _s_xyr = [
                (s.start_x, s.start_y, s.end_x, s.end_y,
                 _tw_half + s.width / 2 + _rt_plain_clr)
                for s in pcb_data.segments
                if s.net_id != exclude_net_id and s.layer == route_layer
            ]
        else:
            _rt_seg_clr_cache = {}
            def _cached_rt_track_clr(obs_nid: int) -> float:
                c = _rt_seg_clr_cache.get(obs_nid)
                if c is None:
                    c = _pair_or_obs_clr(
                        config, exclude_net_id, obs_nid, layer=route_layer, kind='track', pcb_data=pcb_data)
                    _rt_seg_clr_cache[obs_nid] = c
                return c
            _s_xyr = [
                (s.start_x, s.start_y, s.end_x, s.end_y,
                 _tw_half + s.width / 2 + _cached_rt_track_clr(s.net_id))
                for s in pcb_data.segments
                if s.net_id != exclude_net_id and s.layer == route_layer
            ]
        seg_count = len(_s_xyr)
        if _s_xyr:
            obstacles.stamp_plane_seg_capsules_layer_direct(
                _s_xyr, coord.grid_step, GRID_TIE_EPS, layer_idx)
    else:
        _seg_cell_arrs = []
        for seg in pcb_data.segments:
            if seg.net_id == exclude_net_id or seg.layer != route_layer:
                continue
            seg_expansion_mm = (route_track_w / 2 + seg.width / 2
                                + _pair_or_obs_clr(
                                    config, exclude_net_id, seg.net_id, layer=route_layer, kind='track', pcb_data=pcb_data))
            _ca = segment_blocked_spans(seg.start_x, seg.start_y,
                                        seg.end_x, seg.end_y,
                                        seg_expansion_mm, coord.grid_step)
            if len(_ca):
                _seg_cell_arrs.append(_ca)
            seg_count += 1
        if _seg_cell_arrs:
            _call = (np.concatenate(_seg_cell_arrs) if len(_seg_cell_arrs) > 1
                     else _seg_cell_arrs[0])
            _rows = np.empty((len(_call), 4), dtype=np.int32)
            _rows[:, :3] = _call
            _rows[:, 3] = layer_idx
            obstacles.add_blocked_cell_spans_batch(np.ascontiguousarray(_rows))
    # #1545: a filled graphic's interior on this layer.
    from obstacle_map import _interior_run_rows
    for _layer, _runs in _foreign_filled_graphic_interiors(
            pcb_data, coord, exclude_net_id):
        if _layer == route_layer:
            obstacles.add_blocked_cell_spans_batch(
                _interior_run_rows(_runs, layer_idx))
    if verbose:
        print(f"  Segments: {seg_count} tracks in {time.time() - t0:.2f}s")

    # Add vias as obstacles only on layers they actually span (respecting blind/microvias)
    from geometry_utils import via_on_layer
    t0 = time.time()
    via_count = 0
    _used_rust_via_layer = False
    if hasattr(obstacles, "stamp_plane_vias_exact"):
        _half_rtw = route_track_w / 2
        _half_gs_v = config.grid_step / 2
        _rt_v_xyr = [
            (via.x, via.y,
             via.size / 2 + _half_rtw + _cached_rt_layer_clr(via.net_id) + _half_gs_v)
            for via in pcb_data.vias
            if via.net_id != exclude_net_id and via_on_layer(via, route_layer)
        ]
        via_count = len(_rt_v_xyr)
        if not _rt_v_xyr:
            _used_rust_via_layer = True
        else:
            try:
                obstacles.stamp_plane_vias_exact(
                    _rt_v_xyr, coord.grid_step, GRID_TIE_EPS, layer_idx, 0)
                _used_rust_via_layer = True
            except TypeError:
                via_count = 0
    if not _used_rust_via_layer:
        for via in pcb_data.vias:
            if via.net_id == exclude_net_id:
                continue
            if not via_on_layer(via, route_layer):
                continue
            gx, gy = coord.to_grid(via.x, via.y)
            r_mm = (via.size / 2 + route_track_w / 2
                    + _cached_rt_layer_clr(via.net_id)
                    + config.grid_step / 2)
            rg = coord.to_grid_dist_safe(r_mm)
            r_sq = (r_mm - GRID_TIE_EPS) ** 2
            ex = np.arange(-rg, rg + 1, dtype=np.int32)
            exg, eyg = np.meshgrid(ex, ex, indexing="ij")
            ddx = (gx + exg) * config.grid_step - via.x
            ddy = (gy + eyg) * config.grid_step - via.y
            mask = (ddx * ddx + ddy * ddy) <= r_sq
            if mask.any():
                vcells = np.empty((int(mask.sum()), 3), dtype=np.int32)
                vcells[:, 0] = exg[mask] + gx
                vcells[:, 1] = eyg[mask] + gy
                vcells[:, 2] = layer_idx
                obstacles.add_blocked_cells_batch(vcells)
            via_count += 1
    if verbose:
        print(f"  Vias: {via_count} vias in {time.time() - t0:.2f}s")

    # Keep plane-routing tracks off NPTH (no-copper) drill holes (issue #233).
    # An NPTH mounting pad carries drill>0 but only a *.Mask layer, so the pad loop
    # above stamps no cell for it; without this a plane tap / repair track routes
    # straight across the hole. PTH pads/vias have copper, already blocked above.
    # Single-layer map, so block layer 0 only (the drill goes through every layer).
    t0 = time.time()
    npth_holes = []
    for net_id, pads in pcb_data.pads_by_net.items():
        if net_id == exclude_net_id:
            continue
        for pad in pads:
            if pad.drill > 0 and not _pad_has_copper(pad):
                from kicad_parser import pad_drill_circles
                npth_holes.extend(pad_drill_circles(pad))
    # Board-first, exactly as the signal obstacle map does (#D11). The plane
    # engines build their own map and never call add_drill_hole_obstacles, so
    # fixing that one alone left plane taps / region joins / reconnects still
    # pricing NPTH at the flat 0.20 fab floor on a board declaring more.
    # Raise-only: a board declaring nothing is byte-identical.
    from obstacle_map import resolve_hole_clearance
    npth_clr = max(config.clearance, defaults.NPTH_TO_TRACK_CLEARANCE,
                   resolve_hole_clearance(pcb_data, config))
    block_track_cells_near_drills(obstacles, npth_holes, route_track_w,
                                  npth_clr, config.grid_step, [layer_idx])
    # Holes of pads carrying a clearance OVERRIDE (pad.local_clearance): KiCad's
    # hole_clearance rule is net-independent and honors the override, so even
    # own-net (exclude_net_id) copper must keep the override off the hole unless
    # it lands on the pad copper itself (#326 residual, ghoul: zero-ring switch
    # NPTHs at 0.3 were stamped only at the 0.20 NPTH floor above).
    block_track_cells_near_override_pad_holes(
        obstacles, pcb_data, route_track_w, config.clearance,
        config.grid_step, [layer_idx])
    if verbose:
        print(f"  NPTH-hole track keep-out: {len(npth_holes)} holes in {time.time() - t0:.2f}s")

    # Add board edge track blocking (supports non-rectangular boards)
    t0 = time.time()
    _add_board_edge_track_obstacles(obstacles, pcb_data, config, layer_idx,
                                    track_width=route_track_w)
    if verbose:
        print(f"  Board edge: {time.time() - t0:.2f}s")

    # Keep plane-routing tracks out of keepouts. This map has a single layer
    # (index 0 == route_layer), so scope the rule-area pass to route_layer.
    add_user_keepout_obstacles(obstacles, pcb_data, config, coord, num_layers)
    add_rule_area_keepout_obstacles(obstacles, pcb_data, config, layers=[route_layer])
    from net_keepouts import stamp_plane_obstacles as _nk_stamp_plane_t
    _nk_stamp_plane_t(obstacles, pcb_data, config, exclude_net_id,
                      [route_layer], tracks=True, vias=False, track_width=route_track_w)
    # #1279: the target net's protected sense branches are foreign to it.
    from sense_branch import stamp_plane_obstacles
    stamp_plane_obstacles(obstacles, pcb_data, config, exclude_net_id,
                          [route_layer], tracks=True)

    if verbose:
        print(f"  Total routing obstacle build: {time.time() - t_start:.2f}s")

    return obstacles


def _add_segment_routing_obstacle(obstacles: GridObstacleMap, seg: Segment,
                                    coord: GridCoord, layer_idx: int, expansion_mm: float):
    """Add a segment as a routing obstacle on a specific layer: an exact
    point-to-segment (capsule) keep-out from the TRUE float segment, shared with
    route.py's obstacle builder (issue #173). Replaces the bresenham stamp that
    snapped endpoints to the grid and under-covered off-grid/diagonal copper."""
    cells = segment_blocked_cells_array(seg.start_x, seg.start_y,
                                        seg.end_x, seg.end_y, expansion_mm, coord.grid_step)
    _batch_cells_one_layer(obstacles, cells, layer_idx)

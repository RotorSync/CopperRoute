"""si_enforce.py -- Phase 2 SI routing enforcement (symmetric aggressor/victim proximity costs).

For every VICTIM net being routed this module stamps elevated per-layer proximity
costs in cells near AGGRESSOR copper -- and symmetrically, for every AGGRESSOR
net being routed it stamps elevated proximity costs near already-routed VICTIM
copper -- covering same-layer parallel exposure plus broadside coupling from
adjacent unshielded copper layers. Sensitive and noisy nets naturally route away
from each other or cross perpendicularly instead of running parallel.

Mechanism: reuses the existing Rust cost-stamping infrastructure
(GridObstacleMap.set_layer_proximity_batch), exactly like stub/track proximity.
Cells immediately around the routed net's own pads (on the pad's own layers only)
are exempted so strong SI costs never block mandatory pin approaches.
"""
from __future__ import annotations

import math
from collections import OrderedDict
try:
    from grid_router import (
        rasterize_slot_field_rs as _rust_rasterize_slot_field,
        filter_own_pad_exempt_rs as _rust_filter_own_pad_exempt,
        ProximityField as _RustProximityField,
    )
except Exception:
    _rust_rasterize_slot_field = None
    _rust_filter_own_pad_exempt = None
    _RustProximityField = None
import os as _si_os
import re
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, List, Optional, Tuple

import numpy as np

import env_knobs

_EPS = 1e-9

# Default pro-PCB SI window & cost when env vars are not explicitly overridden.
_DEFAULT_PRO_SI_RADIUS_MM = 1.0
_DEFAULT_PRO_SI_COST_MM = 0.55


def _radius_mm() -> float:
    raw = _si_os.environ.get('KICAD_SI_ENFORCE_RADIUS', '').strip()
    if raw:
        return env_knobs.SI_ENFORCE_RADIUS
    return _DEFAULT_PRO_SI_RADIUS_MM


def _cost_mm() -> float:
    raw = _si_os.environ.get('KICAD_SI_ENFORCE_COST', '').strip()
    if raw:
        return env_knobs.SI_ENFORCE_COST
    return _DEFAULT_PRO_SI_COST_MM


def _pack_xy_np(cells: np.ndarray) -> np.ndarray:
    """Lossless uint64 packing of full signed-int32 (gx, gy) pairs (matches Rust pack_xy)."""
    gx = np.ascontiguousarray(cells[:, 0], dtype=np.int32).view(np.uint32).astype(np.uint64)
    gy = np.ascontiguousarray(cells[:, 1], dtype=np.int32).view(np.uint32).astype(np.uint64)
    return (gx << np.uint64(32)) | gy


def _unpack_xy_np(keys: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Inverse of _pack_xy_np returning (gx, gy) as int32 arrays."""
    k = np.ascontiguousarray(keys, dtype=np.uint64)
    gx = (k >> np.uint64(32)).astype(np.uint32).view(np.int32)
    gy = (k & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    return gx, gy


# ---------------------------------------------------------------------------
# Small self-contained geometry helpers (mirror quality/geometry.py semantics)
# ---------------------------------------------------------------------------

def _layer_is_shielded(layer_a: str,
                       layer_b: str,
                       copper_layers: List[str],
                       shield_nets_by_layer: Dict[str, set]) -> bool:
    """True if a solid GND plane lies between two copper layers."""
    if layer_a == layer_b:
        return False
    try:
        ia = copper_layers.index(layer_a)
        ib = copper_layers.index(layer_b)
    except ValueError:
        return False
    lo, hi = (ia, ib) if ia < ib else (ib, ia)
    for i in range(lo + 1, hi):
        mid = copper_layers[i]
        if shield_nets_by_layer.get(mid):
            return True
    return False


_NET_WRAP_RE = re.compile(r'^net-\((.*)\)$', re.IGNORECASE)
_POLARITY_TAIL_RE = re.compile(r'(?:[+-]|_[pn]|_pos|_neg|[#~])$', re.IGNORECASE)
_REFDES_TOKEN_RE = re.compile(r'^(?:u|ic|j|p|r|c|l|q|d|tp|cn|con|fb|rn|sw|y|x)\d+[a-z]?$', re.IGNORECASE)
_BUS_SIGNAL_RE = re.compile(
    r'^(?:mosi|miso|sck|sclk|clk\d*|clkin\d*|cs\d*|nss|ss\d*|sda\d*|scl\d*|'
    r'dq\d*|dqs\d*|dm\d*|ca\d*|cke\d*|odt\d*|ba\d*|bg\d*|ras|cas|we|'
    r'tx\d*|rx\d*|txd\d*|rxd\d*|txc|rxc|txen|rxdv|crs|mdc|mdio|refclk|'
    r'cmd|dat\d*|d\d+|a\d+|io\d+|dio\d*|sdio|swdio|swclk|tck|tms|tdi|tdo|trst|'
    r'dp|dm|d_p|d_n|ws|bclk|lrclk|mclk|sdin|sdout|din|dout|si|so|wp|hold)$',
    re.IGNORECASE,
)
_COMPACT_BUS_RE = re.compile(
    r'^([a-z][a-z0-9]*?)(mosi|miso|sclk|sck|clk|sda|scl|dq\d+|dqs\d*|txd\d*|rxd\d*|tx|rx|cmd|dat\d+|cs\d*|nss|ss\d*)$',
    re.IGNORECASE,
)
_NON_BUS_SIGNAL_RE = re.compile(
    r'^(?:sw|sw_node|vbus|vcc|vdd|vin|vout|vsys|vbat|pwr|gnd|agnd|dgnd|pgnd|'
    r'bst|boot|fb|comp|en|rst|reset|nreset|nrst|xtal|osc|pll|ref|vref|'
    r'sense|isense|vsense|pwm|gate|drv|drive|phase)$',
    re.IGNORECASE,
)


def _split_scope_and_leaf(n: str) -> Tuple[str, str]:
    """Return ``(sheet_scope, normalized_leaf)`` preserving hierarchical sheet scope."""
    s = (n or '').strip()
    if '/' in s:
        scope, leaf = s.rsplit('/', 1)
        scope = scope.strip('/').lower()
    else:
        scope, leaf = '', s
    leaf = leaf.strip()
    m = _NET_WRAP_RE.match(leaf)
    if m:
        leaf = m.group(1).strip()
    return scope, leaf.lower()


def _norm_name(n: str) -> str:
    """Normalized leaf net name, stripping hierarchy & Net-(...) wrappers."""
    return _split_scope_and_leaf(n)[1]


def _parse_bus_instance_and_signal(leaf: str) -> Tuple[Optional[str], Optional[str]]:
    """Parse ``leaf`` into ``(bus_instance, signal_role)`` or ``(None, None)``.

    Requires a recognized bus signal suffix so unrelated nets sharing only a
    controller/chip prefix (e.g. ``FPGA_SPI0_MOSI`` vs ``FPGA_SPI1_SCK``) yield
    distinct instances (``fpga_spi0`` vs ``fpga_spi1``).
    """
    cleaned = _POLARITY_TAIL_RE.sub('', leaf)
    toks = [t for t in re.split(r'[._\-\s]+', cleaned) if t]
    if not toks:
        return None, None
    if _NON_BUS_SIGNAL_RE.match(toks[-1]):
        return None, None
    if len(toks) >= 2:
        if _BUS_SIGNAL_RE.match(toks[-1]):
            inst_toks = toks[:-1]
            if _REFDES_TOKEN_RE.match(inst_toks[0]):
                return None, None
            return '_'.join(inst_toks), toks[-1]
        return None, None
    # Single-token compact bus names (e.g. "spi0mosi" -> ("spi0", "mosi"), "swdio" -> ("swd", "io"))
    tok = toks[0]
    if tok in ('swdio', 'swclk'):
        return 'swd', tok[3:]
    if tok in ('sda', 'scl'):
        return 'i2c', tok
    if tok in ('mosi', 'miso', 'sck', 'sclk'):
        return 'spi', tok
    m = _COMPACT_BUS_RE.match(tok)
    if m:
        inst, sig = m.group(1), m.group(2)
        if not _REFDES_TOKEN_RE.match(inst):
            return inst, sig
    return None, None


def _same_interface(name_a: str, name_b: str) -> bool:
    """True iff two nets genuinely belong to the SAME sheet-scoped bus instance.

    Prevents false exemptions across:
      - distinct hierarchical sheets (``/a/SPI_MOSI`` vs ``/b/SPI_SCK``),
      - distinct bus instances (``FPGA_SPI0_MOSI`` vs ``FPGA_SPI1_SCK``),
      - shared sheet prefixes (``/board/XTAL_IN`` vs ``/board/SW_NODE``),
      - KiCad ``Net-(...)`` wrappers (``Net-(U1-REF)`` vs ``Net-(U3-SW)``),
      - power/switch/reset nodes on a shared component.
    """
    scope_a, leaf_a = _split_scope_and_leaf(name_a)
    scope_b, leaf_b = _split_scope_and_leaf(name_b)
    if not leaf_a or not leaf_b:
        return False
    if scope_a != scope_b:
        return False
    if leaf_a == leaf_b:
        return True
    inst_a, sig_a = _parse_bus_instance_and_signal(leaf_a)
    inst_b, sig_b = _parse_bus_instance_and_signal(leaf_b)
    if inst_a is None or inst_b is None:
        return False
    return inst_a == inst_b


# ---------------------------------------------------------------------------
# Board-level classification cache (per pcb_data object)
# ---------------------------------------------------------------------------

def _classes_for(pcb_data):
    cache = getattr(pcb_data, '_si_classes_cache', None)
    if cache is None:
        import si_classes as si
        board_path = getattr(pcb_data, 'source_path', '') or ''
        cache = si.classify_board(pcb_data, board_path=board_path or None)
        try:
            pcb_data._si_classes_cache = cache
        except Exception:
            pass
    return cache


def _shield_nets_by_layer(pcb_data):
    out: Dict[str, set] = defaultdict(set)
    for z in pcb_data.zones:
        if z.net_id == 0:
            continue
        zname = z.net_name or ''
        low = zname.lstrip('/').lower()
        if 'gnd' in low or 'vss' in low or 'ground' in low:
            out[z.layer].add(z.net_id)
    return out


# ---------------------------------------------------------------------------
# Role-parameterized copper geometry cache (supports symmetric VICTIM <-> AGGRESSOR)
# ---------------------------------------------------------------------------

def _role_fingerprint(pcb_data, classes, role: str, grid_step: float = 0.1) -> str:
    """Fingerprint of rasterized copper belonging to ``role`` ('AGGRESSOR' or 'VICTIM').

    Keys on the exact rasterized grid endpoints and half-width bucket so even a
    sub-micron move crossing a grid rounding boundary (0.0499 -> 0.0501) always
    invalidates both geometry and union caches.
    """
    from routing_config import GridCoord
    gs = grid_step or 0.1
    coord = GridCoord(gs)
    parts = []
    for s in pcb_data.segments:
        if s.net_id in classes and classes[s.net_id]['class'] == role:
            gx1, gy1 = coord.to_grid(s.start_x, s.start_y)
            gx2, gy2 = coord.to_grid(s.end_x, s.end_y)
            hw_g = coord.to_grid_dist((s.width or 0.0) / 2.0)
            parts.append(f"{s.net_id}:{s.layer}:{gx1}:{gy1}:{gx2}:{gy2}:{hw_g}")
    return '|'.join(sorted(parts))


def _aggressor_fingerprint(pcb_data, classes, grid_step: float = 0.1) -> str:
    """Backward-compatible wrapper for AGGRESSOR copper fingerprint."""
    return _role_fingerprint(pcb_data, classes, 'AGGRESSOR', grid_step=grid_step)


def _layer_cost_tuple(config) -> Tuple[float, ...]:
    """Per-layer cost multipliers normalized from get_layer_costs() (1000 -> 1.0x).
    Preserves negative forbidden-layer sentinels (< 0) verbatim so destination
    field construction skips forbidden layers without stripping them as sources.
    """
    if hasattr(config, 'get_layer_costs'):
        try:
            out = []
            for c in config.get_layer_costs():
                if c < 0:
                    out.append(-1.0)
                elif c > 0:
                    out.append(round(float(c) / 1000.0, 3))
                else:
                    out.append(1.0)
            return tuple(out)
        except Exception:
            pass
    return tuple(1.0 for _ in getattr(config, 'layers', ()))


def _build_role_geometry(pcb_data, config, classes, role: str,
                         radius_mm: Optional[float] = None,
                         cost_mm: Optional[float] = None):
    """Build per-layer segment geometry + offset tables for copper of ``role``."""
    seg_nets = set()
    for s in pcb_data.segments:
        seg_nets.add(s.net_id)

    role_nets = set()
    for nid, inf in classes.items():
        if nid == -1 or nid not in seg_nets:
            continue
        if inf['class'] == role:
            role_nets.add(nid)
    if not role_nets:
        return {}

    by_layer: Dict[str, List] = defaultdict(list)
    for s in pcb_data.segments:
        if s.net_id in role_nets:
            by_layer[s.layer].append(s)

    shield_by_layer = _shield_nets_by_layer(pcb_data)
    copper_layers = list(getattr(pcb_data.board_info,
                                 'copper_layers', []) or [])
    layer_map = {name: i for i, name in enumerate(config.layers)}

    if radius_mm is None:
        radius_mm = _radius_mm()
    if cost_mm is None:
        cost_mm = _cost_mm()
    grid_step = config.grid_step or 0.1

    # Which routing layers receive fields from which source layers.
    layer_sources: Dict[int, List] = defaultdict(list)
    for alayer in by_layer:
        if alayer in layer_map:
            layer_sources[layer_map[alayer]].extend(by_layer[alayer])
        try:
            ai = copper_layers.index(alayer)
        except ValueError:
            continue
        for adj in (ai - 1, ai + 1):
            if adj < 0 or adj >= len(copper_layers):
                continue
            vlayer = copper_layers[adj]
            if vlayer not in layer_map:
                continue
            if _layer_is_shielded(alayer, vlayer,
                                  copper_layers,
                                  shield_by_layer):
                continue
            layer_sources[layer_map[vlayer]].extend(by_layer[alayer])

    radius_grid = max(1, int(round(radius_mm / grid_step)))
    cost_grid = config.cell_cost(cost_mm)
    if cost_grid <= 0:
        return {}
    sample_every = max(1, int(round(0.5 / grid_step)))

    from obstacle_costs import _get_proximity_offsets_np
    from bresenham_utils import walk_line
    from routing_config import GridCoord
    coord = GridCoord(grid_step)

    layer_costs = _layer_cost_tuple(config)
    geo: Dict[int, List] = defaultdict(list)
    for lidx in sorted(layer_sources):
        if 0 <= lidx < len(layer_costs) and layer_costs[lidx] < 0:
            continue  # forbidden destination layer (source copper still projects to neighbors)
        segs_list = layer_sources[lidx]
        lc = layer_costs[lidx] if 0 <= lidx < len(layer_costs) and layer_costs[lidx] > 0 else 1.0
        # Scale SI penalty by layer cost (capped at 6x) so high-cost layers
        # (e.g. 2L B.Cu at 8.0x) respect the same mm-equivalent keepaway as F.Cu.
        layer_cost_grid = int(round(cost_grid * max(1.0, min(lc, 6.0))))
        if layer_cost_grid <= 0:
            continue
        by_width: Dict[int, List] = defaultdict(list)
        for s in segs_list:
            hw_grid = coord.to_grid_dist((s.width or 0.0) / 2.0)
            by_width[hw_grid].append(s)
        for hw_grid in sorted(by_width):
            offsets_np = _get_proximity_offsets_np(radius_grid,
                                                   layer_cost_grid,
                                                   hw_grid)
            if len(offsets_np) == 0:
                continue
            off_cells = offsets_np[:, :2].astype(np.int64)
            off_cost = offsets_np[:, 2].astype(np.int64)
            for s in by_width[hw_grid]:
                gx1, gy1 = coord.to_grid(s.start_x, s.start_y)
                gx2, gy2 = coord.to_grid(s.end_x, s.end_y)
                pts = list(walk_line(gx1, gy1, gx2, gy2))[::sample_every]
                if not pts:
                    continue
                pts_arr = np.asarray(pts, dtype=np.int64)
                geo[lidx].append((s.net_id, pts_arr, off_cells, off_cost))
    return dict(geo)


def _build_aggressor_geometry(pcb_data, config, classes):
    return _build_role_geometry(pcb_data, config, classes, 'AGGRESSOR')


def _get_role_geometry(pcb_data, config, classes, role: str, fp=None):
    gs = config.grid_step or 0.1
    if fp is None:
        fp = _role_fingerprint(pcb_data, classes, role, grid_step=gs)
    _rg = max(1, int(round(_radius_mm() / gs)))
    _cg = config.cell_cost(_cost_mm())
    key = (role, fp, _rg, _cg,
           round(gs, 6), tuple(config.layers), _layer_cost_tuple(config))
    cache = getattr(pcb_data, '_si_role_geo_cache', None)
    if cache is None:
        cache = {}
        try:
            pcb_data._si_role_geo_cache = cache
        except Exception:
            pass
    if role in cache and cache[role][0] == key:
        return cache[role][1]
    geo = _build_role_geometry(pcb_data, config, classes, role)
    cache[role] = (key, geo)
    return geo


def _get_aggressor_geometry(pcb_data, config, classes, fp=None):
    return _get_role_geometry(pcb_data, config, classes, 'AGGRESSOR', fp=fp)


def _accumulate_field(geo, classes, exclude_nids=None):
    """Accumulate the SI field from role geometry into an (N,4) int32 array."""
    out_layers: List[int] = []
    out_cells: List[np.ndarray] = []
    out_costs: List[np.ndarray] = []
    for lidx in sorted(geo):
        layer_cells: List[np.ndarray] = []
        layer_costs: List[np.ndarray] = []
        for src_nid, pts_arr, off_cells, off_cost in geo[lidx]:
            if exclude_nids and src_nid in exclude_nids:
                continue
            cells = pts_arr[:, None, :] + off_cells[None, :, :]
            cells = cells.reshape(-1, 2)
            costs = np.broadcast_to(off_cost[None, :],
                                    (len(pts_arr), len(off_cost))).reshape(-1)
            layer_cells.append(cells)
            layer_costs.append(costs)
        if not layer_cells:
            continue
        all_cells = np.concatenate(layer_cells, axis=0)
        all_costs = np.concatenate(layer_costs, axis=0)
        keyed = _pack_xy_np(all_cells)
        uniq, inv = np.unique(keyed, return_inverse=True)
        max_cost = np.zeros(len(uniq), dtype=np.int64)
        np.maximum.at(max_cost, inv, all_costs.astype(np.int64))
        gx, gy = _unpack_xy_np(uniq)
        out_layers.append(np.full(len(uniq), lidx, dtype=np.int32))
        out_cells.append(np.stack([gx, gy], axis=1))
        out_costs.append(max_cost.astype(np.int32))
    if not out_layers:
        return np.empty((0, 4), dtype=np.int32)
    layers_arr = np.concatenate(out_layers)
    cells_arr = np.concatenate(out_cells)
    costs_arr = np.concatenate(out_costs)
    return np.concatenate([layers_arr[:, None], cells_arr, costs_arr[:, None]],
                          axis=1).astype(np.int32)


def _get_role_union_field(pcb_data, config, classes, role: str, fp=None):
    """Cached union field for all copper of ``role`` (no same-interface filter)."""
    gs = config.grid_step or 0.1
    if fp is None:
        fp = _role_fingerprint(pcb_data, classes, role, grid_step=gs)
    _rg = max(1, int(round(_radius_mm() / gs)))
    _cg = config.cell_cost(_cost_mm())
    key = (role, fp, _rg, _cg,
           round(gs, 6), tuple(config.layers), _layer_cost_tuple(config))
    cache = getattr(pcb_data, '_si_role_union_cache', None)
    if cache is None:
        cache = {}
        try:
            pcb_data._si_role_union_cache = cache
        except Exception:
            pass
    if role in cache and cache[role][0] == key:
        return cache[role][1]
    geo = _get_role_geometry(pcb_data, config, classes, role, fp=fp)
    arr = _accumulate_field(geo, classes) if geo else np.empty((0, 4), dtype=np.int32)
    cache[role] = (key, arr)
    return arr


def _get_union_field(pcb_data, config, classes, fp=None):
    return _get_role_union_field(pcb_data, config, classes, 'AGGRESSOR', fp=fp)


def _own_pad_exempt_layer_cells(pcb_data, config, net_id: int) -> Dict[int, np.ndarray]:
    """Per-layer grid cells (N,2) covering net_id's own pads + 0.2mm approach band.

    Scoped strictly to the copper layers each pad actually occupies (so an
    F.Cu-only SMD pad never strips SI protection on B.Cu), and uses each pad's
    board-frame rectangular half-extents rather than an oversized circle.
    """
    from kicad_parser import pad_is_plated_through
    from routing_config import GridCoord
    grid_step = config.grid_step or 0.1
    coord = GridCoord(grid_step)
    layer_map = {name: i for i, name in enumerate(config.layers)}
    all_lidxs = list(range(len(config.layers)))
    by_layer: Dict[int, List[Tuple[int, int]]] = defaultdict(list)

    for p in pcb_data.pads_by_net.get(net_id, []):
        p_layers = list(getattr(p, 'layers', None) or ())
        if pad_is_plated_through(p):
            lidxs = all_lidxs
        else:
            from net_queries import expand_pad_layers
            lidxs = [layer_map[L] for L in expand_pad_layers(p_layers, list(config.layers)) if L in layer_map]
        if not lidxs:
            continue
        sx = float(getattr(p, 'size_x', 0.0) or 0.0)
        sy = float(getattr(p, 'size_y', 0.0) or 0.0)
        hx = max(1, int(math.ceil((sx / 2.0 + 0.2) * coord.inv_step)))
        hy = max(1, int(math.ceil((sy / 2.0 + 0.2) * coord.inv_step)))
        gx, gy = coord.to_grid(p.global_x, p.global_y)
        pts = [(gx + ex, gy + ey)
               for ex in range(-hx, hx + 1)
               for ey in range(-hy, hy + 1)]
        for lidx in lidxs:
            by_layer[lidx].extend(pts)

    return {lidx: np.asarray(pts, dtype=np.int32) for lidx, pts in by_layer.items() if pts}


def _filter_own_pad_exempt(arr: np.ndarray, pcb_data, config, net_id: int) -> np.ndarray:
    """Strip SI penalty from cells immediately surrounding net_id's own pads (per-layer)."""
    if len(arr) == 0:
        return arr
    exempt_by_layer = _own_pad_exempt_layer_cells(pcb_data, config, net_id)
    if not exempt_by_layer:
        return arr
    if _rust_filter_own_pad_exempt is not None:
        return _rust_filter_own_pad_exempt(
            np.ascontiguousarray(arr, dtype=np.int32),
            [(int(lidx), np.ascontiguousarray(ex_pts, dtype=np.int32))
             for lidx, ex_pts in exempt_by_layer.items() if len(ex_pts)],
        )
    keep = np.ones(len(arr), dtype=bool)
    for lidx, ex_pts in exempt_by_layer.items():
        layer_idx = np.nonzero(arr[:, 0] == lidx)[0]
        if len(layer_idx) == 0:
            continue
        ex_keys = np.unique(_pack_xy_np(ex_pts))
        arr_keys = _pack_xy_np(arr[layer_idx, 1:3])
        keep[layer_idx] = ~np.isin(arr_keys, ex_keys)
    if keep.all():
        return arr
    return arr[keep]


# ---------------------------------------------------------------------------
# Field computation + stamping entry points
# ---------------------------------------------------------------------------

_SI_OWN_PAD_EXEMPT_CACHE_MAX = 512
_SI_OWN_PAD_EXEMPT_CELLS_MAX = 500_000
_SCALAR_NUM_TYPES = (int, float, np.integer, np.floating)
_SEQ_LAYER_TYPES = (list, tuple, set, frozenset)


def _own_pad_exempt_signature(pads, config):
    """Return an immutable signature capturing every field read by
    `_own_pad_exempt_layer_cells`, or None when any pad uses non-standard
    mutable/iterator/missing representations (fall back to uncached compute)."""
    gs_raw = config.grid_step or 0.1
    if not isinstance(gs_raw, _SCALAR_NUM_TYPES) or isinstance(gs_raw, bool):
        return None
    gs = float(gs_raw)
    if math.isnan(gs):
        return None
    cfg_layers = getattr(config, 'layers', None)
    if not isinstance(cfg_layers, _SEQ_LAYER_TYPES):
        return None
    layers_t = tuple(cfg_layers)
    pad_sigs = []
    for p in pads:
        pl = getattr(p, 'layers', None)
        if pl is not None and not isinstance(pl, _SEQ_LAYER_TYPES):
            return None
        gx = getattr(p, 'global_x', None)
        gy = getattr(p, 'global_y', None)
        sx = getattr(p, 'size_x', 0.0)
        sy = getattr(p, 'size_y', 0.0)
        if not (isinstance(gx, _SCALAR_NUM_TYPES) and isinstance(gy, _SCALAR_NUM_TYPES)
                and isinstance(sx, _SCALAR_NUM_TYPES) and isinstance(sy, _SCALAR_NUM_TYPES)):
            return None
        fgx, fgy, fsx, fsy = float(gx), float(gy), float(sx), float(sy)
        if math.isnan(fgx) or math.isnan(fgy) or math.isnan(fsx) or math.isnan(fsy):
            return None
        drill = getattr(p, 'drill', None)
        if drill is not None:
            if not isinstance(drill, _SCALAR_NUM_TYPES) or isinstance(drill, bool):
                return None
            drill = float(drill)
            if math.isnan(drill):
                return None
        pad_sigs.append((
            fgx,
            fgy,
            fsx,
            fsy,
            getattr(p, 'pad_type', ''),
            drill,
            tuple(pl) if pl else (),
        ))
    return (gs, layers_t, tuple(pad_sigs))


def _own_pad_exempt_pairs(pcb_data, config, net_id: int) -> List[Tuple[int, np.ndarray]]:
    """Return [(layer_idx, contiguous (M, 2) int32 pts), ...] for Rust exempt stamping."""
    pads = pcb_data.pads_by_net.get(net_id, ())
    if not pads:
        return []
    use_cache = bool(env_knobs.CACHE_BY_NET)
    sig = _own_pad_exempt_signature(pads, config) if use_cache else None
    cache = None
    if sig is not None:
        cache = getattr(pcb_data, '_si_own_pad_exempt_cache', None)
        if isinstance(cache, OrderedDict):
            hit = cache.get(net_id)
            if hit is not None and hit[0] == sig:
                cache.move_to_end(net_id)
                return list(hit[1])
        else:
            cache = OrderedDict()
            try:
                pcb_data._si_own_pad_exempt_cache = cache
            except Exception:
                pass
    exempt_by_layer = _own_pad_exempt_layer_cells(pcb_data, config, net_id)
    out = [
        (int(lidx), np.ascontiguousarray(ex_pts, dtype=np.int32))
        for lidx, ex_pts in exempt_by_layer.items()
        if len(ex_pts)
    ] if exempt_by_layer else []
    if sig is not None and cache is not None:
        entry_cells = sum(len(a) for _, a in out)
        if entry_cells <= _SI_OWN_PAD_EXEMPT_CELLS_MAX:
            for _, a in out:
                a.flags.writeable = False
            cache[net_id] = (sig, tuple(out), entry_cells)
            cache.move_to_end(net_id)
            total_cells = sum(v[2] for v in cache.values())
            while len(cache) > _SI_OWN_PAD_EXEMPT_CACHE_MAX or (
                len(cache) > 1 and total_cells > _SI_OWN_PAD_EXEMPT_CELLS_MAX
            ):
                _, ev = cache.popitem(last=False)
                total_cells -= ev[2]
    return out


def _compute_victim_si_field_raw(pcb_data,
                                 config,
                                 net_id: int,
                                 classes=None) -> np.ndarray:
    """Unfiltered (N, 4) int32 [layer_idx, gx, gy, cost] for a VICTIM or AGGRESSOR net."""
    if not env_knobs.SI_ENFORCE:
        return np.empty((0, 4), dtype=np.int32)
    if classes is None:
        classes = _classes_for(pcb_data)
    info = classes.get(net_id)
    if info is None:
        return np.empty((0, 4), dtype=np.int32)
    net_cls = info['class']
    if net_cls == 'VICTIM':
        opp_role = 'AGGRESSOR'
    elif net_cls == 'AGGRESSOR':
        opp_role = 'VICTIM'
    else:
        return np.empty((0, 4), dtype=np.int32)

    net_name = info['name'] or ''
    gs = config.grid_step or 0.1
    _fp = (_role_fingerprint(pcb_data, classes, opp_role, grid_step=gs)
           if env_knobs.CACHE_BY_NET else None)
    geo = _get_role_geometry(pcb_data, config, classes, opp_role, fp=_fp)
    if not geo:
        return np.empty((0, 4), dtype=np.int32)

    exclude_nids = {net_id}
    for src_nid in set(a[0] for segs in geo.values() for a in segs):
        _sinf = classes.get(src_nid)
        if _sinf is not None and _same_interface(net_name,
                                                 _sinf.get('name') or ''):
            exclude_nids.add(src_nid)

    if exclude_nids == {net_id}:
        return _get_role_union_field(pcb_data, config, classes, opp_role, fp=_fp)
    return _accumulate_field(geo, classes, exclude_nids=exclude_nids)


def compute_victim_si_field(pcb_data,
                            config,
                            net_id: int,
                            classes=None) -> np.ndarray:
    """Return (N,4) int32 [layer_idx,gx,gy,cost] for a VICTIM or AGGRESSOR net.

    Symmetric SI enforcement:
      * VICTIM nets receive proximity costs from already-routed AGGRESSOR copper.
      * AGGRESSOR nets receive proximity costs from already-routed VICTIM copper.
      * NEUTRAL/SHIELD nets receive an empty array.
    """
    arr = _compute_victim_si_field_raw(pcb_data, config, net_id, classes=classes)
    if len(arr) == 0:
        return arr
    return _filter_own_pad_exempt(arr, pcb_data, config, net_id)


_SI_NET_PF_CACHE_MAX = 2048
_SI_BUCKET_PF_CACHE_MAX = 128
_SI_UNION_PF_CACHE_MAX = 16
_SI_LAST_FULL_CACHE_MAX = 8
_SI_PF_CELLS_MAX = 4_000_000
_SI_BUCKET_PF_CELLS_MAX = 8_000_000
_SI_UNION_PF_CELLS_MAX = 8_000_000


def _evict_si_pf_lru(cache, max_entries: int, max_cells: int, get_len) -> None:
    total = sum(get_len(v) for v in cache.values())
    while len(cache) > max_entries or (len(cache) > 1 and total > max_cells):
        _, evicted = cache.popitem(last=False)
        total -= get_len(evicted)


def _compute_victim_si_pf(pcb_data, config, net_id: int, classes=None):
    """Wave 35B: Build/retrieve cached Rust ProximityField for a VICTIM or AGGRESSOR net.

    Maintains per-src_nid Rust ProximityFields (rasterized directly in Rust via
    `rasterize_slot_field`, zero Python `walk_line`, zero NumPy `np.unique`)
    plus a bounded union/bus-excluded ProximityField cache keyed strictly on
    monotonic Rust `state_token`s. Bit-exact with `_compute_victim_si_field_raw`.
    """
    if (not env_knobs.SI_ENFORCE
            or _RustProximityField is None
            or not hasattr(_RustProximityField, 'rasterize_slot_field')):
        return None
    if classes is None:
        classes = _classes_for(pcb_data)
    info = classes.get(net_id)
    if info is None:
        return None
    net_cls = info['class']
    if net_cls == 'VICTIM':
        opp_role = 'AGGRESSOR'
    elif net_cls == 'AGGRESSOR':
        opp_role = 'VICTIM'
    else:
        return None

    gs = config.grid_step or 0.1
    radius_mm = _radius_mm()
    cost_mm = _cost_mm()
    radius_grid = max(1, int(round(radius_mm / gs)))
    cost_grid = config.cell_cost(cost_mm)
    if cost_grid <= 0:
        return None
    sample_every = max(1, int(round(0.5 / gs)))
    layers_t = tuple(config.layers)
    n_layers = len(layers_t)
    if n_layers <= 0:
        return None
    role_nids = {
        nid for nid, inf in classes.items()
        if nid != -1 and inf['class'] == opp_role
    }
    if not role_nids:
        return None

    segs_by_nid: Dict[int, List] = {}
    for s in pcb_data.segments:
        nid = s.net_id
        if nid in role_nids:
            lst = segs_by_nid.get(nid)
            if lst is None:
                segs_by_nid[nid] = [s]
            else:
                lst.append(s)
    if not segs_by_nid:
        return None

    net_name = info['name'] or ''
    exclude_nids = {net_id}
    for src_nid in segs_by_nid:
        if src_nid == net_id:
            continue
        _sinf = classes.get(src_nid)
        if _sinf is not None and _same_interface(net_name, _sinf.get('name') or ''):
            exclude_nids.add(src_nid)

    included_nids = sorted(nid for nid in segs_by_nid if nid not in exclude_nids)
    if not included_nids:
        return None

    # L2: Defer board_info/zones access until after empty-role/empty-segs early-outs.
    layer_costs = _layer_cost_tuple(config)
    layer_map = {name: i for i, name in enumerate(layers_t)}
    copper_layers = tuple(getattr(getattr(pcb_data, 'board_info', None), 'copper_layers', ()) or ())
    shield_by_layer = _shield_nets_by_layer(pcb_data)
    shield_key = tuple(sorted((k, tuple(sorted(v))) for k, v in shield_by_layer.items()))

    # Precompute destination routing layer indices + scaled cost per source copper layer
    dest_by_src: Dict[str, List[Tuple[int, int]]] = {}
    cu_index = {name: idx for idx, name in enumerate(copper_layers)}
    all_src_layers = set()
    for nid in included_nids:
        for s in segs_by_nid[nid]:
            all_src_layers.add(s.layer)
    for alayer in all_src_layers:
        d_lidxs = []
        if alayer in layer_map:
            d_lidxs.append(layer_map[alayer])
        ai = cu_index.get(alayer)
        if ai is not None:
            for adj in (ai - 1, ai + 1):
                if 0 <= adj < len(copper_layers):
                    vlayer = copper_layers[adj]
                    if vlayer in layer_map and not _layer_is_shielded(
                        alayer, vlayer, copper_layers, shield_by_layer
                    ):
                        d_lidxs.append(layer_map[vlayer])
        targets = []
        for lidx in d_lidxs:
            if 0 <= lidx < len(layer_costs) and layer_costs[lidx] < 0:
                continue
            lc = layer_costs[lidx] if (0 <= lidx < len(layer_costs) and layer_costs[lidx] > 0) else 1.0
            lcg = int(round(cost_grid * max(1.0, min(lc, 6.0))))
            if lcg > 0:
                targets.append((lidx, lcg))
        if targets:
            dest_by_src[alayer] = targets

    params_key = (
        opp_role, radius_grid, cost_grid, sample_every,
        round(gs, 6), layers_t, layer_costs, shield_key, copper_layers,
    )

    from collections import OrderedDict
    use_cache = bool(env_knobs.CACHE_BY_NET)
    if use_cache:
        net_cache = getattr(pcb_data, '_si_net_pf_cache', None)
        if not isinstance(net_cache, OrderedDict):
            net_cache = OrderedDict()
            try:
                pcb_data._si_net_pf_cache = net_cache
            except Exception:
                pass
    else:
        net_cache = None

    from routing_config import GridCoord
    coord = GridCoord(gs)
    inv_step = coord.inv_step
    _round = round
    _int = int

    included_pfs = []
    for src_nid in included_nids:
        segs = segs_by_nid[src_nid]
        # Exact quantized geometry tuple for this single net (order-preserving, 100% rip/restore safe)
        q_segs = []
        for s in segs:
            if s.layer not in dest_by_src:
                continue
            gx1 = _round(s.start_x * inv_step)
            gy1 = _round(s.start_y * inv_step)
            gx2 = _round(s.end_x * inv_step)
            gy2 = _round(s.end_y * inv_step)
            hw_g = _int(((s.width or 0.0) / 2.0) * inv_step)
            q_segs.append((s.layer, gx1, gy1, gx2, gy2, hw_g))
        if not q_segs:
            continue
        seg_fp = tuple(q_segs)
        ck = (params_key, src_nid)
        hit = net_cache.get(ck) if net_cache is not None else None
        if hit is not None and hit[0] == seg_fp:
            net_cache.move_to_end(ck)
            net_pf = hit[1]
        else:
            net_pf = _RustProximityField(n_layers)
            per_lidx: Dict[int, Tuple[list, dict, list]] = {}
            for alayer, gx1, gy1, gx2, gy2, hw_g in q_segs:
                for lidx, lcg in dest_by_src[alayer]:
                    st = per_lidx.get(lidx)
                    if st is None:
                        st = ([], {}, [])
                        per_lidx[lidx] = st
                    offs_list, bmap, r_segs = st
                    bk = (hw_g, lcg)
                    bi = bmap.get(bk)
                    if bi is None:
                        offs = _get_proximity_offsets_tuples(radius_grid, lcg, hw_g)
                        if offs:
                            bi = len(offs_list)
                            offs_list.append(offs)
                        else:
                            bi = -1
                        bmap[bk] = bi
                    if bi >= 0:
                        r_segs.append((gx1, gy1, gx2, gy2, bi))
            for lidx in sorted(per_lidx):
                offs_list, _, r_segs = per_lidx[lidx]
                if r_segs:
                    net_pf.rasterize_slot_field(int(lidx), r_segs, offs_list, int(sample_every))
            if net_cache is not None:
                net_cache[ck] = (seg_fp, net_pf)
                net_cache.move_to_end(ck)
                _evict_si_pf_lru(net_cache, _SI_NET_PF_CACHE_MAX, _SI_PF_CELLS_MAX, lambda v: v[1].len())
        if not net_pf.is_empty():
            included_pfs.append((src_nid, net_pf))

    if not included_pfs:
        return None
    if len(included_pfs) == 1:
        return included_pfs[0][1]

    if not use_cache:
        merged = _RustProximityField(n_layers)
        for _, npf in included_pfs:
            merged.merge_from(npf)
        return merged

    union_cache = getattr(pcb_data, '_si_union_pf_cache', None)
    if not isinstance(union_cache, OrderedDict):
        union_cache = OrderedDict()
        try:
            pcb_data._si_union_pf_cache = union_cache
        except Exception:
            pass

    tok_tuple = tuple((nid, pf.state_token) for nid, pf in included_pfs)
    ukey = (params_key, tok_tuple)
    uhit = union_cache.get(ukey)
    if uhit is not None:
        union_cache.move_to_end(ukey)
        return uhit

    # Pure-append incremental merge for the full role union (or matching subset)
    last_full = getattr(pcb_data, '_si_last_full_union_pf', None)
    if not isinstance(last_full, OrderedDict):
        last_full = OrderedDict()
        try:
            pcb_data._si_last_full_union_pf = last_full
        except Exception:
            pass

    merged = None
    is_full_union = (len(exclude_nids) == 1)
    if is_full_union:
        prev = last_full.get(params_key)
        if prev is not None:
            prev_ukey, prev_map, prev_pf = prev
            if len(included_pfs) > len(prev_map):
                cur_map = dict(tok_tuple)
                if all(cur_map.get(k) == v for k, v in prev_map.items()):
                    # Clone O(1) Arc and merge only newly added net PFs
                    union_cache.pop(prev_ukey, None)
                    last_full.pop(params_key, None)
                    merged = prev_pf.clone_field()
                    del prev, prev_pf
                    for nid, npf in included_pfs:
                        if nid not in prev_map:
                            merged.merge_from(npf)

    if merged is None:
        if len(included_pfs) >= 24:
            # Wave 50: 16-net bucketed ProximityField merge (keyed by src_nid >> 4).
            # Since tile max-merge is associative & commutative, merging cached
            # 16-net bucket PFs is 100% bit-exact while cutting ~150-net rebuilds
            # on same-interface exclusions to ~10 bucket merges.
            bucket_cache = getattr(pcb_data, '_si_bucket_pf_cache', None)
            if not isinstance(bucket_cache, OrderedDict):
                bucket_cache = OrderedDict()
                try:
                    pcb_data._si_bucket_pf_cache = bucket_cache
                except Exception:
                    pass
            buckets: Dict[int, List[Tuple[int, object]]] = {}
            for src_nid, npf in included_pfs:
                bid = (src_nid >> 4) if isinstance(src_nid, int) else (hash(src_nid) & 0xF)
                bl = buckets.get(bid)
                if bl is None:
                    buckets[bid] = [(src_nid, npf)]
                else:
                    bl.append((src_nid, npf))
            merged = _RustProximityField(n_layers)
            for bid in sorted(buckets):
                bl = buckets[bid]
                if len(bl) == 1:
                    merged.merge_from(bl[0][1])
                    continue
                bkey = (params_key, bid, tuple((nid, pf.state_token) for nid, pf in bl))
                bpf = bucket_cache.get(bkey)
                if bpf is not None:
                    bucket_cache.move_to_end(bkey)
                else:
                    bpf = _RustProximityField(n_layers)
                    for _, npf in bl:
                        bpf.merge_from(npf)
                    bucket_cache[bkey] = bpf
                    bucket_cache.move_to_end(bkey)
                    _evict_si_pf_lru(bucket_cache, _SI_BUCKET_PF_CACHE_MAX, _SI_BUCKET_PF_CELLS_MAX, lambda v: v.len())
                merged.merge_from(bpf)
        else:
            merged = _RustProximityField(n_layers)
            for _, npf in included_pfs:
                merged.merge_from(npf)

    union_cache[ukey] = merged
    union_cache.move_to_end(ukey)
    _evict_si_pf_lru(union_cache, _SI_UNION_PF_CACHE_MAX, _SI_UNION_PF_CELLS_MAX, lambda v: v.len())
    if is_full_union:
        last_full[params_key] = (ukey, dict(tok_tuple), merged)
        last_full.move_to_end(params_key)
        while len(last_full) > _SI_LAST_FULL_CACHE_MAX:
            last_full.popitem(last=False)
    return merged


def stamp_victim_si_field(obstacles,
                          pcb_data,
                          config,
                          net_id: int,
                          classes=None) -> int:
    """Stamp symmetric SI enforcement + reference-plane void/split avoidance costs.

    Wave 35: Uses zero-copy `attach_exempt_proximity_fields` (O(1) Arc attach +
    tiny per-net sparse tile bitmask for own-pad exemptions) and per-net cached
    Rust ProximityFields for victim/aggressor SI.
    """
    orig_classes = classes
    if classes is None:
        try:
            classes = _classes_for(pcb_data)
        except Exception:
            classes = None

    if (_RustProximityField is not None
            and hasattr(obstacles, 'attach_exempt_proximity_fields')
            and getattr(obstacles, 'num_layers', None) == len(config.layers)):
        entries = []
        si_pf = _compute_victim_si_pf(pcb_data, config, net_id, classes=classes)
        if si_pf is not None and not si_pf.is_empty():
            entries.append((si_pf, None))
        req = _prepare_ref_plane_request(pcb_data, config, net_id, classes=orig_classes)
        if req is not None:
            is_signal, want_poured, eff_cost_mm = req
            static_pf = _static_ref_void_pf(pcb_data, config, eff_cost_mm) if is_signal else None
            sig_pf, poured_pf, skip_poured = _dynamic_ref_slot_field_pfs(
                pcb_data, config, eff_cost_mm,
                want_signal_layers=is_signal,
                want_poured_layers=want_poured,
                net_id=net_id,
            )
            if static_pf is not None and not static_pf.is_empty():
                entries.append((static_pf, None))
            if sig_pf is not None and not sig_pf.is_empty():
                entries.append((sig_pf, None))
            if poured_pf is not None and not poured_pf.is_empty():
                entries.append((poured_pf, skip_poured))
        if not entries:
            return 0
        exempt_pairs = _own_pad_exempt_pairs(pcb_data, config, net_id)
        return obstacles.attach_exempt_proximity_fields(entries, exempt_pairs)

    total = 0
    exempt_pairs = None
    raw_arr = _compute_victim_si_field_raw(pcb_data, config, net_id, classes=classes)
    if len(raw_arr):
        if hasattr(obstacles, 'set_layer_proximity_batches_exempt'):
            exempt_pairs = _own_pad_exempt_pairs(pcb_data, config, net_id)
            total += obstacles.set_layer_proximity_batches_exempt(
                [np.ascontiguousarray(raw_arr, dtype=np.int32)],
                exempt_pairs,
            )
        else:
            arr = _filter_own_pad_exempt(raw_arr, pcb_data, config, net_id)
            if len(arr):
                obstacles.set_layer_proximity_batch(arr)
                total += len(arr)
    total += stamp_reference_plane_field(
        obstacles, pcb_data, config, net_id,
        classes=orig_classes, _exempt_pairs=exempt_pairs,
    )
    return total


def si_field_summary(pcb_data,
                     config,
                     classes=None) -> Dict[str, int]:
    """Count victim/aggressor nets with copper (diagnostic)."""
    if classes is None:
        classes = _classes_for(pcb_data)
    seg_nets = set()
    for s in pcb_data.segments:
        seg_nets.add(s.net_id)
    victims = sum(1 for nid, inf in classes.items()
                  if nid != -1 and nid in seg_nets and inf['class'] == 'VICTIM')
    aggressors = sum(1 for nid, inf in classes.items()
                     if nid != -1 and nid in seg_nets and inf['class'] == 'AGGRESSOR')
    return {'victim_nets_with_copper': victims,
            'aggressor_nets_with_copper': aggressors}


# ---------------------------------------------------------------------------
# Adaptive per-net helpers (kept compatible for KICAD_SI_ADAPTIVE experiments)
# ---------------------------------------------------------------------------

_ADAPTIVE_MIN_R = 0.4
_ADAPTIVE_DENSE_BASE_R = 0.8
_ADAPTIVE_MAX_R = 1.6
_ADAPTIVE_SPARSE_MED = 5.0
_ADAPTIVE_MIN_PADS = 3
_ADAPTIVE_WINDOW = 2.0


def _adaptive_enabled() -> bool:
    return (_si_os.environ.get('KICAD_SI_ADAPTIVE', '0').strip().lower()
            not in ('0', 'false', 'off', 'no'))


def _adaptive_force_radius() -> float:
    try:
        return float(_si_os.environ.get('KICAD_SI_ADAPTIVE_FORCE_RADIUS', '0') or 0)
    except ValueError:
        return 0.0


def _adaptive_radius_for(frac_close: float) -> float:
    frac = max(0.0, min(1.0, float(frac_close)))
    return _ADAPTIVE_DENSE_BASE_R + (_ADAPTIVE_MAX_R - _ADAPTIVE_DENSE_BASE_R) * frac


def _adaptive_cost_for(radius: float) -> float:
    return _cost_mm() * (0.5 + 0.5 * radius / 0.8)


def _aggressor_point_trees(pcb_data, classes, fp=None):
    if fp is None:
        fp = _aggressor_fingerprint(pcb_data, classes)
    cache = getattr(pcb_data, '_si_aggr_pt_cache', None)
    if cache is not None and cache[0] == fp:
        return cache[1]
    aggr_pts = defaultdict(list)
    for s in pcb_data.segments:
        if s.net_id in classes and classes[s.net_id]['class'] == 'AGGRESSOR':
            dx = s.end_x - s.start_x
            dy = s.end_y - s.start_y
            L = (dx * dx + dy * dy) ** 0.5
            if L < 1e-9:
                aggr_pts[s.layer].append((s.start_x, s.start_y))
                continue
            n = max(1, int(L / 0.2))
            for i in range(n + 1):
                t = i / n
                aggr_pts[s.layer].append((s.start_x + dx * t,
                                          s.start_y + dy * t))
    trees = {}
    if aggr_pts:
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            trees = {}
        else:
            for layer, pts in aggr_pts.items():
                trees[layer] = cKDTree(pts)
    try:
        pcb_data._si_aggr_pt_cache = (fp, trees)
    except Exception:
        pass
    return trees


def _pad_to_aggressor_distances(pcb_data, classes, net_id, fp=None):
    trees = _aggressor_point_trees(pcb_data, classes, fp=fp)
    if not trees:
        return []
    out = []
    for p in pcb_data.pads_by_net.get(net_id, []):
        best = None
        for pl in p.layers:
            t = trees.get(pl)
            if t is None:
                continue
            d, _ = t.query([[p.global_x, p.global_y]])
            d0 = float(d[0])
            if best is None or d0 < best:
                best = d0
        if best is not None:
            out.append(best)
    return out


def _board_median_pad_dist(pcb_data, classes, fp=None):
    fp2 = fp if fp is not None else _aggressor_fingerprint(pcb_data, classes)
    cache = getattr(pcb_data, '_si_board_med_cache', None)
    if cache is not None and cache[0] == fp2:
        return cache[1]
    all_dists = []
    for nid, inf in classes.items():
        if nid == -1 or inf['class'] != 'VICTIM':
            continue
        all_dists.extend(_pad_to_aggressor_distances(pcb_data, classes, nid,
                                                     fp=fp2))
    if not all_dists:
        med = None
    else:
        all_dists.sort()
        med = all_dists[len(all_dists) // 2]
    try:
        pcb_data._si_board_med_cache = (fp2, med)
    except Exception:
        pass
    return med


def _adaptive_radius_for_net(pcb_data, classes, net_id, fp=None):
    if not _adaptive_enabled():
        return _radius_mm()
    _force = _adaptive_force_radius()
    if _force > 0:
        return _force
    cache = getattr(pcb_data, '_si_adaptive_radius_cache', None)
    if cache is None:
        cache = {}
        try:
            pcb_data._si_adaptive_radius_cache = cache
        except Exception:
            pass
    if net_id in cache:
        return cache[net_id]
    med = _board_median_pad_dist(pcb_data, classes, fp=fp)
    if med is None:
        r = _radius_mm()
    elif med >= _ADAPTIVE_SPARSE_MED:
        r = _ADAPTIVE_MIN_R
    else:
        dists = _pad_to_aggressor_distances(pcb_data, classes, net_id,
                                            fp=fp)
        if len(dists) >= _ADAPTIVE_MIN_PADS:
            frac_close = sum(1 for d in dists if d <= _ADAPTIVE_WINDOW) / len(dists)
            r = _adaptive_radius_for(frac_close)
        else:
            r = _ADAPTIVE_DENSE_BASE_R
    cache[net_id] = r
    return r


def _adaptive_cost_for_net(pcb_data, classes, net_id, fp=None):
    if not _adaptive_enabled():
        return _cost_mm()
    r = _adaptive_radius_for_net(pcb_data, classes, net_id, fp=fp)
    return _adaptive_cost_for(r)


def _own_pad_exempt_cells(pcb_data, config, net_id):
    """Backward-compatible helper returning all own-pad exempt (gx, gy) cells."""
    by_l = _own_pad_exempt_layer_cells(pcb_data, config, net_id)
    if not by_l:
        return np.empty((0, 2), dtype=np.int32)
    return np.concatenate(list(by_l.values()), axis=0)


# ---------------------------------------------------------------------------
# Deliverable 1: Mechanical mounting-hole screw-head keepouts (default ON)
# ---------------------------------------------------------------------------

import contextlib as _contextlib


def mounting_hole_keepouts_enabled() -> bool:
    """True unless KICAD_MOUNTING_HOLE_KEEPOUTS explicitly disables it."""
    return (_si_os.environ.get("KICAD_MOUNTING_HOLE_KEEPOUTS", "1").strip().lower()
            not in ("0", "false", "off", "no"))


def _mounting_holes_revision(pcb_data):
    """Exact geometry/net fingerprint for mounting-hole footprints & Edge.Cuts holes."""
    fps = getattr(pcb_data, "footprints", None) or {}
    fp_sig = []
    for ref in sorted(fps):
        fp = fps[ref]
        pads = getattr(fp, "pads", None) or ()
        if not any((getattr(p, "drill", 0.0) or 0.0) >= 2.0 for p in pads):
            continue
        psig = tuple(
            (round(float(getattr(p, "drill", 0.0) or 0.0), 4),
             round(float(getattr(p, "drill_w", 0.0) or 0.0), 4),
             round(float(getattr(p, "drill_h", 0.0) or 0.0), 4),
             round(float(p.hole_x if getattr(p, "hole_x", None) is not None else p.global_x), 4),
             round(float(p.hole_y if getattr(p, "hole_y", None) is not None else p.global_y), 4),
             round(float(getattr(p, "size_x", 0.0) or 0.0), 4),
             round(float(getattr(p, "size_y", 0.0) or 0.0), 4),
             int(getattr(p, "net_id", 0) or 0),
             getattr(p, "net_name", "") or "")
            for p in pads
        )
        fp_sig.append((
            ref,
            round(float(getattr(fp, "x", 0.0) or 0.0), 4),
            round(float(getattr(fp, "y", 0.0) or 0.0), 4),
            round(float(getattr(fp, "rotation", 0.0) or 0.0), 3),
            psig,
        ))
    binfo = getattr(pcb_data, "board_info", None)
    cutouts = getattr(binfo, "board_cutouts", None) or ()
    cut_sig = tuple(
        tuple((round(float(pt[0]), 4), round(float(pt[1]), 4)) for pt in c)
        for c in cutouts
    )
    contours = getattr(binfo, "board_edge_contours", None) or ()
    cont_sig = len(contours)
    return (tuple(fp_sig), cut_sig, cont_sig, getattr(pcb_data, "source_path", None))


def _cached_mounting_holes(pcb_data):
    """Return cached list of MountingHole objects for pcb_data."""
    cache = getattr(pcb_data, "_wt4_mh_cache", None)
    fps = getattr(pcb_data, "footprints", None)
    binfo = getattr(pcb_data, "board_info", None)
    cutouts = getattr(binfo, "board_cutouts", None) if binfo is not None else None
    contours = getattr(binfo, "board_edge_contours", None) if binfo is not None else None
    fast_key = (
        id(fps), len(fps) if fps else 0,
        id(cutouts), len(cutouts) if cutouts else 0,
        len(contours) if contours else 0,
        getattr(pcb_data, "source_path", None),
    )
    if (cache is not None and len(cache) >= 3
            and getattr(pcb_data, "_foreign_seg_arr_trust", False)
            and cache[2] == fast_key):
        return cache[1]
    fp_key = _mounting_holes_revision(pcb_data)
    if cache is not None and cache[0] == fp_key:
        if len(cache) < 3 or cache[2] != fast_key:
            try:
                pcb_data._wt4_mh_cache = (fp_key, cache[1], fast_key)
            except Exception:
                pass
        return cache[1]
    from mounting_holes import mounting_holes as _find_mh
    holes = list(_find_mh(pcb_data))
    try:
        pcb_data._wt4_mh_cache = (fp_key, holes, fast_key)
    except Exception:
        pass
    return holes


def _circle_vertical_spans(cx: float, cy: float, radius_mm: float,
                           coord) -> Tuple[np.ndarray, np.ndarray]:
    """Return (spans_Nx3 [gx, gy_lo, gy_hi], pts_Mx2 [gx, gy]) for a disk of radius_mm."""
    if radius_mm <= 0.0:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    g = float(coord.grid_step)
    r2 = (radius_mm - 1e-9) ** 2
    gx_min = int(math.floor((cx - radius_mm) * coord.inv_step))
    gx_max = int(math.ceil((cx + radius_mm) * coord.inv_step))
    spans = []
    pts_x = []
    pts_y = []
    for gx in range(gx_min, gx_max + 1):
        dx = gx * g - cx
        rem = r2 - dx * dx
        if rem <= 0.0:
            continue
        dy_max = math.sqrt(rem)
        gy_lo = int(math.ceil((cy - dy_max) * coord.inv_step))
        gy_hi = int(math.floor((cy + dy_max) * coord.inv_step))
        if gy_hi >= gy_lo:
            spans.append((gx, gy_lo, gy_hi))
            n = gy_hi - gy_lo + 1
            pts_x.append(np.full(n, gx, dtype=np.int32))
            pts_y.append(np.arange(gy_lo, gy_hi + 1, dtype=np.int32))
    if not spans:
        return np.empty((0, 3), dtype=np.int32), np.empty((0, 2), dtype=np.int32)
    sp_arr = np.asarray(spans, dtype=np.int32)
    pts_arr = np.column_stack([np.concatenate(pts_x), np.concatenate(pts_y)]).astype(np.int32)
    return sp_arr, pts_arr


def _mounting_hole_base_geometry(pcb_data, hole_idx: int, hole, config):
    """Cached (track_spans_Nx4, via_spans_Nx3, via_pts_Mx2, r_track) for one hole."""
    from mounting_holes import reach as _mh_reach
    from routing_config import GridCoord

    g = float(config.grid_step or 0.1)
    tw = float(config.track_width or 0.2)
    vs = float(config.via_size or 0.6)
    n_layers = len(config.layers)
    key = (hole_idx, float(hole.x), float(hole.y), float(hole.drill),
           g, tw, vs, n_layers)
    cache = getattr(pcb_data, "_wt4_mh_geo_cache", None)
    if cache is None:
        cache = {}
        try:
            pcb_data._wt4_mh_geo_cache = cache
        except Exception:
            pass
    if key in cache:
        return cache[key]

    coord = GridCoord(g)
    far = _mh_reach(hole.drill)
    # 0.5*g guards 45-deg chords from dipping inside the screw-head circle;
    # 0.08 mm floor keeps post-route octolinear smoothing outside the ring.
    r_track = far + tw / 2.0 + max(0.5 * g, 0.08)
    r_via = far + vs / 2.0 + 0.5 * g

    t_sp, _ = _circle_vertical_spans(hole.x, hole.y, r_track, coord)
    v_sp, v_pts = _circle_vertical_spans(hole.x, hole.y, r_via, coord)
    if len(t_sp) and n_layers > 0:
        t_layers = []
        for li in range(n_layers):
            rows = np.empty((len(t_sp), 4), dtype=np.int32)
            rows[:, :3] = t_sp
            rows[:, 3] = li
            t_layers.append(rows)
        t_spans_all = np.ascontiguousarray(np.concatenate(t_layers, axis=0))
    else:
        t_spans_all = np.empty((0, 4), dtype=np.int32)

    val = (t_spans_all, np.ascontiguousarray(v_sp), np.ascontiguousarray(v_pts), r_track)
    cache[key] = val
    return val


def _mounting_hole_has_own_pad_overlap(pcb_data, net_id: int, hole, r_track: float) -> bool:
    """True if any pad of net_id sits inside (or within escape reach of) hole's screw ring."""
    for pad in pcb_data.pads_by_net.get(net_id, []):
        pr = max(float(getattr(pad, "size_x", 0.0) or 0.0),
                 float(getattr(pad, "size_y", 0.0) or 0.0)) / 2.0
        if math.hypot(pad.global_x - hole.x, pad.global_y - hole.y) < r_track + pr + 0.35:
            return True
    return False


def _filter_hole_cells_for_own_pads(hole, r_track: float, pcb_data, net_id: int,
                                    config) -> np.ndarray:
    """Build (N, 3) [gx, gy, layer] track cells for hole, carving out net_id's own pads."""
    from routing_config import GridCoord
    g = float(config.grid_step or 0.1)
    coord = GridCoord(g)
    _, t_pts = _circle_vertical_spans(hole.x, hole.y, r_track, coord)
    if len(t_pts) == 0:
        return np.empty((0, 3), dtype=np.int32)
    exempt_by_layer = _own_pad_exempt_layer_cells(pcb_data, config, net_id)
    out = []
    for li in range(len(config.layers)):
        pts = t_pts
        ex = exempt_by_layer.get(li)
        if ex is not None and len(ex):
            ex_keys = np.unique(_pack_xy_np(ex))
            pt_keys = _pack_xy_np(pts)
            pts = pts[~np.isin(pt_keys, ex_keys)]
        if len(pts):
            lcol = np.full((len(pts), 1), li, dtype=np.int32)
            out.append(np.hstack([pts, lcol]))
    if not out:
        return np.empty((0, 3), dtype=np.int32)
    return np.ascontiguousarray(np.concatenate(out, axis=0), dtype=np.int32)


@_contextlib.contextmanager
def mounting_hole_keepout_stamp(obstacles, pcb_data, net_id: int, config):
    """Temporarily stamp mechanical mounting-hole screw-head keepouts onto obstacles.

    Respects:
      - KICAD_MOUNTING_HOLE_KEEPOUTS=0 opt-out;
      - hole.nets (a mounting hole's own net, e.g. GND ring, is never blocked);
      - any own-net pad pre-placed inside a hole ring (carved out on its layers);
      - small and per-net via rungs, with symmetric ref-count balanced removal.
    """
    if obstacles is None or not mounting_hole_keepouts_enabled():
        yield
        return
    holes = _cached_mounting_holes(pcb_data)
    if not holes:
        yield
        return
    active = [(idx, h) for idx, h in enumerate(holes) if net_id not in h.nets]
    if not active:
        yield
        return

    # Wave 42B: Cache combined (t_spans, v_spans, v_pts) across nets when no active
    # hole overlaps an own-net pad (98%+ of nets), cache per-rung vertical spans
    # instead of recomputing _circle_vertical_spans on every net, and stamp/un-stamp
    # via rungs with vertical spans (add/remove_blocked_via_spans_rung_batch) rather
    # than thousands of individual (x, y) pairs.
    _has_span_rungs = (
        hasattr(obstacles, "add_blocked_via_spans_rung_batch")
        and hasattr(obstacles, "remove_blocked_via_spans_rung_batch")
    )
    _rg = float(config.grid_step or 0.1)
    _tw = float(config.track_width or 0.2)
    _vs = float(config.via_size or 0.6)
    _nlayers = len(config.layers)
    _active_sig = tuple((idx, float(h.x), float(h.y), float(h.drill)) for idx, h in active)
    _base_entries = [_mounting_hole_base_geometry(pcb_data, idx, h, config) for idx, h in active]
    _any_own_overlap = any(
        _mounting_hole_has_own_pad_overlap(pcb_data, net_id, h, entry[3])
        for (_, h), entry in zip(active, _base_entries)
    )
    _combo_cache = getattr(pcb_data, "_wt4_mh_combo_cache", None)
    if _combo_cache is None:
        _combo_cache = {}
        try:
            pcb_data._wt4_mh_combo_cache = _combo_cache
        except Exception:
            pass
    _combo_key = (_active_sig, _rg, _tw, _vs, _nlayers)
    if not _any_own_overlap and _combo_key in _combo_cache:
        t_spans, v_spans, v_pts = _combo_cache[_combo_key]
        t_cells = np.empty((0, 3), dtype=np.int32)
    else:
        track_spans_list = []
        track_cells_list = []
        via_spans_list = []
        via_pts_list = []
        for (idx, h), (t_sp, v_sp, v_pts_h, r_track) in zip(active, _base_entries):
            if _any_own_overlap and _mounting_hole_has_own_pad_overlap(pcb_data, net_id, h, r_track):
                tc = _filter_hole_cells_for_own_pads(h, r_track, pcb_data, net_id, config)
                if len(tc):
                    track_cells_list.append(tc)
            elif len(t_sp):
                track_spans_list.append(t_sp)
            if len(v_sp):
                via_spans_list.append(v_sp)
            if len(v_pts_h):
                via_pts_list.append(v_pts_h)

        t_spans = (np.ascontiguousarray(np.concatenate(track_spans_list, axis=0))
                   if track_spans_list else np.empty((0, 4), dtype=np.int32))
        t_cells = (np.ascontiguousarray(np.concatenate(track_cells_list, axis=0))
                   if track_cells_list else np.empty((0, 3), dtype=np.int32))
        v_spans = (np.ascontiguousarray(np.concatenate(via_spans_list, axis=0))
                   if via_spans_list else np.empty((0, 3), dtype=np.int32))
        v_pts = (np.ascontiguousarray(np.concatenate(via_pts_list, axis=0))
                 if via_pts_list else np.empty((0, 2), dtype=np.int32))
        if not _any_own_overlap:
            if len(_combo_cache) >= 64:
                _combo_cache.clear()
            _combo_cache[_combo_key] = (t_spans, v_spans, v_pts)

    from obstacle_map import (
        _rung_small_armed,
        populated_via_rungs,
        _per_net_rung_geometry,
    )
    from mounting_holes import reach as _mh_reach
    from routing_config import GridCoord

    # CRITICAL (#568/#1226): ONLY stamp into non-zero via rungs that are ALREADY
    # populated on this obstacle map! An unpopulated rung falls back to rung 0
    # (which already gets v_spans); populating an empty rung with mounting holes
    # alone would hide all base/routed copper on that rung!
    pop_rungs = (set(populated_via_rungs(obstacles))
                 if (len(v_spans) and hasattr(obstacles, "rung_count")) else set())
    stamped_per_net_rungs = []
    stamped_small = False

    if len(pop_rungs):
        geos = [g for g in _per_net_rung_geometry(obstacles, config) if g[0] in pop_rungs]
        _rung_cache = getattr(pcb_data, "_wt4_mh_rung_spans_cache", None)
        if _rung_cache is None:
            _rung_cache = {}
            try:
                pcb_data._wt4_mh_rung_spans_cache = _rung_cache
            except Exception:
                pass
        rcoord = None
        seen_rung_ids = set()
        for r_idx, d_via, _h_via in geos:
            seen_rung_ids.add(r_idx)
            _dvia_f = float(d_via)
            _rk = (_active_sig, _dvia_f, _rg, _has_span_rungs)
            _cached_r = _rung_cache.get(_rk)
            if _cached_r is None:
                if rcoord is None:
                    rcoord = GridCoord(_rg)
                r_all = []
                for _i, _h in active:
                    r_via = _mh_reach(_h.drill) + _dvia_f / 2.0 + 0.5 * _rg
                    sp_r, pts_r = _circle_vertical_spans(_h.x, _h.y, r_via, rcoord)
                    part = sp_r if _has_span_rungs else pts_r
                    if len(part):
                        r_all.append(part)
                _cached_r = (
                    np.ascontiguousarray(np.concatenate(r_all, axis=0))
                    if r_all
                    else np.empty((0, 3 if _has_span_rungs else 2), dtype=np.int32)
                )
                if len(_rung_cache) >= 256:
                    _rung_cache.clear()
                _rung_cache[_rk] = _cached_r
            if len(_cached_r):
                stamped_per_net_rungs.append((r_idx, _cached_r))
        if (1 in pop_rungs and 1 not in seen_rung_ids and _rung_small_armed()
                and (_has_span_rungs or hasattr(obstacles, "add_blocked_vias_small_batch"))):
            stamped_small = True

    undo_stack = []
    try:
        if len(t_spans):
            obstacles.add_blocked_cell_spans_batch(t_spans)
            undo_stack.append((obstacles.remove_blocked_cell_spans_batch, (t_spans,)))
        if len(t_cells):
            obstacles.add_blocked_cells_batch(t_cells)
            undo_stack.append((obstacles.remove_blocked_cells_batch, (t_cells,)))
        if len(v_spans):
            obstacles.add_blocked_via_spans_batch(v_spans)
            undo_stack.append((obstacles.remove_blocked_via_spans_batch, (v_spans,)))
        if stamped_small:
            if _has_span_rungs:
                obstacles.add_blocked_via_spans_rung_batch(1, v_spans)
                undo_stack.append((obstacles.remove_blocked_via_spans_rung_batch, (1, v_spans)))
            else:
                obstacles.add_blocked_vias_small_batch(v_pts)
                undo_stack.append((obstacles.remove_blocked_vias_small_batch, (v_pts,)))
        for r_idx, rdata in stamped_per_net_rungs:
            if _has_span_rungs:
                obstacles.add_blocked_via_spans_rung_batch(r_idx, rdata)
                undo_stack.append((obstacles.remove_blocked_via_spans_rung_batch, (r_idx, rdata)))
            else:
                obstacles.add_blocked_vias_rung_batch(r_idx, rdata)
                undo_stack.append((obstacles.remove_blocked_vias_rung_batch, (r_idx, rdata)))
        yield
    finally:
        for fn, args in reversed(undo_stack):
            fn(*args)


def via_violates_mounting_hole(pcb_data, net_id: int, x: float, y: float,
                               via_size: float, config=None) -> bool:
    """True if a via at (x, y) with diameter via_size intrudes on any mounting hole's screw ring."""
    if pcb_data is None or not mounting_hole_keepouts_enabled():
        return False
    holes = _cached_mounting_holes(pcb_data)
    if not holes:
        return False
    from mounting_holes import reach as _mh_reach
    vr = float(via_size or 0.0) * 0.5
    for h in holes:
        if net_id in h.nets:
            continue
        if math.hypot(x - h.x, y - h.y) < _mh_reach(h.drill) + vr - 1e-6:
            return True
    return False


def _point_inside_own_pad(pcb_data, net_id: int, x: float, y: float, layer: str) -> bool:
    """True if (x, y) lies within an own-net pad's actual rotated body on `layer`."""
    for pad in (pcb_data.pads_by_net.get(net_id, []) or []):
        pl = pad.layers or []
        if layer and layer not in pl and "*.Cu" not in pl:
            continue
        hx = float(pad.size_x or 0.0) * 0.5 + 1e-3
        hy = float(pad.size_y or 0.0) * 0.5 + 1e-3
        rx = x - pad.global_x
        ry = y - pad.global_y
        shape = getattr(pad, "shape", "")
        if shape == "circle":
            if math.hypot(rx, ry) <= max(hx, hy):
                return True
            continue
        rot_deg = float(getattr(pad, "rotation", 0.0) or 0.0)
        if rot_deg:
            rad = math.radians(-rot_deg)
            c, s = math.cos(rad), math.sin(rad)
            lx = rx * c - ry * s
            ly = rx * s + ry * c
        else:
            lx, ly = rx, ry
        if shape == "oval":
            if hx >= hy:
                cap_r = hy
                straight = max(0.0, hx - cap_r)
                dx_c = max(0.0, abs(lx) - straight)
                if math.hypot(dx_c, ly) <= cap_r:
                    return True
            else:
                cap_r = hx
                straight = max(0.0, hy - cap_r)
                dy_c = max(0.0, abs(ly) - straight)
                if math.hypot(lx, dy_c) <= cap_r:
                    return True
        else:
            if abs(lx) <= hx and abs(ly) <= hy:
                return True
    return False


def segment_violates_mounting_hole(pcb_data, net_id: int,
                                   x1: float, y1: float, x2: float, y2: float,
                                   width: float, layer: str = "", config=None) -> bool:
    """True if any part of a trace segment outside own-net pads intrudes on any mounting hole's screw ring."""
    if pcb_data is None or not mounting_hole_keepouts_enabled():
        return False
    holes = _cached_mounting_holes(pcb_data)
    if not holes:
        return False
    from mounting_holes import reach as _mh_reach
    hw = float(width or 0.0) * 0.5
    dx, dy = x2 - x1, y2 - y1
    seg_len = math.hypot(dx, dy)
    seg_len_sq = dx * dx + dy * dy
    for h in holes:
        if net_id in h.nets:
            continue
        thresh = _mh_reach(h.drill) + hw - 1e-6
        if seg_len_sq <= 1e-12:
            if math.hypot(x1 - h.x, y1 - h.y) < thresh:
                if not _point_inside_own_pad(pcb_data, net_id, x1, y1, layer):
                    return True
            continue
        # Exact continuous intersection interval [t_lo, t_hi] of segment with disk(h, thresh).
        fx = x1 - h.x
        fy = y1 - h.y
        a = seg_len_sq
        b = 2.0 * (fx * dx + fy * dy)
        c = fx * fx + fy * fy - thresh * thresh
        disc = b * b - 4.0 * a * c
        if disc <= 0.0:
            continue
        sd = math.sqrt(disc)
        t_lo = max(0.0, (-b - sd) / (2.0 * a))
        t_hi = min(1.0, (-b + sd) / (2.0 * a))
        if t_hi <= t_lo + 1e-12:
            continue
        # Sample exact interval endpoints + <=0.01mm dense interior points so
        # even sub-0.03mm protrusions past a pad edge inside the ring are caught.
        span_mm = (t_hi - t_lo) * seg_len
        n_steps = max(8, int(math.ceil(span_mm / 0.01)))
        eps_t = min(1e-5, (t_hi - t_lo) * 0.01)
        ts = [t_lo + eps_t, t_hi - eps_t] + [
            t_lo + (t_hi - t_lo) * (k / float(n_steps)) for k in range(n_steps + 1)
        ]
        for t in ts:
            px = x1 + t * dx
            py = y1 + t * dy
            if math.hypot(px - h.x, py - h.y) < thresh:
                if not _point_inside_own_pad(pcb_data, net_id, px, py, layer):
                    return True
    return False


def register_mounting_hole_keepouts(pcb_data, config) -> int:
    """Register in-memory screw-head keepout polygons on board_info.keepouts for
    un-netted mounting holes (no hole.nets and no pre-existing pads inside ring),
    so post-route beautify / octolinear smoothing / via-nudge also respect them.

    Idempotent (replaces prior __wt4_mounting_hole entries). Never writes to disk.
    """
    binfo = getattr(pcb_data, "board_info", None)
    if binfo is None:
        return 0
    existing = list(getattr(binfo, "keepouts", None) or ())
    cleaned = [ko for ko in existing if not ko.get("__wt4_mounting_hole")]
    if not mounting_hole_keepouts_enabled():
        binfo.keepouts = cleaned
        return 0
    holes = _cached_mounting_holes(pcb_data)
    if not holes:
        binfo.keepouts = cleaned
        return 0

    from mounting_holes import reach as _mh_reach, pads_near as _mh_pads_near

    clr = float(getattr(config, "clearance", 0.0) or 0.0)
    added = 0
    sides = 24
    cos_half = math.cos(math.pi / sides)
    for h in holes:
        if h.nets:
            continue
        # Do not install a net-blind keepout if another component's pad already
        # sits inside the screw-head ring (per-net stamp handles own-pad carving).
        if _mh_pads_near(pcb_data, h.x, h.y, h.drill, skip_refs=(h.ref,)):
            continue
        # pcb_modification.keepout_clears adds (clearance + track_width/2) around
        # the polygon; sizing the polygon at (reach - clearance + 0.02) enforces
        # dist >= reach + track_width/2 + 0.02 cleanly without shrinking corridors.
        r_eff = max(0.1, _mh_reach(h.drill) - clr + 0.02) / cos_half
        poly = [(h.x + r_eff * math.cos(2.0 * math.pi * k / sides),
                 h.y + r_eff * math.sin(2.0 * math.pi * k / sides))
                for k in range(sides)]
        cleaned.append({
            "name": f"__wt4_mh_{h.ref}",
            "polygon": poly,
            "holes": [],
            "layers": set(),
            "tracks_allowed": False,
            "vias_allowed": False,
            "copperpour_allowed": True,
            "__wt4_mounting_hole": True,
        })
        added += 1
    binfo.keepouts = cleaned
    return added


# ---------------------------------------------------------------------------
# Deliverable 2: Reference-plane split & slot void avoidance penalty in A*
# ---------------------------------------------------------------------------

_DEFAULT_REF_PLANE_COST_MM = 0.6


_RELAX_REF_PLANE: ContextVar[bool] = ContextVar("_wt5_relax_ref_plane", default=False)


def ref_plane_penalties_relaxed() -> bool:
    """True inside an active retry/rescue soft reference-plane relaxation scope."""
    return bool(_RELAX_REF_PLANE.get())


@contextmanager
def relax_ref_plane_penalties(enabled: bool = True):
    """Temporarily relax soft reference-plane penalties (layer costs + void/slot field).

    Hard mounting-hole keepout rings and aggressor/victim SI fields stay active.
    """
    if not enabled:
        yield
        return
    token = _RELAX_REF_PLANE.set(True)
    try:
        yield
    finally:
        _RELAX_REF_PLANE.reset(token)


def ref_plane_avoid_enabled() -> bool:
    """True unless KICAD_REF_PLANE_AVOID explicitly disables it."""
    return (_si_os.environ.get("KICAD_REF_PLANE_AVOID", "1").strip().lower()
            not in ("0", "false", "off", "no"))


def _ref_plane_cost_mm() -> float:
    raw = _si_os.environ.get("KICAD_REF_PLANE_COST", "").strip()
    if raw:
        try:
            return max(0.0, float(raw))
        except ValueError:
            pass
    return _DEFAULT_REF_PLANE_COST_MM


def _ref_plane_revision(pcb_data):
    """Geometry + ownership + keepout + net revision for all reference-plane caches."""
    binfo = getattr(pcb_data, "board_info", None)
    copper = tuple(getattr(binfo, "copper_layers", None) or ())
    zones = getattr(pcb_data, "zones", None) or ()
    z_sig = tuple(
        (getattr(z, "layer", ""),
         int(getattr(z, "net_id", 0) or 0),
         getattr(z, "net_name", "") or "",
         int(getattr(z, "priority", 0) or 0),
         bool(getattr(z, "teardrop", False)),
         bool(getattr(z, "in_footprint", False)),
         float(getattr(z, "clearance", 0.0) or 0.0),
         tuple((float(pt[0]), float(pt[1])) for pt in (getattr(z, "polygon", None) or ())),
         tuple(tuple((float(pt[0]), float(pt[1])) for pt in h)
               for h in (getattr(z, "holes", None) or ())))
        for z in zones
    )
    kos = getattr(binfo, "keepouts", None) or ()
    ko_sig = tuple(
        (bool(ko.get("copperpour_allowed", True)),
         tuple(sorted(ko.get("layers") or ())),
         tuple((round(float(pt[0]), 4), round(float(pt[1]), 4)) for pt in (ko.get("polygon") or ())),
         tuple(tuple((round(float(pt[0]), 4), round(float(pt[1]), 4)) for pt in h)
               for h in (ko.get("holes") or ())))
        for ko in kos if not ko.get("copperpour_allowed", True)
    )
    nets = getattr(pcb_data, "nets", None) or {}
    net_sig = tuple((int(nid), getattr(n, "name", "") or "") for nid, n in sorted(nets.items()))
    outline = getattr(binfo, "board_outline", None) or ()
    out_sig = tuple((round(float(pt[0]), 4), round(float(pt[1]), 4)) for pt in outline)
    return hash((copper, z_sig, ko_sig, net_sig, out_sig))


def _cached_ref_plane_meta(pcb_data):
    """Cached (refs_by_layer, pour_nets_by_layer, zone_clr_by_layer, signal_nids) for pcb_data."""
    zones = getattr(pcb_data, "zones", None) or ()
    key = _ref_plane_revision(pcb_data)
    cache = getattr(pcb_data, "_wt4_ref_plane_meta", None)
    if cache is not None and cache[0] == key:
        return cache[1]

    from kicad_parser import pour_zones
    from reference_plane import reference_layers, signal_net_ids, _zone_clearance

    refs = reference_layers(pcb_data)
    if not any(refs.values()):
        val = (refs, {}, {}, set())
    else:
        pours = pour_zones(zones)
        pour_nets_by_layer: Dict[str, set] = defaultdict(set)
        zone_clr_by_layer: Dict[str, float] = {}
        for z in pours:
            if z.net_id:
                pour_nets_by_layer[z.layer].add(z.net_id)
            zc = _zone_clearance(z)
            if z.layer not in zone_clr_by_layer or zc > zone_clr_by_layer[z.layer]:
                zone_clr_by_layer[z.layer] = zc
        sig_ids = signal_net_ids(pcb_data)
        val = (refs, dict(pour_nets_by_layer), zone_clr_by_layer, sig_ids)

    try:
        pcb_data._wt4_ref_plane_meta = (key, val)
    except Exception:
        pass
    return val


def _static_ref_void_cells(pcb_data, config) -> Dict[int, np.ndarray]:
    """Per-signal-layer (M, 2) int32 [gx, gy] cells where adjacent poured reference layer(s)
    have a static void or split gap (outside pour outline, inside cutouts, or in knockout gaps).

    Computed once per (pcb_data, grid_step, layers) and cached on pcb_data.
    """
    refs, _, _, _ = _cached_ref_plane_meta(pcb_data)
    if not any(refs.values()):
        return {}
    gs = float(config.grid_step or 0.1)
    bounds = getattr(getattr(pcb_data, "board_info", None), "board_bounds", None)
    if not bounds:
        return {}
    key = (round(gs, 6), tuple(config.layers), tuple(round(float(b), 4) for b in bounds),
           _ref_plane_revision(pcb_data))
    cache = getattr(pcb_data, "_wt4_ref_static_voids", None)
    if cache is not None and cache[0] == key:
        return cache[1]

    from kicad_parser import pour_zones
    from check_connected import points_in_polygon_mask
    from reference_plane import _Knockout, _zone_clearance
    from routing_config import GridCoord

    coord = GridCoord(gs)
    min_x, min_y, max_x, max_y = bounds
    stride = 1
    nx_raw = max(1, int(math.ceil((max_x - min_x) / gs)) + 1)
    ny_raw = max(1, int(math.ceil((max_y - min_y) / gs)) + 1)
    if nx_raw * ny_raw > 600_000:
        stride = max(2, int(math.ceil(math.sqrt((nx_raw * ny_raw) / 400_000.0))))
    gx_lo = int(math.floor(min_x * coord.inv_step))
    gx_hi = int(math.ceil(max_x * coord.inv_step))
    gy_lo = int(math.floor(min_y * coord.inv_step))
    gy_hi = int(math.ceil(max_y * coord.inv_step))
    gxs = np.arange(gx_lo, gx_hi + 1, stride, dtype=np.int32)
    gys = np.arange(gy_lo, gy_hi + 1, stride, dtype=np.int32)
    if len(gxs) == 0 or len(gys) == 0:
        return {}

    GX, GY = np.meshgrid(gxs, gys)
    px = (GX.ravel().astype(np.float64)) * gs
    py = (GY.ravel().astype(np.float64)) * gs

    pours = pour_zones(getattr(pcb_data, "zones", None))
    by_ref_layer: Dict[str, List] = defaultdict(list)
    for z in pours:
        if len(getattr(z, "polygon", None) or ()) >= 3:
            by_ref_layer[z.layer].append(z)

    ref_void_mask: Dict[str, np.ndarray] = {}
    needed_ref_layers = {rl for rls in refs.values() for rl in rls}
    for rl in needed_ref_layers:
        zlist = sorted(by_ref_layer.get(rl, ()),
                       key=lambda z: getattr(z, "priority", 0), reverse=True)
        if not zlist:
            continue
        covered = np.zeros(len(px), dtype=bool)
        split_gap = np.zeros(len(px), dtype=bool)
        ko_void = np.zeros(len(px), dtype=bool)
        for ko in (getattr(getattr(pcb_data, "board_info", None), "keepouts", None) or ()):
            if ko.get("copperpour_allowed", True):
                continue
            kls = set(ko.get("layers") or ())
            if kls and rl not in kls and "*.Cu" not in kls and not (
                rl in ("F.Cu", "B.Cu") and ("F&B.Cu" in kls or "F&B" in kls)
            ):
                continue
            kpoly = ko.get("polygon") or ()
            if len(kpoly) >= 3:
                km = points_in_polygon_mask(px, py, kpoly)
                for kh in (ko.get("holes") or ()):
                    if len(kh) >= 3:
                        km &= ~points_in_polygon_mask(px, py, kh)
                ko_void |= km

        for i, z in enumerate(zlist):
            inside = points_in_polygon_mask(px, py, z.polygon)
            for h in (getattr(z, "holes", None) or ()):
                if len(h) >= 3:
                    inside &= ~points_in_polygon_mask(px, py, h)
            blocked_by_hi = np.zeros(len(px), dtype=bool)
            for hi_z in zlist[:i]:
                if hi_z.net_id == z.net_id:
                    continue
                gap = max(_zone_clearance(z), _zone_clearance(hi_z))
                ko_obj = _Knockout(hi_z, gap)
                blocked_by_hi |= ko_obj.covers(px, py)
            eff = inside & ~blocked_by_hi & ~ko_void
            split_gap |= (inside & blocked_by_hi & ~covered)
            covered |= eff

        void_m = (~covered) | split_gap
        outline = getattr(getattr(pcb_data, "board_info", None), "board_outline", None)
        if outline and len(outline) >= 3:
            try:
                in_board = points_in_polygon_mask(px, py, outline)
                void_m &= in_board
            except Exception:
                pass
        ref_void_mask[rl] = void_m

    layer_map = {name: i for i, name in enumerate(config.layers)}
    result: Dict[int, np.ndarray] = {}
    for sig_layer, ref_layers in refs.items():
        if not ref_layers or sig_layer not in layer_map:
            continue
        masks = [ref_void_mask[rl] for rl in ref_layers if rl in ref_void_mask]
        if not masks:
            continue
        comb = masks[0].copy()
        for m in masks[1:]:
            comb &= m
        if not comb.any():
            continue
        vx = GX.ravel()[comb]
        vy = GY.ravel()[comb]
        if stride == 1:
            result[layer_map[sig_layer]] = np.column_stack([vx, vy]).astype(np.int32)
        else:
            offs = np.arange(stride, dtype=np.int32)
            ox, oy = np.meshgrid(offs, offs)
            ox = ox.ravel()
            oy = oy.ravel()
            ex = (vx[:, None] + ox[None, :]).ravel()
            ey = (vy[:, None] + oy[None, :]).ravel()
            result[layer_map[sig_layer]] = np.column_stack([ex, ey]).astype(np.int32)

    try:
        pcb_data._wt4_ref_static_voids = (key, result)
    except Exception:
        pass
    return result


def _dynamic_ref_slot_field(pcb_data, config, cost_mm: float,
                            want_signal_layers: bool,
                            want_poured_layers: bool,
                            net_id: int) -> np.ndarray:
    """Dynamic soft penalty from tracks that cut slots in poured reference planes."""
    refs, pour_nets_by_layer, zone_clr_by_layer, sig_ids = _cached_ref_plane_meta(pcb_data)
    if not any(refs.values()):
        return np.empty((0, 4), dtype=np.int32)

    gs = float(config.grid_step or 0.1)
    layer_map = {name: i for i, name in enumerate(config.layers)}
    layer_costs = _layer_cost_tuple(config)
    cost_grid = config.cell_cost(cost_mm)
    if cost_grid <= 0:
        return np.empty((0, 4), dtype=np.int32)

    from routing_config import GridCoord
    from bresenham_utils import walk_line
    from obstacle_costs import _get_proximity_offsets_np

    coord = GridCoord(gs)
    sample_every = max(1, int(round(0.4 / gs)))

    poured_layers = {rl for rls in refs.values() for rl in rls}
    sig_layers = {sl for sl, rls in refs.items() if rls}

    rev = _ref_plane_revision(pcb_data)
    gs_key = float(gs)
    base_key = (rev, gs_key, tuple(config.layers), layer_costs, cost_grid)

    segs_by_layer: Dict[str, List] = defaultdict(list)
    poured_fp_parts = []
    sig_fp_parts = []
    for s in pcb_data.segments:
        if getattr(s, "graphic", False):
            continue
        sl = s.layer
        in_poured = sl in poured_layers
        in_sig = sl in sig_layers
        if not (in_poured or in_sig):
            continue
        segs_by_layer[sl].append(s)
        if in_poured or (in_sig and s.net_id in sig_ids):
            rec = (sl, s.net_id, s.start_x, s.start_y, s.end_x, s.end_y, s.width)
            if in_poured:
                poured_fp_parts.append(rec)
            if in_sig and s.net_id in sig_ids:
                sig_fp_parts.append(rec)

    if not poured_fp_parts and not sig_fp_parts:
        return np.empty((0, 4), dtype=np.int32)

    def _rasterize_layer_sources(dest_sources: Dict[int, List[Tuple[object, float, float]]]) -> np.ndarray:
        if not dest_sources:
            return np.empty((0, 4), dtype=np.int32)
        if _rust_rasterize_slot_field is not None:
            parts = []
            for lidx in sorted(dest_sources):
                if 0 <= lidx < len(layer_costs) and layer_costs[lidx] < 0:
                    continue
                lc = layer_costs[lidx] if (0 <= lidx < len(layer_costs) and layer_costs[lidx] > 0) else 1.0
                scale = max(1.0, min(lc, 6.0))
                by_bucket: Dict[Tuple[int, int, int], List] = defaultdict(list)
                for seg, rad_mm, mult in dest_sources[lidx]:
                    hw_g = coord.to_grid_dist((seg.width or 0.0) / 2.0)
                    r_g = max(1, int(math.ceil(rad_mm / gs)))
                    c_g = int(round(cost_grid * mult * scale))
                    if c_g > 0:
                        by_bucket[(hw_g, r_g, c_g)].append(seg)
                offsets_list = []
                r_segs = []
                for (hw_g, r_g, c_g), slist in by_bucket.items():
                    offsets_np = _get_proximity_offsets_np(r_g, c_g, hw_g)
                    if len(offsets_np) == 0:
                        continue
                    bi = len(offsets_list)
                    offsets_list.append([(int(r[0]), int(r[1]), int(r[2])) for r in offsets_np.tolist()])
                    for seg in slist:
                        gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
                        gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)
                        r_segs.append((gx1, gy1, gx2, gy2, bi))
                if r_segs:
                    part = _rust_rasterize_slot_field(int(lidx), r_segs, offsets_list, int(sample_every))
                    if len(part):
                        parts.append(part)
            if not parts:
                return np.empty((0, 4), dtype=np.int32)
            return np.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
        out_l, out_c, out_v = [], [], []
        for lidx in sorted(dest_sources):
            if 0 <= lidx < len(layer_costs) and layer_costs[lidx] < 0:
                continue
            lc = layer_costs[lidx] if (0 <= lidx < len(layer_costs) and layer_costs[lidx] > 0) else 1.0
            scale = max(1.0, min(lc, 6.0))
            by_bucket = defaultdict(list)
            for seg, rad_mm, mult in dest_sources[lidx]:
                hw_g = coord.to_grid_dist((seg.width or 0.0) / 2.0)
                r_g = max(1, int(math.ceil(rad_mm / gs)))
                c_g = int(round(cost_grid * mult * scale))
                if c_g > 0:
                    by_bucket[(hw_g, r_g, c_g)].append(seg)
            l_cells, l_costs = [], []
            for (hw_g, r_g, c_g), slist in by_bucket.items():
                offsets_np = _get_proximity_offsets_np(r_g, c_g, hw_g)
                if len(offsets_np) == 0:
                    continue
                off_xy = offsets_np[:, :2].astype(np.int64)
                off_v = offsets_np[:, 2].astype(np.int64)
                for seg in slist:
                    gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
                    gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)
                    pts = list(walk_line(gx1, gy1, gx2, gy2))[::sample_every]
                    if not pts:
                        continue
                    pts_arr = np.asarray(pts, dtype=np.int64)
                    cells = (pts_arr[:, None, :] + off_xy[None, :, :]).reshape(-1, 2)
                    costs = np.broadcast_to(off_v[None, :], (len(pts_arr), len(off_v))).reshape(-1)
                    l_cells.append(cells)
                    l_costs.append(costs)
            if not l_cells:
                continue
            all_c = np.concatenate(l_cells, axis=0)
            all_v = np.concatenate(l_costs, axis=0)
            keyed = _pack_xy_np(all_c)
            uniq, inv = np.unique(keyed, return_inverse=True)
            max_v = np.zeros(len(uniq), dtype=np.int64)
            np.maximum.at(max_v, inv, all_v)
            gx, gy = _unpack_xy_np(uniq)
            out_l.append(np.full(len(uniq), lidx, dtype=np.int32))
            out_c.append(np.stack([gx, gy], axis=1))
            out_v.append(max_v.astype(np.int32))
        if not out_l:
            return np.empty((0, 4), dtype=np.int32)
        return np.concatenate([
            np.concatenate(out_l)[:, None],
            np.concatenate(out_c),
            np.concatenate(out_v)[:, None],
        ], axis=1).astype(np.int32)

    # 1) Signal-layer slot penalties (depend ONLY on segments on poured_layers)
    sig_layer_arr = np.empty((0, 4), dtype=np.int32)
    if want_signal_layers and poured_fp_parts:
        sig_cache_key = (base_key, tuple(poured_fp_parts))
        sig_cache = getattr(pcb_data, "_wt4_ref_dyn_sig_cache", None)
        if sig_cache is not None and sig_cache[0] == sig_cache_key:
            sig_layer_arr = sig_cache[1]
        else:
            from kicad_parser import pour_zones as _pz_dyn
            from check_connected import point_in_polygon as _pip_dyn
            pours_meta_cache = getattr(pcb_data, "_wt4_ref_pours_meta", None)
            if pours_meta_cache is None or pours_meta_cache[0] != rev:
                _pours_by_rl = defaultdict(list)
                for _z in _pz_dyn(getattr(pcb_data, "zones", None)):
                    poly = getattr(_z, "polygon", None) or ()
                    if len(poly) >= 3:
                        xs = [pt[0] for pt in poly]
                        ys = [pt[1] for pt in poly]
                        holes_meta = []
                        for _h in (getattr(_z, "holes", None) or ()):
                            if len(_h) >= 3:
                                hxs = [pt[0] for pt in _h]
                                hys = [pt[1] for pt in _h]
                                holes_meta.append((_h, min(hxs), min(hys), max(hxs), max(hys)))
                        _pours_by_rl[_z.layer].append((
                            getattr(_z, "priority", 0),
                            _z.net_id,
                            poly,
                            min(xs), min(ys), max(xs), max(ys),
                            tuple(holes_meta),
                        ))
                for _rl_k in _pours_by_rl:
                    _pours_by_rl[_rl_k].sort(key=lambda item: item[0], reverse=True)
                pours_meta = dict(_pours_by_rl)
                try:
                    pcb_data._wt4_ref_pours_meta = (rev, pours_meta)
                except Exception:
                    pass
            else:
                pours_meta = pours_meta_cache[1]

            def _owner_at_rl(rl_pours_sorted, qx: float, qy: float):
                for _, znid, poly, x0, y0, x1, y1, holes_meta in rl_pours_sorted:
                    if qx < x0 or qx > x1 or qy < y0 or qy > y1:
                        continue
                    if not _pip_dyn(qx, qy, poly):
                        continue
                    in_hole = False
                    for hpoly, hx0, hy0, hx1, hy1 in holes_meta:
                        if hx0 <= qx <= hx1 and hy0 <= qy <= hy1 and _pip_dyn(qx, qy, hpoly):
                            in_hole = True
                            break
                    if not in_hole:
                        return znid
                return None

            runs_cache_wrap = getattr(pcb_data, "_wt4_ref_seg_runs_cache", None)
            if runs_cache_wrap is None or runs_cache_wrap[0] != (rev, gs_key):
                runs_cache: Dict = {}
                try:
                    pcb_data._wt4_ref_seg_runs_cache = ((rev, gs_key), runs_cache)
                except Exception:
                    pass
            else:
                runs_cache = runs_cache_wrap[1]
                if len(runs_cache) > 65536:
                    runs_cache.clear()

            class _SubSeg:
                __slots__ = ("start_x", "start_y", "end_x", "end_y", "width", "net_id")
                def __init__(self, sx, sy, ex, ey, w, nid):
                    self.start_x = sx; self.start_y = sy
                    self.end_x = ex; self.end_y = ey
                    self.width = w; self.net_id = nid

            step_div = max(0.15, min(0.25, gs))
            sig_dest: Dict[int, List] = defaultdict(list)
            for sl, rls in refs.items():
                if not rls or sl not in layer_map:
                    continue
                mult = 1.0 if len(rls) == 1 else 0.55
                sl_idx = layer_map[sl]
                for rl in rls:
                    pnids = pour_nets_by_layer.get(rl, set())
                    zclr = zone_clr_by_layer.get(rl, 0.25)
                    rad = max(0.35, zclr + 0.15)
                    rl_pours = pours_meta.get(rl, ())
                    multi_pour = len(pnids) > 1
                    for s in segs_by_layer.get(rl, ()):
                        if s.net_id not in pnids:
                            sig_dest[sl_idx].append((s, rad, mult))
                        elif multi_pour:
                            rkey = (rl, s.net_id, s.start_x, s.start_y, s.end_x, s.end_y)
                            sub_runs = runs_cache.get(rkey)
                            if sub_runs is None:
                                seg_len = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                n_sub = max(2, int(math.ceil(seg_len / step_div)))
                                dx = s.end_x - s.start_x
                                dy = s.end_y - s.start_y
                                sx0 = s.start_x
                                sy0 = s.start_y
                                snid = s.net_id
                                run_start = None
                                acc = []
                                for k_i in range(n_sub + 1):
                                    t = k_i / n_sub
                                    qx = sx0 + t * dx
                                    qy = sy0 + t * dy
                                    cuts = (_owner_at_rl(rl_pours, qx, qy) != snid)
                                    if cuts and run_start is None:
                                        run_start = (qx, qy)
                                    elif not cuts and run_start is not None:
                                        t_prev = max(0.0, (k_i - 1) / n_sub)
                                        acc.append((run_start[0], run_start[1], sx0 + t_prev * dx, sy0 + t_prev * dy))
                                        run_start = None
                                if run_start is not None:
                                    acc.append((run_start[0], run_start[1], s.end_x, s.end_y))
                                sub_runs = tuple(acc)
                                runs_cache[rkey] = sub_runs
                            for rx0, ry0, rx1, ry1 in sub_runs:
                                sig_dest[sl_idx].append((_SubSeg(rx0, ry0, rx1, ry1, s.width, s.net_id), rad, mult))

            sig_layer_arr = _rasterize_layer_sources(sig_dest)
            try:
                pcb_data._wt4_ref_dyn_sig_cache = (sig_cache_key, sig_layer_arr)
            except Exception:
                pass

    # 2) Poured-layer slot penalties (depend ONLY on signal-net segments on sig_layers)
    poured_layer_arr = np.empty((0, 4), dtype=np.int32)
    if want_poured_layers and sig_fp_parts:
        poured_cache_key = (base_key, tuple(sig_fp_parts))
        poured_cache = getattr(pcb_data, "_wt4_ref_dyn_poured_cache", None)
        if poured_cache is not None and poured_cache[0] == poured_cache_key:
            poured_layer_arr = poured_cache[1]
        else:
            poured_dest: Dict[int, List] = defaultdict(list)
            for sl, rls in refs.items():
                if not rls:
                    continue
                mult = 0.85 if len(rls) == 1 else 0.45
                sl_segs = [s for s in segs_by_layer.get(sl, ()) if s.net_id in sig_ids]
                if not sl_segs:
                    continue
                for rl in rls:
                    if rl not in layer_map:
                        continue
                    zclr = zone_clr_by_layer.get(rl, 0.25)
                    rad = max(0.35, zclr + 0.10)
                    rl_idx = layer_map[rl]
                    for s in sl_segs:
                        poured_dest[rl_idx].append((s, rad, mult))
            poured_layer_arr = _rasterize_layer_sources(poured_dest)
            try:
                pcb_data._wt4_ref_dyn_poured_cache = (poured_cache_key, poured_layer_arr)
            except Exception:
                pass

    parts = []
    if want_signal_layers and len(sig_layer_arr):
        parts.append(sig_layer_arr)
    if want_poured_layers and len(poured_layer_arr):
        # Only exempt net_id on a poured layer where net_id is the SOLE pour net
        # (on a split/island layer, net_id can still slice another net's pour!).
        p_layers_for_net = {
            layer_map[rl] for rl, pnids in pour_nets_by_layer.items()
            if pnids == {net_id} and rl in layer_map
        }
        if p_layers_for_net:
            keep = ~np.isin(poured_layer_arr[:, 0], list(p_layers_for_net))
            if keep.any():
                parts.append(poured_layer_arr[keep])
        else:
            parts.append(poured_layer_arr)
    if not parts:
        return np.empty((0, 4), dtype=np.int32)
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)


_OFFSETS_TUPLES_CACHE: Dict[Tuple[int, int, int], List[Tuple[int, int, int]]] = {}
_PF_CACHE_MAX_ENTRIES = 8


def _get_proximity_offsets_tuples(r_g: int, c_g: int, hw_g: int) -> List[Tuple[int, int, int]]:
    """Cached list of (odx, ody, ov) int tuples for Rust slot rasterizers."""
    key = (r_g, c_g, hw_g)
    cached = _OFFSETS_TUPLES_CACHE.get(key)
    if cached is not None:
        return cached
    from obstacle_costs import _get_proximity_offsets_np
    offsets_np = _get_proximity_offsets_np(r_g, c_g, hw_g)
    if len(offsets_np) == 0:
        res: List[Tuple[int, int, int]] = []
    else:
        res = [(int(r[0]), int(r[1]), int(r[2])) for r in offsets_np.tolist()]
    if len(_OFFSETS_TUPLES_CACHE) >= 256:
        _OFFSETS_TUPLES_CACHE.clear()
    _OFFSETS_TUPLES_CACHE[key] = res
    return res


def _static_ref_void_pf(pcb_data, config, eff_cost_mm: float):
    """Cached Rust ProximityField for static reference-plane void cells.

    Keyed in a bounded dict by (grid_step, layers, bounds, rev, layer_costs, base_cg)
    so 1.0x NEUTRAL/AGGRESSOR and 1.25x VICTIM fields coexist without thrashing,
    and avoids allocating multi-MB (N, 4) arrays on every net.
    """
    if _RustProximityField is None:
        return None
    gs = float(config.grid_step or 0.1)
    bounds = getattr(getattr(pcb_data, "board_info", None), "board_bounds", None)
    if not bounds:
        return None
    layer_costs = _layer_cost_tuple(config)
    base_cg = config.cell_cost(eff_cost_mm)
    if base_cg <= 0:
        return None
    key = (
        round(gs, 6),
        tuple(config.layers),
        tuple(round(float(b), 4) for b in bounds),
        _ref_plane_revision(pcb_data),
        layer_costs,
        base_cg,
    )
    cache = getattr(pcb_data, "_wt4_ref_static_voids_pf", None)
    if isinstance(cache, dict) and key in cache:
        return cache[key]
    static_voids = _static_ref_void_cells(pcb_data, config)
    pf = _RustProximityField(len(config.layers))
    if static_voids:
        for lidx, xy in static_voids.items():
            if len(xy) == 0:
                continue
            if 0 <= lidx < len(layer_costs) and layer_costs[lidx] < 0:
                continue
            lc = layer_costs[lidx] if (0 <= lidx < len(layer_costs) and layer_costs[lidx] > 0) else 1.0
            cg = int(round(base_cg * max(1.0, min(lc, 6.0))))
            if cg <= 0:
                continue
            pf.add_layer_xy_const(int(lidx), np.ascontiguousarray(xy, dtype=np.int32), int(cg))
    if not isinstance(cache, dict):
        cache = {}
        try:
            pcb_data._wt4_ref_static_voids_pf = cache
        except Exception:
            pass
    if len(cache) >= _PF_CACHE_MAX_ENTRIES:
        cache.clear()
    cache[key] = pf
    return pf


def _rasterize_layer_sources_into_pf(
    pf,
    dest_sources: Dict[int, List[Tuple[object, float, float]]],
    layer_costs: Tuple[float, ...],
    cost_grid: int,
    gs: float,
    coord,
    sample_every: int,
) -> None:
    """Rasterize segment slot penalties directly into a Rust ProximityField."""
    if not dest_sources:
        return
    for lidx in sorted(dest_sources):
        if 0 <= lidx < len(layer_costs) and layer_costs[lidx] < 0:
            continue
        lc = layer_costs[lidx] if (0 <= lidx < len(layer_costs) and layer_costs[lidx] > 0) else 1.0
        scale = max(1.0, min(lc, 6.0))
        by_bucket: Dict[Tuple[int, int, int], List] = defaultdict(list)
        for seg, rad_mm, mult in dest_sources[lidx]:
            hw_g = coord.to_grid_dist((seg.width or 0.0) / 2.0)
            r_g = max(1, int(math.ceil(rad_mm / gs)))
            c_g = int(round(cost_grid * mult * scale))
            if c_g > 0:
                by_bucket[(hw_g, r_g, c_g)].append(seg)
        offsets_list = []
        r_segs = []
        for (hw_g, r_g, c_g), slist in by_bucket.items():
            offs = _get_proximity_offsets_tuples(r_g, c_g, hw_g)
            if not offs:
                continue
            bi = len(offsets_list)
            offsets_list.append(offs)
            for seg in slist:
                gx1, gy1 = coord.to_grid(seg.start_x, seg.start_y)
                gx2, gy2 = coord.to_grid(seg.end_x, seg.end_y)
                r_segs.append((gx1, gy1, gx2, gy2, bi))
        if r_segs:
            pf.rasterize_slot_field(int(lidx), r_segs, offsets_list, int(sample_every))


def _dynamic_ref_slot_field_pfs(
    pcb_data,
    config,
    cost_mm: float,
    want_signal_layers: bool,
    want_poured_layers: bool,
    net_id: int,
):
    """Incremental ProximityField twin of `_dynamic_ref_slot_field`.

    Maintains per-`base_key` persistent ProximityFields (bounded dict so 1.0x
    NEUTRAL/AGGRESSOR and 1.25x VICTIM never evict each other). On append-only
    segment growth (95%+ of Phase 1 / Phase 3 routing), ONLY newly added delta
    segments are rasterized directly into the cached ProximityField; rips or
    in-place segment mutations trigger an exact full rebuild.

    Returns `(sig_pf, poured_pf, skip_poured_layers)`.
    """
    refs, pour_nets_by_layer, zone_clr_by_layer, sig_ids = _cached_ref_plane_meta(pcb_data)
    if not any(refs.values()):
        return None, None, None

    gs = float(config.grid_step or 0.1)
    layer_map = {name: i for i, name in enumerate(config.layers)}
    layer_costs = _layer_cost_tuple(config)
    cost_grid = config.cell_cost(cost_mm)
    if cost_grid <= 0:
        return None, None, None

    from routing_config import GridCoord
    coord = GridCoord(gs)
    sample_every = max(1, int(round(0.4 / gs)))
    num_layers = len(config.layers)

    poured_layers = {rl for rls in refs.values() for rl in rls}
    sig_layers = {sl for sl, rls in refs.items() if rls}

    rev = _ref_plane_revision(pcb_data)
    gs_key = float(gs)
    base_key = (rev, gs_key, tuple(config.layers), layer_costs, cost_grid)

    _existing_sig_cache = getattr(pcb_data, "_wt4_ref_dyn_sig_pf_cache", None)
    _existing_poured_cache = getattr(pcb_data, "_wt4_ref_dyn_poured_pf_cache", None)
    _sig_entry = _existing_sig_cache.get(base_key) if isinstance(_existing_sig_cache, dict) else None
    _poured_entry = _existing_poured_cache.get(base_key) if isinstance(_existing_poured_cache, dict) else None
    _prev_p_len = _sig_entry[0] if (_sig_entry is not None and isinstance(_sig_entry[0], int)) else None
    _prev_p_dig = _sig_entry[1] if (_sig_entry is not None and isinstance(_sig_entry[0], int)) else None
    _prev_s_len = _poured_entry[0] if (_poured_entry is not None and isinstance(_poured_entry[0], int)) else None
    _prev_s_dig = _poured_entry[1] if (_poured_entry is not None and isinstance(_poured_entry[0], int)) else None

    try:
        from grid_router import scan_ref_slot_delta_rs as _scan_ref_rs
    except Exception:
        _scan_ref_rs = None

    _rs_scan = None
    if (_scan_ref_rs is not None
            and isinstance(sig_ids, (set, frozenset, list, tuple))):
        _rs_scan = _scan_ref_rs(
            pcb_data.segments,
            list(poured_layers),
            list(sig_layers),
            sig_ids,
            _prev_p_len,
            _prev_p_dig,
            _prev_s_len,
            _prev_s_dig,
        )

    _use_rs_scan = _rs_scan is not None
    if _use_rs_scan:
        (p_count, p_dig, p_prefix_ok, p_idxs,
         s_count, s_dig, s_prefix_ok, s_idxs) = _rs_scan
        if p_count == 0 and s_count == 0:
            return None, None, None
        poured_fp_parts = None
        poured_segs = None
        sig_fp_parts = None
        sig_segs = None
    else:
        poured_fp_parts = []
        poured_segs = []
        sig_fp_parts = []
        sig_segs = []
        for s in pcb_data.segments:
            if getattr(s, "graphic", False):
                continue
            sl = s.layer
            in_poured = sl in poured_layers
            in_sig = sl in sig_layers and s.net_id in sig_ids
            if not (in_poured or in_sig):
                continue
            rec = (sl, s.net_id, s.start_x, s.start_y, s.end_x, s.end_y, s.width)
            if in_poured:
                poured_fp_parts.append(rec)
                poured_segs.append(s)
            if in_sig:
                sig_fp_parts.append(rec)
                sig_segs.append(s)
        p_count = len(poured_fp_parts)
        s_count = len(sig_fp_parts)
        if p_count == 0 and s_count == 0:
            return None, None, None

    def _rebuild_bucketed_pf(cache_attr: str, all_segs: List, raster_fn):
        """Wave 40A: Transactional 4x4 bucket-tree rebuild for non-prefix updates.

        Partitions segments deterministically by `(s.net_id & 15)` into 16
        buckets and 4 groups of 4 buckets. Ripping 1 net dirties only 1/16th of
        segments and 1/4th of groups. Rebuilds into temporary lists and publishes
        atomically only on full success (exception-safe). Falls back cleanly to a
        fresh full rasterization if `len(all_segs) < 64`, `CACHE_BY_NET` is off,
        or any segment has a non-int `net_id`.
        """
        if len(all_segs) < 64 or not env_knobs.CACHE_BY_NET:
            fresh = _RustProximityField(num_layers)
            if all_segs:
                raster_fn(fresh, all_segs)
            return fresh

        buckets = [[] for _ in range(16)]
        for s in all_segs:
            snid = s.net_id
            if type(snid) is not int and not (isinstance(snid, int) and not isinstance(snid, bool)):
                fresh = _RustProximityField(num_layers)
                raster_fn(fresh, all_segs)
                return fresh
            buckets[snid & 15].append(s)

        bcache = getattr(pcb_data, cache_attr, None)
        if not isinstance(bcache, dict):
            bcache = {}
            try:
                setattr(pcb_data, cache_attr, bcache)
            except Exception:
                pass
        st = bcache.get(base_key)
        if st is None:
            new_b_fps = [None] * 16
            new_b_pfs = [None] * 16
            new_g_pfs = [None] * 4
        else:
            new_b_fps = list(st[0])
            new_b_pfs = list(st[1])
            new_g_pfs = list(st[2])

        dirty_groups = 0
        for bi in range(16):
            bsegs = buckets[bi]
            fp = tuple(
                (s.layer, s.net_id, s.start_x, s.start_y, s.end_x, s.end_y, s.width)
                for s in bsegs
            )
            if fp != new_b_fps[bi]:
                bpf = _RustProximityField(num_layers)
                if bsegs:
                    raster_fn(bpf, bsegs)
                new_b_pfs[bi] = bpf
                new_b_fps[bi] = fp
                dirty_groups |= 1 << (bi >> 2)

        for gi in range(4):
            if ((dirty_groups >> gi) & 1) or new_g_pfs[gi] is None:
                gpf = _RustProximityField(num_layers)
                base_b = gi << 2
                for bi in range(base_b, base_b + 4):
                    bpf = new_b_pfs[bi]
                    if bpf is not None and not bpf.is_empty():
                        gpf.merge_from(bpf)
                new_g_pfs[gi] = gpf

        out_pf = _RustProximityField(num_layers)
        for gi in range(4):
            gpf = new_g_pfs[gi]
            if gpf is not None and not gpf.is_empty():
                out_pf.merge_from(gpf)

        # Publish atomically only after full success; discard superseded revisions.
        if base_key not in bcache:
            for k in [k for k in bcache if k[0] != rev]:
                bcache.pop(k, None)
            if len(bcache) >= _PF_CACHE_MAX_ENTRIES:
                bcache.clear()
        bcache[base_key] = (new_b_fps, new_b_pfs, new_g_pfs)
        return out_pf

    sig_pf = None
    if want_signal_layers and p_count > 0:
        sig_cache = _existing_sig_cache
        if not isinstance(sig_cache, dict):
            sig_cache = {}
            try:
                pcb_data._wt4_ref_dyn_sig_pf_cache = sig_cache
            except Exception:
                pass
        entry = _sig_entry
        delta_poured_segs = None
        _sig_full_rebuild = False
        if _use_rs_scan:
            if entry is not None and isinstance(entry[0], int) and p_prefix_ok:
                sig_pf = entry[2]
                if p_count > entry[0]:
                    _segs_all = pcb_data.segments
                    delta_poured_segs = [_segs_all[i] for i in p_idxs]
            else:
                _sig_full_rebuild = True
                _segs_all = pcb_data.segments
                delta_poured_segs = [_segs_all[i] for i in p_idxs]
        else:
            if entry is not None and not isinstance(entry[0], int):
                baked_recs, cached_pf = entry
                bn = len(baked_recs)
                cur_n = len(poured_fp_parts)
                if cur_n == bn and poured_fp_parts == baked_recs:
                    sig_pf = cached_pf
                elif cur_n > bn and poured_fp_parts[:bn] == baked_recs:
                    sig_pf = cached_pf
                    delta_poured_segs = poured_segs[bn:]
                else:
                    _sig_full_rebuild = True
                    delta_poured_segs = poured_segs
            else:
                _sig_full_rebuild = True
                delta_poured_segs = poured_segs

        if delta_poured_segs is not None:
            from kicad_parser import pour_zones as _pz_dyn
            from check_connected import point_in_polygon as _pip_dyn
            pours_meta_cache = getattr(pcb_data, "_wt4_ref_pours_meta", None)
            if pours_meta_cache is None or pours_meta_cache[0] != rev:
                _pours_by_rl: Dict[str, List] = defaultdict(list)
                for _z in _pz_dyn(getattr(pcb_data, "zones", None)):
                    poly = getattr(_z, "polygon", None) or ()
                    if len(poly) >= 3:
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        holes_meta = []
                        for h in (getattr(_z, "holes", None) or ()):
                            if len(h) >= 3:
                                hxs = [p[0] for p in h]
                                hys = [p[1] for p in h]
                                holes_meta.append((h, min(hxs), min(hys), max(hxs), max(hys)))
                        _pours_by_rl[_z.layer].append((
                            getattr(_z, "priority", 0),
                            _z.net_id,
                            poly,
                            min(xs), min(ys), max(xs), max(ys),
                            tuple(holes_meta),
                        ))
                for _rl_k in _pours_by_rl:
                    _pours_by_rl[_rl_k].sort(key=lambda item: item[0], reverse=True)
                pours_meta = dict(_pours_by_rl)
                try:
                    pcb_data._wt4_ref_pours_meta = (rev, pours_meta)
                except Exception:
                    pass
            else:
                pours_meta = pours_meta_cache[1]

            def _owner_at_rl(rl_pours_sorted, qx: float, qy: float):
                for _, znid, poly, x0, y0, x1, y1, holes_meta in rl_pours_sorted:
                    if qx < x0 or qx > x1 or qy < y0 or qy > y1:
                        continue
                    if not _pip_dyn(qx, qy, poly):
                        continue
                    in_hole = False
                    for h, hx0, hy0, hx1, hy1 in holes_meta:
                        if hx0 <= qx <= hx1 and hy0 <= qy <= hy1 and _pip_dyn(qx, qy, h):
                            in_hole = True
                            break
                    if not in_hole:
                        return znid
                return None

            runs_cache_wrap = getattr(pcb_data, "_wt4_ref_seg_runs_cache", None)
            if runs_cache_wrap is None or runs_cache_wrap[0] != (rev, gs_key):
                runs_cache: Dict[tuple, tuple] = {}
                try:
                    pcb_data._wt4_ref_seg_runs_cache = ((rev, gs_key), runs_cache)
                except Exception:
                    pass
            else:
                runs_cache = runs_cache_wrap[1]
                if len(runs_cache) > 65536:
                    runs_cache.clear()

            _gruns_key = (rev, gs, coord.inv_step)
            gruns_cache_wrap = getattr(pcb_data, "_wt4_ref_seg_gruns_cache", None)
            if gruns_cache_wrap is None or gruns_cache_wrap[0] != _gruns_key:
                gruns_cache: Dict[tuple, tuple] = {}
                try:
                    pcb_data._wt4_ref_seg_gruns_cache = (_gruns_key, gruns_cache)
                except Exception:
                    pass
            else:
                gruns_cache = gruns_cache_wrap[1]
                if len(gruns_cache) > 65536:
                    gruns_cache.clear()

            inv_step = coord.inv_step
            _round = round
            _int = int
            hw_cache: Dict[object, int] = {}
            step_div = max(0.15, min(0.25, gs))

            def _raster_sig_segs(target_pf, segs_sub):
                delta_by_rl: Dict[str, List] = defaultdict(list)
                for s in segs_sub:
                    delta_by_rl[s.layer].append(s)
                rl_to_targets: Dict[str, List] = defaultdict(list)
                per_sl_state: Dict[int, tuple] = {}
                for sl, rls in refs.items():
                    if not rls or sl not in layer_map:
                        continue
                    sl_idx = layer_map[sl]
                    if 0 <= sl_idx < len(layer_costs) and layer_costs[sl_idx] < 0:
                        continue
                    lc = layer_costs[sl_idx] if (0 <= sl_idx < len(layer_costs) and layer_costs[sl_idx] > 0) else 1.0
                    scale = max(1.0, min(lc, 6.0))
                    mult = 1.0 if len(rls) == 1 else 0.55
                    c_g = int(round(cost_grid * mult * scale))
                    if c_g <= 0:
                        continue
                    for rl in rls:
                        if rl not in delta_by_rl:
                            continue
                        zclr = zone_clr_by_layer.get(rl, 0.25)
                        rad = max(0.35, zclr + 0.15)
                        r_g = max(1, int(math.ceil(rad / gs)))
                        st_sl = per_sl_state.get(sl_idx)
                        if st_sl is None:
                            st_sl = ([], {}, [])
                            per_sl_state[sl_idx] = st_sl
                        rl_to_targets[rl].append((r_g, c_g, st_sl))

                for rl, targets in rl_to_targets.items():
                    rl_segs = delta_by_rl[rl]
                    pnids = pour_nets_by_layer.get(rl, set())
                    rl_pours = pours_meta.get(rl, ())
                    multi_pour = len(pnids) > 1
                    for s in rl_segs:
                        snid = s.net_id
                        if snid not in pnids:
                            sw = s.width
                            hw_g = hw_cache.get(sw)
                            if hw_g is None:
                                hw_g = _int(((sw or 0.0) / 2.0) * inv_step)
                                hw_cache[sw] = hw_g
                            gx1 = _round(s.start_x * inv_step)
                            gy1 = _round(s.start_y * inv_step)
                            gx2 = _round(s.end_x * inv_step)
                            gy2 = _round(s.end_y * inv_step)
                            for r_g, c_g, (offs_list, bmap, r_segs) in targets:
                                bk = (hw_g, r_g, c_g)
                                bi = bmap.get(bk)
                                if bi is None:
                                    offs = _get_proximity_offsets_tuples(r_g, c_g, hw_g)
                                    if offs:
                                        bi = len(offs_list)
                                        offs_list.append(offs)
                                    else:
                                        bi = -1
                                    bmap[bk] = bi
                                if bi >= 0:
                                    r_segs.append((gx1, gy1, gx2, gy2, bi))
                        elif multi_pour:
                            rkey = (rl, snid, s.start_x, s.start_y, s.end_x, s.end_y)
                            g_runs = gruns_cache.get(rkey)
                            if g_runs is None:
                                sub_runs = runs_cache.get(rkey)
                                if sub_runs is None:
                                    seg_len = math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
                                    n_sub = max(2, int(math.ceil(seg_len / step_div)))
                                    dx = s.end_x - s.start_x
                                    dy = s.end_y - s.start_y
                                    sx0 = s.start_x
                                    sy0 = s.start_y
                                    run_start = None
                                    acc = []
                                    for k_i in range(n_sub + 1):
                                        t = k_i / n_sub
                                        qx = sx0 + t * dx
                                        qy = sy0 + t * dy
                                        cuts = (_owner_at_rl(rl_pours, qx, qy) != snid)
                                        if cuts and run_start is None:
                                            run_start = (qx, qy)
                                        elif not cuts and run_start is not None:
                                            t_prev = max(0.0, (k_i - 1) / n_sub)
                                            acc.append((run_start[0], run_start[1], sx0 + t_prev * dx, sy0 + t_prev * dy))
                                            run_start = None
                                    if run_start is not None:
                                        acc.append((run_start[0], run_start[1], s.end_x, s.end_y))
                                    sub_runs = tuple(acc)
                                    runs_cache[rkey] = sub_runs
                                g_runs = tuple(
                                    (_round(rx0 * inv_step), _round(ry0 * inv_step),
                                     _round(rx1 * inv_step), _round(ry1 * inv_step))
                                    for rx0, ry0, rx1, ry1 in sub_runs
                                )
                                gruns_cache[rkey] = g_runs
                            if g_runs:
                                sw = s.width
                                hw_g = hw_cache.get(sw)
                                if hw_g is None:
                                    hw_g = _int(((sw or 0.0) / 2.0) * inv_step)
                                    hw_cache[sw] = hw_g
                                for r_g, c_g, (offs_list, bmap, r_segs) in targets:
                                    bk = (hw_g, r_g, c_g)
                                    bi = bmap.get(bk)
                                    if bi is None:
                                        offs = _get_proximity_offsets_tuples(r_g, c_g, hw_g)
                                        if offs:
                                            bi = len(offs_list)
                                            offs_list.append(offs)
                                        else:
                                            bi = -1
                                        bmap[bk] = bi
                                    if bi >= 0:
                                        for rx0, ry0, rx1, ry1 in g_runs:
                                            r_segs.append((rx0, ry0, rx1, ry1, bi))

                for sl_idx in sorted(per_sl_state):
                    offs_list, _, r_segs = per_sl_state[sl_idx]
                    if r_segs:
                        target_pf.rasterize_slot_field(int(sl_idx), r_segs, offs_list, int(sample_every))

            if _sig_full_rebuild:
                sig_pf = _rebuild_bucketed_pf("_wt4_ref_dyn_sig_bcache", delta_poured_segs, _raster_sig_segs)
            else:
                _raster_sig_segs(sig_pf, delta_poured_segs)
            if len(sig_cache) >= _PF_CACHE_MAX_ENTRIES and base_key not in sig_cache:
                sig_cache.clear()
            if _use_rs_scan:
                sig_cache[base_key] = (p_count, p_dig, sig_pf)
            else:
                sig_cache[base_key] = (list(poured_fp_parts), sig_pf)

    poured_pf = None
    skip_poured_layers = None
    if want_poured_layers and s_count > 0:
        poured_cache = _existing_poured_cache
        if not isinstance(poured_cache, dict):
            poured_cache = {}
            try:
                pcb_data._wt4_ref_dyn_poured_pf_cache = poured_cache
            except Exception:
                pass
        entry = _poured_entry
        delta_sig_segs = None
        _poured_full_rebuild = False
        if _use_rs_scan:
            if entry is not None and isinstance(entry[0], int) and s_prefix_ok:
                poured_pf = entry[2]
                if s_count > entry[0]:
                    _segs_all = pcb_data.segments
                    delta_sig_segs = [_segs_all[i] for i in s_idxs]
            else:
                _poured_full_rebuild = True
                _segs_all = pcb_data.segments
                delta_sig_segs = [_segs_all[i] for i in s_idxs]
        else:
            if entry is not None and not isinstance(entry[0], int):
                baked_recs, cached_pf = entry
                bn = len(baked_recs)
                cur_n = len(sig_fp_parts)
                if cur_n == bn and sig_fp_parts == baked_recs:
                    poured_pf = cached_pf
                elif cur_n > bn and sig_fp_parts[:bn] == baked_recs:
                    poured_pf = cached_pf
                    delta_sig_segs = sig_segs[bn:]
                else:
                    _poured_full_rebuild = True
                    delta_sig_segs = sig_segs
            else:
                _poured_full_rebuild = True
                delta_sig_segs = sig_segs

        if delta_sig_segs is not None:
            inv_step = coord.inv_step
            _round = round
            _int = int
            hw_cache_p: Dict[object, int] = {}

            def _raster_poured_segs(target_pf, segs_sub):
                delta_by_sl: Dict[str, List] = defaultdict(list)
                for s in segs_sub:
                    delta_by_sl[s.layer].append(s)
                per_rl_state: Dict[int, tuple] = {}
                for sl, rls in refs.items():
                    if not rls:
                        continue
                    sl_segs = delta_by_sl.get(sl)
                    if not sl_segs:
                        continue
                    mult = 0.85 if len(rls) == 1 else 0.45
                    rl_targets = []
                    for rl in rls:
                        if rl not in layer_map:
                            continue
                        rl_idx = layer_map[rl]
                        if 0 <= rl_idx < len(layer_costs) and layer_costs[rl_idx] < 0:
                            continue
                        lc = layer_costs[rl_idx] if (0 <= rl_idx < len(layer_costs) and layer_costs[rl_idx] > 0) else 1.0
                        scale = max(1.0, min(lc, 6.0))
                        c_g = int(round(cost_grid * mult * scale))
                        if c_g <= 0:
                            continue
                        zclr = zone_clr_by_layer.get(rl, 0.25)
                        rad = max(0.35, zclr + 0.10)
                        r_g = max(1, int(math.ceil(rad / gs)))
                        st_rl = per_rl_state.get(rl_idx)
                        if st_rl is None:
                            st_rl = ([], {}, [])
                            per_rl_state[rl_idx] = st_rl
                        rl_targets.append((r_g, c_g, st_rl))
                    if not rl_targets:
                        continue
                    for s in sl_segs:
                        sw = s.width
                        hw_g = hw_cache_p.get(sw)
                        if hw_g is None:
                            hw_g = _int(((sw or 0.0) / 2.0) * inv_step)
                            hw_cache_p[sw] = hw_g
                        gx1 = _round(s.start_x * inv_step)
                        gy1 = _round(s.start_y * inv_step)
                        gx2 = _round(s.end_x * inv_step)
                        gy2 = _round(s.end_y * inv_step)
                        for r_g, c_g, (offs_list, bmap, r_segs) in rl_targets:
                            bk = (hw_g, r_g, c_g)
                            bi = bmap.get(bk)
                            if bi is None:
                                offs = _get_proximity_offsets_tuples(r_g, c_g, hw_g)
                                if offs:
                                    bi = len(offs_list)
                                    offs_list.append(offs)
                                else:
                                    bi = -1
                                bmap[bk] = bi
                            if bi >= 0:
                                r_segs.append((gx1, gy1, gx2, gy2, bi))
                for rl_idx in sorted(per_rl_state):
                    offs_list, _, r_segs = per_rl_state[rl_idx]
                    if r_segs:
                        target_pf.rasterize_slot_field(int(rl_idx), r_segs, offs_list, int(sample_every))

            if _poured_full_rebuild:
                poured_pf = _rebuild_bucketed_pf("_wt4_ref_dyn_poured_bcache", delta_sig_segs, _raster_poured_segs)
            else:
                _raster_poured_segs(poured_pf, delta_sig_segs)
            if len(poured_cache) >= _PF_CACHE_MAX_ENTRIES and base_key not in poured_cache:
                poured_cache.clear()
            if _use_rs_scan:
                poured_cache[base_key] = (s_count, s_dig, poured_pf)
            else:
                poured_cache[base_key] = (list(sig_fp_parts), poured_pf)

        if poured_pf is not None and not poured_pf.is_empty():
            p_layers_for_net = sorted(
                layer_map[rl] for rl, pnids in pour_nets_by_layer.items()
                if pnids == {net_id} and rl in layer_map
            )
            if p_layers_for_net:
                skip_poured_layers = p_layers_for_net

    return sig_pf, poured_pf, skip_poured_layers


def _prepare_ref_plane_request(pcb_data, config, net_id: int, classes=None):
    """Shared guard + classification resolution for reference-plane field helpers."""
    if not ref_plane_avoid_enabled() or ref_plane_penalties_relaxed():
        return None
    if float(getattr(config, "grid_step", 0.1) or 0.1) < 0.049:
        return None
    cost_mm = _ref_plane_cost_mm()
    if cost_mm <= 0.0:
        return None
    refs, pour_nets_by_layer, _, sig_ids = _cached_ref_plane_meta(pcb_data)
    if not any(refs.values()):
        return None
    is_signal = net_id in sig_ids
    if is_signal and classes is None:
        try:
            classes = _classes_for(pcb_data)
        except Exception:
            classes = None
    is_victim = bool(classes and classes.get(net_id, {}).get("class") == "VICTIM")
    eff_cost_mm = cost_mm * (1.25 if is_victim else 1.0)
    want_poured = any(pnids != {net_id} for pnids in pour_nets_by_layer.values())
    return is_signal, want_poured, eff_cost_mm


def compute_reference_plane_field(pcb_data, config, net_id: int,
                                  classes=None) -> np.ndarray:
    """Return (N, 4) int32 [layer_idx, gx, gy, cost] soft penalty for reference-plane voids/splits."""
    req = _prepare_ref_plane_request(pcb_data, config, net_id, classes=classes)
    if req is None:
        return np.empty((0, 4), dtype=np.int32)
    is_signal, want_poured, eff_cost_mm = req

    if _RustProximityField is not None:
        parts = []
        if is_signal:
            static_pf = _static_ref_void_pf(pcb_data, config, eff_cost_mm)
            if static_pf is not None and not static_pf.is_empty():
                parts.append(static_pf.to_array())
        sig_pf, poured_pf, skip_poured = _dynamic_ref_slot_field_pfs(
            pcb_data, config, eff_cost_mm,
            want_signal_layers=is_signal,
            want_poured_layers=want_poured,
            net_id=net_id,
        )
        if sig_pf is not None and not sig_pf.is_empty():
            parts.append(sig_pf.to_array())
        if poured_pf is not None and not poured_pf.is_empty():
            pa = poured_pf.to_array(skip_layers=skip_poured)
            if len(pa):
                parts.append(pa)
        if not parts:
            return np.empty((0, 4), dtype=np.int32)
        arr = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
        return _filter_own_pad_exempt(arr, pcb_data, config, net_id)

    parts = []
    if is_signal:
        static_voids = _static_ref_void_cells(pcb_data, config)
        if static_voids:
            layer_costs = _layer_cost_tuple(config)
            base_cg = config.cell_cost(eff_cost_mm)
            for lidx, xy in static_voids.items():
                if len(xy) == 0:
                    continue
                if 0 <= lidx < len(layer_costs) and layer_costs[lidx] < 0:
                    continue
                lc = layer_costs[lidx] if (0 <= lidx < len(layer_costs) and layer_costs[lidx] > 0) else 1.0
                cg = int(round(base_cg * max(1.0, min(lc, 6.0))))
                if cg <= 0:
                    continue
                rows = np.empty((len(xy), 4), dtype=np.int32)
                rows[:, 0] = lidx
                rows[:, 1:3] = xy
                rows[:, 3] = cg
                parts.append(rows)

    dyn = _dynamic_ref_slot_field(pcb_data, config, eff_cost_mm,
                                  want_signal_layers=is_signal,
                                  want_poured_layers=want_poured,
                                  net_id=net_id)
    if len(dyn):
        parts.append(dyn)

    if not parts:
        return np.empty((0, 4), dtype=np.int32)
    arr = parts[0] if len(parts) == 1 else np.concatenate(parts, axis=0)
    return _filter_own_pad_exempt(arr, pcb_data, config, net_id)


def stamp_reference_plane_field(obstacles, pcb_data, config, net_id: int,
                                classes=None, _exempt_pairs=None) -> int:
    """Stamp soft reference-plane split/void avoidance costs onto obstacles.

    Uses zero-copy Rust ProximityField tile-level exempt merging whenever the
    compiled extension is available (eliminating per-net np.concatenate,
    filter_own_pad_exempt_rs copies, and full-board slot re-rasterization).
    """
    if (_RustProximityField is not None
            and hasattr(obstacles, "merge_layer_proximity_field_exempt")
            and getattr(obstacles, "num_layers", None) == len(config.layers)):
        req = _prepare_ref_plane_request(pcb_data, config, net_id, classes=classes)
        if req is None:
            return 0
        is_signal, want_poured, eff_cost_mm = req
        static_pf = _static_ref_void_pf(pcb_data, config, eff_cost_mm) if is_signal else None
        sig_pf, poured_pf, skip_poured = _dynamic_ref_slot_field_pfs(
            pcb_data, config, eff_cost_mm,
            want_signal_layers=is_signal,
            want_poured_layers=want_poured,
            net_id=net_id,
        )
        has_static = static_pf is not None and not static_pf.is_empty()
        has_sig = sig_pf is not None and not sig_pf.is_empty()
        has_poured = poured_pf is not None and not poured_pf.is_empty()
        if not (has_static or has_sig or has_poured):
            return 0
        if _exempt_pairs is None:
            _exempt_pairs = _own_pad_exempt_pairs(pcb_data, config, net_id)
        if hasattr(obstacles, "attach_exempt_proximity_fields"):
            entries = []
            if has_static:
                entries.append((static_pf, None))
            if has_sig:
                entries.append((sig_pf, None))
            if has_poured:
                entries.append((poured_pf, skip_poured))
            return obstacles.attach_exempt_proximity_fields(entries, _exempt_pairs)
        total = 0
        if has_static:
            total += obstacles.merge_layer_proximity_field_exempt(static_pf, _exempt_pairs)
        if has_sig:
            total += obstacles.merge_layer_proximity_field_exempt(sig_pf, _exempt_pairs)
        if has_poured:
            total += obstacles.merge_layer_proximity_field_exempt(
                poured_pf, _exempt_pairs, skip_layers=skip_poured
            )
        return total

    arr = compute_reference_plane_field(pcb_data, config, net_id, classes=classes)
    if len(arr):
        obstacles.set_layer_proximity_batch(arr)
    return len(arr)


def effective_ref_plane_layer_costs(pcb_data, config, net_id: int) -> List[int]:
    """Return layer costs for GridRouter with soft reference-plane preservation.

    When KICAD_REF_PLANE_AVOID is ON (default), the caller left all routable
    layers at uniform cost (e.g. default [1.0, 1.0]), and a subset of routable
    layers carry poured reference planes (e.g. 2L board with GND pour on B.Cu),
    elevate the poured reference layer's cost for non-pour nets so signals stay
    on non-poured layers and keep jumpers through the reference plane short
    instead of slicing long slots through it.

    Never overrides caller-differentiated layer costs (e.g. --layer-costs 1 8),
    never blocks a layer (purely soft cost), and never penalizes a pour's own net.
    """
    base = list(config.get_layer_costs())
    if not ref_plane_avoid_enabled() or ref_plane_penalties_relaxed() or pcb_data is None:
        return base
    pos_costs = [c for c in base if c >= 0]
    if len(pos_costs) < 2 or len(set(pos_costs)) > 1:
        return base
    refs, pour_nets_by_layer, _, _ = _cached_ref_plane_meta(pcb_data)
    if not pour_nets_by_layer or not any(refs.values()):
        return base

    raw_floor = _si_os.environ.get("KICAD_REF_PLANE_LAYER_FLOOR", "").strip()
    try:
        floor_mult = float(raw_floor) if raw_floor else 3.5
    except ValueError:
        floor_mult = 3.5
    if floor_mult <= 1.0:
        return base

    poured_idxs = []
    unpoured_idxs = []
    for i, lname in enumerate(config.layers):
        if i >= len(base) or base[i] < 0:
            continue
        pnids = pour_nets_by_layer.get(lname)
        if pnids and net_id not in pnids:
            poured_idxs.append(i)
        else:
            unpoured_idxs.append(i)
    if not poured_idxs or not unpoured_idxs:
        return base

    # On 4L+ boards with pours on nearly every layer (e.g. F.Cu unpoured,
    # In1.Cu/In2.Cu internal planes, and B.Cu outer GND flood), elevating all
    # poured layers to 3.5x starves routing down to a single 1.0x layer.
    # Exempt outer poured layer(s) (F.Cu/B.Cu) when internal poured planes
    # exist so signals retain two outer routing layers while internal reference
    # planes stay protected.
    if len(pos_costs) >= 4 and len(unpoured_idxs) < 2:
        outer_names = {"F.Cu", "B.Cu"}
        internal_poured = [i for i in poured_idxs if config.layers[i] not in outer_names]
        outer_poured = [i for i in poured_idxs if config.layers[i] in outer_names]
        if internal_poured and outer_poured:
            poured_idxs = internal_poured
            unpoured_idxs = unpoured_idxs + outer_poured

    min_unpoured = min(base[i] for i in unpoured_idxs)
    target_poured = int(round(max(1000, min_unpoured) * floor_mult))
    out = list(base)
    for i in poured_idxs:
        # Raise poured reference plane's cost floor (never lowers explicit high costs like 8.0x)
        if out[i] < target_poured:
            out[i] = target_poured
    return out

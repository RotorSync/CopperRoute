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
import os as _si_os
import re
from collections import defaultdict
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
        arr = _get_role_union_field(pcb_data, config, classes, opp_role, fp=_fp)
    else:
        arr = _accumulate_field(geo, classes, exclude_nids=exclude_nids)

    return _filter_own_pad_exempt(arr, pcb_data, config, net_id)


def stamp_victim_si_field(obstacles,
                          pcb_data,
                          config,
                          net_id: int,
                          classes=None) -> int:
    """Stamp symmetric SI enforcement costs for a VICTIM or AGGRESSOR net."""
    arr = compute_victim_si_field(pcb_data, config, net_id,
                                  classes=classes)
    if len(arr):
        obstacles.set_layer_proximity_batch(arr)
    return len(arr)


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

"""Plane-fragility soft routing costs (#424, planes-first chains).

A signal track only BISECTS a plane where the plane is NARROW: a crossing
through a wide pour region costs nothing (copper flows around it at fill
time), while a crossing at a neck severs the pour into islands the repair
step then has to stitch. Bisection is topological, but local narrowness is
a computable proxy: this module rasterizes the pour's copper at the routing
grid, measures every fill cell's distance to the copper boundary (iterative
erosion, no scipy), and stamps a soft per-cell cost on the zone's layer
that is negligible mid-pour and steep at necks.

The copper rasterized is the EXACT KiCad fill when available (a ZONE_FILLER
refill of the batch's input board via kicad_exact_fill -- so voids cut by
fanout barrels and earlier copper make the surviving straits expensive,
which is the "penalize what would break the plane" semantics), falling back
to the drawn zone outline when no board file / KiCad python exists (live GUI
boards). For a full-board outline the fallback prices only a board-edge
band -- near-useless; the exact fill is the real lever.

Delivery reuses the congestion-field transport (#424 Phase D): the field is
computed once at batch start into (N, 4) [layer, gx, gy, cost] rows, one
track_proximity_cache entry per pour NET (`fragility_cache_key`);
merge_track_proximity_costs re-applies them on every per-net prepare in every
path, leaving out the routed net's own pours (`without_own_fragility`): a
same-net track joins its plane, it cannot cut it. Vias in fragile cells pay
via_proximity_cost x the cell cost through the Rust via branch (the C6
coupling), which is exactly right: a via is a permanent hole in the plane.

Dynamic refresh (#466, default ON): the batch keeps each pour's rasterized
fill as live state; every committed net (and every rip/restore) carves its
foreign copper out of the affected pour windows and re-erodes ONLY those
windows, so necks CREATED by in-run copper become expensive for every later
net -- the cumulative-erosion blindness of static v1 (dozens of nets each
taking the once-cheap crossing under a BGA until the pour is confetti).
Incremental by construction: no mid-run KiCad refill, no full-board
recompute; a refresh touches a (route bbox + ramp width) window per
overlapped pour and costs ~ms. KICAD_PLANE_FRAGILITY_DYNAMIC=0 restores the
compute-once static field.

DEFAULT ON at 2.0 mm-equivalent (2026-08-01, Andy): with plane drops (#424
D2) and a planes-first chain this measured the winning composition on
ottercast (4 vs 5 conn issues, GND+power fully connected, +3V3 pour a
single intact island, GND weld segments 3075 -> 1063, 63/70 balls served
by the pour alone). Inert on boards with no zones (signals-then-planes
chains feel it only after the pour exists). Corpus A/B pending -- revert
per-run with KICAD_PLANE_FRAGILITY_COST=0.

Knobs via environment (no CLI flags; both fronts inherit the default
through batch_route, so CLI/GUI parity needs no wiring):
  KICAD_PLANE_FRAGILITY_COST   mm-equivalent per-cell cost at a zone
                               boundary cell (default 2.0; 0 = off)
  KICAD_PLANE_FRAGILITY_WIDTH  half-width in mm at which the ramp reaches
                               zero (default 2.0: cells deeper than this
                               into the pour cost nothing)

GUI caveat: a live pcbnew board has no source file, so the field falls
back to the drawn OUTLINE there (near-inert for full-board pours) -- a
known CLI/GUI fidelity gap of the same class as the other
source_path-gated exact-fill features.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Tuple

import numpy as np

from kicad_parser import PCBData
from routing_config import GridCoord, GridRouteConfig

def fragility_cache_key(net_id) -> tuple:
    """track_proximity_cache key of one pour net's fragility rows.

    One key per pour NET rather than one for every pour, so a builder can
    leave the routed net's OWN pours out: a plane net routed in the step (the
    #562 route step takes them, and the finalize's joins and reconnects do
    too) used to pay fragility on its own pour's necks, where it belongs, and
    its vias 10x that."""
    return ('frag', net_id)


def without_own_fragility(cache, net_ids):
    """`cache` without the fragility rows of `net_ids`' own pours -- the
    same dict when there are none, so the merge memo keeps its key."""
    own = {k for k in (fragility_cache_key(n) for n in net_ids)
           if cache.get(k) is not None and len(cache[k]) > 0}
    if not own:
        return cache
    return {k: v for k, v in cache.items() if k not in own}


try:
    from grid_router import dedup_max_lxyc_rs as _rust_dedup_max_lxyc
except Exception:
    _rust_dedup_max_lxyc = None


def _dedup_max(out: np.ndarray) -> np.ndarray:
    """Rows of `out` reduced to one per (layer, gx, gy) cell, keeping the
    largest cost: overlapping same-layer pours of one net emit the shared
    cells once per zone, and a consumer that sums rows would double-charge
    them."""
    # Sort order is (layer, gx, gy, cost, original index). Packing the four
    # columns into one offset int64 key lets a single stable (radix) argsort
    # produce the identical permutation a 4-key lexsort does, at a fraction
    # of the cost; the lexsort fallback covers a grid so large the packing
    # would overflow.
    if _rust_dedup_max_lxyc is not None and out.ndim == 2 and out.shape[1] == 4:
        return _rust_dedup_max_lxyc(np.ascontiguousarray(out, dtype=np.int32))
    o64 = out.astype(np.int64)
    mins = o64.min(axis=0)
    spans = o64.max(axis=0) - mins + 1
    if int(spans[0]) * int(spans[1]) * int(spans[2]) * int(spans[3]) < (1 << 62):
        cell_key = ((o64[:, 0] - mins[0]) * spans[1]
                    + (o64[:, 1] - mins[1])) * spans[2] + (o64[:, 2] - mins[2])
        order = np.argsort(cell_key * spans[3] + (o64[:, 3] - mins[3]),
                           kind='stable')
        out = out[order]
        same = np.diff(cell_key[order]) == 0
    else:
        order = np.lexsort((out[:, 3], out[:, 2], out[:, 1], out[:, 0]))
        out = out[order]
        same = ((np.diff(out[:, 0]) == 0) & (np.diff(out[:, 1]) == 0)
                & (np.diff(out[:, 2]) == 0))
    keep = np.ones(len(out), dtype=bool)
    keep[:-1][same] = False   # the sort put the max cost last per cell
    return out[keep]


try:
    from grid_router import ProximityField as _PF_ProximityField
except Exception:
    _PF_ProximityField = None


class _LazyFragilityRows:
    """Immutable view over a Rust `ProximityField` for one pour net's plane
    fragility costs (Wave 34B).

    - `obstacle_costs.merge_track_proximity_costs` consumes `_field` directly
      in Rust with ZERO `(N, 4)` numpy allocation, ZERO `np.vstack`, and ZERO
      `zlib.crc32`.
    - Any array consumer (`np.vstack`, indexing, `.tolist()`, tests, SUM mode)
      materializes the exact deterministic read-only `(N, 4)` int32 array
      lazily on first access via `_field.to_array()`.
    """
    __slots__ = ('_field', '_version_key', '_arr_cache', '_len_cache')

    def __init__(self, field, version_key):
        self._field = field
        self._version_key = version_key
        self._arr_cache = None
        self._len_cache = None

    def as_array(self) -> np.ndarray:
        arr = self._arr_cache
        if arr is None:
            arr = self._field.to_array()
            arr.flags.writeable = False
            self._arr_cache = arr
        return arr

    def __len__(self) -> int:
        n = self._len_cache
        if n is None:
            n = int(self._field.len())
            self._len_cache = n
        return n

    def __array__(self, dtype=None, copy=None):
        arr = self.as_array()
        out = arr if dtype is None else np.asarray(arr, dtype=dtype)
        if copy:
            return out.copy()
        return out

    def __getitem__(self, item):
        return self.as_array()[item]

    def __iter__(self):
        return iter(self.as_array())

    @property
    def shape(self):
        return (len(self), 4)

    @property
    def dtype(self):
        return np.dtype(np.int32)

    @property
    def ndim(self):
        return 2

    @property
    def size(self):
        return len(self) * 4

    @property
    def nbytes(self):
        return len(self) * 16

    @property
    def flags(self):
        return self.as_array().flags

    def tolist(self):
        return self.as_array().tolist()

    def copy(self):
        return self.as_array().copy()


def _publish_by_net(cache, rows_by_net, published=(), dirty_nets=None):
    """Write each pour net's deduped rows under its own key, and drop the
    keys in `published` that this publish no longer carries. Returns the
    keys written. When `dirty_nets` is provided, only recompute `_dedup_max`
    for nets in `dirty_nets` (or missing from `cache`)."""
    keys = set()
    for net_id, rows in rows_by_net.items():
        if rows:
            key = fragility_cache_key(net_id)
            if dirty_nets is None or net_id in dirty_nets or key not in cache:
                arr = _dedup_max(np.vstack(rows))
                arr.flags.writeable = False
                cache[key] = arr
            keys.add(key)
    for key in set(published) - keys:
        cache.pop(key, None)
    return keys


def fragility_cost_mm() -> float:
    try:
        return float(os.environ.get('KICAD_PLANE_FRAGILITY_COST', '2.0') or 0)
    except ValueError:
        return 2.0


_LAYER_SCALE_CACHE = None


def fragility_layer_scale(layer: str, net_name: str = None) -> float:
    """Per-zone-per-layer fragility multiplier (#658 pour-from-birth):
    KICAD_PLANE_FRAGILITY_LAYERS='GND@F.Cu=0,B.Cu=0.3' -- entries are
    either 'NET@LAYER=v' (that net's pours on that layer) or 'LAYER=v'
    (every pour on the layer); most specific wins, unlisted = 1.0.
    Scale 0 = a pour signals may carve FREELY (fill reflows around
    routes, crossing costs nothing); sacred planes keep full price.
    Parsed once per process."""
    global _LAYER_SCALE_CACHE
    if _LAYER_SCALE_CACHE is None:
        m = {}
        raw = os.environ.get('KICAD_PLANE_FRAGILITY_LAYERS', '')
        for part in raw.split(','):
            if '=' in part:
                k, _, v = part.partition('=')
                try:
                    m[k.strip()] = max(0.0, float(v))
                except ValueError:
                    pass
        _LAYER_SCALE_CACHE = m
    if net_name is not None:
        hit = _LAYER_SCALE_CACHE.get(f"{net_name}@{layer}")
        if hit is not None:
            return hit
    return _LAYER_SCALE_CACHE.get(layer, 1.0)


def _rasterize_polygon(poly, coord, gx0, gy0, W, H) -> np.ndarray:
    """Boolean (H, W) fill mask of a polygon via even-odd crossing test,
    vectorized one scanline row at a time (grid rows are few thousand)."""
    xs = np.array([p[0] for p in poly])
    ys = np.array([p[1] for p in poly])
    mask = np.zeros((H, W), dtype=bool)
    col_x = np.array([coord.to_float(gx0 + i, 0)[0] for i in range(W)])
    x1s, y1s = xs, ys
    x2s, y2s = np.roll(xs, -1), np.roll(ys, -1)
    for j in range(H):
        y = coord.to_float(0, gy0 + j)[1]
        # edges straddling this scanline
        straddle = (y1s <= y) != (y2s <= y)
        if not straddle.any():
            continue
        xi = x1s[straddle] + (y - y1s[straddle]) / (y2s[straddle] - y1s[straddle]) \
            * (x2s[straddle] - x1s[straddle])
        # parity of crossings to the left of each column x
        mask[j] = (col_x[None, :] > xi[:, None]).sum(axis=0) % 2 == 1
    return mask


try:
    from grid_router import (
        carve_fragility_window_rs as _carve_fragility_window_rs,
        erode_depth_rs as _erode_depth_rs,
    )
except ImportError:
    _carve_fragility_window_rs = None
    _erode_depth_rs = None


def _erode_depth(mask: np.ndarray, depth: int) -> np.ndarray:
    """Capped 4-neighbour erosion distance (int16): 0 outside fill, d = steps
    to the boundary, capped at `depth`. Pure numpy slicing, no scipy."""
    if (_erode_depth_rs is not None
            and isinstance(mask, np.ndarray)
            and mask.ndim == 2
            and mask.dtype == np.bool_):
        try:
            return _erode_depth_rs(mask, int(depth))
        except (ValueError, TypeError, OverflowError):
            pass
    dist = np.zeros(mask.shape, dtype=np.int16)
    cur = mask.copy()
    for d in range(1, depth + 1):
        inner = cur.copy()
        inner[1:, :] &= cur[:-1, :]
        inner[:-1, :] &= cur[1:, :]
        inner[:, 1:] &= cur[:, :-1]
        inner[:, :-1] &= cur[:, 1:]
        band = cur & ~inner
        dist[band] = d
        cur = inner
        if not cur.any():
            break
    # Cells DEEPER than the ramp keep dist = 0 and are therefore NOT emitted
    # (`emitted = mask & (dist > 0)`), i.e. the pour interior is free -- the
    # field prices only the fragile EDGE band. Do not "complete" this with
    # `dist[cur] = depth`: that emits the whole interior at
    # frag = 1/depth, which at the 2.0mm default and a 0.1mm grid is
    # 0.05 * 20000 = 1000 units/cell -- exactly 1.00x a normal move, so
    # crossing any wide pour would cost DOUBLE. It also silently made
    # KICAD_PLANE_FRAGILITY_DYNAMIC=0 stop being a true revert, since the
    # static path shares this helper (measured: identical to the pre-#466
    # static implementation, which had no such branch).
    return dist


class _PourState:
    """Live raster of one filled pour island (dynamic mode)."""
    __slots__ = ('li', 'layer', 'net_id', 'net_name', 'gx0', 'gy0', 'W', 'H',
                 'orig', 'mask', 'dist', 'rows')

    def __init__(self, li, layer, net_id, gx0, gy0, mask, dist, rows,
                 net_name=None):
        self.li, self.layer, self.net_id = li, layer, net_id
        self.net_name = net_name
        self.gx0, self.gy0 = gx0, gy0
        self.H, self.W = mask.shape
        self.orig = mask            # fill as of batch start (never mutated)
        self.mask = mask.copy()     # fill minus in-run foreign copper
        self.dist = dist
        self.rows = rows


class FragilityField:
    """Dynamic plane-fragility field (#466). Holds every pour's raster and
    republishes the cost rows after each copper change, re-eroding only the
    dirty window (route bbox + ramp depth), never the whole board."""

    _disc_cache: Dict[int, np.ndarray] = {}

    def __init__(self, states, coord, depth, cell_cost, carve_r_mm, cache,
                 num_layers: int = None, static_rows_by_net: Dict[int, np.ndarray] = None):
        self.states = states
        self.coord = coord
        self.depth = depth
        self.cell_cost = cell_cost
        self.carve_r_mm = carve_r_mm    # copper-to-pour clearance for carving
        self.cache = cache
        self.refreshes = 0
        self.refresh_s = 0.0
        self._static_rows_by_net = {}
        self._static_fields_by_net = {}
        if static_rows_by_net:
            for _snid, _sarr in static_rows_by_net.items():
                if _sarr is not None and len(_sarr) > 0:
                    _ca = np.ascontiguousarray(_sarr, dtype=np.int32)
                    _ca.flags.writeable = False
                    self._static_rows_by_net[_snid] = _ca
        self._published = (
            {fragility_cache_key(st.net_id) for st in states}
            | {fragility_cache_key(nid) for nid in self._static_rows_by_net}
        )
        max_li = max((int(st.li) for st in states), default=-1)
        for _sarr in self._static_rows_by_net.values():
            if len(_sarr):
                max_li = max(max_li, int(_sarr[:, 0].max()))
        self._num_layers = max(int(num_layers) if num_layers is not None else 0, max_li + 1)
        self._use_rust_fields = (
            _PF_ProximityField is not None
            and hasattr(_PF_ProximityField, 'set_fragility_window')
            and self._num_layers > 0
            and 0 < int(depth) <= 0x7FFF_FFFF
            and all(
                -0x7000_0000 <= int(st.gx0) <= 0x7000_0000
                and -0x7000_0000 <= int(st.gy0) <= 0x7000_0000
                and st.mask.dtype == np.bool_
                and st.dist.dtype == np.int16
                for st in states
            )
        )
        self._field_ver = 0
        self._state_fields = None
        if self._use_rust_fields and (states or self._static_rows_by_net):
            self._init_rust_fields()
        elif states or self._static_rows_by_net:
            self.publish()

    def _init_rust_fields(self):
        self._state_fields = {}
        for st in self.states:
            f = _PF_ProximityField(self._num_layers)
            if st.rows is not None and len(st.rows) > 0:
                # M2/M7: seed directly from initial st.rows (bit-exact with static
                # _compute_cells_and_states and avoids rescanning full raster), then
                # drop st.rows so duplicate (N, 4) arrays are not retained.
                f.add_rows_batch(np.ascontiguousarray(st.rows, dtype=np.int32))
            else:
                _scale = fragility_layer_scale(st.layer, st.net_name)
                f.set_fragility_window(
                    st.mask, st.dist, int(st.li), int(st.gx0), int(st.gy0),
                    0, int(st.H), 0, int(st.W),
                    int(self.depth), float(self.cell_cost), float(_scale),
                )
            st.rows = None
            self._state_fields[id(st)] = f
        for _snid, _sarr in self._static_rows_by_net.items():
            sf = _PF_ProximityField(self._num_layers)
            sf.add_rows_batch(_sarr)
            if not sf.is_empty():
                self._static_fields_by_net[_snid] = sf
        self.publish()

    @classmethod
    def _disc(cls, r: int) -> np.ndarray:
        d = cls._disc_cache.get(r)
        if d is None:
            ax = np.arange(-r, r + 1)
            d = (ax[:, None] ** 2 + ax[None, :] ** 2) <= r * r
            cls._disc_cache[r] = d
        return d

    def _stamp_disc(self, m, j, i, r):
        """OR a False-disc of cell-radius r into bool window m at (j, i)."""
        H, W = m.shape
        j0, j1 = max(0, j - r), min(H, j + r + 1)
        i0, i1 = max(0, i - r), min(W, i + r + 1)
        if j0 >= j1 or i0 >= i1:
            return
        d = self._disc(r)
        m[j0:j1, i0:i1] &= ~d[j0 - (j - r):j1 - (j - r), i0 - (i - r):i1 - (i - r)]

    def _carve_window(self, st, pcb_data, wj0, wj1, wi0, wi1,
                      layer_segs=None, cand_vias=None):
        """Rebuild st.mask in the window from orig minus ALL foreign copper
        (segments on the pour's layer + via barrels) intersecting it.
        Idempotent: pre-existing copper is already a hole in orig."""
        step = self.coord.grid_step
        win = st.orig[wj0:wj1, wi0:wi1].copy()
        # window bounds in board mm (+ margin for the largest carve radius)
        wx0, wy0 = self.coord.to_float(st.gx0 + wi0, st.gy0 + wj0)
        wx1, wy1 = self.coord.to_float(st.gx0 + wi1, st.gy0 + wj1)
        marg = self.carve_r_mm + 1.0
        mx0, mx1 = wx0 - marg, wx1 + marg
        my0, my1 = wy0 - marg, wy1 + marg
        st_nid = st.net_id
        st_layer = st.layer
        gx_off = st.gx0 + wi0
        gy_off = st.gy0 + wj0
        segs_iter = pcb_data.segments if layer_segs is None else layer_segs
        vias_iter = pcb_data.vias if cand_vias is None else cand_vias
        if (_carve_fragility_window_rs is not None
                and type(self.coord).__name__ == 'GridCoord'
                and type(self.coord).__module__.endswith('routing_config')):
            try:
                st.mask[wj0:wj1, wi0:wi1] = _carve_fragility_window_rs(
                    st.orig[wj0:wj1, wi0:wi1],
                    segs_iter,
                    vias_iter,
                    int(st_nid),
                    None if layer_segs is not None else st_layer,
                    int(gx_off),
                    int(gy_off),
                    float(step),
                    float(self.carve_r_mm),
                    float(mx0),
                    float(mx1),
                    float(my0),
                    float(my1),
                )
                return
            except (ValueError, TypeError, AttributeError, OverflowError):
                pass
        for s in segs_iter:
            if s.net_id == st_nid or (layer_segs is None and s.layer != st_layer):
                continue
            sx0, sx1 = (s.start_x, s.end_x) if s.start_x <= s.end_x else (s.end_x, s.start_x)
            if sx1 < mx0 or sx0 > mx1:
                continue
            sy0, sy1 = (s.start_y, s.end_y) if s.start_y <= s.end_y else (s.end_y, s.start_y)
            if sy1 < my0 or sy0 > my1:
                continue
            r = max(1, int(round((s.width / 2.0 + self.carve_r_mm) / step)))
            dx = s.end_x - s.start_x
            dy = s.end_y - s.start_y
            n = max(1, int(math.hypot(dx, dy) / step))
            for t in range(n + 1):
                gi, gj = self.coord.to_grid(s.start_x + dx * t / n, s.start_y + dy * t / n)
                self._stamp_disc(win, gj - gy_off, gi - gx_off, r)
        for v in vias_iter:
            if v.net_id == st_nid:
                continue
            if not (mx0 <= v.x <= mx1 and my0 <= v.y <= my1):
                continue
            r = max(1, int(round((v.size / 2.0 + self.carve_r_mm) / step)))
            gi, gj = self.coord.to_grid(v.x, v.y)
            self._stamp_disc(win, gj - gy_off, gi - gx_off, r)
        st.mask[wj0:wj1, wi0:wi1] = win

    def _regen_rows(self, st):
        _scale = fragility_layer_scale(st.layer, st.net_name)
        try:
            from grid_router import fragility_rows_from_dist_rs as _fr_rs
        except ImportError:
            _fr_rs = None
        if _fr_rs is not None and st.dist.dtype == np.int16 and st.mask.dtype == np.bool_:
            rows = _fr_rs(
                st.mask, st.dist, int(st.li), int(st.gx0), int(st.gy0),
                int(self.depth), float(self.cell_cost), float(_scale),
            )
            st.rows = rows if len(rows) > 0 else None
            return
        emitted = st.mask & (st.dist > 0)
        if not emitted.any():
            st.rows = None
            return
        jj, ii = np.nonzero(emitted)
        frag = 1.0 - (st.dist[jj, ii].astype(np.float64) - 1) / self.depth
        costs = np.maximum(1, (frag * self.cell_cost
                                * _scale).astype(np.int32))
        st.rows = np.column_stack([
            np.full(len(jj), st.li, dtype=np.int32),
            (ii + st.gx0).astype(np.int32),
            (jj + st.gy0).astype(np.int32),
            costs,
        ])

    def refresh(self, pcb_data, segments, vias):
        """Copper changed (commit, rip, or restore): re-carve + re-erode the
        affected window of every overlapped pour and republish the rows."""
        import time as _time
        t0 = _time.perf_counter()
        # dirty bbox per layer-index from the changed copper (vias hit all)
        boxes: Dict[int, list] = {}
        allv = []
        for s in (segments or ()):
            li = None
            for st in self.states:
                if st.layer == s.layer:
                    li = st.li
                    break
            if li is None:
                continue
            b = boxes.setdefault(li, [np.inf, np.inf, -np.inf, -np.inf])
            b[0] = min(b[0], s.start_x, s.end_x); b[1] = min(b[1], s.start_y, s.end_y)
            b[2] = max(b[2], s.start_x, s.end_x); b[3] = max(b[3], s.start_y, s.end_y)
        for v in (vias or ()):
            allv.append((v.x, v.y))
        if not boxes and not allv:
            return
        pad_mm = self.carve_r_mm + self.depth * self.coord.grid_step
        # Pre-compute overlapping (st, wi0, wi1, wj0, wj1, ci0, ci1, cj0, cj1)
        # so we index segments by layer and pre-filter vias ONCE per refresh.
        targets = []
        needed_layers = set()
        ux0, uy0, ux1, uy1 = np.inf, np.inf, -np.inf, -np.inf
        for st in self.states:
            bb = [np.inf, np.inf, -np.inf, -np.inf]
            if st.li in boxes:
                b = boxes[st.li]
                bb = [min(bb[0], b[0]), min(bb[1], b[1]),
                      max(bb[2], b[2]), max(bb[3], b[3])]
            for (vx, vy) in allv:
                bb = [min(bb[0], vx), min(bb[1], vy),
                      max(bb[2], vx), max(bb[3], vy)]
            if bb[0] is np.inf or bb[0] == np.inf:
                continue
            gi0, gj0 = self.coord.to_grid(bb[0] - pad_mm, bb[1] - pad_mm)
            gi1, gj1 = self.coord.to_grid(bb[2] + pad_mm, bb[3] + pad_mm)
            wi0 = max(0, gi0 - st.gx0); wi1 = min(st.W, gi1 - st.gx0 + 1)
            wj0 = max(0, gj0 - st.gy0); wj1 = min(st.H, gj1 - st.gy0 + 1)
            if wi0 >= wi1 or wj0 >= wj1:
                continue
            ci0 = max(0, wi0 - self.depth); ci1 = min(st.W, wi1 + self.depth)
            cj0 = max(0, wj0 - self.depth); cj1 = min(st.H, wj1 + self.depth)
            targets.append((st, wi0, wi1, wj0, wj1, ci0, ci1, cj0, cj1))
            needed_layers.add(st.layer)
            wx0, wy0 = self.coord.to_float(st.gx0 + ci0, st.gy0 + cj0)
            wx1, wy1 = self.coord.to_float(st.gx0 + ci1, st.gy0 + cj1)
            if wx0 < ux0: ux0 = wx0
            if wy0 < uy0: uy0 = wy0
            if wx1 > ux1: ux1 = wx1
            if wy1 > uy1: uy1 = wy1
        dirty_nets = set()
        dirty_net_layers = set()
        if targets:
            marg = self.carve_r_mm + 1.0
            umx0, umx1 = ux0 - marg, ux1 + marg
            umy0, umy1 = uy0 - marg, uy1 + marg
            segs_by_layer: Dict[str, list] = {ly: [] for ly in needed_layers}
            for s in pcb_data.segments:
                bucket = segs_by_layer.get(s.layer)
                if bucket is None:
                    continue
                sx0, sx1 = (s.start_x, s.end_x) if s.start_x <= s.end_x else (s.end_x, s.start_x)
                if sx1 < umx0 or sx0 > umx1:
                    continue
                sy0, sy1 = (s.start_y, s.end_y) if s.start_y <= s.end_y else (s.end_y, s.start_y)
                if sy1 < umy0 or sy0 > umy1:
                    continue
                bucket.append(s)
            cand_vias = [v for v in pcb_data.vias
                         if umx0 <= v.x <= umx1 and umy0 <= v.y <= umy1]
            # Drop old published proxy refs for dirty nets before mutating so
            # Arc::make_mut updates in-place whenever no external snapshot pins
            # the Arc. Save popped entries so any exception restores them (M1).
            popped_cache = {}
            if self._use_rust_fields and self._state_fields is not None:
                for st, *_ in targets:
                    ck = fragility_cache_key(st.net_id)
                    if ck in self.cache and ck not in popped_cache:
                        popped_cache[ck] = self.cache.pop(ck)
            try:
                for st, wi0, wi1, wj0, wj1, ci0, ci1, cj0, cj1 in targets:
                    self._carve_window(st, pcb_data, cj0, cj1, ci0, ci1,
                                       layer_segs=segs_by_layer[st.layer],
                                       cand_vias=cand_vias)
                    dist = _erode_depth(st.mask[cj0:cj1, ci0:ci1], self.depth)
                    st.dist[wj0:wj1, wi0:wi1] = dist[wj0 - cj0:wj1 - cj0,
                                                     wi0 - ci0:wi1 - ci0]
                    if self._use_rust_fields and self._state_fields is not None:
                        f = self._state_fields.get(id(st))
                        if f is not None and st.mask.dtype == np.bool_ and st.dist.dtype == np.int16:
                            _scale = fragility_layer_scale(st.layer, st.net_name)
                            # Cover [cj0:cj1, ci0:ci1] (the full region where st.mask
                            # or st.dist may have changed) for exact parity with _regen_rows.
                            f.set_fragility_window(
                                st.mask, st.dist, int(st.li), int(st.gx0), int(st.gy0),
                                int(cj0), int(cj1), int(ci0), int(ci1),
                                int(self.depth), float(self.cell_cost), float(_scale),
                            )
                            st.rows = None
                        else:
                            # L3: keep _state_fields consistent if a state falls back
                            self._regen_rows(st)
                            nf = _PF_ProximityField(self._num_layers)
                            if st.rows is not None and len(st.rows) > 0:
                                nf.add_rows_batch(np.ascontiguousarray(st.rows, dtype=np.int32))
                            self._state_fields[id(st)] = nf
                            st.rows = None
                    else:
                        self._regen_rows(st)
                    dirty_nets.add(st.net_id)
                    dirty_net_layers.add((st.net_id, st.layer))
                if dirty_nets:
                    self.publish(dirty_nets=dirty_nets, dirty_net_layers=dirty_net_layers)
                    self.refreshes += 1
            except Exception:
                for ck, prev_val in popped_cache.items():
                    if ck not in self.cache:
                        self.cache[ck] = prev_val
                raise
        self.refresh_s += _time.perf_counter() - t0

    def publish(self, dirty_nets=None, dirty_net_layers=None):
        if self._use_rust_fields and self._state_fields is not None:
            by_net_fields: Dict[int, list] = {}
            for st in self.states:
                f = self._state_fields.get(id(st))
                if f is not None and not f.is_empty():
                    by_net_fields.setdefault(st.net_id, []).append(f)
            for _snid, _sf in self._static_fields_by_net.items():
                by_net_fields.setdefault(_snid, []).append(_sf)
            keys = set()
            for nid, flist in by_net_fields.items():
                key = fragility_cache_key(nid)
                if dirty_nets is None or nid in dirty_nets or key not in self.cache:
                    self._field_ver += 1
                    if len(flist) == 1:
                        nf = flist[0].clone_field()
                    else:
                        nf = _PF_ProximityField(self._num_layers)
                        for f in flist:
                            nf.merge_from(f)
                    self.cache[key] = _LazyFragilityRows(
                        nf, (getattr(nf, 'state_token', None), nid, self._field_ver)
                    )
                keys.add(key)
            for key in set(self._published) - keys:
                self.cache.pop(key, None)
            self._published = keys
            return
        layer_cache = getattr(self, '_layer_dedup_cache', None)
        if layer_cache is None:
            layer_cache = self._layer_dedup_cache = {}
        by_net_layer: Dict[tuple, list] = {}
        for st in self.states:
            if st.rows is not None:
                by_net_layer.setdefault((st.net_id, st.layer), []).append(st.rows)
        for lk in list(layer_cache.keys()):
            if lk not in by_net_layer:
                layer_cache.pop(lk, None)
        by_net_parts: Dict[int, list] = {}
        for (nid, lyr), rlist in by_net_layer.items():
            if (dirty_net_layers is None or (nid, lyr) in dirty_net_layers
                    or (nid, lyr) not in layer_cache):
                if len(rlist) == 1:
                    layer_cache[(nid, lyr)] = rlist[0]
                else:
                    layer_cache[(nid, lyr)] = _dedup_max(np.vstack(rlist))
            by_net_parts.setdefault(nid, []).append(layer_cache[(nid, lyr)])
        for _snid, _sarr in self._static_rows_by_net.items():
            by_net_parts.setdefault(_snid, []).append(_sarr)
        keys = set()
        for nid, parts in by_net_parts.items():
            key = fragility_cache_key(nid)
            if dirty_nets is None or nid in dirty_nets or key not in self.cache:
                arr = parts[0] if len(parts) == 1 else _dedup_max(np.vstack(parts))
                if arr.flags.writeable:
                    arr = arr.copy()
                    arr.flags.writeable = False
                self.cache[key] = arr
            keys.add(key)
        for key in set(self._published) - keys:
            self.cache.pop(key, None)
        self._published = keys


def carve_in_memory_copper(config, pcb_data) -> None:
    """Carve ALL of pcb_data's copper out of a just-registered dynamic field.

    The field is rasterized from a fill of the board FILE (or the live board
    as filled when the GUI started routing), so a batch handed an in-memory
    PCBData -- a reconcile lap or plane-finalize sub-run (GUI and CLI), the
    GUI's own runs -- would price pour necks as they were before this run's
    copper landed. One full refresh brings it to the copper as it is;
    idempotent for copper the fill already has."""
    fragility_on_copper_change(config, pcb_data, pcb_data.segments,
                               pcb_data.vias)


def fragility_on_copper_change(config, pcb_data, segments, vias) -> None:
    """Hook for commit/rip/restore sites: incremental #466 refresh. No-op
    (one getattr) unless the dynamic field is active on this batch."""
    fld = getattr(config, '_fragility_field', None)
    if fld is None or (not segments and not vias):
        return
    try:
        fld.refresh(pcb_data, segments, vias)
    except Exception as e:  # soft cost only -- never kill a route over it
        print(f"Plane fragility: dynamic refresh failed ({e}); "
              f"field frozen at last state")
        config._fragility_field = None


#: The geometry sources `compute_plane_fragility_cells_ex` can report, in
#: fidelity order. Exactly one of them -- `zone_outlines` -- is the one the
#: module docstring calls "near-useless" for a full-board pour, and the record
#: says WHY it was reached, because the why decides whether the answer is a
#: fact about the board (no pcbnew, the refill failed, the pour is empty) or
#: about THIS MACHINE (the refill timed out).
GEOMETRY_SOURCES = ('live_board', 'live_board_in_process', 'kicad_refill',
                    'zone_outlines', 'none')


def _geometry(source: str, islands: int = 0, refill_status=None,
              why: str = '', machine_dependent: bool = False) -> dict:
    """The record `register_plane_fragility` publishes (#831): which copper
    the field was rasterized from, and why.

    `machine_dependent` is True when a FASTER machine would have produced a
    different `source` -- the exact-fill timeout is the one such cause on the
    CLI path, and the GUI's UI-thread save timeout is its twin. Every other
    fallback reason is a property of the board or the install and would
    repeat on any machine. A downstream grader reading the JSON summary can
    then tell "this board was priced on outlines because it HAS no fill" from
    "because pcbnew did not finish in 300 s here", which the printed notice
    alone could not carry past the log.
    """
    assert source in GEOMETRY_SOURCES, source
    return {'source': source, 'islands': int(islands),
            'refill_status': refill_status, 'why': why,
            'machine_dependent': bool(machine_dependent)}


def compute_plane_fragility_cells(pcb_data: PCBData,
                                  config: GridRouteConfig) -> np.ndarray:
    """(N, 4) [layer, gx, gy, cost] rows for every filled-zone cell within
    the fragility half-width of its zone's boundary. Empty when disabled or
    the board has no filled zones on routing layers."""
    return compute_plane_fragility_cells_ex(pcb_data, config)[0]


def compute_plane_fragility_cells_ex(pcb_data: PCBData,
                                     config: GridRouteConfig):
    """(cells, geometry): the rows of `compute_plane_fragility_cells` plus the
    `_geometry` record saying which copper they were rasterized from."""
    cells, _states, geometry, _by_net = _compute_cells_and_states(
        pcb_data, config, want_states=False)
    return cells, geometry


def _compute_cells_and_states(pcb_data: PCBData, config: GridRouteConfig,
                              want_states: bool):
    cost_mm = fragility_cost_mm()
    if cost_mm <= 0:
        return (np.empty((0, 4), dtype=np.int32), [],
                _geometry('none', why='KICAD_PLANE_FRAGILITY_COST=0'), {})
    if not pcb_data.zones:
        return (np.empty((0, 4), dtype=np.int32), [],
                _geometry('none', why='the board has no zones'), {})
    try:
        width_mm = float(os.environ.get('KICAD_PLANE_FRAGILITY_WIDTH', '2.0') or 2.0)
    except ValueError:
        width_mm = 2.0

    coord = GridCoord(config.grid_step)
    layer_index = {l: i for i, l in enumerate(config.layers)}
    depth = max(1, int(round(width_mm / config.grid_step)))
    rows = []

    # Exact fill polygons (KiCad truth): the GUI's live-board provider first
    # (#424: an in-process ZONE_FILLER refill of the board object itself --
    # no save, no staleness), then a refill of the source file (CLI), then
    # the drawn zone outlines as the last resort. Each entry: (layer, poly).
    name_to_id = {n.name: n.net_id for n in pcb_data.nets.values()}
    polys = []
    geometry = None
    provider = getattr(pcb_data, 'exact_fill_provider', None)
    if provider is not None:
        try:
            fills = provider()
            polys = [(name_to_id.get(_net, -1), layer, poly)
                     for (_net, layer), pp in fills.items() for poly in pp]
            if polys:
                # #831: the GUI provider (`kicad_parser._live_fill`) returns
                # an IN-PROCESS fill -- live copper, clearances as of board
                # load -- when its staged refill did not yield one, and said
                # so only on the console. Read its own account of which fill
                # this was; a provider that keeps no account is reported as
                # the live board with no claim about how it was filled.
                _ls = getattr(provider, 'last_status', None) or {}
                geometry = _geometry(
                    _ls.get('source', 'live_board'), len(polys),
                    refill_status=_ls.get('refill_status'),
                    why=_ls.get('why', ''),
                    machine_dependent=_ls.get('machine_dependent', False))
                print(f"Plane fragility: exact-fill geometry "
                      f"({len(polys)} filled island(s) from the LIVE board"
                      f"{'; ' + geometry['why'] if geometry['why'] else ''})")
        except Exception as e:
            print(f"Plane fragility: live-board fill unavailable ({e}); "
                  f"trying the source file")
            polys = []
    src = getattr(pcb_data, 'source_path', None)
    if not polys and src and os.path.isfile(src):
        try:
            from kicad_exact_fill import refill_islands_ex
            fills, _st = refill_islands_ex(src)
            geometry = _geometry('zone_outlines', refill_status=_st.reason,
                                 why=_st.why(),
                                 machine_dependent=_st.is_timeout)
            if fills is None:
                # None is refill_islands' DOCUMENTED "unavailable" return, not
                # an error. Calling .items() on it raised an AttributeError
                # that this except reported as a mystery "'NoneType' object
                # has no attribute 'items'" (#647) -- which read like a quirk
                # of one board while it was really a whole-platform capability
                # gap (no Windows install was ever found), on every invocation.
                #
                # #713 item 4: the reason now comes from the refill itself
                # rather than being re-derived here. The old form re-probed
                # for a pcbnew interpreter and, on every other cause, printed
                # a bare refill-failed line -- so a 300 s TIMEOUT, the
                # one arm that depends on how fast this machine is, was
                # reported as a fact about the board. That sends the reader to
                # the wrong repair, and it is the whole of the item.
                print(f"Plane fragility: exact fill unavailable ({_st.why()}); "
                      f"using zone outlines")
                if _st.reason in ('refill_failed', 'timeout', 'error', 'memoised_failure'):
                    print(f"WARNING: exact-fill fallback to zone outlines "
                          f"(stage=plane_fragility, reason={_st.reason}); "
                          f"obstacle geometry may differ from exact KiCad fill "
                          f"(pass --strict-exact-fill to abort instead)")
                    from kicad_exact_fill import record_exact_fill_fallback as _rec_ef_fb
                    _rec_ef_fb('plane_fragility', _st)
                fills = {}
            elif not fills:
                # The refill RAN and poured nothing. Distinct from every
                # unavailability above -- it is an answer about the board --
                # and it was previously the one path that printed nothing at
                # all before silently substituting outlines below.
                print(f"Plane fragility: {_st.why()}; using zone outlines")
            polys = [(name_to_id.get(_net, -1), layer, poly)
                     for (_net, layer), pp in fills.items() for poly in pp]
            if polys:
                geometry = _geometry('kicad_refill', len(polys),
                                     refill_status=_st.reason, why=_st.why())
                print(f"Plane fragility: exact-fill geometry "
                      f"({len(polys)} filled island(s) from KiCad refill)")
        except RuntimeError as e:
            if '--strict-exact-fill' in str(e):
                raise
            print(f"Plane fragility: exact refill unavailable ({e}); "
                  f"using zone outlines")
            polys = []
            geometry = _geometry('zone_outlines', refill_status='error',
                                 why=f'{type(e).__name__}: {e}')
        except Exception as e:
            print(f"Plane fragility: exact refill unavailable ({e}); "
                  f"using zone outlines")
            polys = []
            geometry = _geometry('zone_outlines', refill_status='error',
                                 why=f'{type(e).__name__}: {e}')
    if not polys:
        polys = [(z.net_id, z.layer, z.polygon) for z in pcb_data.zones]
        if geometry is None or geometry['source'] != 'zone_outlines':
            # No file to refill (a live GUI board whose provider gave nothing,
            # or an in-memory PCBData): a fact about the input, not the clock.
            geometry = _geometry(
                'zone_outlines',
                why=('no board file to refill'
                     if not (src and os.path.isfile(src))
                     else 'the exact fill produced no islands'))
        if geometry['machine_dependent']:
            # LOUD, and in the summary too (see register_plane_fragility):
            # a faster machine would have priced this board on its real fill.
            print(f"WARNING: plane fragility is priced on the drawn zone "
                  f"OUTLINES because {geometry['why']} -- this depends on "
                  f"machine speed, not on the board; a faster machine "
                  f"routes against the exact fill here (#831).")

    if os.environ.get('KICAD_FRAGILITY_DEBUG') == '1':
        # The field is a raster of the exact fill, so a GUI/CLI cell-count
        # difference is either the POLYGON or the GRID -- print both rather
        # than guessing which. (A 795-cell gap between the fronts on
        # splitflap_driver cost a long bisect that static file comparison
        # could not settle: every saved board agreed, only the live one did
        # not.)
        def _a(p):
            s = 0.0
            for i in range(len(p)):
                x1, y1 = p[i]
                x2, y2 = p[(i + 1) % len(p)]
                s += x1 * y2 - x2 * y1
            return abs(s) / 2.0
        print(f"  [frag-debug] grid_step={config.grid_step} depth={depth} "
              f"layers={config.layers} polys={len(polys)}")
        for _n, _l, _p in polys[:4]:
            xs = [q[0] for q in _p]
            ys = [q[1] for q in _p]
            print(f"  [frag-debug]   net={_n} layer={_l} verts={len(_p)} "
                  f"area={_a(_p):.4f} bbox=({min(xs):.4f},{min(ys):.4f})-"
                  f"({max(xs):.4f},{max(ys):.4f})")

    states = []
    rows_by_net: Dict[int, list] = {}
    for znet, zlayer, zpoly in polys:
        li = layer_index.get(zlayer)
        if li is None or len(zpoly) < 3:
            continue
        xs = [p[0] for p in zpoly]
        ys = [p[1] for p in zpoly]
        gx0, gy0 = coord.to_grid(min(xs), min(ys))
        gx1, gy1 = coord.to_grid(max(xs), max(ys))
        W, H = int(gx1 - gx0 + 1), int(gy1 - gy0 + 1)
        if W <= 2 or H <= 2 or W * H > 40_000_000:
            continue  # degenerate or absurdly large raster
        mask = _rasterize_polygon(zpoly, coord, gx0, gy0, W, H)
        if not mask.any():
            continue
        # distance-to-boundary in grid steps by iterative 4-neighbour erosion,
        # capped at `depth` (cells deeper than the ramp are never emitted)
        dist = _erode_depth(mask, depth)
        _zname = getattr(pcb_data.nets.get(znet), 'name', None)
        _lscale = fragility_layer_scale(zlayer, _zname)
        if _lscale <= 0:
            continue  # freely-carvable pour: no fragility rows, no state
        cell_cost = config.cell_cost(cost_mm) * _lscale
        try:
            from grid_router import fragility_rows_from_dist_rs as _fr_rs
        except ImportError:
            _fr_rs = None
        if _fr_rs is not None and dist.dtype == np.int16 and mask.dtype == np.bool_:
            zone_rows = _fr_rs(
                mask, dist, int(li), int(gx0), int(gy0),
                int(depth), float(cell_cost),
            )
            if len(zone_rows) == 0:
                continue
        else:
            emitted = mask & (dist > 0)
            if not emitted.any():
                continue
            jj, ii = np.nonzero(emitted)
            frag = 1.0 - (dist[jj, ii].astype(np.float64) - 1) / depth  # 1 at edge -> ~0 deep
            costs = np.maximum(1, (frag * cell_cost).astype(np.int32))
            zone_rows = np.column_stack([
                np.full(len(jj), li, dtype=np.int32),
                (ii + gx0).astype(np.int32),
                (jj + gy0).astype(np.int32),
                costs,
            ])
        rows.append(zone_rows)
        rows_by_net.setdefault(znet, []).append(zone_rows)
        if want_states:
            states.append(_PourState(li, zlayer, znet, gx0, gy0,
                                     mask, dist, zone_rows,
                                     net_name=_zname))

    if not rows:
        return np.empty((0, 4), dtype=np.int32), [], geometry, {}
    # overlapping zones on one layer: keep the max cost per cell
    return _dedup_max(np.vstack(rows)), states, geometry, rows_by_net


def _load_zone_connection_maps(pcb_data) -> Tuple[Dict, Dict, Dict, Dict]:
    """Load KiCad `(zone_connect N)` metadata via `power_drop._pad_occ_map`."""
    fp_modes: Dict = {}
    pad_modes_occ: Dict = {}
    pad_modes_uuid: Dict = {}
    pad_occ: Dict = {}
    try:
        from power_drop import _zone_connection_metadata, _pad_occ_map
        _, fp_modes, pad_modes_occ, pad_modes_uuid = _zone_connection_metadata(pcb_data)
        if pad_modes_occ:
            pad_occ = _pad_occ_map(pcb_data)
    except Exception:
        pass
    return fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ


def _pad_effective_zone_mode(
    pad,
    zone_connect_pads: str,
    fp_modes: Dict,
    pad_modes_occ: Dict,
    pad_modes_uuid: Dict,
    pad_occ: Dict,
) -> str:
    """Resolve KiCad pad -> footprint -> zone `(connect_pads)` precedence.

    Matches `power_drop._pad_joins_zone`: `'thru_hole_only'` resolves to
    `'thermal'` for plated through-hole pads and `'solid'` for SMD pads.
    """
    p_uuid = getattr(pad, 'uuid', '') or ''
    occ_key = pad_occ.get(id(pad)) if pad_occ else None
    fp_key = occ_key[0] if occ_key else getattr(pad, 'component_ref', '')
    pad_zc = (
        getattr(pad, 'zone_connection', None)
        or (pad_modes_uuid.get(p_uuid) if p_uuid else None)
        or (pad_modes_occ.get(occ_key) if occ_key else None)
        or fp_modes.get(fp_key)
    )
    mode = pad_zc or zone_connect_pads or 'thermal'
    if mode == 'thru_hole_only':
        mode = 'thermal' if getattr(pad, 'pad_type', '') == 'thru_hole' else 'solid'
    return mode


def compute_thermal_spoke_guard_rows(
    pcb_data: PCBData,
    config: GridRouteConfig,
    cost_mm: float = None,
) -> Dict[int, np.ndarray]:
    """Build static per-pour-net thermal-spoke protection collars around plated
    through-hole pads belonging to thermal-relieved inner copper pours (Issue #30).

    Uses exact rotated pad-copper SDF (circle / oval / roundrect / rect), honors
    pad -> footprint -> zone connection overrides, clips collar cells to the zone
    polygon minus its cutout holes, and respects per-layer clearance rules.
    Own-net copper is automatically exempted via `without_own_fragility`.
    Controlled by `KICAD_THERMAL_SPOKE_GUARD` (default '1') and
    `KICAD_THERMAL_SPOKE_GUARD_PEAK` (default '1.0')."""
    if os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') == '0':
        return {}
    if cost_mm is None:
        cost_mm = fragility_cost_mm()
    if cost_mm <= 0:
        return {}
    try:
        peak_mult = float(os.environ.get('KICAD_THERMAL_SPOKE_GUARD_PEAK', '1.0') or 1.0)
    except ValueError:
        peak_mult = 1.0
    if peak_mult <= 0.0:
        return {}

    from kicad_parser import pad_is_plated_through, pour_zones
    from obstacle_map import point_in_polygon
    try:
        from grid_router import points_in_polygon_mask_rs as _pip_mask_rs
    except ImportError:
        _pip_mask_rs = None

    pours = pour_zones(getattr(pcb_data, 'zones', None))
    if not pours:
        return {}
    layers = list(getattr(config, 'layers', None) or ())
    layer_idx = {l: i for i, l in enumerate(layers)}
    inner_layers = {l for l in layers if l not in ('F.Cu', 'B.Cu')}
    if not inner_layers:
        return {}

    coord = GridCoord(config.grid_step)
    step = float(config.grid_step)
    if step <= 0:
        return {}

    # Optional pad/footprint `(zone_connect N)` metadata (from power_drop, cached on pcb_data)
    fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = _load_zone_connection_maps(pcb_data)

    def _mask_in_poly(xs_arr, ys_arr, poly_pts):
        if _pip_mask_rs is not None:
            try:
                pts_a = np.ascontiguousarray(np.column_stack([xs_arr, ys_arr]), dtype=np.float64)
                poly_a = np.ascontiguousarray(poly_pts, dtype=np.float64)
                return np.asarray(_pip_mask_rs(pts_a, poly_a), dtype=bool)
            except Exception:
                pass
        return np.array([point_in_polygon(float(x), float(y), poly_pts)
                         for x, y in zip(xs_arr, ys_arr)], dtype=bool)

    by_net_chunks: Dict[int, list] = {}
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    nets_map = getattr(pcb_data, 'nets', None) or {}

    for z in pours:
        zlayer = getattr(z, 'layer', None)
        if zlayer not in inner_layers or zlayer not in layer_idx:
            continue
        z_cp = getattr(z, 'connect_pads', 'thermal') or 'thermal'
        znet = getattr(z, 'net_id', None)
        if znet is None or znet <= 0:
            continue
        poly = getattr(z, 'polygon', None)
        if not poly or len(poly) < 3:
            continue
        zname = getattr(nets_map.get(znet), 'name', None)
        lscale = fragility_layer_scale(zlayer, zname)
        if lscale <= 0:
            continue
        pads = pads_by_net.get(znet)
        if not pads:
            continue
        xs = [p[0] for p in poly]
        ys = [p[1] for p in poly]
        px0, px1 = min(xs), max(xs)
        py0, py1 = min(ys), max(ys)
        holes = getattr(z, 'holes', None) or ()
        li = layer_idx[zlayer]
        t_gap = float(z.thermal_gap) if getattr(z, 'thermal_gap', None) is not None else 0.50
        z_clr = float(z.clearance) if getattr(z, 'clearance', None) is not None else float(config.clearance)
        lay_clr = (
            float(config.layer_clearance(zlayer, config.clearance))
            if hasattr(config, 'layer_clearance') else float(config.clearance)
        )
        clr_eff = max(z_clr, lay_clr, float(config.clearance))
        peak_cost = config.cell_cost(cost_mm) * lscale * peak_mult
        if peak_cost < 1.0:
            continue
        collar_outer = t_gap + clr_eff + float(config.track_width) * 0.5 + 0.35
        ramp = max(step, collar_outer - t_gap)

        for pad in pads:
            if not pad_is_plated_through(pad):
                continue
            # Resolve KiCad pad -> footprint -> zone connection mode precedence (#30 HIGH #2)
            if _pad_effective_zone_mode(
                pad, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
            ) != 'thermal':
                continue

            gx_mm = float(pad.global_x)
            gy_mm = float(pad.global_y)
            if not (px0 <= gx_mm <= px1 and py0 <= gy_mm <= py1):
                continue
            if not point_in_polygon(gx_mm, gy_mm, poly):
                continue
            if any(point_in_polygon(gx_mm, gy_mm, h) for h in holes):
                continue

            hw = float(pad.size_x) * 0.5
            hh = float(pad.size_y) * 0.5
            rot_deg = float(getattr(pad, 'rect_rotation', 0.0) or 0.0)
            shape = getattr(pad, 'shape', 'circle') or 'circle'
            if shape in ('circle', 'oval'):
                cr = min(hw, hh)
            elif shape == 'roundrect':
                rr = float(getattr(pad, 'roundrect_rratio', 0.25) or 0.0)
                cr = min(hw, hh, rr * min(float(pad.size_x), float(pad.size_y)))
            else:
                cr = 0.0
            rad_mm = math.hypot(hw, hh) + collar_outer
            rad_cells = int(math.ceil(rad_mm / step))
            if rad_cells <= 0:
                continue

            cx, cy = coord.to_grid(gx_mm, gy_mm)
            ax = np.arange(-rad_cells, rad_cells + 1, dtype=np.int32)
            dx_mm = (cx + ax).astype(np.float64) * step - gx_mm
            dy_mm = (cy + ax).astype(np.float64) * step - gy_mm
            dx_g = dx_mm[None, :]
            dy_g = dy_mm[:, None]
            if abs(rot_deg) > 1e-9 and abs(abs(rot_deg) - 180.0) > 1e-9:
                rad = math.radians(rot_deg)
                rc, rs = math.cos(rad), math.sin(rad)
                lx = dx_g * rc + dy_g * rs
                ly = -dx_g * rs + dy_g * rc
            else:
                lx = dx_g
                ly = dy_g
            # Exact Euclidean distance to pad copper boundary (0 inside pad, >0 outside)
            qx = np.maximum(np.abs(lx) - max(0.0, hw - cr), 0.0)
            qy = np.maximum(np.abs(ly) - max(0.0, hh - cr), 0.0)
            d_edge = np.hypot(qx, qy) - cr
            in_collar = (d_edge > 0.0) & (d_edge <= collar_outer)
            if not in_collar.any():
                continue

            jj, ii = np.nonzero(in_collar)
            c_gx = (cx + ax[ii]).astype(np.int32)
            c_gy = (cy + ax[jj]).astype(np.int32)
            c_x = c_gx.astype(np.float64) * step
            c_y = c_gy.astype(np.float64) * step
            # Clip collar cells to zone polygon and exclude cutout holes (#30 MEDIUM #6)
            keep = _mask_in_poly(c_x, c_y, poly)
            if holes and keep.any():
                for h in holes:
                    if not keep.any():
                        break
                    in_h = _mask_in_poly(c_x[keep], c_y[keep], h)
                    if in_h.any():
                        k_idx = np.nonzero(keep)[0]
                        keep[k_idx[in_h]] = False
            if not keep.any():
                continue

            d_sel = d_edge[jj[keep], ii[keep]]
            factor = np.clip((collar_outer - d_sel) / ramp, 0.0, 1.0)
            costs = np.maximum(1, np.round(factor * peak_cost).astype(np.int32))
            chunk = np.column_stack([
                np.full(len(d_sel), li, dtype=np.int32),
                c_gx[keep],
                c_gy[keep],
                costs,
            ])
            by_net_chunks.setdefault(znet, []).append(chunk)

    out: Dict[int, np.ndarray] = {}
    for nid, chunks in by_net_chunks.items():
        merged = chunks[0] if len(chunks) == 1 else _dedup_max(np.vstack(chunks))
        merged = np.ascontiguousarray(merged, dtype=np.int32)
        merged.flags.writeable = False
        out[nid] = merged
    return out


def register_plane_fragility(pcb_data: PCBData, config: GridRouteConfig,
                             track_proximity_cache: Dict,
                             dynamic: bool = None) -> None:
    """Compute and register the field under the reserved cache key (no-op
    when disabled or no zones). With KICAD_PLANE_FRAGILITY_DYNAMIC on (the
    default), also arm the #466 incremental field on `config` so the
    commit/rip/restore hooks keep it current as in-run copper lands.

    Always leaves `config._plane_fragility_geometry` set (#831) -- the
    `_geometry` record of which copper the field came from -- so
    `batch_route`'s JSON summary can disclose an outline fallback, and
    above all a MACHINE-DEPENDENT one, to whatever grades the run. Set even
    when the field is empty, so a summary never has to guess between "no
    zones" and "nobody recorded it".

    `dynamic` False registers the static field whatever the environment says,
    for an engine with no commit hooks to keep a dynamic one current."""
    if dynamic is None:
        dynamic = os.environ.get('KICAD_PLANE_FRAGILITY_DYNAMIC', '1') != '0'
    cells, states, geometry, rows_by_net = _compute_cells_and_states(
        pcb_data, config, want_states=dynamic)
    thermal_guard_by_net = compute_thermal_spoke_guard_rows(pcb_data, config)
    config._plane_fragility_geometry = geometry
    if not len(cells) and not thermal_guard_by_net:
        return
    n_zones = len({(z.layer, z.net_id) for z in pcb_data.zones})
    n_tguard = sum(len(a) for a in thermal_guard_by_net.values())
    mode = 'static'
    if dynamic and (states or thermal_guard_by_net):
        try:
            width_mm = float(os.environ.get('KICAD_PLANE_FRAGILITY_WIDTH',
                                            '2.0') or 2.0)
        except ValueError:
            width_mm = 2.0
        coord = GridCoord(config.grid_step)
        depth = max(1, int(round(width_mm / config.grid_step)))
        config._fragility_field = FragilityField(
            states, coord, depth, config.cell_cost(fragility_cost_mm()),
            carve_r_mm=config.clearance, cache=track_proximity_cache,
            num_layers=len(config.layers),
            static_rows_by_net=thermal_guard_by_net)
        mode = 'DYNAMIC #466 (=0 via KICAD_PLANE_FRAGILITY_DYNAMIC reverts)'
    else:
        if thermal_guard_by_net:
            merged_by_net = {k: list(v) for k, v in rows_by_net.items()}
            for _tnid, _tarr in thermal_guard_by_net.items():
                merged_by_net.setdefault(_tnid, []).append(_tarr)
            _publish_by_net(track_proximity_cache, merged_by_net)
        else:
            _publish_by_net(track_proximity_cache, rows_by_net)
    _tg_note = f" + {n_tguard} TH thermal-spoke guard cells (#30)" if n_tguard else ""
    print(f"Plane fragility field: {len(cells)} cells near the edges of "
          f"{n_zones} pour(s){_tg_note} (KICAD_PLANE_FRAGILITY_COST="
          f"{fragility_cost_mm()}mm-equiv, {mode})")


def stamp_foreign_thermal_spoke_guards(
    obstacles,
    pcb_data: PCBData,
    config: GridRouteConfig,
    exclude_net_ids,
    routing_layers: List[str],
    track_width: Optional[float] = None,
) -> int:
    """Stamp static thermal-spoke protection collars for all foreign inner
    thermal-relieved pour nets onto `obstacles` (GitHub #39).

    Reuses `compute_thermal_spoke_guard_rows` cached on `pcb_data` keyed by all
    geometry/clearance/cost parameters so plane repair pays the collar
    rasterization cost at most once per parameter tuple.
    Returns total proximity cells stamped.
    """
    if os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') == '0':
        return 0
    if not getattr(pcb_data, 'zones', None) or not routing_layers:
        return 0
    inner_layers = tuple(l for l in routing_layers if l not in ('F.Cu', 'B.Cu'))
    if not inner_layers:
        return 0

    cost_mm = fragility_cost_mm()
    if cost_mm <= 0:
        return 0
    try:
        peak_mult = float(os.environ.get('KICAD_THERMAL_SPOKE_GUARD_PEAK', '1.0') or 1.0)
    except ValueError:
        peak_mult = 1.0
    if peak_mult <= 0.0:
        return 0

    layers_t = tuple(routing_layers)
    step = float(getattr(config, 'grid_step', 0.1) or 0.1)
    base_clr = float(getattr(config, 'clearance', 0.2) or 0.2)
    eff_tw = float(track_width if track_width is not None else getattr(config, 'track_width', 0.25) or 0.25)
    inner_clrs = tuple(
        float(config.layer_clearance(l, base_clr)) if hasattr(config, 'layer_clearance') else base_clr
        for l in inner_layers
    )
    layer_scales = tuple(float(fragility_layer_scale(l)) for l in inner_layers)
    zones = getattr(pcb_data, 'zones', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    copper_gen = getattr(pcb_data, '_copper_trust_gen', 0)
    geom_sig = (copper_gen, len(zones), sum(len(v) for v in pads_by_net.values()))
    cache_key = (
        step, layers_t, eff_tw, base_clr, inner_clrs,
        float(cost_mm), peak_mult, layer_scales, geom_sig,
    )

    isolated = bool(getattr(pcb_data, '_isolated_fill', False))
    rows_by_net = None
    cache = None
    if not isolated:
        cache = pcb_data.__dict__.get('_thermal_spoke_guard_cache')
        if not isinstance(cache, dict):
            cache = {}
            try:
                pcb_data._thermal_spoke_guard_cache = cache
            except Exception:
                cache = None
        if cache is not None:
            rows_by_net = cache.get(cache_key)

    if rows_by_net is None:
        from routing_config import fast_replace_config
        guard_cfg = fast_replace_config(config, layers=list(layers_t), track_width=eff_tw)
        rows_by_net = compute_thermal_spoke_guard_rows(pcb_data, guard_cfg, cost_mm=cost_mm)
        if cache is not None:
            if len(cache) >= 32:
                cache.clear()
            cache[cache_key] = rows_by_net
    if not rows_by_net:
        return 0

    excl = set(exclude_net_ids or ())
    chunks = [arr for nid, arr in rows_by_net.items()
              if nid not in excl and arr is not None and len(arr) > 0]
    if not chunks:
        return 0
    merged = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
    if hasattr(obstacles, 'set_layer_proximity_batch'):
        obstacles.set_layer_proximity_batch(np.ascontiguousarray(merged, dtype=np.int32))
    else:
        # Scalar Rust API signature: set_layer_proximity(gx, gy, layer, cost)
        for row in merged:
            obstacles.set_layer_proximity(int(row[1]), int(row[2]), int(row[0]), int(row[3]))
    return int(len(merged))


def _thermal_via_collar_index(pcb_data: PCBData):
    """Cached spatial index of inner-layer thermal-relieved PTH pad collars
    for soft via-site steering in `plane_pad_tap` (GitHub #39)."""
    zones = getattr(pcb_data, 'zones', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    sig = (getattr(pcb_data, '_copper_trust_gen', 0), len(zones),
           sum(len(v) for v in pads_by_net.values()))
    cached = pcb_data.__dict__.get('_thermal_via_collar_index_cache')
    if cached is not None and cached[0] == sig:
        return cached[1]

    from kicad_parser import pad_is_plated_through, pour_zones
    from obstacle_map import point_in_polygon

    pours = pour_zones(zones)
    grid: Dict[Tuple[int, int], list] = {}
    cell = 4.0
    if pours:
        fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = _load_zone_connection_maps(pcb_data)
        for z in pours:
            zlayer = getattr(z, 'layer', None)
            if not zlayer or zlayer in ('F.Cu', 'B.Cu'):
                continue
            znet = getattr(z, 'net_id', None)
            if not znet or znet <= 0:
                continue
            poly = getattr(z, 'polygon', None)
            if not poly or len(poly) < 3:
                continue
            holes = getattr(z, 'holes', None) or ()
            z_cp = getattr(z, 'connect_pads', 'thermal') or 'thermal'
            t_gap = float(z.thermal_gap) if getattr(z, 'thermal_gap', None) is not None else 0.50
            z_clr = float(z.clearance) if getattr(z, 'clearance', None) is not None else 0.20
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            px0, px1, py0, py1 = min(xs), max(xs), min(ys), max(ys)
            for p in pads_by_net.get(znet, ()):
                if not pad_is_plated_through(p):
                    continue
                if _pad_effective_zone_mode(
                    p, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
                ) != 'thermal':
                    continue
                gx, gy = float(p.global_x), float(p.global_y)
                if not (px0 <= gx <= px1 and py0 <= gy <= py1):
                    continue
                if not point_in_polygon(gx, gy, poly):
                    continue
                if holes and any(point_in_polygon(gx, gy, h) for h in holes):
                    continue
                pr = max(float(p.size_x or 0.0), float(p.size_y or 0.0), float(p.drill or 0.0)) * 0.5
                collar_r = pr + t_gap + z_clr + 0.25
                entry = (znet, gx, gy, collar_r)
                ix0 = int(math.floor((gx - collar_r - 1.0) / cell))
                ix1 = int(math.floor((gx + collar_r + 1.0) / cell))
                iy0 = int(math.floor((gy - collar_r - 1.0) / cell))
                iy1 = int(math.floor((gy + collar_r + 1.0) / cell))
                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        grid.setdefault((ix, iy), []).append(entry)

    result = (cell, grid)
    if not getattr(pcb_data, '_isolated_fill', False):
        try:
            pcb_data._thermal_via_collar_index_cache = (sig, result)
        except Exception:
            pass
    return result


def thermal_spoke_via_site_clear(
    pcb_data: PCBData,
    x: float,
    y: float,
    via_size: float,
    exclude_net_id: int,
) -> bool:
    """Soft preference predicate for plane-tap via placement: True when a
    through-via at `(x, y)` lies outside every foreign inner-layer
    thermal-relieved PTH pad's spoke collar (GitHub #39)."""
    if os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') == '0':
        return True
    cell, grid = _thermal_via_collar_index(pcb_data)
    if not grid:
        return True
    bucket = grid.get((int(math.floor(x / cell)), int(math.floor(y / cell))))
    if not bucket:
        return True
    vr = float(via_size or 0.0) * 0.5
    for znet, gx, gy, collar_r in bucket:
        if znet == exclude_net_id:
            continue
        lim = collar_r + vr
        dx = x - gx
        dy = y - gy
        if dx * dx + dy * dy < lim * lim:
            return False
    return True


def _pt_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-18:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _seg_seg_dist(ax: float, ay: float, bx: float, by: float,
                  cx: float, cy: float, dx: float, dy: float) -> float:
    o1 = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
    o2 = (bx - ax) * (dy - ay) - (by - ay) * (dx - ax)
    o3 = (dx - cx) * (ay - cy) - (dy - cy) * (ax - cx)
    o4 = (dx - cx) * (by - cy) - (dy - cy) * (bx - cx)
    if ((o1 > 0.0 and o2 < 0.0) or (o1 < 0.0 and o2 > 0.0)) and (
        (o3 > 0.0 and o4 < 0.0) or (o3 < 0.0 and o4 > 0.0)
    ):
        return 0.0
    return min(
        _pt_seg_dist(ax, ay, cx, cy, dx, dy),
        _pt_seg_dist(bx, by, cx, cy, dx, dy),
        _pt_seg_dist(cx, cy, ax, ay, bx, by),
        _pt_seg_dist(dx, dy, ax, ay, bx, by),
    )


def _seg_to_aabb_dist(ax: float, ay: float, bx: float, by: float,
                      hx: float, hy: float) -> float:
    """Exact Euclidean distance from segment (ax,ay)-(bx,by) to [-hx,hx]x[-hy,hy]."""
    if (-hx <= ax <= hx and -hy <= ay <= hy) or (-hx <= bx <= hx and -hy <= by <= hy):
        return 0.0
    dx = bx - ax
    dy = by - ay
    tmin, tmax = 0.0, 1.0
    for p0, d, h in ((ax, dx, hx), (ay, dy, hy)):
        if abs(d) <= 1e-18:
            if p0 < -h or p0 > h:
                tmin = 2.0
                break
        else:
            t1 = (-h - p0) / d
            t2 = (h - p0) / d
            if t1 > t2:
                t1, t2 = t2, t1
            tmin = max(tmin, t1)
            tmax = min(tmax, t2)
            if tmin > tmax:
                break
    if tmin <= tmax:
        return 0.0
    return min(
        _seg_seg_dist(ax, ay, bx, by, -hx, -hy, hx, -hy),
        _seg_seg_dist(ax, ay, bx, by, hx, -hy, hx, hy),
        _seg_seg_dist(ax, ay, bx, by, hx, hy, -hx, hy),
        _seg_seg_dist(ax, ay, bx, by, -hx, hy, -hx, -hy),
    )


def _seg_to_pad_dist(ax: float, ay: float, bx: float, by: float, op) -> float:
    """Exact distance from segment (ax,ay)-(bx,by) to foreign PTH pad copper."""
    cx = float(op.global_x)
    cy = float(op.global_y)
    sx = max(float(op.size_x or 0.0), float(op.drill or 0.0))
    sy = max(float(op.size_y or 0.0), float(op.drill or 0.0))
    hx, hy = sx * 0.5, sy * 0.5
    shape = getattr(op, 'shape', 'circle') or 'circle'
    if shape == 'circle' or (shape == 'oval' and abs(hx - hy) <= 1e-6):
        return max(0.0, _pt_seg_dist(cx, cy, ax, ay, bx, by) - max(hx, hy))
    rot = float(getattr(op, 'rect_rotation', 0.0) or 0.0)
    adx, ady = ax - cx, ay - cy
    bdx, bdy = bx - cx, by - cy
    if abs(rot) > 1e-9:
        rad = math.radians(rot)
        rc, rs = math.cos(rad), math.sin(rad)
        lax = adx * rc + ady * rs
        lay = -adx * rs + ady * rc
        lbx = bdx * rc + bdy * rs
        lby = -bdx * rs + bdy * rc
    else:
        lax, lay, lbx, lby = adx, ady, bdx, bdy
    if shape == 'oval':
        cr = min(hx, hy)
    elif shape == 'roundrect':
        rr = float(getattr(op, 'roundrect_rratio', 0.25) or 0.0)
        cr = min(hx, hy, rr * min(sx, sy))
    else:
        cr = 0.0
    if cr > 0.0:
        d_core = _seg_to_aabb_dist(lax, lay, lbx, lby, max(0.0, hx - cr), max(0.0, hy - cr))
        return max(0.0, d_core - cr)
    return _seg_to_aabb_dist(lax, lay, lbx, lby, hx, hy)


def audit_starved_thermals(
    pcb_data: PCBData,
    net_names=None,
    min_spokes: int = 2,
) -> List[Dict]:
    """Fast spatial-indexed geometric audit for inner-layer thermal-relieved
    PTH pads whose pour thermal spokes are starved by foreign copper (GitHub #39).

    Honors KiCad pad -> footprint -> zone connection precedence (including
    `thru_hole_only`), zone cutouts (`z.holes`), circular 45-degree thermal
    spokes vs pad-aligned orthogonal spokes (with `pad.rect_rotation`),
    blind/buried via spans (`via_on_layer`), physical pad identity, and exact
    oriented foreign pad shapes.
    """
    from geometry_utils import via_on_layer
    from kicad_parser import pad_is_plated_through, pour_zones
    from obstacle_map import point_in_polygon

    pours = pour_zones(getattr(pcb_data, 'zones', None))
    if not pours:
        return []
    nets_map = getattr(pcb_data, 'nets', None) or {}
    wanted = set(net_names) if net_names else None
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    segs = getattr(pcb_data, 'segments', None) or ()
    vias = getattr(pcb_data, 'vias', None) or ()

    cell = 4.0
    inv_cell = 1.0 / cell

    seg_grids: Dict[str, Dict[Tuple[int, int], list]] = {}
    for idx, s in enumerate(segs):
        sl = s.layer
        if sl in ('F.Cu', 'B.Cu'):
            continue
        r = float(s.width or 0.0) * 0.5
        x0 = min(s.start_x, s.end_x) - r
        x1 = max(s.start_x, s.end_x) + r
        y0 = min(s.start_y, s.end_y) - r
        y1 = max(s.start_y, s.end_y) + r
        g = seg_grids.setdefault(sl, {})
        entry = (idx, s)
        for ix in range(int(math.floor(x0 * inv_cell)), int(math.floor(x1 * inv_cell)) + 1):
            for iy in range(int(math.floor(y0 * inv_cell)), int(math.floor(y1 * inv_cell)) + 1):
                g.setdefault((ix, iy), []).append(entry)

    pad_grid: Dict[Tuple[int, int], list] = {}
    pad_seq = 0
    for nid, plist in pads_by_net.items():
        for p in plist:
            if not pad_is_plated_through(p):
                continue
            r = math.hypot(
                max(float(p.size_x or 0.0), float(p.drill or 0.0)) * 0.5,
                max(float(p.size_y or 0.0), float(p.drill or 0.0)) * 0.5,
            )
            entry = (pad_seq, nid, p)
            pad_seq += 1
            for ix in range(int(math.floor((p.global_x - r) * inv_cell)),
                            int(math.floor((p.global_x + r) * inv_cell)) + 1):
                for iy in range(int(math.floor((p.global_y - r) * inv_cell)),
                                int(math.floor((p.global_y + r) * inv_cell)) + 1):
                    pad_grid.setdefault((ix, iy), []).append(entry)

    via_grids: Dict[str, Dict[Tuple[int, int], list]] = {}

    def _get_via_grid(layer_name: str):
        vg = via_grids.get(layer_name)
        if vg is not None:
            return vg
        vg = {}
        for idx, v in enumerate(vias):
            if not via_on_layer(v, layer_name):
                continue
            vr = max(float(v.size or 0.0), float(v.drill or 0.0)) * 0.5
            entry = (idx, v, vr)
            for ix in range(int(math.floor((v.x - vr) * inv_cell)),
                            int(math.floor((v.x + vr) * inv_cell)) + 1):
                for iy in range(int(math.floor((v.y - vr) * inv_cell)),
                                int(math.floor((v.y + vr) * inv_cell)) + 1):
                    vg.setdefault((ix, iy), []).append(entry)
        via_grids[layer_name] = vg
        return vg

    fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = _load_zone_connection_maps(pcb_data)

    findings: List[Dict] = []
    seen = set()
    inv_sqrt2 = math.sqrt(0.5)

    for z in pours:
        zlayer = getattr(z, 'layer', None)
        if not zlayer or zlayer in ('F.Cu', 'B.Cu'):
            continue
        znet = getattr(z, 'net_id', None)
        if not znet or znet <= 0:
            continue
        zname = getattr(nets_map.get(znet), 'name', None) or getattr(z, 'net_name', '')
        if wanted is not None and zname not in wanted:
            continue
        z_cp = getattr(z, 'connect_pads', 'thermal') or 'thermal'
        poly = getattr(z, 'polygon', None)
        if not poly or len(poly) < 3:
            continue
        holes = getattr(z, 'holes', None) or ()
        xs = [pt[0] for pt in poly]
        ys = [pt[1] for pt in poly]
        px0, px1, py0, py1 = min(xs), max(xs), min(ys), max(ys)

        z_clr = max(0.0, float(z.clearance)) if getattr(z, 'clearance', None) is not None else 0.20
        t_gap = max(0.0, float(z.thermal_gap)) if getattr(z, 'thermal_gap', None) is not None else 0.50
        t_bw = max(0.0, float(z.thermal_bridge_width)) if getattr(z, 'thermal_bridge_width', None) is not None else 0.50
        req_spokes = max(1, int(getattr(z, 'min_resolved_spokes', min_spokes) or min_spokes))
        seg_grid = seg_grids.get(zlayer, {})
        via_grid = _get_via_grid(zlayer)
        z_angle = getattr(z, 'thermal_bridge_angle', None)

        for p in pads_by_net.get(znet, ()):
            if not pad_is_plated_through(p):
                continue
            key = (zlayer, znet, id(p))
            if key in seen:
                continue
            if _pad_effective_zone_mode(
                p, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
            ) != 'thermal':
                continue
            gx, gy = float(p.global_x), float(p.global_y)
            if not (px0 <= gx <= px1 and py0 <= gy <= py1):
                continue
            if not point_in_polygon(gx, gy, poly):
                continue
            if holes and any(point_in_polygon(gx, gy, h) for h in holes):
                continue
            seen.add(key)

            pr_x = max(float(p.size_x or 0.0), float(p.drill or 0.0)) * 0.5
            pr_y = max(float(p.size_y or 0.0), float(p.drill or 0.0)) * 0.5
            spoke_len = t_gap + z_clr * 0.75
            spoke_half = t_bw * 0.5
            shape = getattr(p, 'shape', 'circle') or 'circle'
            rot = float(getattr(p, 'rect_rotation', 0.0) or 0.0)

            if shape == 'circle':
                r_pad = max(pr_x, pr_y)
                ang_deg = 45.0 if z_angle is None else (float(z_angle) % 90.0)
                if abs(ang_deg - 45.0) <= 1e-6:
                    unit_dirs = (
                        (inv_sqrt2, inv_sqrt2),
                        (-inv_sqrt2, inv_sqrt2),
                        (-inv_sqrt2, -inv_sqrt2),
                        (inv_sqrt2, -inv_sqrt2),
                    )
                else:
                    a0 = math.radians(ang_deg)
                    unit_dirs = tuple(
                        (math.cos(a0 + k * math.pi * 0.5), math.sin(a0 + k * math.pi * 0.5))
                        for k in range(4)
                    )
                dirs = tuple(
                    (gx + ux * r_pad, gy + uy * r_pad,
                     gx + ux * (r_pad + spoke_len), gy + uy * (r_pad + spoke_len))
                    for ux, uy in unit_dirs
                )
            else:
                local_dirs = (
                    (pr_x, 0.0, pr_x + spoke_len, 0.0),
                    (-pr_x, 0.0, -(pr_x + spoke_len), 0.0),
                    (0.0, pr_y, 0.0, pr_y + spoke_len),
                    (0.0, -pr_y, 0.0, -(pr_y + spoke_len)),
                )
                if abs(rot) > 1e-9:
                    rad = math.radians(rot)
                    rc, rs = math.cos(rad), math.sin(rad)
                    dirs = tuple(
                        (gx + ax * rc - ay * rs, gy + ax * rs + ay * rc,
                         gx + bx * rc - by * rs, gy + bx * rs + by * rc)
                        for ax, ay, bx, by in local_dirs
                    )
                else:
                    dirs = tuple(
                        (gx + ax, gy + ay, gx + bx, gy + by)
                        for ax, ay, bx, by in local_dirs
                    )

            q_r = max(pr_x, pr_y) + spoke_len + spoke_half + z_clr + 1e-6
            ix0 = int(math.floor((gx - q_r) * inv_cell))
            ix1 = int(math.floor((gx + q_r) * inv_cell))
            iy0 = int(math.floor((gy - q_r) * inv_cell))
            iy1 = int(math.floor((gy + q_r) * inv_cell))

            near_segs = []
            seen_s = set()
            near_vias = []
            seen_v = set()
            near_pads = []
            seen_p = set()
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    cell_k = (ix, iy)
                    for idx, s in seg_grid.get(cell_k, ()):
                        if idx not in seen_s:
                            seen_s.add(idx)
                            if s.net_id != znet:
                                near_segs.append(s)
                    for idx, v, vr in via_grid.get(cell_k, ()):
                        if idx not in seen_v:
                            seen_v.add(idx)
                            if v.net_id != znet:
                                near_vias.append((v, vr))
                    for idx, onid, op in pad_grid.get(cell_k, ()):
                        if idx not in seen_p:
                            seen_p.add(idx)
                            if onid != znet:
                                near_pads.append(op)

            clear_spokes = 0
            for ax, ay, bx, by in dirs:
                mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
                if not (point_in_polygon(bx, by, poly) and point_in_polygon(mx, my, poly)):
                    continue
                if holes and any(
                    point_in_polygon(bx, by, h) or point_in_polygon(mx, my, h)
                    for h in holes
                ):
                    continue
                blocked = False
                for s in near_segs:
                    if _seg_seg_dist(ax, ay, bx, by, s.start_x, s.start_y,
                                     s.end_x, s.end_y) < spoke_half + float(s.width or 0.0) * 0.5 + z_clr:
                        blocked = True
                        break
                if not blocked:
                    for v, vr in near_vias:
                        if _pt_seg_dist(v.x, v.y, ax, ay, bx, by) < spoke_half + vr + z_clr:
                            blocked = True
                            break
                if not blocked:
                    for op in near_pads:
                        if _seg_to_pad_dist(ax, ay, bx, by, op) < spoke_half + z_clr:
                            blocked = True
                            break
                if not blocked:
                    clear_spokes += 1

            if clear_spokes < req_spokes:
                findings.append({
                    'ref': p.component_ref,
                    'pad': str(p.pad_number),
                    'net': zname,
                    'layer': zlayer,
                    'x': round(gx, 4),
                    'y': round(gy, 4),
                    'spokes_clear': clear_spokes,
                    'min_spokes': req_spokes,
                })
    findings.sort(key=lambda d: (d['net'], d['layer'], d['ref'], d['pad'], d['x'], d['y']))
    return findings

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

from contextlib import contextmanager
import math
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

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


def _normalize_collar_extra(val, default: float = 0.35) -> float:
    """Normalize collar_extra safely: non-numeric, NaN, and +-inf fall back to
    `default`; negative values clamp to 0.0 (Wave 62 Codex L1/L2)."""
    if val is None:
        return default
    try:
        v = float(val)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return max(0.0, v)


def _resolve_thermal_peak_mult(default_peak: float = 1.0) -> float:
    """Resolve KICAD_THERMAL_SPOKE_GUARD_PEAK with caller-specific default
    (1.0 for route.py signal routing, 1.5 for repair_planes.py region bridges),
    honoring explicit env overrides cleanly (Wave 62 Codex M1/M2)."""
    try:
        d = float(default_peak)
        if not math.isfinite(d):
            d = 1.0
    except (TypeError, ValueError):
        d = 1.0
    raw = os.environ.get('KICAD_THERMAL_SPOKE_GUARD_PEAK')
    if raw is None or raw == '':
        return d
    try:
        v = float(raw)
    except ValueError:
        return d
    return v if math.isfinite(v) else d


def compute_thermal_spoke_guard_rows(
    pcb_data: PCBData,
    config: GridRouteConfig,
    cost_mm: float = None,
    collar_extra: float = 0.35,
    default_peak: float = 1.0,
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
    try:
        cost_mm = float(cost_mm)
    except (TypeError, ValueError):
        return {}
    if not math.isfinite(cost_mm) or cost_mm <= 0.0:
        return {}
    peak_mult = _resolve_thermal_peak_mult(default_peak)
    _eff_collar_extra = _normalize_collar_extra(collar_extra, 0.35)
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
                xa = np.ascontiguousarray(xs_arr, dtype=np.float64)
                ya = np.ascontiguousarray(ys_arr, dtype=np.float64)
                poly_a = np.ascontiguousarray(poly_pts, dtype=np.float64)
                return np.asarray(_pip_mask_rs(xa, ya, poly_a), dtype=bool)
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
        base_collar_extra = clr_eff + float(config.track_width) * 0.5 + _eff_collar_extra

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

            p_t_gap, _, _ = _resolve_pad_thermal_params(pad, z)
            collar_outer = p_t_gap + base_collar_extra
            ramp = max(step, collar_outer - p_t_gap)
            hw, hh = _pad_copper_half_extents(pad)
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
            costs = np.clip(np.round(factor * peak_cost), 1.0, 2147483647.0).astype(np.int32)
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
    cost_mult: float = 1.0,
    collar_extra: float = 0.35,
    default_peak: float = 1.0,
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
    if not math.isfinite(cost_mm) or cost_mm <= 0.0:
        return 0
    peak_mult = _resolve_thermal_peak_mult(default_peak)
    try:
        eff_mult = 1.0 if cost_mult is None else float(cost_mult)
    except (TypeError, ValueError):
        return 0
    if not math.isfinite(eff_mult) or eff_mult <= 0.0 or peak_mult <= 0.0:
        return 0
    eff_collar_extra = _normalize_collar_extra(collar_extra, 0.35)

    layers_t = tuple(routing_layers)
    step = float(getattr(config, 'grid_step', 0.1) or 0.1)
    base_clr = float(getattr(config, 'clearance', 0.2) or 0.2)
    eff_tw = float(track_width if track_width is not None else getattr(config, 'track_width', 0.25) or 0.25)
    inner_clrs = tuple(
        float(config.layer_clearance(l, base_clr)) if hasattr(config, 'layer_clearance') else base_clr
        for l in inner_layers
    )
    layer_scales = tuple(float(fragility_layer_scale(l)) for l in inner_layers)
    isolated = bool(getattr(pcb_data, '_isolated_fill', False))
    geom_sig = None if isolated else _get_thermal_geom_sig(pcb_data)
    cache_key = (
        step, layers_t, eff_tw, base_clr, inner_clrs,
        float(cost_mm) * eff_mult, peak_mult, eff_collar_extra, layer_scales, geom_sig,
    )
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
        rows_by_net = compute_thermal_spoke_guard_rows(
            pcb_data, guard_cfg, cost_mm=float(cost_mm) * eff_mult,
            collar_extra=eff_collar_extra, default_peak=default_peak,
        )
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


def _thermal_fast_key(pcb_data: PCBData):
    """O(1) structural key validating that zone/pad containers and `source_path`
    have not been replaced while `thermal_geom_frozen` is active (#44)."""
    zones = getattr(pcb_data, 'zones', None)
    pads_by_net = getattr(pcb_data, 'pads_by_net', None)
    return (
        id(zones),
        len(zones) if zones is not None else 0,
        id(pads_by_net),
        len(pads_by_net) if pads_by_net is not None else 0,
        getattr(pcb_data, 'source_path', '') or '',
        getattr(pcb_data, '_thermal_geom_rev', 0),
    )


@contextmanager
def thermal_geom_frozen(pcb_data: PCBData):
    """Thread-isolated, re-entrant scope declaring that `pcb_data`'s zones and
    pads are immutable for the duration of a hot loop (e.g.,
    `tap_pad_with_escalation`, `route_plane_connection_wide`), avoiding
    O(zones+pads) `_thermal_geom_sig` rebuilds on every candidate via site
    (GitHub #44; Codex M10/L2).

    Validates `_thermal_fast_key` (`zones`/`pads_by_net` container identity &
    length, `source_path`, and optional `_thermal_geom_rev`) on every lookup
    and immediately recomputes `_thermal_geom_sig` if any of them change."""
    pdict = getattr(pcb_data, '__dict__', None)
    if not isinstance(pdict, dict) or bool(getattr(pcb_data, '_isolated_fill', False)):
        yield
        return
    tid = threading.get_ident()
    by_tid = pdict.get('_thermal_geom_frozen')
    if not isinstance(by_tid, dict):
        by_tid = {}
        pdict['_thermal_geom_frozen'] = by_tid
    frz = by_tid.get(tid)
    if isinstance(frz, list) and len(frz) == 3 and frz[0] > 0:
        frz[0] += 1
        try:
            yield
        finally:
            frz[0] -= 1
            if frz[0] <= 0:
                by_tid.pop(tid, None)
                if not by_tid and pdict.get('_thermal_geom_frozen') is by_tid:
                    pdict.pop('_thermal_geom_frozen', None)
    else:
        fk = _thermal_fast_key(pcb_data)
        frz = [1, fk, None]
        by_tid[tid] = frz
        try:
            yield
        finally:
            frz[0] -= 1
            if frz[0] <= 0:
                by_tid.pop(tid, None)
                if not by_tid and pdict.get('_thermal_geom_frozen') is by_tid:
                    pdict.pop('_thermal_geom_frozen', None)


def _get_thermal_geom_sig(pcb_data: PCBData):
    """Return `_thermal_geom_sig(pcb_data)`, hitting O(1) cache inside the
    current thread's active `thermal_geom_frozen` scope when `_thermal_fast_key`
    is unchanged (#44; Codex L2)."""
    pdict = getattr(pcb_data, '__dict__', None)
    if isinstance(pdict, dict):
        by_tid = pdict.get('_thermal_geom_frozen')
        if isinstance(by_tid, dict):
            frz = by_tid.get(threading.get_ident())
            if isinstance(frz, list) and len(frz) == 3 and frz[0] > 0:
                fk = _thermal_fast_key(pcb_data)
                if frz[1] == fk and frz[2] is not None:
                    return frz[2]
                sig = _thermal_geom_sig(pcb_data)
                frz[1] = fk
                frz[2] = sig
                return sig
    return _thermal_geom_sig(pcb_data)


def _thermal_geom_sig(pcb_data: PCBData):
    """Immutable geometry & thermal-rule signature invalidating thermal caches
    whenever zones, thermal parameters, polygons, holes, connection modes, or
    PTH pad poses/sizes/types change (Codex M8/M10)."""
    zones = getattr(pcb_data, 'zones', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    z_sig = []
    pour_nets = set()
    for z in zones:
        zl = getattr(z, 'layer', None)
        if not zl or zl in ('F.Cu', 'B.Cu'):
            continue
        zn = getattr(z, 'net_id', None)
        poly = getattr(z, 'polygon', None) or ()
        holes = getattr(z, 'holes', None) or ()
        if zn and zn > 0:
            pour_nets.add(zn)
        z_sig.append((
            id(z), zl, zn,
            int(getattr(z, 'priority', 0) or 0),
            bool(getattr(z, 'teardrop', False)),
            getattr(z, 'connect_pads', None),
            getattr(z, 'clearance', None),
            getattr(z, 'thermal_gap', None),
            getattr(z, 'thermal_bridge_width', None),
            getattr(z, 'thermal_bridge_angle', None),
            getattr(z, 'min_thickness', None),
            getattr(z, 'min_resolved_spokes', None),
            tuple(tuple(pt) for pt in poly) if poly else (),
            tuple(tuple(tuple(pt) for pt in h) for h in holes) if holes else (),
        ))
    p_sig = []
    for nid in sorted(pour_nets):
        for p in pads_by_net.get(nid, ()):
            p_sig.append((
                id(p),
                round(float(getattr(p, 'global_x', 0.0) or 0.0), 4),
                round(float(getattr(p, 'global_y', 0.0) or 0.0), 4),
                getattr(p, 'size_x', None),
                getattr(p, 'size_y', None),
                getattr(p, 'drill', None),
                getattr(p, 'pad_type', None),
                getattr(p, 'shape', None),
                getattr(p, 'rect_rotation', None),
                getattr(p, 'thermal_gap', None),
                getattr(p, 'thermal_bridge_width', None),
                getattr(p, 'thermal_bridge_angle', None),
                getattr(p, 'local_clearance', None),
                getattr(p, 'zone_connection', None),
                getattr(p, 'zone_connect', None),
                getattr(p, 'uuid', ''),
                getattr(p, 'component_ref', ''),
                getattr(p, 'pad_number', ''),
            ))
    return (
        getattr(pcb_data, 'source_path', '') or '',
        getattr(pcb_data, '_thermal_geom_rev', 0),
        tuple(z_sig),
        tuple(p_sig),
    )


def _pad_copper_half_extents(p) -> Tuple[float, float]:
    """Actual copper half-extents `(hx, hy)` of pad `p` without inflating a
    slotted drill length onto the short axis (Codex M7). Falls back to
    `drill * 0.5` only when copper size is absent (e.g. NPTH)."""
    sx = float(getattr(p, 'size_x', 0.0) or 0.0)
    sy = float(getattr(p, 'size_y', 0.0) or 0.0)
    if sx <= 0.0 and sy <= 0.0:
        d = float(getattr(p, 'drill', 0.0) or 0.0)
        return (d * 0.5, d * 0.5)
    if sx <= 0.0:
        sx = float(getattr(p, 'drill', 0.0) or 0.0)
    if sy <= 0.0:
        sy = float(getattr(p, 'drill', 0.0) or 0.0)
    return (sx * 0.5, sy * 0.5)


def _resolve_pad_thermal_params(p, z) -> Tuple[float, float, Optional[float]]:
    """Resolve `(thermal_gap, thermal_bridge_width, thermal_bridge_angle)`
    with KiCad precedence `pad -> zone -> default`, preserving explicit 0.0
    (Codex H1)."""
    p_tg = getattr(p, 'thermal_gap', None)
    z_tg = getattr(z, 'thermal_gap', None)
    t_gap = max(0.0, float(p_tg)) if p_tg is not None else (
        max(0.0, float(z_tg)) if z_tg is not None else 0.50
    )
    p_tbw = getattr(p, 'thermal_bridge_width', None)
    z_tbw = getattr(z, 'thermal_bridge_width', None)
    t_bw = max(0.0, float(p_tbw)) if p_tbw is not None else (
        max(0.0, float(z_tbw)) if z_tbw is not None else 0.50
    )
    p_tba = getattr(p, 'thermal_bridge_angle', None)
    z_tba = getattr(z, 'thermal_bridge_angle', None)
    t_ang = float(p_tba) if p_tba is not None else (
        float(z_tba) if z_tba is not None else None
    )
    return (t_gap, t_bw, t_ang)


def _thermal_via_collar_index(pcb_data: PCBData):
    """Cached spatial index of inner-layer thermal-relieved PTH pad collars
    for soft via-site steering in `plane_pad_tap` (GitHub #39)."""
    isolated = bool(getattr(pcb_data, '_isolated_fill', False))
    zones = getattr(pcb_data, 'zones', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    sig = None if isolated else _get_thermal_geom_sig(pcb_data)
    if not isolated:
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
                p_t_gap, _, _ = _resolve_pad_thermal_params(p, z)
                hx_p, hy_p = _pad_copper_half_extents(p)
                pr = max(hx_p, hy_p)
                collar_r = pr + p_t_gap + z_clr + 0.25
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


def get_thermal_via_collar_index(pcb_data: PCBData):
    """Public pre-fetch helper for hot via-placement loops (GitHub #44)."""
    return _thermal_via_collar_index(pcb_data)


def thermal_spoke_via_site_clear(
    pcb_data: PCBData,
    x: float,
    y: float,
    via_size: float,
    exclude_net_id: int,
    _collar_index=None,
) -> bool:
    """Soft preference predicate for plane-tap via placement: True when a
    through-via at `(x, y)` lies outside every foreign inner-layer
    thermal-relieved PTH pad's spoke collar (GitHub #39, #44)."""
    if os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') == '0':
        return True
    if _collar_index is None:
        cell, grid = _thermal_via_collar_index(pcb_data)
    else:
        cell, grid = _collar_index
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
    """Exact Euclidean distance from segment `(ax,ay)-(bx,by)` to pad `op`
    copper (without inflating slotted drill length onto the short axis, M7)."""
    cx = float(op.global_x)
    cy = float(op.global_y)
    hx, hy = _pad_copper_half_extents(op)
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
        cr = min(hx, hy, rr * min(hx * 2.0, hy * 2.0))
    else:
        cr = 0.0
    if cr > 0.0:
        d_core = _seg_to_aabb_dist(lax, lay, lbx, lby, max(0.0, hx - cr), max(0.0, hy - cr))
        return max(0.0, d_core - cr)
    return _seg_to_aabb_dist(lax, lay, lbx, lby, hx, hy)


def _seg_to_pad_obstacle_dist(ax: float, ay: float, bx: float, by: float, op) -> float:
    """Distance from segment `(ax,ay)-(bx,by)` to foreign pad copper OR drill
    capsule (handles NPTH holes and slotted drills accurately, M6/M7)."""
    from kicad_parser import pad_drill_capsule
    ptype = getattr(op, 'pad_type', '') or ''
    best = float('inf')
    if ptype != 'np_thru_hole' and (
        float(getattr(op, 'size_x', 0.0) or 0.0) > 0.0
        or float(getattr(op, 'size_y', 0.0) or 0.0) > 0.0
    ):
        best = _seg_to_pad_dist(ax, ay, bx, by, op)
    if float(getattr(op, 'drill', 0.0) or 0.0) > 0.0:
        (dx0, dy0), (dx1, dy1), dr = pad_drill_capsule(op)
        if dr > 0.0:
            if abs(dx1 - dx0) <= 1e-9 and abs(dy1 - dy0) <= 1e-9:
                d_hole = max(0.0, _pt_seg_dist(dx0, dy0, ax, ay, bx, by) - dr)
            else:
                d_hole = max(0.0, _seg_seg_dist(ax, ay, bx, by, dx0, dy0, dx1, dy1) - dr)
            if d_hole < best:
                best = d_hole
    if best == float('inf'):
        best = _seg_to_pad_dist(ax, ay, bx, by, op)
    return best


def _raster_pad_sdf_grid(xx: np.ndarray, yy: np.ndarray, op, include_drill: bool = True) -> np.ndarray:
    """Vectorized exact Euclidean distance from grid `(xx, yy)` to pad `op`
    oriented copper shape (circle / oval / roundrect / rect) and optionally its
    drill capsule (Codex M3 / M6 / M7)."""
    cx = float(op.global_x)
    cy = float(op.global_y)
    ptype = getattr(op, 'pad_type', '') or ''
    has_copper = (
        ptype != 'np_thru_hole'
        and (float(getattr(op, 'size_x', 0.0) or 0.0) > 0.0
             or float(getattr(op, 'size_y', 0.0) or 0.0) > 0.0)
    )
    d_out = None
    if has_copper:
        hx, hy = _pad_copper_half_extents(op)
        shape = getattr(op, 'shape', 'circle') or 'circle'
        if shape == 'circle' or (shape == 'oval' and abs(hx - hy) <= 1e-6):
            d_out = np.maximum(np.hypot(xx - cx, yy - cy) - max(hx, hy), 0.0)
        else:
            rot = float(getattr(op, 'rect_rotation', 0.0) or 0.0)
            dx = xx - cx
            dy = yy - cy
            if abs(rot) > 1e-9:
                rad = math.radians(rot)
                rc, rs = math.cos(rad), math.sin(rad)
                lx = dx * rc + dy * rs
                ly = -dx * rs + dy * rc
            else:
                lx, ly = dx, dy
            if shape == 'oval':
                cr = min(hx, hy)
            elif shape == 'roundrect':
                rr = float(getattr(op, 'roundrect_rratio', 0.25) or 0.0)
                cr = min(hx, hy, rr * min(hx * 2.0, hy * 2.0))
            else:
                cr = 0.0
            qx = np.maximum(np.abs(lx) - max(0.0, hx - cr), 0.0)
            qy = np.maximum(np.abs(ly) - max(0.0, hy - cr), 0.0)
            d_out = np.maximum(np.hypot(qx, qy) - cr, 0.0)
    if include_drill and float(getattr(op, 'drill', 0.0) or 0.0) > 0.0:
        from kicad_parser import pad_drill_capsule
        (x0, y0), (x1, y1), dr = pad_drill_capsule(op)
        if dr > 0.0:
            vx, vy = x1 - x0, y1 - y0
            l2 = vx * vx + vy * vy
            if l2 <= 1e-18:
                dh = np.maximum(np.hypot(xx - x0, yy - y0) - dr, 0.0)
            else:
                t = np.clip(((xx - x0) * vx + (yy - y0) * vy) / l2, 0.0, 1.0)
                dh = np.maximum(np.hypot(xx - (x0 + t * vx), yy - (y0 + t * vy)) - dr, 0.0)
            d_out = dh if d_out is None else np.minimum(d_out, dh)
    if d_out is None:
        hx, hy = _pad_copper_half_extents(op)
        d_out = np.maximum(np.hypot(xx - cx, yy - cy) - max(hx, hy), 0.0)
    return d_out


def _pad_boundary_radius_along(shape: str, hx: float, hy: float, cr: float,
                               lux: float, luy: float) -> float:
    """Exact distance from pad center `(0,0)` along local unit direction
    `(lux, luy)` to the boundary of a circle, rect, roundrect, or oval."""
    if shape == 'circle' or (shape == 'oval' and abs(hx - hy) <= 1e-6):
        return max(hx, hy)
    ax_u = abs(lux)
    ay_u = abs(luy)
    t_x = (hx / ax_u) if ax_u > 1e-12 else float('inf')
    t_y = (hy / ay_u) if ay_u > 1e-12 else float('inf')
    t_box = min(t_x, t_y)
    if cr <= 1e-12:
        return t_box
    cx = max(0.0, hx - cr)
    cy = max(0.0, hy - cr)
    px = t_box * ax_u
    py = t_box * ay_u
    if px <= cx + 1e-12 or py <= cy + 1e-12:
        return t_box
    b = cx * ax_u + cy * ay_u
    c = cx * cx + cy * cy - cr * cr
    disc = max(0.0, b * b - c)
    return b + math.sqrt(disc)


def _pad_spoke_rays(p, t_gap: float, z_angle=None):
    """Return 4 thermal spoke rays `(ax, ay, bx, by, ux, uy)` for PTH pad `p`
    bridging `[r_boundary, r_boundary + max(t_gap, 0.05)]` matching KiCad 9
    conventions, honoring pad/zone `(thermal_bridge_angle)` overrides (H1/M7)."""
    gx, gy = float(p.global_x), float(p.global_y)
    hx, hy = _pad_copper_half_extents(p)
    spoke_len = max(float(t_gap), 0.05)
    shape = getattr(p, 'shape', 'circle') or 'circle'
    rot = float(getattr(p, 'rect_rotation', 0.0) or 0.0)
    inv_sqrt2 = math.sqrt(0.5)

    if shape == 'circle' or (shape == 'oval' and abs(hx - hy) <= 1e-6):
        r_pad = max(hx, hy)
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
        return tuple(
            (gx + ux * r_pad, gy + uy * r_pad,
             gx + ux * (r_pad + spoke_len), gy + uy * (r_pad + spoke_len),
             ux, uy)
            for ux, uy in unit_dirs
        )

    if shape == 'oval':
        cr = min(hx, hy)
    elif shape == 'roundrect':
        rr = float(getattr(p, 'roundrect_rratio', 0.25) or 0.0)
        cr = min(hx, hy, rr * min(hx * 2.0, hy * 2.0))
    else:
        cr = 0.0

    if z_angle is None:
        local_ang_deg = 0.0
    else:
        local_ang_deg = (float(z_angle) - rot) % 90.0

    a0 = math.radians(local_ang_deg)
    rad = math.radians(rot)
    rc, rs = math.cos(rad), math.sin(rad)
    rays = []
    for k in range(4):
        ak = a0 + k * math.pi * 0.5
        lux = math.cos(ak)
        luy = math.sin(ak)
        r_b = _pad_boundary_radius_along(shape, hx, hy, cr, lux, luy)
        ax_l, ay_l = lux * r_b, luy * r_b
        bx_l, by_l = lux * (r_b + spoke_len), luy * (r_b + spoke_len)
        if abs(rot) > 1e-9:
            ax = gx + ax_l * rc - ay_l * rs
            ay = gy + ax_l * rs + ay_l * rc
            bx = gx + bx_l * rc - by_l * rs
            by = gy + bx_l * rs + by_l * rc
            ux = lux * rc - luy * rs
            uy = lux * rs + luy * rc
        else:
            ax, ay = gx + ax_l, gy + ay_l
            bx, by = gx + bx_l, gy + by_l
            ux, uy = lux, luy
        rays.append((ax, ay, bx, by, ux, uy))
    return tuple(rays)


_AUDIT_EPS = 1e-6


def _poly_boundary_dist(px: float, py: float, ring) -> float:
    """Minimum Euclidean distance from `(px, py)` to the closed polygon `ring`."""
    n = len(ring)
    if n < 2:
        return float('inf')
    best = float('inf')
    x0, y0 = ring[-1][0], ring[-1][1]
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        d = _pt_seg_dist(px, py, x0, y0, x1, y1)
        if d < best:
            best = d
        x0, y0 = x1, y1
    return best


def _seg_to_ring_dist(ax: float, ay: float, bx: float, by: float, ring) -> float:
    """Continuous minimum Euclidean distance between segment `(ax,ay)-(bx,by)`
    and all edges of closed polygon `ring` (Codex M6: catches narrow transverse
    cutouts/holes that discrete centerline sampling can step over)."""
    n = len(ring)
    if n < 2:
        return float('inf')
    best = float('inf')
    x0, y0 = ring[-1][0], ring[-1][1]
    for i in range(n):
        x1, y1 = ring[i][0], ring[i][1]
        d = _seg_seg_dist(ax, ay, bx, by, x0, y0, x1, y1)
        if d <= 0.0:
            return 0.0
        if d < best:
            best = d
        x0, y0 = x1, y1
    return best


def _pour_keepouts_for_layer(board_info, zlayer: str) -> List[Tuple]:
    """Return full `(outer_poly, holes)` pour-keepout records active on `zlayer`,
    matching `ZoneFillModel` layer-matching semantics (including empty layers
    and `'*.Cu'` wildcard; Codex H8)."""
    if board_info is None:
        return []
    out: List[Tuple] = []
    for ko in (getattr(board_info, 'keepouts', None) or ()):
        if ko.get('copper_pour_allowed', True):
            continue
        layers = ko.get('layers')
        if layers and (zlayer not in layers) and ('*.Cu' not in layers):
            continue
        poly = ko.get('polygon')
        if not poly or len(poly) < 3:
            continue
        holes = tuple(h for h in (ko.get('holes') or ()) if h and len(h) >= 3)
        out.append((poly, holes))
    return out


def _point_in_keepout(px: float, py: float, poly, holes) -> bool:
    """True iff `(px, py)` lies inside the active keepout ring AND outside all
    of its interior holes (Codex H8)."""
    from obstacle_map import point_in_polygon
    if not point_in_polygon(px, py, poly):
        return False
    if holes and any(point_in_polygon(px, py, h) for h in holes):
        return False
    return True


def _seg_hits_keepout(ax: float, ay: float, bx: float, by: float,
                      poly, holes, margin: float) -> bool:
    r"""True iff segment `(ax,ay)-(bx,by)` comes within `margin` of active
    keepout area `(poly \ union(holes))` (Codex H8/M6)."""
    from obstacle_map import point_in_polygon
    mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
    if (_point_in_keepout(ax, ay, poly, holes)
            or _point_in_keepout(bx, by, poly, holes)
            or _point_in_keepout(mx, my, poly, holes)):
        return True
    if holes:
        for h in holes:
            if point_in_polygon(ax, ay, h) and point_in_polygon(bx, by, h):
                return _seg_to_ring_dist(ax, ay, bx, by, h) < margin - _AUDIT_EPS
    if _seg_to_ring_dist(ax, ay, bx, by, poly) < margin - _AUDIT_EPS:
        return True
    if holes and any(_seg_to_ring_dist(ax, ay, bx, by, h) < margin - _AUDIT_EPS for h in holes):
        return True
    return False


def _remap_net_clearances_by_name(src_pcb, dst_pcb, src_nc: Optional[Dict[int, float]]) -> Optional[Dict[int, float]]:
    """Remap an ID-keyed net clearance map from `src_pcb`'s net namespace to
    `dst_pcb`'s net namespace by canonical net name (Codex M4)."""
    if src_nc is None:
        return None
    if not src_nc:
        return {}
    src_nets = getattr(src_pcb, 'nets', None) or {}
    dst_nets = getattr(dst_pcb, 'nets', None) or {}
    by_name = {}
    for nid, clr in src_nc.items():
        nobj = src_nets.get(nid)
        nm = getattr(nobj, 'name', None) if nobj is not None else None
        if nm:
            by_name[nm] = clr
    out = {}
    for dnid, dnobj in dst_nets.items():
        nm = getattr(dnobj, 'name', None)
        if nm and nm in by_name:
            out[dnid] = by_name[nm]
    return out


def _resolve_audit_clearances(pcb_data: PCBData, net_clearances=None, hole_clearance=None):
    """Resolve KiCad pairwise netclass clearances and hole-to-copper clearance
    for `audit_starved_thermals` (GitHub #41, Codex M9), matching `ZoneFillModel`."""
    if net_clearances is not None:
        nc = dict(net_clearances)
    else:
        cached_nc = getattr(pcb_data, '_plane_fill_net_clearances', None)
        if isinstance(cached_nc, dict):
            nc = cached_nc
        else:
            nc = {}
            src = getattr(pcb_data, 'source_path', '') or ''
            nets_map = getattr(pcb_data, 'nets', None) or {}
            if src and os.path.isfile(src) and nets_map:
                try:
                    from list_nets import net_clearance_map_by_id
                    nc = net_clearance_map_by_id(
                        src, {nid: getattr(n, 'name', '') for nid, n in nets_map.items()}
                    ) or {}
                except Exception:
                    nc = {}
    if hole_clearance is not None:
        hc = max(0.0, float(hole_clearance))
    else:
        src = getattr(pcb_data, 'source_path', '') or ''
        bi = getattr(pcb_data, 'board_info', None)
        has_live_rule = getattr(pcb_data, '_live_hole_clearance', None) is not None
        has_dru = getattr(bi, 'design_rules', None) is not None if bi is not None else False
        if src or has_live_rule or has_dru:
            try:
                from plane_fill_model import kicad_fill_hole_clearance
                hc = max(0.0, float(kicad_fill_hole_clearance(pcb_data)))
            except Exception:
                hc = 0.0
        else:
            hc = 0.0
    return nc, hc


def _resolve_audit_edge_clearance(pcb_data: PCBData) -> float:
    """Resolve board copper-to-edge clearance matching KiCad & ZoneFillModel (#57/#51).
    File-backed / live boards use `plane_fill_model.board_edge_rule` (KiCad default 0.5mm
    when unset in setup); synthetic in-memory boards use explicit `board_info.copper_edge_clearance`
    if set, else 0.0."""
    bi = getattr(pcb_data, 'board_info', None)
    if getattr(pcb_data, 'source_path', '') or callable(getattr(pcb_data, 'live_rules_provider', None)):
        try:
            from plane_fill_model import board_edge_rule
            v = float(board_edge_rule(pcb_data))
            if math.isfinite(v) and v >= 0.0:
                return v
        except Exception:
            pass
    if bi is not None:
        raw = getattr(bi, 'copper_edge_clearance', None)
        if raw is not None:
            try:
                v = float(raw)
                if math.isfinite(v) and v >= 0.0:
                    return v
            except (TypeError, ValueError):
                pass
    return 0.0


def _sanitize_zone_clr(raw_val, default_val: float = 0.20) -> float:
    """Resolve a zone clearance safely matching `ZoneFillModel` (`PLANE_ZONE_CLEARANCE`
    default when None/NaN; non-negative finite float; Codex L2)."""
    if raw_val is None:
        return default_val
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        return default_val
    if math.isnan(v) or v < 0.0:
        return default_val
    return v


def _higher_prio_foreign_zones_for(
    pours, z, z_base_clr: float, nc_map: Optional[Dict[int, float]] = None,
    *, pcb_data=None, hole_clearance: Optional[float] = None,
) -> tuple:
    """Return `(oz_poly, oz_holes, oz_clr, oz_fm)` tuples for every foreign pour zone on
    `z.layer` with strictly higher `priority` than `z` (matching KiCad &
    `ZoneFillModel._higher_prio_zones`, #57; Codex H4/L2).
    When `pcb_data` is given, evaluates `ZoneFillModel(pcb_data, oz).kept_fill()` so
    higher-priority zones with zero retained copper (wholly inside clearance or
    island-removed) are omitted."""
    from routing_defaults import PLANE_ZONE_CLEARANCE
    zlayer = getattr(z, 'layer', None)
    znet = getattr(z, 'net_id', None) or 0
    zprio = int(getattr(z, 'priority', 0) or 0)
    nc = nc_map or {}
    zb = _sanitize_zone_clr(z_base_clr, 0.0)
    out = []
    for oz in (pours or ()):
        if oz is z or getattr(oz, 'layer', None) != zlayer:
            continue
        oz_net = getattr(oz, 'net_id', None) or 0
        if oz_net == znet:
            continue
        if int(getattr(oz, 'priority', 0) or 0) <= zprio:
            continue
        oz_poly = getattr(oz, 'polygon', None)
        if not oz_poly or len(oz_poly) < 3:
            continue
        oz_holes = tuple(h for h in (getattr(oz, 'holes', None) or ()) if h and len(h) >= 3)
        oz_zclr = _sanitize_zone_clr(getattr(oz, 'clearance', None), float(PLANE_ZONE_CLEARANCE))
        oz_nc = _sanitize_zone_clr(nc.get(oz_net, 0.0), 0.0)
        oz_clr = max(zb, oz_zclr, oz_nc)
        oz_fm_kf = None
        if pcb_data is not None and getattr(pcb_data, 'board_info', None) is not None:
            try:
                from plane_fill_model import ZoneFillModel as _HPZFM, kept_fill as _pfm_kept_fill
                _cand = _HPZFM(
                    pcb_data, oz, net_clearances=nc, hole_clearance=hole_clearance
                )
                if getattr(_cand, 'ok', False):
                    _raw_fill = _cand.labels > 0
                    if not _raw_fill.any():
                        continue  # Zero surviving copper after clearance + min_thickness (H4)
                    _kf = _pfm_kept_fill(pcb_data, oz, _cand)
                    # KiCad keeps a zone's fill when ALL islands are unanchored (e.g. 0 pads inside);
                    # when anchored islands exist, kept_fill drops only unanchored islands.
                    oz_fm_kf = (_cand, _kf if (_kf is not None and _kf.any()) else _raw_fill)
            except Exception:
                oz_fm_kf = None
        out.append((oz_poly, oz_holes, oz_clr, oz_fm_kf))
    return tuple(out)


def _norm_hp_zone_item(item):
    """Normalize 3-tuple `(poly, holes, clr)` or 4-tuple `(poly, holes, clr, oz_fm)`."""
    if len(item) >= 4:
        return item[0], item[1], item[2], item[3]
    return item[0], item[1], item[2], None


def _eval_hp_zone_blocked_grid(
    p, hp_zones, ax: np.ndarray, ay: np.ndarray, step: float, extra_r: float
) -> Optional[np.ndarray]:
    """Compute exact `(len(ay), len(ax))` boolean mask of cells blocked by active
    higher-priority foreign zones' ACTUAL retained copper (outside `p`'s clearance
    halo, or sampled from `oz_fm.kept_fill()` when available) dilated by
    `oz_clr + extra_r` (Wave 80 Codex H2/H4/M1/M2/L2 fix)."""
    if not hp_zones or ax.size == 0 or ay.size == 0:
        return None
    bx0, bx1 = float(ax[0]), float(ax[-1])
    by0, by1 = float(ay[0]), float(ay[-1])
    active = []
    for item in hp_zones:
        hp_p, hp_h, hp_c, oz_fm = _norm_hp_zone_item(item)
        hc_val = _sanitize_zone_clr(hp_c, 0.20)
        if not math.isfinite(hc_val):
            active.append((hp_p, hp_h, float('inf'), oz_fm))
            continue
        hm = hc_val + max(0.0, float(extra_r)) + step
        if not _box_disjoint_from_ring(bx0 - hm, by0 - hm, bx1 + hm, by1 + hm, hp_p):
            active.append((hp_p, hp_h, hc_val, oz_fm))
    if not active:
        return None

    ny, nx = ay.size, ax.size
    out_blk = np.zeros((ny, nx), dtype=bool)
    xx, yy = np.meshgrid(ax, ay)
    p_sdf = None

    try:
        from grid_router import points_in_polygon_mask_rs as _pip_rs
    except ImportError:
        _pip_rs = None
    try:
        from plane_fill_model import _dilate_disc as _pfm_dilate_disc
    except Exception:
        _pfm_dilate_disc = None

    def _pip_mask(ring, gx_arr, gy_arr):
        if _pip_rs is not None:
            try:
                xf = np.ascontiguousarray(gx_arr.ravel(), dtype=np.float64)
                yf = np.ascontiguousarray(gy_arr.ravel(), dtype=np.float64)
                return np.asarray(
                    _pip_rs(xf, yf, np.ascontiguousarray(ring, dtype=np.float64)),
                    dtype=bool,
                ).reshape(gx_arr.shape)
            except Exception:
                pass
        from obstacle_map import point_in_polygon as _pip_py
        res = np.zeros(gx_arr.shape, dtype=bool)
        for jj in range(gx_arr.shape[0]):
            for ii in range(gx_arr.shape[1]):
                res[jj, ii] = _pip_py(float(gx_arr[jj, ii]), float(gy_arr[jj, ii]), ring)
        return res

    for hp_p, hp_h, hc_val, oz_fm in active:
        if not math.isfinite(hc_val):
            # Infinite clearance: any point outside p's finite pad -> no copper can survive inside p's halo,
            # so oz itself has zero copper anywhere within finite distance of p!
            continue
        dil_r = max(0.0, hc_val + max(0.0, float(extra_r)) - _AUDIT_EPS)
        # Pad the temporary raster by `pad_cells` so copper just outside `[bx0,bx1]x[by0,by1]`
        # still dilates accurately into the interior of the grid!
        pad_cells = min(120, int(math.ceil(dil_r / step)) + 2) if dil_r > 0.0 else 0
        if pad_cells > 0:
            pax = np.concatenate([
                ax[0] - np.arange(pad_cells, 0, -1, dtype=np.float64) * step,
                ax,
                ax[-1] + np.arange(1, pad_cells + 1, dtype=np.float64) * step,
            ])
            pay = np.concatenate([
                ay[0] - np.arange(pad_cells, 0, -1, dtype=np.float64) * step,
                ay,
                ay[-1] + np.arange(1, pad_cells + 1, dtype=np.float64) * step,
            ])
            pxx, pyy = np.meshgrid(pax, pay)
        else:
            pax, pay = ax, ay
            pxx, pyy = xx, yy

        hp_cu = None
        if isinstance(oz_fm, tuple) and len(oz_fm) == 2 and oz_fm[0] is not None and oz_fm[1] is not None:
            _fm_o, kf = oz_fm
            if not kf.any():
                continue
            fi = np.floor((pax - _fm_o.x0) / _fm_o.cell).astype(np.int64)
            fj = np.floor((pay - _fm_o.y0) / _fm_o.cell).astype(np.int64)
            in_i = (fi >= 0) & (fi < _fm_o.nx)
            in_j = (fj >= 0) & (fj < _fm_o.ny)
            hp_cu = np.zeros((pay.size, pax.size), dtype=bool)
            if in_i.any() and in_j.any():
                hp_cu[np.ix_(in_j, in_i)] = kf[np.ix_(fi[in_i], fj[in_j])].T
        else:
            hp_cu = _pip_mask(hp_p, pxx, pyy)
            for hh in (hp_h or ()):
                if not _box_disjoint_from_ring(float(pax[0]), float(pay[0]), float(pax[-1]), float(pay[-1]), hh):
                    hp_cu &= ~_pip_mask(hh, pxx, pyy)
            if hp_cu.any():
                if pad_cells == 0:
                    if p_sdf is None:
                        p_sdf = _raster_pad_sdf_grid(xx, yy, p, include_drill=False)
                    hp_cu &= (p_sdf >= hc_val - _AUDIT_EPS)
                else:
                    ps_p = _raster_pad_sdf_grid(pxx, pyy, p, include_drill=False)
                    hp_cu &= (ps_p >= hc_val - _AUDIT_EPS)

        if not hp_cu.any():
            continue

        if dil_r > 0.0:
            r_cells = dil_r / step
            if _pfm_dilate_disc is not None and r_cells <= 128.0:
                dil = _pfm_dilate_disc(hp_cu, r_cells)
            else:
                k = int(math.floor(r_cells))
                dil = hp_cu.copy()
                r2c = r_cells * r_cells
                ph, pw = hp_cu.shape
                for dj in range(-k, k + 1):
                    for di in range(-k, k + 1):
                        if (di == 0 and dj == 0) or di * di + dj * dj > r2c:
                            continue
                        sj0, sj1 = max(0, -dj), min(ph, ph - dj)
                        si0, si1 = max(0, -di), min(pw, pw - di)
                        dj0, dj1 = max(0, dj), min(ph, ph + dj)
                        di0, di1 = max(0, di), min(pw, pw + di)
                        if sj0 < sj1 and si0 < si1:
                            dil[dj0:dj1, di0:di1] |= hp_cu[sj0:sj1, si0:si1]
        else:
            dil = hp_cu

        if pad_cells > 0:
            out_blk |= dil[pad_cells:pad_cells + ny, pad_cells:pad_cells + nx]
        else:
            out_blk |= dil
    return out_blk if out_blk.any() else None


def _ring_edges_in_box(ring, bx0: float, by0: float, bx1: float, by1: float, r_eff: float) -> list:
    """Return `(x0, y0, x1, y1, r_eff, r_eff**2)` tuples for polygon ring edges whose
    inflated bbox intersects `[bx0, bx1] x [by0, by1]` (Wave 80 edge erosion)."""
    if not ring or len(ring) < 2 or r_eff <= 0.0 or not math.isfinite(r_eff):
        return []
    r2 = r_eff ** 2
    ex0, ey0, ex1, ey1 = bx0 - r_eff, by0 - r_eff, bx1 + r_eff, by1 + r_eff
    out = []
    n_pts = len(ring)
    x0, y0 = float(ring[n_pts - 1][0]), float(ring[n_pts - 1][1])
    for i in range(n_pts):
        x1, y1 = float(ring[i][0]), float(ring[i][1])
        if (max(x0, x1) >= ex0 and min(x0, x1) <= ex1
                and max(y0, y1) >= ey0 and min(y0, y1) <= ey1):
            out.append((x0, y0, x1, y1, r_eff, r2))
        x0, y0 = x1, y1
    return out


def _fm_landing_comp(fm, x: float, y: float) -> int:
    """Return surviving `ZoneFillModel` component id (>0) at or immediately
    adjacent (<= 1 cell) to landing point `(x, y)`, or 0 if pour eroded away."""
    if fm is None or not getattr(fm, 'ok', False):
        return -1
    i = int((x - fm.x0) / fm.cell)
    j = int((y - fm.y0) / fm.cell)
    if 0 <= i < fm.nx and 0 <= j < fm.ny:
        c = int(fm.labels[i, j])
        if c > 0:
            return c
    best_c = 0
    best_d2 = (fm.cell * 1.05) ** 2
    i0 = max(0, i - 1)
    i1 = min(fm.nx, i + 2)
    j0 = max(0, j - 1)
    j1 = min(fm.ny, j + 2)
    for ii in range(i0, i1):
        cx = fm.x0 + (ii + 0.5) * fm.cell
        dx = cx - x
        for jj in range(j0, j1):
            c = int(fm.labels[ii, jj])
            if c <= 0:
                continue
            cy = fm.y0 + (jj + 0.5) * fm.cell
            d2 = dx * dx + (cy - y) ** 2
            if d2 <= best_d2:
                best_d2 = d2
                best_c = c
    return best_c


def _valid_rect_from_bounds(bounds):
    """Return `((x0,y0),(x1,y0),(x1,y1),(x0,y1))` iff `bounds` has 4 finite numbers with x1>x0, y1>y0 (Codex L1)."""
    if bounds is None:
        return None
    try:
        if len(bounds) != 4:
            return None
        bx0, by0, bx1, by1 = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    except (TypeError, ValueError, IndexError):
        return None
    if not (math.isfinite(bx0) and math.isfinite(by0) and math.isfinite(bx1) and math.isfinite(by1)):
        return None
    if not (bx1 > bx0 and by1 > by0):
        return None
    return ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1))


def _board_outline_and_cutouts(board_info):
    """Extract valid `(outer_polys_tuple, cutout_polys_tuple)` from `board_info` (Codex H5/L1;
    Wave 80: fall back to `board_edge_geometry` / finite `board_bounds` for `gr_rect` boards)."""
    if board_info is None:
        return (), ()
    raw_outs = getattr(board_info, 'board_outlines', None) or ()
    outers = tuple(o for o in raw_outs if o and len(o) >= 3)
    if not outers:
        outer = getattr(board_info, 'board_outline', None)
        if outer and len(outer) >= 3:
            outers = (outer,)
    if not outers:
        try:
            from check_drc import board_edge_geometry
            eg_rings = board_edge_geometry(board_info)[1]
            if eg_rings:
                outers = tuple(r for r in eg_rings if r and len(r) >= 3)
        except Exception:
            pass
    if not outers:
        for attr in ('parent_board_bounds', 'board_bounds'):
            rect = _valid_rect_from_bounds(getattr(board_info, attr, None))
            if rect is not None:
                outers = (rect,)
                break
    raw_cuts = getattr(board_info, 'board_cutouts', None) or ()
    cutouts = tuple(c for c in raw_cuts if c and len(c) >= 3)
    return outers, cutouts


def _board_milled_contours(board_info) -> tuple:
    """Return valid milled inner Edge.Cuts rings from `board_info.board_edge_contours` (Codex H5)."""
    if board_info is None:
        return ()
    raw = getattr(board_info, 'board_edge_contours', None) or ()
    return tuple(r for r in raw if r and len(r) >= 3)


def _norm_board_outlines(board_outline):
    """Accept either a single polygon ring or a tuple/list of rings."""
    if not board_outline:
        return ()
    first = board_outline[0]
    if (isinstance(first, (tuple, list)) and len(first) == 2
            and isinstance(first[0], (int, float))):
        return (board_outline,) if len(board_outline) >= 3 else ()
    return tuple(o for o in board_outline if o and len(o) >= 3)


def _fm_has_connected_near(fm, x: float, y: float, connected_comps) -> bool:
    """True iff `fm` has a cell in `connected_comps` at or adjacent (±1 cell) to `(x, y)`."""
    if fm is None or not getattr(fm, 'ok', False) or not connected_comps:
        return False
    i0 = int(math.floor((x - fm.x0) / fm.cell))
    j0 = int(math.floor((y - fm.y0) / fm.cell))
    nx, ny = fm.nx, fm.ny
    for ii in range(max(0, i0 - 1), min(nx, i0 + 2)):
        for jj in range(max(0, j0 - 1), min(ny, j0 + 2)):
            if int(fm.labels[ii, jj]) in connected_comps:
                return True
    return False


def _clip_seg_to_box(x0: float, y0: float, x1: float, y1: float,
                     xmin: float, ymin: float, xmax: float, ymax: float):
    """Liang-Barsky clip of segment `(x0,y0)-(x1,y1)` to `[xmin,xmax]x[ymin,ymax]`."""
    dx = x1 - x0
    dy = y1 - y0
    t0, t1 = 0.0, 1.0
    for p_val, q_val in (
        (-dx, x0 - xmin),
        (dx, xmax - x0),
        (-dy, y0 - ymin),
        (dy, ymax - y0),
    ):
        if abs(p_val) <= 1e-12:
            if q_val < 0.0:
                return None
        else:
            r = q_val / p_val
            if p_val < 0.0:
                if r > t1:
                    return None
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return None
                if r < t1:
                    t1 = r
    return (x0 + t0 * dx, y0 + t0 * dy, x0 + t1 * dx, y0 + t1 * dy)


def _count_pad_clear_spokes(
    p,
    poly,
    holes,
    t_gap: float,
    t_bw: float,
    z_clr: float,
    z_min_th: float,
    z_angle,
    near_segs,
    near_vias,
    near_pads,
    *,
    znet: int = 0,
    net_clearances: Optional[Dict[int, float]] = None,
    hole_clearance: float = 0.0,
    fill_model=None,
    pour_keepouts: Sequence = (),
    board_outline=None,
    board_cutouts: Sequence = (),
    edge_clearance: float = 0.0,
    higher_prio_zones: Sequence = (),
    board_milled_contours: Sequence = (),
):
    """Count how many of pad `p`'s 4 thermal spokes survive across `t_gap` AND
    land in surviving pour copper of width >= `z_min_th` without being severed by
    foreign copper, NPTH/PTH drills, keepouts (with holes), or zone
    boundaries/cutouts (GitHub #41, Codex H8/M4/M5/M6/M9).
    Returns `(clear_spokes, clear_tips)`."""
    from obstacle_map import point_in_polygon

    rays = _pad_spoke_rays(p, t_gap, z_angle=z_angle)
    spoke_half = max(0.0, float(t_bw)) * 0.5
    min_th = max(0.05, float(z_min_th or 0.20))
    # M5: enforce full zone min_thickness (never cap min_th/2 below t_bw/4)
    min_fiber_half = min(spoke_half, max(0.04, min_th * 0.5))
    lat_off = max(0.0, spoke_half - min_fiber_half)
    offsets = (0.0,) if lat_off <= 1e-6 else (0.0, -lat_off, lat_off)
    landing_ext = min_th * 0.5

    nc = net_clearances or {}
    z_base_clr = max(float(z_clr), float(nc.get(znet, 0.0)))
    hc = max(0.0, float(hole_clearance or 0.0))
    fm_ok = fill_model is not None and getattr(fill_model, 'ok', False)

    norm_kos = []
    for item in (pour_keepouts or ()):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], (tuple, list)):
            norm_kos.append(item)
        else:
            norm_kos.append((item, ()))

    # Wave 80 (Codex H2/H4/M2/L2): precompute exact local higher-priority foreign copper
    # obstacle masks on a fine 0.04mm grid around pad `p`'s 4 spokes (only when a higher-prio
    # zone actually overlaps `p`'s spoke bbox — zero cost on single-zone layers like In1.Cu!).
    _hp_spoke_blk = None
    _hp_land_blk = None
    _hp_gx0 = _hp_gy0 = _hp_step = 0.0
    _hp_nx = _hp_ny = 0
    if higher_prio_zones:
        _gx_p, _gy_p = float(p.global_x), float(p.global_y)
        _hx_p, _hy_p = _pad_copper_half_extents(p)
        _rad_sp = max(_hx_p, _hy_p) + max(float(t_gap), 0.05) + landing_ext + spoke_half + 0.25
        _hp_step = 0.04
        _hn_sp = int(math.ceil(_rad_sp / _hp_step))
        _hp_ax = _gx_p + np.arange(-_hn_sp, _hn_sp + 1, dtype=np.float64) * _hp_step
        _hp_ay = _gy_p + np.arange(-_hn_sp, _hn_sp + 1, dtype=np.float64) * _hp_step
        _hp_spoke_blk = _eval_hp_zone_blocked_grid(p, higher_prio_zones, _hp_ax, _hp_ay, _hp_step, min_fiber_half)
        if _hp_spoke_blk is not None:
            _hp_land_blk = _eval_hp_zone_blocked_grid(p, higher_prio_zones, _hp_ax, _hp_ay, _hp_step, landing_ext)
            if _hp_land_blk is None:
                _hp_land_blk = _hp_spoke_blk
            _hp_gx0, _hp_gy0 = float(_hp_ax[0]), float(_hp_ay[0])
            _hp_nx, _hp_ny = _hp_ax.size, _hp_ay.size

    clear_spokes = 0
    clear_tips: List[Tuple[float, float]] = []
    for ax, ay, bx, by, ux, uy in rays:
        px_n, py_n = -uy, ux
        spoke_ok = False
        tip_ok = None
        for off in offsets:
            fax = ax + px_n * off
            fay = ay + py_n * off
            fbx = bx + px_n * off + ux * landing_ext
            fby = by + py_n * off + uy * landing_ext
            mx, my = (fax + fbx) * 0.5, (fay + fby) * 0.5
            # Continuous containment + segment-to-ring distance checks (Codex M6)
            if not (point_in_polygon(fbx, fby, poly) and point_in_polygon(mx, my, poly)):
                continue
            if holes and any(
                point_in_polygon(fbx, fby, h) or point_in_polygon(mx, my, h)
                for h in holes
            ):
                continue
            if _seg_to_ring_dist(fax, fay, fbx, fby, poly) < min_fiber_half - _AUDIT_EPS:
                continue
            if _poly_boundary_dist(fbx, fby, poly) < landing_ext - _AUDIT_EPS:
                continue
            if holes and any(
                _seg_to_ring_dist(fax, fay, fbx, fby, h) < min_fiber_half - _AUDIT_EPS
                or _poly_boundary_dist(fbx, fby, h) < landing_ext - _AUDIT_EPS
                for h in holes
            ):
                continue
            if norm_kos and any(
                _seg_hits_keepout(fax, fay, fbx, fby, kp, kh, max(min_fiber_half, landing_ext))
                for kp, kh in norm_kos
            ):
                continue
            _edge_clr = max(0.0, float(edge_clearance or 0.0))
            _bo_rings = _norm_board_outlines(board_outline)
            if _bo_rings:
                if not (
                    any(point_in_polygon(fbx, fby, bo) for bo in _bo_rings)
                    and any(point_in_polygon(mx, my, bo) for bo in _bo_rings)
                ):
                    continue
                if any(
                    _seg_to_ring_dist(fax, fay, fbx, fby, bo) < _edge_clr + min_fiber_half - _AUDIT_EPS
                    or _poly_boundary_dist(fbx, fby, bo) < _edge_clr + landing_ext - _AUDIT_EPS
                    for bo in _bo_rings
                ):
                    continue
            if board_cutouts and any(
                point_in_polygon(fbx, fby, bc)
                or point_in_polygon(mx, my, bc)
                or _seg_to_ring_dist(fax, fay, fbx, fby, bc) < _edge_clr + min_fiber_half - _AUDIT_EPS
                or _poly_boundary_dist(fbx, fby, bc) < _edge_clr + landing_ext - _AUDIT_EPS
                for bc in board_cutouts
            ):
                continue
            if board_milled_contours and any(
                _seg_to_ring_dist(fax, fay, fbx, fby, mc) < _edge_clr + min_fiber_half - _AUDIT_EPS
                or _poly_boundary_dist(fbx, fby, mc) < _edge_clr + landing_ext - _AUDIT_EPS
                for mc in board_milled_contours
            ):
                continue
            if _hp_spoke_blk is not None:
                _hp_blk = False
                _fi_end = int(round((fbx - _hp_gx0) / _hp_step))
                _fj_end = int(round((fby - _hp_gy0) / _hp_step))
                if 0 <= _fi_end < _hp_nx and 0 <= _fj_end < _hp_ny and _hp_land_blk[_fj_end, _fi_end]:
                    _hp_blk = True
                else:
                    _flen = math.hypot(fbx - fax, fby - fay)
                    _n_sp = max(2, int(math.ceil(_flen / 0.02)))
                    for _si in range(_n_sp + 1):
                        _tf = _si / _n_sp
                        _sx = fax + (fbx - fax) * _tf
                        _sy = fay + (fby - fay) * _tf
                        _fi = int(round((_sx - _hp_gx0) / _hp_step))
                        _fj = int(round((_sy - _hp_gy0) / _hp_step))
                        if 0 <= _fi < _hp_nx and 0 <= _fj < _hp_ny and _hp_spoke_blk[_fj, _fi]:
                            _hp_blk = True
                            break
                if _hp_blk:
                    continue
            # GitHub #41: ZoneFillModel is conservatively eroded for routing safety
            # and can pinch narrow 0.25-0.35mm 2.54mm-header bridges to 0 that KiCad
            # fills cleanly. Exact continuous checks above/below govern local spoke
            # survival; fill_model is consulted for global isolated-island identity.
            blocked = False
            for s in near_segs:
                s_clr = max(z_base_clr, float(nc.get(getattr(s, 'net_id', 0), 0.0)))
                if _seg_seg_dist(fax, fay, fbx, fby, s.start_x, s.start_y,
                                 s.end_x, s.end_y) < min_fiber_half + float(s.width or 0.0) * 0.5 + s_clr - _AUDIT_EPS:
                    blocked = True
                    break
            if not blocked:
                for v, vr in near_vias:
                    v_clr = max(z_base_clr, float(nc.get(getattr(v, 'net_id', 0), 0.0)))
                    v_dr = float(getattr(v, 'drill', 0.0) or 0.0) * 0.5
                    if _pt_seg_dist(v.x, v.y, fax, fay, fbx, fby) < min_fiber_half + max(vr + v_clr, v_dr + max(v_clr, hc)) - _AUDIT_EPS:
                        blocked = True
                        break
            if not blocked:
                for op in near_pads:
                    op_nid = getattr(op, 'net_id', 0) or 0
                    op_ptype = getattr(op, 'pad_type', '') or ''
                    op_local = float(getattr(op, 'local_clearance', 0.0) or 0.0)
                    # Codex M9: match ZoneFillModel NPTH vs PTH hole clearance rules
                    if op_ptype == 'np_thru_hole':
                        eff_clr = max(hc, op_local)
                        if _seg_to_pad_obstacle_dist(fax, fay, fbx, fby, op) < min_fiber_half + eff_clr - _AUDIT_EPS:
                            blocked = True
                            break
                    else:
                        op_clr = max(z_base_clr, float(nc.get(op_nid, 0.0)), op_local)
                        if _seg_to_pad_dist(fax, fay, fbx, fby, op) < min_fiber_half + op_clr - _AUDIT_EPS:
                            blocked = True
                            break
                        if float(getattr(op, 'drill', 0.0) or 0.0) > 0.0:
                            from kicad_parser import pad_drill_capsule
                            (dx0, dy0), (dx1, dy1), dr = pad_drill_capsule(op)
                            if dr > 0.0:
                                if abs(dx1 - dx0) <= 1e-9 and abs(dy1 - dy0) <= 1e-9:
                                    d_hole = max(0.0, _pt_seg_dist(dx0, dy0, fax, fay, fbx, fby) - dr)
                                else:
                                    d_hole = max(0.0, _seg_seg_dist(fax, fay, fbx, fby, dx0, dy0, dx1, dy1) - dr)
                                if d_hole < min_fiber_half + max(op_clr, hc) - _AUDIT_EPS:
                                    blocked = True
                                    break
            if not blocked:
                spoke_ok = True
                tip_ok = (fbx, fby)
                break
        if spoke_ok:
            clear_spokes += 1
            if tip_ok is not None:
                clear_tips.append(tip_ok)
    return clear_spokes, clear_tips

def _pad_has_direct_track(p, segs, min_exit_mm: float = 0.05) -> bool:
    """True iff a connected same-net track component in `segs` makes true copper
    contact with pad `p` (<= sw_half + 1e-4 mm, no air-gap acceptance) AND
    exits at least `min_exit_mm` beyond pad `p`'s copper boundary (Codex H7)."""
    if not segs:
        return False
    seeds = []
    valid = []
    for s in segs:
        if math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) <= 1e-4:
            continue
        idx = len(valid)
        valid.append(s)
        sw_half = float(s.width or 0.0) * 0.5
        if _seg_to_pad_dist(s.start_x, s.start_y, s.end_x, s.end_y, p) <= sw_half + 1e-4:
            seeds.append(idx)
    if not seeds:
        return False
    visited = set(seeds)
    stack = list(seeds)
    while stack:
        ci = stack.pop()
        cs = valid[ci]
        d0 = _seg_to_pad_dist(cs.start_x, cs.start_y, cs.start_x, cs.start_y, p)
        d1 = _seg_to_pad_dist(cs.end_x, cs.end_y, cs.end_x, cs.end_y, p)
        if max(d0, d1) > min_exit_mm:
            return True
        c_hw = float(cs.width or 0.0) * 0.5
        for ni, ns in enumerate(valid):
            if ni in visited or ns.layer != cs.layer:
                continue
            n_hw = float(ns.width or 0.0) * 0.5
            if _seg_seg_dist(cs.start_x, cs.start_y, cs.end_x, cs.end_y,
                             ns.start_x, ns.start_y, ns.end_x, ns.end_y) <= c_hw + n_hw + 1e-3:
                visited.add(ni)
                stack.append(ni)
    return False


def _fm_copper_comps_disk(fm, x: float, y: float, radius: float) -> set:
    """Return the set of all `ZoneFillModel` component IDs genuinely overlapped
    by a copper disk of radius `radius` centered at `(x, y)` (Codex M1).
    Never widens beyond `radius`, preventing across-the-wall false anchoring."""
    out = set()
    c0 = fm.query_component(x, y, 0.0)
    if c0 and c0 > 0:
        out.add(c0)
    if radius <= 1e-6:
        return out
    step = max(float(getattr(fm, 'cell', 0.2) or 0.2) * 0.5, 0.05)
    n = min(12, max(1, int(math.ceil(radius / step))))
    r2 = radius * radius + 1e-9
    for ix in range(-n, n + 1):
        dx = (ix / n) * radius
        dx2 = dx * dx
        if dx2 > r2:
            continue
        for iy in range(-n, n + 1):
            dy = (iy / n) * radius
            if dx2 + dy * dy <= r2:
                c = fm.query_component(x + dx, y + dy, 0.0)
                if c and c > 0:
                    out.add(c)
    return out


def _fm_copper_comps_pad(fm, pad) -> set:
    """Return all `ZoneFillModel` component IDs genuinely overlapped by `pad`'s
    copper shape (handling rotated, rectangular, oval, and circular pads; Codex M1)."""
    gx, gy = float(pad.global_x), float(pad.global_y)
    sx = float(getattr(pad, 'size_x', 0.0) or 0.0) * 0.5
    sy = float(getattr(pad, 'size_y', 0.0) or 0.0) * 0.5
    if sx <= 1e-6 and sy <= 1e-6:
        return _fm_copper_comps_disk(fm, gx, gy, 0.0)
    shape = str(getattr(pad, 'shape', 'circle') or 'circle').lower()
    if shape == 'circle' or abs(sx - sy) <= 1e-6 and shape == 'oval':
        return _fm_copper_comps_disk(fm, gx, gy, max(sx, sy))
    rot = math.radians(float(getattr(pad, 'rotation', 0.0) or 0.0))
    cr, sr = math.cos(rot), math.sin(rot)
    step = max(float(getattr(fm, 'cell', 0.2) or 0.2) * 0.5, 0.05)
    nx = min(12, max(1, int(math.ceil(sx / step))))
    ny = min(12, max(1, int(math.ceil(sy / step))))
    out = set()
    c0 = fm.query_component(gx, gy, 0.0)
    if c0 and c0 > 0:
        out.add(c0)
    is_oval = (shape == 'oval')
    for ix in range(-nx, nx + 1):
        lx = (ix / nx) * sx if sx > 1e-6 else 0.0
        for iy in range(-ny, ny + 1):
            ly = (iy / ny) * sy if sy > 1e-6 else 0.0
            if is_oval:
                if sx >= sy:
                    cap = sx - sy
                    dx_c = max(0.0, abs(lx) - cap)
                    if dx_c * dx_c + ly * ly > sy * sy + 1e-9:
                        continue
                else:
                    cap = sy - sx
                    dy_c = max(0.0, abs(ly) - cap)
                    if lx * lx + dy_c * dy_c > sx * sx + 1e-9:
                        continue
            wx = gx + lx * cr - ly * sr
            wy = gy + lx * sr + ly * cr
            c = fm.query_component(wx, wy, 0.0)
            if c and c > 0:
                out.add(c)
    return out


def _fm_exact_copper_comp(fm, x: float, y: float, radius: float) -> Optional[int]:
    """Back-compat single-component helper backed by `_fm_copper_comps_disk`."""
    cs = _fm_copper_comps_disk(fm, x, y, radius)
    return min(cs) if cs else 0


def _ring_finite_bbox(ring):
    """Return `(x0, y0, x1, y1)` if `ring` has >=3 finite 2D points within 1e9 mm, else None.
    Handles NumPy arrays cleanly and rejects 3-tuple points or extreme coords (Codex L3/L4)."""
    if ring is None:
        return None
    try:
        m = len(ring)
    except TypeError:
        return None
    if m < 3:
        return None
    x0 = y0 = float('inf')
    x1 = y1 = float('-inf')
    _isf = math.isfinite
    for pt in ring:
        try:
            if len(pt) != 2:
                return None
            px = float(pt[0])
            py = float(pt[1])
        except (TypeError, ValueError, IndexError):
            return None
        if not (_isf(px) and _isf(py)) or abs(px) > 1e9 or abs(py) > 1e9:
            return None
        if px < x0:
            x0 = px
        if px > x1:
            x1 = px
        if py < y0:
            y0 = py
        if py > y1:
            y1 = py
    return (x0, y0, x1, y1)


def _box_disjoint_from_ring(bx0: float, by0: float, bx1: float, by1: float, ring) -> bool:
    bb = _ring_finite_bbox(ring)
    if bb is None:
        return False
    return bb[2] < bx0 - 1e-6 or bb[0] > bx1 + 1e-6 or bb[3] < by0 - 1e-6 or bb[1] > by1 + 1e-6


def _box_strictly_inside_ring(
    bx0: float, by0: float, bx1: float, by1: float, cx: float, cy: float, ring
) -> bool:
    """True iff the closed box `[bx0, bx1] x [by0, by1]` lies strictly inside `ring`
    with >=1e-6 mm margin from every ring edge (so all grid cells in the box are
    guaranteed inside without running 58k-point PIP)."""
    bb = _ring_finite_bbox(ring)
    if bb is None:
        return False
    eps = 1e-6
    if not (bx0 > bb[0] + eps and bx1 < bb[2] - eps and by0 > bb[1] + eps and by1 < bb[3] - eps):
        return False
    from obstacle_map import point_in_polygon
    if not point_in_polygon(cx, cy, ring):
        return False
    ex0, ey0, ex1, ey1 = bx0 - eps, by0 - eps, bx1 + eps, by1 + eps
    m = len(ring)
    px0, py0 = float(ring[m - 1][0]), float(ring[m - 1][1])
    for k in range(m):
        px1, py1 = float(ring[k][0]), float(ring[k][1])
        if _clip_seg_to_box(px0, py0, px1, py1, ex0, ey0, ex1, ey1) is not None:
            return False
        px0, py0 = px1, py1
    return True


def _ring_immutable_snapshot(ring):
    """Exact immutable vertex snapshot for cache keys (Codex H2)."""
    if ring is None:
        return None
    try:
        return tuple((float(pt[0]), float(pt[1])) for pt in ring)
    except Exception:
        return id(ring)


def _crop_pad_sdf_bounds(op, gx: float, gy: float, step: float, half_n: int, n: int,
                         r_extra: float, include_drill: bool = True):
    """Tight `(j0, j1, i0, i1)` sub-slice covering pad `op` + `r_extra` (with 2-cell slack)."""
    try:
        if not (math.isfinite(step) and step >= 1e-12):
            return 0, n, 0, n
        cx = float(op.global_x)
        cy = float(op.global_y)
        hx, hy = _pad_copper_half_extents(op)
        pr = math.hypot(hx, hy)
        min_x = cx - pr
        max_x = cx + pr
        min_y = cy - pr
        max_y = cy + pr
        if include_drill and float(getattr(op, 'drill', 0.0) or 0.0) > 0.0:
            from kicad_parser import pad_drill_capsule
            (dx0, dy0), (dx1, dy1), dr = pad_drill_capsule(op)
            if dr > 0.0:
                if dx0 - dr < min_x:
                    min_x = dx0 - dr
                if dx0 + dr > max_x:
                    max_x = dx0 + dr
                if dx1 - dr < min_x:
                    min_x = dx1 - dr
                if dx1 + dr > max_x:
                    max_x = dx1 + dr
                if dy0 - dr < min_y:
                    min_y = dy0 - dr
                if dy0 + dr > max_y:
                    max_y = dy0 + dr
                if dy1 - dr < min_y:
                    min_y = dy1 - dr
                if dy1 + dr > max_y:
                    max_y = dy1 + dr
        pad_r = max(0.0, float(r_extra)) + step
        min_x -= pad_r
        max_x += pad_r
        min_y -= pad_r
        max_y += pad_r
        if not (math.isfinite(min_x) and math.isfinite(max_x)
                and math.isfinite(min_y) and math.isfinite(max_y)):
            return 0, n, 0, n
        inv_step = 1.0 / step
        if not math.isfinite(inv_step):
            return 0, n, 0, n
        fi0 = math.floor((min_x - gx) * inv_step) + half_n - 1
        fi1 = math.ceil((max_x - gx) * inv_step) + half_n + 2
        fj0 = math.floor((min_y - gy) * inv_step) + half_n - 1
        fj1 = math.ceil((max_y - gy) * inv_step) + half_n + 2
        if fi1 <= 0 or fi0 >= n or fj1 <= 0 or fj0 >= n:
            return 0, 0, 0, 0
        return int(max(0, fj0)), int(min(n, fj1)), int(max(0, fi0)), int(min(n, fi1))
    except Exception:
        return 0, n, 0, n


def _stamp_thermal_segs_vias(
    mask: np.ndarray,
    ax: np.ndarray,
    ay: np.ndarray,
    gx: float,
    gy: float,
    step: float,
    half_n: int,
    seg_tuples: list,
    circle_tuples: list,
    strict_lt: bool,
) -> bool:
    """Stamp `(x0, y0, x1, y1, r_eff, r2)` segments and `(cx, cy, r_eff, r2)` circles
    into boolean `(n, n)` `mask` in-place via Rust cropped rasterizer (with exact
    NumPy fallback). Uses pre-squared `r2 = r_eff ** 2` for bit-exact parity (Codex M6)
    and never partially mutates `mask` on invalid inputs (Codex M8)."""
    if not seg_tuples and not circle_tuples:
        return False
    try:
        from grid_router import stamp_thermal_box_obstacles_rs as _stamp_rs
    except ImportError:
        _stamp_rs = None
    if _stamp_rs is not None:
        try:
            return bool(_stamp_rs(
                mask.view(np.uint8), gx, gy, step, half_n,
                seg_tuples, circle_tuples, strict_lt,
            ))
        except Exception:
            pass
    # Exact NumPy fallback (matches original full-grid semantics even for non-finite/subnormal inputs)
    n = mask.shape[0]
    use_crop = math.isfinite(gx) and math.isfinite(gy) and math.isfinite(step) and step >= 1e-12
    inv_step = (1.0 / step) if use_crop else 0.0
    if use_crop and not math.isfinite(inv_step):
        use_crop = False
    any_new = False
    _isf = math.isfinite
    for x0, y0, x1, y1, r_eff, r2 in seg_tuples:
        if r_eff < 0.0 or r2 < 0.0 or (strict_lt and r2 == 0.0):
            continue
        if use_crop and _isf(x0) and _isf(y0) and _isf(x1) and _isf(y1) and _isf(r_eff):
            min_x = min(x0, x1) - r_eff
            max_x = max(x0, x1) + r_eff
            min_y = min(y0, y1) - r_eff
            max_y = max(y0, y1) + r_eff
            fi0 = math.floor((min_x - gx) * inv_step) + half_n - 1
            fi1 = math.ceil((max_x - gx) * inv_step) + half_n + 2
            fj0 = math.floor((min_y - gy) * inv_step) + half_n - 1
            fj1 = math.ceil((max_y - gy) * inv_step) + half_n + 2
            i0 = int(max(0, min(n, fi0)))
            i1 = int(max(0, min(n, fi1)))
            j0 = int(max(0, min(n, fj0)))
            j1 = int(max(0, min(n, fj1)))
        else:
            i0, i1, j0, j1 = 0, n, 0, n
        if i0 >= i1 or j0 >= j1:
            continue
        sub_x = ax[i0:i1][None, :]
        sub_y = ay[j0:j1][:, None]
        vx, vy = x1 - x0, y1 - y0
        l2 = vx * vx + vy * vy
        if l2 <= 1e-18:
            d2 = (sub_x - x0) ** 2 + (sub_y - y0) ** 2
        else:
            t = np.clip(((sub_x - x0) * vx + (sub_y - y0) * vy) / l2, 0.0, 1.0)
            d2 = (sub_x - (x0 + t * vx)) ** 2 + (sub_y - (y0 + t * vy)) ** 2
        hit = (d2 < r2) if strict_lt else (d2 <= r2)
        sub_m = mask[j0:j1, i0:i1]
        if not any_new and bool((hit & ~sub_m).any()):
            any_new = True
        sub_m |= hit
    for cx, cy, r_eff, r2 in circle_tuples:
        if r_eff < 0.0 or r2 < 0.0 or (strict_lt and r2 == 0.0):
            continue
        if use_crop and _isf(cx) and _isf(cy) and _isf(r_eff):
            fi0 = math.floor((cx - r_eff - gx) * inv_step) + half_n - 1
            fi1 = math.ceil((cx + r_eff - gx) * inv_step) + half_n + 2
            fj0 = math.floor((cy - r_eff - gy) * inv_step) + half_n - 1
            fj1 = math.ceil((cy + r_eff - gy) * inv_step) + half_n + 2
            i0 = int(max(0, min(n, fi0)))
            i1 = int(max(0, min(n, fi1)))
            j0 = int(max(0, min(n, fj0)))
            j1 = int(max(0, min(n, fj1)))
        else:
            i0, i1, j0, j1 = 0, n, 0, n
        if i0 >= i1 or j0 >= j1:
            continue
        sub_x = ax[i0:i1][None, :]
        sub_y = ay[j0:j1][:, None]
        d2 = (sub_x - cx) ** 2 + (sub_y - cy) ** 2
        hit = (d2 < r2) if strict_lt else (d2 <= r2)
        sub_m = mask[j0:j1, i0:i1]
        if not any_new and bool((hit & ~sub_m).any()):
            any_new = True
        sub_m |= hit
    return any_new


def _build_thermal_box_state(
    p,
    clear_tips: List[Tuple[float, float]],
    poly,
    holes,
    t_gap: float,
    z_clr: float,
    z_min_th: float,
    box_foreign_segs,
    box_foreign_vias,
    box_foreign_pads,
    box_own_pads,
    box_own_vias,
    box_own_segs=None,
    *,
    znet: int = 0,
    net_clearances: Optional[Dict[int, float]] = None,
    hole_clearance: float = 0.0,
    fill_model=None,
    connected_comps=None,
    pour_keepouts: Sequence = (),
    board_outline=None,
    board_cutouts: Sequence = (),
    box_half_mm: Optional[float] = None,
    edge_clearance: float = 0.0,
    higher_prio_zones: Sequence = (),
    board_milled_contours: Sequence = (),
):
    """Build the local `(n, n)` thermal island raster state (moat, foreign obstacles,
    goal, polygon masks, optional `fm_grid_comp`) using cropped SDFs, Rust obstacle
    stamping, and polygon box-interior fast paths (Wave 78 / GitHub #56)."""
    fm_ok = fill_model is not None and getattr(fill_model, 'ok', False)
    gx, gy = float(p.global_x), float(p.global_y)
    if box_half_mm is None:
        max_tip_r = max((max(abs(tx - gx), abs(ty - gy)) for tx, ty in clear_tips), default=2.0)
        box_half_mm = min(14.0, max(6.0, max_tip_r + 2.0))
    step = 0.05 if box_half_mm <= 6.5 else 0.07
    half_n = int(math.ceil(box_half_mm / step))
    n = 2 * half_n + 1

    nc = net_clearances or {}
    z_base_clr = max(0.0, float(z_clr), float(nc.get(znet, 0.0)))
    hc = max(0.0, float(hole_clearance or 0.0))
    min_th = max(0.05, float(z_min_th or 0.20))
    throat_pad = max(0.0, min_th * 0.5 - 1e-4)

    ax = gx + np.arange(-half_n, half_n + 1, dtype=np.float64) * step
    ay = gy + np.arange(-half_n, half_n + 1, dtype=np.float64) * step
    bx0, bx1 = float(ax[0]), float(ax[-1])
    by0, by1 = float(ay[0]), float(ay[-1])

    # Cropped moat SDF for target pad p
    moat_thr = max(0.0, float(t_gap) - 0.5 * step)
    moat_blocked = np.zeros((n, n), dtype=bool)
    if moat_thr > 0.0:
        mj0, mj1, mi0, mi1 = _crop_pad_sdf_bounds(
            p, gx, gy, step, half_n, n, moat_thr, include_drill=False
        )
        if mj0 < mj1 and mi0 < mi1:
            mxx, myy = np.meshgrid(ax[mi0:mi1], ay[mj0:mj1])
            moat_blocked[mj0:mj1, mi0:mi1] = (
                _raster_pad_sdf_grid(mxx, myy, p, include_drill=False) < moat_thr
            )

    foreign_blocked = np.zeros((n, n), dtype=bool)
    f_seg_tuples = []
    for s in box_foreign_segs:
        s_clr = max(z_base_clr, float(nc.get(getattr(s, 'net_id', 0), 0.0)))
        r = max(0.0, float(s.width or 0.0) * 0.5 + s_clr + throat_pad - _AUDIT_EPS)
        f_seg_tuples.append((float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y), r, r ** 2))
    f_via_tuples = []
    for v, vr in box_foreign_vias:
        v_clr = max(z_base_clr, float(nc.get(getattr(v, 'net_id', 0), 0.0)))
        v_dr = float(getattr(v, 'drill', 0.0) or 0.0) * 0.5
        r = max(0.0, max(float(vr) + v_clr, v_dr + max(v_clr, hc)) + throat_pad - _AUDIT_EPS)
        f_via_tuples.append((float(v.x), float(v.y), r, r ** 2))
    if f_seg_tuples or f_via_tuples:
        _stamp_thermal_segs_vias(
            foreign_blocked, ax, ay, gx, gy, step, half_n,
            f_seg_tuples, f_via_tuples, strict_lt=True,
        )

    for op in box_foreign_pads:
        op_nid = getattr(op, 'net_id', 0) or 0
        op_ptype = getattr(op, 'pad_type', '') or ''
        op_local = float(getattr(op, 'local_clearance', 0.0) or 0.0)
        if op_ptype == 'np_thru_hole':
            op_clr = max(hc, op_local) + throat_pad
            pj0, pj1, pi0, pi1 = _crop_pad_sdf_bounds(
                op, gx, gy, step, half_n, n, op_clr, include_drill=True
            )
            if pj0 < pj1 and pi0 < pi1:
                pxx, pyy = np.meshgrid(ax[pi0:pi1], ay[pj0:pj1])
                d_fp = _raster_pad_sdf_grid(pxx, pyy, op, include_drill=True)
                foreign_blocked[pj0:pj1, pi0:pi1] |= (d_fp < op_clr - _AUDIT_EPS)
        else:
            op_clr = max(z_base_clr, float(nc.get(op_nid, 0.0)), op_local) + throat_pad
            has_dr = float(getattr(op, 'drill', 0.0) or 0.0) > 0.0
            drill_clr = max(op_clr, hc + throat_pad) if has_dr else op_clr
            pj0, pj1, pi0, pi1 = _crop_pad_sdf_bounds(
                op, gx, gy, step, half_n, n, max(op_clr, drill_clr), include_drill=has_dr
            )
            if pj0 < pj1 and pi0 < pi1:
                pxx, pyy = np.meshgrid(ax[pi0:pi1], ay[pj0:pj1])
                d_cu = _raster_pad_sdf_grid(pxx, pyy, op, include_drill=False)
                foreign_blocked[pj0:pj1, pi0:pi1] |= (d_cu < op_clr - _AUDIT_EPS)
                if has_dr:
                    d_dr = _raster_pad_sdf_grid(pxx, pyy, op, include_drill=True)
                    foreign_blocked[pj0:pj1, pi0:pi1] |= (d_dr < drill_clr - _AUDIT_EPS)

    fm_grid_comp = None
    if fm_ok:
        fi = np.floor((ax - fill_model.x0) / fill_model.cell).astype(np.int64)
        fj = np.floor((ay - fill_model.y0) / fill_model.cell).astype(np.int64)
        in_i = (fi >= 0) & (fi < fill_model.nx)
        in_j = (fj >= 0) & (fj < fill_model.ny)
        fm_grid_comp = np.zeros((n, n), dtype=np.int32)
        if in_i.any() and in_j.any():
            fm_grid_comp[np.ix_(in_j, in_i)] = fill_model.labels[
                np.ix_(fi[in_i], fj[in_j])
            ].T

    goal = np.zeros((n, n), dtype=bool)
    # Wave 80 (Codex H3 + M4): exact pad-shape SDF + (throat_pad + step) contact tolerance
    # bridges zone-edge erosion (`throat_pad`) for genuine copper overlaps while NEVER
    # jumping across a DRC-legal foreign trace wall (wall width >= 2*clr + 2*r_obs + throat_pad).
    _goal_tol = throat_pad + step
    g_circle_tuples = []
    for op in box_own_pads:
        if fm_ok and connected_comps is not None:
            _ocs = _fm_copper_comps_pad(fill_model, op)
            if not _ocs:
                for _, _, _sbx, _sby, _sux, _suy in _pad_spoke_rays(op, float(t_gap)):
                    _sc = _fm_landing_comp(fill_model, _sbx + _sux * (min_th * 0.5), _sby + _suy * (min_th * 0.5))
                    if _sc and _sc > 0:
                        _ocs.add(_sc)
            if not any(_c in connected_comps for _c in _ocs):
                continue
        pj0, pj1, pi0, pi1 = _crop_pad_sdf_bounds(
            op, gx, gy, step, half_n, n, _goal_tol, include_drill=False
        )
        if pj0 < pj1 and pi0 < pi1:
            pxx, pyy = np.meshgrid(ax[pi0:pi1], ay[pj0:pj1])
            goal[pj0:pj1, pi0:pi1] |= (
                _raster_pad_sdf_grid(pxx, pyy, op, include_drill=False) <= _goal_tol
            )
    for ov, ovr in box_own_vias:
        ovx, ovy = float(ov.x), float(ov.y)
        if fm_ok and connected_comps is not None:
            _ocs = _fm_copper_comps_disk(fill_model, ovx, ovy, float(ovr))
            if not any(_c in connected_comps for _c in _ocs):
                continue
        gr = float(ovr) + _goal_tol
        g_circle_tuples.append((ovx, ovy, gr, gr * gr))

    g_seg_tuples = []
    if box_own_segs:
        _bnd_lim = box_half_mm - step
        for osg in box_own_segs:
            sw_r = float(getattr(osg, 'width', 0.0) or 0.0) * 0.5 + _goal_tol
            x0, y0, x1, y1 = float(osg.start_x), float(osg.start_y), float(osg.end_x), float(osg.end_y)
            if fm_ok and connected_comps is not None:
                _swh_g = float(getattr(osg, 'width', 0.0) or 0.0) * 0.5
                mx_s, my_s = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                _scs = (
                    _fm_copper_comps_disk(fill_model, x0, y0, _swh_g)
                    | _fm_copper_comps_disk(fill_model, x1, y1, _swh_g)
                    | _fm_copper_comps_disk(fill_model, mx_s, my_s, _swh_g)
                )
                if not any(_c in connected_comps for _c in _scs):
                    continue
            else:
                _reaches_ext = (
                    abs(x0 - gx) >= _bnd_lim or abs(y0 - gy) >= _bnd_lim
                    or abs(x1 - gx) >= _bnd_lim or abs(y1 - gy) >= _bnd_lim
                )
                if not _reaches_ext:
                    for _op in box_own_pads:
                        _ohx, _ohy = _pad_copper_half_extents(_op)
                        if _pt_seg_dist(float(_op.global_x), float(_op.global_y), x0, y0, x1, y1) <= max(_ohx, _ohy) + sw_r:
                            _reaches_ext = True
                            break
                if not _reaches_ext:
                    for _ov, _ovr in box_own_vias:
                        if _pt_seg_dist(float(_ov.x), float(_ov.y), x0, y0, x1, y1) <= float(_ovr) + sw_r:
                            _reaches_ext = True
                            break
                if not _reaches_ext:
                    continue
            g_seg_tuples.append((x0, y0, x1, y1, sw_r, sw_r * sw_r))
    if g_seg_tuples or g_circle_tuples:
        _stamp_thermal_segs_vias(
            goal, ax, ay, gx, gy, step, half_n,
            g_seg_tuples, g_circle_tuples, strict_lt=False,
        )

    norm_kos = []
    for item in (pour_keepouts or ()):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], (tuple, list)):
            norm_kos.append(item)
        else:
            norm_kos.append((item, ()))

    _edge_clr = max(0.0, float(edge_clearance or 0.0))
    _poly_m = throat_pad + step
    _edge_m = _edge_clr + throat_pad + step

    # Box-interior / box-disjoint polygon fast path (expanded by erosion margin)
    need_poly = not _box_strictly_inside_ring(
        bx0 - _poly_m, by0 - _poly_m, bx1 + _poly_m, by1 + _poly_m, gx, gy, poly
    )
    active_holes = [
        h for h in (holes or ())
        if not _box_disjoint_from_ring(bx0 - _poly_m, by0 - _poly_m, bx1 + _poly_m, by1 + _poly_m, h)
    ]
    active_kos = [
        (kp, khs) for kp, khs in norm_kos
        if not _box_disjoint_from_ring(bx0 - _poly_m, by0 - _poly_m, bx1 + _poly_m, by1 + _poly_m, kp)
    ]
    _bo_rings_iso = _norm_board_outlines(board_outline)
    need_bo = bool(_bo_rings_iso) and not any(
        _box_strictly_inside_ring(
            bx0 - _edge_m, by0 - _edge_m, bx1 + _edge_m, by1 + _edge_m, gx, gy, _bo
        )
        for _bo in _bo_rings_iso
    )
    active_cuts = [
        bc for bc in (board_cutouts or ())
        if bc is not None and len(bc) >= 3
        and not _box_disjoint_from_ring(bx0 - _edge_m, by0 - _edge_m, bx1 + _edge_m, by1 + _edge_m, bc)
    ]
    active_milled = [
        mc for mc in (board_milled_contours or ())
        if mc is not None and len(mc) >= 3
        and not _box_disjoint_from_ring(bx0 - _edge_m, by0 - _edge_m, bx1 + _edge_m, by1 + _edge_m, mc)
    ]

    # Stamp boundary erosion bands (min_thickness/2 on zone/holes/keepouts;
    # copper_edge_clearance + min_thickness/2 on board outline/cutouts/milled contours).
    _bnd_seg_tuples = []
    if need_poly and throat_pad > 0.0:
        _bnd_seg_tuples.extend(_ring_edges_in_box(poly, bx0, by0, bx1, by1, throat_pad))
    for h in active_holes:
        if throat_pad > 0.0:
            _bnd_seg_tuples.extend(_ring_edges_in_box(h, bx0, by0, bx1, by1, throat_pad))
    for kp, khs in active_kos:
        if throat_pad > 0.0:
            _bnd_seg_tuples.extend(_ring_edges_in_box(kp, bx0, by0, bx1, by1, throat_pad))
            for kh in khs:
                if not _box_disjoint_from_ring(bx0 - _poly_m, by0 - _poly_m, bx1 + _poly_m, by1 + _poly_m, kh):
                    _bnd_seg_tuples.extend(_ring_edges_in_box(kh, bx0, by0, bx1, by1, throat_pad))
    _bo_erode = _edge_clr + throat_pad
    if need_bo and _bo_erode > 0.0:
        for _bo in _bo_rings_iso:
            _bnd_seg_tuples.extend(_ring_edges_in_box(_bo, bx0, by0, bx1, by1, _bo_erode))
    for bc in active_cuts:
        if _bo_erode > 0.0:
            _bnd_seg_tuples.extend(_ring_edges_in_box(bc, bx0, by0, bx1, by1, _bo_erode))
    for mc in active_milled:
        if _bo_erode > 0.0:
            _bnd_seg_tuples.extend(_ring_edges_in_box(mc, bx0, by0, bx1, by1, _bo_erode))
    if _bnd_seg_tuples:
        _stamp_thermal_segs_vias(
            foreign_blocked, ax, ay, gx, gy, step, half_n,
            _bnd_seg_tuples, (), strict_lt=True,
        )

    # Wave 80 (Codex H4/M1/L2): exact higher-priority foreign copper (pad-halo cleared or
    # ZoneFillModel kept_fill) dilated by oz_clr + throat_pad, invariant to edge subdivision.
    if higher_prio_zones:
        _hp_blk_box = _eval_hp_zone_blocked_grid(p, higher_prio_zones, ax, ay, step, throat_pad)
        if _hp_blk_box is not None:
            foreign_blocked |= _hp_blk_box
    active_hp = ()

    if not (need_poly or active_holes or active_kos or need_bo or active_cuts):
        _checked_poly = True
    else:
        try:
            from grid_router import points_in_polygon_mask_rs as _pip_rs
        except ImportError:
            _pip_rs = None
        if _pip_rs is not None:
            try:
                xx, yy = np.meshgrid(ax, ay)
                x_flat = np.ascontiguousarray(xx.ravel(), dtype=np.float64)
                y_flat = np.ascontiguousarray(yy.ravel(), dtype=np.float64)
                if need_poly:
                    in_poly = np.asarray(
                        _pip_rs(x_flat, y_flat, np.ascontiguousarray(poly, dtype=np.float64)),
                        dtype=bool,
                    ).reshape(n, n)
                    foreign_blocked |= ~in_poly
                for h in active_holes:
                    in_h = np.asarray(
                        _pip_rs(x_flat, y_flat, np.ascontiguousarray(h, dtype=np.float64)),
                        dtype=bool,
                    ).reshape(n, n)
                    foreign_blocked |= in_h
                for kp, khs in active_kos:
                    in_k = np.asarray(
                        _pip_rs(x_flat, y_flat, np.ascontiguousarray(kp, dtype=np.float64)),
                        dtype=bool,
                    ).reshape(n, n)
                    for kh in khs:
                        if _box_disjoint_from_ring(bx0, by0, bx1, by1, kh):
                            continue
                        in_kh = np.asarray(
                            _pip_rs(x_flat, y_flat, np.ascontiguousarray(kh, dtype=np.float64)),
                            dtype=bool,
                        ).reshape(n, n)
                        in_k &= ~in_kh
                    foreign_blocked |= in_k
                if need_bo:
                    in_any_bo = np.zeros((n, n), dtype=bool)
                    for _bo in _bo_rings_iso:
                        if _box_disjoint_from_ring(bx0, by0, bx1, by1, _bo):
                            continue
                        in_any_bo |= np.asarray(
                            _pip_rs(x_flat, y_flat, np.ascontiguousarray(_bo, dtype=np.float64)),
                            dtype=bool,
                        ).reshape(n, n)
                    foreign_blocked |= ~in_any_bo
                for bc in active_cuts:
                    in_bc = np.asarray(
                        _pip_rs(x_flat, y_flat, np.ascontiguousarray(bc, dtype=np.float64)),
                        dtype=bool,
                    ).reshape(n, n)
                    foreign_blocked |= in_bc
                _checked_poly = True
            except Exception:
                _checked_poly = False
        else:
            _checked_poly = False
    goal &= ~foreign_blocked

    return {
        'gx': gx,
        'gy': gy,
        'box_half_mm': box_half_mm,
        'step': step,
        'half_n': half_n,
        'n': n,
        'ax': ax,
        'ay': ay,
        'z_base_clr': z_base_clr,
        'hc': hc,
        'throat_pad': throat_pad,
        'moat_blocked': moat_blocked,
        'foreign_blocked': foreign_blocked,
        'goal': goal,
        'fm_grid_comp': fm_grid_comp,
        'checked_poly': _checked_poly,
        'norm_kos': norm_kos,
        'active_hp': active_hp,
    }


def _count_escaped_tips_from_state(
    state: dict,
    clear_tips: List[Tuple[float, float]],
    foreign_blocked: np.ndarray,
    *,
    fill_model=None,
    connected_comps=None,
    poly=None,
    holes=(),
    board_outline=None,
    board_cutouts: Sequence = (),
) -> int:
    """Count escaped thermal tips on a prepared box state via Rust BFS (with exact
    Python deque fallback when `_checked_poly` is False or Rust is unavailable)."""
    if not clear_tips:
        return 0
    gx = state['gx']
    gy = state['gy']
    step = state['step']
    half_n = state['half_n']
    n = state['n']
    ax = state['ax']
    ay = state['ay']
    moat_blocked = state['moat_blocked']
    goal = state['goal']
    fm_grid_comp = state['fm_grid_comp']
    _checked_poly = state['checked_poly']
    norm_kos = state['norm_kos']
    fm_ok = fill_model is not None and getattr(fill_model, 'ok', False)

    seeds = []
    for tx, ty in clear_tips:
        ci0 = int(round((tx - gx) / step)) + half_n
        cj0 = int(round((ty - gy) / step)) + half_n
        if not (0 <= ci0 < n and 0 <= cj0 < n):
            continue
        if not foreign_blocked[cj0, ci0]:
            seeds.append((cj0, ci0))
            continue
        if fm_ok and _fm_landing_comp(fill_model, tx, ty) > 0:
            best = None
            best_d2 = float('inf')
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    nj, ni = cj0 + dj, ci0 + di
                    if 0 <= nj < n and 0 <= ni < n and not foreign_blocked[nj, ni]:
                        d2 = (ax[ni] - tx) ** 2 + (ay[nj] - ty) ** 2
                        if d2 < best_d2:
                            best_d2 = d2
                            best = (nj, ni)
            if best is not None:
                seeds.append(best)
    if not seeds:
        return 0

    blocked = moat_blocked | foreign_blocked

    if _checked_poly:
        try:
            from grid_router import thermal_island_bfs_rs as _bfs_rs
        except ImportError:
            _bfs_rs = None
        if _bfs_rs is not None:
            try:
                conn_list = [int(c) for c in connected_comps] if connected_comps is not None else None
                return int(_bfs_rs(
                    blocked.view(np.uint8),
                    foreign_blocked.view(np.uint8),
                    goal.view(np.uint8),
                    seeds,
                    fm_grid_comp,
                    conn_list,
                ))
            except Exception:
                pass

    from collections import deque
    from obstacle_map import point_in_polygon

    comp_id_grid = np.zeros((n, n), dtype=np.int32)
    comp_escaped: Dict[int, bool] = {}
    next_comp = 1
    escaped_cnt = 0
    _bo_rings_fb = _norm_board_outlines(board_outline) if not _checked_poly else ()
    for sj, si in seeds:
        existing_cid = int(comp_id_grid[sj, si])
        if existing_cid > 0:
            if comp_escaped.get(existing_cid, False):
                escaped_cnt += 1
            continue

        cid = next_comp
        next_comp += 1
        comp_id_grid[sj, si] = cid
        q = deque([(sj, si)])
        escaped = False
        while q:
            rj, ri = q.popleft()
            if not escaped:
                if goal[rj, ri]:
                    escaped = True
                    break
                if rj == 0 or rj == n - 1 or ri == 0 or ri == n - 1:
                    if fm_grid_comp is None or connected_comps is None:
                        escaped = True
                        break
                    _bc = int(fm_grid_comp[rj, ri])
                    if _bc in connected_comps:
                        escaped = True
                        break
                    if _bc == 0:
                        _adj_ok = False
                        for _dj in (-1, 0, 1):
                            for _di in (-1, 0, 1):
                                if _dj == 0 and _di == 0:
                                    continue
                                _nj, _ni = rj + _dj, ri + _di
                                if 0 <= _nj < n and 0 <= _ni < n and not foreign_blocked[_nj, _ni]:
                                    if int(fm_grid_comp[_nj, _ni]) in connected_comps:
                                        _adj_ok = True
                                        break
                            if _adj_ok:
                                break
                        if _adj_ok:
                            escaped = True
                            break
            for dj, di in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nj, ni = rj + dj, ri + di
                if not (0 <= nj < n and 0 <= ni < n):
                    continue
                if blocked[nj, ni]:
                    continue
                _ncid = int(comp_id_grid[nj, ni])
                if _ncid != 0:
                    if _ncid != cid and comp_escaped.get(_ncid, False):
                        escaped = True
                        break
                    continue
                if not _checked_poly:
                    cx_p, cy_p = float(ax[ni]), float(ay[nj])
                    if not point_in_polygon(cx_p, cy_p, poly):
                        blocked[nj, ni] = True
                        continue
                    if holes and any(point_in_polygon(cx_p, cy_p, h) for h in holes):
                        blocked[nj, ni] = True
                        continue
                    if norm_kos and any(_point_in_keepout(cx_p, cy_p, kp, kh) for kp, kh in norm_kos):
                        blocked[nj, ni] = True
                        continue
                    _ahp_fb = state.get('active_hp')
                    if _ahp_fb and any(_point_in_keepout(cx_p, cy_p, hp_p, hp_h) for hp_p, hp_h, _ in _ahp_fb):
                        blocked[nj, ni] = True
                        continue
                    if _bo_rings_fb and not any(point_in_polygon(cx_p, cy_p, _bo) for _bo in _bo_rings_fb):
                        blocked[nj, ni] = True
                        continue
                    if board_cutouts and any(point_in_polygon(cx_p, cy_p, bc) for bc in board_cutouts):
                        blocked[nj, ni] = True
                        continue
                comp_id_grid[nj, ni] = cid
                q.append((nj, ni))
            if escaped:
                break
        comp_escaped[cid] = escaped
        if escaped:
            escaped_cnt += 1
    return escaped_cnt


def _pad_spokes_on_isolated_island(
    p,
    clear_tips: List[Tuple[float, float]],
    poly,
    holes,
    t_gap: float,
    z_clr: float,
    z_min_th: float,
    box_foreign_segs,
    box_foreign_vias,
    box_foreign_pads,
    box_own_pads,
    box_own_vias,
    box_own_segs=None,
    *,
    znet: int = 0,
    net_clearances: Optional[Dict[int, float]] = None,
    hole_clearance: float = 0.0,
    fill_model=None,
    connected_comps=None,
    pour_keepouts: Sequence = (),
    return_connected_count: bool = False,
    board_outline=None,
    board_cutouts: Sequence = (),
    edge_clearance: float = 0.0,
    higher_prio_zones: Sequence = (),
    board_milled_contours: Sequence = (),
):
    """Adaptive local flood-fill + global `ZoneFillModel` component check
    determining how many clear thermal spoke tips of pad `p` escape to a
    connected same-net anchor or the main pour (GitHub #40/#41/#56; Codex
    H4/H5/H7/H8/M2/M3/M7/M8/M9/M11)."""
    if not clear_tips:
        return 0 if return_connected_count else False

    fm_ok = fill_model is not None and getattr(fill_model, 'ok', False)
    tip_comps = None
    if fm_ok and connected_comps is not None:
        tip_comps = [_fm_landing_comp(fill_model, tx, ty) for tx, ty in clear_tips]

    # M11 fast path: when NO foreign copper, holes, cutouts, or pour keepouts
    # lie near pad `p`, avoid allocating a local flood-fill grid — unless a tip
    # read c == 0 under fill_model (fall through for M2 consistency).
    # Codex M3: only disable M11 for higher-prio zones / milled contours overlapping the local box
    _gx_m11, _gy_m11 = float(p.global_x), float(p.global_y)
    _max_tr_m11 = max((max(abs(tx - _gx_m11), abs(ty - _gy_m11)) for tx, ty in clear_tips), default=2.0)
    _bh_m11 = min(14.0, max(6.0, _max_tr_m11 + 2.0))
    _has_local_hp = False
    for _hp_it in (higher_prio_zones or ()):
        _hp_p, _, _hp_c, _ = _norm_hp_zone_item(_hp_it)
        _hcv = _sanitize_zone_clr(_hp_c, 0.20)
        if math.isfinite(_hcv):
            _hm11 = _bh_m11 + _hcv + max(0.05, float(z_min_th or 0.20)) * 0.5 + 0.1
            if not _box_disjoint_from_ring(_gx_m11 - _hm11, _gy_m11 - _hm11, _gx_m11 + _hm11, _gy_m11 + _hm11, _hp_p):
                _has_local_hp = True
                break
    _has_local_milled = False
    if board_milled_contours:
        _mm11 = _bh_m11 + max(0.0, float(edge_clearance or 0.0)) + max(0.05, float(z_min_th or 0.20)) * 0.5 + 0.1
        for _mc in board_milled_contours:
            if not _box_disjoint_from_ring(_gx_m11 - _mm11, _gy_m11 - _mm11, _gx_m11 + _mm11, _gy_m11 + _mm11, _mc):
                _has_local_milled = True
                break
    if (not box_foreign_segs and not box_foreign_vias and not box_foreign_pads
            and not holes and not pour_keepouts and not board_cutouts
            and not _has_local_hp and not _has_local_milled):
        if fm_ok:
            if connected_comps is not None:
                if tip_comps is not None and all(c > 0 for c in tip_comps):
                    cnt = sum(1 for c in tip_comps if c in connected_comps)
                    return cnt if return_connected_count else (cnt == 0)
            elif getattr(fill_model, '_n', 0) <= 1:
                return len(clear_tips) if return_connected_count else False
        elif not box_own_pads and not box_own_vias and not box_own_segs:
            return len(clear_tips) if return_connected_count else False

    state = _build_thermal_box_state(
        p, clear_tips, poly, holes, t_gap, z_clr, z_min_th,
        box_foreign_segs, box_foreign_vias, box_foreign_pads,
        box_own_pads, box_own_vias, box_own_segs=box_own_segs,
        znet=znet, net_clearances=net_clearances,
        hole_clearance=hole_clearance, fill_model=fill_model,
        connected_comps=connected_comps, pour_keepouts=pour_keepouts,
        board_outline=board_outline, board_cutouts=board_cutouts,
        edge_clearance=edge_clearance, higher_prio_zones=higher_prio_zones,
        board_milled_contours=board_milled_contours,
    )
    escaped_cnt = _count_escaped_tips_from_state(
        state, clear_tips, state['foreign_blocked'],
        fill_model=fill_model, connected_comps=connected_comps,
        poly=poly, holes=holes,
        board_outline=board_outline, board_cutouts=board_cutouts,
    )
    if return_connected_count:
        return escaped_cnt
    return escaped_cnt == 0

def format_starved_thermal_finding(d: Dict) -> str:
    """Human-readable summary string for an `audit_starved_thermals` entry."""
    kind = d.get('kind', 'starved_thermal')
    base = f"{d['ref']}.{d['pad']} ({d['net']}, {d['layer']}: "
    if kind == 'isolated_island':
        if not d.get('kicad_drc_expected', True):
            if d.get('connected_other_layer'):
                return base + f"{d['spokes_clear']} spokes on isolated island; connected on other layer, not a KiCad starved_thermal DRC)"
            return base + f"{d['spokes_clear']} spokes on isolated island; unconnected island, not a KiCad starved_thermal DRC)"
        return base + f"{d['spokes_clear']} spokes on isolated island)"
    if kind == 'detached_from_pour':
        note = (
            "detached from inner pour; connected on other layer, not a KiCad starved_thermal DRC"
            if d.get('connected_other_layer')
            else "detached from inner pour"
        )
        return base + f"0/{d['min_spokes']} spokes, {note})"
    return base + f"{d['spokes_clear']}/{d['min_spokes']} spokes)"


def diff_starved_thermal_findings(before_findings, after_findings) -> List[Dict]:
    """Return findings in `after_findings` that are newly introduced OR
    worsened compared to `before_findings` (Codex M10): fewer clear spokes,
    `kicad_drc_expected` flipping False->True, kind changing, or
    `connected_other_layer` flipping True->False."""
    if before_findings is None:
        return list(after_findings or ())
    if isinstance(before_findings, dict):
        before_map = before_findings
    else:
        before_map = {
            (d['layer'], d['ref'], d['pad'], d['net'], d['x'], d['y']): d
            for d in before_findings
        }
    out: List[Dict] = []
    for d in (after_findings or ()):
        k = (d['layer'], d['ref'], d['pad'], d['net'], d['x'], d['y'])
        prev = before_map.get(k)
        if prev is None:
            out.append(d)
            continue
        worsened = (
            int(d.get('spokes_clear', 0)) < int(prev.get('spokes_clear', 0))
            or (bool(d.get('kicad_drc_expected', False)) and not bool(prev.get('kicad_drc_expected', False)))
            or (d.get('kind') != prev.get('kind'))
            or (bool(prev.get('connected_other_layer', False)) and not bool(d.get('connected_other_layer', False)))
        )
        if worsened:
            out.append(d)
    return out


def audit_starved_thermals(
    pcb_data: PCBData,
    net_names=None,
    min_spokes: int = 2,
    check_isolated_islands: bool = True,
    net_clearances: Optional[Dict[int, float]] = None,
    hole_clearance: Optional[float] = None,
) -> List[Dict]:
    """Spatial-indexed two-pass geometric + `ZoneFillModel` audit for inner-layer
    thermal-relieved PTH pads whose pour thermal spokes are starved, detached,
    or trapped on an isolated pour island (GitHub #39, #40, #41; Codex
    H1/H6/H7/H8/M1-M12)."""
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

    inner_pour_nets = {
        getattr(z, 'net_id', None)
        for z in pours
        if getattr(z, 'layer', None) not in (None, '', 'F.Cu', 'B.Cu')
        and (getattr(z, 'net_id', None) or 0) > 0
    }
    if not inner_pour_nets:
        return []

    cell = 4.0
    inv_cell = 1.0 / cell

    seg_grids: Dict[str, Dict[Tuple[int, int], list]] = {}
    own_other_seg_grids: Dict[int, Dict[Tuple[int, int], list]] = {}
    for idx, s in enumerate(segs):
        sl = s.layer
        r = float(s.width or 0.0) * 0.5
        x0 = min(s.start_x, s.end_x) - r
        x1 = max(s.start_x, s.end_x) + r
        y0 = min(s.start_y, s.end_y) - r
        y1 = max(s.start_y, s.end_y) + r
        ix0 = int(math.floor(x0 * inv_cell))
        ix1 = int(math.floor(x1 * inv_cell))
        iy0 = int(math.floor(y0 * inv_cell))
        iy1 = int(math.floor(y1 * inv_cell))
        g = seg_grids.setdefault(sl, {})
        entry = (idx, s)
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                g.setdefault((ix, iy), []).append(entry)
        if s.net_id in inner_pour_nets:
            og = own_other_seg_grids.setdefault(s.net_id, {})
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    og.setdefault((ix, iy), []).append(entry)

    pad_grid: Dict[Tuple[int, int], list] = {}
    pad_seq = 0
    indexed_pad_ids = set()

    def _index_pad(nid, op):
        nonlocal pad_seq
        if id(op) in indexed_pad_ids:
            return
        is_pth = pad_is_plated_through(op)
        is_npth = (getattr(op, 'pad_type', '') == 'np_thru_hole') or (
            not is_pth and float(getattr(op, 'drill', 0.0) or 0.0) > 0.0
        )
        if not (is_pth or is_npth):
            return
        indexed_pad_ids.add(id(op))
        hx_o, hy_o = _pad_copper_half_extents(op)
        dr_o = float(getattr(op, 'drill', 0.0) or 0.0) * 0.5
        r = math.hypot(max(hx_o, dr_o), max(hy_o, dr_o)) + float(getattr(op, 'local_clearance', 0.0) or 0.0)
        entry = (pad_seq, nid, op, is_pth)
        pad_seq += 1
        for ix in range(int(math.floor((op.global_x - r) * inv_cell)),
                        int(math.floor((op.global_x + r) * inv_cell)) + 1):
            for iy in range(int(math.floor((op.global_y - r) * inv_cell)),
                            int(math.floor((op.global_y + r) * inv_cell)) + 1):
                pad_grid.setdefault((ix, iy), []).append(entry)

    for nid, plist in pads_by_net.items():
        for p in plist:
            _index_pad(nid, p)
    for fp in (getattr(pcb_data, 'footprints', None) or {}).values():
        for p in (getattr(fp, 'pads', None) or ()):
            _index_pad(getattr(p, 'net_id', 0) or 0, p)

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
    _nc_map, _hole_clr = _resolve_audit_clearances(
        pcb_data, net_clearances=net_clearances, hole_clearance=hole_clearance
    )
    _edge_clr_audit = _resolve_audit_edge_clearance(pcb_data)
    _bi = getattr(pcb_data, 'board_info', None)

    valid_pour_layers: Dict[Tuple[int, int], set] = {}
    per_pad_state: Dict[Tuple[str, int, int], Optional[Tuple]] = {}
    seen_zone_pad = set()

    def _finding_rank(entry: Dict) -> Tuple[int, int]:
        k = entry['kind']
        k_ord = 2 if k == 'starved_thermal' else (1 if k == 'isolated_island' else 0)
        return (k_ord, int(entry['spokes_clear']))

    for z in pours:
        zlayer = getattr(z, 'layer', None)
        if not zlayer:
            continue
        znet = getattr(z, 'net_id', None)
        if not znet or znet <= 0 or znet not in inner_pour_nets:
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
        z_min_th = max(0.05, float(z.min_thickness)) if getattr(z, 'min_thickness', None) is not None else 0.20
        req_spokes = max(1, int(getattr(z, 'min_resolved_spokes', min_spokes) or min_spokes))
        seg_grid = seg_grids.get(zlayer, {})
        via_grid = _get_via_grid(zlayer)
        is_inner = zlayer not in ('F.Cu', 'B.Cu')

        pour_keepouts = _pour_keepouts_for_layer(_bi, zlayer)
        _z_base_clr_hp = max(z_clr, float(_nc_map.get(znet, 0.0)))
        higher_prio_zones = _higher_prio_foreign_zones_for(
            pours, z, _z_base_clr_hp, _nc_map,
            pcb_data=pcb_data if is_inner else None,
            hole_clearance=_hole_clr,
        )

        fm = None
        if is_inner and _bi is not None:
            try:
                from plane_fill_model import ZoneFillModel as _AuditZFM
                _fm_cand = _AuditZFM(
                    pcb_data, z, net_clearances=_nc_map, hole_clearance=_hole_clr
                )
                if getattr(_fm_cand, 'ok', False):
                    fm = _fm_cand
            except Exception:
                fm = None

        comp_anchors: Dict[int, set] = {}
        seg_comp_uf: Dict[int, int] = {}
        total_net_anchors = 0

        def _uf_find(_x: int) -> int:
            _r = _x
            while seg_comp_uf.get(_r, _r) != _r:
                _r = seg_comp_uf[_r]
            while seg_comp_uf.get(_x, _x) != _r:
                _nx = seg_comp_uf[_x]
                seg_comp_uf[_x] = _r
                _x = _nx
            return _r

        def _uf_union(_a: int, _b: int) -> None:
            _ra, _rb = _uf_find(_a), _uf_find(_b)
            if _ra != _rb:
                seg_comp_uf[_ra] = _rb

        if fm is not None:
            _zone_pad_meta = []
            _zone_via_meta = []
            for _ap in pads_by_net.get(znet, ()):
                if not pad_is_plated_through(_ap):
                    continue
                _ap_mode = _pad_effective_zone_mode(
                    _ap, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
                )
                if _ap_mode == 'none':
                    continue
                _agx, _agy = float(_ap.global_x), float(_ap.global_y)
                if not (px0 <= _agx <= px1 and py0 <= _agy <= py1):
                    continue
                total_net_anchors += 1
                _ahx, _ahy = _pad_copper_half_extents(_ap)
                _zone_pad_meta.append((('pad', id(_ap)), _agx, _agy, max(_ahx, _ahy)))
                try:
                    if _ap_mode == 'solid':
                        for _c in _fm_copper_comps_pad(fm, _ap):
                            comp_anchors.setdefault(_c, set()).add(('pad', id(_ap)))
                            seg_comp_uf.setdefault(_c, _c)
                    else:
                        _atg, _atbw, _aang = _resolve_pad_thermal_params(_ap, z)
                        _land_ext = z_min_th * 0.5
                        for _ax, _ay, _bx, _by, _ux, _uy in _pad_spoke_rays(_ap, _atg, z_angle=_aang):
                            # M1: check both midpoint along spoke and landing tip in fm
                            _mx, _my = (_ax + _bx) * 0.5, (_ay + _by) * 0.5
                            _c = _fm_landing_comp(fm, _bx + _ux * _land_ext, _by + _uy * _land_ext)
                            if _c and _c > 0:
                                # Reject a spoke whose landing lies strictly on the far side of a foreign obstacle
                                _c_mid = fm.query_component(_bx, _by, 0.0)
                                if _c_mid in (0, _c):
                                    comp_anchors.setdefault(_c, set()).add(('pad', id(_ap)))
                                    seg_comp_uf.setdefault(_c, _c)
                except Exception:
                    pass
            # GitHub #51 + Codex M1: probe vias with exact disk rasterization so
            # outside vias NEVER jump across foreign walls into an isolated island.
            for _av in vias:
                if _av.net_id == znet and via_on_layer(_av, zlayer):
                    total_net_anchors += 1
                    _avx, _avy = float(_av.x), float(_av.y)
                    _vr_a = max(float(_av.size or 0.0), float(_av.drill or 0.0)) * 0.5
                    _zone_via_meta.append((('via', id(_av)), _avx, _avy, _vr_a))
                    try:
                        for _c in _fm_copper_comps_disk(fm, _avx, _avy, _vr_a):
                            comp_anchors.setdefault(_c, set()).add(('via', id(_av)))
                            seg_comp_uf.setdefault(_c, _c)
                    except Exception:
                        pass
            # Codex H4: same-net segments on `zlayer` are NEVER independent anchors
            # on their own (a floating disconnected segment inside an isolated pocket
            # must NOT certify connectivity!). Segments only union components they
            # bridge and tie pads/vias they physically contact into those components.
            for _as in segs:
                if _as.net_id == znet and _as.layer == zlayer:
                    try:
                        _sw_h = float(_as.width or 0.0) * 0.5
                        _sx0, _sy0 = float(_as.start_x), float(_as.start_y)
                        _sx1, _sy1 = float(_as.end_x), float(_as.end_y)
                        _slen = math.hypot(_sx1 - _sx0, _sy1 - _sy0)
                        _nsteps = max(1, int(math.ceil(_slen / max(fm.cell * 1.5, 0.20))))
                        _seg_comps = set()
                        for _si in range(_nsteps + 1):
                            _f = _si / _nsteps
                            _seg_comps.update(_fm_copper_comps_disk(
                                fm,
                                _sx0 + (_sx1 - _sx0) * _f,
                                _sy0 + (_sy1 - _sy0) * _f,
                                _sw_h,
                            ))
                        if _seg_comps:
                            _it_sc = iter(_seg_comps)
                            _c0 = next(_it_sc)
                            seg_comp_uf.setdefault(_c0, _c0)
                            for _ck in _it_sc:
                                seg_comp_uf.setdefault(_ck, _ck)
                                _uf_union(_c0, _ck)
                            _smin_x = min(_sx0, _sx1) - _sw_h - 0.05
                            _smax_x = max(_sx0, _sx1) + _sw_h + 0.05
                            _smin_y = min(_sy0, _sy1) - _sw_h - 0.05
                            _smax_y = max(_sy0, _sy1) + _sw_h + 0.05
                            for _tok, _mx, _my, _mr in _zone_pad_meta:
                                if (_mx + _mr < _smin_x or _mx - _mr > _smax_x
                                        or _my + _mr < _smin_y or _my - _mr > _smax_y):
                                    continue
                                if _pt_seg_dist(_mx, _my, _sx0, _sy0, _sx1, _sy1) <= _mr + _sw_h + 0.02:
                                    comp_anchors.setdefault(_c0, set()).add(_tok)
                            for _tok, _mx, _my, _mr in _zone_via_meta:
                                if (_mx + _mr < _smin_x or _mx - _mr > _smax_x
                                        or _my + _mr < _smin_y or _my - _mr > _smax_y):
                                    continue
                                if _pt_seg_dist(_mx, _my, _sx0, _sy0, _sx1, _sy1) <= _mr + _sw_h + 0.02:
                                    comp_anchors.setdefault(_c0, set()).add(_tok)
                    except Exception:
                        pass
            comp_group_anchors: Dict[int, set] = {}
            for _c, _aset in comp_anchors.items():
                comp_group_anchors.setdefault(_uf_find(_c), set()).update(_aset)
            all_fm_comps = set(comp_anchors.keys()) | set(seg_comp_uf.keys())

        for p in pads_by_net.get(znet, ()):
            if not pad_is_plated_through(p):
                continue
            zpk = (id(z), id(p))
            if zpk in seen_zone_pad:
                continue
            eff_mode = _pad_effective_zone_mode(
                p, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
            )
            if eff_mode == 'none':
                continue
            gx, gy = float(p.global_x), float(p.global_y)
            if not (px0 <= gx <= px1 and py0 <= gy <= py1):
                continue
            if not point_in_polygon(gx, gy, poly):
                continue
            if holes and any(point_in_polygon(gx, gy, h) for h in holes):
                continue
            seen_zone_pad.add(zpk)

            pad_key = (zlayer, znet, id(p))
            if pad_key in per_pad_state and per_pad_state[pad_key] is None:
                continue

            if eff_mode == 'solid':
                valid_pour_layers.setdefault((znet, id(p)), set()).add(zlayer)
                if is_inner:
                    per_pad_state[pad_key] = None
                continue

            t_gap, t_bw, eff_angle = _resolve_pad_thermal_params(p, z)
            hx_p, hy_p = _pad_copper_half_extents(p)
            _max_z_clr = max(z_clr, float(_nc_map.get(znet, 0.0)), _hole_clr)
            q_r = max(hx_p, hy_p) + max(t_gap, 0.05) + t_bw * 0.5 + z_min_th + _max_z_clr + 1.0
            ix0 = int(math.floor((gx - q_r) * inv_cell))
            ix1 = int(math.floor((gx + q_r) * inv_cell))
            iy0 = int(math.floor((gy - q_r) * inv_cell))
            iy1 = int(math.floor((gy + q_r) * inv_cell))

            near_segs = []
            own_layer_segs = []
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
                            else:
                                own_layer_segs.append(s)
                    for idx, v, vr in via_grid.get(cell_k, ()):
                        if idx not in seen_v:
                            seen_v.add(idx)
                            if v.net_id != znet:
                                near_vias.append((v, vr))
                    for idx, onid, op, _is_pth in pad_grid.get(cell_k, ()):
                        if idx not in seen_p:
                            seen_p.add(idx)
                            if onid != znet or not _is_pth:
                                near_pads.append(op)

            min_exit = max(t_gap, 0.05) + 0.05
            if own_layer_segs and _pad_has_direct_track(p, own_layer_segs, min_exit_mm=min_exit):
                valid_pour_layers.setdefault((znet, id(p)), set()).add(zlayer)
                if is_inner:
                    per_pad_state[pad_key] = None
                continue

            _b_out, _b_cuts = _board_outline_and_cutouts(getattr(pcb_data, 'board_info', None))
            _b_milled = _board_milled_contours(getattr(pcb_data, 'board_info', None))
            clear_spokes, clear_tips = _count_pad_clear_spokes(
                p, poly, holes, t_gap, t_bw, z_clr, z_min_th, eff_angle,
                near_segs, near_vias, near_pads,
                znet=znet,
                net_clearances=_nc_map,
                hole_clearance=_hole_clr,
                fill_model=fm if is_inner else None,
                pour_keepouts=pour_keepouts,
                board_outline=_b_out,
                board_cutouts=_b_cuts,
                edge_clearance=_edge_clr_audit,
                higher_prio_zones=higher_prio_zones,
                board_milled_contours=_b_milled,
            )

            kind = None
            if clear_spokes == 0:
                kind = 'detached_from_pour'
            elif clear_spokes < req_spokes:
                kind = 'starved_thermal'
            elif check_isolated_islands and is_inner:
                max_tip_r = max((max(abs(tx - gx), abs(ty - gy)) for tx, ty in clear_tips), default=2.0)
                box_r = min(14.5, max(6.6, max_tip_r + 2.5))
                bix0 = int(math.floor((gx - box_r) * inv_cell))
                bix1 = int(math.floor((gx + box_r) * inv_cell))
                biy0 = int(math.floor((gy - box_r) * inv_cell))
                biy1 = int(math.floor((gy + box_r) * inv_cell))
                bf_segs, bo_segs, b_seen_s = [], [], set()
                bf_vias, bo_vias, b_seen_v = [], [], set()
                bf_pads, bo_pads, b_seen_p = [], [], set()
                for ix in range(bix0, bix1 + 1):
                    for iy in range(biy0, biy1 + 1):
                        ck = (ix, iy)
                        for idx, s in seg_grid.get(ck, ()):
                            if idx not in b_seen_s:
                                b_seen_s.add(idx)
                                if s.net_id != znet:
                                    bf_segs.append(s)
                                else:
                                    bo_segs.append(s)
                        for idx, v, vr in via_grid.get(ck, ()):
                            if idx not in b_seen_v:
                                b_seen_v.add(idx)
                                if v.net_id != znet:
                                    bf_vias.append((v, vr))
                                else:
                                    bo_vias.append((v, vr))
                        for idx, onid, op, _is_pth in pad_grid.get(ck, ()):
                            if idx not in b_seen_p:
                                b_seen_p.add(idx)
                                if onid != znet or not _is_pth:
                                    bf_pads.append(op)
                                elif op is not p and _is_pth:
                                    if _pad_effective_zone_mode(
                                        op, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
                                    ) != 'none':
                                        bo_pads.append(op)
                _conn_comps = None
                if fm is not None and total_net_anchors >= 2:
                    _self_tok = ('pad', id(p))
                    _conn_comps = {
                        _c for _c in all_fm_comps
                        if len(comp_group_anchors.get(_uf_find(_c), ()) - {_self_tok}) > 0
                    }
                _conn_spokes = _pad_spokes_on_isolated_island(
                    p, clear_tips, poly, holes, t_gap, z_clr, z_min_th,
                    bf_segs, bf_vias, bf_pads, bo_pads, bo_vias,
                    box_own_segs=bo_segs,
                    znet=znet,
                    net_clearances=_nc_map,
                    hole_clearance=_hole_clr,
                    fill_model=fm,
                    connected_comps=_conn_comps,
                    pour_keepouts=pour_keepouts,
                    return_connected_count=True,
                    board_outline=_b_out,
                    board_cutouts=_b_cuts,
                    edge_clearance=_edge_clr_audit,
                    higher_prio_zones=higher_prio_zones,
                    board_milled_contours=_b_milled,
                )
                if _conn_spokes == 0:
                    kind = 'isolated_island'
                elif _conn_spokes < req_spokes:
                    clear_spokes = _conn_spokes
                    kind = 'starved_thermal'

            if clear_spokes > 0 and kind != 'isolated_island':
                valid_pour_layers.setdefault((znet, id(p)), set()).add(zlayer)

            if not is_inner:
                continue

            if kind is None:
                per_pad_state[pad_key] = None
                continue

            entry = {
                'ref': p.component_ref,
                'pad': str(p.pad_number),
                'net': zname,
                'layer': zlayer,
                'x': round(gx, 4),
                'y': round(gy, 4),
                'spokes_clear': clear_spokes,
                'min_spokes': req_spokes,
                'kind': kind,
                'kicad_drc_expected': kind in ('starved_thermal', 'isolated_island'),
                'connected_other_layer': False,
            }
            rank = _finding_rank(entry)
            prev = per_pad_state.get(pad_key)
            if prev is None and pad_key not in per_pad_state:
                per_pad_state[pad_key] = (rank, znet, p, entry)
            elif prev is not None and rank > prev[0]:
                per_pad_state[pad_key] = (rank, znet, p, entry)

    findings: List[Dict] = []
    for state_val in per_pad_state.values():
        if state_val is None:
            continue
        _rank, znet, p, entry = state_val
        zlayer = entry['layer']
        gx, gy = float(p.global_x), float(p.global_y)
        hx_p, hy_p = _pad_copper_half_extents(p)
        q_r = max(hx_p, hy_p) + 1.0
        ix0 = int(math.floor((gx - q_r) * inv_cell))
        ix1 = int(math.floor((gx + q_r) * inv_cell))
        iy0 = int(math.floor((gy - q_r) * inv_cell))
        iy1 = int(math.floor((gy + q_r) * inv_cell))
        own_all_grid = own_other_seg_grids.get(znet, {})
        other_by_layer: Dict[str, list] = {}
        seen_os = set()
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for idx, s in own_all_grid.get((ix, iy), ()):
                    if idx not in seen_os and s.layer != zlayer:
                        seen_os.add(idx)
                        other_by_layer.setdefault(s.layer, []).append(s)
        conn_other = any(
            _pad_has_direct_track(p, slist, min_exit_mm=0.05)
            for slist in other_by_layer.values()
        )
        if not conn_other:
            conn_other = any(
                ol != zlayer
                for ol in valid_pour_layers.get((znet, id(p)), ())
            )
        entry['connected_other_layer'] = conn_other
        if entry.get('kind') == 'isolated_island':
            # Verified against real KiCad 10 DRC (Wave 80 / #41 / #51):
            # - Alone on isolated island with NO other-layer track/pour -> KiCad reports
            #   unconnected_items only, NOT starved_thermal (kicad_drc_expected = False).
            # - Connected to another pour layer -> kicad_drc_expected = False.
            # - Connected via other-layer tracks -> KiCad fires starved_thermal ("N spokes
            #   connected to isolated island") UNLESS every other-layer segment touching `p`
            #   is a direct 1-hop segment ending on another same-net PTH pad with no extra
            #   branch/bend/SMD/via track touching `p`.
            if not conn_other:
                entry['kicad_drc_expected'] = False
            else:
                _has_other_pour = any(
                    ol != zlayer for ol in valid_pour_layers.get((znet, id(p)), ())
                )
                _only_direct_1hop_pth = False
                if not _has_other_pour and other_by_layer:
                    _other_pth_pads = [
                        op for op in pads_by_net.get(znet, ())
                        if op is not p and pad_is_plated_through(op)
                    ]
                    if _other_pth_pads:
                        _touch_segs = [
                            _s for _sl in other_by_layer.values() for _s in _sl
                            if _pad_has_direct_track(p, [_s], min_exit_mm=0.05)
                        ]
                        def _seg_ends_on_both(_s, _p0, _p1):
                            _sw_h = float(_s.width or 0.0) * 0.5 + 1e-3
                            _s0_p0 = _seg_to_pad_dist(_s.start_x, _s.start_y, _s.start_x, _s.start_y, _p0) <= _sw_h
                            _s1_p0 = _seg_to_pad_dist(_s.end_x, _s.end_y, _s.end_x, _s.end_y, _p0) <= _sw_h
                            _s0_p1 = _seg_to_pad_dist(_s.start_x, _s.start_y, _s.start_x, _s.start_y, _p1) <= _sw_h
                            _s1_p1 = _seg_to_pad_dist(_s.end_x, _s.end_y, _s.end_x, _s.end_y, _p1) <= _sw_h
                            return (_s0_p0 and _s1_p1) or (_s1_p0 and _s0_p1)

                        if _touch_segs and all(
                            any(_seg_ends_on_both(_s, p, _op) for _op in _other_pth_pads)
                            for _s in _touch_segs
                        ):
                            _only_direct_1hop_pth = True
                if _has_other_pour or _only_direct_1hop_pth:
                    entry['kicad_drc_expected'] = False
        findings.append(entry)

    findings.sort(key=lambda d: (d['net'], d['layer'], d['ref'], d['pad'], d['x'], d['y']))
    return findings

def _thermal_pad_spoke_index(pcb_data: PCBData):
    """Cached spatial index of inner-layer thermal-relieved PTH pad descriptors
    for O(1) candidate-route starvation checks during plane repair (GitHub #41)."""
    isolated = bool(getattr(pcb_data, '_isolated_fill', False))
    zones = getattr(pcb_data, 'zones', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    sig = None if isolated else _get_thermal_geom_sig(pcb_data)
    if not isolated:
        cached = pcb_data.__dict__.get('_thermal_pad_spoke_index_cache')
        if cached is not None and cached[0] == sig:
            return cached[1]

    from kicad_parser import pad_is_plated_through, pour_zones
    from obstacle_map import point_in_polygon

    pours = pour_zones(zones)
    cell = 4.0
    grid: Dict[Tuple[int, int], list] = {}
    fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = {}, {}, {}, {}
    if pours:
        fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = _load_zone_connection_maps(pcb_data)
        seen = set()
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
            z_clr = max(0.0, float(z.clearance)) if getattr(z, 'clearance', None) is not None else 0.20
            z_min_th = max(0.05, float(z.min_thickness)) if getattr(z, 'min_thickness', None) is not None else 0.20
            req_spokes = max(1, int(getattr(z, 'min_resolved_spokes', 2) or 2))
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            px0, px1, py0, py1 = min(xs), max(xs), min(ys), max(ys)
            for p in pads_by_net.get(znet, ()):
                if not pad_is_plated_through(p):
                    continue
                k = (zlayer, znet, id(p))
                if k in seen:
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
                seen.add(k)
                t_gap, t_bw, eff_angle = _resolve_pad_thermal_params(p, z)
                hx_p, hy_p = _pad_copper_half_extents(p)
                pr = max(hx_p, hy_p)
                collar_r = pr + t_gap + t_bw * 0.5 + z_min_th * 0.5 + z_clr + 0.65
                from routing_defaults import PLANE_ZONE_CLEARANCE as _PZC_TSI
                _hp_zones_raw = tuple(
                    (_ring_immutable_snapshot(getattr(oz, 'polygon', None)),
                     tuple(_ring_immutable_snapshot(h) for h in (getattr(oz, 'holes', None) or ()) if h and len(h) >= 3),
                     getattr(oz, 'net_id', None) or 0,
                     _sanitize_zone_clr(getattr(oz, 'clearance', None), float(_PZC_TSI)))
                    for oz in pours
                    if oz is not z
                    and getattr(oz, 'layer', None) == zlayer
                    and (getattr(oz, 'net_id', None) or 0) != znet
                    and int(getattr(oz, 'priority', 0) or 0) > int(getattr(z, 'priority', 0) or 0)
                    and getattr(oz, 'polygon', None) and len(getattr(oz, 'polygon', None)) >= 3
                )
                rec = (znet, zlayer, p, poly, holes, t_gap, t_bw, z_clr, z_min_th, eff_angle, req_spokes, collar_r, z_cp, _hp_zones_raw)
                ix0 = int(math.floor((gx - collar_r - 1.0) / cell))
                ix1 = int(math.floor((gx + collar_r + 1.0) / cell))
                iy0 = int(math.floor((gy - collar_r - 1.0) / cell))
                iy1 = int(math.floor((gy + collar_r + 1.0) / cell))
                for ix in range(ix0, ix1 + 1):
                    for iy in range(iy0, iy1 + 1):
                        grid.setdefault((ix, iy), []).append(rec)

    mode_ctx = (fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ)
    result = (cell, grid, mode_ctx)
    if not isolated:
        try:
            pcb_data._thermal_pad_spoke_index_cache = (sig, result)
        except Exception:
            pass
    return result


def _thermal_copper_spatial_index(pcb_data: PCBData):
    """Cached 4.0mm spatial grid of inner-layer board segments (per layer), vias,
    and PTH/NPTH pads with tamper-proof Rust-verified transactional incremental
    append and owner/shallow-copy isolation (Wave 78 / GitHub #56; Codex M1/M2/M3/L4)."""
    from kicad_parser import pad_is_plated_through, Segment as _TCSI_Seg, Via as _TCSI_Via
    isolated = (not isinstance(pcb_data, PCBData)) or bool(getattr(pcb_data, '_isolated_fill', False))
    segs = getattr(pcb_data, 'segments', None) or ()
    vias = getattr(pcb_data, 'vias', None) or ()
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    footprints = getattr(pcb_data, 'footprints', None) or {}
    epoch = getattr(pcb_data, '_copper_epoch', 0)
    n_segs = len(segs)
    n_vias = len(vias)
    sig = (
        epoch,
        id(segs),
        n_segs,
        id(segs[0]) if n_segs else 0,
        id(segs[n_segs // 2]) if n_segs else 0,
        id(segs[-1]) if n_segs else 0,
        id(vias),
        n_vias,
        id(vias[0]) if n_vias else 0,
        id(vias[-1]) if n_vias else 0,
        len(pads_by_net),
        len(footprints),
    )
    prev_cached = None if isolated else pcb_data.__dict__.get('_thermal_copper_spatial_index_cache')
    # Codex M3: verify owner identity so shallow copies never share/mutate parent buckets
    _same_owner = (
        prev_cached is not None
        and len(prev_cached) == 4
        and prev_cached[3] == id(pcb_data)
    )
    # Codex M1: only take the O(1) sig fast-hit when explicitly inside thermal_geom_frozen;
    # otherwise verify full copper & pad geometry digests so in-place edits without an epoch
    # bump can never return stale buckets.
    if _same_owner and prev_cached[0] == sig and bool(getattr(pcb_data, '_thermal_geom_frozen', None)):
        return prev_cached[1]

    cell = 4.0
    inv = 1.0 / cell
    _floor = math.floor

    def _stage_segs_range(start_i, end_i):
        staged = []
        for idx in range(start_i, end_i):
            s = segs[idx]
            if type(s) is _TCSI_Seg:
                lyr = s.layer
                if not lyr or lyr == 'F.Cu' or lyr == 'B.Cu':
                    continue
                sx0 = float(s.start_x)
                sy0 = float(s.start_y)
                sx1 = float(s.end_x)
                sy1 = float(s.end_y)
                sw_h = float(s.width or 0.0) * 0.5
            else:
                lyr = getattr(s, 'layer', None)
                if not lyr or lyr == 'F.Cu' or lyr == 'B.Cu':
                    continue
                sx0 = float(s.start_x)
                sy0 = float(s.start_y)
                sx1 = float(s.end_x)
                sy1 = float(s.end_y)
                sw_h = float(s.width or 0.0) * 0.5
            x0 = (sx0 if sx0 <= sx1 else sx1) - sw_h
            x1 = (sx1 if sx0 <= sx1 else sx0) + sw_h
            y0 = (sy0 if sy0 <= sy1 else sy1) - sw_h
            y1 = (sy1 if sy0 <= sy1 else sy0) + sw_h
            ix0 = int(_floor(x0 * inv))
            ix1 = int(_floor(x1 * inv))
            iy0 = int(_floor(y0 * inv))
            iy1 = int(_floor(y1 * inv))
            staged.append((lyr, ix0, ix1, iy0, iy1, (idx, s)))
        return staged

    def _commit_staged_segs(segs_by_layer_dst, staged):
        for lyr, ix0, ix1, iy0, iy1, item in staged:
            lg = segs_by_layer_dst.get(lyr)
            if lg is None:
                lg = {}
                segs_by_layer_dst[lyr] = lg
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    k = (ix, iy)
                    b = lg.get(k)
                    if b is None:
                        lg[k] = [item]
                    else:
                        b.append(item)

    def _stage_vias_range(start_i, end_i):
        staged = []
        for idx in range(start_i, end_i):
            v = vias[idx]
            vx = float(v.x)
            vy = float(v.y)
            vr = max(float(v.size or 0.0), float(v.drill or 0.0)) * 0.5
            ix0 = int(_floor((vx - vr) * inv))
            ix1 = int(_floor((vx + vr) * inv))
            iy0 = int(_floor((vy - vr) * inv))
            iy1 = int(_floor((vy + vr) * inv))
            staged.append((ix0, ix1, iy0, iy1, (idx, v, vr)))
        return staged

    def _commit_staged_vias(vias_grid_dst, staged):
        for ix0, ix1, iy0, iy1, item in staged:
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    k = (ix, iy)
                    b = vias_grid_dst.get(k)
                    if b is None:
                        vias_grid_dst[k] = [item]
                    else:
                        b.append(item)

    # Codex M2: Digest BOTH pads_by_net (via Rust) AND any footprint-only pads
    # (not already in pads_by_net) so footprint-only NPTH/PTH pad edits always invalidate.
    pads_grid = None
    _psig = None
    if not isolated:
        _pbn_dig = None
        try:
            from grid_router import fast_pads_by_net_geom_digest as _fpbn_dig
            _pbn_dig = _fpbn_dig(pads_by_net)
        except Exception:
            _pbn_dig = None
        if _pbn_dig is not None:
            _pbn_ids = {id(op) for oplist in pads_by_net.values() for op in oplist}
            _fp_extra_sig = []
            for _fp in footprints.values():
                for _op in (getattr(_fp, 'pads', None) or ()):
                    if id(_op) in _pbn_ids:
                        continue
                    _fp_extra_sig.append((
                        id(_op),
                        float(_op.global_x), float(_op.global_y),
                        float(getattr(_op, 'size_x', 0.0) or 0.0),
                        float(getattr(_op, 'size_y', 0.0) or 0.0),
                        getattr(_op, 'pad_type', ''),
                        float(getattr(_op, 'drill', 0.0) or 0.0),
                        float(getattr(_op, 'local_clearance', 0.0) or 0.0),
                        getattr(_op, 'net_id', 0) or 0,
                    ))
            _psig = (id(pcb_data), id(pads_by_net), _pbn_dig, tuple(_fp_extra_sig))
            _pcached = pcb_data.__dict__.get('_thermal_pads_spatial_cache')
            if _pcached is not None and _pcached[0] == _psig:
                pads_grid = _pcached[1]

    if pads_grid is None:
        pads_grid = {}
        seen_p = set()
        p_idx = 0

        def _add_pad_entry(op, onid):
            nonlocal p_idx
            oid = id(op)
            if oid in seen_p:
                return
            is_pth = pad_is_plated_through(op)
            is_npth = (getattr(op, 'pad_type', '') == 'np_thru_hole') or (
                not is_pth and float(getattr(op, 'drill', 0.0) or 0.0) > 0.0
            )
            if not (is_pth or is_npth):
                return
            seen_p.add(oid)
            hx_o, hy_o = _pad_copper_half_extents(op)
            opr = max(hx_o, hy_o, float(getattr(op, 'drill', 0.0) or 0.0) * 0.5) + float(
                getattr(op, 'local_clearance', 0.0) or 0.0
            )
            px, py = float(op.global_x), float(op.global_y)
            ix0 = int(_floor((px - opr) * inv))
            ix1 = int(_floor((px + opr) * inv))
            iy0 = int(_floor((py - opr) * inv))
            iy1 = int(_floor((py + opr) * inv))
            item = (p_idx, onid, op, is_pth, opr)
            p_idx += 1
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    k = (ix, iy)
                    b = pads_grid.get(k)
                    if b is None:
                        pads_grid[k] = [item]
                    else:
                        b.append(item)

        for onid, oplist in pads_by_net.items():
            for op in oplist:
                _add_pad_entry(op, onid)
        for fp in footprints.values():
            for op in (getattr(fp, 'pads', None) or ()):
                _add_pad_entry(op, getattr(op, 'net_id', 0) or 0)
        if not isolated and _psig is not None:
            try:
                pcb_data._thermal_pads_spatial_cache = (_psig, pads_grid)
            except Exception:
                pass

    # Wave 78 + Codex M1/M3/L4: Tamper-proof Rust-verified transactional incremental append
    _pdig_fn = None
    if not isolated and type(segs) is list and type(vias) is list:
        try:
            from grid_router import fast_thermal_copper_prefix_digest_rs as _pdig_fn
        except ImportError:
            _pdig_fn = None

    segs_by_layer = None
    vias_grid = None
    new_meta = None
    if not isolated and _pdig_fn is not None and _same_owner and prev_cached[2] is not None:
        prev_slen, prev_vlen, prev_sh1, prev_sh2, prev_vh1, prev_vh2 = prev_cached[2]
        if n_segs >= prev_slen and n_vias >= prev_vlen:
            try:
                _pd = _pdig_fn(segs, prev_slen, vias, prev_vlen)
            except Exception:
                _pd = None
            if _pd is not None:
                sp1, sp2, sf1, sf2, vp1, vp2, vf1, vf2 = _pd
                _, prev_sbl, prev_vg, _ = prev_cached[1]
                # Codex M3: stage all appended segments/vias FIRST so an exception (e.g. NaN)
                # never leaves prev_sbl / prev_vg partially mutated.
                _staged_s = None
                _staged_v = None
                if sp1 == prev_sh1 and sp2 == prev_sh2:
                    _staged_s = _stage_segs_range(prev_slen, n_segs) if n_segs > prev_slen else []
                if vp1 == prev_vh1 and vp2 == prev_vh2:
                    _staged_v = _stage_vias_range(prev_vlen, n_vias) if n_vias > prev_vlen else []
                if _staged_s is not None:
                    segs_by_layer = prev_sbl
                    if _staged_s:
                        _commit_staged_segs(segs_by_layer, _staged_s)
                if _staged_v is not None:
                    vias_grid = prev_vg
                    if _staged_v:
                        _commit_staged_vias(vias_grid, _staged_v)
                new_meta = (n_segs, n_vias, sf1, sf2, vf1, vf2)

    if segs_by_layer is None:
        segs_by_layer = {}
        _commit_staged_segs(segs_by_layer, _stage_segs_range(0, n_segs))
    if vias_grid is None:
        vias_grid = {}
        _commit_staged_vias(vias_grid, _stage_vias_range(0, n_vias))

    if not isolated and new_meta is None and _pdig_fn is not None:
        try:
            _pd0 = _pdig_fn(segs, n_segs, vias, n_vias)
            if _pd0 is not None:
                _, _, sf1, sf2, _, _, vf1, vf2 = _pd0
                new_meta = (n_segs, n_vias, sf1, sf2, vf1, vf2)
        except Exception:
            new_meta = None

    res = (cell, segs_by_layer, vias_grid, pads_grid)
    if not isolated:
        try:
            pcb_data._thermal_copper_spatial_index_cache = (sig, res, new_meta, id(pcb_data))
        except Exception:
            pass
    return res


def find_starved_foreign_thermals_by_route(
    pcb_data: PCBData,
    new_segs,
    new_vias,
    exclude_net_ids,
    min_spokes: int = 2,
    check_isolated_islands: bool = True,
    extra_base_segs=None,
    extra_base_vias=None,
    *,
    net_clearances: Optional[Dict[int, float]] = None,
    hole_clearance: Optional[float] = None,
) -> List[Dict]:
    """Return descriptors of any foreign inner-layer thermal-relieved PTH pads
    whose surviving spoke count would drop below `min(before_spokes, req_spokes)`
    if `(new_segs, new_vias)` were committed (GitHub #40/#41/#46/#56; Codex
    H1-H5/M1-M8/L1-L5)."""
    if os.environ.get('KICAD_THERMAL_SPOKE_GUARD', '1') == '0':
        return []
    if not new_segs and not new_vias:
        return []
    cell, grid, mode_ctx = _thermal_pad_spoke_index(pcb_data)
    if not grid:
        return []
    fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = mode_ctx

    from geometry_utils import via_on_layer
    from kicad_parser import pad_is_plated_through, pad_drill_capsule

    _nc_map, _hole_clr = _resolve_audit_clearances(pcb_data, net_clearances=net_clearances, hole_clearance=hole_clearance)
    excl = set(exclude_net_ids or ())
    touched = {}
    inv_cell = 1.0 / cell

    # Codex H4: when check_isolated_islands is True, touched-pad discovery MUST
    # conservatively cover the entire square isolation-test domain [-_box_r, +_box_r]
    # including corners and obstacle clearance radii (not just a smaller circular radius).
    _max_cand_clr = _hole_clr
    for _cs in (new_segs or ()):
        _c_nc = float(_nc_map.get(getattr(_cs, 'net_id', 0), 0.0))
        if _c_nc > _max_cand_clr:
            _max_cand_clr = _c_nc
    for _cv in (new_vias or ()):
        _c_nc = float(_nc_map.get(getattr(_cv, 'net_id', 0), 0.0))
        if _c_nc > _max_cand_clr:
            _max_cand_clr = _c_nc
    _iso_grid_extra = (7.6 + _max_cand_clr) if check_isolated_islands else 0.0

    for s in (new_segs or ()):
        sl = getattr(s, 'layer', None)
        if not sl or sl in ('F.Cu', 'B.Cu'):
            continue
        shw = float(getattr(s, 'width', 0.0) or 0.0) * 0.5
        s_nc = float(_nc_map.get(getattr(s, 'net_id', 0), 0.0))
        r_scan = shw + 1.0 + _iso_grid_extra
        sx0, sy0, sx1, sy1 = float(s.start_x), float(s.start_y), float(s.end_x), float(s.end_y)
        ix0 = int(math.floor((min(sx0, sx1) - r_scan) * inv_cell))
        ix1 = int(math.floor((max(sx0, sx1) + r_scan) * inv_cell))
        iy0 = int(math.floor((min(sy0, sy1) - r_scan) * inv_cell))
        iy1 = int(math.floor((max(sy0, sy1) + r_scan) * inv_cell))
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for rec in grid.get((ix, iy), ()):
                    znet, zlayer, p = rec[0], rec[1], rec[2]
                    if znet in excl or zlayer != sl:
                        continue
                    tk = (zlayer, znet, id(p))
                    if tk in touched:
                        continue
                    collar_r = rec[11]
                    if check_isolated_islands:
                        _br = min(14.5, max(6.6, collar_r + 4.5))
                        _s_ext = _br + shw + max(float(rec[7]), float(_nc_map.get(znet, 0.0)), s_nc, _hole_clr) + float(rec[8]) * 0.5 + 0.1
                        px, py = float(p.global_x), float(p.global_y)
                        if _clip_seg_to_box(sx0, sy0, sx1, sy1, px - _s_ext, py - _s_ext, px + _s_ext, py + _s_ext) is not None:
                            touched[tk] = rec
                    else:
                        if _pt_seg_dist(p.global_x, p.global_y, sx0, sy0, sx1, sy1) <= collar_r + shw + 1.0:
                            touched[tk] = rec

    for v in (new_vias or ()):
        vx, vy = float(v.x), float(v.y)
        vr = max(float(getattr(v, 'size', 0.0) or 0.0), float(getattr(v, 'drill', 0.0) or 0.0)) * 0.5
        v_nc = float(_nc_map.get(getattr(v, 'net_id', 0), 0.0))
        r_scan = vr + 1.0 + _iso_grid_extra
        ix0 = int(math.floor((vx - r_scan) * inv_cell))
        ix1 = int(math.floor((vx + r_scan) * inv_cell))
        iy0 = int(math.floor((vy - r_scan) * inv_cell))
        iy1 = int(math.floor((vy + r_scan) * inv_cell))
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for rec in grid.get((ix, iy), ()):
                    znet, zlayer, p = rec[0], rec[1], rec[2]
                    if znet in excl or not via_on_layer(v, zlayer):
                        continue
                    tk = (zlayer, znet, id(p))
                    if tk in touched:
                        continue
                    collar_r = rec[11]
                    if check_isolated_islands:
                        _br = min(14.5, max(6.6, collar_r + 4.5))
                        _v_ext = _br + vr + max(float(rec[7]), float(_nc_map.get(znet, 0.0)), v_nc, _hole_clr) + float(rec[8]) * 0.5 + 0.1
                        if abs(vx - float(p.global_x)) <= _v_ext and abs(vy - float(p.global_y)) <= _v_ext:
                            touched[tk] = rec
                    else:
                        if math.hypot(vx - p.global_x, vy - p.global_y) <= collar_r + vr + 1.0:
                            touched[tk] = rec

    if not touched:
        return []

    _sp_cell, _segs_by_layer, _vias_grid, _pads_grid = _thermal_copper_spatial_index(pcb_data)
    _sp_inv = 1.0 / _sp_cell
    _bi = getattr(pcb_data, 'board_info', None)
    _b_out, _b_cuts = _board_outline_and_cutouts(_bi)
    _b_milled_fsf = _board_milled_contours(_bi)
    _edge_clr_fsf = _resolve_audit_edge_clearance(pcb_data)
    _ko_by_layer: Dict[str, list] = {}
    endangered: List[Dict] = []

    # Per-call memo for immutable ring snapshots (Codex H2)
    _call_ring_snaps: Dict[int, tuple] = {}

    def _snap_ring(r):
        if r is None:
            return None
        rid = id(r)
        s_val = _call_ring_snaps.get(rid)
        if s_val is None:
            s_val = _ring_immutable_snapshot(r)
            _call_ring_snaps[rid] = s_val
        return s_val

    _b_out_snap = tuple(_snap_ring(_bo) for _bo in _norm_board_outlines(_b_out))
    _b_cuts_snap = tuple(_snap_ring(_bc) for _bc in (_b_cuts or ()))
    _b_milled_snap = tuple(_snap_ring(_mc) for _mc in (_b_milled_fsf or ()))
    _ko_snaps_by_layer: Dict[str, tuple] = {}

    _has_extra_s = bool(extra_base_segs)
    _has_extra_v = bool(extra_base_vias)
    _extra_segs_list = list(extra_base_segs) if _has_extra_s else ()
    _extra_vias_list = [
        (ev, max(float(getattr(ev, 'size', 0.0) or 0.0), float(getattr(ev, 'drill', 0.0) or 0.0)) * 0.5)
        for ev in extra_base_vias
    ] if _has_extra_v else ()
    _extra_seg_ids = {id(es) for es in _extra_segs_list} if _has_extra_s else ()
    _extra_via_ids = {id(ev) for ev, _ in _extra_vias_list} if _has_extra_v else ()

    _isolated_pcb = (not isinstance(pcb_data, PCBData)) or bool(getattr(pcb_data, '_isolated_fill', False))
    _iso_cache = None
    if not _isolated_pcb:
        _iso_cache = pcb_data.__dict__.get('_thermal_iso_base_cache')
        if not isinstance(_iso_cache, dict):
            from collections import OrderedDict as _TISO_OD
            _iso_cache = _TISO_OD()
            try:
                pcb_data._thermal_iso_base_cache = _iso_cache
            except Exception:
                _iso_cache = None

    def _query_copper_box(zlayer_q, znet_q, z_cp_q, pad_self, gx_q, gy_q, r_q, need_own_other=False):
        lg = _segs_by_layer.get(zlayer_q)
        ix0 = int(math.floor((gx_q - r_q) * _sp_inv))
        ix1 = int(math.floor((gx_q + r_q) * _sp_inv))
        iy0 = int(math.floor((gy_q - r_q) * _sp_inv))
        iy1 = int(math.floor((gy_q + r_q) * _sp_inv))
        f_segs, o_segs, seen_s = [], [], set()
        seen_s_obj = set() if _has_extra_s else None
        if lg:
            for ix in range(ix0, ix1 + 1):
                for iy in range(iy0, iy1 + 1):
                    for sidx, s in lg.get((ix, iy), ()):
                        if sidx in seen_s:
                            continue
                        seen_s.add(sidx)
                        sw_h = float(s.width or 0.0) * 0.5
                        if (max(s.start_x, s.end_x) + sw_h < gx_q - r_q
                                or min(s.start_x, s.end_x) - sw_h > gx_q + r_q
                                or max(s.start_y, s.end_y) + sw_h < gy_q - r_q
                                or min(s.start_y, s.end_y) - sw_h > gy_q + r_q):
                            continue
                        if seen_s_obj is not None:
                            seen_s_obj.add(id(s))
                        if s.net_id == znet_q:
                            o_segs.append(s)
                        else:
                            f_segs.append(s)
        if _has_extra_s:
            for es in _extra_segs_list:
                if getattr(es, 'layer', None) != zlayer_q:
                    continue
                esid = id(es)
                if esid in seen_s_obj:
                    continue
                sw_h = float(es.width or 0.0) * 0.5
                if (max(es.start_x, es.end_x) + sw_h < gx_q - r_q
                        or min(es.start_x, es.end_x) - sw_h > gx_q + r_q
                        or max(es.start_y, es.end_y) + sw_h < gy_q - r_q
                        or min(es.start_y, es.end_y) - sw_h > gy_q + r_q):
                    continue
                seen_s_obj.add(esid)
                if es.net_id == znet_q:
                    o_segs.append(es)
                else:
                    f_segs.append(es)

        f_vias, o_vias, seen_v = [], [], set()
        seen_v_obj = set() if _has_extra_v else None
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for vidx, v, vr in _vias_grid.get((ix, iy), ()):
                    if vidx in seen_v:
                        continue
                    seen_v.add(vidx)
                    if not via_on_layer(v, zlayer_q):
                        continue
                    if abs(float(v.x) - gx_q) > r_q + vr or abs(float(v.y) - gy_q) > r_q + vr:
                        continue
                    if seen_v_obj is not None:
                        seen_v_obj.add(id(v))
                    if v.net_id == znet_q:
                        if need_own_other:
                            o_vias.append((v, vr))
                    else:
                        f_vias.append((v, vr))
        if _has_extra_v:
            for ev, evr in _extra_vias_list:
                evid = id(ev)
                if evid in seen_v_obj or not via_on_layer(ev, zlayer_q):
                    continue
                if abs(float(ev.x) - gx_q) > r_q + evr or abs(float(ev.y) - gy_q) > r_q + evr:
                    continue
                seen_v_obj.add(evid)
                if ev.net_id == znet_q:
                    if need_own_other:
                        o_vias.append((ev, evr))
                else:
                    f_vias.append((ev, evr))

        f_pads, o_pads, seen_p = [], [], set()
        for ix in range(ix0, ix1 + 1):
            for iy in range(iy0, iy1 + 1):
                for pidx, onid, op, is_pth, opr in _pads_grid.get((ix, iy), ()):
                    if pidx in seen_p:
                        continue
                    seen_p.add(pidx)
                    if abs(op.global_x - gx_q) > r_q + opr or abs(op.global_y - gy_q) > r_q + opr:
                        continue
                    if onid == znet_q and is_pth:
                        if need_own_other and op is not pad_self:
                            if _pad_effective_zone_mode(
                                op, z_cp_q, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ
                            ) != 'none':
                                o_pads.append(op)
                    else:
                        f_pads.append(op)
        return f_segs, o_segs, f_vias, o_vias, f_pads, o_pads

    def _fpad_cache_sig(op):
        dr_val = float(getattr(op, 'drill', 0.0) or 0.0)
        cap_sig = pad_drill_capsule(op) if dr_val > 0.0 else None
        return (
            id(op), float(op.global_x), float(op.global_y),
            _pad_copper_half_extents(op),
            float(getattr(op, 'size_x', 0.0) or 0.0),
            float(getattr(op, 'size_y', 0.0) or 0.0),
            getattr(op, 'shape', ''),
            getattr(op, 'pad_type', ''),
            float(getattr(op, 'rect_rotation', 0.0) or 0.0),
            float(getattr(op, 'roundrect_rratio', 0.0) or 0.0),
            float(getattr(op, 'rotation', 0.0) or 0.0),
            dr_val, cap_sig,
            float(getattr(op, 'local_clearance', 0.0) or 0.0),
            getattr(op, 'net_id', 0) or 0,
            float(_nc_map.get(getattr(op, 'net_id', 0) or 0, 0.0)),
        )

    for rec in touched.values():
        znet, zlayer, p, poly, holes, t_gap, t_bw, z_clr, z_min_th, z_angle, req_s, collar_r, z_cp = rec[:13]
        _hp_raw = rec[13] if len(rec) > 13 else ()
        req_spokes = max(1, min_spokes, req_s)
        gx, gy = float(p.global_x), float(p.global_y)
        _znet_clr = float(_nc_map.get(znet, 0.0))
        _z_bclr_hp = max(0.0, float(z_clr), _znet_clr)
        _hp_zones = tuple(
            (hp_p, hp_h, max(_z_bclr_hp, _sanitize_zone_clr(hp_zc, 0.20), _sanitize_zone_clr(_nc_map.get(hp_nid, 0.0), 0.0)))
            for hp_p, hp_h, hp_nid, hp_zc in _hp_raw
        )
        _eff_clr = max(z_clr, _znet_clr, _hole_clr)
        for _cs in (new_segs or ()):
            _eff_clr = max(_eff_clr, float(_nc_map.get(getattr(_cs, 'net_id', 0), 0.0)))
        for _cv in (new_vias or ()):
            _eff_clr = max(_eff_clr, float(_nc_map.get(getattr(_cv, 'net_id', 0), 0.0)))
        if _has_extra_s:
            for _es in _extra_segs_list:
                _eff_clr = max(_eff_clr, float(_nc_map.get(getattr(_es, 'net_id', 0), 0.0)))
        if _has_extra_v:
            for _ev, _ in _extra_vias_list:
                _eff_clr = max(_eff_clr, float(_nc_map.get(getattr(_ev, 'net_id', 0), 0.0)))
        q_r = collar_r + _eff_clr + 1.5
        if zlayer not in _ko_by_layer:
            _lko = _pour_keepouts_for_layer(_bi, zlayer)
            _ko_by_layer[zlayer] = _lko
            _ksn = []
            for _ki in _lko:
                if isinstance(_ki, tuple) and len(_ki) == 2 and isinstance(_ki[1], (tuple, list)):
                    _ksn.append((_snap_ring(_ki[0]), tuple(_snap_ring(_kh) for _kh in _ki[1])))
                else:
                    _ksn.append((_snap_ring(_ki), ()))
            _ko_snaps_by_layer[zlayer] = tuple(_ksn)
        _layer_kos = _ko_by_layer[zlayer]
        _layer_kos_snap = _ko_snaps_by_layer[zlayer]

        base_segs, own_segs, base_vias, _, base_pads, _ = _query_copper_box(
            zlayer, znet, z_cp, p, gx, gy, q_r, need_own_other=False
        )

        min_exit = max(t_gap, 0.05) + 0.05
        if own_segs and _pad_has_direct_track(p, own_segs, min_exit_mm=min_exit):
            continue

        before_spokes, before_tips = _count_pad_clear_spokes(
            p, poly, holes, t_gap, t_bw, z_clr, z_min_th, z_angle,
            base_segs, base_vias, base_pads,
            znet=znet, net_clearances=_nc_map, hole_clearance=_hole_clr,
            pour_keepouts=_layer_kos,
            board_outline=_b_out, board_cutouts=_b_cuts,
            edge_clearance=_edge_clr_fsf, higher_prio_zones=_hp_zones,
            board_milled_contours=_b_milled_fsf,
        )
        if before_spokes <= 0:
            continue

        # Codex L2: exclude any candidate copper belonging to `znet` itself
        cand_segs = [
            s for s in (new_segs or ())
            if getattr(s, 'layer', None) == zlayer
            and getattr(s, 'net_id', None) != znet
            and id(s) not in _extra_seg_ids
        ]
        cand_vias = [
            (v, max(float(getattr(v, 'size', 0.0) or 0.0), float(getattr(v, 'drill', 0.0) or 0.0)) * 0.5)
            for v in (new_vias or ())
            if via_on_layer(v, zlayer)
            and getattr(v, 'net_id', None) != znet
            and id(v) not in _extra_via_ids
        ]
        if not cand_segs and not cand_vias:
            continue
        after_spokes, after_tips = _count_pad_clear_spokes(
            p, poly, holes, t_gap, t_bw, z_clr, z_min_th, z_angle,
            base_segs + cand_segs, base_vias + cand_vias, base_pads,
            znet=znet, net_clearances=_nc_map, hole_clearance=_hole_clr,
            pour_keepouts=_layer_kos,
            board_outline=_b_out, board_cutouts=_b_cuts,
            edge_clearance=_edge_clr_fsf, higher_prio_zones=_hp_zones,
            board_milled_contours=_b_milled_fsf,
        )
        is_isolated_cut = False
        offending_pts = []
        eff_before = before_spokes
        eff_after = after_spokes
        # Codex M3 + H5: evaluate connected-spoke baseline whenever check_isolated_islands
        # is enabled (including when after_spokes == 0, so a pad ALREADY isolated by prior
        # copper reports eff_before == 0 instead of falsely crediting raw before_spokes!).
        if check_isolated_islands:
            _box_r = min(14.5, max(6.6, collar_r + 4.5))
            _local_cand_segs = [
                cs for cs in cand_segs
                if (max(cs.start_x, cs.end_x) + float(cs.width or 0.0) * 0.5 + _eff_clr + z_min_th * 0.5 >= gx - _box_r
                    and min(cs.start_x, cs.end_x) - float(cs.width or 0.0) * 0.5 - _eff_clr - z_min_th * 0.5 <= gx + _box_r
                    and max(cs.start_y, cs.end_y) + float(cs.width or 0.0) * 0.5 + _eff_clr + z_min_th * 0.5 >= gy - _box_r
                    and min(cs.start_y, cs.end_y) - float(cs.width or 0.0) * 0.5 - _eff_clr - z_min_th * 0.5 <= gy + _box_r)
            ]
            _local_cand_vias = [
                (cv, cvr) for cv, cvr in cand_vias
                if (abs(float(cv.x) - gx) <= _box_r + cvr + _eff_clr + z_min_th * 0.5
                    and abs(float(cv.y) - gy) <= _box_r + cvr + _eff_clr + z_min_th * 0.5)
            ]
            if _local_cand_segs or _local_cand_vias:
                _bf_segs, _bo_segs, _bf_vias, _bo_vias, _bf_pads, _bo_pads = _query_copper_box(
                    zlayer, znet, z_cp, p, gx, gy, _box_r, need_own_other=True
                )
                _max_tr_b = max((max(abs(tx - gx), abs(ty - gy)) for tx, ty in before_tips), default=2.0)
                _bhalf_b = min(14.0, max(6.0, _max_tr_b + 2.0))
                _max_tr_a = max((max(abs(tx - gx), abs(ty - gy)) for tx, ty in after_tips), default=2.0)
                _bhalf_a = min(14.0, max(6.0, _max_tr_a + 2.0))

                # Codex M7: preserve exact M11 fast-path semantics for `_before_conn`
                _has_local_hp_f = False
                for _hp_p, _, _hp_c in _hp_zones:
                    if math.isfinite(_hp_c):
                        _hmf = _bhalf_b + _hp_c + z_min_th * 0.5 + 0.1
                        if not _box_disjoint_from_ring(gx - _hmf, gy - _hmf, gx + _hmf, gy + _hmf, _hp_p):
                            _has_local_hp_f = True
                            break
                _has_local_mc_f = False
                if _b_milled_fsf:
                    _mmf = _bhalf_b + _edge_clr_fsf + z_min_th * 0.5 + 0.1
                    for _mc in _b_milled_fsf:
                        if not _box_disjoint_from_ring(gx - _mmf, gy - _mmf, gx + _mmf, gy + _mmf, _mc):
                            _has_local_mc_f = True
                            break
                _m11_before = (
                    not _bf_segs and not _bf_vias and not _bf_pads
                    and not holes and not _layer_kos and not _b_cuts
                    and not _has_local_hp_f and not _has_local_mc_f
                    and not _bo_pads and not _bo_vias and not _bo_segs
                )

                _base_state = None
                _before_conn = len(before_tips) if _m11_before else None
                _cache_key = None
                if _iso_cache is not None and not _m11_before:
                    _z_bclr_key = max(0.0, float(z_clr), _znet_clr)
                    _poly_snap = _snap_ring(poly)
                    _holes_snap = tuple(_snap_ring(h) for h in (holes or ()))
                    _cache_key = (
                        zlayer, znet, id(p), gx, gy,
                        _pad_copper_half_extents(p),
                        getattr(p, 'shape', ''), getattr(p, 'rect_rotation', 0.0),
                        getattr(p, 'roundrect_rratio', 0.0),
                        t_gap, z_clr, _z_bclr_key, z_min_th, _hole_clr, _bhalf_b,
                        tuple(before_tips),
                        tuple((id(s), s.start_x, s.start_y, s.end_x, s.end_y, s.width, s.net_id, float(_nc_map.get(s.net_id, 0.0))) for s in _bf_segs),
                        tuple((id(v), v.x, v.y, vr, getattr(v, 'drill', 0.0), v.net_id, float(_nc_map.get(v.net_id, 0.0))) for v, vr in _bf_vias),
                        tuple(_fpad_cache_sig(op) for op in _bf_pads),
                        tuple((id(op), float(op.global_x), float(op.global_y), _pad_copper_half_extents(op)) for op in _bo_pads),
                        tuple((id(ov), ov.x, ov.y, ovr) for ov, ovr in _bo_vias),
                        tuple((id(osg), osg.start_x, osg.start_y, osg.end_x, osg.end_y, osg.width) for osg in _bo_segs),
                        _poly_snap, _holes_snap, _layer_kos_snap, _b_out_snap, _b_cuts_snap, _b_milled_snap,
                        _edge_clr_fsf,
                        tuple((_snap_ring(hp_p), tuple(_snap_ring(hh) for hh in hp_h), hp_c) for hp_p, hp_h, hp_c in _hp_zones),
                    )
                    _hit = _iso_cache.get(_cache_key)
                    if _hit is not None:
                        _base_state, _before_conn = _hit
                        _iso_cache.move_to_end(_cache_key)

                if _before_conn is None:
                    _base_state = _build_thermal_box_state(
                        p, before_tips, poly, holes, t_gap, z_clr, z_min_th,
                        _bf_segs, _bf_vias, _bf_pads, _bo_pads, _bo_vias,
                        box_own_segs=_bo_segs, znet=znet, net_clearances=_nc_map,
                        hole_clearance=_hole_clr, pour_keepouts=_layer_kos,
                        board_outline=_b_out, board_cutouts=_b_cuts,
                        box_half_mm=_bhalf_b,
                        edge_clearance=_edge_clr_fsf, higher_prio_zones=_hp_zones,
                        board_milled_contours=_b_milled_fsf,
                    )
                    _before_conn = _count_escaped_tips_from_state(
                        _base_state, before_tips, _base_state['foreign_blocked'],
                        poly=poly, holes=holes,
                        board_outline=_b_out, board_cutouts=_b_cuts,
                    )
                    if _iso_cache is not None and _cache_key is not None:
                        _iso_cache[_cache_key] = (_base_state, _before_conn)
                        while len(_iso_cache) > 64:
                            _iso_cache.popitem(last=False)

                if after_spokes <= 0 or _before_conn < 1:
                    _after_conn = 0
                elif _m11_before or _bhalf_a != _bhalf_b:
                    _after_conn = _pad_spokes_on_isolated_island(
                        p, after_tips, poly, holes, t_gap, z_clr, z_min_th,
                        _bf_segs + _local_cand_segs, _bf_vias + _local_cand_vias,
                        _bf_pads, _bo_pads, _bo_vias,
                        box_own_segs=_bo_segs, znet=znet, net_clearances=_nc_map,
                        hole_clearance=_hole_clr, pour_keepouts=_layer_kos,
                        return_connected_count=True,
                        board_outline=_b_out, board_cutouts=_b_cuts,
                        edge_clearance=_edge_clr_fsf, higher_prio_zones=_hp_zones,
                        board_milled_contours=_b_milled_fsf,
                    )
                else:
                    _z_bclr = _base_state['z_base_clr']
                    _hc_b = _base_state['hc']
                    _th_b = _base_state['throat_pad']
                    _cand_st = []
                    for cs in _local_cand_segs:
                        _r_cs = max(
                            0.0,
                            float(cs.width or 0.0) * 0.5
                            + max(_z_bclr, float(_nc_map.get(getattr(cs, 'net_id', 0), 0.0)))
                            + _th_b - _AUDIT_EPS,
                        )
                        _cand_st.append((
                            float(cs.start_x), float(cs.start_y),
                            float(cs.end_x), float(cs.end_y),
                            _r_cs, _r_cs ** 2,
                        ))
                    _cand_vt = []
                    for cv, cvr in _local_cand_vias:
                        _v_clr_c = max(_z_bclr, float(_nc_map.get(getattr(cv, 'net_id', 0), 0.0)))
                        _r_cv = max(
                            0.0,
                            max(
                                float(cvr) + _v_clr_c,
                                float(getattr(cv, 'drill', 0.0) or 0.0) * 0.5 + max(_v_clr_c, _hc_b),
                            ) + _th_b - _AUDIT_EPS,
                        )
                        _cand_vt.append((float(cv.x), float(cv.y), _r_cv, _r_cv ** 2))
                    _after_foreign = _base_state['foreign_blocked'].copy()
                    _any_new_blk = _stamp_thermal_segs_vias(
                        _after_foreign, _base_state['ax'], _base_state['ay'],
                        _base_state['gx'], _base_state['gy'],
                        _base_state['step'], _base_state['half_n'],
                        _cand_st, _cand_vt, strict_lt=True,
                    )
                    if not _any_new_blk and after_tips == before_tips:
                        _after_conn = _before_conn
                    else:
                        _after_conn = _count_escaped_tips_from_state(
                            _base_state, after_tips, _after_foreign,
                            poly=poly, holes=holes,
                            board_outline=_b_out, board_cutouts=_b_cuts,
                        )
                # Codex M3 + H5: connected spoke counts are authoritative
                eff_before = _before_conn
                eff_after = _after_conn
                if _after_conn < min(_before_conn, req_spokes) and _after_conn < after_spokes:
                    is_isolated_cut = True
                    for _cv, _cvr in _local_cand_vias:
                        offending_pts.append((float(_cv.x), float(_cv.y), _cvr + _eff_clr + z_min_th))
                    for _cs in _local_cand_segs:
                        _crad = float(_cs.width or 0.2) * 0.5 + _eff_clr + z_min_th
                        _clipped = _clip_seg_to_box(
                            float(_cs.start_x), float(_cs.start_y),
                            float(_cs.end_x), float(_cs.end_y),
                            gx - _box_r, gy - _box_r, gx + _box_r, gy + _box_r,
                        )
                        if _clipped is None:
                            continue
                        _cx0, _cy0, _cx1, _cy1 = _clipped
                        _clen = math.hypot(_cx1 - _cx0, _cy1 - _cy0)
                        if _clen <= 1e-6:
                            offending_pts.append((_cx0, _cy0, _crad))
                        else:
                            _pitch = max(0.25, _crad * 0.75)
                            _n_samp = min(48, max(2, int(math.ceil(_clen / _pitch)) + 1))
                            for _i in range(_n_samp):
                                _t = _i / (_n_samp - 1)
                                offending_pts.append((_cx0 + _t * (_cx1 - _cx0), _cy0 + _t * (_cy1 - _cy0), _crad))

        if eff_after < min(eff_before, req_spokes):
            hx_p, hy_p = _pad_copper_half_extents(p)
            endangered.append({
                'znet': znet,
                'layer': zlayer,
                'pad': p,
                'x': gx,
                'y': gy,
                'pr_x': hx_p,
                'pr_y': hy_p,
                't_gap': t_gap,
                't_bw': t_bw,
                'z_clr': _eff_clr,
                'z_min_th': z_min_th,
                'before_spokes': eff_before,
                'after_spokes': eff_after,
                'req_spokes': req_spokes,
                'isolated_island': is_isolated_cut,
                'offending_pts': offending_pts,
            })

    return endangered


def hard_block_thermal_pad_collars(
    obstacles,
    endangered_pads: List[Dict],
    layer_map: Dict[str, int],
    coord: GridCoord,
    config: GridRouteConfig,
    track_width: float,
) -> int:
    """Hard-block track cells (on each pad's zone layer) and through-via cells
    around endangered foreign inner-layer thermal-relieved PTH pads so a retry
    routes cleanly around their thermal spokes (GitHub #41)."""
    if not endangered_pads:
        return 0
    step = float(coord.grid_step)
    if step <= 0.0:
        return 0
    tw_half = float(track_width or getattr(config, 'track_width', 0.2) or 0.2) * 0.5
    via_half = float(getattr(config, 'via_size', 0.45) or 0.45) * 0.5
    total = 0

    def _block_via_all_rungs(v_arr):
        obstacles.add_blocked_vias_batch(v_arr)
        if (hasattr(obstacles, 'rung_count')
                and hasattr(obstacles, 'rung_is_active')
                and hasattr(obstacles, 'add_blocked_vias_rung_batch')):
            _rc = int(obstacles.rung_count())
            for _r in range(1, _rc):
                if obstacles.rung_is_active(_r):
                    obstacles.add_blocked_vias_rung_batch(_r, v_arr)

    for ep in endangered_pads:
        gx_mm, gy_mm = float(ep['x']), float(ep['y'])
        pr = max(float(ep['pr_x']), float(ep['pr_y']))
        t_gap = float(ep['t_gap'])
        z_clr = float(ep['z_clr'])
        z_mth = float(ep.get('z_min_th', 0.20) or 0.20)
        cx, cy = coord.to_grid(gx_mm, gy_mm)

        r_via = pr + t_gap + z_mth + z_clr + via_half + step * 0.5
        rv_cells = int(math.ceil(r_via / step))
        if rv_cells > 0:
            ax = np.arange(-rv_cells, rv_cells + 1, dtype=np.int32)
            dx = (cx + ax).astype(np.float64) * step - gx_mm
            dy = (cy + ax).astype(np.float64) * step - gy_mm
            m = (dx[None, :] ** 2 + dy[:, None] ** 2) <= (r_via * r_via)
            jj, ii = np.nonzero(m)
            if len(ii):
                v_arr = np.ascontiguousarray(
                    np.column_stack([cx + ax[ii], cy + ax[jj]]), dtype=np.int32
                )
                _block_via_all_rungs(v_arr)
                total += len(v_arr)

        li = layer_map.get(ep['layer'])
        if li is not None:
            r_trk = pr + t_gap + z_mth + z_clr + tw_half + step * 0.5
            rt_cells = int(math.ceil(r_trk / step))
            if rt_cells > 0:
                ax = np.arange(-rt_cells, rt_cells + 1, dtype=np.int32)
                dx = (cx + ax).astype(np.float64) * step - gx_mm
                dy = (cy + ax).astype(np.float64) * step - gy_mm
                m = (dx[None, :] ** 2 + dy[:, None] ** 2) <= (r_trk * r_trk)
                jj, ii = np.nonzero(m)
                if len(ii):
                    c_arr = np.ascontiguousarray(
                        np.column_stack([cx + ax[ii], cy + ax[jj], np.full(len(ii), li, dtype=np.int32)]),
                        dtype=np.int32,
                    )
                    obstacles.add_blocked_cells_batch(c_arr)
                    total += len(c_arr)
        # GitHub #46/#40: when an isolated-island cut occurred at a nearby pour
        # bridge, also block the offending via/trace pinch point so the retry
        # routes around the bridge instead of repeating the same cut.
        for _ox, _oy, _orad in (ep.get('offending_pts') or ()):
            _ocx, _ocy = coord.to_grid(_ox, _oy)
            _rv_o = max(0.35, float(_orad)) + via_half
            _rvc = int(math.ceil(_rv_o / step))
            if _rvc > 0:
                ax = np.arange(-_rvc, _rvc + 1, dtype=np.int32)
                dx = (_ocx + ax).astype(np.float64) * step - _ox
                dy = (_ocy + ax).astype(np.float64) * step - _oy
                m = (dx[None, :] ** 2 + dy[:, None] ** 2) <= (_rv_o * _rv_o)
                jj, ii = np.nonzero(m)
                if len(ii):
                    v_arr = np.ascontiguousarray(
                        np.column_stack([_ocx + ax[ii], _ocy + ax[jj]]), dtype=np.int32
                    )
                    _block_via_all_rungs(v_arr)
                    total += len(v_arr)
            if li is not None:
                _rt_o = max(0.35, float(_orad)) + tw_half
                _rtc = int(math.ceil(_rt_o / step))
                if _rtc > 0:
                    ax = np.arange(-_rtc, _rtc + 1, dtype=np.int32)
                    dx = (_ocx + ax).astype(np.float64) * step - _ox
                    dy = (_ocy + ax).astype(np.float64) * step - _oy
                    m = (dx[None, :] ** 2 + dy[:, None] ** 2) <= (_rt_o * _rt_o)
                    jj, ii = np.nonzero(m)
                    if len(ii):
                        c_arr = np.ascontiguousarray(
                            np.column_stack([_ocx + ax[ii], _ocy + ax[jj], np.full(len(ii), li, dtype=np.int32)]),
                            dtype=np.int32,
                        )
                        obstacles.add_blocked_cells_batch(c_arr)
                        total += len(c_arr)
    return total



def _seg_to_rings_min_dist(x0: float, y0: float, x1: float, y1: float, rings) -> float:
    """Minimum Euclidean distance from segment (x0,y0)-(x1,y1) to all edges of `rings`."""
    from geometry_utils import segment_to_segment_distance
    best = float('inf')
    for ring in (rings or ()):
        n = len(ring)
        if n < 2:
            continue
        for i in range(n):
            ax, ay = ring[i]
            bx, by = ring[(i + 1) % n]
            d = segment_to_segment_distance(x0, y0, x1, y1, ax, ay, bx, by)
            if d < best:
                best = d
    return best


def _track_keepouts_for_layer(pcb_data: PCBData, zlayer: str, zname: str) -> Tuple[List[Tuple], List[Tuple]]:
    """Collect ALL keepout polygons active for tracks of `zname` on `zlayer`
    (Codex H1):
      1. Board rule-area keepouts (`board_info.keepouts`) where `tracks_allowed` is False.
      2. User routing keepout zones (`pcb_data.keepout_zones`) covering `zlayer`.
      3. Net-filtered `.kicad_dru` keepouts (`pcb_data._net_keepouts`) binding `zname`
         on `zlayer`, returning `(keepouts, keep_ins)` where each entry is `(poly, holes)`."""
    keepouts: List[Tuple] = []
    keep_ins: List[Tuple] = []
    bi = getattr(pcb_data, 'board_info', None)
    if bi is not None:
        for ko in (getattr(bi, 'keepouts', None) or ()):
            if ko.get('tracks_allowed', True):
                continue
            layers = ko.get('layers')
            if layers and (zlayer not in layers) and ('*.Cu' not in layers):
                continue
            poly = ko.get('polygon')
            if not poly or len(poly) < 3:
                continue
            holes = tuple(h for h in (ko.get('holes') or ()) if h and len(h) >= 3)
            keepouts.append((poly, holes))
    for kz in (getattr(pcb_data, 'keepout_zones', None) or ()):
        # User keepout_zones can be Zone-like objects or dicts
        if isinstance(kz, dict):
            if kz.get('tracks_allowed', False) is True and 'tracks_allowed' in kz:
                continue
            layers = kz.get('layers') or ([kz['layer']] if kz.get('layer') else None)
            poly = kz.get('polygon')
            holes = tuple(h for h in (kz.get('holes') or ()) if h and len(h) >= 3)
        else:
            if getattr(kz, 'tracks_allowed', False) is True and hasattr(kz, 'tracks_allowed'):
                continue
            k_layer = getattr(kz, 'layer', None)
            layers = getattr(kz, 'layers', None) or ([k_layer] if k_layer else None)
            poly = getattr(kz, 'polygon', None)
            holes = tuple(h for h in (getattr(kz, 'holes', None) or ()) if h and len(h) >= 3)
        if layers and (zlayer not in layers) and ('*.Cu' not in layers):
            continue
        if poly and len(poly) >= 3:
            keepouts.append((poly, holes))
    nk_list = getattr(pcb_data, '_net_keepouts', None) or ()
    if nk_list:
        try:
            from net_keepouts import binds as _nk_binds
        except Exception:
            _nk_binds = None
        for ko in nk_list:
            if _nk_binds is not None and not _nk_binds(ko, zname):
                continue
            if ko.get('tracks_allowed', False) is True and not ko.get('keep_in', False):
                continue
            layers = ko.get('layers')
            if layers and (zlayer not in layers) and ('*.Cu' not in layers):
                continue
            poly = ko.get('polygon')
            if not poly or len(poly) < 3:
                continue
            holes = tuple(h for h in (ko.get('holes') or ()) if h and len(h) >= 3)
            if ko.get('keep_in', False):
                keep_ins.append((poly, holes))
            else:
                keepouts.append((poly, holes))
    return keepouts, keep_ins


def _seg_clear_of_keepouts(x0: float, y0: float, x1: float, y1: float, half_w: float,
                           keepouts, keep_ins=()) -> bool:
    """Return True iff the full copper body (width `2 * half_w`) of segment
    `(x0,y0)-(x1,y1)` avoids all `keepouts` (outer poly + interior hole rings;
    Codex H1) and remains inside all `keep_ins`."""
    from obstacle_map import point_in_polygon
    slen = math.hypot(x1 - x0, y1 - y0)
    steps = max(6, int(math.ceil(slen / 0.08)) + 1)
    for item in (keepouts or ()):
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], (tuple, list)):
            kp, khs = item
        else:
            kp, khs = item, ()
        if not kp or len(kp) < 3:
            continue
        for i in range(steps + 1):
            t = i / steps
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            if _point_in_keepout(px, py, kp, khs):
                return False
        if half_w > 0.0:
            if _seg_to_rings_min_dist(x0, y0, x1, y1, [kp]) < half_w - 1e-6:
                return False
            if khs and _seg_to_rings_min_dist(x0, y0, x1, y1, khs) < half_w - 1e-6:
                return False
    for kp, khs in (keep_ins or ()):
        if not kp or len(kp) < 3:
            continue
        for i in range(steps + 1):
            t = i / steps
            px = x0 + (x1 - x0) * t
            py = y0 + (y1 - y0) * t
            if not point_in_polygon(px, py, kp):
                return False
            if khs and any(point_in_polygon(px, py, kh) for kh in khs):
                return False
        if half_w > 0.0:
            if _seg_to_rings_min_dist(x0, y0, x1, y1, [kp]) < half_w - 1e-6:
                return False
            if khs and _seg_to_rings_min_dist(x0, y0, x1, y1, khs) < half_w - 1e-6:
                return False
    return True


def _seg_clear_of_all_foreign_drills_and_rules(
    x0: float, y0: float, x1: float, y1: float,
    width: float, zlayer: str, znet: int, pcb_data: PCBData,
    base_clr: float, hole_clr: float,
    net_clearances: Dict[int, float],
    layer_clr: float,
    track_rules,
    net_to_class: Dict[int, str],
) -> bool:
    """Exact verification for Codex H2 + H3:
      - Every foreign via (on `zlayer` or spanning `zlayer`) and EVERY foreign
        drilled pad (plated OR unplated, circular OR slotted, including offset
        drills) keeps `max(hole_clr, pairwise_clr, local_clr)` from its drill
        wall to the candidate track copper edge.
      - Every foreign segment on `zlayer` obeys `.kicad_dru` track-to-track
        rules (`track_pair_clearance`), per-layer clearance (`layer_clr`), and
        `override_clearance`."""
    from geometry_utils import point_to_segment_distance, segment_to_segment_distance, via_on_layer
    hw = width * 0.5
    sx0, sx1 = (x0, x1) if x0 <= x1 else (x1, x0)
    sy0, sy1 = (y0, y1) if y0 <= y1 else (y1, y0)
    z_cls = net_to_class.get(znet, 'Default')
    eff_base = max(base_clr, layer_clr, float(net_clearances.get(znet, 0.0)))

    def _pair_clr(fnid: int) -> float:
        return max(eff_base, float(net_clearances.get(fnid, 0.0)))

    # 1. Foreign via drills (Codex H2)
    for v in (getattr(pcb_data, 'vias', None) or ()):
        if getattr(v, 'net_id', None) == znet:
            continue
        if not via_on_layer(v, zlayer):
            continue
        vx, vy = float(v.x), float(v.y)
        vdr = float(getattr(v, 'drill', 0.0) or 0.0) * 0.5
        vsz = float(getattr(v, 'size', 0.0) or 0.0) * 0.5
        p_clr = _pair_clr(getattr(v, 'net_id', 0))
        req_cu = p_clr + vsz + hw
        req_dr = max(hole_clr, p_clr) + vdr + hw if vdr > 0.0 else 0.0
        lim = max(req_cu, req_dr)
        if vx < sx0 - lim or vx > sx1 + lim or vy < sy0 - lim or vy > sy1 + lim:
            continue
        d = point_to_segment_distance(vx, vy, x0, y0, x1, y1)
        if d < lim - 1e-4:
            return False

    # 2. Foreign drilled pads (plated AND unplated, slots + offset drills; Codex H2)
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    for fnid, plist in pads_by_net.items():
        if fnid == znet:
            continue
        p_clr = _pair_clr(fnid)
        for op in plist:
            dr = float(getattr(op, 'drill', 0.0) or 0.0)
            dr_w = float(getattr(op, 'drill_w', 0.0) or 0.0)
            dr_h = float(getattr(op, 'drill_h', 0.0) or 0.0)
            if dr <= 0.0 and dr_w <= 0.0 and dr_h <= 0.0:
                continue
            local_c = float(getattr(op, 'local_clearance', 0.0) or 0.0)
            req_h = max(hole_clr, p_clr, local_c)
            ox = float(getattr(op, 'hole_x', None) if getattr(op, 'hole_x', None) is not None else op.global_x)
            oy = float(getattr(op, 'hole_y', None) if getattr(op, 'hole_y', None) is not None else op.global_y)
            if dr_w > 0.0 and dr_h > 0.0 and abs(dr_w - dr_h) > 1e-6:
                half_maj = max(dr_w, dr_h) * 0.5
                half_min = min(dr_w, dr_h) * 0.5
                span = max(0.0, half_maj - half_min)
                rot = math.radians(float(getattr(op, 'rotation', 0.0) or 0.0))
                if dr_h > dr_w:
                    rot += math.pi * 0.5
                dx_s, dy_s = span * math.cos(rot), span * math.sin(rot)
                lim = req_h + half_min + hw
                if (max(ox - abs(dx_s), ox + abs(dx_s)) < sx0 - lim - span
                        or min(ox - abs(dx_s), ox + abs(dx_s)) > sx1 + lim + span
                        or max(oy - abs(dy_s), oy + abs(dy_s)) < sy0 - lim - span
                        or min(oy - abs(dy_s), oy + abs(dy_s)) > sy1 + lim + span):
                    continue
                d = segment_to_segment_distance(
                    x0, y0, x1, y1, ox - dx_s, oy - dy_s, ox + dx_s, oy + dy_s
                )
                if d < lim - 1e-4:
                    return False
            else:
                hr = max(dr, dr_w, dr_h) * 0.5
                lim = req_h + hr + hw
                if ox < sx0 - lim or ox > sx1 + lim or oy < sy0 - lim or oy > sy1 + lim:
                    continue
                d = point_to_segment_distance(ox, oy, x0, y0, x1, y1)
                if d < lim - 1e-4:
                    return False

    # 3. Foreign segments on `zlayer` under .kicad_dru track rules & overrides (Codex H3)
    if track_rules or layer_clr > base_clr:
        from kicad_dru import track_pair_clearance as _dru_tpc
        for s in (getattr(pcb_data, 'segments', None) or ()):
            if s.layer != zlayer or s.net_id == znet:
                continue
            s_clr = _pair_clr(s.net_id)
            if track_rules:
                f_cls = net_to_class.get(s.net_id, 'Default')
                tc = _dru_tpc(track_rules, z_cls, f_cls, zlayer)
                if tc is not None and math.isfinite(float(tc)):
                    s_clr = max(s_clr, float(tc))
            lim = s_clr + hw + float(s.width or 0.0) * 0.5
            if (max(s.start_x, s.end_x) < sx0 - lim or min(s.start_x, s.end_x) > sx1 + lim
                    or max(s.start_y, s.end_y) < sy0 - lim or min(s.start_y, s.end_y) > sy1 + lim):
                continue
            if segment_to_segment_distance(x0, y0, x1, y1, s.start_x, s.start_y, s.end_x, s.end_y) < lim - 1e-4:
                return False

    return True


def reinforce_starved_thermals(
    pcb_data: PCBData,
    net_names=None,
    config=None,
    min_spokes: int = 2,
    clearance: Optional[float] = None,
    track_width: Optional[float] = None,
    min_track_width: Optional[float] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    hole_clearance: Optional[float] = None,
    strict_sizes: bool = False,
    board_edge_clearance: Optional[float] = None,
    project_from: Optional[str] = None,
) -> List[Dict]:
    """Reinforce inner-layer `starved_thermal` PTH pads (0 < spokes_clear < min_spokes,
    e.g. GitHub #51 J_SS2.8 with 1/2 spokes on In1.Cu) by adding a single short,
    DRC-verified direct-connect segment on the plane layer from pad center into a
    connected pour component.

    Hardened against Wave 74 Codex audit findings H1-H4, H8-H9, M1, M7-M8:
    - Rejects non-finite clearances/widths/coordinates (H8).
    - Enforces track keepouts, user keepout_zones, and net-filtered keepouts (H1).
    - Enforces foreign via/plated-hole/slot drill clearance & .kicad_dru layer/track rules (H2/H3).
    - Always enforces copper half-width containment vs board outline & cutouts even at edge_clr=0 (H9).
    - Uses pad/via-only anchor certification and fails closed when ZoneFillModel is unavailable (H4).
    - Enforces strict_sizes / min_track_width floor consistency & atomic batch commit (M7).
    - Matches the exact starved zone on overlapping zones (M8)."""
    from kicad_parser import Segment, pad_is_plated_through, pour_zones
    from obstacle_map import point_in_polygon
    from pcb_modification import _connector_clear
    from single_ended_routing import _seg_foreign_hole_dist
    from routing_defaults import NPTH_TO_TRACK_CLEARANCE

    pours = pour_zones(getattr(pcb_data, 'zones', None))
    if not pours:
        return []

    def _finite_nonneg(val, default: float) -> Optional[float]:
        if val is None:
            return default
        try:
            f = float(val)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(f) or f < 0.0:
            return None
        return f

    _edge_clr_raw = (
        board_edge_clearance if board_edge_clearance is not None
        else (getattr(config, 'board_edge_clearance', None) if config is not None else None)
    )
    if _edge_clr_raw is None:
        _edge_clr_raw = _resolve_audit_edge_clearance(pcb_data)
    _edge_clr = _finite_nonneg(_edge_clr_raw, 0.0)
    _base_clr = _finite_nonneg(
        clearance if clearance is not None
        else (getattr(config, 'clearance', 0.15) if config is not None else 0.15),
        0.15,
    )
    _base_w = _finite_nonneg(
        track_width if track_width is not None
        else (getattr(config, 'track_width', 0.25) if config is not None else 0.25),
        0.25,
    )
    if _edge_clr is None or _base_clr is None or _base_w is None or _base_w <= 0.0:
        return []
    if hole_clearance is not None:
        _hc_check = _finite_nonneg(hole_clearance, 0.0)
        if _hc_check is None:
            return []
    if min_track_width is not None:
        _mw_check = _finite_nonneg(min_track_width, 0.0)
        if _mw_check is None or _mw_check <= 0.0:
            return []
    else:
        _mw_check = None
    if net_clearances:
        for _nv in net_clearances.values():
            if _finite_nonneg(_nv, 0.0) is None:
                return []

    # Codex M7: resolve width floor cleanly; reject conflicting strict_sizes vs min_track_width
    if _mw_check is not None:
        _min_w = _mw_check
    elif config is not None and getattr(config, 'min_track_width', None):
        _min_w = _finite_nonneg(config.min_track_width, _base_w)
        if _min_w is None or _min_w <= 0.0:
            return []
    else:
        _min_w = _base_w if strict_sizes else min(_base_w, 0.15)
    if strict_sizes and _min_w > _base_w + 1e-6:
        return []

    # Codex H3: resolve .kicad_dru layer clearances, track rules, and netclass map
    _layer_clrs: Dict[str, float] = {}
    if config is not None and getattr(config, 'layer_clearances', None):
        for _lk, _lv in config.layer_clearances.items():
            _fv = _finite_nonneg(_lv, 0.0)
            if _fv is None:
                return []
            _layer_clrs[_lk] = _fv
    _track_rules = list(getattr(config, 'track_clearances', None) or ()) if config is not None else []
    _dru_src = project_from or getattr(pcb_data, 'source_path', None) or ''
    if not _layer_clrs:
        try:
            from kicad_dru import board_layer_clearance_map as _blcm, read_board_layer_clearances as _rblc
            _bi_l = getattr(pcb_data, 'board_info', None)
            _cu_l = list(getattr(_bi_l, 'copper_layers', None) or ())
            if _dru_src and _cu_l:
                _dm, _ = _rblc(_dru_src, _cu_l)
                if _dm:
                    _layer_clrs.update(_dm)
            if not _layer_clrs:
                _dm2 = _blcm(pcb_data)
                if _dm2:
                    _layer_clrs.update(_dm2)
        except Exception:
            pass
    if not _track_rules:
        try:
            from kicad_dru import board_track_rules as _btr
            _tr, _ = _btr(pcb_data, _dru_src or None)
            if _tr:
                _track_rules = list(_tr)
        except Exception:
            pass
    if _dru_src and not getattr(pcb_data, '_net_keepouts', None):
        try:
            from kicad_dru import (
                get_pinned_project_snapshot as _pf_get_pin,
                read_board_layer_clearances as _rblc_nk,
                _parse_dru,
            )
            from net_keepouts import derive_area_keepouts as _dak, attach as _nk_attach
            _pf_pin = _pf_get_pin(pcb_data, _dru_src)
            _dru_txt = None
            if isinstance(_pf_pin, dict):
                if _pf_pin.get('has_dru') and _pf_pin.get('dru_text') is not None:
                    _dru_txt = str(_pf_pin.get('dru_text'))
            else:
                _dru_path = os.path.splitext(_dru_src)[0] + '.kicad_dru'
                if os.path.isfile(_dru_path):
                    with open(_dru_path, 'r', encoding='utf-8') as _df:
                        _dru_txt = _df.read()
            if _dru_txt is not None:
                _bi_nk = getattr(pcb_data, 'board_info', None)
                _cu_nk = list(getattr(_bi_nk, 'copper_layers', None) or ())
                _, _, _raw_rules = _parse_dru(_dru_txt, _cu_nk, return_rules=True)
                _derived_nk = _dak(_raw_rules, pcb_data)
                if _derived_nk:
                    _nk_attach(pcb_data, _derived_nk)
        except Exception:
            pass

    _nc_map, _hole_clr = _resolve_audit_clearances(
        pcb_data, net_clearances=net_clearances, hole_clearance=hole_clearance
    )
    if not math.isfinite(_hole_clr) or _hole_clr < 0.0:
        return []
    for _nv in _nc_map.values():
        if not math.isfinite(float(_nv)) or float(_nv) < 0.0:
            return []

    _net_to_class: Dict[int, str] = {}
    if config is not None and getattr(config, 'net_classes', None):
        _net_to_class.update(config.net_classes)

    findings = audit_starved_thermals(
        pcb_data,
        net_names=net_names,
        min_spokes=min_spokes,
        check_isolated_islands=True,
        net_clearances=_nc_map,
        hole_clearance=_hole_clr,
    )
    # Wave 80 (#57, #58): reinforce 1-spoke `starved_thermal` pads AND already
    # other-layer-connected `isolated_island` pads where KiCad fires starved_thermal
    # (never unconnected isolated islands, preserving Codex H4!).
    targets = [
        f for f in findings
        if f.get('kicad_drc_expected', False)
        and int(f.get('spokes_clear', 0) or 0) > 0
        and (
            f.get('kind') == 'starved_thermal'
            or (f.get('kind') == 'isolated_island' and f.get('connected_other_layer', False))
        )
    ]
    if not targets:
        return []

    nets_map = getattr(pcb_data, 'nets', None) or {}
    pads_by_net = getattr(pcb_data, 'pads_by_net', None) or {}
    _bi = getattr(pcb_data, 'board_info', None)
    _b_out, _b_cuts = _board_outline_and_cutouts(_bi)
    _b_milled = _board_milled_contours(_bi)
    _bo_rings = _norm_board_outlines(_b_out)

    fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ = _load_zone_connection_maps(pcb_data)
    _fm_cache: Dict[int, tuple] = {}
    _pko_cache: Dict[str, list] = {}
    _tko_cache: Dict[Tuple[str, str], tuple] = {}

    def _get_zone_model(z):
        zid = id(z)
        if zid in _fm_cache:
            return _fm_cache[zid]
        fm = None
        conn_comps_fn = None
        if _bi is not None:
            try:
                from plane_fill_model import ZoneFillModel as _RFZFM
                _cand = _RFZFM(pcb_data, z, net_clearances=_nc_map, hole_clearance=_hole_clr)
                if getattr(_cand, 'ok', False):
                    fm = _cand
            except Exception:
                fm = None
        if fm is not None:
            from geometry_utils import via_on_layer as _rf_vol
            znet = z.net_id
            zlayer = z.layer
            z_cp = getattr(z, 'connect_pads', 'thermal') or 'thermal'
            z_min_th = float(getattr(z, 'min_thickness', 0.20) or 0.20)
            poly = getattr(z, 'polygon', None) or ()
            xs = [pt[0] for pt in poly]
            ys = [pt[1] for pt in poly]
            px0, px1 = (min(xs), max(xs)) if xs else (0.0, 0.0)
            py0, py1 = (min(ys), max(ys)) if ys else (0.0, 0.0)
            comp_anch: Dict[int, set] = {}
            seg_uf: Dict[int, int] = {}
            total_anch = 0

            def _f(_x: int) -> int:
                _r = _x
                while seg_uf.get(_r, _r) != _r:
                    _r = seg_uf[_r]
                while seg_uf.get(_x, _x) != _r:
                    _nx = seg_uf[_x]
                    seg_uf[_x] = _r
                    _x = _nx
                return _r

            def _u(_a: int, _b: int) -> None:
                _ra, _rb = _f(_a), _f(_b)
                if _ra != _rb:
                    seg_uf[_ra] = _rb

            z_pad_meta = []
            z_via_meta = []
            for _ap in pads_by_net.get(znet, ()):
                if not pad_is_plated_through(_ap):
                    continue
                _m = _pad_effective_zone_mode(_ap, z_cp, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ)
                if _m == 'none':
                    continue
                _ax0, _ay0 = float(_ap.global_x), float(_ap.global_y)
                if not (px0 <= _ax0 <= px1 and py0 <= _ay0 <= py1):
                    continue
                total_anch += 1
                _ahx, _ahy = _pad_copper_half_extents(_ap)
                z_pad_meta.append((('pad', id(_ap)), _ax0, _ay0, max(_ahx, _ahy)))
                try:
                    if _m == 'solid':
                        for _c in _fm_copper_comps_pad(fm, _ap):
                            comp_anch.setdefault(_c, set()).add(('pad', id(_ap)))
                            seg_uf.setdefault(_c, _c)
                    else:
                        _atg, _, _aang = _resolve_pad_thermal_params(_ap, z)
                        _le = z_min_th * 0.5
                        for _, _, _bx, _by, _ux, _uy in _pad_spoke_rays(_ap, _atg, z_angle=_aang):
                            _c = _fm_landing_comp(fm, _bx + _ux * _le, _by + _uy * _le)
                            if _c and _c > 0:
                                _cm = fm.query_component(_bx, _by, 0.0)
                                if _cm in (0, _c):
                                    comp_anch.setdefault(_c, set()).add(('pad', id(_ap)))
                                    seg_uf.setdefault(_c, _c)
                except Exception:
                    pass
            for _av in (getattr(pcb_data, 'vias', None) or ()):
                if _av.net_id == znet and _rf_vol(_av, zlayer):
                    total_anch += 1
                    _avx, _avy = float(_av.x), float(_av.y)
                    _vr_a = max(float(_av.size or 0.0), float(_av.drill or 0.0)) * 0.5
                    z_via_meta.append((('via', id(_av)), _avx, _avy, _vr_a))
                    try:
                        for _c in _fm_copper_comps_disk(fm, _avx, _avy, _vr_a):
                            comp_anch.setdefault(_c, set()).add(('via', id(_av)))
                            seg_uf.setdefault(_c, _c)
                    except Exception:
                        pass
            # Codex H4: segments never create standalone anchor tokens; only union bridged comps
            for _as in (getattr(pcb_data, 'segments', None) or ()):
                if _as.net_id == znet and _as.layer == zlayer:
                    try:
                        _swh = float(_as.width or 0.0) * 0.5
                        _sx0, _sy0 = float(_as.start_x), float(_as.start_y)
                        _sx1, _sy1 = float(_as.end_x), float(_as.end_y)
                        _sl = math.hypot(_sx1 - _sx0, _sy1 - _sy0)
                        _ns = max(1, int(math.ceil(_sl / max(fm.cell * 1.5, 0.20))))
                        _sc = set()
                        for _si in range(_ns + 1):
                            _ft = _si / _ns
                            _sc.update(_fm_copper_comps_disk(
                                fm,
                                _sx0 + (_sx1 - _sx0) * _ft,
                                _sy0 + (_sy1 - _sy0) * _ft,
                                _swh,
                            ))
                        if _sc:
                            _it = iter(_sc)
                            _c0 = next(_it)
                            seg_uf.setdefault(_c0, _c0)
                            for _ck in _it:
                                seg_uf.setdefault(_ck, _ck)
                                _u(_c0, _ck)
                            _minx = min(_sx0, _sx1) - _swh - 0.05
                            _maxx = max(_sx0, _sx1) + _swh + 0.05
                            _miny = min(_sy0, _sy1) - _swh - 0.05
                            _maxy = max(_sy0, _sy1) + _swh + 0.05
                            for _tok, _pmx, _pmy, _pmr in z_pad_meta:
                                if (_pmx + _pmr < _minx or _pmx - _pmr > _maxx
                                        or _pmy + _pmr < _miny or _pmy - _pmr > _maxy):
                                    continue
                                if _pt_seg_dist(_pmx, _pmy, _sx0, _sy0, _sx1, _sy1) <= _pmr + _swh + 0.02:
                                    comp_anch.setdefault(_c0, set()).add(_tok)
                            for _tok, _pmx, _pmy, _pmr in z_via_meta:
                                if (_pmx + _pmr < _minx or _pmx - _pmr > _maxx
                                        or _pmy + _pmr < _miny or _pmy - _pmr > _maxy):
                                    continue
                                if _pt_seg_dist(_pmx, _pmy, _sx0, _sy0, _sx1, _sy1) <= _pmr + _swh + 0.02:
                                    comp_anch.setdefault(_c0, set()).add(_tok)
                    except Exception:
                        pass
            group_anch: Dict[int, set] = {}
            for _c, _ps in comp_anch.items():
                group_anch.setdefault(_f(_c), set()).update(_ps)
            all_c = set(comp_anch.keys()) | set(seg_uf.keys())

            def _make_cc(self_pid: int):
                if total_anch < 2:
                    return None
                _st = ('pad', self_pid)
                return {
                    _c for _c in all_c
                    if len(group_anch.get(_f(_c), ()) - {_st}) > 0
                }
            conn_comps_fn = _make_cc
        _fm_cache[zid] = (fm, conn_comps_fn)
        return fm, conn_comps_fn

    # Codex M7: stage all accepted segments before mutating `pcb_data.segments` atomically
    staged: List[Dict] = []
    staged_segs: List[Segment] = []

    # Index zones by (net_name, layer), highest priority first (Codex M8)
    zones_by_nl: Dict[Tuple[str, str], list] = {}
    for z in pours:
        zlayer = getattr(z, 'layer', None)
        znet = getattr(z, 'net_id', None)
        if not zlayer or zlayer in ('F.Cu', 'B.Cu') or not znet:
            continue
        zname = getattr(z, 'net_name', None) or getattr(nets_map.get(znet), 'name', '')
        if zname:
            zones_by_nl.setdefault((zname, zlayer), []).append(z)
    for _zlist in zones_by_nl.values():
        _zlist.sort(key=lambda _z: (int(getattr(_z, 'priority', 0) or 0), id(_z)), reverse=True)

    for f in targets:
        zname = f['net']
        zlayer = f['layer']
        ref = f['ref']
        pnum = str(f['pad'])
        fx, fy = float(f['x']), float(f['y'])
        if not (math.isfinite(fx) and math.isfinite(fy)):
            continue
        cand_zones = zones_by_nl.get((zname, zlayer)) or ()
        if not cand_zones:
            continue

        # Locate exact pad and matching thermal-relieved zone (Codex M8: skip
        # solid/'none' zones and prefer the zone whose spoke count matches `f`).
        target_pad = None
        target_z = None
        fallback_pair = None
        for z in cand_zones:
            poly = getattr(z, 'polygon', None) or ()
            holes = getattr(z, 'holes', None) or ()
            if len(poly) < 3 or not point_in_polygon(fx, fy, poly):
                continue
            if holes and any(point_in_polygon(fx, fy, h) for h in holes):
                continue
            z_cp_c = getattr(z, 'connect_pads', 'thermal') or 'thermal'
            for p in pads_by_net.get(z.net_id, ()):
                if (p.component_ref == ref and str(p.pad_number) == pnum
                        and abs(float(p.global_x) - fx) < 0.02
                        and abs(float(p.global_y) - fy) < 0.02):
                    _em = _pad_effective_zone_mode(p, z_cp_c, fp_modes, pad_modes_occ, pad_modes_uuid, pad_occ)
                    if _em in ('none', 'solid'):
                        continue
                    if fallback_pair is None:
                        fallback_pair = (p, z)
                    _req_z = max(1, int(getattr(z, 'min_resolved_spokes', min_spokes) or min_spokes))
                    if _req_z == int(f.get('min_spokes', min_spokes)):
                        target_pad, target_z = p, z
                        break
            if target_pad is not None:
                break
        if target_pad is None and fallback_pair is not None:
            target_pad, target_z = fallback_pair
        if target_pad is None or target_z is None:
            continue

        znet = target_z.net_id
        gx, gy = float(target_pad.global_x), float(target_pad.global_y)
        if not (math.isfinite(gx) and math.isfinite(gy)):
            continue
        poly = getattr(target_z, 'polygon', None) or ()
        holes = getattr(target_z, 'holes', None) or ()
        t_gap, t_bw, eff_angle = _resolve_pad_thermal_params(target_pad, target_z)
        z_clr = float(getattr(target_z, 'clearance', 0.20) or 0.20)
        z_min_th = float(getattr(target_z, 'min_thickness', 0.20) or 0.20)
        if not all(math.isfinite(v) and v >= 0.0 for v in (t_gap, t_bw, z_clr, z_min_th)):
            continue
        layer_clr = float(_layer_clrs.get(zlayer, 0.0) or 0.0)
        eff_clr = max(_base_clr, z_clr, layer_clr, float(_nc_map.get(znet, 0.0)))
        req_hole_clr = max(_hole_clr, NPTH_TO_TRACK_CLEARANCE, eff_clr)
        min_exit = max(t_gap, 0.05) + 0.05
        hx_p, hy_p = _pad_copper_half_extents(target_pad)

        # Already reinforced by an existing or staged segment on this layer?
        own_layer_segs = [
            s for s in (list(getattr(pcb_data, 'segments', None) or ()) + staged_segs)
            if s.net_id == znet and s.layer == zlayer
        ]
        if own_layer_segs and _pad_has_direct_track(target_pad, own_layer_segs, min_exit_mm=min_exit):
            continue

        if zlayer not in _pko_cache:
            _pko_cache[zlayer] = _pour_keepouts_for_layer(_bi, zlayer)
        pour_keepouts = _pko_cache[zlayer]
        tko_key = (zlayer, zname)
        if tko_key not in _tko_cache:
            _tko_cache[tko_key] = _track_keepouts_for_layer(pcb_data, zlayer, zname)
        track_keepouts, track_keep_ins = _tko_cache[tko_key]

        # Codex H4: fail closed when ZoneFillModel is unavailable on multi-pad boards
        fm, conn_comps_fn = _get_zone_model(target_z)
        if fm is None:
            continue
        conn_comps = conn_comps_fn(id(target_pad)) if conn_comps_fn is not None else None

        # Width ladder: respect --strict-sizes and fab min_track_width (Codex M7)
        if strict_sizes:
            cand_widths = [_base_w]
        else:
            raw_ws = [max(_min_w, min(t_bw, max(_base_w, t_bw))), max(_min_w, _base_w), _min_w]
            cand_widths = []
            for wv in raw_ws:
                if math.isfinite(wv) and wv >= _min_w - 1e-6 and wv > 0.0:
                    if not any(abs(wv - x) < 1e-4 for x in cand_widths):
                        cand_widths.append(wv)

        rays = []
        seen_dirs = set()
        for _ax, _ay, _bx, _by, _ux, _uy in _pad_spoke_rays(target_pad, t_gap, z_angle=eff_angle):
            tip_d = math.hypot(_bx - gx, _by - gy)
            kdir = (round(_ux, 3), round(_uy, 3))
            seen_dirs.add(kdir)
            rays.append((_ux, _uy, tip_d))
        for deg in (0, 45, 90, 135, 180, 225, 270, 315):
            rad = math.radians(deg)
            _ux, _uy = math.cos(rad), math.sin(rad)
            kdir = (round(_ux, 3), round(_uy, 3))
            if kdir in seen_dirs:
                continue
            seen_dirs.add(kdir)
            rays.append((_ux, _uy, max(hx_p, hy_p) + max(t_gap, 0.05)))

        # Precompute foreign pour zones' actual retained copper (`kept_fill()`) on `zlayer`
        # so reinforcement NEVER crosses or violates clearance against ANY existing foreign
        # zone copper (higher, equal, or lower priority; Codex H1), while allowing a pad
        # sitting inside a foreign zone's drawn outline (carved out by the pad's own clearance
        # halo, e.g. #57 FH21.1) to route cleanly out into its own pour!
        from routing_defaults import PLANE_ZONE_CLEARANCE as _PZC_RF
        _rf_fz_models = []
        for _oz in pours:
            if _oz is target_z or getattr(_oz, 'layer', None) != zlayer:
                continue
            _oz_net = getattr(_oz, 'net_id', None) or 0
            if _oz_net == znet:
                continue
            _oz_poly = getattr(_oz, 'polygon', None)
            if not _oz_poly or len(_oz_poly) < 3:
                continue
            _oz_clr = max(
                eff_clr,
                _sanitize_zone_clr(getattr(_oz, 'clearance', None), float(_PZC_RF)),
                _sanitize_zone_clr(_nc_map.get(_oz_net, 0.0), 0.0),
            )
            from plane_fill_model import kept_fill as _rf_kept_fill
            _oz_fm, _ = _get_zone_model(_oz)
            if _oz_fm is not None and getattr(_oz_fm, 'ok', False):
                _oz_raw = _oz_fm.labels > 0
                if not _oz_raw.any():
                    _oz_kf = None
                else:
                    _k_tmp = _rf_kept_fill(pcb_data, _oz, _oz_fm)
                    _oz_kf = _k_tmp if (_k_tmp is not None and _k_tmp.any()) else _oz_raw
            else:
                _oz_kf = None
            _rf_fz_models.append((_oz, _oz_clr, _oz_fm, _oz_kf))

        def _seg_clears_foreign_zone_copper(_x0, _y0, _x1, _y1, _hw):
            if not _rf_fz_models:
                return True
            _slen = math.hypot(_x1 - _x0, _y1 - _y0)
            _ns = max(4, int(math.ceil(_slen / 0.02)))
            for _oz, _oz_clr, _oz_fm, _oz_kf in _rf_fz_models:
                _req_r = _oz_clr + _hw - 1e-4
                if _oz_fm is None or _oz_kf is None:
                    if _oz_fm is None:
                        # Fail closed against unmodeled foreign zone outline
                        if _seg_hits_keepout(_x0, _y0, _x1, _y1, _oz.polygon, getattr(_oz, 'holes', None) or (), _req_r):
                            return False
                    continue
                _cell = float(_oz_fm.cell)
                _rc = int(math.ceil(_req_r / _cell)) + 1
                _r2 = _req_r * _req_r
                _nx_f, _ny_f = _oz_fm.nx, _oz_fm.ny
                _x0_f, _y0_f = _oz_fm.x0, _oz_fm.y0
                for _si in range(_ns + 1):
                    _tf = _si / _ns
                    _px = _x0 + (_x1 - _x0) * _tf
                    _py = _y0 + (_y1 - _y0) * _tf
                    _ci = int(math.floor((_px - _x0_f) / _cell))
                    _cj = int(math.floor((_py - _y0_f) / _cell))
                    _i0, _i1 = max(0, _ci - _rc), min(_nx_f, _ci + _rc + 1)
                    _j0, _j1 = max(0, _cj - _rc), min(_ny_f, _cj + _rc + 1)
                    if _i0 >= _i1 or _j0 >= _j1:
                        continue
                    _sub = _oz_kf[_i0:_i1, _j0:_j1]
                    if not _sub.any():
                        continue
                    _oi, _oj = np.nonzero(_sub)
                    _cx_o = _x0_f + (_i0 + _oi + 0.5) * _cell
                    _cy_o = _y0_f + (_j0 + _oj + 0.5) * _cell
                    # Measure distance to occupied cell's nearest square corner (conservative by cell*sqrt(2)/2)
                    _dx_o = np.maximum(np.abs(_cx_o - _px) - _cell * 0.5, 0.0)
                    _dy_o = np.maximum(np.abs(_cy_o - _py) - _cell * 0.5, 0.0)
                    if bool(((_dx_o * _dx_o + _dy_o * _dy_o) < _r2).any()):
                        return False
            return True

        # For `isolated_island` targets (which only enter `targets` when already connected on
        # another layer & expected to trigger KiCad starved_thermal, #58): first try landing in
        # `conn_comps`; if unreachable, allow landing in the pad's own filled island (`_lc > 0`).
        _is_iso_target = (f.get('kind') == 'isolated_island')
        _comp_passes = (True, False) if _is_iso_target else (True,)

        placed_seg = None
        for _require_conn_comp in _comp_passes:
            for w in cand_widths:
                hw = w * 0.5
                for _ux, _uy, tip_d in rays:
                    d_start = max(tip_d + max(z_min_th * 0.5, 0.12), max(hx_p, hy_p) + min_exit + 0.08)
                    for extra in (0.0, 0.15, 0.30, 0.50, 0.75):
                        dist = d_start + extra
                        ex = round(gx + _ux * dist, 4)
                        ey = round(gy + _uy * dist, 4)
                        if not (math.isfinite(ex) and math.isfinite(ey)):
                            continue
                        if not point_in_polygon(ex, ey, poly):
                            continue
                        if holes and any(point_in_polygon(ex, ey, h) for h in holes):
                            continue
                        # Codex H9 + H5: ALWAYS enforce geometric body containment inside
                        # board outline & clearance from cutouts AND milled inner contours!
                        if _bo_rings:
                            _in_bo = True
                            for _si in range(5):
                                _tf = _si / 4.0
                                _px = gx + (ex - gx) * _tf
                                _py = gy + (ey - gy) * _tf
                                if not any(point_in_polygon(_px, _py, bo) for bo in _bo_rings):
                                    _in_bo = False
                                    break
                            if not _in_bo:
                                continue
                            if _seg_to_rings_min_dist(gx, gy, ex, ey, _bo_rings) < _edge_clr + hw - 1e-4:
                                continue
                        if _b_cuts:
                            _hit_cut = False
                            for _si in range(5):
                                _tf = _si / 4.0
                                _px = gx + (ex - gx) * _tf
                                _py = gy + (ey - gy) * _tf
                                if any(point_in_polygon(_px, _py, bc) for bc in _b_cuts):
                                    _hit_cut = True
                                    break
                            if _hit_cut:
                                continue
                            if _seg_to_rings_min_dist(gx, gy, ex, ey, _b_cuts) < _edge_clr + hw - 1e-4:
                                continue
                        if _b_milled:
                            if _seg_to_rings_min_dist(gx, gy, ex, ey, _b_milled) < _edge_clr + hw - 1e-4:
                                continue
                        # Codex H1: check BOTH track keepouts (+ keep_ins) AND pour keepout at landing
                        if not _seg_clear_of_keepouts(gx, gy, ex, ey, hw, track_keepouts, keep_ins=track_keep_ins):
                            continue
                        if pour_keepouts and any(_point_in_keepout(ex, ey, kp, kh) for kp, kh in pour_keepouts):
                            continue
                        # Must land inside a CONNECTED pour component (Codex H4), or own island for #58
                        _lc = _fm_landing_comp(fm, ex, ey)
                        if not _lc or _lc <= 0:
                            continue
                        if _require_conn_comp and conn_comps is not None and _lc not in conn_comps:
                            continue
                        # Strict clearance against ALL foreign zones' actual retained copper (Codex H1)
                        if not _seg_clears_foreign_zone_copper(gx, gy, ex, ey, hw):
                            continue
                        # Exact foreign copper, teardrops, NPTH, via drill, plated-hole drill, & .kicad_dru rules
                        if not _connector_clear(
                            gx, gy, ex, ey, w, zlayer, znet, pcb_data, eff_clr,
                            net_clearances=_nc_map, ignore_foreign_zones=True,
                        ):
                            continue
                        if not _seg_clear_of_all_foreign_drills_and_rules(
                            gx, gy, ex, ey, w, zlayer, znet, pcb_data,
                            eff_clr, req_hole_clr, _nc_map, layer_clr, _track_rules, _net_to_class,
                        ):
                            continue
                        # Also check clearance against any already-staged segments of OTHER nets
                        _hit_staged = False
                        if staged_segs:
                            from geometry_utils import segment_to_segment_distance as _ssd_rf
                            for _ss in staged_segs:
                                if _ss.layer != zlayer or _ss.net_id == znet:
                                    continue
                                _slm = max(eff_clr, float(_nc_map.get(_ss.net_id, 0.0))) + hw + float(_ss.width) * 0.5
                                if _ssd_rf(gx, gy, ex, ey, _ss.start_x, _ss.start_y, _ss.end_x, _ss.end_y) < _slm - 1e-4:
                                    _hit_staged = True
                                    break
                        if _hit_staged:
                            continue
                        cand_seg = Segment(
                            start_x=gx, start_y=gy, end_x=ex, end_y=ey,
                            width=w, layer=zlayer, net_id=znet,
                        )
                        if not _pad_has_direct_track(target_pad, [cand_seg], min_exit_mm=min_exit):
                            continue
                        # Never starve another net's inner thermal pad
                        if find_starved_foreign_thermals_by_route(
                            pcb_data, staged_segs + [cand_seg], [], {znet}, check_isolated_islands=True
                        ):
                            continue
                        placed_seg = cand_seg
                        break
                    if placed_seg is not None:
                        break
                if placed_seg is not None:
                    break
            if placed_seg is not None:
                break

        if placed_seg is not None:
            staged_segs.append(placed_seg)
            staged.append({
                'segment': placed_seg,
                'ref': ref,
                'pad': pnum,
                'net': zname,
                'layer': zlayer,
            })

    # Atomic commit (Codex M7)
    if staged_segs:
        pcb_data.segments.extend(staged_segs)
        pcb_data._copper_epoch = getattr(pcb_data, '_copper_epoch', 0) + 1

    return staged


def reinforce_starved_thermals_file(
    output_file: str,
    net_names=None,
    clearance: float = 0.15,
    track_width: float = 0.25,
    min_track_width: Optional[float] = None,
    net_clearances: Optional[Dict[int, float]] = None,
    net_clearances_by_name: Optional[Dict[str, float]] = None,
    hole_clearance: Optional[float] = None,
    strict_sizes: bool = False,
    board_edge_clearance: Optional[float] = None,
    project_from: Optional[str] = None,
) -> List[Dict]:
    """FILE front for `reinforce_starved_thermals`: parses `output_file`,
    resolves `.kicad_dru` rules from `project_from` (or `output_file`),
    computes DRC-verified direct-connect reinforcement segments for any
    `starved_thermal` PTH pads on processed inner plane nets, and appends them
    to `output_file` (handling KiCad v10 name-nets). Returns the added records."""
    from kicad_parser import parse_kicad_pcb, board_uses_name_nets
    from kicad_writer import generate_segment_sexpr

    pcb = parse_kicad_pcb(output_file)
    if net_clearances is None and net_clearances_by_name:
        _nets = getattr(pcb, 'nets', None) or {}
        net_clearances = {
            nid: float(net_clearances_by_name[n.name])
            for nid, n in _nets.items()
            if getattr(n, 'name', None) in net_clearances_by_name
        }
    added = reinforce_starved_thermals(
        pcb,
        net_names=net_names,
        clearance=clearance,
        track_width=track_width,
        min_track_width=min_track_width,
        net_clearances=net_clearances,
        hole_clearance=hole_clearance,
        strict_sizes=strict_sizes,
        board_edge_clearance=board_edge_clearance,
        project_from=project_from or output_file,
    )
    if not added:
        return []
    with open(output_file, 'r', encoding='utf-8') as f:
        content = f.read()
    n2n = getattr(pcb, 'net_id_to_name', {}) or {}
    v10 = board_uses_name_nets(content)
    sexprs = []
    for rec in added:
        s = rec['segment']
        sexprs.append(generate_segment_sexpr(
            (s.start_x, s.start_y), (s.end_x, s.end_y),
            s.width, s.layer, s.net_id,
            n2n.get(s.net_id) if v10 else None,
        ))
    lp = content.rfind(')')
    content = content[:lp] + '\n'.join(sexprs) + '\n' + content[lp:]
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(content)
    return added

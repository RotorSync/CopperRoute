#!/usr/bin/env python3
"""Wave 3A verification suite: upstream Dubins y-down heading fix (54b4796eb)
and Rust geometry_kernels (d08cb2b2c, 055916e4d, 9de7f1bb1, 5456c7e47, 76631a4e3),
plus adversarial Codex review regressions.

Runs both standalone (`python tests/test_wt3_upstream_rust.py`) and under pytest.
"""
from collections import OrderedDict
from contextlib import contextmanager
import math
import os
import random
import subprocess
import sys
import types
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, 'py_router'), os.path.join(ROOT, 'py_tools'),
           os.path.join(ROOT, 'rust_router')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import rust_alloc  # noqa: E402,F401
import grid_router  # noqa: E402
from grid_router import (  # noqa: E402
    GridObstacleMap,
    GridRouter,
    PoseRouter,
    capsule_cells,
    capsule_spans,
    component_labels,
    point_segment_distances,
    poly_keepout_cells,
)
import routing_utils  # noqa: E402
from routing_utils import (  # noqa: E402
    GRID_TIE_EPS,
    _capsule_mask,
    segment_blocked_cells_array,
    segment_blocked_spans,
)
from geometry_utils import point_to_segment_distance  # noqa: E402
from check_drc import _point_in_poly  # noqa: E402
from bga_fanout.underpad import _Occ  # noqa: E402
from check_connected import analyze_conn_excluding  # noqa: E402

RUN_ALL_FAST_OK = True


@contextmanager
def _assert_raises(exc_type):
    try:
        yield
    except exc_type:
        return
    raise AssertionError(f'Expected {exc_type.__name__} to be raised')


@contextmanager
def _isolated_capsule_caches():
    old_sc = routing_utils._SEG_SPAN_CACHE
    old_sr = routing_utils._SEG_SPAN_ROWS
    old_cc = routing_utils._SEG_CAPSULE_CACHE
    old_cr = routing_utils._SEG_CAPSULE_ROWS
    routing_utils._SEG_SPAN_CACHE = OrderedDict()
    routing_utils._SEG_SPAN_ROWS = 0
    routing_utils._SEG_CAPSULE_CACHE = OrderedDict()
    routing_utils._SEG_CAPSULE_ROWS = 0
    try:
        yield
    finally:
        routing_utils._SEG_SPAN_CACHE = old_sc
        routing_utils._SEG_SPAN_ROWS = old_sr
        routing_utils._SEG_CAPSULE_CACHE = old_cc
        routing_utils._SEG_CAPSULE_ROWS = old_cr


def _unaligned_view(arr: np.ndarray) -> np.ndarray:
    """Return a deliberately 1-byte-unaligned view with identical values/shape/dtype."""
    raw = arr.tobytes()
    buf = np.empty(len(raw) + 1, dtype=np.uint8)
    buf[1:] = np.frombuffer(raw, dtype=np.uint8)
    view = np.ndarray(shape=arr.shape, dtype=arr.dtype, buffer=buf, offset=1)
    assert not view.flags.aligned
    assert np.array_equal(view, arr)
    return view


def _old_spans(x1, y1, x2, y2, margin, step):
    xs, ys, _gxg, _gyg, mask = _capsule_mask(x1, y1, x2, y2, margin, step)
    sel = np.flatnonzero(mask.any(axis=1))
    if not sel.size:
        return np.empty((0, 3), dtype=np.int32)
    lo = mask.argmax(axis=1)[sel]
    hi = mask.shape[1] - 1 - mask[:, ::-1].argmax(axis=1)[sel]
    out = np.empty((sel.size, 3), dtype=np.int32)
    out[:, 0] = xs[sel]
    out[:, 1] = ys[lo]
    out[:, 2] = ys[hi]
    assert int((out[:, 2] - out[:, 1] + 1).sum()) == int(mask.sum())
    return out


def _old_cells(x1, y1, x2, y2, margin, step):
    _xs, _ys, gxg, gyg, mask = _capsule_mask(x1, y1, x2, y2, margin, step)
    out = np.empty((int(mask.sum()), 2), dtype=np.int32)
    out[:, 0] = gxg[mask]
    out[:, 1] = gyg[mask]
    return out


def _old_block_poly(occ, polys, r, li=None):
    if getattr(occ, '_rust', None) is not None:
        occ._ensure_py_grid_for_fallback()
    pts = [pt for poly in polys for pt in poly]
    if not pts:
        return
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ia, ja = occ.cell(min(xs) - r, min(ys) - r)
    ib, jb = occ.cell(max(xs) + r, max(ys) + r)
    thr = r + 1e-9
    edges = []
    for poly in polys:
        n = len(poly)
        e = []
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            e.append((min(x1, x2) - thr, max(x1, x2) + thr,
                      min(y1, y2) - thr, max(y1, y2) + thr,
                      x1, y1, x2, y2))
        edges.append((poly, e))

    def _within(x, y):
        for poly, e in edges:
            if _point_in_poly(x, y, poly):
                return True
            for (bx0, bx1e, by0, by1e, x1, y1, x2, y2) in e:
                if x < bx0 or x > bx1e or y < by0 or y > by1e:
                    continue
                if point_to_segment_distance(x, y, x1, y1, x2, y2) <= thr:
                    return True
        return False

    for a in range(max(0, ia), min(occ.nx, ib + 1)):
        for b in range(max(0, ja), min(occ.ny, jb + 1)):
            x, y = occ.xy(a, b)
            if _within(x, y):
                if li is None:
                    for k in range(occ.nl):
                        occ.grid[k][a * occ.ny + b] = 1
                else:
                    occ.grid[li][a * occ.ny + b] = 1


def test_exports_and_standalone_loader():
    for name in (
        '__version__',
        'GridObstacleMap',
        'GridRouter',
        'PoseRouter',
        'identify_blocking_obstacles',
        'lane_search',
        'pair_search',
        'capsule_spans',
        'capsule_cells',
        'point_segment_distances',
        'poly_keepout_cells',
        'component_labels',
    ):
        assert hasattr(grid_router, name), f'missing grid_router.{name}'

    # Fresh subprocess without rust_router on sys.path or pre-importing grid_router
    code = (
        "import os, sys\n"
        f"root = {ROOT!r}\n"
        "sys.path.insert(0, os.path.join(root, 'py_router'))\n"
        "from check_connected import analyze_conn_excluding\n"
        "from bga_fanout.underpad import _Occ\n"
        "import routing_utils\n"
        "g = {'num_points': 4, 'pad_ids': [0, 1], "
        "'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 1, 'b', 'F.Cu')], "
        "'edges': [(0, 1)], 'num_segments': 0, 'via_point_ids': {}, 'via_index_repr': {}}\n"
        "assert analyze_conn_excluding(g)['connected'] is True\n"
        "occ = _Occ((0, 0, 1, 1), 0.05, ['F.Cu'])\n"
        "occ.block_poly([[(0.2, 0.2), (0.4, 0.2), (0.4, 0.4), (0.2, 0.4)]], 0.05)\n"
        "assert any(occ.grid[0])\n"
        "mod = routing_utils._kernels()\n"
        "assert mod is not None and hasattr(mod, 'capsule_spans')\n"
        "expected = os.path.realpath(os.path.join(root, 'rust_router'))\n"
        "actual = os.path.realpath(os.path.dirname(mod.__file__))\n"
        "assert actual == expected, f'{actual} != {expected}'\n"
    )
    res = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert res.returncode == 0, f'stdout={res.stdout}\nstderr={res.stderr}'


def test_optional_fallback_and_dispatch():
    key_args = (0.013, 0.021, 0.777, 0.432, 0.15, 0.025)
    expected_spans = _old_spans(*key_args)
    expected_cells = _old_cells(*key_args)

    poly = [[(0.2, 0.2), (0.5, 0.2), (0.5, 0.5), (0.2, 0.5)]]
    ref_occ = _Occ((0, 0, 1, 1), 0.05, ['F.Cu', 'B.Cu'])
    _old_block_poly(ref_occ, poly, 0.05)

    g = {
        'num_points': 4,
        'pad_ids': [0, 1],
        'pad_locations': [(0.0, 0.0, 'P1', 'F.Cu'), (1.0, 0.0, 'P2', 'F.Cu')],
        'edges': [(0, 2), (2, 1)],
        'num_segments': 1,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    expected_conn = analyze_conn_excluding(g, (), (), return_uf=True)
    expected_conn.pop('uf')

    # Verify native path actually dispatches AND propagates kernel ValueError
    calls = {'spans': 0, 'cells': 0, 'poly': 0, 'labels': 0}

    def wrap(name, fn):
        def _inner(*a, **kw):
            calls[name] += 1
            return fn(*a, **kw)
        return _inner

    spy_mod = types.SimpleNamespace(
        capsule_spans=wrap('spans', capsule_spans),
        capsule_cells=wrap('cells', capsule_cells),
        poly_keepout_cells=wrap('poly', poly_keepout_cells),
        component_labels=wrap('labels', component_labels),
    )
    with _isolated_capsule_caches(), mock.patch.object(routing_utils, '_kernels', lambda: spy_mod):
        assert np.array_equal(segment_blocked_spans(*key_args), expected_spans)
        assert np.array_equal(segment_blocked_cells_array(*key_args), expected_cells)
        occ = _Occ((0, 0, 1, 1), 0.05, ['F.Cu', 'B.Cu'])
        occ.block_poly(poly, 0.05)
        assert list(occ.grid) == list(ref_occ.grid)
        assert analyze_conn_excluding(g) == expected_conn
        assert calls == {'spans': 1, 'cells': 1, 'poly': 1, 'labels': 1}
        # Native ValueError must propagate rather than silently fall back
        with _assert_raises(ValueError):
            segment_blocked_spans(0.0, 0.0, 1.0, 1.0, 0.2, 0.0)

    # Test missing extension (None) AND partial Wave-2 module (missing only some symbols)
    partial_mod = types.SimpleNamespace(capsule_spans=capsule_spans)
    for fake_mod in (None, types.SimpleNamespace(), partial_mod):
        with _isolated_capsule_caches(), mock.patch.object(routing_utils, '_kernels', lambda m=fake_mod: m):
            got_s = segment_blocked_spans(*key_args)
            got_c = segment_blocked_cells_array(*key_args)
            assert np.array_equal(got_s, expected_spans)
            assert np.array_equal(got_c, expected_cells)
            assert not got_s.flags.writeable and not got_c.flags.writeable
            assert routing_utils._SEG_SPAN_ROWS == len(got_s)
            assert routing_utils._SEG_CAPSULE_ROWS == len(got_c)

            occ = _Occ((0, 0, 1, 1), 0.05, ['F.Cu', 'B.Cu'])
            occ.block_poly(poly, 0.05)
            assert list(occ.grid) == list(ref_occ.grid)
            assert analyze_conn_excluding(g) == expected_conn

    # Real missing grid_router ModuleNotFoundError caches None; unrelated ImportError propagates
    old_gr = routing_utils._GRID_ROUTER
    try:
        routing_utils._GRID_ROUTER = routing_utils._GRID_ROUTER_UNLOADED
        real_import = __import__

        def _missing_gr(name, *a, **kw):
            if name == 'grid_router':
                e = ModuleNotFoundError("No module named 'grid_router'")
                e.name = 'grid_router'
                raise e
            return real_import(name, *a, **kw)

        with mock.patch('builtins.__import__', side_effect=_missing_gr):
            assert routing_utils._kernels() is None
            assert routing_utils._GRID_ROUTER is None  # cached absence

        routing_utils._GRID_ROUTER = routing_utils._GRID_ROUTER_UNLOADED

        def _broken_dep(name, *a, **kw):
            if name == 'grid_router':
                e = ImportError('dlopen failed: broken native symbol')
                e.name = 'grid_router'
                raise e
            return real_import(name, *a, **kw)

        with mock.patch('builtins.__import__', side_effect=_broken_dep):
            with _assert_raises(ImportError):
                routing_utils._kernels()
    finally:
        routing_utils._GRID_ROUTER = old_gr


def test_capsule_parity_20k_and_float32_and_lru():
    rng = random.Random(81600)
    cases = 20000
    rows = 0
    for _ in range(cases):
        step = rng.choice([0.025, 0.025, 0.05, 0.1, 0.0125, 0.02])

        def co():
            k = rng.random()
            if k < 0.35:
                return rng.randint(-4000, 4000) * step
            if k < 0.45:
                return rng.randint(-4000, 4000) * step + step / 2
            return rng.uniform(-100, 100)

        x1, y1 = co(), co()
        k = rng.random()
        if k < 0.15:
            x2, y2 = x1, y1
        elif k < 0.3:
            x2, y2 = x1 + rng.choice([-1, 0, 1]) * rng.uniform(0, 2), y1
        elif k < 0.4:
            d = rng.uniform(-2, 2)
            x2, y2 = x1 + d, y1 + d
        else:
            x2, y2 = x1 + rng.uniform(-3, 3), y1 + rng.uniform(-3, 3)
        margin = rng.choice([
            rng.randint(1, 12) * step,
            rng.randint(1, 12) * step + GRID_TIE_EPS,
            rng.uniform(0, 0.5),
            0.0,
            GRID_TIE_EPS / 2,
        ])
        want_s = _old_spans(x1, y1, x2, y2, margin, step)
        got_s = capsule_spans(x1, y1, x2, y2, margin, step, GRID_TIE_EPS)
        assert got_s.dtype == np.int32 and got_s.shape == want_s.shape
        assert np.array_equal(got_s, want_s)

        want_c = _old_cells(x1, y1, x2, y2, margin, step)
        got_c = capsule_cells(x1, y1, x2, y2, margin, step, GRID_TIE_EPS)
        assert got_c.dtype == np.int32 and got_c.shape == want_c.shape
        assert np.array_equal(got_c, want_c)
        rows += len(want_c)
    assert rows > 0

    # Codex P1 regression: np.float32 subtraction rounding parity through public wrappers
    f32_args = (np.float32(-1.111), 0.0, np.float32(0.23), 0.0, 0.07000099572767486, 0.1)
    with _isolated_capsule_caches():
        # Warm f64 cache with equal-value Python float keys first to verify no key collision
        f64_args = tuple(float(v) for v in f32_args)
        _ = segment_blocked_spans(*f64_args)
        _ = segment_blocked_cells_array(*f64_args)
        assert np.array_equal(segment_blocked_spans(*f32_args), _old_spans(*f32_args))
        assert np.array_equal(segment_blocked_cells_array(*f32_args), _old_cells(*f32_args))

    # On-node point with margin == eps -> empty; margin == 0 -> squared effective radius > 0
    s_empty = capsule_spans(0.0, 0.0, 0.0, 0.0, GRID_TIE_EPS, 0.1, GRID_TIE_EPS)
    c_empty = capsule_cells(0.0, 0.0, 0.0, 0.0, GRID_TIE_EPS, 0.1, GRID_TIE_EPS)
    assert s_empty.shape == (0, 3) and s_empty.dtype == np.int32
    assert c_empty.shape == (0, 2) and c_empty.dtype == np.int32

    s_zero = capsule_spans(0.0, 0.0, 0.0, 0.0, 0.0, 0.1, GRID_TIE_EPS)
    c_zero = capsule_cells(0.0, 0.0, 0.0, 0.0, 0.0, 0.1, GRID_TIE_EPS)
    assert np.array_equal(s_zero, np.array([[0, 0, 0]], dtype=np.int32))
    assert np.array_equal(c_zero, np.array([[0, 0]], dtype=np.int32))

    # Public cache: read-only, identity on hit, reduced-budget LRU eviction & exact row counts
    with _isolated_capsule_caches():
        k1 = (0.0, 0.0, 0.5, 0.0, 0.1, 0.1)
        k2 = (0.0, 1.0, 0.5, 1.0, 0.1, 0.1)
        k3 = (0.0, 2.0, 0.5, 2.0, 0.1, 0.1)
        a1 = segment_blocked_spans(*k1)
        assert segment_blocked_spans(*k1) is a1
        assert not a1.flags.writeable
        budget_limit = len(a1) * 2
        with mock.patch.object(routing_utils, '_seg_span_row_budget', lambda: budget_limit):
            a2 = segment_blocked_spans(*k2)
            _ = segment_blocked_spans(*k1)  # touch k1 so k2 is LRU
            a3 = segment_blocked_spans(*k3)
            assert k2 not in routing_utils._SEG_SPAN_CACHE
            assert k1 in routing_utils._SEG_SPAN_CACHE and k3 in routing_utils._SEG_SPAN_CACHE
            assert routing_utils._SEG_SPAN_ROWS == sum(
                len(v) for v in routing_utils._SEG_SPAN_CACHE.values()
            )
            assert len(a2) > 0 and len(a3) > 0


def test_capsule_guards():
    base = [0.0, 0.0, 1.0, 1.0, 0.2, 0.1, GRID_TIE_EPS]
    for fn in (capsule_spans, capsule_cells):
        for idx in range(7):
            for bad in (float('nan'), float('inf'), float('-inf')):
                args = list(base)
                args[idx] = bad
                with _assert_raises(ValueError):
                    fn(*args)
        for bad_step in (0.0, -0.0, -0.1, 1e-320):
            with _assert_raises(ValueError):
                fn(0.0, 0.0, 1.0, 1.0, 0.2, bad_step, GRID_TIE_EPS)
        with _assert_raises(ValueError):
            fn(1e300, 0.0, 1e300, 1.0, 0.2, 0.1, GRID_TIE_EPS)
        with _assert_raises(ValueError):
            fn(2147483648.0, 0.0, 2147483648.0, 0.0, 0.5, 1.0, GRID_TIE_EPS)
        # Codex P1 regression: trillion-cell diagonal box must be rejected immediately
        with _assert_raises(ValueError):
            fn(0.0, 0.0, 10.0, 10.0, 0.1, 1e-5, GRID_TIE_EPS)
        ok = fn(2147483600.0, 0.0, 2147483600.0, 0.0, 0.5, 1.0, GRID_TIE_EPS)
        assert len(ok) == 1


def _coord(rng):
    k = rng.random()
    if k < 0.3:
        return round(rng.uniform(-5, 5) / 0.025) * 0.025
    if k < 0.4:
        return rng.choice([0.0, 1e-12, -1e-12, 1e-6])
    return rng.uniform(-5, 5)


def _segment(rng):
    x1, y1 = _coord(rng), _coord(rng)
    k = rng.random()
    if k < 0.15:
        return x1, y1, x1, y1
    if k < 0.3:
        e = rng.choice([1e-6, 3e-6, 9.9e-6, 1.0000001e-5, 2e-5])
        a = rng.uniform(0, 2 * math.pi)
        return x1, y1, x1 + e * math.cos(a), y1 + e * math.sin(a)
    if k < 0.4:
        return x1, y1, x1, _coord(rng)
    return x1, y1, _coord(rng), _coord(rng)


def test_point_segment_distances_parity_20k():
    rng = random.Random(20261118)
    n = 20000
    P = np.empty((n, 2), dtype=np.float64)
    S = np.empty((n, 4), dtype=np.float64)
    for i in range(n):
        S[i] = _segment(rng)
        if rng.random() < 0.2:
            t = rng.choice([0.0, 1.0, 0.5, rng.random()])
            P[i] = (S[i, 0] + t * (S[i, 2] - S[i, 0]), S[i, 1] + t * (S[i, 3] - S[i, 1]))
        else:
            P[i] = (_coord(rng), _coord(rng))
    got = point_segment_distances(P, S)
    assert got.dtype == np.float64 and got.shape == (n,)
    for i in range(n):
        want = point_to_segment_distance(float(P[i, 0]), float(P[i, 1]),
                                         float(S[i, 0]), float(S[i, 1]),
                                         float(S[i, 2]), float(S[i, 3]))
        assert got[i] == want or (math.isnan(got[i]) and math.isnan(want))

    # Unaligned and stepped views must match aligned contiguous result
    got_unaligned = point_segment_distances(_unaligned_view(P[:16]), _unaligned_view(S[:16]))
    assert np.array_equal(got_unaligned, got[:16])
    got_stepped = point_segment_distances(P[:20:2], S[:20:2])
    assert np.array_equal(got_stepped, got[:20:2])

    # Finite overflow matches Python OverflowError
    with _assert_raises(OverflowError):
        point_segment_distances(
            np.array([[1e200, 0.0]], dtype=np.float64),
            np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64),
        )

    empty = point_segment_distances(np.empty((0, 2), dtype=np.float64),
                                    np.empty((0, 4), dtype=np.float64))
    assert empty.shape == (0,) and empty.dtype == np.float64

    sp = point_segment_distances(
        np.array([[float('nan'), 0.0], [float('inf'), 0.0]], dtype=np.float64),
        np.array([[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    assert math.isnan(sp[0]) and math.isinf(sp[1]) and sp[1] > 0

    with _assert_raises(ValueError):
        point_segment_distances(np.zeros((2, 3)), np.zeros((2, 4)))
    with _assert_raises(ValueError):
        point_segment_distances(np.zeros((2, 2)), np.zeros((3, 4)))


def _poly(rng, cx, cy):
    k = rng.random()
    n = rng.choice([1, 2, 3, 3, 4, 4, 5, 6, 8, 12])
    if k < 0.25:
        pts = [(cx + rng.randint(-8, 8) * 0.025, cy + rng.randint(-8, 8) * 0.025) for _ in range(n)]
    else:
        pts = [(cx + rng.uniform(-0.3, 0.3), cy + rng.uniform(-0.3, 0.3)) for _ in range(n)]
    if n > 1 and rng.random() < 0.2:
        i = rng.randrange(n)
        pts.insert(i, pts[i])
    if rng.random() < 0.1:
        x, y = pts[0]
        pts = [(x + i * 0.025, y) for i in range(n)] + pts[1:]
    if rng.random() < 0.05:
        x, y = pts[0]
        pts.insert(1, (x + 3e-6, y - 2e-6))
    return pts


def test_poly_keepout_cells_parity_3k():
    rng = random.Random(4604866)
    cases = 3000
    cells = 0
    for _ in range(cases):
        res = rng.choice([0.025, 0.025, 0.05, 0.0125])
        x0 = rng.choice([0.0, 10.0, rng.uniform(-3, 3)])
        y0 = rng.choice([0.0, -7.5, rng.uniform(-3, 3)])
        bounds = (x0, y0, x0 + rng.uniform(0.5, 1.6), y0 + rng.uniform(0.5, 1.6))
        layers = ['F.Cu', 'In1.Cu', 'B.Cu'][:rng.randint(1, 3)]
        old = _Occ(bounds, res, layers)
        new = _Occ(bounds, res, layers)
        if rng.random() < 0.3:
            old.CELL_EPS = new.CELL_EPS = _Occ.JOINT_CELL_EPS
        cx = rng.uniform(bounds[0] - 0.2, bounds[2] + 0.2)
        cy = rng.uniform(bounds[1] - 0.2, bounds[3] + 0.2)
        polys = [_poly(rng, cx + rng.uniform(-0.2, 0.2), cy + rng.uniform(-0.2, 0.2))
                 for _ in range(rng.choice([1, 1, 2, 3]))]
        r = rng.choice([0.0, res, 2 * res, 3 * res, rng.uniform(0, 0.2)])
        li = None if rng.random() < 0.5 else rng.randrange(len(layers))
        _old_block_poly(old, polys, r, li)
        new.block_poly(polys, r, li)
        assert list(old.grid) == list(new.grid)
        cells += sum(sum(g) for g in old.grid)
    assert cells > 0

    g = _Occ((0, 0, 1, 1), 0.025, ['F.Cu'])
    g.block_poly([], 0.1)
    g.block_poly([[], []], 0.1)
    assert not any(g.grid[0])

    # Unaligned and stepped inputs match normal contiguous call
    sq = np.array([[0.2, 0.2], [0.5, 0.2], [0.5, 0.5], [0.2, 0.5]], dtype=np.float64)
    offs = np.array([0, 4], dtype=np.int64)
    ref_hits = poly_keepout_cells(sq, offs, 0.05, 0.0, 0.0, 0.05, 0, 20, 0, 20, 20)
    unaligned_hits = poly_keepout_cells(
        _unaligned_view(sq), _unaligned_view(offs),
        0.05, 0.0, 0.0, 0.05, 0, 20, 0, 20, 20,
    )
    stepped_offs = np.array([0, 99, 4, 99], dtype=np.int64)[::2]
    stepped_hits = poly_keepout_cells(sq, stepped_offs, 0.05, 0.0, 0.0, 0.05, 0, 20, 0, 20, 20)
    assert np.array_equal(ref_hits, unaligned_hits)
    assert np.array_equal(ref_hits, stepped_hits)

    # Validation: empty, partial offsets, negative bounds, flat index overflow
    empty = poly_keepout_cells(
        np.empty((0, 2), dtype=np.float64),
        np.array([0], dtype=np.int64),
        0.1, 0.0, 0.0, 0.05, 0, 10, 0, 10, 10,
    )
    assert empty.shape == (0,) and empty.dtype == np.int64
    for bad_offs in ([], [0], [1, 4], [0, 3], [0, 5], [4, 0]):
        with _assert_raises(ValueError):
            poly_keepout_cells(
                sq, np.array(bad_offs, dtype=np.int64),
                0.05, 0.0, 0.0, 0.05, 0, 10, 0, 10, 10,
            )
    with _assert_raises(ValueError):
        poly_keepout_cells(sq, offs, 0.05, 0.0, 0.0, 0.05, -1, 10, 0, 10, 10)
    with _assert_raises(ValueError):
        poly_keepout_cells(sq, offs, 0.05, 0.0, 0.0, 0.05, 0, 10, 0, 10, (1 << 62))
    with _assert_raises(ValueError):
        poly_keepout_cells(
            np.zeros((2, 3), dtype=np.float64),
            np.array([0, 2], dtype=np.int64),
            0.1, 0.0, 0.0, 0.05, 0, 10, 0, 10, 10,
        )


def _graph(rng):
    n_segs = rng.randint(0, 40)
    n_pads = rng.randint(0, 12)
    n_vias = rng.randint(0, 6)
    pid = 2 * n_segs
    pad_ids = list(range(pid, pid + n_pads))
    pid += n_pads
    via_point_ids, via_index_repr = {}, {}
    for j in range(n_vias):
        k = rng.randint(1, 3)
        via_point_ids[j] = list(range(pid, pid + k))
        via_index_repr[j] = pid
        pid += k
    num_points = pid
    edges = []
    for i in range(n_segs):
        if rng.random() < 0.9:
            edges.append((2 * i, 2 * i + 1))
    for _ in range(rng.randint(0, 3 * max(1, num_points))):
        if num_points:
            edges.append((rng.randrange(num_points), rng.randrange(num_points)))
    for ids in via_point_ids.values():
        for a, b in zip(ids, ids[1:]):
            edges.append((a, b))
    locs = [
        (rng.choice([1.0, 1.00001, 2.5, 3.123456]),
         rng.choice([0.0, 0.00004, 7.7]),
         'P%d' % rng.randint(1, 3),
         rng.choice(['F.Cu', 'B.Cu']))
        for _ in range(n_pads)
    ]
    g = {
        'num_points': num_points,
        'pad_ids': pad_ids,
        'pad_locations': locs,
        'edges': edges,
        'num_segments': n_segs,
        'via_point_ids': via_point_ids,
        'via_index_repr': via_index_repr,
    }
    if rng.random() < 0.1:
        del g['num_points']
    return g


def test_component_labels_and_conn_parity_5k():
    rng = random.Random(25211)
    for _ in range(5000):
        g = _graph(rng)
        n_segs = g['num_segments']
        ex_s = rng.sample(range(n_segs), rng.randint(0, n_segs)) if n_segs and rng.random() < 0.8 else []
        nv = len(g['via_point_ids'])
        ex_v = rng.sample(range(nv), rng.randint(0, nv)) if nv and rng.random() < 0.5 else []
        new = analyze_conn_excluding(g, ex_s, ex_v)
        old = analyze_conn_excluding(g, ex_s, ex_v, return_uf=True)
        old.pop('uf')
        again = analyze_conn_excluding(g, ex_s, ex_v)
        assert new == old and again == old

    # Codex P1 regression: mutable inner edge row edges=[[0, 1]] -> edges[0][1] = 2
    g_mut = {
        'num_points': 4,
        'pad_ids': [0, 1],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 1, 'b', 'F.Cu')],
        'edges': [[0, 1]],
        'num_segments': 0,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    assert analyze_conn_excluding(g_mut)['connected'] is True
    g_mut['edges'][0][1] = 2
    assert analyze_conn_excluding(g_mut)['connected'] is False

    # Codex P2 regression: int64 ndarray of shape (1, 2) accepted as edges
    g_np = {
        'num_points': 3,
        'pad_ids': [0, 1],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 1, 'b', 'F.Cu')],
        'edges': np.array([[0, 1]], dtype=np.int64),
        'num_segments': 0,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    assert analyze_conn_excluding(g_np)['connected'] is True

    # Same-length tuple replacement & grown edge list
    g = {
        'num_points': 4,
        'pad_ids': [0, 1],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 1, 'b', 'F.Cu')],
        'edges': [(2, 3)],
        'num_segments': 0,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    assert analyze_conn_excluding(g)['connected'] is False
    g['edges'][0] = (0, 1)
    assert analyze_conn_excluding(g)['connected'] is True
    g['edges'].append((1, 2))
    assert analyze_conn_excluding(g)['connected'] is True

    # One-shot iterator for excluded_seg_indices
    g_iter = {
        'num_points': 4,
        'pad_ids': [2, 3],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 0, 'b', 'F.Cu')],
        'edges': [(0, 1), (0, 2), (1, 3)],
        'num_segments': 1,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    res_iter = analyze_conn_excluding(g_iter, (x for x in [0]))
    ref_iter = analyze_conn_excluding(g_iter, (x for x in [0]), return_uf=True)
    ref_iter.pop('uf')
    assert res_iter == ref_iter and res_iter['connected'] is False and res_iter['num_copper_components'] == 2

    # Codex P1 regression: sparse legacy graph with huge IDs falls back cleanly without OOM
    g_sparse = {
        'pad_ids': [0, 50_000_000],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 0, 'b', 'F.Cu')],
        'edges': [(0, 50_000_000)],
        'num_segments': 0,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    assert analyze_conn_excluding(g_sparse)['connected'] is True

    # Out-of-range and huge irrelevant exclusions on legacy graph without num_points
    g_legacy = {
        'pad_ids': [2, 3],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 0, 'b', 'F.Cu')],
        'edges': [(0, 1), (0, 2), (1, 3)],
        'num_segments': 1,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    for ex in ([5], [-1], [100], [50_000_000]):
        old = analyze_conn_excluding(g_legacy, ex, return_uf=True)
        old.pop('uf')
        assert analyze_conn_excluding(g_legacy, ex) == old

    g_novia = dict(g_legacy)
    del g_novia['via_point_ids']
    with _assert_raises(ValueError):
        analyze_conn_excluding(g_novia, (), [0])

    # Direct component_labels: unaligned/stepped views + bounds validation (incl. n=2**32 no-OOM)
    e_arr = np.array([[0, 1], [1, 2]], dtype=np.int64)
    ex_arr = np.array([1], dtype=np.int64)
    q_arr = np.array([0, 1, 2, 1, 3], dtype=np.int64)
    labs = component_labels(4, e_arr, ex_arr, q_arr).tolist()
    assert labs[1] == labs[3] and len(set(labs)) == 4
    labs_u = component_labels(
        4, _unaligned_view(e_arr), _unaligned_view(ex_arr), _unaligned_view(q_arr)
    ).tolist()
    assert labs_u == labs
    labs_step = component_labels(
        4, e_arr, np.array([1, 0], dtype=np.int64)[::2], np.array([0, 99, 1, 99, 2, 99, 1, 99, 3, 99], dtype=np.int64)[::2]
    ).tolist()
    assert labs_step == labs

    empty_labs = component_labels(
        0,
        np.empty((0, 2), dtype=np.int64),
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=np.int64),
    )
    assert empty_labs.shape == (0,) and empty_labs.dtype == np.int64

    with _assert_raises(ValueError):
        component_labels(-1, np.empty((0, 2), dtype=np.int64),
                         np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64))
    with _assert_raises(ValueError):
        component_labels(1 << 32, np.empty((0, 2), dtype=np.int64),
                         np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64))
    with _assert_raises(ValueError):
        component_labels(0, np.empty((0, 3), dtype=np.int64),
                         np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64))
    with _assert_raises(ValueError):
        component_labels(2, np.array([[0, 5]], dtype=np.int64),
                         np.empty((0,), dtype=np.int64), np.array([0], dtype=np.int64))
    with _assert_raises(ValueError):
        component_labels(2, np.empty((0, 2), dtype=np.int64),
                         np.array([5], dtype=np.int64), np.array([0], dtype=np.int64))
    with _assert_raises(ValueError):
        component_labels(2, np.empty((0, 2), dtype=np.int64),
                         np.empty((0,), dtype=np.int64), np.array([5], dtype=np.int64))


def test_dubins_y_down_eight_headings():
    directions = [(1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1)]
    obs = GridObstacleMap(1)
    pr = PoseRouter(0, 1.0, 0, 3.0, 0)
    for i, (dx, dy) in enumerate(directions):
        path, iters, via_dirs = pr.route_pose(
            obs, 32, 32, 0, i, 32 + 10 * dx, 32 + 10 * dy, 0, i, 500
        )
        assert path == [(32 + k * dx, 32 + k * dy, i, 0) for k in range(11)], (
            f'heading {i} ({dx},{dy}): got {path}'
        )
        assert iters <= 50, f'heading {i} took {iters} iterations (heuristic mis-signed?)'
        assert via_dirs == []


def test_codex_pass2_regressions():
    # 1. Empty NumPy view at unaligned byte offset 1 (must not UB in slice::from_raw_parts)
    buf = np.empty(16, dtype=np.uint8)
    empty_i64_u = np.ndarray(shape=(0,), dtype=np.int64, buffer=buf, offset=1)
    empty_e_u = np.ndarray(shape=(0, 2), dtype=np.int64, buffer=buf, offset=1)
    empty_p_u = np.ndarray(shape=(0, 2), dtype=np.float64, buffer=buf, offset=1)
    empty_s_u = np.ndarray(shape=(0, 4), dtype=np.float64, buffer=buf, offset=1)
    assert component_labels(4, empty_e_u, empty_i64_u, empty_i64_u).shape == (0,)
    assert point_segment_distances(empty_p_u, empty_s_u).shape == (0,)
    assert poly_keepout_cells(empty_p_u, np.array([0], dtype=np.int64),
                              0.1, 0.0, 0.0, 0.05, 0, 5, 0, 5, 5).shape == (0,)

    # 2. Ordinary float projection order parity (0.1, 0.1, 0.7, 0.7, 0.07071167811865474, 0.1)
    c_args = (0.1, 0.1, 0.7, 0.7, 0.07071167811865474, 0.1)
    assert np.array_equal(capsule_spans(*c_args, GRID_TIE_EPS), _old_spans(*c_args))
    assert np.array_equal(capsule_cells(*c_args, GRID_TIE_EPS), _old_cells(*c_args))

    # 3. Narrow np.int8 endpoints stay on NumPy arithmetic AND memoize via type-tagged key
    i8_args = (np.int8(-100), 0, np.int8(100), 0, 0.1, 1)
    py_args = (-100, 0, 100, 0, 0.1, 1)
    with _isolated_capsule_caches():
        py_s = segment_blocked_spans(*py_args)
        i8_s1 = segment_blocked_spans(*i8_args)
        i8_s2 = segment_blocked_spans(*i8_args)
        assert i8_s1 is i8_s2
        assert np.array_equal(i8_s1, _old_spans(*i8_args))
        assert np.array_equal(py_s, _old_spans(*py_args))
        assert len(i8_s1) != len(py_s)

    # 4. Empty inner range (margin < 0 with huge x span) returns immediately without looping
    assert capsule_spans(0.0, 0.0, 1e8, 0.0, -2.0, 1.0, GRID_TIE_EPS).shape == (0, 3)
    assert capsule_cells(0.0, 0.0, 1e8, 0.0, -2.0, 1.0, GRID_TIE_EPS).shape == (0, 2)

    # 5. Sparse explicit num_points and >int64 edge endpoint fall back cleanly
    g_exp_sparse = {
        'num_points': 50_000_001,
        'pad_ids': [0, 50_000_000],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 0, 'b', 'F.Cu')],
        'edges': [(0, 50_000_000)],
        'num_segments': 0,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    assert analyze_conn_excluding(g_exp_sparse)['connected'] is True
    g_u64 = {
        'pad_ids': [0, 1 << 64],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 0, 'b', 'F.Cu')],
        'edges': [(0, 1 << 64)],
        'num_segments': 0,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    assert analyze_conn_excluding(g_u64)['connected'] is True

    # 6. Cache hit after replacing tuple row with np.array([0, 2]) does not raise ValueError
    g_row = {
        'num_points': 4,
        'pad_ids': [0, 1],
        'pad_locations': [(0, 0, 'a', 'F.Cu'), (1, 0, 'b', 'F.Cu')],
        'edges': [(0, 1)],
        'num_segments': 0,
        'via_point_ids': {},
        'via_index_repr': {},
    }
    assert analyze_conn_excluding(g_row)['connected'] is True
    g_row['edges'][0] = np.array([0, 2])
    assert analyze_conn_excluding(g_row)['connected'] is False

    # 7. Distance overflow & NaN clamp parity: (1e154,1e154) -> inf; (1e200,0) on (0,0)->(1e200,0) -> 0.0
    d_inf = point_segment_distances(
        np.array([[1e154, 1e154]], dtype=np.float64),
        np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float64),
    )
    assert math.isinf(d_inf[0]) and d_inf[0] > 0
    d_zero = point_segment_distances(
        np.array([[1e200, 0.0]], dtype=np.float64),
        np.array([[0.0, 0.0, 1e200, 0.0]], dtype=np.float64),
    )
    assert d_zero[0] == 0.0

    # 8. poly_keepout_cells rejects b_hi > ny
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
    with _assert_raises(ValueError):
        poly_keepout_cells(sq, np.array([0, 4], dtype=np.int64),
                           0.1, 0.0, 0.0, 0.5, 0, 1, 0, 3, 2)

    # 9. Outer dispatchers propagate ModuleNotFoundError raised inside _kernels()
    def _boom_kernels():
        e = ModuleNotFoundError("No module named 'rust_alloc'")
        e.name = 'rust_alloc'
        raise e

    with mock.patch.object(routing_utils, '_kernels', _boom_kernels):
        with _assert_raises(ModuleNotFoundError):
            analyze_conn_excluding(g_row)
        occ = _Occ((0, 0, 1, 1), 0.1, ['F.Cu'])
        with _assert_raises(ModuleNotFoundError):
            occ.block_poly([[(0.2, 0.2), (0.5, 0.2), (0.5, 0.5)]], 0.1)

    # Pass-3 regressions:
    # A. Exact check_drc._point_in_poly boundary rule on micro-square bottom edge midpoint
    sq_tiny = [[(0.0, 0.0), (8e-6, 0.0), (8e-6, 8e-6), (0.0, 8e-6)]]
    occ_new = _Occ((4e-6, 0.0, 0.1, 0.1), 0.05, ['F.Cu'])
    occ_old = _Occ((4e-6, 0.0, 0.1, 0.1), 0.05, ['F.Cu'])
    occ_new.block_poly(sq_tiny, 0.0)
    _old_block_poly(occ_old, sq_tiny, 0.0)
    assert list(occ_new.grid) == list(occ_old.grid) and occ_new.grid[0][0] == 1

    # B. Direct sparse component_labels(2**32 - 1) works cleanly without giant allocation
    big_n = (1 << 32) - 1
    assert component_labels(
        big_n,
        np.empty((0, 2), dtype=np.int64),
        np.empty((0,), dtype=np.int64),
        np.empty((0,), dtype=np.int64),
    ).shape == (0,)
    sp_labs = component_labels(
        big_n,
        np.array([[10, big_n - 1]], dtype=np.int64),
        np.empty((0,), dtype=np.int64),
        np.array([10, big_n - 1, 999], dtype=np.int64),
    ).tolist()
    assert sp_labs[0] == sp_labs[1] != sp_labs[2]

    # C. Large built-in Python integer endpoints keep exact int-arithmetic parity
    big_int_args = (0, 0, 111701998, 154659065, 9906599.685934035, 10000000.0)
    with _isolated_capsule_caches():
        assert np.array_equal(
            segment_blocked_cells_array(*big_int_args), _old_cells(*big_int_args)
        )
        assert np.array_equal(
            segment_blocked_spans(*big_int_args), _old_spans(*big_int_args)
        )

    # D. Inclusive signed i32::MIN and i32::MAX endpoints succeed and match _old_cells
    for x in (-2147483648, 2147483647):
        ep_args = (float(x), 0.0, float(x), 0.0, 0.0, 1.0)
        assert np.array_equal(
            capsule_cells(*ep_args, GRID_TIE_EPS), _old_cells(*ep_args)
        )
        assert np.array_equal(
            capsule_spans(*ep_args, GRID_TIE_EPS), _old_spans(*ep_args)
        )

    # E. Pass-4 regression: float32 polygon vertices stay on exact Python fallback
    p_f32 = np.array([(0.1, 0.0), (10.0, 1.0), (0.1, 1.0)], dtype=np.float32)
    occ_f32_new = _Occ((0.59500002, 0.05, 0.69500002, 0.15), 0.025, ['F.Cu'])
    occ_f32_old = _Occ((0.59500002, 0.05, 0.69500002, 0.15), 0.025, ['F.Cu'])
    occ_f32_new.block_poly([p_f32], 0.0)
    _old_block_poly(occ_f32_old, [p_f32], 0.0)
    assert list(occ_f32_new.grid) == list(occ_f32_old.grid) and occ_f32_new.grid[0][0] == 1


def main():
    tests = [
        test_exports_and_standalone_loader,
        test_optional_fallback_and_dispatch,
        test_capsule_parity_20k_and_float32_and_lru,
        test_capsule_guards,
        test_point_segment_distances_parity_20k,
        test_poly_keepout_cells_parity_3k,
        test_component_labels_and_conn_parity_5k,
        test_dubins_y_down_eight_headings,
        test_codex_pass2_regressions,
    ]
    for fn in tests:
        fn()
        print(f'  PASS: {fn.__name__}')
    print(f'ALL {len(tests)} PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())

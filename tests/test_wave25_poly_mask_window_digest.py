"""Wave 25 unit & fuzz parity tests:
- Wave 25A: rasterize_polygon_clear_masks_rs (constant-region + scanline fill + per-edge bbox halo)
  vs brute-force pixel-exact oracle across convex/concave/clipped/all-inside/all-outside/degenerate polygons
- Wave 25B: mask2d_to_vertical_spans_rs & row-major mask2d_shell_impl vs naive Python reference
  (including non-64-aligned widths, >40k shell erosion, checkerboard, solid, empty)
- Wave 25C: fast_window_value_digest & plane_pad_tap._window_key structural hashing, mutation
  invalidation, _trapezoid_unrot_bbox inclusion, private-attr exclusion, and fallback guards
"""
import collections
import math
import os
import random
import sys
import unittest
from types import SimpleNamespace

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
import plane_pad_tap as ppt
from routing_config import GridRouteConfig, GridCoord
from kicad_parser import Pad, Segment, Via


def _ref_rasterize_polygon_clear_masks(poly, step, t_clear, v_clear, tie_eps, need_t, need_v, clip):
    if len(poly) < 3 or step <= 0.0 or (not need_t and not need_v):
        return None
    margin = max(t_clear if need_t else 0.0, v_clear if need_v else 0.0) + step
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    cmin_x, cmax_x = min(xs) - margin, max(xs) + margin
    cmin_y, cmax_y = min(ys) - margin, max(ys) + margin
    if clip is not None:
        cmin_x = max(cmin_x, clip[0])
        cmin_y = max(cmin_y, clip[1])
        cmax_x = min(cmax_x, clip[2])
        cmax_y = min(cmax_y, clip[3])
        if cmin_x > cmax_x or cmin_y > cmax_y:
            return None
    coord = GridCoord(step)
    gx_lo, gy_lo = coord.to_grid(cmin_x, cmin_y)
    gx_hi, gy_hi = coord.to_grid(cmax_x, cmax_y)
    if gx_hi < gx_lo or gy_hi < gy_lo:
        return None
    nx, ny = gx_hi - gx_lo + 1, gy_hi - gy_lo + 1
    n = len(poly)
    edges = []
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        edges.append((x1, y1, y2, dx, dy, dx * dx + dy * dy))
    t_thr = t_clear - tie_eps
    v_thr = v_clear - tie_eps
    t_thr_sq = t_thr * t_thr if t_thr > 0.0 else -1.0
    v_thr_sq = v_thr * v_thr if v_thr > 0.0 else -1.0
    t_m = np.zeros((ny, nx), dtype=bool) if need_t else None
    v_m = np.zeros((ny, nx), dtype=bool) if need_v else None
    for row in range(ny):
        py = (gy_lo + row) * step
        xc = []
        for x1, y1, y2, dx, dy, _ in edges:
            if (y1 > py) != (y2 > py):
                xc.append(x1 + (py - y1) * dx / dy)
        xc.sort()
        for col in range(nx):
            px = (gx_lo + col) * step
            cidx = 0
            while cidx < len(xc) and xc[cidx] <= px:
                cidx += 1
            inside = ((len(xc) - cidx) & 1) == 1
            if inside:
                if need_t:
                    t_m[row, col] = True
                if need_v:
                    v_m[row, col] = True
            else:
                min_d2 = float("inf")
                for x1, y1, y2, dx, dy, lsq in edges:
                    if lsq < 1e-10:
                        d2 = (px - x1) ** 2 + (py - y1) ** 2
                    else:
                        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / lsq))
                        rx = px - (x1 + t * dx)
                        ry = py - (y1 + t * dy)
                        d2 = rx * rx + ry * ry
                    if d2 < min_d2:
                        min_d2 = d2
                if need_t and min_d2 < t_thr_sq:
                    t_m[row, col] = True
                if need_v and min_d2 < v_thr_sq:
                    v_m[row, col] = True
    return gx_lo, gy_lo, t_m, v_m


def _ref_mask_to_spans(mask, gx0, gy0, layer, shell_wall):
    ny, nx = mask.shape
    m = mask.copy()
    if shell_wall > 0 and int(m.sum()) > 40_000:
        er = m.copy()
        for _ in range(shell_wall):
            nxt = np.zeros_like(er)
            if ny >= 3 and nx >= 3:
                nxt[1:-1, 1:-1] = (
                    er[:-2, :-2] & er[:-2, 1:-1] & er[:-2, 2:]
                    & er[1:-1, :-2] & er[1:-1, 1:-1] & er[1:-1, 2:]
                    & er[2:, :-2] & er[2:, 1:-1] & er[2:, 2:]
                )
            er = nxt
        m = m & ~er
    rows = []
    for x in range(nx):
        y = 0
        while y < ny:
            if m[y, x]:
                y0 = y
                while y < ny and m[y, x]:
                    y += 1
                if layer >= 0:
                    rows.append((gx0 + x, gy0 + y0, gy0 + y - 1, layer))
                else:
                    rows.append((gx0 + x, gy0 + y0, gy0 + y - 1))
            else:
                y += 1
    out_cols = 4 if layer >= 0 else 3
    if not rows:
        return np.zeros((0, out_cols), dtype=np.int32)
    return np.asarray(rows, dtype=np.int32)


class TestWave25PolygonRasterizer(unittest.TestCase):
    def test_fuzz_convex_concave_clipped_and_const_region_pixel_exact(self):
        rng = random.Random(2501)
        polys = [
            # Giant rectangle (tests all-inside and all-outside const-region clips)
            [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)],
            # L-shape concave polygon
            [(1.0, 1.0), (6.0, 1.0), (6.0, 3.0), (3.0, 3.0), (3.0, 6.0), (1.0, 6.0)],
            # U-shape with horizontal & vertical edges aligned to grid
            [(0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (4.0, 4.0), (4.0, 1.0), (1.0, 1.0), (1.0, 4.0), (0.0, 4.0)],
            # Star / non-convex with zero-length degenerate edge
            [(2.0, 0.0), (2.5, 1.5), (4.0, 1.5), (2.8, 2.3), (2.8, 2.3), (3.3, 3.8), (2.0, 2.9), (0.7, 3.8), (1.2, 2.3), (0.0, 1.5), (1.5, 1.5)],
        ]
        # Add 20 random star polygons
        for _ in range(20):
            nv = rng.randint(4, 12)
            cx, cy = rng.uniform(2.0, 6.0), rng.uniform(2.0, 6.0)
            pts = []
            for k in range(nv):
                ang = 2.0 * math.pi * k / nv + rng.uniform(-0.15, 0.15)
                rad = rng.uniform(0.8, 3.0)
                pts.append((round(cx + rad * math.cos(ang), 3), round(cy + rad * math.sin(ang), 3)))
            polys.append(pts)

        # Explicit constant-region tests: strictly inside and strictly outside giant rect
        for clip in [
            (5.0, 5.0, 8.0, 8.0),      # all inside giant rect
            (25.0, 25.0, 28.0, 28.0),  # all outside giant rect (clipped out -> None)
            (2.0, 2.0, 4.5, 4.5),      # all inside L-shape? partly overlapping
        ]:
            ref = _ref_rasterize_polygon_clear_masks(polys[0], 0.2, 0.3, 0.5, 1e-9, True, True, clip)
            got = grid_router.rasterize_polygon_clear_masks_rs(polys[0], 0.2, 0.3, 0.5, 1e-9, True, True, clip)
            if ref is None:
                self.assertIsNone(got)
            else:
                self.assertEqual((got[0], got[1]), (ref[0], ref[1]))
                np.testing.assert_array_equal(got[2], ref[2])
                np.testing.assert_array_equal(got[3], ref[3])

        # Also test clip strictly inside the notch of the U-shape (all outside, right edge spans y)
        u_clip_outside = (2.0, 2.0, 3.0, 3.0)
        ref = _ref_rasterize_polygon_clear_masks(polys[2], 0.1, 0.2, 0.3, 1e-9, True, True, u_clip_outside)
        got = grid_router.rasterize_polygon_clear_masks_rs(polys[2], 0.1, 0.2, 0.3, 1e-9, True, True, u_clip_outside)
        self.assertEqual((got[0], got[1]), (ref[0], ref[1]))
        np.testing.assert_array_equal(got[2], ref[2])
        np.testing.assert_array_equal(got[3], ref[3])

        # M4 regression: finite floating-point cancellation counterexample in Pass 0
        poly_cancel = [(1e16, 2.0), (1.0, -1e-20), (1e16, -1e-20)]
        ref_c = _ref_rasterize_polygon_clear_masks(poly_cancel, 1.0, 0.0, 0.0, 0.0, True, True, (0.0, 0.0, 0.0, 1.0))
        got_c = grid_router.rasterize_polygon_clear_masks_rs(poly_cancel, 1.0, 0.0, 0.0, 0.0, True, True, (0.0, 0.0, 0.0, 1.0))
        self.assertEqual((got_c[0], got_c[1]), (ref_c[0], ref_c[1]))
        np.testing.assert_array_equal(got_c[2], ref_c[2])
        np.testing.assert_array_equal(got_c[3], ref_c[3])

        # M5 regression: huge / NaN coordinates must not panic or skip halo
        poly_huge = [(0.0, 0.0), (1e12, 0.0), (1e12, 1e12), (0.0, 1e12)]
        ref_h = _ref_rasterize_polygon_clear_masks(poly_huge, 0.5, 0.3, 0.3, 1e-9, True, False, (-0.5, -0.5, 1.0, 1.0))
        got_h = grid_router.rasterize_polygon_clear_masks_rs(poly_huge, 0.5, 0.3, 0.3, 1e-9, True, False, (-0.5, -0.5, 1.0, 1.0))
        self.assertEqual((got_h[0], got_h[1]), (ref_h[0], ref_h[1]))
        np.testing.assert_array_equal(got_h[2], ref_h[2])

        for idx, poly in enumerate(polys):
            step = rng.choice([0.1, 0.2, 0.25])
            t_clr = rng.choice([0.0, 0.15, 0.35])
            v_clr = rng.choice([0.0, 0.25, 0.45])
            need_t, need_v = rng.choice([(True, True), (True, False), (False, True)])
            clip = None
            if rng.random() < 0.6:
                x0 = rng.uniform(0.0, 5.0)
                y0 = rng.uniform(0.0, 5.0)
                clip = (x0, y0, x0 + rng.uniform(1.0, 4.0), y0 + rng.uniform(1.0, 4.0))
            ref = _ref_rasterize_polygon_clear_masks(poly, step, t_clr, v_clr, 1e-9, need_t, need_v, clip)
            got = grid_router.rasterize_polygon_clear_masks_rs(poly, step, t_clr, v_clr, 1e-9, need_t, need_v, clip)
            if ref is None:
                self.assertIsNone(got, f"poly {idx}")
            else:
                self.assertIsNotNone(got, f"poly {idx}")
                self.assertEqual((got[0], got[1]), (ref[0], ref[1]), f"poly {idx}")
                if need_t:
                    np.testing.assert_array_equal(got[2], ref[2], err_msg=f"t_mask poly {idx}")
                else:
                    self.assertIsNone(got[2])
                if need_v:
                    np.testing.assert_array_equal(got[3], ref[3], err_msg=f"v_mask poly {idx}")
                else:
                    self.assertIsNone(got[3])


class TestWave25Mask2dVerticalSpans(unittest.TestCase):
    def test_strip_mined_spans_and_row_major_shell_exact_parity(self):
        rng = np.random.default_rng(2502)
        shapes = [
            (1, 1), (7, 9), (16, 63), (17, 64), (19, 65),
            (35, 131), (40, 128), (12, 71),
        ]
        for ny, nx in shapes:
            for p in [0.0, 0.15, 0.5, 0.9, 1.0]:
                m = rng.random((ny, nx)) < p
                for layer in [-1, 0, 2]:
                    got = grid_router.mask2d_to_vertical_spans_rs(m, -10, 20, layer, 0)
                    ref = _ref_mask_to_spans(m, -10, 20, layer, 0)
                    np.testing.assert_array_equal(got, ref)

        # >40,000 true cells to exercise row-major mask2d_shell_impl + strip emitter
        m_big = np.zeros((240, 240), dtype=bool)
        m_big[10:230, 15:225] = True
        # Punch a couple of holes + notches so it is NOT all_true
        m_big[80:110, 90:130] = False
        m_big[150:155, 20:200] = False
        m_big[5:12, 230:235] = True
        for sw in [0, 1, 2, 3]:
            for layer in [-1, 1]:
                got = grid_router.mask2d_to_vertical_spans_rs(m_big, 5, -7, layer, sw)
                ref = _ref_mask_to_spans(m_big, 5, -7, layer, sw)
                np.testing.assert_array_equal(got, ref, err_msg=f"shell_wall={sw}, layer={layer}")


class TestWave25WindowValueDigest(unittest.TestCase):
    def test_structural_digest_equality_invalidation_and_fallbacks(self):
        c1 = GridRouteConfig(grid_step=0.1, track_width=0.14, clearance=0.105)
        c2 = GridRouteConfig(grid_step=0.1, track_width=0.14, clearance=0.105)
        d1 = grid_router.fast_window_value_digest(c1)
        d2 = grid_router.fast_window_value_digest(c2)
        self.assertIsNotNone(d1)
        self.assertEqual(d1, d2)

        # Mutating any nested dict/list/set/scalar invalidates immediately
        c2.net_clearances[7] = 0.25
        self.assertNotEqual(grid_router.fast_window_value_digest(c2), d1)
        c2.net_clearances.clear()
        self.assertEqual(grid_router.fast_window_value_digest(c2), d1)

        c2.coplanar_net_ids = {3, 1, 2}
        c1.coplanar_net_ids = {2, 3, 1}
        self.assertEqual(
            grid_router.fast_window_value_digest(c1),
            grid_router.fast_window_value_digest(c2),
        )

        # Private attrs ignored EXCEPT _trapezoid_unrot_bbox (appended LAST matching _window_value);
        # M1: field insertion order is preserved (matches vars(value).items())
        o1 = SimpleNamespace(a=1, b=[1.0, 2.0], _cache=123)
        o2 = SimpleNamespace(a=1, b=(1.0, 2.0), _cache=999)
        self.assertEqual(
            grid_router.fast_window_value_digest(o1),
            grid_router.fast_window_value_digest(o2),
        )
        o_reord = SimpleNamespace(b=(1.0, 2.0), a=1)
        self.assertNotEqual(
            grid_router.fast_window_value_digest(o1),
            grid_router.fast_window_value_digest(o_reord),
        )
        o2._trapezoid_unrot_bbox = (0.0, 0.0, 1.0, 1.0)
        self.assertNotEqual(
            grid_router.fast_window_value_digest(o1),
            grid_router.fast_window_value_digest(o2),
        )
        # _trapezoid_unrot_bbox position in __dict__ doesn't matter (always hashed last)
        o_trap_first = SimpleNamespace(_trapezoid_unrot_bbox=(0.0, 0.0, 1.0, 1.0), a=1, b=(1.0, 2.0))
        self.assertEqual(
            grid_router.fast_window_value_digest(o2),
            grid_router.fast_window_value_digest(o_trap_first),
        )

        # M2: tuple subclasses (namedtuple) fall back cleanly to Python
        Pt = collections.namedtuple("Pt", ["x", "y"])
        self.assertIsNone(grid_router.fast_window_value_digest(Pt(1.0, 2.0)))

        # M3: graphic_ring scalar tuple accepted; non-scalar custom objects fall back
        g_ok = SimpleNamespace(graphic_ring=((0.0, 0.0), (1.0, 0.0), (1.0, 1.0)))
        self.assertIsNotNone(grid_router.fast_window_value_digest(g_ok))
        g_custom = SimpleNamespace(graphic_ring=(SimpleNamespace(x=1),))
        self.assertIsNone(grid_router.fast_window_value_digest(g_custom))

        # H1: mutating parent dict inside __getattribute__ must not UAF or crash
        holder = {}
        class Mutator:
            def __getattribute__(self, name):
                if name == "__dict__":
                    holder.clear()
                    return {"x": 1}
                return object.__getattribute__(self, name)
        holder["m"] = Mutator()
        self.assertIsNone(grid_router.fast_window_value_digest(holder))

        # H2: forged list subclass cannot collide with _window_key fast sentinel
        class ForgedList(list):
            pass
        k1 = ppt._window_key(c1)
        self.assertIs(k1[0], ppt._WVD_FAST_TAG)
        self.assertIn(GridRouteConfig, k1[2])  # M6: type pinned in key
        forged = ForgedList([k1[0], k1[1], k1[2]])
        k_forged = ppt._window_key(forged)
        self.assertIs(k_forged[0], ppt._WVD_PY_TAG)
        self.assertNotEqual(k1, k_forged)

        # Fallbacks return None cleanly (no false cache hits!)
        self.assertIsNone(grid_router.fast_window_value_digest(collections.OrderedDict([("a", 1)])))
        self.assertIsNone(grid_router.fast_window_value_digest(collections.defaultdict(int, a=1)))
        self.assertIsNone(grid_router.fast_window_value_digest(float("nan")))
        self.assertIsNone(grid_router.fast_window_value_digest(lambda x: x))
        self.assertIsNone(grid_router.fast_window_value_digest(1 << 80))
        cyc = []
        cyc.append(cyc)
        self.assertIsNone(grid_router.fast_window_value_digest(cyc))


if __name__ == "__main__":
    unittest.main()

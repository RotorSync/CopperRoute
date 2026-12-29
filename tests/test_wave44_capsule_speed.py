#!/usr/bin/env python3
"""Wave 44 regression & bit-exact parity tests (in-process fast unit test):
  1. Exact `capsule_box`-matching brute-force oracle vs `capsule_spans` &
     `stamp_plane_seg_capsules_{via,layer}_direct` across:
     - horizontal, vertical, 45°, steep near-vertical, shallow near-horizontal,
       zero-length/point, negative zero, negative coords, sub-ULP grazing,
       tie_eps > margin, single-cell clips, and Codex's exact ill-conditioned
       high-coord reproducer `(10000000.25, 0.0, 10000000.250000002, 6.0, 0.250000000001, 1.0, 0.0)`.
  2. 500 randomized unclipped + 200 randomized clipped capsules (including ill-conditioned steep, grazing, and
     random clip_boxes) verified bit-for-bit against exact brute-force oracle.
  3. `beautify_jog` fallback import verifies `rust_router.grid_router` provides
     `JogForeignIndex`, `jog_direction`, `jog_deviations`, `jog_metrics` when
     top-level `grid_router` is absent.
"""
import importlib
import math
import os
import random
import sys
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY_ROUTER = os.path.join(REPO_ROOT, "py_router")
RUST_ROUTER = os.path.join(REPO_ROOT, "rust_router")
for _p in (REPO_ROOT, PY_ROUTER, RUST_ROUTER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from grid_router import GridObstacleMap, capsule_spans
from plane_obstacle_builder import GRID_TIE_EPS


def _brute_capsule_cells(x1, y1, x2, y2, margin, step, tie_eps, clip_box=None):
    """Exact mirror of Rust `capsule_box` + `capsule_contains`."""
    m_eff = margin - tie_eps
    m_eff_sq = m_eff * m_eff
    if not (m_eff_sq > 0.0):
        return set()
    inv_step = 1.0 / step
    gx0 = int(math.floor((min(x1, x2) - margin) * inv_step))
    gx1 = int(math.ceil((max(x1, x2) + margin) * inv_step))
    gy0 = int(math.floor((min(y1, y2) - margin) * inv_step))
    gy1 = int(math.ceil((max(y1, y2) + margin) * inv_step))
    if gx0 > gx1 or gy0 > gy1:
        return set()
    if clip_box is not None:
        cx0, cy0, cx1, cy1 = clip_box
        if cx0 > cx1 or cy0 > cy1:
            return set()
        gx0 = max(gx0, cx0)
        gx1 = min(gx1, cx1)
        gy0 = max(gy0, cy0)
        gy1 = min(gy1, cy1)
        if gx0 > gx1 or gy0 > gy1:
            return set()
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    out = set()
    for gx in range(gx0, gx1 + 1):
        cx = gx * step
        for gy in range(gy0, gy1 + 1):
            cy = gy * step
            if l2 <= 0.0:
                t = 0.0
            else:
                t = ((cx - x1) * dx + (cy - y1) * dy) / l2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
            ddx = cx - (x1 + t * dx)
            ddy = cy - (y1 + t * dy)
            if ddx * ddx + ddy * ddy < m_eff_sq:
                out.add((gx, gy))
    return out


class TestWave44CapsuleSpeed(unittest.TestCase):
    def test_capsule_spans_exact_cases_and_codex_reproducers(self):
        cases = [
            # Horizontal
            (0.0, 0.0, 6.0, 0.0, 0.45, 0.05, GRID_TIE_EPS),
            (-4.23, -1.77, 3.19, -1.77, 0.37, 0.05, GRID_TIE_EPS),
            (100.0, -0.0, 104.5, -0.0, 0.40, 0.1, GRID_TIE_EPS),
            # Vertical + exact tie + sub-ULP grazing
            (2.5, -3.0, 2.5, 4.0, 0.45, 0.05, GRID_TIE_EPS),
            (2.5, 4.0, 2.5, -3.0, 0.25 + GRID_TIE_EPS + 1e-13, 0.05, GRID_TIE_EPS),
            # Zero-length / point + Codex (0.25,0.25) tie_eps > margin
            (1.13, -2.27, 1.13, -2.27, 0.38, 0.05, GRID_TIE_EPS),
            (0.25, 0.25, 0.25, 0.25, 0.0, 1.0, 1.0),
            # 45-degree and arbitrary diagonal
            (-2.0, -1.5, 3.5, 4.0, 0.48, 0.05, GRID_TIE_EPS),
            # Steep near-vertical + Codex Finding #2 exact reproducers
            (5.0, 0.0, 5.0 + 1e-5, 3.5, 0.30, 0.05, GRID_TIE_EPS),
            (10000000.25, 0.0, 10000000.250000002, 6.0, 0.250000000001, 1.0, 0.0),
            (10000000.25, 0.0, 10000000.250000002, 8.0, 0.250000000001, 1.0, 0.0),
            (10000000.25, 0.0, 10000000.250000002, 6.0, 0.0, 1.0, 0.250000000001),
            # tie_eps > margin
            (1.0, 1.0, 3.0, 2.5, 0.0, 0.05, 0.12),
        ]
        for args in cases:
            sp = capsule_spans(*args)
            got = set()
            for gx, lo, hi in sp.tolist():
                self.assertLessEqual(lo, hi)
                for gy in range(lo, hi + 1):
                    got.add((gx, gy))
            ref = _brute_capsule_cells(*args)
            self.assertEqual(got, ref, f"Mismatch for {args}")

        # Single-cell clip check on Codex Finding #2 reproducer at (10000000, 3)
        obs = GridObstacleMap(1)
        obs.stamp_plane_seg_capsules_via_direct(
            [(10000000.25, 0.0, 10000000.250000002, 6.0, 0.250000000001)],
            1.0, 0.0, (10000000, 3, 10000000, 3),
        )
        self.assertTrue(obs.is_via_blocked(10000000, 3))

    def test_randomized_capsules_and_clips_bit_exact(self):
        rng = random.Random(44001)
        for idx in range(500):
            step = rng.choice([0.05, 0.1, 0.25, 1.0])
            scale = rng.choice([1.0, 10.0, 1000.0]) if idx % 5 == 0 else 10.0
            x1 = rng.uniform(-scale, scale)
            y1 = rng.uniform(-scale, scale)
            kind = idx % 5
            if kind == 0:  # horizontal
                x2 = x1 + rng.uniform(-4.0, 4.0) * step * 4.0
                y2 = y1
            elif kind == 1:  # vertical
                x2 = x1
                y2 = y1 + rng.uniform(-4.0, 4.0) * step * 4.0
            elif kind == 2:  # steep near-vertical
                x2 = x1 + rng.choice([-1.0, 1.0]) * (10.0 ** rng.uniform(-10, -4)) * max(1.0, abs(x1) * 1e-6)
                y2 = y1 + rng.uniform(1.0, 8.0) * step
            elif kind == 3:  # zero-length
                x2, y2 = x1, y1
            else:  # arbitrary diagonal
                x2 = x1 + rng.uniform(-3.0, 3.0) * step * 4.0
                y2 = y1 + rng.uniform(-3.0, 3.0) * step * 4.0
            margin = rng.uniform(0.0, 8.0) * step
            teps = rng.choice([0.0, 1e-6, 1e-12, margin + 0.5 * step])
            sp = capsule_spans(x1, y1, x2, y2, margin, step, teps)
            got = set()
            for gx, lo, hi in sp.tolist():
                for gy in range(lo, hi + 1):
                    got.add((gx, gy))
            ref = _brute_capsule_cells(x1, y1, x2, y2, margin, step, teps)
            self.assertEqual(got, ref, f"Random idx={idx}: {(x1, y1, x2, y2, margin, step, teps)}")
            if idx < 200 and ref:
                pts_r = sorted(ref)
                a0, b0 = pts_r[0], pts_r[len(pts_r) // 2]
                cb = (min(a0[0], b0[0]), min(a0[1], b0[1]), max(a0[0], b0[0]), max(a0[1], b0[1]))
                obs_c = GridObstacleMap(2)
                obs_c.stamp_plane_seg_capsules_via_direct([(x1, y1, x2, y2, margin)], step, teps, cb)
                obs_c.stamp_plane_seg_capsules_layer_direct([(x1, y1, x2, y2, margin)], step, teps, 1, cb)
                ref_c = _brute_capsule_cells(x1, y1, x2, y2, margin, step, teps, cb)
                for gx in range(cb[0] - 1, cb[2] + 2):
                    for gy in range(cb[1] - 1, cb[3] + 2):
                        exp = (gx, gy) in ref_c
                        self.assertEqual(obs_c.is_via_blocked(gx, gy), exp)
                        self.assertEqual(obs_c.is_blocked(gx, gy, 1), exp)

    def test_beautify_jog_rust_router_fallback_origin(self):
        # Simulate top-level `grid_router` absent while `rust_router.grid_router` is available.
        import rust_router.grid_router as rr_gr
        saved_gr = sys.modules.get("grid_router")
        saved_bj = sys.modules.get("beautify_jog")
        try:
            sys.modules["grid_router"] = None  # forces ImportError on `from grid_router import ...`
            sys.modules.pop("beautify_jog", None)
            bj = importlib.import_module("beautify_jog")
            self.assertIs(bj._RustForeignIndex, rr_gr.JogForeignIndex)
            self.assertIs(bj._rust_poly_dir_dev_check, rr_gr.jog_direction)
            self.assertIs(bj._rust_deviations, rr_gr.jog_deviations)
            self.assertIs(bj._rust_metrics, rr_gr.jog_metrics)
        finally:
            if saved_gr is None:
                sys.modules.pop("grid_router", None)
            else:
                sys.modules["grid_router"] = saved_gr
            if saved_bj is None:
                sys.modules.pop("beautify_jog", None)
            else:
                sys.modules["beautify_jog"] = saved_bj


if __name__ == "__main__":
    unittest.main()

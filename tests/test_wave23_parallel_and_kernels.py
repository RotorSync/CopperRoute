#!/usr/bin/env python3
"""Wave 23 regression tests: parallel dual-frontier A*, keep-in Rust stamper,
pairwise zone rasterizer, and fragility row extractor bit-exact parity."""
import os
import sys
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import grid_router
from grid_router import (
    GridObstacleMap,
    GridRouter,
    run_frontier_pair_parallel,
    keepin_polygon_vertical_spans_rs,
    rasterize_polygon_clear_masks_rs,
    fragility_rows_from_dist_rs,
)
from obstacle_map import _rasterize_polygon_box, GRID_TIE_EPS
from routing_config import GridCoord


class TestWave23ParallelFrontiers(unittest.TestCase):
    def _make_walled_map(self, wall_x=40, gap_y=None):
        obs = GridObstacleMap(2)
        for y in range(-60, 61):
            if gap_y is not None and abs(y - gap_y) <= 2:
                continue
            for l in range(2):
                obs.add_blocked_cell(wall_x, y, l)
        # Box outer walls so sealed halves truly exhaust
        for x in range(-60, 101):
            for l in range(2):
                obs.add_blocked_cell(x, -60, l)
                obs.add_blocked_cell(x, 60, l)
        for y in range(-60, 61):
            for l in range(2):
                obs.add_blocked_cell(-60, y, l)
                obs.add_blocked_cell(100, y, l)
        return obs

    def test_fwd_wins_cancels_bwd_and_preserves_bwd_tracker(self):
        obs = self._make_walled_map(wall_x=40, gap_y=35)
        r = GridRouter(via_cost=2000, h_weight=1.2)
        src = [(0, 0, 0)]
        tgt = [(60, 0, 0)]

        # Sequential baseline: 200-iter probe on both, then fwd full
        sf = r.start_frontier_search(obs, src, tgt, 50000)
        sb = r.start_frontier_search(obs, tgt, src, 50000)
        sf.run(r, obs, 200, collect_blocked=False)
        sb.run(r, obs, 200, collect_blocked=False)
        bwd_blocked_before = sb.get_blocked()
        seq_f = sf.run(r, obs, 50000, collect_blocked=True)

        # Parallel run
        pf = r.start_frontier_search(obs, src, tgt, 50000)
        pb = r.start_frontier_search(obs, tgt, src, 50000)
        pf.run(r, obs, 200, collect_blocked=False)
        pb.run(r, obs, 200, collect_blocked=False)
        f_res, b_res, cancelled = run_frontier_pair_parallel(
            pf, pb, r, obs, 50000, 50000,
            fwd_collect_blocked=True, bwd_collect_blocked=False,
            cancel_bwd_on_fwd_found=True, cancel_bwd_on_fwd_exhausted=True,
        )
        self.assertIsNotNone(seq_f[0])
        self.assertEqual(f_res, seq_f)
        self.assertTrue(cancelled)
        self.assertEqual(b_res[0], None)
        self.assertEqual(b_res[1], 0)
        # Pre-call blocked tracker on bwd must be preserved bit-exact!
        self.assertEqual(pb.get_blocked(), bwd_blocked_before)
        with self.assertRaises(ValueError):
            pb.run(r, obs, 50000, collect_blocked=True)

    def test_fwd_exhausted_cancels_bwd_and_preserves_bwd_tracker(self):
        # Small pocket around src so fwd exhausts quickly, big pocket around tgt
        obs = GridObstacleMap(1)
        for x in range(-10, 11):
            obs.add_blocked_cell(x, -10, 0)
            obs.add_blocked_cell(x, 10, 0)
        for y in range(-10, 11):
            obs.add_blocked_cell(-10, y, 0)
            obs.add_blocked_cell(10, y, 0)
        r = GridRouter(via_cost=2000, h_weight=1.0)
        src = [(0, 0, 0)]
        tgt = [(40, 0, 0)]

        sf = r.start_frontier_search(obs, src, tgt, 20000)
        sb = r.start_frontier_search(obs, tgt, src, 20000)
        sf.run(r, obs, 50, collect_blocked=False)
        sb.run(r, obs, 50, collect_blocked=False)
        bwd_blocked_before = sb.get_blocked()
        seq_f = sf.run(r, obs, 20000, collect_blocked=True)

        pf = r.start_frontier_search(obs, src, tgt, 20000)
        pb = r.start_frontier_search(obs, tgt, src, 20000)
        pf.run(r, obs, 50, collect_blocked=False)
        pb.run(r, obs, 50, collect_blocked=False)
        f_res, b_res, cancelled = run_frontier_pair_parallel(
            pf, pb, r, obs, 20000, 20000,
            fwd_collect_blocked=True, bwd_collect_blocked=False,
            cancel_bwd_on_fwd_found=True, cancel_bwd_on_fwd_exhausted=True,
        )
        self.assertTrue(seq_f[4])
        self.assertEqual(f_res, seq_f)
        self.assertTrue(cancelled)
        self.assertEqual(pb.get_blocked(), bwd_blocked_before)

    def test_both_cap_and_bwd_dynamic_resume_bit_exact(self):
        # Open wall at x=40 with gap far away so 1500 iters hits cap on both,
        # then dynamic ceiling extension on bwd matches sequential 100%!
        obs = self._make_walled_map(wall_x=25, gap_y=55)
        r = GridRouter(via_cost=2000, h_weight=1.0)
        src = [(0, 0, 0)]
        tgt = [(50, 0, 0)]

        sf = r.start_frontier_search(obs, src, tgt, 1500)
        sb = r.start_frontier_search(obs, tgt, src, 1500)
        sf.run(r, obs, 100, collect_blocked=False)
        sb.run(r, obs, 100, collect_blocked=False)
        seq_f = sf.run(r, obs, 1500, max_iterations_ceiling=6000, collect_blocked=True)
        seq_b = sb.run(r, obs, 1500, max_iterations_ceiling=6000, collect_blocked=True)

        pf = r.start_frontier_search(obs, src, tgt, 1500)
        pb = r.start_frontier_search(obs, tgt, src, 1500)
        pf.run(r, obs, 100, collect_blocked=False)
        pb.run(r, obs, 100, collect_blocked=False)
        f_res, b_res, cancelled = run_frontier_pair_parallel(
            pf, pb, r, obs, 1500, 1500,
            fwd_ceiling=6000, bwd_ceiling=0,
            fwd_collect_blocked=True, bwd_collect_blocked=False,
            cancel_bwd_on_fwd_found=True, cancel_bwd_on_fwd_exhausted=True,
        )
        self.assertFalse(cancelled)
        self.assertEqual(f_res, seq_f)
        # Resume bwd with ceiling=6000
        b_path, b_d1, b_tot, _, b_exh = b_res
        if b_path is None and not b_exh:
            b_path, b_d2, b_tot, b_blk, b_exh = pb.run(
                r, obs, 1500, max_iterations_ceiling=6000, collect_blocked=True)
            b_delta = b_d1 + b_d2
        else:
            b_delta = b_d1
            b_blk = [] if b_path is not None else pb.get_blocked()
        self.assertEqual((b_path, b_delta, b_tot, b_blk, b_exh), seq_b)

    def test_fwd_exhausted_without_cancel_lets_bwd_finish_bit_exact(self):
        obs = GridObstacleMap(1)
        for x in range(-6, 7):
            obs.add_blocked_cell(x, -6, 0)
            obs.add_blocked_cell(x, 6, 0)
        for y in range(-6, 7):
            obs.add_blocked_cell(-6, y, 0)
            obs.add_blocked_cell(6, y, 0)
        r = GridRouter(via_cost=2000, h_weight=1.0)
        src, tgt = [(0, 0, 0)], [(30, 0, 0)]
        sf = r.start_frontier_search(obs, src, tgt, 500)
        sb = r.start_frontier_search(obs, tgt, src, 500)
        seq_f = sf.run(r, obs, 500, collect_blocked=True)
        seq_b = sb.run(r, obs, 500, collect_blocked=True)

        pf = r.start_frontier_search(obs, src, tgt, 500)
        pb = r.start_frontier_search(obs, tgt, src, 500)
        f_res, b_res, cancelled = run_frontier_pair_parallel(
            pf, pb, r, obs, 500, 500,
            fwd_collect_blocked=True, bwd_collect_blocked=True,
            cancel_bwd_on_fwd_found=True, cancel_bwd_on_fwd_exhausted=False,
        )
        self.assertTrue(seq_f[4])
        self.assertFalse(cancelled)
        self.assertEqual(f_res, seq_f)
        self.assertEqual(b_res, seq_b)

    def test_span_recorder_keepin_fallback_binding(self):
        from net_keepouts import _SpanRecorder
        rec_no_ki = _SpanRecorder(None, None, None, None, ki_spans_fn=None)
        self.assertFalse(hasattr(rec_no_ki, "stamp_keepin_polygon"))
        rec_ki = _SpanRecorder(None, None, None, None, ki_spans_fn=keepin_polygon_vertical_spans_rs)
        self.assertTrue(hasattr(rec_ki, "stamp_keepin_polygon"))
        poly = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        rec_ki.stamp_keepin_polygon([(poly, [])], 0.25, 0.5, 1.0, 0.25, GRID_TIE_EPS, [0, 1], True, True, None)
        self.assertTrue(len(rec_ki.cell_spans) > 0)
        self.assertTrue(len(rec_ki.via_spans) > 0)

    def test_rejects_mutated_obstacles_and_router(self):
        obs = GridObstacleMap(1)
        r = GridRouter(via_cost=2000, h_weight=1.0)
        pf = r.start_frontier_search(obs, [(0, 0, 0)], [(10, 0, 0)], 100)
        pb = r.start_frontier_search(obs, [(10, 0, 0)], [(0, 0, 0)], 100)
        obs.add_blocked_cell(5, 5, 0)
        with self.assertRaises(ValueError):
            run_frontier_pair_parallel(pf, pb, r, obs, 100, 100)


class TestWave23KeepinAndRasterKernels(unittest.TestCase):
    def _py_keepin_reference_real(self, polys_with_holes, in_t, in_v, wall, step, clip=None):
        """Invoke obstacle_map.py's exact pure-Python keep-in fallback logic."""
        coord = GridCoord(step)
        all_xs = [pt[0] for p, _ in polys_with_holes for pt in p]
        all_ys = [pt[1] for p, _ in polys_with_holes for pt in p]
        ux0 = min(all_xs) - wall - step
        uy0 = min(all_ys) - wall - step
        ux1 = max(all_xs) + wall + step
        uy1 = max(all_ys) + wall + step
        if clip is not None:
            cx0, cy0, cx1, cy1 = clip
            ux0 = max(ux0, cx0)
            uy0 = max(uy0, cy0)
            ux1 = min(ux1, cx1)
            uy1 = min(uy1, cy1)
        if ux0 > ux1 or uy0 > uy1:
            if clip is not None:
                cx0, cy0, cx1, cy1 = clip
                wgx0, wgy0 = coord.to_grid(cx0, cy0)
                wgx1, wgy1 = coord.to_grid(cx1, cy1)
                all_c = {(gx, gy) for gx in range(wgx0, wgx1 + 1) for gy in range(wgy0, wgy1 + 1)}
                return all_c, set(all_c)
            return set(), set()
        u_gx_lo, u_gy_lo = coord.to_grid(ux0, uy0)
        u_gx_hi, u_gy_hi = coord.to_grid(ux1, uy1)
        u_nx = u_gx_hi - u_gx_lo + 1
        u_ny = u_gy_hi - u_gy_lo + 1
        allowed_t = np.zeros(u_nx * u_ny, dtype=bool)
        allowed_v = np.zeros(u_nx * u_ny, dtype=bool)
        near_or_in = np.zeros(u_nx * u_ny, dtype=bool)
        for p_ring, p_holes in polys_with_holes:
            r_gx_lo, r_gy_lo, r_nx, r_ny, r_in, r_ed = _rasterize_polygon_box(
                p_ring, coord, wall + step, clip_bounds=(ux0, uy0, ux1, uy1))
            if r_in is None:
                continue
            p_allow_t = r_in & (r_ed >= in_t - GRID_TIE_EPS)
            p_allow_v = r_in & (r_ed >= in_v - GRID_TIE_EPS)
            p_band = r_in | (r_ed <= wall)
            for hole in (p_holes or ()):
                h_gx_lo, h_gy_lo, h_nx, h_ny, h_in, h_ed = _rasterize_polygon_box(
                    hole, coord, max(in_t, in_v), clip_bounds=(ux0, uy0, ux1, uy1))
                if h_in is None:
                    continue
                h_t = (h_in | (h_ed < in_t - GRID_TIE_EPS)).reshape((h_ny, h_nx))
                h_v = (h_in | (h_ed < in_v - GRID_TIE_EPS)).reshape((h_ny, h_nx))
                pt2 = p_allow_t.reshape((r_ny, r_nx))
                pv2 = p_allow_v.reshape((r_ny, r_nx))
                dx0 = max(0, h_gx_lo - r_gx_lo)
                dy0 = max(0, h_gy_lo - r_gy_lo)
                dx1 = min(r_nx, h_gx_lo + h_nx - r_gx_lo)
                dy1 = min(r_ny, h_gy_lo + h_ny - r_gy_lo)
                if dx0 < dx1 and dy0 < dy1:
                    sx0, sy0 = dx0 + r_gx_lo - h_gx_lo, dy0 + r_gy_lo - h_gy_lo
                    sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
                    pt2[dy0:dy1, dx0:dx1] &= ~h_t[sy0:sy1, sx0:sx1]
                    pv2[dy0:dy1, dx0:dx1] &= ~h_v[sy0:sy1, sx0:sx1]
            dx0 = max(0, r_gx_lo - u_gx_lo)
            dy0 = max(0, r_gy_lo - u_gy_lo)
            dx1 = min(u_nx, r_gx_lo + r_nx - u_gx_lo)
            dy1 = min(u_ny, r_gy_lo + r_ny - u_gy_lo)
            if dx0 < dx1 and dy0 < dy1:
                sx0, sy0 = dx0 + u_gx_lo - r_gx_lo, dy0 + u_gy_lo - r_gy_lo
                sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)
                allowed_t.reshape((u_ny, u_nx))[dy0:dy1, dx0:dx1] |= p_allow_t.reshape((r_ny, r_nx))[sy0:sy1, sx0:sx1]
                allowed_v.reshape((u_ny, u_nx))[dy0:dy1, dx0:dx1] |= p_allow_v.reshape((r_ny, r_nx))[sy0:sy1, sx0:sx1]
                near_or_in.reshape((u_ny, u_nx))[dy0:dy1, dx0:dx1] |= p_band.reshape((r_ny, r_nx))[sy0:sy1, sx0:sx1]
        bt = (near_or_in & ~allowed_t).reshape((u_ny, u_nx))
        bv = (near_or_in & ~allowed_v).reshape((u_ny, u_nx))
        ty, tx = np.nonzero(bt)
        vy, vx = np.nonzero(bv)
        t_set = set(zip((tx + u_gx_lo).tolist(), (ty + u_gy_lo).tolist()))
        v_set = set(zip((vx + u_gx_lo).tolist(), (vy + u_gy_lo).tolist()))
        return t_set, v_set

    def test_keepin_spans_and_stamp_exact_parity(self):
        p1 = [(0.0, 0.0), (6.0, 0.0), (7.5, 4.0), (1.0, 5.0)]
        hole1 = [(2.0, 1.5), (4.0, 1.5), (4.0, 3.0), (2.0, 3.0)]
        p2 = [(5.0, 3.0), (10.0, 3.0), (10.0, 7.0), (5.0, 7.0)]
        polys = [(p1, [hole1]), (p2, [])]
        step = 0.25
        in_t, in_v, wall = 0.4, 0.65, 1.5

        for clip in [None, (-1.0, -1.0, 12.0, 9.0), (1.0, 1.0, 6.5, 4.5), (20.0, 20.0, 25.0, 25.0)]:
            ref_t, ref_v = self._py_keepin_reference_real(polys, in_t, in_v, wall, step, clip=clip)
            t_rows, v_rows = keepin_polygon_vertical_spans_rs(
                polys, in_t, in_v, wall, step, GRID_TIE_EPS, [0], True, True, clip,
            )
            rs_t = {(int(gx), gy) for gx, lo, hi, _ in t_rows for gy in range(int(lo), int(hi) + 1)}
            rs_v = {(int(gx), gy) for gx, lo, hi in v_rows for gy in range(int(lo), int(hi) + 1)}
            self.assertEqual(rs_t, ref_t, f"track keep-in mismatch for clip={clip}")
            self.assertEqual(rs_v, ref_v, f"via keep-in mismatch for clip={clip}")

            obs = GridObstacleMap(2)
            obs.stamp_keepin_polygon(polys, in_t, in_v, wall, step, GRID_TIE_EPS, [0, 1], True, True, clip)
            for gx, gy in list(ref_t)[:50]:
                self.assertTrue(obs.is_blocked(gx, gy, 0))
                self.assertTrue(obs.is_blocked(gx, gy, 1))
            for gx, gy in list(ref_v)[:50]:
                self.assertTrue(obs.is_via_blocked(gx, gy))

    def test_rasterize_polygon_clear_masks_exact_parity(self):
        poly = [(0.5, 0.25), (5.2, 0.8), (6.1, 4.7), (2.8, 3.1), (0.1, 4.9)]
        step = 0.25
        coord = GridCoord(step)
        t_clear, v_clear = 0.35, 0.60
        for clip in [None, (-2.0, -2.0, 8.0, 7.0), (1.0, 1.0, 5.0, 4.0), (20.0, 20.0, 25.0, 25.0)]:
            for need_t, need_v in [(True, True), (True, False), (False, True)]:
                margin = max(t_clear if need_t else 0.0, v_clear if need_v else 0.0) + step
                zgx, zgy, znx, zny, z_in, z_ed = _rasterize_polygon_box(
                    poly, coord, margin, clip_bounds=clip)
                rr = rasterize_polygon_clear_masks_rs(
                    poly, step, t_clear, v_clear, GRID_TIE_EPS, need_t, need_v, clip)
                if z_in is None:
                    self.assertIsNone(rr)
                    continue
                self.assertIsNotNone(rr)
                rgx, rgy, rmt, rmv = rr
                self.assertEqual((rgx, rgy), (zgx, zgy))
                if need_t:
                    ref_t = (z_in | (z_ed < t_clear - GRID_TIE_EPS)).reshape((zny, znx))
                    self.assertTrue(np.array_equal(rmt, ref_t))
                else:
                    self.assertIsNone(rmt)
                if need_v:
                    ref_v = (z_in | (z_ed < v_clear - GRID_TIE_EPS)).reshape((zny, znx))
                    self.assertTrue(np.array_equal(rmv, ref_v))
                else:
                    self.assertIsNone(rmv)

    def test_fragility_rows_from_dist_exact_parity(self):
        rng = np.random.default_rng(42)
        for depth, cell_cost, scale in [(8, 2000, 1.0), (12, 1500, 0.3), (5, 50, 0.05)]:
            mask = rng.random((40, 55)) > 0.35
            dist = rng.integers(0, depth + 2, size=(40, 55), dtype=np.int16)
            li, gx0, gy0 = 2, -17, 43
            rs_rows = fragility_rows_from_dist_rs(
                mask, dist, li, gx0, gy0, depth, float(cell_cost * scale))
            emitted = mask & (dist > 0)
            jj, ii = np.nonzero(emitted)
            frag = 1.0 - (dist[jj, ii].astype(np.float64) - 1) / depth
            costs = np.maximum(1, (frag * (cell_cost * scale)).astype(np.int32))
            ref_rows = np.column_stack([
                np.full(len(jj), li, dtype=np.int32),
                (ii + gx0).astype(np.int32),
                (jj + gy0).astype(np.int32),
                costs,
            ])
            self.assertEqual(rs_rows.dtype, np.int32)
            self.assertTrue(np.array_equal(rs_rows, ref_rows))

        # Empty mask case
        empty = fragility_rows_from_dist_rs(
            np.zeros((10, 10), dtype=bool),
            np.zeros((10, 10), dtype=np.int16),
            0, 0, 0, 8, 1000.0,
        )
        self.assertEqual(empty.shape, (0, 4))


    def test_audit_half_grid_tie_rounding_at_0_1mm(self):
        # Audit #1: GridCoord.to_grid uses round(x * (1/step)); at step=0.1,
        # 0.35 * 10 = 3.5 -> 4 whereas 0.35 / 0.1 = 3.4999999999999996 -> 3.
        poly = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        step = 0.1
        coord = GridCoord(step)
        clip = (0.0, 0.0, 0.35, 0.15)
        t_clear, v_clear = 0.12, 0.22
        margin = max(t_clear, v_clear) + step
        zgx, zgy, znx, zny, z_in, z_ed = _rasterize_polygon_box(poly, coord, margin, clip_bounds=clip)
        rr = rasterize_polygon_clear_masks_rs(poly, step, t_clear, v_clear, GRID_TIE_EPS, True, True, clip)
        self.assertIsNotNone(rr)
        rgx, rgy, rmt, rmv = rr
        self.assertEqual((rgx, rgy), (zgx, zgy))
        self.assertEqual(rmt.shape, (zny, znx))
        self.assertTrue(np.array_equal(rmt, (z_in | (z_ed < t_clear - GRID_TIE_EPS)).reshape((zny, znx))))
        self.assertTrue(np.array_equal(rmv, (z_in | (z_ed < v_clear - GRID_TIE_EPS)).reshape((zny, znx))))

        # Keep-in with same 0.1mm half-grid tie clip & sorted span verification (Audit #1 + #5)
        ref_t, ref_v = self._py_keepin_reference_real([(poly, [])], 0.12, 0.22, 0.3, step, clip=clip)
        t_rows, v_rows = keepin_polygon_vertical_spans_rs(
            [(poly, [])], 0.12, 0.22, 0.3, step, GRID_TIE_EPS, [0], True, True, clip,
        )
        rs_t = {(int(gx), gy) for gx, lo, hi, _ in t_rows for gy in range(int(lo), int(hi) + 1)}
        rs_v = {(int(gx), gy) for gx, lo, hi in v_rows for gy in range(int(lo), int(hi) + 1)}
        self.assertEqual(rs_t, ref_t)
        self.assertEqual(rs_v, ref_v)
        # Spans must be sorted by (gx, lo, hi)
        t_tuples = [(int(r[0]), int(r[1]), int(r[2])) for r in t_rows]
        v_tuples = [(int(r[0]), int(r[1]), int(r[2])) for r in v_rows]
        self.assertEqual(t_tuples, sorted(t_tuples))
        self.assertEqual(v_tuples, sorted(v_tuples))

    def test_audit_fragility_dynamic_left_to_right_associativity(self):
        # Audit #2: dynamic _regen_rows computes ((frag * cell_cost) * scale).astype(int32)
        depth = 7
        cell_cost = 100
        scale = 0.3
        mask = np.ones((1, depth), dtype=bool)
        dist = np.arange(1, depth + 1, dtype=np.int16).reshape(1, depth)
        rs_dyn = fragility_rows_from_dist_rs(mask, dist, 0, 0, 0, depth, float(cell_cost), float(scale))
        frag = 1.0 - (dist[0].astype(np.float64) - 1) / depth
        ref_dyn_costs = np.maximum(1, (frag * cell_cost * scale).astype(np.int32))
        self.assertTrue(np.array_equal(rs_dyn[:, 3], ref_dyn_costs))

    def test_audit_getattr_proxy_does_not_bypass_wrapper_on_keepin(self):
        # Audit #3: __getattr__ forwarding proxies must NOT trigger direct stamp_keepin_polygon
        from obstacle_map import add_rule_area_keepout_obstacles
        from routing_config import GridRouteConfig
        class _DummyProxy:
            def __init__(self, inner):
                self._inner = inner
                self.mask_calls = 0
                self.direct_ki_called = False
            def add_blocked_2d_mask(self, *args, **kwargs):
                self.mask_calls += 1
                return None
            def __getattr__(self, name):
                if name == "stamp_keepin_polygon":
                    def _trap(*a, **kw):
                        self.direct_ki_called = True
                        raise AssertionError("proxy bypassed via __getattr__!")
                    return _trap
                return getattr(self._inner, name)
        class _DummyBoard:
            board_bounds = (0.0, 0.0, 10.0, 10.0)
            keepouts = [{
                "keep_in": True,
                "polygon": [(1.0, 1.0), (5.0, 1.0), (5.0, 5.0), (1.0, 5.0)],
                "polygons": [([(1.0, 1.0), (5.0, 1.0), (5.0, 5.0), (1.0, 5.0)], [])],
                "layers": ["F.Cu"],
                "tracks_allowed": False,
                "vias_allowed": False,
                "clearance": 0.25,
            }]
        class _DummyPcb:
            board_info = _DummyBoard()
            pads_by_net = {}
            segments = []
            vias = []
            zones = []
            nets = {}
        cfg = GridRouteConfig(grid_step=0.25, track_width=0.2, clearance=0.2, via_size=0.4, via_drill=0.2, layers=["F.Cu"])
        proxy = _DummyProxy(GridObstacleMap(1))
        add_rule_area_keepout_obstacles(proxy, _DummyPcb(), cfg)
        self.assertFalse(proxy.direct_ki_called)
        self.assertGreater(proxy.mask_calls, 0)


if __name__ == "__main__":
    unittest.main()

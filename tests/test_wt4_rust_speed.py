#!/usr/bin/env python3
"""Comprehensive Wave 4A test suite: Rust speed, spatial clearance, incremental
maps, persistent ProximityField, bidirectional A*, off-lane pricing, fast S-expr
helpers, and 2-tier best_of scheduling.

Python 3.9+ compatible. Run directly or via unittest:
    /Users/user/swbox-r3-krt/venv/bin/python tests/test_wt4_rust_speed.py
"""
import json
import math
import os
import random
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (
    ROOT,
    os.path.join(ROOT, "rust_router"),
    os.path.join(ROOT, "py_router"),
    os.path.join(ROOT, "py_tools"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

import grid_router
from grid_router import (
    GridObstacleMap,
    GridRouter,
    ProximityField,
    SpatialClearanceIndex,
    assert_balanced_sexpr_fast,
    strip_segments_fast,
    strip_vias_fast,
)
import clearance_batch
import env_knobs
import kicad_writer
import obstacle_costs
import best_of

RUN_ALL_FAST_OK = True


def _py_pad_corner_r(sx, sy, shape, corner_r):
    min_h = min(abs(sx), abs(sy)) * 0.5
    if shape in ("circle", "oval"):
        return min(corner_r, min_h) if corner_r > 0.0 else min_h
    if shape == "roundrect":
        return max(0.0, min(corner_r, min_h))
    return 0.0


class TestSpatialClearanceIndex(unittest.TestCase):
    def test_10k_fuzz_parity_against_python_exact_kernels(self):
        rng = random.Random(42042)
        idx = SpatialClearanceIndex(2.0)

        # Build random segments on 2 layers, including long (>20mm) overflow segments
        # plus O(1) incremental remove & re-add churn.
        segs = {}  # seg_id -> (net, layer, x1, y1, x2, y2, hw)
        for sid in range(120):
            net = rng.randint(1, 6)
            layer = rng.randint(0, 1)
            x1 = rng.uniform(-25.0, 25.0)
            y1 = rng.uniform(-25.0, 25.0)
            span = 26.0 if sid % 20 == 0 else 4.5
            x2 = x1 + rng.uniform(-span, span)
            y2 = y1 + rng.uniform(-span, span)
            hw = rng.uniform(0.05, 0.45)
            idx.add_segment(sid, net, layer, x1, y1, x2, y2, hw)
            segs[sid] = (net, layer, x1, y1, x2, y2, hw)

        # Incremental remove & re-add / overwrite
        for sid in range(30):
            idx.remove_segment(sid)
            segs.pop(sid, None)
        # Removing a non-existent id must be a safe no-op
        idx.remove_segment(999999)
        for sid in range(15):
            net = rng.randint(1, 6)
            layer = rng.randint(0, 1)
            x1 = rng.uniform(-25.0, 25.0)
            y1 = rng.uniform(-25.0, 25.0)
            x2 = x1 + rng.uniform(-3.0, 3.0)
            y2 = y1 + rng.uniform(-3.0, 3.0)
            hw = rng.uniform(0.05, 0.4)
            idx.add_segment(sid, net, layer, x1, y1, x2, y2, hw)
            segs[sid] = (net, layer, x1, y1, x2, y2, hw)
        # Overwrite existing seg_id 50
        idx.add_segment(50, 2, 0, -5.0, -5.0, 5.0, 5.0, 0.25)
        segs[50] = (2, 0, -5.0, -5.0, 5.0, 5.0, 0.25)

        self.assertEqual(idx.segment_count(), len(segs))

        # Pads across all 4 shapes + multi-layer TH pads sharing pad_id
        shapes = ("circle", "oval", "roundrect", "rect")
        pads_by_layer = {0: [], 1: []}
        for pid in range(80):
            net = rng.randint(1, 6)
            cx = rng.uniform(-25.0, 25.0)
            cy = rng.uniform(-25.0, 25.0)
            sx = rng.uniform(0.25, 2.8)
            sy = rng.uniform(0.25, 2.8)
            rot = rng.uniform(-180.0, 180.0) if pid % 3 != 0 else 0.0
            shape = shapes[pid % 4]
            if shape in ("circle", "oval"):
                cr = min(sx, sy) * 0.5 if pid % 2 == 0 else 0.0
            elif shape == "roundrect":
                cr = rng.uniform(0.0, 0.5) * min(sx, sy)
            else:
                cr = 0.0
            layers = (0, 1) if pid % 5 == 0 else (pid % 2,)
            for l in layers:
                idx.add_pad(pid, net, l, cx, cy, sx, sy, rot, shape, cr)
                eff_cr = _py_pad_corner_r(sx, sy, shape, cr)
                hx, hy = sx * 0.5, sy * 0.5
                if rot != 0.0:
                    rc = math.cos(math.radians(rot))
                    rs = math.sin(math.radians(rot))
                    ex = abs(hx * rc) + abs(hy * rs)
                    ey = abs(hx * rs) + abs(hy * rc)
                else:
                    rc, rs, ex, ey = 1.0, 0.0, hx, hy
                pads_by_layer[l].append((net, cx, cy, hx, hy, eff_cr, rc, rs, ex, ey, 0.0))

        # Vias with through-hole (-1) and per-layer bitmasks
        vias = []
        for vid in range(60):
            net = rng.randint(1, 6)
            lmask = -1 if vid % 3 == 0 else (1 << (vid % 2))
            x = rng.uniform(-25.0, 25.0)
            y = rng.uniform(-25.0, 25.0)
            hd = rng.uniform(0.15, 0.5)
            dr = rng.uniform(0.05, hd)
            idx.add_via(vid, net, lmask, x, y, hd, dr)
            vias.append((net, lmask, x, y, max(hd, dr)))

        # Prepare clearance_batch arrays for exact Python reference
        seg_arrays = {}
        pad_arrays = {}
        via_arrays = {}
        for l in (0, 1):
            ls = [v for v in segs.values() if v[1] == l]
            seg_arrays[l] = (
                np.array([s[0] for s in ls], dtype=np.int64),
                np.array([s[2] for s in ls], dtype=float),
                np.array([s[3] for s in ls], dtype=float),
                np.array([s[4] for s in ls], dtype=float),
                np.array([s[5] for s in ls], dtype=float),
                np.array([s[6] for s in ls], dtype=float),
            )
            lp = pads_by_layer[l]
            pad_arrays[l] = (
                np.array([p[0] for p in lp], dtype=np.int64),
                np.array([p[1] for p in lp], dtype=float),
                np.array([p[2] for p in lp], dtype=float),
                np.array([p[3] for p in lp], dtype=float),
                np.array([p[4] for p in lp], dtype=float),
                np.array([p[5] for p in lp], dtype=float),
                np.array([p[6] for p in lp], dtype=float),
                np.array([p[7] for p in lp], dtype=float),
                np.array([p[8] for p in lp], dtype=float),
                np.array([p[9] for p in lp], dtype=float),
                np.array([p[10] for p in lp], dtype=float),
                [],
            )
            lbit = 1 << l
            lv = [v for v in vias if (v[1] & lbit) != 0]
            via_arrays[l] = (
                np.array([v[0] for v in lv], dtype=np.int64),
                np.array([v[2] for v in lv], dtype=float),
                np.array([v[3] for v in lv], dtype=float),
                np.array([v[4] for v in lv], dtype=float),
            )

        # 10,000 randomized float64 queries across both layers & all 3 obstacle types
        n_trials = 10000
        batch_sz = 250
        for batch_start in range(0, n_trials, batch_sz):
            l = (batch_start // batch_sz) % 2
            sr = rng.uniform(0.5, 3.5)
            nids = np.array([rng.randint(1, 6) for _ in range(batch_sz)], dtype=np.int64)
            x1s = np.array([rng.uniform(-27.0, 27.0) for _ in range(batch_sz)], dtype=float)
            y1s = np.array([rng.uniform(-27.0, 27.0) for _ in range(batch_sz)], dtype=float)
            x2s = x1s + np.array([rng.uniform(-4.0, 4.0) for _ in range(batch_sz)], dtype=float)
            y2s = y1s + np.array([rng.uniform(-4.0, 4.0) for _ in range(batch_sz)], dtype=float)
            # Include exact zero-length query segment
            x2s[0], y2s[0] = x1s[0], y1s[0]

            ref_seg = clearance_batch._seg_foreign_seg_dist_batch(
                None, nids, x1s, y1s, x2s, y2s, l, window=sr, arrays=seg_arrays[l]
            )
            ref_pad = clearance_batch._seg_foreign_pad_dist_batch(
                None, nids, x1s, y1s, x2s, y2s, l, window=sr, arrays=pad_arrays[l]
            )
            ref_via = clearance_batch._seg_foreign_via_dist_batch(
                None, nids, x1s, y1s, x2s, y2s, l, window=sr, arrays=via_arrays[l]
            )

            lbit = 1 << l
            for i in range(batch_sz):
                nid = int(nids[i])
                x1, y1, x2, y2 = float(x1s[i]), float(y1s[i]), float(x2s[i]), float(y2s[i])
                gs = idx.min_foreign_seg_dist(nid, l, x1, y1, x2, y2, sr)
                gp = idx.min_foreign_pad_dist(nid, l, x1, y1, x2, y2, sr)
                gv = idx.min_foreign_via_dist(nid, lbit, x1, y1, x2, y2, sr)
                self.assertLessEqual(
                    abs(gs - float(ref_seg[i])), 1e-11,
                    f"seg mismatch trial={batch_start+i}: rust={gs} py={ref_seg[i]}",
                )
                self.assertLessEqual(
                    abs(gp - float(ref_pad[i])), 1e-11,
                    f"pad mismatch trial={batch_start+i}: rust={gp} py={ref_pad[i]}",
                )
                self.assertLessEqual(
                    abs(gv - float(ref_via[i])), 1e-11,
                    f"via mismatch trial={batch_start+i}: rust={gv} py={ref_via[i]}",
                )

        # Sentinel 1e9 on empty layer / far away query
        self.assertEqual(idx.min_foreign_seg_dist(1, 9, 0.0, 0.0, 1.0, 1.0, 2.0), 1e9)
        self.assertEqual(idx.min_foreign_pad_dist(1, 9, 0.0, 0.0, 1.0, 1.0, 2.0), 1e9)
        # Through-hole vias (lmask=-1) DO match layer bit 1<<9 near (0,0),
        # while a far-away query or fresh index returns sentinel 1e9.
        self.assertEqual(idx.min_foreign_via_dist(1, 1 << 9, 1000.0, 1000.0, 1001.0, 1001.0, 2.0), 1e9)
        idx_single = SpatialClearanceIndex(2.0)
        idx_single.add_via(1, 2, 1 << 0, 0.0, 0.0, 0.3, 0.15)
        self.assertEqual(idx_single.min_foreign_via_dist(1, 1 << 1, 0.0, 0.0, 1.0, 1.0, 2.0), 1e9)
        self.assertAlmostEqual(idx_single.min_foreign_via_dist(1, 1 << 0, 1.0, 0.0, 2.0, 0.0, 2.0), 0.7, places=12)


class TestIncrementalMapsAndProximityField(unittest.TestCase):
    def test_subtract_counts_and_content_digest_order_independence(self):
        m_inc = GridObstacleMap(2)
        net1 = GridObstacleMap(2)
        net2 = GridObstacleMap(2)

        cells1 = np.array([[10, 20, 0], [11, 20, 0], [-5, -6, 1]], dtype=np.int32)
        cells2 = np.array([[10, 20, 0], [30, 40, 0], [100, -100, 1]], dtype=np.int32)
        vias1 = np.array([[10, 20], [50, 50]], dtype=np.int32)
        vias2 = np.array([[10, 20], [60, 60]], dtype=np.int32)

        net1.add_blocked_cells_batch(cells1)
        net1.add_blocked_vias_batch(vias1)
        net1.add_blocked_vias_rung_batch(1, vias1)

        net2.add_blocked_cells_batch(cells2)
        net2.add_blocked_vias_batch(vias2)
        net2.add_blocked_vias_rung_batch(1, vias2)

        m_inc.merge_blocked_from(net1)
        m_inc.merge_blocked_from(net2)
        m_inc.add_blocked_vias_rung_batch(1, vias1)
        m_inc.add_blocked_vias_rung_batch(1, vias2)
        m_inc.subtract_counts(net1)

        self.assertEqual(m_inc.content_digest(), net2.content_digest())
        self.assertEqual(m_inc.get_stats(), net2.get_stats())
        self.assertTrue(m_inc.is_blocked(10, 20, 0))
        self.assertFalse(m_inc.is_blocked(11, 20, 0))
        self.assertTrue(m_inc.is_via_blocked(10, 20))
        self.assertFalse(m_inc.is_via_blocked(50, 50))
        self.assertTrue(m_inc.is_via_blocked_rung(10, 20, 1))
        self.assertFalse(m_inc.is_via_blocked_rung(50, 50, 1))

    def test_persistent_proximity_field_parity_and_speed(self):
        # Build a realistic 120k-row static fragility array + incremental per-net tracks + ghost
        xs = np.repeat(np.arange(0, 400, dtype=np.int32), 300)
        ys = np.tile(np.arange(0, 300, dtype=np.int32), 400)
        layers = np.zeros_like(xs)
        costs = ((xs + ys) % 500 + 10).astype(np.int32)
        fragility = np.column_stack([layers, xs, ys, costs])

        net1 = np.array([[0, 5, 5, 900], [1, 10, 10, 400]], dtype=np.int32)
        net2 = np.array([[0, 5, 5, 1200], [0, 50, 50, 777]], dtype=np.int32)
        ghost = np.array([[0, 50, 50, 999], [1, 20, 20, 333]], dtype=np.int32)

        cache = {("fragility", 1): fragility, 101: net1}
        obs_fast = GridObstacleMap(2)
        obstacle_costs.merge_track_proximity_costs(obs_fast, cache, ghost_costs={999: ghost})

        # Reference flat map via direct set_layer_proximity_batch
        obs_ref = GridObstacleMap(2)
        obs_ref.set_layer_proximity_batch(fragility)
        obs_ref.set_layer_proximity_batch(net1)
        obs_ref.set_layer_proximity_batch(ghost)

        self.assertEqual(obs_fast.get_stats(), obs_ref.get_stats())
        self.assertEqual(obs_fast.content_digest(), obs_ref.content_digest())
        for gx, gy, l in [(5, 5, 0), (10, 10, 1), (50, 50, 0), (20, 20, 1), (399, 299, 0)]:
            self.assertEqual(
                obs_fast.get_layer_proximity_cost(gx, gy, l),
                obs_ref.get_layer_proximity_cost(gx, gy, l),
            )

        # Incremental append of net2 + re-prepare must be O(delta), NOT re-inserting 120k rows!
        cache[102] = net2
        obs_fast.clear_layer_proximity()
        t0 = time.perf_counter()
        obstacle_costs.merge_track_proximity_costs(obs_fast, cache, ghost_costs={999: ghost})
        dt_append = time.perf_counter() - t0

        # Repeat with unchanged cache (pure O(1) Arc::clone hit!)
        obs_fast.clear_layer_proximity()
        t1 = time.perf_counter()
        obstacle_costs.merge_track_proximity_costs(obs_fast, cache, ghost_costs={999: ghost})
        dt_hit = time.perf_counter() - t1

        obs_ref.set_layer_proximity_batch(net2)
        self.assertEqual(obs_fast.content_digest(), obs_ref.content_digest())
        self.assertEqual(obs_fast.get_layer_proximity_cost(5, 5, 0), 1200)
        self.assertEqual(obs_fast.get_layer_proximity_cost(50, 50, 0), 999)
        self.assertLess(dt_hit, 0.01, f"O(1) ProximityField cache hit took {dt_hit*1000:.2f}ms")
        self.assertLess(dt_append, 0.15, f"Incremental append took {dt_append*1000:.2f}ms")

        # Verify GridRouter reads base_layer_proximity identically to flat layer_proximity
        r = GridRouter(5000, 1.0)
        p_fast, _, _ = r.route_with_frontier(obs_fast, [(0, 5, 0)], [(15, 5, 0)], 10000)
        p_ref, _, _ = r.route_with_frontier(obs_ref, [(0, 5, 0)], [(15, 5, 0)], 10000)
        self.assertEqual(p_fast, p_ref)


class TestBidirectionalAndLanePricing(unittest.TestCase):
    def test_walled_in_target_pocket_speedup_and_exhaustion(self):
        obs = GridObstacleMap(1)
        for x in range(196, 205):
            obs.add_blocked_cell(x, -4, 0)
            obs.add_blocked_cell(x, 4, 0)
        for y in range(-4, 5):
            obs.add_blocked_cell(196, y, 0)
            obs.add_blocked_cell(204, y, 0)

        r = GridRouter(5000, 1.0, turn_cost=0, via_proximity_cost=0)
        pf, itf, _ = r.route_with_frontier(obs, [(0, 0, 0)], [(200, 0, 0)], 20000)
        self.assertIsNone(pf)
        self.assertEqual(itf, 20000)
        self.assertFalse(r.last_search_exhausted())

        pb, itb, blkb = r.route_bidirectional(obs, [(0, 0, 0)], [(200, 0, 0)], 20000)
        self.assertIsNone(pb)
        self.assertTrue(r.last_search_exhausted())
        self.assertLess(itb, 200, f"Expected instant closed-pocket exit, got {itb} vs {itf}")
        self.assertGreater(len(blkb), 0)

    def test_long_multipoint_parity_determinism_and_speedup(self):
        obs = GridObstacleMap(2)
        # Wall on layer 0 forcing detour or via jump
        for y in range(-25, 26):
            obs.add_blocked_cell(60, y, 0)

        # Large source tree (200 points) to single distant target
        sources = [(x, 0, 0) for x in range(-199, 1)]
        targets = [(120, 0, 0)]

        r = GridRouter(6000, 1.0, turn_cost=500, layer_costs=[1000, 2000])
        p_uni, it_uni, _ = r.route_with_frontier(obs, sources, targets, 100000)
        p_bi1, it_bi1, _ = r.route_bidirectional(obs, sources, targets, 100000)
        p_bi2, it_bi2, _ = r.route_bidirectional(obs, sources, targets, 100000)

        self.assertIsNotNone(p_uni)
        self.assertIsNotNone(p_bi1)
        self.assertEqual(p_bi1, p_bi2, "route_bidirectional must be strictly deterministic")
        self.assertEqual(it_bi1, it_bi2)
        self.assertIn(p_bi1[0], set(sources))
        self.assertEqual(p_bi1[-1], targets[0])
        self.assertFalse(r.last_search_exhausted())

        # Every step contiguous and unblocked
        for a, b in zip(p_bi1, p_bi1[1:]):
            if a[2] == b[2]:
                self.assertLessEqual(abs(b[0] - a[0]), 1)
                self.assertLessEqual(abs(b[1] - a[1]), 1)
                self.assertGreater(abs(b[0] - a[0]) + abs(b[1] - a[1]), 0)
            else:
                self.assertEqual((a[0], a[1]), (b[0], b[1]))
            self.assertFalse(obs.is_blocked(b[0], b[1], b[2]))

        # Directional constraints & collinear_vias fallback parity
        p_dir, _, _ = r.route_bidirectional(
            obs, [(0, 0, 0)], [(30, 0, 0)], 20000,
            start_direction=(1, 0), end_direction=(1.0, 0.0), direction_steps=2,
        )
        self.assertIsNotNone(p_dir)
        self.assertEqual(p_dir[0], (0, 0, 0))
        self.assertEqual(p_dir[-1], (30, 0, 0))

    def test_set_lane_path_constructor_and_override_modes(self):
        obs = GridObstacleMap(2)
        lane = (
            [(0, y, 0) for y in range(0, 15)]
            + [(x, 14, 0) for x in range(1, 25)]
            + [(24, y, 0) for y in range(13, -1, -1)]
        )

        # Mode A: upstream constructor kwargs + set_lane_path(path)
        r1 = GridRouter(5000, 1.5, lane_free=1, lane_ramp=2, lane_prices=[6000, 6000])
        r1.set_lane_path(lane)
        self.assertTrue(r1.has_lane_path())
        p1, _, _ = r1.route_with_frontier(obs, [(0, 0, 0)], [(24, 0, 0)], 50000)
        p1_bi, _, _ = r1.route_bidirectional(obs, [(0, 0, 0)], [(24, 0, 0)], 50000)
        self.assertIsNotNone(p1)
        self.assertIsNotNone(p1_bi)
        self.assertGreaterEqual(max(pt[1] for pt in p1), 10)
        self.assertGreaterEqual(max(pt[1] for pt in p1_bi), 10)

        # Mode B: per-call override kwargs on existing GridRouter
        r2 = GridRouter(5000, 1.5)
        r2.set_lane_path(lane, lane_free=1, lane_ramp=2, lane_prices=[6000, 6000])
        p2, _, _ = r2.route_with_frontier(obs, [(0, 0, 0)], [(24, 0, 0)], 50000)
        self.assertEqual(p1, p2)

        r2.clear_lane_path()
        self.assertFalse(r2.has_lane_path())
        p_straight, _, _ = r2.route_with_frontier(obs, [(0, 0, 0)], [(24, 0, 0)], 50000)
        self.assertLessEqual(max(pt[1] for pt in p_straight), 2)


class TestFastSexprAndBestOf(unittest.TestCase):
    def test_sexpr_balancer_and_bulk_strippers(self):
        kicad_writer.assert_balanced_sexpr('(kicad_pcb (net "Net-(U1-Pad1)") (net "A\\\\B\\"C"))')
        with self.assertRaises(ValueError):
            kicad_writer.assert_balanced_sexpr('(kicad_pcb (unclosed')
        with self.assertRaises(ValueError):
            kicad_writer.assert_balanced_sexpr('(kicad_pcb))')
        with self.assertRaises(ValueError):
            kicad_writer.assert_balanced_sexpr('(kicad_pcb "unclosed)')

        board = (
            '(kicad_pcb\n'
            '  (segment (start 1.0 2.0) (end 3.0 4.0) (width 0.2) (layer "F.Cu") (net "Net-(R1-Pad1)") (uuid "u1"))\n'
            '  (segment (start 3.0 4.0) (end 1.0 2.0) (width 0.2) (layer "F.Cu") (net "Net-(R1-Pad1)") (uuid "u2"))\n'
            '  (segment (start 5.0 6.0) (end 7.0 8.0) (width 0.2) (layers "B.Cu" "B.Mask") (net 3) (uuid "u3"))\n'
            '  (segment (start 9.0 10.0) (end 11.0 12.0) (width 0.2) (layer "F.Cu") (net "GPIO\\\\0") (uuid "u4"))\n'
            '  (rule_area (vias allowed))\n'
            '  (via (at 10.0 20.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 3) (uuid "v1"))\n'
            '  (via (at 10.0 20.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "SIG3") (uuid "v2"))\n'
            ')\n'
        )
        nmap = {1: "Net-(R1-Pad1)", 3: "SIG3", 4: "GPIO\\0", 9: "MISSING"}
        segs = [
            SimpleNamespace(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, layer="F.Cu", net_id=1),
            SimpleNamespace(start_x=5.0, start_y=6.0, end_x=7.0, end_y=8.0, layer="B.Cu", net_id=3),
            SimpleNamespace(start_x=9.0, start_y=10.0, end_x=11.0, end_y=12.0, layer="F.Cu", net_id=4),
            SimpleNamespace(start_x=99.0, start_y=99.0, end_x=100.0, end_y=100.0, layer="F.Cu", net_id=9),
        ]
        vias = [SimpleNamespace(x=10.0, y=20.0, net_id=3)]

        # Compare Rust fast path vs Python fallback bit-for-bit!
        unm_rust = []
        out_rust, cnt_rust = kicad_writer.remove_segments_from_content(
            board, segs, net_id_to_name=nmap, unmatched_out=unm_rust
        )
        out_v_rust, cnt_v_rust = kicad_writer.remove_vias_from_content(
            out_rust, vias, net_id_to_name=nmap
        )

        with mock.patch.object(kicad_writer, "_rust_strip_segments_fast", None), \
             mock.patch.object(kicad_writer, "_rust_strip_vias_fast", None):
            unm_py = []
            out_py, cnt_py = kicad_writer.remove_segments_from_content(
                board, segs, net_id_to_name=nmap, unmatched_out=unm_py
            )
            out_v_py, cnt_v_py = kicad_writer.remove_vias_from_content(
                out_py, vias, net_id_to_name=nmap
            )

        self.assertEqual(cnt_rust, cnt_py)
        self.assertEqual(out_rust, out_py)
        self.assertEqual(len(unm_rust), len(unm_py))
        self.assertEqual(cnt_v_rust, cnt_v_py)
        self.assertEqual(out_v_rust, out_v_py)

    def test_best_of_two_tier_scheduling_and_strict_rule_preference(self):
        self.assertFalse(best_of._is_slow_variant("default"))
        self.assertFalse(best_of._is_slow_variant("via_cost=2000+ordering=original"))
        self.assertTrue(best_of._is_slow_variant("grid_step=0.05"))
        self.assertTrue(best_of._is_slow_variant("grid_step=0.05+clearance=0.15+track=0.15"))

        # Strict rule_relaxed == 0 preference: even if relaxed arm has blocking=0
        # and strict arm has blocking=1, strict arm wins under strict_rules=True.
        variants = ["default", "track=0.15", "grid_step=0.05"]
        graded = [
            ((1, 0, 0, 0, 0.0, 20, 500.0, 100), "default", "/a", ""),
            ((0, 1, 0, 0, 0.0, 10, 400.0, 80), "track=0.15", "/b", ""),
        ]
        w_strict = best_of._select_winner(graded, variants, strict_rules=True)
        self.assertEqual(w_strict[1], "default")
        w_relaxed = best_of._select_winner(graded, variants, strict_rules=False)
        self.assertEqual(w_relaxed[1], "track=0.15")

        # Mounting-hole violations break ties ahead of cycles/vias at equal blocking & rule_relaxed
        graded_mh = [
            ((0, 0, 1, 0, 0.0, 10, 400.0, 80), "default", "/a", ""),
            ((0, 0, 0, 0, 0.0, 15, 450.0, 90), "track=0.15", "/b", ""),
        ]
        self.assertEqual(best_of._select_winner(graded_mh, variants)[1], "track=0.15")

        # End-to-end 2-tier skip test with mocked _run_arm
        with tempfile.TemporaryDirectory() as td:
            in_pcb = os.path.join(td, "board.kicad_pcb")
            out_pcb = os.path.join(td, "best.kicad_pcb")
            with open(in_pcb, "w") as f:
                f.write("(kicad_pcb)\n")

            ran = []

            def fake_run_arm(idx, total, variant, src, tmp, timeout, rargs, floors, ptargets):
                ran.append(variant)
                p = os.path.join(tmp, f"arm_{idx}.kicad_pcb")
                with open(p, "w") as fh:
                    fh.write(f"(kicad_pcb ;{variant})\n")
                # default succeeds cleanly with blocking=0, rule_relaxed=0
                sc = (0, 0, 0, 0, 0.0, 20, 500.0, 100) if variant == "default" else (1, 0, 0, 0, 0.0, 25, 550.0, 110)
                return (idx, sc, variant, p, "")

            with mock.patch.object(best_of, "_run_arm", side_effect=fake_run_arm):
                rc = best_of.main([in_pcb, "--out", out_pcb, "-j", "2",
                                   "--variants", "default", "via_cost=150", "grid_step=0.05"])
            self.assertEqual(rc, 0)
            self.assertNotIn("grid_step=0.05", ran, "Tier 2 must be skipped when Tier 1 achieves blocking=0, rule_relaxed=0")

            # Now test when Tier 1 has blocking > 0 -> Tier 2 MUST run!
            ran.clear()

            def fake_run_arm_tier2(idx, total, variant, src, tmp, timeout, rargs, floors, ptargets):
                ran.append(variant)
                p = os.path.join(tmp, f"arm_{idx}.kicad_pcb")
                with open(p, "w") as fh:
                    fh.write(f"(kicad_pcb ;{variant})\n")
                if variant == "grid_step=0.05":
                    sc = (0, 0, 0, 0, 0.0, 30, 600.0, 120)
                else:
                    sc = (1, 0, 0, 0, 0.0, 20, 500.0, 100)
                return (idx, sc, variant, p, "")

            with mock.patch.object(best_of, "_run_arm", side_effect=fake_run_arm_tier2):
                rc = best_of.main([in_pcb, "--out", out_pcb, "-j", "2",
                                   "--variants", "default", "via_cost=150", "grid_step=0.05"])
            self.assertEqual(rc, 0)
            self.assertIn("grid_step=0.05", ran, "Tier 2 must run when Tier 1 has blocking > 0")



class TestCodexRound1Regressions(unittest.TestCase):
    def test_blocked_target_not_entered_by_bidirectional(self):
        # Codex #2: blocked target without source_target_cells override MUST fail!
        obs = GridObstacleMap(1)
        obs.add_blocked_cell(2, 0, 0)
        r = GridRouter(5000, 1.0)
        pf, _, _ = r.route_with_frontier(obs, [(0, 0, 0)], [(2, 0, 0)], 5000)
        pb, _, _ = r.route_bidirectional(obs, [(0, 0, 0)], [(2, 0, 0)], 5000)
        self.assertIsNone(pf)
        self.assertIsNone(pb)

    def test_final_via_does_not_inherit_end_direction(self):
        # Codex #10: approaching east on layer 0 then via to layer-1 target with end_direction=(-1,0)
        obs = GridObstacleMap(2)
        for y in range(-5, 6):
            obs.add_blocked_cell(5, y, 1)
        r = GridRouter(1000, 1.0, turn_cost=0, via_proximity_cost=0)
        pf, _, _ = r.route_with_frontier(
            obs, [(0, 0, 0)], [(10, 0, 1)], 10000, end_direction=(-1.0, 0.0)
        )
        pb, _, _ = r.route_bidirectional(
            obs, [(0, 0, 0)], [(10, 0, 1)], 10000, end_direction=(-1.0, 0.0)
        )
        self.assertIsNotNone(pf)
        self.assertIsNotNone(pb)

    def test_clearance_index_validation_and_circle_radius(self):
        # Codex #19 & #20: circle uses min(sx,sy)/2 regardless of corner_r; NaN/neg search_r -> ValueError; +inf unbounded
        idx = SpatialClearanceIndex(2.0)
        idx.add_pad(1, 2, 0, 0.0, 0.0, 2.0, 2.0, 0.0, "circle", 0.1)
        # Diagonal point at (2, 2) -> dist to circle radius 1.0 is hypot(2,2) - 1.0
        d = idx.min_foreign_pad_dist(1, 0, 2.0, 2.0, 2.0, 2.0, 5.0)
        self.assertAlmostEqual(d, math.hypot(2.0, 2.0) - 1.0, places=12)
        # Unbounded +inf search_r finds pad from far away
        d_inf = idx.min_foreign_pad_dist(1, 0, 50.0, 0.0, 50.0, 0.0, float("inf"))
        self.assertAlmostEqual(d_inf, 49.0, places=12)
        # NaN and negative search_r raise ValueError even on empty index
        empty = SpatialClearanceIndex(2.0)
        with self.assertRaises(ValueError):
            empty.min_foreign_seg_dist(1, 0, 0.0, 0.0, 1.0, 1.0, float("nan"))
        with self.assertRaises(ValueError):
            empty.min_foreign_pad_dist(1, 0, 0.0, 0.0, 1.0, 1.0, -0.5)
        with self.assertRaises(ValueError):
            empty.min_foreign_via_dist(1, 1, 0.0, 0.0, 1.0, 1.0, float("nan"))

    def test_proximity_field_validation_content_digest_and_inplace_edit(self):
        # Codex #16: bad ncols or mismatched num_layers raises ValueError
        pf = ProximityField(1)
        with self.assertRaises(ValueError):
            pf.add_rows_batch(np.array([[0, 1, 2]], dtype=np.int32))
        obs2 = GridObstacleMap(2)
        with self.assertRaises(ValueError):
            obs2.set_base_proximity_field(pf)
        with self.assertRaises(ValueError):
            obs2.merge_base_proximity_field(pf)

        # Codex #17: source_target_cells affects content_digest
        m1 = GridObstacleMap(2)
        m1.add_blocked_cell(4, 5, 0)
        m2 = m1.clone()
        m2.add_source_target_cell(4, 5, 0)
        self.assertNotEqual(m1.content_digest(), m2.content_digest())

        # Codex #14: in-place mutation of writable proximity array invalidates cache
        arr = np.array([[0, 4, 5, 100]], dtype=np.int32)
        cache = {1: arr}
        o1 = GridObstacleMap(2)
        obstacle_costs.merge_track_proximity_costs(o1, cache)
        self.assertEqual(o1.get_layer_proximity_cost(4, 5, 0), 100)
        arr[0, 3] = 900
        o2 = GridObstacleMap(2)
        obstacle_costs.merge_track_proximity_costs(o2, cache)
        self.assertEqual(o2.get_layer_proximity_cost(4, 5, 0), 900)

    def test_sexpr_quoted_text_numeric_vs_hash_and_midpoint_rounding(self):
        # Codex #3, #4, #5
        board = (
            '(kicad_pcb\n'
            '  (gr_text "keep (via (at 0.0005 0) (net 0))" (at 0 0))\n'
            '  (via (at 0.0 0.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "#0") (uuid "v_hash0"))\n'
            '  (via (at 0.0 0.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 0) (uuid "v_zero"))\n'
            '  (via (at 0.0005 0.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 0) (uuid "v_half"))\n'
            ')\n'
        )
        # Requesting removal of x=0.0005 net 0 must delete ONLY v_half (NOT v_zero, NOT v_hash0, NOT gr_text!)
        vias = [SimpleNamespace(x=0.0005, y=0.0, net_id=0)]
        out, cnt = kicad_writer.remove_vias_from_content(board, vias, net_id_to_name=None)
        self.assertEqual(cnt, 1)
        self.assertIn("v_hash0", out)
        self.assertIn("v_zero", out)
        self.assertNotIn("v_half", out)
        self.assertIn('keep (via (at 0.0005 0) (net 0))', out)

    def test_best_of_strict_empty_pool_and_audit_failure(self):
        # Codex #6: strict_rules=True returns None when ALL graded arms relaxed rules
        variants = ["track=0.15"]
        graded = [((0, 1, 0, 0, 0.0, 10, 400.0, 80), "track=0.15", "/b", "")]
        self.assertIsNone(best_of._select_winner(graded, variants, strict_rules=True))
        self.assertIsNotNone(best_of._select_winner(graded, variants, strict_rules=False))

        # Codex #7: broken audit returns None (ungradeable), never fake (0, 0.0, 0)
        self.assertIsNone(best_of._score_pcb_metrics("/nonexistent/does_not_exist.kicad_pcb"))

    def test_codex_round2_regressions(self):
        # R2-P1-1: merge_blocked_from must NOT unblock default-via cells on rung 1
        a = GridObstacleMap(2)
        a.add_blocked_via(0, 0)
        b = GridObstacleMap(2)
        b.add_blocked_via_rung(1, 8, 0)
        self.assertTrue(a.is_via_blocked_rung(0, 0, 1))
        a.merge_blocked_from(b)
        self.assertTrue(a.is_via_blocked_rung(0, 0, 1))

        # R2-P1-2: bidirectional end_direction must NOT double back through target
        obs = GridObstacleMap(1)
        obs.add_blocked_cell(1, 4, 0)
        obs.add_blocked_cell(6, 3, 0)
        obs.add_blocked_cell(6, 5, 0)
        r = GridRouter(5000, 1.0, turn_cost=0, via_proximity_cost=0)
        pb, _, _ = r.route_bidirectional(
            obs, [(2, 4, 0)], [(6, 4, 0)], 20000, end_direction=(-1.0, 0.0)
        )
        self.assertIsNotNone(pb)
        self.assertEqual(len(pb), len(set(pb)), f"path retraced through target: {pb}")
        self.assertEqual(pb[-1], (6, 4, 0))
        self.assertLessEqual(pb[-1][0] - pb[-2][0], 0, "must arrive westward")

        # R2-P2-1: no-net (net "") matches net_id=0 while keeping "#0" distinct
        board = (
            '(kicad_pcb\n'
            '  (via (at 1.0 2.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "") (uuid "v_nonet"))\n'
            '  (via (at 1.0 2.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net "#0") (uuid "v_hash"))\n'
            ')\n'
        )
        out, cnt = kicad_writer.remove_vias_from_content(
            board, [SimpleNamespace(x=1.0, y=2.0, net_id=0)], net_id_to_name={1: "SIG"}
        )
        self.assertEqual(cnt, 1)
        self.assertNotIn("v_nonet", out)
        self.assertIn("v_hash", out)

        # R2-P2-2: in-place edit on row 1 of a 2048-row writable array invalidates cache
        big = np.zeros((2048, 4), dtype=np.int32)
        big[:, 1] = np.arange(2048, dtype=np.int32)
        big[:, 3] = 100
        c = {1: big}
        m1 = GridObstacleMap(2)
        obstacle_costs.merge_track_proximity_costs(m1, c)
        self.assertEqual(m1.get_layer_proximity_cost(1, 0, 0), 100)
        big[1, 3] = 900
        m2 = GridObstacleMap(2)
        obstacle_costs.merge_track_proximity_costs(m2, c)
        self.assertEqual(m2.get_layer_proximity_cost(1, 0, 0), 900)

        # R2-P2-3: forbidden source seed can still depart via a via in route_bidirectional
        obs_f = GridObstacleMap(2)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if (dx, dy) != (0, 0):
                    obs_f.add_blocked_cell(dx, dy, 1)
        rf = GridRouter(1000, 1.0, layer_costs=[-1, 1000])
        pbf, _, _ = rf.route_bidirectional(obs_f, [(0, 0, 0), (10, 0, 0)], [(0, 0, 1)], 1000)
        self.assertEqual(pbf, [(0, 0, 0), (0, 0, 1)])

        # R2-P2-5 & R2-P2-6: custom pad rejected; ProximityField.merge_from validates layers
        idx = SpatialClearanceIndex(2.0)
        with self.assertRaises(ValueError):
            idx.add_pad(1, 2, 0, 0.0, 0.0, 1.0, 1.0, 0.0, "custom", 0.0)
        pf2 = ProximityField(2)
        pf4 = ProximityField(4)
        with self.assertRaises(ValueError):
            pf2.merge_from(pf4)

        # R2-P2-8: unreadable input_floors (__parse_error__) fails closed -> rule_relaxed=1
        self.assertEqual(best_of._rule_floor_relaxed({"__parse_error__": True}, "/tmp/none.kicad_pcb"), 1)

if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Wave 6C unit tests for weighted bidirectional A*, non-uniform backward heuristic,
MultiBoxTargetHint per-layer pruning, batch obstacle ops, and incremental tap caching.
"""
import os
import sys
import unittest
from unittest import mock

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_ROOT, "py_router") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "py_router"))
if os.path.join(_ROOT, "rust_router") not in sys.path:
    sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
from kicad_parser import Segment, Via
from routing_config import GridCoord, GridRouteConfig


def _path_cost(path, via_cost, layer_costs):
    """Exact grid path cost (turn_cost=0, no proximity) matching router.rs."""
    if not path:
        return None
    min_lc = min(c for c in layer_costs if c >= 0)
    total = max(0, layer_costs[path[0][2]] - min_lc)
    for (x0, y0, l0), (x1, y1, l1) in zip(path, path[1:]):
        if l0 != l1:
            total += max(0, via_cost + (layer_costs[l1] - layer_costs[l0]))
        else:
            dx = abs(x1 - x0)
            dy = abs(y1 - y0)
            base = 1414 if (dx > 0 and dy > 0) else 1000
            total += (base * layer_costs[l0]) // 1000
    return total


class TestWeightedBidirectionalAndHeuristic(unittest.TestCase):
    def test_weighted_nonuniform_layer_detour_stops_fast(self):
        """Regression for Wave 5B #142: h_weight=1.9 + [1000, 3500, 3500, 1000]
        forced onto a 3.5x internal plane must NOT stall for 1.5M iterations."""
        obs = grid_router.GridObstacleMap(4)
        # Complete wall across F.Cu (layer 0) and B.Cu (layer 3) at x=25
        for y in range(-60, 61):
            obs.add_blocked_cell(25, y, 0)
            obs.add_blocked_cell(25, y, 3)

        layer_costs = [1000, 3500, 3500, 1000]
        r = grid_router.GridRouter(
            via_cost=1500,
            h_weight=1.9,
            turn_cost=0,
            via_proximity_cost=0,
            layer_costs=layer_costs,
        )
        self.assertTrue(r.supports_weighted_bidir)
        path, iters, blocked = r.route_bidirectional(
            obs,
            [(0, 0, 0)],
            [(50, 0, 0)],
            100_000,
            max_iterations_ceiling=1_500_000,
        )
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0, 0, 0))
        self.assertEqual(path[-1], (50, 0, 0))
        self.assertEqual(blocked, [])
        self.assertFalse(r.last_search_exhausted())
        # Old unweighted stopping bound burned >100k-1.5M iters; fixed bound + polish stops fast.
        self.assertLess(iters, 10_000, f"weighted non-uniform bidir burned {iters} iters")

    def test_admissible_nonuniform_backward_heuristic_exact_optimality(self):
        """With h_weight=1.0 and asymmetric layer costs, exact backward heuristic
        must preserve exact optimality matching route_with_frontier (with and without free vias)."""
        layer_costs = [1000, 3500, 2200, 1000]
        obs = grid_router.GridObstacleMap(4)
        for y in range(-12, 13):
            obs.add_blocked_cell(10, y, 0)
            obs.add_blocked_cell(10, y, 3)

        r = grid_router.GridRouter(
            via_cost=1200,
            h_weight=1.0,
            turn_cost=0,
            via_proximity_cost=0,
            layer_costs=layer_costs,
        )
        for src, tgt in [
            ([(0, 0, 0)], [(20, 0, 0)]),
            ([(0, 0, 1)], [(20, 4, 0)]),
            ([(0, 0, 0)], [(20, -3, 2)]),
            ([(0, 0, 1)], [(20, 0, 1)]),
        ]:
            pf, _, _ = r.route_with_frontier(obs, src, tgt, 200_000)
            pb, _, _ = r.route_bidirectional(obs, src, tgt, 200_000)
            self.assertIsNotNone(pf)
            self.assertIsNotNone(pb)
            cf = _path_cost(pf, 1200, layer_costs)
            cb = _path_cost(pb, 1200, layer_costs)
            self.assertEqual(cb, cf, f"cost mismatch for {src}->{tgt}: bidir={cb} vs fwd={cf}")

        # With a free via at (8, 0), exact optimality still holds
        obs.add_free_via(8, 0)
        pf, _, _ = r.route_with_frontier(obs, [(0, 0, 1)], [(20, 0, 0)], 200_000)
        pb, _, _ = r.route_bidirectional(obs, [(0, 0, 1)], [(20, 0, 0)], 200_000)
        self.assertIsNotNone(pf)
        self.assertIsNotNone(pb)
        self.assertEqual(_path_cost(pb, 1200, layer_costs), _path_cost(pf, 1200, layer_costs))

    def test_multibox_per_layer_pruning_parity_4l(self):
        """MultiBoxTargetHint (>16 targets across 4 layers) yields exact optimal cost
        at h_weight=1.0 and fast meeting at h_weight=1.9."""
        layer_costs = [1000, 3500, 3500, 1000]
        obs = grid_router.GridObstacleMap(4)
        for y in range(-15, 16):
            obs.add_blocked_cell(12, y, 0)

        # 64 source tap points spread across all 4 layers
        sources = []
        for i in range(16):
            sources.append((0, i - 8, 0))
            sources.append((2, i - 8, 1))
            sources.append((4, i - 8, 2))
            sources.append((6, i - 8, 3))
        targets = [(25, 0, 0)]

        r_adm = grid_router.GridRouter(
            via_cost=1000, h_weight=1.0, turn_cost=0, via_proximity_cost=0,
            layer_costs=layer_costs,
        )
        pf, _, _ = r_adm.route_with_frontier(obs, sources, targets, 200_000)
        pb, _, _ = r_adm.route_bidirectional(obs, sources, targets, 200_000)
        self.assertIsNotNone(pf)
        self.assertIsNotNone(pb)
        self.assertEqual(_path_cost(pb, 1000, layer_costs), _path_cost(pf, 1000, layer_costs))

        r_w = grid_router.GridRouter(
            via_cost=1000, h_weight=1.9, turn_cost=0, via_proximity_cost=0,
            layer_costs=layer_costs,
        )
        pbw, it_w, _ = r_w.route_bidirectional(obs, sources, targets, 100_000)
        self.assertIsNotNone(pbw)
        self.assertLess(it_w, 5_000)

    def test_walled_in_pocket_with_neck_zone_exhausts_immediately(self):
        """Sealed target pocket under neck_zone + wide track_margin exhausts in O(pocket)
        rather than flooding forward open space."""
        obs = grid_router.GridObstacleMap(2)
        # Seal a 9x9 pocket around target (40, 0) on both layers
        for d in range(-4, 5):
            for l in (0, 1):
                obs.add_blocked_cell(40 + d, -4, l)
                obs.add_blocked_cell(40 + d, 4, l)
                obs.add_blocked_cell(36, d, l)
                obs.add_blocked_cell(44, d, l)

        r = grid_router.GridRouter(
            via_cost=1000, h_weight=1.9, turn_cost=0, via_proximity_cost=0,
            layer_costs=[1000, 3500],
        )
        path, iters, blocked = r.route_bidirectional(
            obs,
            [(0, 0, 0)],
            [(40, 0, 0)],
            200_000,
            track_margin=1.5,
            neck_margin=0.0,
            neck_radius_cells=5,
        )
        self.assertIsNone(path)
        self.assertTrue(r.last_search_exhausted())
        self.assertLess(iters, 600, f"sealed pocket took {iters} iters")
        self.assertTrue(len(blocked) > 0)


class TestBatchObstacleOpsAndIncrementalTaps(unittest.TestCase):
    def test_batch_source_target_and_zone_checks_parity(self):
        obs = grid_router.GridObstacleMap(4)
        obs.add_stub_proximity_costs_batch([(10, 10)], 3, 500)
        obs.set_bga_zone(50, 50, 60, 60)
        obs.set_bga_proximity_radius(2)

        obs.set_source_target_cells_batch([(1, 2, 0), (3, 4, 2), (5, 6, 99)])
        self.assertEqual(obs.check_zones_batch([(0, 0, 0), (1, 1, 1)]), (False, False))
        self.assertEqual(obs.check_zones_batch([(0, 0, 0), (10, 11, 0)]), (True, False))
        self.assertEqual(obs.check_zones_batch([(55, 55, 0)]), (False, True))
        self.assertEqual(obs.check_zones_batch([(10, 10, 0), (55, 55, 1)]), (True, True))

    def test_incremental_tap_points_bit_identical(self):
        from single_ended_routing import (
            _add_segment_tap_points_incremental,
            build_layer_map,
            get_all_segment_tap_points,
        )

        coord = GridCoord(0.1)
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        segs = [
            Segment(0.0, 0.0, 1.0, 0.0, 0.2, "F.Cu", 1),
            Segment(1.0, 0.0, 1.5, 0.5, 0.2, "F.Cu", 1),
            Segment(1.5, 0.5, 2.34, 1.12, 0.2, "B.Cu", 1),
            Segment(3.0, 3.0, 3.0001, 3.0, 0.2, "In1.Cu", 1),
        ]
        vias = [Via(1.5, 0.5, 0.5, 0.3, ["F.Cu", "B.Cu"], 1)]

        expected = get_all_segment_tap_points(segs, coord, layers, vias=vias)
        lmap = build_layer_map(layers)
        inc = {}
        _add_segment_tap_points_incremental(inc, segs[:2], coord, lmap, len(layers), vias=[])
        _add_segment_tap_points_incremental(inc, segs[2:], coord, lmap, len(layers), vias=vias)
        actual = sorted([(gx, gy, l, ox, oy) for (gx, gy, l), (ox, oy) in inc.items()])
        self.assertEqual(actual, expected)

    def test_probe_route_enables_weighted_bidir_and_skips_dup_probe(self):
        from single_ended_routing import (
            _probe_route_with_frontier_once,
            fine_grid_rescue_search,
        )

        class CountingWeightedRouter:
            supports_weighted_bidir = True
            has_attraction_path = False

            def __init__(self, succeed_on_bidir=True):
                self.fwd_calls = 0
                self.bidir_calls = 0
                self.succeed_on_bidir = succeed_on_bidir
                self._exhausted = False

            def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
                self.fwd_calls += 1
                self._exhausted = False
                return None, max_iters, []

            def route_bidirectional(self, obs, srcs, tgts, max_iters, **kw):
                self.bidir_calls += 1
                if self.succeed_on_bidir:
                    self._exhausted = False
                    return [srcs[0], tgts[0]], 12, []
                self._exhausted = False
                return None, max_iters, []

            def last_search_exhausted(self):
                return self._exhausted

        obs = grid_router.GridObstacleMap(2)
        env = {"KICAD_BIDIR_SEARCH": "1", "KICAD_PLANAR_FIRST": "0"}
        with mock.patch.dict(os.environ, env):
            # 1) Uniform weighted layer costs MUST invoke route_bidirectional
            r1 = CountingWeightedRouter(succeed_on_bidir=True)
            cfg_mild = GridRouteConfig(
                layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0],
                max_probe_iterations=50, max_iterations=5000, heuristic_weight=1.9,
            )
            p1, *_ = _probe_route_with_frontier_once(r1, obs, [(0, 0, 0)], [(30, 0, 0)], cfg_mild)
            self.assertIsNotNone(p1)
            self.assertEqual(r1.bidir_calls, 1)
            self.assertEqual(r1.fwd_calls, 2)

            # 2) Steep ref-plane layer cost (>1.5x, e.g. 3.5x poured plane) stays directional
            #    in weighted mode so 0-via 1.0x detours are not preempted by early 3.5x meets.
            r2 = CountingWeightedRouter(succeed_on_bidir=True)
            cfg_steep = GridRouteConfig(
                layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.5],
                max_probe_iterations=50, max_iterations=5000, heuristic_weight=1.9,
            )
            p2, *_ = _probe_route_with_frontier_once(r2, obs, [(0, 0, 0)], [(30, 0, 0)], cfg_steep)
            self.assertIsNone(p2)
            self.assertEqual(r2.bidir_calls, 0)

            # 3) Budget <= probe_iterations MUST NOT re-run duplicate directional probes
            r3 = CountingWeightedRouter(succeed_on_bidir=False)
            cfg_small = GridRouteConfig(
                layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0],
                max_probe_iterations=50, max_iterations=50, heuristic_weight=1.9,
            )
            p3, *_ = _probe_route_with_frontier_once(r3, obs, [(0, 0, 0)], [(30, 0, 0)], cfg_small)
            self.assertIsNone(p3)
            self.assertEqual(r3.bidir_calls, 1)
            self.assertEqual(r3.fwd_calls, 2)

    def test_split_rescue_window_bitset_exhaustion_at_6k_and_cross_tile_wall(self):
        """A 200x200 sealed rescue window split in half across a 64-cell tile boundary
        must exhaust at <= 6,005 iters with non-empty blocking perimeter."""
        obs = grid_router.GridObstacleMap(2)
        # Box covering [0..200]x[0..200], split along x=64 (exact tile boundary!)
        for i in range(0, 201):
            for l in (0, 1):
                obs.add_blocked_cell(i, 0, l)
                obs.add_blocked_cell(i, 200, l)
                obs.add_blocked_cell(0, i, l)
                obs.add_blocked_cell(200, i, l)
                obs.add_blocked_cell(64, i, l)
        r = grid_router.GridRouter(
            via_cost=1000, h_weight=1.9, turn_cost=0, via_proximity_cost=0,
            layer_costs=[1000, 1000],
        )
        p, iters, blocked = r.route_bidirectional(
            obs, [(20, 100, 0)], [(150, 100, 0)], 200_000,
            max_iterations_ceiling=500_000,
        )
        self.assertIsNone(p)
        self.assertTrue(r.last_search_exhausted())
        self.assertLessEqual(iters, 6_005)
        self.assertTrue(len(blocked) > 0)

    def test_codex_round2_regressions(self):
        """Regressions for Codex R2: 20-bit source_set collision, i32::MIN guard,
        segment-over-via tap precedence, and NumPy int32 _edge_span_mm."""
        import numpy as np
        from single_ended_routing import _edge_span_mm, _add_segment_tap_points_incremental, build_layer_map, get_all_segment_tap_points

        # 1) 20-bit key collision: source at (5,0) and (1048577,0), corridor to (0,0)
        obs = grid_router.GridObstacleMap(1)
        for x in range(-2, 8):
            obs.add_blocked_cell(x, -1, 0)
            obs.add_blocked_cell(x, 1, 0)
        obs.add_blocked_cell(-1, 0, 0)
        obs.add_blocked_cell(6, 0, 0)
        r = grid_router.GridRouter(1000, 1.0, turn_cost=0, via_proximity_cost=0)
        p, _, _ = r.route_bidirectional(obs, [(5, 0, 0), (1048577, 0, 0)], [(0, 0, 0)], 10_000)
        self.assertIsNotNone(p, "20-bit key collision must not falsely exhaust backward search")

        # 2) NumPy int32 coordinates in _edge_span_mm must not overflow or fail truth test
        sa = np.array([[0, 0, 0], [50000, 0, 0]], dtype=np.int32)
        ta = np.array([[100000, 0, 0]], dtype=np.int32)
        self.assertAlmostEqual(_edge_span_mm(sa, ta, 0.1), 5000.0, places=3)

        # 3) Segment-over-via precedence + exact (dx*dx+dy*dy)**0.5 sampling parity
        coord = GridCoord(0.1)
        layers = ["F.Cu", "B.Cu"]
        segs = [Segment(0.0, 0.0, 0.56, 0.42, 0.2, "F.Cu", 1),
                Segment(1.02, 0.02, 1.02, 0.52, 0.2, "F.Cu", 1)]
        vias = [Via(1.0, 0.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1)]
        expected = get_all_segment_tap_points(segs, coord, layers, vias=vias)
        lmap = build_layer_map(layers)
        seg_taps, via_taps = {}, {}
        _add_segment_tap_points_incremental(via_taps, [], coord, lmap, 2, vias=vias)
        _add_segment_tap_points_incremental(seg_taps, segs, coord, lmap, 2, vias=None)
        merged = dict(via_taps)
        merged.update(seg_taps)
        actual = sorted([(gx, gy, l, ox, oy) for (gx, gy, l), (ox, oy) in merged.items()])
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()

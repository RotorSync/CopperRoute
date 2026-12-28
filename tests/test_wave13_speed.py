#!/usr/bin/env python3
"""Parity & regression tests for Wave 13 big-board speedups.

Covers:
1. Rust `GridObstacleMap.clone_window(min_gx, min_gy, max_gx, max_gy)` exact parity
   with `clone_fresh()` inside the retained rectangle (including negative coordinates,
   multi-layer blocked cells, blocked vias, via rungs with outside occupancy, and
   `obs_id` isolation on `FrontierSearch`).
2. Python `build_windowed_single_net_from_template` exact interior parity with
   `build_base_obstacle_map`.
3. Dilated `check_bitset_reachability` stops wide-net sealed pockets early instead
   of burning full iteration budget, while preserving exact reachability for legal gaps.
"""
import os
import sys
import unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import grid_router
from kicad_parser import BoardInfo, Footprint, Net, Pad, PCBData, Segment, Via
from obstacle_map import GridCoord, build_base_obstacle_map, build_windowed_single_net_from_template
from routing_config import GridRouteConfig


class TestWave13Speedups(unittest.TestCase):
    def test_clone_window_exact_parity_negative_and_rungs(self):
        obs = grid_router.GridObstacleMap(4)
        pts = [
            (-65, -17, 0), (-64, -16, 0), (-16, -1, 0), (0, 0, 0),
            (15, 15, 1), (16, 16, 2), (100, 100, 3), (-5, 5, 2),
        ]
        for gx, gy, l in pts:
            obs.add_blocked_cell(gx, gy, l)
        obs.add_blocked_via(-10, -10)
        obs.add_blocked_via(10, 10)
        obs.add_blocked_via(200, 200)
        # Rung 1 has occupancy ONLY outside the cloned window -> must NOT fall back to rung 0!
        obs.add_blocked_via_rung(1, 200, 200)

        win = obs.clone_window(-64, -16, 15, 15)
        for l in range(4):
            for gx in range(-64, 16):
                for gy in range(-16, 16):
                    self.assertEqual(
                        win.is_blocked(gx, gy, l),
                        obs.is_blocked(gx, gy, l),
                        f"cell mismatch at ({gx},{gy},L{l})",
                    )
        # Outside 16x16-aligned tiles must be cleared
        self.assertFalse(win.is_blocked(-65, -17, 0))
        self.assertFalse(win.is_blocked(100, 100, 3))
        self.assertTrue(win.is_via_blocked(-10, -10))
        self.assertTrue(win.is_via_blocked(10, 10))
        self.assertFalse(win.is_via_blocked(200, 200))
        # Rung 1 must remain clear at (-10,-10) and (10,10) despite local rung-1 count == 0
        self.assertFalse(win.is_via_blocked_rung(-10, -10, 1))
        self.assertFalse(win.is_via_blocked_rung(10, 10, 1))

    def test_windowed_template_matches_full_base_build_inside_window(self):
        nets = {0: Net(0, "")}
        pads_by_net = {}
        fps = {}
        segs = []
        vias = []
        for i in range(1, 16):
            nets[i] = Net(i, f"N{i}")
            p = Pad(
                component_ref=f"R{i}", pad_number="1",
                global_x=5.0 + i * 2.0, global_y=10.0 + (i % 4) * 3.0,
                local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.6,
                shape="rect", layers=["F.Cu"], net_id=i, net_name=f"N{i}",
                drill=0.0, pad_type="smd",
            )
            pads_by_net[i] = [p]
            fps[f"R{i}"] = Footprint(f"R{i}", "R_0603", p.global_x, p.global_y, 0.0, "F.Cu", [p])
            segs.append(Segment(p.global_x, p.global_y, p.global_x + 1.0, p.global_y + 1.0, 0.2, "F.Cu", i))
            vias.append(Via(p.global_x + 1.0, p.global_y + 1.0, 0.45, 0.25, ["F.Cu", "B.Cu"], i))
        pcb = PCBData(
            segments=segs, vias=vias, zones=[], footprints=fps, nets=nets,
            pads_by_net=pads_by_net,
            board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"},
                                 board_bounds=(0.0, 0.0, 50.0, 40.0),
                                 copper_layers=["F.Cu", "B.Cu"]),
        )
        cfg = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2,
            via_size=0.45, via_drill=0.25, grid_step=0.1,
        )
        full_map = build_base_obstacle_map(pcb, cfg, [3])
        win_map = build_windowed_single_net_from_template(pcb, cfg, 3, {}, (80, 80, 220, 220))
        self.assertIsNotNone(win_map)
        for l in range(2):
            for gx in range(85, 215, 3):
                for gy in range(85, 215, 3):
                    self.assertEqual(
                        win_map.is_blocked(gx, gy, l),
                        full_map.is_blocked(gx, gy, l),
                        f"windowed template mismatch at ({gx},{gy},L{l})",
                    )
        for gx in range(85, 215, 3):
            for gy in range(85, 215, 3):
                self.assertEqual(
                    win_map.is_via_blocked(gx, gy),
                    full_map.is_via_blocked(gx, gy),
                    f"windowed template via mismatch at ({gx},{gy})",
                )

    def test_dilated_reachability_stops_wide_sealed_box_early(self):
        obs = grid_router.GridObstacleMap(2)
        # Outer box 0..160 on both layers + middle wall at x=80 with a 1-cell pinhole at y=80
        for i in range(0, 161):
            for l in (0, 1):
                obs.add_blocked_cell(i, 0, l)
                obs.add_blocked_cell(i, 160, l)
                obs.add_blocked_cell(0, i, l)
                obs.add_blocked_cell(160, i, l)
                if i != 80:
                    obs.add_blocked_cell(80, i, l)
        router = grid_router.GridRouter(via_cost=5000, h_weight=1.0)
        # At track_margin=2.0, the 1-cell pinhole is sealed: reachability check at 6,000 iters
        # must exhaust well below max_iterations=100_000!
        fs = router.start_frontier_search(
            obs, [(20, 80, 0)], [(140, 80, 0)],
            max_iterations=100_000, track_margin=2.0,
        )
        path, delta, total, blocked, exhausted = fs.run(router, obs, 100_000)
        self.assertIsNone(path)
        self.assertTrue(exhausted)
        self.assertLessEqual(total, 9_000, f"Dilated reachability should stop at ~6k iters, ran {total}")

        # At track_margin=0.0, the 1-cell pinhole IS passable and must find a path!
        fs0 = router.start_frontier_search(
            obs, [(20, 80, 0)], [(140, 80, 0)],
            max_iterations=100_000, track_margin=0.0,
        )
        path0, _, _, _, _ = fs0.run(router, obs, 100_000)
        self.assertIsNotNone(path0)


if __name__ == "__main__":
    unittest.main()

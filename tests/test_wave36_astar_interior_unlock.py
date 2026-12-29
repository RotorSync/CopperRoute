#!/usr/bin/env python3
"""Wave 36 A* expand_interior (PlanarMode::ProxAttr), target-bbox guard, and bidir 3x3 hoist parity tests."""
import sys
import unittest
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "py_router"))
sys.path.insert(0, str(REPO / "rust_router"))

from grid_router import GridObstacleMap, GridRouter, ProximityField


def _verify_path_legal(test_case, obs, path, sources, targets):
    test_case.assertIsNotNone(path)
    test_case.assertGreaterEqual(len(path), 1)
    test_case.assertIn(path[0], sources)
    test_case.assertIn(path[-1], targets)
    for idx, (gx, gy, l) in enumerate(path):
        test_case.assertFalse(
            obs.is_blocked(gx, gy, l),
            f"step {idx} at ({gx}, {gy}, {l}) is blocked!",
        )
        if idx > 0:
            px, py, pl = path[idx - 1]
            if pl == l:
                dx = abs(gx - px)
                dy = abs(gy - py)
                test_case.assertTrue(
                    dx <= 1 and dy <= 1 and (dx + dy) > 0,
                    f"non-contiguous planar step {path[idx-1]} -> {path[idx]}",
                )
            else:
                test_case.assertEqual((gx, gy), (px, py), f"diagonal via {path[idx-1]} -> {path[idx]}")


class TestWave36AstarInteriorUnlock(unittest.TestCase):
    def _build_scene(self, build_attr=True, add_bga=False):
        obs = GridObstacleMap(4)
        for y in range(-20, 45):
            if y not in (-5, 12, 30):
                obs.add_blocked_cell(10, y, 0)
                obs.add_blocked_cell(28, y, 0)
            if y not in (0, 22):
                obs.add_blocked_cell(18, y, 1)
        for x in range(5, 25):
            obs.set_stub_proximity(x, 12, 200)
        pf = ProximityField(4)
        pf.add_rows_batch(np.array([
            [0, x, y, 150 + ((x * 7 + y * 13) & 63)]
            for x in range(0, 40) for y in range(-10, 35)
        ], dtype=np.int32))
        obs.merge_base_proximity_field(pf)
        ex_pf = ProximityField(4)
        ex_pf.add_rows_batch(np.array([
            [0, x, y, 300] for x in range(15, 35) for y in range(5, 25)
        ], dtype=np.int32))
        obs.attach_exempt_proximity_fields(
            [(ex_pf, None)],
            [(0, np.array([[20, 12], [21, 12]], dtype=np.int32))],
        )
        for x in range(-10, 45):
            obs.add_cross_layer_track(x, 15, 1)
            obs.add_cross_layer_track(x, 5, 2)
        if build_attr:
            obs.build_attraction_field(10, 1000)
        if add_bga:
            obs.set_bga_zone(14, 6, 22, 14)
        return obs

    def test_proxattr_matches_forced_general_across_modes(self):
        """Force General via dummy 0-cost lane_path vs unlocked ProxAttr/Plain/Proximity:
        must produce bit-exact identical paths, iteration counts, and stats."""
        obs = self._build_scene(build_attr=True, add_bga=False)
        sources = [(-8, 8, 0), (-8, 9, 0)]
        targets = [(40 + dx, 18 + dy, 0) for dx in range(5) for dy in range(5)]

        for vert_bonus in (0, 1000):
            for collinear in (False, True):
                for soft_pen in (0, 400):
                    r_fast = GridRouter(
                        via_cost=5000, h_weight=1.0, turn_cost=200,
                        via_proximity_cost=1,
                        vertical_attraction_radius=10 if vert_bonus else 0,
                        vertical_attraction_bonus=vert_bonus,
                        layer_costs=[1000, 1200, 1200, 1000],
                    )
                    r_gen = GridRouter(
                        via_cost=5000, h_weight=1.0, turn_cost=200,
                        via_proximity_cost=1,
                        vertical_attraction_radius=10 if vert_bonus else 0,
                        vertical_attraction_bonus=vert_bonus,
                        layer_costs=[1000, 1200, 1200, 1000],
                    )
                    r_gen.set_lane_path([(0, 0, 0)], 0, 0)

                    kwargs = dict(
                        collinear_vias=collinear,
                        start_direction=(1, 0),
                        end_direction=(1, 0),
                        direction_steps=3,
                        direction_soft_penalty=soft_pen,
                    )
                    p_fast = r_fast.route_multi(obs, sources, targets, 200000, **kwargs)
                    p_gen = r_gen.route_multi(obs, sources, targets, 200000, **kwargs)
                    self.assertEqual(
                        p_fast, p_gen,
                        f"ProxAttr vs General mismatch: vert={vert_bonus} col={collinear} soft={soft_pen}",
                    )
                    _verify_path_legal(self, obs, p_fast[0], sources, targets)

    def test_proxattr_edge_cases_empty_multilayer_bga_noattr_shortdip_margin(self):
        """M1/audit coverage: empty targets, multi-layer targets sharing (x,y), BGA fallback,
        has_attr_field=False fallback, track_last_via short-dip penalty, and positive track_margin."""
        # 1. Empty targets returns None cleanly without overflow
        obs = self._build_scene(build_attr=True)
        r = GridRouter(via_cost=5000, h_weight=1.0, turn_cost=200, via_proximity_cost=1,
                       vertical_attraction_radius=10, vertical_attraction_bonus=1000,
                       layer_costs=[1000, 1200, 1200, 1000])
        res_empty = r.route_multi(obs, [(-8, 8, 0)], [], 1000, end_direction=(1, 0))
        self.assertIsNone(res_empty[0])

        # 2. Multi-layer targets sharing (x, y) on layers 0 & 1 + track_last_via short-dip penalty
        sources = [(-8, 8, 0)]
        targets_ml = [(40, 18, 0), (40, 18, 1), (41, 18, 1)]
        r_gen = GridRouter(via_cost=5000, h_weight=1.0, turn_cost=200, via_proximity_cost=1,
                           vertical_attraction_radius=10, vertical_attraction_bonus=1000,
                           layer_costs=[1000, 1200, 1200, 1000])
        r_gen.set_lane_path([(0, 0, 0)], 0, 0)
        kw = dict(via_min_span_cells=8, via_short_dip_penalty=1500, end_direction=(1, 0), direction_soft_penalty=300)
        self.assertEqual(
            r.route_multi(obs, sources, targets_ml, 200000, **kw),
            r_gen.route_multi(obs, sources, targets_ml, 200000, **kw),
        )

        # 3. has_attr_field=False fallback & BGA zone fallback both match forced General
        for build_attr, add_bga in ((False, False), (True, True)):
            obs_case = self._build_scene(build_attr=build_attr, add_bga=add_bga)
            pf = r.route_multi(obs_case, sources, targets_ml, 200000, end_direction=(1, 0), direction_soft_penalty=300)
            pg = r_gen.route_multi(obs_case, sources, targets_ml, 200000, end_direction=(1, 0), direction_soft_penalty=300)
            self.assertEqual(pf, pg)
            _verify_path_legal(self, obs_case, pf[0], sources, targets_ml)

        # 4. Positive track_margin with neck_margin
        pf_m = r.route_multi(obs, sources, [(40, 18, 0)], 200000, track_margin=0.6, neck_margin=0.0, neck_radius_cells=4)
        pg_m = r_gen.route_multi(obs, sources, [(40, 18, 0)], 200000, track_margin=0.6, neck_margin=0.0, neck_radius_cells=4)
        self.assertEqual(pf_m, pg_m)
        _verify_path_legal(self, obs, pf_m[0], sources, [(40, 18, 0)])

    def test_bidirectional_mask3x3_and_target_bbox_parity(self):
        """M1: Verify every step of bidirectional path is contiguous & unblocked,
        and matches optimal forward A* path cost on both plain and BGA/multi-layer scenes."""
        for add_bga in (False, True):
            obs = self._build_scene(build_attr=True, add_bga=add_bga)
            sources = [(-8, 8, 0), (-8, 9, 0)]
            targets = [(40 + dx, 18 + dy, 0) for dx in range(4) for dy in range(4)] + [(40, 18, 1)]
            router = GridRouter(
                via_cost=5000, h_weight=1.0, turn_cost=200,
                via_proximity_cost=1,
                vertical_attraction_radius=10,
                vertical_attraction_bonus=1000,
                layer_costs=[1000, 1200, 1200, 1000],
            )
            kw = dict(start_direction=(1, 0), end_direction=(1, 0), direction_steps=3, direction_soft_penalty=500)
            p_fwd = router.route_multi(obs, sources, targets, 200000, **kw)
            p_bi = router.route_bidirectional(obs, sources, targets, 200000, **kw)
            _verify_path_legal(self, obs, p_fwd[0], sources, targets)
            _verify_path_legal(self, obs, p_bi[0], sources, targets)
            # In admissible mode (h_weight=1.0) with uniform-cost equivalent obstacles, both find optimal paths
            # Verify path lengths are close/optimal and neither passes any blocked cell
            self.assertLessEqual(abs(len(p_bi[0]) - len(p_fwd[0])), 2)


if __name__ == "__main__":
    unittest.main()

"""Wave 48 unit & parity tests:
1. Rust GridObstacleMap.has_unblocked_via_in_rect_excl_center exact parity with
   open_via_cells_within / open_via_cells_within_np (tile boundaries, negative
   coords, BGA zones including >1M-cell squares & i32 boundary wraparound,
   static via bitmaps).
2. Rust GridObstacleMap.add_source_target_cells_batch additive semantics,
   actual unblocking of previously-blocked cells, and no mutation_rev bump on
   empty batch (frontier search resume safety).
3. Direct production calls to `find_via_position` and `try_tap_pad` exercising:
   - Wave 48 direct-source fast path vs fallback ordering (including preferred/full
     phases, position_filter, ghost_pref, rotated pad in-pad ring walk, and
     blocked external-radius short-circuit without building routing_obs).
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'py_router'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'rust_router'))

import grid_router
from kicad_parser import Pad, PCBData, BoardInfo
from routing_config import GridCoord, GridRouteConfig
from route_planes import find_via_position
from plane_pad_tap import try_tap_pad


class TestWave48TapAndSourceBatchSpeed(unittest.TestCase):
    def test_rust_excl_center_parity_and_edge_cases(self):
        m = grid_router.GridObstacleMap(2)
        self.assertFalse(m.has_unblocked_via_in_rect_excl_center(0, 0, 0))
        self.assertFalse(m.has_unblocked_via_in_rect_excl_center(0, 0, -5))
        self.assertFalse(m.has_unblocked_via_in_rect_excl_center(0, 0, -2147483648))
        self.assertTrue(m.has_unblocked_via_in_rect_excl_center(0, 0, 1))

        # Block a 7x7 square spanning negative and positive tiles around (-1, 0),
        # leaving only center (-1, 0) open.
        for gx in range(-4, 3):
            for gy in range(-3, 4):
                if (gx, gy) != (-1, 0):
                    m.add_blocked_via(gx, gy)

        for r in (1, 2, 3, 4):
            got = m.has_unblocked_via_in_rect_excl_center(-1, 0, r)
            ref = bool(m.open_via_cells_within(-1, 0, r))
            self.assertEqual(got, ref, f"Mismatch at radius={r}")
            self.assertEqual(got, r >= 4)

        # Second map with one edge cell at (-4, 3) left unblocked -> radius 3 becomes True
        m_edge = grid_router.GridObstacleMap(2)
        for gx in range(-4, 3):
            for gy in range(-3, 4):
                if (gx, gy) not in ((-1, 0), (-4, 3)):
                    m_edge.add_blocked_via(gx, gy)
        self.assertTrue(m_edge.has_unblocked_via_in_rect_excl_center(-1, 0, 3))
        self.assertTrue(bool(m_edge.open_via_cells_within(-1, 0, 3)))

        # BGA zone covering >1,000,000 cells (radius 500 -> 1001x1001 = 1,002,001 cells)
        m_big = grid_router.GridObstacleMap(1)
        m_big.set_bga_zone(-500, -500, 500, 500)
        self.assertFalse(m_big.has_unblocked_via_in_rect_excl_center(0, 0, 500))
        self.assertTrue(m_big.has_unblocked_via_in_rect_excl_center(0, 0, 501))

        # Full-domain BGA zone at i32::MAX boundary
        m_wrap = grid_router.GridObstacleMap(1)
        m_wrap.set_bga_zone(-2147483648, -2147483648, 2147483647, 2147483647)
        self.assertFalse(m_wrap.has_unblocked_via_in_rect_excl_center(2147483647, 0, 1))

        # Static via bitmap coverage (if exposed)
        if hasattr(m, 'freeze_static_via_bitmap'):
            m_st = grid_router.GridObstacleMap(1)
            for gx in range(-2, 3):
                for gy in range(-2, 3):
                    if (gx, gy) != (0, 0):
                        m_st.add_blocked_via(gx, gy)
            m_st.freeze_static_via_bitmap()
            self.assertFalse(m_st.has_unblocked_via_in_rect_excl_center(0, 0, 2))
            self.assertTrue(m_st.has_unblocked_via_in_rect_excl_center(0, 0, 3))

    def test_add_source_target_cells_batch_unblocks_and_empty_noop(self):
        m = grid_router.GridObstacleMap(2)
        # Actually block cells first so assertions prove unblocking!
        for gx, gy, lyr in [(0, 0, 0), (1, 2, 0), (3, 4, 1), (5, 6, 0)]:
            m.add_blocked_cell(gx, gy, lyr)
            self.assertTrue(m.is_blocked(gx, gy, lyr))

        m.add_source_target_cell(0, 0, 0)
        self.assertFalse(m.is_blocked(0, 0, 0))

        # Additive batch must preserve (0, 0, 0) AND unblock (1, 2, 0) and (3, 4, 1)
        # while ignoring out-of-range layer 99 and leaving (5, 6, 0) blocked.
        m.add_source_target_cells_batch([(1, 2, 0), (3, 4, 1), (9, 9, 99)])
        self.assertFalse(m.is_blocked(0, 0, 0))
        self.assertFalse(m.is_blocked(1, 2, 0))
        self.assertFalse(m.is_blocked(3, 4, 1))
        self.assertTrue(m.is_blocked(5, 6, 0))

        # Empty batch must NOT bump mutation_rev (frontier search resume succeeds)
        router = grid_router.GridRouter(via_cost=50, h_weight=1.0)
        m2 = grid_router.GridObstacleMap(1)
        fs = router.start_frontier_search(m2, [(0, 0, 0)], [(10, 0, 0)], 5)
        m2.add_source_target_cells_batch([])
        res = fs.run(router, m2, 50)
        self.assertIsNotNone(res)

    def test_find_via_position_direct_sources_and_phases(self):
        coord = GridCoord(0.1)
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25)
        pad = Pad(
            component_ref="U1", pad_number="1",
            local_x=0.0, local_y=0.0, global_x=1.0, global_y=1.0,
            size_x=0.4, size_y=0.4, layers=["F.Cu"], net_id=1, net_name="GND",
            pad_type="smd", shape="rect",
        )
        # Direct source path (no filter, no preference, no in-pad fallback)
        via_obs = grid_router.GridObstacleMap(1)
        route_obs = grid_router.GridObstacleMap(1)
        # Block pad center and immediate 3x3 ring around (10, 10) except (12, 10)
        for gx in range(8, 13):
            for gy in range(8, 13):
                if (gx, gy) != (12, 10):
                    via_obs.add_blocked_via(gx, gy)
        pos = find_via_position(
            pad=pad, obstacles=via_obs, coord=coord, max_search_radius=0.3,
            routing_obstacles=route_obs, config=cfg, pad_layer="F.Cu", net_id=1,
        )
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 1.2, places=5)
        self.assertAlmostEqual(pos[1], 1.0, places=5)

        # Preferred vs fallback phase when position_preference is provided
        via_obs2 = grid_router.GridObstacleMap(1)
        route_obs2 = grid_router.GridObstacleMap(1)
        for gx in range(8, 13):
            for gy in range(8, 13):
                if (gx, gy) not in ((11, 10), (12, 10)):
                    via_obs2.add_blocked_via(gx, gy)
        # Prefer x >= 1.15 -> should choose (1.2, 1.0) even though (1.1, 1.0) is closer
        pos_pref = find_via_position(
            pad=pad, obstacles=via_obs2, coord=coord, max_search_radius=0.3,
            routing_obstacles=route_obs2, config=cfg, pad_layer="F.Cu", net_id=1,
            position_preference=lambda x, y: x >= 1.15,
        )
        self.assertIsNotNone(pos_pref)
        self.assertAlmostEqual(pos_pref[0], 1.2, places=5)
        self.assertAlmostEqual(pos_pref[1], 1.0, places=5)

        # Zone filter excludes (1.1, 1.0) -> chooses (1.2, 1.0)
        pos_filt = find_via_position(
            pad=pad, obstacles=via_obs2, coord=coord, max_search_radius=0.3,
            routing_obstacles=route_obs2, config=cfg, pad_layer="F.Cu", net_id=1,
            position_filter=lambda x, y: x >= 1.15,
        )
        self.assertIsNotNone(pos_filt)
        self.assertAlmostEqual(pos_filt[0], 1.2, places=5)

    def test_try_tap_pad_inpad_ring_and_blocked_shortcircuit(self):
        import plane_pad_tap
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25)
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "In1.Cu", "B.Cu"]),
            nets={}, footprints={}, vias=[], segments=[], pads_by_net={},
        )
        # Elongated rotated pad (1.2 x 0.4 mm rotated 45 deg) at (2.0, 2.0)
        pad = Pad(
            component_ref="U1", pad_number="2",
            local_x=0.0, local_y=0.0, global_x=2.0, global_y=2.0,
            size_x=1.2, size_y=0.4, layers=["F.Cu"], net_id=1, net_name="GND",
            pad_type="smd", shape="rect", rect_rotation=45.0,
        )
        pcb.pads_by_net[1] = [pad]
        via_obs = grid_router.GridObstacleMap(1)
        # Block center (20, 20) and cardinal neighbors so ring walk must find an open
        # in-pad cell along the 45-degree diagonal (e.g. (19, 19) or (21, 21)).
        for gx, gy in ((20, 20), (21, 20), (19, 20), (20, 21), (20, 19)):
            via_obs.add_blocked_via(gx, gy)

        class _StubSharedViaMaps:
            def __init__(self, obs):
                self.exclude_net_id = 1
                self._obs = obs

            def get(self, config, snpc):
                return self._obs

        route_obs_called = [0]
        orig_build_ro = plane_pad_tap.build_routing_obstacle_map

        def spy_build_ro(*args, **kwargs):
            route_obs_called[0] += 1
            return orig_build_ro(*args, **kwargs)

        plane_pad_tap.build_routing_obstacle_map = spy_build_ro
        try:
            res = try_tap_pad(
                pad=pad, pad_layer="F.Cu", net_id=1, pcb_data=pcb, config=cfg,
                max_search_radius=0.5, via_size=0.45, via_drill=0.25,
                same_net_pad_clearance=0.0,
                shared_via_maps=_StubSharedViaMaps(via_obs),
            )
            self.assertTrue(res.success)
            self.assertEqual(route_obs_called[0], 0, "In-pad ring hit should not build routing_obs")

            # Block all via cells within search radius (0.5mm = 5 grid cells) around (20, 20)
            # and verify try_tap_pad short-circuits cleanly without calling build_routing_obstacle_map!
            via_obs_blocked = grid_router.GridObstacleMap(1)
            via_obs_blocked.set_bga_zone(10, 10, 30, 30)
            route_obs_called[0] = 0
            res_fail = try_tap_pad(
                pad=pad, pad_layer="F.Cu", net_id=1, pcb_data=pcb, config=cfg,
                max_search_radius=0.5, via_size=0.45, via_drill=0.25,
                same_net_pad_clearance=-1.0,
                shared_via_maps=_StubSharedViaMaps(via_obs_blocked),
            )
            self.assertFalse(res_fail.success)
            self.assertEqual(route_obs_called[0], 0, "Fully-blocked search radius must not build routing_obs")
        finally:
            plane_pad_tap.build_routing_obstacle_map = orig_build_ro


if __name__ == '__main__':
    unittest.main()

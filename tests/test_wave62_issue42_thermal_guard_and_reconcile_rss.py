"""Wave 62 regression tests for GitHub Issue #42 & Codex audit witnesses."""
import gc
import os
import sys
import unittest
import weakref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in (os.path.join(ROOT, "py_router"), os.path.join(ROOT, "rust_router")):
    if d not in sys.path:
        sys.path.insert(0, d)

import numpy as np
import grid_router
import obstacle_map
import obstacle_costs
import routing_context
import route as route_mod
from kicad_parser import BoardInfo, PCBData, Pad, Zone, Net
from routing_config import GridRouteConfig
from routing_state import RoutingState
from plane_fragility import (
    compute_thermal_spoke_guard_rows,
    stamp_foreign_thermal_spoke_guards,
    register_plane_fragility,
)
from plane_region_connector import build_base_obstacles


def _make_4l_thermal_board():
    bi = BoardInfo(
        layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 30.0, 30.0),
    )
    z_gnd = Zone(
        net_id=1,
        net_name="GND",
        layer="In1.Cu",
        polygon=[(1.0, 1.0), (29.0, 1.0), (29.0, 29.0), (1.0, 29.0)],
        clearance=0.2,
        thermal_gap=0.5,
        thermal_bridge_width=0.5,
        connect_pads="thermal",
    )
    pad_gnd = Pad(
        component_ref="J1",
        pad_number="1",
        global_x=15.0,
        global_y=15.0,
        local_x=0.0,
        local_y=0.0,
        size_x=1.6,
        size_y=1.6,
        shape="circle",
        pad_type="thru_hole",
        drill=0.9,
        layers=["*.Cu", "*.Mask"],
        net_id=1,
        net_name="GND",
    )
    pcb = PCBData(
        board_info=bi,
        footprints={},
        nets={1: Net(1, "GND"), 2: Net(2, "SIG1")},
        segments=[],
        vias=[],
        pads_by_net={1: [pad_gnd]},
        zones=[z_gnd],
    )
    cfg = GridRouteConfig(
        grid_step=0.1,
        track_width=0.2,
        clearance=0.15,
        via_size=0.45,
        via_drill=0.25,
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
    )
    return pcb, cfg


class TestWave62Issue42ThermalGuardAndRss(unittest.TestCase):
    def test_signal_defaults_equal_mult_collar_isolation_and_middle_vertex_sig(self):
        old_peak = os.environ.pop("KICAD_THERMAL_SPOKE_GUARD_PEAK", None)
        old_en = os.environ.pop("KICAD_THERMAL_SPOKE_GUARD", None)
        try:
            pcb, cfg = _make_4l_thermal_board()
            rows_sig = compute_thermal_spoke_guard_rows(pcb, cfg, cost_mm=2.0)
            self.assertIn(1, rows_sig)
            arr_sig = rows_sig[1]
            self.assertLessEqual(int(arr_sig[:, 3].max()), cfg.cell_cost(2.0))
            self.assertGreaterEqual(int(arr_sig[:, 3].max()), int(cfg.cell_cost(2.0) * 0.8))

            obs_a = grid_router.GridObstacleMap(4)
            n_a = stamp_foreign_thermal_spoke_guards(
                obs_a, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                track_width=0.2, cost_mult=1.0, collar_extra=0.35,
            )
            obs_b = grid_router.GridObstacleMap(4)
            n_b = stamp_foreign_thermal_spoke_guards(
                obs_b, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                track_width=0.2, cost_mult=1.0, collar_extra=0.55,
            )
            self.assertGreater(n_b, n_a)
            obs_a2 = grid_router.GridObstacleMap(4)
            n_a2 = stamp_foreign_thermal_spoke_guards(
                obs_a2, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                track_width=0.2, cost_mult=1.0, collar_extra=0.35,
            )
            self.assertEqual(n_a2, n_a)

            # Middle-vertex polygon mutation invalidates _thermal_spoke_guard_cache
            pcb.zones[0].polygon = [(1.0, 1.0), (5.0, 1.0), (5.0, 29.0), (1.0, 29.0)]
            obs_empty = grid_router.GridObstacleMap(4)
            self.assertEqual(
                stamp_foreign_thermal_spoke_guards(
                    obs_empty, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                    track_width=0.2, cost_mult=1.0, collar_extra=0.35,
                ),
                0,
            )
            pcb.zones[0].polygon = [(1.0, 1.0), (29.0, 1.0), (29.0, 29.0), (1.0, 29.0)]
            obs_restored = grid_router.GridObstacleMap(4)
            self.assertEqual(
                stamp_foreign_thermal_spoke_guards(
                    obs_restored, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                    track_width=0.2, cost_mult=1.0, collar_extra=0.35,
                ),
                n_a,
            )
        finally:
            if old_peak is not None:
                os.environ["KICAD_THERMAL_SPOKE_GUARD_PEAK"] = old_peak
            if old_en is not None:
                os.environ["KICAD_THERMAL_SPOKE_GUARD"] = old_en

    def test_m1_m2_l1_l2_repair_bridge_override_compat_overflow_and_collar_validation(self):
        old_peak = os.environ.pop("KICAD_THERMAL_SPOKE_GUARD_PEAK", None)
        old_en = os.environ.pop("KICAD_THERMAL_SPOKE_GUARD", None)
        try:
            pcb, cfg = _make_4l_thermal_board()
            obs_def, _ = build_base_obstacles(
                {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], pcb, cfg,
                0.2, 0.15, guard_track_width=0.2,
            )
            c_def = obs_def.get_layer_proximity_cost(159, 150, 1)
            self.assertGreater(c_def, 80000)

            os.environ["KICAD_THERMAL_SPOKE_GUARD_PEAK"] = "1.0"
            obs_ov1, _ = build_base_obstacles(
                {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], pcb, cfg,
                0.2, 0.15, guard_track_width=0.2,
            )
            c_ov1 = obs_ov1.get_layer_proximity_cost(159, 150, 1)
            self.assertLess(c_ov1, c_def)
            self.assertGreater(c_ov1, 50000)

            os.environ["KICAD_THERMAL_SPOKE_GUARD_PEAK"] = "200000"
            rows_huge = compute_thermal_spoke_guard_rows(pcb, cfg, cost_mm=2.0)
            self.assertIn(1, rows_huge)
            self.assertEqual(int(rows_huge[1][:, 3].max()), 2147483647)

            os.environ.pop("KICAD_THERMAL_SPOKE_GUARD_PEAK", None)
            rows_ref = compute_thermal_spoke_guard_rows(pcb, cfg, cost_mm=2.0, collar_extra=0.35)
            for bad in (float("nan"), float("-inf"), float("inf"), "bad", {}):
                rows_bad = compute_thermal_spoke_guard_rows(pcb, cfg, cost_mm=2.0, collar_extra=bad)
                self.assertEqual(len(rows_bad[1]), len(rows_ref[1]))
        finally:
            if old_peak is not None:
                os.environ["KICAD_THERMAL_SPOKE_GUARD_PEAK"] = old_peak
            else:
                os.environ.pop("KICAD_THERMAL_SPOKE_GUARD_PEAK", None)
            if old_en is not None:
                os.environ["KICAD_THERMAL_SPOKE_GUARD"] = old_en

    def test_h1_h2_l3_release_cli_reconcile_caches_frees_maps_and_fragility(self):
        pcb, cfg = _make_4l_thermal_board()
        obs_base = grid_router.GridObstacleMap(4)
        obs_work = grid_router.GridObstacleMap(4)
        state = RoutingState(pcb_data=pcb, config=cfg)
        state.base_obstacles = obs_base
        state.working_obstacles = obs_work
        tpc = {}
        state.track_proximity_cache = tpc
        register_plane_fragility(pcb, cfg, tpc, dynamic=True)
        ff = getattr(cfg, "_fragility_field", None)
        self.assertIsNotNone(ff)
        w_ff = weakref.ref(ff)
        routing_context._DERIVED_SOURCES[("w62_test",)] = (tpc, {})
        obstacle_costs._MERGE_MEMO[("w62_test",)] = (0, np.zeros(1), {}, [], None)
        obstacle_map._BASE_MAP_TEMPLATE_CACHE[("w62_test",)] = (obs_base,)
        pcb._tap_map_cache = {"k": obs_work}

        del obs_base, obs_work, ff, tpc
        route_mod._release_cli_reconcile_caches(state=state, config=cfg, pcb_data=pcb)
        gc.collect()

        self.assertIsNone(state.base_obstacles)
        self.assertIsNone(state.working_obstacles)
        self.assertEqual(state.track_proximity_cache, {})
        self.assertIsNone(cfg._fragility_field)
        self.assertIsNone(w_ff())
        self.assertNotIn("_tap_map_cache", pcb.__dict__)
        self.assertEqual(len(obstacle_map._BASE_MAP_TEMPLATE_CACHE), 0)
        self.assertEqual(len(obstacle_costs._MERGE_MEMO), 0)
        self.assertEqual(len(routing_context._DERIVED_SOURCES), 0)

    def test_l4_l6_pad_cells_cache_byte_cap_and_oversized_non_eviction(self):
        old_cap = obstacle_map._PAD_CELLS_CACHE_BYTE_CAP
        obstacle_map._PAD_CELLS_CACHE.clear()
        obstacle_map._PAD_CELLS_CACHE_BYTES = 0
        try:
            small = obstacle_map._pad_blocked_cells_cached(
                0, 0, 0.2, 0.2, 0.15, 0.1, 0.0, 0.05, 0.0, 0.0, 0.0
            )
            small_nb = int(small.nbytes)
            obstacle_map._PAD_CELLS_CACHE.clear()
            obstacle_map._PAD_CELLS_CACHE_BYTES = 0
            obstacle_map._PAD_CELLS_CACHE_BYTE_CAP = small_nb + 64

            obstacle_map._pad_blocked_cells_cached(
                0, 0, 0.2, 0.2, 0.15, 0.1, 0.0, 0.05, 0.0, 0.0, 0.0
            )
            self.assertEqual(len(obstacle_map._PAD_CELLS_CACHE), 1)
            self.assertEqual(obstacle_map._PAD_CELLS_CACHE_BYTES, small_nb)

            big = obstacle_map._pad_blocked_cells_cached(
                100, 100, 2.0, 2.0, 1.0, 0.1, 0.0, 0.05, 0.0, 0.0, 0.0
            )
            self.assertGreater(int(big.nbytes), obstacle_map._PAD_CELLS_CACHE_BYTE_CAP)
            self.assertEqual(len(obstacle_map._PAD_CELLS_CACHE), 1)
            self.assertEqual(obstacle_map._PAD_CELLS_CACHE_BYTES, small_nb)

            for gx in range(1, 10):
                obstacle_map._pad_blocked_cells_cached(
                    gx * 10, 0, 0.2, 0.2, 0.15, 0.1, 0.0, 0.05, 0.0, 0.0, 0.0
                )
            actual = sum(int(v.nbytes) for v in obstacle_map._PAD_CELLS_CACHE.values())
            self.assertEqual(obstacle_map._PAD_CELLS_CACHE_BYTES, actual)
            self.assertLessEqual(actual, obstacle_map._PAD_CELLS_CACHE_BYTE_CAP)
        finally:
            obstacle_map._PAD_CELLS_CACHE_BYTE_CAP = old_cap
            obstacle_map._PAD_CELLS_CACHE.clear()
            obstacle_map._PAD_CELLS_CACHE_BYTES = 0

    def test_m3_l7_large_board_template_cap_on_hit_and_inverted_bounds(self):
        obstacle_map._BASE_MAP_TEMPLATE_CACHE.clear()
        obstacle_map._BASE_MAP_CHEAP_SEEN.clear()
        try:
            bi_large = BoardInfo(
                layers={0: "F.Cu", 31: "B.Cu"},
                copper_layers=["F.Cu", "B.Cu"],
                board_bounds=(205.0, 105.0, 0.0, 0.0),
            )
            nets_l = {i: Net(i, f"N{i}") for i in range(1, 15)}
            pads_l = {
                i: [Pad(
                    component_ref="U1", pad_number=str(i), global_x=10.0 + i * 2.0, global_y=10.0,
                    local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
                    pad_type="smd", layers=["F.Cu"], net_id=i, net_name=f"N{i}",
                )]
                for i in range(2, 15)
            }
            pcb_large = PCBData(
                board_info=bi_large, footprints={}, nets=nets_l,
                segments=[], vias=[], pads_by_net=pads_l, zones=[],
            )
            cfg = GridRouteConfig(
                grid_step=0.1, track_width=0.2, clearance=0.15,
                via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
            )
            obstacle_map.build_base_obstacle_map(pcb_large, cfg, [1])
            obstacle_map.build_base_obstacle_map(pcb_large, cfg, [1])
            self.assertEqual(len(obstacle_map._BASE_MAP_TEMPLATE_CACHE), 1)
            for i in range(5):
                obstacle_map._BASE_MAP_TEMPLATE_CACHE[("dummy_small", i)] = (None, None, {}, {}, {}, set(), None, None)
            self.assertEqual(len(obstacle_map._BASE_MAP_TEMPLATE_CACHE), 6)
            obstacle_map.build_base_obstacle_map(pcb_large, cfg, [1])
            self.assertLessEqual(len(obstacle_map._BASE_MAP_TEMPLATE_CACHE), 4)
        finally:
            obstacle_map._BASE_MAP_TEMPLATE_CACHE.clear()


if __name__ == "__main__":
    unittest.main()

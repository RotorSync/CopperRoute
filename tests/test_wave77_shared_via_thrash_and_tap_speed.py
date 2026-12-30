"""Wave 77 regression & parity tests for SharedViaMaps anti-thrash / >8M-cell guard
and Rust batch zone_filter in find_via_position / try_tap_pad."""

import os
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rust_router"))

import plane_pad_tap
from check_connected import point_in_polygon
from kicad_parser import BoardInfo, Net, Pad, PCBData, Segment, Via, Zone
from route_planes import find_via_position
from routing_config import GridCoord, GridRouteConfig


class TestWave77SharedViaThrashAndTapSpeed(unittest.TestCase):
    def test_shared_via_maps_skips_gt8m_fine_grid(self):
        """Wave 77: >8M-cell ultra-fine grids (e.g. 0.05mm on 250x175mm = 17.5M)
        skip whole-board builds so callers use cheap per-pad local windows."""
        big_pcb = types.SimpleNamespace(
            board_info=types.SimpleNamespace(board_bounds=(0.0, 0.0, 250.0, 175.0)),
            segments=[],
            vias=[],
        )
        sm = plane_pad_tap.SharedViaMaps(big_pcb, 1)
        cfg_fine = GridRouteConfig(grid_step=0.05, clearance=0.15)
        cfg_coarse = GridRouteConfig(grid_step=0.10, clearance=0.20)
        self.assertGreater(sm._board_grid_cells(cfg_fine), sm._MAX_WHOLE_BOARD_CELLS)
        self.assertLessEqual(sm._board_grid_cells(cfg_coarse), sm._MAX_WHOLE_BOARD_CELLS)

        builds = []
        with mock.patch.object(plane_pad_tap, "build_via_obstacle_map",
                               side_effect=lambda *a, **k: (builds.append(a[1].grid_step), object())[1]):
            for _ in range(10):
                self.assertIsNone(sm.get(cfg_fine, -1.0))
            self.assertEqual(builds, [])
            for _ in range(4):
                got = sm.get(cfg_coarse, -1.0)
            self.assertIsNotNone(got)
            self.assertEqual(builds, [0.10])

    def test_shared_via_maps_lfu_anti_thrash(self):
        """Wave 77: cycling 5 rungs on a 2-slot cap (eff_max=2) must NOT Belady-thrash."""
        big_pcb = types.SimpleNamespace(
            board_info=types.SimpleNamespace(board_bounds=(0.0, 0.0, 250.0, 175.0)),
            segments=[],
            vias=[],
        )
        sm = plane_pad_tap.SharedViaMaps(big_pcb, 1)
        cfgs = [GridRouteConfig(grid_step=0.10, clearance=c) for c in (0.20, 0.18, 0.16, 0.14, 0.127)]
        builds = []
        with mock.patch.object(plane_pad_tap, "build_via_obstacle_map",
                               side_effect=lambda *a, **k: (builds.append(a[1].clearance), object())[1]):
            for _pad in range(20):
                for cfg in cfgs:
                    sm.get(cfg, -1.0)
        # Only the first two rungs that crossed _REUSE_THRESHOLD should build & stay pinned
        self.assertEqual(len(builds), 2, f"Expected 2 whole-board builds (zero thrash), got {len(builds)}: {builds}")
        self.assertEqual(len(sm._maps), 2)

        # A genuinely hotter newcomer (> coldest resident) CAN still take over
        hot_cfg = GridRouteConfig(grid_step=0.10, clearance=0.15)
        with mock.patch.object(plane_pad_tap, "build_via_obstacle_map",
                               side_effect=lambda *a, **k: (builds.append(a[1].clearance), object())[1]):
            got_hot = None
            for _ in range(30):
                got_hot = sm.get(hot_cfg, -1.0)
        self.assertIsNotNone(got_hot)
        self.assertEqual(len(builds), 3)
        self.assertEqual(len(sm._maps), 2)

    def test_zone_filter_batch_and_find_via_position_bit_exact(self):
        """Wave 77: Rust _batch_mask + indexed zone_filter match plain point_in_polygon
        bit-for-bit across concave multi-polygon zones and find_via_position paths."""
        import grid_router as gr

        # Concave U-shaped polygon + second island polygon
        poly_u = [
            (0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (7.0, 10.0),
            (7.0, 3.0), (3.0, 3.0), (3.0, 10.0), (0.0, 10.0),
        ]
        poly_2 = [(12.0, 2.0), (16.0, 2.0), (16.0, 8.0), (12.0, 8.0)]
        polys = [poly_u, poly_2]

        # Test scalar + batch parity across dense grid including vertices & horizontal edges
        xs = np.linspace(-1.0, 17.0, 73, dtype=np.float64)
        ys = np.linspace(-1.0, 11.0, 49, dtype=np.float64)
        gx_m, gy_m = np.meshgrid(xs, ys)
        fx = gx_m.ravel()
        fy = gy_m.ravel()
        expected = np.array(
            [any(point_in_polygon(float(x), float(y), p) for p in polys) for x, y in zip(fx, fy)],
            dtype=bool,
        )

        # Build the exact zone_filter closure via a minimal PCBData + try_tap_pad or direct check
        bi = BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 20.0, 12.0),
            board_outline=[(0.0, 0.0), (20.0, 0.0), (20.0, 12.0), (0.0, 12.0)],
        )
        pad = Pad(
            component_ref="U1", pad_number="1", local_x=0, local_y=0,
            global_x=5.0, global_y=6.0, size_x=0.6, size_y=0.6,
            shape="rect", pad_type="smd", layers=["F.Cu"],
            net_id=1, net_name="GND", drill=0.0,
        )
        coord = GridCoord(0.1)
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2, via_size=0.45, via_drill=0.25,
                              layers=["F.Cu", "In1.Cu", "B.Cu"])
        via_obs = gr.GridObstacleMap(1)
        rt_obs = gr.GridObstacleMap(1)
        # Block pad center so spiral search runs
        pgx, pgy = coord.to_grid(pad.global_x, pad.global_y)
        for dx in range(-4, 5):
            for dy in range(-4, 5):
                via_obs.add_blocked_via(pgx + dx, pgy + dy)

        def plain_filter(x, y):
            return any(point_in_polygon(x, y, p) for p in polys)

        # Build batch-enabled filter mirroring plane_pad_tap.py
        nps = [np.ascontiguousarray(p, dtype=np.float64) for p in polys]

        def batch_filter(x, y):
            return plain_filter(x, y)

        def _bm(xarr, yarr):
            m = gr.points_in_polygon_mask_rs(xarr, yarr, nps[0])
            for pa in nps[1:]:
                if m.all():
                    break
                m |= gr.points_in_polygon_mask_rs(xarr, yarr, pa)
            return m

        batch_filter._batch_mask = _bm
        np.testing.assert_array_equal(_bm(fx, fy), expected)

        # Compare find_via_position across: (a) direct_source_cells, (b) via_bin > 0, (c) preference
        for radius, pref in [
            (3.0, None),                         # unbinned direct path
            (4.0, None),                         # binned path (>4000 raw open cells)
            (3.0, lambda x, y: x > 6.0),         # preference path
        ]:
            p_plain = find_via_position(
                pad, via_obs, coord, radius, routing_obstacles=rt_obs,
                config=cfg, pad_layer="F.Cu", net_id=1,
                position_filter=plain_filter, position_preference=pref,
            )
            p_batch = find_via_position(
                pad, via_obs, coord, radius, routing_obstacles=rt_obs,
                config=cfg, pad_layer="F.Cu", net_id=1,
                position_filter=batch_filter, position_preference=pref,
            )
            self.assertEqual(p_batch, p_plain, f"Mismatch for radius={radius} pref={pref is not None}")
            self.assertIsNotNone(p_batch)
            self.assertTrue(plain_filter(*p_batch))



class TestWave77CodexWitnesses(unittest.TestCase):
    """Witness tests for Wave 77 Codex audit findings (H1, H2, M3, M4, M6, L1, L4)."""

    def test_h1_zone_outside_first_64_open_cells_no_nameerror(self):
        """Codex H1: try_tap_pad early check with >64 open cells and zone outside
        the first 64 must not raise NameError on np."""
        bi = BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 40.0, 40.0),
            board_outline=[(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
        )
        pad = Pad(
            component_ref="U1", pad_number="1", local_x=0, local_y=0,
            global_x=10.0, global_y=10.0, size_x=0.5, size_y=0.5,
            shape="rect", pad_type="smd", layers=["F.Cu"],
            net_id=1, net_name="GND", drill=0.0,
        )
        # Zone is 1.5mm away so the first 64 nearest cells around (10, 10) are OUTSIDE it
        zone = Zone(
            net_id=1, net_name="GND", layer="In1.Cu",
            polygon=[(11.5, 9.0), (14.0, 9.0), (14.0, 11.0), (11.5, 11.0)],
            clearance=0.2, min_thickness=0.2,
        )
        pcb = PCBData(
            board_info=bi, footprints={}, nets={1: Net(1, "GND")},
            pads_by_net={1: [pad]}, segments=[], vias=[], zones=[zone],
        )
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2,
                              via_size=0.45, via_drill=0.25, layers=["F.Cu", "In1.Cu", "B.Cu"])
        res = plane_pad_tap.try_tap_pad(pad, "F.Cu", 1, pcb, cfg, max_search_radius=2.5,
                                        via_size=0.45, via_drill=0.25)
        self.assertTrue(res.success)
        self.assertIsNotNone(res.via)

    def test_h2_hv_8mm_clearance_local_fallback_blocks_correctly(self):
        """Codex H2: on a 250x175mm board at 0.05mm grid (>8M cells, local fallback),
        a foreign via 6mm away with 8mm net clearance MUST still block the pad center."""
        bi = BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 250.0, 175.0),
            board_outline=[(0.0, 0.0), (250.0, 0.0), (250.0, 175.0), (0.0, 175.0)],
        )
        pad = Pad(
            component_ref="U1", pad_number="1", local_x=0, local_y=0,
            global_x=50.0, global_y=50.0, size_x=1.0, size_y=1.0,
            shape="rect", pad_type="smd", layers=["F.Cu"],
            net_id=1, net_name="GND", drill=0.0,
        )
        hv_via = Via(56.0, 50.0, 0.5, 0.25, ["F.Cu", "B.Cu"], 2)
        zone = Zone(
            net_id=1, net_name="GND", layer="In1.Cu",
            polygon=[(2.0, 2.0), (248.0, 2.0), (248.0, 173.0), (2.0, 173.0)],
            clearance=0.2, min_thickness=0.2,
        )
        pcb = PCBData(
            board_info=bi, footprints={}, nets={1: Net(1, "GND"), 2: Net(2, "HV")},
            pads_by_net={1: [pad]}, segments=[], vias=[hv_via], zones=[zone],
        )
        cfg = GridRouteConfig(
            grid_step=0.05, track_width=0.2, clearance=0.2,
            via_size=0.45, via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "B.Cu"],
            net_clearances={2: 8.0},
        )
        sm = plane_pad_tap.SharedViaMaps(pcb, 1)
        for _ in range(4):
            res = plane_pad_tap.try_tap_pad(
                pad, "F.Cu", 1, pcb, cfg, max_search_radius=0.25,
                via_size=0.45, via_drill=0.25, shared_via_maps=sm,
            )
            self.assertFalse(res.success, "Foreign via 6mm away with 8mm HV clearance must block!")

    def test_m3_m4_zone_filter_exact_parity_max_x_ulp_and_nan(self):
        """Codex M3 & M4: exact parity on 19*0.025 ULP boundary & NaN polygon vertex."""
        import grid_router as gr
        # M3 witness: polygon max_x = 0.475, query x = 19 * 0.025 = 0.47500000000000003
        poly_m3 = [(0.475, 0.0), (0.1, 0.1), (0.0, 0.0)]
        qx, qy = 19 * 0.025, 0.0
        ref_m3 = point_in_polygon(qx, qy, poly_m3)
        bi = BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
            board_bounds=(-5.0, -5.0, 5.0, 5.0),
            board_outline=[(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)],
        )
        # Capture zone_filter by mocking find_via_position
        captured = {}
        def _cap(*a, **kw):
            captured["pf"] = kw.get("position_filter")
            return None
        pad = Pad(
            component_ref="U1", pad_number="1", local_x=0, local_y=0,
            global_x=0.2, global_y=0.6, size_x=0.1, size_y=0.1,
            shape="rect", pad_type="smd", layers=["F.Cu"],
            net_id=1, net_name="GND", drill=0.0,
        )
        pcb = PCBData(
            board_info=bi, footprints={}, nets={1: Net(1, "GND")},
            pads_by_net={1: [pad]}, segments=[], vias=[Via(0.2, 0.6, 0.2, 0.1, ["F.Cu", "B.Cu"], 2)],
            zones=[Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=poly_m3, clearance=0.1, min_thickness=0.1)],
        )
        cfg = GridRouteConfig(grid_step=0.025, track_width=0.1, clearance=0.1,
                              via_size=0.3, via_drill=0.15, layers=["F.Cu", "In1.Cu", "B.Cu"])
        with mock.patch("route_planes.find_via_position", side_effect=_cap):
            plane_pad_tap.try_tap_pad(pad, "F.Cu", 1, pcb, cfg, max_search_radius=1.0,
                                      via_size=0.3, via_drill=0.15)
        pf = captured["pf"]
        self.assertIsNotNone(pf)
        self.assertEqual(pf(qx, qy), ref_m3)
        bm = getattr(pf, "_batch_mask", None)
        self.assertIsNotNone(bm)
        got_m3 = bool(bm(np.array([qx], dtype=np.float64), np.array([qy], dtype=np.float64))[0])
        self.assertEqual(got_m3, ref_m3)

        # M4 witness: NaN vertex in polygon falls back cleanly to exact point_in_polygon
        poly_nan = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (float("nan"), 1.0)]
        pcb_nan = PCBData(
            board_info=bi, footprints={}, nets={1: Net(1, "GND")},
            pads_by_net={1: [pad]}, segments=[], vias=[Via(0.2, 0.6, 0.2, 0.1, ["F.Cu", "B.Cu"], 2)],
            zones=[Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=poly_nan, clearance=0.1, min_thickness=0.1)],
        )
        captured.clear()
        with mock.patch("route_planes.find_via_position", side_effect=_cap):
            plane_pad_tap.try_tap_pad(pad, "F.Cu", 1, pcb_nan, cfg, max_search_radius=1.0,
                                      via_size=0.3, via_drill=0.15)
        pf_nan = captured["pf"]
        self.assertEqual(pf_nan(-1.0, 0.5), point_in_polygon(-1.0, 0.5, poly_nan))
        self.assertIsNone(getattr(pf_nan, "_batch_mask", None))

    def test_m6_and_l1_shared_via_maps_key_snpc_and_invalidation_clamp(self):
        """Codex M6 & L1: negative snpc resolves config.same_net_pad_clearance in key,
        and un-notified copper change clamps historical LFU counts."""
        pcb = types.SimpleNamespace(
            board_info=types.SimpleNamespace(board_bounds=(0.0, 0.0, 250.0, 175.0)),
            segments=[],
            vias=[],
        )
        c1 = GridRouteConfig(grid_step=0.1, same_net_pad_clearance=-1.0)
        c2 = GridRouteConfig(grid_step=0.1, same_net_pad_clearance=0.1)
        c0 = GridRouteConfig(grid_step=0.1, same_net_pad_clearance=0.0)
        self.assertNotEqual(plane_pad_tap.SharedViaMaps._key(c1, -1.0),
                            plane_pad_tap.SharedViaMaps._key(c2, -1.0))
        self.assertNotEqual(plane_pad_tap.SharedViaMaps._key(c2, 0.0),
                            plane_pad_tap.SharedViaMaps._key(c2, -1.0))
        self.assertEqual(plane_pad_tap.SharedViaMaps._key(c0, -1.0),
                         plane_pad_tap.SharedViaMaps._key(c2, 0.0))

        # L1: after un-notified copper mutation, historical count 50 is clamped to 3
        sm = plane_pad_tap.SharedViaMaps(pcb, 1)
        k_old = sm._key(c1, -1.0)
        sm._use_counts[k_old] = 50
        pcb.segments.append(object())
        sm.get(c2, -1.0)
        self.assertEqual(sm._use_counts[k_old], sm._REUSE_THRESHOLD)

    def test_l4_find_via_position_rejects_bad_batch_mask_dtype(self):
        """Codex L4: non-bool batch mask (e.g. uint8) or raising batch mask falls back to scalar."""
        import grid_router as gr
        pad = Pad(
            component_ref="U1", pad_number="1", local_x=0, local_y=0,
            global_x=5.0, global_y=5.0, size_x=0.5, size_y=0.5,
            shape="rect", pad_type="smd", layers=["F.Cu"],
            net_id=1, net_name="GND", drill=0.0,
        )
        coord = GridCoord(0.1)
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2,
                              via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"])
        via_obs = gr.GridObstacleMap(1)
        rt_obs = gr.GridObstacleMap(1)
        pgx, pgy = coord.to_grid(5.0, 5.0)
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                via_obs.add_blocked_via(pgx + dx, pgy + dy)

        def scalar_only(x, y):
            return x > 6.0

        def bad_uint8(x, y):
            return scalar_only(x, y)
        bad_uint8._batch_mask = lambda xs, ys: np.zeros(len(xs), dtype=np.uint8)

        def bad_raises(x, y):
            return scalar_only(x, y)
        def _boom(xs, ys):
            raise RuntimeError("boom")
        bad_raises._batch_mask = _boom

        ref = find_via_position(pad, via_obs, coord, 2.0, routing_obstacles=rt_obs,
                                config=cfg, pad_layer="F.Cu", net_id=1, position_filter=scalar_only)
        self.assertEqual(
            find_via_position(pad, via_obs, coord, 2.0, routing_obstacles=rt_obs,
                              config=cfg, pad_layer="F.Cu", net_id=1, position_filter=bad_uint8),
            ref,
        )
        self.assertEqual(
            find_via_position(pad, via_obs, coord, 2.0, routing_obstacles=rt_obs,
                              config=cfg, pad_layer="F.Cu", net_id=1, position_filter=bad_raises),
            ref,
        )


if __name__ == "__main__":
    unittest.main()

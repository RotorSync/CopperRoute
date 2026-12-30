"""Wave 61 regression tests: Rust multi-box heuristic, single-layer route_path_only
fast loop, Rust pad_blocked_offsets_rs / pad_blocked_spans_rel_rs parity,
make_local_window _pob_pad_geom_cache sharing, and StrictRemovalModel.__init__."""
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in (os.path.join(ROOT, "py_router"), os.path.join(ROOT, "rust_router")):
    if d not in sys.path:
        sys.path.insert(0, d)

import numpy as np
import grid_router
import routing_utils
import obstacle_map
from kicad_parser import PCBData, BoardInfo, Pad, Segment, Via
from routing_config import GridRouteConfig
from plane_pad_tap import make_local_window
from plane_obstacle_builder import build_via_obstacle_map, build_routing_obstacle_map
from pcb_modification import StrictRemovalModel


def _numpy_pad_blocked_offsets_ref(
    half_width, half_height, margin, grid_step,
    corner_radius=0.0, corner_buffer=None,
    off_x=0.0, off_y=0.0, rotation_deg=0.0,
):
    if corner_buffer is None:
        corner_buffer = grid_step / 2
    off_x = round(off_x, 9)
    off_y = round(off_y, 9)
    rotated = abs(rotation_deg) > 1e-9 and abs(abs(rotation_deg) - 180.0) > 1e-9
    if rotated:
        rrad = math.radians(rotation_deg)
        rc, rs = math.cos(rrad), math.sin(rrad)
        gext_x = abs(half_width * rc) + abs(half_height * rs)
        gext_y = abs(half_width * rs) + abs(half_height * rc)
    else:
        rc, rs = 1.0, 0.0
        gext_x, gext_y = half_width, half_height
    expand_x = int(math.ceil((gext_x + margin + corner_buffer) / grid_step)) + 1
    expand_y = int(math.ceil((gext_y + margin + corner_buffer) / grid_step)) + 1
    margin_sq = margin * margin
    buffered_margin_sq = (margin + corner_buffer) * (margin + corner_buffer)
    corner_threshold = grid_step / 2 if corner_radius == 0 else 0
    inner_half_w = half_width - corner_radius - corner_threshold
    inner_half_h = half_height - corner_radius - corner_threshold
    ex = np.arange(-expand_x, expand_x + 1, dtype=np.int64)
    ey = np.arange(-expand_y, expand_y + 1, dtype=np.int64)
    exg, eyg = np.meshgrid(ex, ey, indexing="ij")
    cell_x = exg.astype(np.float64) * grid_step - off_x
    cell_y = eyg.astype(np.float64) * grid_step - off_y
    if rotated:
        lx = cell_x * rc + cell_y * rs
        ly = -cell_x * rs + cell_y * rc
        cell_x, cell_y = lx, ly
    abs_x = np.abs(cell_x)
    abs_y = np.abs(cell_y)
    in_corner = (abs_x > inner_half_w) & (abs_y > inner_half_h)
    eff_msq = np.where(in_corner, buffered_margin_sq, margin_sq)
    if corner_radius > 0:
        cr_w = half_width - corner_radius
        cr_h = half_height - corner_radius
        creg = (abs_x > cr_w) & (abs_y > cr_h)
        dxc = abs_x - cr_w
        dyc = abs_y - cr_h
        dist = np.sqrt(dxc * dxc + dyc * dyc) - corner_radius
        cdsq = np.where(dist > 0, dist * dist, 0.0)
    else:
        creg = np.zeros_like(abs_x, dtype=bool)
        cdsq = np.zeros_like(abs_x)
    cx = np.maximum(-half_width, np.minimum(cell_x, half_width))
    cy = np.maximum(-half_height, np.minimum(cell_y, half_height))
    rdsq = (cell_x - cx) ** 2 + (cell_y - cy) ** 2
    dsq = np.where(creg, cdsq, rdsq)
    mask = dsq < eff_msq
    offs = np.empty((int(mask.sum()), 2), dtype=np.int32)
    offs[:, 0] = exg[mask].astype(np.int32)
    offs[:, 1] = eyg[mask].astype(np.int32)
    return offs


class TestWave61PadKernels(unittest.TestCase):
    def test_pad_blocked_offsets_and_spans_bit_exact(self):
        cases = [
            # (hw, hh, margin, gs, cr, cb, ox, oy, rot)
            (0.4, 0.25, 0.35, 0.1, 0.0, None, 0.0, 0.0, 0.0),
            (0.4, 0.25, 0.35, 0.1, 0.1, 0.05, 0.037, -0.041, 0.0),
            (0.6, 0.3, 0.42, 0.05, 0.15, None, -0.0123456789123, 0.024999999999, 0.0),
            (0.5, 0.5, 0.3, 0.1, 0.5, 0.05, 0.02, -0.03, 0.0),  # circle
            (0.8, 0.3, 0.28, 0.1, 0.3, 0.05, 0.01, 0.04, 45.0),  # rotated oval
            (0.7, 0.25, 0.33, 0.1, 0.0, 0.05, -0.03, 0.02, 15.0),  # rotated rect
            (0.7, 0.25, 0.33, 0.1, 0.1, None, 0.04, -0.04, -37.5),  # rotated roundrect
            (0.3, 0.9, 0.25, 0.1, 0.0, 0.05, 0.0, 0.0, 90.0),
            (0.3, 0.9, 0.25, 0.1, 0.0, 0.05, 0.0, 0.0, 180.0),
            (0.3, 0.9, 0.25, 0.1, 0.0, 0.05, 0.0, 0.0, 135.0),
            (0.2, 0.2, -0.05, 0.1, 0.0, 0.05, 0.0, 0.0, 0.0),  # negative margin edge case
        ]
        routing_utils._PAD_OFFSETS_CACHE.clear()
        routing_utils._PAD_OFFSETS_ROWS = 0
        obstacle_map._PAD_SPANS_CACHE.clear()
        for hw, hh, m, gs, cr, cb, ox, oy, rot in cases:
            ref = _numpy_pad_blocked_offsets_ref(hw, hh, m, gs, cr, cb, ox, oy, rot)
            got = routing_utils.pad_blocked_cells_array(
                10, -7, hw, hh, m, gs, cr, cb, ox, oy, rotation_deg=rot
            )
            np.testing.assert_array_equal(
                got, ref + np.array([[10, -7]], dtype=np.int32),
                err_msg=f"pad_blocked_cells_array mismatch for {(hw, hh, m, gs, cr, cb, ox, oy, rot)}",
            )
            sp_got = obstacle_map._pad_blocked_spans_rel_cached(
                hw, hh, m, gs, cr, cb, ox, oy, rot
            )
            sp_ref = grid_router.points_to_vertical_spans(ref)
            np.testing.assert_array_equal(
                sp_got, sp_ref,
                err_msg=f"_pad_blocked_spans_rel_cached mismatch for {(hw, hh, m, gs, cr, cb, ox, oy, rot)}",
            )
            # Re-check 1e-15 noise shares the same span cache entry
            sp_noisy = obstacle_map._pad_blocked_spans_rel_cached(
                hw, hh, m, gs, cr, cb, ox + 1e-15, oy - 1e-15, rot
            )
            self.assertIs(sp_got, sp_noisy)

    def test_pad_blocked_rust_guards_return_none(self):
        # Non-finite or negative/huge expand returns None cleanly so Python fallback handles it
        self.assertIsNone(
            grid_router.pad_blocked_offsets_rs(
                0.5, 0.5, 0.2, 0.0, 0.0, 0.05, 0.0, 0.0, False, 1.0, 0.0, 5, 5
            )
        )
        self.assertIsNone(
            grid_router.pad_blocked_spans_rel_rs(
                0.5, 0.5, float("nan"), 0.1, 0.0, 0.05, 0.0, 0.0, False, 1.0, 0.0, 5, 5
            )
        )
        self.assertIsNone(
            grid_router.pad_blocked_offsets_rs(
                0.5, 0.5, 0.2, 0.1, 0.0, 0.05, 0.0, 0.0, False, 1.0, 0.0, -1, 5
            )
        )
        self.assertIsNone(
            grid_router.pad_blocked_spans_rel_rs(
                0.5, 0.5, 0.2, 0.1, 0.0, 0.05, 0.0, 0.0, False, 1.0, 0.0, 200_000, 5
            )
        )


class TestWave61SingleLayerRoutePathOnlyParity(unittest.TestCase):
    def _build_maze_obs(self, num_layers):
        obs = grid_router.GridObstacleMap(num_layers)
        # Wall crossing tile boundary x=63/64 with a narrow gap at y=66
        for y in range(40, 90):
            if y not in (65, 66, 67):
                obs.add_blocked_cell(63, y, 0)
                obs.add_blocked_cell(64, y, 0)
        # Negative coordinate obstacle
        for y in range(-10, 10):
            if y != 0:
                obs.add_blocked_cell(-1, y, 0)
        # Source/target exemption cell
        obs.add_blocked_cell(50, 60, 0)
        obs.add_source_target_cell(50, 60, 0)
        return obs

    def _run_pair(self, sources, targets, max_iters, obs_builder=None):
        obs_fast = obs_builder(1) if obs_builder else self._build_maze_obs(1)
        obs_ref = obs_builder(2) if obs_builder else self._build_maze_obs(2)
        # 1-layer map triggers try_run_plain_single_layer_only; 2-layer map with
        # layer 1 forbidden via huge via_cost... wait: layer_forbidden makes via_destinations empty too!
        # Instead, force general loop on obs_ref by setting track_margin=0.0 vs track_margin=1e-9? No,
        # track_margin > 0 changes cell checks! Force general loop cleanly via collinear_vias=True
        # (which has ZERO effect when no vias are taken on a single-layer map!).
        r_fast = grid_router.GridRouter(10000, 1.25, 600, 0)
        r_ref = grid_router.GridRouter(10000, 1.25, 600, 0)
        # Verify both with collinear_vias=False (fast path) vs collinear_vias=True (general step loop)
        p_fast, it_fast = r_fast.route_path_only(
            obs_fast, sources, targets, max_iters, collinear_vias=False
        )
        ex_fast = r_fast.last_search_exhausted()
        p_ref, it_ref = r_ref.route_path_only(
            obs_fast, sources, targets, max_iters, collinear_vias=True
        )
        ex_ref = r_ref.last_search_exhausted()
        self.assertEqual(p_fast, p_ref)
        self.assertEqual(it_fast, it_ref)
        self.assertEqual(ex_fast, ex_ref)
        return p_fast, it_fast, ex_fast

    def test_single_and_multibox_across_tile_border(self):
        # Single target across x=63/64 tile border starting on blocked source_target_cell
        p, it, ex = self._run_pair([(50, 60, 0)], [(75, 62, 0)], 5000)
        self.assertIsNotNone(p)
        self.assertFalse(ex)
        # Multi-target (12 spread targets -> multi-box heuristic active)
        targets = [(75 + (i % 4) * 8, 52 + (i // 4) * 10, 0) for i in range(12)]
        p2, it2, ex2 = self._run_pair([(50, 60, 0)], targets, 5000)
        self.assertIsNotNone(p2)
        self.assertFalse(ex2)
        # Negative coordinate crossing (-5, 3) -> (5, -4)
        p3, _, _ = self._run_pair([(-5, 3, 0)], [(5, -4, 0)], 5000)
        self.assertIsNotNone(p3)

    def test_exhausted_and_iteration_cap_exact_parity(self):
        def boxed_obs(n):
            obs = grid_router.GridObstacleMap(n)
            for x in range(8, 13):
                obs.add_blocked_cell(x, 8, 0)
                obs.add_blocked_cell(x, 12, 0)
            for y in range(8, 13):
                obs.add_blocked_cell(8, y, 0)
                obs.add_blocked_cell(12, y, 0)
            return obs

        p_ex, it_ex, ex = self._run_pair([(10, 10, 0)], [(30, 30, 0)], 5000, boxed_obs)
        self.assertIsNone(p_ex)
        self.assertTrue(ex)
        self.assertGreater(it_ex, 0)

        p_cap, it_cap, ex_cap = self._run_pair([(50, 60, 0)], [(75, 62, 0)], 15)
        self.assertIsNone(p_cap)
        self.assertFalse(ex_cap)
        self.assertEqual(it_cap, 15)


class TestWave61LocalWindowPobCacheSharing(unittest.TestCase):
    def _make_pcb(self):
        bi = BoardInfo(board_bounds=(0.0, 0.0, 40.0, 40.0), layers={"F.Cu": 0, "B.Cu": 31}, copper_layers=["F.Cu", "B.Cu"])
        p1 = Pad(
            component_ref="U1", pad_number="1",
            global_x=10.0, global_y=10.0,
            local_x=0.0, local_y=0.0,
            size_x=1.0, size_y=0.6,
            shape="roundrect", pad_type="smd",
            layers=["F.Cu", "F.Paste", "F.Mask"],
            net_id=1, net_name="NET1",
            roundrect_rratio=0.25,
        )
        p2 = Pad(
            component_ref="U1", pad_number="2",
            global_x=12.0, global_y=10.0,
            local_x=2.0, local_y=0.0,
            size_x=1.0, size_y=0.6,
            shape="rect", pad_type="smd",
            layers=["F.Cu", "F.Paste", "F.Mask"],
            net_id=2, net_name="NET2",
        )
        pcb = PCBData(
            board_info=bi,
            footprints={},
            nets={1: "NET1", 2: "NET2"},
            segments=[],
            vias=[],
            pads_by_net={1: [p1], 2: [p2]},
        )
        return pcb, p1, p2

    def test_windows_share_cache_and_invalidate_on_live_mutation(self):
        prev = os.environ.get("KICAD_POB_PAD_CACHE")
        os.environ["KICAD_POB_PAD_CACHE"] = "1"
        try:
            pcb, p1, p2 = self._make_pcb()
            cfg = GridRouteConfig(
                grid_step=0.1, track_width=0.2, clearance=0.15,
                via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
            )
            w1 = make_local_window(pcb, 11.0, 10.0, 5.0)
            w2 = make_local_window(pcb, 11.5, 10.0, 5.0)
            self.assertIs(w1._pob_pad_geom_cache, pcb._pob_pad_geom_cache)
            self.assertIs(w2._pob_pad_geom_cache, pcb._pob_pad_geom_cache)

            build_via_obstacle_map(w1, cfg, exclude_net_id=1, verbose=False)
            gcache = pcb._pob_pad_geom_cache[cfg.grid_step]
            self.assertIn(id(p2), gcache)
            ent_before = gcache[id(p2)]

            # Second window reuses exact cached entry
            build_via_obstacle_map(w2, cfg, exclude_net_id=1, verbose=False)
            self.assertIs(gcache[id(p2)], ent_before)

            # In-place pad mutation invalidates cached entry immediately
            p2.global_x = 12.4
            p2.layers.append("B.Cu")
            obs_after = build_routing_obstacle_map(
                w2, cfg, exclude_net_id=1, route_layer="B.Cu", verbose=False
            )
            self.assertNotEqual(gcache[id(p2)], ent_before)
            self.assertEqual(gcache[id(p2)][0], 12.4)
            self.assertTrue(obs_after.is_blocked(124, 100, 0))
        finally:
            if prev is None:
                os.environ.pop("KICAD_POB_PAD_CACHE", None)
            else:
                os.environ["KICAD_POB_PAD_CACHE"] = prev

    def test_disable_env_respected(self):
        prev = os.environ.get("KICAD_POB_PAD_CACHE")
        os.environ["KICAD_POB_PAD_CACHE"] = "0"
        try:
            pcb, _, _ = self._make_pcb()
            w = make_local_window(pcb, 11.0, 10.0, 5.0)
            self.assertNotIn("_pob_pad_geom_cache", pcb.__dict__)
            self.assertNotIn("_pob_pad_geom_cache", w.__dict__)
        finally:
            if prev is None:
                os.environ.pop("KICAD_POB_PAD_CACHE", None)
            else:
                os.environ["KICAD_POB_PAD_CACHE"] = prev


class TestWave61StrictRemovalModelInit(unittest.TestCase):
    def test_init_with_mixed_pad_types_and_memoized_layers(self):
        pads = [
            Pad(
                component_ref="U1", pad_number="1",
                global_x=0.0, global_y=0.0, local_x=0.0, local_y=0.0,
                size_x=1.0, size_y=1.0, shape="rect", pad_type="smd",
                layers=["F.Cu", "F.Mask"], net_id=1, net_name="SIG",
            ),
            Pad(
                component_ref="U1", pad_number="2",
                global_x=5.0, global_y=0.0, local_x=5.0, local_y=0.0,
                size_x=1.0, size_y=1.0, shape="rect", pad_type="smd",
                layers=["F.Cu", "F.Mask"], net_id=1, net_name="SIG",
            ),
            Pad(
                component_ref="H1", pad_number="",
                global_x=2.5, global_y=0.0, local_x=0.0, local_y=0.0,
                size_x=2.0, size_y=2.0, shape="circle", pad_type="np_thru_hole",
                layers=["*.Cu", "*.Mask"], net_id=1, net_name="SIG",
            ),
        ]
        segs = [
            Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=0.0, start_y=0.0, end_x=2.5, end_y=1.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=2.5, start_y=1.0, end_x=5.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1),
        ]
        m = StrictRemovalModel(1, segs, [], pads, copper_layers=["F.Cu", "B.Cu"])
        self.assertTrue(m.valid)
        self.assertEqual(len(m.candidates), 3)
        self.assertEqual(len(m._sj_pmeta), 2)
        self.assertAlmostEqual(m._len[0], 5.0, places=9)
        self.assertEqual(m._seg_tie[0], ("F.Cu", (0.0, 0.0), (5.0, 0.0)))




class TestWave61CodexAuditWitnesses(unittest.TestCase):
    def test_m1_saturated_multibox_route_path_only_parity(self):
        obs = grid_router.GridObstacleMap(1)
        r_fast = grid_router.GridRouter(10000, 1.0, 600, 0, proximity_heuristic_cost=2147483647)
        r_ref = grid_router.GridRouter(10000, 1.0, 600, 0, proximity_heuristic_cost=2147483647)
        sources = [(-2147483600, 12, 0), (2147483499, 12, 0)]
        targets = [(2147483500, 12, 0), (2147483501, 12, 0)]
        p_fast, it_fast = r_fast.route_path_only(obs, sources, targets, 3, collinear_vias=False)
        p_ref, it_ref = r_ref.route_path_only(obs, sources, targets, 3, collinear_vias=True)
        self.assertEqual(p_fast, p_ref)
        self.assertEqual(it_fast, it_ref)
        self.assertIsNone(p_fast)

    def test_m2_float32_scalar_falls_back_to_exact_numpy(self):
        m = np.float32(0.1)
        s = float(m)
        routing_utils._PAD_OFFSETS_CACHE.clear()
        routing_utils._PAD_OFFSETS_ROWS = 0
        obstacle_map._PAD_SPANS_CACHE.clear()
        got = routing_utils.pad_blocked_cells_array(0, 0, s, s, m, s, 0.0, 0.0)
        self.assertEqual(len(got), 21)
        sp = obstacle_map._pad_blocked_spans_rel_cached(s, s, m, s, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual(len(sp), 5)

    def test_m3_float32_pad_size_does_not_poison_shared_pob_cache(self):
        prev = os.environ.get("KICAD_POB_PAD_CACHE")
        os.environ["KICAD_POB_PAD_CACHE"] = "1"
        try:
            bi = BoardInfo(board_bounds=(0.0, 0.0, 40.0, 40.0), layers={"F.Cu": 0, "B.Cu": 31}, copper_layers=["F.Cu", "B.Cu"])
            p1 = Pad(
                component_ref="U1", pad_number="1", global_x=10.0, global_y=10.0,
                local_x=0.0, local_y=0.0, size_x=1.0, size_y=0.6,
                shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="NET1",
            )
            p2 = Pad(
                component_ref="U1", pad_number="2", global_x=12.0, global_y=10.0,
                local_x=2.0, local_y=0.0, size_x=np.float32(1.0), size_y=0.6,
                shape="rect", pad_type="smd", layers=["F.Cu"], net_id=2, net_name="NET2",
            )
            pcb = PCBData(board_info=bi, footprints={}, nets={1: "NET1", 2: "NET2"}, segments=[], vias=[], pads_by_net={1: [p1], 2: [p2]})
            cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"])
            w1 = make_local_window(pcb, 11.0, 10.0, 5.0)
            build_routing_obstacle_map(w1, cfg, exclude_net_id=1, route_layer="F.Cu", verbose=False)
            p2.size_x = 1.00000004
            obs_parent = build_routing_obstacle_map(pcb, cfg, exclude_net_id=1, route_layer="F.Cu", verbose=False)
            self.assertTrue(obs_parent.is_blocked(128, 100, 0))
        finally:
            if prev is None:
                os.environ.pop("KICAD_POB_PAD_CACHE", None)
            else:
                os.environ["KICAD_POB_PAD_CACHE"] = prev

    def test_m4_l2_l3_l7_pad_kernel_guards_and_dynamic_lookup(self):
        # L2: errstate(over='raise') triggers FloatingPointError via NumPy fallback
        routing_utils._PAD_OFFSETS_CACHE.clear()
        routing_utils._PAD_OFFSETS_ROWS = 0
        with np.errstate(over="raise"):
            with self.assertRaises(FloatingPointError):
                routing_utils.pad_blocked_cells_array(0, 0, 1e155, 1e155, 1.0, 1e155, 0.0, 0.0)
        # L3: oversized expand raises ValueError (NumPy) not PyO3 OverflowError
        with self.assertRaises(ValueError):
            routing_utils.pad_blocked_cells_array(0, 0, 1e20, 1.0, 0.1, 1.0, 0.0, 0.0)
        # L7: monkeypatching grid_router.pad_blocked_offsets_rs is observed dynamically
        orig = grid_router.pad_blocked_offsets_rs
        try:
            grid_router.pad_blocked_offsets_rs = lambda *a, **kw: np.empty((0, 2), dtype=np.int32)
            routing_utils._PAD_OFFSETS_CACHE.clear()
            got0 = routing_utils.pad_blocked_cells_array(0, 0, 0.4, 0.25, 0.35, 0.1, 0.0, 0.05)
            self.assertEqual(len(got0), 0)
            grid_router.pad_blocked_offsets_rs = orig
            routing_utils._PAD_OFFSETS_CACHE.clear()
            got1 = routing_utils.pad_blocked_cells_array(0, 0, 0.4, 0.25, 0.35, 0.1, 0.0, 0.05)
            self.assertGreater(len(got1), 0)
        finally:
            grid_router.pad_blocked_offsets_rs = orig

    def test_l4_slotted_pcb_wrapper_in_make_local_window(self):
        bi = BoardInfo(board_bounds=(0.0, 0.0, 20.0, 20.0), layers={"F.Cu": 0, "B.Cu": 31}, copper_layers=["F.Cu", "B.Cu"])
        real_pcb = PCBData(board_info=bi, footprints={}, nets={}, segments=[], vias=[], pads_by_net={})

        class SlottedProxy:
            __slots__ = ("_inner",)
            def __init__(self, inner):
                self._inner = inner
            def __getattr__(self, k):
                return getattr(self._inner, k)
            def __copy__(self):
                import copy as _c
                return _c.copy(self._inner)

        proxy = SlottedProxy(real_pcb)
        empty_idx = ({}, {}, {})
        w = make_local_window(proxy, 10.0, 10.0, 5.0, _spatial_idx=empty_idx)
        self.assertIsNotNone(w)

    def test_l5_l6_strict_removal_nan_tie_and_width_reads(self):
        pads = [
            Pad(component_ref="U1", pad_number="1", global_x=0.0, global_y=0.0, local_x=0.0, local_y=0.0,
                size_x=1.0, size_y=1.0, shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="SIG"),
            Pad(component_ref="U1", pad_number="2", global_x=5.0, global_y=0.0, local_x=5.0, local_y=0.0,
                size_x=1.0, size_y=1.0, shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="SIG"),
        ]
        s_ok = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
        s_nan = Segment(start_x=0.0, start_y=0.0, end_x=float("nan"), end_y=0.0, width=0.25, layer="F.Cu", net_id=1)
        s_nan.graphic = True
        m = StrictRemovalModel(1, [s_ok, s_nan], [], pads, copper_layers=["F.Cu", "B.Cu"])
        self.assertTrue(m.valid)
        self.assertEqual(m._seg_tie[1], ("F.Cu", (0.0, 0.0), (0.0, 0.0)))


if __name__ == "__main__":
    unittest.main()

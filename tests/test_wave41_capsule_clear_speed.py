#!/usr/bin/env python3
"""Wave 41 parity & regression tests:
- 41A: Spatial-grid _real_fill_point (pinned & unpinned) and wide_route_clear,
  covering pairwise moats (F1), mismatched pad bucket vs p.net_id (F2),
  trapezoid _trapezoid_unrot_bbox invalidation (F4), UserDict/list-subclass
  fallback (F5), floating-point ULP boundary (F6), PADS_DIGEST_V2 gate (F8),
  NaN/inf/negative-width resilience (F10), coupled/partner clearances, board
  floors, offset slotted NPTH holes, and nested-pin exception cleanup.
- 41B: Rust direct capsule-span add/remove exact refcount parity across EVERY
  cell and rung, atomic pre-validation on malformed mid-batch entries (F3),
  np.float32 narrow-scalar parity (F7), and absent-rung non-allocation (F9).
"""
import collections
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

import grid_router
from grid_router import GridObstacleMap
from kicad_parser import BoardInfo, PCBData, Pad, Segment, Via, Zone
from obstacle_map import (
    add_segments_list_as_obstacles,
    remove_segments_list_from_obstacles,
)
from plane_fill_model import _pin_pfm_copper_grid
from plane_region_connector import _real_fill_point, wide_route_clear
from routing_config import GridRouteConfig
from routing_utils import GRID_TIE_EPS, segment_blocked_cells_array


def _make_pcb():
    return PCBData(
        board_info=BoardInfo(layers={}, copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]),
        nets={1: None, 2: None, 3: None, 4: None, 5: None},
        footprints={},
        vias=[],
        segments=[],
        pads_by_net={},
    )


def _make_cfg(**kw):
    base = dict(
        grid_step=0.1,
        track_width=0.2,
        clearance=0.15,
        via_size=0.45,
        via_drill=0.25,
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
    )
    base.update(kw)
    return GridRouteConfig(**base)


class TestWave41CapsuleClearSpeed(unittest.TestCase):
    def test_41a_real_fill_point_and_wide_route_clear_pinned_and_unpinned(self):
        pcb = _make_pcb()
        zpoly = [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]
        pcb.zones = [Zone(net_id=1, net_name="GND", layer="In1.Cu", polygon=zpoly)]
        pcb.vias = [Via(10.0, 10.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 2)]
        pcb.segments = [Segment(20.0, 10.0, 25.0, 10.0, 0.3, "In1.Cu", 2)]
        p_smd = Pad("U1", "1", 30.0, 10.0, 0, 0, 1.0, 1.0, "rect", ["In1.Cu"], 2, "N2", pad_type="smd")
        p_off = Pad(
            "H1", "1", 15.0, 25.0, 0, 0, 1.0, 1.0, "circle", ["*.Cu"], 0, "",
            drill=1.0, drill_w=2.0, drill_h=1.0, hole_x=17.5, hole_y=25.0, pad_type="np_thru_hole",
        )
        pcb.pads_by_net = {2: [p_smd], 0: [p_off]}
        cfg = _make_cfg()

        cases = [
            ((5.0, 5.0), True),
            ((10.4, 10.0), False),   # near foreign via
            ((22.0, 10.2), False),   # near foreign seg
            ((30.6, 10.0), False),   # near foreign pad
            ((17.5, 25.0), False),   # over offset NPTH hole
            ((35.0, 35.0), True),
        ]
        for pt, expected in cases:
            self.assertEqual(_real_fill_point(pt, 1, pcb, [zpoly], "In1.Cu", 0.25), expected, f"unpinned {pt}")
        with _pin_pfm_copper_grid(pcb):
            for pt, expected in cases:
                self.assertEqual(_real_fill_point(pt, 1, pcb, [zpoly], "In1.Cu", 0.25), expected, f"pinned {pt}")

        # wide_route_clear checks (unpinned + pinned)
        leg_ok = [(4.0, 4.0, "In1.Cu"), (7.0, 4.0, "In1.Cu")]
        leg_via = [(9.0, 10.0, "In1.Cu"), (11.0, 10.0, "In1.Cu")]
        leg_seg = [(22.0, 9.0, "In1.Cu"), (22.0, 11.0, "In1.Cu")]
        leg_pad = [(29.0, 10.0, "In1.Cu"), (31.0, 10.0, "In1.Cu")]
        leg_npth = [(17.5, 24.0, "In1.Cu"), (17.5, 26.0, "In1.Cu")]
        for leg, expected in [(leg_ok, True), (leg_via, False), (leg_seg, False), (leg_pad, False), (leg_npth, False)]:
            self.assertEqual(wide_route_clear(leg, 0.2, pcb, 1, cfg), expected)
        with _pin_pfm_copper_grid(pcb):
            for leg, expected in [(leg_ok, True), (leg_via, False), (leg_seg, False), (leg_pad, False), (leg_npth, False)]:
                self.assertEqual(wide_route_clear(leg, 0.2, pcb, 1, cfg), expected)

    def test_41a_codex_f1_pairwise_moats_and_f2_mismatched_pad_net_id(self):
        pcb = _make_pcb()
        # F1: _pairwise_clearances is a list of dicts with group_a/group_b
        pcb._pairwise_clearances = [
            {"group_a": frozenset({1}), "group_b": frozenset({2}), "clearance": 1.2, "layers": {"F.Cu"}}
        ]
        pcb.vias = [Via(10.0, 10.0, 0.5, 0.25, ["F.Cu", "B.Cu"], 2)]
        # F2: net-2 pad placed under bucket 3; net 2 has clearance 0.8mm, bucket 3 has default 0.15mm
        p_mis = Pad("U1", "1", 25.0, 10.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 2, "N2", pad_type="smd")
        pcb.pads_by_net = {3: [p_mis]}
        cfg = _make_cfg(net_clearances={2: 0.8})

        # Leg 0.9mm from net-2 via on F.Cu must be rejected by 1.2mm moat (and not crash with TypeError!)
        self.assertFalse(wide_route_clear([(10.0, 11.1, "F.Cu"), (12.0, 11.1, "F.Cu")], 0.2, pcb, 1, cfg))
        # Leg 0.6mm from p_mis (bucket 3, p.net_id=2, clr=0.8mm, req=0.1+0.3+0.8=1.2mm) must be REJECTED
        self.assertFalse(wide_route_clear([(24.0, 10.8, "F.Cu"), (26.0, 10.8, "F.Cu")], 0.2, pcb, 1, cfg))
        # Far leg still passes
        self.assertTrue(wide_route_clear([(2.0, 2.0, "F.Cu"), (5.0, 2.0, "F.Cu")], 0.2, pcb, 1, cfg))

        # Coupled / partner clearances also respected
        cfg_cp = _make_cfg(coupled_pair_clearances={frozenset({1, 2}): {"layer": {"F.Cu": 1.0}, "track": {"F.Cu": 1.0}}})
        pcb._pairwise_clearances = []
        self.assertFalse(wide_route_clear([(10.0, 11.0, "F.Cu"), (12.0, 11.0, "F.Cu")], 0.2, pcb, 1, cfg_cp))

    def test_41a_codex_f4_f5_f6_f8_f10_edge_cases(self):
        self.assertTrue(getattr(grid_router, "PADS_DIGEST_V2", False))

        # F6: ULP boundary witness (segment (10,1)->(1.1,1), w=0.2, pt=(0.75,1), m=0.25)
        pcb = _make_pcb()
        zpoly = [(-5.0, -5.0), (20.0, -5.0), (20.0, 20.0), (-5.0, 20.0)]
        pcb.zones = [Zone(net_id=1, net_name="GND", layer="F.Cu", polygon=zpoly)]
        pcb.segments = [Segment(10.0, 1.0, 1.1, 1.0, 0.2, "F.Cu", 2)]
        self.assertFalse(_real_fill_point((0.75, 1.0), 1, pcb, [zpoly], "F.Cu", 0.25))
        with _pin_pfm_copper_grid(pcb):
            self.assertFalse(_real_fill_point((0.75, 1.0), 1, pcb, [zpoly], "F.Cu", 0.25))

        # F4: In-place mutation of _trapezoid_unrot_bbox invalidates pad grid cache
        p_trap = Pad("U2", "1", 5.0, 5.0, 0, 0, 4.0, 2.0, "trapezoid", ["F.Cu"], 2, "N2", pad_type="smd")
        p_trap.trapezoid_layer_specs = (("", 1.0, 1.0, 0.2, 0.0, 0.0, 0.0),)
        p_trap._trapezoid_unrot_bbox = (4.0, 2.0)
        pcb_t = _make_pcb()
        pcb_t.zones = [Zone(net_id=1, net_name="GND", layer="F.Cu", polygon=zpoly)]
        pcb_t.pads_by_net = {2: [p_trap]}
        with _pin_pfm_copper_grid(pcb_t):
            before = _real_fill_point((7.5, 5.0), 1, pcb_t, [zpoly], "F.Cu", 0.2)
        self.assertTrue(before)
        # Mutate _trapezoid_unrot_bbox so trapezoid inflates across x=7.5
        p_trap._trapezoid_unrot_bbox = (1.0, 1.0)
        p_trap.size_x = 6.0
        with _pin_pfm_copper_grid(pcb_t):
            after_pinned = _real_fill_point((7.5, 5.0), 1, pcb_t, [zpoly], "F.Cu", 0.2)
        after_unpinned = _real_fill_point((7.5, 5.0), 1, pcb_t, [zpoly], "F.Cu", 0.2)
        self.assertEqual(after_pinned, after_unpinned)

        # F5: UserDict and custom list subclass with overridden __iter__ do not crash or return stale grids
        class OddList(list):
            def __init__(self, alt):
                super().__init__([])
                self._alt = alt

            def __iter__(self):
                return iter(self._alt)

        p_move = Pad("U3", "1", 2.0, 2.0, 0, 0, 1.0, 1.0, "rect", ["F.Cu"], 2, "N2", pad_type="smd")
        pcb_u = _make_pcb()
        pcb_u.zones = [Zone(net_id=1, net_name="GND", layer="F.Cu", polygon=zpoly)]
        pcb_u.pads_by_net = collections.UserDict({2: [p_move]})
        self.assertFalse(_real_fill_point((2.0, 2.0), 1, pcb_u, [zpoly], "F.Cu", 0.2))
        with _pin_pfm_copper_grid(pcb_u):
            self.assertFalse(_real_fill_point((2.0, 2.0), 1, pcb_u, [zpoly], "F.Cu", 0.2))

        odd = OddList([p_move])
        pcb_l = _make_pcb()
        pcb_l.zones = [Zone(net_id=1, net_name="GND", layer="F.Cu", polygon=zpoly)]
        pcb_l.pads_by_net = {2: odd}
        with _pin_pfm_copper_grid(pcb_l):
            self.assertTrue(_real_fill_point((12.0, 12.0), 1, pcb_l, [zpoly], "F.Cu", 0.2))
        p_move.global_x, p_move.global_y = 12.0, 12.0
        with _pin_pfm_copper_grid(pcb_l):
            self.assertFalse(_real_fill_point((12.0, 12.0), 1, pcb_l, [zpoly], "F.Cu", 0.2))

        # F10: negative-width segment & NaN segment width don't crash or disappear in pinned mode
        pcb_bad = _make_pcb()
        pcb_bad.zones = [Zone(net_id=1, net_name="GND", layer="F.Cu", polygon=zpoly)]
        pcb_bad.segments = [Segment(4.0, 4.0, 4.0, 4.0, -0.1, "F.Cu", 2)]
        self.assertFalse(_real_fill_point((4.0, 4.0), 1, pcb_bad, [zpoly], "F.Cu", 0.25))
        with _pin_pfm_copper_grid(pcb_bad):
            self.assertFalse(_real_fill_point((4.0, 4.0), 1, pcb_bad, [zpoly], "F.Cu", 0.25))

        pcb_nan = _make_pcb()
        pcb_nan.zones = [Zone(net_id=1, net_name="GND", layer="F.Cu", polygon=zpoly)]
        pcb_nan.segments = [Segment(4.0, 4.0, 5.0, 4.0, float("nan"), "F.Cu", 2)]
        with _pin_pfm_copper_grid(pcb_nan):
            self.assertEqual(
                _real_fill_point((10.0, 10.0), 1, pcb_nan, [zpoly], "F.Cu", 0.25),
                _real_fill_point((10.0, 10.0), 1, pcb_nan, [zpoly], "F.Cu", 0.25),
            )

        # Nested pin + exception cleanup
        try:
            with _pin_pfm_copper_grid(pcb):
                with _pin_pfm_copper_grid(pcb):
                    raise RuntimeError("boom")
        except RuntimeError:
            pass
        self.assertNotIn("_pfm_digest_pin", pcb.__dict__)

    def test_41b_direct_capsule_full_cell_refcount_parity_and_atomicity(self):
        step = 0.1
        segs = [
            (1.0, 1.0, 4.5, 2.5, 0.45),
            (2.0, 1.5, 5.0, 1.5, 0.35),  # overlapping to test refcount > 1
            (-1.2, -0.5, 0.8, 0.7, 0.30),
        ]
        ref = GridObstacleMap(4)
        obs = GridObstacleMap(4)
        for x1, y1, x2, y2, r in segs:
            arr = segment_blocked_cells_array(x1, y1, x2, y2, r, step)
            rows = np.column_stack([arr.astype(np.int32), np.full(len(arr), 1, dtype=np.int32)])
            ref.add_blocked_cells_batch(np.ascontiguousarray(rows))
            ref.add_blocked_vias_batch(np.ascontiguousarray(arr.astype(np.int32)))
            ref.add_blocked_vias_rung_batch(2, np.ascontiguousarray(arr.astype(np.int32)))

        obs.stamp_plane_seg_capsules_layer_direct(segs, step, GRID_TIE_EPS, 1)
        obs.stamp_plane_seg_capsules_via_direct(segs, step, GRID_TIE_EPS)
        obs.stamp_plane_seg_capsules_via_rung_direct(2, segs, step, GRID_TIE_EPS)

        # Compare EVERY cell in bounding box + exact rung cell sets
        self.assertEqual(obs.blocked_via_cells_at_rung(0), ref.blocked_via_cells_at_rung(0))
        self.assertEqual(obs.blocked_via_cells_at_rung(2), ref.blocked_via_cells_at_rung(2))
        for gx in range(-25, 65):
            for gy in range(-15, 40):
                self.assertEqual(obs.is_blocked(gx, gy, 1), ref.is_blocked(gx, gy, 1))
                self.assertEqual(obs.is_via_blocked(gx, gy), ref.is_via_blocked(gx, gy))

        # Remove just one overlapping segment -> shared cells must stay blocked!
        one = [segs[0]]
        obs.remove_plane_seg_capsules_layer_direct(one, step, GRID_TIE_EPS, 1)
        obs.remove_plane_seg_capsules_via_direct(one, step, GRID_TIE_EPS)
        obs.remove_plane_seg_capsules_via_rung_direct(2, one, step, GRID_TIE_EPS)
        arr0 = segment_blocked_cells_array(*segs[0], step)
        rows0 = np.column_stack([arr0.astype(np.int32), np.full(len(arr0), 1, dtype=np.int32)])
        ref.remove_blocked_cells_batch(np.ascontiguousarray(rows0))
        ref.remove_blocked_vias_batch(np.ascontiguousarray(arr0.astype(np.int32)))
        ref.remove_blocked_vias_rung_batch(2, np.ascontiguousarray(arr0.astype(np.int32)))
        self.assertEqual(obs.blocked_via_cells_at_rung(0), ref.blocked_via_cells_at_rung(0))
        self.assertEqual(obs.blocked_via_cells_at_rung(2), ref.blocked_via_cells_at_rung(2))
        for gx in range(-25, 65):
            for gy in range(-15, 40):
                self.assertEqual(obs.is_blocked(gx, gy, 1), ref.is_blocked(gx, gy, 1))
                self.assertEqual(obs.is_via_blocked(gx, gy), ref.is_via_blocked(gx, gy))

        # F3: Malformed mid-batch entry must NOT partially mutate obs!
        bad_batch = [segs[1], (float("nan"), 0.0, 1.0, 1.0, 0.3)]
        with self.assertRaises(ValueError):
            obs.remove_plane_seg_capsules_layer_direct(bad_batch, step, GRID_TIE_EPS, 1)
        with self.assertRaises(ValueError):
            obs.remove_plane_seg_capsules_via_direct(bad_batch, step, GRID_TIE_EPS)
        with self.assertRaises(ValueError):
            obs.remove_plane_seg_capsules_via_rung_direct(2, bad_batch, step, GRID_TIE_EPS)
        # Verify ZERO mutation occurred
        self.assertEqual(obs.blocked_via_cells_at_rung(0), ref.blocked_via_cells_at_rung(0))
        self.assertEqual(obs.blocked_via_cells_at_rung(2), ref.blocked_via_cells_at_rung(2))
        for gx in range(-25, 65):
            for gy in range(-15, 40):
                self.assertEqual(obs.is_blocked(gx, gy, 1), ref.is_blocked(gx, gy, 1))
                self.assertEqual(obs.is_via_blocked(gx, gy), ref.is_via_blocked(gx, gy))

        # F9: Removing from an absent rung must NOT grow rung_count()
        before_rungs = obs.rung_count()
        obs.remove_plane_seg_capsules_via_rung_direct(7, [segs[1]], step, GRID_TIE_EPS)
        self.assertEqual(obs.rung_count(), before_rungs)

        # Remove remaining segments -> completely empty
        obs.remove_plane_seg_capsules_layer_direct(segs[1:], step, GRID_TIE_EPS, 1)
        obs.remove_plane_seg_capsules_via_direct(segs[1:], step, GRID_TIE_EPS)
        obs.remove_plane_seg_capsules_via_rung_direct(2, segs[1:], step, GRID_TIE_EPS)
        self.assertEqual(obs.blocked_via_cells_at_rung(0), [])
        self.assertEqual(obs.blocked_via_cells_at_rung(2), [])
        for gx in range(-25, 65):
            for gy in range(-15, 40):
                self.assertFalse(obs.is_blocked(gx, gy, 1))

    def test_41b_codex_f7_float32_and_f3_python_atomicity(self):
        cfg = _make_cfg()
        # F7: np.float32 segment stays on exact reference path
        seg_f32 = Segment(np.float32(10.1), np.float32(5.0), np.float32(100.0), np.float32(5.0), 0.2, "F.Cu", 2)
        obs = GridObstacleMap(4)
        add_segments_list_as_obstacles(obs, [seg_f32], cfg)
        ref_via = segment_blocked_cells_array(
            seg_f32.start_x, seg_f32.start_y, seg_f32.end_x, seg_f32.end_y,
            cfg.via_size / 2 + 0.2 / 2 + cfg.clearance, cfg.grid_step,
        )
        self.assertEqual(len(obs.blocked_via_cells_at_rung(0)), len(ref_via))
        remove_segments_list_from_obstacles(obs, [seg_f32], cfg)
        self.assertEqual(obs.blocked_via_cells_at_rung(0), [])

        # F3: Valid seg followed by NaN seg in remove_segments_list_from_obstacles leaves map intact
        seg_ok = Segment(2.0, 2.0, 5.0, 2.0, 0.2, "F.Cu", 2)
        seg_nan = Segment(float("nan"), 2.0, 5.0, 2.0, 0.2, "F.Cu", 2)
        add_segments_list_as_obstacles(obs, [seg_ok], cfg)
        before_vias = obs.blocked_via_cells_at_rung(0)
        with self.assertRaises((ValueError, OverflowError)):
            remove_segments_list_from_obstacles(obs, [seg_ok, seg_nan], cfg)
        self.assertEqual(obs.blocked_via_cells_at_rung(0), before_vias)
        self.assertTrue(obs.is_blocked(30, 20, 0))


if __name__ == "__main__":
    unittest.main()

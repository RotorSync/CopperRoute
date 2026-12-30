"""Wave 11 Track 11B: Behavioral, bit-exact parity, and safety tests.

Covers:
1. Rust fill kernels (fill_carve_segments, fill_and_fine, fill_dilate_disc,
   fill_spread_labels, fill_label_components with downsample,
   fill_find_round_pinch_bridges) bit-exactness + ABI/aliasing/NaN safety.
2. plane_fill_model.py: _STATIC_BASE_CACHE mutation invalidation, CopperView
   read-through & 2-priority pour isolation, largest_component() memoization.
3. plane_pad_tap.py + GridObstacleMap.has_unblocked_via_in_rect + _window_value.
4. single_ended_routing.py: _directional_reachability_symmetry (incl. NeckZone),
   interleaved resumable frontiers (unpoured vs poured exhaustion probe),
   _foreign_seg_arrays / _ensure_pad_bounds_meta mutation invalidation.
5. pcb_modification.py: StrictRemovalModel._has_new_soft_joint parity +
   units() offset-hole/trapezoid pad parity.
6. obstacle_map.py + Rust GridObstacleMap / GridRouter: column-major RefTile
   span add/remove parity, hoisted 3x3 bitmap & dilated tile A* parity,
   _BASE_MAP_CHEAP_SEEN 2-touch filter.
"""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

import grid_router as gr
import plane_fill_model as pfm
import plane_pad_tap as ppt
import single_ended_routing as ser
import pcb_modification as pm
from kicad_parser import Pad, Segment, Via, Zone, BoardInfo, PCBData, parse_kicad_pcb
from routing_config import GridRouteConfig


def _ref_dilate_disc(mask: np.ndarray, r: float) -> np.ndarray:
    nx, ny = mask.shape
    out = mask.copy()
    ri = int(r)
    for di in range(-ri, ri + 1):
        for dj in range(-ri, ri + 1):
            if (di == 0 and dj == 0) or di * di + dj * dj > r * r:
                continue
            si0, si1 = max(0, di), nx - max(0, -di)
            di0, di1 = max(0, -di), nx - max(0, di)
            sj0, sj1 = max(0, dj), ny - max(0, -dj)
            dj0, dj1 = max(0, -dj), ny - max(0, dj)
            if si0 < si1 and sj0 < sj1:
                out[di0:di1, dj0:dj1] |= mask[si0:si1, sj0:sj1]
    return out


def _ref_spread_labels(labels: np.ndarray, r: float) -> np.ndarray:
    nx, ny = labels.shape
    out = labels.copy()
    ri = int(r)
    for di in range(-ri, ri + 1):
        for dj in range(-ri, ri + 1):
            if (di == 0 and dj == 0) or di * di + dj * dj > r * r:
                continue
            si0, si1 = max(0, di), nx - max(0, -di)
            di0, di1 = max(0, -di), nx - max(0, di)
            sj0, sj1 = max(0, dj), ny - max(0, -dj)
            dj0, dj1 = max(0, -dj), ny - max(0, dj)
            if si0 < si1 and sj0 < sj1:
                np.maximum(out[di0:di1, dj0:dj1], labels[si0:si1, sj0:sj1],
                           out=out[di0:di1, dj0:dj1])
    return out


class TestRustFillKernels(unittest.TestCase):
    def test_dilate_disc_bit_exact_across_word_boundaries(self):
        rng = np.random.RandomState(1101)
        for nx, ny in [(1, 1), (17, 63), (19, 64), (21, 65), (33, 130), (40, 195)]:
            mask = rng.rand(nx, ny) < 0.08
            for r in (0.0, 0.5, 1.0, 1.5, 2.5, 4.0):
                got = gr.fill_dilate_disc(np.ascontiguousarray(mask), r)
                exp = _ref_dilate_disc(mask, r)
                self.assertTrue(
                    np.array_equal(got, exp),
                    f"fill_dilate_disc mismatch shape=({nx},{ny}) r={r}",
                )

    def test_spread_labels_bit_exact_including_negative(self):
        rng = np.random.RandomState(1102)
        for nx, ny in [(15, 40), (24, 70)]:
            base = rng.choice([0, 0, 0, 1, 2, 5, 11], size=(nx, ny)).astype(np.int32)
            for r in (0.0, 1.0, 2.2, 3.5):
                got = gr.fill_spread_labels(np.ascontiguousarray(base), r)
                exp = _ref_spread_labels(base, r)
                self.assertTrue(np.array_equal(got, exp))
            neg = (base - 3).astype(np.int32)
            got_n = gr.fill_spread_labels(np.ascontiguousarray(neg), 2.0)
            exp_n = _ref_spread_labels(neg, 2.0)
            self.assertTrue(np.array_equal(got_n, exp_n))

    def test_label_components_4_8_and_fused_downsample(self):
        rng = np.random.RandomState(1103)
        for nx, ny, sub in [(20, 24, 2), (30, 36, 3), (16, 18, 1)]:
            mask = (rng.rand(nx, ny) < 0.48)
            for eight in (False, True):
                ref_lab, ref_n = pfm._label_components(mask, eight=eight)
                got_lab, got_n = gr.fill_label_components(
                    np.ascontiguousarray(mask), eight, 1)
                self.assertEqual(got_n, ref_n)
                self.assertTrue(np.array_equal(got_lab, ref_lab))
                if sub > 1:
                    got_ds, got_ds_n = gr.fill_label_components(
                        np.ascontiguousarray(mask), eight, sub)
                    self.assertEqual(got_ds_n, ref_n)
                    exp_ds = ref_lab[0::sub, 0::sub].copy()
                    for a in range(sub):
                        for b in range(sub):
                            if a or b:
                                np.maximum(exp_ds, ref_lab[a::sub, b::sub], out=exp_ds)
                    self.assertTrue(np.array_equal(got_ds, exp_ds))

    def test_fill_kernels_reject_invalid_noncontiguous_readonly_aliased_nan(self):
        a = np.ones((8, 8), dtype=np.bool_)
        f_order = np.asfortranarray(a)
        with self.assertRaises(ValueError):
            gr.fill_dilate_disc(f_order, 1.0)
        with self.assertRaises(ValueError):
            gr.fill_label_components(a[:, ::2], False, 1)
        with self.assertRaises(ValueError):
            gr.fill_label_components(a, False, 3)
        with self.assertRaises(ValueError):
            gr.fill_label_components(a, False, 0)
        ro = a.copy()
        ro.setflags(write=False)
        segs = np.array([[0.0, 0.0, 1.0, 0.0, 0.2]], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_carve_segments(ro, None, 0.0, 0.0, 0.1, 1, 0.0, segs)
        with self.assertRaises(ValueError):
            gr.fill_and_fine(ro, a, 0, 0, 1)
        big = np.ones((16, 16), dtype=np.bool_)
        with self.assertRaises(ValueError):
            gr.fill_and_fine(big, big[:8, :8], 0, 0, 2)
        bad_segs = np.array([[0.0, float("nan"), 1.0, 0.0, 0.2]], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_carve_segments(a.copy(), None, 0.0, 0.0, 0.1, 1, 0.0, bad_segs)
        with self.assertRaises(ValueError):
            gr.fill_dilate_disc(a, float("nan"))
        with self.assertRaises(ValueError):
            gr.fill_dilate_disc(a, -1.0)
        with self.assertRaises(ValueError):
            gr.fill_spread_labels(np.zeros((4, 4), dtype=np.int32), float("inf"))

    def test_coldfire_zone_fill_model_bit_exact_rust_vs_python(self):
        cf_path = os.path.join(ROOT, "kicad_files", "kit-dev-coldfire-xilinx_5213.kicad_pcb")
        if not os.path.exists(cf_path):
            self.skipTest("coldfire PCB not present")
        pcb = parse_kicad_pcb(cf_path)
        for z in pcb.zones:
            pfm._STATIC_BASE_CACHE.clear()
            m_rs = pfm.ZoneFillModel(pcb, z)
            import obstacle_map as _om
            saved = {}
            for nm in (
                "_rust_fill_carve_segments", "_rust_fill_carve_rects",
                "_rust_fill_and_fine", "_rust_fill_dilate_disc",
                "_rust_fill_spread_labels", "_rust_fill_label_components",
                "_rust_fill_find_round_pinch_bridges",
            ):
                saved[(pfm, nm)] = getattr(pfm, nm)
                setattr(pfm, nm, None)
            for nm in (
                "_rust_fill_scanline_inside_rows",
                "_rust_fill_banded_edge_distance_rows",
            ):
                saved[(_om, nm)] = getattr(_om, nm)
                setattr(_om, nm, None)
            pfm._STATIC_BASE_CACHE.clear()
            try:
                m_py = pfm.ZoneFillModel(pcb, z)
            finally:
                for (mod, nm), fn in saved.items():
                    setattr(mod, nm, fn)
                pfm._STATIC_BASE_CACHE.clear()
            self.assertEqual(m_rs._n, m_py._n)
            self.assertTrue(np.array_equal(m_rs.labels, m_py.labels))
            self.assertEqual(m_rs.largest_component(), m_py.largest_component())


class TestPlaneFillCaching(unittest.TestCase):
    def _make_zone_pcb(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 10.0, 10.0),
            layers={0: "F.Cu", 2: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"],
        )
        z = Zone(
            net_id=1, net_name="GND", layer="B.Cu",
            polygon=[(0.5, 0.5), (9.5, 0.5), (9.5, 9.5), (0.5, 9.5)],
            clearance=0.25, min_thickness=0.25,
        )
        p_gnd = Pad(
            component_ref="U1", pad_number="1",
            global_x=2.0, global_y=5.0, local_x=0.0, local_y=0.0,
            size_x=1.0, size_y=1.0, shape="circle", pad_type="thru_hole",
            layers=["*.Cu"], net_id=1, net_name="GND", drill=0.5,
        )
        p_sig = Pad(
            component_ref="U1", pad_number="2",
            global_x=5.0, global_y=5.0, local_x=0.0, local_y=0.0,
            size_x=1.5, size_y=1.5, shape="rect", pad_type="thru_hole",
            layers=["*.Cu"], net_id=2, net_name="SIG", drill=0.6,
        )
        pcb = PCBData(
            board_info=bi,
            nets={1: SimpleNamespace(net_id=1, name="GND"),
                  2: SimpleNamespace(net_id=2, name="SIG")},
            footprints={},
            pads_by_net={1: [p_gnd], 2: [p_sig]},
            segments=[],
            vias=[],
            zones=[z],
        )
        return pcb, z, p_sig

    def test_static_base_cache_invalidates_on_inplace_pad_mutation(self):
        pcb, z, p_sig = self._make_zone_pcb()
        pfm._STATIC_BASE_CACHE.clear()
        m1 = pfm.ZoneFillModel(pcb, z)
        p_sig.global_x = 7.5
        m2 = pfm.ZoneFillModel(pcb, z)
        self.assertFalse(np.array_equal(m1.labels, m2.labels))
        self.assertEqual(m2.query_component(7.5, 5.0), 0)
        self.assertGreater(m2.query_component(5.0, 5.0), 0)

    def test_copper_view_readthrough_and_shallow_copy_isolation(self):
        pcb, z, _ = self._make_zone_pcb()
        m_parent = pfm._cached_model(pcb, z)
        cv = pfm.CopperView(pcb, pcb.segments, pcb.vias)
        m_cv = pfm._cached_model(cv, z)
        self.assertIsNot(m_cv, m_parent)
        self.assertTrue(np.array_equal(m_cv.labels, m_parent.labels))
        self.assertEqual(m_cv.largest_component(), m_parent.largest_component())
        cut = Segment(start_x=5.0, start_y=0.5, end_x=5.0, end_y=9.5,
                      width=0.6, layer="B.Cu", net_id=2)
        cv2 = pfm.CopperView(pcb, [cut], pcb.vias)
        m_cv2 = pfm._cached_model(cv2, z)
        self.assertGreater(m_cv2._n, m_parent._n)
        self.assertFalse(np.array_equal(m_cv2.labels, m_parent.labels))


class TestPlanePadTapAndViaRect(unittest.TestCase):
    def test_has_unblocked_via_in_rect_exact_parity(self):
        obs = gr.GridObstacleMap(2)
        self.assertTrue(obs.has_unblocked_via_in_rect(-10, -10, 10, 10))
        spans = np.array([[gx, -3, 3] for gx in range(-5, 6)], dtype=np.int32)
        obs.add_blocked_via_spans_batch(spans)
        self.assertFalse(obs.has_unblocked_via_in_rect(-5, -3, 5, 3))
        self.assertFalse(obs.has_unblocked_via_in_rect(-2, -1, 2, 1))
        self.assertTrue(obs.has_unblocked_via_in_rect(-5, -3, 6, 3))
        self.assertTrue(obs.has_unblocked_via_in_rect(-6, -3, 5, 3))
        self.assertTrue(obs.has_unblocked_via_in_rect(-5, -4, 5, 3))
        obs.remove_blocked_via_spans_batch(np.array([[0, 0, 0]], dtype=np.int32))
        self.assertTrue(obs.has_unblocked_via_in_rect(-5, -3, 5, 3))
        self.assertFalse(obs.has_unblocked_via_in_rect(1, -3, 5, 3))
        self.assertFalse(obs.has_unblocked_via_in_rect(5, 0, 4, 0))

    def test_window_value_flat_dict_fast_path_parity(self):
        d1 = {"F.Cu": 0.2, "B.Cu": 0.3}
        d2 = {1: (0.4, 0.2), 2: (0.5, 0.3)}
        d3 = {"nested": [1, {"a": 2}]}
        self.assertEqual(ppt._window_value(d1), (("F.Cu", 0.2), ("B.Cu", 0.3)))
        self.assertEqual(ppt._window_value(d2), ((1, (0.4, 0.2)), (2, (0.5, 0.3))))
        self.assertEqual(ppt._window_value(d3), (("nested", (1, (("a", 2),))),))


class TestDirectionalSymmetryAndInterleave(unittest.TestCase):
    def test_directional_reachability_symmetry_cases(self):
        obs = gr.GridObstacleMap(2)
        obs.add_blocked_cell(0, 0, 0)
        cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"])
        f2b, b2f = ser._directional_reachability_symmetry(
            obs, [(0, 0, 0)], [(10, 0, 0)], 0.0, cfg, False, 0)
        self.assertTrue(f2b)
        self.assertFalse(b2f)
        f2b2, b2f2 = ser._directional_reachability_symmetry(
            obs, [(10, 0, 0)], [(0, 0, 0)], 0.0, cfg, False, 0)
        self.assertFalse(f2b2)
        self.assertTrue(b2f2)
        f2b3, b2f3 = ser._directional_reachability_symmetry(
            obs, [(5, 0, 0)], [(10, 0, 0)], 0.0, cfg, False, 0)
        self.assertEqual((f2b3, b2f3), (True, True))
        obs2 = gr.GridObstacleMap(2)
        obs2.add_blocked_cell(1, 0, 0)
        f_no, b_no = ser._directional_reachability_symmetry(
            obs2, [(2, 0, 0)], [(20, 0, 0)], 2.0, cfg, False, 0, neck_zone=None)
        self.assertEqual((f_no, b_no), (True, False))
        f_nz, b_nz = ser._directional_reachability_symmetry(
            obs2, [(2, 0, 0)], [(20, 0, 0)], 2.0, cfg, False, 0,
            neck_zone=(0.0, 3, None))
        self.assertEqual((f_nz, b_nz), (True, True))
        self.assertEqual(
            ser._directional_reachability_symmetry(
                obs2, [(5, 0, 0)], [(20, 0, 0)], 0.0, cfg, True, 0),
            (False, False),
        )
        self.assertEqual(
            ser._directional_reachability_symmetry(
                obs2, [(5, 0, 0)], [(20, 0, 0)], 0.0, cfg, False, 2),
            (False, False),
        )

    def test_foreign_seg_arrays_invalidation_on_mutation(self):
        s1 = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=2)
        s2 = Segment(start_x=0.0, start_y=2.0, end_x=5.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=3)
        pcb = PCBData(
            board_info=BoardInfo(board_bounds=(0, 0, 10, 10), layers={0: "F.Cu"}, copper_layers=["F.Cu"]),
            nets={}, footprints={}, pads_by_net={}, segments=[s1], vias=[], zones=[],
        )
        a1 = ser._foreign_seg_arrays(pcb, "F.Cu")
        self.assertEqual(len(a1[0]), 1)
        pcb.segments.append(s2)
        a2 = ser._foreign_seg_arrays(pcb, "F.Cu")
        self.assertEqual(len(a2[0]), 2)
        s2.end_x = 9.0
        a3 = ser._foreign_seg_arrays(pcb, "F.Cu")
        self.assertAlmostEqual(float(a3[3][-1]), 9.0, places=5)


class TestStrictRemovalModelParity(unittest.TestCase):
    def test_incremental_soft_joint_matches_bruteforce_and_offset_hole_pad(self):
        p1 = Pad(
            component_ref="U1", pad_number="1",
            global_x=0.0, global_y=0.0, local_x=0.0, local_y=0.0,
            size_x=1.0, size_y=1.0, shape="oval", pad_type="thru_hole",
            layers=["*.Cu"], net_id=1, net_name="N1", drill=0.5,
        )
        p1.hole_x = 0.25
        p2 = Pad(
            component_ref="U1", pad_number="2",
            global_x=5.0, global_y=0.0, local_x=0.0, local_y=0.0,
            size_x=1.0, size_y=1.0, shape="circle", pad_type="thru_hole",
            layers=["*.Cu"], net_id=1, net_name="N1", drill=0.5,
        )
        segs = [
            Segment(0.0, 0.0, 2.0, 0.0, 0.3, "F.Cu", 1),
            Segment(2.0, 0.0, 2.08, 0.0, 0.3, "F.Cu", 1),
            Segment(2.08, 0.0, 5.0, 0.0, 0.3, "F.Cu", 1),
            Segment(0.0, 0.0, 0.0, 2.0, 0.3, "F.Cu", 1),
            Segment(0.0, 2.0, 5.0, 2.0, 0.3, "F.Cu", 1),
            Segment(5.0, 2.0, 5.0, 0.0, 0.3, "F.Cu", 1),
        ]
        vias = [Via(2.0, 0.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 1)]
        m = pm.StrictRemovalModel(
            1, segs, vias, [p1, p2], ["F.Cu", "B.Cu"],
            frozenset(), {id(vias[0])},
        )
        self.assertTrue(m.valid)
        self.assertIsInstance(m.units(), list)
        for i in range(len(segs)):
            for D in (frozenset(), frozenset([0])):
                E = frozenset([i])
                fast = m._has_new_soft_joint(E, D)
                kept = [s for k, s in enumerate(segs) if k not in E]
                kept_v = [v for k, v in enumerate(vias) if k not in D]
                slow = bool(pm._soft_joint_pairs(kept, kept_v, [p1, p2]) - m._soft_base)
                self.assertEqual(fast, slow, f"mismatch E={E} D={D}")
        self.assertTrue(m._has_new_soft_joint(frozenset([1]), frozenset([0])))
        self.assertFalse(m._has_new_soft_joint(frozenset([1]), frozenset()))


class TestRustRefTileAndHoistedAStar(unittest.TestCase):
    def test_column_major_reftile_and_hoisted_astar_across_word_boundaries(self):
        obs = gr.GridObstacleMap(2)
        spans = np.array(
            [[63, -5, 25, 0], [64, -5, 25, 0], [127, 0, 18, 0], [128, 0, 18, 0]],
            dtype=np.int32,
        )
        obs.add_blocked_cell_spans_batch(spans)
        self.assertTrue(obs.is_blocked(63, 10, 0))
        self.assertTrue(obs.is_blocked(64, 10, 0))
        self.assertFalse(obs.is_blocked(62, 10, 0))
        rem = np.array([[63, 10, 12, 0], [64, 10, 12, 0]], dtype=np.int32)
        obs.remove_blocked_cell_spans_batch(rem)
        self.assertFalse(obs.is_blocked(63, 10, 0))
        self.assertFalse(obs.is_blocked(64, 11, 0))
        self.assertTrue(obs.is_blocked(63, 9, 0))
        self.assertTrue(obs.is_blocked(64, 13, 0))

        router = gr.GridRouter(via_cost=5000, h_weight=1.0, turn_cost=100, layer_costs=[1000, 1000])
        p0, it0, _ = router.route_with_frontier(obs, [(50, 11, 0)], [(80, 11, 0)], 20000, track_margin=0.0)
        self.assertIsNotNone(p0)
        self.assertEqual(p0[0], (50, 11, 0))
        self.assertEqual(p0[-1], (80, 11, 0))
        for gx, gy, l in p0:
            self.assertFalse(obs.is_blocked(gx, gy, l))

        p1, it1, _ = router.route_with_frontier(obs, [(50, 11, 0)], [(80, 11, 0)], 40000, track_margin=1.5)
        self.assertIsNotNone(p1)
        for a, b in zip(p1, p1[1:]):
            if a[2] == b[2]:
                self.assertFalse(obs.segment_blocked(a[0], a[1], b[0], b[1], a[2], 1.5))




class TestInterleaveAndTemplateAdmission(unittest.TestCase):
    def test_interleave_unpoured_and_poured_exhaustion_probe(self):
        obs = gr.GridObstacleMap(2)
        spans = []
        for l in (0, 1):
            spans.append([75, 75, 125, l])
            spans.append([125, 75, 125, l])
            for gx in range(75, 126):
                spans.append([gx, 75, 75, l])
                spans.append([gx, 125, 125, l])
        obs.add_blocked_cell_spans_batch(np.array(spans, dtype=np.int32))
        router = gr.GridRouter(via_cost=2000, h_weight=1.5, turn_cost=100, layer_costs=[1000, 3500])
        cfg = GridRouteConfig(
            grid_step=0.1, layers=["F.Cu", "B.Cu"],
            max_iterations=200_000, max_probe_iterations=2_000,
        )
        z = Zone(
            net_id=1, net_name="GND", layer="B.Cu",
            polygon=[(0, 0), (20, 0), (20, 20), (0, 20)],
            clearance=0.2, min_thickness=0.2,
        )
        pcb_poured = PCBData(
            board_info=BoardInfo(board_bounds=(0, 0, 20, 20), layers={0: "F.Cu", 2: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"]),
            nets={}, footprints={}, pads_by_net={}, segments=[], vias=[], zones=[z],
        )
        path, iters, fb, bb, _, fi, bi = ser._probe_route_with_frontier_once(
            router, obs, [(0, 0, 0)], [(100, 100, 0)], cfg,
            pcb_data=pcb_poured, current_net_id=2,
        )
        self.assertIsNone(path)
        self.assertLess(iters, 120_000)

    def test_base_map_cheap_seen_2touch_filter(self):
        import obstacle_map as om
        om._BASE_MAP_SEEN_KEYS.clear()
        om._BASE_MAP_CHEAP_SEEN.clear()
        om._BASE_MAP_TEMPLATE_CACHE.clear()
        om._BASE_MAP_WINDOW_TEMPLATE_CACHE.clear()
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 20.0, 20.0),
            layers={0: "F.Cu", 2: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
        )
        pads_by_net = {}
        for nid in range(1, 16):
            pads_by_net[nid] = [
                Pad(
                    component_ref=f"U{nid}", pad_number="1",
                    global_x=float(nid), global_y=5.0, local_x=0.0, local_y=0.0,
                    size_x=0.6, size_y=0.6, shape="circle", pad_type="smd",
                    layers=["F.Cu"], net_id=nid, net_name=f"N{nid}", drill=0.0,
                )
            ]
        segs = [Segment(1.0, 10.0, 15.0, 10.0, 0.2, "F.Cu", 2)]
        pcb = PCBData(
            board_info=bi, nets={}, footprints={}, pads_by_net=pads_by_net,
            segments=segs, vias=[], zones=[],
        )
        cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"], clearance=0.2, track_width=0.2)
        m1 = om.build_base_obstacle_map(pcb, cfg, [1])
        self.assertEqual(len(om._BASE_MAP_TEMPLATE_CACHE), 0)
        m2 = om.build_base_obstacle_map(pcb, cfg, [3])
        self.assertEqual(len(om._BASE_MAP_TEMPLATE_CACHE), 1)
        m3 = om.build_base_obstacle_map(pcb, cfg, [1])
        self.assertEqual(m1.is_blocked(20, 50, 0), m3.is_blocked(20, 50, 0))
        self.assertEqual(m1.is_blocked(50, 100, 0), m3.is_blocked(50, 100, 0))
        self.assertFalse(m3.is_blocked(10, 50, 0))
        self.assertTrue(m3.is_blocked(20, 50, 0))
        self.assertFalse(m2.is_blocked(30, 50, 0))
        self.assertTrue(m2.is_blocked(10, 50, 0))




class TestCodexR1RegressionGuards(unittest.TestCase):
    def test_strict_removal_offset_hole_and_unflashed_pth_inner_layer(self):
        import pcb_modification as pm
        from unittest.mock import patch

        # (a) Offset drill (hole_x=1.0, size_x=0.8) + layers=[F.Cu, B.Cu] plated TH:
        #     _pad_copper_bbox must cover the offset drill barrel (bx1 >= 1.25), AND both
        #     StrictRemovalModel._sj_pmeta and units() must index plated TH on ALL copper
        #     layers (including unflashed In1.Cu) so endpoint_reaches_pad is NEVER falsely skipped.
        p_narrow = Pad(
            component_ref="U1", pad_number="1",
            global_x=0.0, global_y=0.0, local_x=0.0, local_y=0.0,
            size_x=0.8, size_y=0.8, shape="oval", pad_type="thru_hole",
            layers=["F.Cu", "B.Cu"], net_id=1, net_name="N1", drill=0.5,
        )
        p_narrow.hole_x = 1.0  # old _pr = 0.8*0.75+0.15 = 0.75 < 1.0!
        bx0, by0, bx1, by1 = pm._pad_copper_bbox(p_narrow)
        self.assertGreaterEqual(bx1, 1.24, f"_pad_copper_bbox missed offset drill: {(bx0, by0, bx1, by1)}")

        # (b) Realistic KiCad unflashed-inner-layer offset-hole PTH (layers=[*.Cu],
        #     unconnected_layer_mode=remove_except_start_end) + backup route on F.Cu.
        p_off = Pad(
            component_ref="U1", pad_number="1",
            global_x=0.0, global_y=0.0, local_x=0.0, local_y=0.0,
            size_x=2.6, size_y=0.8, shape="oval", pad_type="thru_hole",
            layers=["*.Cu"], net_id=1, net_name="N1", drill=0.5,
        )
        p_off.hole_x = 1.0
        p_off.unconnected_layer_mode = "remove_except_start_end"
        p_end = Pad(
            component_ref="U1", pad_number="2",
            global_x=5.0, global_y=0.0, local_x=0.0, local_y=0.0,
            size_x=1.0, size_y=1.0, shape="circle", pad_type="thru_hole",
            layers=["*.Cu"], net_id=1, net_name="N1", drill=0.5,
        )
        segs = [
            Segment(-1.0, 0.0, 1.0, 0.0, 0.2, "In1.Cu", 1),
            Segment(1.0, 0.0, 5.0, 0.0, 0.2, "In1.Cu", 1),
            Segment(0.0, 0.0, 5.0, 0.0, 0.2, "F.Cu", 1),
            Segment(1.05, 0.0, 1.05, 2.0, 0.3, "In1.Cu", 1),
            Segment(1.05, 2.0, 5.0, 2.0, 0.3, "In1.Cu", 1),
            Segment(5.0, 2.0, 5.0, 0.0, 0.3, "In1.Cu", 1),
        ]
        cu = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        m = pm.StrictRemovalModel(1, segs, [], [p_off, p_end], cu, frozenset(), frozenset())
        self.assertTrue(m.valid)
        multi_units = [u.segs for u in m.units() if len(u.segs) > 1]
        for us in multi_units:
            self.assertFalse(0 in us and 1 in us,
                             f"Chained across unflashed offset-hole PTH barrel: {us}")
        for i in range(len(segs)):
            E = frozenset([i])
            fast = m._has_new_soft_joint(E, frozenset())
            kept = [s for k, s in enumerate(segs) if k not in E]
            slow = bool(pm._soft_joint_pairs(kept, [], [p_off, p_end]) - m._soft_base)
            self.assertEqual(fast, slow, f"unflashed offset-hole soft-joint mismatch E={E}")

        # (c) Directly prove neither units() nor _sj_pad_anchored pre-filters out
        #     p_narrow (size_x=0.8, hole_x=1.0, layers=[F.Cu, B.Cu]) on In1.Cu:
        _orig_erp = pm.endpoint_reaches_pad
        def _barrel_erp(x, y, r, layers, pad, *a, **kw):
            if pad is p_narrow and "In1.Cu" in layers and abs(x - 1.0) <= 0.35 + r and abs(y) <= 0.35 + r:
                return {"In1.Cu"}
            return _orig_erp(x, y, r, layers, pad, *a, **kw)

        with patch.object(pm, "endpoint_reaches_pad", side_effect=_barrel_erp):
            m2 = pm.StrictRemovalModel(1, segs, [], [p_narrow, p_end], cu, frozenset(), frozenset())
            self.assertTrue(m2.valid)
            # p_narrow must be indexed on In1.Cu in _sj_pmeta
            self.assertTrue(
                any(pe[0] is p_narrow and "In1.Cu" in pe[5] for pe in m2._sj_pmeta),
                "p_narrow missing In1.Cu in _sj_pmeta",
            )
            # units() must NOT chain segs 0 & 1 across (In1.Cu, 1.0, 0.0)
            for us in [u.segs for u in m2.units() if len(u.segs) > 1]:
                self.assertFalse(0 in us and 1 in us,
                                 f"units() prefilter falsely skipped offset-hole unflashed PTH: {us}")
            # _sj_pad_anchored must reach p_narrow at (1.0, 0.0) on In1.Cu
            self.assertTrue(m2._sj_pad_anchored(1.0, 0.0, "In1.Cu", 0.2))

    def test_fill_find_round_pinch_bridges_validation_and_bounds(self):
        empty_r = np.zeros((0, 7), dtype=np.float64)
        empty_s = np.zeros((0, 6), dtype=np.float64)
        # Negative segment radius -> ValueError
        bad_seg_r = np.array([[0.0, 0.0, 1.0, 0.0, 1.0, -0.1]], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_find_round_pinch_bridges(bad_seg_r, empty_r, 0.1, 0.2, 0.5, 0.0)
        # Negative rect hx / hy / r -> ValueError
        for bad_row in (
            [0.0, 0.0, -0.5, 0.5, 1.0, 0.0, 0.1],
            [0.0, 0.0, 0.5, -0.5, 1.0, 0.0, 0.1],
            [0.0, 0.0, 0.5, 0.5, 1.0, 0.0, -0.1],
        ):
            bad_rect = np.array([bad_row], dtype=np.float64)
            with self.assertRaises(ValueError):
                gr.fill_find_round_pinch_bridges(empty_s, bad_rect, 0.1, 0.2, 0.5, 0.0)
        # Extreme finite coords (1e12) -> ValueError (no i32 wrap/panic)
        huge_coord = np.array([
            [1e12, 0.0, 1e12 + 1.0, 0.0, 1.0, 0.2],
            [1e12, 0.5, 1e12 + 1.0, 0.5, 1.0, 0.2],
        ], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_find_round_pinch_bridges(huge_coord, empty_r, 0.1, 0.2, 0.5, 0.0)
        # Giant carve radius spanning millions of 1mm cells -> ValueError (no OOM)
        giant_r = np.array([
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.2],
            [0.0, 0.65, 1.0, 0.65, 1.0, 0.2],
            [0.0, 0.0, 1.0, 0.0, 0.0, 1e6],
        ], dtype=np.float64)
        with self.assertRaises(ValueError):
            gr.fill_find_round_pinch_bridges(giant_r, empty_r, 0.1, 0.2, 0.5, 0.0)

    def test_base_map_cheap_seen_separates_1for1_ripup_by_copper_epoch(self):
        import obstacle_map as om
        om._BASE_MAP_SEEN_KEYS.clear()
        om._BASE_MAP_CHEAP_SEEN.clear()
        om._BASE_MAP_TEMPLATE_CACHE.clear()
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 20.0, 20.0),
            layers={0: "F.Cu", 2: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
        )
        pads_by_net = {
            nid: [Pad(
                component_ref=f"U{nid}", pad_number="1",
                global_x=float(nid), global_y=5.0, local_x=0.0, local_y=0.0,
                size_x=0.6, size_y=0.6, shape="circle", pad_type="smd",
                layers=["F.Cu"], net_id=nid, net_name=f"N{nid}", drill=0.0,
            )]
            for nid in range(1, 16)
        }
        pcb = PCBData(
            board_info=bi, nets={}, footprints={}, pads_by_net=pads_by_net,
            segments=[Segment(1.0, 10.0, 15.0, 10.0, 0.2, "F.Cu", 2)],
            vias=[], zones=[],
        )
        pcb._copper_epoch = 1
        cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"], clearance=0.2, track_width=0.2)
        om.build_base_obstacle_map(pcb, cfg, [1])
        self.assertEqual(len(om._BASE_MAP_TEMPLATE_CACHE), 0)
        # 1-for-1 rip-up swap: same len(segments), bumped _copper_epoch -> still 1st touch!
        pcb.segments = [Segment(1.0, 12.0, 15.0, 12.0, 0.2, "F.Cu", 2)]
        pcb._copper_epoch = 2
        om.build_base_obstacle_map(pcb, cfg, [1])
        self.assertEqual(len(om._BASE_MAP_TEMPLATE_CACHE), 0)


if __name__ == "__main__":
    unittest.main()

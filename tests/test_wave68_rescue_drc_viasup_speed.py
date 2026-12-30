"""Regression tests for Wave 68 speedups & Codex audit witnesses (H1-H3, M1-M3, L1-L5)."""
import gc
import math
import sys
import types
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "py_router"))
sys.path.insert(0, str(REPO / "rust_router"))

import rust_alloc  # noqa: F401
import check_drc
import memory_debug
import beautify_stub_repair
import net_rescue
import via_reduce
import pcb_modification
from check_weird import via_support_parts
from kicad_parser import PCBData, BoardInfo, Footprint, Net, Pad, Segment, Via


def _make_board(segments=None, footprints=None, pads_by_net=None, vias=None, cu_layers=None):
    cu = cu_layers if cu_layers is not None else ["F.Cu", "B.Cu"]
    binfo = BoardInfo(
        layers={i: l for i, l in enumerate(cu)},
        copper_layers=list(cu),
        board_bounds=(0.0, 0.0, 40.0, 40.0),
    )
    return PCBData(
        board_info=binfo,
        footprints=footprints if footprints is not None else {},
        nets={1: Net(1, "N1"), 2: Net(2, "N2")},
        segments=segments if segments is not None else [],
        vias=vias if vias is not None else [],
        zones=[],
        pads_by_net=pads_by_net if pads_by_net is not None else {},
    )


class TestWave68Speedups(unittest.TestCase):
    def test_h1_graphic_segment_cache_invalidates_on_epoch_and_interior_edits(self):
        """Codex H1: _board_graphic_segments respects _copper_epoch, length,
        and endpoint changes (never hiding filled graphics or toggled flags)."""
        s0 = Segment(0.0, 0.0, 5.0, 0.0, 0.2, "F.Cu", 1)
        s1 = Segment(5.0, 0.0, 10.0, 0.0, 0.2, "F.Cu", 1)
        s2 = Segment(10.0, 0.0, 15.0, 0.0, 0.2, "F.Cu", 1)
        pcb = _make_board(segments=[s0, s1, s2])
        self.assertEqual(check_drc._board_graphic_segments(pcb), ())
        self.assertEqual(check_drc.filled_graphic_shapes(pcb), [])

        # Toggle interior segment's graphic flag + assign ring + bump_copper_epoch
        ring = ((1.0, 1.0), (4.0, 1.0), (4.0, 4.0), (1.0, 4.0))
        s1.graphic = True
        s1.graphic_ring = ring
        s1.owner_ref = "U1"
        pcb_modification.bump_copper_epoch(pcb)
        self.assertEqual(check_drc._board_graphic_segments(pcb), (s1,))
        shapes = check_drc.filled_graphic_shapes(pcb)
        self.assertEqual(len(shapes), 1)
        self.assertEqual(shapes[0].owner_ref, "U1")

        # Replace interior graphic with ordinary track + bump epoch -> cleared
        pcb.segments[1] = Segment(5.0, 0.0, 10.0, 0.0, 0.2, "F.Cu", 1)
        pcb_modification.bump_copper_epoch(pcb)
        self.assertEqual(check_drc._board_graphic_segments(pcb), ())
        self.assertEqual(check_drc.filled_graphic_shapes(pcb), [])

    def test_h2_graphic_own_pad_nets_polygons_pad_number_and_proxy(self):
        """Codex H2/L1/L2: custom polygon moves, pad_number renumbering for tie
        groups, proxy pads without roundrect_rratio, and one-shot iterables."""
        # 1) Custom polygon pad moved away from graphic endpoint must invalidate
        poly_touch = [[(1.5, 1.5), (2.5, 1.5), (2.5, 2.5), (1.5, 2.5)]]
        poly_far = [[(8.0, 8.0), (9.0, 8.0), (9.0, 9.0), (8.0, 9.0)]]
        p_poly = Pad("U1", "1", 2.0, 2.0, 0.0, 0.0, 1.0, 1.0, "custom",
                     ["F.Cu"], 1, "N1", polygons=poly_touch)
        fp = Footprint("U1", "FP", 2.0, 2.0, 0.0, "F.Cu", pads=[p_poly])
        g1 = Segment(2.0, 2.0, 5.0, 2.0, 0.2, "F.Cu", 0, graphic=True, owner_ref="U1")
        pcb = _make_board(segments=[g1], footprints={"U1": fp}, pads_by_net={1: [p_poly]})
        self.assertEqual(check_drc.graphic_own_pad_nets(pcb), {id(g1): frozenset({1})})
        p_poly.polygons = poly_far
        self.assertEqual(check_drc.graphic_own_pad_nets(pcb), {})

        # 2) Pad renumbering affecting net_tie_groups must invalidate standard-pad cache
        p1 = Pad("T1", "1", 2.0, 2.0, 0.0, 0.0, 1.0, 1.0, "rect", ["F.Cu"], 1, "N1")
        p2 = Pad("T1", "2", 8.0, 2.0, 0.0, 0.0, 1.0, 1.0, "rect", ["F.Cu"], 2, "N2")
        fp_tie = Footprint("T1", "TIE", 5.0, 2.0, 0.0, "F.Cu", pads=[p1, p2],
                           net_tie_groups=[["1", "2"]])
        gt = Segment(2.0, 2.0, 4.0, 2.0, 0.2, "F.Cu", 0, graphic=True, owner_ref="T1")
        pcb_t = _make_board(segments=[gt], footprints={"T1": fp_tie}, pads_by_net={1: [p1], 2: [p2]})
        self.assertEqual(check_drc.graphic_own_pad_nets(pcb_t), {id(gt): frozenset({1, 2})})
        p2.pad_number = "3"
        self.assertEqual(check_drc.graphic_own_pad_nets(pcb_t), {id(gt): frozenset({1})})

        # 3) One-shot iterator on p.layers must not be exhausted before expand_pad_layers
        p_it = Pad("U2", "1", 2.0, 2.0, 0.0, 0.0, 1.0, 1.0, "rect", iter(["F.Cu"]), 1, "N1")
        fp_it = Footprint("U2", "FP", 2.0, 2.0, 0.0, "F.Cu", pads=[p_it])
        g_it = Segment(2.0, 2.0, 4.0, 2.0, 0.2, "F.Cu", 0, graphic=True, owner_ref="U2")
        pcb_it = _make_board(segments=[g_it], footprints={"U2": fp_it}, pads_by_net={1: [p_it]})
        self.assertEqual(check_drc.graphic_own_pad_nets(pcb_it), {id(g_it): frozenset({1})})

        # 4) Proxy pad without roundrect_rratio must not raise AttributeError (L2)
        p_proxy = types.SimpleNamespace(
            net_id=1, global_x=2.0, global_y=2.0, size_x=1.0, size_y=1.0,
            shape="rect", layers=["F.Cu"], rect_rotation=0.0, pad_number="1",
            polygons=None, trapezoid_layer_specs=(), trapezoid_polygons=None,
        )
        fp_px = Footprint("U3", "FP", 2.0, 2.0, 0.0, "F.Cu", pads=[p_proxy])
        g_px = Segment(2.0, 2.0, 4.0, 2.0, 0.2, "F.Cu", 0, graphic=True, owner_ref="U3")
        pcb_px = _make_board(segments=[g_px], footprints={"U3": fp_px})
        self.assertEqual(check_drc.graphic_own_pad_nets(pcb_px), {id(g_px): frozenset({1})})

    def test_h3_l2_npth_slot_capsules_live_pad_type_replace_hole_offset_and_proxy(self):
        """Codex H3/L2: pad_type promotion, list replacement, hole_x offset, and drill=0 proxy."""
        p = Pad("H1", "1", 0.0, 0.0, 0.0, 0.0, 3.0, 1.0, "oval",
                ["*.Cu"], 0, "", pad_type="thru_hole", drill=1.0, drill_w=3.0, drill_h=1.0)
        fp = Footprint("H1", "SLOT", 0.0, 0.0, 0.0, "F.Cu", pads=[p])
        pcb = _make_board(footprints={"H1": fp})
        self.assertEqual(check_drc.npth_slot_capsules(pcb), [])

        # Promote thru_hole -> np_thru_hole
        p.pad_type = "np_thru_hole"
        c1 = check_drc.npth_slot_capsules(pcb)
        self.assertEqual(len(c1), 1)

        # Mutate hole_x without moving global_x
        p.hole_x = 9.0
        c2 = check_drc.npth_slot_capsules(pcb)
        self.assertAlmostEqual(0.5 * (c2[0][0][0] + c2[0][1][0]), 9.0, places=4)

        # Replace fp.pads[0] in place keeping len==1
        fp.pads[0] = Pad("H1", "2", 20.0, 0.0, 0.0, 0.0, 3.0, 1.0, "oval",
                         ["*.Cu"], 0, "", pad_type="np_thru_hole", drill=1.0, drill_w=3.0, drill_h=1.0)
        c3 = check_drc.npth_slot_capsules(pcb)
        self.assertEqual(c3[0][3], "H1.2")

        # L2: drill=0 proxy without global_x/global_y must not raise
        fp.pads.append(types.SimpleNamespace(pad_type="np_thru_hole", drill=0.0))
        c4 = check_drc.npth_slot_capsules(pcb)
        self.assertEqual(len(c4), 1)

    def test_m1_l3_l4_rescue_pad_grid_and_bound_invalidation_and_cleanup(self):
        """Codex M1/L3/L4: pad removal / NPTH toggle / layer move invalidates
        _rescue_pad_grid_cache; np.float32 vs float keeps numeric parity;
        release_ephemeral_caches frees both rescue caches and detached pads."""
        p_mid = Pad("U1", "1", 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, "rect", ["F.Cu"], 1, "N1")
        p_left = Pad("U2", "1", -1.1, 0.0, 0.0, 0.0, 1.0, 1.0, "rect", ["F.Cu"], 2, "N2")
        p_right = Pad("U3", "1", 1.1, 0.0, 0.0, 0.0, 1.0, 1.0, "rect", ["F.Cu"], 2, "N2")
        fp1 = Footprint("U1", "FP", 0.0, 0.0, 0.0, "F.Cu", pads=[p_mid])
        fp2 = Footprint("U2", "FP", -1.1, 0.0, 0.0, "F.Cu", pads=[p_left])
        fp3 = Footprint("U3", "FP", 1.1, 0.0, 0.0, "F.Cu", pads=[p_right])
        pcb = _make_board(footprints={"U1": fp1, "U2": fp2, "U3": fp3},
                          pads_by_net={1: [p_mid], 2: [p_left, p_right]})

        # L3: np.float32 vs Python float must not collide in bound cache
        b_f32 = net_rescue._static_pad_escape_clearance_bound(
            pcb, 1, np.float32(0.2), 0.5, ["F.Cu", "B.Cu"])
        b_f64 = net_rescue._static_pad_escape_clearance_bound(
            pcb, 1, float(np.float32(0.2)), 0.5, ["F.Cu", "B.Cu"])
        self.assertIsNotNone(b_f32)
        self.assertIsNotNone(b_f64)
        self.assertAlmostEqual(float(b_f32), float(b_f64), places=6)
        self.assertEqual(len(pcb._rescue_pad_bound_cache), 2)

        # M1: changing right pad to B.Cu must invalidate grid cache -> None (<2 foreign on F.Cu)
        p_right.layers = ["B.Cu"]
        self.assertIsNone(net_rescue._static_pad_escape_clearance_bound(
            pcb, 1, 0.2, 0.5, ["F.Cu", "B.Cu"]))
        p_right.layers = ["F.Cu"]
        self.assertIsNotNone(net_rescue._static_pad_escape_clearance_bound(
            pcb, 1, 0.2, 0.5, ["F.Cu", "B.Cu"]))

        # M1: promoting right pad to NPTH -> None
        p_right.pad_type = "np_thru_hole"
        self.assertIsNone(net_rescue._static_pad_escape_clearance_bound(
            pcb, 1, 0.2, 0.5, ["F.Cu", "B.Cu"]))
        p_right.pad_type = ""
        self.assertIsNotNone(net_rescue._static_pad_escape_clearance_bound(
            pcb, 1, 0.2, 0.5, ["F.Cu", "B.Cu"]))

        # M1: removing right pad -> None
        fp3.pads.clear()
        self.assertIsNone(net_rescue._static_pad_escape_clearance_bound(
            pcb, 1, 0.2, 0.5, ["F.Cu", "B.Cu"]))

        # L4: release_ephemeral_caches clears both rescue caches and releases pad weakrefs
        p_wr = weakref.ref(p_left)
        pcb.footprints.clear()
        pcb.pads_by_net.clear()
        del p_mid, p_left, p_right, fp1, fp2, fp3
        memory_debug.release_ephemeral_caches(pcb_data=pcb, clear_pcb_caches=True, trim=False)
        self.assertFalse(hasattr(pcb, "_rescue_pad_bound_cache"))
        self.assertFalse(hasattr(pcb, "_rescue_pad_grid_cache"))
        gc.collect()
        self.assertIsNone(p_wr())

    def test_m2_m3_via_support_guard_short_circuit_and_stateful_proxy(self):
        """Codex M2/M3: short-circuit on first unsupported via before malformed
        second via, and exact parity for stateful custom via proxies."""
        v_unsupported = Via(0.0, 0.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 1)
        v_bad = types.SimpleNamespace(x=5.0, y=0.0, size="bad", drill=0.3,
                                      layers=["F.Cu", "B.Cu"], net_id=1)
        base_sup = {id(v_unsupported): 2, id(v_bad): 2}
        # Must return False on v_unsupported without raising TypeError on v_bad
        ok = via_reduce._safe_via_support_guard(
            [v_unsupported, v_bad], base_sup, [], [], ["F.Cu", "B.Cu"], via_support_parts
        )
        self.assertFalse(ok)

        # M3: stateful custom via whose `size` changes after first read
        class _StatefulVia:
            x = 0.7
            y = 0.0
            drill = 0.3
            layers = ["F.Cu", "B.Cu"]
            net_id = 1
            via_type = "through"

            def __init__(self):
                self.reads = 0

            @property
            def size(self):
                self.reads += 1
                return 0.2 if self.reads == 1 else 0.8

        sv = _StatefulVia()
        p = Pad("U1", "1", 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, "rect", ["F.Cu"], 1, "N1")
        cnts = via_reduce._safe_via_support_counts(
            [sv], [], [p], ["F.Cu", "B.Cu"], via_support_parts
        )
        self.assertEqual(cnts[id(sv)], 0)
        self.assertEqual(sv.reads, 1)

    def test_l1_l2_dangling_endpoints_iterator_and_nan_mask_pad_buried_via(self):
        """Codex L1/L2: one-shot iterator on pad.layers, mask-only NaN pad,
        and off-board NaN buried via."""
        p_it = Pad("J1", "1", 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, "circle", iter(["F.Cu"]), 1, "N1")
        p_mask = Pad("M1", "1", float("nan"), float("nan"), 0.0, 0.0, 1.0, 1.0,
                     "rect", ["F.Mask"], 1, "N1")
        v_off = Via(float("nan"), float("nan"), 0.5, 0.3, ["In1.Cu", "In2.Cu"], 1,
                    via_type="buried")
        s = Segment(0.0, 0.0, 1.0, 0.0, 0.25, "F.Cu", 1)
        pcb = _make_board(segments=[s], pads_by_net={1: [p_it, p_mask]}, vias=[v_off],
                          cu_layers=["F.Cu", "B.Cu"])
        dangles = beautify_stub_repair._dangling_endpoints_layered(pcb)
        self.assertEqual(len(dangles), 1)
        self.assertAlmostEqual(dangles[0][0], 1.0)
        self.assertAlmostEqual(dangles[0][1], 0.0)

    def test_l5_point_to_pad_distance_shapes_nan_and_monkeypatch(self):
        p_rect = Pad("U1", "1", 5.0, 5.0, 0.0, 0.0, 2.0, 1.0, "rect", ["F.Cu"], 1, "N1")
        self.assertAlmostEqual(check_drc.point_to_pad_distance(7.0, 5.0, p_rect), 1.0)
        self.assertAlmostEqual(check_drc.point_to_pad_distance(float("nan"), 0.0, p_rect), 4.5)
        self.assertEqual(check_drc.point_to_pad_distance(float("nan"), float("nan"), p_rect), 0.0)

        # L5: monkeypatching check_drc.Pad preserves exact live type check
        class _AltPad:
            size_x = 2.0
            size_y = 2.0
            shape = "rect"
            global_x = 0.0
            global_y = 0.0
            rect_rotation = 0.0

        with mock.patch.object(check_drc, "Pad", _AltPad):
            with self.assertRaises(AttributeError):
                check_drc.point_to_pad_distance(2.5, 0.0, _AltPad())


if __name__ == "__main__":
    unittest.main()

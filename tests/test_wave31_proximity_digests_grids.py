"""Bit-exact parity and regression tests for Wave 31 Rust hotspot optimizations.

Covers:
  - 31A-1: Tile-by-tile disk stamping in add_stub_proximity_costs_batch
  - 31A-2: 16-slot direct-mapped tile cache (including >16-slot cache thrashing) in
           ProximityField.add_rows_batch and GridObstacleMap.set_layer_proximity_batch
  - 31B:   O(1) GridObstacleMap.free_via_count() + tile-level layer_proximity_count in
           get_stats() including overlapping and disjoint base_layer_proximity cells
  - 31C-1: snapshot_window_copper_maps_rs direct non-None check + parity with Python
           (excluded_nid int/None/out-of-range/int-subclass, graphic segment -> (None, None),
           empty/tuple/list via layers, custom @property descriptor fallback)
  - 31C-2: build_pfm_copper_grid_rs direct non-None check + parity with Python
           (exact per-cell record tuples, shared record object identity `is`, dict insertion order,
           max_sr/max_vr, None/negative/-0.0/zero width/size/drill, missing width/size -> fallback
           AttributeError vs missing drill -> 0.0, int vs float coord preservation,
           adversarial __float__ zero-callback fallback, custom @property descriptor fallback)
  - 31D:   VerifiedDictSchema cached types pointers + fast_copper_list_digest VerifiedDictSchema<1>
           parity across standard Segment, @property descriptor fallback, and non-exact str subclasses
"""

import math
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
from kicad_parser import PCBData, BoardInfo, Segment, Via
import obstacle_map as om
import plane_fill_model as pfm


class TestWave31ProximityDigestsGrids(unittest.TestCase):
    def test_31a_and_31b_free_via_count_and_proximity_batches(self):
        obs = grid_router.GridObstacleMap(2)
        self.assertEqual(obs.free_via_count(), 0)
        obs.add_free_vias_batch([(10, 20), (30, 40), (10, 20)])
        self.assertEqual(obs.free_via_count(), 2)
        self.assertEqual(obs.get_stats()[6], 2)

        # Verify set_layer_proximity_batch & ProximityField.add_rows_batch max-reduce
        # including >16-slot direct-mapped cache thrashing across 40 distinct tiles & 2 layers.
        rows_list = [
            [0, 5, 5, 100],
            [0, 5, 5, 250],
            [0, 5, 5, 150],
            [1, -17, 33, 400],
            [1, -17, 33, -10],
        ]
        # 40 distinct tiles (> 16 cache slots) with repeated writes & max-reduction
        for t in range(40):
            gx = t * 64 + 3
            gy = (t % 7) * 64 - 5
            layer = t & 1
            rows_list.append([layer, gx, gy, 100 + t])
        # Second pass thrashing same 40 tiles with higher & lower costs
        for t in range(40):
            gx = t * 64 + 3
            gy = (t % 7) * 64 - 5
            layer = t & 1
            rows_list.append([layer, gx, gy, 200 + t if (t % 2 == 0) else 50])
        rows = np.array(rows_list, dtype=np.int32)
        obs.set_layer_proximity_batch(rows)
        pf = grid_router.ProximityField(2)
        pf.add_rows_batch(rows)
        # 2 initial cells + 40 distinct tile cells = 42 unique nonzero cells
        self.assertEqual(obs.get_stats()[3], 42)
        for t in range(40):
            gx = t * 64 + 3
            gy = (t % 7) * 64 - 5
            layer = t & 1
            expected = 200 + t if (t % 2 == 0) else 100 + t
            self.assertEqual(obs.get_layer_proximity_cost(gx, gy, layer), expected)

        # Test base_layer_proximity interaction with get_stats()[3]:
        # disjoint base cell adds +1; overlapping base cell does NOT double-count.
        base_rows = np.array([
            [0, 5, 5, 500],      # overlaps dynamic (0, 5, 5)
            [0, 999, 999, 300],  # disjoint base cell
            [1, -500, -500, 120],  # disjoint base cell on layer 1
        ], dtype=np.int32)
        base_pf = grid_router.ProximityField(2)
        base_pf.add_rows_batch(base_rows)
        obs.set_base_proximity_field(base_pf)
        self.assertEqual(obs.get_stats()[3], 44)
        self.assertEqual(obs.get_layer_proximity_cost(5, 5, 0), 500)
        self.assertEqual(obs.get_layer_proximity_cost(999, 999, 0), 300)

        # Stub proximity disk
        obs.add_stub_proximity_costs_batch([(0, 0), (15, 15)], 12, 1000)
        self.assertGreater(obs.get_stats()[2], 200)

    def test_31c1_snapshot_window_copper_maps_parity(self):
        bi = BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"])
        segs = [
            Segment(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.16, layer="F.Cu", net_id=1),
            Segment(start_x=5.0, start_y=6.0, end_x=7.0, end_y=8.0, width=0.20, layer="B.Cu", net_id=2),
            Segment(start_x=9.0, start_y=1.0, end_x=2.0, end_y=3.0, width=0.25, layer="F.Cu", net_id=3),
        ]
        vias = [
            Via(x=1.5, y=2.5, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=3.5, y=4.5, size=0.40, drill=0.20, layers=[], net_id=2),
            Via(x=5.5, y=6.5, size=0.50, drill=0.30, layers=("F.Cu", "In1.Cu"), net_id=3),
        ]
        pcb = PCBData(board_info=bi, nets={}, footprints={}, vias=vias, segments=segs, pads_by_net={})

        orig = om._rust_snapshot_window_copper_maps
        for excl in (2, 999, None):
            # Direct Rust fast-path assertion (must not silently fall back to None!)
            direct_rs = grid_router.snapshot_window_copper_maps_rs(pcb.segments, pcb.vias, excl)
            self.assertIsNotNone(direct_rs)
            sm_rs, vm_rs = om.snapshot_window_copper_maps(pcb, excl)
            try:
                om._rust_snapshot_window_copper_maps = None
                sm_py, vm_py = om.snapshot_window_copper_maps(pcb, excl)
            finally:
                om._rust_snapshot_window_copper_maps = orig
            self.assertEqual(sm_rs, sm_py)
            self.assertEqual(vm_rs, vm_py)
            self.assertEqual(list(sm_rs.keys()), list(sm_py.keys()))
            self.assertEqual(list(vm_rs.keys()), list(vm_py.keys()))

        # Graphic non-excluded segment must return (None, None)
        gseg = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=5)
        gseg.graphic = True
        pcb_g = PCBData(board_info=bi, nets={}, footprints={}, vias=vias, segments=segs + [gseg], pads_by_net={})
        self.assertEqual(grid_router.snapshot_window_copper_maps_rs(pcb_g.segments, pcb_g.vias, 2), (None, None))
        self.assertEqual(om.snapshot_window_copper_maps(pcb_g, 2), (None, None))
        # Graphic excluded segment is ignored
        sm_ok, _ = om.snapshot_window_copper_maps(pcb_g, 5)
        self.assertIsNotNone(sm_ok)
        self.assertNotIn(id(gseg), sm_ok)

        # Out-of-range excluded_nid (> i64::MAX / < i64::MIN) must fall back cleanly without OverflowError
        for big_excl in (1 << 80, -(1 << 80)):
            sm_big, vm_big = om.snapshot_window_copper_maps(pcb, big_excl)
            self.assertEqual(len(sm_big), len(segs))
            self.assertEqual(len(vm_big), len(vias))

        # int subclass with custom __eq__ must fall back to Python
        class MatchTwoInt(int):
            def __eq__(self, other):
                return other == 2
        sm_sub, _ = om.snapshot_window_copper_maps(pcb, MatchTwoInt(999))
        self.assertEqual(len(sm_sub), len(segs) - 1)

        # Custom @property descriptor must decline Rust fast path and still match Python
        class PropSeg(Segment):
            @property
            def width(self):
                return 0.77
            @width.setter
            def width(self, _v):
                pass
        pseg = PropSeg(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.1, layer="F.Cu", net_id=1)
        self.assertIsNone(grid_router.snapshot_window_copper_maps_rs([pseg], [], 2))
        pcb_p = PCBData(board_info=bi, nets={}, footprints={}, vias=[], segments=[pseg], pads_by_net={})
        sm_p, _ = om.snapshot_window_copper_maps(pcb_p, 2)
        self.assertEqual(sm_p[id(pseg)][1][5], 0.77)

    def test_31c2_build_pfm_copper_grid_parity_and_zero_callback(self):
        segs = [
            Segment(start_x=-2.0, start_y=1.0, end_x=7.0, end_y=9.5, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=3.0, start_y=4.0, end_x=1.0, end_y=1.0, width=0.0, layer="F.Cu", net_id=2),
            Segment(start_x=0.5, start_y=0.5, end_x=2.5, end_y=3.5, width=0.3, layer="B.Cu", net_id=3),
            # None, -0.0, negative width, and int coord preservation
            Segment(start_x=1, start_y=2, end_x=5, end_y=6, width=None, layer="F.Cu", net_id=5),
            Segment(start_x=-0.0, start_y=0.0, end_x=1.0, end_y=1.0, width=-0.0, layer="B.Cu", net_id=6),
            Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=1.0, width=-0.4, layer="B.Cu", net_id=7),
        ]
        vias = [
            Via(x=2.0, y=3.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=6.0, y=7.0, size=0.20, drill=0.35, layers=["F.Cu", "B.Cu"], net_id=4),
            Via(x=1, y=2, size=None, drill=-0.0, layers=["F.Cu", "B.Cu"], net_id=5),
            Via(x=3.0, y=3.0, size=-0.2, drill=-0.1, layers=["F.Cu", "B.Cu"], net_id=6),
        ]
        # Also test via with missing `drill` attribute (allowed by Python getattr(v, 'drill', 0.0))
        v_nodrill = Via(x=4.0, y=4.0, size=0.5, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=7)
        del v_nodrill.drill
        vias.append(v_nodrill)

        # Direct Rust fast-path assertion (must not silently fall back!)
        direct_rs = grid_router.build_pfm_copper_grid_rs(segs, vias, pfm._PFM_GRID_CELL)
        self.assertIsNotNone(direct_rs)

        bi = BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"])
        pcb_rs = PCBData(board_info=bi, nets={}, footprints={}, vias=vias, segments=segs, pads_by_net={})
        pcb_py = PCBData(board_info=bi, nets={}, footprints={}, vias=vias, segments=segs, pads_by_net={})

        orig = pfm._PFM_BUILD_COPPER_GRID_RS
        res_rs = pfm._get_pfm_copper_grid(pcb_rs)
        try:
            pfm._PFM_BUILD_COPPER_GRID_RS = None
            res_py = pfm._get_pfm_copper_grid(pcb_py)
        finally:
            pfm._PFM_BUILD_COPPER_GRID_RS = orig

        self.assertEqual(res_rs[2], res_py[2])
        self.assertEqual(res_rs[3], res_py[3])
        # Exact dict insertion order parity
        self.assertEqual(list(res_rs[0].keys()), list(res_py[0].keys()))
        self.assertEqual(list(res_rs[1].keys()), list(res_py[1].keys()))
        for k in res_py[0]:
            self.assertEqual(res_rs[0][k], res_py[0][k])
        for k in res_py[1]:
            self.assertEqual(res_rs[1][k], res_py[1][k])

        # Verify shared record tuple object identity across multiple cells
        s0_cells = [k for k, recs in res_rs[0].items() if any(r[0] == 0 for r in recs)]
        self.assertGreater(len(s0_cells), 1)
        rec_a = [r for r in res_rs[0][s0_cells[0]] if r[0] == 0][0]
        rec_b = [r for r in res_rs[0][s0_cells[1]] if r[0] == 0][0]
        self.assertIs(rec_a, rec_b)

        # Verify via shared record tuple object identity across multiple cells
        v_big = Via(x=4.0, y=4.0, size=2.0, drill=0.5, layers=["F.Cu", "B.Cu"], net_id=1)
        vg_rs = grid_router.build_pfm_copper_grid_rs([], [v_big], 4.0)
        self.assertIsNotNone(vg_rs)
        v_cells = list(vg_rs[1].keys())
        self.assertGreater(len(v_cells), 1)
        self.assertIs(vg_rs[1][v_cells[0]][0], vg_rs[1][v_cells[1]][0])

        # Verify int coord & -0.0 preservation and +0.0 normalization on sr/vr
        s3_recs = [r for recs in res_rs[0].values() for r in recs if r[0] == 3]
        self.assertIs(type(s3_recs[0][3]), int)
        s4_recs = [r for recs in res_rs[0].values() for r in recs if r[0] == 4]
        self.assertEqual(math.copysign(1.0, s4_recs[0][7]), 1.0)  # sr is +0.0

        # Missing `width` or `size` must decline Rust so Python raises AttributeError
        s_now = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=1)
        del s_now.width
        self.assertIsNone(grid_router.build_pfm_copper_grid_rs([s_now], [], 4.0))
        v_nos = Via(x=0.0, y=0.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        del v_nos.size
        self.assertIsNone(grid_router.build_pfm_copper_grid_rs([], [v_nos], 4.0))

        # Adversarial __float__ must be cleanly declined (return None without calling __float__)
        called = []
        class EvilFloat:
            def __float__(self):
                called.append(True)
                return 1.0
        bad_seg = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=1)
        bad_seg.start_x = EvilFloat()
        self.assertIsNone(grid_router.build_pfm_copper_grid_rs([bad_seg], [], 4.0))
        self.assertEqual(called, [])

        # Custom @property descriptor must decline Rust fast path
        class PropVia(Via):
            @property
            def size(self):
                return 0.6
            @size.setter
            def size(self, _v):
                pass
        pv = PropVia(x=1.0, y=1.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        self.assertIsNone(grid_router.build_pfm_copper_grid_rs([], [pv], 4.0))

    def test_31d_fast_copper_list_digest_verified_schema_and_subclass_decline(self):
        segs = [
            Segment(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=5.0, start_y=6.0, end_x=7.0, end_y=8.0, width=0.2, layer="B.Cu", net_id=2),
        ]
        vias = [Via(x=1.0, y=1.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)]
        d_list = grid_router.fast_copper_list_digest(segs, vias)
        d_tup = grid_router.fast_copper_list_digest(tuple(segs), tuple(vias))
        self.assertIsNotNone(d_list)
        self.assertEqual(d_list, d_tup)

        # Non-exact str subclass on layer must still return None (never alias exact str)
        class MyStr(str):
            pass
        bad = Segment(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.2, layer=MyStr("F.Cu"), net_id=1)
        self.assertIsNone(grid_router.fast_copper_list_digest([bad], []))

        # Custom @property descriptor on layer must still work via PyObject_GetAttr fallback
        class PropLayerSeg(Segment):
            @property
            def layer(self):
                return "In1.Cu"
            @layer.setter
            def layer(self, _v):
                pass
        pseg = PropLayerSeg(start_x=1.0, start_y=2.0, end_x=3.0, end_y=4.0, width=0.2, layer="F.Cu", net_id=1)
        d_prop = grid_router.fast_copper_list_digest([pseg], [])
        self.assertIsNotNone(d_prop)


if __name__ == "__main__":
    unittest.main(verbosity=2)

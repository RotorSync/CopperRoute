"""Wave 54 regression & exact parity tests for Rust geometry kernels:
- grid_router.seg_foreign_via_min_dist vs single_ended_routing._seg_foreign_via_dist
- grid_router.seg_foreign_hole_min_dist vs single_ended_routing._seg_foreign_hole_dist
- grid_router.segment_to_segment_distance_rs vs geometry_utils._segment_to_segment_distance_py
- grid_router.point_to_polys_distance_rs vs check_drc._point_to_polys_distance
"""

import math
import os
import random
import struct
import sys
import types
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rust_router"))

import numpy as np
import grid_router
import geometry_utils
import check_drc
import single_ended_routing as ser
from kicad_parser import PCBData, Pad, Via


def _bit_same(a: float, b: float) -> bool:
    if math.isnan(a) and math.isnan(b):
        return True
    if math.isnan(a) or math.isnan(b):
        return False
    return struct.pack("!d", float(a)) == struct.pack("!d", float(b))


class _ReentrantFloat:
    def __init__(self, val, arr_ref):
        self._val = val
        self._arr_ref = arr_ref

    def __float__(self):
        # Attempt to mutate the array dtype reentrantly if Rust called __float__
        if self._arr_ref is not None:
            self._arr_ref.dtype = np.int64
        return float(self._val)


class TestWave54RustGeomKernels(unittest.TestCase):
    def test_segment_to_segment_distance_rs_exact_parity_and_witnesses(self):
        self.assertIsNotNone(geometry_utils._segment_to_segment_distance_rs)
        # Metadata & annotations preserved (Codex LOW #10)
        self.assertEqual(geometry_utils.segment_to_segment_distance.__name__, "segment_to_segment_distance")
        self.assertIn("seg1_x1", geometry_utils.segment_to_segment_distance.__annotations__)

        # Exact **2 1-ULP witness (Codex MEDIUM #3)
        w = (0.0, 0.0, 0.0, 0.0, 2.759, 0.001, 2.759, 0.001)
        d_rs = grid_router.segment_to_segment_distance_rs(*w)
        self.assertIsNotNone(d_rs)
        d_py = geometry_utils._segment_to_segment_distance_py(*w)
        self.assertTrue(_bit_same(d_rs, d_py), f"2.759 witness mismatch: rs={d_rs!r} py={d_py!r}")

        # OverflowError on 1e200**2 (Codex MEDIUM #3)
        with self.assertRaises(OverflowError):
            geometry_utils.segment_to_segment_distance(1e200, 0.0, 1e200, 0.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(OverflowError):
            geometry_utils._segment_to_segment_distance_py(1e200, 0.0, 1e200, 0.0, 0.0, 0.0, 0.0, 0.0)

        # Big-int > 2^53 lossless fallback (Codex MEDIUM #5)
        B = 1 << 53
        self.assertIsNone(grid_router.segment_to_segment_distance_rs(B + 1, 0, B + 1, 0, B, 0, B, 0))
        self.assertEqual(geometry_utils.segment_to_segment_distance(B + 1, 0, B + 1, 0, B, 0, B, 0), 1.0)

        # Keyword args + monkeypatch disable (Codex LOW #10)
        d_kw = geometry_utils.segment_to_segment_distance(
            seg1_x1=0.0, seg1_y1=0.0, seg1_x2=1.0, seg1_y2=0.0,
            seg2_x1=0.0, seg2_y1=2.0, seg2_x2=1.0, seg2_y2=2.0,
        )
        self.assertTrue(_bit_same(d_kw, 2.0))
        orig_rs = geometry_utils._segment_to_segment_distance_rs
        try:
            geometry_utils._segment_to_segment_distance_rs = None
            self.assertTrue(_bit_same(
                geometry_utils.segment_to_segment_distance(0.0, 0.0, 1.0, 0.0, 0.0, 2.0, 1.0, 2.0),
                2.0,
            ))
        finally:
            geometry_utils._segment_to_segment_distance_rs = orig_rs

        # Edge cases + NaN + Inf + signed zeros + 2000 random trials bitwise exact
        edge_cases = [
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            (-0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0, -0.0),
            (0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0),
            (0.0, 0.0, 2.0, 0.0, 1.0, 0.0, 3.0, 0.0),
            (0.0, 0.0, 1e-6, 0.0, 0.5, 0.5, 0.5, 0.5),
            (float("nan"), 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0),
            (0.0, 0.0, 1.0, 0.0, float("inf"), 1.0, 1.0, 1.0),
            (0.0, 0.0, 1.0, 0.0, 2.0, float("-inf"), 1.0, 1.0),
        ]
        rng = random.Random(54001)
        for _ in range(2000):
            edge_cases.append(tuple(rng.uniform(-50.0, 50.0) for _ in range(8)))
        for args in edge_cases:
            got = geometry_utils.segment_to_segment_distance(*args)
            ref = geometry_utils._segment_to_segment_distance_py(*args)
            self.assertTrue(_bit_same(got, ref), f"mismatch on {args}: got={got!r} ref={ref!r}")

    def test_point_to_polys_distance_rs_exact_parity_and_witnesses(self):
        # Exact **2 1-ULP witness (Codex MEDIUM #3)
        poly1 = [[(0.0, 0.0)]]
        d_rs = grid_router.point_to_polys_distance_rs(2.759, 0.001, poly1)
        self.assertIsNotNone(d_rs)
        orig_rs = check_drc._point_to_polys_distance_rs
        try:
            check_drc._point_to_polys_distance_rs = None
            d_py = check_drc._point_to_polys_distance(2.759, 0.001, poly1)
        finally:
            check_drc._point_to_polys_distance_rs = orig_rs
        self.assertTrue(_bit_same(d_rs, d_py), f"2.759 poly witness mismatch: rs={d_rs!r} py={d_py!r}")

        # OverflowError on 1e200**2 (Codex MEDIUM #3)
        with self.assertRaises(OverflowError):
            check_drc._point_to_polys_distance(1e200, 0.0, poly1)

        # Big-int > 2^53 fallback (Codex MEDIUM #5)
        B = 1 << 53
        self.assertIsNone(grid_router.point_to_polys_distance_rs(B + 1, 0, [[(B, 0)]]))
        self.assertEqual(check_drc._point_to_polys_distance(B + 1, 0, [[(B, 0)]]), 1.0)

        # Bitwise exact parity across random & degenerate polygons
        polys_sets = [
            [],
            [[]],
            [[(0.0, 0.0)]],
            [[(0.0, 0.0), (2.0, 0.0)]],
            [[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]],
            (((0, 0), (3, 0), (3, 1), (1, 1), (1, 3), (0, 3)), [(5.0, 5.0), (6.0, 5.0), (5.5, 6.0)]),
        ]
        rng = random.Random(54002)
        for _ in range(30):
            n = rng.randint(3, 10)
            cx, cy = rng.uniform(-10, 10), rng.uniform(-10, 10)
            pts = []
            for k in range(n):
                ang = 2.0 * math.pi * k / n
                r = rng.uniform(0.5, 3.0)
                pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
            polys_sets.append([pts])

        for polys in polys_sets:
            for px, py in [
                (0.0, 0.0), (1.0, 1.0), (2.0, 1.0), (-1.0, 0.5),
                (5.5, 5.2), (float("nan"), 0.0), (float("inf"), 1.0),
                (rng.uniform(-15, 15), rng.uniform(-15, 15)),
            ]:
                d_rs = grid_router.point_to_polys_distance_rs(px, py, polys)
                self.assertIsNotNone(d_rs)
                try:
                    check_drc._point_to_polys_distance_rs = None
                    d_py = check_drc._point_to_polys_distance(px, py, polys)
                finally:
                    check_drc._point_to_polys_distance_rs = orig_rs
                self.assertTrue(_bit_same(d_rs, d_py), f"poly mismatch at {(px, py)}: rs={d_rs!r} py={d_py!r}")

        # Exotic iterable fallback (generator)
        gen_polys = (p for p in polys_sets[4])
        self.assertIsNone(grid_router.point_to_polys_distance_rs(1.0, 1.0, gen_polys))
        self.assertTrue(_bit_same(check_drc._point_to_polys_distance(1.0, 1.0, (p for p in polys_sets[4])), 0.0))

    def test_seg_foreign_via_and_hole_exact_parity_and_safety(self):
        # 1. Unaligned contiguous NumPy arrays (len 1 and len 0) -> None, no UB (Codex HIGH #1)
        unaligned_f1 = np.ndarray((1,), np.float64, buffer=bytearray(9), offset=1)
        unaligned_f0 = np.ndarray((0,), np.float64, buffer=bytearray(9), offset=1)
        nids1 = np.array([2], dtype=np.int64)
        nids0 = np.array([], dtype=np.int64)
        f1 = np.array([1.0], dtype=np.float64)
        f0 = np.array([], dtype=np.float64)
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids1, unaligned_f1, f1, f1, 0.0, None
        ))
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids0, unaligned_f0, f0, f0, 0.0, None
        ))
        self.assertIsNone(grid_router.seg_foreign_hole_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids1, unaligned_f1, f1, f1, f1, f1, f1, None
        ))
        self.assertIsNone(grid_router.seg_foreign_hole_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids0, unaligned_f0, f0, f0, f0, f0, f0, None
        ))

        # 2. Reentrant __float__ mutating array dtype -> falls back cleanly (Codex HIGH #2)
        mut_arr = np.array([1.0], dtype=np.float64)
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids1, mut_arr, f1, f1,
            _ReentrantFloat(0.2, mut_arr), {2: 0.5},
        ))
        self.assertEqual(mut_arr.dtype, np.float64)  # __float__ was NEVER called by Rust!

        # 3. Empty nids with nonempty companion -> ValueError (Codex LOW #8)
        with self.assertRaises(ValueError):
            grid_router.seg_foreign_via_min_dist(0.0, 0.0, 1.0, 0.0, 1, 5.0, nids0, f1, f1, f1, 0.0, None)
        with self.assertRaises(ValueError):
            grid_router.seg_foreign_hole_min_dist(0.0, 0.0, 1.0, 0.0, 1, 5.0, nids0, f1, f1, f1, f1, f1, f1, None)

        # 4. Wrong dtype / ndim / non-contiguous slice / MappingProxyType / net_id=1.9 / base_clearance=None
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids1, np.array([[1.0]]), f1, f1, 0.0, None
        ))
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1.9, 5.0, nids1, f1, f1, f1, 0.0, None
        ))
        self.assertIsNone(grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids1, f1, f1, f1, 0.0, types.MappingProxyType({2: 0.8})
        ))
        # base_clearance=None succeeds when net_clearances is None
        d_none_bc = grid_router.seg_foreign_via_min_dist(
            0.0, 0.0, 1.0, 0.0, 1, 5.0, nids1, f1, f1, np.array([0.25]), None, None
        )
        self.assertTrue(_bit_same(d_none_bc, 0.75))

        # 5. Hole NaN & inf-inf clearance propagation (Codex MEDIUM #4)
        for hlc_v, bc_v in [(float("nan"), 0.2), (float("inf"), float("inf"))]:
            d_nan = grid_router.seg_foreign_hole_min_dist(
                0.0, 0.0, 0.0, 0.0, 1, 5.0,
                np.array([2], dtype=np.int64),
                np.array([0.0]), np.array([1.0]), np.array([0.0]), np.array([1.0]),
                np.array([0.25]), np.array([hlc_v]), bc_v,
            )
            self.assertIsNotNone(d_nan)
            self.assertTrue(math.isnan(d_nan), f"expected NaN for hlc={hlc_v}, bc={bc_v}, got {d_nan!r}")

        # 6. End-to-end wrapper parity for BOTH _seg_foreign_via_dist AND _seg_foreign_hole_dist
        pcb = PCBData(board_info=None, nets={}, footprints={}, vias=[], segments=[], pads_by_net={})
        rng = random.Random(54003)
        for i in range(40):
            pcb.vias.append(Via(
                x=rng.uniform(-10.0, 10.0), y=rng.uniform(-10.0, 10.0),
                size=rng.choice([0.0, 0.4, 0.6, 0.8]), drill=0.3,
                layers=["F.Cu", "B.Cu"], net_id=rng.randint(1, 5),
            ))
        # Add exposed NPTH and ring-uncovered holes for _seg_foreign_hole_dist
        holes = [
            Pad(component_ref="H1", pad_number="1", global_x=2.0, global_y=1.0,
                local_x=0.0, local_y=0.0, size_x=0.0, size_y=0.0, shape="circle",
                layers=["*.Cu", "*.Mask"], net_id=0, net_name="",
                pad_type="np_thru_hole", drill=1.0, local_clearance=0.0),
            Pad(component_ref="H2", pad_number="1", global_x=-3.0, global_y=2.5,
                local_x=0.0, local_y=0.0, size_x=0.0, size_y=0.0, shape="oval",
                layers=["*.Cu", "*.Mask"], net_id=2, net_name="N2",
                pad_type="np_thru_hole", drill=2.4, drill_w=1.2, drill_h=2.4, local_clearance=0.45),
            Pad(component_ref="H3", pad_number="1", global_x=0.5, global_y=-1.5,
                local_x=0.0, local_y=0.0, size_x=0.001, size_y=0.001, shape="circle",
                layers=["*.Cu"], net_id=3, net_name="N3",
                pad_type="thru_hole", drill=1.5, local_clearance=0.3),
        ]
        for h in holes:
            pcb.pads_by_net.setdefault(h.net_id, []).append(h)

        nc_dict = {2: 0.35, 4: 0.50}
        nc_proxy = types.MappingProxyType(nc_dict)
        orig_via_fn = ser._seg_foreign_via_min_dist
        orig_hole_fn = ser._seg_foreign_hole_min_dist
        try:
            for trial in range(100):
                x1, y1 = rng.uniform(-12, 12), rng.uniform(-12, 12)
                x2, y2 = (x1, y1) if trial % 10 == 0 else (rng.uniform(-12, 12), rng.uniform(-12, 12))
                nid = rng.randint(1, 5)
                nc = (None, nc_dict, nc_proxy)[trial % 3]
                bc = None if (nc is None and trial % 2 == 0) else 0.2
                ser._seg_foreign_via_min_dist = orig_via_fn
                v_rs = ser._seg_foreign_via_dist(pcb, nid, x1, y1, x2, y2, "F.Cu", net_clearances=nc, base_clearance=bc)
                ser._seg_foreign_via_min_dist = None
                v_py = ser._seg_foreign_via_dist(pcb, nid, x1, y1, x2, y2, "F.Cu", net_clearances=nc, base_clearance=bc)
                self.assertTrue(_bit_same(v_rs, v_py), f"via wrapper mismatch trial {trial}: rs={v_rs!r} py={v_py!r}")

                h_bc = None if trial % 2 == 0 else 0.2
                ser._seg_foreign_hole_min_dist = orig_hole_fn
                h_rs = ser._seg_foreign_hole_dist(pcb, nid, x1, y1, x2, y2, base_clearance=h_bc)
                ser._seg_foreign_hole_min_dist = None
                h_py = ser._seg_foreign_hole_dist(pcb, nid, x1, y1, x2, y2, base_clearance=h_bc)
                self.assertTrue(_bit_same(h_rs, h_py), f"hole wrapper mismatch trial {trial}: rs={h_rs!r} py={h_py!r}")

            # 7. net_id=1.9 float net_id parity through wrapper (Codex MEDIUM #5)
            ser._seg_foreign_via_min_dist = orig_via_fn
            v19_rs = ser._seg_foreign_via_dist(pcb, 1.9, 0.0, 0.0, 1.0, 0.0, "F.Cu")
            ser._seg_foreign_via_min_dist = None
            v19_py = ser._seg_foreign_via_dist(pcb, 1.9, 0.0, 0.0, 1.0, 0.0, "F.Cu")
            self.assertTrue(_bit_same(v19_rs, v19_py))

            # 8. Via size mutation invalidates cache (Codex MEDIUM #7)
            ser._seg_foreign_via_min_dist = orig_via_fn
            pcb_mut = PCBData(board_info=None, nets={}, footprints={}, vias=[], segments=[], pads_by_net={})
            pcb_mut.vias.append(Via(x=0.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
            self.assertTrue(_bit_same(ser._seg_foreign_via_dist(pcb_mut, 1, 0.0, 0.0, 0.0, 0.0, "F.Cu"), -0.25))
            pcb_mut.vias[0].size = 2.0
            self.assertTrue(_bit_same(ser._seg_foreign_via_dist(pcb_mut, 1, 0.0, 0.0, 0.0, 0.0, "F.Cu"), -1.0))
        finally:
            ser._seg_foreign_via_min_dist = orig_via_fn
            ser._seg_foreign_hole_min_dist = orig_hole_fn


if __name__ == "__main__":
    unittest.main()

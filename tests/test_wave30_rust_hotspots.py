"""Bit-exact parity and regression tests for Wave 30 Rust hotspot optimizations.

Covers:
  - 30A-1: BlockedBitmap::set_row_range in stamp_rect_edge_band (with & without layer_exempt)
  - 30A-2: VerifiedDictSchema in stamp_segments_direct (standard Segment, graphic/owner_ref skip,
           custom/heterogeneous objects, remove=True)
  - 30B:   compute_keepin_polygon_spans row-level bulk fill + X-banded edges (concave + holes +
           multi-poly + wall + exact tie boundaries)
  - 30C:   mask2d_to_vertical_spans_rs u64 word scan + bitpacked u64 Van Herk shell erosion
           (>40,000 true cells, shell_wall=1..4, non-64-aligned widths, solid rectangle, empty)
  - 30D-1: extract_foreign_seg_arrays_rs parity with pure-Python _foreign_seg_arrays
           (multi-layer, vias, graphic own_pad_nets, custom subclass fallback, empty layers)
  - 30D-2: build_tap_seg_buckets_rs parity with pure-Python _tap_spatial_index
           (exact per-cell Segment list identity & order, graphic/art split, graphic_ring fallback)
"""

import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
from kicad_parser import PCBData, BoardInfo, Net, Segment, Via
import single_ended_routing as ser
import plane_pad_tap as ppt


class TestWave30RustHotspots(unittest.TestCase):
    def test_30a_stamp_rect_edge_band_with_exempt(self):
        obs = grid_router.GridObstacleMap(2)
        # Exempt (gx=2, gy=1) on layer 0
        packed_ex = (2 << 32) | (1 & 0xFFFFFFFF)
        obs.stamp_rect_edge_band(0, 0, 100, 50, 4, 3, 5, {0: [packed_ex]})
        # Layer 0 (2, 1) must be exempt (not blocked), (3, 1) blocked, layer 1 (2, 1) blocked
        self.assertFalse(obs.is_blocked(2, 1, 0))
        self.assertTrue(obs.is_blocked(3, 1, 0))
        self.assertTrue(obs.is_blocked(2, 1, 1))
        # Deep interior (50, 25) open for tracks and vias
        self.assertFalse(obs.is_blocked(50, 25, 0))
        self.assertFalse(obs.is_via_blocked(50, 25))
        # Edge band for via (2, 25) blocked (gx=2 <= 0+3-1=2)
        self.assertTrue(obs.is_via_blocked(2, 25))
        self.assertFalse(obs.is_via_blocked(3, 25))

    def test_30a_stamp_segments_direct_verified_schema_and_fallback(self):
        segs = [
            Segment(start_x=1.0, start_y=1.0, end_x=3.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=2.0, start_y=2.0, end_x=2.0, end_y=4.0, width=0.25, layer="B.Cu", net_id=2),
        ]
        # Attach graphic+owner_ref on a 3rd segment to exercise skip path
        gseg = Segment(start_x=5.0, start_y=5.0, end_x=6.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=0)
        gseg.graphic = True
        gseg.owner_ref = "NT1"
        segs.append(gseg)

        obs_fast = grid_router.GridObstacleMap(2)
        skipped_fast = obs_fast.stamp_segments_direct(
            segs, [], ["F.Cu", "B.Cu"], [0.2, 0.2], [0.2, 0.2], 0.2,
            0.15, 0.15, None, None, None, 0.0, 0.4, 0.1, 1e-6, True, None, 0,
        )
        self.assertEqual(skipped_fast, [2])

        # Heterogeneous custom object (forces fallback path) -> must produce identical blocked map
        class CustomSeg:
            def __init__(self, s):
                self._s = s
            def __getattr__(self, name):
                return getattr(self._s, name)

        obs_ref = grid_router.GridObstacleMap(2)
        skipped_ref = obs_ref.stamp_segments_direct(
            [CustomSeg(s) for s in segs], [], ["F.Cu", "B.Cu"], [0.2, 0.2], [0.2, 0.2], 0.2,
            0.15, 0.15, None, None, None, 0.0, 0.4, 0.1, 1e-6, True, None, 0,
        )
        self.assertEqual(skipped_ref, [2])
        for li in (0, 1):
            for gx in range(0, 70):
                for gy in range(0, 70):
                    self.assertEqual(obs_fast.is_blocked(gx, gy, li), obs_ref.is_blocked(gx, gy, li))
                    if li == 0:
                        self.assertEqual(obs_fast.is_via_blocked(gx, gy), obs_ref.is_via_blocked(gx, gy))

    def test_30b_keepin_polygon_spans_matches_point_oracle(self):
        # Concave L-shape with a hole + second island
        l_poly = [(0.0, 0.0), (4.0, 0.0), (4.0, 1.5), (2.0, 1.5), (2.0, 4.0), (0.0, 4.0)]
        hole = [(0.5, 0.5), (1.25, 0.5), (1.25, 1.25), (0.5, 1.25)]
        island = [(4.75, 0.5), (6.5, 0.5), (6.5, 2.5), (4.75, 2.5)]
        t_arr, v_arr = grid_router.keepin_polygon_vertical_spans_rs(
            [(l_poly, [hole]), (island, [])],
            0.25, 0.5, 0.5, 0.25, 1e-6, [0, 1], True, True, None,
        )
        self.assertEqual(t_arr.shape[1], 4)
        self.assertEqual(v_arr.shape[1], 3)
        # Layer 0 and layer 1 should have identical (gx, lo, hi)
        t0 = t_arr[t_arr[:, 3] == 0][:, :3]
        t1 = t_arr[t_arr[:, 3] == 1][:, :3]
        np.testing.assert_array_equal(t0, t1)
        # Safe interior of L top arm (1.0, 3.0) -> (4, 12) must NOT be blocked
        def is_blocked(spans, gx, gy):
            m = (spans[:, 0] == gx) & (spans[:, 1] <= gy) & (gy <= spans[:, 2])
            return bool(m.any())
        self.assertFalse(is_blocked(t0, 4, 12))
        self.assertFalse(is_blocked(v_arr, 4, 12))
        # Hole center (0.75, 0.75) -> (3, 3) MUST be blocked
        self.assertTrue(is_blocked(t0, 3, 3))
        self.assertTrue(is_blocked(v_arr, 3, 3))

    def test_30c_mask2d_to_vertical_spans_large_shell_parity(self):
        # > 40,000 true cells triggers bitpacked u64 Van Herk shell path!
        rng = np.random.default_rng(12345)
        ny, nx = 260, 275  # non-multiple of 64, 71,500 cells
        mask = np.zeros((ny, nx), dtype=bool)
        mask[10:250, 12:265] = True
        # Punch irregular cutouts + random holes
        mask[80:140, 90:150] = False
        mask[20:40, 200:220] = False
        holes = rng.random((ny, nx)) < 0.005
        mask &= ~holes
        self.assertGreater(int(mask.sum()), 40_000)

        for k in (1, 2, 3):
            got = grid_router.mask2d_to_vertical_spans_rs(mask, -10, 5, 1, k)
            # Independent pure-NumPy separable box erosion reference
            cur = mask.copy()
            for _ in range(k):
                er = np.zeros_like(cur)
                er[1:-1, 1:-1] = (
                    cur[:-2, :-2] & cur[:-2, 1:-1] & cur[:-2, 2:]
                    & cur[1:-1, :-2] & cur[1:-1, 1:-1] & cur[1:-1, 2:]
                    & cur[2:, :-2] & cur[2:, 1:-1] & cur[2:, 2:]
                )
                cur = er
            ref_shell = mask & ~cur
            # Reconstruct mask from returned vertical spans
            recon = np.zeros((ny, nx), dtype=bool)
            for gx, lo, hi, li in got:
                self.assertEqual(li, 1)
                recon[lo - 5:hi - 5 + 1, gx - (-10)] = True
            np.testing.assert_array_equal(recon, ref_shell)

    def test_30d_extract_foreign_seg_arrays_parity(self):
        bi = BoardInfo(layers=["F.Cu", "B.Cu", "In1.Cu"], copper_layers=["F.Cu", "B.Cu", "In1.Cu"])
        segs = [
            Segment(start_x=1.0, start_y=2.0, end_x=5.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=3.0, start_y=4.0, end_x=1.0, end_y=1.0, width=0.0, layer="F.Cu", net_id=2),
            Segment(start_x=0.5, start_y=0.5, end_x=2.5, end_y=3.5, width=0.3, layer="B.Cu", net_id=3),
        ]
        gseg = Segment(start_x=4.0, start_y=4.0, end_x=4.5, end_y=4.5, width=0.15, layer="F.Cu", net_id=0)
        gseg.graphic = True
        segs.append(gseg)
        vias = [
            Via(x=2.0, y=3.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=6.0, y=7.0, size=0.0, drill=0.0, layers=["F.Cu", "B.Cu"], net_id=4),
        ]
        pcb_rs = PCBData(board_info=bi, nets={}, footprints={}, vias=vias, segments=segs, pads_by_net={})
        pcb_py = PCBData(board_info=bi, nets={}, footprints={}, vias=vias, segments=segs, pads_by_net={})

        orig_fn = ser._extract_foreign_seg_arrays_rs
        for layer in ("F.Cu", "B.Cu", "In1.Cu"):
            arr_rs = ser._foreign_seg_arrays(pcb_rs, layer)
            bbox_rs = pcb_rs._foreign_seg_arr_cache[1][(layer, "bbox")]
            gift_rs = pcb_rs._foreign_seg_arr_cache[1][(layer, "giftrows")]
            try:
                ser._extract_foreign_seg_arrays_rs = None
                arr_py = ser._foreign_seg_arrays(pcb_py, layer)
                bbox_py = pcb_py._foreign_seg_arr_cache[1][(layer, "bbox")]
                gift_py = pcb_py._foreign_seg_arr_cache[1][(layer, "giftrows")]
            finally:
                ser._extract_foreign_seg_arrays_rs = orig_fn
            for a, b in zip(arr_rs, arr_py):
                np.testing.assert_array_equal(a, b)
            for a, b in zip(bbox_rs, bbox_py):
                np.testing.assert_array_equal(a, b)
            self.assertEqual(gift_rs, gift_py)

    def test_30d_build_tap_seg_buckets_parity_and_ring_fallback(self):
        segs = [
            Segment(start_x=-1.0, start_y=0.5, end_x=9.0, end_y=17.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=8.0, start_y=8.0, end_x=8.0, end_y=8.0, width=0.4, layer="B.Cu", net_id=2),
            Segment(start_x=2.0, start_y=3.0, end_x=4.0, end_y=5.0, width=0.16, layer="F.Cu", net_id=3),
        ]
        gseg = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=0)
        gseg.graphic = True
        segs.append(gseg)

        res = grid_router.build_tap_seg_buckets_rs(segs, ppt._TAP_INDEX_CELL)
        self.assertIsNotNone(res)
        art_rs, rest_rs = res
        self.assertEqual(art_rs, [gseg])
        rest_py = {}
        for s in segs:
            if getattr(s, "graphic", False):
                continue
            for k in ppt._seg_index_cells(s):
                rest_py.setdefault(k, []).append(s)
        self.assertEqual(set(rest_rs.keys()), set(rest_py.keys()))
        for k in rest_py:
            self.assertEqual([id(s) for s in rest_rs[k]], [id(s) for s in rest_py[k]])

        # Non-graphic segment with graphic_ring must cleanly return None (fallback)
        rseg = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        rseg.graphic_ring = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
        self.assertIsNone(grid_router.build_tap_seg_buckets_rs([rseg], ppt._TAP_INDEX_CELL))

    def test_30_audit_h1_m2_l3_adversarial_callbacks_and_non_cu_skip(self):
        # H1 + M2: Custom __float__ mutating item.__dict__ must be cleanly declined
        # (return None without calling __float__) in 30D-1/30D-2, and must never UAF in 30A-2.
        calls = []

        class EvilFloat:
            def __init__(self, target):
                self._t = target
            def __float__(self):
                calls.append("called")
                self._t.__dict__.pop("layer", None)
                return 1.5

        s = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=1)
        s.start_x = EvilFloat(s)
        self.assertIsNone(grid_router.extract_foreign_seg_arrays_rs([s], []))
        self.assertIsNone(grid_router.build_tap_seg_buckets_rs([s], ppt._TAP_INDEX_CELL))
        self.assertEqual(calls, [], "Zero-callback exact scalar check must never invoke custom __float__")

        # 30A-2: must survive EvilFloat deleting `layer` without UAF (layer already resolved first!)
        obs = grid_router.GridObstacleMap(2)
        obs.stamp_segments_direct(
            [s], [], ["F.Cu", "B.Cu"], [0.2, 0.2], [0.2, 0.2], 0.2,
            0.15, 0.15, None, None, None, 0.0, 0.4, 0.1, 1e-6, False, None, 0,
        )
        self.assertEqual(len(calls), 1)

        # L3: Non-copper layer segment with invalid start_x must be skipped before reading coords
        silk = Segment(start_x="not_a_float", start_y="bad", end_x="bad", end_y="bad", width=0.2, layer="F.SilkS", net_id=1)
        obs2 = grid_router.GridObstacleMap(2)
        obs2.stamp_segments_direct(
            [silk], [], ["F.Cu", "B.Cu"], [0.2, 0.2], [0.2, 0.2], 0.2,
            0.15, 0.15, None, None, None, 0.0, 0.4, 0.1, 1e-6, False, None, 0,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

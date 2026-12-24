#!/usr/bin/env python3
"""Wave 12 regression & exact-parity tests for Rust hot kernels and Python fast paths."""
import math
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ("py_router", "rust_router", "py_tools"):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

RUN_ALL_FAST_OK = True

import numpy as np
import grid_router as gr
from grid_router import GridObstacleMap
from kicad_parser import Segment, Via, Pad, parse_kicad_pcb_readonly, invalidate_readonly_parse_cache


class TestWave12RustKernels(unittest.TestCase):
    def test_stamp_segments_direct_clip_bbox_exact_parity(self):
        """Clipped stamp_segments_direct must match unclipped bit-for-bit inside clip_bbox."""
        segs = [
            Segment(start_x=0.0, start_y=5.0, end_x=40.0, end_y=5.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=10.0, start_y=0.0, end_x=10.0, end_y=30.0, width=0.30, layer="B.Cu", net_id=2),
            Segment(start_x=12.0, start_y=4.0, end_x=18.0, end_y=10.0, width=0.20, layer="F.Cu", net_id=3),
            Segment(start_x=35.0, start_y=35.0, end_x=40.0, end_y=40.0, width=0.25, layer="F.Cu", net_id=4),
        ]
        layers = ["F.Cu", "B.Cu"]
        step = 0.1
        clip = (80, 20, 200, 120)
        m_full = GridObstacleMap(2)
        m_clip = GridObstacleMap(2)
        args = (segs, [99], layers, [0.2, 0.2], [0.2, 0.2], 0.2, 0.15, 0.15, None, None, None, 0.0, 0.5, step, 1e-9, False)
        m_full.stamp_segments_direct(*args)
        m_clip.stamp_segments_direct(*args, clip)
        for gx in range(clip[0], clip[2] + 1, 2):
            for gy in range(clip[1], clip[3] + 1, 2):
                self.assertEqual(m_full.is_via_blocked(gx, gy), m_clip.is_via_blocked(gx, gy), (gx, gy))
                for li in range(2):
                    self.assertEqual(m_full.is_blocked(gx, gy, li), m_clip.is_blocked(gx, gy, li), (gx, gy, li))
        self.assertTrue(m_full.is_blocked(375, 375, 0))
        self.assertFalse(m_clip.is_blocked(375, 375, 0))

    def test_find_matching_paren_ascii_unchecked(self):
        raw = b"(kicad_pcb (net 1 \"a)b\") (segment (start 1 2) (end 3 4)))"
        self.assertEqual(gr.find_matching_paren_ascii_unchecked(raw, 0), len(raw))
        idx_seg = raw.index(b"(segment")
        self.assertEqual(gr.find_matching_paren_ascii_unchecked(raw, idx_seg), len(raw) - 1)

    def test_rasterize_slot_field_and_dedup_max_parity(self):
        offsets = [[(0, 0, 500), (1, 0, 250), (-1, 0, 250)]]
        arr = gr.rasterize_slot_field_rs(1, [(10, 20, 10, 24, 0)], offsets, 1)
        self.assertEqual(arr.ndim, 2)
        self.assertEqual(arr.shape[1], 4)
        self.assertGreater(len(arr), 0)
        by_key = {(int(r[0]), int(r[1]), int(r[2])): int(r[3]) for r in arr}
        self.assertEqual(by_key[(1, 10, 22)], 500)
        self.assertEqual(by_key[(1, 11, 22)], 250)

        inp = np.array([[0, 10, 20, 100], [0, 10, 20, 350], [0, 11, 20, 200], [1, 10, 20, 50], [1, 10, 20, 50]], dtype=np.int32)
        out = gr.dedup_max_lxyc_rs(inp)
        got = {(int(r[0]), int(r[1]), int(r[2])): int(r[3]) for r in out}
        self.assertEqual(got, {(0, 10, 20): 350, (0, 11, 20): 200, (1, 10, 20): 50})

    def test_filter_own_pad_exempt_and_points_in_poly_batch(self):
        arr = np.array([[0, 10, 10, 500], [0, 50, 50, 500], [1, 10, 10, 300]], dtype=np.int32)
        ex0 = np.array([[10, 10]], dtype=np.int32)
        out = gr.filter_own_pad_exempt_rs(arr, [(0, ex0)])
        self.assertEqual(out.tolist(), [[0, 50, 50, 500], [1, 10, 10, 300]])

        ring = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
        pts = [(5.0, 5.0), (-1.0, 5.0), (10.5, 10.5), (1.0, 9.0)]
        res = gr.points_in_poly_batch_rs(pts, ring)
        self.assertEqual(res, [True, False, False, True])

    def test_poly_dir_dev_check_and_seg_pad_analytic(self):
        # tgt_segs = (ax, ay, dx, dy, 1.0 / len2)
        tgt = [(0.0, 0.0, 2.0, 0.0, 0.25), (2.0, 0.0, 0.0, 0.2, 25.0), (2.0, 0.2, 2.0, 0.0, 0.25)]
        cand_ok = [(0.0, 0.0), (1.8, 0.0), (2.0, 0.2), (4.0, 0.2)]
        cand_far = [(0.0, 0.0), (0.0, 2.0), (4.0, 2.0), (4.0, 0.2)]
        self.assertTrue(gr.poly_dir_dev_check_rs(cand_ok, tgt, 0.5, 0.0, True)[0])
        self.assertFalse(gr.poly_dir_dev_check_rs(cand_far, tgt, 0.5, 0.0, True)[0])

        d0 = gr.seg_pad_edge_dist_analytic(2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1, 0.0, 0.0)
        self.assertAlmostEqual(d0, 1.5, places=6)
        d1 = gr.seg_pad_edge_dist_analytic(2.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0, 0.0, 0.0)
        self.assertAlmostEqual(d1, 1.5, places=6)

    def test_keepout_polygon_and_rings_parity(self):
        outer = [(1.0, 1.0), (5.0, 1.0), (5.0, 5.0), (1.0, 5.0)]
        om = GridObstacleMap(2)
        om.stamp_keepout_polygon(outer, [], 0.2, 0.2, 0.1, 1e-9, [0], True, True, None)
        self.assertTrue(om.is_blocked(30, 30, 0))
        self.assertFalse(om.is_blocked(30, 30, 1))
        self.assertTrue(om.is_via_blocked(30, 30))
        self.assertFalse(om.is_blocked(100, 100, 0))
        self.assertTrue(gr.segment_hits_keepout_rings(0.0, 3.0, 6.0, 3.0, 0.1, [outer]))
        self.assertFalse(gr.segment_hits_keepout_rings(6.0, 6.0, 9.0, 9.0, 0.1, [outer]))

    def test_local_2d_exact_route(self):
        om = GridObstacleMap(1)
        om.stamp_local_2d_obstacles([(2.0, 0.0, 2.0, 4.0, 0.3)], [], [], 0.0, 0.0, 51, 51, 0.1)
        path = om.route_local_2d_exact(0, 20, 40, 20, 51, 51, 200.0, 20000)
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (0, 20))
        self.assertEqual(path[-1], (40, 20))


class TestWave12PythonFastPaths(unittest.TestCase):
    def test_readonly_parse_cache_invalidates_on_rewrite(self):
        sample = os.path.join(ROOT, "kicad_files", "watchy.kicad_pcb")
        if not os.path.exists(sample):
            self.skipTest("watchy fixture absent")
        with tempfile.TemporaryDirectory() as td:
            dst = os.path.join(td, "b.kicad_pcb")
            with open(sample, "r", encoding="utf-8") as fh:
                txt = fh.read()
            with open(dst, "w", encoding="utf-8") as fh:
                fh.write(txt)
            p1 = parse_kicad_pcb_readonly(dst)
            p2 = parse_kicad_pcb_readonly(dst)
            self.assertIs(p1, p2)
            with open(dst, "w", encoding="utf-8") as fh:
                fh.write(txt + "\n")
            p3 = parse_kicad_pcb_readonly(dst)
            self.assertIsNot(p1, p3)
            invalidate_readonly_parse_cache(dst)
            p4 = parse_kicad_pcb_readonly(dst)
            self.assertIsNot(p3, p4)

    def test_edges_array_mutation_safety_with_trusted_tuples(self):
        from check_connected import _edges_array
        edges = [(0, 1), (1, 2)]
        a1 = _edges_array(edges, np, trusted_tuples=True)
        self.assertEqual(a1.tolist(), [[0, 1], [1, 2]])
        edges.append((2, 3))
        a2 = _edges_array(edges, np, trusted_tuples=False)
        self.assertEqual(a2.tolist(), [[0, 1], [1, 2], [2, 3]])
        mut = [[0, 1], [1, 2]]
        m1 = _edges_array(mut, np, trusted_tuples=False)
        mut[0][1] = 9
        m2 = _edges_array(mut, np, trusted_tuples=False)
        self.assertEqual(m1.tolist(), [[0, 1], [1, 2]])
        self.assertEqual(m2.tolist(), [[0, 9], [1, 2]])

    def test_design_rules_fast_glob_matcher_parity(self):
        import fnmatch
        from design_rules import _wx_matches
        patterns = ["GND", "+3V3", "/SPI_*", "Net-(R?-Pad*)", "*_CLK"]
        probes = ["GND", "gnd", "+3V3", "/SPI_MOSI", "/SPI_", "Net-(R1-Pad2)", "Net-(R10-Pad2)", "SYS_CLK", "OTHER"]
        for pat in patterns:
            for pr in probes:
                self.assertEqual(_wx_matches(pat, pr), fnmatch.fnmatchcase(pr, pat), (pr, pat))


if __name__ == "__main__":
    unittest.main(verbosity=2)

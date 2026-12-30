"""Wave 63 regression tests & Codex audit witnesses:
- Rust find_matching_paren_utf32le_bytes + kicad_parser.find_matching_paren
  non-ASCII parity, lone surrogates (M1), local _memo race guard (L1), and
  explicit native invocation check (L2).
- Rust topology_split_layer_segs_rs & topology_cluster_endpoints_rs exact parity
  with Python via_reduce._build_net_topology, including H2 1-ULP hypot ambiguity
  bailout (0.341 - 0.141, 0.15), M2 np.float32 width fallback, M3 bounded pair
  deduplication, and explicit native + legacy fallback assertions (L2).
- beautify_jog_consolidation via AABB boundary witness (H1).
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in (os.path.join(ROOT, "py_router"), os.path.join(ROOT, "rust_router")):
    if d not in sys.path:
        sys.path.insert(0, d)

import numpy as np
import grid_router
import kicad_parser
import via_reduce
from kicad_parser import BoardInfo, PCBData, Segment, Via, Pad, Net
from routing_config import GridRouteConfig
from beautify_jog import beautify_jog_consolidation


class TestWave63Utf32SexprAndTopologyKernels(unittest.TestCase):
    def test_find_matching_paren_non_ascii_and_surrogates_m1_l1_l2(self):
        # L2: verify native UTF-32-LE kernel is actually present and invoked
        self.assertIsNotNone(kicad_parser._rust_find_matching_paren_utf32le_bytes)
        samples = [
            '(kicad_pcb (module "10µF ±5% \\"(Ω)\\"" (pad "A°" (at 1 2))) (net 1 "GND"))',
            '(gr_text "🔥(not_a_paren)\\\\" (effects (font (size 1 1))))',
            '(unterminated "µF ( still open)',
            '(nested (α (β (γ "δ ) ε"))))',
            '(' + '\ud800' + ')z',          # Codex M1: lone surrogate inside parens
            '()z' + '\ud800',               # Codex M1: lone surrogate after matching paren
            '(ascii_only (pad "1" (at 0 0)))',
        ]
        orig_a = kicad_parser._rust_find_matching_paren_ascii_bytes
        orig_u = kicad_parser._rust_find_matching_paren_utf32le_bytes
        called_u = [0]

        def _counting_u(buf, idx):
            called_u[0] += 1
            return orig_u(buf, idx)

        try:
            for s in samples:
                for idx in range(len(s) + 2):
                    if idx < len(s) and s[idx] != '(' and idx not in (0, len(s), len(s) + 1):
                        continue
                    kicad_parser._rust_find_matching_paren_ascii_bytes = None
                    kicad_parser._rust_find_matching_paren_utf32le_bytes = None
                    ref = kicad_parser.find_matching_paren(s, idx)

                    kicad_parser._rust_find_matching_paren_ascii_bytes = orig_a
                    kicad_parser._rust_find_matching_paren_utf32le_bytes = _counting_u
                    got_out = kicad_parser.find_matching_paren(s, idx)
                    self.assertEqual(got_out, ref, f"outside mismatch s={s!r} idx={idx}")

                    old_memo = kicad_parser._PARSE_MEMO
                    kicad_parser._PARSE_MEMO = {"live": {}}
                    try:
                        got_in = kicad_parser.find_matching_paren(s, idx)
                    finally:
                        kicad_parser._PARSE_MEMO = old_memo
                    self.assertEqual(got_in, ref, f"memo mismatch s={s!r} idx={idx}")

            self.assertGreater(called_u[0], 0, "UTF-32-LE Rust fast path was never invoked!")
            with self.assertRaises(ValueError):
                grid_router.find_matching_paren_utf32le_bytes(b"\x28\x00\x00", 0)
        finally:
            kicad_parser._rust_find_matching_paren_ascii_bytes = orig_a
            kicad_parser._rust_find_matching_paren_utf32le_bytes = orig_u

    def test_build_net_topology_rust_vs_python_parity_and_invocation_l2(self):
        # L2: verify both native Rust topology kernels are present and actually return non-None
        self.assertIsNotNone(via_reduce._rust_topo_split_layer_segs)
        self.assertIsNotNone(via_reduce._rust_topo_cluster_endpoints)
        segs = [
            Segment(start_x=0.0, start_y=0.0, end_x=10.0, end_y=0.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=5.0, start_y=-3.0, end_x=5.0, end_y=3.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=2.0, start_y=0.0, end_x=2.0, end_y=4.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=2.0, start_y=4.0, end_x=8.0, end_y=4.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=8.0, start_y=4.0, end_x=8.0, end_y=0.12, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=5.0, start_y=0.0, end_x=5.0, end_y=6.0, width=0.25, layer="B.Cu", net_id=1),
            Segment(start_x=5.0, start_y=6.0, end_x=8.0, end_y=6.0, width=0.25, layer="B.Cu", net_id=1),
            Segment(start_x=8.0, start_y=6.0, end_x=8.0, end_y=4.0, width=0.25, layer="B.Cu", net_id=1),
        ]
        vias = [
            Via(x=5.0, y=0.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=8.0, y=4.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1),
        ]
        pads = [
            Pad(component_ref="U1", pad_number="1", global_x=0.0, global_y=0.0, local_x=0.0, local_y=0.0,
                size_x=1.0, size_y=1.0, shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1"),
            Pad(component_ref="U1", pad_number="2", global_x=10.0, global_y=0.0, local_x=0.0, local_y=0.0,
                size_x=1.0, size_y=1.0, shape="rect", pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1"),
        ]
        orig_sp = via_reduce._rust_topo_split_layer_segs
        orig_cl = via_reduce._rust_topo_cluster_endpoints
        hits = {"sp": 0, "cl": 0}

        def _wrap_sp(*a):
            r = orig_sp(*a)
            if r is not None:
                hits["sp"] += 1
            return r

        def _wrap_cl(*a):
            r = orig_cl(*a)
            if r is not None:
                hits["cl"] += 1
            return r

        try:
            via_reduce._rust_topo_split_layer_segs = _wrap_sp
            via_reduce._rust_topo_cluster_endpoints = _wrap_cl
            got_rs = via_reduce._build_net_topology(segs, vias, pads, ["F.Cu", "B.Cu"])
            self.assertGreater(hits["sp"], 0)
            self.assertGreater(hits["cl"], 0)

            via_reduce._rust_topo_split_layer_segs = None
            via_reduce._rust_topo_cluster_endpoints = None
            got_py = via_reduce._build_net_topology(segs, vias, pads, ["F.Cu", "B.Cu"])
        finally:
            via_reduce._rust_topo_split_layer_segs = orig_sp
            via_reduce._rust_topo_cluster_endpoints = orig_cl

        self.assertEqual(got_rs, got_py)
        self.assertGreater(got_rs[0], 0)
        self.assertEqual(got_rs[1], 1)

    def test_h2_m2_m3_hypot_boundary_bailout_float32_width_and_pair_cap(self):
        # Codex H2 Witness A: Pass 2b boundary (0.341 - 0.141, 0.15), touch_r = 0.25
        segs_a = [
            Segment(start_x=0.0, start_y=0.0, end_x=0.141, end_y=0.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=0.341, start_y=0.15, end_x=1.0, end_y=0.15, width=0.25, layer="F.Cu", net_id=1),
        ]
        # Rust clustering kernel must return None on this exact 1-ULP boundary tie -> Python fallback matches!
        self.assertIsNone(
            grid_router.topology_cluster_endpoints_rs(
                [0.0, 0.141, 0.341, 1.0], [0.0, 0.0, 0.15, 0.15],
                [0, 0, 0, 0], [0.125, 0.125, 0.125, 0.125], [0.141, 0.659], 0.05,
            )
        )
        # Codex H2 Witness B: T-junction split boundary
        segs_b = [
            Segment(start_x=0.0, start_y=0.188, end_x=0.282, end_y=-0.188, width=0.46, layer="F.Cu", net_id=1),
            Segment(start_x=0.341, start_y=0.15, end_x=1.341, end_y=0.15, width=0.2, layer="F.Cu", net_id=1),
        ]
        self.assertIsNone(
            grid_router.topology_split_layer_segs_rs(
                [(0.0, 0.188, 0.282, -0.188, 0.23), (0.341, 0.15, 1.341, 0.15, 0.1)], [], 0.05
            )
        )
        # Codex M2: np.float32 widths must match pure-Python fallback identically
        segs_f32 = [
            Segment(start_x=-1.0, start_y=0.0, end_x=0.0, end_y=0.0, width=np.float32(0.25), layer="F.Cu", net_id=1),
            Segment(start_x=0.3, start_y=0.0, end_x=1.0, end_y=0.0, width=np.float32(0.35), layer="F.Cu", net_id=1),
        ]
        orig_sp = via_reduce._rust_topo_split_layer_segs
        orig_cl = via_reduce._rust_topo_cluster_endpoints
        try:
            for case_segs in (segs_a, segs_b, segs_f32):
                got_rs = via_reduce._build_net_topology(case_segs, [], [], ["F.Cu", "B.Cu"])
                via_reduce._rust_topo_split_layer_segs = None
                via_reduce._rust_topo_cluster_endpoints = None
                got_py = via_reduce._build_net_topology(case_segs, [], [], ["F.Cu", "B.Cu"])
                via_reduce._rust_topo_split_layer_segs = orig_sp
                via_reduce._rust_topo_cluster_endpoints = orig_cl
                self.assertEqual(got_rs, got_py)
        finally:
            via_reduce._rust_topo_split_layer_segs = orig_sp
            via_reduce._rust_topo_cluster_endpoints = orig_cl

        # Codex M3: 1000 identical long overlapping segments hits bounded probe cap and returns None safely
        many_segs = [(0.5, 0.5, 2999.0, 0.5, 0.1)] * 1000
        self.assertIsNone(grid_router.topology_split_layer_segs_rs(many_segs, [], 0.05))

    def test_h1_beautify_jog_via_aabb_1ulp_boundary_blocks_span(self):
        # Codex H1 exact witness: _vy=0.516, _ry1=0.141, _vr=0.25, _rwh=0.1 -> _vlim=0.375
        bi = BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"],
                       board_bounds=(0.0, -5.0, 25.0, 10.0))
        pts = [(10.0, 0.041), (11.0, 0.141), (12.0, 0.141), (13.0, 0.041)]
        segs = [
            Segment(start_x=pts[k][0], start_y=pts[k][1], end_x=pts[k + 1][0], end_y=pts[k + 1][1],
                    width=0.2, layer="F.Cu", net_id=1)
            for k in range(3)
        ]
        vias = [
            Via(x=10.0, y=0.041, size=0.45, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=13.0, y=0.041, size=0.45, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=11.5, y=0.516, size=0.50, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1),
        ]
        pcb = PCBData(board_info=bi, footprints={}, nets={1: Net(1, "N1")},
                      segments=segs, vias=vias, pads_by_net={}, zones=[])
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15,
                              via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"])
        rem, add = beautify_jog_consolidation(pcb, cfg)
        self.assertEqual(len(rem), 0)
        self.assertEqual(len(add), 0)

    def test_topology_rust_guards_return_none_on_non_finite(self):
        self.assertIsNone(
            grid_router.topology_split_layer_segs_rs(
                [(0.0, 0.0, float("nan"), 1.0, 0.1)], [], 0.05
            )
        )
        self.assertIsNone(
            grid_router.topology_cluster_endpoints_rs(
                [0.0, 1.0], [0.0, float("inf")], [0, 0], [0.1, 0.1], [1.0], 0.05
            )
        )


if __name__ == "__main__":
    unittest.main()

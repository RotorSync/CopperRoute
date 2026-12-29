"""Bit-exact parity, speed, and regression tests for Wave 32 + Issue #28.

Covers:
  - 32A-1: points_in_polygon_mask_rs exact parity vs NumPy reference across concave,
           convex, on-edge, outside-bbox, empty, non-contiguous, and degenerate polygons (n=0,1,2,3)
  - 32A-2: query_zone_components_batch_rs exact parity vs ZoneFillModel.query_component
           including H1 witness (cell=0.05, size=0.7), conservative=False/True,
           negative fractional coords (-0.5 -> cell 0), tie-breaking to smallest label,
           out-of-bounds (-1 -> None), masked-out points, non-contiguous Fortran label views,
           negative/NaN sizes, and end-to-end check_net_connectivity Rust dispatch
  - 32B:   plane_fill_model._cached_model fast board-digest cache hit + invalidation on
           in-place segment, via, pad (M1), graphic_circle, and graphic_kind mutations
  - 32C:   kicad_oracle._net_track_components memoization hit + invalidation on copper edits
  - #28:   kicad_oracle._strip_non_target_nets_for_drc (arcs, bare nets, KiCad-10 named nets,
           nested footprint zones, escaped backslashes/quotes, quoted literal text) +
           fake kicad-cli focused DRC recovery test (H2 same-stem .kicad_pro/.kicad_dru,
           M2 target-only merge & no memo on failed focus)
"""

import json
import os
import stat
import sys
import tempfile
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
import check_connected as cc
import plane_fill_model as pfm
import kicad_oracle as ko
from kicad_parser import PCBData, BoardInfo, Segment, Via, Zone, Net, Pad


class TestWave32PlaneConnectivitySpeed(unittest.TestCase):
    def test_32a1_points_in_polygon_mask_rs_parity_and_edges(self):
        self.assertIsNotNone(cc._RUST_PIPM)
        rng = np.random.default_rng(42)
        poly_l = [(0.0, 0.0), (10.0, 0.0), (10.0, 4.0), (4.0, 4.0), (4.0, 10.0), (0.0, 10.0)]
        xs = np.concatenate([
            rng.uniform(-2.0, 12.0, size=500),
            np.array([0.0, 4.0, 10.0, 2.0, 6.0, -0.5, 5.0, float("nan"), float("inf")]),
        ])
        ys = np.concatenate([
            rng.uniform(-2.0, 12.0, size=500),
            np.array([0.0, 4.0, 10.0, 2.0, 6.0, 0.0, 5.0, 1.0, 1.0]),
        ])
        orig = cc._RUST_PIPM
        for poly in (
            poly_l,
            [],
            [(0.0, 0.0)],
            [(0.0, 0.0), (5.0, 5.0)],
            [(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)],  # collinear n=3
        ):
            m_rs = cc.points_in_polygon_mask(xs, ys, poly)
            try:
                cc._RUST_PIPM = None
                m_py = cc.points_in_polygon_mask(xs, ys, poly)
            finally:
                cc._RUST_PIPM = orig
            self.assertTrue(np.array_equal(m_rs, m_py), f"Mismatch for poly len={len(poly)}")

        # Non-contiguous slices & empty arrays
        m_nc = cc.points_in_polygon_mask(xs[::2], ys[::2], poly_l)
        m_full = cc.points_in_polygon_mask(xs, ys, poly_l)
        self.assertTrue(np.array_equal(m_nc, m_full[::2]))
        self.assertEqual(len(cc.points_in_polygon_mask([], [], poly_l)), 0)

    def test_32a2_query_zone_components_batch_rs_parity_and_h1_witness(self):
        self.assertIsNotNone(cc._RUST_QUERY_ZONE_COMPS)
        # H1 audit witness: cell=0.05, size=0.7 -> Python ceil(0.35 / 0.05) + 1 = 8 (NOT 9!)
        h1_lbl = np.zeros((30, 30), dtype=np.int32)
        h1_lbl[10, 19] = 1  # exactly 9 cells away from (10, 10): must return 0!
        h1_got = grid_router.query_zone_components_batch_rs(
            h1_lbl, 0.0, 0.0, 0.05, False,
            np.array([0.525]), np.array([0.525]), np.array([0.7]), None,
        )
        self.assertEqual(int(h1_got[0]), 0)
        h1_lbl[10, 18] = 2  # exactly 8 cells away: must return 2!
        h1_got2 = grid_router.query_zone_components_batch_rs(
            h1_lbl, 0.0, 0.0, 0.05, False,
            np.array([0.525]), np.array([0.525]), np.array([0.7]), None,
        )
        self.assertEqual(int(h1_got2[0]), 2)

        rng = np.random.default_rng(123)
        labels = np.zeros((40, 35), dtype=np.int32)
        labels[5:12, 5:12] = 1
        labels[20:28, 10:18] = 2
        labels[20:24, 22:26] = 3
        labels[0, 0] = 4  # tests negative fractional coord (-0.5 -> int(-0.5) == 0!)
        # Non-contiguous Fortran-order view
        labels_f = np.asfortranarray(labels)
        self.assertFalse(labels_f.flags.c_contiguous)

        class _MockZM:
            ok = True
            x0 = 10.0
            y0 = 20.0
            cell = 0.5
            nx = 40
            ny = 35
            conservative = False
            query_component = pfm.ZoneFillModel.query_component

        zm = _MockZM()
        zm.labels = labels

        xs = np.concatenate([
            rng.uniform(8.0, 32.0, size=300),
            np.array([9.75, 9.5, 9.49, 10.0, 12.5, 19.9, 25.0, float("nan")]),
        ])
        ys = np.concatenate([
            rng.uniform(18.0, 40.0, size=300),
            np.array([19.75, 19.5, 19.49, 20.0, 22.5, 29.9, 30.0, 22.0]),
        ])
        sizes = np.concatenate([
            rng.choice([0.0, 0.2, 0.4, 1.0, 2.5], size=300),
            np.array([0.0, 0.0, 0.0, -1.0, float("nan"), 0.4, 1.5, 0.2]),
        ])
        mask = rng.random(len(xs)) > 0.2

        for cons in (False, True):
            zm.conservative = cons
            for lbl_arr in (labels, labels_f):
                got = grid_router.query_zone_components_batch_rs(
                    lbl_arr, zm.x0, zm.y0, zm.cell, cons, xs, ys, sizes, mask
                )
                for k in range(len(xs)):
                    if not mask[k] or np.isnan(xs[k]):
                        self.assertEqual(int(got[k]), -1)
                        continue
                    exp = zm.query_component(float(xs[k]), float(ys[k]), size=float(sizes[k]))
                    exp_i = -1 if exp is None else int(exp)
                    self.assertEqual(int(got[k]), exp_i)

        # Tie-breaking to smallest positive label at equal distance
        t_lbl = np.zeros((11, 11), dtype=np.int32)
        t_lbl[5, 3] = 7
        t_lbl[5, 7] = 3
        t_lbl[3, 5] = 5
        got_t = grid_router.query_zone_components_batch_rs(
            t_lbl, 0.0, 0.0, 1.0, False,
            np.array([5.5]), np.array([5.5]), np.array([4.0]), None,
        )
        self.assertEqual(int(got_t[0]), 3)

        # End-to-end check_net_connectivity integration test confirming Rust batch path runs
        bi = BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 20.0, 20.0))
        z = Zone(net_id=1, net_name="GND", layer="B.Cu",
                 polygon=[(1.0, 1.0), (19.0, 1.0), (19.0, 19.0), (1.0, 19.0)],
                 clearance=0.2, min_thickness=0.2)
        p1 = Pad(global_x=4.0, global_y=4.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
                 shape="rect", layers=["B.Cu"], net_id=1, net_name="GND", pad_number="1", component_ref="U1")
        p2 = Pad(global_x=16.0, global_y=16.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
                 shape="rect", layers=["B.Cu"], net_id=1, net_name="GND", pad_number="2", component_ref="U2")
        pcb = PCBData(board_info=bi, nets={1: Net(1, "GND")}, footprints={}, vias=[], segments=[],
                      pads_by_net={1: [p1, p2]}, zones=[z])
        called = []
        orig_qc = cc._RUST_QUERY_ZONE_COMPS
        def _spy(*a, **kw):
            called.append(True)
            return orig_qc(*a, **kw)
        cc._RUST_QUERY_ZONE_COMPS = _spy
        try:
            res_rs = cc.check_net_connectivity(1, [], [], [p1, p2], [z], pcb_data=pcb)
        finally:
            cc._RUST_QUERY_ZONE_COMPS = orig_qc
        self.assertTrue(called, "check_net_connectivity did not invoke Rust query_zone_components_batch_rs!")
        self.assertTrue(res_rs["connected"])

    def test_32b_cached_model_fast_digest_hit_and_invalidation(self):
        bi = BoardInfo(
            layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 20.0, 20.0),
        )
        zone = Zone(
            net_id=1, net_name="GND", layer="B.Cu",
            polygon=[(1.0, 1.0), (19.0, 1.0), (19.0, 19.0), (1.0, 19.0)],
            clearance=0.2, min_thickness=0.2,
        )
        seg = Segment(start_x=5.0, start_y=5.0, end_x=15.0, end_y=5.0, width=0.3, layer="B.Cu", net_id=2)
        via = Via(x=10.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
        p_sig = Pad(global_x=7.0, global_y=12.0, local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
                    shape="rect", layers=["B.Cu"], net_id=2, net_name="SIG", pad_number="1", component_ref="U1")
        pcb = PCBData(
            board_info=bi,
            nets={1: Net(1, "GND"), 2: Net(2, "SIG")},
            footprints={}, vias=[via], segments=[seg], pads_by_net={2: [p_sig]}, zones=[zone],
        )
        m1 = pfm.get_zone_model(pcb, zone)
        self.assertIsNotNone(m1)
        self.assertIsNotNone(getattr(m1, "_fast_board_sig", None))
        # Second call hits fast digest and returns exact same model object
        self.assertIs(pfm.get_zone_model(pcb, zone), m1)

        # In-place segment mutation invalidates and matches fresh ZoneFillModel
        seg.end_y = 15.0
        m2 = pfm.get_zone_model(pcb, zone)
        self.assertIsNot(m2, m1)
        fresh = pfm.ZoneFillModel(pcb, zone)
        self.assertTrue(np.array_equal(m2.labels, fresh.labels))

        # In-place via mutation invalidates
        via.x = 12.0
        m3 = pfm.get_zone_model(pcb, zone)
        self.assertIsNot(m3, m2)

        # In-place pad mutation invalidates (M1 audit fix!)
        p_sig.global_x = 14.0
        m4 = pfm.get_zone_model(pcb, zone)
        self.assertIsNot(m4, m3)

        # graphic_kind & graphic_circle mutations change fast_copper_geom_digest
        d0 = grid_router.fast_copper_geom_digest([seg], [via])
        seg.graphic_kind = "circle"
        d1 = grid_router.fast_copper_geom_digest([seg], [via])
        self.assertNotEqual(d0, d1)
        seg.graphic_circle = (10.0, 10.0, 2.0)
        d2 = grid_router.fast_copper_geom_digest([seg], [via])
        self.assertNotEqual(d1, d2)

    def test_32c_net_track_components_memo_hit_and_invalidation(self):
        bi = BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"])
        s1 = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        s2 = Segment(start_x=10.0, start_y=0.0, end_x=15.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        pcb = PCBData(board_info=bi, nets={1: Net(1, "GND")}, footprints={}, vias=[], segments=[s1, s2], pads_by_net={})
        r1 = ko._net_track_components(pcb, 1)
        r2 = ko._net_track_components(pcb, 1)
        self.assertIs(r1, r2)  # exact cache hit
        # Adding bridging segment invalidates cache
        s3 = Segment(start_x=5.0, start_y=0.0, end_x=10.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
        pcb.segments.append(s3)
        r3 = ko._net_track_components(pcb, 1)
        self.assertIsNot(r3, r1)
        self.assertEqual(r3[0][0], r3[0][1])  # now same component

    def test_32c_issue28_strip_comprehensive_and_focused_drc_recovery(self):
        # H4, H5, H6, L4 comprehensive S-expression strip test
        sample = r'''(kicad_pcb (version 20240108)
  (net 0 "")
  (net 1 "GND")
  (net 2 "/GPIO22\\I2C1_SDA")
  (net 3 "SIG_OPEN")
  (footprint "R_0603" (layer "F.Cu") (at 10 10)
    (fp_text user "(net 3) (segment (net 3))" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at -0.8 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND"))
    (pad "2" smd rect (at 0.8 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "/GPIO22\\I2C1_SDA"))
    (pad "3" smd rect (at 1.6 0) (size 0.8 0.8) (layers "F.Cu") (net 3 "SIG_OPEN"))
    (pad "4" smd rect (at 2.4 0) (size 0.8 0.8) (layers "F.Cu") (net 3 SIG_OPEN))
    (pad "5" smd rect (at 3.2 0) (size 0.8 0.8) (layers "F.Cu") (net "SIG_OPEN"))
    (zone (net 3) (net_name "SIG_OPEN") (layer "F.Cu")
      (polygon (pts (xy 0 0) (xy 2 0) (xy 2 2) (xy 0 2)))
    )
  )
  (segment (start 1 1) (end 2 2) (width 0.16) (layer "F.Cu") (net 3))
  (segment (start 3 3) (end 4 4) (width 0.16) (layer "F.Cu") (net 1))
  (arc (start 1 1) (mid 2 2) (end 3 1) (width 0.16) (layer "F.Cu") (net 3))
  (via (at 5 5) (size 0.45) (drill 0.25) (layers "F.Cu" "B.Cu") (net 3))
  (gr_line (start 0 0) (end 1 1) (layer "F.Cu") (net 3))
  (zone (net 3) (net_name "SIG_OPEN") (layer "B.Cu")
    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
    (filled_polygon (layer "B.Cu") (pts (xy 1 1) (xy 9 1) (xy 9 9) (xy 1 9)))
  )
)
'''
        stripped = ko._strip_non_target_nets_for_drc(sample, {"GND", r"/GPIO22\I2C1_SDA"})
        # Literal quoted text untouched (L4)
        self.assertIn('(fp_text user "(net 3) (segment (net 3))"', stripped)
        # Escaped backslash target net preserved (H6)
        self.assertIn(r'(net 2 "/GPIO22\\I2C1_SDA")', stripped)
        # Target GND preserved
        self.assertIn('(net 1 "GND")', stripped)
        self.assertIn('(segment (start 3 3) (end 4 4) (width 0.16) (layer "F.Cu") (net 1))', stripped)
        # Non-target pad forms, seg, arc, via, gr_line stripped (H4)
        self.assertIn('(pad "3" smd rect (at 1.6 0) (size 0.8 0.8) (layers "F.Cu") (net 0 ""))', stripped)
        self.assertIn('(pad "4" smd rect (at 2.4 0) (size 0.8 0.8) (layers "F.Cu") (net 0 ""))', stripped)
        self.assertIn('(pad "5" smd rect (at 3.2 0) (size 0.8 0.8) (layers "F.Cu") (net ""))', stripped)
        self.assertIn('(segment (start 1 1) (end 2 2) (width 0.16) (layer "F.Cu") (net 0))', stripped)
        self.assertIn('(arc (start 1 1) (mid 2 2) (end 3 1) (width 0.16) (layer "F.Cu") (net 0))', stripped)
        self.assertIn('(via (at 5 5) (size 0.45) (drill 0.25) (layers "F.Cu" "B.Cu") (net 0))', stripped)
        self.assertIn('(gr_line (start 0 0) (end 1 1) (layer "F.Cu") (net 0))', stripped)
        # BOTH nested footprint zone (H5) AND top-level zone preserved verbatim!
        self.assertIn('(zone (net 3) (net_name "SIG_OPEN") (layer "F.Cu")', stripped)
        self.assertIn('(zone (net 3) (net_name "SIG_OPEN") (layer "B.Cu")', stripped)

        # Fake kicad-cli end-to-end test for #28: 499 capped items -> focused recovery with same-stem .kicad_pro!
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "board.kicad_pcb")
            pro_path = os.path.join(td, "board.kicad_pro")
            with open(pcb_path, "w") as fh:
                fh.write(sample)
            with open(pro_path, "w") as fh:
                json.dump({"board": {"design_settings": {"rule_severities": {}}}}, fh)
            fake_cli = os.path.join(td, "fake_kicad_cli.py")
            with open(fake_cli, "w") as fh:
                fh.write("""#!/usr/bin/env python3
import json, os, sys
if '--help' in sys.argv:
    print('--refill-zones')
    sys.exit(0)
pcb = sys.argv[3]
out = sys.argv[sys.argv.index('-o') + 1]
stem = os.path.splitext(pcb)[0]
assert os.path.isfile(stem + '.kicad_pro'), f'Missing same-stem .kicad_pro beside {pcb}!'
txt = open(pcb).read()
is_focused = '(pad "3" smd rect (at 1.6 0) (size 0.8 0.8) (layers "F.Cu") (net 0 ""))' in txt
if is_focused:
    assert '(net 3 "SIG_OPEN")' in txt, 'Top-level net table must stay intact'
    # Return target GND open + a stray non-target item (must be filtered out by M2!)
    items = [
        {"items": [
            {"description": "Pad 1 [GND] of U1 on F.Cu", "pos": {"x": 1.0, "y": 2.0}},
            {"description": "Pad 2 [GND] of U2 on B.Cu", "pos": {"x": 3.0, "y": 4.0}},
        ]},
        {"items": [
            {"description": "Pad 1 [SIG_OPEN] of U1 on F.Cu", "pos": {"x": 9.0, "y": 9.0}},
            {"description": "Pad 2 [SIG_OPEN] of U2 on B.Cu", "pos": {"x": 8.0, "y": 8.0}},
        ]},
    ]
else:
    # 499 capped non-target items (hiding GND!)
    items = [
        {"items": [
            {"description": f"Pad 1 [SIG_{i}] of U1 on F.Cu", "pos": {"x": float(i), "y": 0.0}},
            {"description": f"Pad 2 [SIG_{i}] of U2 on F.Cu", "pos": {"x": float(i), "y": 1.0}},
        ]}
        for i in range(499)
    ]
with open(out, 'w') as oh:
    json.dump({"unconnected_items": items}, oh)
sys.exit(5)
""")
            os.chmod(fake_cli, os.stat(fake_cli).st_mode | stat.S_IEXEC)
            ko._UNCONNECTED_MEMO.clear()
            links = ko.kicad_unconnected(pcb_path, fake_cli, target_nets={"GND"})
            self.assertIsNotNone(links)
            gnd_links = [l for l in links if l[0] == "GND"]
            sig_open_links = [l for l in links if l[0] == "SIG_OPEN"]
            self.assertEqual(len(gnd_links), 1)
            self.assertEqual(len(sig_open_links), 0)  # M2: non-target items from _u2 excluded!


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Wave 73 tests: GitHub #52 (plane cleanup / connectivity speedups) & #49 (width-ignoring dedup in clean_plane_copper)."""
import math
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))
import check_connected as cc
import plane_fill_model as pfm
import pcb_modification as pm
import beautify_stub_repair as bsr
from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Via, Zone, parse_kicad_pcb
from kicad_writer import generate_segment_sexpr


class TestWave73Issue49CleanupDedup(unittest.TestCase):
    """GitHub #49: compute_plane_copper_cleanup & clean_plane_copper width-ignoring dedup."""

    def _make_board(self, segs):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 30.0, 30.0),
            layers={0: "F.Cu", 1: "In1.Cu", 2: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
        )
        return PCBData(
            segments=list(segs),
            vias=[],
            board_info=bi,
            zones=[],
            pads_by_net={},
            nets={1: Net(net_id=1, name="GND")},
            footprints={},
        )

    def test_compute_plane_copper_cleanup_dedups_different_widths_and_preserves_locked(self):
        # Monkeypatch run_post_route_cleanup to inject known different-width connectors
        import cleanup_pipeline as cp
        s_wide_exist = Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.40, layer="F.Cu", net_id=1)
        s_narrow_unlocked = Segment(start_x=10.0, start_y=12.0, end_x=15.0, end_y=12.0, width=0.16, layer="F.Cu", net_id=1)
        s_narrow_locked = Segment(start_x=10.0, start_y=14.0, end_x=15.0, end_y=14.0, width=0.16, layer="F.Cu", net_id=1, locked=True)
        pcb = self._make_board([s_wide_exist, s_narrow_unlocked, s_narrow_locked])

        # Injected connectors:
        # 1) narrower 0.16 on existing 0.40 (reversed endpoints) -> must be dropped
        c_narrow_on_wide = Segment(start_x=15.0, start_y=10.0, end_x=10.0, end_y=10.0, width=0.16, layer="F.Cu", net_id=1)
        # 2) wider 0.40 on existing unlocked 0.16 -> keep 0.40, strip existing 0.16
        c_wide_on_unlocked = Segment(start_x=10.0, start_y=12.0, end_x=15.0, end_y=12.0, width=0.40, layer="F.Cu", net_id=1)
        # 3) wider 0.40 on existing LOCKED 0.16 -> keep 0.40, NEVER strip locked 0.16
        c_wide_on_locked = Segment(start_x=10.0, start_y=14.0, end_x=15.0, end_y=14.0, width=0.40, layer="F.Cu", net_id=1)
        # 4) two brand-new connectors at same endpoints with 0.16 and 0.20 -> keep only 0.20
        c_new_16 = Segment(start_x=20.0, start_y=10.0, end_x=22.0, end_y=10.0, width=0.16, layer="F.Cu", net_id=1)
        c_new_20 = Segment(start_x=22.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.20, layer="F.Cu", net_id=1)
        # 5) non-finite connector -> rejected cleanly
        c_nan = Segment(start_x=float('nan'), start_y=1.0, end_x=2.0, end_y=1.0, width=0.20, layer="F.Cu", net_id=1)

        orig_run = cp.run_post_route_cleanup
        def fake_run(results, pcb_data, scope, cfg, **kwargs):
            results.append({'new_segments': [
                c_narrow_on_wide, c_wide_on_unlocked, c_wide_on_locked,
                c_new_16, c_new_20, c_nan,
            ]})
            return SimpleNamespace(input_strip_segments=[], input_strip_vias=[], counts={})

        cp.run_post_route_cleanup = fake_run
        try:
            delta = pm.compute_plane_copper_cleanup(pcb, ["GND"], clearance=0.15, grid_step=0.05)
        finally:
            cp.run_post_route_cleanup = orig_run

        conn_ids = {id(s) for s in delta.connectors}
        rm_ids = {id(s) for s in delta.segments_to_remove}
        self.assertNotIn(id(c_narrow_on_wide), conn_ids)
        self.assertIn(id(c_wide_on_unlocked), conn_ids)
        self.assertIn(id(s_narrow_unlocked), rm_ids)
        self.assertIn(id(c_wide_on_locked), conn_ids)
        self.assertNotIn(id(s_narrow_locked), rm_ids)
        self.assertNotIn(id(c_new_16), conn_ids)
        self.assertIn(id(c_new_20), conn_ids)
        self.assertNotIn(id(c_nan), conn_ids)

    def test_clean_plane_copper_file_roundtrip_strips_only_narrower_width(self):
        import cleanup_pipeline as cp
        pcb_text = (
            '(kicad_pcb (version 20240108) (generator "test")\n'
            '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))\n'
            '  (net 0 "")\n'
            '  (net 1 "GND")\n'
            '  (segment (start 10 12) (end 15 12) (width 0.16) (layer "F.Cu") (net 1) (uuid "00000000-0000-0000-0000-000000000001"))\n'
            '  (segment (start 10 10) (end 15 10) (width 0.40) (layer "F.Cu") (net 1) (uuid "00000000-0000-0000-0000-000000000002"))\n'
            ')\n'
        )
        orig_run = cp.run_post_route_cleanup
        def fake_run(results, pcb_data, scope, cfg, **kwargs):
            results.append({'new_segments': [
                Segment(start_x=10.0, start_y=12.0, end_x=15.0, end_y=12.0, width=0.40, layer="F.Cu", net_id=1),
                Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.16, layer="F.Cu", net_id=1),
            ]})
            return SimpleNamespace(input_strip_segments=[], input_strip_vias=[], counts={})

        with tempfile.TemporaryDirectory() as td:
            pfile = os.path.join(td, "board.kicad_pcb")
            with open(pfile, "w", encoding="utf-8") as f:
                f.write(pcb_text)
            cp.run_post_route_cleanup = fake_run
            try:
                pm.clean_plane_copper(pfile, ["GND"], clearance=0.15, grid_step=0.05)
            finally:
                cp.run_post_route_cleanup = orig_run
            parsed = parse_kicad_pcb(pfile)
            by_key = {}
            for s in parsed.segments:
                a = (round(s.start_x, 6), round(s.start_y, 6))
                b = (round(s.end_x, 6), round(s.end_y, 6))
                k = (s.net_id, s.layer, min(a, b), max(a, b))
                by_key.setdefault(k, []).append(round(s.width, 4))
            self.assertEqual(len(parsed.segments), 2)
            for k, ws in by_key.items():
                self.assertEqual(ws, [0.4], f"Expected single 0.40mm seg at {k}, got {ws}")


class TestWave73Issue52SpeedAndParity(unittest.TestCase):
    """GitHub #52: bit-exact parity for connectivity, immutable CopperView, _soft_joint_pairs,
    snap_stub_gaps, and scoped dangling endpoint scans."""

    def test_check_net_connectivity_zoned_rust_vs_python_parity(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 20.0, 20.0),
            layers={0: "F.Cu", 1: "In1.Cu", 2: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
        )
        z = Zone(net_id=1, net_name="GND", layer="In1.Cu",
                 polygon=[(1.0, 1.0), (19.0, 1.0), (19.0, 19.0), (1.0, 19.0)],
                 clearance=0.2, min_thickness=0.2)
        pads = [
            Pad(component_ref="U1", pad_number=str(i), global_x=3.0 + i * 3.0, global_y=5.0,
                local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8, shape="rect",
                pad_type="smd", layers=["F.Cu"], net_id=1, net_name="GND")
            for i in range(5)
        ]
        vias = [Via(x=3.0 + i * 3.0, y=6.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1) for i in range(4)]
        segs = [
            Segment(start_x=3.0 + i * 3.0, start_y=5.0, end_x=3.0 + i * 3.0, end_y=6.0, width=0.2, layer="F.Cu", net_id=1)
            for i in range(4)
        ]
        pcb = PCBData(segments=segs, vias=vias, board_info=bi, zones=[z], pads_by_net={1: pads},
                      nets={1: Net(net_id=1, name="GND")}, footprints={})
        r_rs = cc.check_net_connectivity(1, segs, vias, pads, [z], pcb_data=pcb)
        os.environ['KICAD_RUST_CONNECTIVITY'] = '0'
        try:
            r_py = cc.check_net_connectivity(1, segs, vias, pads, [z], pcb_data=pcb)
        finally:
            os.environ.pop('KICAD_RUST_CONNECTIVITY', None)
        self.assertEqual(r_rs['connected'], r_py['connected'])
        self.assertEqual(r_rs['num_components'], r_py['num_components'])
        self.assertEqual(len(r_rs['disconnected_pads']), len(r_py['disconnected_pads']))
        # Also verify non-copper non-graphic segment still bypasses Rust cleanly
        bad_seg = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=1.0, width=0.2, layer="F.SilkS", net_id=1)
        r_bad = cc.check_net_connectivity(1, segs + [bad_seg], vias, pads, [z], pcb_data=pcb)
        self.assertEqual(r_bad['num_components'], r_py['num_components'])

    def test_pour_trial_views_immutable_cv_avoids_repeat_digest_scans(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 15.0, 15.0),
            layers={0: "F.Cu", 1: "In1.Cu", 2: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
        )
        z = Zone(net_id=1, net_name="GND", layer="In1.Cu",
                 polygon=[(1.0, 1.0), (14.0, 1.0), (14.0, 14.0), (1.0, 14.0)],
                 clearance=0.2, min_thickness=0.2)
        s1 = Segment(start_x=2.0, start_y=2.0, end_x=5.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=1)
        pcb = PCBData(segments=[s1], vias=[], board_info=bi, zones=[z], pads_by_net={},
                      nets={1: Net(net_id=1, name="GND")}, footprints={})
        ncache = {}
        b_cv, t_cv = bsr._pour_trial_views(pcb, 1, [z], set(), [], ncache)
        self.assertIs(b_cv, t_cv)
        self.assertTrue(getattr(b_cv, '_pfm_immutable_view', False))

        # First lookup populates caches; subsequent 5 lookups must NOT re-invoke fast_copper_geom_digest
        calls = [0]
        orig_fcgd = pfm._PFM_FAST_COPPER_GEOM_DIGEST
        def counting_fcgd(segs_a, vias_a):
            calls[0] += 1
            return orig_fcgd(segs_a, vias_a)
        pfm._PFM_FAST_COPPER_GEOM_DIGEST = counting_fcgd
        try:
            m0 = pfm.get_zone_model(b_cv, z)
            c_after_first = calls[0]
            for _ in range(5):
                m_i = pfm.get_zone_model(b_cv, z)
                self.assertIs(m_i, m0)
            # Only 1 digest build on the second lookup to seed _pfm_digest_trust_cache, 0 after that
            self.assertLessEqual(calls[0] - c_after_first, 1)
        finally:
            pfm._PFM_FAST_COPPER_GEOM_DIGEST = orig_fcgd

    def test_soft_joint_pairs_pv_cache_bit_exact_including_nan(self):
        pads = [
            Pad(component_ref="U1", pad_number=str(i), global_x=float(i) * 2.0, global_y=0.0,
                local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8, shape="rect",
                pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1")
            for i in range(25)
        ]
        vias = [Via(x=float(i) * 2.0, y=5.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1) for i in range(20)]
        segs = [
            Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=12.05, start_y=10.0, end_x=14.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1),
            Segment(start_x=float('nan'), start_y=1.0, end_x=2.0, end_y=1.0, width=0.25, layer="F.Cu", net_id=1),
        ]
        pvc = {}
        r1 = pm._soft_joint_pairs(segs, vias, pads, _pv_cache=pvc)
        r2 = pm._soft_joint_pairs(segs, vias, pads, _pv_cache=pvc)
        ref = pm._soft_joint_pairs(segs, vias, pads)
        self.assertEqual(r1, ref)
        self.assertEqual(r2, ref)
        self.assertTrue(len(r1) >= 1)

    def test_scoped_dangling_endpoints_bit_exact_vs_unscoped(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 40.0, 40.0),
            layers={0: "F.Cu", 1: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
        )
        segs = [
            Segment(start_x=2.0, start_y=2.0, end_x=5.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=5.0, start_y=2.0, end_x=5.0, end_y=6.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2),
            Segment(start_x=12.0, start_y=10.0, end_x=12.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=2),
        ]
        pcb = PCBData(segments=segs, vias=[], board_info=bi, zones=[], pads_by_net={},
                      nets={1: Net(net_id=1, name="N1"), 2: Net(net_id=2, name="N2")}, footprints={})
        for fn in (bsr._dangling_endpoints_layered, bsr._dangling_ep_only_layered):
            full = [e for e in fn(pcb) if e[3] == 1]
            scoped = fn(pcb, scope_net_ids={1})
            self.assertEqual(scoped, full)

    def test_snap_stub_gaps_large_spatial_grid_parity(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 100.0, 100.0),
            layers={0: "F.Cu", 1: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
        )
        # >24 segments and >24 pads so both spatial grids engage
        segs = []
        pads = []
        for i in range(30):
            x = 5.0 + i * 3.0
            segs.append(Segment(start_x=x, start_y=10.0, end_x=x + 2.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1))
            pads.append(Pad(component_ref="U1", pad_number=str(i), global_x=x, global_y=20.0,
                            local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8, shape="rect",
                            pad_type="smd", layers=["F.Cu"], net_id=1, net_name="N1"))
        # Add one stub ending 0.10mm from pad 0 (gap < 1.5 * 0.25 = 0.375mm)
        segs.append(Segment(start_x=5.0, start_y=22.0, end_x=5.0, end_y=20.5, width=0.25, layer="F.Cu", net_id=1))
        pcb = PCBData(segments=segs, vias=[], board_info=bi, zones=[], pads_by_net={1: pads},
                      nets={1: Net(net_id=1, name="N1")}, footprints={})
        cfg = SimpleNamespace(clearance=0.15, grid_step=0.05)
        res = []
        n = pm.snap_stub_gaps(res, pcb, {1}, cfg)
        self.assertGreaterEqual(n, 1)



class TestWave73CodexAuditWitnesses(unittest.TestCase):
    """Witness tests for Wave 73 Codex audit findings (H1, H2, M1, L1, L2, L3)."""

    def test_h1_zoned_connectivity_overlapping_standard_pads_no_crash(self):
        bi = BoardInfo(
            board_bounds=(0.0, 0.0, 20.0, 20.0),
            layers={0: "F.Cu", 1: "In1.Cu", 2: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "B.Cu"],
        )
        z = Zone(net_id=1, net_name="GND", layer="In1.Cu",
                 polygon=[(1.0, 1.0), (19.0, 1.0), (19.0, 19.0), (1.0, 19.0)],
                 clearance=0.2, min_thickness=0.2)
        # Two overlapping 1x1mm standard F.Cu pads, centers 0.8mm apart -> triggers pad_pad_cands
        p1 = Pad(component_ref="U1", pad_number="1", global_x=5.0, global_y=5.0,
                 local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
                 pad_type="smd", layers=["F.Cu"], net_id=1, net_name="GND")
        p2 = Pad(component_ref="U1", pad_number="2", global_x=5.8, global_y=5.0,
                 local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
                 pad_type="smd", layers=["F.Cu"], net_id=1, net_name="GND")
        pcb = PCBData(segments=[], vias=[], board_info=bi, zones=[z], pads_by_net={1: [p1, p2]},
                      nets={1: Net(net_id=1, name="GND")}, footprints={})
        r = cc.check_net_connectivity(1, [], [], [p1, p2], [z], pcb_data=pcb)
        self.assertTrue(r['connected'])
        self.assertEqual(r['num_components'], 1)

    def test_h2_snap_stub_gaps_sees_newly_added_connector(self):
        bi = BoardInfo(
            board_bounds=(-5.0, -5.0, 10.0, 10.0),
            layers={0: "F.Cu", 1: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
        )
        # Exact Codex H2 counterexample (width 0.175, default limit 0.2625):
        # A (-2,0)->(0,0), C (0.25,0)->(2,0), B (0.125,0.25)->(0.125,2)
        seg_a = Segment(start_x=-2.0, start_y=0.0, end_x=0.0, end_y=0.0, width=0.175, layer="F.Cu", net_id=1)
        seg_c = Segment(start_x=0.25, start_y=0.0, end_x=2.0, end_y=0.0, width=0.175, layer="F.Cu", net_id=1)
        seg_b = Segment(start_x=0.125, start_y=0.25, end_x=0.125, end_y=2.0, width=0.175, layer="F.Cu", net_id=1)
        pcb = PCBData(segments=[seg_a, seg_c, seg_b], vias=[], board_info=bi, zones=[], pads_by_net={},
                      nets={1: Net(net_id=1, name="N1")}, footprints={})
        cfg = SimpleNamespace(clearance=0.1, grid_step=0.05)
        res = []
        n = pm.snap_stub_gaps(res, pcb, {1}, cfg)
        # Both A->C AND B->(connector A-C) must snap (n >= 2)
        self.assertGreaterEqual(n, 2)

    def test_m1_in_pad_offset_unflashed_hole_not_falsely_rejected(self):
        # 1x1mm plated pad at (0,0), offset hole at (0.8, 0), drill 0.4mm, unflashed In1.Cu
        p = Pad(component_ref="J1", pad_number="1", global_x=0.0, global_y=0.0,
                local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="circle",
                pad_type="thru_hole", layers=["F.Cu", "B.Cu"], net_id=1, net_name="N1",
                drill=0.4, hole_x=0.8, hole_y=0.0, unconnected_layer_mode="remove_unconnected")
        self.assertTrue(bsr._in_pad(p, 0.85, 0.0, w=0.1, layer="In1.Cu", copper_layers=("F.Cu", "In1.Cu", "B.Cu")))

    def test_l1_in_own_pad_or_via_no_nameerror(self):
        bi = BoardInfo(board_bounds=(0.0, 0.0, 10.0, 10.0), layers={0: "F.Cu", 1: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"])
        v = Via(x=3.0, y=3.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
        pcb = PCBData(segments=[], vias=[v], board_info=bi, zones=[], pads_by_net={}, nets={1: Net(net_id=1, name="N1")}, footprints={})
        self.assertTrue(bsr._in_own_pad_or_via(pcb, 3.0, 3.0, 1, w=0.2, layer="F.Cu"))
        self.assertFalse(bsr._in_own_pad_or_via(pcb, 8.0, 8.0, 1, w=0.2, layer="F.Cu"))

    def test_l2_cold_pcb_model_populates_fast_board_sig(self):
        bi = BoardInfo(board_bounds=(0.0, 0.0, 10.0, 10.0), layers={0: "F.Cu", 1: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"])
        z = Zone(net_id=1, net_name="GND", layer="B.Cu",
                 polygon=[(0.5, 0.5), (9.5, 0.5), (9.5, 9.5), (0.5, 9.5)],
                 clearance=0.2, min_thickness=0.2)
        pcb = PCBData(segments=[], vias=[], board_info=bi, zones=[z], pads_by_net={}, nets={1: Net(net_id=1, name="GND")}, footprints={})
        m1 = pfm.get_zone_model(pcb, z)
        self.assertIsNotNone(getattr(m1, '_fast_board_sig', None))

if __name__ == '__main__':
    unittest.main()

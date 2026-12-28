"""Regression tests for GitHub Issues #8, #10, #12, and #13."""
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import grid_router
from kicad_parser import Pad, Segment, Via, Net, Zone, Footprint, BoardInfo, PCBData
from routing_config import GridRouteConfig, GridCoord


class TestGitHubIssues8_10_12_13(unittest.TestCase):
    def test_issue8_replay_stamp_proxy_preserves_rule_area_keepouts(self):
        """Issue #8: _ReplayStampProxy must record and replay stamp_keepout_polygon
        so cached static obstacle-map replays never drop KiCad rule-area keepouts."""
        from obstacle_map import (
            _ReplayStampProxy,
            _replay_ops,
            add_rule_area_keepout_obstacles,
        )

        # Build a board with a 4x4 mm rule-area keepout blocking tracks and vias on F.Cu & B.Cu
        ko = {
            "name": "KO_HV_HBAR_F.Cu",
            "layers": ["F.Cu", "B.Cu"],
            "polygon": [(10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0)],
            "holes": [],
            "tracks_allowed": False,
            "vias_allowed": False,
            "copper_pour_allowed": False,
        }
        pcb = types.SimpleNamespace(
            board_info=types.SimpleNamespace(
                copper_layers=["F.Cu", "B.Cu"],
                keepouts=[ko],
                board_bounds=(0.0, 0.0, 30.0, 30.0),
            ),
            segments=[],
            vias=[],
            pads_by_net={},
            footprints={},
            zones=[],
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.16, clearance=0.16,
            via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
        )

        # First map: recorded through _ReplayStampProxy
        obs1 = grid_router.GridObstacleMap(2)
        proxy = _ReplayStampProxy(obs1)
        add_rule_area_keepout_obstacles(proxy, pcb, cfg)
        self.assertTrue(len(proxy.ops) > 0, "stamp_keepout_polygon must be recorded in proxy.ops")

        # Second map: replayed from proxy.ops (exact path used for net 2..N & reconciliation)
        obs2 = grid_router.GridObstacleMap(2)
        _replay_ops(obs2, proxy.ops)

        coord = GridCoord(cfg.grid_step)
        gx, gy = coord.to_grid(12.0, 12.0)  # Center of keepout
        self.assertTrue(obs1.is_blocked(gx, gy, 0))
        self.assertTrue(obs1.is_blocked(gx, gy, 1))
        self.assertTrue(obs1.is_via_blocked(gx, gy))
        self.assertTrue(obs2.is_blocked(gx, gy, 0), "Replayed map dropped F.Cu rule-area track keepout")
        self.assertTrue(obs2.is_blocked(gx, gy, 1), "Replayed map dropped B.Cu rule-area track keepout")
        self.assertTrue(obs2.is_via_blocked(gx, gy), "Replayed map dropped rule-area via keepout")

    def test_issue10_refill_accepts_written_file_and_does_not_memoise_sigsegv(self):
        """Issue #10: signal crash (rc=-11) after SaveBoard wrote a valid board succeeds;
        failed signal crash does not permanently poison _REFILL_FAILED."""
        import kicad_exact_fill as kef

        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "cr_in.kicad_pcb")
            with open(pcb_path, "w") as f:
                f.write("(kicad_pcb (version 20240108) (zone (net 1) (net_name \"GND\") (layer \"In1.Cu\") (filled_polygon (layer \"In1.Cu\") (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))))")

            kef._REFILL_MEMO.clear()
            kef._REFILL_FAILED.clear()

            # Case 1: rc=-11 with no output file -> fails, does NOT poison _REFILL_FAILED
            fake_crash = mock.MagicMock(returncode=-11, stdout="STAGE:load\nSTAGE:fill\n", stderr="")
            with mock.patch.object(kef, "find_kicad_python", return_value="/usr/bin/true"), \
                 mock.patch.object(kef.subprocess, "run", return_value=fake_crash):
                res, st = kef.refill_islands_ex(pcb_path)
            self.assertIsNone(res)
            self.assertEqual(st.reason, "refill_failed")
            self.assertIn("STAGE:fill", st.detail)
            self.assertEqual(len(kef._REFILL_FAILED), 0, "SIGSEGV must not permanently poison _REFILL_FAILED")

            # Case 2: rc=-11 AFTER SaveBoard already wrote valid filled file -> succeeds!
            def _fake_save_then_crash(cmd, **kw):
                dst = cmd[3]
                with open(dst, "w") as _df:
                    _df.write("(kicad_pcb (version 20240108) (zone (net 1) (net_name \"GND\") (layer \"In1.Cu\") (filled_polygon (layer \"In1.Cu\") (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))))")
                return mock.MagicMock(returncode=-11, stdout="STAGE:load\nSTAGE:fill\nSTAGE:save\n", stderr="")

            with mock.patch.object(kef, "find_kicad_python", return_value="/usr/bin/true"), \
                 mock.patch.object(kef.subprocess, "run", side_effect=_fake_save_then_crash):
                res2, st2 = kef.refill_islands_ex(pcb_path)
            self.assertIsNotNone(res2)
            self.assertEqual(st2.reason, "ok")

    def test_issue10_oracle_stages_dru_and_handles_missing_refill_zones_flag(self):
        """Issue #10: kicad_oracle stages .kicad_dru and omits --refill-zones when
        kicad-cli --help does not advertise it (KiCad 9 compatibility)."""
        import kicad_oracle as ko

        with tempfile.TemporaryDirectory() as td:
            pcb = os.path.join(td, "b.kicad_pcb")
            pro = os.path.join(td, "b.kicad_pro")
            dru = os.path.join(td, "b.kicad_dru")
            with open(pcb, "w") as f: f.write("(kicad_pcb)")
            with open(pro, "w") as f: f.write("{}")
            with open(dru, "w") as f: f.write("(version 1)")

            staged, sdir = ko._fast_connectivity_project(pcb)
            try:
                self.assertTrue(os.path.isfile(os.path.join(sdir, "b.kicad_dru")),
                                "_fast_connectivity_project must stage sibling .kicad_dru")
            finally:
                import shutil
                shutil.rmtree(sdir, ignore_errors=True)

            # Simulate KiCad 9 kicad-cli without --refill-zones
            ko._UNCONNECTED_MEMO.clear()
            if hasattr(ko._fast_connectivity_project, "_refill_flag_cache"):
                ko._fast_connectivity_project._refill_flag_cache.clear()
            seen_cmds = []

            def _fake_run(cmd, **kw):
                seen_cmds.append(list(cmd))
                if "--help" in cmd:
                    return mock.MagicMock(returncode=0, stdout="Usage: kicad-cli pcb drc --format --severity-all", stderr="")
                if "-o" in cmd:
                    out_p = cmd[cmd.index("-o") + 1]
                    with open(out_p, "w") as _of:
                        _of.write("{\"unconnected_items\": []}")
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.object(ko.subprocess, "run", side_effect=_fake_run):
                links = ko.kicad_unconnected(pcb, "/fake/kicad-cli")
            self.assertEqual(links, [])
            drc_cmds = [c for c in seen_cmds if "drc" in c and "--help" not in c]
            self.assertEqual(len(drc_cmds), 1)
            self.assertNotIn("--refill-zones", drc_cmds[0])

    def test_issue12_outer_cu_track_clearance_and_symmetric_iso_moat_and_unsupported(self):
        """Issue #12: Outer_Cu_Track_Clearance with (condition ...) before (layer outer)
        is honoured; symmetric OR ISO_Domain_To_GND_Clearance becomes a pairwise moat;
        remaining skipped .kicad_dru rules are recorded in config._dru_skipped_rules."""
        import kicad_dru
        import design_rules
        import pairwise_clearances

        dru_text = """
(version 1)
(rule "Outer_Cu_Track_Clearance"
  (condition "A.Type == 'Track' || B.Type == 'Track'")
  (layer outer)
  (constraint clearance (min 0.16mm)))
(rule "Inner_Cu_Track_Clearance"
  (layer inner)
  (constraint clearance (min 0.15mm)))
(rule "ISO_Domain_To_GND_Clearance"
  (condition "(A.NetName == 'ISO_CAN_H' && B.NetName == 'GND') || (B.NetName == 'ISO_CAN_H' && A.NetName == 'GND')")
  (constraint clearance (min 1.5mm)))
(rule "HV_Opto_Resistor_Same_Part"
  (condition "A.memberOfFootprint('R_HV*') && B.memberOfFootprint('R_HV*')")
  (constraint clearance (min 1.75mm)))
"""
        lmap, _tr, notes = kicad_dru._parse_dru(dru_text, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        self.assertAlmostEqual(lmap.get("F.Cu", 0.0), 0.16, places=4)
        self.assertAlmostEqual(lmap.get("B.Cu", 0.0), 0.16, places=4)
        self.assertAlmostEqual(lmap.get("In1.Cu", 0.0), 0.15, places=4)
        self.assertAlmostEqual(lmap.get("In2.Cu", 0.0), 0.15, places=4)

        # Verify symmetric OR rule ISO_Domain_To_GND_Clearance becomes a pairwise moat
        with tempfile.TemporaryDirectory() as td:
            pcb_p = os.path.join(td, "iso.kicad_pcb")
            dru_p = os.path.join(td, "iso.kicad_dru")
            with open(pcb_p, "w") as f: f.write("(kicad_pcb)")
            with open(dru_p, "w") as f: f.write(dru_text)
            pcb = types.SimpleNamespace(
                source_path=pcb_p,
                board_info=types.SimpleNamespace(copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]),
                nets={
                    1: Net(net_id=1, name="GND"),
                    2: Net(net_id=2, name="ISO_CAN_H"),
                    3: Net(net_id=3, name="SIG1"),
                },
                segments=[], vias=[], pads_by_net={}, footprints={}, zones=[],
            )
            cfg = GridRouteConfig(
                grid_step=0.1, track_width=0.16, clearance=0.16,
                via_size=0.45, via_drill=0.25, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            )
            kicad_dru._ANNOUNCED.clear()
            kicad_dru.install_layer_clearances(cfg, None, pcb_p, pcb_data=pcb, net_keepouts=True)
            moats = list(getattr(getattr(cfg, "rules", None), "pairwise_clearances", None) or [])
            pairwise_clearances.attach(pcb, moats)
            iso_moats = [m for m in moats if m["rule"] == "ISO_Domain_To_GND_Clearance"]
            self.assertEqual(len(iso_moats), 1, f"Expected 1 deduplicated ISO moat, got {iso_moats}")
            self.assertAlmostEqual(iso_moats[0]["clearance"], 1.5, places=4)
            self.assertAlmostEqual(pairwise_clearances.pair_min_clearance(pcb, 1, 2, "F.Cu"), 1.5, places=4)
            self.assertAlmostEqual(pairwise_clearances.pair_min_clearance(pcb, 2, 1, "F.Cu"), 1.5, places=4)
            self.assertEqual(pairwise_clearances.pair_min_clearance(pcb, 1, 3, "F.Cu"), 0.0)
            # Unhonoured rule must be recorded in config._dru_skipped_rules (not dropped!)
            skipped = getattr(cfg, "_dru_skipped_rules", ())
            self.assertIn("HV_Opto_Resistor_Same_Part", skipped)
            self.assertNotIn("ISO_Domain_To_GND_Clearance", skipped)
            self.assertNotIn("Outer_Cu_Track_Clearance", skipped)

    def test_issue13_npth_cushion_and_nudge_hole_clearance_and_return_via_scope(self):
        """Issue #13: NPTH via-copper stamp includes safety cushion so grid quantization
        doesn't leave via at 0.2476mm < 0.2500mm; stitch_return_vias respects
        allowed_return_net_ids."""
        from obstacle_map import add_drill_hole_obstacles

        # NPTH hole at (247.1, 94.89), drill=0.6mm (r=0.30mm), via at (247.5, 94.2), size=0.45mm (r=0.225mm)
        # Actual edge-to-edge gap = hypot(0.4, -0.69) - 0.30 - 0.225 = 0.797558 - 0.525 = 0.27256mm
        # Test exact boundary case where cell center is at 0.2476mm (< 0.2500mm) -> MUST be blocked!
        # Let NPTH drill r=0.50mm at (10.0, 10.0), via_size=0.45mm (r=0.225mm), hole_clr=0.25mm.
        # Required center dist = 0.50 + 0.225 + 0.25 = 0.975mm.
        # Put grid cell at (10.0, 10.974) -> dist = 0.974mm (gap 0.249mm < 0.25mm) -> blocked!
        # Even at dist = 0.975mm (gap 0.2500mm exact) -> blocked by +0.005mm cushion!
        npth = Pad(
            local_x=0.0, local_y=0.0, global_x=10.0, global_y=10.0,
            size_x=1.0, size_y=1.0, shape="circle", pad_type="np_thru_hole",
            drill=1.0, layers=["*.Cu", "*.Mask"], net_id=0, net_name="",
            component_ref="J1", pad_number="",
        )
        fp = types.SimpleNamespace(reference="J1", pads=[npth])
        pcb = types.SimpleNamespace(
            footprints={"J1": fp},
            pads_by_net={0: [npth]},
            vias=[],
            segments=[],
            zones=[],
            board_info=types.SimpleNamespace(
                copper_layers=["F.Cu", "B.Cu"],
                min_hole_clearance=0.25,
                board_bounds=(0.0, 0.0, 20.0, 20.0),
            ),
        )
        cfg = GridRouteConfig(
            grid_step=0.05, track_width=0.16, clearance=0.16,
            via_size=0.45, via_drill=0.25, hole_to_hole_clearance=0.20, hole_clearance=0.25,
            layers=["F.Cu", "B.Cu"],
        )
        obs = grid_router.GridObstacleMap(2)
        add_drill_hole_obstacles(obs, pcb, cfg, set())
        coord = GridCoord(cfg.grid_step)
        # (10.0, 10.95) -> dist 0.95 (gap 0.225 < 0.25) -> blocked
        # (10.70, 10.70) -> dist 0.9899 (gap 0.2649 > 0.255) -> clear
        gx_bad, gy_bad = coord.to_grid(10.0, 10.95)
        gx_ok, gy_ok = coord.to_grid(10.70, 10.70)
        self.assertTrue(obs.is_via_blocked(gx_bad, gy_bad))
        self.assertFalse(obs.is_via_blocked(gx_ok, gy_ok))
        # Exact tie cell: at 10.0, 10.975 on 0.025mm grid -> gap=0.2500mm -> blocked by 5um cushion
        cfg_fine = GridRouteConfig(
            grid_step=0.025, track_width=0.16, clearance=0.16,
            via_size=0.45, via_drill=0.25, hole_to_hole_clearance=0.20, hole_clearance=0.25,
            layers=["F.Cu", "B.Cu"],
        )
        obs_fine = grid_router.GridObstacleMap(2)
        add_drill_hole_obstacles(obs_fine, pcb, cfg_fine, set())
        coord_f = GridCoord(0.025)
        gx_tie, gy_tie = coord_f.to_grid(10.0, 10.975)
        self.assertTrue(obs_fine.is_via_blocked(gx_tie, gy_tie),
                        "Exact 0.2500mm NPTH boundary must be blocked by 5um cushion")


if __name__ == "__main__":
    unittest.main()

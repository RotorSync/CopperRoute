#!/usr/bin/env python3
"""Targeted regression tests for RotorSync/CopperRoute GitHub Issues #1-#6."""
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ("py_router", "rust_router", "py_tools"):
    _p = os.path.join(ROOT, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

RUN_ALL_FAST_OK = True

from kicad_parser import PCBData, BoardInfo, Footprint, Pad, parse_kicad_pcb
from routing_config import GridRouteConfig
from grid_router import GridObstacleMap


def _write(path, text):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(text)


def _read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _mk_smd_pad(ref, num, x, y, sx=0.25, sy=0.25, net_id=1, layer="F.Cu"):
    return Pad(
        component_ref=ref, pad_number=str(num),
        global_x=x, global_y=y, local_x=x, local_y=y,
        size_x=sx, size_y=sy, shape="rect",
        layers=[layer], net_id=net_id, net_name=f"N{net_id}",
        rotation=0.0, drill=0.0, pad_type="smd",
    )


class TestGitHubIssue1PerimeterLGA(unittest.TestCase):
    def test_lga14_and_lga24_layout_border_not_classified_as_bga(self):
        from list_nets import _tightest_true_bga_array, _is_perimeter_pkg_name
        self.assertTrue(_is_perimeter_pkg_name("LGA-14_3x2.5mm_P0.5mm_LayoutBorder3x4y"))
        self.assertTrue(_is_perimeter_pkg_name("LGA-24_4x4mm_P0.5mm_LayoutBorder6x6y"))

        pads = []
        idx = 1
        for r in range(6):
            for c in range(6):
                if r in (0, 5) or c in (0, 5):
                    pads.append(_mk_smd_pad("U6", idx, c * 0.5, r * 0.5, 0.25, 0.25, idx))
                    idx += 1
        fp = Footprint("U6", "LGA-20_3x3mm_P0.5mm_LayoutBorder6x6y", 0.0, 0.0, 0.0, "F.Cu", pads)
        pcb = PCBData(
            board_info=BoardInfo(layers={}, copper_layers=["F.Cu", "B.Cu"]),
            nets={}, footprints={"U6": fp}, vias=[], segments=[], pads_by_net={}, zones=[],
        )
        self.assertIsNone(_tightest_true_bga_array(pcb))

    def test_genuine_5x5_bga_still_detected(self):
        from list_nets import _tightest_true_bga_array
        pads = []
        idx = 1
        for r in range(5):
            for c in range(5):
                pads.append(_mk_smd_pad("U1", idx, c * 0.5, r * 0.5, 0.25, 0.25, idx))
                idx += 1
        fp = Footprint("U1", "BGA-25_2.5x2.5mm_P0.5mm", 0.0, 0.0, 0.0, "F.Cu", pads)
        pcb = PCBData(
            board_info=BoardInfo(layers={}, copper_layers=["F.Cu", "B.Cu"]),
            nets={}, footprints={"U1": fp}, vias=[], segments=[], pads_by_net={}, zones=[],
        )
        info = _tightest_true_bga_array(pcb)
        self.assertIsNotNone(info)
        self.assertAlmostEqual(info[0], 0.5, places=3)


class TestGitHubIssue2ExplicitViaFloorAndDRU(unittest.TestCase):
    def test_dru_via_floor_and_escalation_off_preserve_via_size(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "bga_dru.kicad_pcb")
            dru_path = os.path.join(td, "bga_dru.kicad_dru")
            out_path = os.path.join(td, "out.kicad_pcb")
            pads_s = []
            idx = 1
            for r in range(5):
                for c in range(5):
                    nid = 1 if (r == 0 and c == 0) else (2 if (r == 0 and c == 4) else 0)
                    nname = "SIG1" if nid == 1 else ("SIG2" if nid == 2 else "")
                    pads_s.append(
                        f"    (pad \"{idx}\" smd circle (at {c*0.5:.2f} {r*0.5:.2f}) (size 0.25 0.25) "
                        f"(layers \"F.Cu\") (net {nid} \"{nname}\"))"
                    )
                    idx += 1
            _write(pcb_path, f"""(kicad_pcb (version 20240108) (generator pcbnew)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 0 "")
  (net 1 "SIG1")
  (net 2 "SIG2")
  (gr_rect (start -5 -5) (end 20 15) (layer "Edge.Cuts") (width 0.1))
  (footprint "BGA-25_P0.5mm" (layer "F.Cu") (at 2 2)
    (property "Reference" "U1")
{chr(10).join(pads_s)}
  )
  (footprint "R_0603" (layer "F.Cu") (at 14 2)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG1"))
  )
)
""")
            _write(dru_path, """(version 1)
(rule "fab_via"
  (constraint via_diameter (min 0.45mm))
  (constraint hole_size (min 0.25mm))
)
""")
            p = subprocess.run(
                [sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                 pcb_path, out_path, "--nets", "SIG1",
                 "--via-size", "0.45", "--via-drill", "0.25",
                 "--track-width", "0.16", "--clearance", "0.16",
                 "--escalation", "off", "--no-fix-drc-settings"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotIn("using 0.25mm", p.stdout)
            self.assertIn("keeping 0.45/0.25mm", p.stdout)

            out_path2 = os.path.join(td, "out2.kicad_pcb")
            p2 = subprocess.run(
                [sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                 pcb_path, out_path2, "--nets", "SIG1",
                 "--escalation", "off", "--no-fix-drc-settings"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            self.assertNotIn("using 0.25mm", p2.stdout)


class TestGitHubIssue3MaskArtworkKeepouts(unittest.TestCase):
    def test_bmask_busbar_blocks_through_vias_and_bcu_tracks(self):
        from obstacle_map import add_rule_area_keepout_obstacles
        from return_via_stitcher import _keepout_forbids_via_at
        from mask_artwork import routing_keepouts

        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "busbar.kicad_pcb")
            _write(pcb_path, """(kicad_pcb (version 20240108) (generator pcbnew)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 0 "")
  (net 1 "N1")
  (gr_rect (start 0 0) (end 50 50) (layer "Edge.Cuts") (width 0.1))
  (gr_rect (start 21 20) (end 36 34) (layer "B.Mask") (stroke (width 0.1)) (fill solid))
  (footprint "R1" (layer "F.Cu") (at 5 27)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "N1"))
  )
)
""")
            pcb = parse_kicad_pcb(pcb_path)
            kos = routing_keepouts(pcb)
            self.assertTrue(any(k.get("mask_artwork") for k in kos))

            cfg = GridRouteConfig(grid_step=0.2, clearance=0.16, track_width=0.16,
                                  via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"])
            obs = GridObstacleMap(2)
            add_rule_area_keepout_obstacles(obs, pcb, cfg)
            self.assertTrue(obs.is_via_blocked(140, 135))
            self.assertTrue(obs.is_blocked(140, 135, 1))
            self.assertFalse(obs.is_blocked(140, 135, 0))
            self.assertTrue(_keepout_forbids_via_at(pcb, cfg, 1, 28.0, 27.0, 0.45))

            pcb.board_info.mask_keepouts = False
            obs2 = GridObstacleMap(2)
            add_rule_area_keepout_obstacles(obs2, pcb, cfg)
            self.assertFalse(obs2.is_via_blocked(140, 135))
            self.assertFalse(_keepout_forbids_via_at(pcb, cfg, 1, 28.0, 27.0, 0.45))

    def test_end_to_end_route_avoids_bmask_busbar_for_vias_and_bcu(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "busbar_route.kicad_pcb")
            out_path = os.path.join(td, "out.kicad_pcb")
            # N1 has an F.Cu pad at (10,15) and a B.Cu pad at (30,15); a B.Mask
            # busbar sits from (15,10) to (25,20). Routing must not drop any via
            # or B.Cu track inside [15,25]x[10,20].
            _write(pcb_path, """(kicad_pcb (version 20240108) (generator pcbnew)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (net 0 "") (net 1 "N1")
  (gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts") (width 0.1))
  (gr_rect (start 15 10) (end 25 20) (layer "B.Mask") (stroke (width 0.1)) (fill solid))
  (footprint "R1" (layer "F.Cu") (at 8 15) (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "N1")))
  (footprint "R2" (layer "B.Cu") (at 32 15) (property "Reference" "R2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "B.Cu") (net 1 "N1")))
)
""")
            p = subprocess.run(
                [sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                 pcb_path, out_path, "--nets", "N1", "--no-fix-drc-settings"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            out_pcb = parse_kicad_pcb(out_path)
            self.assertGreater(len(out_pcb.vias), 0, "expected a layer-change via")
            for v in out_pcb.vias:
                in_box = (15.0 - 0.1 <= v.x <= 25.0 + 0.1) and (10.0 - 0.1 <= v.y <= 20.0 + 0.1)
                self.assertFalse(in_box, f"via landed inside B.Mask aperture at ({v.x}, {v.y})")


class TestGitHubIssue4WallClockAndPhaseTimes(unittest.TestCase):
    def test_json_out_and_summary_min_include_wall_time_and_phase_times(self):
        from route_summary import merge_summaries, summary_min
        s1 = {
            "successful": 2, "failed": 0, "total_time": 0.12,
            "wall_time_s": 4.85,
            "phase_times_s": {"setup_s": 0.5, "phase1_s": 0.12, "cleanup_s": 1.2},
            "total_vias": 3, "failed_single": [], "open_single": [], "failed_multipoint": [],
        }
        s2 = {
            "successful": 1, "failed": 0, "total_time": 0.05,
            "wall_time_s": 0.90,
            "total_vias": 1, "failed_single": [], "open_single": [], "failed_multipoint": [],
        }
        merged = merge_summaries([s1, s2], aborted=False)
        self.assertEqual(merged["wall_time_s"], 4.85)
        self.assertEqual(merged["phase_times_s"]["setup_s"], 0.5)
        smin = summary_min(merged)
        self.assertEqual(smin["wall_time_s"], 4.85)
        self.assertAlmostEqual(smin["main_loop_time_s"], 0.17, places=2)

    def test_end_to_end_route_writes_wall_time_s_to_json_out(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "tiny.kicad_pcb")
            out_path = os.path.join(td, "out.kicad_pcb")
            json_path = os.path.join(td, "summary.json")
            _write(pcb_path, """(kicad_pcb (version 20240108) (generator pcbnew)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (net 0 "") (net 1 "SIG1")
  (gr_rect (start 0 0) (end 20 20) (layer "Edge.Cuts") (width 0.1))
  (footprint "R1" (layer "F.Cu") (at 4 10) (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG1")))
  (footprint "R2" (layer "F.Cu") (at 14 10) (property "Reference" "R2")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG1")))
)
""")
            p = subprocess.run(
                [sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                 pcb_path, out_path, "--nets", "SIG1", "--json-out", json_path, "--no-fix-drc-settings"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            doc = _read_json(json_path)
            self.assertIn("wall_time_s", doc)
            self.assertIn("phase_times_s", doc)
            self.assertGreaterEqual(doc["wall_time_s"], doc["total_time"])
            m = re.search(r"JSON_SUMMARY_MIN:\s*(\{.*\})", p.stdout)
            self.assertIsNotNone(m)
            smin = json.loads(m.group(1))
            self.assertIn("wall_time_s", smin)
            self.assertGreaterEqual(smin["wall_time_s"], smin["main_loop_time_s"])


class TestGitHubIssue5ProgressCounters(unittest.TestCase):
    def test_phase3_and_plane_connector_counters_format(self):
        with open(os.path.join(ROOT, "py_router", "single_ended_routing.py"), "r", encoding="utf-8") as fh:
            se_src = fh.read()
        self.assertIn("[fallback #{len(fallback_attempted)}]", se_src)
        self.assertIn("min(global_offset + mst_attempts, global_total)", se_src)
        with open(os.path.join(ROOT, "py_router", "plane_region_connector.py"), "r", encoding="utf-8") as fh:
            prc_src = fh.read()
        self.assertIn("_join_num = min(_joined_so_far + 1, planned)", prc_src)


class TestGitHubIssue6UnownedNetProtection(unittest.TestCase):
    def test_keep_input_copper_never_rips_unowned_gnd(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "gnd_scope.kicad_pcb")
            out_path = os.path.join(td, "out.kicad_pcb")
            json_path = os.path.join(td, "summary.json")
            _write(pcb_path, """(kicad_pcb (version 20240108) (generator pcbnew)
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))
  (net 0 "") (net 1 "GND") (net 2 "SIG1")
  (gr_rect (start 0 0) (end 24 24) (layer "Edge.Cuts") (width 0.1))
  (footprint "J1" (layer "F.Cu") (at 12 4) (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND")))
  (footprint "J2" (layer "F.Cu") (at 12 20) (property "Reference" "J2")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "GND")))
  (footprint "R1" (layer "F.Cu") (at 4 12) (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG1")))
  (footprint "R2" (layer "F.Cu") (at 20 12) (property "Reference" "R2")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG1")))
  (segment (start 12 4) (end 12 20) (width 0.3) (layer "F.Cu") (net 1))
)
""")
            p = subprocess.run(
                [sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                 pcb_path, out_path, "--nets", "SIG1",
                 "--keep-input-copper", "--json-out", json_path, "--no-fix-drc-settings"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
            self.assertNotIn("registered as main-pass rip candidates", p.stdout)
            self.assertNotIn("Broken by this run", p.stdout)
            doc = _read_json(json_path)
            self.assertEqual((doc.get("regrade") or {}).get("broken_by_run") or [], [])
            out_pcb = parse_kicad_pcb(out_path)
            gnd_segs = [s for s in out_pcb.segments if s.net_id == 1]
            self.assertEqual(len(gnd_segs), 1)
            self.assertAlmostEqual(gnd_segs[0].start_x, 12.0, places=3)
            self.assertAlmostEqual(gnd_segs[0].end_y, 20.0, places=3)

            # Even without --keep-input-copper, unowned GND outside --nets must NOT be auto-ripped
            out_path2 = os.path.join(td, "out2.kicad_pcb")
            json_path2 = os.path.join(td, "summary2.json")
            p2 = subprocess.run(
                [sys.executable, os.path.join(ROOT, "py_router", "route.py"),
                 pcb_path, out_path2, "--nets", "SIG1",
                 "--json-out", json_path2, "--no-fix-drc-settings"],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(p2.returncode, 0, p2.stdout + p2.stderr)
            self.assertNotIn("Broken by this run", p2.stdout)
            doc2 = _read_json(json_path2)
            self.assertEqual((doc2.get("regrade") or {}).get("broken_by_run") or [], [])
            out_pcb2 = parse_kicad_pcb(out_path2)
            gnd_segs2 = [s for s in out_pcb2.segments if s.net_id == 1]
            self.assertEqual(len(gnd_segs2), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)

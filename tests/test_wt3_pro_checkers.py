#!/usr/bin/env python3
"""Wave 3C unit and integration tests for ported upstream pro-PCB checkers.

Covers:
  - py_router/reference_plane.py + py_tools/check_reference_plane.py (#595)
  - py_router/return_vias.py + py_tools/check_return_vias.py (#1816)
  - py_router/power_drop.py + py_tools/check_power_drop.py (#1847, #2069)
  - py_router/mounting_holes.py + py_tools/check_mounting_holes.py (#1442)
  - py_router/tuning_profiles.py (#1846)
  - Root stray `--help` removal hygiene check
  - Adversarial regression cases for every backport adaptation
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY_ROUTER = REPO / "py_router"
PY_TOOLS = REPO / "py_tools"

for _p in (str(PY_ROUTER), str(PY_TOOLS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kicad_parser import parse_kicad_pcb
import mounting_holes
import power_drop
import reference_plane
import return_vias
import tuning_profiles


def _run_tool(script_name: str, args: list) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(PY_TOOLS / script_name), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _write_pcb(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    return path


_SPLIT_PLANE_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 1.53))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "+3V3")
  (net 3 "SIG_CROSS")
  (net 4 "SIG_OK")
  (net 5 "VBUS_EN")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "R:R_0603" (layer "F.Cu") (at 5 5)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 3 "SIG_CROSS"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 5 "VBUS_EN"))
  )
  (footprint "R:R_0603" (layer "F.Cu") (at 35 5)
    (property "Reference" "R2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 3 "SIG_CROSS"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 4 "SIG_OK"))
  )
  (zone (net 1) (net_name "GND") (layer "B.Cu") (priority 0)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes)
    (polygon (pts (xy 1 1) (xy 18 1) (xy 18 19) (xy 1 19)))
  )
  (zone (net 2) (net_name "+3V3") (layer "B.Cu") (priority 0)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes)
    (polygon (pts (xy 22 1) (xy 39 1) (xy 39 19) (xy 22 19)))
  )
  (via (at 5 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (via (at 30 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))
  (segment (start 5 5) (end 35 5) (width 0.25) (layer "F.Cu") (net 3))
  (segment (start 4 12) (end 15 12) (width 0.25) (layer "F.Cu") (net 4))
  (segment (start 7 5) (end 14 5) (width 0.25) (layer "F.Cu") (net 5))
  (segment (start 5 16) (end 35 16) (width 0.5) (layer "F.Cu") (net 2))
)
"""


_STRIPLINE_AND_HOLE_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" signal)
    (2 "In2.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "SIG_STRIP")
  (net 3 "OTHER_VIA")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (zone (net 1) (net_name "GND") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes)
    (polygon (pts (xy 1 1) (xy 39 1) (xy 39 19) (xy 1 19)))
  )
  (zone (net 1) (net_name "GND") (layer "In2.Cu") (priority 0)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes)
    (polygon (pts (xy 1 1) (xy 16 1) (xy 16 19) (xy 1 19)))
  )
  (zone (net 1) (net_name "GND") (layer "In2.Cu") (priority 0)
    (connect_pads (clearance 0.2))
    (min_thickness 0.2)
    (fill yes)
    (polygon (pts (xy 24 1) (xy 39 1) (xy 39 19) (xy 24 19)))
  )
  (via (at 5 5) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (via (at 35 5) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (via (at 10 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 3))
  (segment (start 4 10) (end 35 10) (width 0.2) (layer "In1.Cu") (net 2))
)
"""


_RETURN_VIAS_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "/Expansion/GND")
  (net 2 "GND")
  (net 3 "+3V3")
  (net 4 "SIG_COV_VIA")
  (net 5 "SIG_COV_PAD")
  (net 6 "SIG_BARE")
  (net 7 "RAIL_BY_PINS")
  (gr_rect (start 0 0) (end 50 30) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "U:IC1" (layer "F.Cu") (at 10 10)
    (property "Reference" "U1")
    (pad "1" thru_hole circle (at 0 0) (size 1.2 1.2) (drill 0.6) (layers "*.Cu") (net 2 "GND"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 7 "RAIL_BY_PINS") (pintype "power_in"))
  )
  (footprint "U:IC2" (layer "F.Cu") (at 20 10)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "GND"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 7 "RAIL_BY_PINS") (pintype "power_out"))
  )
  (footprint "J:HDR" (layer "F.Cu") (at 5 20)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "/Expansion/GND"))
  )
  (via (at 20 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))
  (via (at 21 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 4))
  (via (at 11 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 5))
  (via (at 40 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 6))
  (via (at 42 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 3))
  (via (at 44 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 7))
)
"""


_SPLIT_DOMAIN_RETURN_VIAS_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "AGND")
  (net 2 "DGND")
  (net 3 "ANALOG_SIG")
  (net 4 "DIGITAL_SIG")
  (gr_rect (start 0 0) (end 50 30) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "U:ADC" (layer "F.Cu") (at 10 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "AGND"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 3 "ANALOG_SIG"))
  )
  (footprint "U:MCU" (layer "F.Cu") (at 30 10)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "DGND"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 4 "DIGITAL_SIG"))
  )
  (footprint "FB:LINK" (layer "F.Cu") (at 20 5)
    (property "Reference" "FB1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "AGND"))
    (pad "2" smd rect (at 2 0) (size 1 1) (layers "F.Cu") (net 2 "DGND"))
  )
  (via (at 10 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))
  (via (at 10.8 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 3))
  (via (at 30 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))
  (via (at 30.8 20) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 4))
)
"""


_POWER_DROP_NO_STACKUP_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.0))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "+5V")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "B.Cu") (at 25 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "B.Cu") (net 1 "+5V"))
  )
  (footprint "U:ISOLATED" (layer "F.Cu") (at 35 10)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+5V"))
  )
  (segment (start 5 10) (end 15 10) (width 0.5) (layer "F.Cu") (net 1))
  (via (at 15 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (segment (start 15 10) (end 25 10) (width 0.5) (layer "B.Cu") (net 1))
)
"""


_POWER_DROP_POUR_GAP_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "+3V3")
  (net 2 "BLOCKER")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:CONNECTED" (layer "F.Cu") (at 15 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:BEHIND_SLOT" (layer "F.Cu") (at 32 10)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.25))
    (min_thickness 0.2)
    (fill yes)
    (polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))
  )
  (segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))
)
"""


_MOUNTING_HOLES_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "SIG_INTRUDER")
  (gr_rect (start 0 0) (end 50 40) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (gr_circle (center 40 20) (end 41.6 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (gr_circle (center 25 30) (end 33 30) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "MountingHole:M3" (layer "F.Cu") (at 10 10)
    (property "Reference" "H1")
    (pad "1" thru_hole circle (at 0 0) (size 3.6 3.6) (drill 3.2) (layers "*.Cu") (net 1 "GND"))
  )
  (footprint "MountingHole:M3_CLEAN" (layer "F.Cu") (at 10 30)
    (property "Reference" "H2")
    (pad "1" np_thru_hole circle (at 0 0) (size 3.2 3.2) (drill 3.2) (layers "*.Cu"))
  )
  (footprint "Mechanical:Slot" (layer "F.Cu") (at 25 10)
    (property "Reference" "S1")
    (pad "1" np_thru_hole oval (at 0 0) (size 5 3) (drill oval 4.5 2.5) (layers "*.Cu"))
  )
  (segment (start 10 12.2) (end 18 12.2) (width 0.25) (layer "F.Cu") (net 1))
  (segment (start 10 12.5) (end 18 12.5) (width 0.25) (layer "F.Cu") (net 2))
  (segment (start 10 35.0) (end 18 35.0) (width 0.25) (layer "F.Cu") (net 2))
)
"""


_TUNING_PCB = """(kicad_pcb
  (version 20240108)
  (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" signal)
    (2 "In2.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup
    (stackup
      (layer "F.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 1" (type "core") (thickness 0.2))
      (layer "In1.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 2" (type "core") (thickness 0.3))
      (layer "In2.Cu" (type "copper") (thickness 0.035))
      (layer "dielectric 3" (type "core") (thickness 0.2))
      (layer "B.Cu" (type "copper") (thickness 0.035))
    )
  )
  (net 0 "")
  (net 1 "DDR_0")
  (net 2 "OFF_NET")
  (net 3 "UNREAD_NET")
  (net 4 "PLAIN_CLK")
  (net 5 "CROSS_NET")
  (footprint "U:CPU" (layer "F.Cu") (at 0 0)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "DDR_0") (die_delay 12.5))
    (pad "2" smd rect (at 0 5) (size 1 1) (layers "F.Cu") (net 2 "OFF_NET") (die_delay 10.0))
    (pad "3" smd rect (at 0 10) (size 1 1) (layers "F.Cu") (net 3 "UNREAD_NET"))
    (pad "4" smd rect (at 0 15) (size 1 1) (layers "F.Cu") (net 4 "PLAIN_CLK"))
    (pad "5" smd rect (at 0 25) (size 1 1) (layers "F.Cu") (net 5 "CROSS_NET"))
  )
  (footprint "U:RAM" (layer "B.Cu") (at 20 0)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "B.Cu") (net 1 "DDR_0"))
    (pad "2" smd rect (at 0 5) (size 1 1) (layers "F.Cu") (net 2 "OFF_NET"))
    (pad "3" smd rect (at 0 10) (size 1 1) (layers "F.Cu") (net 3 "UNREAD_NET"))
    (pad "4" smd rect (at 0 15) (size 1 1) (layers "F.Cu") (net 4 "PLAIN_CLK"))
    (pad "5" smd rect (at -10 35) (size 1 1) (layers "F.Cu") (net 5 "CROSS_NET"))
  )
  (segment (start 0 0) (end 10 0) (width 0.2) (layer "F.Cu") (net 1))
  (via (at 10 0) (size 0.5) (drill 0.25) (layers "F.Cu" "B.Cu") (net 1))
  (segment (start 10 0) (end 20 0) (width 0.2) (layer "B.Cu") (net 1))
  (segment (start 0 5) (end 20 5) (width 0.2) (layer "F.Cu") (net 2))
  (segment (start 0 10) (end 20 10) (width 0.2) (layer "F.Cu") (net 3))
  (segment (start 0 15) (end 20 15) (width 0.2) (layer "F.Cu") (net 4))
  (segment (start 0 25) (end 20 25) (width 0.2) (layer "F.Cu") (net 5))
  (segment (start 10 20) (end 10 35) (width 0.2) (layer "F.Cu") (net 5))
)
"""


class TestWave3CProCheckers(unittest.TestCase):
    def test_01_stray_root_help_file_removed(self):
        self.assertFalse((REPO / "--help").exists())

    def test_02_power_name_kind_matches_upstream_rules(self):
        self.assertEqual(return_vias.power_name_kind("GND"), "gnd")
        self.assertEqual(return_vias.power_name_kind("AGND"), "gnd")
        self.assertEqual(return_vias.power_name_kind("/Power/VSS_CORE"), "gnd")
        self.assertEqual(return_vias.power_name_kind("3V3"), "vcc")
        self.assertEqual(return_vias.power_name_kind("+5V"), "vcc")
        self.assertEqual(return_vias.power_name_kind("-12V"), "vcc")
        self.assertEqual(return_vias.power_name_kind("HDMI_+5V"), "vcc")
        self.assertEqual(return_vias.power_name_kind("AVIN"), "vcc")
        self.assertEqual(return_vias.power_name_kind("VDDIO"), "vcc")

        for sig in (
            "VBUS_EN",
            "/VBUS_SWITCH/SET",
            "/DRIVING_LED",
            "VBUSDET",
            "VBAT_SENSE",
            "GNDDetect",
            "PG_+3.3VA",
        ):
            self.assertIsNone(return_vias.power_name_kind(sig), f"Misclassified signal {sig}")

    def test_03_net_pattern_disambiguation_and_active_low_literal(self):
        known = {"ENABLE", "TEST/ENABLE", "D3", "D[3]", "/Sheet/SIG1", "!RESET", "RESET", "CLK"}
        self.assertTrue(return_vias._matches_net_filter("ENABLE", ["ENABLE"], known))
        self.assertFalse(return_vias._matches_net_filter("TEST/ENABLE", ["ENABLE"], known))
        self.assertTrue(return_vias._matches_net_filter("D[3]", ["D[3]"], known))
        self.assertFalse(return_vias._matches_net_filter("D3", ["D[3]"], known))
        self.assertTrue(return_vias._matches_net_filter("/Sheet/SIG1", ["SIG1"], known))
        # Finding 7 regression: '!RESET' must select ONLY '!RESET', never unrelated 'CLK'
        selected = sorted(n for n in known if return_vias._matches_net_filter(n, ["!RESET"], known))
        self.assertEqual(selected, ["!RESET"])

    def test_04_reference_plane_split_void_and_reference_change(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = _write_pcb(Path(td) / "split.kicad_pcb", _SPLIT_PLANE_PCB)
            pcb = parse_kicad_pcb(str(pcb_path))

            sig_ids = reference_plane.signal_net_ids(pcb)
            sig_names = {pcb.nets[nid].name for nid in sig_ids}
            self.assertEqual(sig_names, {"SIG_CROSS", "SIG_OK", "VBUS_EN"})

            rep = reference_plane.reference_plane_report(pcb, step=0.25)
            self.assertEqual(rep["reference_layers"], {"F.Cu": ["B.Cu"]})
            self.assertEqual(rep["totals"]["crossings"], 1)
            self.assertEqual(rep["totals"]["reference_changes"], 1)
            self.assertEqual(rep["by_net"]["SIG_CROSS"]["crossings"], 1)
            self.assertEqual(rep["by_net"]["SIG_CROSS"]["reference_changes"], 1)
            self.assertGreater(rep["by_net"]["SIG_CROSS"]["void_mm"], 2.0)
            self.assertEqual(rep["by_net"]["SIG_OK"]["crossings"], 0)
            self.assertEqual(rep["by_net"]["SIG_OK"]["void_mm"], 0.0)
            self.assertNotIn("+3V3", rep["by_net"])

    def test_05_reference_plane_stripline_partial_crossing_and_via_hole(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = _write_pcb(Path(td) / "strip.kicad_pcb", _STRIPLINE_AND_HOLE_PCB)
            pcb = parse_kicad_pcb(str(pcb_path))

            rep = reference_plane.reference_plane_report(pcb, step=0.25)
            self.assertEqual(rep["reference_layers"]["In1.Cu"], ["F.Cu", "In2.Cu"])
            rec = rep["by_net"]["SIG_STRIP"]
            self.assertEqual(rec["crossings"], 0)
            self.assertEqual(rec["partial_crossings"], 1)
            self.assertGreaterEqual(rec["hole_crossings"], 1)

    def test_06_check_reference_plane_cli_json_and_errors(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pcb_path = _write_pcb(tdp / "split.kicad_pcb", _SPLIT_PLANE_PCB)
            out_json = tdp / "ref.json"

            res = _run_tool("check_reference_plane.py", [str(pcb_path), "--json", str(out_json)])
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("1 void crossing(s)", res.stdout)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["totals"]["crossings"], 1)
            self.assertEqual(data["patterns_matching_no_net"], [])

            res_bad = _run_tool("check_reference_plane.py", [str(pcb_path), "--nets", "NO SUCH NET"])
            self.assertEqual(res_bad.returncode, 2)
            self.assertIn("NO SUCH NET", res_bad.stdout)
            self.assertIn("whitespace", res_bad.stdout)

            res_miss = _run_tool("check_reference_plane.py", [str(tdp / "missing.kicad_pcb")])
            self.assertEqual(res_miss.returncode, 3)

            # Finding 10 regression: nonfinite --step rejected cleanly
            res_nan = _run_tool("check_reference_plane.py", [str(pcb_path), "--step", "nan"])
            self.assertNotEqual(res_nan.returncode, 0)
            self.assertIn("finite", res_nan.stderr)

    def test_07_return_vias_sheet_ranking_drilled_pad_and_power_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = _write_pcb(Path(td) / "rv.kicad_pcb", _RETURN_VIAS_PCB)
            pcb = parse_kicad_pcb(str(pcb_path))

            rep = return_vias.return_via_coverage(pcb, distance=2.0)
            self.assertEqual(rep["gnd_net"], "GND")
            self.assertEqual(rep["signal_vias"], 3)
            self.assertEqual(rep["uncovered"], 1)
            self.assertEqual([v["net"] for v in rep["uncovered_vias"]], ["SIG_BARE"])
            self.assertEqual(rep["power_vias"], 2)
            self.assertEqual(rep["power_nets"]["+3V3"]["why"], "its name reads as a supply rail")
            self.assertEqual(rep["power_nets"]["RAIL_BY_PINS"]["why"], "power pins on 2 parts")

    def test_08_return_vias_split_ground_domains_and_pinning(self):
        with tempfile.TemporaryDirectory() as td:
            pcb_path = _write_pcb(Path(td) / "split_dom.kicad_pcb", _SPLIT_DOMAIN_RETURN_VIAS_PCB)
            pcb = parse_kicad_pcb(str(pcb_path))

            rep = return_vias.return_via_coverage(pcb, distance=2.0)
            self.assertEqual(rep["signal_vias"], 2)
            self.assertEqual(rep["uncovered"], 1)
            self.assertEqual(rep["uncovered_vias"][0]["net"], "ANALOG_SIG")
            self.assertEqual(rep["uncovered_vias"][0]["return_net"], "AGND")

            rep_pin = return_vias.return_via_coverage(pcb, distance=2.0, gnd_net_name="DGND")
            self.assertEqual(rep_pin["uncovered"], 0)

    def test_09_check_return_vias_cli_json_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pcb_path = _write_pcb(tdp / "rv.kicad_pcb", _RETURN_VIAS_PCB)
            out_json = tdp / "rv.json"

            res = _run_tool(
                "check_return_vias.py",
                [str(pcb_path), "--distance", "2.0", "--json", str(out_json)],
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("1 of 3 signal via(s)", res.stdout)
            self.assertIn("Left out as power, not examined: 2 net(s)", res.stdout)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["uncovered"], 1)

            res_bad = _run_tool("check_return_vias.py", [str(pcb_path), "--nets", "MISSING_NET"])
            self.assertEqual(res_bad.returncode, 2)

            # Finding 10 regression: nonfinite --distance rejected
            res_nan = _run_tool("check_return_vias.py", [str(pcb_path), "--distance", "nan"])
            self.assertNotEqual(res_nan.returncode, 0)
            self.assertIn("finite", res_nan.stderr)

    def test_10_power_drop_ohms_law_declared_thickness_cache_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pcb_path = _write_pcb(tdp / "pd.kicad_pcb", _POWER_DROP_NO_STACKUP_PCB)
            pcb = parse_kicad_pcb(str(pcb_path))

            heights, src = power_drop.layer_heights(pcb)
            self.assertEqual(src, "board thickness")
            self.assertAlmostEqual(heights["F.Cu"], 0.0, places=9)
            self.assertAlmostEqual(heights["B.Cu"], 1.0, places=9)

            # Finding 8 regression: mutating file on disk after reading thickness keeps cached value
            pcb_path.write_text(
                _POWER_DROP_NO_STACKUP_PCB.replace("(thickness 1.0)", "(thickness 2.0)"),
                encoding="utf-8",
            )
            heights2, src2 = power_drop.layer_heights(pcb)
            self.assertEqual(src2, "board thickness")
            self.assertAlmostEqual(heights2["B.Cu"], 1.0, places=9)

            # Finding 8 regression: nested (thickness 9) before direct (thickness 0.8) reads 0.8
            nested_pcb = _write_pcb(
                tdp / "pd_nested.kicad_pcb",
                _POWER_DROP_NO_STACKUP_PCB.replace(
                    "(general (thickness 1.0))",
                    "(general (other (thickness 9)) (thickness 0.8))",
                ),
            )
            heights_n, src_n = power_drop.layer_heights(parse_kicad_pcb(str(nested_pcb)))
            self.assertEqual(src_n, "board thickness")
            self.assertAlmostEqual(heights_n["B.Cu"], 0.8, places=9)

            # One-shot generator for `sources` must not be exhausted during validation
            res = power_drop.solve_net(pcb, 1, (s for s in ["J1.1"]), {"U1.1": 1.0})
            self.assertTrue(res["complete"])
            self.assertEqual(res["via_height_from"], "board thickness")
            self.assertEqual(len(res["vias"]), 1)
            self.assertAlmostEqual(res["vias"][0]["current_a"], 1.0, delta=1e-3)

            t_cu = power_drop.OZ_TO_METERS * 1.0
            r_tracks = 2.0 * power_drop.COPPER_RESISTIVITY * 0.010 / (0.0005 * t_cu)
            area_via = power_drop.via_barrel_area_mm2(0.3, power_drop.DEFAULT_VIA_PLATING_MM) * 1e-6
            r_via = power_drop.COPPER_RESISTIVITY * 0.001 / area_via
            expected_mv = (r_tracks + r_via) * 1.0 * 1000.0
            self.assertAlmostEqual(res["max_drop_mv"], expected_mv, delta=expected_mv * 0.02)

            # Finding 10 regression: nonfinite CLI & load values rejected
            loads_file = tdp / "loads.json"
            loads_file.write_text(
                json.dumps({"nets": {"+5V": {"sources": ["J1.1"], "loads": {"U1.1": 0.5, "U2.1": 0.2}}}}),
                encoding="utf-8",
            )
            cli_res = _run_tool("check_power_drop.py", [str(pcb_path), "--loads", str(loads_file)])
            self.assertEqual(cli_res.returncode, 1)
            self.assertIn("REPORT INCOMPLETE", cli_res.stdout)

            cli_inf = _run_tool(
                "check_power_drop.py",
                [str(pcb_path), "--loads", str(loads_file), "--via-plating-um", "inf"],
            )
            self.assertNotEqual(cli_inf.returncode, 0)
            self.assertIn("finite", cli_inf.stderr)

            with self.assertRaises(ValueError):
                power_drop.solve_net(pcb, 1, ["J1.1"], {"U1.1": float("nan")})

    def test_11_power_drop_connect_pads_no_and_fresh_fill_after_mutation(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Finding 1 regression: zone with `(connect_pads no ...)` keeps pads disconnected
            no_conn_path = _write_pcb(
                tdp / "pd_noconn.kicad_pcb",
                _POWER_DROP_POUR_GAP_PCB.replace(
                    "(connect_pads (clearance 0.25))",
                    "(connect_pads no (clearance 0.25))",
                ),
            )
            no_conn_pcb = parse_kicad_pcb(str(no_conn_path))
            res_nc = power_drop.solve_net(no_conn_pcb, 1, ["J1.1"], {"U1.1": 0.5})
            self.assertFalse(res_nc["complete"])
            self.assertTrue(res_nc["loads"][0].get("unreached", False))

            # Finding 5 regression: mutating copper in-memory refreshes fill model cache!
            pour_path = _write_pcb(tdp / "pd_pour.kicad_pcb", _POWER_DROP_POUR_GAP_PCB)
            pour_pcb = parse_kicad_pcb(str(pour_path))
            res1 = power_drop.solve_net(pour_pcb, 1, ["J1.1"], {"U1.1": 0.5, "U2.1": 0.5})
            self.assertFalse(res1["complete"])
            by_pad1 = {row["pad"]: row for row in res1["loads"]}
            self.assertFalse(by_pad1["U1.1"].get("unreached", False))
            self.assertTrue(by_pad1["U2.1"].get("unreached", False))

            # Remove the blocking track in-memory and re-solve on SAME pcb object
            pour_pcb.segments = [s for s in pour_pcb.segments if s.net_id != 2]
            res2 = power_drop.solve_net(pour_pcb, 1, ["J1.1"], {"U1.1": 0.5, "U2.1": 0.5})
            self.assertTrue(res2["complete"])
            by_pad2 = {row["pad"]: row for row in res2["loads"]}
            self.assertFalse(by_pad2["U2.1"].get("unreached", False))

    def test_12_mounting_holes_detection_transform_pose_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pcb_path = _write_pcb(tdp / "mh.kicad_pcb", _MOUNTING_HOLES_PCB)
            pcb = parse_kicad_pcb(str(pcb_path))

            holes = mounting_holes.mounting_holes(pcb)
            self.assertEqual([h.ref for h in holes], ["H1", "H2", "CUT1"])

            rows = dict((h.ref, hits) for h, hits in mounting_holes.hole_copper(pcb))
            self.assertEqual(len(rows["H1"]), 1)
            self.assertEqual(rows["H1"][0]["net"], "SIG_INTRUDER")
            self.assertEqual(rows["H2"], [])
            self.assertEqual(rows["CUT1"], [])

            cli_fail = _run_tool("check_mounting_holes.py", [str(pcb_path)])
            self.assertEqual(cli_fail.returncode, 1)
            self.assertIn("FAIL  H1:", cli_fail.stdout)
            self.assertIn("ok    H2:", cli_fail.stdout)

            cli_ok = _run_tool("check_mounting_holes.py", [str(pcb_path), "--ring", "0.5"])
            self.assertEqual(cli_ok.returncode, 0)
            self.assertIn("All 3 mounting hole ring(s) clear.", cli_ok.stdout)

            # Finding 10 regression: nonfinite --ring rejected
            cli_nan = _run_tool("check_mounting_holes.py", [str(pcb_path), "--ring", "nan"])
            self.assertNotEqual(cli_nan.returncode, 0)
            self.assertIn("finite", cli_nan.stderr)

            # Finding 6 regression: KiCad 10 `(transform (translate 10 10) ...)` pose
            tx_path = _write_pcb(
                tdp / "mh_tx.kicad_pcb",
                _MOUNTING_HOLES_PCB.replace(
                    '(footprint "MountingHole:M3" (layer "F.Cu") (at 10 10)',
                    '(footprint "MountingHole:M3" (layer "F.Cu") (transform (translate 10 10) (rotate 0) (scale 1 1))',
                ),
            )
            tx_pcb = parse_kicad_pcb(str(tx_path))
            tx_holes = {h.ref: h for h in mounting_holes.mounting_holes(tx_pcb)}
            self.assertAlmostEqual(tx_holes["H1"].x, 10.0, places=4)
            self.assertAlmostEqual(tx_holes["H1"].y, 10.0, places=4)
            tx_rows = dict((h.ref, hits) for h, hits in mounting_holes.hole_copper(tx_pcb))
            self.assertEqual(len(tx_rows["H1"]), 1)
            self.assertEqual(tx_rows["H1"][0]["net"], "SIG_INTRUDER")

    def test_13_tuning_profiles_default_regex_legacy_connectivity_and_kicad10_vias(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            pcb_path = _write_pcb(tdp / "tp.kicad_pcb", _TUNING_PCB)
            pro_path = tdp / "tp.kicad_pro"
            pro_data = {
                "tuning_profiles": {
                    "tuning_profiles_impedance_geometric": [
                        {
                            "profile_name": "DDR_50",
                            "type": 0,
                            "target_impedance": 50.0,
                            "enable_time_domain_tuning": True,
                            "via_prop_delay": 7000000,
                            "layer_entries": [
                                {
                                    "signal_layer": "F.Cu",
                                    "top_reference_layer": "",
                                    "bottom_reference_layer": "In1.Cu",
                                    "delay": 6000000,
                                    "diff_pair_gap": 0.0,
                                    "width": 0.2,
                                },
                                {
                                    "signal_layer": "B.Cu",
                                    "top_reference_layer": "In2.Cu",
                                    "bottom_reference_layer": "",
                                    "delay": 8000000,
                                    "diff_pair_gap": 0.0,
                                    "width": 0.2,
                                },
                            ],
                            "via_overrides": [
                                {
                                    "signal_layer_from": "F.Cu",
                                    "signal_layer_to": "B.Cu",
                                    "via_layer_from": "F.Cu",
                                    "via_layer_to": "B.Cu",
                                    "delay": 15000000,
                                }
                            ],
                        },
                        {
                            "profile_name": "PLAIN_50",
                            "type": 0,
                            "target_impedance": 50.0,
                            "enable_time_domain_tuning": True,
                            "via_prop_delay": 7000000,
                            "layer_entries": [
                                {
                                    "signal_layer": "F.Cu",
                                    "top_reference_layer": "",
                                    "bottom_reference_layer": "In1.Cu",
                                    "delay": 5000000,
                                    "diff_pair_gap": 0.0,
                                    "width": 0.2,
                                },
                            ],
                        },
                        {
                            "profile_name": "TIME_OFF",
                            "type": 0,
                            "target_impedance": 50.0,
                            "enable_time_domain_tuning": False,
                            "via_prop_delay": 7000000,
                            "layer_entries": [],
                        },
                        {
                            "profile_name": "BROKEN",
                            "type": 0,
                            "enable_time_domain_tuning": True,
                            "via_prop_delay": 7000000,
                        },
                        {
                            "profile_name": "AFTER_BROKEN",
                            "type": 0,
                            "target_impedance": 50.0,
                            "enable_time_domain_tuning": True,
                            "via_prop_delay": 7000000,
                        },
                    ]
                },
                "net_settings": {
                    "meta": {"version": 2},
                    "classes": [
                        {"name": "Default", "priority": 2147483647},
                        {"name": "DDR", "priority": 1, "tuning_profile": "DDR_50"},
                        {"name": "PLAIN", "priority": 2, "tuning_profile": "PLAIN_50",
                         "nets": ["PLAIN_CLK", "CROSS_NET"]},
                        {"name": "OFF", "priority": 3, "tuning_profile": "TIME_OFF"},
                        {"name": "LOST", "priority": 4, "tuning_profile": "AFTER_BROKEN"},
                    ],
                    "netclass_patterns": [
                        # Finding 4: KiCad regex pattern (glob-only fnmatch fails this!)
                        {"pattern": "^DDR_[0-9]+$", "netclass": "DDR"},
                        {"pattern": "OFF_NET", "netclass": "OFF"},
                        {"pattern": "UNREAD_NET", "netclass": "LOST"},
                    ],
                },
            }
            pro_path.write_text(json.dumps(pro_data), encoding="utf-8")

            profiles, _classes = tuning_profiles.read_tuning_profiles(str(pcb_path))
            self.assertEqual(set(profiles.keys()), {"DDR_50", "PLAIN_50", "TIME_OFF"})
            unread = tuning_profiles.unread_tuning_profiles(str(pcb_path))
            self.assertIn("BROKEN", unread)
            self.assertIn("AFTER_BROKEN", unread)

            pcb = parse_kicad_pcb(str(pcb_path))
            # Finding 4 & 11: test DEFAULT DelayModel constructor (no injected memberships!)
            dm = tuning_profiles.DelayModel(str(pcb_path), pcb)
            self.assertEqual(dm.profile_of(1).name, "DDR_50")      # via regex ^DDR_[0-9]+$
            self.assertEqual(dm.profile_of(4).name, "PLAIN_50")    # via legacy classes[].nets

            # Positive net_time_profile lookup on PLAIN_CLK (no overrides), None on DDR_0 (has overrides)
            tp_plain = tuning_profiles.net_time_profile(pcb, 4)
            self.assertIsNotNone(tp_plain)
            self.assertEqual(tp_plain.name, "PLAIN_50")
            self.assertIsNone(tuning_profiles.net_time_profile(pcb, 1))

            # DDR_0: 10mm F.Cu * 6 + 10mm B.Cu * 8 + via override 15 + die_delay 12.5 = 167.5 ps
            ps, note = dm.net_delay(1)
            self.assertEqual(note, "")
            self.assertAlmostEqual(ps, 167.5, delta=0.1)

            # Finding 4: CROSS_NET has two same-layer tracks crossing in their interiors -> joined!
            ps_cross, note_cross = dm.net_delay(5)
            self.assertEqual(note_cross, "")
            self.assertGreater(ps_cross, 100.0)

            # OFF_NET: time-domain off -> pad-to-die delay only (10.0 ps)
            ps_off, note_off = dm.net_delay(2)
            self.assertAlmostEqual(ps_off, 10.0, places=6)
            self.assertIn("time-domain tuning off", note_off)

            # UNREAD_NET: class names AFTER_BROKEN -> 0.0 ps with unread note
            ps_lost, note_lost = dm.net_delay(3)
            self.assertEqual(ps_lost, 0.0)
            self.assertIn("AFTER_BROKEN", note_lost)

            # Finding 2 & Pass 3 Catch 11: pin release='10.0.8' for 10.0.8 isolated-via rules
            vias1 = [v for v in pcb.vias if v.net_id == 1]
            segs1 = [s for s in pcb.segments if s.net_id == 1]
            self.assertEqual(
                tuning_profiles.kicad_net_via_parts_nm(pcb, [], vias1, [], release="10.0.8"),
                [(0, None)],
            )
            self.assertEqual(
                tuning_profiles.kicad_net_via_parts_nm(pcb, [segs1[0]], vias1, [], release="10.0.8"),
                [(0, None)],
            )
            # In 10.0.0 mode, an isolated through-via is charged the full stackup span
            self.assertGreater(
                tuning_profiles.kicad_net_via_parts_nm(pcb, [], vias1, [], release="10.0.0")[0][0],
                0,
            )

            # Finding 3: release-aware inner-copper stackup height (10.0.0 vs 10.0.8)
            h_1000 = tuning_profiles._stackup_height_nm(pcb, "In1.Cu", "In2.Cu", half_inner=False)
            h_1008 = tuning_profiles._stackup_height_nm(pcb, "In1.Cu", "In2.Cu", half_inner=True)
            self.assertEqual(h_1000, 370_000)
            self.assertEqual(h_1008, 335_000)

            # Finding 9: non-bool live `use_height_for_length_calcs = "false"` does NOT override
            # project `false`, and bytes `source_path` works cleanly
            pro_data["board"] = {"design_settings": {"rules": {"use_height_for_length_calcs": False}}}
            pro_path.write_text(json.dumps(pro_data), encoding="utf-8")
            pcb.source_path = os.fsencode(str(pcb_path))
            pcb.use_height_for_length_calcs = "false"
            self.assertFalse(tuning_profiles.via_height_in_length(pcb))
            r_ps_no_h = tuning_profiles.route_delay_ps(pcb, profiles["DDR_50"], segs1, vias1)
            self.assertAlmostEqual(r_ps_no_h, 10.0 * 6.0 + 10.0 * 8.0, delta=0.1)

    def test_14_real_repo_board_smoke(self):
        board = REPO / "kicad_files" / "flat_hierarchy.kicad_pcb"
        if not board.is_file():
            self.skipTest("flat_hierarchy fixture not present")
        pcb = parse_kicad_pcb(str(board))

        holes = mounting_holes.mounting_holes(pcb)
        self.assertEqual(len(holes), 6)

        rp = reference_plane.reference_plane_report(pcb)
        self.assertIn("totals", rp)
        self.assertIn("reference_layers", rp)
        rv = return_vias.return_via_coverage(pcb, distance=2.0)
        self.assertEqual(rv["gnd_net"], "GND")

    def test_15_integrated_v2_benchmark_boards_smoke(self):
        bench_root = Path(os.environ.get("KRT_BENCH_DIR", "/Users/user/krt-bench/runs/integrated_v2"))
        fh_path = bench_root / "flat_hierarchy" / "routed_filled.kicad_pcb"
        sw_path = bench_root / "swbox_r3_fullauto" / "routed_filled.kicad_pcb"
        if not fh_path.is_file() and not sw_path.is_file():
            self.skipTest(f"integrated_v2 benchmark outputs not present under {bench_root}")

        if fh_path.is_file():
            fh = parse_kicad_pcb(str(fh_path))
            rp = reference_plane.reference_plane_report(fh)
            self.assertGreater(rp["totals"]["length_mm"], 0.0)
            self.assertGreaterEqual(rp["totals"]["crossings"], 0)

            rv = return_vias.return_via_coverage(fh, distance=2.0)
            self.assertEqual(rv["gnd_net"], "GND")
            self.assertGreater(rv["signal_vias"], 0)

            vcc_id = next(nid for nid, n in fh.nets.items() if n.name == "VCC")
            pd = power_drop.solve_net(fh, vcc_id, ["JP1.1"], {"D2.1": 0.2, "D4.1": 0.2, "D6.1": 0.2})
            self.assertTrue(pd["complete"])
            self.assertGreater(pd["max_drop_mv"], 0.0)

        if sw_path.is_file():
            sw_full = parse_kicad_pcb(str(sw_path))
            mh_rows = mounting_holes.hole_copper(sw_full)
            self.assertEqual(len(mh_rows), 4)

    def test_16_pass2_power_drop_pour_edge_cases(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Catch 1: KiCad 10 `(net "+3V3")` and `(layers "F.Cu" "B.Cu")` with connect_pads no
            for name, src_txt in (
                (
                    "named_net.kicad_pcb",
                    _POWER_DROP_POUR_GAP_PCB.replace(
                        '(zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)\n    (connect_pads (clearance 0.25))',
                        '(zone (net "+3V3") (net_name "+3V3") (layer "F.Cu") (priority 0)\n    (connect_pads no (clearance 0.25))',
                    ),
                ),
                (
                    "multilayer.kicad_pcb",
                    _POWER_DROP_POUR_GAP_PCB.replace(
                        '(layer "F.Cu") (priority 0)\n    (connect_pads (clearance 0.25))',
                        '(layers "F.Cu" "B.Cu") (priority 0)\n    (connect_pads no (clearance 0.25))',
                    ),
                ),
            ):
                p = _write_pcb(tdp / name, src_txt)
                res = power_drop.solve_net(parse_kicad_pcb(str(p)), 1, ["J1.1"], {"U1.1": 0.5})
                self.assertFalse(res["complete"], f"{name} should be disconnected")
                self.assertTrue(res["loads"][0].get("unreached", False))

            # Catch 2: short stub wholly inside an excluded (zone_connect 0) pad stays unreached
            stub_txt = _POWER_DROP_POUR_GAP_PCB.replace(
                '(footprint "U:CONNECTED" (layer "F.Cu") (at 15 10)\n    (property "Reference" "U1")',
                '(footprint "U:CONNECTED" (layer "F.Cu") (at 15 10)\n    (property "Reference" "U1")\n    (zone_connect 0)',
            ).replace(
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))',
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))\n'
                '  (segment (start 14.9 10) (end 15.1 10) (width 0.2) (layer "F.Cu") (net 1))',
            )
            res_stub = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "stub.kicad_pcb", stub_txt))),
                1, ["J1.1"], {"U1.1": 0.5},
            )
            self.assertFalse(res_stub["complete"])
            self.assertTrue(res_stub["loads"][0].get("unreached", False))

            # Catch 3: second physical U1.1 with (zone_connect 0) does NOT break connected first U1.1
            dual_txt = _POWER_DROP_POUR_GAP_PCB.replace(
                '(pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))\n  )\n  (footprint "U:BEHIND_SLOT"',
                '(pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))\n'
                '    (pad "1" smd rect (at 0 -15) (size 1 1) (layers "F.Cu") (net 1 "+3V3") (zone_connect 0))\n'
                '  )\n  (footprint "U:BEHIND_SLOT"',
            )
            res_dual = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "dual.kicad_pcb", dual_txt))),
                1, ["J1.1"], {"U1.1": 0.5},
            )
            self.assertTrue(res_dual["complete"])

            # Catch 4: coarse 2.0 mm mesh NEVER bridges disconnected pour islands
            pour_p = _write_pcb(tdp / "coarse.kicad_pcb", _POWER_DROP_POUR_GAP_PCB)
            res_coarse = power_drop.solve_net(
                parse_kicad_pcb(str(pour_p)), 1, ["J1.1"], {"U1.1": 0.5, "U2.1": 0.5},
                pour_mesh_mm=2.0,
            )
            self.assertFalse(res_coarse["complete"])
            by_p = {r["pad"]: r for r in res_coarse["loads"]}
            self.assertFalse(by_p["U1.1"].get("unreached", False))
            self.assertTrue(by_p["U2.1"].get("unreached", False))

            # Catch 5: higher-priority foreign pour splits lower-priority pour
            hi_txt = _POWER_DROP_POUR_GAP_PCB.replace(
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))',
                '(footprint "R:BLK" (layer "F.Cu") (at 24 10)\n'
                '    (property "Reference" "R9")\n'
                '    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "BLOCKER"))\n'
                '  )\n'
                '  (zone (net 2) (net_name "BLOCKER") (layer "F.Cu") (priority 5)\n'
                '    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)\n'
                '    (polygon (pts (xy 22 1) (xy 26 1) (xy 26 19) (xy 22 19)))\n'
                '  )',
            )
            res_hi = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "hiprio.kicad_pcb", hi_txt))),
                1, ["J1.1"], {"U1.1": 0.5, "U2.1": 0.5},
            )
            self.assertFalse(res_hi["complete"])
            by_hi = {r["pad"]: r for r in res_hi["loads"]}
            self.assertTrue(by_hi["U2.1"].get("unreached", False))

            # Catch 6: track crossing pour with both ends outside joins load inside pour
            cross_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 1 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 20 15)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 5 5) (xy 35 5) (xy 35 18) (xy 5 18)))
  )
  (segment (start 1 10) (end 39 10) (width 0.5) (layer "F.Cu") (net 1))
)
"""
            res_cross = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "cross_pour.kicad_pcb", cross_pcb))),
                1, ["J1.1"], {"U1.1": 0.5},
            )
            self.assertTrue(res_cross["complete"])
            self.assertGreater(res_cross["max_drop_mv"], 0.0)

    def test_17_pass2_fresh_fill_metadata_transform_cli_and_public_validation(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Catch 7: pre-warmed fill cache + moved zone polygon vertices refreshed cleanly
            from plane_fill_model import get_fill_models
            pour_pcb = parse_kicad_pcb(str(_write_pcb(tdp / "warm.kicad_pcb", _POWER_DROP_POUR_GAP_PCB)))
            get_fill_models(pour_pcb, 1)  # pre-warm before first checker call
            pour_pcb.segments = [s for s in pour_pcb.segments if s.net_id != 2]
            res_warm = power_drop.solve_net(pour_pcb, 1, ["J1.1"], {"U2.1": 0.5})
            self.assertTrue(res_warm["complete"])
            # Move zone polygon +40 mm in X -> U2.1 now outside pour!
            pour_pcb.zones[0].polygon = [(x + 40.0, y) for x, y in pour_pcb.zones[0].polygon]
            res_moved = power_drop.solve_net(pour_pcb, 1, ["J1.1"], {"U2.1": 0.5})
            self.assertFalse(res_moved["complete"])

            # Catch 8: leading newline works; truncated unbalanced root falls back to assumed
            lead_p = _write_pcb(tdp / "lead.kicad_pcb", "\n\n" + _POWER_DROP_NO_STACKUP_PCB)
            h_lead, s_lead = power_drop.layer_heights(parse_kicad_pcb(str(lead_p)))
            self.assertEqual(s_lead, "board thickness")
            self.assertAlmostEqual(h_lead["B.Cu"], 1.0, places=9)

            trunc_p = _write_pcb(tdp / "trunc.kicad_pcb", _POWER_DROP_NO_STACKUP_PCB.rstrip()[:-1])
            h_trunc, s_trunc = power_drop.layer_heights(parse_kicad_pcb(str(trunc_p)))
            self.assertEqual(s_trunc, "assumed")

            # Catch 9: two transformed footprints sharing reference H1 -> H1 and H1~2 both positioned
            dup_mh = _MOUNTING_HOLES_PCB.replace(
                '(footprint "MountingHole:M3" (layer "F.Cu") (at 10 10)',
                '(footprint "MountingHole:M3" (layer "F.Cu") (transform (translate 10 10) (rotate 0) (scale 1 1))',
            ).replace(
                '(footprint "MountingHole:M3_CLEAN" (layer "F.Cu") (at 10 30)\n    (property "Reference" "H2")',
                '(footprint "MountingHole:M3_CLEAN" (layer "F.Cu") (transform (translate 10 30) (rotate 0) (scale 1 1))\n    (property "Reference" "H1")',
            )
            dup_pcb = parse_kicad_pcb(str(_write_pcb(tdp / "dup_tx.kicad_pcb", dup_mh)))
            dup_holes = {h.ref: (h.x, h.y) for h in mounting_holes.mounting_holes(dup_pcb)}
            self.assertAlmostEqual(dup_holes["H1"][0], 10.0, places=4)
            self.assertAlmostEqual(dup_holes["H1"][1], 10.0, places=4)
            self.assertAlmostEqual(dup_holes["H1~2"][0], 10.0, places=4)
            self.assertAlmostEqual(dup_holes["H1~2"][1], 30.0, places=4)

            # Catch 9: power_drop solves transformed load footprint cleanly
            tx_pd = _POWER_DROP_NO_STACKUP_PCB.replace(
                '(footprint "U:LOAD" (layer "B.Cu") (at 25 10)',
                '(footprint "U:LOAD" (layer "B.Cu") (transform (translate 25 10) (rotate 0) (scale 1 1))',
            )
            res_tx_pd = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "tx_pd.kicad_pcb", tx_pd))),
                1, ["J1.1"], {"U1.1": 1.0},
            )
            self.assertTrue(res_tx_pd["complete"])
            self.assertGreater(res_tx_pd["max_drop_mv"], 0.0)

            # Catch 11: explicit assignment order & malformed .kicad_pro in DelayModel
            tp_p = _write_pcb(tdp / "bad_pro.kicad_pcb", _TUNING_PCB)
            (tdp / "bad_pro.kicad_pro").write_text("{truncated json", encoding="utf-8")
            dm_bad = tuning_profiles.DelayModel(str(tp_p), parse_kicad_pcb(str(tp_p)))
            self.assertEqual(dm_bad.profiles, {})

            m_ab = tuning_profiles._net_class_memberships_from_proj(
                {"net_settings": {"netclass_assignments": {"N1": ["A", "B"]}}}, {1: "N1"}
            )
            m_ba = tuning_profiles._net_class_memberships_from_proj(
                {"net_settings": {"netclass_assignments": {"N1": ["B", "A"]}}}, {1: "N1"}
            )
            self.assertEqual(m_ab, {1: {"A"}})
            self.assertEqual(m_ba, {1: {"B"}})

            # Catch 12: 10**400 JSON int exits 2 cleanly, and public APIs reject NaN
            huge_loads = tdp / "huge.json"
            huge_loads.write_text(
                '{"nets": {"+5V": {"sources": ["J1.1"], "loads": {"U1.1": ' + ("1" + "0" * 400) + "}}}}",
                encoding="utf-8",
            )
            cli_huge = _run_tool("check_power_drop.py", [str(lead_p), "--loads", str(huge_loads)])
            self.assertEqual(cli_huge.returncode, 2)

            with self.assertRaises(ValueError):
                return_vias.return_via_coverage(dup_pcb, float("nan"))
            with self.assertRaises(ValueError):
                mounting_holes.hole_copper(dup_pcb, float("nan"))
            with self.assertRaises(ValueError):
                reference_plane.reference_plane_report(dup_pcb, step=float("nan"))

    def test_18_pass3_regression_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Catch 1: track crossing pour from x=1 to x=39 preserves longitudinal resistance (> 0 mV)
            unblocked_cross = _POWER_DROP_POUR_GAP_PCB.replace(
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))',
                '(segment (start 1 10) (end 39 10) (width 0.5) (layer "F.Cu") (net 1))',
            )
            res_long = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "long_cross.kicad_pcb", unblocked_cross))),
                1, ["J1.1"], {"U2.1": 1.0},
            )
            self.assertTrue(res_long["complete"])
            self.assertGreater(res_long["max_drop_mv"], 0.1)

            # Catch 3: FillReader.nets_at excludes pad clearance for (zone_connect 0)
            excl_txt = _POWER_DROP_POUR_GAP_PCB.replace(
                '(footprint "U:CONNECTED" (layer "F.Cu") (at 15 10)\n    (property "Reference" "U1")',
                '(footprint "U:CONNECTED" (layer "F.Cu") (at 15 10)\n    (property "Reference" "U1")\n    (zone_connect 0)',
            )
            excl_pcb = parse_kicad_pcb(str(_write_pcb(tdp / "excl_rp.kicad_pcb", excl_txt)))
            fr = reference_plane.FillReader(excl_pcb)
            self.assertIsNone(fr.net_at("F.Cu", 15.6, 10.0))

            # Catch 4: explicit clearance 0 is NOT overwritten by 0.2
            zero_clr_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 30 10) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 3 5)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:MID" (layer "F.Cu") (at 15 5)
    (property "Reference" "U1") (zone_connect 0)
    (pad "1" smd rect (at 0 0) (size 1 1.7) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:FAR" (layer "F.Cu") (at 27 5)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0)) (min_thickness 0.05) (fill yes)
    (polygon (pts (xy 2 4) (xy 28 4) (xy 28 6) (xy 2 6)))
  )
)
"""
            res_zc = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "zero_clr.kicad_pcb", zero_clr_pcb))),
                1, ["J1.1"], {"U2.1": 0.5}, pour_mesh_mm=0.1,
            )
            self.assertTrue(res_zc["complete"])

            # Catch 5: unanchored higher-priority foreign island does NOT sever lower pour
            unanch_txt = _POWER_DROP_POUR_GAP_PCB.replace(
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))',
                '(zone (net 2) (net_name "BLOCKER") (layer "F.Cu") (priority 5)\n'
                '    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)\n'
                '    (polygon (pts (xy 22 1) (xy 26 1) (xy 26 19) (xy 22 19)))\n'
                '  )',
            )
            res_unanch = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "unanch.kicad_pcb", unanch_txt))),
                1, ["J1.1"], {"U2.1": 0.5},
            )
            self.assertTrue(res_unanch["complete"])

            # Catch 6: overlapping same-net pours conduct seamlessly
            ov_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 32 10)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 21 2) (xy 21 18) (xy 2 18)))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 19 2) (xy 38 2) (xy 38 18) (xy 19 18)))
  )
)
"""
            res_ov = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "overlap.kicad_pcb", ov_pcb))),
                1, ["J1.1"], {"U2.1": 0.5},
            )
            self.assertTrue(res_ov["complete"])

            # Catch 7: narrow 0.8 mm strip still conducts at 2.0 mm coarse mesh
            strip_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 30 10) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 4 5)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.6 0.6) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 24 5)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.6 0.6) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 3 4.6) (xy 25 4.6) (xy 25 5.4) (xy 3 5.4)))
  )
)
"""
            res_narrow = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "narrow.kicad_pcb", strip_pcb))),
                1, ["J1.1"], {"U1.1": 0.5}, pour_mesh_mm=2.0,
            )
            self.assertTrue(res_narrow["complete"])
            self.assertGreater(len(res_narrow["pours"]), 0)

            # Catch 8: transform pose on return-via drilled GND pad U1 covers SIG_COV_PAD
            rv_tx = _RETURN_VIAS_PCB.replace(
                '(footprint "U:IC1" (layer "F.Cu") (at 10 10)',
                '(footprint "U:IC1" (layer "F.Cu") (transform (translate 10 10) (rotate 0) (scale 1 1))',
            )
            rep_rv_tx = return_vias.return_via_coverage(
                parse_kicad_pcb(str(_write_pcb(tdp / "rv_tx.kicad_pcb", rv_tx))), distance=2.0
            )
            self.assertEqual(rep_rv_tx["uncovered"], 1)
            self.assertEqual([v["net"] for v in rep_rv_tx["uncovered_vias"]], ["SIG_BARE"])

            # Catch 9: H1, H1, and literal H1~2 resolve to H1, H1~3, H1~2
            lit_mh = _MOUNTING_HOLES_PCB.replace(
                '(footprint "MountingHole:M3" (layer "F.Cu") (at 10 10)',
                '(footprint "MountingHole:M3" (layer "F.Cu") (transform (translate 10 10) (rotate 0) (scale 1 1))',
            ).replace(
                '(footprint "MountingHole:M3_CLEAN" (layer "F.Cu") (at 10 30)\n'
                '    (property "Reference" "H2")\n'
                '    (pad "1" np_thru_hole circle (at 0 0) (size 3.2 3.2) (drill 3.2) (layers "*.Cu"))\n'
                '  )',
                '(footprint "MountingHole:M3_CLEAN" (layer "F.Cu") (transform (translate 10 30) (rotate 0) (scale 1 1))\n'
                '    (property "Reference" "H1")\n'
                '    (pad "1" np_thru_hole circle (at 0 0) (size 3.2 3.2) (drill 3.2) (layers "*.Cu"))\n'
                '  )\n'
                '  (footprint "MountingHole:M3_LIT" (layer "F.Cu") (at 30 30)\n'
                '    (property "Reference" "H1~2")\n'
                '    (pad "1" np_thru_hole circle (at 0 0) (size 3.2 3.2) (drill 3.2) (layers "*.Cu"))\n'
                '  )',
            )
            lit_pcb = parse_kicad_pcb(str(_write_pcb(tdp / "lit_tx.kicad_pcb", lit_mh)))
            lit_holes = {h.ref: (h.x, h.y) for h in mounting_holes.mounting_holes(lit_pcb)}
            self.assertAlmostEqual(lit_holes["H1"][1], 10.0, places=4)
            self.assertAlmostEqual(lit_holes["H1~3"][1], 30.0, places=4)
            self.assertAlmostEqual(lit_holes["H1~2"][0], 30.0, places=4)

            # Catch 10: trailing extra ')' rejects malformed root
            extra_p = _write_pcb(tdp / "extra.kicad_pcb", _POWER_DROP_NO_STACKUP_PCB + ")\n")
            _h_ex, s_ex = power_drop.layer_heights(parse_kicad_pcb(str(extra_p)))
            self.assertEqual(s_ex, "assumed")

            # Catch 12: non-list `net_settings.classes` does not crash DelayModel
            bad_cls_p = _write_pcb(tdp / "bad_cls.kicad_pcb", _TUNING_PCB)
            (tdp / "bad_cls.kicad_pro").write_text('{"net_settings": {"classes": 12}}', encoding="utf-8")
            dm_cls = tuning_profiles.DelayModel(str(bad_cls_p), parse_kicad_pcb(str(bad_cls_p)))
            self.assertEqual(dm_cls.profiles, {})

            # Catch 13: reach(3.2, nan) and 10**400 raise ValueError across public entry points
            huge_int = 10 ** 400
            with self.assertRaises(ValueError):
                mounting_holes.reach(3.2, float("nan"))
            with self.assertRaises(ValueError):
                mounting_holes.reach(3.2, huge_int)
            with self.assertRaises(ValueError):
                mounting_holes.hole_copper(lit_pcb, huge_int)
            with self.assertRaises(ValueError):
                return_vias.return_via_coverage(lit_pcb, huge_int)
            with self.assertRaises(ValueError):
                reference_plane.reference_plane_report(lit_pcb, step=huge_int)

    def test_19_pass4_regression_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Catch 1: duplicate/offset overlapping same-net pour preserves exact single-sheet drop
            base_pour = _POWER_DROP_POUR_GAP_PCB.replace(
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))', ""
            )
            dup_pour = base_pour.replace(
                '(polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))\n  )',
                '(polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))\n  )\n'
                '  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)\n'
                '    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)\n'
                '    (polygon (pts (xy 2.5 2) (xy 38 2) (xy 38 18) (xy 2.5 18)))\n  )',
            )
            r_one = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "one_p.kicad_pcb", base_pour))),
                1, ["J1.1"], {"U2.1": 1.0}, pour_mesh_mm=1.0,
            )
            r_dup = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "dup_p.kicad_pcb", dup_pour))),
                1, ["J1.1"], {"U2.1": 1.0}, pour_mesh_mm=1.0,
            )
            self.assertTrue(r_one["complete"] and r_dup["complete"])
            self.assertAlmostEqual(r_one["max_drop_mv"], r_dup["max_drop_mv"], delta=0.05)

            # Catch 2: track crossing 0.6 mm strip connects even at 2.0 mm coarse mesh
            narrow_cross = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 30 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 2 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 15 17)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 14.7 2) (xy 15.3 2) (xy 15.3 18) (xy 14.7 18)))
  )
  (segment (start 2 10) (end 28 10) (width 0.3) (layer "F.Cu") (net 1))
)
"""
            r_nc = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "nc2.kicad_pcb", narrow_cross))),
                1, ["J1.1"], {"U1.1": 0.5}, pour_mesh_mm=2.0,
            )
            self.assertTrue(r_nc["complete"])

            # Catch 3 & 4: unanchored foreign stripe is NOT reported by FillReader.net_at,
            # while a foreign stripe crossed by interior of its own track IS kept!
            unanch_txt = _POWER_DROP_POUR_GAP_PCB.replace(
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))',
                '(zone (net 2) (net_name "BLOCKER") (layer "F.Cu") (priority 5)\n'
                '    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)\n'
                '    (polygon (pts (xy 22 1) (xy 26 1) (xy 26 19) (xy 22 19)))\n'
                '  )',
            )
            unanch_pcb = parse_kicad_pcb(str(_write_pcb(tdp / "unanch_rp.kicad_pcb", unanch_txt)))
            fr_u = reference_plane.FillReader(unanch_pcb)
            self.assertEqual(fr_u.net_at("F.Cu", 24.0, 15.0), "+3V3")

            int_trk_txt = unanch_txt.replace(
                '(polygon (pts (xy 22 1) (xy 26 1) (xy 26 19) (xy 22 19)))\n  )',
                '(polygon (pts (xy 22 1) (xy 26 1) (xy 26 19) (xy 22 19)))\n  )\n'
                '  (segment (start 1 10) (end 39 10) (width 0.2) (layer "F.Cu") (net 2))',
            )
            r_int = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "int_blk.kicad_pcb", int_trk_txt))),
                1, ["J1.1"], {"U2.1": 0.5},
            )
            self.assertFalse(r_int["complete"])

            # Catch 6: quoted `(pinfunction "(zone_connect 0)")` does NOT disconnect pad
            pf_txt = base_pour.replace(
                '(pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))',
                '(pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3") (pinfunction "(zone_connect 0)"))',
            )
            r_pf = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "pf.kicad_pcb", pf_txt))),
                1, ["J1.1"], {"U2.1": 0.5},
            )
            self.assertTrue(r_pf["complete"])

            # Catch 7: pads_near finds transformed pad at (15, 10)
            tx_pads = _MOUNTING_HOLES_PCB.replace(
                '(footprint "MountingHole:M3_CLEAN" (layer "F.Cu") (at 10 30)',
                '(footprint "U:NEAR" (layer "F.Cu") (transform (translate 12 10) (rotate 0) (scale 1 1))\n'
                '    (property "Reference" "U9")\n'
                '    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG_INTRUDER"))\n'
                '  )\n  (footprint "MountingHole:M3_CLEAN" (layer "F.Cu") (at 10 30)',
            )
            tx_pads_pcb = parse_kicad_pcb(str(_write_pcb(tdp / "tx_pads.kicad_pcb", tx_pads)))
            near = mounting_holes.pads_near(tx_pads_pcb, 10.0, 10.0, 3.2, skip_refs={"H1"})
            self.assertTrue(any(h["ref"] == "U9" for h in near))

            # Catch 8: list `netclass` and `10**400` `via_prop_delay` do NOT crash DelayModel
            tp_p = _write_pcb(tdp / "mal_tp.kicad_pcb", _TUNING_PCB)
            (tdp / "mal_tp.kicad_pro").write_text(
                '{"tuning_profiles": {"tuning_profiles_impedance_geometric": ['
                '{"profile_name": "BIG", "type": 0, "target_impedance": 50.0, '
                '"enable_time_domain_tuning": true, "via_prop_delay": ' + ("1" + "0" * 400) + '}]}, '
                '"net_settings": {"netclass_patterns": [{"pattern": "DDR_0", "netclass": ["Clock"]}]}}',
                encoding="utf-8",
            )
            dm_mal = tuning_profiles.DelayModel(str(tp_p), parse_kicad_pcb(str(tp_p)))
            self.assertEqual(dm_mal.profiles, {})
            self.assertIn("BIG", dm_mal.unread)

    def test_20_pass5_regression_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            base_pour = _POWER_DROP_POUR_GAP_PCB.replace(
                '(segment (start 24 1) (end 24 19) (width 2.0) (layer "F.Cu") (net 2))', ""
            )

            # Catch 1: 76 collinear 0.5 mm segments across pour at 2 mm mesh do NOT short to 0 mV
            segs_76 = "\n".join(
                f'  (segment (start {1 + 0.5 * i:.1f} 10) (end {1.5 + 0.5 * i:.1f} 10) (width 0.5) (layer "F.Cu") (net 1))'
                for i in range(76)
            )
            split_76_pcb = base_pour.replace("\n)\n", "\n" + segs_76 + "\n)\n")
            r_76 = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "split76.kicad_pcb", split_76_pcb))),
                1, ["J1.1"], {"U2.1": 1.0}, pour_mesh_mm=2.0,
            )
            self.assertTrue(r_76["complete"])
            self.assertGreater(r_76["max_drop_mv"], 0.1)

            # Catch 2: foreign higher-priority pour 0.3 mm outside 0.4 mm strip with 1.0 mm clearance severs strip
            adj_blk_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "BLK")
  (gr_rect (start 0 0) (end 30 15) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 3 5)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.4 0.4) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 27 5)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.4 0.4) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "R:B" (layer "F.Cu") (at 15 7)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 2 "BLK"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 1.0)) (min_thickness 0.1) (fill yes)
    (polygon (pts (xy 2 4.8) (xy 28 4.8) (xy 28 5.2) (xy 2 5.2)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (connect_pads (clearance 1.0)) (min_thickness 0.1) (fill yes)
    (polygon (pts (xy 13 5.5) (xy 17 5.5) (xy 17 9) (xy 13 9)))
  )
)
"""
            r_adj = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "adj_blk.kicad_pcb", adj_blk_pcb))),
                1, ["J1.1"], {"U1.1": 0.5},
            )
            self.assertFalse(r_adj["complete"])

            # Catch 3: FillReader removes newly disconnected island on right of retained higher-priority stripe
            cut_isl_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "BLK")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "R:B" (layer "F.Cu") (at 24 10)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "BLK"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 22 1) (xy 26 1) (xy 26 19) (xy 22 19)))
  )
)
"""
            fr_cut = reference_plane.FillReader(
                parse_kicad_pcb(str(_write_pcb(tdp / "cut_isl.kicad_pcb", cut_isl_pcb)))
            )
            self.assertEqual(fr_cut.net_at("F.Cu", 10.0, 10.0), "+3V3")
            self.assertIsNone(fr_cut.net_at("F.Cu", 32.0, 10.0))

            # Catch 4: overlapping same-net extension pour stays kept in FillReader
            ext_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 34 2) (xy 34 18) (xy 2 18)))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 30 2) (xy 38 2) (xy 38 18) (xy 30 18)))
  )
)
"""
            fr_ext = reference_plane.FillReader(
                parse_kicad_pcb(str(_write_pcb(tdp / "ext.kicad_pcb", ext_pcb)))
            )
            self.assertEqual(fr_ext.net_at("F.Cu", 32.0, 15.0), "+3V3")
            self.assertEqual(fr_ext.net_at("F.Cu", 36.0, 15.0), "+3V3")

            # Catch 7: circular corner clearance at (18.4, 5.4) (dist 2.26 mm > 2.0 mm from corner (20, 7))
            corner_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "BLK")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "R:B" (layer "F.Cu") (at 24 10)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "BLK"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 2.0)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (connect_pads (clearance 2.0)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 20 7) (xy 30 7) (xy 30 15) (xy 20 15)))
  )
)
"""
            fr_cor = reference_plane.FillReader(
                parse_kicad_pcb(str(_write_pcb(tdp / "corner.kicad_pcb", corner_pcb)))
            )
            self.assertEqual(fr_cor.net_at("F.Cu", 18.4, 5.4), "+3V3")

            # Catch 8: huge pour_mesh_mm=10000 succeeds cleanly without huge allocation
            r_huge = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "huge_mesh.kicad_pcb", base_pour))),
                1, ["J1.1"], {"U2.1": 0.5}, pour_mesh_mm=10000.0,
            )
            self.assertTrue(r_huge["complete"])
            self.assertEqual(r_huge["pours"][0]["cells"], 1)

    def test_21_pass6_regression_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Catch 1: adding a longer parallel detour NEVER raises drop across overlapping end caps
            cap_base = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+5V")
  (gr_rect (start 0 0) (end 40 30) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 2 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 12 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+5V"))
  )
  (segment (start 2 10) (end 7 10) (width 0.5) (layer "F.Cu") (net 1))
  (segment (start 7.3 10) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))
)
"""
            cap_detour = cap_base.replace(
                '  (segment (start 7.3 10) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))\n)',
                '  (segment (start 7.3 10) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))\n'
                '  (segment (start 2 10) (end 2 28) (width 0.5) (layer "F.Cu") (net 1))\n'
                '  (segment (start 2 28) (end 12 28) (width 0.5) (layer "F.Cu") (net 1))\n'
                '  (segment (start 12 28) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))\n)',
            )
            r_cap0 = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "cap0.kicad_pcb", cap_base))),
                1, ["J1.1"], {"U1.1": 1.0},
            )
            r_cap1 = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "cap1.kicad_pcb", cap_detour))),
                1, ["J1.1"], {"U1.1": 1.0},
            )
            self.assertTrue(r_cap0["complete"])
            self.assertTrue(r_cap1["complete"])
            self.assertLess(r_cap1["max_drop_mv"], r_cap0["max_drop_mv"])

            # Catch 2: overlap-anchored foreign pour severs +3V3 in BOTH FillReader and power_drop
            ov_blk_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "BLK")
  (gr_rect (start 0 0) (end 40 30) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 35 10)
    (property "Reference" "U2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "R:BLK" (layer "F.Cu") (at 20 26)
    (property "Reference" "R9")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "BLK"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 18 1) (xy 22 1) (xy 22 22) (xy 18 22)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 16 20) (xy 24 20) (xy 24 28) (xy 16 28)))
  )
)
"""
            ov_blk_board = parse_kicad_pcb(str(_write_pcb(tdp / "ov_blk.kicad_pcb", ov_blk_pcb)))
            fr_ov_blk = reference_plane.FillReader(ov_blk_board)
            self.assertEqual(fr_ov_blk.net_at("F.Cu", 20.0, 10.0), "BLK")
            r_ov_blk = power_drop.solve_net(ov_blk_board, 1, ["J1.1"], {"U2.1": 0.5})
            self.assertFalse(r_ov_blk["complete"])
            self.assertTrue(r_ov_blk["loads"][0].get("unreached", False))

            # Catch 3: lower-priority anchored pour anchors higher-priority overlapping same-net extension
            hi_ext_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 34 2) (xy 34 18) (xy 2 18)))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 1)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 30 2) (xy 38 2) (xy 38 18) (xy 30 18)))
  )
)
"""
            fr_hi_ext = reference_plane.FillReader(
                parse_kicad_pcb(str(_write_pcb(tdp / "hi_ext.kicad_pcb", hi_ext_pcb)))
            )
            self.assertEqual(fr_hi_ext.net_at("F.Cu", 36.0, 15.0), "+3V3")

            # Catch 4: circular dilation uses exact physical f_clr^2, not ceil(f_clr/cell)^2
            import numpy as np
            from types import SimpleNamespace
            fm_stub = SimpleNamespace(x0=0.0, y0=0.0, cell=0.08)
            kept_one = np.zeros((7, 7), dtype=bool)
            kept_one[3, 3] = True
            dil = power_drop._dilated_foreign_on_target(kept_one, fm_stub, 0.09, 0.0, 0.0, 0.08, 7, 7)
            self.assertTrue(bool(dil[4, 3]))   # 0.08 mm <= 0.09 mm
            self.assertFalse(bool(dil[4, 4]))  # 0.113 mm > 0.09 mm
            self.assertFalse(bool(dil[5, 3]))  # 0.16 mm > 0.09 mm

            # Catch 5: omitted zone clearance defaults to fork default (0.2 mm), explicit 0 stays 0
            omit_clr_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "BLK")
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "R:B" (layer "F.Cu") (at 24 10)
    (property "Reference" "R1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "BLK"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 20 7) (xy 30 7) (xy 30 15) (xy 20 15)))
  )
)
"""
            fr_omit = reference_plane.FillReader(
                parse_kicad_pcb(str(_write_pcb(tdp / "omit_clr.kicad_pcb", omit_clr_pcb)))
            )
            self.assertIsNone(fr_omit.net_at("F.Cu", 19.88, 10.0))
            self.assertEqual(reference_plane._zone_clearance(SimpleNamespace(clearance=0.0)), 0.0)
            self.assertGreater(reference_plane._zone_clearance(SimpleNamespace(clearance=None)), 0.0)

            # Catch 6: rotated transform footprint does NOT double-rotate rectangular or custom pad
            from check_drc import point_to_pad_distance
            rot_at = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "N1")
  (footprint "U:ROT" (layer "F.Cu") (at 5 10 90)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0 90) (size 4 1) (layers "F.Cu") (net 1 "N1"))
    (pad "2" smd custom (at 2 0 90) (size 0.5 0.5) (layers "F.Cu") (net 1 "N1")
      (primitives (gr_poly (pts (xy -2 -0.5) (xy 2 -0.5) (xy 2 0.5) (xy -2 0.5)) (width 0) (fill yes))))
  )
)
"""
            rot_tx = rot_at.replace(
                '(at 5 10 90)',
                '(transform (translate 5 10) (rotate 90) (scale 1 1))',
            )
            p_at = parse_kicad_pcb(str(_write_pcb(tdp / "rot_at.kicad_pcb", rot_at)))
            p_tx = mounting_holes._normalized_pcb_for_transforms(
                parse_kicad_pcb(str(_write_pcb(tdp / "rot_tx.kicad_pcb", rot_tx)))
            )
            for idx_p, pt in ((0, (5.0, 11.5)), (1, (5.0, 13.5))):
                d_at = point_to_pad_distance(pt[0], pt[1], p_at.footprints["U1"].pads[idx_p])
                d_tx = point_to_pad_distance(pt[0], pt[1], p_tx.footprints["U1"].pads[idx_p])
                self.assertAlmostEqual(d_tx, d_at, places=4)

            # Catch 7: legacy (tstamp ...) zones with identical outer rings keep exact solid/none on reorder
            ts_pcb = """(kicad_pcb
  (version 20211014) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (tstamp 11111111-1111-1111-1111-111111111111)
    (connect_pads yes (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 0 0) (xy 20 0) (xy 20 20) (xy 0 20)))
    (polygon (pts (xy 2 2) (xy 4 2) (xy 4 4) (xy 2 4)))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (tstamp 22222222-2222-2222-2222-222222222222)
    (connect_pads no (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 0 0) (xy 20 0) (xy 20 20) (xy 0 20)))
    (polygon (pts (xy 10 10) (xy 12 10) (xy 12 12) (xy 10 12)))
  )
)
"""
            ts_board = parse_kicad_pcb(str(_write_pcb(tdp / "ts_zones.kicad_pcb", ts_pcb)))
            self.assertEqual(len(ts_board.zones), 2)
            z_solid, z_none = ts_board.zones[0], ts_board.zones[1]
            ts_board.zones = [z_none, z_solid]
            zmap = power_drop._build_zone_mode_map(ts_board)
            self.assertEqual(zmap.get(id(z_solid)), "solid")
            self.assertEqual(zmap.get(id(z_none)), "none")

            # Catch 8: narrow 0.8 mm strip drop stays consistent across 0.25 mm, 2 mm, and 4 mm meshes
            narrow_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 30 10) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 2 5)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.6 0.6) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 26 5)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.6 0.6) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 1 4.6) (xy 27 4.6) (xy 27 5.4) (xy 1 5.4)))
  )
)
"""
            nb = parse_kicad_pcb(str(_write_pcb(tdp / "narrow_aniso.kicad_pcb", narrow_pcb)))
            d025 = power_drop.solve_net(nb, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=0.25)["max_drop_mv"]
            d200 = power_drop.solve_net(nb, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=2.0)["max_drop_mv"]
            d400 = power_drop.solve_net(nb, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=4.0)["max_drop_mv"]
            self.assertGreater(d200, d025 * 0.85)
            self.assertLess(d200, d025 * 1.15)
            self.assertGreater(d400, d025 * 0.80)
            self.assertLess(d400, d025 * 1.15)

            # Catch 9: 0.5 mm slot in globally connected pour is NOT shorted at 1 mm coarse mesh
            def _slot_pcb(slot_end_x: float) -> str:
                return f"""(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "SLOT")
  (gr_rect (start 0 0) (end 44 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 4 7)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 4 13)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.16) (fill yes)
    (polygon (pts (xy 1 2) (xy 42 2) (xy 42 18) (xy 1 18)))
  )
  (segment (start 1 10) (end {slot_end_x} 10) (width 0.1) (layer "F.Cu") (net 2))
)
"""
            b_short = parse_kicad_pcb(str(_write_pcb(tdp / "slot16.kicad_pcb", _slot_pcb(16.0))))
            b_long = parse_kicad_pcb(str(_write_pcb(tdp / "slot36.kicad_pcb", _slot_pcb(36.0))))
            s16 = power_drop.solve_net(b_short, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=1.0)["max_drop_mv"]
            s36 = power_drop.solve_net(b_long, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=1.0)["max_drop_mv"]
            self.assertGreater(s16, 1.5)
            self.assertGreater(s36, s16 * 1.8)

    def test_22_pass7_regression_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Finding 2: skinny 0.1 mm bypass across 0.3 mm cap gap strictly lowers drop
            cap_base = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+5V")
  (gr_rect (start 0 0) (end 20 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 2 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 12 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+5V"))
  )
  (segment (start 2 10) (end 7 10) (width 0.5) (layer "F.Cu") (net 1))
  (segment (start 7.3 10) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))
)
"""
            cap_skinny = cap_base.replace(
                '  (segment (start 7.3 10) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))\n)',
                '  (segment (start 7.3 10) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))\n'
                '  (segment (start 7 10) (end 7.15 10.02) (width 0.1) (layer "F.Cu") (net 1))\n'
                '  (segment (start 7.15 10.02) (end 7.3 10) (width 0.1) (layer "F.Cu") (net 1))\n)',
            )
            r0 = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "c0.kicad_pcb", cap_base))), 1, ["J1.1"], {"U1.1": 1.0})
            r1 = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "c1.kicad_pcb", cap_skinny))), 1, ["J1.1"], {"U1.1": 1.0})
            self.assertTrue(r0["complete"] and r1["complete"])
            self.assertLess(r1["max_drop_mv"], r0["max_drop_mv"])

            # Finding 3: severed prio-0 island + padless prio-4 extension on isolated side BOTH drop to None
            boot_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "BLK")
  (gr_rect (start 0 0) (end 40 30) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "R:BLK" (layer "F.Cu") (at 20 26)
    (property "Reference" "R9")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "BLK"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 2) (xy 38 2) (xy 38 18) (xy 2 18)))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 4)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 25 4) (xy 36 4) (xy 36 16) (xy 25 16)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 18 1) (xy 22 1) (xy 22 22) (xy 18 22)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 5)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 16 20) (xy 24 20) (xy 24 28) (xy 16 28)))
  )
)
"""
            fr_boot = reference_plane.FillReader(parse_kicad_pcb(str(_write_pcb(tdp / "boot.kicad_pcb", boot_pcb))))
            self.assertEqual(fr_boot.net_at("F.Cu", 10.0, 10.0), "+3V3")
            self.assertEqual(fr_boot.net_at("F.Cu", 20.0, 10.0), "BLK")
            self.assertIsNone(fr_boot.net_at("F.Cu", 27.0, 10.0))

            # Finding 4: rotated 67 deg transform footprint with 25 deg offset pad matches (at ... 67)
            off_at = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "N1")
  (footprint "U:OFF" (layer "F.Cu") (at 8 10 67)
    (property "Reference" "U1")
    (pad "1" thru_hole oval (at 2 1 25) (size 2.4 1.2) (drill 0.8 (offset 0.8 0)) (layers "*.Cu") (net 1 "N1"))
  )
)
"""
            off_tx = off_at.replace(
                '(at 8 10 67)',
                '(transform (translate 8 10) (rotate 67) (scale 1 1))',
            )
            pa = parse_kicad_pcb(str(_write_pcb(tdp / "off_at.kicad_pcb", off_at))).footprints["U1"].pads[0]
            pt = mounting_holes._normalized_pcb_for_transforms(
                parse_kicad_pcb(str(_write_pcb(tdp / "off_tx.kicad_pcb", off_tx)))
            ).footprints["U1"].pads[0]
            self.assertAlmostEqual(pt.hole_x, pa.hole_x, places=4)
            self.assertAlmostEqual(pt.hole_y, pa.hole_y, places=4)
            self.assertAlmostEqual(pt.global_x, pa.global_x, places=4)
            self.assertAlmostEqual(pt.global_y, pa.global_y, places=4)

            # Finding 5: 45-degree rotated 0.8 mm wide pour strip stays accurate at 0.25, 2, 4 mm mesh
            c45 = 0.70710678
            # Strip centered along (4,4) -> (20,20), half-width 0.4 mm perpendicular (-c45, c45)
            dx_p, dy_p = -0.4 * c45, 0.4 * c45
            diag_pcb = f"""(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 26 26) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 5)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 19 19)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts
      (xy {4.0 + dx_p:.4f} {4.0 + dy_p:.4f})
      (xy {20.0 + dx_p:.4f} {20.0 + dy_p:.4f})
      (xy {20.0 - dx_p:.4f} {20.0 - dy_p:.4f})
      (xy {4.0 - dx_p:.4f} {4.0 - dy_p:.4f})))
  )
)
"""
            db = parse_kicad_pcb(str(_write_pcb(tdp / "diag.kicad_pcb", diag_pcb)))
            dd025 = power_drop.solve_net(db, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=0.25)["max_drop_mv"]
            dd200 = power_drop.solve_net(db, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=2.0)["max_drop_mv"]
            dd400 = power_drop.solve_net(db, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=4.0)["max_drop_mv"]
            self.assertGreater(dd200, dd025 * 0.90)
            self.assertGreater(dd400, dd025 * 0.90)

            # Finding 6: pads on opposite banks of a slot tip NEVER short to 0 mV at 2 or 4 mm mesh
            tip_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "SLOT")
  (gr_rect (start 0 0) (end 16 16) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 8.45)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.3 0.3) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 5 9.55)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.3 0.3) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.16) (fill yes)
    (polygon (pts (xy 1 2) (xy 14 2) (xy 14 14) (xy 1 14)))
  )
  (segment (start 1 9) (end 6 9) (width 0.1) (layer "F.Cu") (net 2))
)
"""
            tb = parse_kicad_pcb(str(_write_pcb(tdp / "slot_tip.kicad_pcb", tip_pcb)))
            dt025 = power_drop.solve_net(tb, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=0.25)["max_drop_mv"]
            dt200 = power_drop.solve_net(tb, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=2.0)["max_drop_mv"]
            dt400 = power_drop.solve_net(tb, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=4.0)["max_drop_mv"]
            self.assertGreater(dt200, dt025 * 0.70)
            self.assertGreater(dt400, dt025 * 0.70)

            # Finding 7: DelayModel resolves connected pad on transformed footprint (verify actual replacement!)
            tp_tx_pcb = _TUNING_PCB.replace(
                '(footprint "U:RAM" (layer "B.Cu") (at 20 0)',
                '(footprint "U:RAM" (layer "B.Cu") (transform (translate 20 0) (rotate 0) (scale 1 1))',
            )
            self.assertNotEqual(tp_tx_pcb, _TUNING_PCB)
            tp_at_p = _write_pcb(tdp / "tp_at.kicad_pcb", _TUNING_PCB)
            tp_tx_p = _write_pcb(tdp / "tp_tx.kicad_pcb", tp_tx_pcb)
            pro_payload = json.dumps({
                "net_settings": {
                    "classes": [{"name": "Default", "priority": 2147483647, "tuning_profile": "P1"}],
                },
                "tuning_profiles": {
                    "tuning_profiles_impedance_geometric": [{
                        "profile_name": "P1",
                        "type": 0,
                        "enable_time_domain_tuning": True,
                        "target_impedance": 50.0,
                        "via_prop_delay": 0,
                        "layer_entries": [{
                            "signal_layer": "F.Cu",
                            "top_reference_layer": "",
                            "bottom_reference_layer": "In1.Cu",
                            "delay": 6000000,
                            "diff_pair_gap": 0.0,
                            "width": 0.2,
                        }],
                    }]
                },
            })
            (tdp / "tp_at.kicad_pro").write_text(pro_payload, encoding="utf-8")
            (tdp / "tp_tx.kicad_pro").write_text(pro_payload, encoding="utf-8")
            ps_at, _ = tuning_profiles.DelayModel(str(tp_at_p), parse_kicad_pcb(str(tp_at_p))).net_delay(1)
            ps_tx, _ = tuning_profiles.DelayModel(str(tp_tx_p), parse_kicad_pcb(str(tp_tx_p))).net_delay(1)
            self.assertIsNotNone(ps_tx)
            self.assertAlmostEqual(ps_tx, ps_at, places=4)

            # Finding 8: return_vias measures to plated barrel (3.0 mm -> uncovered), not offset copper (2.5 mm)
            rv_off_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "GND") (net 2 "SIG")
  (footprint "J:G" (layer "F.Cu") (at 10 10)
    (property "Reference" "J1")
    (pad "1" thru_hole oval (at 0 0) (size 2.0 1.2) (drill 0.8 (offset 0.5 0)) (layers "*.Cu") (net 1 "GND"))
  )
  (via (at 13.0 10.0) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))
)
"""
            rv_off = return_vias.return_via_coverage(
                parse_kicad_pcb(str(_write_pcb(tdp / "rv_off.kicad_pcb", rv_off_pcb))), 2.7
            )
            self.assertEqual(rv_off["signal_vias"], 1)
            self.assertEqual(rv_off["uncovered"], 1)

    def test_23_pass8_regression_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # Pass 8 #1: idempotent normalization for 90 deg rotation about origin in ReturnViaModel
            rot0_at = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "GND") (net 2 "SIG")
  (footprint "J:G" (layer "F.Cu") (at 0 0 90)
    (property "Reference" "J1")
    (pad "1" thru_hole circle (at 2 0 90) (size 1.2 1.2) (drill 0.6) (layers "*.Cu") (net 1 "GND"))
  )
  (via (at -2.0 0.1) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))
)
"""
            rot0_tx = rot0_at.replace(
                '(at 0 0 90)',
                '(transform (translate 0 0) (rotate 90) (scale 1 1))',
            )
            rv_at = return_vias.return_via_coverage(parse_kicad_pcb(str(_write_pcb(tdp / "r0a.kicad_pcb", rot0_at))), 0.3)
            rv_tx = return_vias.return_via_coverage(parse_kicad_pcb(str(_write_pcb(tdp / "r0t.kicad_pcb", rot0_tx))), 0.3)
            self.assertEqual(rv_at["uncovered"], 1)
            self.assertEqual(rv_tx["uncovered"], 1)

            # Pass 8 #2: adding 0.65 mm parallel segments on top of 0.5 mm bypass strictly lowers drop
            cap_mid = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+5V")
  (gr_rect (start 0 0) (end 20 20) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 2 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 12 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "+5V"))
  )
  (segment (start 2 10) (end 7 10) (width 0.5) (layer "F.Cu") (net 1))
  (segment (start 7.3 10) (end 12 10) (width 0.5) (layer "F.Cu") (net 1))
  (segment (start 7 10) (end 7.15 10.02) (width 0.5) (layer "F.Cu") (net 1))
  (segment (start 7.15 10.02) (end 7.3 10) (width 0.5) (layer "F.Cu") (net 1))
)
"""
            cap_more = cap_mid.replace(
                '  (segment (start 7.15 10.02) (end 7.3 10) (width 0.5) (layer "F.Cu") (net 1))\n)',
                '  (segment (start 7.15 10.02) (end 7.3 10) (width 0.5) (layer "F.Cu") (net 1))\n'
                '  (segment (start 7.15 10.02) (end 7.225 10.04) (width 0.65) (layer "F.Cu") (net 1))\n'
                '  (segment (start 7.225 10.04) (end 7.3 10) (width 0.65) (layer "F.Cu") (net 1))\n)',
            )
            rm0 = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "cm0.kicad_pcb", cap_mid))), 1, ["J1.1"], {"U1.1": 1.0})
            rm1 = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "cm1.kicad_pcb", cap_more))), 1, ["J1.1"], {"U1.1": 1.0})
            self.assertLess(rm1["max_drop_mv"], rm0["max_drop_mv"])

            # Pass 8 #3: mutually-inhibiting cross-priority cycle is deterministic & invariant to unrelated zone
            cyc_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3") (net 2 "BLK") (net 3 "IDLE")
  (gr_rect (start 0 0) (end 45 35) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:A" (layer "F.Cu") (at 5 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "J:B" (layer "F.Cu") (at 35 20)
    (property "Reference" "J2")
    (pad "1" smd rect (at 0 0) (size 1 1) (layers "F.Cu") (net 2 "BLK"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 2 7) (xy 30 7) (xy 30 13) (xy 2 13)))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 4)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 23 11) (xy 27 11) (xy 27 26) (xy 23 26)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 10 17) (xy 38 17) (xy 38 23) (xy 10 23)))
  )
  (zone (net 2) (net_name "BLK") (layer "F.Cu") (priority 4)
    (connect_pads (clearance 0.25)) (min_thickness 0.2) (fill yes)
    (polygon (pts (xy 13 4) (xy 17 4) (xy 17 19) (xy 13 19)))
  )
)
"""
            cyc_extra = cyc_pcb.rstrip()[:-1] + (
                '  (zone (net 3) (net_name "IDLE") (layer "F.Cu") (priority 0)\n'
                '    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)\n'
                '    (polygon (pts (xy 40 30) (xy 41 30) (xy 41 31) (xy 40 31)))\n'
                '  )\n)\n'
            )
            fr_c0 = reference_plane.FillReader(parse_kicad_pcb(str(_write_pcb(tdp / "cyc0.kicad_pcb", cyc_pcb))))
            fr_c1 = reference_plane.FillReader(parse_kicad_pcb(str(_write_pcb(tdp / "cyc1.kicad_pcb", cyc_extra))))
            self.assertEqual(fr_c0.net_at("F.Cu", 15.0, 10.0), fr_c1.net_at("F.Cu", 15.0, 10.0))
            self.assertEqual(fr_c0.net_at("F.Cu", 25.0, 20.0), fr_c1.net_at("F.Cu", 25.0, 20.0))

            # Pass 8 #4 & #5: 1.6 mm diagonal strip consistent across 0.25/1/2/4 mm + extreme 1e18 / 1e308 mesh
            c45 = 0.70710678
            dx_p, dy_p = -0.8 * c45, 0.8 * c45
            diag16_pcb = f"""(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+3V3")
  (gr_rect (start 0 0) (end 26 26) (stroke (width 0.1)) (layer "Edge.Cuts"))
  (footprint "J:SRC" (layer "F.Cu") (at 5 5)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "+3V3"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 19 19)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "+3V3"))
  )
  (zone (net 1) (net_name "+3V3") (layer "F.Cu") (priority 0)
    (connect_pads (clearance 0.2)) (min_thickness 0.2) (fill yes)
    (polygon (pts
      (xy {4.0 + dx_p:.4f} {4.0 + dy_p:.4f})
      (xy {20.0 + dx_p:.4f} {20.0 + dy_p:.4f})
      (xy {20.0 - dx_p:.4f} {20.0 - dy_p:.4f})
      (xy {4.0 - dx_p:.4f} {4.0 - dy_p:.4f})))
  )
)
"""
            d16b = parse_kicad_pcb(str(_write_pcb(tdp / "d16.kicad_pcb", diag16_pcb)))
            v025 = power_drop.solve_net(d16b, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=0.25)["max_drop_mv"]
            v200 = power_drop.solve_net(d16b, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=2.0)["max_drop_mv"]
            self.assertGreater(v200, v025 * 0.90)
            for huge_m in (1e18, 1e308):
                r_ex = power_drop.solve_net(d16b, 1, ["J1.1"], {"U1.1": 1.0}, pour_mesh_mm=huge_m)
                self.assertTrue(r_ex["complete"])

            # Pass 8 Additional: pads_near uses exact capsule distance for oval pads (no false bbox hit)
            oval_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "N1")
  (footprint "U:OVAL" (layer "F.Cu") (at 8 10)
    (property "Reference" "U1")
    (pad "1" smd oval (at 0 0) (size 4.0 1.0) (layers "F.Cu") (net 1 "N1"))
  )
)
"""
            ov_b = parse_kicad_pcb(str(_write_pcb(tdp / "oval_pad.kicad_pcb", oval_pcb)))
            self.assertEqual(mounting_holes.pads_near(ov_b, 10.7, 11.1, 2.0, ring=0.0), [])

            # Pass 9 #1: 95 x 0.4 mm subdivided straight trace keeps exact 36.48 mV and 1.0 A on every segment
            segs_95 = [
                f'  (segment (start {2.0 + i * 0.4:.4f} 10) (end {2.0 + (i + 1) * 0.4:.4f} 10) (width 0.5) (layer "F.Cu") (net 1))'
                for i in range(95)
            ]
            sub_base = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+5V")
  (footprint "J:SRC" (layer "F.Cu") (at 2 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 40 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "+5V"))
  )
"""
            r_1seg = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "s1.kicad_pcb", sub_base + '  (segment (start 2 10) (end 40 10) (width 0.5) (layer "F.Cu") (net 1))\n)\n'))),
                1, ["J1.1"], {"U1.1": 1.0},
            )
            r_95_fwd = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "s95f.kicad_pcb", sub_base + "\n".join(segs_95) + "\n)\n"))),
                1, ["J1.1"], {"U1.1": 1.0},
            )
            r_95_rev = power_drop.solve_net(
                parse_kicad_pcb(str(_write_pcb(tdp / "s95r.kicad_pcb", sub_base + "\n".join(reversed(segs_95)) + "\n)\n"))),
                1, ["J1.1"], {"U1.1": 1.0},
            )
            self.assertAlmostEqual(r_95_fwd["max_drop_mv"], r_1seg["max_drop_mv"], places=3)
            self.assertAlmostEqual(r_95_rev["max_drop_mv"], r_1seg["max_drop_mv"], places=3)
            self.assertEqual(len(r_95_fwd["segments"]), 95)
            for sr in r_95_fwd["segments"]:
                self.assertAlmostEqual(sr["current_a"], 1.0, places=3)

            # Pass 9 #2 + Pass 10 #1: parallel overlapping tracks with 0.2 mm pads exercise bridges
            # symmetrically on endpoint reversal AND stay Rayleigh-monotone when extended left to x=0
            par_fwd = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+5V")
  (footprint "J:SRC" (layer "F.Cu") (at 2 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.2 0.2) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 2 10.4)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.2 0.2) (layers "F.Cu") (net 1 "+5V"))
  )
  (segment (start 2 10) (end 40 10) (width 0.5) (layer "F.Cu") (net 1))
  (segment (start 1 10.4) (end 40 10.4) (width 0.5) (layer "F.Cu") (net 1))
)
"""
            par_rev = par_fwd.replace(
                '(segment (start 2 10) (end 40 10)', '(segment (start 40 10) (end 2 10)'
            ).replace(
                '(segment (start 1 10.4) (end 40 10.4)', '(segment (start 40 10.4) (end 1 10.4)'
            )
            par_ext = par_fwd.replace(
                '(segment (start 2 10) (end 40 10) (width 0.5) (layer "F.Cu") (net 1))',
                '(segment (start 0 10) (end 2 10) (width 0.5) (layer "F.Cu") (net 1))\n'
                '  (segment (start 2 10) (end 40 10) (width 0.5) (layer "F.Cu") (net 1))',
            )
            rp_f = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "pf.kicad_pcb", par_fwd))), 1, ["J1.1"], {"U1.1": 1.0})
            rp_r = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "pr.kicad_pcb", par_rev))), 1, ["J1.1"], {"U1.1": 1.0})
            rp_e = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "pe.kicad_pcb", par_ext))), 1, ["J1.1"], {"U1.1": 1.0})
            self.assertAlmostEqual(rp_f["max_drop_mv"], rp_r["max_drop_mv"], places=4)
            self.assertGreater(rp_f["max_drop_mv"], 0.3)
            self.assertLessEqual(rp_e["max_drop_mv"], rp_f["max_drop_mv"])

            # Pass 10 #2: shallow bend does NOT coalesce off load pad at (200, 10.09)
            bend_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+5V")
  (footprint "J:SRC" (layer "F.Cu") (at 0 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.06 0.06) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 200 10.09)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.06 0.06) (layers "F.Cu") (net 1 "+5V"))
  )
  (segment (start 0 10) (end 200 10.09) (width 0.08) (layer "F.Cu") (net 1))
  (segment (start 200 10.09) (end 400 10) (width 0.08) (layer "F.Cu") (net 1))
)
"""
            r_bend = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "bend.kicad_pcb", bend_pcb))), 1, ["J1.1"], {"U1.1": 1.0})
            self.assertTrue(r_bend["complete"])
            self.assertGreater(r_bend["max_drop_mv"], 1000.0)

            # Pass 10 #3: unequal widths (0.0996 vs 0.1004) do NOT coalesce -> orientation-invariant drop
            uw_a = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "+5V")
  (footprint "J:SRC" (layer "F.Cu") (at 0 10)
    (property "Reference" "J1")
    (pad "1" smd rect (at 0 0) (size 0.2 0.2) (layers "F.Cu") (net 1 "+5V"))
  )
  (footprint "U:LOAD" (layer "F.Cu") (at 38 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.2 0.2) (layers "F.Cu") (net 1 "+5V"))
  )
  (segment (start 0 10) (end 19 10) (width 0.0996) (layer "F.Cu") (net 1))
  (segment (start 19 10) (end 38 10) (width 0.1004) (layer "F.Cu") (net 1))
)
"""
            uw_b = uw_a.replace(
                '  (segment (start 0 10) (end 19 10) (width 0.0996) (layer "F.Cu") (net 1))\n'
                '  (segment (start 19 10) (end 38 10) (width 0.1004) (layer "F.Cu") (net 1))',
                '  (segment (start 38 10) (end 19 10) (width 0.1004) (layer "F.Cu") (net 1))\n'
                '  (segment (start 19 10) (end 0 10) (width 0.0996) (layer "F.Cu") (net 1))',
            )
            ruw_a = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "uwa.kicad_pcb", uw_a))), 1, ["J1.1"], {"U1.1": 1.0})
            ruw_b = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "uwb.kicad_pcb", uw_b))), 1, ["J1.1"], {"U1.1": 1.0})
            self.assertAlmostEqual(ruw_a["max_drop_mv"], ruw_b["max_drop_mv"], places=4)

            # Pass 11 #1: extending parallel track from x=2-40 to x=0-40 as ONE segment with pads at x=2.5
            # lowers drop (never raises it); subdividing first mm into 10 segments gives identical drop
            par25 = par_fwd.replace('(at 2 10)', '(at 2.5 10)').replace('(at 2 10.4)', '(at 2.5 10.4)')
            par25_ext = par25.replace('(segment (start 2 10) (end 40 10)', '(segment (start 0 10) (end 40 10)')
            sub10 = "\n".join(
                f'  (segment (start {2.0 + i * 0.1:.4f} 10) (end {2.0 + (i + 1) * 0.1:.4f} 10) (width 0.5) (layer "F.Cu") (net 1))'
                for i in range(10)
            ) + '\n  (segment (start 3 10) (end 40 10) (width 0.5) (layer "F.Cu") (net 1))'
            par25_sub10 = par25.replace(
                '  (segment (start 2 10) (end 40 10) (width 0.5) (layer "F.Cu") (net 1))', sub10
            )
            r25_0 = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "p25_0.kicad_pcb", par25))), 1, ["J1.1"], {"U1.1": 1.0})
            r25_e = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "p25_e.kicad_pcb", par25_ext))), 1, ["J1.1"], {"U1.1": 1.0})
            r25_s = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "p25_s.kicad_pcb", par25_sub10))), 1, ["J1.1"], {"U1.1": 1.0})
            self.assertLessEqual(r25_e["max_drop_mv"], r25_0["max_drop_mv"])
            self.assertAlmostEqual(r25_s["max_drop_mv"], r25_0["max_drop_mv"], places=4)

            # Pass 11 #2: extending track to cross angled overlapping track at x=41 lowers drop (never jumps!)
            ang_40 = par_fwd.replace(
                '(segment (start 1 10.4) (end 40 10.4) (width 0.5) (layer "F.Cu") (net 1))',
                '(segment (start 2 10.4) (end 80 9.6) (width 0.5) (layer "F.Cu") (net 1))',
            )
            ang_42 = ang_40.replace('(end 40 10)', '(end 42 10)')
            ra40 = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "a40.kicad_pcb", ang_40))), 1, ["J1.1"], {"U1.1": 1.0})
            ra42 = power_drop.solve_net(parse_kicad_pcb(str(_write_pcb(tdp / "a42.kicad_pcb", ang_42))), 1, ["J1.1"], {"U1.1": 1.0})
            self.assertLessEqual(ra42["max_drop_mv"], ra40["max_drop_mv"] + 1e-4)
            self.assertLess(ra42["max_drop_mv"], 2.0)

            # Pass 11 #3: tolerance-stepped joint (0.0004 mm step) behaves identically forward and reverse
            from types import SimpleNamespace
            s_a = SimpleNamespace(start_x=0.0, start_y=10.0, end_x=0.1, end_y=10.0, width=0.5, layer="F.Cu", net_id=1)
            s_b = SimpleNamespace(start_x=0.1, start_y=10.0004, end_x=100.0, end_y=10.0004, width=0.5, layer="F.Cu", net_id=1)
            m_fwd, _ = power_drop._coalesce_collinear_segments([s_a, s_b])
            m_rev, _ = power_drop._coalesce_collinear_segments([s_b, s_a])
            self.assertEqual(len(m_fwd), 2)
            self.assertEqual(len(m_rev), 2)

            # Pass 9 #3: paste-only drill-less pad is NOT reported as a mounting-hole collision
            paste_pcb = """(kicad_pcb
  (version 20240108) (generator "test") (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (net 0 "") (net 1 "N1")
  (footprint "U:PASTE" (layer "F.Cu") (at 10 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 2.0 2.0) (layers "F.Paste") (net 1 "N1"))
  )
)
"""
            self.assertEqual(
                mounting_holes.pads_near(parse_kicad_pcb(str(_write_pcb(tdp / "paste.kicad_pcb", paste_pcb))), 10.0, 10.0, 2.0, ring=0.0),
                [],
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

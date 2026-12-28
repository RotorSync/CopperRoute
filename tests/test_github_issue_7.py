#!/usr/bin/env python3
"""Regression tests for GitHub Issue #7 fixes and Wave 13 Python helpers."""
import os
import subprocess
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

from kicad_parser import BoardInfo, Footprint, Net, Pad, PCBData
from routing_config import GridRouteConfig


def _make_pcb():
    nets = {
        0: Net(net_id=0, name=""),
        1: Net(net_id=1, name="HV_L1"),
        2: Net(net_id=2, name="HV_N"),
        3: Net(net_id=3, name="ISO1_TX"),
        4: Net(net_id=4, name="ISO2_RX"),
        5: Net(net_id=5, name="GND"),
        6: Net(net_id=6, name="SIG_A"),
    }
    p1 = Pad(
        component_ref="U33", pad_number="4",
        global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
        size_x=0.6, size_y=0.4, shape="rect",
        layers=["F.Cu", "F.Paste", "F.Mask"],
        net_id=5, net_name="GND", drill=0.0, pad_type="smd",
    )
    p2 = Pad(
        component_ref="U33", pad_number="9",
        global_x=25.0, global_y=10.0, local_x=0.0, local_y=0.0,
        size_x=0.6, size_y=0.4, shape="rect",
        layers=["F.Cu", "F.Paste", "F.Mask"],
        net_id=5, net_name="GND", drill=0.0, pad_type="smd",
    )
    p3 = Pad(
        component_ref="U42", pad_number="2",
        global_x=15.0, global_y=15.0, local_x=0.0, local_y=0.0,
        size_x=0.5, size_y=0.4, shape="rect",
        layers=["F.Cu", "F.Paste", "F.Mask"],
        net_id=6, net_name="SIG_A", drill=0.0, pad_type="smd",
    )
    pcb = PCBData(
        segments=[], vias=[], zones=[],
        footprints={
            "U33": Footprint(reference="U33", footprint_name="QFN", x=10.0, y=10.0,
                             rotation=0.0, layer="F.Cu", pads=[p1, p2]),
            "U42": Footprint(reference="U42", footprint_name="SOT", x=15.0, y=15.0,
                             rotation=0.0, layer="F.Cu", pads=[p3]),
        },
        nets=nets,
        pads_by_net={5: [p1, p2], 6: [p3]},
        board_info=BoardInfo(layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
                             board_bounds=(0.0, 0.0, 50.0, 50.0),
                             copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]),
    )
    return pcb


class TestGitHubIssue7(unittest.TestCase):
    def test_7_1_refill_script_flushes_and_os_exits(self):
        import kicad_exact_fill as kef
        self.assertIn("flush=True", kef._REFILL_SCRIPT)
        self.assertIn("os._exit(0)", kef._REFILL_SCRIPT)

    def test_7_3_dru_wildcards_pairwise_and_outer_track(self):
        from design_rules import DesignRules, parse_dru
        from pairwise_clearances import derive_pairwise_clearances, pair_min_clearance, attach
        import kicad_dru

        dru_text = """
(version 1)
(rule "Outer_Cu_Track_Clearance"
  (layer outer)
  (condition "A.Type == 'Track' || B.Type == 'Track'")
  (constraint clearance (min 0.16mm)))
(rule "HV_Mains_To_LV_Clearance"
  (condition "A.hasNetclass('HV_MAINS') && !B.hasNetclass('HV_MAINS')")
  (constraint clearance (min 4.0mm)))
(rule "HV_Mains_To_HV_Clearance"
  (condition "A.hasNetclass('HV_MAINS') && B.hasNetclass('HV_MAINS')")
  (constraint clearance (min 2.5mm)))
(rule "ISO_Domain_To_GND_Clearance"
  (condition "(A.NetName == '*ISO1*' || A.NetName == '*ISO2*') && B.NetName == 'GND'")
  (constraint clearance (min 1.5mm)))
(rule "Single_Sided_ISO_Rule"
  (condition "A.NetName == 'ISO2_*'")
  (constraint clearance (min 2.0mm)))
"""
        copper = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        lmap, notes = kicad_dru.parse_dru_layer_clearances(dru_text, copper)
        self.assertAlmostEqual(lmap.get("F.Cu", 0.0), 0.16, places=4)
        self.assertAlmostEqual(lmap.get("B.Cu", 0.0), 0.16, places=4)
        self.assertNotIn("In1.Cu", lmap)
        self.assertFalse(any("Outer_Cu_Track_Clearance" in n and "skipped" in n for n in notes))

        pcb = _make_pcb()
        rules, _ = parse_dru(dru_text)
        dr = DesignRules(
            board_min={"min_clearance": 0.15},
            classes={"Default": {"clearance": 0.15}, "HV_MAINS": {"clearance": 0.5}},
            memberships={1: frozenset(["HV_MAINS"]), 2: frozenset(["HV_MAINS"]),
                         3: frozenset(["Default"]), 4: frozenset(["Default"]),
                         5: frozenset(["Default"]), 6: frozenset(["Default"])},
            net_names={nid: n.name for nid, n in pcb.nets.items()},
            rules=rules,
            copper_layers=copper,
        )
        moats = derive_pairwise_clearances(dr, pcb)
        attach(pcb, moats)
        self.assertAlmostEqual(pair_min_clearance(pcb, 1, 6, "F.Cu"), 4.0, places=3)
        self.assertAlmostEqual(pair_min_clearance(pcb, 1, 2, "F.Cu"), 2.5, places=3)
        self.assertAlmostEqual(pair_min_clearance(pcb, 3, 5, "F.Cu"), 1.5, places=3)
        self.assertAlmostEqual(pair_min_clearance(pcb, 4, 5, "F.Cu"), 2.0, places=3)
        self.assertAlmostEqual(pair_min_clearance(pcb, 4, 6, "F.Cu"), 2.0, places=3)
        self.assertAlmostEqual(pair_min_clearance(pcb, 6, 5, "F.Cu"), 0.0, places=3)

    def test_7_4_tap_inherits_config_same_net_pad_clearance(self):
        import plane_pad_tap as ppt
        pcb = _make_pcb()
        pad = pcb.pads_by_net[6][0]
        cfg = GridRouteConfig(
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.16, clearance=0.16, via_size=0.45, via_drill=0.25,
            grid_step=0.1, same_net_pad_clearance=0.05,
        )
        res = ppt.tap_pad_with_escalation(
            pad, "F.Cu", 6, pcb, cfg,
            max_search_radius=1.5, via_size=0.45, via_drill=0.25,
            try_default=True, fine_for_all=True,
        )
        self.assertTrue(res.success and res.via is not None)
        dx = abs(res.via["x"] - pad.global_x)
        dy = abs(res.via["y"] - pad.global_y)
        outside_x = dx >= pad.size_x / 2 + 0.45 / 2 + 0.05 - 0.051
        outside_y = dy >= pad.size_y / 2 + 0.45 / 2 + 0.05 - 0.051
        self.assertTrue(outside_x or outside_y,
                        f"via landed inside same-net pad! via={res.via} pad=({pad.global_x},{pad.global_y})")

        from dataclasses import replace
        res_inpad = ppt.tap_pad_with_escalation(
            pad, "F.Cu", 6, pcb, replace(cfg, same_net_pad_clearance=-1.0),
            max_search_radius=0.0, via_size=0.45, via_drill=0.25,
            same_net_pad_clearance=-1.0,
            try_default=False, fine_for_all=True,
        )
        self.assertTrue(res_inpad.success and res_inpad.via is not None)
        self.assertAlmostEqual(res_inpad.via["x"], pad.global_x, delta=0.1)
        self.assertAlmostEqual(res_inpad.via["y"], pad.global_y, delta=0.1)

    def test_7_5_reconcile_budget_cli_flag(self):
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "py_router", "route.py"), "--help"],
            capture_output=True, text=True, check=True,
        )
        self.assertIn("--reconcile-budget", r.stdout)

    def test_7_6a_fine_grid_label_under_escalation_off(self):
        import fab_tiers
        import plane_pad_tap as ppt
        pcb = _make_pcb()
        pad = pcb.pads_by_net[6][0]
        cfg = GridRouteConfig(
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.16, clearance=0.16, via_size=0.45, via_drill=0.25,
            grid_step=0.2, same_net_pad_clearance=0.05,
        )
        prev = fab_tiers.get_escalation_policy()
        try:
            fab_tiers.set_escalation_policy("off", {})
            res = ppt.tap_pad_with_escalation(
                pad, "F.Cu", 6, pcb, cfg,
                max_search_radius=1.5, via_size=0.45, via_drill=0.25,
                try_default=False, fine_for_all=True,
            )
            self.assertTrue(res.success)
            self.assertEqual(res.params_label, "fine grid")
        finally:
            fab_tiers.set_escalation_policy(*prev)

    def test_7_6b_improvement_gate_real_pad_number(self):
        import improvement_gate as ig
        pcb = _make_pcb()
        snap = ig.grade_nets(pcb, [5])
        self.assertTrue(snap[5]["broken"])
        fpads = snap[5]["failed_pads"]
        self.assertTrue(len(fpads) >= 1)
        for fp in fpads:
            self.assertIn(fp["pad_number"], ("4", "9"), f"Got '?' instead of real pad number: {fp}")
            self.assertEqual(fp["component_ref"], "U33")

    def test_wave13_net_pads_near_exact_parity(self):
        from single_ended_routing import _net_pads_near
        from obstacle_map import GridCoord
        pcb = _make_pcb()
        coord = GridCoord(0.1)
        cells = [(100 + dx, 100 + dy, l) for dx in range(-40, 41) for dy in range(-10, 11) for l in (0, 1)]
        cells.append((250, 100, 0))
        res = _net_pads_near(pcb, 5, cells, coord)
        self.assertEqual([p.pad_number for p in res], ["4", "9"])


if __name__ == "__main__":
    unittest.main()

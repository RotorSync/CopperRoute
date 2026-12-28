#!/usr/bin/env python3
"""Regression tests for GitHub Issues #15, #16, and #17."""
import os
import sys
import tempfile
import subprocess
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))


def test_issue15_dru_hole_size_x_and_y():
    from design_rules import parse_dru, DesignRules
    from kicad_parser import Pad

    dru = """
    (version 1)
    (rule "J2/J4_DBG shield PTH slot hole clearance >= 0.305mm"
      (condition "(A.MemberOfFootprint('J2') || A.MemberOfFootprint('J4_DBG')) && A.NetName == 'GND' && A.Hole_Size_X > 0mm")
      (constraint hole_clearance (min 0.305mm)))
    """
    rules_list, notes = parse_dru(dru)
    assert len(rules_list) == 1
    assert rules_list[0].unsupported is None, f"Rule should be modelled, got unsupported={rules_list[0].unsupported}"

    rules = DesignRules(rules=rules_list, net_names={1: "GND", 2: "SIG"}, copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
    assert rules.has_custom_hole_clearance_rules() is True

    # Slotted PTH shield pad on J2 GND -> matches (>= 0.305mm)
    p_slot = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=10.0,
                 size_x=1.6, size_y=2.4, shape="oval", pad_type="thru_hole",
                 drill=0.8, drill_w=0.8, drill_h=1.6,
                 layers=["*.Cu"], net_id=1, net_name="GND", pad_number="S1", component_ref="J2")
    assert abs(rules.pad_custom_hole_clearance(p_slot) - 0.305) < 1e-6

    # SMD pad on J2 GND (drill=0) -> Hole_Size_X == 0 -> does NOT match
    p_smd = Pad(local_x=0.0, local_y=0.0, global_x=12.0, global_y=10.0,
                size_x=0.4, size_y=1.0, shape="rect", pad_type="smd",
                drill=0.0, layers=["F.Cu"], net_id=1, net_name="GND", pad_number="1", component_ref="J2")
    assert rules.pad_custom_hole_clearance(p_smd) == 0.0

    # Different footprint -> does NOT match
    p_other = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=10.0,
                  size_x=1.6, size_y=2.4, shape="oval", pad_type="thru_hole",
                  drill=0.8, drill_w=0.8, drill_h=1.6,
                  layers=["*.Cu"], net_id=1, net_name="GND", pad_number="1", component_ref="J9")
    assert rules.pad_custom_hole_clearance(p_other) == 0.0
    print("  PASS: Issue #15 Bug 2 (.kicad_dru Hole_Size_X / Hole_Size_Y + custom hole_clearance)")


def test_issue15_plated_via_min_hole_clearance_and_dru_stamp():
    from design_rules import parse_dru, DesignRules
    from kicad_parser import Pad, Via, Net, BoardInfo
    from routing_config import GridRouteConfig, GridCoord
    from obstacle_map import GridObstacleMap, add_drill_hole_obstacles

    dru = """
    (version 1)
    (rule "J2 shield PTH slot"
      (condition "A.MemberOfFootprint('J2') && A.NetName == 'GND' && A.Hole_Size_X > 0mm")
      (constraint hole_clearance (min 0.305mm)))
    """
    rules_list, _ = parse_dru(dru)
    rules = DesignRules(rules=rules_list, net_names={1: "GND", 2: "SIG"}, copper_layers=["F.Cu", "B.Cu"])

    via_gnd = Via(x=10.0, y=10.0, size=0.36, drill=0.20, layers=["F.Cu", "B.Cu"], net_id=1)
    pad_slot = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=10.0,
                   size_x=0.8, size_y=0.8, shape="circle", pad_type="thru_hole",
                   drill=0.6, drill_w=0.6, drill_h=0.6,
                   layers=["*.Cu"], net_id=1, net_name="GND", pad_number="S1", component_ref="J2")
    pcb = SimpleNamespace(
        vias=[via_gnd], segments=[],
        pads_by_net={1: [pad_slot]},
        nets={1: Net(net_id=1, name="GND", pads=[pad_slot]), 2: Net(net_id=2, name="SIG", pads=[])},
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 30.0, 20.0)),
    )
    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], grid_step=0.05, track_width=0.14,
        clearance=0.105, via_size=0.36, via_drill=0.20,
        hole_to_hole_clearance=0.25, hole_clearance=0.205,
    )
    cfg.rules = rules
    obs = GridObstacleMap(2)
    add_drill_hole_obstacles(obs, pcb, cfg, nets_to_route_set={2})
    coord = GridCoord(cfg.grid_step)

    # Plated via at (10,10): copper-only req = 0.18 + 0.07 + 0.105 = 0.355mm;
    # drill min_hole_clearance req = 0.10 + 0.07 + 0.205 = 0.375mm!
    # At x = 10.35mm (0.35mm away): must be blocked for foreign net 2!
    gx_v, gy_v = coord.to_grid(10.35, 10.0)
    assert obs.is_blocked(gx_v, gy_v, 0), "Plated via drill min_hole_clearance must block track at 0.35mm"

    # J2 shield slot at (20,10): drill_r=0.30, track_r=0.07, rule_hc=0.305 -> req=0.675mm!
    # At x = 20.65mm (0.65mm away): must be blocked by custom .kicad_dru Hole_Size_X rule!
    gx_s, gy_s = coord.to_grid(20.65, 10.0)
    assert obs.is_blocked(gx_s, gy_s, 0), "Custom Hole_Size_X hole_clearance rule must block track at 0.65mm"
    # Far point (22.0, 10.0) must remain open
    gx_ok, gy_ok = coord.to_grid(22.0, 10.0)
    assert not obs.is_blocked(gx_ok, gy_ok, 0)
    print("  PASS: Issue #15 Bug 1 & Bug 2 obstacle stamping (plated via drill + Hole_Size_X)")


def test_issue16_explicit_pair_scoping_without_nets():
    # Verify route_diff.py --explicit-pair without --nets scopes ONLY to the explicit pair
    # and does NOT default to "*" (all nets).
    with open(os.path.join(ROOT, "py_router", "route_diff.py")) as f:
        src = f.read()
    assert "if args.explicit_pairs:" in src and "No --nets specified; scoping to" in src
    assert "_HALF_ROUTED_PAIRS" in src and "_EXPLICIT_UNROUTED_PAIRS" in src

    # Synthetic minimal PCB with 2 pairs (USB_DP/USB_DM and EXTRA_P/EXTRA_N):
    # passing --explicit-pair USB_DP USB_DM WITHOUT --nets must only print/scope those 2 nets!
    pcb_txt = """(kicad_pcb (version 20240108) (generator pcbnew)
      (general (thickness 1.6))
      (layers
        (0 "F.Cu" signal)
        (31 "B.Cu" signal)
        (44 "Edge.Cuts" user)
      )
      (net 0 "")
      (net 1 "USB_DP")
      (net 2 "USB_DM")
      (net 3 "EXTRA_P")
      (net 4 "EXTRA_N")
      (gr_rect (start 0 0) (end 40 30) (layer "Edge.Cuts") (width 0.1))
      (footprint "Test:FP" (layer "F.Cu") (at 5 10)
        (property "Reference" "U1")
        (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "USB_DP"))
        (pad "2" smd rect (at 0 1.2) (size 0.5 0.5) (layers "F.Cu") (net 2 "USB_DM"))
        (pad "3" smd rect (at 0 5.0) (size 0.5 0.5) (layers "F.Cu") (net 3 "EXTRA_P"))
        (pad "4" smd rect (at 0 6.2) (size 0.5 0.5) (layers "F.Cu") (net 4 "EXTRA_N"))
      )
      (footprint "Test:FP" (layer "F.Cu") (at 30 10)
        (property "Reference" "U2")
        (pad "1" smd rect (at 0 0) (size 0.5 0.5) (layers "F.Cu") (net 1 "USB_DP"))
        (pad "2" smd rect (at 0 1.2) (size 0.5 0.5) (layers "F.Cu") (net 2 "USB_DM"))
        (pad "3" smd rect (at 0 5.0) (size 0.5 0.5) (layers "F.Cu") (net 3 "EXTRA_P"))
        (pad "4" smd rect (at 0 6.2) (size 0.5 0.5) (layers "F.Cu") (net 4 "EXTRA_N"))
      )
    )
    """
    with tempfile.TemporaryDirectory() as td:
        inp = os.path.join(td, "in.kicad_pcb")
        out = os.path.join(td, "out.kicad_pcb")
        with open(inp, "w") as f:
            f.write(pcb_txt)
        r = subprocess.run(
            [sys.executable, os.path.join(ROOT, "py_router", "route_diff.py"),
             inp, out, "--explicit-pair", "USB_DP", "USB_DM",
             "--layers", "F.Cu", "B.Cu", "--no-gnd-vias", "--no-fix-drc-settings"],
            capture_output=True, text=True, timeout=60,
        )
        txt = r.stdout + r.stderr
        assert "scoping to 1 --explicit-pair(s): ['USB_DP', 'USB_DM']" in txt, txt[-600:]
        assert "EXTRA_P" not in txt and "EXTRA_N" not in txt, f"EXTRA pair leaked into --explicit-pair run: {txt[-600:]}"
        assert r.returncode == 0, f"Expected clean rc=0 on routable explicit pair, got {r.returncode}: {txt[-600:]}"
    print("  PASS: Issue #16 (--explicit-pair without --nets scopes only to explicit pair)")


def test_issue17_inner_pour_track_only_barrier_and_missing_pro_floors():
    import pour_guard as pg
    import fab_tiers as ft
    from kicad_parser import Pad, Zone, Net, BoardInfo
    from routing_config import GridRouteConfig, GridCoord
    from obstacle_map import GridObstacleMap, add_pour_barrier_obstacles

    # 1. Inner-layer power pour (In2.Cu) with an F.Cu SMD pad of a routed signal sitting over it:
    #    must produce a tracks_only barrier on In2.Cu (blocks In2.Cu tracks, allows vias!).
    p_pwr1 = Pad(local_x=0.0, local_y=0.0, global_x=2.0, global_y=5.0,
                 size_x=1.0, size_y=1.0, shape="circle", pad_type="thru_hole", drill=0.5,
                 layers=["*.Cu"], net_id=1, net_name="+5V", pad_number="1", component_ref="J1")
    p_pwr2 = Pad(local_x=0.0, local_y=0.0, global_x=18.0, global_y=5.0,
                 size_x=1.0, size_y=1.0, shape="circle", pad_type="thru_hole", drill=0.5,
                 layers=["*.Cu"], net_id=1, net_name="+5V", pad_number="2", component_ref="J2")
    p_sig_smd = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=5.0,
                    size_x=0.5, size_y=0.5, shape="rect", pad_type="smd", drill=0.0,
                    layers=["F.Cu"], net_id=2, net_name="SIG_A", pad_number="1", component_ref="R1")
    z_in2 = Zone(
        net_id=1, net_name="+5V", layer="In2.Cu", clearance=0.2, min_thickness=0.2,
        polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 10.0), (0.0, 10.0)],
        holes=[],
    )
    pcb = SimpleNamespace(
        zones=[z_in2], segments=[], vias=[],
        pads_by_net={1: [p_pwr1, p_pwr2], 2: [p_sig_smd]},
        nets={1: Net(net_id=1, name="+5V", pads=[p_pwr1, p_pwr2]),
              2: Net(net_id=2, name="SIG_A", pads=[p_sig_smd])},
        board_info=BoardInfo(layers=[], copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 20.0, 10.0)),
        source_path="",
    )
    barriers, _rep = pg.compute_pour_barriers(pcb, ["F.Cu", "In2.Cu", "B.Cu"], {2}, ["SIG_A"], 0.1)
    assert len(barriers) == 1 and barriers[0].get("tracks_only") is True, f"Expected tracks_only barrier, got {barriers}"

    cfg = GridRouteConfig(layers=["F.Cu", "In2.Cu", "B.Cu"], grid_step=0.1, track_width=0.15, clearance=0.1, via_size=0.4, via_drill=0.2)
    cfg.pour_barriers = barriers
    obs = GridObstacleMap(3)
    add_pour_barrier_obstacles(obs, pcb, cfg)
    coord = GridCoord(0.1)
    gx, gy = coord.to_grid(10.0, 5.0)
    assert obs.is_blocked(gx, gy, 1), "In2.Cu track cell inside power pour must be blocked"
    assert not obs.is_blocked(gx, gy, 0), "F.Cu track cell above In2.Cu power pour must remain free"
    assert not obs.is_via_blocked(gx, gy), "Via through tracks_only In2.Cu power pour must remain allowed"

    # 2. --escalation board without sibling .kicad_pro preserves .kicad_dru & CLI via floors
    with tempfile.TemporaryDirectory() as td:
        pcb_f = os.path.join(td, "no_pro.kicad_pcb")
        dru_f = os.path.join(td, "no_pro.kicad_dru")
        with open(pcb_f, "w") as f:
            f.write("(kicad_pcb)\n")
        with open(dru_f, "w") as f:
            f.write('(version 1)\n(rule "min_via" (constraint via_diameter (min 0.36mm)) (constraint hole_size (min 0.20mm)))\n')
        args = SimpleNamespace(
            escalation="board", no_fix_drc_settings=False,
            via_size=0.40, via_drill=0.20, track_width=0.14, clearance=0.105,
            hole_to_hole_clearance=0.25, board_edge_clearance=0.25,
        )
        floors = ft.set_policy_from_args(args, pcb_path=pcb_f)
        assert floors.get("via_diameter", 0.0) >= 0.36, f"Expected via_diameter floor >= 0.36, got {floors}"
        assert floors.get("via_drill", 0.0) >= 0.20, f"Expected via_drill floor >= 0.20, got {floors}"
    print("  PASS: Issue #17 (inner-layer tracks_only pour barrier + missing .kicad_pro floors)")


if __name__ == "__main__":
    test_issue15_dru_hole_size_x_and_y()
    test_issue15_plated_via_min_hole_clearance_and_dru_stamp()
    test_issue16_explicit_pair_scoping_without_nets()
    test_issue17_inner_pour_track_only_barrier_and_missing_pro_floors()
    print("ALL ISSUES #15/#16/#17 TESTS PASSED")

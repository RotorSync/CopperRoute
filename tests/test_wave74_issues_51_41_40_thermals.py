"""Wave 74 regression tests for GitHub #51, #41, and #40:
1. #51: `audit_starved_thermals` exact-cell copper anchoring (`_fm_exact_copper_comp`)
   prevents an outside same-net via/track across a foreign signal wall from falsely
   anchoring an isolated island (J_SRV12.1), while still clearing the island once
   a genuine same-net via is placed inside it (matching real KiCad DRC).
2. #41: `_pad_spokes_on_isolated_island` lets the fine 0.06mm BFS cross coarse
   ZoneFillModel pinch boundaries inside the local box (eliminating 2.54mm header
   false positives on J_OLED.2 / J_SPARE.3 / J_SS2.7 while preserving global
   isolated-island detection), and `kicad_drc_expected` matches real KiCad DRC
   for `isolated_island` vs `starved_thermal` with other-layer connections.
3. #51: `reinforce_starved_thermals` / `reinforce_starved_thermals_file` cures
   1-spoke inner-layer `starved_thermal` pads (e.g. J_SS2.8) with a short
   DRC-verified direct-connect plane-layer track (0 real KiCad DRC errors), obeys
   `strict_sizes`, and refuses isolated islands.
4. #40/#51: `route_multipoint_main` (Phase 1) and `route_multipoint_taps`
   (Phase 3) invoke the thermal spoke detour guard so signal vias/inner tracks
   detour around foreign inner-layer thermal-relieved PTH pads.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))

from kicad_parser import BoardInfo, Net, Pad, PCBData, Segment, Via, Zone
from plane_fragility import (
    audit_starved_thermals,
    find_starved_foreign_thermals_by_route,
    format_starved_thermal_finding,
    reinforce_starved_thermals,
    reinforce_starved_thermals_file,
)


def _find_kicad_cli():
    for cand in (
        "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli",
        shutil.which("kicad-cli"),
    ):
        if cand and os.path.isfile(cand):
            return cand
    return None


def _pad(ref="J1", num="1", net_id=1, x=15.0, y=15.0, sx=1.6, sy=1.6, drill=0.8, shape="rect"):
    return Pad(
        component_ref=ref, pad_number=num,
        local_x=0.0, local_y=0.0, global_x=x, global_y=y,
        size_x=sx, size_y=sy, shape=shape,
        layers=["*.Cu", "*.Mask"], net_id=net_id, net_name="GND" if net_id == 1 else f"N{net_id}",
        drill=drill, pad_type="thru_hole" if drill > 0 else "smd",
    )


def _smd(ref="U1", num="1", net_id=2, x=10.0, y=10.0, sx=0.6, sy=0.6, layer="F.Cu"):
    return Pad(
        component_ref=ref, pad_number=num,
        local_x=0.0, local_y=0.0, global_x=x, global_y=y,
        size_x=sx, size_y=sy, shape="rect",
        layers=[layer], net_id=net_id, net_name=f"N{net_id}",
        drill=0.0, pad_type="smd",
    )


def _seg(x0, y0, x1, y1, w=0.25, layer="In1.Cu", net_id=2):
    return Segment(start_x=x0, start_y=y0, end_x=x1, end_y=y1, width=w, layer=layer, net_id=net_id)


def _via(x, y, size=0.6, drill=0.3, net_id=2, layers=("F.Cu", "B.Cu")):
    return Via(x=x, y=y, size=size, drill=drill, layers=list(layers), net_id=net_id)


def _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50,
          poly=None, connect_pads="thermal"):
    if poly is None:
        poly = [(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)]
    return Zone(
        net_id=net_id, net_name=net_name, layer=layer,
        polygon=poly, clearance=clr, min_thickness=mth,
        thermal_gap=t_gap, thermal_bridge_width=t_bw,
        connect_pads=connect_pads,
    )


def _make_pcb(zones, pads_by_net, segments=(), vias=(), board_size=50.0):
    bi = BoardInfo(
        layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, board_size, board_size),
        board_outline=[(0.0, 0.0), (board_size, 0.0), (board_size, board_size), (0.0, board_size)],
    )
    nets = {1: Net(1, "GND"), 2: Net(2, "SIG"), 3: Net(3, "SIG2")}
    return PCBData(
        board_info=bi,
        nets=nets,
        footprints={},
        segments=list(segments),
        vias=list(vias),
        zones=list(zones),
        pads_by_net={k: list(v) for k, v in pads_by_net.items()},
    )


def _build_4l_kicad_pcb_text(extra_copper="", extra_fp="", extra_vias=""):
    return f"""(kicad_pcb (version 20240108) (generator "test")
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (setup (pad_to_mask_clearance 0))
  (net 0 "")
  (net 1 "GND")
  (net 2 "SIG")
  (gr_rect (start 0 0) (end 50 50) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts"))
  (footprint "Test:PTH" (layer "F.Cu") (at 15 15)
    (property "Reference" "J_SS2" (at 0 0) (layer "F.SilkS"))
    (pad "8" thru_hole rect (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu" "*.Mask") (net 1 "GND"))
  )
  (footprint "Test:PTH" (layer "F.Cu") (at 35 35)
    (property "Reference" "J_MAIN1" (at 0 0) (layer "F.SilkS"))
    (pad "1" thru_hole rect (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu" "*.Mask") (net 1 "GND"))
  )
  (footprint "Test:PTH" (layer "F.Cu") (at 40 35)
    (property "Reference" "J_MAIN2" (at 0 0) (layer "F.SilkS"))
    (pad "1" thru_hole rect (at 0 0) (size 1.6 1.6) (drill 0.8) (layers "*.Cu" "*.Mask") (net 1 "GND"))
  )
  {extra_fp}
  (zone (net 1) (net_name "GND") (layer "In1.Cu") (hatch edge 0.5)
    (connect_pads (clearance 0.25))
    (min_thickness 0.2)
    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
    (polygon (pts (xy 1 1) (xy 49 1) (xy 49 49) (xy 1 49)))
  )
  {extra_copper}
  {extra_vias}
)
"""


def _run_kicad_drc(kicad_cli, pcb_path):
    rpt = pcb_path + ".drc.json"
    subprocess.run(
        [kicad_cli, "pcb", "drc", "--refill-zones", "--format", "json", "--output", rpt, pcb_path],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    with open(rpt, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("violations", [])


class TestWave74Thermals(unittest.TestCase):
    def test_issue51_outside_via_across_wall_does_not_mask_isolated_island(self):
        """#51: A same-net GND via sitting just outside a foreign track wall
        enclosing J_SRV12.1 must NOT jump across the wall in ZoneFillModel to
        falsely anchor J_SRV12.1's isolated island; placing a genuine GND via
        INSIDE the island clears the isolated-island error (matching KiCad DRC)."""
        p_srv = _pad(ref="J_SRV12", num="1", net_id=1, x=15.0, y=15.0)
        p_m1 = _pad(ref="J_MAIN1", num="1", net_id=1, x=35.0, y=35.0)
        p_m2 = _pad(ref="J_MAIN2", num="1", net_id=1, x=40.0, y=35.0)
        # Closed 8x8mm ring around J_SRV12.1 on In1.Cu + outside GND via squeezed
        # right next to the outer edge of the wall (eroded cell in coarse fm,
        # within old 2*(via_r + fm.cell) halo of the inside pocket!).
        ring = [
            _seg(11.0, 11.0, 19.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 11.0, 19.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 19.0, 11.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(11.0, 19.0, 11.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
            # Outer wall creating a narrow dead cell around the outside via at (19.45, 15.0)
            _seg(19.90, 11.0, 19.90, 19.0, w=0.30, layer="In1.Cu", net_id=2),
        ]
        outside_via = [_via(19.45, 15.0, size=0.45, drill=0.25, net_id=1)]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb = _make_pcb([z], {1: [p_srv, p_m1, p_m2]}, segments=ring, vias=outside_via)
        res = audit_starved_thermals(pcb, check_isolated_islands=True, hole_clearance=0.25)
        self.assertEqual(len(res), 1, f"Expected J_SRV12.1 isolated_island, got {res}")
        self.assertEqual(res[0]["ref"], "J_SRV12")
        self.assertEqual(res[0]["kind"], "isolated_island")
        # Wave 80 (KiCad 10 DRC verified): unconnected isolated island has kicad_drc_expected=False
        self.assertFalse(res[0]["kicad_drc_expected"])

        # Placing a genuine GND via INSIDE J_SRV12.1's island (like repair_planes) clears it!
        inside_via = outside_via + [_via(13.0, 15.0, size=0.50, drill=0.25, net_id=1)]
        pcb_fixed = _make_pcb([z], {1: [p_srv, p_m1, p_m2]}, segments=ring, vias=inside_via)
        self.assertEqual(audit_starved_thermals(pcb_fixed, check_isolated_islands=True, hole_clearance=0.25), [])

    def test_issue41_pin_header_fake_fm_pinch_and_other_layer_drc_parity(self):
        """#41: (a) A 2.54mm pin-header pad whose coarse ZoneFillModel creates a
        fake isolated component `c_fake` around the pad must NOT be falsely flagged
        when the fine 0.06mm BFS escapes cleanly through the 0.34mm bridge.
        (b) `isolated_island` with direct F.Cu track to another PTH pad sets
        `kicad_drc_expected=False` (KiCad Test 3), whereas `F.Cu` track to an outer
        via only keeps `kicad_drc_expected=True` (KiCad Test 2), and 1-spoke
        `starved_thermal` with `F.Cu` track to PTH pad keeps `kicad_drc_expected=True`."""
        # (a) 250x175mm board -> coarse fm.cell ~ 0.35mm pinches 2.54mm header gaps!
        z_big = _zone(
            net_id=1, net_name="GND", layer="In1.Cu", clr=0.25, mth=0.20,
            poly=[(0.0, 0.0), (240.0, 0.0), (240.0, 170.0), (0.0, 170.0)],
        )
        p_hdr = _pad(ref="J_OLED", num="2", net_id=1, x=120.0, y=85.0, sx=1.7, sy=1.7, drill=1.0, shape="circle")
        p_m1 = _pad(ref="J_M1", num="1", net_id=1, x=20.0, y=20.0, sx=1.7, sy=1.7, drill=1.0)
        p_m2 = _pad(ref="J_M2", num="1", net_id=1, x=25.0, y=20.0, sx=1.7, sy=1.7, drill=1.0)
        # Box of 2.54mm-pitched foreign PTH pins at ±2.54mm (0.34mm clear copper bridges,
        # wide open in KiCad >= 0.20mm min_thickness, but pinched shut in coarse 0.35mm fm!)
        ring_pins = [
            _pad(ref="H", num=str(i), net_id=2, x=120.0 + dx, y=85.0 + dy, sx=1.7, sy=1.7, drill=1.0, shape="circle")
            for i, (dx, dy) in enumerate([
                (-2.54, -2.54), (0.0, -2.54), (2.54, -2.54),
                (-2.54, 0.0), (2.54, 0.0),
                (-2.54, 2.54), (0.0, 2.54), (2.54, 2.54),
            ], 1)
        ]
        pcb_hdr = _make_pcb([z_big], {1: [p_hdr, p_m1, p_m2], 2: ring_pins}, board_size=240.0)
        self.assertEqual(
            audit_starved_thermals(pcb_hdr, check_isolated_islands=True, hole_clearance=0.25),
            [],
            "2.54mm header falsely flagged due to coarse ZoneFillModel fake pinch!",
        )

        # (b) isolated_island + direct F.Cu track to PTH pad -> kicad_drc_expected=False
        p_iso = _pad(ref="J_SS2", num="7", net_id=1, x=15.0, y=15.0)
        p_main1 = _pad(ref="J_MAIN1", num="1", net_id=1, x=35.0, y=35.0)
        p_main2 = _pad(ref="J_MAIN2", num="1", net_id=1, x=40.0, y=35.0)
        ring = [
            _seg(11.0, 11.0, 19.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 11.0, 19.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 19.0, 11.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(11.0, 19.0, 11.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
        ]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb_fcu_pth = _make_pcb(
            [z], {1: [p_iso, p_main1, p_main2]},
            segments=ring + [_seg(15.0, 15.0, 35.0, 35.0, w=0.25, layer="F.Cu", net_id=1)],
        )
        res_pth = audit_starved_thermals(pcb_fcu_pth, check_isolated_islands=True, hole_clearance=0.25)
        self.assertEqual(len(res_pth), 1)
        self.assertEqual(res_pth[0]["kind"], "isolated_island")
        self.assertTrue(res_pth[0]["connected_other_layer"])
        self.assertFalse(res_pth[0]["kicad_drc_expected"])
        self.assertIn("not a KiCad starved_thermal DRC", format_starved_thermal_finding(res_pth[0]))

        # isolated_island + F.Cu track ONLY to an outer GND via -> kicad_drc_expected=True (KiCad Test 2!)
        pcb_fcu_via = _make_pcb(
            [z], {1: [p_iso, p_main1, p_main2]},
            segments=ring + [_seg(15.0, 15.0, 32.0, 35.0, w=0.25, layer="F.Cu", net_id=1)],
            vias=[_via(32.0, 35.0, size=0.6, drill=0.3, net_id=1)],
        )
        res_via = audit_starved_thermals(pcb_fcu_via, check_isolated_islands=True, hole_clearance=0.25)
        self.assertEqual(len(res_via), 1)
        self.assertEqual(res_via[0]["kind"], "isolated_island")
        self.assertTrue(res_via[0]["connected_other_layer"])
        self.assertTrue(res_via[0]["kicad_drc_expected"])

        # 1-spoke starved_thermal + F.Cu track to PTH pad -> STILL kicad_drc_expected=True (KiCad Test 1d!)
        p_st = _pad(ref="J_SS2", num="8", net_id=1, x=15.0, y=15.0, shape="rect")
        block_3_spokes = [
            _via(16.25, 15.0, size=0.6, drill=0.3, net_id=2),
            _via(15.0, 16.25, size=0.6, drill=0.3, net_id=2),
            _via(15.0, 13.75, size=0.6, drill=0.3, net_id=2),
        ]
        pcb_st = _make_pcb(
            [z], {1: [p_st, p_main1, p_main2]},
            segments=[_seg(15.0, 15.0, 35.0, 35.0, w=0.25, layer="F.Cu", net_id=1)],
            vias=block_3_spokes,
        )
        res_st = audit_starved_thermals(pcb_st, check_isolated_islands=True, hole_clearance=0.25)
        self.assertEqual(len(res_st), 1)
        self.assertEqual(res_st[0]["kind"], "starved_thermal")
        self.assertEqual(res_st[0]["spokes_clear"], 1)
        self.assertTrue(res_st[0]["connected_other_layer"])
        self.assertTrue(res_st[0]["kicad_drc_expected"])

    def test_issue51_reinforce_starved_thermals_cures_pad_and_respects_drc_and_strict_sizes(self):
        """#51: `reinforce_starved_thermals_file` fixes 1-spoke `starved_thermal`
        on J_SS2.8 to 0 audit findings and 0 real KiCad DRC errors, while obeying
        `strict_sizes` and refusing isolated islands."""
        vias_3_block = "\n".join([
            '  (via (at 16.35 15) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))',
            '  (via (at 15 16.35) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))',
            '  (via (at 15 13.65) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 2))',
        ])
        kicad_cli = _find_kicad_cli()
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "test_j_ss2.kicad_pcb")
            with open(pcb_path, "w", encoding="utf-8") as f:
                f.write(_build_4l_kicad_pcb_text(extra_vias=vias_3_block))
            if kicad_cli:
                pre_v = [v for v in _run_kicad_drc(kicad_cli, pcb_path) if v.get("type") == "starved_thermal"]
                self.assertEqual(len(pre_v), 1, f"Expected 1 starved_thermal before reinforcement, got {pre_v}")

            added = reinforce_starved_thermals_file(
                pcb_path,
                net_names=["GND"],
                clearance=0.20,
                track_width=0.30,
                min_track_width=0.30,
                strict_sizes=True,
                board_edge_clearance=0.30,
            )
            self.assertEqual(len(added), 1)
            self.assertEqual(added[0]["ref"], "J_SS2")
            self.assertEqual(added[0]["pad"], "8")
            self.assertAlmostEqual(added[0]["segment"].width, 0.30, places=4)

            from kicad_parser import parse_kicad_pcb
            pcb_after = parse_kicad_pcb(pcb_path)
            self.assertEqual(audit_starved_thermals(pcb_after, check_isolated_islands=True), [])

            if kicad_cli:
                post_all = _run_kicad_drc(kicad_cli, pcb_path)
                post_err = [
                    v for v in post_all
                    if v.get("type") in ("starved_thermal", "clearance", "shorting_items", "copper_edge_clearance")
                ]
                self.assertEqual(post_err, [], f"Expected 0 DRC errors after reinforcement, got {post_err}")

        # Isolated island must NOT be reinforced
        p_iso = _pad(ref="J_ISO", num="1", net_id=1, x=15.0, y=15.0)
        p_m1 = _pad(ref="J_M1", num="1", net_id=1, x=35.0, y=35.0)
        p_m2 = _pad(ref="J_M2", num="1", net_id=1, x=40.0, y=35.0)
        ring = [
            _seg(11.0, 11.0, 19.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 11.0, 19.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 19.0, 11.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(11.0, 19.0, 11.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
        ]
        pcb_iso = _make_pcb([_zone()], {1: [p_iso, p_m1, p_m2]}, segments=ring)
        self.assertEqual(reinforce_starved_thermals(pcb_iso, net_names=["GND"]), [])

    def test_issue40_51_multipoint_main_and_taps_detour_around_thermal_pad(self):
        """#40/#51: Phase 1 (`route_multipoint_main`) and Phase 3
        (`route_multipoint_taps`) detour around foreign inner-layer thermal PTH
        pads instead of starving their thermal spokes."""
        from routing_config import GridRouteConfig
        from obstacle_map import build_base_obstacle_map
        from single_ended_routing import (
            get_multipoint_net_pads,
            route_multipoint_main,
            route_multipoint_taps,
        )

        def _make_board_and_route(guard_enabled: bool):
            # Circle pads have 45° diagonal spokes (+45, +135, -45, -135) just like
            # KiCad's default PTH pads (see test_wave69 line 238).
            # Block the 2 upper spokes of J_TH1=(20,15) with a pre-existing track at y=16.2,
            # leaving ONLY the 2 lower spokes (at y~13.9). Phase 1 main edge runs horizontally
            # at y=13.9 from (8,13.9) to (32,13.9) straight across J_TH1's lower spokes!
            # Block the 2 left spokes of J_TH2=(13.9, 22.0) with a pre-existing track at x=12.7,
            # leaving ONLY the 2 right spokes (at x~15.0). Phase 3 tap runs vertically at x=15.0
            # from (15.0,13.9) down to U3=(15.0,28.0) straight across J_TH2's right spokes!
            p_g0 = _pad(ref="J_G0", num="1", net_id=1, x=4.0, y=4.0, sx=1.4, sy=1.4, shape="circle")
            p_th1 = _pad(ref="J_TH1", num="1", net_id=1, x=20.0, y=15.0, sx=1.4, sy=1.4, shape="circle")
            p_th2 = _pad(ref="J_TH2", num="1", net_id=1, x=13.9, y=22.0, sx=1.4, sy=1.4, shape="circle")
            pre_segs = [
                _seg(18.0, 16.2, 22.0, 16.2, w=0.30, layer="In1.Cu", net_id=3),  # blocks J_TH1 upper 2 spokes
                _seg(12.7, 20.0, 12.7, 24.0, w=0.30, layer="In1.Cu", net_id=3),  # blocks J_TH2 left 2 spokes
            ]
            s_a = _smd(ref="U1", num="1", net_id=2, x=8.0, y=13.9, sx=0.8, sy=0.8, layer="In1.Cu")
            s_b = _smd(ref="U2", num="1", net_id=2, x=32.0, y=13.9, sx=0.8, sy=0.8, layer="In1.Cu")
            s_c = _smd(ref="U3", num="1", net_id=2, x=15.0, y=28.0, sx=0.8, sy=0.8, layer="In1.Cu")
            z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.25, mth=0.20, t_gap=0.50, t_bw=0.50)
            pcb = _make_pcb([z], {1: [p_g0, p_th1, p_th2], 2: [s_a, s_b, s_c]}, segments=pre_segs)
            self.assertEqual(audit_starved_thermals(pcb, check_isolated_islands=True), [])

            cfg = GridRouteConfig(
                grid_step=0.1,
                track_width=0.2,
                clearance=0.2,
                via_size=0.45,
                via_drill=0.25,
                layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                layer_costs=[10.0, 1.0, 10.0, 10.0],
                max_iterations=80000,
                max_probe_iterations=15000,
            )
            obs = build_base_obstacle_map(pcb, cfg, [2])
            pad_info = get_multipoint_net_pads(pcb, 2, cfg)
            old_env = os.environ.get("KICAD_THERMAL_SPOKE_GUARD")
            os.environ["KICAD_THERMAL_SPOKE_GUARD"] = "1" if guard_enabled else "0"
            try:
                main_res = route_multipoint_main(pcb, 2, cfg, obs, pad_info)
                self.assertIsNotNone(main_res)
                self.assertFalse(main_res.get("failed"), f"Phase 1 failed: {main_res}")
                p1_segs = list(main_res["new_segments"])
                p1_vias = list(main_res["new_vias"])
                full_res = route_multipoint_taps(pcb, 2, cfg, obs, main_res)
                self.assertIsNotNone(full_res)
                self.assertFalse(full_res.get("failed"), f"Phase 3 failed: {full_res}")
                all_segs = list(full_res["new_segments"])
                all_vias = list(full_res["new_vias"])
            finally:
                if old_env is None:
                    os.environ.pop("KICAD_THERMAL_SPOKE_GUARD", None)
                else:
                    os.environ["KICAD_THERMAL_SPOKE_GUARD"] = old_env
            p1_end = find_starved_foreign_thermals_by_route(
                pcb, p1_segs, p1_vias, {2}, check_isolated_islands=True
            )
            all_end = find_starved_foreign_thermals_by_route(
                pcb, all_segs, all_vias, {2}, check_isolated_islands=True
            )
            return p1_end, all_end

        # Causal witness: with guard OFF, Phase 1 starves J_TH1 and Phase 3 starves J_TH2!
        off_p1, off_all = _make_board_and_route(guard_enabled=False)
        self.assertGreaterEqual(len(off_p1), 1, f"Expected Phase 1 to starve J_TH1 with guard OFF, got {off_p1}")
        self.assertGreaterEqual(len(off_all), 2, f"Expected Phase 1+3 to starve both J_TH1 & J_TH2 with guard OFF, got {off_all}")

        # With guard ON, BOTH Phase 1 and Phase 3 detour cleanly -> 0 starved thermals!
        on_p1, on_all = _make_board_and_route(guard_enabled=True)
        self.assertEqual(on_p1, [], f"Phase 1 thermal guard failed to detour around J_TH1: {on_p1}")
        self.assertEqual(on_all, [], f"Phase 3 thermal guard failed to detour around J_TH2: {on_all}")




class TestWave74CodexWitnesses(unittest.TestCase):
    def _one_spoke_board(self, **bi_kwargs):
        p_st = _pad(ref="J_SS2", num="8", net_id=1, x=15.0, y=15.0, shape="rect")
        p_m1 = _pad(ref="J_M1", num="1", net_id=1, x=35.0, y=35.0, shape="rect")
        p_m2 = _pad(ref="J_M2", num="1", net_id=1, x=40.0, y=35.0, shape="rect")
        vias = [
            _via(16.35, 15.0, size=0.6, drill=0.3, net_id=2),
            _via(15.0, 16.35, size=0.6, drill=0.3, net_id=2),
            _via(15.0, 13.65, size=0.6, drill=0.3, net_id=2),
        ]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50)
        pcb = _make_pcb([z], {1: [p_st, p_m1, p_m2]}, vias=vias)
        for k, v in bi_kwargs.items():
            setattr(pcb.board_info, k, v)
        return pcb

    def test_h1_h8_h9_m7_keepout_nan_cutout_and_strict_sizes(self):
        """Codex H1/H8/H9/M7: track keepouts, NaN clearance, board cutouts at
        edge_clr=0, and conflicting strict_sizes/min_track_width are all rejected."""
        # H1: track-prohibited (pour-allowed!) rule area covering the open -X side of J_SS2.8
        ko = [{
            "layers": ["In1.Cu"],
            "tracks_allowed": False,
            "copper_pour_allowed": True,
            "polygon": [(10.0, 10.0), (14.5, 10.0), (14.5, 20.0), (10.0, 20.0)],
            "holes": [],
        }]
        pcb_ko = self._one_spoke_board(keepouts=ko)
        added_ko = reinforce_starved_thermals(
            pcb_ko, net_names=["GND"], clearance=0.20, track_width=0.30, strict_sizes=True
        )
        # No segment may enter x <= 14.5 on In1.Cu
        for rec in added_ko:
            s = rec["segment"]
            self.assertGreater(min(s.start_x, s.end_x), 14.5 + s.width * 0.5 - 1e-4)

        # H8: NaN clearance must return [] (never short across a foreign via!)
        pcb_nan = self._one_spoke_board()
        self.assertEqual(
            reinforce_starved_thermals(pcb_nan, net_names=["GND"], clearance=float("nan")),
            [],
        )

        # H9: board cutout at y=15.10 with board_edge_clearance=0.0 must still
        # reject a 0.60mm track centered at y=15.0 (half-width 0.30mm overlaps cutout!)
        cut = [[(10.0, 15.10), (14.5, 15.10), (14.5, 19.0), (10.0, 19.0)]]
        pcb_cut = self._one_spoke_board(board_cutouts=cut)
        added_cut = reinforce_starved_thermals(
            pcb_cut, net_names=["GND"], clearance=0.20, track_width=0.60,
            min_track_width=0.60, strict_sizes=True, board_edge_clearance=0.0,
        )
        for rec in added_cut:
            s = rec["segment"]
            from plane_fragility import _seg_to_rings_min_dist
            self.assertGreaterEqual(
                _seg_to_rings_min_dist(s.start_x, s.start_y, s.end_x, s.end_y, cut),
                s.width * 0.5 - 1e-4,
            )

        # M7: conflicting strict_sizes=True with min_track_width > track_width must reject
        pcb_m7 = self._one_spoke_board()
        self.assertEqual(
            reinforce_starved_thermals(
                pcb_m7, net_names=["GND"], clearance=0.20,
                track_width=0.20, min_track_width=0.40, strict_sizes=True,
            ),
            [],
        )

    def test_h2_h3_foreign_via_drill_and_layer_dru_clearance(self):
        """Codex H2/H3: foreign via drill clearance and per-layer .kicad_dru
        clearance are enforced on candidate reinforcement segments."""
        from types import SimpleNamespace
        from geometry_utils import point_to_segment_distance

        # H2: foreign 0.60/0.40 via at (12.73, 15.0) on -X ray with hole_clearance=0.39
        pcb_h2 = self._one_spoke_board()
        via_h2 = _via(12.73, 15.0, size=0.60, drill=0.40, net_id=2)
        pcb_h2.vias.append(via_h2)
        added_h2 = reinforce_starved_thermals(
            pcb_h2, net_names=["GND"], clearance=0.20, hole_clearance=0.39,
            track_width=0.60, min_track_width=0.60, strict_sizes=True,
        )
        for rec in added_h2:
            s = rec["segment"]
            d = point_to_segment_distance(12.73, 15.0, s.start_x, s.start_y, s.end_x, s.end_y)
            self.assertGreaterEqual(d, 0.39 + 0.20 + s.width * 0.5 - 1e-4)

        # H3: config.layer_clearances['In1.Cu'] = 0.45 must be respected against foreign track
        pcb_h3 = self._one_spoke_board()
        pcb_h3.segments.append(_seg(11.0, 14.35, 14.6, 14.35, w=0.20, layer="In1.Cu", net_id=2))
        cfg_h3 = SimpleNamespace(
            clearance=0.20, track_width=0.30, min_track_width=0.30,
            board_edge_clearance=0.20, layer_clearances={"In1.Cu": 0.45},
        )
        added_h3 = reinforce_starved_thermals(
            pcb_h3, net_names=["GND"], config=cfg_h3, strict_sizes=True,
        )
        from geometry_utils import segment_to_segment_distance
        for rec in added_h3:
            s = rec["segment"]
            d = segment_to_segment_distance(s.start_x, s.start_y, s.end_x, s.end_y, 11.0, 14.35, 14.6, 14.35)
            self.assertGreaterEqual(d, 0.45 + s.width * 0.5 + 0.10 - 1e-4)

    def test_h4_m2_m3_floating_seg_019mm_throat_and_split_fcu_chain(self):
        """Codex H4/M2/M3:
        - H4: A floating disconnected GND segment inside an isolated pocket must NOT
          suppress `isolated_island` or allow reinforcement into that pocket.
        - M2: A 0.19mm channel must NOT pass a 0.20mm min_thickness check.
        - M3: Splitting a F.Cu PTH-to-PTH track into 2 segments must keep
          `kicad_drc_expected=False`, while via-only F.Cu keeps `True` and does NOT
          print 'not a KiCad starved_thermal DRC'."""
        p_iso = _pad(ref="J_ISO", num="1", net_id=1, x=15.0, y=15.0, shape="rect")
        p_m1 = _pad(ref="J_M1", num="1", net_id=1, x=35.0, y=35.0, shape="rect")
        p_m2 = _pad(ref="J_M2", num="1", net_id=1, x=40.0, y=35.0, shape="rect")
        ring = [
            _seg(11.0, 11.0, 19.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 11.0, 19.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(19.0, 19.0, 11.0, 19.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(11.0, 19.0, 11.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
            # Floating disconnected GND segment inside the pocket (H4!)
            _seg(12.0, 13.0, 12.0, 14.0, w=0.25, layer="In1.Cu", net_id=1),
        ]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20)
        pcb_h4 = _make_pcb([z], {1: [p_iso, p_m1, p_m2]}, segments=ring)
        res_h4 = audit_starved_thermals(pcb_h4, check_isolated_islands=True)
        self.assertEqual(len(res_h4), 1, f"Floating GND seg suppressed isolated_island: {res_h4}")
        self.assertEqual(res_h4[0]["kind"], "isolated_island")
        # Even with 3 spoke-blocking vias inside the pocket, must NOT reinforce into isolated island!
        pcb_h4.vias.extend([
            _via(16.35, 15.0, size=0.6, drill=0.3, net_id=2),
            _via(15.0, 16.35, size=0.6, drill=0.3, net_id=2),
            _via(15.0, 13.65, size=0.6, drill=0.3, net_id=2),
        ])
        self.assertEqual(reinforce_starved_thermals(pcb_h4, net_names=["GND"]), [])

        # M2: 0.19mm throat (< 0.20mm min_thickness) must be blocked!
        # Two track edges with width 0.20 + clearance 0.20 = 0.30 radius each ->
        # gap between centers = 0.60 + 0.19 = 0.79mm -> clear pour throat = 0.19mm!
        from plane_fragility import _pad_spokes_on_isolated_island
        throat_ring = [
            _seg(11.0, 11.0, 19.0, 11.0, w=0.20, layer="In1.Cu", net_id=2),
            _seg(19.0, 11.0, 19.0, 14.605, w=0.20, layer="In1.Cu", net_id=2),
            _seg(19.0, 15.395, 19.0, 19.0, w=0.20, layer="In1.Cu", net_id=2),
            _seg(19.0, 19.0, 11.0, 19.0, w=0.20, layer="In1.Cu", net_id=2),
            _seg(11.0, 19.0, 11.0, 11.0, w=0.20, layer="In1.Cu", net_id=2),
        ]
        c_019 = _pad_spokes_on_isolated_island(
            p_iso, [(13.7, 15.0), (16.3, 15.0), (15.0, 13.7), (15.0, 16.3)],
            z.polygon, (), 0.50, 0.20, 0.20,
            throat_ring, [], [], [], [],
            znet=1, return_connected_count=True,
        )
        self.assertEqual(c_019, 0, f"0.19mm throat should be blocked under 0.20mm min_thickness, got {c_019}")

        # M3 (Wave 80 real KiCad 10 DRC verified): Split 2-segment F.Cu PTH-to-PTH track
        # DOES trigger KiCad `starved_thermal` ("N spokes connected to isolated island")!
        split_fcu = ring[:4] + [
            _seg(15.0, 15.0, 25.0, 25.0, w=0.25, layer="F.Cu", net_id=1),
            _seg(25.0, 25.0, 35.0, 35.0, w=0.25, layer="F.Cu", net_id=1),
        ]
        pcb_m3 = _make_pcb([z], {1: [p_iso, p_m1, p_m2]}, segments=split_fcu)
        res_m3 = audit_starved_thermals(pcb_m3, check_isolated_islands=True)
        self.assertEqual(len(res_m3), 1)
        self.assertTrue(res_m3[0]["kicad_drc_expected"])
        self.assertNotIn("not a KiCad starved_thermal DRC", format_starved_thermal_finding(res_m3[0]))

        # M3 formatter on via-only F.Cu (connected_other_layer=True, kicad_drc_expected=True)
        via_only_fcu = ring[:4] + [_seg(15.0, 15.0, 32.0, 35.0, w=0.25, layer="F.Cu", net_id=1)]
        pcb_m3v = _make_pcb([z], {1: [p_iso, p_m1, p_m2]}, segments=via_only_fcu,
                            vias=[_via(32.0, 35.0, size=0.6, drill=0.3, net_id=1)])
        res_m3v = audit_starved_thermals(pcb_m3v, check_isolated_islands=True)
        self.assertEqual(len(res_m3v), 1)
        self.assertTrue(res_m3v[0]["kicad_drc_expected"])
        self.assertNotIn("not a KiCad starved_thermal DRC", format_starved_thermal_finding(res_m3v[0]))

if __name__ == "__main__":
    unittest.main()

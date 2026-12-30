"""Wave 80 regression & KiCad DRC parity tests (GitHub #57, #51, #41):
- Higher-priority foreign zone subtraction in _count_pad_clear_spokes,
  _build_thermal_box_state, audit_starved_thermals, find_starved_foreign_thermals_by_route,
  and reinforce_starved_thermals
- copper_edge_clearance enforcement against board_outline (including gr_rect board_bounds
  fallback) and board_cutouts
- Zone/hole/keepout min_thickness/2 boundary erosion in _build_thermal_box_state
- Tight non-wall-jumping goal stamping in _build_thermal_box_state
- KiCad-exact isolated_island kicad_drc_expected semantics (unconnected=False,
  1-hop PTH-to-PTH=False, multi-seg/SMD/via/stub=True)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (os.path.join(_ROOT, "py_router"), os.path.join(_ROOT, "rust_router")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kicad_parser import BoardInfo, Pad, PCBData, Segment, Via, Zone, parse_kicad_pcb
import plane_fragility as pf


def _find_kicad_cli():
    for cand in (
        "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli",
        shutil.which("kicad-cli"),
    ):
        if cand and os.path.isfile(cand):
            return cand
    return None


class TestWave80ThermalAuditKiCadParity(unittest.TestCase):
    def test_higher_priority_foreign_zone_starves_thermal_and_reinforce_cures_it(self):
        """#57: Higher-priority foreign zone on In2.Cu cuts 3/4 spokes of FH21.1 (+24V);
        audit catches 1/2 starved_thermal (not 0/2!) and reinforce adds a clean segment."""
        z24 = Zone(
            net_id=2, net_name="+24V", layer="In2.Cu", priority=0,
            clearance=0.5, min_thickness=0.25,
            thermal_gap=0.5, thermal_bridge_width=0.5,
            polygon=[(1, 1), (39, 1), (39, 39), (1, 39)],
        )
        zgnd = Zone(
            net_id=1, net_name="GND", layer="In2.Cu", priority=1,
            clearance=0.5, min_thickness=0.25,
            thermal_gap=0.5, thermal_bridge_width=0.5,
            polygon=[(1, 1), (11.4, 1), (11.4, 39), (1, 39)],
        )
        p_fh = Pad(
            component_ref="FH21", pad_number="1", global_x=10.0, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=2.0, size_y=2.0, shape="rect",
            layers=["*.Cu"], net_id=2, net_name="+24V", pad_type="thru_hole", drill=1.0,
        )
        p_anc = Pad(
            component_ref="J_PWR", pad_number="1", global_x=25.0, global_y=20.0,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=2, net_name="+24V", pad_type="thru_hole", drill=1.0,
        )
        bi = BoardInfo(
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 40.0, 40.0),
        )
        pcb = PCBData(
            board_info=bi,
            nets={1: type("N", (), {"name": "GND"})(), 2: type("N", (), {"name": "+24V"})()},
            footprints={}, vias=[], segments=[], zones=[z24, zgnd],
            pads_by_net={2: [p_fh, p_anc]},
        )
        aud = pf.audit_starved_thermals(pcb)
        self.assertEqual(len(aud), 1)
        self.assertEqual(aud[0]["ref"], "FH21")
        self.assertEqual(aud[0]["kind"], "starved_thermal")
        self.assertEqual(aud[0]["spokes_clear"], 1)
        self.assertTrue(aud[0]["kicad_drc_expected"])

        added = pf.reinforce_starved_thermals(pcb)
        self.assertEqual(len(added), 1)
        self.assertEqual(pf.audit_starved_thermals(pcb), [])

    def test_board_edge_clearance_and_gr_rect_board_bounds_fallback(self):
        """#57/#51: gr_rect board_bounds fallback + copper_edge_clearance catches corner
        1-spoke starvation AND board-edge-pinched isolated islands."""
        bi = BoardInfo(
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 40.0, 40.0),
        )
        bi.copper_edge_clearance = 0.5
        zgnd = Zone(
            net_id=1, net_name="GND", layer="In1.Cu", priority=0,
            clearance=0.20, min_thickness=0.25,
            thermal_gap=0.5, thermal_bridge_width=0.5,
            polygon=[(0.1, 0.1), (39.9, 0.1), (39.9, 39.9), (0.1, 39.9)],
        )
        p_corner = Pad(
            component_ref="J_CORNER", pad_number="1", global_x=1.5, global_y=1.5,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", pad_type="thru_hole", drill=1.0,
        )
        p_a1 = Pad(
            component_ref="J_A1", pad_number="1", global_x=30.0, global_y=30.0,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", pad_type="thru_hole", drill=1.0,
        )
        p_a2 = Pad(
            component_ref="J_A2", pad_number="1", global_x=35.0, global_y=30.0,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", pad_type="thru_hole", drill=1.0,
        )
        pcb = PCBData(
            board_info=bi,
            nets={1: type("N", (), {"name": "GND"})()},
            footprints={}, vias=[], segments=[], zones=[zgnd],
            pads_by_net={1: [p_corner, p_a1, p_a2]},
        )
        aud = pf.audit_starved_thermals(pcb)
        self.assertEqual(len(aud), 1)
        self.assertEqual(aud[0]["ref"], "J_CORNER")
        self.assertEqual(aud[0]["kind"], "starved_thermal")
        self.assertEqual(aud[0]["spokes_clear"], 1)
        self.assertTrue(aud[0]["kicad_drc_expected"])

        # Board-edge + foreign-trace pinch isolating pad (gap to x=0 is 0.45mm < edge_clr=0.50mm)
        p_edge_iso = Pad(
            component_ref="J_EDGE_ISO", pad_number="1", global_x=3.5, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", pad_type="thru_hole", drill=1.0,
        )
        p_smd = Pad(
            component_ref="C1", pad_number="1", global_x=3.5, global_y=20.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
            layers=["F.Cu"], net_id=1, net_name="GND", pad_type="smd", drill=0.0,
        )
        fence = [
            Segment(0.75, 7.0, 6.0, 7.0, 0.20, "In1.Cu", 3),
            Segment(6.0, 7.0, 6.0, 13.0, 0.20, "In1.Cu", 3),
            Segment(6.0, 13.0, 0.75, 13.0, 0.20, "In1.Cu", 3),
            Segment(3.5, 10.0, 3.5, 20.0, 0.25, "F.Cu", 1),
        ]
        pcb2 = PCBData(
            board_info=bi,
            nets={1: type("N", (), {"name": "GND"})(), 3: type("N", (), {"name": "SIG1"})()},
            footprints={}, vias=[], segments=fence, zones=[zgnd],
            pads_by_net={1: [p_edge_iso, p_smd, p_a1, p_a2]},
        )
        aud2 = pf.audit_starved_thermals(pcb2)
        exp2 = [d for d in aud2 if d["kicad_drc_expected"]]
        self.assertEqual(len(exp2), 1)
        self.assertEqual(exp2[0]["ref"], "J_EDGE_ISO")
        self.assertEqual(exp2[0]["kind"], "isolated_island")

    def test_zone_edge_min_thickness_pinch_and_isolated_island_drc_semantics(self):
        """#51/#41: Zone outline eroded by min_thickness/2 catches pinched islands;
        isolated_island kicad_drc_expected matches real KiCad 10 DRC across all track topologies."""
        bi = BoardInfo(
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 40.0, 40.0),
        )
        zgnd = Zone(
            net_id=1, net_name="GND", layer="In1.Cu", priority=0,
            clearance=0.20, min_thickness=0.30,
            thermal_gap=0.35, thermal_bridge_width=0.40,
            polygon=[(2.0, 2.0), (38.0, 2.0), (38.0, 38.0), (2.0, 38.0)],
        )
        p_ze = Pad(
            component_ref="J_ZEDGE", pad_number="1", global_x=4.5, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", pad_type="thru_hole", drill=1.0,
        )
        p_a1 = Pad(
            component_ref="J_A1", pad_number="1", global_x=30.0, global_y=30.0,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", pad_type="thru_hole", drill=1.0,
        )
        p_a2 = Pad(
            component_ref="J_A2", pad_number="1", global_x=35.0, global_y=30.0,
            local_x=0.0, local_y=0.0, size_x=1.7, size_y=1.7, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="GND", pad_type="thru_hole", drill=1.0,
        )
        fence = [
            Segment(2.55, 7.0, 7.5, 7.0, 0.20, "In1.Cu", 3),
            Segment(7.5, 7.0, 7.5, 13.0, 0.20, "In1.Cu", 3),
            Segment(7.5, 13.0, 2.55, 13.0, 0.20, "In1.Cu", 3),
        ]
        # 1. Alone (unconnected) -> isolated_island with kicad_drc_expected=False
        pcb_alone = PCBData(
            board_info=bi, nets={1: type("N", (), {"name": "GND"})(), 3: type("N", (), {"name": "S"})()},
            footprints={}, vias=[], segments=fence, zones=[zgnd],
            pads_by_net={1: [p_ze, p_a1, p_a2]},
        )
        a_alone = [d for d in pf.audit_starved_thermals(pcb_alone) if d["ref"] == "J_ZEDGE"]
        self.assertEqual(len(a_alone), 1)
        self.assertEqual(a_alone[0]["kind"], "isolated_island")
        self.assertFalse(a_alone[0]["kicad_drc_expected"])
        self.assertIn("unconnected island", pf.format_starved_thermal_finding(a_alone[0]))

        # 2. Direct 1-hop F.Cu segment to another PTH pad -> kicad_drc_expected=False
        pcb_1hop = PCBData(
            board_info=bi, nets=pcb_alone.nets, footprints={}, vias=[],
            segments=fence + [Segment(4.5, 10.0, 30.0, 30.0, 0.25, "F.Cu", 1)],
            zones=[zgnd], pads_by_net={1: [p_ze, p_a1, p_a2]},
        )
        a_1hop = [d for d in pf.audit_starved_thermals(pcb_1hop) if d["ref"] == "J_ZEDGE"]
        self.assertEqual(len(a_1hop), 1)
        self.assertFalse(a_1hop[0]["kicad_drc_expected"])

        # 3. 2-segment F.Cu chain to PTH pad -> kicad_drc_expected=True (real KiCad 10 fires!)
        pcb_2seg = PCBData(
            board_info=bi, nets=pcb_alone.nets, footprints={}, vias=[],
            segments=fence + [
                Segment(4.5, 10.0, 15.0, 10.0, 0.25, "F.Cu", 1),
                Segment(15.0, 10.0, 30.0, 30.0, 0.25, "F.Cu", 1),
            ],
            zones=[zgnd], pads_by_net={1: [p_ze, p_a1, p_a2]},
        )
        a_2seg = [d for d in pf.audit_starved_thermals(pcb_2seg) if d["ref"] == "J_ZEDGE"]
        self.assertEqual(len(a_2seg), 1)
        self.assertTrue(a_2seg[0]["kicad_drc_expected"])

        # 4. 1-hop to PTH + extra B.Cu stub -> kicad_drc_expected=True (real KiCad 10 fires!)
        pcb_mix = PCBData(
            board_info=bi, nets=pcb_alone.nets, footprints={}, vias=[],
            segments=fence + [
                Segment(4.5, 10.0, 30.0, 30.0, 0.25, "F.Cu", 1),
                Segment(4.5, 10.0, 9.0, 10.0, 0.25, "B.Cu", 1),
            ],
            zones=[zgnd], pads_by_net={1: [p_ze, p_a1, p_a2]},
        )
        a_mix = [d for d in pf.audit_starved_thermals(pcb_mix) if d["ref"] == "J_ZEDGE"]
        self.assertEqual(len(a_mix), 1)
        self.assertTrue(a_mix[0]["kicad_drc_expected"])

    def test_kicad_cli_end_to_end_reinforce_higher_prio_and_board_edge(self):
        """Real kicad-cli verification (when installed): audit matches KiCad DRC and
        reinforce_starved_thermals_file cures both higher-prio-zone and board-edge
        1-spoke starvations to 0 starved_thermal & 0 clearance errors."""
        kcli = _find_kicad_cli()
        if not kcli:
            return
        board_hp = """(kicad_pcb (version 20241229) (generator "test")
  (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (1 "In1.Cu" power) (2 "In2.Cu" power) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (setup (pcbplotparams (layerselection 0x00010fc_ffffffff)))
  (net 0 "") (net 1 "GND") (net 2 "+24V")
  (gr_rect (start 0 0) (end 40 40) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts"))
  (footprint "Test:PTH" (layer "F.Cu") (at 25 20) (property "Reference" "J_P1" (at 0 0))
    (pad "1" thru_hole circle (at 0 0) (size 1.7 1.7) (drill 1.0) (layers "*.Cu" "*.Mask") (net 2 "+24V")))
  (footprint "Test:PTH" (layer "F.Cu") (at 10 10) (property "Reference" "FH21" (at 0 0))
    (pad "1" thru_hole rect (at 0 0) (size 2.0 2.0) (drill 1.0) (layers "*.Cu" "*.Mask") (net 2 "+24V")))
  (zone (net 2) (net_name "+24V") (layer "In2.Cu") (hatch edge 0.5)
    (priority 0) (connect_pads (clearance 0.5)) (min_thickness 0.25)
    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
    (polygon (pts (xy 1 1) (xy 39 1) (xy 39 39) (xy 1 39))))
  (zone (net 1) (net_name "GND") (layer "In2.Cu") (hatch edge 0.5)
    (priority 1) (connect_pads (clearance 0.5)) (min_thickness 0.25)
    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
    (polygon (pts (xy 1 1) (xy 11.4 1) (xy 11.4 39) (xy 1 39))))
)
"""
        with tempfile.TemporaryDirectory() as td:
            pcb_path = os.path.join(td, "hp.kicad_pcb")
            drc1 = os.path.join(td, "drc1.json")
            drc2 = os.path.join(td, "drc2.json")
            with open(pcb_path, "w") as f:
                f.write(board_hp)
            subprocess.run([kcli, "pcb", "drc", "--refill-zones", "--severity-all", "--format", "json", "-o", drc1, pcb_path], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(drc1) as _f1:
                st1 = [v for v in json.load(_f1).get("violations", []) if "thermal" in v.get("type", "")]
            self.assertEqual(len(st1), 1)
            aud1 = [d for d in pf.audit_starved_thermals(parse_kicad_pcb(pcb_path)) if d["kicad_drc_expected"]]
            self.assertEqual(len(aud1), 1)
            self.assertEqual(aud1[0]["spokes_clear"], 1)

            added = pf.reinforce_starved_thermals_file(pcb_path)
            self.assertEqual(len(added), 1)
            subprocess.run([kcli, "pcb", "drc", "--refill-zones", "--severity-all", "--format", "json", "-o", drc2, pcb_path], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(drc2) as _f2:
                bad2 = [
                    v for v in json.load(_f2).get("violations", [])
                    if any(k in v.get("type", "") for k in ("thermal", "clearance", "short"))
                ]
            self.assertEqual(bad2, [])




class TestWave80CodexWitnessesAndIssue58(unittest.TestCase):
    def _mk_board(self, zones, pads_by_net, segments=(), vias=(), bi=None):
        if bi is None:
            bi = BoardInfo(
                layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                board_bounds=(0.0, 0.0, 45.0, 45.0),
            )
        nets = {
            1: type("N", (), {"name": "GND"})(),
            2: type("N", (), {"name": "+24V"})(),
            3: type("N", (), {"name": "SIG1"})(),
            4: type("N", (), {"name": "+5V"})(),
        }
        return PCBData(
            board_info=bi, nets=nets, footprints={},
            vias=list(vias), segments=list(segments), zones=list(zones),
            pads_by_net=pads_by_net,
        )

    def _mk_pad(self, ref, num, nid, x, y, sx=1.6, sy=1.6, shape="rect", drill=0.8, ptype="thru_hole"):
        return Pad(
            component_ref=ref, pad_number=num, global_x=x, global_y=y,
            local_x=0.0, local_y=0.0, size_x=sx, size_y=sy, shape=shape,
            layers=["*.Cu"] if ptype == "thru_hole" else ["F.Cu"],
            net_id=nid, net_name=f"N{nid}", pad_type=ptype, drill=drill,
        )

    def test_h1_reinforce_rejects_foreign_zone_clearance_and_strip_crossing(self):
        """Codex H1: reinforcement must respect clearance to foreign zone kept_fill() and never cross a strip."""
        # Witness A: higher-prio foreign zone at Y=15.33..19.00, X=11.00..13.98, clr=0.20
        z1 = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.20,
                  min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                  polygon=[(2, 2), (43, 2), (43, 43), (2, 43)])
        z_hp = Zone(net_id=4, net_name="+5V", layer="In1.Cu", priority=1, clearance=0.20,
                    min_thickness=0.10, thermal_gap=0.50, thermal_bridge_width=0.50,
                    polygon=[(11.0, 15.33), (13.98, 15.33), (13.98, 19.0), (11.0, 19.0)])
        p_t = self._mk_pad("J_T", "1", 1, 15.0, 15.0, 1.6, 1.6, "rect", 0.8)
        p_m1 = self._mk_pad("J_M1", "1", 1, 35.0, 35.0, 1.6, 1.6, "circle", 0.8)
        p_hp = self._mk_pad("J_HP", "1", 4, 12.5, 17.0, 1.0, 1.0, "circle", 0.5)
        block3 = [
            Via(16.25, 15.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
            Via(15.0, 16.25, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
            Via(15.0, 13.75, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
        ]
        pcb = self._mk_board([z1, z_hp], {1: [p_t, p_m1], 4: [p_hp]}, vias=block3)
        added = pf.reinforce_starved_thermals(pcb, net_names=["GND"], track_width=0.50, strict_sizes=True)
        # If a segment is placed at w=0.50, it must NOT violate 0.20mm clearance to Y=15.33 (e.g. straight west at Y=15.0 gives 0.08mm!)
        for rec in added:
            s = rec["segment"]
            self.assertFalse(abs(s.end_y - 15.0) < 0.1 and s.end_x < 14.2,
                             f"Accepted clearance-violating west segment {s}")

        # Witness B: narrow retained strip X=13.78..13.96 blocking west ray
        z1b = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.10,
                   min_thickness=0.10, thermal_gap=0.85, thermal_bridge_width=0.50,
                   polygon=[(2, 2), (43, 2), (43, 43), (2, 43)])
        z_strip = Zone(net_id=4, net_name="+5V", layer="In1.Cu", priority=1, clearance=0.10,
                       min_thickness=0.10, thermal_gap=0.50, thermal_bridge_width=0.50,
                       polygon=[(13.78, 10.0), (13.96, 10.0), (13.96, 20.0), (13.78, 20.0)])
        p_hp2 = self._mk_pad("J_HP2", "1", 4, 13.87, 19.2, 0.5, 0.5, "circle", 0.3)
        pcb_b = self._mk_board([z1b, z_strip], {1: [p_t, p_m1], 4: [p_hp2]}, vias=block3)
        added_b = pf.reinforce_starved_thermals(pcb_b, net_names=["GND"], track_width=0.50, strict_sizes=True)
        for rec in added_b:
            s = rec["segment"]
            self.assertFalse(s.end_x < 13.85 and abs(s.end_y - 15.0) < 0.5,
                             f"Reinforcement crossed foreign strip: {s}")

    def test_h2_h4_m1_m2_l2_higher_prio_strip_empty_zone_subdivision_and_default_clr(self):
        """Codex H2, H4, M1, M2, L2: narrow strip severs spoke; empty zone inside halo does NOT;
        vertex subdivision is invariant; None clearance defaults to PLANE_ZONE_CLEARANCE."""
        p_t = self._mk_pad("J_T", "1", 1, 15.0, 15.0, 1.6, 1.6, "rect", 0.8)
        p_m = self._mk_pad("J_M", "1", 1, 35.0, 35.0, 1.6, 1.6, "circle", 0.8)

        # H2: Retained strip X=15.95..16.17 severs east spoke (15.80..16.75) BEFORE midpoint
        z1 = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.10,
                  min_thickness=0.10, thermal_gap=0.85, thermal_bridge_width=0.20,
                  polygon=[(2, 2), (43, 2), (43, 43), (2, 43)])
        z_st = Zone(net_id=4, net_name="+5V", layer="In1.Cu", priority=1, clearance=0.10,
                    min_thickness=0.10, thermal_gap=0.50, thermal_bridge_width=0.50,
                    polygon=[(15.95, 10.0), (16.17, 10.0), (16.17, 20.0), (15.95, 20.0)])
        p_hp = self._mk_pad("J_HP", "1", 4, 16.06, 19.2, 0.5, 0.5, "circle", 0.3)
        pcb_h2 = self._mk_board([z1, z_st], {1: [p_t, p_m], 4: [p_hp]},
                                vias=[Via(15.0, 16.3, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
                                      Via(15.0, 13.7, 0.6, 0.3, ["F.Cu", "B.Cu"], 3)])
        aud_h2 = pf.audit_starved_thermals(pcb_h2, net_names=["GND"])
        self.assertEqual(len(aud_h2), 1)
        self.assertEqual(aud_h2[0]["spokes_clear"], 1)

        # H4: Higher-prio zone wholly inside p_t's clearance halo has 0 retained copper -> must NOT drop last spoke
        z1_h4 = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.20,
                     min_thickness=0.20, thermal_gap=0.25, thermal_bridge_width=0.50,
                     polygon=[(2, 2), (43, 2), (43, 43), (2, 43)])
        z_empty = Zone(net_id=4, net_name="+5V", layer="In1.Cu", priority=1, clearance=0.40,
                       min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                       polygon=[(13.82, 14.5), (14.15, 14.5), (14.15, 15.5), (13.82, 15.5)])
        block3 = [
            Via(16.25, 15.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
            Via(15.0, 16.25, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
            Via(15.0, 13.75, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
        ]
        pcb_h4 = self._mk_board([z1_h4, z_empty], {1: [p_t, p_m]}, vias=block3)
        aud_h4 = pf.audit_starved_thermals(pcb_h4, net_names=["GND"])
        self.assertEqual(len(aud_h4), 1)
        self.assertEqual(aud_h4[0]["kind"], "starved_thermal")
        self.assertEqual(aud_h4[0]["spokes_clear"], 1)
        self.assertTrue(aud_h4[0]["kicad_drc_expected"])

        # M1/M2: Collinear vertex subdivision does NOT change spoke count or escaped count
        poly_orig = [(10.0, 10.0), (14.64, 10.0), (17.64, 20.0), (10.0, 20.0)]
        poly_sub = [(10.0, 10.0), (14.64, 10.0), (16.21, 15.23333333333), (17.64, 20.0), (10.0, 20.0)]
        c1, _ = pf._count_pad_clear_spokes(
            p_t, z1.polygon, (), 0.50, 0.50, 0.20, 0.20, None, [], [], [],
            znet=1, higher_prio_zones=[(poly_orig, (), 0.40)],
        )
        c2, _ = pf._count_pad_clear_spokes(
            p_t, z1.polygon, (), 0.50, 0.50, 0.20, 0.20, None, [], [], [],
            znet=1, higher_prio_zones=[(poly_sub, (), 0.40)],
        )
        self.assertEqual(c1, c2)

        # L2: None clearance defaults to PLANE_ZONE_CLEARANCE (0.20mm), matching explicit 0.20mm
        z_none_clr = Zone(net_id=4, net_name="+5V", layer="In1.Cu", priority=1, clearance=None,
                          min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                          polygon=[(16.65, 10.0), (22.0, 10.0), (22.0, 20.0), (16.65, 20.0)])
        hp_list = pf._higher_prio_foreign_zones_for([z1, z_none_clr], z1, 0.10, {})
        self.assertEqual(len(hp_list), 1)
        self.assertAlmostEqual(hp_list[0][2], 0.20, places=6)

    def test_h3_m4_goal_zone_edge_via_contact_and_rect_pad_no_wall_jump(self):
        """Codex H3 & M4: via overlapping zone edge by 0.10mm under 0.40mm min_thickness stays
        connected; 1x4mm rect neighbor pad across foreign wall does NOT wall-jump."""
        # H3: Zone (11,11)-(18,19), min_th=0.40, via at (18.15, 15.025) d=0.50 overlaps zone by 0.10mm
        z = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.20,
                 min_thickness=0.40, thermal_gap=0.50, thermal_bridge_width=0.50,
                 polygon=[(11, 11), (18, 11), (18, 19), (11, 19)])
        p_t = self._mk_pad("J_T", "1", 1, 15.0, 15.0, 1.6, 1.6, "circle", 0.8)
        v_edge = Via(18.15, 15.025, 0.50, 0.25, ["F.Cu", "B.Cu"], 1)
        pcb = self._mk_board([z], {1: [p_t]}, vias=[v_edge])
        self.assertEqual(pf.audit_starved_thermals(pcb), [])
        cand_wall = [Segment(17.0, 11.0, 17.0, 19.0, 0.30, "In1.Cu", 3)]
        end = pf.find_starved_foreign_thermals_by_route(pcb, cand_wall, [], {3}, check_isolated_islands=True)
        self.assertEqual(len(end), 1, "Candidate wall cutting edge-overlapping via must be rejected (H3)")

        # M4: 1x4mm rect pad at (18.5, 15) across foreign wall at X=17.25 must NOT wall-jump
        z_m4 = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.20,
                    min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                    polygon=[(11, 11), (20, 11), (20, 19), (11, 19)])
        p_rect = self._mk_pad("J_R", "1", 1, 18.5, 15.0, 1.0, 4.0, "rect", 0.5)
        wall_m4 = [Segment(17.25, 10.5, 17.25, 19.5, 0.30, "In1.Cu", 3)]
        pcb_m4 = self._mk_board([z_m4], {1: [p_t, p_rect]}, segments=wall_m4)
        aud_m4 = [d for d in pf.audit_starved_thermals(pcb_m4) if d["ref"] == "J_T"]
        self.assertEqual(len(aud_m4), 1, "1x4mm rect pad must not wall-jump across X=17.25 wall (M4)")
        self.assertEqual(aud_m4[0]["kind"], "isolated_island")

    def test_h5_l1_l3_m3_m5_milled_contours_malformed_bounds_immutable_hp_and_overshoot(self):
        """Codex H5, L1, L3, M3, M5 witnesses."""
        # H5: Milled inner contour at X=13.4 prevents reinforcement crossing X=13.4
        bi_h5 = BoardInfo(
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 45.0, 45.0),
        )
        bi_h5.board_edge_contours = [[(13.4, 5.0), (44.0, 5.0), (44.0, 44.0), (13.4, 44.0)]]
        z1 = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.20,
                  min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                  polygon=[(2, 2), (43, 2), (43, 43), (2, 43)])
        p_t = self._mk_pad("J_T", "1", 1, 15.0, 15.0, 1.6, 1.6, "rect", 0.8)
        p_m = self._mk_pad("J_M", "1", 1, 35.0, 35.0, 1.6, 1.6, "circle", 0.8)
        block3 = [
            Via(16.25, 15.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
            Via(15.0, 16.25, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
            Via(15.0, 13.75, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
        ]
        pcb_h5 = self._mk_board([z1], {1: [p_t, p_m]}, vias=block3, bi=bi_h5)
        added_h5 = pf.reinforce_starved_thermals(pcb_h5, net_names=["GND"], track_width=0.50, strict_sizes=True)
        for rec in added_h5:
            s = rec["segment"]
            self.assertGreaterEqual(min(s.start_x, s.end_x) - 0.25, 13.4 - 1e-3, f"Crossed milled contour: {s}")

        # L1: Non-finite / malformed bounds safely ignored, fallback to valid board_bounds
        bi_bad = BoardInfo(layers=["F.Cu"], copper_layers=["F.Cu"], board_bounds=(0.0, 0.0, 40.0, 40.0))
        bi_bad.parent_board_bounds = (0.0, 0.0, float("inf"), 40.0)
        outers, _ = pf._board_outline_and_cutouts(bi_bad)
        self.assertEqual(len(outers), 1)
        bi_none = BoardInfo(layers=["F.Cu"], copper_layers=["F.Cu"], board_bounds=(0.0, 0.0, None, 40.0))
        outers2, _ = pf._board_outline_and_cutouts(bi_none)
        self.assertEqual(outers2, ())

        # L3: Mutating detached polygon list after replacing oz.polygon does NOT corrupt cached _hp_raw
        orig_poly = [(22.0, 10.0), (24.0, 10.0), (24.0, 20.0), (22.0, 20.0)]
        z_hp3 = Zone(net_id=4, net_name="+5V", layer="In1.Cu", priority=1, clearance=0.20,
                     min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                     polygon=orig_poly)
        pcb_l3 = self._mk_board([z1, z_hp3], {1: [p_t, p_m]}, vias=block3[:2])
        cand_v = [Via(15.0, 13.75, 0.6, 0.3, ["F.Cu", "B.Cu"], 3)]
        r1 = pf.find_starved_foreign_thermals_by_route(pcb_l3, [], cand_v, {3}, check_isolated_islands=True)
        self.assertEqual(len(r1), 1)
        z_hp3.polygon = list(orig_poly)
        orig_poly[:] = [(10.0, 10.0), (20.0, 10.0), (20.0, 20.0), (10.0, 20.0)]
        r2 = pf.find_starved_foreign_thermals_by_route(pcb_l3, [], cand_v, {3}, check_isolated_islands=True)
        self.assertEqual(len(r2), 1)

        # M3: Remote higher-priority zone must NOT alter M11 verdict on small zone
        z_sm = Zone(net_id=1, net_name="GND", layer="In1.Cu", priority=0, clearance=0.20,
                    min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                    polygon=[(11, 11), (19, 11), (19, 19), (11, 19)])
        z_rem = Zone(net_id=4, net_name="+5V", layer="In1.Cu", priority=1, clearance=0.20,
                     min_thickness=0.20, thermal_gap=0.50, thermal_bridge_width=0.50,
                     polygon=[(35, 35), (39, 35), (39, 39), (35, 39)])
        c_no_rem = pf._pad_spokes_on_isolated_island(
            p_t, [(13.7, 15.0), (16.3, 15.0), (15.0, 13.7), (15.0, 16.3)],
            z_sm.polygon, (), 0.50, 0.20, 0.20, [], [], [], [], [],
            znet=1, return_connected_count=True,
        )
        c_with_rem = pf._pad_spokes_on_isolated_island(
            p_t, [(13.7, 15.0), (16.3, 15.0), (15.0, 13.7), (15.0, 16.3)],
            z_sm.polygon, (), 0.50, 0.20, 0.20, [], [], [], [], [],
            znet=1, return_connected_count=True, higher_prio_zones=[(z_rem.polygon, (), 0.20)],
        )
        self.assertEqual(c_no_rem, c_with_rem)

        # M5: Track overshooting past destination PTH to (38, 38) -> kicad_drc_expected=True!
        ring = [
            Segment(11, 11, 19, 11, 0.4, "In1.Cu", 3),
            Segment(19, 11, 19, 19, 0.4, "In1.Cu", 3),
            Segment(19, 19, 11, 19, 0.4, "In1.Cu", 3),
            Segment(11, 19, 11, 11, 0.4, "In1.Cu", 3),
        ]
        pcb_ov = self._mk_board([z1], {1: [p_t, p_m]},
                                segments=ring + [Segment(15.0, 15.0, 38.0, 38.0, 0.3, "F.Cu", 1)])
        aud_ov = [d for d in pf.audit_starved_thermals(pcb_ov) if d["ref"] == "J_T"]
        self.assertEqual(len(aud_ov), 1)
        self.assertTrue(aud_ov[0]["kicad_drc_expected"])

    def test_issue58_reinforce_other_layer_connected_isolated_island_to_zero_kicad_drc(self):
        """#58: J_SS2.7 isolated island already connected on F.Cu triggers KiCad starved_thermal;
        reinforce_starved_thermals_file cures it to 0 KiCad DRC violations and 0 unconnected."""
        kcli = _find_kicad_cli()
        if not kcli:
            return
        pcb_text = """(kicad_pcb (version 20241229) (generator "test")
  (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (1 "In1.Cu" power) (2 "In2.Cu" power) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (setup (pcbplotparams (layerselection 0x00010fc_ffffffff)))
  (net 0 "") (net 1 "+3V3") (net 3 "SIG1")
  (gr_rect (start 0 0) (end 40 40) (stroke (width 0.1) (type solid)) (layer "Edge.Cuts"))
  (footprint "Test:PTH" (layer "F.Cu") (at 30 30) (property "Reference" "J_A1" (at 0 0))
    (pad "1" thru_hole circle (at 0 0) (size 1.7 1.7) (drill 1.0) (layers "*.Cu" "*.Mask") (net 1 "+3V3")))
  (footprint "Test:PTH" (layer "F.Cu") (at 10 10) (property "Reference" "J_SS2" (at 0 0))
    (pad "7" thru_hole circle (at 0 0) (size 1.7 1.7) (drill 1.0) (layers "*.Cu" "*.Mask") (net 1 "+3V3")))
  (footprint "Test:PTH" (layer "F.Cu") (at 6 6) (property "Reference" "S1" (at 0 0))
    (pad "1" thru_hole circle (at 0 0) (size 1.0 1.0) (drill 0.5) (layers "*.Cu" "*.Mask") (net 3 "SIG1")))
  (segment (start 6 6) (end 14 6) (width 0.4) (layer "In2.Cu") (net 3))
  (segment (start 14 6) (end 14 14) (width 0.4) (layer "In2.Cu") (net 3))
  (segment (start 14 14) (end 6 14) (width 0.4) (layer "In2.Cu") (net 3))
  (segment (start 6 14) (end 6 6) (width 0.4) (layer "In2.Cu") (net 3))
  (via (at 20 10) (size 0.6) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
  (segment (start 10 10) (end 20 10) (width 0.3) (layer "F.Cu") (net 1))
  (zone (net 1) (net_name "+3V3") (layer "In2.Cu") (hatch edge 0.5)
    (priority 0) (connect_pads (clearance 0.5)) (min_thickness 0.25)
    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.5))
    (polygon (pts (xy 0.5 0.5) (xy 39.5 0.5) (xy 39.5 39.5) (xy 0.5 39.5))))
)
"""
        with tempfile.TemporaryDirectory() as td:
            p_path = os.path.join(td, "iso58.kicad_pcb")
            d1 = os.path.join(td, "d1.json")
            d2 = os.path.join(td, "d2.json")
            with open(p_path, "w") as f:
                f.write(pcb_text)
            subprocess.run([kcli, "pcb", "drc", "--refill-zones", "--severity-all", "--format", "json", "-o", d1, p_path],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(d1) as f:
                st1 = [v for v in json.load(f).get("violations", []) if "thermal" in v.get("type", "")]
            self.assertEqual(len(st1), 1)
            added = pf.reinforce_starved_thermals_file(p_path)
            self.assertEqual(len(added), 1)
            subprocess.run([kcli, "pcb", "drc", "--refill-zones", "--severity-all", "--format", "json", "-o", d2, p_path],
                           check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            with open(d2) as f:
                dd2 = json.load(f)
            bad2 = [
                v for v in dd2.get("violations", [])
                if v.get("type") not in ("lib_footprint_issues", "silk_over_copper")
            ]
            self.assertEqual(bad2, [], f"Expected 0 DRC violations after #58 reinforcement, got {bad2}")
            self.assertEqual(len(dd2.get("unconnected_items", [])), 0)


if __name__ == "__main__":
    unittest.main()

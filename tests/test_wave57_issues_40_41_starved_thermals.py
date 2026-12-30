"""Wave 57 regression tests for GitHub #40 and #41:
- KiCad-aligned audit_starved_thermals (multi-fiber partial spoke survival,
  direct same-net track on zlayer, detached_from_pour vs starved_thermal,
  and isolated pour island detection for #40 FH21.1).
- Plane-repair post-route thermal-spoke protection & hard-block detour in
  route_plane_connection_wide (for #41 PS_ISO1.2).
- Zone thermal_bridge_angle parsing in kicad_parser.
"""
import os
import sys
import unittest
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "py_router"), os.path.join(ROOT, "rust_router")):
    if p not in sys.path:
        sys.path.insert(0, p)

from kicad_parser import extract_zones
from plane_fragility import (
    audit_starved_thermals,
    find_starved_foreign_thermals_by_route,
    format_starved_thermal_finding,
)
from plane_region_connector import build_base_obstacles, route_plane_connection_wide
from routing_config import GridRouteConfig


def _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8,
         shape="circle", rect_rotation=0.0):
    return SimpleNamespace(
        component_ref=ref, pad_number=str(num), net_id=net_id,
        global_x=x, global_y=y, size_x=sx, size_y=sy, drill=drill,
        shape=shape, pad_type="thru_hole", layers=["*.Cu"],
        rect_rotation=rect_rotation, uuid="",
    )


def _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50,
          min_th=0.20, t_angle=None):
    return SimpleNamespace(
        net_id=net_id, net_name=net_name, layer=layer,
        polygon=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
        holes=[], clearance=clr, thermal_gap=t_gap, thermal_bridge_width=t_bw,
        min_thickness=min_th, connect_pads="thermal",
        thermal_bridge_angle=t_angle,
    )


def _seg(x1, y1, x2, y2, w=0.2, layer="In1.Cu", net_id=2):
    return SimpleNamespace(
        start_x=x1, start_y=y1, end_x=x2, end_y=y2, width=w, layer=layer, net_id=net_id
    )


def _via(x, y, size=0.45, drill=0.25, net_id=2):
    return SimpleNamespace(
        x=x, y=y, size=size, drill=drill, net_id=net_id,
        via_type="through", layers=["F.Cu", "B.Cu"],
    )


class TestWave57Issues40And41(unittest.TestCase):
    def test_partial_spoke_survival_and_direct_same_net_track_fix_41_false_positives(self):
        """#41: Partially edge-grazed spoke (J_SRV12.1) and direct same-net track
        on zone layer (J_SPARE.3 / FH21.1) must not trigger false positives."""
        # Rect pad (1.6x1.6) has 0/90-deg spokes along +/-X and +/-Y, width=0.50mm, t_gap=0.50mm.
        # Place a foreign track grazing ONLY the +Y edge of the +X spoke (leaving bottom half clear)
        # and another foreign track at x=11.65 (beyond t_gap=0.50 where old t_gap+0.75*clr overshot).
        pad = _pad(ref="J_SRV12", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, shape="rect")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        # Edge-grazing track on +X spoke (+Y side at y=10.42, width=0.20 -> clears y=9.80 bottom fiber!)
        s_graze = _seg(10.8, 10.42, 11.4, 10.42, w=0.20, layer="In1.Cu", net_id=2)
        # Track beyond t_gap + min_thickness on -X spoke (x=8.15 -> clearance edge at 8.45,
        # leaving 0.25mm >= 0.20mm min_thickness of pour outside 8.70, while still inside
        # c959a084's 8.00 overshoot!).
        s_far = _seg(8.15, 9.0, 8.15, 11.0, w=0.20, layer="In1.Cu", net_id=2)
        # Completely block the two vertical spokes (+/-Y)
        s_top = _seg(9.0, 11.0, 11.0, 11.0, w=0.30, layer="In1.Cu", net_id=2)
        s_bot = _seg(9.0, 9.0, 11.0, 9.0, w=0.30, layer="In1.Cu", net_id=2)
        pcb = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[s_graze, s_far, s_top, s_bot], vias=[], footprints={}, source_path="",
        )
        # Both +X and -X spokes survive (2/2) -> NO starved thermal!
        self.assertEqual(audit_starved_thermals(pcb), [])

        # Direct same-net track entering pad on zlayer satisfies KiCad even when all 4 spokes blocked
        diag_vias = [_via(10.0 + dx, 10.0 + dy, size=0.6, drill=0.3, net_id=2)
                     for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)]
        pad_c = _pad(ref="J_SPARE", num="3", net_id=1, x=10.0, y=10.0, shape="circle")
        pcb_direct = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad_c]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[_seg(10.0, 10.0, 14.0, 10.0, w=0.5, layer="In1.Cu", net_id=1)],
            vias=diag_vias, footprints={}, source_path="",
        )
        self.assertEqual(audit_starved_thermals(pcb_direct), [])

        # Zero-length / internal stub inside pad must NOT suppress real detachment
        pcb_stub = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad_c]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[_seg(10.0, 10.0, 10.02, 10.0, w=0.2, layer="In1.Cu", net_id=1)],
            vias=diag_vias, footprints={}, source_path="",
        )
        res_stub = audit_starved_thermals(pcb_stub)
        self.assertEqual(len(res_stub), 1)
        self.assertEqual(res_stub[0]["kind"], "detached_from_pour")

    def test_detached_from_pour_vs_starved_thermal_and_other_layer_note(self):
        """#41: PS_ISO1.2 with 0/2 spokes and a B.Cu track is classified as
        detached_from_pour (kicad_drc_expected=False, connected_other_layer=True)."""
        pad = _pad(ref="PS_ISO1", num="2", net_id=1, x=10.0, y=10.0, shape="circle")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        vias_4 = [_via(10.0 + dx, 10.0 + dy, size=0.6, drill=0.3, net_id=2)
                  for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)]
        bcu_track = _seg(10.0, 10.0, 14.0, 10.0, w=0.25, layer="B.Cu", net_id=1)
        pcb = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="+3V3")},
            segments=[bcu_track], vias=vias_4, footprints={}, source_path="",
        )
        res = audit_starved_thermals(pcb)
        self.assertEqual(len(res), 1)
        d = res[0]
        self.assertEqual(d["spokes_clear"], 0)
        self.assertEqual(d["kind"], "detached_from_pour")
        self.assertFalse(d["kicad_drc_expected"])
        self.assertTrue(d["connected_other_layer"])
        self.assertIn("not a KiCad starved_thermal DRC", format_starved_thermal_finding(d))

        # Remove 1 via -> 1/2 spokes = genuine KiCad starved_thermal
        pcb_1 = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="+3V3")},
            segments=[bcu_track], vias=vias_4[:3], footprints={}, source_path="",
        )
        res1 = audit_starved_thermals(pcb_1)
        self.assertEqual(len(res1), 1)
        self.assertEqual(res1[0]["spokes_clear"], 1)
        self.assertEqual(res1[0]["kind"], "starved_thermal")
        self.assertTrue(res1[0]["kicad_drc_expected"])

    def test_isolated_pour_island_detection_issue_40(self):
        """#40: FH21.1 with 3-4 clear spokes trapped inside a foreign track ring
        on In2.Cu is flagged as kind='isolated_island' (and cleared if a neck opens)."""
        pad = _pad(ref="FH21", num="1", net_id=1, x=15.0, y=15.0, sx=1.8, sy=1.8, drill=1.0, shape="circle")
        z = _zone(net_id=1, net_name="+24V", layer="In2.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        # Closed square ring of foreign signal tracks at ±2.2mm around (15, 15) on In2.Cu
        ring = [
            _seg(12.8, 12.8, 17.2, 12.8, w=0.25, layer="In2.Cu", net_id=2),
            _seg(17.2, 12.8, 17.2, 17.2, w=0.25, layer="In2.Cu", net_id=2),
            _seg(17.2, 17.2, 12.8, 17.2, w=0.25, layer="In2.Cu", net_id=2),
            _seg(12.8, 17.2, 12.8, 12.8, w=0.25, layer="In2.Cu", net_id=2),
        ]
        pcb_iso = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad]}, nets={1: SimpleNamespace(name="+24V"), 2: SimpleNamespace(name="SIG")},
            segments=ring, vias=[], footprints={}, source_path="",
        )
        res_iso = audit_starved_thermals(pcb_iso, check_isolated_islands=True)
        self.assertEqual(len(res_iso), 1)
        self.assertEqual(res_iso[0]["kind"], "isolated_island")
        # Wave 80 (real KiCad 10 DRC verified): unconnected isolated island emits unconnected_items, not starved_thermal
        self.assertFalse(res_iso[0]["kicad_drc_expected"])
        self.assertEqual(res_iso[0]["spokes_clear"], 4)
        self.assertIn("isolated island", format_starved_thermal_finding(res_iso[0]))
        # Adding an F.Cu stub flips kicad_drc_expected to True (matching KiCad 10 DRC)
        pcb_iso_stub = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad]}, nets=pcb_iso.nets,
            segments=ring + [_seg(15.0, 15.0, 18.0, 15.0, w=0.25, layer="F.Cu", net_id=1)],
            vias=[], footprints={}, source_path="",
        )
        res_iso_stub = audit_starved_thermals(pcb_iso_stub, check_isolated_islands=True)
        self.assertEqual(len(res_iso_stub), 1)
        self.assertTrue(res_iso_stub[0]["kicad_drc_expected"])

        # Open a 1.4mm gap on the right side of the ring -> pour connects out -> clean!
        open_ring = [
            _seg(12.8, 12.8, 17.2, 12.8, w=0.25, layer="In2.Cu", net_id=2),
            _seg(17.2, 12.8, 17.2, 14.3, w=0.25, layer="In2.Cu", net_id=2),
            _seg(17.2, 15.7, 17.2, 17.2, w=0.25, layer="In2.Cu", net_id=2),
            _seg(17.2, 17.2, 12.8, 17.2, w=0.25, layer="In2.Cu", net_id=2),
            _seg(12.8, 17.2, 12.8, 12.8, w=0.25, layer="In2.Cu", net_id=2),
        ]
        pcb_open = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad]}, nets={1: SimpleNamespace(name="+24V"), 2: SimpleNamespace(name="SIG")},
            segments=open_ring, vias=[], footprints={}, source_path="",
        )
        self.assertEqual(audit_starved_thermals(pcb_open, check_isolated_islands=True), [])

    def test_plane_repair_route_detours_instead_of_starving_foreign_thermal_pad(self):
        """#41: route_plane_connection_wide must detour around an endangered foreign
        inner thermal pad (PS_ISO1.2) instead of stripping its remaining spokes."""
        # PS_ISO1.2 (GND, net 1) on In1.Cu already has 2 spokes blocked on the south side
        # and 2 clear spokes on the north side (y > 10.8). A +3V3 (net 2) bridge on In1.Cu
        # from (7.0, 11.1) to (13.0, 11.1) straight across the north spokes would drop it
        # from 2 -> 0 spokes unless thermal protection detours around it!
        pad_gnd = _pad(ref="PS_ISO1", num="2", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z_gnd = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        south_block = [
            _via(10.0 - 0.97, 10.0 - 0.97, size=0.6, drill=0.3, net_id=3),
            _via(10.0 + 0.97, 10.0 - 0.97, size=0.6, drill=0.3, net_id=3),
        ]
        bi = SimpleNamespace(
            board_bounds=(0.0, 0.0, 30.0, 30.0),
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_outline=None, board_outlines=[], board_cutouts=[], board_edge_contours=[],
        )
        pcb = SimpleNamespace(
            board_info=bi,
            zones=[z_gnd],
            pads_by_net={1: [pad_gnd]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="+3V3"), 3: SimpleNamespace(name="SIG")},
            segments=[],
            vias=south_block,
            footprints={},
            source_path="",
        )
        # First confirm direct straight segment through north collar IS detected as starving PS_ISO1.2
        direct_seg = [_seg(7.0, 11.0, 13.0, 11.0, w=0.25, layer="In1.Cu", net_id=2)]
        endangered = find_starved_foreign_thermals_by_route(pcb, direct_seg, [], exclude_net_ids={2})
        self.assertEqual(len(endangered), 1)
        self.assertEqual(endangered[0]["before_spokes"], 2)
        self.assertEqual(endangered[0]["after_spokes"], 0)

        # Now run route_plane_connection_wide with pcb_data & net_id=2 on In1.Cu
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.25, clearance=0.20,
            via_size=0.45, via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        base_obs, _ = build_base_obstacles(
            exclude_net_ids={2}, routing_layers=["In1.Cu"],
            pcb_data=pcb, config=cfg, track_width=0.25,
            track_via_clearance=0.20, hole_to_hole_clearance=0.20,
        )
        res, _ = route_plane_connection_wide(
            [(7.0, 11.0)], [(13.0, 11.0)],
            plane_layer_idx=0, routing_layers=["In1.Cu"],
            base_obstacles=base_obs, config=cfg, net_vias=[],
            track_margin=0.0, max_iterations=50000,
            pcb_data=pcb, net_id=2,
        )
        self.assertIsNotNone(res)
        pts, vias = res
        routed_segs = [
            _seg(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], w=0.25, layer=pts[i][2], net_id=2)
            for i in range(len(pts) - 1) if pts[i][2] == pts[i + 1][2]
        ]
        routed_vias = [_via(vx, vy, size=0.45, drill=0.25, net_id=2) for vx, vy in vias]
        # The routed bridge MUST NOT starve PS_ISO1.2!
        self.assertEqual(
            find_starved_foreign_thermals_by_route(pcb, routed_segs, routed_vias, exclude_net_ids={2}),
            [],
        )

    def test_kicad_parser_parses_thermal_bridge_angle(self):
        sexpr = """(kicad_pcb
          (zone (net 1) (net_name "GND") (layer "In1.Cu") (uuid "u1")
            (connect_pads (clearance 0.2))
            (min_thickness 0.25)
            (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.45) (thermal_bridge_angle 0))
            (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
          )
        )"""
        zs = extract_zones(sexpr)
        self.assertEqual(len(zs), 1)
        self.assertEqual(zs[0].thermal_bridge_angle, 0.0)



class TestWave57CodexWitnesses(unittest.TestCase):
    """Concrete regression tests for every Codex adversarial audit finding
    (H1-H8, M1-M10, L1-L3) in Wave 57."""

    def test_h1_pad_thermal_bridge_angle_and_noncircular_override(self):
        """H1: Pad-level (thermal_bridge_angle 0) must be parsed and honored on
        both circular and non-circular pads (preserving explicit 0.0)."""
        from kicad_parser import extract_footprints_and_pads
        sexpr = """(kicad_pcb
          (footprint "R_TH" (layer "F.Cu") (at 10 10)
            (property "Reference" "J1")
            (pad "1" thru_hole circle (at 0 0) (size 1.6 1.6) (drill 0.8)
              (layers "*.Cu" "*.Mask") (net 1 "GND")
              (thermal_bridge_angle 0) (thermal_gap 0.5) (thermal_bridge_width 0.5))
          )
        )"""
        fps, pads_by_net = extract_footprints_and_pads(
            sexpr, {1: SimpleNamespace(net_id=1, name="GND", pads=[])}
        )
        p = pads_by_net[1][0]
        self.assertEqual(p.thermal_bridge_angle, 0.0)
        self.assertEqual(p.thermal_gap, 0.5)
        self.assertEqual(p.thermal_bridge_width, 0.5)

        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        # Four diagonal vias at (±0.97, ±0.97) block 45-deg spokes but leave 0-deg cardinal spokes clear
        diag_vias = [_via(10.0 + dx, 10.0 + dy, size=0.6, drill=0.3, net_id=2)
                     for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)]
        pcb0 = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[], vias=diag_vias, footprints=fps, source_path="",
        )
        # Explicit 0 deg -> 4 cardinal spokes clear!
        self.assertEqual(audit_starved_thermals(pcb0), [])
        # Changing to 45 deg -> all 4 diagonal spokes blocked -> detached!
        p.thermal_bridge_angle = 45.0
        f45 = audit_starved_thermals(pcb0)
        self.assertEqual(len(f45), 1)
        self.assertEqual(f45[0]["spokes_clear"], 0)
        # Non-circular rect pad with explicit 45-deg override rotates spokes to diagonals
        p_rect = _pad(ref="J2", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, shape="rect")
        p_rect.thermal_bridge_angle = 45.0
        pcb_r = SimpleNamespace(
            zones=[z], pads_by_net={1: [p_rect]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[], vias=diag_vias, footprints={}, source_path="",
        )
        fr = audit_starved_thermals(pcb_r)
        self.assertEqual(len(fr), 1)
        self.assertEqual(fr[0]["spokes_clear"], 0)

    def test_h2_gui_copper_view_audit(self):
        """H2: Auditing via CopperView inspects the write-model copper rather
        than stale pcb_data."""
        from plane_fill_model import CopperView
        pad = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, shape="circle")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb_clean = SimpleNamespace(
            zones=[z], pads_by_net={1: [pad]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[], vias=[], footprints={}, source_path="",
        )
        self.assertEqual(audit_starved_thermals(pcb_clean), [])
        diag_vias = [_via(10.0 + dx, 10.0 + dy, size=0.6, drill=0.3, net_id=2)
                     for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)]
        view = CopperView(pcb_clean, [], diag_vias)
        findings = audit_starved_thermals(view)
        self.assertEqual(len(findings), 1)
        self.assertEqual(findings[0]["kind"], "detached_from_pour")

    def test_h3_two_pad_detour_validated_and_combined_retry(self):
        """H3: A detour around pad 1 must be validated against pad 2 and never
        blindly starve pad 2 when a combined detour exists."""
        p1 = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        p2 = _pad(ref="J2", num="3", net_id=1, x=12.9, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z = _zone(net_id=1, net_name="GND", layer="In2.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        # Outward spokes of both pads blocked; inward spokes face x=11.2..11.7
        vias = [
            _via(10.0 - 0.97, 10.0 - 0.97, size=0.6, drill=0.3, net_id=3),
            _via(10.0 - 0.97, 10.0 + 0.97, size=0.6, drill=0.3, net_id=3),
            _via(12.9 + 0.97, 10.0 - 0.97, size=0.6, drill=0.3, net_id=3),
            _via(12.9 + 0.97, 10.0 + 0.97, size=0.6, drill=0.3, net_id=3),
        ]
        bi = SimpleNamespace(
            board_bounds=(0.0, 0.0, 30.0, 30.0),
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_outline=None, board_outlines=[], board_cutouts=[], board_edge_contours=[],
        )
        pcb = SimpleNamespace(
            board_info=bi, zones=[z], pads_by_net={1: [p1, p2]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="+3V3"), 3: SimpleNamespace(name="SIG")},
            segments=[], vias=vias, footprints={}, source_path="",
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.20, clearance=0.20,
            via_size=0.45, via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        base_obs, _ = build_base_obstacles(
            exclude_net_ids={2}, routing_layers=["In2.Cu"],
            pcb_data=pcb, config=cfg, track_width=0.20,
            track_via_clearance=0.20, hole_to_hole_clearance=0.20,
        )
        res, _ = route_plane_connection_wide(
            [(11.2, 7.0)], [(11.2, 13.0)],
            plane_layer_idx=0, routing_layers=["In2.Cu"],
            base_obstacles=base_obs, config=cfg, net_vias=[],
            track_margin=0.0, max_iterations=80000,
            pcb_data=pcb, net_id=2, candidate_track_width=0.20,
        )
        self.assertIsNotNone(res)
        pts, vpos = res
        rsegs = [_seg(pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1], w=0.20, layer=pts[i][2], net_id=2)
                 for i in range(len(pts) - 1) if pts[i][2] == pts[i + 1][2]]
        rvias = [_via(vx, vy, size=0.45, drill=0.25, net_id=2) for vx, vy in vpos]
        # Neither J1.1 nor J2.3 should be starved after combined detour!
        self.assertEqual(find_starved_foreign_thermals_by_route(pcb, rsegs, rvias, {2}), [])

    def test_h4_h5_explicit_candidate_width_and_widen_link_legs_guard(self):
        """H4/H5: candidate_track_width checks real emitted width and
        widen_link_legs refuses to widen an inner-layer leg into starvation."""
        from kicad_oracle import widen_link_legs
        p = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z = _zone(net_id=1, net_name="GND", layer="In2.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        left_vias = [
            _via(10.0 - 0.97, 10.0 - 0.97, size=0.6, drill=0.3, net_id=3),
            _via(10.0 - 0.97, 10.0 + 0.97, size=0.6, drill=0.3, net_id=3),
        ]
        bi = SimpleNamespace(
            board_bounds=(0.0, 0.0, 30.0, 30.0),
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_outline=None, board_outlines=[], board_cutouts=[], board_edge_contours=[],
        )
        pcb = SimpleNamespace(
            board_info=bi, zones=[z], pads_by_net={1: [p]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="+3V3"), 3: SimpleNamespace(name="SIG")},
            segments=[], vias=left_vias, footprints={}, source_path="",
        )
        # 0.2mm track at x=11.4 leaves spokes clear; 0.6mm track at x=11.4 starves pad (2->0)
        self.assertEqual(
            find_starved_foreign_thermals_by_route(pcb, [_seg(11.4, 8.0, 11.4, 12.0, w=0.2, layer="In2.Cu", net_id=2)], [], {2}),
            [],
        )
        self.assertEqual(
            len(find_starved_foreign_thermals_by_route(pcb, [_seg(11.4, 8.0, 11.4, 12.0, w=0.6, layer="In2.Cu", net_id=2)], [], {2})),
            1,
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.20, clearance=0.20,
            via_size=0.45, via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        cfg.get_net_track_width = lambda nid, lay: 0.60
        legs = widen_link_legs([(11.4, 8.0, "In2.Cu"), (11.4, 12.0, "In2.Cu")], 0.20, pcb, 2, cfg)
        # The segment passing beside the pad must NOT be widened to 0.60mm!
        emitted_segs = [_seg(x1, y1, x2, y2, w=w, layer=l, net_id=2) for x1, y1, x2, y2, l, w in legs]
        self.assertEqual(find_starved_foreign_thermals_by_route(pcb, emitted_segs, [], {2}), [])

    def test_h6_cumulative_copper_view_detects_second_join_starvation(self):
        """H6: Working CopperView updated after join #1 makes join #2 see
        4 -> 2 -> 0 cumulative starvation."""
        from plane_fill_model import CopperView
        p = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        pcb = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="+3V3")},
            segments=[], vias=[], footprints={}, source_path="",
        )
        join1 = [_seg(8.9, 8.0, 8.9, 12.0, w=0.3, layer="In1.Cu", net_id=2)]
        join2 = [_seg(11.1, 8.0, 11.1, 12.0, w=0.3, layer="In1.Cu", net_id=2)]
        # Join 1 alone leaves 2 spokes -> OK
        self.assertEqual(find_starved_foreign_thermals_by_route(pcb, join1, [], {2}), [])
        # With working CopperView containing join 1, join 2 drops 2 -> 0 -> endangered!
        work = CopperView(pcb, list(join1), [])
        e2 = find_starved_foreign_thermals_by_route(work, join2, [], {2})
        self.assertEqual(len(e2), 1)
        self.assertEqual(e2[0]["before_spokes"], 2)
        self.assertEqual(e2[0]["after_spokes"], 0)

    def test_h7_direct_track_rejects_air_gap_and_moat_trapped_stub(self):
        """H7: Neither a 0.015mm air-gap track nor a stub ending inside the
        0.50mm thermal moat may suppress a zero-spoke finding."""
        p = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        diag_vias = [_via(10.0 + dx, 10.0 + dy, size=0.6, drill=0.3, net_id=2)
                     for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)]
        # Witness 1: stub from pad center to (10.87, 10) ends inside 0.5mm moat
        pcb_stub = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[_seg(10.0, 10.0, 10.87, 10.0, w=0.1, layer="In1.Cu", net_id=1)],
            vias=diag_vias, footprints={}, source_path="",
        )
        self.assertEqual(len(audit_starved_thermals(pcb_stub)), 1)
        # Witness 2: 0.2mm track starting at (10.915, 10) -> copper edge at 10.815 (0.015mm air gap!)
        pcb_gap = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[_seg(10.915, 10.0, 14.0, 10.0, w=0.2, layer="In1.Cu", net_id=1)],
            vias=diag_vias, footprints={}, source_path="",
        )
        self.assertEqual(len(audit_starved_thermals(pcb_gap)), 1)

    def test_h8_two_detached_overlapping_pours_do_not_credit_each_other(self):
        """H8: Overlapping In1.Cu and In2.Cu pours both detached by through vias
        must BOTH report connected_other_layer=False."""
        p = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z1 = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        z2 = _zone(net_id=1, net_name="GND", layer="In2.Cu")
        diag_vias = [_via(10.0 + dx, 10.0 + dy, size=0.6, drill=0.3, net_id=2)
                     for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)]
        pcb = SimpleNamespace(
            zones=[z1, z2], pads_by_net={1: [p]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[], vias=diag_vias, footprints={}, source_path="",
        )
        fs = audit_starved_thermals(pcb)
        self.assertEqual(len(fs), 2)
        for f in fs:
            self.assertEqual(f["kind"], "detached_from_pour")
            self.assertFalse(f["connected_other_layer"])

    def test_m1_m2_m3_island_clearance_5mm_floating_seg_and_oval_moat(self):
        """M1/M2/M3: Closed 0.50mm gap, 5mm enclosure, floating same-net track
        inside enclosure, and elongated 4x1mm oval pad moat."""
        z = _zone(net_id=1, net_name="+24V", layer="In2.Cu", clr=0.20, t_gap=0.50, t_bw=0.50, min_th=0.20)
        p = _pad(ref="FH21", num="1", net_id=1, x=15.0, y=15.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")

        # M1: ±2mm square with 0.50mm centerline gap (each 0.2mm track excludes 0.30mm -> overlaps by 0.10mm!)
        wall_m1 = [
            _seg(13.0, 13.0, 17.0, 13.0, w=0.20, layer="In2.Cu", net_id=2),
            _seg(17.0, 13.0, 17.0, 14.75, w=0.20, layer="In2.Cu", net_id=2),
            _seg(17.0, 15.25, 17.0, 17.0, w=0.20, layer="In2.Cu", net_id=2),
            _seg(17.0, 17.0, 13.0, 17.0, w=0.20, layer="In2.Cu", net_id=2),
            _seg(13.0, 17.0, 13.0, 13.0, w=0.20, layer="In2.Cu", net_id=2),
        ]
        pcb_m1 = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]}, nets={1: SimpleNamespace(name="+24V"), 2: SimpleNamespace(name="SIG")},
            segments=wall_m1, vias=[], footprints={}, source_path="",
        )
        f_m1 = audit_starved_thermals(pcb_m1, check_isolated_islands=True)
        self.assertEqual(len(f_m1), 1)
        self.assertEqual(f_m1[0]["kind"], "isolated_island")

        # M2a: ±5mm closed enclosure still detected as isolated_island
        wall_5 = [
            _seg(10.0, 10.0, 20.0, 10.0, w=0.25, layer="In2.Cu", net_id=2),
            _seg(20.0, 10.0, 20.0, 20.0, w=0.25, layer="In2.Cu", net_id=2),
            _seg(20.0, 20.0, 10.0, 20.0, w=0.25, layer="In2.Cu", net_id=2),
            _seg(10.0, 20.0, 10.0, 10.0, w=0.25, layer="In2.Cu", net_id=2),
        ]
        pcb_5 = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]}, nets={1: SimpleNamespace(name="+24V"), 2: SimpleNamespace(name="SIG")},
            segments=wall_5, vias=[], footprints={}, source_path="",
        )
        f_5 = audit_starved_thermals(pcb_5, check_isolated_islands=True)
        self.assertEqual(len(f_5), 1)
        self.assertEqual(f_5[0]["kind"], "isolated_island")

        # M2b: floating disconnected 0.05mm same-net track inside enclosure must NOT defeat island detection
        pcb_flt = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]}, nets={1: SimpleNamespace(name="+24V"), 2: SimpleNamespace(name="SIG")},
            segments=wall_m1 + [_seg(16.4, 15.0, 16.45, 15.0, w=0.1, layer="In2.Cu", net_id=1)],
            vias=[], footprints={}, source_path="",
        )
        f_flt = audit_starved_thermals(pcb_flt, check_isolated_islands=True)
        self.assertEqual(len(f_flt), 1)
        self.assertEqual(f_flt[0]["kind"], "isolated_island")

        # M3: 4x1mm oval PTH pad with two tracks blocking long-axis spokes; short-axis spokes open -> NO island!
        p_oval = _pad(ref="J_OV", num="1", net_id=1, x=15.0, y=15.0, sx=4.0, sy=1.0, drill=0.8, shape="oval")
        pcb_ov = SimpleNamespace(
            zones=[z], pads_by_net={1: [p_oval]}, nets={1: SimpleNamespace(name="+24V"), 2: SimpleNamespace(name="SIG")},
            segments=[
                _seg(12.5, 14.0, 12.5, 16.0, w=0.20, layer="In2.Cu", net_id=2),
                _seg(17.5, 14.0, 17.5, 16.0, w=0.20, layer="In2.Cu", net_id=2),
            ],
            vias=[], footprints={}, source_path="",
        )
        self.assertEqual(audit_starved_thermals(pcb_ov, check_isolated_islands=True), [])

    def test_m4_m5_m6_m7_cutout_min_thickness_npth_local_clearance_and_slot(self):
        """M4/M5/M6/M7: Transverse cutout across spokes, min_thickness=0.40,
        foreign pad local_clearance, NPTH holes, and slotted drill extents."""
        from plane_fragility import _pad_spoke_rays, _seg_to_pad_dist
        # M4: transverse cutout slot at radial distance [0.83, 1.01] on all 4 spokes of 1.6x1.6 rect pad
        p_sq = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="rect")
        cutouts = [
            [(10.83, 9.5), (11.01, 9.5), (11.01, 10.5), (10.83, 10.5)],
            [(8.99, 9.5), (9.17, 9.5), (9.17, 10.5), (8.99, 10.5)],
            [(9.5, 10.83), (10.5, 10.83), (10.5, 11.01), (9.5, 11.01)],
            [(9.5, 8.99), (10.5, 8.99), (10.5, 9.17), (9.5, 9.17)],
        ]
        z_cut = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        z_cut.holes = cutouts
        pcb_cut = SimpleNamespace(
            zones=[z_cut], pads_by_net={1: [p_sq]}, nets={1: SimpleNamespace(name="GND")},
            segments=[], vias=[], footprints={}, source_path="",
        )
        fc = audit_starved_thermals(pcb_cut)
        self.assertEqual(len(fc), 1)
        self.assertEqual(fc[0]["spokes_clear"], 0)

        # M5: min_thickness=0.40 with parallel foreign tracks leaving only 0.26mm gap -> 0 spokes!
        z_mth = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50, min_th=0.40)
        pinch_segs = [
            _seg(10.8, 10.43, 11.5, 10.43, w=0.2, layer="In1.Cu", net_id=2),
            _seg(10.8, 9.57, 11.5, 9.57, w=0.2, layer="In1.Cu", net_id=2),
            _seg(8.5, 10.43, 9.2, 10.43, w=0.2, layer="In1.Cu", net_id=2),
            _seg(8.5, 9.57, 9.2, 9.57, w=0.2, layer="In1.Cu", net_id=2),
            _seg(10.43, 10.8, 10.43, 11.5, w=0.2, layer="In1.Cu", net_id=2),
            _seg(9.57, 10.8, 9.57, 11.5, w=0.2, layer="In1.Cu", net_id=2),
            _seg(10.43, 8.5, 10.43, 9.2, w=0.2, layer="In1.Cu", net_id=2),
            _seg(9.57, 8.5, 9.57, 9.2, w=0.2, layer="In1.Cu", net_id=2),
        ]
        pcb_mth = SimpleNamespace(
            zones=[z_mth], pads_by_net={1: [p_sq]}, nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=pinch_segs, vias=[], footprints={}, source_path="",
        )
        fm = audit_starved_thermals(pcb_mth)
        self.assertEqual(len(fm), 1)
        self.assertEqual(fm[0]["spokes_clear"], 0)

        # M6a: Foreign circular pads at (±1.35, ±1.35) with local_clearance=0.60 block all 4 spokes
        p_c = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z_std = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, t_gap=0.50, t_bw=0.50)
        fp_lc = []
        for idx, (dx, dy) in enumerate(((-1.35, -1.35), (-1.35, 1.35), (1.35, -1.35), (1.35, 1.35))):
            op = _pad(ref="U2", num=str(idx + 1), net_id=2, x=10.0 + dx, y=10.0 + dy, sx=0.6, sy=0.6, drill=0.3, shape="circle")
            op.local_clearance = 0.60
            fp_lc.append(op)
        pcb_lc = SimpleNamespace(
            zones=[z_std], pads_by_net={1: [p_c], 2: fp_lc},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="HV")},
            segments=[], vias=[], footprints={}, source_path="",
        )
        flc = audit_starved_thermals(pcb_lc)
        self.assertEqual(len(flc), 1)
        self.assertEqual(flc[0]["spokes_clear"], 0)

        # M6b: Four 0.6mm NPTH holes at (±0.97, ±0.97) block all 4 spokes
        npths = [
            SimpleNamespace(
                component_ref="H1", pad_number=str(idx + 1), net_id=0,
                global_x=10.0 + dx, global_y=10.0 + dy, size_x=0.6, size_y=0.6, drill=0.6,
                shape="circle", pad_type="np_thru_hole", layers=["*.Cu"], rect_rotation=0.0, uuid="",
            )
            for idx, (dx, dy) in enumerate(((-0.97, -0.97), (-0.97, 0.97), (0.97, -0.97), (0.97, 0.97)))
        ]
        pcb_np = SimpleNamespace(
            zones=[z_std], pads_by_net={1: [p_c]},
            nets={1: SimpleNamespace(name="GND")},
            segments=[], vias=[], footprints={"H1": SimpleNamespace(pads=npths)}, source_path="",
        )
        fnp = audit_starved_thermals(pcb_np)
        self.assertEqual(len(fnp), 1)
        self.assertEqual(fnp[0]["spokes_clear"], 0)

        # M7: Slotted oval PTH pad 3.0x1.4mm with 2.4x0.7mm slot -> short-axis spoke starts at y=10±0.7 (not 1.2)
        p_slot = _pad(ref="J_SL", num="1", net_id=1, x=10.0, y=10.0, sx=3.0, sy=1.4, drill=2.4, shape="oval")
        rays = _pad_spoke_rays(p_slot, 0.5)
        ys_start = sorted(round(r[1], 3) for r in rays if abs(r[0] - 10.0) < 1e-6)
        self.assertEqual(ys_start, [9.3, 10.7])
        # Horizontal 0.2mm track at y=11.0 (0.3mm away from copper edge 10.7) must NOT touch pad!
        self.assertGreater(_seg_to_pad_dist(8.0, 11.0, 12.0, 11.0, p_slot), 0.25)

    def test_m8_m9_m10_l2_l3_cache_invalidation_blind_via_worsening_and_zero_mult(self):
        """M8/M9/M10/L2/L3: connect_pads flip invalidates caches; blind vias
        filtered by layer; diff detects worsening; 3-arg Rust PIP executes;
        cost_mult=0 disables thermal guards."""
        from plane_fragility import (
            diff_starved_thermal_findings,
            stamp_foreign_thermal_spoke_guards,
        )
        from grid_router import GridObstacleMap, points_in_polygon_mask_rs
        import numpy as np

        # L2: verify 3-arg Rust points_in_polygon_mask_rs executes directly
        m = points_in_polygon_mask_rs(
            np.array([5.0, 25.0], dtype=np.float64),
            np.array([5.0, 25.0], dtype=np.float64),
            np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], dtype=np.float64),
        )
        self.assertEqual(list(m), [True, False])

        # M8 + L3: warm cache on thermal zone, flip to solid -> 0 cells & 0 endangered; cost_mult=0 -> 0 cells
        p = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8, shape="circle")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb = SimpleNamespace(
            zones=[z], pads_by_net={1: [p]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[], vias=[], footprints={}, source_path="",
        )
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        obs0 = GridObstacleMap(4)
        self.assertEqual(stamp_foreign_thermal_spoke_guards(obs0, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], cost_mult=0), 0)
        obs1 = GridObstacleMap(4)
        n_therm = stamp_foreign_thermal_spoke_guards(obs1, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], cost_mult=1.0)
        self.assertGreater(n_therm, 0)
        diag_vias = [_via(10.0 + dx, 10.0 + dy, size=0.6, drill=0.3, net_id=2)
                     for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)]
        self.assertEqual(len(find_starved_foreign_thermals_by_route(pcb, [], diag_vias, {2})), 1)
        # Flip zone mode without changing counts
        z.connect_pads = "solid"
        obs2 = GridObstacleMap(4)
        self.assertEqual(stamp_foreign_thermal_spoke_guards(obs2, pcb, cfg, {2}, ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], cost_mult=1.0), 0)
        self.assertEqual(find_starved_foreign_thermals_by_route(pcb, [], diag_vias, {2}), [])
        z.connect_pads = "thermal"

        # M9: Blind F.Cu-In1.Cu candidate vias must NOT starve an In2.Cu thermal pad
        z2 = _zone(net_id=1, net_name="GND", layer="In2.Cu")
        pcb2 = SimpleNamespace(
            zones=[z2], pads_by_net={1: [p]},
            nets={1: SimpleNamespace(name="GND"), 2: SimpleNamespace(name="SIG")},
            segments=[], vias=[], footprints={}, source_path="",
        )
        blind_vias = [
            SimpleNamespace(x=10.0 + dx, y=10.0 + dy, size=0.6, drill=0.3, net_id=2,
                            via_type="blind", layers=["F.Cu", "In1.Cu"])
            for dx in (-0.97, 0.97) for dy in (-0.97, 0.97)
        ]
        self.assertEqual(find_starved_foreign_thermals_by_route(pcb2, [], blind_vias, {2}), [])

        # M10: diff_starved_thermal_findings flags worsening (1 -> 0 spokes or False -> True DRC)
        before = [{
            "layer": "In1.Cu", "ref": "J1", "pad": "1", "net": "GND", "x": 10.0, "y": 10.0,
            "spokes_clear": 1, "min_spokes": 2, "kind": "starved_thermal",
            "kicad_drc_expected": True, "connected_other_layer": True,
        }]
        after_same = list(before)
        after_worse = [{
            "layer": "In1.Cu", "ref": "J1", "pad": "1", "net": "GND", "x": 10.0, "y": 10.0,
            "spokes_clear": 0, "min_spokes": 2, "kind": "detached_from_pour",
            "kicad_drc_expected": False, "connected_other_layer": False,
        }]
        self.assertEqual(diff_starved_thermal_findings(before, after_same), [])
        self.assertEqual(len(diff_starved_thermal_findings(before, after_worse)), 1)


if __name__ == "__main__":
    unittest.main()

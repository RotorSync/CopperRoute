"""Regression tests for GitHub #48, #49, #46, #40, and #41 (Wave 69)."""
import glob
import math
import os
import re
import sys
import tokenize
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "py_router"))
sys.path.insert(0, str(REPO / "rust_router"))

import rust_alloc  # noqa: F401
import plane_fragility
import routing_config
import repair_planes
import kicad_oracle
import obstacle_map
import single_ended_routing
from kicad_parser import PCBData, BoardInfo, Footprint, Net, Pad, Segment, Via, Zone
from routing_config import GridRouteConfig


class TestWave69Issues46To49(unittest.TestCase):
    def test_issue48_no_invalid_escape_sequences_in_py_router(self):
        """GitHub #48: zero Python 3.12 SyntaxWarning invalid escape sequences across py_router."""
        valid = set("\\'\"abfnrtvxuUN01234567\n")
        hits = []
        for fn in sorted(glob.glob(str(REPO / "py_router" / "*.py"))):
            with open(fn, "rb") as f:
                for tok in tokenize.tokenize(f.readline):
                    if tok.type != tokenize.STRING:
                        continue
                    s = tok.string
                    m = re.match(r"^([a-zA-Z]*)", s)
                    pref = m.group(1).lower() if m else ""
                    if "r" in pref:
                        continue
                    body = s[len(pref):]
                    i = 0
                    while i < len(body) - 1:
                        if body[i] == "\\":
                            if body[i + 1] not in valid:
                                hits.append((os.path.basename(fn), tok.start[0], body[i:i + 6]))
                            i += 2
                        else:
                            i += 1
        self.assertEqual(hits, [], f"Invalid escape sequences found: {hits}")

    def test_issue49_repair_planes_dedups_different_width_coincident_segments(self):
        """GitHub #49: repair_planes._deduplicate_exact_segments keeps only the
        widest segment among coincident same-net/same-layer segments regardless
        of width or orientation, stripping narrower unlocked input copper."""
        ex_narrow = Segment(172.5, 101.4, 172.6, 101.3, 0.16, "F.Cu", 1)
        ex_locked = Segment(10.0, 10.0, 12.0, 10.0, 0.16, "F.Cu", 1, locked=True)
        ex_wide = Segment(20.0, 20.0, 25.0, 20.0, 0.40, "F.Cu", 1)

        new_dicts = [
            # Wider new segment superseding narrower unlocked input (reversed endpoints)
            {"start": (172.6, 101.3), "end": (172.5, 101.4), "width": 0.40, "layer": "F.Cu", "net_id": 1},
            # Narrower duplicate of the same new segment -> dropped
            {"start": (172.5, 101.4), "end": (172.6, 101.3), "width": 0.20, "layer": "F.Cu", "net_id": 1},
            # Narrower new segment against wider existing -> dropped
            {"start": (20.0, 20.0), "end": (25.0, 20.0), "width": 0.16, "layer": "F.Cu", "net_id": 1},
            # Wider new segment against locked existing -> locked must NOT be stripped
            {"start": (10.0, 10.0), "end": (12.0, 10.0), "width": 0.40, "layer": "F.Cu", "net_id": 1},
            # Two new segments at fresh endpoints (narrow first, wide second) -> keep only wide
            {"start": (30.0, 30.0), "end": (35.0, 30.0), "width": 0.16, "layer": "B.Cu", "net_id": 1},
            {"start": (35.0, 30.0), "end": (30.0, 30.0), "width": 0.40, "layer": "B.Cu", "net_id": 1},
        ]
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"]),
            footprints={},
            nets={1: Net(1, "GND")},
            segments=[
                ex_narrow,
                ex_locked,
                ex_wide,
                Segment(172.6, 101.3, 172.5, 101.4, 0.40, "F.Cu", 1),
                Segment(30.0, 30.0, 35.0, 30.0, 0.16, "B.Cu", 1),
                Segment(35.0, 30.0, 30.0, 30.0, 0.40, "B.Cu", 1),
            ],
            vias=[],
            zones=[],
            pads_by_net={},
        )
        strip_out = []
        kept, dropped = repair_planes._deduplicate_exact_segments(
            new_dicts,
            existing_segments=[ex_narrow, ex_locked, ex_wide],
            pcb_data=pcb,
            strip_existing_out=strip_out,
        )
        self.assertEqual(dropped, 3)
        self.assertEqual(len(kept), 3)
        self.assertTrue(all(abs(d["width"] - 0.40) < 1e-6 for d in kept))
        # Only unlocked ex_narrow is scheduled for strip; ex_locked is preserved
        self.assertEqual(strip_out, [ex_narrow])
        # Board segments have no narrower unlocked duplicates at (172.5,101.4)-(172.6,101.3) or (30,30)-(35,30)
        gnd_fcu = [s for s in pcb.segments if s.layer == "F.Cu" and round(s.start_x, 1) in (172.5, 172.6)]
        self.assertEqual(len(gnd_fcu), 1)
        self.assertAlmostEqual(gnd_fcu[0].width, 0.40)
        gnd_bcu = [s for s in pcb.segments if s.layer == "B.Cu"]
        self.assertEqual(len(gnd_bcu), 1)
        self.assertAlmostEqual(gnd_bcu[0].width, 0.40)

    def test_issue49_oracle_seg_dedup_replaces_narrower_and_strips_existing(self):
        """GitHub #49: kicad_oracle._OracleSegDedup keeps widest across rounds &
        same-round legs without emitting different-width coincident segments."""
        ex_narrow = Segment(1.0, 2.0, 3.0, 2.0, 0.16, "F.Cu", 1)
        ex_wide = Segment(5.0, 2.0, 7.0, 2.0, 0.40, "F.Cu", 1)
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"]),
            footprints={},
            nets={1: Net(1, "GND")},
            segments=[ex_narrow, ex_wide],
            vias=[],
            zones=[],
            pads_by_net={},
        )
        dedup = kicad_oracle._OracleSegDedup(pcb.segments)
        new_sexprs = []
        emitted = []

        # Narrower over wider existing -> rejected
        self.assertFalse(dedup.try_emit(1, "F.Cu", 5.0, 2.0, 7.0, 2.0, 0.20, "(seg narrow)", new_sexprs, pcb, emitted))
        self.assertEqual(new_sexprs, [])

        # Wider over narrower existing (reversed endpoints) -> accepted & strips ex_narrow
        s_wide = Segment(3.0, 2.0, 1.0, 2.0, 0.40, "F.Cu", 1)
        self.assertTrue(dedup.try_emit(1, "F.Cu", 3.0, 2.0, 1.0, 2.0, 0.40, "(seg wide)", new_sexprs, pcb, emitted, s_wide))
        self.assertEqual(new_sexprs, ["(seg wide)"])
        self.assertEqual(dedup.strip_existing, [ex_narrow])

        # Same-round narrow then wider at fresh endpoints -> replaces in place
        s_a = Segment(10.0, 10.0, 12.0, 10.0, 0.16, "F.Cu", 1)
        s_b = Segment(12.0, 10.0, 10.0, 10.0, 0.40, "F.Cu", 1)
        self.assertTrue(dedup.try_emit(1, "F.Cu", 10.0, 10.0, 12.0, 10.0, 0.16, "(seg 0.16)", new_sexprs, pcb, emitted, s_a))
        pcb.segments.append(s_a)
        emitted.append(s_a)
        self.assertTrue(dedup.try_emit(1, "F.Cu", 12.0, 10.0, 10.0, 10.0, 0.40, "(seg 0.40)", new_sexprs, pcb, emitted, s_b))
        pcb.segments.append(s_b)
        emitted.append(s_b)
        self.assertEqual(new_sexprs, ["(seg wide)", "(seg 0.40)"])
        self.assertNotIn(s_a, pcb.segments)
        self.assertNotIn(s_a, emitted)

    def test_issue41_254mm_pin_header_not_falsely_flagged_by_conservative_fm(self):
        """GitHub #41: 2.54mm pin header row (1.7mm pads, 0.25mm clearance -> 0.34mm
        pour bridge >= 0.20mm min_thickness) must NOT be flagged isolated_island
        when a conservative ZoneFillModel erodes the bridge to 0."""
        # Build a 4-pin 2.54mm header where pin 1 is GND (In1.Cu) flanked by foreign pins 2,3,4
        z = Zone(1, "GND", "In1.Cu", [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
                 clearance=0.25, min_thickness=0.20)
        p_gnd = Pad("J_OLED", "1", 20.0, 20.0, 0.0, 0.0, 1.7, 1.7, "circle",
                    ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=1.0)
        p_far = Pad("J_PWR", "1", 5.0, 5.0, 0.0, 0.0, 1.7, 1.7, "circle",
                    ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=1.0)
        # Foreign pins flanking p_gnd on all 4 sides at 2.54mm pitch (leaving 0.34mm bridges)
        f_pads = [
            Pad("J_OLED", "2", 22.54, 20.0, 0.0, 0.0, 1.7, 1.7, "circle", ["*.Cu"], 2, "S1", pad_type="thru_hole", drill=1.0),
            Pad("J_OLED", "3", 17.46, 20.0, 0.0, 0.0, 1.7, 1.7, "circle", ["*.Cu"], 2, "S1", pad_type="thru_hole", drill=1.0),
            Pad("J_OLED", "4", 20.0, 22.54, 0.0, 0.0, 1.7, 1.7, "circle", ["*.Cu"], 2, "S1", pad_type="thru_hole", drill=1.0),
            Pad("J_OLED", "5", 20.0, 17.46, 0.0, 0.0, 1.7, 1.7, "circle", ["*.Cu"], 2, "S1", pad_type="thru_hole", drill=1.0),
        ]
        pcb = PCBData(
            board_info=BoardInfo(
                layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                board_bounds=(0.0, 0.0, 40.0, 40.0),
            ),
            footprints={},
            nets={1: Net(1, "GND"), 2: Net(2, "S1")},
            segments=[],
            vias=[],
            zones=[z],
            pads_by_net={1: [p_gnd, p_far], 2: f_pads},
        )
        findings = plane_fragility.audit_starved_thermals(pcb)
        self.assertEqual(findings, [], f"2.54mm header falsely flagged: {findings}")

    def test_issue46_find_starved_detects_isolated_island_bridge_cut(self):
        """GitHub #46: find_starved_foreign_thermals_by_route detects a foreign
        via pinching off the pour bridge feeding a 2-spoke thermal pad (PS_ISO1.2
        pattern), even when >=2 local spokes still survive inside the pocket."""
        z = Zone(1, "GND", "In1.Cu", [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
                 clearance=0.25, min_thickness=0.20)
        p_gnd = Pad("PS_ISO1", "2", 20.0, 20.0, 0.0, 0.0, 1.6, 1.6, "circle",
                    ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.9)
        p_main = Pad("J1", "1", 5.0, 5.0, 0.0, 0.0, 1.6, 1.6, "circle",
                     ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.9)
        # Foreign segments form a 3-sided pocket around (20,20) at +/-3.0mm,
        # leaving a single 1.2mm open neck on the +X side at x=23.0, y in [19.4, 20.6]
        pocket_segs = [
            Segment(17.0, 17.0, 23.0, 17.0, 0.3, "In1.Cu", 2),
            Segment(17.0, 23.0, 23.0, 23.0, 0.3, "In1.Cu", 2),
            Segment(17.0, 17.0, 17.0, 23.0, 0.3, "In1.Cu", 2),
            Segment(23.0, 17.0, 23.0, 19.2, 0.3, "In1.Cu", 2),
            Segment(23.0, 20.8, 23.0, 23.0, 0.3, "In1.Cu", 2),
        ]
        pcb = PCBData(
            board_info=BoardInfo(
                layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                board_bounds=(0.0, 0.0, 40.0, 40.0),
            ),
            footprints={},
            nets={1: Net(1, "GND"), 2: Net(2, "SIG"), 3: Net(3, "+3V3")},
            segments=pocket_segs,
            vias=[],
            zones=[z],
            pads_by_net={1: [p_gnd, p_main], 2: [], 3: []},
        )
        # Before candidate via: 4 local spokes AND escapes through neck -> clean!
        self.assertEqual(plane_fragility.audit_starved_thermals(pcb), [])

        # Candidate +3V3 via placed right in the 1.6mm neck at (23.0, 20.0) (3.0mm from pad!)
        # Local spokes stay 4/4, but the pocket is now an ISOLATED ISLAND!
        cand_via = Via(23.0, 20.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 3)
        end = plane_fragility.find_starved_foreign_thermals_by_route(
            pcb, [], [cand_via], {3}, check_isolated_islands=True
        )
        self.assertEqual(len(end), 1)
        self.assertTrue(end[0]["isolated_island"])
        self.assertEqual(end[0]["after_spokes"], 0)
        self.assertTrue(len(end[0]["offending_pts"]) >= 1)

    def test_issue40_signal_route_detours_around_foreign_inner_thermal_pad(self):
        """GitHub #40: route_net_with_obstacles detours around an endangered
        foreign inner-layer thermal PTH pad rather than starving its spokes."""
        z = Zone(1, "GND", "In1.Cu", [(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
                 clearance=0.25, min_thickness=0.20)
        # Foreign GND thermal PTH pad at (15, 15) with 2 spokes already blocked
        # on the north/west sides, so routing straight across south/east on In1.Cu starves it!
        p_gnd = Pad("U45", "49", 15.0, 15.0, 0.0, 0.0, 1.4, 1.4, "circle",
                    ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.8)
        p_gnd2 = Pad("J1", "1", 3.0, 3.0, 0.0, 0.0, 1.4, 1.4, "circle",
                     ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.8)
        # Block the 2 upper diagonal spokes (+45 and +135 deg) with pre-existing copper
        pre_blk = [
            Segment(13.0, 16.2, 17.0, 16.2, 0.3, "In1.Cu", 3),
        ]
        # Signal net 2 connects two In1.Cu pads straight past the bottom spokes at y=13.9
        p_s1 = Pad("R1", "1", 8.0, 13.9, 0.0, 0.0, 0.8, 0.8, "rect", ["In1.Cu"], 2, "SIG")
        p_s2 = Pad("R2", "1", 22.0, 13.9, 0.0, 0.0, 0.8, 0.8, "rect", ["In1.Cu"], 2, "SIG")
        pcb = PCBData(
            board_info=BoardInfo(
                layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                board_bounds=(0.0, 0.0, 30.0, 30.0),
            ),
            footprints={},
            nets={1: Net(1, "GND"), 2: Net(2, "SIG"), 3: Net(3, "PRE")},
            segments=pre_blk,
            vias=[],
            zones=[z],
            pads_by_net={1: [p_gnd, p_gnd2], 2: [p_s1, p_s2], 3: []},
        )
        cfg = GridRouteConfig(
            grid_step=0.1,
            track_width=0.2,
            clearance=0.2,
            via_size=0.45,
            via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        obs = obstacle_map.build_base_obstacle_map(pcb, cfg, [2])
        res = single_ended_routing.route_net_with_obstacles(pcb, 2, cfg, obs)
        self.assertIsNotNone(res)
        self.assertFalse(res.get("failed"))
        # Resulting route must NOT starve U45.49!
        end = plane_fragility.find_starved_foreign_thermals_by_route(
            pcb, res["new_segments"], res["new_vias"], {2}, check_isolated_islands=True
        )
        self.assertEqual(end, [], f"Signal route still starved U45.49: {end}")


    def test_h1_writer_locked_tokens_and_strict_width_uuid_matching(self):
        """Codex H1: remove_segments_from_content honors bare `locked` and
        `(locked true)` and never deletes a wider or different-UUID segment
        via positional fallback."""
        import kicad_writer
        content = "\n".join([
            '(kicad_pcb',
            '  (segment (start 1.0 2.0) (end 5.0 2.0) (width 0.16) (layer "In1.Cu") (net 1) (locked true) (uuid "u-lk1"))',
            '  (segment (start 1.0 3.0) (end 5.0 3.0) (width 0.16) (layer "In1.Cu") (net 1) locked (uuid "u-lk2"))',
            '  (segment (start 1.0 4.0) (end 5.0 4.0) (width 0.40) (layer "In1.Cu") (net 1) (uuid "u-wide"))',
            '  (segment (start 1.0 5.0) (end 5.0 5.0) (width 0.16) (layer "In1.Cu") (net 1) (uuid "u-real"))',
            ')',
        ]) + "\n"
        targets = [
            Segment(1.0, 2.0, 5.0, 2.0, 0.16, "In1.Cu", 1),
            Segment(1.0, 3.0, 5.0, 3.0, 0.16, "In1.Cu", 1),
            Segment(1.0, 4.0, 5.0, 4.0, 0.16, "In1.Cu", 1),
            Segment(1.0, 5.0, 5.0, 5.0, 0.16, "In1.Cu", 1, uuid="u-other"),
        ]
        unmatched = []
        out, n_rm = kicad_writer.remove_segments_from_content(content, targets, unmatched_out=unmatched)
        self.assertEqual(n_rm, 0)
        self.assertEqual(len(unmatched), 4)
        for u in ("u-lk1", "u-lk2", "u-wide", "u-real"):
            self.assertIn(u, out)

    def test_h2_h3_m11_oracle_dedup_provenance_and_nonfinite(self):
        """Codex H2/H3/M11: _OracleSegDedup tracks emitted_seg_ids across reset()
        (so superseding an earlier oracle-emitted seg goes to strip_temp_only,
        not strip_existing) and safely ignores non-finite values."""
        import kicad_oracle
        pre = Segment(0.0, 0.0, 5.0, 0.0, 0.16, "In1.Cu", 1)
        emitted = []
        emitted_ids = set()
        pcb = PCBData(
            board_info=BoardInfo(layers={1: "In1.Cu"}, copper_layers=["In1.Cu"]),
            footprints={}, nets={1: Net(1, "GND")},
            segments=[pre], vias=[], zones=[], pads_by_net={},
        )
        dedup = kicad_oracle._OracleSegDedup(pcb.segments, emitted_seg_ids=emitted_ids)
        new_sexprs = []
        # Round 1: emit 0.25mm segment superseding pre-existing 0.16mm
        s1 = Segment(0.0, 0.0, 5.0, 0.0, 0.25, "In1.Cu", 1)
        self.assertTrue(dedup.try_emit(
            1, "In1.Cu", 0.0, 0.0, 5.0, 0.0, 0.25, "(seg 0.25)",
            new_sexprs, pcb_data=pcb, emitted_segments=emitted, seg_obj=s1,
        ))
        pcb.segments.append(s1)
        emitted.append(s1)
        self.assertEqual(len(dedup.strip_existing), 1)
        self.assertIs(dedup.strip_existing[0], pre)
        self.assertEqual(dedup.strip_temp_only, [])
        # Round 2: reset() then emit 0.40mm superseding s1 (oracle-emitted!)
        dedup.reset(pcb.segments)
        new_sexprs2 = []
        s2 = Segment(0.0, 0.0, 5.0, 0.0, 0.40, "In1.Cu", 1)
        self.assertTrue(dedup.try_emit(
            1, "In1.Cu", 0.0, 0.0, 5.0, 0.0, 0.40, "(seg 0.40)",
            new_sexprs2, pcb_data=pcb, emitted_segments=emitted, seg_obj=s2,
        ))
        pcb.segments.append(s2)
        emitted.append(s2)
        self.assertEqual(dedup.strip_existing, [])
        self.assertEqual(len(dedup.strip_temp_only), 1)
        self.assertIs(dedup.strip_temp_only[0], s1)
        self.assertEqual(emitted, [s2])
        # Codex M11: non-finite coordinate or width is rejected (never serialized)
        self.assertFalse(dedup.try_emit(
            1, "In1.Cu", float("nan"), 0.0, 1.0, 0.0, 0.2, "(seg nan)", new_sexprs2,
        ))
        self.assertFalse(dedup.try_emit(
            1, "In1.Cu", 0.0, 0.0, 1.0, 0.0, float("nan"), "(seg wnan)", new_sexprs2,
        ))

    def test_m10_m11_repair_dedup_preserves_untouched_existing_and_bumps_epoch(self):
        """Codex M10/M11: _deduplicate_exact_segments does NOT collapse untouched
        pre-existing input duplicates and bumps _copper_epoch on mutation."""
        import repair_planes
        ex_dup1 = Segment(50.0, 50.0, 60.0, 50.0, 0.20, "In1.Cu", 1)
        ex_dup2 = Segment(50.0, 50.0, 60.0, 50.0, 0.20, "In1.Cu", 1)
        ex_narrow = Segment(0.0, 0.0, 10.0, 0.0, 0.16, "In1.Cu", 1)
        new_wide_obj = Segment(0.0, 0.0, 10.0, 0.0, 0.40, "In1.Cu", 1)
        pcb = PCBData(
            board_info=BoardInfo(layers={1: "In1.Cu"}, copper_layers=["In1.Cu"]),
            footprints={}, nets={1: Net(1, "GND")},
            segments=[ex_dup1, ex_dup2, ex_narrow, new_wide_obj],
            vias=[], zones=[], pads_by_net={},
        )
        ep0 = getattr(pcb, "_copper_epoch", 0)
        strip_out = []
        cands = [
            {"start": (0.0, 0.0), "end": (10.0, 0.0), "width": 0.40, "layer": "In1.Cu", "net_id": 1},
            {"start": (float("nan"), 0.0), "end": (1.0, 0.0), "width": 0.20, "layer": "In1.Cu", "net_id": 1},
        ]
        kept, dropped = repair_planes._deduplicate_exact_segments(
            cands, existing_segments=[ex_dup1, ex_dup2, ex_narrow],
            pcb_data=pcb, strip_existing_out=strip_out,
        )
        self.assertEqual(len(kept), 1)
        self.assertEqual(dropped, 1)
        self.assertEqual(strip_out, [ex_narrow])
        # Both untouched pre-existing duplicates survive in pcb.segments!
        self.assertIn(ex_dup1, pcb.segments)
        self.assertIn(ex_dup2, pcb.segments)
        self.assertNotIn(ex_narrow, pcb.segments)
        self.assertIn(new_wide_obj, pcb.segments)
        self.assertGreater(getattr(pcb, "_copper_epoch", 0), ep0)

    def test_h4_h5_m3_sub_min_thickness_and_board_cutout_and_permutation(self):
        """Codex H4/H5/M3: sub-min_thickness (0.16mm < 0.20mm) channel is blocked,
        board_cutouts severing a pour bridge is detected, and connected spoke
        count is permutation-invariant across tip orderings."""
        poly = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
        p = Pad("U1", "1", 10.0, 10.0, 0.0, 0.0, 1.4, 1.4, "circle",
                ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.8)
        tips = [(11.2, 11.2), (8.8, 11.2), (8.8, 8.8), (11.2, 8.8)]
        # H4: sealed box around (10,10) with a narrow 0.16mm slit (< 0.20mm min_thickness)
        # Segment width=0.20, clr=0.20 -> copper exclusion radius 0.30.
        # Two collinear wall segments separated by gap = 2*0.30 + 0.16 = 0.76mm -> open slit 0.16mm < 0.20mm!
        walls = [
            Segment(7.0, 13.0, 13.0, 13.0, 0.20, "In1.Cu", 2),
            Segment(7.0, 7.0, 13.0, 7.0, 0.20, "In1.Cu", 2),
            Segment(7.0, 7.0, 7.0, 13.0, 0.20, "In1.Cu", 2),
            Segment(13.0, 7.0, 13.0, 9.62, 0.20, "In1.Cu", 2),
            Segment(13.0, 10.38, 13.0, 13.0, 0.20, "In1.Cu", 2),
        ]
        c_sub = plane_fragility._pad_spokes_on_isolated_island(
            p, tips, poly, (), 0.25, 0.20, 0.20,
            walls, [], [], [], [], znet=1, return_connected_count=True,
        )
        self.assertEqual(c_sub, 0, f"0.16mm (<0.20mm min_thickness) slit must not pass: got {c_sub}")

        # H5: wide 1.0mm exit at x=13 plugged by a board cutout
        walls_open = walls[:3] + [
            Segment(13.0, 7.0, 13.0, 9.0, 0.20, "In1.Cu", 2),
            Segment(13.0, 11.0, 13.0, 13.0, 0.20, "In1.Cu", 2),
        ]
        c_open = plane_fragility._pad_spokes_on_isolated_island(
            p, tips, poly, (), 0.25, 0.20, 0.20,
            walls_open, [], [], [], [], znet=1, return_connected_count=True,
        )
        self.assertEqual(c_open, 4)
        # Permutation invariance (M3)
        c_rev = plane_fragility._pad_spokes_on_isolated_island(
            p, list(reversed(tips)), poly, (), 0.25, 0.20, 0.20,
            walls_open, [], [], [], [], znet=1, return_connected_count=True,
        )
        self.assertEqual(c_rev, c_open)
        cutout = [(12.6, 8.5), (13.4, 8.5), (13.4, 11.5), (12.6, 11.5)]
        c_cut = plane_fragility._pad_spokes_on_isolated_island(
            p, tips, poly, (), 0.25, 0.20, 0.20,
            walls_open, [], [], [], [], znet=1, return_connected_count=True,
            board_cutouts=[cutout],
        )
        self.assertEqual(c_cut, 0, f"Board cutout plugging exit must isolate pad: got {c_cut}")

    def test_m8_l2_clipped_offending_pts_own_net_filter_and_rungs(self):
        """Codex M8/L2: candidate own-net segments are ignored (L2), long foreign
        segments clip offending_pts into the local box (M8), and
        hard_block_thermal_pad_collars stamps all active via rungs (M8)."""
        z = Zone(1, "GND", "In1.Cu", [(0.0, 0.0), (50.0, 0.0), (50.0, 30.0), (0.0, 30.0)],
                 clearance=0.20, min_thickness=0.20)
        p_gnd = Pad("U1", "1", 10.0, 10.0, 0.0, 0.0, 1.4, 1.4, "circle",
                    ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.8)
        walls_open = [
            Segment(7.0, 13.0, 13.0, 13.0, 0.20, "In1.Cu", 2),
            Segment(7.0, 7.0, 13.0, 7.0, 0.20, "In1.Cu", 2),
            Segment(7.0, 7.0, 7.0, 13.0, 0.20, "In1.Cu", 2),
            Segment(13.0, 7.0, 13.0, 9.0, 0.20, "In1.Cu", 2),
            Segment(13.0, 11.0, 13.0, 13.0, 0.20, "In1.Cu", 2),
        ]
        pcb = PCBData(
            board_info=BoardInfo(layers={1: "In1.Cu"}, copper_layers=["In1.Cu"]),
            footprints={}, nets={1: Net(1, "GND"), 2: Net(2, "W"), 3: Net(3, "SIG")},
            segments=walls_open, vias=[], zones=[z], pads_by_net={1: [p_gnd]},
        )
        # L2: same-net (znet=1) segment must NOT be treated as foreign obstacle
        own_seg = Segment(13.0, 8.5, 13.0, 11.5, 0.30, "In1.Cu", 1)
        self.assertEqual(
            plane_fragility.find_starved_foreign_thermals_by_route(pcb, [own_seg], [], {99}),
            [],
        )
        # M8: long 35mm foreign segment cutting x=13 from y=8 to y=43 -> offending_pts MUST be near pad (not y=25.5!)
        long_seg = Segment(13.0, 8.0, 13.0, 43.0, 0.30, "In1.Cu", 3)
        end = plane_fragility.find_starved_foreign_thermals_by_route(pcb, [long_seg], [], {3})
        self.assertEqual(len(end), 1)
        self.assertTrue(end[0]["isolated_island"])
        self.assertTrue(any(abs(oy - 10.0) <= 5.0 for _ox, oy, _r in end[0]["offending_pts"]),
                        f"offending_pts not clipped near pad: {end[0]['offending_pts']}")

        # M8: hard_block_thermal_pad_collars stamps active higher via rungs
        class _FakeObs:
            def __init__(self):
                self.rung0 = 0
                self.rung_calls = {}
                self.cells = 0
            def add_blocked_vias_batch(self, arr):
                self.rung0 += len(arr)
            def rung_count(self):
                return 3
            def rung_is_active(self, r):
                return r == 2
            def add_blocked_vias_rung_batch(self, r, arr):
                self.rung_calls[r] = self.rung_calls.get(r, 0) + len(arr)
            def add_blocked_cells_batch(self, arr):
                self.cells += len(arr)

        fobs = _FakeObs()
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2, via_size=0.45, via_drill=0.25,
                              layers=["F.Cu", "In1.Cu", "B.Cu"])
        plane_fragility.hard_block_thermal_pad_collars(
            fobs, end, {"F.Cu": 0, "In1.Cu": 1, "B.Cu": 2},
            routing_config.GridCoord(0.1), cfg, 0.2,
        )
        self.assertGreater(fobs.rung0, 0)
        self.assertEqual(fobs.rung_calls.get(2, 0), fobs.rung0)
        self.assertNotIn(1, fobs.rung_calls)

    def test_m4_find_via_position_respects_failed_inpad_positions(self):
        """Codex M4: find_via_position skips rejected pad-center / in-pad sites
        present in failed_route_positions so plane_pad_tap retries move off them."""
        import route_planes
        from grid_router import GridObstacleMap
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2, via_size=0.45, via_drill=0.25,
                              layers=["F.Cu", "In1.Cu", "B.Cu"])
        coord = routing_config.GridCoord(0.1)
        obs = GridObstacleMap(3)
        pad = Pad("R1", "1", 5.0, 5.0, 0.0, 0.0, 1.0, 1.0, "rect", ["F.Cu"], 2, "P")
        pgx, pgy = coord.to_grid(5.0, 5.0)
        v0 = route_planes.find_via_position(pad, obs, coord, 3.0, config=cfg, pad_layer="F.Cu", net_id=2)
        self.assertEqual(v0, (5.0, 5.0))
        v1 = route_planes.find_via_position(
            pad, obs, coord, 3.0, config=cfg, pad_layer="F.Cu", net_id=2,
            failed_route_positions={(pgx, pgy)},
        )
        self.assertIsNotNone(v1)
        self.assertGreater(math.hypot(v1[0] - 5.0, v1[1] - 5.0), cfg.via_size * 1.5)

    def test_v2_codex_h1_trailing_space_locked_and_h3_cross_round_reparse(self):
        """Codex v2 H1/H3: `(locked yes )` with trailing space is honored,
        match_width=True prevents Rust fast path from deleting a wider block,
        and _OracleSegDedup survives cross-round reparse without resurrecting."""
        import kicad_writer, kicad_oracle
        content = "\n".join([
            '(kicad_pcb',
            '  (segment (start 1.0 2.0) (end 5.0 2.0) (width 0.20) (layer "In1.Cu") (net 1) (locked yes ))',
            '  (segment (start 1.0 2.0) (end 5.0 2.0) (width 0.20) (layer "In1.Cu") (net 1))',
            ')',
        ]) + "\n"
        out, n_rm = kicad_writer.remove_segments_from_content(
            content, [Segment(1.0, 2.0, 5.0, 2.0, 0.20, "In1.Cu", 1)], match_width=True
        )
        self.assertEqual(n_rm, 1)
        self.assertIn("(locked yes )", out)

        # H3: cross-round reparse (fresh Segment object in round 2!)
        emitted = []
        emitted_ids = set()
        emitted_counts = {}
        pcb1 = PCBData(
            board_info=BoardInfo(layers={1: "In1.Cu"}, copper_layers=["In1.Cu"]),
            footprints={}, nets={1: Net(1, "GND")},
            segments=[], vias=[], zones=[], pads_by_net={},
        )
        d1 = kicad_oracle._OracleSegDedup(pcb1.segments, emitted_seg_ids=emitted_ids, emitted_seg_counts=emitted_counts)
        s1 = Segment(0.0, 0.0, 5.0, 0.0, 0.20, "In1.Cu", 1)
        self.assertTrue(d1.try_emit(
            1, "In1.Cu", 0.0, 0.0, 5.0, 0.0, 0.20, "(s 0.20)", [],
            pcb_data=pcb1, emitted_segments=emitted, seg_obj=s1,
        ))
        pcb1.segments.append(s1)
        emitted.append(s1)
        # Simulate round-2 reparse -> brand-new Segment object with different id()
        reparsed_s1 = Segment(0.0, 0.0, 5.0, 0.0, 0.20, "In1.Cu", 1)
        pcb2 = PCBData(
            board_info=BoardInfo(layers={1: "In1.Cu"}, copper_layers=["In1.Cu"]),
            footprints={}, nets={1: Net(1, "GND")},
            segments=[reparsed_s1], vias=[], zones=[], pads_by_net={},
        )
        d2 = kicad_oracle._OracleSegDedup(pcb2.segments, emitted_seg_ids=emitted_ids, emitted_seg_counts=emitted_counts)
        s2 = Segment(0.0, 0.0, 5.0, 0.0, 0.40, "In1.Cu", 1)
        self.assertTrue(d2.try_emit(
            1, "In1.Cu", 0.0, 0.0, 5.0, 0.0, 0.40, "(s 0.40)", [],
            pcb_data=pcb2, emitted_segments=emitted, seg_obj=s2,
        ))
        pcb2.segments.append(s2)
        emitted.append(s2)
        self.assertEqual(d2.strip_existing, [])
        self.assertEqual(len(d2.strip_temp_only), 1)
        self.assertEqual([round(x.width, 2) for x in emitted], [0.40])

    def test_v2_codex_h4_018mm_channel_and_multi_board_outlines_and_empty_pours(self):
        """Codex v2 H4 / M-new-1 / H-new-1: 0.18mm channel (<0.20mm min_thickness)
        is blocked; secondary board in board_outlines is on-board; boards with
        zero pours do not crash find_starved_foreign_thermals_by_route."""
        poly = [(0.0, 0.0), (24.0, 0.0), (24.0, 24.0), (0.0, 24.0)]
        p = Pad("U1", "1", 10.0, 10.0, 0.0, 0.0, 1.6, 1.6, "circle",
                ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.8)
        tips = [(11.3, 11.3), (8.7, 11.3), (8.7, 8.7), (11.3, 8.7)]
        # H4: 0.18mm slit at x=14 (w=0.20, clr=0.20 -> exclusion r=0.30, centers 9.61 and 10.39 -> gap 0.18mm!)
        walls_018 = [
            Segment(6.0, 14.0, 14.0, 14.0, 0.20, "In1.Cu", 2),
            Segment(6.0, 6.0, 14.0, 6.0, 0.20, "In1.Cu", 2),
            Segment(6.0, 6.0, 6.0, 14.0, 0.20, "In1.Cu", 2),
            Segment(14.0, 6.0, 14.0, 9.61, 0.20, "In1.Cu", 2),
            Segment(14.0, 10.39, 14.0, 14.0, 0.20, "In1.Cu", 2),
            Segment(14.0, 9.61, 17.0, 9.61, 0.20, "In1.Cu", 2),
            Segment(14.0, 10.39, 17.0, 10.39, 0.20, "In1.Cu", 2),
        ]
        c_018 = plane_fragility._pad_spokes_on_isolated_island(
            p, tips, poly, (), 0.25, 0.20, 0.20,
            walls_018, [], [], [], [], znet=1, return_connected_count=True,
        )
        self.assertEqual(c_018, 0, f"0.18mm (<0.20mm min_thickness) channel must be blocked: got {c_018}")

        # M-new-1: two board outlines in board_outlines -> pads on secondary board stay clean
        out1 = [(0.0, 0.0), (20.0, 0.0), (20.0, 40.0), (0.0, 40.0)]
        out2 = [(22.0, 0.0), (40.0, 0.0), (40.0, 40.0), (22.0, 40.0)]
        z2 = Zone(1, "GND", "In1.Cu", [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
                  clearance=0.20, min_thickness=0.20)
        p2a = Pad("U2", "1", 30.0, 30.0, 0.0, 0.0, 1.4, 1.4, "circle",
                  ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.8)
        p2b = Pad("U2", "2", 35.0, 30.0, 0.0, 0.0, 1.4, 1.4, "circle",
                  ["*.Cu"], 1, "GND", pad_type="thru_hole", drill=0.8)
        bi = BoardInfo(layers={1: "In1.Cu"}, copper_layers=["In1.Cu"],
                       board_outline=out1, board_outlines=[out1, out2])
        pcb_m = PCBData(
            board_info=bi, footprints={}, nets={1: Net(1, "GND")},
            segments=[], vias=[], zones=[z2], pads_by_net={1: [p2a, p2b]},
        )
        self.assertEqual(plane_fragility.audit_starved_thermals(pcb_m), [])

        # H-new-1: empty pours board does not raise UnboundLocalError
        pcb_empty = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"]),
            footprints={}, nets={1: Net(1, "SIG")}, segments=[], vias=[], zones=[],
            pads_by_net={1: [p]},
        )
        self.assertEqual(
            plane_fragility.find_starved_foreign_thermals_by_route(
                pcb_empty, [Segment(0.0, 0.0, 5.0, 0.0, 0.2, "In1.Cu", 2)], [], {2}
            ),
            [],
        )

    def test_issue50_oracle_width_upgrade_receives_live_rung_obstacles(self):
        """GitHub #50: when a narrow via-rung route succeeds in oracle_reconnect,
        the winning rung_obstacles MUST remain non-None for the width-upgrade
        loop (and degenerate raw retry), and only be cleared afterward."""
        import inspect, kicad_oracle
        src = inspect.getsource(kicad_oracle.oracle_reconnect)
        # Verify rung_obstacles = None does NOT precede `if result:` break in the via-rung loop
        idx_rungs = src.index("for vs, vd in oracle_via_rungs(")
        idx_wid = src.index("# Width upgrade (join-style):", idx_rungs)
        rung_block = src[idx_rungs:idx_wid]
        idx_if_res = rung_block.index("if result:")
        idx_break = rung_block.index("break", idx_if_res)
        # Between route_plane_connection_wide(...) and `break`, rung_obstacles must NOT be cleared to None
        idx_call = rung_block.index("result, _iters = route_plane_connection_wide(")
        between = rung_block[idx_call:idx_break]
        self.assertNotIn("rung_obstacles = None", between)
        # Failed rungs still release rung_obstacles = None after `break`
        self.assertIn("rung_obstacles = None", rung_block[idx_break:])
        # And winning rung_obstacles is still released after degenerate retry
        idx_own = src.index("# Same-net drill guard (#282 class):", idx_wid)
        self.assertIn("rung_obstacles = None", src[idx_wid:idx_own])

        # Live behavioral witness: execute oracle_reconnect through a successful
        # narrow route AND into the width-upgrade loop where rung_obstacles is passed.
        import tempfile, unittest.mock as mock
        board_txt = "\n".join([
            '(kicad_pcb (version 20240108) (generator "pcbnew")',
            '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal))',
            '  (net 0 "") (net 1 "GND")',
            '  (gr_rect (start 0 0) (end 20 20) (layer "Edge.Cuts"))',
            '  (footprint "R" (layer "F.Cu") (at 4 10)',
            '    (pad "1" thru_hole circle (at 0 0) (size 1.4 1.4) (drill 0.8) (layers "*.Cu") (net 1 "GND")))',
            '  (footprint "R" (layer "F.Cu") (at 16 10)',
            '    (pad "1" thru_hole circle (at 0 0) (size 1.4 1.4) (drill 0.8) (layers "*.Cu") (net 1 "GND")))',
            ')',
        ]) + "\n"
        seen_obs = []
        import plane_region_connector as prc
        orig_rpcw = prc.route_plane_connection_wide

        def _spy_rpcw(*args, **kwargs):
            seen_obs.append(kwargs.get("base_obstacles"))
            return orig_rpcw(*args, **kwargs)

        calls = {"n": 0}
        def _fake_unconn(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] == 1:
                return [("GND", (4.0, 10.0, "F.Cu"), (16.0, 10.0, "F.Cu"))]
            return []

        cfg = GridRouteConfig(
            grid_step=0.2, track_width=0.16, clearance=0.2,
            via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
        )
        with tempfile.TemporaryDirectory() as td:
            bf = os.path.join(td, "b50.kicad_pcb")
            with open(bf, "w", encoding="utf-8") as f:
                f.write(board_txt)
            with mock.patch.object(kicad_oracle, "kicad_unconnected", side_effect=_fake_unconn), \
                 mock.patch.object(kicad_oracle, "find_kicad_cli", return_value="/usr/bin/true"), \
                 mock.patch.object(prc, "route_plane_connection_wide", side_effect=_spy_rpcw):
                res = kicad_oracle.oracle_reconnect(
                    bf, ["GND"], cfg, track_via_clearance=0.2, hole_to_hole_clearance=0.2,
                    max_rounds=2, max_iterations=5000, verbose=False,
                )
        self.assertGreaterEqual(len(seen_obs), 2, f"Expected narrow + width-upgrade calls, got {len(seen_obs)}")
        self.assertTrue(all(ob is not None for ob in seen_obs), f"None base_obstacles passed to width upgrade: {seen_obs}")
        self.assertGreater(len(res.get("new_segments") or ()), 0)
        self.assertAlmostEqual(max(s.width for s in res["new_segments"]), 0.8, places=2)

if __name__ == "__main__":
    unittest.main()

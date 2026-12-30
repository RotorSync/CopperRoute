"""Wave 64 regression tests for GitHub issues #44, #43, #41, and #40."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROUTER = os.path.join(ROOT, "py_router")
if PY_ROUTER not in sys.path:
    sys.path.insert(0, PY_ROUTER)

import plane_fragility as pf
from check_weird import stacked_copper_over_model
from kicad_parser import BoardInfo, Footprint, Net, Pad, PCBData, Segment, Via, Zone
from plane_fragility import (
    audit_starved_thermals,
    get_thermal_via_collar_index,
    thermal_geom_frozen,
    thermal_spoke_via_site_clear,
)
from plane_pad_tap import make_local_window
from route import _dedup_route_segments


def _pad(ref="U1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8,
         shape="circle", pad_type="thru_hole", local_clearance=0.0):
    return Pad(
        component_ref=ref, pad_number=num,
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, layers=["*.Cu"], net_id=net_id,
        net_name="", drill=drill, pad_type=pad_type, shape=shape,
        local_clearance=local_clearance,
    )


def _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20,
          t_gap=0.50, t_bw=0.50, poly=None, holes=None):
    return Zone(
        net_id=net_id, net_name=net_name, layer=layer,
        polygon=poly or [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
        clearance=clr, min_thickness=mth, connect_pads="thermal",
        thermal_gap=t_gap, thermal_bridge_width=t_bw,
        holes=holes or [],
    )


def _seg(x0, y0, x1, y1, w=0.20, layer="In1.Cu", net_id=2):
    return Segment(start_x=x0, start_y=y0, end_x=x1, end_y=y1,
                   width=w, layer=layer, net_id=net_id)


def _make_pcb(zones, pads_by_net, segments=(), vias=(), nets=None,
              board_outline=None, keepouts=None):
    outline = board_outline or [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)]
    bi = BoardInfo(
        layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 40.0),
        board_outline=outline,
        board_outlines=[outline],
        keepouts=list(keepouts or ()),
    )
    return PCBData(
        board_info=bi,
        nets=nets or {1: Net(1, "GND"), 2: Net(2, "SIG")},
        footprints={},
        pads_by_net=pads_by_net,
        segments=list(segments),
        vias=list(vias),
        zones=list(zones),
        source_path="",
    )


class TestWave64Issue44ThermalSigCache(unittest.TestCase):
    def test_prefetch_collar_index_and_frozen_scope_avoid_rebuilding_sig(self):
        """#44: Pre-fetched collar index and thermal_geom_frozen eliminate per-site
        _thermal_geom_sig rebuilds while still invalidating on container edits."""
        p_gnd = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0)
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb = _make_pcb([z], {1: [p_gnd]})

        orig_sig = pf._thermal_geom_sig
        calls = [0]

        def _counting_sig(board):
            calls[0] += 1
            return orig_sig(board)

        with patch.object(pf, "_thermal_geom_sig", side_effect=_counting_sig):
            # 1) Pre-fetched collar index: 500 via-site checks -> 1 sig build total
            idx = get_thermal_via_collar_index(pcb)
            self.assertEqual(calls[0], 1)
            for k in range(500):
                ok = thermal_spoke_via_site_clear(
                    pcb, 20.0 + k * 0.01, 20.0, 0.45, exclude_net_id=2, _collar_index=idx
                )
                self.assertTrue(ok)
            self.assertFalse(
                thermal_spoke_via_site_clear(
                    pcb, 10.5, 10.5, 0.45, exclude_net_id=2, _collar_index=idx
                )
            )
            self.assertEqual(calls[0], 1)

            # 2) Nested thermal_geom_frozen: repeated collar lookups & copper_trust_gen
            #    bumps do NOT rebuild _thermal_geom_sig!
            calls[0] = 0
            with thermal_geom_frozen(pcb):
                with thermal_geom_frozen(pcb):
                    for k in range(200):
                        pcb._copper_trust_gen = k
                        self.assertTrue(
                            thermal_spoke_via_site_clear(pcb, 25.0, 25.0, 0.45, exclude_net_id=2)
                        )
                        self.assertFalse(
                            thermal_spoke_via_site_clear(pcb, 10.5, 10.5, 0.45, exclude_net_id=2)
                        )
                self.assertEqual(calls[0], 1)

                # Mutating zones container inside frozen scope immediately invalidates fast key
                pcb.zones = []
                self.assertTrue(
                    thermal_spoke_via_site_clear(pcb, 10.5, 10.5, 0.45, exclude_net_id=2)
                )
                self.assertEqual(calls[0], 2)

            self.assertNotIn("_thermal_geom_frozen", pcb.__dict__)

    def test_make_local_window_drops_thermal_geom_frozen(self):
        """#44: Shallow local window copies must never inherit parent's freeze token."""
        p_gnd = _pad(ref="J1", num="1", net_id=1, x=10.0, y=10.0)
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb = _make_pcb([z], {1: [p_gnd]})
        with thermal_geom_frozen(pcb):
            self.assertIn("_thermal_geom_frozen", pcb.__dict__)
            loc = make_local_window(pcb, 10.0, 10.0, 4.0)
            self.assertNotIn("_thermal_geom_frozen", loc.__dict__)


class TestWave64Issue43SegmentDedup(unittest.TestCase):
    def test_dedup_route_segments_eliminates_stacked_duplicates(self):
        """#43: Exact BUS_B_F (3x) and U11_CS (2x) duplicate patterns across
        surviving originals, swap segments, and multiple results are deduped."""
        s_orig_bus1 = _seg(41.350, 151.195, 41.400, 151.200, w=0.20, layer="In2.Cu", net_id=10)
        s_dup_bus1_a = _seg(41.350, 151.195, 41.400, 151.200, w=0.20, layer="In2.Cu", net_id=10)
        s_dup_bus1_rev = _seg(41.400, 151.200, 41.350, 151.195, w=0.20, layer="In2.Cu", net_id=10)

        s_bus2_a = _seg(41.400, 151.200, 43.800, 151.200, w=0.20, layer="In2.Cu", net_id=10)
        s_bus2_b = _seg(41.400, 151.200, 43.800, 151.200, w=0.20, layer="In2.Cu", net_id=10)
        s_bus2_c = _seg(43.800, 151.200, 41.400, 151.200, w=0.20, layer="In2.Cu", net_id=10)

        s_cs_narrow = _seg(92.400, 141.200, 93.000, 141.200, w=0.15, layer="In2.Cu", net_id=11)
        s_cs_wide = _seg(92.400, 141.200, 93.000, 141.200, w=0.25, layer="In2.Cu", net_id=11)

        # Distinct layer / distinct net segments at same coords must NEVER be dropped
        s_other_layer = _seg(41.400, 151.200, 43.800, 151.200, w=0.20, layer="F.Cu", net_id=10)
        s_other_net = _seg(41.400, 151.200, 43.800, 151.200, w=0.20, layer="In2.Cu", net_id=12)

        all_segs = [
            s_orig_bus1, s_dup_bus1_a, s_dup_bus1_rev,
            s_bus2_a, s_bus2_b, s_bus2_c,
            s_cs_narrow, s_cs_wide,
            s_other_layer, s_other_net,
        ]
        pcb = _make_pcb([], {}, segments=all_segs)
        orig_by_net = {10: [s_orig_bus1]}
        swap_segs = [s_dup_bus1_a]
        results = [
            {"new_segments": [s_dup_bus1_rev, s_bus2_a, s_bus2_b, s_cs_narrow, s_other_layer]},
            {"new_segments": [s_bus2_c, s_cs_wide, s_other_net]},
        ]

        out_swap, dropped = _dedup_route_segments(results, swap_segs, orig_by_net, set(), pcb)
        self.assertEqual(out_swap, [])
        self.assertEqual(len(dropped), 5)

        # Wider segment s_cs_wide must win over earlier narrower s_cs_narrow
        r0_segs = results[0]["new_segments"]
        r1_segs = results[1]["new_segments"]
        self.assertNotIn(s_cs_narrow, r0_segs)
        self.assertIn(s_cs_wide, r1_segs)
        self.assertIn(s_other_layer, r0_segs)
        self.assertIn(s_other_net, r1_segs)

        # Final write model has ZERO stacked-copper findings
        segs_by_net = {10: [s_orig_bus1]}
        for r in results:
            for s in r["new_segments"]:
                segs_by_net.setdefault(s.net_id, []).append(s)
        findings = stacked_copper_over_model(
            segs_by_net, {}, lambda nid: {10: "BUS_B_F", 11: "U11_CS", 12: "OTHER"}[nid]
        )
        self.assertEqual(findings, [])
        # pcb_data.segments synced to remove dropped duplicate objects
        self.assertEqual(len(pcb.segments), 5)


class TestWave64Issues40And41AuditParity(unittest.TestCase):
    def test_min_thickness_pour_landing_catches_sub_min_th_choke(self):
        """#41: Foreign track leaving only 0.12mm (< 0.20mm min_thickness) outside
        the thermal moat severs that spoke in KiCad 9 and must be flagged."""
        pad = _pad(ref="J_SRV12", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, shape="rect")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50)
        # Block +/-Y completely; block -X landing to 0.12mm (x=8.28 -> clr edge 8.58 vs moat 8.70)
        s_choke = _seg(8.28, 8.8, 8.28, 11.2, w=0.20, layer="In1.Cu", net_id=2)
        s_top = _seg(9.0, 11.0, 11.0, 11.0, w=0.30, layer="In1.Cu", net_id=2)
        s_bot = _seg(9.0, 9.0, 11.0, 9.0, w=0.30, layer="In1.Cu", net_id=2)
        pcb = _make_pcb([z], {1: [pad]}, segments=[s_choke, s_top, s_bot])
        res = audit_starved_thermals(pcb, hole_clearance=0.0)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["kind"], "starved_thermal")
        self.assertEqual(res[0]["spokes_clear"], 1)
        self.assertTrue(res[0]["kicad_drc_expected"])

    def test_netclass_clearance_and_keepout_starve_fh21_on_unrouted_board(self):
        """#41/#40: Unrouted board FH21.1 (+24V, In2.Cu) starved to 1 spoke by
        pairwise hv24 netclass clearance (0.45mm) + pour keepout must be flagged."""
        p_fh = _pad(ref="FH21", num="1", net_id=1, x=15.0, y=15.0, sx=1.8, sy=1.8, drill=1.0, shape="rect")
        # Neighbor foreign pad on +X and +Y at 1.95mm from center (1.05mm edge-to-edge -> clear at 0.20mm,
        # but blocked at hv24 netclass 0.45mm + 0.10mm landing = 0.55mm + t_gap 0.50 = 1.05mm!)
        p_f1 = _pad(ref="FH22", num="1", net_id=2, x=17.85, y=15.0, sx=1.6, sy=1.6, drill=0.8, shape="rect")
        p_f2 = _pad(ref="FH22", num="2", net_id=2, x=15.0, y=17.85, sx=1.6, sy=1.6, drill=0.8, shape="rect")
        # Pour keepout blocking -Y spoke
        ko = {
            "polygon": [(12.0, 12.0), (18.0, 12.0), (18.0, 13.8), (12.0, 13.8)],
            "layers": {"In2.Cu"},
            "copper_pour_allowed": False,
        }
        z = _zone(net_id=1, net_name="+24V", layer="In2.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50)
        pcb = _make_pcb(
            [z], {1: [p_fh], 2: [p_f1, p_f2]},
            nets={1: Net(1, "+24V"), 2: Net(2, "HV_OTHER")},
            keepouts=[ko],
        )
        # With default 0.20mm clearance, +X/+Y still pass (3 spokes clear)
        self.assertEqual(audit_starved_thermals(pcb, net_clearances={}, hole_clearance=0.0), [])
        # With hv24 0.50mm netclass clearance, +X, +Y, and -Y are all blocked -> 1/2 starved_thermal!
        res = audit_starved_thermals(pcb, net_clearances={1: 0.50}, hole_clearance=0.25)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["ref"], "FH21")
        self.assertEqual(res[0]["kind"], "starved_thermal")
        self.assertEqual(res[0]["spokes_clear"], 1)
        self.assertTrue(res[0]["kicad_drc_expected"])

    def test_global_isolated_island_larger_than_local_box_detected_via_fill_model(self):
        """#40/#41: A 14mm x 14mm isolated pour island (larger than the ±6.0mm
        local box) containing ONLY J_OLED.1 must still be flagged as isolated_island."""
        p_oled = _pad(ref="J_OLED", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8)
        p_main1 = _pad(ref="J_MAIN1", num="1", net_id=1, x=30.0, y=30.0, sx=1.6, sy=1.6, drill=0.8)
        p_main2 = _pad(ref="J_MAIN2", num="1", net_id=1, x=35.0, y=30.0, sx=1.6, sy=1.6, drill=0.8)
        # Wall of foreign In1.Cu tracks slicing a 18mm x 18mm corner island around J_OLED.1
        wall = [
            _seg(0.0, 18.0, 18.0, 18.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(18.0, 0.0, 18.0, 18.0, w=0.30, layer="In1.Cu", net_id=2),
        ]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50)
        pcb = _make_pcb([z], {1: [p_oled, p_main1, p_main2]}, segments=wall)
        res = audit_starved_thermals(pcb, hole_clearance=0.25)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["ref"], "J_OLED")
        self.assertEqual(res[0]["kind"], "isolated_island")
        # Wave 80 (real KiCad 10 DRC verified): unconnected isolated island emits unconnected_items, not starved_thermal
        self.assertFalse(res[0]["kicad_drc_expected"])
        # Adding an F.Cu stub/track to an SMD/via causes KiCad to fire starved_thermal (kicad_drc_expected=True)
        pcb_stub = _make_pcb([z], {1: [p_oled, p_main1, p_main2]}, segments=wall + [_seg(10.0, 10.0, 14.0, 10.0, w=0.25, layer="F.Cu", net_id=1)])
        res_stub = audit_starved_thermals(pcb_stub, hole_clearance=0.25)
        self.assertEqual(len(res_stub), 1)
        self.assertEqual(res_stub[0]["kind"], "isolated_island")
        self.assertTrue(res_stub[0]["kicad_drc_expected"])

    def test_mixed_spokes_one_main_three_trapped_pocket_flagged_starved(self):
        """#41: When 1 spoke connects to the main pour and the remaining spokes
        land in a closed isolated pocket, effective spokes = 1 < 2 -> starved_thermal."""
        pad = _pad(ref="J_MIX", num="1", net_id=1, x=20.0, y=20.0, sx=1.6, sy=1.6, shape="rect")
        p_anchor = _pad(ref="J_REF", num="1", net_id=1, x=34.0, y=20.0, sx=1.6, sy=1.6)
        # Enclose -X, +Y, -Y into a closed left-hand U-pocket sealed to the pad's moat,
        # leaving ONLY +X open to the main pour.
        u_pocket = [
            _seg(17.5, 17.5, 17.5, 22.5, w=0.25, layer="In1.Cu", net_id=2),  # left wall
            _seg(17.5, 22.5, 20.8, 22.5, w=0.25, layer="In1.Cu", net_id=2),  # top wall
            _seg(17.5, 17.5, 20.8, 17.5, w=0.25, layer="In1.Cu", net_id=2),  # bottom wall
            # Pinch walls joining top/bottom walls down to the pad's moat on +X corners
            _seg(20.8, 22.5, 20.8, 21.0, w=0.25, layer="In1.Cu", net_id=2),
            _seg(20.8, 17.5, 20.8, 19.0, w=0.25, layer="In1.Cu", net_id=2),
        ]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50)
        pcb = _make_pcb([z], {1: [pad, p_anchor]}, segments=u_pocket)
        res = audit_starved_thermals(pcb, hole_clearance=0.0)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["ref"], "J_MIX")
        self.assertEqual(res[0]["kind"], "starved_thermal")
        self.assertEqual(res[0]["spokes_clear"], 1)



class TestWave64CodexWitnesses(unittest.TestCase):
    def test_h1_tap_pad_with_escalation_forwards_all_args(self):
        """H1: tap_pad_with_escalation must forward same_net_pad_clearance and all
        optional args without UnboundLocalError."""
        from plane_pad_tap import tap_pad_with_escalation
        from routing_config import GridRouteConfig
        p = _pad(ref="U1", num="1", net_id=1, x=10.0, y=10.0, sx=1.0, sy=1.0, drill=0.0, pad_type="smd")
        p.layers = ["F.Cu"]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb = _make_pcb([z], {1: [p]})
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.15,
            via_size=0.45, via_drill=0.25, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        res = tap_pad_with_escalation(
            p, "F.Cu", 1, pcb, cfg, max_search_radius=2.0, via_size=0.45, via_drill=0.25,
            same_net_pad_clearance=0.05, pending_pads=[], extra_vias=[], extra_segments=[],
            pour_trace_only=False, plane_tap=True,
        )
        self.assertIsNotNone(res)

    def test_h2_h3_h4_m3_l3_stale_width_locked_writer_6dec_multiplicity_and_nan(self):
        """H2/H3/H4/M3/L3: Preserve wider surviving original, never strip locked
        block for unlocked target, dedup at 6-decimal writer precision, trim [s, s]
        multiplicity in pcb_data.segments, and handle NaN/None safely."""
        from kicad_writer import remove_segments_from_content
        from route import compute_stale_input_segments

        # H2: wider surviving original (0.45mm) vs narrower emitted duplicate (0.15mm)
        s_orig_wide = _seg(10.0, 10.0, 20.0, 10.0, w=0.45, layer="In2.Cu", net_id=1)
        s_new_narrow = _seg(10.0, 10.0, 20.0, 10.0, w=0.15, layer="In2.Cu", net_id=1)
        stale = compute_stale_input_segments(
            {1: [s_orig_wide]}, {1}, [s_orig_wide], [s_new_narrow], final_ids={id(s_orig_wide)}
        )
        self.assertEqual(stale, [])

        # H3: writer removes unlocked 0.15mm segment, NOT locked 0.45mm segment at same coords
        content = (
            '(kicad_pcb\n'
            '  (segment (start 10.0 10.0) (end 20.0 10.0) (width 0.45) (layer "In2.Cu") (net 1) (locked) (uuid "u-lock"))\n'
            '  (segment (start 10.0 10.0) (end 20.0 10.0) (width 0.15) (layer "In2.Cu") (net 1) (uuid "u-free"))\n'
            ')\n'
        )
        target_unlocked = _seg(10.0, 10.0, 20.0, 10.0, w=0.15, layer="In2.Cu", net_id=1)
        target_unlocked.locked = False
        target_unlocked.uuid = "u-free"
        out_txt, cnt = remove_segments_from_content(content, [target_unlocked])
        self.assertEqual(cnt, 1)
        self.assertIn('(width 0.45)', out_txt)
        self.assertIn('(locked)', out_txt)
        self.assertNotIn('u-free', out_txt)

        # H4: 6-decimal writer precision: 1.0000498 and 1.0000502 both serialize to 1.000050 -> deduped;
        # 1.000000 and 1.000040 serialize distinctly -> BOTH kept!
        s_a = _seg(1.0000498, 2.0, 5.0, 2.0, w=0.20, layer="In2.Cu", net_id=1)
        s_b = _seg(1.0000502, 2.0, 5.0, 2.0, w=0.20, layer="In2.Cu", net_id=1)
        s_c = _seg(1.0000000, 3.0, 5.0, 3.0, w=0.20, layer="In2.Cu", net_id=1)
        s_d = _seg(1.0000400, 3.0, 5.0, 3.0, w=0.20, layer="In2.Cu", net_id=1)
        s_nan = _seg(float('nan'), 4.0, 5.0, 4.0, w=float('nan'), layer="In2.Cu", net_id=1)
        pcb = _make_pcb([], {}, segments=[s_a, s_b, s_c, s_d, s_nan])
        res = [{"new_segments": [s_a, s_b, s_c, s_d, s_nan]}]
        _, dropped = _dedup_route_segments(res, [], {}, set(), pcb)
        self.assertEqual(len(dropped), 1)
        self.assertIn(s_c, res[0]["new_segments"])
        self.assertIn(s_d, res[0]["new_segments"])

        # M3: duplicate object reference [s, s] in pcb_data.segments trimmed to 1
        s_same = _seg(7.0, 7.0, 9.0, 7.0, w=0.20, layer="In2.Cu", net_id=1)
        pcb_dup = _make_pcb([], {}, segments=[s_same, s_same])
        res_dup = [{"new_segments": [s_same]}]
        _, dropped_dup = _dedup_route_segments(res_dup, [], {1: [s_same]}, set(), pcb_dup)
        self.assertEqual(len(dropped_dup), 1)
        self.assertEqual(len(pcb_dup.segments), 1)

    def test_h5_candidate_guard_agrees_with_audit_under_netclass_clearance(self):
        """H5: find_starved_foreign_thermals_by_route must use the same resolved
        netclass clearances & landing extension as audit_starved_thermals."""
        from plane_fragility import find_starved_foreign_thermals_by_route
        pad = _pad(ref="P1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, shape="rect")
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50)
        s_top = _seg(8.0, 11.3, 12.0, 11.3, w=0.20, layer="In1.Cu", net_id=2)
        s_bot = _seg(8.0, 8.7, 12.0, 8.7, w=0.20, layer="In1.Cu", net_id=2)
        pcb = _make_pcb([z], {1: [pad]}, segments=[s_top, s_bot])
        pcb._plane_fill_net_clearances = {2: 0.50}
        cand = [_seg(8.0, 8.0, 8.0, 12.0, w=0.20, layer="In1.Cu", net_id=2)]
        # Baseline has 2 spokes (+X, -X); committing cand starves -X at 0.50mm netclass clr!
        self.assertEqual(audit_starved_thermals(pcb, hole_clearance=0.0), [])
        endangered = find_starved_foreign_thermals_by_route(pcb, cand, [], {2})
        self.assertEqual(len(endangered), 1)
        self.assertEqual(endangered[0]["after_spokes"], 1)

    def test_h6_overlapping_same_net_zones_are_order_independent(self):
        """H6: Narrow + full overlapping same-net zones yield identical verdicts
        regardless of zone list order."""
        pad = _pad(ref="P1", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, shape="rect")
        z_narrow = _zone(
            net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50,
            poly=[(8.8, 8.8), (14.0, 8.8), (14.0, 11.2), (8.8, 11.2)],
        )
        z_full = _zone(
            net_id=1, net_name="GND", layer="In1.Cu", clr=0.20, mth=0.20, t_gap=0.50, t_bw=0.50,
            poly=[(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
        )
        pcb_nf = _make_pcb([z_narrow, z_full], {1: [pad]})
        pcb_fn = _make_pcb([z_full, z_narrow], {1: [pad]})
        self.assertEqual(audit_starved_thermals(pcb_nf, hole_clearance=0.0), [])
        self.assertEqual(audit_starved_thermals(pcb_fn, hole_clearance=0.0), [])

    def test_h7_h8_m4_m5_m6_m7_m9_m10_l1_l5_codex_witnesses(self):
        """Witnesses for H7 (zone_connection='none' anchor), H8 (keepout hole),
        M4 (net name remap), M5 (translation invariance at x=8.20), M6 (narrow
        0.016mm transverse zone hole), M7 (12x12mm oversized pad), M9 (NPTH 0mm
        hole clearance), M10 (zone_connection cache invalidation), L1 (env=0 with
        prefetched index), and L5 (typing.get_type_hints)."""
        import typing
        from plane_fragility import _remap_net_clearances_by_name

        # L5: get_type_hints must not raise NameError for Sequence
        hints = typing.get_type_hints(pf._count_pad_clear_spokes)
        self.assertIn("pour_keepouts", hints)

        # H7: zone_connection='none' pad inside isolated pocket must NOT clear isolation
        p_iso = _pad(ref="J_ISO", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, drill=0.8)
        p_none = _pad(ref="J_NONE", num="1", net_id=1, x=13.0, y=10.0, sx=1.6, sy=1.6, drill=0.8)
        p_none.zone_connection = "none"
        p_main1 = _pad(ref="J_M1", num="1", net_id=1, x=30.0, y=30.0, sx=1.6, sy=1.6, drill=0.8)
        p_main2 = _pad(ref="J_M2", num="1", net_id=1, x=34.0, y=30.0, sx=1.6, sy=1.6, drill=0.8)
        wall = [
            _seg(0.0, 18.0, 18.0, 18.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(18.0, 0.0, 18.0, 18.0, w=0.30, layer="In1.Cu", net_id=2),
        ]
        z = _zone(net_id=1, net_name="GND", layer="In1.Cu")
        pcb_h7 = _make_pcb([z], {1: [p_iso, p_none, p_main1, p_main2]}, segments=wall)
        res_h7 = audit_starved_thermals(pcb_h7, hole_clearance=0.25)
        self.assertEqual([r["ref"] for r in res_h7], ["J_ISO"])
        self.assertEqual(res_h7[0]["kind"], "isolated_island")

        # H8: keepout with allowed interior hole must NOT starve pad inside the hole
        ko_hole = {
            "polygon": [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)],
            "holes": [[(2.0, 2.0), (38.0, 2.0), (38.0, 38.0), (2.0, 38.0)]],
            "layers": {"*.Cu"},
            "copper_pour_allowed": False,
        }
        p_in = _pad(ref="J_OK", num="1", net_id=1, x=15.0, y=15.0, sx=1.6, sy=1.6)
        pcb_h8 = _make_pcb([z], {1: [p_in]}, keepouts=[ko_hole])
        self.assertEqual(audit_starved_thermals(pcb_h8, hole_clearance=0.0), [])

        # M4: net-clearance ID remap by canonical net name
        src_pcb = SimpleNamespace(nets={1: Net(1, "HV"), 2: Net(2, "GND")})
        dst_pcb = SimpleNamespace(nets={1: Net(1, "GND"), 2: Net(2, "HV")})
        self.assertEqual(_remap_net_clearances_by_name(src_pcb, dst_pcb, {1: 0.50}), {2: 0.50})

        # M5: translation invariance at exact min_thickness boundary (dx = 1.80mm)
        verdicts = []
        for x0 in (10.0, 20.0, 30.0):
            pt = _pad(ref="PT", num="1", net_id=1, x=x0, y=15.0, sx=1.6, sy=1.6, shape="rect")
            st = _seg(x0 - 1.80, 13.0, x0 - 1.80, 17.0, w=0.20, layer="In1.Cu", net_id=2)
            s1 = _seg(x0 - 1.0, 16.0, x0 + 1.0, 16.0, w=0.30, layer="In1.Cu", net_id=2)
            s2 = _seg(x0 - 1.0, 14.0, x0 + 1.0, 14.0, w=0.30, layer="In1.Cu", net_id=2)
            zt = _zone(poly=[(0.0, 0.0), (50.0, 0.0), (50.0, 30.0), (0.0, 30.0)])
            pcbt = _make_pcb([zt], {1: [pt]}, segments=[st, s1, s2],
                             board_outline=[(0.0, 0.0), (50.0, 0.0), (50.0, 30.0), (0.0, 30.0)])
            verdicts.append(len(audit_starved_thermals(pcbt, hole_clearance=0.0)))
        self.assertEqual(len(set(verdicts)), 1)

        # M6: narrow 0.016mm transverse zone hole across +X spoke must sever it
        pm6 = _pad(ref="PM6", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, shape="rect")
        zm6 = _zone(
            holes=[[(11.002, 9.6), (11.018, 9.6), (11.018, 10.4), (11.002, 10.4)]],
        )
        # Also block +/-Y and -X? Just block +/-Y and check +X is severed -> 1 spoke left!
        sm6 = [
            _seg(9.0, 11.0, 11.0, 11.0, w=0.30, layer="In1.Cu", net_id=2),
            _seg(9.0, 9.0, 11.0, 9.0, w=0.30, layer="In1.Cu", net_id=2),
        ]
        pcbm6 = _make_pcb([zm6], {1: [pm6]}, segments=sm6)
        res_m6 = audit_starved_thermals(pcbm6, hole_clearance=0.0)
        self.assertEqual(len(res_m6), 1)
        self.assertEqual(res_m6[0]["spokes_clear"], 1)

        # M7: oversized 12x12mm pad in unobstructed board with another anchor -> NOT isolated
        p_big = _pad(ref="BIG", num="1", net_id=1, x=20.0, y=20.0, sx=12.0, sy=12.0, drill=1.0, shape="rect")
        p_ref = _pad(ref="REF", num="1", net_id=1, x=35.0, y=20.0, sx=1.6, sy=1.6, drill=0.8)
        pcb_big = _make_pcb([z], {1: [p_big, p_ref]})
        self.assertEqual(audit_starved_thermals(pcb_big, hole_clearance=0.0), [])

        # M9: unflashed NPTH with declared 0.0mm hole_clearance does not use 0.35mm zone clearance
        p_th = _pad(ref="TH", num="1", net_id=1, x=10.0, y=10.0, sx=1.6, sy=1.6, shape="rect")
        p_npth = _pad(ref="MH", num="1", net_id=0, x=11.75, y=10.0, sx=0.0, sy=0.0, drill=0.5, pad_type="np_thru_hole")
        z35 = _zone(clr=0.35, mth=0.20, t_gap=0.50, t_bw=0.50)
        pcb_m9 = _make_pcb(
            [z35], {1: [p_th], 0: [p_npth]},
            segments=[
                _seg(9.0, 11.2, 11.0, 11.2, w=0.30, layer="In1.Cu", net_id=2),
                _seg(9.0, 8.8, 11.0, 8.8, w=0.30, layer="In1.Cu", net_id=2),
            ],
        )
        # Distance from +X landing (11.40) to NPTH wall (11.50) is 0.10mm >= min_fiber_half (0.10) + 0.0 -> clear!
        self.assertEqual(audit_starved_thermals(pcb_m9, hole_clearance=0.0), [])

        # M10 + L1: pad.zone_connection flip invalidates collar cache; env=0 honored even with _collar_index
        p_m10 = _pad(ref="M10", num="1", net_id=1, x=10.0, y=10.0)
        pcb_m10 = _make_pcb([z], {1: [p_m10]})
        idx_m10 = get_thermal_via_collar_index(pcb_m10)
        self.assertFalse(thermal_spoke_via_site_clear(pcb_m10, 10.5, 10.5, 0.45, 2, _collar_index=idx_m10))
        with patch.dict(os.environ, {"KICAD_THERMAL_SPOKE_GUARD": "0"}):
            self.assertTrue(thermal_spoke_via_site_clear(pcb_m10, 10.5, 10.5, 0.45, 2, _collar_index=idx_m10))
        p_m10.zone_connection = "solid"
        self.assertTrue(thermal_spoke_via_site_clear(pcb_m10, 10.5, 10.5, 0.45, 2))


if __name__ == "__main__":
    unittest.main()

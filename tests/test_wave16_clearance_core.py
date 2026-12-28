"""Regression tests for Wave 16 Track 16B unified clearance_core.py."""
import os
import sys
import types
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import grid_router
from kicad_parser import Pad, Segment, Via, Net
from routing_config import GridRouteConfig, GridCoord


class TestWave16ClearanceCore(unittest.TestCase):
    def test_effective_pair_clearance_unifies_class_layer_moat_and_pad_override(self):
        from clearance_core import effective_pair_clearance

        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.16, clearance=0.10,
            via_size=0.45, via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "B.Cu"],
            net_clearances={1: 0.10, 2: 0.15, 3: 0.10},
            layer_clearances={"In1.Cu": 0.18},
        )
        pcb = types.SimpleNamespace(
            _pairwise_clearances=[{
                "rule": "HV_MOAT",
                "clearance": 2.0,
                "layers": frozenset({"F.Cu", "In1.Cu", "B.Cu"}),
                "group_a": frozenset({1}),
                "group_b": frozenset({3}),
            }],
        )
        # Cross-netclass max(0.10, 0.15) = 0.15 on F.Cu
        self.assertAlmostEqual(effective_pair_clearance(cfg, pcb, 1, 2, "F.Cu"), 0.15)
        # Per-layer rule replaces on In1.Cu (0.18)
        self.assertAlmostEqual(effective_pair_clearance(cfg, pcb, 1, 2, "In1.Cu"), 0.18)
        # Pairwise moat between 1 and 3 wins (2.0)
        self.assertAlmostEqual(effective_pair_clearance(cfg, pcb, 1, 3, "F.Cu"), 2.0)
        # Pad local_clearance override
        p_ov = Pad(local_x=0.0, local_y=0.0, global_x=0.0, global_y=0.0,
                   size_x=1.0, size_y=1.0, shape="rect", layers=["F.Cu"],
                   net_id=2, net_name="N2", component_ref="U1", pad_number="1",
                   local_clearance=0.35)
        self.assertAlmostEqual(effective_pair_clearance(cfg, pcb, 1, 2, "F.Cu", pad=p_ov), 0.35)

    def test_pcb_modification_exact_checker_enforces_pairwise_moat(self):
        from pcb_modification import _make_exact_segment_clearance_checker

        hv_seg = Segment(10.0, 10.0, 20.0, 10.0, 0.2, "F.Cu", 3)
        pcb = types.SimpleNamespace(
            segments=[hv_seg],
            vias=[],
            pads_by_net={},
            footprints={},
            zones=[],
            nets={1: Net(1, "LV1"), 3: Net(3, "HV1")},
            keepout_zones=[],
            board_info=types.SimpleNamespace(
                copper_layers=["F.Cu", "B.Cu"],
                keepouts=[],
                board_bounds=(0.0, 0.0, 40.0, 40.0),
            ),
            _pairwise_clearances=[{
                "rule": "HV_MOAT",
                "clearance": 2.5,
                "layers": frozenset({"F.Cu", "B.Cu"}),
                "group_a": frozenset({1}),
                "group_b": frozenset({3}),
            }],
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.15,
            via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
        )
        clears = _make_exact_segment_clearance_checker(pcb, 0.15, config=cfg)
        # 1.0mm away from HV segment -> clears normal 0.15mm, MUST FAIL 2.5mm moat!
        self.assertFalse(clears(10.0, 11.0, 20.0, 11.0, "F.Cu", 1, 0.2))
        # 3.0mm away -> gap = 3.0 - 0.1 - 0.1 = 2.8mm > 2.5mm -> MUST PASS!
        self.assertTrue(clears(10.0, 13.0, 20.0, 13.0, "F.Cu", 1, 0.2))

    def test_wide_route_clear_blocks_rule_area_keepout(self):
        from plane_region_connector import wide_route_clear

        ko = {
            "name": "KO_BAR",
            "layers": ["F.Cu"],
            "polygon": [(8.0, 8.0), (12.0, 8.0), (12.0, 12.0), (8.0, 12.0)],
            "holes": [],
            "tracks_allowed": False,
            "vias_allowed": False,
            "copper_pour_allowed": False,
        }
        pcb = types.SimpleNamespace(
            segments=[],
            vias=[],
            pads_by_net={},
            footprints={},
            zones=[],
            nets={1: Net(1, "GND")},
            keepout_zones=[],
            board_info=types.SimpleNamespace(
                copper_layers=["F.Cu", "B.Cu"],
                keepouts=[ko],
                board_bounds=(0.0, 0.0, 30.0, 30.0),
            ),
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.15,
            via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
        )
        # Segment passing straight through keepout on F.Cu must be rejected
        self.assertFalse(wide_route_clear([(5.0, 10.0, "F.Cu"), (15.0, 10.0, "F.Cu")], 0.4, pcb, 1, cfg))
        # Same segment on B.Cu (not in keepout layers) must pass
        self.assertTrue(wide_route_clear([(5.0, 10.0, "B.Cu"), (15.0, 10.0, "B.Cu")], 0.4, pcb, 1, cfg))

    def test_plane_obstacle_builder_and_tap_legal_enforce_npth_hole_clearance(self):
        from plane_obstacle_builder import _add_drill_hole_via_obstacles
        from plane_pad_tap import _tap_via_site_legal

        npth = Pad(
            local_x=0.0, local_y=0.0, global_x=10.0, global_y=10.0,
            size_x=1.0, size_y=1.0, shape="circle", pad_type="np_thru_hole",
            drill=1.0, layers=["*.Cu", "*.Mask"], net_id=0, net_name="",
            component_ref="H1", pad_number="",
        )
        pcb = types.SimpleNamespace(
            segments=[],
            vias=[],
            pads_by_net={0: [npth]},
            footprints={"H1": types.SimpleNamespace(reference="H1", pads=[npth])},
            zones=[],
            nets={1: Net(1, "GND")},
            keepout_zones=[],
            board_info=types.SimpleNamespace(
                copper_layers=["F.Cu", "B.Cu"],
                keepouts=[],
                board_bounds=(0.0, 0.0, 30.0, 30.0),
            ),
        )
        cfg = GridRouteConfig(
            grid_step=0.05, track_width=0.16, clearance=0.16,
            via_size=0.45, via_drill=0.25, hole_to_hole_clearance=0.20,
            hole_clearance=0.25, layers=["F.Cu", "B.Cu"],
        )
        # NPTH drill r=0.50, via r=0.225, hole_clr=0.25 -> min center dist = 0.975mm
        # (10.0, 10.90): dist=0.90mm -> satisfies h2h (0.50+0.125+0.20=0.825), VIOLATES copper-to-NPTH (0.975)!
        obs = grid_router.GridObstacleMap(2)
        _add_drill_hole_via_obstacles(obs, pcb, cfg, exclude_net_id=1)
        gx_bad, gy_bad = GridCoord(0.05).to_grid(10.0, 10.90)
        gx_ok, gy_ok = GridCoord(0.05).to_grid(10.0, 11.05)
        self.assertTrue(obs.is_via_blocked(gx_bad, gy_bad))
        self.assertFalse(obs.is_via_blocked(gx_ok, gy_ok))
        # _tap_via_site_legal must agree identically!
        self.assertFalse(_tap_via_site_legal((10.0, 10.90), 0.45, 0.25, 1, pcb, cfg, check_copper=True))
        self.assertTrue(_tap_via_site_legal((10.0, 11.05), 0.45, 0.25, 1, pcb, cfg, check_copper=True))



    def test_keepout_guidepath_fb_layer_and_keep_in_audit_regressions(self):
        from clearance_core import segment_violates_rule_area_keepouts
        from kicad_parser import GuidePath
        from plane_pad_tap import _tap_via_site_legal

        class _NetObj:
            def __init__(self, name):
                self.name = name

        # 1. GuidePath keepout_zones + keepout_enabled gate + clearance band
        gp = GuidePath(points=[(10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0)], layer="F.Cu")
        pcb = types.SimpleNamespace(
            nets={1: _NetObj("SIG1"), 2: _NetObj("ISO_A")},
            pads_by_net={},
            segments=[],
            vias=[],
            keepout_zones=[gp],
            rule_area_records=[],
            _net_keepouts=[],
            board_info=types.SimpleNamespace(board_bounds=(0.0, 0.0, 50.0, 50.0)),
        )
        cfg_off = GridRouteConfig(track_width=0.2, clearance=0.2, via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"])
        cfg_off.keepout_enabled = False
        # Disabled keepout_zones must NOT crash or veto
        self.assertFalse(segment_violates_rule_area_keepouts(pcb, cfg_off, 1, 9.8, 12.0, 12.0, 12.0, "F.Cu", 0.2))
        self.assertTrue(_tap_via_site_legal((12.0, 12.0), 0.5, 0.3, 1, pcb, cfg_off, check_copper=True))

        cfg_on = GridRouteConfig(track_width=0.2, clearance=0.2, via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"])
        cfg_on.keepout_enabled = True
        # Within clearance band (x=9.8 -> dist 0.2 < hw 0.1 + clr 0.2 = 0.3) must veto
        self.assertTrue(segment_violates_rule_area_keepouts(pcb, cfg_on, 1, 9.8, 10.5, 9.8, 13.5, "F.Cu", 0.2))
        # Outside clearance band (x=9.5 -> dist 0.5 > 0.3) must clear
        self.assertFalse(segment_violates_rule_area_keepouts(pcb, cfg_on, 1, 9.5, 10.5, 9.5, 13.5, "F.Cu", 0.2))
        # GuidePath via check must not raise TypeError and must veto inside GuidePath
        self.assertFalse(_tap_via_site_legal((12.0, 12.0), 0.5, 0.3, 1, pcb, cfg_on, check_copper=True))

        # 2. Composite F&B.Cu layer token on native rule area
        pcb2 = types.SimpleNamespace(
            nets={1: _NetObj("SIG1")},
            pads_by_net={},
            segments=[],
            vias=[],
            keepout_zones=[],
            board_info=types.SimpleNamespace(
                board_bounds=(0.0, 0.0, 50.0, 50.0),
                mask_keepouts=False,
                keepouts=[{
                    "layers": ["F&B.Cu"],
                    "tracks_allowed": False,
                    "vias_allowed": True,
                    "polygon": [(20.0, 20.0), (24.0, 20.0), (24.0, 24.0), (20.0, 24.0)],
                    "holes": [],
                }],
            ),
            _net_keepouts=[],
        )
        self.assertTrue(segment_violates_rule_area_keepouts(pcb2, cfg_off, 1, 19.0, 22.0, 25.0, 22.0, "F.Cu", 0.2))
        self.assertTrue(segment_violates_rule_area_keepouts(pcb2, cfg_off, 1, 19.0, 22.0, 25.0, 22.0, "B.Cu", 0.2))
        self.assertFalse(segment_violates_rule_area_keepouts(pcb2, cfg_off, 1, 19.0, 22.0, 25.0, 22.0, "In1.Cu", 0.2))

        # 3. Net-filtered keepout with tracks_allowed=True (via-only) must NOT veto tracks,
        #    and net-filtered keep_in with 6-arg signature + polygons must work without TypeError.
        pcb3 = types.SimpleNamespace(
            nets={1: _NetObj("SIG1"), 2: _NetObj("ISO_A")},
            pads_by_net={},
            segments=[],
            vias=[],
            keepout_zones=[],
            board_info=types.SimpleNamespace(board_bounds=(0.0, 0.0, 50.0, 50.0)),
            rule_area_records=[],
            _net_keepouts=[
                {
                    "nets": {"SIG1"},
                    "layers": ["F.Cu"],
                    "tracks_allowed": True,
                    "vias_allowed": False,
                    "keep_in": False,
                    "polygon": [(30.0, 30.0), (34.0, 30.0), (34.0, 34.0), (30.0, 34.0)],
                    "holes": [],
                },
                {
                    "nets": {"ISO_A"},
                    "layers": ["F.Cu"],
                    "tracks_allowed": False,
                    "vias_allowed": False,
                    "keep_in": True,
                    "polygons": [([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)], [])],
                    "polygon": [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)],
                    "holes": [],
                },
            ],
        )
        self.assertFalse(segment_violates_rule_area_keepouts(pcb3, cfg_off, 1, 29.0, 32.0, 35.0, 32.0, "F.Cu", 0.2))
        self.assertFalse(segment_violates_rule_area_keepouts(pcb3, cfg_off, 2, 2.0, 2.0, 8.0, 8.0, "F.Cu", 0.2))
        self.assertTrue(segment_violates_rule_area_keepouts(pcb3, cfg_off, 2, 2.0, 2.0, 15.0, 2.0, "F.Cu", 0.2))

    def test_plane_obstacle_builder_npth_when_h2h_zero_and_local_clearance(self):
        from plane_obstacle_builder import _add_drill_hole_via_obstacles
        from obstacle_map import GridObstacleMap
        from routing_config import GridCoord

        npth = Pad(
            component_ref="H1", pad_number="", local_x=0.0, local_y=0.0,
            global_x=10.0, global_y=10.0, size_x=1.0, size_y=1.0,
            shape="circle", drill=1.0, layers=["*.Cu"], net_id=0, net_name="",
            pad_type="np_thru_hole", local_clearance=0.45,
        )
        pcb = types.SimpleNamespace(
            vias=[],
            pads_by_net={0: [npth]},
            design_rules=types.SimpleNamespace(min_hole_clearance=0.0),
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.2,
            via_size=0.5, via_drill=0.3, hole_to_hole_clearance=0.0,
            layers=["F.Cu", "B.Cu"],
        )
        obs = GridObstacleMap(num_layers=2)
        _add_drill_hole_via_obstacles(obs, pcb, cfg, exclude_net_id=1)
        coord = GridCoord(0.1)
        # Distance 1.1mm < drill_r 0.5 + via_r 0.25 + local_clr 0.45 = 1.20mm => blocked!
        gx, gy = coord.to_grid(11.1, 10.0)
        self.assertTrue(obs.is_via_blocked(gx, gy))



    def test_try_tap_pad_cushion_does_not_inflate_stale_whole_board_net_clearance_floor(self):
        """Regression (wiggleport + coldfire_4L): fine-tap clearance descent lowers
        config.clearance while keeping net_clearance_floor at 0.20mm. Cushioning
        must clamp net_clearance_floor to max(net_clearance_floor, clearance + _cush)
        so it is neither inflated to 0.225mm (blocking wiggleport U2.30) nor dropped
        below 0.20mm (triggering premature VIPs on coldfire_4L)."""
        import plane_pad_tap
        tap_pad = Pad(
            component_ref="U2", pad_number="30", local_x=0.0, local_y=0.0,
            global_x=9.0, global_y=10.0, size_x=0.4, size_y=0.25,
            shape="rect", drill=0.0, layers=["F.Cu"], net_id=1, net_name="SIG_A",
        )
        # Foreign Default-class tracks (net 3) at y=10.37 and y=9.63 (w=0.20, hw=0.10):
        # Gap to y=10.0 is 0.37mm. With w=0.12 (hw=0.06):
        # - At floor=0.20: need 0.10 + 0.06 + 0.20 = 0.36 <= 0.37 (OPEN!)
        # - At inflated floor=0.225: need 0.10 + 0.06 + 0.225 = 0.385 > 0.37 (BLOCKED!)
        segs = [
            Segment(8.0, 10.0, 9.7, 10.0, 2.0, "B.Cu", 3),
            Segment(8.2, 8.8, 8.2, 11.2, 0.2, "F.Cu", 3),
            Segment(8.2, 11.0, 10.2, 11.0, 0.2, "F.Cu", 3),
            Segment(8.2, 9.0, 10.2, 9.0, 0.2, "F.Cu", 3),
            Segment(9.8, 10.37, 10.2, 10.37, 0.20, "F.Cu", 3),
            Segment(9.8, 9.63, 10.2, 9.63, 0.20, "F.Cu", 3),
        ]
        pcb = types.SimpleNamespace(
            nets={1: types.SimpleNamespace(name="SIG_A"), 3: types.SimpleNamespace(name="SIG_B"), 99: types.SimpleNamespace(name="GUIDE_W")},
            pads_by_net={1: [tap_pad]},
            segments=segs,
            vias=[],
            zones=[],
            keepout_zones=[],
            rule_area_records=[],
            _net_keepouts=[],
            footprints={},
            board_info=types.SimpleNamespace(
                board_bounds=(0.0, 0.0, 20.0, 20.0),
                copper_layers=["F.Cu", "B.Cu"],
                board_outline=[],
                board_cutouts=[],
                mask_keepouts=False,
                keepouts=[],
            ),
            design_rules=types.SimpleNamespace(min_hole_clearance=0.0),
        )
        cfg = GridRouteConfig(
            grid_step=0.05, track_width=0.12, clearance=0.12,
            via_size=0.45, via_drill=0.25, hole_to_hole_clearance=0.2,
            layers=["F.Cu", "B.Cu"],
            net_clearances={99: 0.20},
            net_clearance_floor=0.20,
        )
        res = plane_pad_tap.try_tap_pad(
            tap_pad, "F.Cu", 1, pcb, cfg,
            max_search_radius=3.0, via_size=0.45, via_drill=0.25,
            routing_clearance_cushion=True,
        )
        self.assertTrue(res.success, "Must not inflate net_clearance_floor=0.20 to 0.225 during fine descent")

        # Tighter corridor (0.31mm < 0.36mm needed for 0.20 floor, > 0.305mm if dropped to 0.145)
        # must stay BLOCKED so coldfire_4L does not drop premature VIPs at floor < 0.20.
        pcb_tight = types.SimpleNamespace(**{**pcb.__dict__, "segments": [
            Segment(8.0, 10.0, 9.7, 10.0, 2.0, "B.Cu", 3),
            Segment(8.2, 8.8, 8.2, 11.2, 0.2, "F.Cu", 3),
            Segment(8.2, 11.0, 10.2, 11.0, 0.2, "F.Cu", 3),
            Segment(8.2, 9.0, 10.2, 9.0, 0.2, "F.Cu", 3),
            Segment(9.8, 10.31, 10.2, 10.31, 0.20, "F.Cu", 3),
            Segment(9.8, 9.69, 10.2, 9.69, 0.20, "F.Cu", 3),
        ]})
        res_tight = plane_pad_tap.try_tap_pad(
            tap_pad, "F.Cu", 1, pcb_tight, cfg,
            max_search_radius=3.0, via_size=0.45, via_drill=0.25,
            routing_clearance_cushion=True,
        )
        self.assertFalse(res_tight.success, "Must not drop net_clearance_floor below 0.20")


if __name__ == "__main__":
    unittest.main()

"""Wave 55 regression & parity tests covering all 8 Codex audit witnesses:
1. GridObstacleMap.layer0_can_reach_any: sealed/open/diagonal/multilayer/2^19/budget=1
2. find_via_position: direct parity, pre-existing source_target_cells cleanup, caller router status
3. tap_pad_with_escalation monotone fail-fast:
   - short-circuits sealed pads (1 probe call at tightest clearance, exact attempted list)
   - picks loosest working rung on open pad + tightest-only rung on narrow gap
   - Codex HIGH #1: same-net PTH with local_clearance > 0 does NOT falsely fail-fast
   - Codex HIGH #2: pairwise clearance rule + foreign zone does NOT falsely fail-fast
   - Codex HIGH #3: speculative probe does NOT contaminate _tap_map_cache after net_keepouts.attach()
   - Codex MEDIUM #5: speculative success does NOT double-count fab_tiers narrowing ledger
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "rust_router"))

import grid_router
import fab_tiers
import net_keepouts
import pairwise_clearances
import plane_pad_tap as ppt
import route_planes
from kicad_parser import PCBData, BoardInfo, Footprint, Pad, Segment, Net, Zone
from routing_config import GridRouteConfig, GridCoord


def _make_board(pad, extra_pads=None, segs=None, zones=None, nets=None):
    bi = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 20.0, 20.0),
    )
    fp_pads = [pad] + list(extra_pads or [])
    fp = Footprint(reference="U1", footprint_name="FP", x=10.0, y=10.0, rotation=0.0, layer="F.Cu", pads=fp_pads)
    pbn = {}
    for p in fp_pads:
        pbn.setdefault(p.net_id, []).append(p)
    pcb = PCBData(
        board_info=bi,
        nets=nets or {1: Net(1, "NET1"), 2: Net(2, "NET2")},
        footprints={"U1": fp},
        vias=[],
        segments=list(segs or []),
        pads_by_net=pbn,
    )
    if zones:
        pcb.zones = list(zones)
    return pcb


class TestWave55TapReachabilityAndMonotone(unittest.TestCase):
    def test_layer0_can_reach_any_exact_and_conservative_guards(self):
        m = grid_router.GridObstacleMap(1)
        for d in range(-3, 4):
            m.add_blocked_cell(20 + d, 17, 0)
            m.add_blocked_cell(20 + d, 23, 0)
            m.add_blocked_cell(17, 20 + d, 0)
            m.add_blocked_cell(23, 20 + d, 0)
        self.assertFalse(m.layer0_can_reach_any(20, 20, [(30, 20, 0), (20, 30, 0)], 512))
        self.assertTrue(m.layer0_can_reach_any(20, 20, [(22, 22, 0)], 512))
        self.assertFalse(m.layer0_can_reach_any(20, 20, [(22, 22, 1)], 512))
        # Codex LOW #7: coordinate >= 2^19 stays conservative True
        self.assertTrue(m.layer0_can_reach_any(20, 20, [(1 << 20, 20, 0)], 512))
        # Codex LOW #8: budget=1 counts start cell -> conservative True
        self.assertTrue(m.layer0_can_reach_any(20, 20, [(30, 20, 0)], 1))
        self.assertTrue(m.layer0_can_reach_any(20, 20, [(30, 20, 0)], 0))
        self.assertFalse(m.layer0_can_reach_any(20, 20, [], 512))

        # Codex MEDIUM #4: multilayer map stays conservative True even if layer 0 is sealed
        m2l = grid_router.GridObstacleMap(2)
        for d in range(-2, 3):
            m2l.add_blocked_cell(20 + d, 18, 0)
            m2l.add_blocked_cell(20 + d, 22, 0)
            m2l.add_blocked_cell(18, 20 + d, 0)
            m2l.add_blocked_cell(22, 20 + d, 0)
        self.assertTrue(m2l.layer0_can_reach_any(20, 20, [(30, 20, 0)], 512))

        # Open one diagonal corner -> reachable
        m_diag = grid_router.GridObstacleMap(1)
        for d in range(-3, 4):
            for gx, gy in ((20 + d, 17), (20 + d, 23), (17, 20 + d), (23, 20 + d)):
                if (gx, gy) != (23, 23):
                    m_diag.add_blocked_cell(gx, gy, 0)
        self.assertTrue(m_diag.layer0_can_reach_any(20, 20, [(30, 30, 0)], 512))

    def test_find_via_position_cleanup_and_multilayer_parity(self):
        # Codex MEDIUM #6: BFS early exit must still clear pre-existing source_target_cells
        pad = Pad(
            component_ref="U1", pad_number="1",
            global_x=2.0, global_y=2.0, local_x=0.0, local_y=0.0,
            size_x=0.2, size_y=0.2, shape="rect",
            layers=["F.Cu"], net_id=1, net_name="NET1", pad_type="smd",
        )
        coord = GridCoord(0.1)
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.15, via_size=0.4, via_drill=0.2, layers=["F.Cu"])
        via_obs = grid_router.GridObstacleMap(1)
        # Block in-pad cells so find_via_position searches outward
        for gx in range(18, 23):
            for gy in range(18, 23):
                via_obs.add_blocked_via(gx, gy)
        # Seal (20, 20) on routing map layer 0
        ro = grid_router.GridObstacleMap(1)
        for d in range(-2, 3):
            ro.add_blocked_cell(20 + d, 18, 0)
            ro.add_blocked_cell(20 + d, 22, 0)
            ro.add_blocked_cell(18, 20 + d, 0)
            ro.add_blocked_cell(22, 20 + d, 0)
        # Pre-existing source_target_cell exemption on unrelated blocked cell (5, 5)
        ro.add_blocked_cell(5, 5, 0)
        ro.add_source_target_cell(5, 5, 0)
        self.assertFalse(ro.is_blocked(5, 5, 0))
        res = route_planes.find_via_position(
            pad, via_obs, coord, max_search_radius=0.8,
            routing_obstacles=ro, config=cfg, pad_layer="F.Cu", net_id=1,
        )
        self.assertIsNone(res)
        # Must have cleared pre-existing exemption just like the A* loop does!
        self.assertTrue(ro.is_blocked(5, 5, 0))

        # Codex MEDIUM #4: 2-layer routing_obstacles with sealed layer-0 ring still finds route via layer 1
        cfg2 = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.15, via_size=0.4, via_drill=0.2, via_cost=5, layers=["F.Cu", "B.Cu"])
        ro2 = grid_router.GridObstacleMap(2)
        for d in range(-2, 3):
            ro2.add_blocked_cell(20 + d, 18, 0)
            ro2.add_blocked_cell(20 + d, 22, 0)
            ro2.add_blocked_cell(18, 20 + d, 0)
            ro2.add_blocked_cell(22, 20 + d, 0)
        res2 = route_planes.find_via_position(
            pad, via_obs, coord, max_search_radius=0.8,
            routing_obstacles=ro2, config=cfg2, pad_layer="F.Cu", net_id=1,
        )
        self.assertIsNotNone(res2)

    def test_monotone_fail_fast_sealed_and_open_and_narrowing_ledger(self):
        pad = Pad(
            component_ref="U1", pad_number="1",
            global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="rect",
            layers=["F.Cu"], net_id=1, net_name="NET1", pad_type="smd",
        )
        segs = []
        for off in (-0.35, 0.35):
            for ly in ("F.Cu", "B.Cu"):
                segs.append(Segment(start_x=8.5, start_y=10.0 + off, end_x=11.5, end_y=10.0 + off, width=0.25, layer=ly, net_id=2))
                segs.append(Segment(start_x=10.0 + off, start_y=8.5, end_x=10.0 + off, end_y=11.5, width=0.25, layer=ly, net_id=2))
        pcb_sealed = _make_board(pad, segs=segs)
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.25, clearance=0.25,
            via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"],
        )

        calls = []
        orig_try = ppt.try_tap_pad

        def counting_try(*a, **kw):
            calls.append(a[4].clearance)
            return orig_try(*a, **kw)

        ppt.try_tap_pad = counting_try
        try:
            attempted = []
            res = ppt.tap_pad_with_escalation(
                pad, "F.Cu", 1, pcb_sealed, cfg, max_search_radius=1.0,
                via_size=0.5, via_drill=0.3, try_default=False, fine_for_all=True,
                disable_reuse=True, _attempted_configs_out=attempted,
            )
            self.assertFalse(res.success)
            self.assertTrue(res.via_blocked)
            expected_cfgs = list(ppt.fine_tap_configs(
                GridRouteConfig(grid_step=0.1, track_width=0.25, clearance=0.25, via_size=0.4, via_drill=0.2, layers=["F.Cu", "B.Cu"]),
                pad, pcb_sealed,
            ))
            # Exactly 1 probe call at the tightest clearance
            self.assertEqual(len(calls), 1, f"expected 1 probe call, got {calls}")
            self.assertAlmostEqual(calls[0], expected_cfgs[-1].clearance, places=6)
            self.assertEqual([c.clearance for c in attempted], [c.clearance for c in expected_cfgs])

            # Codex MEDIUM #5: speculative success with power_net_widths must NOT double-count plane tap narrowing
            pad_ext = Pad(
                component_ref="U1", pad_number="1",
                global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
                size_x=0.2, size_y=0.2, shape="rect",
                layers=["F.Cu"], net_id=1, net_name="NET1", pad_type="smd",
            )
            pcb_open = _make_board(pad_ext)
            cfg_pw = GridRouteConfig(
                grid_step=0.1, track_width=0.25, clearance=0.25,
                via_size=0.25, via_drill=0.15, same_net_pad_clearance=0.05,
                power_net_widths={1: 0.6}, layers=["F.Cu", "B.Cu"],
            )
            fab_tiers.reset_ledger()
            res_ok = ppt.tap_pad_with_escalation(
                pad_ext, "F.Cu", 1, pcb_open, cfg_pw, max_search_radius=1.0,
                via_size=0.25, via_drill=0.15, same_net_pad_clearance=0.05,
                try_default=False, fine_for_all=True, disable_reuse=True,
            )
            self.assertTrue(res_ok.success)
            summ = fab_tiers.escalation_summary()
            plane_tap_rows = [r for r in summ["narrowed"] if r["site"] == "plane tap"]
            self.assertEqual(sum(r["count"] for r in plane_tap_rows), 1, f"double-counted narrowing: {plane_tap_rows}")
        finally:
            ppt.try_tap_pad = orig_try

    def test_codex_high_1_2_3_non_monotone_and_cache_isolation_witnesses(self):
        # Codex HIGH #1: same-net PTH with local_clearance=0.22 activates override annulus on tighter rungs
        pad = Pad(
            component_ref="U1", pad_number="1",
            global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
            size_x=0.2, size_y=0.2, shape="rect",
            layers=["F.Cu"], net_id=1, net_name="NET1", pad_type="smd",
        )
        pth = Pad(
            component_ref="U1", pad_number="2",
            global_x=9.55, global_y=10.0, local_x=-0.45, local_y=0.0,
            size_x=0.6, size_y=0.6, shape="circle",
            layers=["*.Cu"], net_id=1, net_name="NET1",
            pad_type="thru_hole", drill=0.4, local_clearance=0.22,
        )
        pcb1 = _make_board(pad, extra_pads=[pth])
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.25, clearance=0.25,
            via_size=0.25, via_drill=0.15, same_net_pad_clearance=0.05,
            layers=["F.Cu", "B.Cu"],
        )
        r1 = ppt.tap_pad_with_escalation(
            pad, "F.Cu", 1, pcb1, cfg, max_search_radius=1.0,
            via_size=0.25, via_drill=0.15, same_net_pad_clearance=0.05,
            try_default=False, fine_for_all=True, disable_reuse=True,
        )
        self.assertTrue(r1.success, "Codex HIGH #1 regression: override-hole PTH caused false fail-fast")

        # Codex HIGH #2: pairwise clearance rule + foreign B.Cu zone activates moat on tighter rungs
        fzone = Zone(
            net_id=2, net_name="NET2", layer="B.Cu",
            polygon=[(8.0, 8.0), (12.0, 8.0), (12.0, 12.0), (8.0, 12.0)],
        )
        pcb2 = _make_board(pad, zones=[fzone])
        pairwise_clearances.attach(pcb2, [{
            "name": "pw",
            "clearance": 0.20,
            "layers": frozenset(["F.Cu", "B.Cu"]),
            "group_a": frozenset([1]),
            "group_b": frozenset([2]),
        }])
        r2 = ppt.tap_pad_with_escalation(
            pad, "F.Cu", 1, pcb2, cfg, max_search_radius=1.0,
            via_size=0.25, via_drill=0.15, same_net_pad_clearance=0.05,
            try_default=False, fine_for_all=True, disable_reuse=True,
        )
        self.assertTrue(r2.success, "Codex HIGH #2 regression: pairwise clearance rule caused false fail-fast")

        # Codex HIGH #3: speculative probe must NOT poison _tap_map_cache after net_keepouts.attach()
        pad3 = Pad(
            component_ref="U1", pad_number="1",
            global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="rect",
            layers=["F.Cu"], net_id=1, net_name="NET1", pad_type="smd",
        )
        pcb3 = _make_board(pad3)
        pcb3.board_info.min_clearance_used = 0.127
        cfg3a = GridRouteConfig(
            grid_step=0.1, track_width=0.25, clearance=0.25,
            via_size=0.4, via_drill=0.2, layers=["F.Cu", "B.Cu"],
        )
        r3a = ppt.tap_pad_with_escalation(
            pad3, "F.Cu", 1, pcb3, cfg3a, max_search_radius=1.0,
            via_size=0.4, via_drill=0.2, try_default=False, fine_for_all=True,
            disable_reuse=True,
        )
        self.assertTrue(r3a.success)
        # Now attach a net-specific keepout covering the whole search window and retry
        net_keepouts.attach(pcb3, [{
            "name": "ko1",
            "rule": "ko1",
            "polygon": [(7.0, 7.0), (13.0, 7.0), (13.0, 13.0), (7.0, 13.0)],
            "holes": [],
            "layers": {"F.Cu", "B.Cu"},
            "tracks_allowed": False,
            "vias_allowed": False,
            "nets": {"NET1"},
        }])
        cfg3b = GridRouteConfig(
            grid_step=0.1, track_width=0.25, clearance=0.30,
            via_size=0.4, via_drill=0.2, layers=["F.Cu", "B.Cu"],
        )
        r3b = ppt.tap_pad_with_escalation(
            pad3, "F.Cu", 1, pcb3, cfg3b, max_search_radius=1.0,
            via_size=0.4, via_drill=0.2, try_default=False, fine_for_all=True,
            disable_reuse=True,
        )
        self.assertFalse(r3b.success, "Codex HIGH #3 regression: stale speculative cache bypassed net_keepout!")


if __name__ == "__main__":
    unittest.main()

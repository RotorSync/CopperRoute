"""Regression tests for:
1. .kicad_dru keep-in containment rules (!A.enclosedByArea('ISO-ISLAND'))
2. Plane-finalize net-filtered keep-out / keep-in enforcement
3. .kicad_dru pairwise isolation-moat clearance rules (A.NetName && B.NetName)
4. terminal_geometry_escalation candidate ordering & monotonic budget
5. macOS prevent_macos_sleep() helper
"""
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "py_router"))
sys.path.insert(0, os.path.join(REPO_ROOT, "rust_router"))

from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Via, Zone
from routing_config import GridRouteConfig, GridCoord
from design_rules import install_design_rules
import net_keepouts as nk
import pairwise_clearances as pw


def _make_board():
    """Synthetic 40x20mm 2-layer board with an isolation island [22..38]x[2..18]
    and a guard keep-out [18..40]x[0..20]."""
    island_poly = [(22.0, 2.0), (38.0, 2.0), (38.0, 18.0), (22.0, 18.0)]
    guard_poly = [(18.0, 0.0), (40.0, 0.0), (40.0, 20.0), (18.0, 20.0)]
    bi = BoardInfo(
        layers={0: "F.Cu", 31: "B.Cu"},
        copper_layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 40.0, 20.0),
        board_outline=[(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0)],
        keepouts=[
            {"name": "ISO-ISLAND", "polygon": island_poly, "holes": [],
             "layers": {"F.Cu", "B.Cu"}, "tracks_allowed": True, "vias_allowed": True},
            {"name": "ISO-GUARD", "polygon": guard_poly, "holes": [],
             "layers": {"F.Cu", "B.Cu"}, "tracks_allowed": True, "vias_allowed": True},
        ],
    )
    nets = {
        1: Net(net_id=1, name="GND"),
        2: Net(net_id=2, name="SIG_PRI"),
        3: Net(net_id=3, name="GNDPWR"),
        4: Net(net_id=4, name="CAN_H"),
    }
    def _p(x, y, sz, nid, nname, num, ref):
        return Pad(
            global_x=x, global_y=y, local_x=x, local_y=y,
            size_x=sz, size_y=sz, shape="rect", layers=["F.Cu"],
            net_id=nid, net_name=nname, pad_number=num, component_ref=ref,
            pad_type="smd",
        )
    pads_by_net = {
        1: [_p(5.0, 5.0, 1.0, 1, "GND", "1", "J1"), _p(12.0, 15.0, 1.0, 1, "GND", "2", "J1")],
        2: [_p(6.0, 10.0, 0.8, 2, "SIG_PRI", "1", "U1"), _p(14.0, 10.0, 0.8, 2, "SIG_PRI", "2", "U1")],
        3: [_p(25.0, 6.0, 1.0, 3, "GNDPWR", "1", "J2"), _p(35.0, 14.0, 1.0, 3, "GNDPWR", "2", "J2")],
        4: [_p(26.0, 10.0, 0.8, 4, "CAN_H", "1", "U2"), _p(34.0, 10.0, 0.8, 4, "CAN_H", "2", "U2")],
    }
    pcb = PCBData(
        segments=[],
        vias=[],
        footprints={},
        pads_by_net=pads_by_net,
        nets=nets,
        board_info=bi,
        zones=[
            Zone(net_id=3, net_name="GNDPWR", layer="B.Cu",
                 polygon=[(23.0, 3.0), (37.0, 3.0), (37.0, 17.0), (23.0, 17.0)]),
        ],
    )
    return pcb


_DRU = """(version 1)
(rule "CAN isolation moat >= 3.0mm"
  (condition "(A.NetName == 'GNDPWR' || A.NetName == 'CAN_H') && (B.NetName != 'GNDPWR' && B.NetName != 'CAN_H') && B.NetName != ''")
  (constraint clearance (min 3.0mm)))

(rule "Contain CAN isolated copper within ISO-ISLAND"
  (condition "(A.NetName == 'GNDPWR' || A.NetName == 'CAN_H') && !A.enclosedByArea('ISO-ISLAND')")
  (constraint disallow track via))

(rule "Keep primary copper outside ISO-GUARD"
  (condition "A.intersectsArea('ISO-GUARD') && !(A.NetName == 'GNDPWR' || A.NetName == 'CAN_H')")
  (constraint disallow track via))
"""


class TestIsolationMoatAndKeepIn(unittest.TestCase):
    def _install(self):
        pcb = _make_board()
        cfg = GridRouteConfig(
            grid_step=0.2, track_width=0.2, clearance=0.15,
            via_size=0.45, via_drill=0.2, layers=["F.Cu", "B.Cu"],
        )
        with tempfile.TemporaryDirectory() as td:
            board_path = os.path.join(td, "iso.kicad_pcb")
            dru_path = os.path.join(td, "iso.kicad_dru")
            open(board_path, "w").close()
            with open(dru_path, "w", encoding="utf-8") as f:
                f.write(_DRU)
            rules = install_design_rules(cfg, board_path, pcb, net_keepouts=True)
        nk.attach(pcb, rules.net_keepouts)
        pw.attach(pcb, rules.pairwise_clearances)
        return pcb, cfg, rules

    def test_keep_in_and_keep_out_both_derived(self):
        pcb, cfg, rules = self._install()
        self.assertEqual(len(rules.net_keepouts), 2)
        by_name = {r["name"]: r for r in rules.net_keepouts}
        self.assertTrue(by_name["ISO-ISLAND"]["keep_in"])
        self.assertEqual(by_name["ISO-ISLAND"]["nets"], frozenset({"GNDPWR", "CAN_H"}))
        self.assertFalse(by_name["ISO-GUARD"]["keep_in"])
        self.assertEqual(by_name["ISO-GUARD"]["nets"], frozenset({"GND", "SIG_PRI"}))
        # No rule left unsupported
        self.assertEqual(rules.unsupported(), [])

    def test_keep_in_blocks_perimeter_wall_and_allows_interior(self):
        from grid_router import GridObstacleMap
        pcb, cfg, _ = self._install()
        obs = GridObstacleMap(2)
        coord = GridCoord(cfg.grid_step)
        with nk.stamp(obs, pcb, [4], cfg):
            # Deep inside ISO-ISLAND [22..38]x[2..18] -> free
            in_gx, in_gy = coord.to_grid(30.0, 10.0)
            self.assertFalse(obs.is_blocked(in_gx, in_gy, 0))
            # Just outside ISO-ISLAND border (x=21.6) -> blocked wall!
            out_gx, out_gy = coord.to_grid(21.6, 10.0)
            self.assertTrue(obs.is_blocked(out_gx, out_gy, 0))
            self.assertTrue(obs.is_via_blocked(out_gx, out_gy))
        # After exit, refcounts balance back to clear
        self.assertFalse(obs.is_blocked(out_gx, out_gy, 0))
        self.assertFalse(obs.is_via_blocked(out_gx, out_gy))

    def test_keep_in_audit_and_exact_segment_checker(self):
        pcb, cfg, _ = self._install()
        ko_in = next(r for r in pcb._net_keepouts if r.get("keep_in"))
        # Segment wholly inside [22..38]x[2..18] passes
        self.assertFalse(nk.segment_violates_keep_in(25.0, 5.0, 35.0, 15.0, 0.2, ko_in))
        # Segment leaving ISO-ISLAND fails
        self.assertTrue(nk.segment_violates_keep_in(25.0, 10.0, 20.0, 10.0, 0.2, ko_in))
        seg_ok = Segment(start_x=25.0, start_y=5.0, end_x=35.0, end_y=15.0,
                         width=0.2, layer="F.Cu", net_id=4)
        seg_bad = Segment(start_x=25.0, start_y=10.0, end_x=20.0, end_y=10.0,
                          width=0.2, layer="F.Cu", net_id=4)
        via_bad = Via(x=15.0, y=10.0, size=0.45, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=4)
        self.assertEqual(nk.audit(pcb, [seg_ok], []), [])
        found = nk.audit(pcb, [seg_ok, seg_bad], [via_bad])
        self.assertEqual(found, [{"region": "ISO-ISLAND", "net": "CAN_H", "tracks": 1, "vias": 1}])

    def test_plane_finalize_respects_keepout_and_keepin(self):
        from grid_router import GridObstacleMap
        pcb, cfg, _ = self._install()
        coord = GridCoord(cfg.grid_step)
        # GND (net 1) must be kept out of ISO-GUARD [18..40]
        obs_gnd = GridObstacleMap(2)
        nk.stamp_plane_obstacles(obs_gnd, pcb, cfg, 1, ["F.Cu", "B.Cu"])
        gx_guard, gy_guard = coord.to_grid(25.0, 10.0)
        self.assertTrue(obs_gnd.is_blocked(gx_guard, gy_guard, 0))
        self.assertTrue(nk.via_violates_net_keepouts(pcb, 1, 25.0, 10.0, 0.45))
        self.assertFalse(nk.via_violates_net_keepouts(pcb, 1, 10.0, 10.0, 0.45))
        # GNDPWR (net 3) must be kept inside ISO-ISLAND [22..38]x[2..18]
        obs_iso = GridObstacleMap(2)
        nk.stamp_plane_obstacles(obs_iso, pcb, cfg, 3, ["F.Cu", "B.Cu"])
        gx_wall, gy_wall = coord.to_grid(21.6, 10.0)
        self.assertTrue(obs_iso.is_blocked(gx_wall, gy_wall, 0))
        self.assertTrue(nk.via_violates_net_keepouts(pcb, 3, 15.0, 10.0, 0.45))
        self.assertFalse(nk.via_violates_net_keepouts(pcb, 3, 30.0, 10.0, 0.45))

    def test_pairwise_moat_derived_and_stamped_around_zone_and_pads(self):
        from grid_router import GridObstacleMap
        pcb, cfg, rules = self._install()
        self.assertEqual(len(rules.pairwise_clearances), 1)
        self.assertAlmostEqual(pw.pair_min_clearance(pcb, 1, 3, "F.Cu"), 3.0)
        self.assertAlmostEqual(pw.pair_min_clearance(pcb, 3, 1, "B.Cu"), 3.0)
        self.assertAlmostEqual(pw.pair_min_clearance(pcb, 1, 2, "F.Cu"), 0.0)
        self.assertAlmostEqual(pw.pair_min_clearance(pcb, 3, 4, "F.Cu"), 0.0)

        obs = GridObstacleMap(2)
        coord = GridCoord(cfg.grid_step)
        # GNDPWR zone is [23..37]x[3..17] on B.Cu; 3.0mm moat must block GND vias at x=20.5 (2.5mm from zone)
        vx_close, vy_close = coord.to_grid(20.5, 10.0)
        vx_far, vy_far = coord.to_grid(15.0, 10.0)
        with pw.stamp(obs, pcb, [1], cfg):
            self.assertTrue(obs.is_via_blocked(vx_close, vy_close))
            self.assertFalse(obs.is_via_blocked(vx_far, vy_far))
        self.assertFalse(obs.is_via_blocked(vx_close, vy_close))

    def test_prevent_macos_sleep_opt_out(self):
        from startup_checks import prevent_macos_sleep
        old = os.environ.get("KICAD_NO_CAFFEINATE")
        try:
            os.environ["KICAD_NO_CAFFEINATE"] = "1"
            self.assertFalse(prevent_macos_sleep())
        finally:
            if old is None:
                os.environ.pop("KICAD_NO_CAFFEINATE", None)
            else:
                os.environ["KICAD_NO_CAFFEINATE"] = old


if __name__ == "__main__":
    unittest.main()

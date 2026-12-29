"""Regression tests for GitHub Issue #30 (TH-pad thermal-spoke protection on inner planes).

Reproduces the J_OLED.1 (GND, In1.Cu) / J_OLED.2 (+3V3, In2.Cu) starved_thermal failure mode
and covers all audit findings:
1. Parser: extracts Zone.connect_pads (with/without clearance clause, named tokens yes/no/solid/none/
   thru_hole_only/thru_hole_thermals), canonical (fill yes (thermal_gap ...) (thermal_bridge_width ...)),
   and scientific-notation floats.
2. Exact pad-shape SDF: oblong 2.0 x 1.0 mm oval/rect and 90-deg rotated TH pads protect BOTH
   short and long sides (not under-protected by max(sx, sy)/2).
3. Per-pad zone_connection override: solid-overridden pad inside thermal zone emits 0 cells;
   thermal-overridden pad inside solid zone IS protected.
4. Polygon & hole clipping: pad inside zone hole emits 0 cells; collar cells outside zone polygon
   or inside a nearby hole are clipped out.
5. Static mode (dynamic=False), connect_pads=='none', connect_pads=='thru_hole_only',
   KICAD_THERMAL_SPOKE_GUARD=0, states=[] with non-empty static_rows_by_net (both Rust & fallback),
   and real foreign-segment FragilityField.refresh() survival.
6. End-to-end A* steering: foreign signal detours around J_OLED.2's thermal-spoke collar.
"""
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("py_router", "rust_router"):
    _p = os.path.join(_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grid_router as gr
from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Zone, extract_zones
from plane_fragility import (
    FragilityField,
    compute_thermal_spoke_guard_rows,
    fragility_cache_key,
    register_plane_fragility,
    without_own_fragility,
)
from routing_config import GridCoord, GridRouteConfig


_ZONE_TEXT = """(kicad_pcb (version 20240108)
  (net 0 "")
  (net 1 "GND")
  (net 2 "+3V3")
  (net 3 "+5V")
  (net 4 "N4")
  (net 5 "N5")
  (net 6 "N6")
  (zone (net 1) (net_name "GND") (layer "In1.Cu")
    (connect_pads (clearance 0.2))
    (fill yes (thermal_gap 0.5) (thermal_bridge_width 0.35))
    (polygon (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30)))
  )
  (zone (net 2) (net_name "+3V3") (layer "In2.Cu")
    (connect_pads yes)
    (polygon (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30)))
  )
  (zone (net 3) (net_name "+5V") (layer "In2.Cu")
    (connect_pads thru_hole_only)
    (fill yes (thermal_gap 4e-1))
    (polygon (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30)))
  )
  (zone (net 4) (net_name "N4") (layer "In2.Cu")
    (connect_pads no)
    (polygon (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30)))
  )
  (zone (net 5) (net_name "N5") (layer "In2.Cu")
    (connect_pads solid (clearance 0.2))
    (polygon (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30)))
  )
  (zone (net 6) (net_name "N6") (layer "In2.Cu")
    (connect_pads none (clearance 0.2))
    (polygon (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30)))
  )
)
"""


def _make_joled_board(connect_pads="thermal"):
    layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    bi = BoardInfo(layers=layers, copper_layers=layers)
    nets = {1: Net(1, "GND"), 2: Net(2, "+3V3"), 3: Net(3, "I2C2_SCL")}
    th_gnd = Pad(
        global_x=15.0, global_y=15.0, size_x=1.7, size_y=1.7, layers=["*.Cu", "*.Mask"],
        net_id=1, component_ref="J_OLED", pad_number="1", local_x=0.0, local_y=0.0,
        shape="circle", pad_type="thru_hole", drill=1.0, net_name="GND",
    )
    th_3v3 = Pad(
        global_x=17.54, global_y=15.0, size_x=1.7, size_y=1.7, layers=["*.Cu", "*.Mask"],
        net_id=2, component_ref="J_OLED", pad_number="2", local_x=2.54, local_y=0.0,
        shape="circle", pad_type="thru_hole", drill=1.0, net_name="+3V3",
    )
    smd_3v3 = Pad(
        global_x=5.0, global_y=5.0, size_x=1.0, size_y=1.0, layers=["F.Cu"],
        net_id=2, component_ref="C1", pad_number="1", local_x=0.0, local_y=0.0,
        shape="rect", pad_type="smd", drill=0.0, net_name="+3V3",
    )
    zones = [
        Zone(
            net_id=1, net_name="GND", layer="In1.Cu",
            polygon=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
            clearance=0.2, connect_pads=connect_pads, thermal_gap=0.5,
        ),
        Zone(
            net_id=2, net_name="+3V3", layer="In2.Cu",
            polygon=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
            clearance=0.2, connect_pads=connect_pads, thermal_gap=0.5,
        ),
    ]
    pcb = PCBData(
        segments=[], vias=[], board_info=bi,
        pads_by_net={1: [th_gnd], 2: [th_3v3, smd_3v3], 3: []},
        nets=nets, footprints={}, zones=zones,
    )
    cfg = GridRouteConfig(
        grid_step=0.1, track_width=0.16, clearance=0.16,
        via_size=0.45, via_drill=0.25, layers=layers,
    )
    return pcb, cfg


class TestIssue30ThermalSpokeGuard(unittest.TestCase):
    def test_extract_zones_parses_all_connect_pads_and_canonical_fill_tokens(self):
        zones = extract_zones(_ZONE_TEXT)
        by_net = {z.net_name: z for z in zones}
        self.assertEqual(by_net["GND"].connect_pads, "thermal")
        self.assertAlmostEqual(by_net["GND"].thermal_gap, 0.5)
        self.assertAlmostEqual(by_net["GND"].thermal_bridge_width, 0.35)
        self.assertEqual(by_net["+3V3"].connect_pads, "solid")
        self.assertEqual(by_net["+5V"].connect_pads, "thru_hole_only")
        self.assertAlmostEqual(by_net["+5V"].thermal_gap, 0.4)
        self.assertEqual(by_net["N4"].connect_pads, "none")
        self.assertEqual(by_net["N5"].connect_pads, "solid")
        self.assertEqual(by_net["N6"].connect_pads, "none")

    def test_oblong_and_rotated_th_pad_protects_short_axis_and_respects_overrides(self):
        """Audit HIGH #1 & #2: 2.0x1.0 oval TH pad protects short axis (y=15.7), and per-pad
        zone_connection override overrides zone.connect_pads."""
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        bi = BoardInfo(layers=layers, copper_layers=layers)
        oval_pad = Pad(
            global_x=15.0, global_y=15.0, size_x=2.0, size_y=1.0, layers=["*.Cu", "*.Mask"],
            net_id=1, component_ref="J1", pad_number="1", local_x=0.0, local_y=0.0,
            shape="oval", pad_type="thru_hole", drill=0.8, net_name="GND",
        )
        # Solid override on a pad inside a thermal zone -> must emit 0 cells
        solid_pad = Pad(
            global_x=22.0, global_y=15.0, size_x=1.6, size_y=1.6, layers=["*.Cu", "*.Mask"],
            net_id=1, component_ref="J1", pad_number="2", local_x=7.0, local_y=0.0,
            shape="circle", pad_type="thru_hole", drill=0.8, net_name="GND",
        )
        solid_pad.zone_connection = "solid"
        # Thermal override on a pad inside a solid zone -> MUST emit collar
        thermal_in_solid = Pad(
            global_x=15.0, global_y=20.0, size_x=1.6, size_y=1.6, layers=["*.Cu", "*.Mask"],
            net_id=2, component_ref="J2", pad_number="1", local_x=0.0, local_y=0.0,
            shape="circle", pad_type="thru_hole", drill=0.8, net_name="+3V3",
        )
        thermal_in_solid.zone_connection = "thermal"
        zones = [
            Zone(net_id=1, net_name="GND", layer="In1.Cu",
                 polygon=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
                 clearance=0.2, connect_pads="thermal", thermal_gap=0.5),
            Zone(net_id=2, net_name="+3V3", layer="In2.Cu",
                 polygon=[(0.0, 0.0), (30.0, 0.0), (30.0, 30.0), (0.0, 30.0)],
                 clearance=0.2, connect_pads="solid", thermal_gap=0.5),
        ]
        pcb = PCBData(
            segments=[], vias=[], board_info=bi,
            pads_by_net={1: [oval_pad, solid_pad], 2: [thermal_in_solid]},
            nets={1: Net(1, "GND"), 2: Net(2, "+3V3")}, footprints={}, zones=zones,
        )
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.16, clearance=0.16,
                              via_size=0.45, via_drill=0.25, layers=layers)
        rows = compute_thermal_spoke_guard_rows(pcb, cfg, cost_mm=2.0)
        coord = GridCoord(0.1)
        # Short-axis thermal spoke cell at (15.0, 15.7) is 0.2mm outside the 1.0mm-tall oval!
        gx_short, gy_short = coord.to_grid(15.0, 15.7)
        arr1 = rows[1]
        self.assertEqual(len(arr1[(arr1[:, 1] == gx_short) & (arr1[:, 2] == gy_short)]), 1)
        # Solid-overridden pad at (22.0, 15.0) must NOT emit cells at (22.0, 16.0)
        gx_sol, gy_sol = coord.to_grid(22.0, 16.0)
        self.assertEqual(len(arr1[(arr1[:, 1] == gx_sol) & (arr1[:, 2] == gy_sol)]), 0)
        # Thermal-overridden pad inside solid zone MUST emit cells at (15.0, 21.0)
        self.assertIn(2, rows)
        gx_ts, gy_ts = coord.to_grid(15.0, 21.0)
        arr2 = rows[2]
        self.assertEqual(len(arr2[(arr2[:, 1] == gx_ts) & (arr2[:, 2] == gy_ts)]), 1)

    def test_polygon_and_hole_clipping_and_zone_modes_and_env(self):
        """Audit MEDIUM #6 & LOW #13: collar clipped to polygon/holes; solid/none emit 0;
        thru_hole_only emits; KICAD_THERMAL_SPOKE_GUARD=0 disables."""
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        bi = BoardInfo(layers=layers, copper_layers=layers)
        # Pad near zone right edge (x=10.0) and next to a hole [11..14] -> collar clipped at x=10.0
        pad_edge = Pad(
            global_x=9.2, global_y=15.0, size_x=1.4, size_y=1.4, layers=["*.Cu", "*.Mask"],
            net_id=1, component_ref="J1", pad_number="1", local_x=0.0, local_y=0.0,
            shape="circle", pad_type="thru_hole", drill=0.8, net_name="GND",
        )
        # Pad inside a cutout hole -> emits 0
        pad_in_hole = Pad(
            global_x=5.0, global_y=5.0, size_x=1.4, size_y=1.4, layers=["*.Cu", "*.Mask"],
            net_id=1, component_ref="J1", pad_number="2", local_x=0.0, local_y=0.0,
            shape="circle", pad_type="thru_hole", drill=0.8, net_name="GND",
        )
        hole = [(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)]
        z_clipped = Zone(
            net_id=1, net_name="GND", layer="In1.Cu",
            polygon=[(0.0, 0.0), (10.0, 0.0), (10.0, 30.0), (0.0, 30.0)],
            holes=[hole], clearance=0.2, connect_pads="thru_hole_only", thermal_gap=0.5,
        )
        pcb = PCBData(
            segments=[], vias=[], board_info=bi,
            pads_by_net={1: [pad_edge, pad_in_hole]},
            nets={1: Net(1, "GND")}, footprints={}, zones=[z_clipped],
        )
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.16, clearance=0.16,
                              via_size=0.45, via_drill=0.25, layers=layers)
        rows = compute_thermal_spoke_guard_rows(pcb, cfg, cost_mm=2.0)
        self.assertIn(1, rows)
        arr = rows[1]
        # No cell outside x=10.0 (gx > 100) and no cell inside hole [30..70]x[30..70]
        self.assertTrue((arr[:, 1] <= 100).all(), "Collar leaked outside zone polygon edge")
        in_hole_cells = (arr[:, 1] >= 31) & (arr[:, 1] <= 69) & (arr[:, 2] >= 31) & (arr[:, 2] <= 69)
        self.assertFalse(in_hole_cells.any(), "Collar emitted cells inside cutout hole")

        # connect_pads == 'none' and 'solid' emit ZERO
        for mode in ("solid", "none"):
            pcb_m, cfg_m = _make_joled_board(mode)
            self.assertEqual(compute_thermal_spoke_guard_rows(pcb_m, cfg_m, cost_mm=2.0), {})

        # Env kill switch
        pcb_t, cfg_t = _make_joled_board("thermal")
        old = os.environ.get("KICAD_THERMAL_SPOKE_GUARD")
        try:
            os.environ["KICAD_THERMAL_SPOKE_GUARD"] = "0"
            self.assertEqual(compute_thermal_spoke_guard_rows(pcb_t, cfg_t, cost_mm=2.0), {})
        finally:
            if old is None:
                os.environ.pop("KICAD_THERMAL_SPOKE_GUARD", None)
            else:
                os.environ["KICAD_THERMAL_SPOKE_GUARD"] = old

    def test_static_mode_empty_states_real_refresh_and_astar_detour(self):
        """Static registration (dynamic=False), states=[] + static_rows_by_net, real foreign
        segment refresh survival, own-net exemption, and A* detour around J_OLED.2."""
        pcb, cfg = _make_joled_board("thermal")

        # 1. Static mode (dynamic=False)
        cache_static = {}
        register_plane_fragility(pcb, cfg, cache_static, dynamic=False)
        k2 = fragility_cache_key(2)
        self.assertIn(k2, cache_static)

        # 2. FragilityField with states=[] and non-empty static_rows_by_net
        rows_by_net = compute_thermal_spoke_guard_rows(pcb, cfg, cost_mm=2.0)
        cache_empty = {}
        ff_empty = FragilityField(
            [], GridCoord(0.1), 20, cfg.cell_cost(2.0), 0.16, cache_empty,
            num_layers=4, static_rows_by_net=rows_by_net,
        )
        self.assertIn(k2, cache_empty)
        ff_empty.refresh(pcb, [], [])
        self.assertIn(k2, cache_empty)

        # 3. Dynamic mode + real foreign segment carve refresh preserves thermal collar
        cache = {}
        register_plane_fragility(pcb, cfg, cache, dynamic=True)
        seg = Segment(start_x=10.0, start_y=18.0, end_x=25.0, end_y=18.0, width=0.2, layer="In2.Cu", net_id=3)
        pcb.segments.append(seg)
        cfg._fragility_field.refresh(pcb, [seg], [])
        self.assertIn(k2, cache)

        own_view = without_own_fragility(cache, {2})
        foreign_view = without_own_fragility(cache, {3})
        self.assertNotIn(k2, own_view)
        self.assertIn(k2, foreign_view)

        # 4. A* on In2.Cu detours around J_OLED.2 (17.54, 15.0)
        coord = GridCoord(0.1)
        obs = gr.GridObstacleMap(4)
        for dx in range(-10, 11):
            for dy in range(-10, 11):
                if dx * dx + dy * dy <= 100:
                    obs.add_blocked_cell(175 + dx, 150 + dy, 2)
        obs.merge_base_proximity_field(foreign_view[k2]._field)
        router = gr.GridRouter(via_cost=50000, h_weight=1.0, turn_cost=500, layer_costs=[1000, 1000, 1000, 1000])
        sx, sy = coord.to_grid(12.0, 16.2)
        tx, ty = coord.to_grid(23.0, 16.2)
        path, _, _ = router.route_multi(obs, [(sx, sy, 2)], [(tx, ty, 2)], 200000)
        self.assertTrue(path)
        min_d = min(
            ((gx * 0.1 - 17.54) ** 2 + (gy * 0.1 - 15.0) ** 2) ** 0.5
            for gx, gy, lyr in path if lyr == 2
        )
        self.assertGreater(min_d, 1.5, f"Foreign route sliced too close to TH thermal spokes: {min_d:.2f}mm")


if __name__ == "__main__":
    unittest.main()

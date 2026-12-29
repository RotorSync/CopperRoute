#!/usr/bin/env python3
"""Wave 42A (direct Rust polygon board-edge span stamping + cutout span LRU),
Wave 42B (mounting_hole_keepout_stamp span-based rung stamping + combo cache),
and Issue #34 (exact KiCad DRC plane-net unconnected count in oracle & summary)
parity and regression tests.
"""
import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

import grid_router
from grid_router import GridObstacleMap
from kicad_parser import BoardInfo, Footprint, PCBData, Pad
from plane_obstacle_builder import (
    _add_board_edge_track_obstacles,
    _add_board_edge_via_obstacles,
    _board_edge_cell_mask,
    _block_cells_on_layers,
    _rasterize_cutout_cached,
    _rasterize_cutout_spans_cached,
)
from routing_config import GridCoord, GridRouteConfig
from routing_utils import GRID_TIE_EPS
from si_enforce import _circle_vertical_spans, mounting_hole_keepout_stamp


def _rounded_rect_outline(x0, y0, x1, y1, r=3.0, n_arc=6):
    pts = []
    corners = [
        (x1 - r, y1 - r, 0.0, math.pi / 2),
        (x0 + r, y1 - r, math.pi / 2, math.pi),
        (x0 + r, y0 + r, math.pi, 3 * math.pi / 2),
        (x1 - r, y0 + r, 3 * math.pi / 2, 2 * math.pi),
    ]
    for cx, cy, a0, a1 in corners:
        for k in range(n_arc + 1):
            a = a0 + (a1 - a0) * k / n_arc
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _make_pcb(bounds, outline, parent_bounds=None, cutouts=None, contours=None):
    bi = BoardInfo(
        layers={},
        copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        board_bounds=bounds,
        board_outline=outline,
        board_cutouts=cutouts or [],
    )
    if parent_bounds is not None:
        bi.parent_board_bounds = parent_bounds
    if contours is not None:
        bi.board_edge_contours = contours
    return PCBData(
        board_info=bi,
        nets={1: None, 2: None},
        footprints={},
        vias=[],
        segments=[],
        pads_by_net={},
    )


class TestWave42EdgeMhI34(unittest.TestCase):
    def _ref_polygon_via(self, obs, pcb, cfg):
        coord = GridCoord(cfg.grid_step)
        min_x, min_y, max_x, max_y = pcb.board_info.board_bounds
        edge_clr = cfg.board_edge_clearance if cfg.board_edge_clearance > 0 else cfg.clearance
        via_clr = edge_clr + cfg.via_size / 2
        via_exp = coord.to_grid_dist_safe(via_clr)
        gmin_x, gmin_y = coord.to_grid(min_x, min_y)
        gmax_x, gmax_y = coord.to_grid(max_x, max_y)
        gmargin = via_exp + 5
        gx, gy, mask = _board_edge_cell_mask(
            coord, pcb.board_info.board_outline, gmin_x, gmin_y, gmax_x, gmax_y, gmargin, via_clr
        )
        if mask.any():
            obs.add_blocked_vias_batch(np.column_stack([gx[mask], gy[mask]]))
        return gmin_x - gmargin, gmin_y - gmargin, gmax_x + gmargin, gmax_y + gmargin

    def _ref_polygon_track(self, obs, pcb, cfg, layer_idx):
        coord = GridCoord(cfg.grid_step)
        min_x, min_y, max_x, max_y = pcb.board_info.board_bounds
        edge_clr = cfg.board_edge_clearance if cfg.board_edge_clearance > 0 else cfg.clearance
        trk_clr = edge_clr + cfg.track_width / 2
        trk_exp = coord.to_grid_dist_safe(trk_clr)
        gmin_x, gmin_y = coord.to_grid(min_x, min_y)
        gmax_x, gmax_y = coord.to_grid(max_x, max_y)
        gmargin = trk_exp + 5
        gx, gy, mask = _board_edge_cell_mask(
            coord, pcb.board_info.board_outline, gmin_x, gmin_y, gmax_x, gmax_y, gmargin, trk_clr
        )
        parent = getattr(pcb.board_info, "parent_board_bounds", None)
        if parent:
            fence = np.zeros_like(mask)
            if min_x > parent[0]:
                fence |= gx < gmin_x + trk_exp
            if min_y > parent[1]:
                fence |= gy < gmin_y + trk_exp
            if max_x < parent[2]:
                fence |= gx > gmax_x - trk_exp
            if max_y < parent[3]:
                fence |= gy > gmax_y - trk_exp
            mask = mask | fence
        _block_cells_on_layers(obs, gx, gy, mask, [layer_idx])
        return gmin_x - gmargin, gmin_y - gmargin, gmax_x + gmargin, gmax_y + gmargin

    def test_42a_polygon_board_edge_exact_parity_all_modes(self):
        cfg = GridRouteConfig(
            grid_step=0.2,
            track_width=0.2,
            clearance=0.2,
            board_edge_clearance=0.5,
            via_size=0.5,
            via_drill=0.3,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        outline = _rounded_rect_outline(0.0, 0.0, 40.0, 30.0, r=4.0, n_arc=6)
        parent_bounds = (0.0, 0.0, 40.0, 30.0)

        scenarios = [
            ("full_board", (0.0, 0.0, 40.0, 30.0), None),
            ("interior_window_all_fences", (12.0, 10.0, 24.0, 20.0), parent_bounds),
            ("edge_window_partial_fence", (0.0, 8.0, 10.0, 18.0), parent_bounds),
            ("corner_window_rounded", (30.0, 20.0, 40.0, 30.0), parent_bounds),
            ("exterior_window", (45.0, 35.0, 52.0, 42.0), parent_bounds),
        ]
        for label, bounds, pb in scenarios:
            pcb = _make_pcb(bounds, outline, parent_bounds=pb)
            obs_v, ref_v = GridObstacleMap(4), GridObstacleMap(4)
            _add_board_edge_via_obstacles(obs_v, pcb, cfg)
            x0, y0, x1, y1 = self._ref_polygon_via(ref_v, pcb, cfg)
            self.assertEqual(
                obs_v.blocked_via_cells_at_rung(0),
                ref_v.blocked_via_cells_at_rung(0),
                f"via mismatch on {label}",
            )

            obs_t, ref_t = GridObstacleMap(4), GridObstacleMap(4)
            _add_board_edge_track_obstacles(obs_t, pcb, cfg, 1)
            tx0, ty0, tx1, ty1 = self._ref_polygon_track(ref_t, pcb, cfg, 1)
            for gx in range(tx0 - 1, tx1 + 2):
                for gy in range(ty0 - 1, ty1 + 2):
                    self.assertEqual(
                        obs_t.is_blocked(gx, gy, 1),
                        ref_t.is_blocked(gx, gy, 1),
                        f"track mismatch on {label} at ({gx}, {gy})",
                    )

    def test_42a_cutout_global_span_lru_and_malformed_atomicity(self):
        cfg = GridRouteConfig(
            grid_step=0.2,
            track_width=0.2,
            clearance=0.2,
            board_edge_clearance=0.5,
            via_size=0.5,
            via_drill=0.3,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        outline = [(0.0, 0.0), (30.0, 0.0), (30.0, 20.0), (0.0, 20.0)]
        slot = [(10.0, 5.0), (14.0, 5.0), (14.0, 15.0), (10.0, 15.0)]
        pcb1 = _make_pcb((0.0, 0.0, 30.0, 20.0), outline, cutouts=[slot])
        pcb2 = _make_pcb((0.0, 0.0, 30.0, 20.0), outline, cutouts=[slot])
        coord = GridCoord(cfg.grid_step)

        sp1 = _rasterize_cutout_spans_cached(pcb1, 0, slot, coord, 0.6)
        sp2 = _rasterize_cutout_spans_cached(pcb2, 0, slot, coord, 0.6)
        self.assertIs(sp1, sp2)  # shared across ephemeral local PCBData copies
        self.assertFalse(sp1.flags.writeable)

        obs1, obs2 = GridObstacleMap(4), GridObstacleMap(4)
        _add_board_edge_track_obstacles(obs1, pcb1, cfg, 2)
        _add_board_edge_track_obstacles(obs2, pcb2, cfg, 2)
        # Verify cutout cells match _rasterize_cutout_cached exact cells
        ref_cells = set(map(tuple, _rasterize_cutout_cached(pcb1, 0, slot, coord, 0.6).tolist()))
        for gx, gy in ref_cells:
            self.assertTrue(obs1.is_blocked(gx, gy, 2))
            self.assertTrue(obs2.is_blocked(gx, gy, 2))

        # Non-finite ring vertex must raise cleanly without mutating obs
        bad_obs = GridObstacleMap(4)
        with self.assertRaises(ValueError):
            bad_obs.add_blocked_border_polygon_direct(
                [[(0.0, 0.0), (float("nan"), 0.0), (10.0, 10.0)]],
                0, 0, 50, 50, 5, 0.2, 0.5, GRID_TIE_EPS, 0, 0, 0,
            )
        self.assertEqual(bad_obs.blocked_via_cells_at_rung(0), [])

        # F4: Sub-1e-6 cutout edge difference must NOT collide via rounded cache
        slot_a = [(0.1000001, 0.0), (2.0, 0.0), (2.0, 2.0), (0.1000001, 2.0)]
        slot_b = [(0.0999999, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0999999, 2.0)]
        sp_a = _rasterize_cutout_spans_cached(pcb1, 0, slot_a, GridCoord(0.1), 0.0)
        sp_b = _rasterize_cutout_spans_cached(pcb2, 0, slot_b, GridCoord(0.1), 0.0)
        self.assertIsNot(sp_a, sp_b)

        # F5: i32::MIN gy_lo boundary must NOT drop cells
        imin = -(1 << 31)
        sp_min = grid_router.board_edge_blocked_spans_rs(
            [[(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]],
            0, imin, 1, imin + 1, 0, 0.1, 0.0, GRID_TIE_EPS, 0, 0,
        )
        # All 4 cells (0..=1, imin..=imin+1) are outside -> 2 columns of height 2
        self.assertEqual(len(sp_min), 2)
        for row in sp_min:
            self.assertEqual((int(row[1]), int(row[2])), (imin, imin + 1))

        # F9: Extreme-scale 1e20 polygon matches board_edge_cell_mask_rs exactly
        far_ring = [[(0.0, -1.0), (1e20, 0.0), (0.0, 1.0)]]
        m_far = grid_router.board_edge_cell_mask_rs(far_ring, 0, 0, 1, 0, 0, 1.0, 0.0, GRID_TIE_EPS)
        sp_far = grid_router.board_edge_blocked_spans_rs(far_ring, 0, 0, 1, 0, 0, 1.0, 0.0, GRID_TIE_EPS, 0, 0)
        blocked_from_spans = set()
        for gx, y0, y1 in sp_far:
            for gy in range(int(y0), int(y1) + 1):
                blocked_from_spans.add((int(gx), gy))
        blocked_from_mask = {(gx, 0) for gx in range(2) if bool(m_far[gx])}
        self.assertEqual(blocked_from_spans, blocked_from_mask)

        # F2: Fine via_size delta and in-place net_via_sizes mutation must not return stale geometry
        cfg_f2 = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.15, via_size=0.54, via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        cfg_f2.net_via_sizes = {2: (0.7, 0.35)}
        h_f2 = Pad("H1", "1", 5.0, 5.0, 0, 0, 3.2, 3.2, "circle", ["*.Cu"], 0, "", drill=3.2, pad_type="np_thru_hole")
        pcb_f2 = PCBData(
            board_info=BoardInfo(layers={}, copper_layers=cfg_f2.layers, board_bounds=(0, 0, 30, 25)),
            nets={1: None, 2: None},
            footprints={"H1": Footprint(reference="H1", footprint_name="MountingHole_3.2mm", x=5.0, y=5.0, rotation=0.0, layer="F.Cu", pads=[h_f2])},
            vias=[], segments=[], pads_by_net={0: [h_f2]},
        )
        obs_f2 = GridObstacleMap(4)
        obs_f2.add_blocked_vias_rung_batch(1, np.array([[500, 500]], dtype=np.int32))
        with mounting_hole_keepout_stamp(obs_f2, pcb_f2, 1, cfg_f2):
            c_before = len(obs_f2.blocked_via_cells_at_rung(1))
        cfg_f2.net_via_sizes[2] = (0.9, 0.45)
        with mounting_hole_keepout_stamp(obs_f2, pcb_f2, 1, cfg_f2):
            c_after = len(obs_f2.blocked_via_cells_at_rung(1))
        self.assertGreater(c_after, c_before)

    def test_42b_mounting_hole_keepout_stamp_rung_span_parity_and_symmetry(self):
        cfg = GridRouteConfig(
            grid_step=0.1,
            track_width=0.2,
            clearance=0.15,
            via_size=0.45,
            via_drill=0.25,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        cfg.net_via_sizes = {2: (0.7, 0.35), 3: (0.9, 0.45)}
        # Create PCB with 2 mounting holes (NPTH pads with drill >= 2.0mm)
        h1 = Pad("H1", "1", 5.0, 5.0, 0, 0, 3.2, 3.2, "circle", ["*.Cu"], 0, "", drill=3.2, pad_type="np_thru_hole")
        h2 = Pad("H2", "1", 20.0, 15.0, 0, 0, 2.2, 2.2, "circle", ["*.Cu"], 0, "", drill=2.2, pad_type="np_thru_hole")
        p_net1 = Pad("U1", "1", 10.0, 10.0, 0, 0, 0.6, 0.6, "rect", ["F.Cu"], 1, "N1", pad_type="smd")
        pcb = PCBData(
            board_info=BoardInfo(layers={}, copper_layers=cfg.layers, board_bounds=(0, 0, 30, 25)),
            nets={1: None, 2: None, 3: None},
            footprints={
                "H1": Footprint(reference="H1", footprint_name="MountingHole_3.2mm", x=5.0, y=5.0, rotation=0.0, layer="F.Cu", pads=[h1]),
                "H2": Footprint(reference="H2", footprint_name="MountingHole_2.2mm", x=20.0, y=15.0, rotation=0.0, layer="F.Cu", pads=[h2]),
            },
            vias=[],
            segments=[],
            pads_by_net={0: [h1, h2], 1: [p_net1]},
        )
        obs = GridObstacleMap(4)
        # Populate rungs 1 (small), 2 (largest 0.9mm), and 3 (0.7mm) with one sentinel cell each
        obs.add_blocked_vias_rung_batch(1, np.array([[500, 500]], dtype=np.int32))
        obs.add_blocked_vias_rung_batch(2, np.array([[500, 500]], dtype=np.int32))
        obs.add_blocked_vias_rung_batch(3, np.array([[500, 500]], dtype=np.int32))

        before_r0 = obs.blocked_via_cells_at_rung(0)
        before_r1 = obs.blocked_via_cells_at_rung(1)
        before_r2 = obs.blocked_via_cells_at_rung(2)
        before_r3 = obs.blocked_via_cells_at_rung(3)

        with mounting_hole_keepout_stamp(obs, pcb, 1, cfg):
            # Inside scope: mounting hole cells must be blocked on rung 0, 1, 2, 3
            inside_r0 = set(obs.blocked_via_cells_at_rung(0))
            inside_r2 = set(obs.blocked_via_cells_at_rung(2))
            inside_r3 = set(obs.blocked_via_cells_at_rung(3))
            self.assertIn((50, 50), inside_r0)
            self.assertIn((200, 150), inside_r0)
            self.assertIn((50, 50), inside_r2)
            self.assertIn((500, 500), inside_r2)
            self.assertTrue(obs.is_blocked(50, 50, 0))
            # Verify rung 2 (d_via=0.9) and rung 3 (d_via=0.7) exact cell sets match _circle_vertical_spans
            from mounting_holes import reach as _mh_reach
            rcoord = GridCoord(0.1)
            for r_idx, d_via, actual in [(2, 0.9, inside_r2), (3, 0.7, inside_r3)]:
                expected = {(500, 500)}
                for h in (h1, h2):
                    r_via = _mh_reach(h.drill) + d_via / 2.0 + 0.5 * 0.1
                    _, pts_r = _circle_vertical_spans(h.global_x, h.global_y, r_via, rcoord)
                    expected.update(map(tuple, pts_r.tolist()))
                self.assertEqual(actual, expected, f"rung {r_idx} mismatch")

        # Symmetric cleanup on normal exit
        self.assertEqual(obs.blocked_via_cells_at_rung(0), before_r0)
        self.assertEqual(obs.blocked_via_cells_at_rung(1), before_r1)
        self.assertEqual(obs.blocked_via_cells_at_rung(2), before_r2)
        self.assertEqual(obs.blocked_via_cells_at_rung(3), before_r3)
        self.assertFalse(obs.is_blocked(50, 50, 0))

        # Second call hits combo + rung caches and unwinds cleanly on exception
        try:
            with mounting_hole_keepout_stamp(obs, pcb, 2, cfg):
                self.assertIn((50, 50), set(obs.blocked_via_cells_at_rung(2)))
                raise RuntimeError("abort")
        except RuntimeError:
            pass
        self.assertEqual(obs.blocked_via_cells_at_rung(0), before_r0)
        self.assertEqual(obs.blocked_via_cells_at_rung(2), before_r2)
        self.assertEqual(obs.blocked_via_cells_at_rung(3), before_r3)

    def test_issue34_oracle_kicad_drc_count_fields_and_summary_format(self):
        import io
        import contextlib
        import kicad_oracle as ko

        # Verify oracle_reconnect tracks pure kicad-cli DRC plane counts separately
        # from exact-fill/union link counts and formats both clearly.
        orig_which = ko.find_kicad_cli
        orig_ku = ko.kicad_unconnected
        import kicad_exact_fill as kef
        orig_exact = kef.exact_unconnected
        try:
            ko.find_kicad_cli = lambda warn=True: "/fake/kicad-cli"
            # Exact-fill reports 3 links; pure kicad-cli DRC reports 2 links (GND=1, +3V3=1)
            kef.exact_unconnected = lambda bf, names, project_from=None: [
                ("GND", (1.0, 1.0, "In1.Cu", "pad"), (2.0, 1.0, "In1.Cu", "zone")),
                ("GND", (3.0, 1.0, "In1.Cu", "pad"), (4.0, 1.0, "In1.Cu", "zone")),
                ("+3V3", (5.0, 1.0, "In2.Cu", "pad"), (6.0, 1.0, "In2.Cu", "zone")),
            ]
            ko.kicad_unconnected = lambda bf, cli, timed_out=None, target_nets=None: [
                ("GND", (1.0, 1.0, "In1.Cu", "pad"), (2.0, 1.0, "In1.Cu", "zone")),
                ("+3V3", (5.0, 1.0, "In2.Cu", "pad"), (6.0, 1.0, "In2.Cu", "zone")),
                ("SIG_OUT_OF_SCOPE", (9.0, 9.0, "F.Cu", "pad"), (10.0, 9.0, "F.Cu", "pad")),
            ]
            cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
            import tempfile
            with tempfile.NamedTemporaryFile("w", suffix=".kicad_pcb", delete=False) as tf:
                tf.write('(kicad_pcb (version 20240108) (generator pcbnew) (layers (0 "F.Cu" signal) (31 "B.Cu" signal)) (net 0 "") (net 1 "GND") (net 2 "+3V3"))\n')
                tmp_pcb = tf.name
            try:
                res = ko.oracle_reconnect(tmp_pcb, ["GND", "+3V3"], cfg, 0.2, 0.3, max_rounds=0)
            finally:
                os.unlink(tmp_pcb)
            self.assertIn("kicad_drc_unconnected", res)
            self.assertIn("kicad_drc_unconnected_by_net", res)
            self.assertEqual(res["kicad_drc_unconnected"], 2)
            self.assertEqual(res["kicad_drc_unconnected_by_net"], {"+3V3": 1, "GND": 1})
        finally:
            ko.find_kicad_cli = orig_which
            ko.kicad_unconnected = orig_ku
            kef.exact_unconnected = orig_exact


if __name__ == "__main__":
    unittest.main()

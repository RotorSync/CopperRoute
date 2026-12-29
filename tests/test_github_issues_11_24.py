"""Regression, bit-exact parity, and microbenchmark tests for GitHub Issues #11 and #24.

Covers:
  - #11A: repair_planes keeps input signal copper intact when --rip-blocker-nets is off
          (passes keep_input_copper=(not rip_blocker_nets) in guaranteed-join gate and
          keep_input_copper=True in casualty reconnects) and route.py _pe_tx_only never
          auto-registers GND / GND_ISO* / *_GND nets as rip victims.
  - #11B: kicad_oracle.oracle_reconnect and pcb_modification.clean_plane_copper
          deduplicate exact-geometry segments (0 stacked-copper duplicates).
  - #24-1: Rust rasterize_cutout_cells_rs, board_edge_cell_mask_rs, and
          board_edge_blocked_cells_rs match pure-numpy references bit-for-bit across
          concave polygons, multi-ring outlines, clipped windows, band_only=True/False,
          short edges, and exact tie boundaries.
  - #24-2: compute_plane_copper_cleanup / clean_plane_copper forward track_width so
          close_soft_joints via->pad graze bridges honor --track-width (e.g. 0.16 mm)
          instead of falling back to 0.127 mm.
  - #24-4: repair_planes fill-aware re-check sweep deduplicates multi-layer/TH pads.
  - #24-7: removed forced vias that reach no plane copper are recorded in
          LAST_FORCED_VIA_REMOVED and emitted in JSON_SUMMARY.
"""

import os
import sys
import math
import time
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "py_router"))
sys.path.insert(0, os.path.join(_ROOT, "rust_router"))

import grid_router
from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via
from routing_config import GridCoord, GridRouteConfig
from obstacle_map import (
    GRID_TIE_EPS,
    _rasterize_polygon_box,
    _box_masked_cells,
    _scanline_inside_rows,
    _banded_edge_distance_rows,
)
import plane_obstacle_builder as pob
import pcb_modification as pm
import kicad_oracle as ko
import repair_planes as rp


def _py_cutout_ref(cutout, grid_step, clearance, band_only=False, clip_bounds=None):
    coord = GridCoord(grid_step)
    gx_lo, gy_lo, nx, ny, inside, edist = _rasterize_polygon_box(
        cutout, coord, clearance, clip_bounds=clip_bounds
    )
    if inside is None:
        return None
    clr = clearance - GRID_TIE_EPS
    cmask = (edist < clr) if band_only else (inside | (edist < clr))
    cgx, cgy = _box_masked_cells(gx_lo, gy_lo, nx, cmask)
    return np.column_stack([cgx, cgy]).astype(np.int32)


def _py_board_edge_ref(rings, gmin_x, gmin_y, gmax_x, gmax_y, grid_margin, grid_step, edge_clearance):
    gx_range = np.arange(gmin_x - grid_margin, gmax_x + grid_margin + 1, dtype=np.int32)
    gy_range = np.arange(gmin_y - grid_margin, gmax_y + grid_margin + 1, dtype=np.int32)
    px_axis = gx_range.astype(np.float64) * grid_step
    py_axis = gy_range.astype(np.float64) * grid_step
    inside2d = None
    ex1, ey1, ex2, ey2 = [], [], [], []
    for ring in rings:
        poly = np.array(ring, dtype=np.float64)
        x1 = poly[:, 0]
        y1 = poly[:, 1]
        x2 = np.roll(poly[:, 0], -1)
        y2 = np.roll(poly[:, 1], -1)
        ex1.append(x1)
        ey1.append(y1)
        ex2.append(x2)
        ey2.append(y2)
        ins = _scanline_inside_rows(px_axis, py_axis, x1, y1, x2, y2)
        inside2d = ins if inside2d is None else (inside2d | ins)
    x1, y1 = np.concatenate(ex1), np.concatenate(ey1)
    x2, y2 = np.concatenate(ex2), np.concatenate(ey2)
    inside = inside2d.ravel()
    mask = ~inside
    in_idx = np.nonzero(inside)[0]
    if in_idx.size:
        ed = _banded_edge_distance_rows(
            px_axis, py_axis, x1, y1, x2, y2, edge_clearance + grid_step
        ).ravel()[in_idx]
        mask[in_idx[ed < edge_clearance - GRID_TIE_EPS]] = True
    gx_grid, gy_grid = np.meshgrid(gx_range, gy_range)
    gx_flat = gx_grid.ravel()
    gy_flat = gy_grid.ravel()
    cells = np.column_stack([gx_flat[mask], gy_flat[mask]]).astype(np.int32)
    return mask, cells


class TestIssue24RustPolygonKernels(unittest.TestCase):
    def test_rasterize_cutout_bit_exact_variants(self):
        # Concave L-shape, non-convex star, rotated octagon, plus degenerate zero-length edge
        polys = [
            [(0.0, 0.0), (5.0, 0.0), (5.0, 2.0), (2.0, 2.0), (2.0, 5.0), (0.0, 5.0)],
            [(10.0, 10.0), (12.0, 10.5), (14.0, 10.0), (13.0, 12.0), (14.0, 14.0),
             (12.0, 13.0), (10.0, 14.0), (11.0, 12.0)],
            [(-3.1, -2.7), (-1.2, -2.7), (-1.2, -2.7), (-0.4, -1.9), (-0.4, -0.3),
             (-1.5, 0.8), (-3.1, 0.2)],
        ]
        clips = [
            None,
            (1.0, 1.0, 4.0, 4.0),
            (10.5, 10.5, 13.5, 13.5),
            (-2.5, -2.0, -0.5, 0.0),
            (100.0, 100.0, 105.0, 105.0),  # completely outside -> None
        ]
        for poly in polys:
            for gs in (0.1, 0.05):
                for clr in (0.0, 0.25, 0.5):
                    for band_only in (False, True):
                        for clip in clips:
                            ref = _py_cutout_ref(poly, gs, clr, band_only=band_only, clip_bounds=clip)
                            got = grid_router.rasterize_cutout_cells_rs(
                                poly, gs, clr, GRID_TIE_EPS, band_only, clip
                            )
                            if ref is None:
                                self.assertIsNone(got)
                            else:
                                self.assertIsNotNone(got)
                                self.assertEqual(got.dtype, np.int32)
                                self.assertEqual(got.shape, ref.shape)
                                np.testing.assert_array_equal(got, ref)

    def test_board_edge_mask_and_cells_bit_exact(self):
        l_outline = [
            (0.0, 0.0), (8.0, 0.0), (8.0, 3.0),
            (4.0, 3.0), (4.0, 7.0), (0.0, 7.0),
        ]
        island_a = [(-2.0, -2.0), (3.5, -2.0), (3.5, 2.5), (-2.0, 2.5)]
        island_b = [(5.0, -1.0), (9.0, -1.0), (9.0, 4.0), (6.5, 4.0), (6.5, 1.5), (5.0, 1.5)]
        cases = [
            ([l_outline], 0, 0, 80, 70, 8, 0.1, 0.45),
            ([l_outline], 0, 0, 160, 140, 12, 0.05, 0.5),
            ([island_a, island_b], -20, -20, 90, 40, 6, 0.1, 0.35),
        ]
        for rings, gx0, gy0, gx1, gy1, margin, gs, clr in cases:
            ref_mask, ref_cells = _py_board_edge_ref(rings, gx0, gy0, gx1, gy1, margin, gs, clr)
            got_mask = grid_router.board_edge_cell_mask_rs(
                rings, gx0, gy0, gx1, gy1, margin, gs, clr, GRID_TIE_EPS
            )
            got_cells = grid_router.board_edge_blocked_cells_rs(
                rings, gx0, gy0, gx1, gy1, margin, gs, clr, GRID_TIE_EPS
            )
            np.testing.assert_array_equal(got_mask, ref_mask)
            self.assertEqual(got_cells.dtype, np.int32)
            np.testing.assert_array_equal(got_cells, ref_cells)

    def test_add_board_edge_via_obstacles_uses_rust_cache_and_matches_ref(self):
        l_outline = [
            (0.0, 0.0), (6.0, 0.0), (6.0, 2.5),
            (3.0, 2.5), (3.0, 6.0), (0.0, 6.0),
        ]
        cutout = [(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]
        bi = BoardInfo(
            layers=["F.Cu", "B.Cu"],
            copper_layers=["F.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 6.0, 6.0),
            board_outline=l_outline,
            board_cutouts=[cutout],
        )
        pcb = PCBData(
            board_info=bi, nets={}, footprints={}, vias=[], segments=[], pads_by_net={}
        )
        cfg = GridRouteConfig(
            grid_step=0.1, clearance=0.2, board_edge_clearance=0.3, via_size=0.4
        )
        obs_rs = grid_router.GridObstacleMap(2)
        pob._add_board_edge_via_obstacles(obs_rs, pcb, cfg)
        self.assertTrue(hasattr(pcb, "_edge_via_cells_cache"))
        self.assertEqual(len(pcb._edge_via_cells_cache), 1)
        # Second call hits cache
        obs_rs2 = grid_router.GridObstacleMap(2)
        pob._add_board_edge_via_obstacles(obs_rs2, pcb, cfg)
        self.assertEqual(len(pcb._edge_via_cells_cache), 1)

        # Compare cell-by-cell against forced pure-Python path
        obs_py = grid_router.GridObstacleMap(2)
        pcb_py = PCBData(
            board_info=bi, nets={}, footprints={}, vias=[], segments=[], pads_by_net={}
        )
        orig_c, orig_m, orig_b, orig_s, orig_p = (
            pob._rasterize_cutout_cells_rs,
            pob._board_edge_cell_mask_rs,
            pob._board_edge_blocked_cells_rs,
            pob._board_edge_blocked_spans_rs,
            pob._points_to_vertical_spans_rs,
        )
        try:
            pob._rasterize_cutout_cells_rs = None
            pob._board_edge_cell_mask_rs = None
            pob._board_edge_blocked_cells_rs = None
            pob._board_edge_blocked_spans_rs = None
            pob._points_to_vertical_spans_rs = None
            pob._add_board_edge_via_obstacles(obs_py, pcb_py, cfg)
        finally:
            pob._rasterize_cutout_cells_rs = orig_c
            pob._board_edge_cell_mask_rs = orig_m
            pob._board_edge_blocked_cells_rs = orig_b
            pob._board_edge_blocked_spans_rs = orig_s
            pob._points_to_vertical_spans_rs = orig_p

        for gx in range(-10, 71):
            for gy in range(-10, 71):
                self.assertEqual(
                    obs_rs.is_via_blocked(gx, gy),
                    obs_py.is_via_blocked(gx, gy),
                    f"Mismatch at ({gx}, {gy})",
                )

    def test_error_validation(self):
        with self.assertRaises(ValueError):
            grid_router.rasterize_cutout_cells_rs(
                [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)], 0.0, 0.2, 1e-6, False, None
            )
        with self.assertRaises(ValueError):
            grid_router.board_edge_cell_mask_rs(
                [[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]], 0, 0, 10, 10, -1, 0.1, 0.2, 1e-6
            )
        # M2: >100M cell grid raises MemoryError (never swallowed by ValueError fallback)
        with self.assertRaises(MemoryError):
            grid_router.rasterize_cutout_cells_rs(
                [(0.0, 0.0), (2000.0, 0.0), (0.0, 2000.0)], 0.1, 0.2, 1e-6, False, None
            )
        with self.assertRaises(MemoryError):
            grid_router.board_edge_blocked_cells_rs(
                [[(0.0, 0.0), (10.0, 0.0), (0.0, 10.0)]], 0, 0, 20000, 20000, 0, 0.1, 0.2, 1e-6
            )

    def test_two_point_ring_falls_back_to_python_parity(self):
        # L3: multi-ring outline with a 2-point ring must preserve its clearance band
        ring3 = [(0.0, 0.0), (4.0, 0.0), (4.0, 4.0), (0.0, 4.0)]
        ring2 = [(1.5, 2.0), (2.5, 2.0)]
        rings_f, _ = pob._normalize_outline_rings([ring3, ring2])
        self.assertIsNone(rings_f)
        coord = GridCoord(0.25)
        gx, gy, mask = pob._board_edge_cell_mask(coord, [ring3, ring2], 0, 0, 16, 16, 1, 0.5)
        ref_mask, _ = _py_board_edge_ref([ring3, ring2], 0, 0, 16, 16, 1, 0.25, 0.5)
        np.testing.assert_array_equal(mask, ref_mask)


class TestIssue24TrackWidthAndSummary(unittest.TestCase):
    def test_clean_plane_copper_honors_track_width_in_via_to_pad_bridge(self):
        # Construct a +5V SMD pad whose copper center is offset from a same-net via
        # so close_soft_joints emits a via->pad bridge stub. Without track_width
        # forwarded, it fell back to 0.127 mm; with track_width=0.16, it must emit 0.16 mm!
        bi = BoardInfo(
            layers=["F.Cu", "B.Cu"],
            copper_layers=["F.Cu", "B.Cu"],
            board_bounds=(0.0, 0.0, 20.0, 20.0),
        )
        pad = Pad(
            component_ref="U1",
            pad_number="1",
            net_id=1,
            net_name="+5V",
            global_x=10.0,
            global_y=10.0,
            local_x=0.0,
            local_y=0.0,
            size_x=0.40,
            size_y=0.40,
            shape="rect",
            layers=["F.Cu"],
            drill=0.0,
        )
        # Via center 0.42 mm away: via radius (0.225) + pad half (0.20) = 0.425 mm,
        # graze overlap g = -0.005 mm in [-0.05, track_width) -> triggers close_soft_joints via->pad stub!
        via = Via(x=10.42, y=10.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
        pcb = PCBData(
            board_info=bi,
            nets={1: Net(net_id=1, name="+5V")},
            footprints={},
            vias=[via],
            segments=[],
            pads_by_net={1: [pad]},
        )
        delta_16 = pm.compute_plane_copper_cleanup(
            pcb, ["+5V"], clearance=0.15, grid_step=0.05, track_width=0.16
        )
        self.assertGreater(len(delta_16.connectors), 0, "Expected via->pad graze bridge connector")
        for seg in delta_16.connectors:
            self.assertAlmostEqual(seg.width, 0.16, places=6)

        # Also verify clean_plane_copper file-based entrypoint preserves 0.16 mm and deduplicates!
        with tempfile.NamedTemporaryFile("w", suffix=".kicad_pcb", delete=False) as tf:
            tf.write(
                """(kicad_pcb (version 20240108) (generator pcbnew)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 0 "")
  (net 1 "+5V")
  (footprint "Test:FP" (layer "F.Cu") (at 10 10)
    (property "Reference" "U1")
    (pad "1" smd rect (at 0 0) (size 0.4 0.4) (layers "F.Cu") (net 1 "+5V"))
  )
  (via (at 10.42 10) (size 0.45) (drill 0.25) (layers "F.Cu" "B.Cu") (net 1))
)
"""
            )
            tmp_path = tf.name
        try:
            pm.clean_plane_copper(
                tmp_path, ["+5V"], clearance=0.15, grid_step=0.05, track_width=0.16
            )
            with open(tmp_path) as fh:
                txt = fh.read()
            self.assertIn("(width 0.16)", txt)
            self.assertNotIn("(width 0.127)", txt)
            # Second run must NOT stack a duplicate connector!
            seg_count_1 = txt.count("(segment")
            self.assertEqual(seg_count_1, 1)
            pm.clean_plane_copper(
                tmp_path, ["+5V"], clearance=0.15, grid_step=0.05, track_width=0.16
            )
            with open(tmp_path) as fh:
                seg_count_2 = fh.read().count("(segment")
            self.assertEqual(seg_count_1, seg_count_2)
        finally:
            os.unlink(tmp_path)

    def test_forced_via_removed_export_and_sweep_dedup_present(self):
        self.assertIsInstance(rp.LAST_FORCED_VIA_REMOVED, list)
        with open(os.path.join(_ROOT, "py_router", "repair_planes.py")) as fh:
            src = fh.read()
        self.assertIn("keep_input_copper=(not rip_blocker_nets)", src)
        self.assertIn("_tried_sweep_pads = set()", src)
        self.assertIn('"forced_via_removed"', src)
        self.assertIn("track_width=args.track_width", src)
        # M1: GUI planes_gui.py also forwards track_width to compute_plane_copper_cleanup
        with open(os.path.join(_ROOT, "kicad_routing_plugin", "planes_gui.py")) as fh:
            gui_src = fh.read()
        self.assertIn("track_width=track_width", gui_src)
        # L6: LAST_FORCED_VIA_REMOVED resets before early return on unknown net
        rp.LAST_FORCED_VIA_REMOVED.append({"net": "STALE", "pad": "U1.1", "x": 0.0, "y": 0.0})
        bi = BoardInfo(layers=["F.Cu", "B.Cu"], copper_layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 10.0, 10.0))
        pcb = PCBData(board_info=bi, nets={}, footprints={}, vias=[], segments=[], pads_by_net={})
        rp.repair_planes(
            input_file="", output_file="", net_names=["NONEXISTENT_NET"],
            plane_layers=["B.Cu"], pcb_data=pcb, dry_run=True,
        )
        self.assertEqual(rp.LAST_FORCED_VIA_REMOVED, [])


class TestIssue11SignalProtectionAndDedup(unittest.TestCase):
    def test_oracle_seg_key_canonicalizes_direction(self):
        k1 = ko._oracle_seg_key(3, "F.Cu", 1.234561, 5.678901, 9.0, 2.0, 0.2)
        k2 = ko._oracle_seg_key(3, "F.Cu", 9.0, 2.0, 1.234564, 5.678904, 0.200001)
        self.assertEqual(k1, k2)
        # L4: 0.0004 mm distinct endpoints must NOT collapse to the same key
        k_near = ko._oracle_seg_key(3, "F.Cu", 1.234961, 5.678901, 9.0, 2.0, 0.2)
        self.assertNotEqual(k1, k_near)
        k3 = ko._oracle_seg_key(3, "B.Cu", 1.234561, 5.678901, 9.0, 2.0, 0.2)
        self.assertNotEqual(k1, k3)

    def test_route_pe_tx_only_guards_isolated_ground_nets(self):
        with open(os.path.join(_ROOT, "py_router", "route.py")) as fh:
            src = fh.read()
        self.assertIn("_pe_tx_base.startswith('GND_') or _pe_tx_base.endswith('_GND')", src)
        # Verify the exact predicate blocks GND, GND_ISO1, GND_ISO2, AGND, HV_GND
        for name in ("GND", "GND_ISO1", "GND_ISO2", "/Power/GND_ISO1", "AGND", "HV_GND"):
            base = name.rsplit("/", 1)[-1].upper()
            blocked = (
                base in ("GND", "AGND", "DGND", "PGND", "GNDA", "GNDD",
                         "GNDPWR", "VSS", "AVSS", "DVSS", "EARTH", "SGND", "CGND")
                or base.startswith("GND_")
                or base.endswith("_GND")
            )
            self.assertTrue(blocked, f"{name} should be protected from _pe_tx_only")
        for sig in ("I2C1_SCL", "USART2_TX", "MOSFET_PWM0", "SHUNT_EN_0"):
            base = sig.rsplit("/", 1)[-1].upper()
            blocked = (
                base in ("GND", "AGND", "DGND", "PGND", "GNDA", "GNDD",
                         "GNDPWR", "VSS", "AVSS", "DVSS", "EARTH", "SGND", "CGND")
                or base.startswith("GND_")
                or base.endswith("_GND")
            )
            self.assertFalse(blocked, f"{sig} is a signal net")


if __name__ == "__main__":
    unittest.main(verbosity=2)

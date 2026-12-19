#!/usr/bin/env python3
"""Wave 7A regression tests for KiCad trapezoid pad (`rect_delta`) parsing,
multilayer padstacks (opposite deltas, per-layer offsets, mixed custom/trapezoid),
pose transforms, paste aperture expansion/ratio, obstacle blocking
(`obstacle_map` + `obstacle_cache`), exact DRC (`check_drc`), and end-to-end
`hm-mod-rpi-rtc` verification."""

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "py_router"))
sys.path.insert(0, str(ROOT / "py_placer"))

import numpy as np

from kicad_parser import (
    Pad,
    Segment,
    Via,
    _trapezoid_pad_global_polygon,
    pad_copper_polygons,
    parse_kicad_pcb,
)
from obstacle_cache import _collect_pad_obstacles
from obstacle_map import (
    GridObstacleMap,
    _add_pad_obstacle,
    _aperture_keepout_cells,
    _pad_dist_le_batch,
    _pad_via_keepout_cells,
    same_net_pad_via_keepout_cells,
)
from check_drc import (
    SpatialIndex,
    _pad_dist_d2_proxy,
    _pad_perimeter_array,
    _pad_perimeter_fingerprint,
    check_pad_pad_overlap,
    check_pad_segment_overlap,
    check_pad_via_overlap,
    point_to_pad_distance,
)
from paste_apertures import pad_aperture
from placement.legality import footprint_at_pose
from routing_config import GridCoord, GridRouteConfig


def _write_board(tmpdir: str, pads_sexpr: str, fp_at: str = "10 10 0", fname: str = "board.kicad_pcb") -> str:
    pcb = (
        '(kicad_pcb (version 20241229) (generator "test_wt7_trapezoid_drc")\n'
        '  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))\n'
        '  (net 0 "")\n'
        '  (net 1 "NET1")\n'
        '  (net 2 "NET2")\n'
        '  (gr_rect (start 0 0) (end 40 40) (layer "Edge.Cuts"))\n'
        f'  (footprint "test:trap" (layer "F.Cu") (at {fp_at})\n'
        '    (property "Reference" "JP1")\n'
        f'    {pads_sexpr}\n'
        '  )\n'
        ')\n'
    )
    path = os.path.join(tmpdir, fname)
    with open(path, "w", encoding="utf-8") as f:
        f.write(pcb)
    return path


class TestTrapezoidParser(unittest.TestCase):
    """KiCad 10 PAD::BuildPadPolygon / TransformShapeToPolygon vertex parity."""

    KICAD_PY = "/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3"

    def _assert_pts_close(self, got, expected, tol=1e-5):
        self.assertEqual(len(got), len(expected), f"len mismatch: {got} vs {expected}")
        for (gx, gy), (ex, ey) in zip(got, expected):
            self.assertAlmostEqual(gx, ex, delta=tol, msg=f"{got} vs {expected}")
            self.assertAlmostEqual(gy, ey, delta=tol, msg=f"{got} vs {expected}")

    def _run_kicad_py(self, code: str):
        env = os.environ.copy()
        site_pkgs = [p for p in sys.path if "site-packages" in p]
        if site_pkgs:
            env["PYTHONPATH"] = os.pathsep.join(site_pkgs)
        r = subprocess.run([self.KICAD_PY, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, f"kicad python failed:\n{r.stdout}\n{r.stderr}")

    def test_axis_aligned_dx_dy_and_combined(self):
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(2.0, 1.0, 0.4, 0.0, 0.0, 0.0, 0.0),
            [(-1.0, -0.7), (1.0, -0.3), (1.0, 0.3), (-1.0, 0.7)],
        )
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(2.0, 1.0, -0.4, 0.0, 0.0, 0.0, 0.0),
            [(-1.0, -0.3), (1.0, -0.7), (1.0, 0.7), (-1.0, 0.3)],
        )
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(2.0, 1.0, 0.0, 0.4, 0.0, 0.0, 0.0),
            [(-0.8, -0.5), (0.8, -0.5), (1.2, 0.5), (-1.2, 0.5)],
        )
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(2.0, 1.0, 0.0, -0.4, 0.0, 0.0, 0.0),
            [(-1.2, -0.5), (1.2, -0.5), (0.8, 0.5), (-0.8, 0.5)],
        )
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(2.0, 1.0, 0.4, 0.2, 0.0, 0.0, 0.0),
            [(-0.9, -0.7), (0.9, -0.3), (1.1, 0.3), (-1.1, 0.7)],
        )

    def test_rotations_and_triangle_degeneracy(self):
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(2.0, 1.0, 0.4, 0.0, 0.0, 0.0, 90.0),
            [(-0.7, 1.0), (-0.3, -1.0), (0.3, -1.0), (0.7, 1.0)],
        )
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(2.0, 1.0, 0.4, 0.0, 0.0, 0.0, 45.0),
            [
                (-1.202082, 0.212132),
                (0.494975, -0.919239),
                (0.919239, -0.494975),
                (-0.212132, 1.202082),
            ],
            tol=1e-5,
        )
        self._assert_pts_close(
            _trapezoid_pad_global_polygon(1.5, 1.5, 0.4, 0.0, 167.275, 121.285, 180.0),
            [
                (168.025, 122.235),
                (166.525, 121.835),
                (166.525, 120.735),
                (168.025, 120.335),
            ],
        )
        tri = _trapezoid_pad_global_polygon(2.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
        self._assert_pts_close(tri, [(-1.0, -1.0), (1.0, 0.0), (-1.0, 1.0)])
        self.assertIsNone(_trapezoid_pad_global_polygon(2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0))

    def test_sexpr_parse_rotated_footprint_offset_and_zero_delta(self):
        with tempfile.TemporaryDirectory(prefix="wt7_trap_") as tmp:
            pads_s = (
                '(pad "1" smd trapezoid (at -1 0 180) (size 1.5 1.5) '
                '(rect_delta -0.4 0) (layers "F.Cu") (net 1 "NET1"))\n'
                '(pad "2" smd trapezoid (at 1 0 180) (size 1.5 1.5) '
                '(rect_delta 0.4 0) (layers "F.Cu") (net 2 "NET2"))\n'
                '(pad "3" smd trapezoid (at 0 5 90) (size 2.0 1.0) '
                '(drill (offset 0.5 0.2)) (rect_delta 0.4 0) (layers "F.Cu") (net 1 "NET1"))\n'
                '(pad "4" smd trapezoid (at 0 -5 0) (size 1.0 1.0) '
                '(layers "F.Cu") (net 1 "NET1"))\n'
            )
            path = _write_board(tmp, pads_s, fp_at="168.275 121.285 180")
            pcb = parse_kicad_pcb(path)
            pads = {p.pad_number: p for p in pcb.footprints["JP1"].pads}

            self.assertEqual(pads["1"].rect_delta, (-0.4, 0.0))
            self.assertEqual(pads["2"].rect_delta, (0.4, 0.0))
            self.assertIsNone(pads["2"].polygons)
            self._assert_pts_close(
                pad_copper_polygons(pads["1"])[0],
                [(170.025, 121.835), (168.525, 122.235), (168.525, 120.335), (170.025, 120.735)],
            )
            self._assert_pts_close(
                pad_copper_polygons(pads["2"])[0],
                [(168.025, 122.235), (166.525, 121.835), (166.525, 120.735), (168.025, 120.335)],
            )
            self.assertAlmostEqual(pads["2"].size_x, 1.5, places=5)
            self.assertAlmostEqual(pads["2"].size_y, 1.9, places=5)
            self.assertEqual(pads["2"].rect_rotation, 0.0)

            p3 = pads["3"]
            p3_anchor_x, p3_anchor_y = 168.275, 121.285 - 5.0
            self._assert_pts_close(
                pad_copper_polygons(p3)[0],
                [
                    (p3_anchor_x - 0.5, p3_anchor_y + 0.5),
                    (p3_anchor_x - 0.1, p3_anchor_y - 1.5),
                    (p3_anchor_x + 0.5, p3_anchor_y - 1.5),
                    (p3_anchor_x + 0.9, p3_anchor_y + 0.5),
                ],
            )
            self.assertEqual(pads["4"].rect_delta, (0.0, 0.0))
            self.assertIsNone(pad_copper_polygons(pads["4"]))

    def test_multilayer_padstack_opposite_deltas_and_layer_identity(self):
        """Codex R1 P1 #4 & R2 P2 #3: F.Cu/B.Cu opposite deltas preserve per-layer identity."""
        with tempfile.TemporaryDirectory(prefix="wt7_ps_") as tmp:
            pads_s = (
                '(pad "1" thru_hole trapezoid (at 0 0) (size 2.0 1.0)\n'
                '  (rect_delta 0.8 0) (drill 0.5) (layers "*.Cu") (net 1 "NET1")\n'
                '  (padstack (mode front_inner_back)\n'
                '    (layer "B.Cu" (shape trapezoid) (size 2.0 1.0) (rect_delta -0.8 0))))\n'
            )
            path = _write_board(tmp, pads_s, fp_at="10 10 0")
            pcb = parse_kicad_pcb(path)
            pad = pcb.footprints["JP1"].pads[0]
            # Union has 2 distinct outlines; per-layer has 1 each
            self.assertEqual(len(pad_copper_polygons(pad)), 2)
            self.assertEqual(len(pad_copper_polygons(pad, layer="F.Cu")), 1)
            self.assertEqual(len(pad_copper_polygons(pad, layer="B.Cu")), 1)

            # Same track at x=11.0, y=10.80 (w=0.2): CLEAN on F.Cu (tapered right edge y=10.1),
            # VIOLATION on B.Cu (flared right edge y=10.9 -> overlapping!)
            seg_f = Segment(start_x=11.0, start_y=10.80, end_x=12.0, end_y=10.80, width=0.2, layer="F.Cu", net_id=2)
            seg_b = Segment(start_x=11.0, start_y=10.80, end_x=12.0, end_y=10.80, width=0.2, layer="B.Cu", net_id=2)
            vf, _, _ = check_pad_segment_overlap(pad, seg_f, 0.2, ["F.Cu", "B.Cu"])
            vb, ovb, _ = check_pad_segment_overlap(pad, seg_b, 0.2, ["F.Cu", "B.Cu"])
            self.assertFalse(vf)
            self.assertTrue(vb)
            self.assertGreater(ovb, 0.2)

            # Obstacle map + cache stamp (11.0, 10.80) on B.Cu ONLY (not F.Cu), and block vias
            cfg = GridRouteConfig(track_width=0.2, clearance=0.2, via_size=0.5, via_drill=0.3,
                                  grid_step=0.05, layers=["F.Cu", "B.Cu"])
            coord = GridCoord(cfg.grid_step)
            obs = GridObstacleMap(2)
            b_cells = [set(), set()]
            b_vias = set()
            _add_pad_obstacle(obs, pad, coord, {"F.Cu": 0, "B.Cu": 1}, cfg,
                              blocked_cells=b_cells, blocked_vias=b_vias)
            c_cells, c_vias = [], []
            _collect_pad_obstacles(pad, coord, {"F.Cu": 0, "B.Cu": 1}, cfg, 0.0, c_cells, c_vias)
            cf = {(int(r[0]), int(r[1])) for a in c_cells for r in a if int(r[2]) == 0}
            cb = {(int(r[0]), int(r[1])) for a in c_cells for r in a if int(r[2]) == 1}
            g_right = coord.to_grid(11.0, 10.80)
            self.assertNotIn(g_right, b_cells[0])
            self.assertIn(g_right, b_cells[1])
            self.assertNotIn(g_right, cf)
            self.assertIn(g_right, cb)
            self.assertIn(g_right, b_vias)

            if os.path.exists(self.KICAD_PY):
                self._run_kicad_py(
                    f"import sys; sys.path.insert(0, {str(ROOT / 'py_router')!r}); "
                    "import pcbnew; from kicad_parser import build_pcb_data_from_board, pad_copper_polygons; "
                    f"b = pcbnew.LoadBoard({path!r}); d = build_pcb_data_from_board(b); "
                    "p = d.footprints['JP1'].pads[0]; "
                    "pf = pad_copper_polygons(p, layer='F.Cu'); pb = pad_copper_polygons(p, layer='B.Cu'); "
                    "assert len(pf) == 1 and len(pb) == 1; "
                    "assert max(pt[1] for pt in pf[0] if pt[0] > 10.5) < 10.2; "
                    "assert max(pt[1] for pt in pb[0] if pt[0] > 10.5) > 10.8"
                )

    def test_multilayer_padstack_per_layer_offset(self):
        """Codex R2 P1 #1: B.Cu trapezoid with +0.6mm X offset reaches x=+1.6 relative to hole."""
        with tempfile.TemporaryDirectory(prefix="wt7_off_") as tmp:
            pads_s = (
                '(pad "1" thru_hole trapezoid (at 0 0) (size 2.0 1.0)\n'
                '  (rect_delta 0.4 0) (drill 0.5) (layers "*.Cu") (net 1 "NET1")\n'
                '  (padstack (mode front_inner_back)\n'
                '    (layer "B.Cu" (shape trapezoid) (size 2.0 1.0) (rect_delta 0.4 0) (offset 0.6 0))))\n'
            )
            path = _write_board(tmp, pads_s, fp_at="10 10 0")
            pcb = parse_kicad_pcb(path)
            pad = pcb.footprints["JP1"].pads[0]
            # Back layer shifted +0.6mm -> right edge at 11.6mm; front edge stays at 11.0mm
            pf = pad_copper_polygons(pad, layer="F.Cu")[0]
            pb = pad_copper_polygons(pad, layer="B.Cu")[0]
            self.assertAlmostEqual(max(pt[0] for pt in pf), 11.0, places=5)
            self.assertAlmostEqual(max(pt[0] for pt in pb), 11.6, places=5)
            # Track at x=11.45 on B.Cu crosses the offset B.Cu copper -> MUST flag!
            seg_b = Segment(start_x=11.45, start_y=9.5, end_x=11.45, end_y=10.5, width=0.2, layer="B.Cu", net_id=2)
            vb, _, _ = check_pad_segment_overlap(pad, seg_b, 0.2, ["F.Cu", "B.Cu"])
            self.assertTrue(vb)

            if os.path.exists(self.KICAD_PY):
                self._run_kicad_py(
                    f"import sys; sys.path.insert(0, {str(ROOT / 'py_router')!r}); "
                    "import pcbnew; from kicad_parser import build_pcb_data_from_board, pad_copper_polygons; "
                    f"b = pcbnew.LoadBoard({path!r}); d = build_pcb_data_from_board(b); "
                    "p = d.footprints['JP1'].pads[0]; "
                    "pb = pad_copper_polygons(p, layer='B.Cu')[0]; "
                    "assert abs(max(pt[0] for pt in pb) - 11.6) < 1e-4, pb"
                )

    def test_mixed_custom_and_trapezoid_padstack(self):
        """Codex R2 P1 #2: mixed custom-front + trapezoid-back stack keeps BOTH copper outlines."""
        with tempfile.TemporaryDirectory(prefix="wt7_mix_") as tmp:
            pads_s = (
                '(pad "1" thru_hole custom (at 0 0) (size 0.5 0.5) (drill 0.3) (layers "*.Cu") (net 1 "NET1")\n'
                '  (primitives (gr_rect (start -1.0 -0.2) (end 1.0 0.2) (width 0) (fill yes)))\n'
                '  (padstack (mode front_inner_back)\n'
                '    (layer "B.Cu" (shape trapezoid) (size 2.0 1.0) (rect_delta 0.4 0))))\n'
            )
            path = _write_board(tmp, pads_s, fp_at="10 10 0")
            pcb = parse_kicad_pcb(path)
            pad = pcb.footprints["JP1"].pads[0]
            # Union includes custom primitive AND B.Cu trapezoid flare (y=10.7 at x=9.0)
            self.assertAlmostEqual(point_to_pad_distance(9.0, 10.65, pad), 0.0, places=5)
            seg_b = Segment(start_x=8.5, start_y=10.80, end_x=9.5, end_y=10.80, width=0.2, layer="B.Cu", net_id=2)
            vb, _, _ = check_pad_segment_overlap(pad, seg_b, 0.2, ["F.Cu", "B.Cu"])
            self.assertTrue(vb)

    def test_footprint_at_pose_updates_trapezoid_and_paste_aperture(self):
        """Codex R1 P1 #3 & R2 P2 #5: footprint_at_pose + paste_apertures matches fresh destination parse."""
        with tempfile.TemporaryDirectory(prefix="wt7_pose_") as tmp:
            pads_s = (
                '(pad "1" smd trapezoid (at 1 0 0) (size 2.0 1.0) '
                '(rect_delta 0.4 0) (solder_paste_margin 0.15) '
                '(layers "F.Cu" "F.Paste") (net 1 "NET1"))\n'
            )
            p_orig = _write_board(tmp, pads_s, fp_at="10 10 0", fname="orig.kicad_pcb")
            pcb_orig = parse_kicad_pcb(p_orig)
            fp_moved = footprint_at_pose(pcb_orig.footprints["JP1"], (20.0, 15.0, 90.0))
            moved_pad = fp_moved.pads[0]

            pads_s_dest = (
                '(pad "1" smd trapezoid (at 1 0 90) (size 2.0 1.0) '
                '(rect_delta 0.4 0) (solder_paste_margin 0.15) '
                '(layers "F.Cu" "F.Paste") (net 1 "NET1"))\n'
            )
            p_dest = _write_board(tmp, pads_s_dest, fp_at="20 15 90", fname="dest.kicad_pcb")
            pcb_dest = parse_kicad_pcb(p_dest)
            dest_fp = pcb_dest.footprints["JP1"]
            dest_pad = dest_fp.pads[0]

            self._assert_pts_close(pad_copper_polygons(moved_pad)[0], pad_copper_polygons(dest_pad)[0])
            # Paste aperture AFTER footprint_at_pose turn matches fresh destination aperture!
            ap_moved = pad_aperture(moved_pad, fp_moved, pcb_orig.board_info, "F.Paste")
            ap_dest = pad_aperture(dest_pad, dest_fp, pcb_dest.board_info, "F.Paste")
            self._assert_pts_close(
                pad_copper_polygons(ap_moved.shape_pad)[0],
                pad_copper_polygons(ap_dest.shape_pad)[0],
            )
            target = Pad(
                component_ref="R1", pad_number="1", global_x=20.7, global_y=15.0,
                local_x=0.0, local_y=0.0, size_x=0.2, size_y=0.2, shape="rect",
                layers=["F.Cu"], net_id=2, net_name="NET2", pad_type="smd",
            )
            viol, _ov, _pt = check_pad_pad_overlap(moved_pad, target, 0.2, ["F.Cu", "B.Cu"])
            self.assertTrue(viol)

    def test_pad_copper_polygons_respects_strict_slots_proxy(self):
        class _StrictProxy:
            __slots__ = ("shape", "polygons")

            def __init__(self, shape, polygons=None):
                self.shape = shape
                self.polygons = polygons

        self.assertIsNone(pad_copper_polygons(_StrictProxy("rect")))
        self.assertIsNone(pad_copper_polygons(_StrictProxy("roundrect")))
        self.assertIsNone(pad_copper_polygons(_StrictProxy("trapezoid")))


class TestTrapezoidObstaclesAndDRC(unittest.TestCase):
    """Exact trapezoid obstacle blocking (map + cache), paste apertures, and DRC grading."""

    def _make_trap_pad(self):
        return Pad(
            component_ref="JP1",
            pad_number="1",
            global_x=10.0,
            global_y=10.0,
            local_x=0.0,
            local_y=0.0,
            size_x=2.0,
            size_y=1.8,
            shape="trapezoid",
            layers=["F.Cu", "F.Paste"],
            net_id=1,
            net_name="NET1",
            rotation=0.0,
            pad_type="smd",
            rect_rotation=0.0,
            rect_delta=(0.8, 0.0),
            trapezoid_layer_specs=(("", 2.0, 1.0, 0.8, 0.0, 0.0, 0.0),),
            _trapezoid_unrot_bbox=(2.0, 1.8),
        )

    def test_obstacle_map_and_cache_exact_trapezoid_blocking(self):
        pad = self._make_trap_pad()
        config = GridRouteConfig(
            track_width=0.2,
            clearance=0.2,
            via_size=0.5,
            via_drill=0.3,
            grid_step=0.05,
            layers=["F.Cu", "B.Cu"],
        )
        coord = GridCoord(config.grid_step)

        obs = GridObstacleMap(2)
        blocked_cells = [set(), set()]
        blocked_vias = set()
        _add_pad_obstacle(obs, pad, coord, {"F.Cu": 0, "B.Cu": 1}, config,
                          blocked_cells=blocked_cells, blocked_vias=blocked_vias)

        c_cells_list = []
        c_vias_list = []
        _collect_pad_obstacles(pad, coord, {"F.Cu": 0, "B.Cu": 1}, config, 0.0, c_cells_list, c_vias_list)
        cache_fcu = {(int(r[0]), int(r[1])) for arr in c_cells_list for r in arr if int(r[2]) == 0}
        cache_vias = {(int(r[0]), int(r[1])) for arr in c_vias_list for r in arr}

        g_flare = coord.to_grid(9.0, 11.05)
        self.assertIn(g_flare, blocked_cells[0])
        self.assertIn(g_flare, cache_fcu)
        self.assertIn(g_flare, blocked_vias)
        self.assertIn(g_flare, cache_vias)

        g_taper = coord.to_grid(11.0, 10.80)
        self.assertNotIn(g_taper, blocked_cells[0])
        self.assertNotIn(g_taper, cache_fcu)
        self.assertNotIn(g_taper, blocked_vias)
        self.assertNotIn(g_taper, cache_vias)

        self.assertEqual(blocked_cells[0], cache_fcu)
        self.assertEqual(blocked_vias, cache_vias)

        vk = _pad_via_keepout_cells(pad, coord, config)
        vk_set = {(int(r[0]), int(r[1])) for r in vk}
        self.assertIn(g_flare, vk_set)
        self.assertNotIn(g_taper, vk_set)

        res = _pad_dist_le_batch(np.array([9.0, 11.0]), np.array([11.05, 10.80]), pad, 0.30)
        self.assertTrue(bool(res[0]))
        self.assertFalse(bool(res[1]))

        config_sn = GridRouteConfig(
            track_width=0.2,
            clearance=0.2,
            via_size=0.5,
            via_drill=0.3,
            grid_step=0.05,
            layers=["F.Cu", "B.Cu"],
            same_net_pad_clearance=0.2,
        )
        sn_cells = same_net_pad_via_keepout_cells(None, 1, config_sn, pads=[pad], apertures=[])
        sn_set = {(int(r[0]), int(r[1])) for r in sn_cells}
        self.assertIn(g_flare, sn_set)
        self.assertNotIn(g_taper, sn_set)

    def test_paste_aperture_expansion_and_negative_ratio(self):
        """Codex R1 P2 #5 & R2 P2 #4: positive margin expands and negative ratio never over-shrinks."""
        with tempfile.TemporaryDirectory(prefix="wt7_paste_") as tmp:
            pads_s = (
                '(pad "1" smd trapezoid (at 0 0) (size 2.0 1.0) '
                '(rect_delta 0.4 0) (solder_paste_margin 0.15) '
                '(layers "F.Cu" "F.Paste") (net 1 "NET1"))\n'
                '(pad "2" smd trapezoid (at 5 0) (size 2.0 1.0) '
                '(rect_delta 0.4 0) (solder_paste_margin_ratio -0.1) '
                '(layers "F.Cu" "F.Paste") (net 1 "NET1"))\n'
            )
            path = _write_board(tmp, pads_s, fp_at="10 10 0")
            pcb = parse_kicad_pcb(path)
            fp = pcb.footprints["JP1"]
            p1, p2 = fp.pads[0], fp.pads[1]

            # Positive absolute margin +0.15mm
            ap1 = pad_aperture(p1, fp, pcb.board_info, "F.Paste")
            self.assertIsNotNone(ap1)
            self.assertAlmostEqual(point_to_pad_distance(9.0, 10.80, p1), 0.10, places=5)
            self.assertAlmostEqual(point_to_pad_distance(9.0, 10.80, ap1.shape_pad), 0.0, places=5)
            coord = GridCoord(0.05)
            cells = _aperture_keepout_cells(ap1, coord, 0.05)
            self.assertIn(coord.to_grid(9.0, 10.80), {(int(r[0]), int(r[1])) for r in cells})

            # Negative ratio -0.1 on 2.0x1.0 (rect_delta 0.4, 0): KiCad shrinks y by -0.10mm
            # (from 10.70 to 10.60 at x=14.2), NOT -0.14mm (10.56)! So (14.2, 10.58) MUST stay inside paste!
            ap2 = pad_aperture(p2, fp, pcb.board_info, "F.Paste")
            self.assertIsNotNone(ap2)
            poly2 = pad_copper_polygons(ap2.shape_pad)[0]
            self.assertAlmostEqual(max(pt[1] for pt in poly2), 10.60, places=5)
            self.assertAlmostEqual(point_to_pad_distance(14.2, 10.58, ap2.shape_pad), 0.0, places=5)

    def test_rotated_near_triangle_bbox_guards_unowned_beautify_consumers(self):
        """DoroidOscillo 135-deg near-triangle trapezoid: enclosing bbox covers flared corner."""
        with tempfile.TemporaryDirectory(prefix="wt7_edge_") as tmp:
            pads_s = (
                '(pad "EDGE" smd trapezoid (at 0 0 135) (size 0.3 0.3) '
                '(rect_delta 0.29999 0) (layers "F.Cu"))\n'
            )
            path = _write_board(tmp, pads_s, fp_at="125.5 126.1 0")
            pcb = parse_kicad_pcb(path)
            pad = pcb.footprints["JP1"].pads[0]
            self.assertGreaterEqual(pad.size_y / 2.0, 0.318)
            seg = Segment(start_x=124.5, start_y=126.6, end_x=127.0, end_y=126.6,
                          width=0.2, layer="F.Cu", net_id=1)
            viol, ov, _ = check_pad_segment_overlap(pad, seg, 0.15, ["F.Cu", "B.Cu"])
            self.assertTrue(viol)
            self.assertAlmostEqual(ov, 0.0682, places=3)

    def test_check_drc_exact_trapezoid_and_crossing_short_and_cache_invalidation(self):
        pad = self._make_trap_pad()
        layers = ["F.Cu", "B.Cu"]

        expected_slanted = 0.70 / math.hypot(1.0, 0.4)
        self.assertAlmostEqual(point_to_pad_distance(9.0, 11.05, pad), 0.15, places=6)
        self.assertAlmostEqual(point_to_pad_distance(11.0, 10.80, pad), expected_slanted, places=6)

        d2 = _pad_dist_d2_proxy(np.array([9.0, 11.0]), np.array([11.05, 10.80]), pad)
        self.assertAlmostEqual(math.sqrt(float(d2[0])), 0.15, places=6)
        self.assertAlmostEqual(math.sqrt(float(d2[1])), expected_slanted, places=6)

        seg_flare = Segment(start_x=8.0, start_y=11.15, end_x=9.5, end_y=11.15, width=0.3, layer="F.Cu", net_id=2)
        viol, ov, _pt = check_pad_segment_overlap(pad, seg_flare, 0.2, layers)
        self.assertTrue(viol)
        self.assertAlmostEqual(ov, 0.10, places=5)

        seg_taper = Segment(start_x=11.0, start_y=10.60, end_x=12.0, end_y=10.60, width=0.2, layer="F.Cu", net_id=2)
        viol_t, _, _ = check_pad_segment_overlap(pad, seg_taper, 0.2, layers)
        self.assertFalse(viol_t)

        via_flare = Via(x=9.0, y=11.20, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
        v_viol, v_ov = check_pad_via_overlap(pad, via_flare, 0.2, layers)
        self.assertTrue(v_viol)
        self.assertAlmostEqual(v_ov, 0.15, places=5)

        via_taper = Via(x=11.0, y=10.70, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
        v_viol_t, _ = check_pad_via_overlap(pad, via_taper, 0.2, layers)
        self.assertFalse(v_viol_t)

        other_flare = Pad(
            component_ref="R1", pad_number="1", global_x=9.0, global_y=11.25,
            local_x=0.0, local_y=0.0, size_x=0.4, size_y=0.4, shape="rect",
            layers=["F.Cu"], net_id=2, net_name="NET2", pad_type="smd",
        )
        p_viol, p_ov, _ = check_pad_pad_overlap(pad, other_flare, 0.2, layers)
        self.assertTrue(p_viol)
        self.assertAlmostEqual(p_ov, 0.05, places=4)

        other_taper = Pad(
            component_ref="R2", pad_number="1", global_x=11.0, global_y=10.70,
            local_x=0.0, local_y=0.0, size_x=0.4, size_y=0.4, shape="rect",
            layers=["F.Cu"], net_id=2, net_name="NET2", pad_type="smd",
        )
        p_viol_t, _, _ = check_pad_pad_overlap(pad, other_taper, 0.2, layers)
        self.assertFalse(p_viol_t)

        # Codex R1 P1 #1 & R2 P2 #7: true 0.2x8 trapezoid (delta=3.2 -> y in [-5.6, +5.6], size_y=11.2)
        # crossed by thin 8x0.1 rect at (0.5, 3.0) slips between 8-per-side samples -> exact core gap catches it!
        thin_trap = Pad(
            component_ref="T1", pad_number="1", global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.2, size_y=11.2, shape="trapezoid",
            layers=["F.Cu"], net_id=1, net_name="NET1", pad_type="smd",
            rect_delta=(3.2, 0.0), trapezoid_layer_specs=(("", 0.2, 8.0, 3.2, 0.0, 0.0, 0.0),),
            _trapezoid_unrot_bbox=(0.2, 11.2),
        )
        self.assertAlmostEqual(max(pt[1] for pt in pad_copper_polygons(thin_trap)[0]), 5.6, places=5)
        thin_rect = Pad(
            component_ref="T2", pad_number="1", global_x=0.5, global_y=3.0,
            local_x=0.0, local_y=0.0, size_x=8.0, size_y=0.1, shape="rect",
            layers=["F.Cu"], net_id=2, net_name="NET2", pad_type="smd",
        )
        c_viol, c_ov, _c_pt = check_pad_pad_overlap(thin_trap, thin_rect, 0.1, layers)
        self.assertTrue(c_viol)
        self.assertAlmostEqual(c_ov, 0.1, places=5)

        hx, hy = SpatialIndex._pad_half_extents(pad)
        self.assertGreaterEqual(hx, 1.0 - 1e-6)
        self.assertGreaterEqual(hy, 0.9 - 1e-6)

        # Codex R1 P2 #6: in-place mutation of a polygon ring invalidates _PAD_PERIMETER_CACHE
        ring = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]
        mut_pad = Pad(
            component_ref="M1", pad_number="1", global_x=0.5, global_y=0.5,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape="trapezoid",
            layers=["F.Cu"], net_id=1, net_name="NET1", pad_type="smd",
            trapezoid_polygons=[ring],
        )
        fp1 = _pad_perimeter_fingerprint(mut_pad)
        xa1, ya1, _ = _pad_perimeter_array(mut_pad)
        self.assertAlmostEqual(float(ya1.max()), 1.0, places=6)
        ring[2] = [1.0, 2.5]
        ring[3] = [0.0, 2.5]
        fp2 = _pad_perimeter_fingerprint(mut_pad)
        self.assertNotEqual(fp1, fp2)
        xa2, ya2, _ = _pad_perimeter_array(mut_pad)
        self.assertAlmostEqual(float(ya2.max()), 2.5, places=6)


class TestHmModRpiRtcRegression(unittest.TestCase):
    """End-to-end regression on hm-mod-rpi-rtc (sole remaining newdrcb DRC failure)."""

    BOARD_DIR = Path("/Users/user/krt-bench/pcbench/newdrcb/hm-mod-rpi-rtc_hm-mod-rpi-rtc")
    KICAD_CLI = "/Applications/KiCad/KiCad.app/Contents/MacOS/kicad-cli"
    KICAD_PY = "/Applications/KiCad/KiCad.app/Contents/Frameworks/Python.framework/Versions/Current/bin/python3"

    def test_hm_mod_rpi_rtc_clean_drc_and_kicad_pass(self):
        src_pcb = self.BOARD_DIR / "processed_v9_guide_v3_unrouted.kicad_pcb"
        if not src_pcb.exists():
            self.skipTest(f"Held-out board not present: {src_pcb}")

        pcb = parse_kicad_pcb(str(src_pcb))
        jp1_pad2 = [p for p in pcb.footprints["JP1"].pads if p.pad_number == "2"][0]
        self.assertEqual(jp1_pad2.shape, "trapezoid")
        self.assertEqual(jp1_pad2.rect_delta, (0.4, 0.0))
        bad_seg = Segment(start_x=174.005, start_y=122.5, end_x=155.0, end_y=122.5,
                          width=0.3, layer="F.Cu", net_id=99)
        viol, ov, _ = check_pad_segment_overlap(jp1_pad2, bad_seg, 0.2, ["F.Cu", "B.Cu"])
        self.assertTrue(viol)
        self.assertAlmostEqual(ov, 0.085, places=4)

        with tempfile.TemporaryDirectory(prefix="wt7_hm_mod_") as tmp:
            in_pcb = os.path.join(tmp, "in.kicad_pcb")
            shutil.copy2(src_pcb, in_pcb)
            out_pcb = os.path.join(tmp, "out.kicad_pcb")
            src_pro = self.BOARD_DIR / "processed_v9_guide_v3.kicad_pro"
            if src_pro.exists():
                shutil.copy2(src_pro, os.path.join(tmp, "in.kicad_pro"))

            r = subprocess.run(
                [sys.executable, str(ROOT / "py_router" / "route.py"), in_pcb, out_pcb],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 0, f"route.py failed:\n{r.stdout[-1000:]}\n{r.stderr[-500:]}")

            r_drc = subprocess.run(
                [sys.executable, str(ROOT / "py_router" / "check_drc.py"), out_pcb],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_drc.returncode, 0, f"check_drc.py failed:\n{r_drc.stdout[-1000:]}")

            if os.path.exists(self.KICAD_CLI) and os.path.exists(self.KICAD_PY):
                fill_code = (
                    "import sys, pcbnew; "
                    "b = pcbnew.LoadBoard(sys.argv[1]); "
                    "zs = b.Zones(); "
                    "f = pcbnew.ZONE_FILLER(b); "
                    "f.Fill(zs) if len(zs) else None; "
                    "b.Save(sys.argv[1])"
                )
                fr = subprocess.run([self.KICAD_PY, "-c", fill_code, out_pcb],
                                    capture_output=True, text=True, check=False)
                self.assertEqual(fr.returncode, 0, fr.stderr)

                drc_json = os.path.join(tmp, "kicad_drc.json")
                dr = subprocess.run(
                    [self.KICAD_CLI, "pcb", "drc", "--severity-error", "--format", "json",
                     "--units", "mm", "--output", drc_json, out_pcb],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(dr.returncode, 0, dr.stderr)
                with open(drc_json, encoding="utf-8") as _f:
                    report = json.load(_f)
                self.assertEqual(len(report.get("violations", [])), 0, report.get("violations"))
                self.assertEqual(len(report.get("unconnected_items", [])), 0, report.get("unconnected_items"))


if __name__ == "__main__":
    unittest.main()

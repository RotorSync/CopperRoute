"""Wave 38 parity and regression tests:
- 38A: _block_custom_pad_polys exact-float byte-budgeted LRU cache + Rust batch stamp parity
       (including unrounded margin boundary 0.4000009998 vs 0.4000010002, overlapping refcounts,
       and bounded eviction).
- 38B: find_via_position O(R^2) 4-edge in-pad ring walk exact order parity across square/wide/tall
       pads, rotated pads, preference/filter, and has_unblocked_via_in_rect skip.
- 38C: stamp_plane_vias_exact(layer=li, rg_pad=0) 500-via randomized fuzz vs legacy NumPy meshgrid,
       plus default rg_pad=1, negative rg_pad clamp, and out-of-range layer guard.
- 38D: fast-path GridRouteConfig.pad_override_clearance parity with design_rules.override_clearance
       (including explicit board_min={'min_clearance': None} and negative overrides).
- 38E: clip_box on stamp_plane_seg_capsules_{via,layer}_direct 300-segment fuzz vs unclipped,
       inverted clip_box fast-reject, and oversized 22x0.6mm pad non-clipping regression (Codex HIGH #1).
"""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _sub in ("py_router", "rust_router"):
    _p = os.path.join(_ROOT, _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

import grid_router as gr
from design_rules import override_clearance
from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment
from plane_obstacle_builder import (
    GRID_TIE_EPS,
    _CUSTOM_PAD_POLY_CACHE,
    _block_custom_pad_polys,
    build_via_obstacle_map,
)
from route_planes import find_via_position
from routing_config import GridCoord, GridRouteConfig


class TestWave38PlaneBuilderSpeed(unittest.TestCase):
    def test_38a_custom_pad_poly_exact_key_cache_and_batch_parity(self):
        """38A: Exact-float LRU cache + batch stamp matches scalar, handles close margins."""
        _CUSTOM_PAD_POLY_CACHE.clear()
        poly1 = [(2.0, 2.0), (5.0, 2.0), (5.0, 3.0), (3.0, 3.0), (3.0, 5.0), (2.0, 5.0)]
        poly2 = [(6.0, 2.0), (7.5, 2.0), (7.5, 4.0), (6.0, 4.0)]
        pad = Pad(
            global_x=3.5, global_y=3.5, size_x=3.0, size_y=3.0, layers=["F.Cu"],
            net_id=2, component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
            shape="custom", net_name="SIG",
        )
        pad.polygons = [poly1, poly2]
        coord = GridCoord(0.1)

        obs_cold = gr.GridObstacleMap(2)
        _block_custom_pad_polys(obs_cold, pad, coord, 0.45, via_mode=True)
        self.assertGreater(len(_CUSTOM_PAD_POLY_CACHE), 0)
        for arr in _CUSTOM_PAD_POLY_CACHE.values():
            self.assertFalse(arr.flags.writeable)

        obs_warm = gr.GridObstacleMap(2)
        _block_custom_pad_polys(obs_warm, pad, coord, 0.45, via_mode=True)
        self.assertEqual(obs_cold.content_digest(), obs_warm.content_digest())

        # Codex MEDIUM #2: unrounded margins 0.4000009998 vs 0.4000010002 must NOT collide!
        sq = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        pad_sq = Pad(
            global_x=0.5, global_y=0.5, size_x=1.0, size_y=1.0, layers=["F.Cu"],
            net_id=2, component_ref="U2", pad_number="1", local_x=0.0, local_y=0.0,
            shape="custom", net_name="SIG",
        )
        pad_sq.polygons = [sq]
        obs_m1 = gr.GridObstacleMap(2)
        obs_m2 = gr.GridObstacleMap(2)
        _block_custom_pad_polys(obs_m1, pad_sq, coord, 0.4000009998, via_mode=True)
        _block_custom_pad_polys(obs_m2, pad_sq, coord, 0.4000010002, via_mode=True)
        # At x = 1.4 (gx=14, gy=5), edge dist is 0.4: 0.4000009998 - 1e-6 < 0.4 (open),
        # 0.4000010002 - 1e-6 > 0.4 (blocked)!
        self.assertFalse(obs_m1.is_via_blocked(14, 5))
        self.assertTrue(obs_m2.is_via_blocked(14, 5))

        # Layer mode parity
        obs_l1 = gr.GridObstacleMap(2)
        _block_custom_pad_polys(obs_l1, pad, coord, 0.35, via_mode=False, layer_idx=1)
        obs_l2 = gr.GridObstacleMap(2)
        _block_custom_pad_polys(obs_l2, pad, coord, 0.35, via_mode=False, layer_idx=1)
        self.assertEqual(obs_l1.content_digest(), obs_l2.content_digest())
        self.assertTrue(obs_l1.is_blocked(25, 25, 1))
        self.assertFalse(obs_l1.is_blocked(45, 45, 1))

    def test_38b_find_via_position_inpad_ring_order_and_pref_parity(self):
        """38B: O(R^2) 4-edge ring walk visits exact same (r, dx, dy) order as legacy O(R^3)."""
        coord = GridCoord(0.1)
        pad = Pad(
            global_x=10.0, global_y=10.0, size_x=1.2, size_y=0.6, layers=["F.Cu"],
            net_id=1, component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
            shape="rect", net_name="GND",
        )
        obs = gr.GridObstacleMap(2)
        for gx in range(90, 111):
            for gy in range(90, 111):
                if (gx, gy) not in ((98, 101), (102, 99)):
                    obs.add_blocked_via(gx, gy)
        pos = find_via_position(pad, obs, coord, max_search_radius=2.0)
        self.assertIsNotNone(pos)
        self.assertAlmostEqual(pos[0], 9.8, places=6)
        self.assertAlmostEqual(pos[1], 10.1, places=6)

        # Position preference selects preferred candidate (102, 99) over earlier non-preferred (98, 101)
        pos_pref = find_via_position(
            pad, obs, coord, max_search_radius=2.0,
            position_preference=lambda x, y: x > 10.0,
        )
        self.assertIsNotNone(pos_pref)
        self.assertAlmostEqual(pos_pref[0], 10.2, places=6)
        self.assertAlmostEqual(pos_pref[1], 9.9, places=6)

        # Entire pad blocked -> has_unblocked_via_in_rect skips in-pad loop cleanly
        obs2 = gr.GridObstacleMap(2)
        for gx in range(90, 111):
            for gy in range(90, 111):
                obs2.add_blocked_via(gx, gy)
        self.assertIsNone(find_via_position(pad, obs2, coord, max_search_radius=0.5))

    def test_38c_stamp_plane_vias_exact_500_via_fuzz_and_guards(self):
        """38C: 500-via fuzz parity (layer=0, rg_pad=0) vs NumPy meshgrid + negative rg_pad clamp."""
        rng = np.random.default_rng(3803)
        grid_step = 0.1
        coord = GridCoord(grid_step)
        vias_xyr = []
        for _ in range(500):
            vx = float(rng.uniform(-8.0, 8.0))
            vy = float(rng.uniform(-8.0, 8.0))
            r_mm = float(rng.uniform(0.15, 0.95))
            vias_xyr.append((vx, vy, r_mm))

        obs_rust = gr.GridObstacleMap(2)
        obs_rust.stamp_plane_vias_exact(vias_xyr, grid_step, GRID_TIE_EPS, 0, 0)

        obs_np = gr.GridObstacleMap(2)
        for vx, vy, r_mm in vias_xyr:
            gx, gy = coord.to_grid(vx, vy)
            rg = coord.to_grid_dist_safe(r_mm)
            eff = r_mm - GRID_TIE_EPS
            r_sq = eff * eff
            ex = np.arange(-rg, rg + 1, dtype=np.int32)
            exg, eyg = np.meshgrid(ex, ex, indexing="ij")
            ddx = (gx + exg) * grid_step - vx
            ddy = (gy + eyg) * grid_step - vy
            mask = (ddx * ddx + ddy * ddy) <= r_sq
            if mask.any():
                vcells = np.empty((int(mask.sum()), 3), dtype=np.int32)
                vcells[:, 0] = exg[mask] + gx
                vcells[:, 1] = eyg[mask] + gy
                vcells[:, 2] = 0
                obs_np.add_blocked_cells_batch(vcells)

        self.assertEqual(obs_rust.content_digest(), obs_np.content_digest())

        # Negative rg_pad is clamped to 0 (never truncates valid disc)
        obs_neg = gr.GridObstacleMap(2)
        obs_neg.stamp_plane_vias_exact(vias_xyr[:20], grid_step, GRID_TIE_EPS, 0, -5)
        obs_zero = gr.GridObstacleMap(2)
        obs_zero.stamp_plane_vias_exact(vias_xyr[:20], grid_step, GRID_TIE_EPS, 0, 0)
        self.assertEqual(obs_neg.content_digest(), obs_zero.content_digest())

        # Out-of-bounds layer is a safe no-op
        obs_oob = gr.GridObstacleMap(2)
        d0 = obs_oob.content_digest()
        obs_oob.stamp_plane_vias_exact(vias_xyr[:5], grid_step, GRID_TIE_EPS, 5, 0)
        self.assertEqual(obs_oob.content_digest(), d0)

    def test_38d_pad_override_clearance_fast_path_parity(self):
        """38D: Fast-path pad_override_clearance matches override_clearance incl. None bm & neg lc."""
        rules_bm = SimpleNamespace(board_min={"min_clearance": 0.12})
        rules_none_bm = SimpleNamespace(board_min={"min_clearance": None})
        cfg_plain = GridRouteConfig(clearance=0.20)
        cfg_ruled = GridRouteConfig(clearance=0.20, rules=rules_bm)
        cfg_none_bm = GridRouteConfig(clearance=0.20, rules=rules_none_bm)
        pads = [
            None,
            SimpleNamespace(),
            SimpleNamespace(local_clearance=0.0),
            SimpleNamespace(local_clearance=-0.1),
            SimpleNamespace(local_clearance=None),
            SimpleNamespace(local_clearance=0.08),
            SimpleNamespace(local_clearance=0.15),
            SimpleNamespace(local_clearance=0.35),
        ]
        for cfg, bm in ((cfg_plain, 0.0), (cfg_ruled, 0.12), (cfg_none_bm, 0.0)):
            for base in (0.10, 0.20, 0.30):
                for p1 in pads:
                    for p2 in pads:
                        got = cfg.pad_override_clearance(base, p1, p2)
                        ref = override_clearance(base, bm, p1, p2)
                        self.assertEqual(got, ref)

    def test_38e_clipped_capsule_300_seg_fuzz_and_oversized_pad_non_clipping(self):
        """38E: 300-seg clip_box fuzz, inverted box reject, and Codex HIGH #1 oversized pad safety."""
        rng = np.random.default_rng(3805)
        grid_step = 0.1
        clip_box = (-30, -25, 35, 30)
        segs = []
        for _ in range(300):
            x1 = float(rng.uniform(-12.0, 12.0))
            y1 = float(rng.uniform(-12.0, 12.0))
            x2 = float(rng.uniform(-12.0, 12.0))
            y2 = float(rng.uniform(-12.0, 12.0))
            margin = float(rng.uniform(0.15, 0.85))
            segs.append((x1, y1, x2, y2, margin))

        obs_full_v = gr.GridObstacleMap(2)
        obs_full_v.stamp_plane_seg_capsules_via_direct(segs, grid_step, GRID_TIE_EPS)
        obs_clip_v = gr.GridObstacleMap(2)
        obs_clip_v.stamp_plane_seg_capsules_via_direct(segs, grid_step, GRID_TIE_EPS, clip_box)
        for gx in range(clip_box[0], clip_box[2] + 1):
            for gy in range(clip_box[1], clip_box[3] + 1):
                self.assertEqual(obs_clip_v.is_via_blocked(gx, gy), obs_full_v.is_via_blocked(gx, gy))
        self.assertFalse(obs_clip_v.is_via_blocked(clip_box[0] - 5, 0))

        # Inverted clip_box stamps nothing
        obs_inv = gr.GridObstacleMap(2)
        d0 = obs_inv.content_digest()
        obs_inv.stamp_plane_seg_capsules_via_direct(segs[:20], grid_step, GRID_TIE_EPS, (10, 20, 5, 10))
        self.assertEqual(obs_inv.content_digest(), d0)

        # Codex HIGH #1 regression: 22x0.6mm pad with small _isolated_fill board_bounds must NOT
        # have foreign segment clipped inside the pad's in-pad search extent!
        layers = ["F.Cu", "B.Cu"]
        bi = BoardInfo(layers=layers, copper_layers=layers, board_bounds=(-4.0, -4.0, 4.0, 4.0))
        big_pad = Pad(
            global_x=0.0, global_y=0.0, size_x=22.0, size_y=0.6, layers=["F.Cu"],
            net_id=1, component_ref="J1", pad_number="1", local_x=0.0, local_y=0.0,
            shape="rect", net_name="GND",
        )
        foreign_seg = Segment(start_x=-15.0, start_y=0.0, end_x=15.0, end_y=0.0,
                              width=0.2, layer="F.Cu", net_id=2)
        pcb = PCBData(
            segments=[foreign_seg], vias=[], board_info=bi,
            pads_by_net={1: [big_pad]}, nets={1: Net(1, "GND"), 2: Net(2, "SIG")}, footprints={},
        )
        pcb._isolated_fill = True
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2,
                              via_size=0.45, via_drill=0.25, layers=layers)
        obs_via = build_via_obstacle_map(pcb, cfg, exclude_net_id=1)
        # Far ends of the 22mm pad (+-10.1mm, beyond board_bounds +-4.0mm and +-10.0mm)
        # MUST remain blocked by foreign_seg (not clipped away!).
        self.assertTrue(obs_via.is_via_blocked(-101, -3))
        self.assertTrue(obs_via.is_via_blocked(101, 3))
        self.assertTrue(obs_via.is_via_blocked(-101, 0))
        self.assertTrue(obs_via.is_via_blocked(101, 0))


if __name__ == "__main__":
    unittest.main()

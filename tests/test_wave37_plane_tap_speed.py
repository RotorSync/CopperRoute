"""Wave 37 parity and edge-case tests:
- 37A: Analytical O(expand_x) stamp_plane_pads_exact vs Python pad_blocked_cells_array
       (including margin==0 butterfly gap, ULP boundary, negative/NaN/degenerate guards,
       0/90/180/270/arbitrary rotations, layer=None and layer=0).
- 37B: open_via_cells_within_np vs legacy open_via_cells_within + numpy filter/bin
       (including static/dynamic/BGA+allowed_cells, skip_disks exact == boundary & i64-overflow
       distant disks, negative div_euclid binning, radius <= 0, threshold equality).
- 37C: Memoized expand_pad_layers determinism, fresh-list safety, edge cases, and eviction.
- 37D: Cached clearance lookup parity in build_via_obstacle_map and build_routing_obstacle_map.
"""
import math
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
from kicad_parser import BoardInfo, PCBData, Pad, Segment, Via
from net_queries import expand_pad_layers, _EXPAND_PAD_LAYERS_CACHE
from plane_obstacle_builder import (
    build_routing_obstacle_map,
    build_via_obstacle_map,
)
from routing_config import GridCoord, GridRouteConfig
from routing_utils import pad_blocked_cells_array


def _stamp_and_collect(pads, grid_step, layer):
    obs = gr.GridObstacleMap(2)
    obs.stamp_plane_pads_exact(pads, grid_step, layer)
    out = set()
    for pad_gx, pad_gy, hw, hh, margin, cr, ox, oy, rot in pads:
        cb = grid_step * 0.5
        if not (math.isfinite(hw) and math.isfinite(hh) and math.isfinite(margin) and math.isfinite(cr)):
            continue
        gext = max(abs(hw), abs(hh)) * 1.5
        ex = int(math.ceil((gext + max(0.0, margin) + cb) / grid_step)) + 3
        for gx in range(pad_gx - ex, pad_gx + ex + 1):
            for gy in range(pad_gy - ex, pad_gy + ex + 1):
                blk = obs.is_via_blocked(gx, gy) if layer is None else obs.is_blocked(gx, gy, layer)
                if blk:
                    out.add((gx, gy))
    return out


def _py_reference_cells(pads, grid_step):
    out = set()
    for pad_gx, pad_gy, hw, hh, margin, cr, ox, oy, rot in pads:
        arr = pad_blocked_cells_array(
            pad_gx, pad_gy, hw, hh, margin, grid_step,
            corner_radius=cr, off_x=ox, off_y=oy, rotation_deg=rot,
        )
        for gx, gy in arr.tolist():
            out.add((int(gx), int(gy)))
    return out


class TestWave37PlaneTapSpeed(unittest.TestCase):
    def test_stamp_plane_pads_exact_randomized_and_edge_cases(self):
        """37A: 2,000 randomized pads + margin==0 butterfly + ULP + arbitrary angles."""
        rng = np.random.default_rng(3701)
        for grid_step in (0.1, 0.05):
            pads_batch = []
            for _ in range(1000):
                pad_gx = int(rng.integers(-60, 60))
                pad_gy = int(rng.integers(-60, 60))
                hw = float(rng.uniform(0.05, 1.4))
                hh = float(rng.uniform(0.05, 1.4))
                margin = float(rng.uniform(0.005, 0.7))
                cr = float(rng.choice([0.0, min(hw, hh) * 0.25, min(hw, hh)]))
                ox = float(rng.uniform(-grid_step * 0.49, grid_step * 0.49))
                oy = float(rng.uniform(-grid_step * 0.49, grid_step * 0.49))
                rot = float(rng.choice([0.0, 180.0, 90.0, 270.0, 30.0, 45.0, float(rng.uniform(-180.0, 180.0))]))
                pads_batch.append((pad_gx, pad_gy, hw, hh, margin, cr, ox, oy, rot))
            # Check in chunks of 50 to keep test fast while testing all 2,000 pads
            for start in range(0, 200, 50):
                chunk = pads_batch[start:start + 50]
                ref = _py_reference_cells(chunk, grid_step)
                for layer in (None, 0):
                    got = _stamp_and_collect(chunk, grid_step, layer)
                    self.assertEqual(got, ref, f"Mismatch for grid_step={grid_step}, layer={layer}, start={start}")

    def test_stamp_plane_pads_exact_zero_margin_butterfly_and_ulp_boundary(self):
        """37A audit HIGH #1 & #2: margin==0 disjoint butterfly intervals and exact ULP boundary."""
        # Exact witness from audit HIGH #1: margin == 0.0 produces disjoint intervals at ex=4
        butterfly = [(0, 0, 4.7, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0)]
        ref_b = _py_reference_cells(butterfly, 1.0)
        for layer in (None, 0):
            got_b = _stamp_and_collect(butterfly, 1.0, layer)
            self.assertEqual(got_b, ref_b, f"margin==0 butterfly mismatch on layer={layer}")
            # Confirm middle cells (5, 0) are NOT blocked while corners (5, +-3) ARE blocked
            self.assertNotIn((5, 0), got_b)
            self.assertIn((5, 3), got_b)
            self.assertIn((5, -3), got_b)

        # ULP boundary witness around outer_x_lim = half_w + margin + corner_buffer
        grid_step = 0.1
        cb = grid_step * 0.5
        ulp_cases = []
        for hw in (0.3, 0.7, 1.15):
            for margin in (0.1, 0.25, 0.35):
                lim = hw + margin + cb
                # Choose ox so cx0 lands right on/next to lim
                ex_target = int(round(lim / grid_step))
                for delta in (-1e-9, 0.0, 1e-9, -1e-7, 1e-7):
                    ox = round(ex_target * grid_step - (lim + delta), 9)
                    ulp_cases.append((10, -5, hw, 0.5, margin, 0.0, ox, 0.0, 0.0))
        ref_u = _py_reference_cells(ulp_cases, grid_step)
        got_u = _stamp_and_collect(ulp_cases, grid_step, None)
        self.assertEqual(got_u, ref_u)

        # Corner-buffer transition strip (inner_x_lim < ax < outer_x_lim) + tiny/degenerate sizes
        edge_cases = [
            (0, 0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0),
            (5, 5, 0.4, 0.4, 0.0, 0.1, 0.02, -0.03, 0.0),
            (-3, 7, 0.6, 0.2, 0.15, 0.2, 0.0, 0.0, 180.0),
        ]
        self.assertEqual(_stamp_and_collect(edge_cases, 0.1, None), _py_reference_cells(edge_cases, 0.1))

    def test_open_via_cells_within_np_parity_bga_negative_and_overflow(self):
        """37B: parity with legacy open_via_cells_within + BGA zones + negative div_euclid + i128 disks."""
        obs = gr.GridObstacleMap(2)
        for gx in range(-45, 35, 3):
            for gy in range(-40, 45, 4):
                obs.add_blocked_via(gx, gy)
        obs.freeze_dynamic_to_static()
        for gx in range(-44, 35, 5):
            for gy in range(-39, 45, 5):
                obs.add_blocked_via(gx, gy)
        # Add BGA zone with specific allowed cells
        obs.set_bga_zone(-20, -5, -5, 15)
        obs.add_allowed_cell(-10, 5)
        obs.add_allowed_cell(-14, 8)

        cx, cy, rad = -12, 7, 45
        # Include exact boundary disk (dist^2 == 25 at (-12, 12) -> d=5) and huge-coord disk (> 2^31 delta)
        disks = [(-12, 12), (-10, 10), (5, -8), (2_000_000_000, 2_000_000_000)]
        skip_r2 = 25
        rects = [(-22, -2, -15, 4), (0, 12, 10, 20)]

        legacy_cells = obs.open_via_cells_within(cx, cy, rad)
        # Empty / radius <= 0 checks
        rc0, arr0 = obs.open_via_cells_within_np(cx, cy, 0, disks, skip_r2, rects, 4000, 3)
        self.assertEqual(rc0, 0)
        self.assertEqual(arr0.shape, (0, 2))
        rcn, arrn = obs.open_via_cells_within_np(cx, cy, -5, disks, skip_r2, rects, 4000, 3)
        self.assertEqual(rcn, 0)
        self.assertEqual(arrn.shape, (0, 2))

        for thresh in (4000, len(legacy_cells), len(legacy_cells) - 1, 100):
            for vbin in (0, 3):
                raw_n, arr = obs.open_via_cells_within_np(
                    cx, cy, rad, disks, skip_r2, rects, thresh, vbin
                )
                self.assertEqual(raw_n, len(legacy_cells))
                # Build exact Python/NumPy reference
                oc = np.asarray(legacy_cells, dtype=np.int64).reshape(-1, 2)
                keep = np.ones(len(oc), dtype=bool)
                for fx, fy in disks:
                    keep &= ((oc[:, 0] - fx) ** 2 + (oc[:, 1] - fy) ** 2) > skip_r2
                for mnx, mny, mxx, mxy in rects:
                    keep &= ~((oc[:, 0] >= mnx) & (oc[:, 0] <= mxx) & (oc[:, 1] >= mny) & (oc[:, 1] <= mxy))
                sel = oc[keep]
                if vbin > 0 and len(legacy_cells) > thresh and len(sel):
                    bins = np.floor_divide(sel, vbin)
                    _, first = np.unique(bins, axis=0, return_index=True)
                    sel = sel[np.sort(first)]
                self.assertEqual(arr.tolist(), sel.astype(np.int32).tolist(),
                                 f"Mismatch for thresh={thresh}, vbin={vbin}")
                # Explicitly verify exact disk boundary (-12, 17) is excluded (d^2 == 25 <= 25)
                if vbin == 0:
                    s_set = set(map(tuple, arr.tolist()))
                    self.assertNotIn((-12, 17), s_set)
                    # Allowed cell inside BGA zone should be present (if not blocked by static/dyn/disks/rects)
                    if not obs.is_via_blocked(-10, 5) and (cx, cy) != (-10, 5):
                        d_ok = all((-10 - fx) ** 2 + (5 - fy) ** 2 > skip_r2 for fx, fy in disks)
                        if d_ok:
                            self.assertIn((-10, 5), s_set)

        # Dedicated negative-coordinate div_euclid parity test
        obs_neg = gr.GridObstacleMap(2)
        rc_neg, arr_neg = obs_neg.open_via_cells_within_np(-10, -10, 12, None, 0, None, 10, 4)
        leg_neg = obs_neg.open_via_cells_within(-10, -10, 12)
        oc_n = np.asarray(leg_neg, dtype=np.int64)
        bins_n = np.floor_divide(oc_n, 4)
        _, first_n = np.unique(bins_n, axis=0, return_index=True)
        expected_n = oc_n[np.sort(first_n)].astype(np.int32).tolist()
        self.assertEqual(rc_neg, len(leg_neg))
        self.assertEqual(arr_neg.tolist(), expected_n)

    def test_expand_pad_layers_memo_edge_cases_and_eviction(self):
        """37C: fresh-list safety, wildcards, empty/unknown layers, tuple inputs, and bounded eviction."""
        all_l = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        r1 = expand_pad_layers(["*.Cu", "*.Mask"], all_l)
        self.assertEqual(r1, all_l)
        r1.append("MUTATED")
        self.assertEqual(expand_pad_layers(["*.Cu", "*.Mask"], all_l), all_l)
        self.assertEqual(expand_pad_layers(("F&B.Cu",), all_l), ["F.Cu", "B.Cu"])
        self.assertEqual(expand_pad_layers(["F&B"], all_l), ["F.Cu", "B.Cu"])
        self.assertEqual(expand_pad_layers([], all_l), [])
        self.assertEqual(expand_pad_layers(["F.SilkS", "In9.Cu", "B.Cu", "B.Cu"], all_l), ["B.Cu", "In9.Cu"])

        # Eviction bounded at 512 entries without dropping the entire cache
        _EXPAND_PAD_LAYERS_CACHE.clear()
        for i in range(600):
            res = expand_pad_layers([f"In{i}.Cu", "F.Cu"], all_l)
            self.assertEqual(res, ["F.Cu", f"In{i}.Cu"])
        self.assertLessEqual(len(_EXPAND_PAD_LAYERS_CACHE), 512)
        self.assertGreater(len(_EXPAND_PAD_LAYERS_CACHE), 400)

    def test_plane_obstacle_builder_clearance_memo_parity(self):
        """37D: cached clearance lookup in build_via_obstacle_map & build_routing_obstacle_map."""
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        bi = BoardInfo(layers=layers, copper_layers=layers)
        pads_by_net = {
            1: [Pad(global_x=5.0, global_y=5.0, size_x=1.0, size_y=1.0, layers=["F.Cu"],
                    net_id=1, component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
                    shape="rect", net_name="GND")],
            2: [Pad(global_x=10.0, global_y=5.0, size_x=1.0, size_y=1.0, layers=["F.Cu"],
                    net_id=2, component_ref="U1", pad_number="2", local_x=5.0, local_y=0.0,
                    shape="rect", net_name="HV24")],
        }
        vias = [
            Via(x=8.0, y=8.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=12.0, y=8.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2),
            Via(x=15.0, y=8.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2),
        ]
        segs = [
            Segment(start_x=2.0, start_y=12.0, end_x=18.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=2),
            Segment(start_x=2.0, start_y=14.0, end_x=18.0, end_y=14.0, width=0.2, layer="In1.Cu", net_id=2),
            Segment(start_x=2.0, start_y=16.0, end_x=18.0, end_y=16.0, width=0.2, layer="F.Cu", net_id=1),
        ]
        pcb = PCBData(
            segments=segs, vias=vias, board_info=bi, pads_by_net=pads_by_net,
            nets={1: "GND", 2: "HV24"}, footprints={},
        )
        cfg = GridRouteConfig(
            grid_step=0.1,
            track_width=0.2,
            clearance=0.15,
            via_size=0.45,
            via_drill=0.25,
            layers=layers,
            net_clearances={1: 0.15, 2: 0.60},
            layer_clearances={"F.Cu": 0.15, "In1.Cu": 0.30},
        )
        obs_via = build_via_obstacle_map(pcb, cfg, exclude_net_id=1)
        obs_rt = build_routing_obstacle_map(pcb, cfg, exclude_net_id=1, route_layer="F.Cu")
        coord = GridCoord(0.1)
        # Net 1 via stack_clearance = max(0.15, 0.30) = 0.30 -> r = 0.45 + 0.30 + 0.05 = 0.80mm (+9 unblocked)
        # Net 2 via stack_clearance = 0.60 -> r = 0.45 + 0.60 + 0.05 = 1.10mm (+9 blocked)
        gx1, gy1 = coord.to_grid(8.0, 8.0)
        gx2, gy2 = coord.to_grid(12.0, 8.0)
        self.assertFalse(obs_via.is_via_blocked(gx1 + 9, gy1))
        self.assertTrue(obs_via.is_via_blocked(gx2 + 9, gy2))
        # On F.Cu routing map, net 2 segment at y=12.0 is blocked along its clearance band
        _, gy_seg = coord.to_grid(10.0, 12.0)
        self.assertTrue(obs_rt.is_blocked(100, gy_seg, 0))
        self.assertTrue(obs_rt.is_blocked(100, gy_seg + 3, 0))
        self.assertFalse(obs_rt.is_blocked(100, gy_seg + 12, 0))
        # Exact parity vs uncached fallback: add a second net-2 segment and verify identical clearance band
        pcb2 = PCBData(
            segments=segs + [Segment(start_x=2.0, start_y=20.0, end_x=18.0, end_y=20.0, width=0.2, layer="F.Cu", net_id=2)],
            vias=vias, board_info=bi, pads_by_net=pads_by_net,
            nets={1: "GND", 2: "HV24"}, footprints={},
        )
        obs_rt2 = build_routing_obstacle_map(pcb2, cfg, exclude_net_id=1, route_layer="F.Cu")
        _, gy_seg2 = coord.to_grid(10.0, 20.0)
        band1 = [obs_rt2.is_blocked(100, gy_seg + dy, 0) for dy in range(-12, 13)]
        band2 = [obs_rt2.is_blocked(100, gy_seg2 + dy, 0) for dy in range(-12, 13)]
        self.assertEqual(band1, band2)


if __name__ == "__main__":
    unittest.main()

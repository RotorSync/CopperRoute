#!/usr/bin/env python3
"""Wave 34 parity, regression, and audit-hardening tests."""
import sys
import os
import unittest
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "py_router"))
sys.path.insert(0, str(REPO / "rust_router"))

import grid_router
from grid_router import GridObstacleMap, ProximityField, fragility_rows_from_dist_rs
import plane_fragility as pf
import obstacle_costs as oc
from routing_config import GridCoord
from kicad_parser import PCBData, Segment, Via, BoardInfo, Net


def _sort_rows(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int32)
    if len(a) == 0:
        return a.reshape(0, 4)
    order = np.lexsort((a[:, 2], a[:, 1], a[:, 0]))
    return a[order]


class _StubConfig:
    def __init__(self):
        self.grid_step = 0.1
        self.layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]


class TestWave34FragilityProximitySpeed(unittest.TestCase):
    def test_set_fragility_window_parity_and_depth_zero_clear(self):
        """34A + M3 + L1: set_fragility_window matches fragility_rows_from_dist_rs and clears on depth<=0."""
        rng = np.random.default_rng(42)
        H, W = 60, 80
        mask = np.zeros((H, W), dtype=bool)
        mask[5:55, 8:72] = True
        mask[20:30, 30:40] = False
        dist = pf._erode_depth(mask, 8)

        for layer_scale in (None, 1.0, 0.75, 2.35):
            ref = fragility_rows_from_dist_rs(mask, dist, 1, -15, 25, 8, 450.0, layer_scale)
            field = ProximityField(4)
            tok0 = field.state_token
            field.set_fragility_window(mask, dist, 1, -15, 25, 0, H, 0, W, 8, 450.0, layer_scale)
            self.assertNotEqual(field.state_token, tok0)
            got = field.to_array()
            np.testing.assert_array_equal(_sort_rows(got), _sort_rows(ref))

            # Mutate a window and verify incremental update matches fresh full compute
            mask2 = mask.copy()
            mask2[12:18, 14:26] = False
            dist2 = pf._erode_depth(mask2, 8)
            ref2 = fragility_rows_from_dist_rs(mask2, dist2, 1, -15, 25, 8, 450.0, layer_scale)
            field.set_fragility_window(mask2, dist2, 1, -15, 25, 4, 28, 6, 36, 8, 450.0, layer_scale)
            np.testing.assert_array_equal(_sort_rows(field.to_array()), _sort_rows(ref2))

            # M3: depth <= 0 must clear existing cells in the requested window
            tok_before_clear = field.state_token
            field.set_fragility_window(mask2, dist2, 1, -15, 25, 0, H, 0, W, 0, 450.0, layer_scale)
            self.assertEqual(field.len(), 0)
            self.assertNotEqual(field.state_token, tok_before_clear)

        # L1: coordinate overflow rejected consistently
        f_ov = ProximityField(2)
        with self.assertRaises(ValueError):
            f_ov.set_fragility_window(mask, dist, 0, 2147483640, 0, 0, 10, 0, 20, 8, 450.0)
        with self.assertRaises(ValueError):
            fragility_rows_from_dist_rs(mask, dist, 0, 2147483640, 0, 8, 450.0)

    def test_dynamic_fragility_rust_vs_legacy_parity_and_m1_m2_m5_m6(self):
        """34B + M1 + M2 + M5 + M6: Rust FragilityField matches legacy + exception safety + metadata."""
        coord = GridCoord(0.1)
        H, W = 70, 90
        mask = np.zeros((H, W), dtype=bool)
        mask[6:64, 6:84] = True
        dist = pf._erode_depth(mask, 8)
        rows0 = fragility_rows_from_dist_rs(mask, dist, 1, 0, 0, 8, 500.0)

        st_rust = pf._PourState(1, "In1.Cu", 1, 0, 0, mask.copy(), dist.copy(), rows0.copy(), net_name="GND")
        st_leg = pf._PourState(1, "In1.Cu", 1, 0, 0, mask.copy(), dist.copy(), rows0.copy(), net_name="GND")
        cache_rust = {}
        cache_leg = {}
        ff_rust = pf.FragilityField([st_rust], coord, 8, 500, carve_r_mm=0.2, cache=cache_rust, num_layers=4)
        self.assertTrue(ff_rust._use_rust_fields)
        # M2: st.rows freed immediately after _init_rust_fields
        self.assertIsNone(st_rust.rows)

        # Build legacy FragilityField with Rust fields disabled
        orig_pf = pf._PF_ProximityField
        try:
            pf._PF_ProximityField = None
            ff_leg = pf.FragilityField([st_leg], coord, 8, 500, carve_r_mm=0.2, cache=cache_leg, num_layers=4)
        finally:
            pf._PF_ProximityField = orig_pf
        self.assertFalse(ff_leg._use_rust_fields)

        key = pf.fragility_cache_key(1)
        # M5: _LazyFragilityRows nbytes & NumPy 2 copy=
        lazy0 = cache_rust[key]
        self.assertEqual(lazy0.nbytes, len(lazy0) * 16)
        copied = np.asarray(lazy0.__array__(copy=True))
        self.assertTrue(copied.flags.writeable)
        # M6: fallback publish also produces read-only arrays
        self.assertFalse(cache_leg[key].flags.writeable)
        # M7: initial publish bit-exact
        np.testing.assert_array_equal(_sort_rows(cache_rust[key]), _sort_rows(cache_leg[key]))

        # Refresh with new copper segment + via
        pcb = PCBData(
            board_info=BoardInfo(
                layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            ),
            nets={1: Net(1, "GND"), 2: Net(2, "SIG1")},
            pads_by_net={},
            segments=[Segment(start_x=2.0, start_y=2.0, end_x=6.0, end_y=4.0, width=0.4, layer="In1.Cu", net_id=2)],
            vias=[Via(x=4.5, y=3.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)],
            footprints={},
        )
        ff_rust.refresh(pcb, pcb.segments, pcb.vias)
        ff_leg.refresh(pcb, pcb.segments, pcb.vias)
        np.testing.assert_array_equal(_sort_rows(cache_rust[key]), _sort_rows(cache_leg[key]))
        self.assertFalse(cache_leg[key].flags.writeable)

        # M1: exception during refresh must restore popped cache entry
        before_val = cache_rust[key]
        orig_carve = ff_rust._carve_window
        def _boom(*args, **kwargs):
            raise RuntimeError("injected refresh error")
        ff_rust._carve_window = _boom
        try:
            with self.assertRaises(RuntimeError):
                ff_rust.refresh(pcb, pcb.segments, pcb.vias)
        finally:
            ff_rust._carve_window = orig_carve
        self.assertIn(key, cache_rust)
        self.assertIs(cache_rust[key], before_val)

    def test_h1_h2_combined_cache_in_place_base_append_and_subset_layers(self):
        """34C + H1 + H2 + <=num_layers: overlapping base append cannot stale-hit _COMBINED_PROX_CACHE."""
        # Subset num_layers (3 <= 4) must still use the zero-copy Rust path!
        frag_pf = ProximityField(3)
        frag_rows = np.array([[1, 5, 5, 100], [2, 6, 6, 120]], dtype=np.int32)
        frag_pf.add_rows_batch(frag_rows)
        lazy_frag = pf._LazyFragilityRows(frag_pf.clone_field(), (frag_pf.state_token, 1, 1))

        # Exact H1 repro: overlapping base append raises cost on SAME cell without changing base_field.len()!
        base1 = np.array([[0, 0, 0, 100]], dtype=np.int32)
        base1.flags.writeable = False
        per_net = {pf.fragility_cache_key(1): lazy_frag, 10: base1}

        obs1 = GridObstacleMap(4)
        oc.merge_track_proximity_costs(obs1, per_net)
        self.assertEqual(obs1.get_layer_proximity_cost(0, 0, 0), 100)
        self.assertEqual(obs1.get_layer_proximity_cost(5, 5, 1), 100)
        self.assertEqual(obs1.get_layer_proximity_cost(6, 6, 2), 120)

        # Pure append onto SAME per_net dict with overlapping cell (0,0,0) -> cost 250 (base len() stays 1!)
        base2 = np.array([[0, 0, 0, 250]], dtype=np.int32)
        base2.flags.writeable = False
        per_net[11] = base2

        obs2 = GridObstacleMap(4)
        oc.merge_track_proximity_costs(obs2, per_net)
        self.assertEqual(
            obs2.get_layer_proximity_cost(0, 0, 0), 250,
            "H1 regression: _COMBINED_PROX_CACHE returned stale cost after in-place base append!",
        )
        self.assertEqual(obs2.get_layer_proximity_cost(5, 5, 1), 100)
        self.assertEqual(obs2.get_layer_proximity_cost(6, 6, 2), 120)

        # L2: clearing cells and merging must preserve exact values and counts
        frag_pf2 = ProximityField(4)
        frag_pf2.merge_from(frag_pf)  # 3 <= 4 layers
        self.assertEqual(frag_pf2.get(5, 5, 1), 100)
        self.assertEqual(frag_pf2.get(6, 6, 2), 120)
        self.assertEqual(frag_pf2.get(5, 5, 3), 0)

        # H2: distinct ProximityField instances with identical keys get distinct state_tokens
        f_a = ProximityField(4)
        f_a.add_rows_batch(np.array([[1, 2, 2, 111]], dtype=np.int32))
        f_b = ProximityField(4)
        f_b.add_rows_batch(np.array([[1, 2, 2, 222]], dtype=np.int32))
        self.assertNotEqual(f_a.state_token, f_b.state_token)

        d_a = {
            pf.fragility_cache_key(1): pf._LazyFragilityRows(f_a, (f_a.state_token, 1, 1)),
            pf.fragility_cache_key(2): pf._LazyFragilityRows(frag_pf.clone_field(), (frag_pf.state_token, 2, 1)),
        }
        d_b = {
            pf.fragility_cache_key(1): pf._LazyFragilityRows(f_b, (f_b.state_token, 1, 1)),
            pf.fragility_cache_key(2): pf._LazyFragilityRows(frag_pf.clone_field(), (frag_pf.state_token, 2, 1)),
        }
        oa = GridObstacleMap(4)
        ob = GridObstacleMap(4)
        oc.merge_track_proximity_costs(oa, d_a)
        oc.merge_track_proximity_costs(ob, d_b)
        self.assertEqual(oa.get_layer_proximity_cost(2, 2, 1), 111)
        self.assertEqual(ob.get_layer_proximity_cost(2, 2, 1), 222)


if __name__ == "__main__":
    unittest.main()

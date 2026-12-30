"""Wave 50 tests: SIMD TiledI32Map merge + 16-net bucketed SI ProximityField + own-pad exempt memo."""
import os
import sys
import unittest
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for d in ("py_router", "rust_router"):
    p = os.path.join(ROOT, d)
    if p not in sys.path:
        sys.path.insert(0, p)

import si_enforce
import env_knobs
from routing_config import GridRouteConfig
from kicad_parser import Pad, Segment, Net, PCBData, BoardInfo
from plane_pad_tap import make_local_window


def _make_pcb_with_nets(n_nets=35):
    nets = {i: Net(net_id=i, name=f"SIG_{i}") for i in range(1, n_nets + 1)}
    segs = []
    pads_by_net = {}
    for i in range(1, n_nets + 1):
        y = float(i) * 0.6
        segs.append(Segment(start_x=0.0, start_y=y, end_x=8.0, end_y=y,
                            width=0.15, layer="F.Cu", net_id=i))
        pads_by_net[i] = [
            Pad(global_x=0.0, global_y=y, local_x=0.0, local_y=0.0,
                size_x=0.4, size_y=0.4, layers=["F.Cu"], net_id=i,
                net_name=f"SIG_{i}", pad_number="1", component_ref=f"U{i}",
                shape="rect", pad_type="smd"),
        ]
    pcb = PCBData(
        board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"]),
        nets=nets,
        footprints={},
        vias=[],
        segments=segs,
        pads_by_net=pads_by_net,
    )
    return pcb


def _pf_cell_dict(pf, n_layers, x_range, y_range):
    out = {}
    for l in range(n_layers):
        for gx in x_range:
            for gy in y_range:
                c = pf.get(l, gx, gy)
                if c:
                    out[(l, gx, gy)] = c
    return out


class TestWave50SISimdBucketAndPadMemo(unittest.TestCase):
    def test_bucketed_si_pf_matches_raw_exact_across_rip_restore_and_thresholds(self):
        # 36 nets -> exercises >= 24 bucketed path (3 buckets: 0, 1, 2)
        pcb = _make_pcb_with_nets(36)
        cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"])
        classes = {1: {"class": "VICTIM", "name": "SIG_1", "interface": None}, **{i: {"class": "AGGRESSOR", "name": f"SIG_{i}", "interface": None} for i in range(2, 37)}}

        def _raw_max_map(arr):
            d = {}
            for l, gx, gy, c in arr.tolist():
                k = (l, gx, gy)
                if c > d.get(k, 0):
                    d[k] = c
            return d

        def _assert_pf_equals_raw(pf_obj, raw_arr):
            expected = _raw_max_map(raw_arr)
            arr = pf_obj.to_array()
            got = {(int(r[0]), int(r[1]), int(r[2])): int(r[3]) for r in arr.tolist()}
            self.assertEqual(pf_obj.len(), len(expected))
            self.assertEqual(got, expected)

        # Compare bucketed PF cell-for-cell against max-deduplicated raw array
        pf = si_enforce._compute_victim_si_pf(pcb, cfg, net_id=1, classes=classes)
        raw = si_enforce._compute_victim_si_field_raw(pcb, cfg, net_id=1, classes=classes)
        self.assertIsNotNone(pf)
        _assert_pf_equals_raw(pf, raw)
        self.assertTrue(hasattr(pcb, "_si_bucket_pf_cache"))
        self.assertGreater(len(pcb._si_bucket_pf_cache), 0)

        # Rip net 5 -> bucket 0 invalidates, buckets 1 & 2 stay cached; exact cell-for-cell parity
        ripped_seg = [s for s in pcb.segments if s.net_id == 5][0]
        pcb.segments = [s for s in pcb.segments if s.net_id != 5]
        pf2 = si_enforce._compute_victim_si_pf(pcb, cfg, net_id=1, classes=classes)
        raw2 = si_enforce._compute_victim_si_field_raw(pcb, cfg, net_id=1, classes=classes)
        _assert_pf_equals_raw(pf2, raw2)

        # Restore net 5 -> exact cell-for-cell parity with original raw
        pcb.segments.append(ripped_seg)
        pf3 = si_enforce._compute_victim_si_pf(pcb, cfg, net_id=1, classes=classes)
        _assert_pf_equals_raw(pf3, raw)

        # Negative net ID doesn't crash bucketing and matches raw cell-for-cell
        pcb.segments.append(Segment(start_x=0.0, start_y=25.0, end_x=4.0, end_y=25.0,
                                    width=0.15, layer="F.Cu", net_id=-7))
        classes[-7] = {"class": "AGGRESSOR", "name": "NEG_7", "interface": None}
        pf_neg = si_enforce._compute_victim_si_pf(pcb, cfg, net_id=1, classes=classes)
        raw_neg = si_enforce._compute_victim_si_field_raw(pcb, cfg, net_id=1, classes=classes)
        _assert_pf_equals_raw(pf_neg, raw_neg)

    def test_own_pad_exempt_pairs_memo_invalidation_safety_and_window_clear(self):
        pcb = _make_pcb_with_nets(3)
        cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"])
        p = pcb.pads_by_net[1][0]

        e1 = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        e2 = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        self.assertIsNot(e1, e2)  # fresh outer list prevents .clear() poisoning
        self.assertEqual(len(e1), len(e2))
        self.assertTrue(np.array_equal(e1[0][1], e2[0][1]))
        # Cached arrays are read-only
        with self.assertRaises(ValueError):
            e1[0][1][:] = 0
        e1.clear()
        e_after_clear = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        self.assertEqual(len(e_after_clear), len(e2))

        # Mutate global_x -> invalidates
        p.global_x = 1.5
        e3 = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        self.assertFalse(np.array_equal(e2[0][1], e3[0][1]))

        # Mutate size_x to np.float32(0.4) (distinct float representation) -> invalidates
        p.size_x = 0.4
        e_f64 = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        p.size_x = np.float32(0.4)
        e_f32 = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        self.assertEqual(e_f32[0][1].shape,
                         next(iter(si_enforce._own_pad_exempt_layer_cells(pcb, cfg, 1).values())).shape)

        # Mutate size_y -> invalidates
        p.size_x = 0.4
        p.size_y = 1.2
        e_sy = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        self.assertGreater(len(e_sy[0][1]), len(e_f64[0][1]))

        # Mutate layers / pad_type (through-hole spans both layers) -> invalidates
        p.pad_type = "thru_hole"
        p.drill = 0.3
        p.layers = ["*.Cu"]
        e_th = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
        self.assertEqual(len(e_th), 2)

        # Non-standard pad representations (missing global_x on mask-only, iterator layers, 0-d array)
        pcb.pads_by_net[2] = [SimpleNamespace(layers=["F.Mask"])]
        self.assertEqual(si_enforce._own_pad_exempt_pairs(pcb, cfg, 2), [])
        pcb.pads_by_net[3] = [
            Pad(global_x=2.0, global_y=2.0, local_x=0.0, local_y=0.0,
                size_x=0.4, size_y=0.4, layers=iter(["F.Cu"]), net_id=3,
                net_name="SIG_3", pad_number="1", component_ref="U3",
                shape="rect", pad_type="smd"),
        ]
        e_iter = si_enforce._own_pad_exempt_pairs(pcb, cfg, 3)
        self.assertEqual(len(e_iter), 1)

        # CACHE_BY_NET=False bypasses cache
        old_flag = env_knobs.CACHE_BY_NET
        try:
            env_knobs.CACHE_BY_NET = False
            pcb._si_own_pad_exempt_cache.clear()
            _ = si_enforce._own_pad_exempt_pairs(pcb, cfg, 1)
            self.assertEqual(len(pcb._si_own_pad_exempt_cache), 0)
        finally:
            env_knobs.CACHE_BY_NET = old_flag

        # make_local_window clears both Wave 50 caches on the window copy
        pcb_clean = _make_pcb_with_nets(3)
        pcb_clean._si_bucket_pf_cache = {"dummy": 1}
        pcb_clean._si_own_pad_exempt_cache = {1: "dummy"}
        win = make_local_window(pcb_clean, 5.0, 5.0, 5.0)
        self.assertFalse(hasattr(win, "_si_bucket_pf_cache"))
        self.assertFalse(hasattr(win, "_si_own_pad_exempt_cache"))


if __name__ == "__main__":
    unittest.main()

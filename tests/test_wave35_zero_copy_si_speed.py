#!/usr/bin/env python3
"""Wave 35 parity, A* routing equivalence, and audit-hardening tests."""
import sys
import unittest
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "py_router"))
sys.path.insert(0, str(REPO / "rust_router"))

from grid_router import GridObstacleMap, GridRouter, ProximityField
import env_knobs
import si_enforce
from routing_config import GridRouteConfig
from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment


def _sort_pos_rows(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int32)
    if len(a) == 0:
        return a.reshape(0, 4)
    a = a[a[:, 3] > 0]
    if len(a) == 0:
        return a.reshape(0, 4)
    order = np.lexsort((a[:, 2], a[:, 1], a[:, 0]))
    return a[order]


class TestWave35ZeroCopySISpeed(unittest.TestCase):
    def test_attach_exempt_proximity_fields_parity_digest_and_astar(self):
        """35A: zero-copy attach_exempt_proximity_fields matches eager merge_layer_proximity_field_exempt
        on get_layer_proximity_cost, get_stats, content_digest, clear_overlay, and both A* modes."""
        pf1 = ProximityField(4)
        pf2 = ProximityField(4)
        pf3 = ProximityField(4)
        rows1 = np.array([
            [0, x, y, 100 + (x + y) % 50]
            for x in range(10, 45) for y in range(10, 35)
        ], dtype=np.int32)
        rows2 = np.array([
            [0, x, y, 180] for x in range(15, 30) for y in range(12, 28)
        ] + [
            [1, x, y, 220] for x in range(10, 40) for y in range(10, 30)
        ], dtype=np.int32)
        rows3 = np.array([
            [2, x, y, 300] for x in range(10, 40) for y in range(10, 30)
        ] + [
            [3, x, y, 400] for x in range(10, 40) for y in range(10, 30)
        ], dtype=np.int32)
        pf1.add_rows_batch(rows1)
        pf2.add_rows_batch(rows2)
        pf3.add_rows_batch(rows3)

        base_pf = ProximityField(4)
        base_pf.add_rows_batch(np.array([[0, 20, 20, 90], [0, 12, 12, 250]], dtype=np.int32))

        ex_pts_0 = np.array([[20, 20], [20, 21], [21, 20], [31, 31], [32, 32]], dtype=np.int32)
        ex_pts_1 = np.array([[15, 15], [16, 15]], dtype=np.int32)
        exempt_pairs = [(0, ex_pts_0), (1, ex_pts_1)]

        obs_eager = GridObstacleMap(4)
        obs_lazy = GridObstacleMap(4)
        obs_eager.merge_base_proximity_field(base_pf)
        obs_lazy.merge_base_proximity_field(base_pf)

        n_eager = (
            obs_eager.merge_layer_proximity_field_exempt(pf1, exempt_pairs)
            + obs_eager.merge_layer_proximity_field_exempt(pf2, exempt_pairs)
            + obs_eager.merge_layer_proximity_field_exempt(pf3, exempt_pairs, skip_layers=[2])
        )
        n_lazy = obs_lazy.attach_exempt_proximity_fields(
            [(pf1, None), (pf2, None), (pf3, [2])],
            exempt_pairs,
        )
        # M3: exact non-exempt cell count matches eager merge
        self.assertEqual(n_lazy, n_eager)

        for l in range(4):
            for x in range(8, 48):
                for y in range(8, 38):
                    self.assertEqual(
                        obs_lazy.get_layer_proximity_cost(x, y, l),
                        obs_eager.get_layer_proximity_cost(x, y, l),
                        f"mismatch at ({x}, {y}, {l})",
                    )
        self.assertEqual(obs_lazy.get_layer_proximity_cost(20, 20, 0), 90)
        self.assertEqual(obs_lazy.get_layer_proximity_cost(20, 21, 0), 0)
        self.assertEqual(obs_lazy.get_layer_proximity_cost(20, 20, 2), 0)
        self.assertEqual(obs_lazy.get_layer_proximity_cost(20, 20, 3), 400)

        self.assertEqual(obs_lazy.content_digest(), obs_eager.content_digest())
        self.assertEqual(obs_lazy.get_stats(), obs_eager.get_stats())

        router = GridRouter(via_cost=5000, h_weight=1.0, turn_cost=100, via_proximity_cost=0, layer_costs=[1000, 1000, 1000, 1000])
        p_e_fwd = router.route_multi(obs_eager, [(5, 20, 0)], [(48, 20, 0)], 100000)
        p_l_fwd = router.route_multi(obs_lazy, [(5, 20, 0)], [(48, 20, 0)], 100000)
        self.assertEqual(p_l_fwd, p_e_fwd)
        self.assertIsNotNone(p_l_fwd[0])

        p_e_bi = router.route_bidirectional(obs_eager, [(5, 20, 0)], [(48, 20, 0)], 100000)
        p_l_bi = router.route_bidirectional(obs_lazy, [(5, 20, 0)], [(48, 20, 0)], 100000)
        self.assertEqual(p_l_bi, p_e_bi)
        self.assertIsNotNone(p_l_bi[0])

        # M4: clone_window clips exempt entries to window bounds (outside cells = 0, exact digest/stats)
        win_eager = obs_eager.clone_window(16, 16, 31, 31)
        win_lazy = obs_lazy.clone_window(16, 16, 31, 31)
        self.assertEqual(win_lazy.get_layer_proximity_cost(10, 10, 0), 0)
        self.assertEqual(win_lazy.get_layer_proximity_cost(22, 22, 0), win_eager.get_layer_proximity_cost(22, 22, 0))
        self.assertEqual(win_lazy.content_digest(), win_eager.content_digest())
        self.assertEqual(win_lazy.get_stats(), win_eager.get_stats())

        # clear_layer_proximity_overlay clears exempt entries while keeping base_pf intact
        obs_lazy.clear_layer_proximity_overlay()
        obs_eager.clear_layer_proximity_overlay()
        self.assertEqual(obs_lazy.content_digest(), obs_eager.content_digest())
        self.assertEqual(obs_lazy.get_layer_proximity_cost(20, 20, 0), 90)
        self.assertEqual(obs_lazy.get_layer_proximity_cost(25, 25, 0), 0)

    def test_wave35_audit_edge_cases_m3_m5_l1_skip64_overflow(self):
        """M3, M5, L1, L4: all-exempt layer, >12 overflow entries in A*, skip_layers>=64,
        empty (0,0) exempt array, non-contiguous exempt array, subset num_layers."""
        # M3: all-exempt layer returns 0 and leaves map untouched
        pf_all_ex = ProximityField(4)
        pf_all_ex.add_rows_batch(np.array([[0, 5, 5, 300], [0, 6, 5, 300]], dtype=np.int32))
        ex = [(0, np.array([[5, 5], [6, 5]], dtype=np.int32))]
        obs = GridObstacleMap(4)
        n = obs.attach_exempt_proximity_fields([(pf_all_ex, None)], ex)
        self.assertEqual(n, 0)
        self.assertEqual(obs.get_stats()[3], 0)
        self.assertEqual(obs.content_digest(), GridObstacleMap(4).content_digest())

        # L1: empty (0, 0) exempt array accepted (matches legacy), non-contiguous exempt works,
        # and subset num_layers (2 <= 4) attaches cleanly
        pf_sub = ProximityField(2)
        pf_sub.add_rows_batch(np.array([[1, 10, 10, 500], [1, 11, 10, 500]], dtype=np.int32))
        nc_ex = np.array([[10, 10], [99, 99], [11, 11]], dtype=np.int32)[::2]  # non-contiguous
        self.assertFalse(nc_ex.flags.c_contiguous)
        obs_sub = GridObstacleMap(4)
        n_sub = obs_sub.attach_exempt_proximity_fields(
            [(pf_sub, None)],
            [(0, np.empty((0, 0), dtype=np.int32)), (1, nc_ex), (-1, np.array([[1, 1]], dtype=np.int32))],
        )
        self.assertEqual(n_sub, 1)
        self.assertEqual(obs_sub.get_layer_proximity_cost(10, 10, 1), 0)
        self.assertEqual(obs_sub.get_layer_proximity_cost(11, 10, 1), 500)

        # M5: >12 attached entries on the SAME tile trigger overflow fallback cleanly in forward & bidir A*
        obs_e = GridObstacleMap(2)
        obs_l = GridObstacleMap(2)
        entries = []
        ex_pts = [(0, np.array([[20, 20]], dtype=np.int32))]
        for k in range(15):
            f = ProximityField(2)
            f.add_rows_batch(np.array([[0, 18 + (k % 5), 18 + (k // 5), 100 + k * 25], [0, 20, 20, 999]], dtype=np.int32))
            obs_e.merge_layer_proximity_field_exempt(f, ex_pts)
            entries.append((f, None))
        obs_l.attach_exempt_proximity_fields(entries, ex_pts)
        self.assertEqual(obs_l.content_digest(), obs_e.content_digest())
        router = GridRouter(via_cost=5000, h_weight=1.0, turn_cost=100, via_proximity_cost=0, layer_costs=[1000, 1000])
        self.assertEqual(
            router.route_multi(obs_l, [(15, 20, 0)], [(26, 20, 0)], 50000),
            router.route_multi(obs_e, [(15, 20, 0)], [(26, 20, 0)], 50000),
        )
        self.assertEqual(
            router.route_bidirectional(obs_l, [(15, 20, 0)], [(26, 20, 0)], 50000),
            router.route_bidirectional(obs_e, [(15, 20, 0)], [(26, 20, 0)], 50000),
        )

        # skip_layers >= 64 (skip_extra path)
        obs66 = GridObstacleMap(66)
        pf66 = ProximityField(66)
        pf66.add_rows_batch(np.array([[64, 5, 5, 200], [65, 5, 5, 300]], dtype=np.int32))
        obs66.attach_exempt_proximity_fields([(pf66, [64])], [])
        self.assertEqual(obs66.get_layer_proximity_cost(5, 5, 64), 0)
        self.assertEqual(obs66.get_layer_proximity_cost(5, 5, 65), 300)

    def test_victim_si_pf_matches_legacy_including_bus_exclusions_and_rip_restore(self):
        """35B + M1 + L2: _compute_victim_si_pf matches legacy _compute_victim_si_field_raw bit-exact
        for full union, bus sibling exclusions, rip/restore, and CACHE_BY_NET=False."""
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        nets = {
            1: Net(1, "GND"),
            10: Net(10, "SPI1_SCK"),
            11: Net(11, "SPI1_MOSI"),
            12: Net(12, "SPI1_MISO"),
            20: Net(20, "ADC_IN0"),
            21: Net(21, "ADC_IN1"),
            30: Net(30, "PWM_OUT0"),
        }
        segs = [
            Segment(start_x=2.0, start_y=2.0, end_x=10.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=10),
            Segment(start_x=2.0, start_y=4.0, end_x=9.0, end_y=7.5, width=0.35, layer="F.Cu", net_id=11),
            Segment(start_x=3.0, start_y=8.0, end_x=11.0, end_y=8.0, width=0.25, layer="B.Cu", net_id=30),
            Segment(start_x=4.0, start_y=3.0, end_x=12.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=20),
        ]
        pads = {
            12: [Pad(component_ref="U1", pad_number="1", global_x=2.0, global_y=4.0, local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape="rect", layers=["F.Cu"], net_id=12, net_name="SPI1_MISO")],
            21: [Pad(component_ref="U1", pad_number="2", global_x=5.0, global_y=2.0, local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape="rect", layers=["F.Cu"], net_id=21, net_name="ADC_IN1")],
        }
        pcb = PCBData(
            board_info=BoardInfo(layers=layers, copper_layers=layers),
            nets=nets,
            pads_by_net=pads,
            segments=segs,
            vias=[],
            footprints={},
        )
        cfg = GridRouteConfig(grid_step=0.1, layers=layers)
        classes = {
            1: {"class": "SHIELD", "name": "GND"},
            10: {"class": "AGGRESSOR", "name": "SPI1_SCK"},
            11: {"class": "AGGRESSOR", "name": "SPI1_MOSI"},
            12: {"class": "VICTIM", "name": "SPI1_MISO"},
            20: {"class": "VICTIM", "name": "ADC_IN0"},
            21: {"class": "VICTIM", "name": "ADC_IN1"},
            30: {"class": "AGGRESSOR", "name": "PWM_OUT0"},
        }

        for nid in (12, 21, 10, 30):
            ref = si_enforce._compute_victim_si_field_raw(pcb, cfg, nid, classes=classes)
            pf = si_enforce._compute_victim_si_pf(pcb, cfg, nid, classes=classes)
            got = pf.to_array() if pf is not None else np.empty((0, 4), dtype=np.int32)
            np.testing.assert_array_equal(_sort_pos_rows(got), _sort_pos_rows(ref), f"net {nid} initial mismatch")

        # Append a new AGGRESSOR segment (triggers incremental union update)
        pcb.segments.append(Segment(start_x=1.0, start_y=9.0, end_x=8.0, end_y=11.0, width=0.5, layer="F.Cu", net_id=30))
        for nid in (12, 21):
            ref = si_enforce._compute_victim_si_field_raw(pcb, cfg, nid, classes=classes)
            pf = si_enforce._compute_victim_si_pf(pcb, cfg, nid, classes=classes)
            got = pf.to_array() if pf is not None else np.empty((0, 4), dtype=np.int32)
            np.testing.assert_array_equal(_sort_pos_rows(got), _sort_pos_rows(ref), f"net {nid} post-append mismatch")

        # Rip a segment in the middle
        pcb.segments.pop(1)
        for nid in (12, 21):
            ref = si_enforce._compute_victim_si_field_raw(pcb, cfg, nid, classes=classes)
            pf = si_enforce._compute_victim_si_pf(pcb, cfg, nid, classes=classes)
            got = pf.to_array() if pf is not None else np.empty((0, 4), dtype=np.int32)
            np.testing.assert_array_equal(_sort_pos_rows(got), _sort_pos_rows(ref), f"net {nid} post-rip mismatch")

        # M1: CACHE_BY_NET=False computes ephemeral fields without writing pcb caches
        pcb_nocache = PCBData(
            board_info=BoardInfo(layers=layers, copper_layers=layers),
            nets=nets, pads_by_net=pads, segments=list(pcb.segments), vias=[], footprints={},
        )
        orig_cbn = env_knobs.CACHE_BY_NET
        try:
            env_knobs.CACHE_BY_NET = False
            pf_nc = si_enforce._compute_victim_si_pf(pcb_nocache, cfg, 21, classes=classes)
            self.assertIsNotNone(pf_nc)
            self.assertFalse(hasattr(pcb_nocache, "_si_net_pf_cache"))
            self.assertFalse(hasattr(pcb_nocache, "_si_union_pf_cache"))
        finally:
            env_knobs.CACHE_BY_NET = orig_cbn

        # Full stamp_victim_si_field content_digest parity vs legacy merge
        obs_new = GridObstacleMap(4)
        si_enforce.stamp_victim_si_field(obs_new, pcb, cfg, 21, classes=classes)
        obs_ref = GridObstacleMap(4)
        raw_arr = si_enforce._compute_victim_si_field_raw(pcb, cfg, 21, classes=classes)
        ex_pairs = si_enforce._own_pad_exempt_pairs(pcb, cfg, 21)
        if len(raw_arr):
            obs_ref.set_layer_proximity_batches_exempt([np.ascontiguousarray(raw_arr, dtype=np.int32)], ex_pairs)
        ref_arr = si_enforce.compute_reference_plane_field(pcb, cfg, 21, classes=classes)
        if len(ref_arr):
            obs_ref.set_layer_proximity_batch(ref_arr)
        self.assertEqual(obs_new.content_digest(), obs_ref.content_digest())


if __name__ == "__main__":
    unittest.main()

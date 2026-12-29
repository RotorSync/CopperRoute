"""Wave 22 regression tests: zero-copy SI ProximityField stamping, incremental
slot-field delta baking, fast dedup_max_lxyc_rs, and #20 reconcile budget scaling.
"""
import os
import sys
import unittest
from types import SimpleNamespace
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "py_router"), os.path.join(ROOT, "rust_router")):
    if p not in sys.path:
        sys.path.insert(0, p)

import grid_router as gr
import si_enforce
import route as route_mod
from routing_config import GridRouteConfig
from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Zone


def _make_4l_board():
    """Synthetic 4L board with F.Cu/B.Cu signal layers, In1.Cu GND pour (with cutout),
    In2.Cu split +3V3/+5V pours, VICTIM/AGGRESSOR/NEUTRAL nets, and initial segments."""
    layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    nets = {
        0: Net(0, ""),
        1: Net(1, "GND"),
        2: Net(2, "+3V3"),
        3: Net(3, "+5V"),
        4: Net(4, "ADC_IN0"),   # VICTIM
        5: Net(5, "PWM_SW0"),   # AGGRESSOR
        6: Net(6, "GPIO_1"),    # NEUTRAL
    }
    def _pad(ref, num, nid, x, y, sx, sy, drill, lyr):
        return Pad(
            global_x=x, global_y=y, local_x=0.0, local_y=0.0,
            size_x=sx, size_y=sy, shape="circle" if drill > 0 else "rect",
            layers=lyr, net_id=nid, net_name=nets[nid].name,
            component_ref=ref, pad_number=num, drill=drill,
        )

    pads_by_net = {
        1: [_pad("J1", "1", 1, 5.0, 5.0, 1.0, 1.0, 0.5, ["*.Cu"])],
        2: [_pad("J1", "2", 2, 10.0, 5.0, 1.0, 1.0, 0.5, ["*.Cu"])],
        3: [_pad("J1", "3", 3, 40.0, 5.0, 1.0, 1.0, 0.5, ["*.Cu"])],
        4: [
            _pad("U1", "1", 4, 8.0, 10.0, 0.6, 0.6, 0.0, ["F.Cu"]),
            _pad("U2", "1", 4, 35.0, 10.0, 0.8, 0.8, 0.4, ["*.Cu"]),
        ],
        5: [
            _pad("U1", "2", 5, 8.0, 15.0, 0.6, 0.6, 0.0, ["F.Cu"]),
            _pad("U2", "2", 5, 35.0, 15.0, 0.6, 0.6, 0.0, ["F.Cu"]),
        ],
        6: [
            _pad("U1", "3", 6, 12.0, 20.0, 0.6, 0.6, 0.0, ["B.Cu"]),
            _pad("U2", "3", 6, 38.0, 20.0, 0.6, 0.6, 0.0, ["B.Cu"]),
        ],
    }
    # In1.Cu GND pour with an intentional void on the right side (x in [0, 35], y in [0, 30])
    z_gnd = Zone(
        net_id=1, net_name="GND", layer="In1.Cu",
        polygon=[(0.0, 0.0), (35.0, 0.0), (35.0, 30.0), (0.0, 30.0)],
        clearance=0.25, priority=0,
    )
    # In2.Cu split pours: +3V3 left half, +5V right half (multi-pour layer!)
    z_3v3 = Zone(
        net_id=2, net_name="+3V3", layer="In2.Cu",
        polygon=[(0.0, 0.0), (24.0, 0.0), (24.0, 30.0), (0.0, 30.0)],
        clearance=0.25, priority=0,
    )
    z_5v = Zone(
        net_id=3, net_name="+5V", layer="In2.Cu",
        polygon=[(26.0, 0.0), (50.0, 0.0), (50.0, 30.0), (26.0, 30.0)],
        clearance=0.25, priority=0,
    )
    segments = [
        Segment(start_x=8.0, start_y=15.0, end_x=30.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=5),
        Segment(start_x=10.0, start_y=8.0, end_x=30.0, end_y=8.0, width=0.2, layer="In1.Cu", net_id=6),
        Segment(start_x=15.0, start_y=12.0, end_x=35.0, end_y=12.0, width=0.2, layer="In2.Cu", net_id=2),
        Segment(start_x=12.0, start_y=20.0, end_x=28.0, end_y=20.0, width=0.2, layer="B.Cu", net_id=6),
    ]
    binfo = BoardInfo(
        layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
        board_bounds=(0.0, 0.0, 50.0, 30.0),
        board_outline=[(0.0, 0.0), (50.0, 0.0), (50.0, 30.0), (0.0, 30.0)],
        copper_layers=layers,
    )
    pcb = PCBData(
        segments=segments,
        vias=[],
        board_info=binfo,
        nets=nets,
        pads_by_net=pads_by_net,
        footprints={},
        zones=[z_gnd, z_3v3, z_5v],
    )
    cfg = GridRouteConfig(
        layers=layers,
        track_width=0.2,
        clearance=0.15,
        via_size=0.45,
        via_drill=0.25,
        grid_step=0.25,
    )
    return pcb, cfg


def _dump_obs_prox(obs, num_layers, x_range, y_range):
    out = {}
    for l in range(num_layers):
        for gx in x_range:
            for gy in y_range:
                c = obs.get_layer_proximity_cost(gx, gy, l)
                if c > 0:
                    out[(l, gx, gy)] = c
    return out


class TestWave22SIZeroCopyAndReconcile(unittest.TestCase):
    def test_stamp_exact_parity_vs_legacy_across_roles_and_mutations(self):
        pcb, cfg = _make_4l_board()
        classes = {
            1: {"class": "SHIELD", "name": "GND"},
            2: {"class": "SHIELD", "name": "+3V3"},
            3: {"class": "SHIELD", "name": "+5V"},
            4: {"class": "VICTIM", "name": "ADC_IN0"},
            5: {"class": "AGGRESSOR", "name": "PWM_SW0"},
            6: {"class": "NEUTRAL", "name": "GPIO_1"},
        }

        def assert_net_parity(net_id, seed_existing=True):
            # Reference via legacy pure-array compute + filter + set_layer_proximity_batch
            orig_pf = si_enforce._RustProximityField
            try:
                si_enforce._RustProximityField = None
                ref_obs = gr.GridObstacleMap(4)
                if seed_existing:
                    ref_obs.set_layer_proximity(32, 40, 0, 777)  # inside net 4 F.Cu pad
                v_arr = si_enforce.compute_victim_si_field(pcb, cfg, net_id, classes=classes)
                if len(v_arr):
                    ref_obs.set_layer_proximity_batch(v_arr)
                rp_arr = si_enforce.compute_reference_plane_field(pcb, cfg, net_id, classes=classes)
                if len(rp_arr):
                    ref_obs.set_layer_proximity_batch(rp_arr)
            finally:
                si_enforce._RustProximityField = orig_pf

            # New zero-copy Rust ProximityField + exempt-merge path
            new_obs = gr.GridObstacleMap(4)
            if seed_existing:
                new_obs.set_layer_proximity(32, 40, 0, 777)
            si_enforce.stamp_victim_si_field(new_obs, pcb, cfg, net_id, classes=classes)

            ref_map = _dump_obs_prox(ref_obs, 4, range(0, 205), range(0, 125))
            new_map = _dump_obs_prox(new_obs, 4, range(0, 205), range(0, 125))
            self.assertEqual(new_map, ref_map, f"Mismatch for net_id={net_id}")

        # 1. Initial parity across VICTIM (1.25x), AGGRESSOR (1.0x), NEUTRAL (1.0x), GND (sole pour), +3V3 (multi-pour)
        for nid in (4, 6, 4, 5, 1, 2, 6, 4):
            assert_net_parity(nid)

        # Verify bounded dicts hold both 1.0x and 1.25x simultaneously without thrashing
        self.assertGreaterEqual(len(getattr(pcb, "_wt4_ref_static_voids_pf", {})), 2)
        self.assertGreaterEqual(len(getattr(pcb, "_wt4_ref_dyn_sig_pf_cache", {})), 2)
        self.assertGreaterEqual(len(getattr(pcb, "_wt4_ref_dyn_poured_pf_cache", {})), 2)

        # 2. Append-only segment growth (incremental delta path!)
        pcb.segments.append(
            Segment(start_x=5.0, start_y=22.0, end_x=42.0, end_y=22.0, width=0.25, layer="F.Cu", net_id=6)
        )
        pcb.segments.append(
            Segment(start_x=10.0, start_y=18.0, end_x=32.0, end_y=18.0, width=0.2, layer="In1.Cu", net_id=4)
        )
        for nid in (4, 6, 1, 2):
            assert_net_parity(nid)

        # 3. Rip segment from middle (must invalidate & rebuild cleanly)
        pcb.segments.pop(1)
        for nid in (4, 6, 2):
            assert_net_parity(nid)

        # 4. In-place coordinate mutation (same list length!)
        pcb.segments[0].end_y = 25.0
        for nid in (4, 6):
            assert_net_parity(nid)

        # 5. Own-pad exemption preserves pre-existing costs & is layer-scoped
        # Pad U1.1 (net 4) is F.Cu-only at (8.0, 10.0) -> grid (32, 40):
        # F.Cu (layer 0) keeps seeded 777 without SI overwrite, while B.Cu (layer 3) is NOT exempted!
        obs_ex = gr.GridObstacleMap(4)
        obs_ex.set_layer_proximity(32, 40, 0, 777)
        si_enforce.stamp_victim_si_field(obs_ex, pcb, cfg, 4, classes=classes)
        self.assertEqual(obs_ex.get_layer_proximity_cost(32, 40, 0), 777)

    def test_dedup_max_lxyc_rs_dense_sparse_and_noncontig(self):
        rng = np.random.default_rng(42)
        # Dense 2-layer case
        l = rng.integers(0, 2, size=5000, dtype=np.int32)
        x = rng.integers(-50, 150, size=5000, dtype=np.int32)
        y = rng.integers(-30, 90, size=5000, dtype=np.int32)
        c = rng.integers(-100, 10000, size=5000, dtype=np.int32)
        inp = np.column_stack([l, x, y, c]).astype(np.int32)
        got = gr.dedup_max_lxyc_rs(inp)
        # Python reference
        ref_d = {}
        for row in inp.tolist():
            k = (row[0], row[1], row[2])
            if k not in ref_d or row[3] > ref_d[k]:
                ref_d[k] = row[3]
        ref = np.array([[k[0], k[1], k[2], v] for k, v in sorted(ref_d.items())], dtype=np.int32)
        np.testing.assert_array_equal(got, ref)

        # Non-contiguous slice
        noncontig = inp[::2]
        self.assertFalse(noncontig.flags["C_CONTIGUOUS"])
        got_nc = gr.dedup_max_lxyc_rs(noncontig)
        ref_nc = {}
        for row in noncontig.tolist():
            k = (row[0], row[1], row[2])
            if k not in ref_nc or row[3] > ref_nc[k]:
                ref_nc[k] = row[3]
        ref_nc_arr = np.array([[k[0], k[1], k[2], v] for k, v in sorted(ref_nc.items())], dtype=np.int32)
        np.testing.assert_array_equal(got_nc, ref_nc_arr)

        # Mixed dense layer 0 + huge sparse layer 1 + i32::MIN
        mixed = np.array([
            [1, 0, 0, 10],
            [1, 500000, -500000, 50],
            [0, 5, 5, 20],
            [0, 5, 5, 35],
            [1, 0, 0, 25],
        ], dtype=np.int32)
        np.testing.assert_array_equal(
            gr.dedup_max_lxyc_rs(mixed),
            np.array([[0, 5, 5, 35], [1, 0, 0, 25], [1, 500000, -500000, 50]], dtype=np.int32),
        )
        i32_min = np.iinfo(np.int32).min
        min_arr = np.array([[0, 1, 2, i32_min], [0, 1, 3, 7]], dtype=np.int32)
        np.testing.assert_array_equal(gr.dedup_max_lxyc_rs(min_arr), min_arr)

    def test_reconcile_budget_scaling_and_lap2_grace(self):
        # Small/medium boards keep historical 0.25x / 600s cap
        self.assertEqual(route_mod._compute_default_reconcile_budget(100.0, 5), 90.0)
        self.assertEqual(route_mod._compute_default_reconcile_budget(1000.0, 20), 250.0)
        self.assertEqual(route_mod._compute_default_reconcile_budget(3000.0, 39), 600.0)

        # Dense boards (>= 40 failed targets) scale to 0.35x up to 1200s cap
        self.assertAlmostEqual(route_mod._compute_default_reconcile_budget(2000.0, 91), 700.0)
        self.assertAlmostEqual(route_mod._compute_default_reconcile_budget(4000.0, 91), 1200.0)

        # Lap-2 grace: grants bounded extension when lap 1 recovered >= 5 nets on default budget
        ext = route_mod._reconcile_lap2_grace_extension(
            lap_idx=1, budget_explicit=False, budget_s=600.0,
            elapsed_since_rec_start=610.0, last_lap_recovered=15, lap1_elapsed=610.0,
        )
        self.assertAlmostEqual(ext, 457.5)
        # Never extends when explicit budget was set
        self.assertEqual(route_mod._reconcile_lap2_grace_extension(
            lap_idx=1, budget_explicit=True, budget_s=600.0,
            elapsed_since_rec_start=610.0, last_lap_recovered=15, lap1_elapsed=610.0,
        ), 0.0)
        # Never extends on lap 2+ or when lap 1 recovered < 5 nets
        self.assertEqual(route_mod._reconcile_lap2_grace_extension(
            lap_idx=2, budget_explicit=False, budget_s=600.0,
            elapsed_since_rec_start=610.0, last_lap_recovered=15, lap1_elapsed=610.0,
        ), 0.0)
        self.assertEqual(route_mod._reconcile_lap2_grace_extension(
            lap_idx=1, budget_explicit=False, budget_s=600.0,
            elapsed_since_rec_start=610.0, last_lap_recovered=3, lap1_elapsed=610.0,
        ), 0.0)



    def test_audit_h1_copper_savepoint_rollback_isolates_pf_caches(self):
        from net_rescue import _copper_savepoint
        pcb, cfg = _make_4l_board()
        classes = {
            1: {"class": "SHIELD", "name": "GND"},
            2: {"class": "SHIELD", "name": "+3V3"},
            3: {"class": "SHIELD", "name": "+5V"},
            4: {"class": "VICTIM", "name": "ADC_IN0"},
            5: {"class": "AGGRESSOR", "name": "PWM_SW0"},
            6: {"class": "NEUTRAL", "name": "GPIO_1"},
        }
        # Populate PF caches before speculative savepoint
        obs_before = gr.GridObstacleMap(4)
        si_enforce.stamp_victim_si_field(obs_before, pcb, cfg, 4, classes=classes)
        before_map = _dump_obs_prox(obs_before, 4, range(0, 205), range(0, 125))

        # Speculative trial appends a segment and stamps SI, then rolls back!
        with _copper_savepoint(pcb):
            pcb.segments.append(
                Segment(start_x=2.0, start_y=28.0, end_x=48.0, end_y=28.0, width=0.2, layer="F.Cu", net_id=6)
            )
            obs_trial = gr.GridObstacleMap(4)
            si_enforce.stamp_victim_si_field(obs_trial, pcb, cfg, 4, classes=classes)
            # Do NOT release undo -> rolls back on exit!

        # Post-rollback stamping must match pre-savepoint bit-exactly (no leaked trial cells!)
        obs_after = gr.GridObstacleMap(4)
        si_enforce.stamp_victim_si_field(obs_after, pcb, cfg, 4, classes=classes)
        after_map = _dump_obs_prox(obs_after, 4, range(0, 205), range(0, 125))
        self.assertEqual(after_map, before_map)

    def test_audit_h2_dual_ref_layer_and_unassigned_zone_parity(self):
        # 6L board where In2.Cu sits between TWO poured reference layers (In1.Cu GND & In3.Cu +3V3)
        # AND In3.Cu has an unassigned (net_id=0) high-priority zone island.
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"]
        nets = {0: Net(0, ""), 1: Net(1, "GND"), 2: Net(2, "+3V3"), 3: Net(3, "+5V"), 4: Net(4, "SIG_INNER")}
        z1 = Zone(net_id=1, net_name="GND", layer="In1.Cu",
                  polygon=[(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0)], clearance=0.2, priority=0)
        z3a = Zone(net_id=2, net_name="+3V3", layer="In3.Cu",
                   polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)], clearance=0.2, priority=0)
        z3b = Zone(net_id=3, net_name="+5V", layer="In3.Cu",
                   polygon=[(21.0, 0.0), (40.0, 0.0), (40.0, 20.0), (21.0, 20.0)], clearance=0.2, priority=0)
        z3_unassigned = Zone(net_id=0, net_name="", layer="In3.Cu",
                             polygon=[(8.0, 5.0), (14.0, 5.0), (14.0, 15.0), (8.0, 15.0)], clearance=0.2, priority=5)
        segs = [
            Segment(start_x=4.0, start_y=10.0, end_x=30.0, end_y=10.0, width=0.2, layer="In3.Cu", net_id=2),
            Segment(start_x=5.0, start_y=6.0, end_x=25.0, end_y=6.0, width=0.2, layer="In1.Cu", net_id=4),
        ]
        binfo = BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 3: "In3.Cu", 4: "In4.Cu", 31: "B.Cu"},
            board_bounds=(0.0, 0.0, 40.0, 20.0),
            board_outline=[(0.0, 0.0), (40.0, 0.0), (40.0, 20.0), (0.0, 20.0)],
            copper_layers=layers,
        )
        pcb = PCBData(segments=segs, vias=[], board_info=binfo, nets=nets,
                      pads_by_net={4: []}, footprints={}, zones=[z1, z3a, z3b, z3_unassigned])
        cfg = GridRouteConfig(layers=layers, track_width=0.15, clearance=0.15, via_size=0.4, via_drill=0.2, grid_step=0.1)
        classes = {1: {"class": "SHIELD", "name": "GND"}, 2: {"class": "SHIELD", "name": "+3V3"},
                   3: {"class": "SHIELD", "name": "+5V"}, 4: {"class": "NEUTRAL", "name": "SIG_INNER"}}

        orig_pf = si_enforce._RustProximityField
        try:
            si_enforce._RustProximityField = None
            ref_obs = gr.GridObstacleMap(6)
            rp_arr = si_enforce.compute_reference_plane_field(pcb, cfg, 4, classes=classes)
            if len(rp_arr):
                ref_obs.set_layer_proximity_batch(rp_arr)
        finally:
            si_enforce._RustProximityField = orig_pf

        new_obs = gr.GridObstacleMap(6)
        si_enforce.stamp_reference_plane_field(new_obs, pcb, cfg, 4, classes=classes)
        # Layer 2 (In2.Cu) has dual ref layers (In1.Cu + In3.Cu) -> must match 0.55 mult & unassigned zone exactly
        ref_map = _dump_obs_prox(ref_obs, 6, range(0, 405), range(0, 205))
        new_map = _dump_obs_prox(new_obs, 6, range(0, 405), range(0, 205))
        self.assertEqual(new_map, ref_map)
        self.assertTrue(any(l == 2 for (l, _, _) in new_map), "Expected dual-ref penalty on In2.Cu")

    def test_audit_m1_m2_l2_window_isolation_swap_and_shape_guard(self):
        from plane_pad_tap import make_local_window
        from pcb_modification import swap_pad_nets_in_pcb_data
        pcb, cfg = _make_4l_board()
        obs = gr.GridObstacleMap(4)
        si_enforce.stamp_reference_plane_field(obs, pcb, cfg, 4)
        self.assertTrue(hasattr(pcb, "_wt4_ref_static_voids_pf"))
        local = make_local_window(pcb, 5.0, 5.0, 25.0, 25.0)
        for attr in ("_wt4_ref_plane_meta", "_wt4_ref_static_voids", "_wt4_ref_static_voids_pf",
                     "_wt4_ref_dyn_sig_pf_cache", "_wt4_ref_dyn_poured_pf_cache"):
            self.assertNotIn(attr, local.__dict__, f"make_local_window leaked {attr}")

        # M2: pad swap clears _ground_domains
        pcb._ground_domains = {"stale": True}
        swap_pad_nets_in_pcb_data(pcb, pcb.pads_by_net[4][0], pcb.pads_by_net[5][0])
        self.assertFalse(hasattr(pcb, "_ground_domains"))

        # L2: empty malformed (0, 3) array rejected by add_layer_xy_const
        pf = gr.ProximityField(4)
        with self.assertRaises(ValueError):
            pf.add_layer_xy_const(0, np.empty((0, 3), dtype=np.int32), 100)



    def test_stamp_victim_non_signal_power_net_preserves_classes_none_parity(self):
        # Non-signal net (not in sig_ids, e.g. power net BB_VCC) classified as VICTIM:
        # calling stamp_victim_si_field with classes=None must match legacy 1.0x ref-plane cost
        # (not accidentally escalate to 1.25x by forwarding locally loaded classes).
        pcb, cfg = _make_4l_board()
        # Add power net 7 named BB_VCC (classified VICTIM by name pattern, excluded from sig_ids)
        pcb.nets[7] = Net(7, "BB_VCC")
        pcb.pads_by_net[7] = [
            Pad(global_x=15.0, global_y=10.0, local_x=0.0, local_y=0.0,
                size_x=0.6, size_y=0.6, shape="rect", layers=["F.Cu"],
                net_id=7, net_name="BB_VCC", component_ref="U9", pad_number="1", drill=0.0),
        ]
        # Force cache refresh for nets change
        for attr in ("_si_classes_cache", "_wt4_ref_plane_meta", "_wt4_ref_static_voids",
                     "_wt4_ref_static_voids_pf", "_wt4_ref_dyn_sig_pf_cache",
                     "_wt4_ref_dyn_poured_pf_cache"):
            if attr in pcb.__dict__:
                del pcb.__dict__[attr]

        orig_pf = si_enforce._RustProximityField
        try:
            si_enforce._RustProximityField = None
            ref_obs = gr.GridObstacleMap(4)
            v_arr = si_enforce.compute_victim_si_field(pcb, cfg, 7, classes=None)
            if len(v_arr):
                ref_obs.set_layer_proximity_batch(v_arr)
            rp_arr = si_enforce.compute_reference_plane_field(pcb, cfg, 7, classes=None)
            if len(rp_arr):
                ref_obs.set_layer_proximity_batch(rp_arr)
        finally:
            si_enforce._RustProximityField = orig_pf

        new_obs = gr.GridObstacleMap(4)
        si_enforce.stamp_victim_si_field(new_obs, pcb, cfg, 7, classes=None)
        self.assertEqual(
            _dump_obs_prox(new_obs, 4, range(0, 205), range(0, 125)),
            _dump_obs_prox(ref_obs, 4, range(0, 205), range(0, 125)),
        )


if __name__ == "__main__":
    unittest.main()

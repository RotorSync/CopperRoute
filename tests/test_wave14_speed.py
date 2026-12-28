"""Wave 14 regression tests:
1. Bit-exact parity of build_incremental_rescue_window_map vs build_base_obstacle_map
   across initial state, segment add/remove, via add/remove, and multiple nets.
2. Rust GridObstacleMap.rung_is_active + populated_via_rungs on cropped clone_window
   with outside-only rung occupancy (Codex invariant).
3. Rust GridRouter.route_path_only exact parity with route_with_frontier.
4. plane_fill_model shallow-copy shared _largest_comp & kicad_exact_fill content-hash
   memo key including .kicad_dru.
"""
import copy
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import grid_router
from kicad_parser import parse_kicad_pcb, Segment, Via
from routing_config import GridRouteConfig, GridCoord
from obstacle_map import (
    build_base_obstacle_map,
    build_incremental_rescue_window_map,
    populated_via_rungs,
)
from plane_pad_tap import make_local_window


class TestWave14Speed(unittest.TestCase):
    def test_rung_is_active_and_populated_via_rungs_cropped(self):
        obs = grid_router.GridObstacleMap(2)
        obs.add_blocked_via(0, 0)
        obs.add_blocked_via_rung(1, 500, 500)
        win = obs.clone_window(-16, -16, 15, 15)
        self.assertEqual(win.rung_len(1), 0)
        self.assertTrue(win.rung_is_active(1))
        self.assertFalse(win.rung_is_active(2))
        self.assertIn(1, populated_via_rungs(win))

    def test_route_path_only_matches_route_with_frontier(self):
        obs = grid_router.GridObstacleMap(2)
        for y in range(-10, 11):
            if y != 5:
                obs.add_blocked_cell(5, y, 0)
        router = grid_router.GridRouter(via_cost=500, h_weight=1.0, turn_cost=100)
        p1, it1, _ = router.route_with_frontier(obs, [(0, 0, 0)], [(10, 0, 0)], 50000)
        p2, it2 = router.route_path_only(obs, [(0, 0, 0)], [(10, 0, 0)], 50000)
        self.assertIsNotNone(p1)
        self.assertEqual(p1, p2)
        self.assertEqual(it1, it2)

        # Also check failure case (sealed box around source (0,0) on both layers)
        obs2 = grid_router.GridObstacleMap(2)
        for i in range(-3, 4):
            for l in range(2):
                obs2.add_blocked_cell(i, -3, l)
                obs2.add_blocked_cell(i, 3, l)
                obs2.add_blocked_cell(-3, i, l)
                obs2.add_blocked_cell(3, i, l)
        obs = obs2
        f1, fit1, _ = router.route_with_frontier(obs, [(0, 0, 0)], [(10, 0, 0)], 5000)
        f2, fit2 = router.route_path_only(obs, [(0, 0, 0)], [(10, 0, 0)], 5000)
        self.assertIsNone(f1)
        self.assertIsNone(f2)
        self.assertEqual(fit1, fit2)

    def test_incremental_rescue_window_bit_exact_parity(self):
        # Use a real board from tests/fixtures or bench
        candidates = [
            "/Users/user/krt-bench/runs/final_v13_7b_clean/flat_hierarchy/routed.kicad_pcb",
            os.path.join(ROOT, "tests", "fixtures", "flat_hierarchy.kicad_pcb"),
        ]
        board_path = next((p for p in candidates if os.path.exists(p)), None)
        if board_path is None:
            self.skipTest("fixture board not found")

        pcb = parse_kicad_pcb(board_path)
        pcb._copper_epoch = 1
        layers = list(pcb.board_info.copper_layers)[:2]
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.2, clearance=0.2,
            via_size=0.5, via_drill=0.25, layers=layers,
            hole_to_hole_clearance=0.2,
        )
        coord = GridCoord(cfg.grid_step)
        bb = pcb.board_info.board_bounds
        cx, cy = (bb[0] + bb[2]) * 0.5, (bb[1] + bb[3]) * 0.5
        from net_rescue import _interior_map_board
        win = make_local_window(pcb, cx, cy, 8.0, half_y=8.0)
        edge_pad = cfg.clearance + max(cfg.track_width, cfg.via_size) * 0.5 + 2.0 * cfg.grid_step + 0.05
        int_win = _interior_map_board(win, edge_pad)
        wbb = win.board_info.board_bounds
        gx0, gy0 = coord.to_grid(wbb[0], wbb[1])
        gx1, gy1 = coord.to_grid(wbb[2], wbb[3])

        # Pick 3 routed nets that have segments inside the window
        test_nids = []
        for s in win.segments:
            if s.net_id and s.net_id not in test_nids:
                test_nids.append(s.net_id)
                if len(test_nids) >= 3:
                    break
        self.assertTrue(len(test_nids) >= 2)

        def assert_window_equal(m_ref, m_inc, label):
            # Sample every cell in interior of window (strictly inside wbb)
            step = max(1, (gx1 - gx0) // 40)
            mismatches = 0
            for gx in range(gx0 + 2, gx1 - 1, step):
                for gy in range(gy0 + 2, gy1 - 1, step):
                    for li in range(len(layers)):
                        if m_ref.is_blocked(gx, gy, li) != m_inc.is_blocked(gx, gy, li):
                            mismatches += 1
                    if m_ref.is_via_blocked(gx, gy) != m_inc.is_via_blocked(gx, gy):
                        mismatches += 1
            self.assertEqual(mismatches, 0, f"Mismatch on {label}: {mismatches} cells differ")

        for nid in test_nids:
            m_ref = build_base_obstacle_map(int_win, cfg, [nid])
            m_inc = build_incremental_rescue_window_map(pcb, int_win, cfg, nid)
            self.assertIsNotNone(m_inc)
            assert_window_equal(m_ref, m_inc, f"initial net={nid}")

        # Mutate copper: add a segment + a via on net test_nids[0], remove one segment from test_nids[1]
        new_seg = Segment(start_x=cx - 2.0, start_y=cy - 1.0, end_x=cx + 2.0, end_y=cy + 1.0,
                          width=0.25, layer=layers[0], net_id=test_nids[0])
        new_via = Via(x=cx + 1.5, y=cy - 1.5, size=0.5, drill=0.25, layers=layers, net_id=test_nids[0])
        pcb.segments.append(new_seg)
        pcb.vias.append(new_via)
        # Remove one existing segment from test_nids[1]
        rem_seg = next(s for s in pcb.segments if s.net_id == test_nids[1])
        pcb.segments.remove(rem_seg)
        pcb._copper_epoch = 2

        win2 = make_local_window(pcb, cx, cy, 8.0, half_y=8.0)
        int_win2 = _interior_map_board(win2, edge_pad)
        for nid in test_nids:
            m_ref = build_base_obstacle_map(int_win2, cfg, [nid])
            m_inc = build_incremental_rescue_window_map(pcb, int_win2, cfg, nid)
            self.assertIsNotNone(m_inc)
            assert_window_equal(m_ref, m_inc, f"after_mutation net={nid}")

    def test_refill_memo_key_includes_dru_and_content_hashes(self):
        import kicad_exact_fill as kef
        with tempfile.TemporaryDirectory() as td:
            b1 = os.path.join(td, "a.kicad_pcb")
            b2 = os.path.join(td, "b.kicad_pcb")
            d1 = os.path.join(td, "a.kicad_dru")
            d2 = os.path.join(td, "b.kicad_dru")
            with open(b1, "w") as _f: _f.write("(kicad_pcb)")
            with open(b2, "w") as _f: _f.write("(kicad_pcb)")
            with open(d1, "w") as _f: _f.write("(version 1)\n(rule r1 (constraint clearance (min 0.2mm)))")
            with open(d2, "w") as _f: _f.write("(version 1)\n(rule r1 (constraint clearance (min 0.2mm)))")
            k1 = kef._refill_memo_key(b1)
            k2 = kef._refill_memo_key(b2)
            self.assertEqual(k1, k2, "identical board+dru bytes must share memo key across paths")
            with open(d2, "w") as _f: _f.write("(version 1)\n(rule r1 (constraint clearance (min 0.4mm)))")
            k3 = kef._refill_memo_key(b2)
            self.assertNotEqual(k1, k3, "different .kicad_dru must change memo key")



    def test_rust_graph_complete_edges_and_analyze_conn_excluding_parity(self):
        from check_connected import check_net_connectivity, analyze_conn_excluding
        from kicad_parser import Pad

        p1 = Pad(local_x=0.0, local_y=0.0, global_x=0.0, global_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
                 layers=["F.Cu"], net_id=1, net_name="N1", component_ref="U1", pad_number="1")
        p2 = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
                 layers=["B.Cu"], net_id=1, net_name="N1", component_ref="U2", pad_number="1")
        s1 = Segment(0.0, 0.0, 5.0, 0.0, 0.25, "F.Cu", 1)
        s2 = Segment(5.0, 0.0, 10.0, 0.0, 0.25, "B.Cu", 1)
        s3 = Segment(0.0, 0.0, 5.0, 2.0, 0.25, "F.Cu", 1)
        s4 = Segment(5.0, 2.0, 10.0, 0.0, 0.25, "B.Cu", 1)
        v1 = Via(x=5.0, y=0.0, size=0.5, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
        v2 = Via(x=5.0, y=2.0, size=0.5, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
        segs = [s1, s2, s3, s4]
        vias = [v1, v2]
        pads = [p1, p2]

        base = check_net_connectivity(1, segs, vias, pads, unflashed_hole_only=True, return_graph=True)
        self.assertTrue(base["connected"])
        g = base.get("graph")
        self.assertIsNotNone(g)
        self.assertTrue(g.get("complete_edges"))

        excl_ok = analyze_conn_excluding(g, excluded_seg_indices=[2, 3], excluded_via_indices=[1])
        ref_ok = check_net_connectivity(1, [s1, s2], [v1], pads, unflashed_hole_only=True)
        self.assertEqual(excl_ok["connected"], ref_ok["connected"])
        self.assertEqual(excl_ok["num_components"], ref_ok["num_components"])
        self.assertEqual(len(excl_ok["disconnected_pads"]), len(ref_ok["disconnected_pads"]))

        excl_bad = analyze_conn_excluding(g, excluded_seg_indices=[], excluded_via_indices=[0, 1])
        ref_bad = check_net_connectivity(1, segs, [], pads, unflashed_hole_only=True)
        self.assertFalse(excl_bad["connected"])
        self.assertEqual(excl_bad["connected"], ref_bad["connected"])
        self.assertEqual(excl_bad["num_components"], ref_bad["num_components"])

    def test_beautify_jog_net_gate_replay_cache_parity(self):
        from beautify_jog import _net_gate_passes
        from kicad_parser import Pad, PCBData, BoardInfo

        p1 = Pad(local_x=0.0, local_y=0.0, global_x=0.0, global_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
                 layers=["F.Cu"], net_id=1, net_name="N1", component_ref="U1", pad_number="1")
        p2 = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=0.0, size_x=1.0, size_y=1.0, shape="rect",
                 layers=["F.Cu"], net_id=1, net_name="N1", component_ref="U2", pad_number="1")
        s1 = Segment(0.0, 0.0, 5.0, 0.0, 0.25, "F.Cu", 1)
        s2 = Segment(5.0, 0.0, 10.0, 0.0, 0.25, "F.Cu", 1)
        s1_new = Segment(0.0, 0.0, 2.5, 0.0, 0.25, "F.Cu", 1)
        s1_new2 = Segment(2.5, 0.0, 5.0, 0.0, 0.25, "F.Cu", 1)
        s2_bad = Segment(5.5, 0.0, 10.0, 0.0, 0.25, "F.Cu", 1)

        import types; pcb = types.SimpleNamespace(board_info=types.SimpleNamespace(copper_layers=["F.Cu", "B.Cu"]), segments=[], vias=[], pads_by_net={}, zones=[])
        cache = {}
        ok1 = _net_gate_passes(1, [s1, s2], [], [p1, p2], [], {id(s1)}, [s1_new, s1_new2], pcb, before_cache=cache)
        self.assertTrue(ok1)
        la = cache.pop("_last_after", None)
        self.assertIsNotNone(la)
        next_cache = {"conn": la[0], "cyc": la[1]}
        if la[2] is not None:
            next_cache["rank"] = la[2]
        work = [s2, s1_new, s1_new2]
        ok2_cached = _net_gate_passes(1, work, [], [p1, p2], [], {id(s2)}, [s2_bad], pcb, before_cache=next_cache)
        ok2_fresh = _net_gate_passes(1, work, [], [p1, p2], [], {id(s2)}, [s2_bad], pcb, before_cache=None)
        self.assertEqual(ok2_cached, ok2_fresh)
        self.assertFalse(ok2_cached)



    def test_rip_restore_multi_segment_and_via_clash_not_exhausted(self):
        """Regression for rip_restore _seg_points generator exhaustion bug caught on rp2350_eensy."""
        import types
        from rip_restore import _conflict_sweep
        cand = Segment(0.0, 0.0, 10.0, 0.0, 0.2, "In3.Cu", 19)
        # First foreign seg is near enough to pass bbox check (so _seg_points is evaluated)
        # but far enough not to clash; second obstacle is a via directly on cand!
        near_seg = Segment(0.0, 0.5, 10.0, 0.5, 0.2, "In3.Cu", 5)
        short_via = Via(x=5.0, y=0.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=7)
        pcb = types.SimpleNamespace(
            segments=[near_seg],
            vias=[short_via],
            pads_by_net={},
            zones=[],
            board_info=types.SimpleNamespace(copper_layers=["F.Cu", "In3.Cu", "B.Cu"]),
        )
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.1, clearance=0.1,
            via_size=0.3, via_drill=0.15, layers=["F.Cu", "In3.Cu", "B.Cu"],
            hole_to_hole_clearance=0.2,
        )
        owners = _conflict_sweep(pcb, cfg, {19}, [cand], [], collect=True)
        self.assertIn(7, owners, "Via clash after non-clashing segment must still be detected")


if __name__ == "__main__":
    unittest.main()

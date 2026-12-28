"""Wave 10 Track 10B (wt10/bga-rust-accel) behavioral & exact-parity tests.

Covers:
1. Per-pad already-fanned detection & early bailout in bga_fanout/underpad.py.
2. Multi-blocker via-in-pad attribution & _has_transient_inflight separation in
   single_ended_routing.py.
3. Deferred fab-escalation warning, _window_value fast path parity, and
   pour_trace_only via-map skip in plane_pad_tap.py.
4. Rust BgaBallColumnMap (soft inner-layer via-column protection, net exemption,
   mutation_rev, FrontierSearch guard, clone_fresh, router channel steering,
   pitch >= 0.65mm gating).
5. Rust copy_via_rung_from, via_only direct stamping, add/remove rung spans,
   and single-net template cache parity with net_via_sizes across all rungs.
6. Rust find_matching_paren_ascii vs pure-Python find_matching_paren parity
   (including escaped quotes/backslashes, unterminated strings, non-ASCII).
7. bga_fanout/grid.py memo invalidation and staggered_lattice_diagnosis parity.
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import numpy as np
import grid_router
from kicad_parser import (
    BoardInfo, Footprint, Net, Pad, PCBData, Segment, Via,
    find_matching_paren, _PAREN_OR_QUOTE,
)
from routing_config import GridRouteConfig, GridCoord
from obstacle_map import (
    build_base_obstacle_map,
    _extract_bga_ball_columns_meta,
    _BASE_MAP_TEMPLATE_CACHE,
    _BASE_MAP_SEEN_KEYS,
)
from bga_fanout.grid import analyze_bga_grid, staggered_lattice_diagnosis
from bga_fanout.underpad import generate_underpad_escape
from plane_pad_tap import (
    _window_value, push_inflight_copper, pop_inflight_copper,
)
from single_ended_routing import _place_shrunk_via_in_pad_impl


def _make_bga_pcb(pitch=0.8, rows=4, cols=4, layers=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu")):
    pads = []
    nets = {0: Net(0, "")}
    pads_by_net = {}
    nid = 1
    nets[1] = Net(1, "+3V3")
    for r in range(rows):
        for c in range(cols):
            x = 10.0 + c * pitch
            y = 10.0 + r * pitch
            if (r, c) in ((0, 0), (1, 1)):
                p_nid = 1
                p_name = "+3V3"
            else:
                nid += 1
                p_nid = nid
                p_name = f"SIG_{r}_{c}"
                nets[p_nid] = Net(p_nid, p_name)
            p = Pad(
                component_ref="U1",
                pad_number=f"{chr(65 + r)}{c + 1}",
                global_x=x,
                global_y=y,
                local_x=c * pitch,
                local_y=r * pitch,
                size_x=min(0.3, pitch * 0.5),
                size_y=min(0.3, pitch * 0.5),
                shape="circle",
                layers=["F.Cu", "F.Mask", "F.Paste"],
                net_id=p_nid,
                net_name=p_name,
            )
            pads.append(p)
            pads_by_net.setdefault(p_nid, []).append(p)
    fp_bga = Footprint(reference="U1", footprint_name="BGA_TEST", x=10.0, y=10.0, rotation=0.0, layer="F.Cu", pads=pads)
    ext_pads = []
    for k, net in sorted(nets.items()):
        if k == 0:
            continue
        ep = Pad(
            component_ref="J1",
            pad_number=str(k),
            global_x=25.0 + k * 0.5,
            global_y=25.0,
            local_x=k * 0.5,
            local_y=0.0,
            size_x=0.4,
            size_y=0.4,
            shape="rect",
            layers=["F.Cu"],
            net_id=k,
            net_name=net.name,
        )
        ext_pads.append(ep)
        pads_by_net.setdefault(k, []).append(ep)
    fp_ext = Footprint(reference="J1", footprint_name="HDR", x=25.0, y=25.0, rotation=0.0, layer="F.Cu", pads=ext_pads)
    bi = BoardInfo(
        layers={l: i for i, l in enumerate(layers)},
        copper_layers=list(layers),
        board_bounds=(0.0, 0.0, 50.0, 50.0),
        board_outline=[(0.0, 0.0), (50.0, 0.0), (50.0, 50.0), (0.0, 50.0)],
    )
    pcb = PCBData(
        board_info=bi,
        nets=nets,
        footprints={"U1": fp_bga, "J1": fp_ext},
        pads_by_net=pads_by_net,
        segments=[],
        vias=[],
        zones=[],
    )
    return pcb, fp_bga


class TestUnderpadPerPadEligibility(unittest.TestCase):
    def test_sibling_ball_still_escaped_when_first_ball_fanned(self):
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pcb.segments.append(Segment(
            start_x=10.0, start_y=10.0, end_x=8.5, end_y=10.0,
            width=0.1, layer="F.Cu", net_id=1,
        ))
        pcb.segments.append(Segment(
            start_x=10.8, start_y=10.8, end_x=12.0, end_y=10.8,
            width=0.1, layer="B.Cu", net_id=1,
        ))
        tracks, vias, failed = generate_underpad_escape(
            fp, pcb, analyze_bga_grid(fp),
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.1, clearance=0.1, via_size=0.3, via_drill=0.15,
            exit_margin=0.5,
            net_filter_fn=lambda name: name == "+3V3",
            verbose=False,
            dogbone=True,
        )
        self.assertEqual(failed, [])
        touches_b2 = any(
            (abs(t["start"][0] - 10.8) < 0.06 and abs(t["start"][1] - 10.8) < 0.06)
            or (abs(t["end"][0] - 10.8) < 0.06 and abs(t["end"][1] - 10.8) < 0.06)
            for t in tracks
        ) or any(
            abs(v["x"] - 10.8) < 0.06 and abs(v["y"] - 10.8) < 0.06
            for v in vias
        )
        self.assertTrue(touches_b2, "Bare sibling ball B2 should be escaped even though A1 is fanned")

    def test_early_bailout_when_all_filtered_balls_fanned(self):
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pcb.segments.append(Segment(10.0, 10.0, 8.5, 10.0, 0.1, "F.Cu", 1))
        pcb.vias.append(Via(10.8, 10.8, 0.25, 0.15, ["F.Cu", "B.Cu"], 1))
        tracks, vias, failed = generate_underpad_escape(
            fp, pcb, analyze_bga_grid(fp),
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.1, clearance=0.1, via_size=0.3, via_drill=0.15,
            exit_margin=0.5,
            net_filter_fn=lambda name: name == "+3V3",
            verbose=False,
            dogbone=True,
        )
        self.assertEqual((tracks, vias, failed), ([], [], []))


class TestMultiBlockerViaInPadBlame(unittest.TestCase):
    def test_blames_all_inner_layer_tracks_even_with_same_net_inprogress_vias(self):
        pcb, fp = _make_bga_pcb(pitch=0.4, rows=4, cols=4)
        pcb.segments.append(Segment(9.5, 10.4, 11.5, 10.4, 0.1, "In1.Cu", 2))
        pcb.segments.append(Segment(10.4, 9.5, 10.4, 11.5, 0.1, "In2.Cu", 3))
        for sx, sy, ex, ey in [
            (10.0, 10.0, 10.8, 10.0),
            (10.0, 10.8, 10.8, 10.8),
            (10.0, 10.0, 10.0, 10.8),
            (10.8, 10.0, 10.8, 10.8),
        ]:
            pcb.segments.append(Segment(sx, sy, ex, ey, 0.1, "F.Cu", 4))
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.1, via_size=0.3, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            hole_to_hole_clearance=0.2, board_edge_clearance=0.2,
        )
        obs = grid_router.GridObstacleMap(4)
        pad_b2 = [p for p in fp.pads if p.pad_number == "B2"][0]
        inprog_vias = [Via(20.0, 20.0, 0.3, 0.15, ["F.Cu", "B.Cu"], 1)]
        res = _place_shrunk_via_in_pad_impl(
            pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
            ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            same_net_inprogress_vias=inprog_vias,
        )
        self.assertIsNone(res)
        blame = getattr(pcb, "_via_unblock_blame", {}).get(1, set())
        self.assertIn(2, blame)
        self.assertIn(3, blame)

    def test_transient_inflight_does_not_poison_failure_cache(self):
        pcb, fp = _make_bga_pcb(pitch=0.4, rows=4, cols=4)
        pcb.segments.append(Segment(9.5, 10.4, 11.5, 10.4, 0.1, "In1.Cu", 2))
        for sx, sy, ex, ey in [
            (10.0, 10.0, 10.8, 10.0),
            (10.0, 10.8, 10.8, 10.8),
            (10.0, 10.0, 10.0, 10.8),
            (10.8, 10.0, 10.8, 10.8),
        ]:
            pcb.segments.append(Segment(sx, sy, ex, ey, 0.1, "F.Cu", 4))
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.1, via_size=0.3, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            hole_to_hole_clearance=0.2, board_edge_clearance=0.2,
        )
        obs = grid_router.GridObstacleMap(4)
        pad_b2 = [p for p in fp.pads if p.pad_number == "B2"][0]
        tok = push_inflight_copper(
            pcb,
            [Segment(10.4, 9.5, 10.4, 11.5, 0.1, "In2.Cu", 3)],
            [],
        )
        try:
            res = _place_shrunk_via_in_pad_impl(
                pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
                ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            )
            self.assertIsNone(res)
            self.assertEqual(len(getattr(pcb, "_via_unblock_failed", set())), 0)
        finally:
            pop_inflight_copper(pcb, tok)


class TestBgaBallColumnProtection(unittest.TestCase):
    def test_rust_column_map_exemption_and_layer_filtering(self):
        obs = grid_router.GridObstacleMap(4)
        self.assertFalse(obs.has_bga_ball_columns())
        balls = np.array([[10, 10, 2, 0, 7]], dtype=np.int32)
        obs.set_bga_ball_columns(balls, 5000)
        self.assertTrue(obs.has_bga_ball_columns())
        self.assertEqual(obs.get_layer_proximity_cost(10, 10, 0), 0)
        self.assertEqual(obs.get_layer_proximity_cost(10, 10, 1), 5000)
        self.assertEqual(obs.get_layer_proximity_cost(11, 11, 2), 5000)
        self.assertEqual(obs.get_layer_proximity_cost(12, 12, 2), 0)
        prev = obs.set_bga_ball_exempt_net(7)
        self.assertEqual(prev, 0)
        self.assertEqual(obs.get_layer_proximity_cost(10, 10, 1), 0)
        fresh = obs.clone_fresh()
        self.assertTrue(fresh.has_bga_ball_columns())
        self.assertEqual(fresh.get_layer_proximity_cost(10, 10, 1), 5000)
        self.assertNotEqual(obs.content_digest(), fresh.content_digest())

    def test_router_steers_foreign_inner_route_into_channel(self):
        obs = grid_router.GridObstacleMap(4)
        balls = np.array([[10, 10, 2, 0, 7]], dtype=np.int32)
        obs.set_bga_ball_columns(balls, 8000)
        router = grid_router.GridRouter(via_cost=50000, h_weight=1.0)
        obs.set_bga_ball_exempt_net(99)
        path_foreign = router.route_multi(obs, [(5, 10, 1)], [(15, 10, 1)], 5000)[0]
        self.assertIsNotNone(path_foreign)
        self.assertNotIn((10, 10, 1), path_foreign)
        obs.set_bga_ball_exempt_net(7)
        path_own = router.route_multi(obs, [(5, 10, 1)], [(15, 10, 1)], 5000)[0]
        self.assertIsNotNone(path_own)
        self.assertIn((10, 10, 1), path_own)

    def test_pitch_gating_excludes_04mm_includes_08mm(self):
        pcb_fine, _ = _make_bga_pcb(pitch=0.4, rows=4, cols=4)
        self.assertEqual(_extract_bga_ball_columns_meta(pcb_fine), ())
        pcb_std, _ = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        meta = _extract_bga_ball_columns_meta(pcb_std)
        self.assertEqual(len(meta), 16)


class TestObstacleRungAndTemplateParity(unittest.TestCase):
    def test_copy_via_rung_from_and_via_only_direct_parity(self):
        pcb, _ = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pcb.segments.append(Segment(5.0, 5.0, 9.0, 5.5, 0.15, "F.Cu", 2))
        pcb.segments.append(Segment(5.0, 7.0, 9.0, 7.0, 0.15, "In1.Cu", 3))
        pcb.vias.append(Via(6.0, 6.0, 0.35, 0.15, ["F.Cu", "B.Cu"], 2))
        layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
        m_full = grid_router.GridObstacleMap(4)
        m_vo = grid_router.GridObstacleMap(4)
        m_full.stamp_segments_direct(
            pcb.segments, [1], layers, [0.1] * 4, [0.1] * 4,
            0.1, 0.1, 0.1, None, None, None, 0.0, 0.3, 0.05, 1e-9,
        )
        m_vo.stamp_segments_via_only_direct(
            pcb.segments, [1], layers, [0.1] * 4, [0.1] * 4,
            0.1, 0.1, 0.1, None, None, None, 0.0, 0.3, 0.05, 1e-9, False,
        )
        m_full.stamp_vias_direct(
            pcb.vias, [1], layers, 0.3, [0.1] * 4,
            0.1, 0.1, None, None, None, 0.0, 0.15, 0.05,
        )
        m_vo.stamp_vias_via_only_direct(
            pcb.vias, [1], layers, 0.3, [0.1] * 4,
            0.1, 0.1, None, None, None, 0.0, 0.15, 0.05,
        )
        self.assertEqual(m_vo.get_stats()[0], 0)
        self.assertEqual(m_vo.blocked_via_cells_at_rung(0), m_full.blocked_via_cells_at_rung(0))
        dst1 = grid_router.GridObstacleMap(4)
        dst2 = grid_router.GridObstacleMap(4)
        dst1.copy_via_rung_from(2, m_vo, 0)
        cells = m_vo.blocked_via_cells_at_rung(0)
        dst2.add_blocked_vias_rung_batch(2, np.asarray(cells, dtype=np.int32))
        self.assertEqual(dst1.blocked_via_cells_at_rung(2), dst2.blocked_via_cells_at_rung(2))
        self.assertEqual(dst1.content_digest(), dst2.content_digest())

    def test_template_cache_parity_with_net_via_sizes(self):
        pcb, _ = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pcb.segments.append(Segment(5.0, 5.0, 8.0, 5.0, 0.15, "F.Cu", 2))
        pcb.vias.append(Via(6.0, 6.0, 0.35, 0.15, ["F.Cu", "B.Cu"], 3))
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.1, via_size=0.3, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            hole_to_hole_clearance=0.2, board_edge_clearance=0.2,
            net_via_sizes={1: (0.45, 0.2), 2: (0.45, 0.2)},
        )
        _BASE_MAP_TEMPLATE_CACHE.clear()
        _BASE_MAP_SEEN_KEYS.clear()
        old_env = os.environ.get("KICAD_BASE_MAP_TEMPLATE")
        try:
            os.environ["KICAD_BASE_MAP_TEMPLATE"] = "0"
            m_ref = build_base_obstacle_map(pcb, cfg, [2])
            os.environ["KICAD_BASE_MAP_TEMPLATE"] = "1"
            build_base_obstacle_map(pcb, cfg, [3])
            build_base_obstacle_map(pcb, cfg, [4])
            m_hit = build_base_obstacle_map(pcb, cfg, [2])
            for r in range(3):
                self.assertEqual(
                    m_ref.blocked_via_cells_at_rung(r),
                    m_hit.blocked_via_cells_at_rung(r),
                )
            self.assertEqual(m_ref.get_stats()[:2], m_hit.get_stats()[:2])
        finally:
            if old_env is None:
                os.environ.pop("KICAD_BASE_MAP_TEMPLATE", None)
            else:
                os.environ["KICAD_BASE_MAP_TEMPLATE"] = old_env


class TestSexprAndTapAndGridParity(unittest.TestCase):
    def _py_find_matching_paren(self, content: str, open_idx: int) -> int:
        depth = 0
        i = open_idx
        n = len(content)
        search = _PAREN_OR_QUOTE.search
        find_quote = content.find
        while True:
            m = search(content, i)
            if m is None:
                return n
            j = m.start()
            c = content[j]
            if c == "(":
                depth += 1
                i = j + 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    return j + 1
                i = j + 1
            else:
                i = j + 1
                while True:
                    k = find_quote('"', i)
                    if k == -1:
                        return n
                    nb = 0
                    while k - 1 - nb >= 0 and content[k - 1 - nb] == "\\":
                        nb += 1
                    if nb % 2 == 0:
                        i = k + 1
                        break
                    i = k + 1

    def test_find_matching_paren_rust_python_parity(self):
        cases = [
            ("(a (b (c)) d)", 0),
            ("(a (b (c)) d)", 3),
            ('(fp "MPN(CT" (pad 1))', 0),
            ('(fp "esc\\")(" (pad 1))', 0),
            ('(fp "even\\\\" (pad 1))', 0),
            ('(unterminated "abc\\"', 0),
            ("a)b(c)", 0),
            ("()", 10),
            ('(unicode "\u00b5F (10)" (pad 1))', 0),
        ]
        for s, idx in cases:
            self.assertEqual(
                find_matching_paren(s, idx),
                self._py_find_matching_paren(s, idx),
                f"Mismatch on {s!r}@{idx}",
            )

    def test_window_value_fast_path_exactness(self):
        pts_list = [[1.0, 2.0], [3.0, 4.0]]
        pts_tuple = ((1.0, 2.0), (3.0, 4.0))
        self.assertEqual(_window_value(pts_list), ((1.0, 2.0), (3.0, 4.0)))
        self.assertEqual(_window_value(pts_tuple), ((1.0, 2.0), (3.0, 4.0)))
        self.assertEqual(_window_value([1, 2, "a", None]), (1, 2, "a", None))
        mixed = (1.0, {"k": [1, 2]})
        self.assertEqual(_window_value(mixed), (1.0, (("k", (1, 2)),)))

    def test_bga_grid_memo_and_staggered_parity(self):
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        g1 = analyze_bga_grid(fp)
        g2 = analyze_bga_grid(fp)
        self.assertEqual(g1, g2)
        self.assertIsNot(g1, g2)
        # Mutating returned copy must not corrupt memo
        g1.rows.append(999.0)
        g2b = analyze_bga_grid(fp)
        self.assertNotIn(999.0, g2b.rows)
        self.assertIsNone(staggered_lattice_diagnosis(fp, g2))
        fp.pads[0].global_x += 0.2
        g3 = analyze_bga_grid(fp)
        self.assertNotEqual(g2, g3)


    def test_frontier_search_invalidates_on_bga_column_mutation(self):
        from grid_router import GridObstacleMap, GridRouter
        obs = GridObstacleMap(4)
        obs.set_bga_ball_columns(np.asarray([[10, 10, 2, 0, 7]], dtype=np.int32), 6000)
        router = GridRouter(via_cost=5000, h_weight=1.0, turn_cost=500)
        fs = router.start_frontier_search(
            obs, [(0, 10, 1)], [(25, 10, 1)], 5,
        )
        res = fs.run(router, obs, 5)
        self.assertIsNone(res[0])
        # Mutating bga_ball_exempt_net MUST bump mutation_rev and reject resume
        obs.set_bga_ball_exempt_net(7)
        with self.assertRaises(ValueError):
            fs.run(router, obs, 5)
        # Same for clear_bga_ball_columns
        fs2 = router.start_frontier_search(
            obs, [(0, 10, 1)], [(25, 10, 1)], 5,
        )
        fs2.run(router, obs, 5)
        obs.clear_bga_ball_columns()
        self.assertFalse(obs.has_bga_ball_columns())
        with self.assertRaises(ValueError):
            fs2.run(router, obs, 5)

    def test_rung_proxies_drop_static_track_cells_and_route_via_groups(self):
        from grid_router import GridObstacleMap
        from obstacle_map import _RungPassStampProxy, _RungTargetProxy
        obs = GridObstacleMap(2)
        p_pass = _RungPassStampProxy(obs)
        p_pass.add_static_blocked_cell(3, 4, 0)
        p_pass.add_blocked_cell(3, 5, 1)
        self.assertFalse(obs.is_blocked(3, 4, 0))
        self.assertFalse(obs.is_blocked(3, 5, 1))

        p_tgt = _RungTargetProxy(obs, 1)
        p_tgt.add_static_blocked_cell(6, 7, 0)
        self.assertFalse(obs.is_blocked(6, 7, 0))
        spans = np.asarray([[0, -1, 1]], dtype=np.int32)
        p_tgt.add_via_offset_span_groups([(10, 10, spans)])
        self.assertFalse(obs.is_via_blocked(10, 10))
        self.assertTrue(obs.is_via_blocked_rung(10, 10, 1))
        self.assertTrue(obs.is_via_blocked_rung(10, 9, 1))
        self.assertTrue(obs.is_via_blocked_rung(10, 11, 1))

    def test_bga_column_meta_invalidates_on_footprint_move(self):
        from obstacle_map import _extract_bga_ball_columns_meta
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        # Add a second pad on net 1 so it qualifies as a multi-pad net
        extra_pad = Pad(
            global_x=50.0, global_y=50.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4,
            shape="circle", layers=["F.Cu"], net_id=1, net_name="N1", drill=0.0,
            pad_number="99", component_ref="R1",
        )
        pcb.pads_by_net[1].append(extra_pad)
        m1 = _extract_bga_ball_columns_meta(pcb)
        self.assertGreater(len(m1), 0)
        # Move footprint in place
        fp.x += 5.0
        for p in fp.pads:
            p.global_x += 5.0
        m2 = _extract_bga_ball_columns_meta(pcb)
        self.assertNotEqual(m1, m2)
        self.assertAlmostEqual(m2[0][0] - m1[0][0], 5.0, places=5)

    def test_tap_pad_with_escalation_defers_warning_until_success(self):
        from unittest.mock import patch
        import plane_pad_tap as ppt
        from types import SimpleNamespace
        pad = SimpleNamespace(
            component_ref="IC1", pad_number="A1", net_id=1,
            global_x=10.0, global_y=10.0, size_x=0.25, size_y=0.25,
            layers=["F.Cu"], drill=0.0,
        )
        cfg = GridRouteConfig(track_width=0.1, clearance=0.1, via_size=0.4, via_drill=0.2,
                              layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        pcb = PCBData(
            board_info=BoardInfo(layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
                                 copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]),
            nets={1: Net(1, "N1")}, footprints={}, pads_by_net={1: [pad]},
            segments=[], vias=[], zones=[],
        )
        fail_res = ppt.TapResult(success=False)
        ok_via_res = ppt.TapResult(success=True, via={"x": 10.0, "y": 10.0, "size": 0.25, "drill": 0.15})
        ok_reuse_res = ppt.TapResult(success=True, via=None, reused_via_pos=(10.0, 10.0))
        # 1. All rungs fail -> warn_fab_escalation must NOT be called
        with patch.object(ppt, "try_tap_pad", return_value=fail_res), \
             patch("list_nets.warn_fab_escalation") as mock_warn:
            res = ppt.tap_pad_with_escalation(pad, "F.Cu", 1, pcb, cfg, 2.0, 0.4, 0.2)
            self.assertFalse(res.success)
            self.assertEqual(mock_warn.call_count, 0)
        # 2. Default fails, escalated rung succeeds -> warn_fab_escalation called once
        # 2. Reused via (via=None) on escalated rung -> NO via escalation warning
        calls_reuse = [fail_res, ok_reuse_res]
        with patch.object(ppt, "try_tap_pad", side_effect=lambda *a, **kw: calls_reuse.pop(0)), \
             patch("list_nets.warn_fab_escalation") as mock_warn:
            res = ppt.tap_pad_with_escalation(pad, "F.Cu", 1, pcb, cfg, 2.0, 0.4, 0.2)
            self.assertTrue(res.success)
            self.assertEqual(mock_warn.call_count, 0)
        # 3. Default fails, escalated rung emits a new via -> warn_fab_escalation called once
        calls = [fail_res, ok_via_res]
        with patch.object(ppt, "try_tap_pad", side_effect=lambda *a, **kw: calls.pop(0)), \
             patch("list_nets.warn_fab_escalation") as mock_warn:
            res = ppt.tap_pad_with_escalation(pad, "F.Cu", 1, pcb, cfg, 2.0, 0.4, 0.2)
            self.assertTrue(res.success)
            self.assertEqual(mock_warn.call_count, 1)


    def test_detect_true_bga_pitch_rejects_soic_qfn_and_accepts_bga(self):
        from bga_fanout.grid import detect_true_bga_pitch
        # 1. Genuine 4x4 BGA (0.8mm) and 7x7 WLCSP (0.4mm) -> accepted
        _, fp_bga = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        self.assertAlmostEqual(detect_true_bga_pitch(fp_bga), 0.8, places=4)
        _, fp_wlcsp = _make_bga_pcb(pitch=0.4, rows=7, cols=7)
        self.assertAlmostEqual(detect_true_bga_pitch(fp_wlcsp), 0.4, places=4)
        # 2. SOIC-16 (2 rows x 8 cols at 1.27mm pitch) -> rejected
        soic_pads = []
        for row_i, y in enumerate((0.0, 5.4)):
            for col_i in range(8):
                soic_pads.append(Pad(
                    global_x=col_i * 1.27, global_y=y, local_x=col_i * 1.27, local_y=y,
                    size_x=0.6, size_y=1.5, shape="rect", layers=["F.Cu"],
                    net_id=row_i * 8 + col_i + 1, net_name="N", drill=0.0,
                    pad_number=str(row_i * 8 + col_i + 1), component_ref="U_SOIC",
                ))
        fp_soic = Footprint(reference="U_SOIC", footprint_name="SOIC-16",
                            x=0.0, y=0.0, rotation=0.0, layer="F.Cu", pads=soic_pads)
        self.assertIsNone(detect_true_bga_pitch(fp_soic))
        # 3. QFN-24 (6 pads per side on perimeter + 1 large thermal pad) -> rejected
        qfn_pads = []
        pid = 1
        for i in range(6):
            for gx, gy in [(i * 0.5, 0.0), (i * 0.5, 4.0), (-0.5, 0.75 + i * 0.5), (3.0, 0.75 + i * 0.5)]:
                qfn_pads.append(Pad(
                    global_x=gx, global_y=gy, local_x=gx, local_y=gy,
                    size_x=0.25, size_y=0.25, shape="rect", layers=["F.Cu"],
                    net_id=pid, net_name="N", drill=0.0,
                    pad_number=str(pid), component_ref="U_QFN",
                ))
                pid += 1
        # Exposed thermal pad in the center
        qfn_pads.append(Pad(
            global_x=1.25, global_y=2.0, local_x=1.25, local_y=2.0,
            size_x=2.0, size_y=2.0, shape="rect", layers=["F.Cu"],
            net_id=1, net_name="GND", drill=0.0,
            pad_number="EP", component_ref="U_QFN",
        ))
        fp_qfn = Footprint(reference="U_QFN", footprint_name="QFN-24",
                           x=0.0, y=0.0, rotation=0.0, layer="F.Cu", pads=qfn_pads)
        self.assertIsNone(detect_true_bga_pitch(fp_qfn))


    def test_bga_column_attach_requires_6_plus_layers(self):
        from obstacle_map import _attach_bga_ball_columns
        from grid_router import GridObstacleMap
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pcb.pads_by_net[1].append(Pad(
            global_x=50.0, global_y=50.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["F.Cu"],
            net_id=1, net_name="N1", drill=0.0, pad_number="99", component_ref="R1",
        ))
        cfg4 = GridRouteConfig(
            track_width=0.1, clearance=0.09, via_size=0.25, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        obs4 = GridObstacleMap(4)
        _attach_bga_ball_columns(obs4, pcb, cfg4, GridCoord(0.05),
                                 {"F.Cu": 0, "In1.Cu": 1, "In2.Cu": 2, "B.Cu": 3})
        self.assertFalse(obs4.has_bga_ball_columns())
        cfg6 = GridRouteConfig(
            track_width=0.1, clearance=0.09, via_size=0.25, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"],
        )
        obs6 = GridObstacleMap(6)
        _attach_bga_ball_columns(obs6, pcb, cfg6, GridCoord(0.05),
                                 {"F.Cu": 0, "In1.Cu": 1, "In2.Cu": 2, "In3.Cu": 3, "In4.Cu": 4, "B.Cu": 5})
        self.assertTrue(obs6.has_bga_ball_columns())



class TestCodexR1BlockerRegressions(unittest.TestCase):
    def test_blocker1_unaligned_and_invalid_shape_arrays_safe_and_atomic(self):
        obs = grid_router.GridObstacleMap(4)
        # Unaligned byte-strided int32 view -> safely normalized without UB
        raw = bytearray(1 + 3 * 4)
        np.frombuffer(raw, dtype=np.int32, offset=1, count=3)[:] = [10, 5, 7]
        unaligned = np.frombuffer(raw, dtype=np.int32, offset=1, count=3).reshape(1, 3)
        obs.add_blocked_via_spans_rung_batch(1, unaligned)
        self.assertTrue(obs.is_via_blocked_rung(10, 6, 1))
        obs.remove_blocked_via_spans_rung_batch(1, unaligned)
        self.assertFalse(obs.is_via_blocked_rung(10, 6, 1))

        # Wrong-column spans -> ValueError before mutating
        with self.assertRaises(ValueError):
            obs.add_blocked_via_spans_rung_batch(1, np.zeros((1, 2), dtype=np.int32))
        with self.assertRaises(ValueError):
            obs.remove_blocked_via_spans_rung_batch(0, np.zeros((1, 2), dtype=np.int32))

        # Valid BGA columns installed, then invalid call must raise ValueError & preserve prior map
        obs.set_bga_ball_columns(np.asarray([[10, 10, 1, 0, 5]], dtype=np.int32), 6000)
        d_before = obs.content_digest()
        with self.assertRaises(ValueError):
            obs.set_bga_ball_columns(np.asarray([[10, 10, 1, 0]], dtype=np.int32), 6000)
        with self.assertRaises(ValueError):
            obs.set_bga_ball_columns(np.asarray([[10, 10, 65, 0, 5]], dtype=np.int32), 6000)
        self.assertTrue(obs.has_bga_ball_columns())
        self.assertEqual(obs.content_digest(), d_before)

    def test_blocker2_plane_drop_bailout_matches_downstream_predicate(self):
        from bga_fanout.underpad import generate_underpad_escape
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        # Ensure net 1 has >=2 pads on board (eligible for plane_drop_nets={1})
        pcb.pads_by_net[1].append(Pad(
            global_x=30.0, global_y=30.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["F.Cu"],
            net_id=1, net_name="N1", drill=0.0, pad_number="99", component_ref="R99",
        ))
        # only_pad_keys=set() makes signal_pads empty, while plane_drop_nets={1}
        # is NOT in plane_net_ids (so plane_pads is empty, yet fp_pads has net 1!).
        segs, vias, failed = generate_underpad_escape(
            fp, pcb, analyze_bga_grid(fp),
            exit_margin=0.5,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.1, clearance=0.1, via_size=0.35, via_drill=0.2,
            only_pad_keys=set(),
            plane_drop_nets={1},
            verbose=False,
        )
        self.assertEqual(failed, [])
        self.assertGreater(len(vias), 0, "plane_drop_nets ball must not be dropped by early bailout")
        self.assertEqual(len(segs), len(vias))

    def test_blocker3_fanned_pad_identity_and_inner_via_layer(self):
        from bga_fanout.underpad import generate_underpad_escape
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        # Coincident B.Cu pad at same XY as F.Cu pad A1 (net 1) on a different net (99)
        p0 = fp.pads[0]
        p_back = Pad(
            global_x=p0.global_x, global_y=p0.global_y,
            local_x=p0.local_x, local_y=p0.local_y,
            size_x=0.3, size_y=0.3, shape="circle", layers=["B.Cu"],
            net_id=99, net_name="BACK_NET", drill=0.0, pad_number="B_COINC",
            component_ref=fp.reference,
        )
        fp.pads.append(p_back)
        pcb.nets[99] = Net(99, "BACK_NET")
        p_rback = Pad(
            global_x=35.0, global_y=35.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["B.Cu"],
            net_id=99, net_name="BACK_NET", drill=0.0, pad_number="1", component_ref="R_BACK",
        )
        pcb.pads_by_net[99] = [p_back, p_rback]
        pcb.footprints["R_BACK"] = Footprint(
            reference="R_BACK", footprint_name="R", x=35.0, y=35.0,
            rotation=0.0, layer="B.Cu", pads=[p_rback],
        )
        # Fan ONLY the front pad (net 1 on F.Cu)
        pcb.segments.append(Segment(
            p0.global_x, p0.global_y, p0.global_x - 1.0, p0.global_y, 0.1, "F.Cu", 1
        ))
        segs, vias, failed = generate_underpad_escape(
            fp, pcb, analyze_bga_grid(fp),
            exit_margin=0.5,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.1, clearance=0.1, via_size=0.35, via_drill=0.2,
            net_filter_fn=lambda n: n == "BACK_NET",
            verbose=False,
        )
        # Must NOT be silently skipped by coincident F.Cu copper (either routed or honestly reported in failed)
        self.assertGreater(len(segs) + len(vias) + len(failed), 0, "F.Cu copper must not suppress coincident B.Cu pad")
        # Also verify an In1.Cu pad pierced by an F.Cu-In2.Cu blind via IS detected as already fanned
        p_in1 = Pad(
            global_x=15.0, global_y=15.0, local_x=5.0, local_y=5.0,
            size_x=0.3, size_y=0.3, shape="circle", layers=["In1.Cu"],
            net_id=98, net_name="IN1_NET", drill=0.0, pad_number="IN1_P",
            component_ref=fp.reference,
        )
        p_in1_r = Pad(
            global_x=36.0, global_y=36.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["In1.Cu"],
            net_id=98, net_name="IN1_NET", drill=0.0, pad_number="1", component_ref="R_IN1",
        )
        fp.pads.append(p_in1)
        pcb.nets[98] = Net(98, "IN1_NET")
        pcb.pads_by_net[98] = [p_in1, p_in1_r]
        pcb.footprints["R_IN1"] = Footprint(
            reference="R_IN1", footprint_name="R", x=36.0, y=36.0,
            rotation=0.0, layer="F.Cu", pads=[p_in1_r],
        )
        pcb.vias.append(Via(15.0, 15.0, 0.3, 0.15, ["F.Cu", "In2.Cu"], 98))
        s2, v2, f2 = generate_underpad_escape(
            fp, pcb, analyze_bga_grid(fp), exit_margin=0.5,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.1, clearance=0.1, via_size=0.35, via_drill=0.2,
            net_filter_fn=lambda n: n == "IN1_NET", verbose=False,
        )
        self.assertEqual((len(s2), len(v2), f2), (0, 0, []), "F.Cu-In2.Cu blind via must mark In1.Cu pad as fanned")

    def test_blocker4_template_vs_cold_rung_refcount_and_post_removal_parity(self):
        import os
        from obstacle_map import build_base_obstacle_map, _BASE_MAP_TEMPLATE_CACHE, _BASE_MAP_SEEN_KEYS
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        # 2 overlapping foreign segments on net 2 so cold vs raw template would differ in refcount
        pcb.segments.append(Segment(15.0, 15.0, 17.0, 15.0, 0.15, "F.Cu", 2))
        pcb.segments.append(Segment(15.0, 15.0, 17.0, 15.0, 0.15, "B.Cu", 2))
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.1, via_size=0.5, via_drill=0.25,
            grid_step=0.1, layers=["F.Cu", "B.Cu"],
            net_via_sizes={1: (0.6, 0.3)},
        )
        _BASE_MAP_TEMPLATE_CACHE.clear()
        _BASE_MAP_SEEN_KEYS.clear()
        _prev_tpl = os.environ.get("KICAD_BASE_MAP_TEMPLATE")
        try:
            os.environ["KICAD_BASE_MAP_TEMPLATE"] = "0"
            m_cold = build_base_obstacle_map(pcb, cfg, [1])
            os.environ["KICAD_BASE_MAP_TEMPLATE"] = "1"
            # Touch 1 (admit), Touch 2 (build tpl), Touch 3 (clone hit)
            _ = build_base_obstacle_map(pcb, cfg, [3])
            _ = build_base_obstacle_map(pcb, cfg, [4])
            self.assertGreater(len(_BASE_MAP_TEMPLATE_CACHE), 0, "Template cache must be populated")
            m_tpl = build_base_obstacle_map(pcb, cfg, [1])
        finally:
            if _prev_tpl is None:
                os.environ.pop("KICAD_BASE_MAP_TEMPLATE", None)
            else:
                os.environ["KICAD_BASE_MAP_TEMPLATE"] = _prev_tpl
        from obstacle_cache import via_rungs as _vr
        active_r = [i for i, p in enumerate(_vr(cfg, pcb), 1) if p == (0.6, 0.3)][0]
        self.assertGreater(m_cold.rung_len(active_r), 0)
        self.assertEqual(m_cold.content_digest(), m_tpl.content_digest())
        # Verify post-removal refcount parity at active_r on the overlapping segment center
        gx, gy = GridCoord(0.1).to_grid(16.0, 15.0)
        self.assertTrue(m_cold.is_via_blocked_rung(gx, gy, active_r))
        self.assertTrue(m_tpl.is_via_blocked_rung(gx, gy, active_r))
        m_cold.remove_blocked_via_rung(active_r, gx, gy)
        m_tpl.remove_blocked_via_rung(active_r, gx, gy)
        self.assertEqual(
            m_cold.is_via_blocked_rung(gx, gy, active_r),
            m_tpl.is_via_blocked_rung(gx, gy, active_r),
            "Template and cold maps must have identical rung refcount after 1 removal",
        )
        self.assertFalse(m_tpl.is_via_blocked_rung(gx, gy, active_r))

    def test_blocker5_bga_column_cache_invalidates_on_pad_move_and_fp_split(self):
        from obstacle_map import (
            _extract_bga_ball_columns_meta, build_base_obstacle_map,
            _BASE_MAP_TEMPLATE_CACHE, _BASE_MAP_SEEN_KEYS,
        )
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pcb.pads_by_net[1].append(Pad(
            global_x=50.0, global_y=50.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["F.Cu"],
            net_id=1, net_name="N1", drill=0.0, pad_number="99", component_ref="R99",
        ))
        m1 = _extract_bga_ball_columns_meta(pcb)
        self.assertGreater(len(m1), 0)
        # Move ONLY one pad by 0.01mm (without changing fp.x/fp.y!)
        fp.pads[0].global_x += 0.01
        m2 = _extract_bga_ball_columns_meta(pcb)
        self.assertNotEqual(m1, m2)
        # Prime 6L template cache, then split 16-pad BGA into two 8-pad footprints
        cfg6 = GridRouteConfig(
            track_width=0.1, clearance=0.09, via_size=0.35, via_drill=0.2,
            grid_step=0.1, layers=["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"],
        )
        _BASE_MAP_TEMPLATE_CACHE.clear()
        _BASE_MAP_SEEN_KEYS.clear()
        _ = build_base_obstacle_map(pcb, cfg6, [3])
        m_before = build_base_obstacle_map(pcb, cfg6, [4])
        self.assertTrue(m_before.has_bga_ball_columns())
        fp2 = Footprint(reference="U2_B", footprint_name="BGA_SPLIT",
                        x=fp.x, y=fp.y, rotation=0.0, layer="F.Cu", pads=fp.pads[8:])
        fp.pads = fp.pads[:8]
        pcb.footprints["U2_B"] = fp2
        m_after = build_base_obstacle_map(pcb, cfg6, [4])
        self.assertFalse(m_after.has_bga_ball_columns(), "Split 8+8 footprints must not inherit stale BGA columns")

    def test_blocker6_pending_same_net_via_does_not_poison_outer_or_inner_memo(self):
        from single_ended_routing import _place_shrunk_via_in_pad
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pad_b2 = [p for p in fp.pads if p.pad_number == "B2"][0]
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.1, via_size=0.3, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            hole_to_hole_clearance=0.2, board_edge_clearance=0.2,
        )
        obs = grid_router.GridObstacleMap(4)
        # Box pad_b2 on F.Cu so only in-pad via can succeed (no off-pad escape stub)
        px, py = pad_b2.global_x, pad_b2.global_y
        for sx, sy, ex, ey in [
            (px - 0.35, py - 0.35, px + 0.35, py - 0.35),
            (px - 0.35, py + 0.35, px + 0.35, py + 0.35),
            (px - 0.35, py - 0.35, px - 0.35, py + 0.35),
            (px + 0.35, py - 0.35, px + 0.35, py + 0.35),
        ]:
            pcb.segments.append(Segment(sx, sy, ex, ey, 0.1, "F.Cu", 4))
        # Put a pending same-net via right on pad_b2 -> placement fails due to hole-to-hole
        blocking_same_net_via = [Via(px, py, 0.3, 0.15, ["F.Cu", "B.Cu"], 1)]
        r1 = _place_shrunk_via_in_pad(
            pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
            ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            same_net_inprogress_vias=blocking_same_net_via,
        )
        self.assertIsNone(r1)
        # Rollback: retry WITHOUT pending same-net via -> MUST succeed (no poisoned memo!)
        r2 = _place_shrunk_via_in_pad(
            pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
            ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            same_net_inprogress_vias=None,
        )
        self.assertIsNotNone(r2, "Rollback after pending same-net via failure must not hit poisoned memo")

    def test_blocker7_multi_blocker_respects_layer_rules_and_skips_non_copper(self):
        pcb, fp = _make_bga_pcb(pitch=0.4, rows=4, cols=4)
        pad_b2 = [p for p in fp.pads if p.pad_number == "B2"][0]
        # Put non-copper silkscreen segment FIRST at exact center -> MUST NOT be blamed!
        pcb.segments.append(Segment(pad_b2.global_x - 1.0, pad_b2.global_y, pad_b2.global_x + 1.0, pad_b2.global_y, 0.1, "F.SilkS", 77))
        # Copper blockers: In1.Cu at center (net 2), In2.Cu at +0.30mm (CLEAR at 0.10mm default 0.275mm, BLOCKED at 0.25mm layer rule 0.425mm)
        pcb.segments.append(Segment(pad_b2.global_x - 1.0, pad_b2.global_y, pad_b2.global_x + 1.0, pad_b2.global_y, 0.1, "In1.Cu", 2))
        pcb.segments.append(Segment(pad_b2.global_x - 1.0, pad_b2.global_y + 0.30, pad_b2.global_x + 1.0, pad_b2.global_y + 0.30, 0.1, "In2.Cu", 3))
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.1, via_size=0.25, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            hole_to_hole_clearance=0.2, board_edge_clearance=0.2,
            layer_clearances={"In2.Cu": 0.25},
        )
        obs = grid_router.GridObstacleMap(4)
        res = _place_shrunk_via_in_pad_impl(
            pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
            ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )
        self.assertIsNone(res)
        blamed = getattr(pcb, "_via_unblock_blame", {}).get(1, set())
        self.assertIn(2, blamed)
        self.assertIn(3, blamed, "In2.Cu layer_clearance rule blocker must be attributed")
        self.assertNotIn(77, blamed, "Non-copper F.SilkS segment must never be blamed")

    def test_blocker9_bytes_paren_finder_and_digest_and_opposite_face_bga(self):
        # Zero-copy bytes paren finder parity + non-ASCII rejection
        self.assertEqual(grid_router.find_matching_paren_ascii_bytes(b"(a (b) c)", 0), 9)
        self.assertEqual(grid_router.find_matching_paren_ascii_bytes(b"(fp \"x)y\" (pad))", 0), 16)
        with self.assertRaises(ValueError):
            grid_router.find_matching_paren_ascii_bytes("(unicode \"µ\")".encode("utf-8"), 0)

        # Opposite-face overlapping BGA disks (F.Cu net 1 & B.Cu net 2 at same cell)
        obs = grid_router.GridObstacleMap(4)
        obs.set_bga_ball_columns(
            np.asarray([[10, 10, 0, 0, 1], [10, 10, 0, 3, 2]], dtype=np.int32), 5000
        )
        obs.set_bga_ball_exempt_net(1)
        # Net 1 is exempt from F.Cu ball (1), STILL penalized on F.Cu (layer 0) by opposite-face B.Cu ball (2)!
        self.assertEqual(obs.get_layer_proximity_cost(10, 10, 0), 5000)
        self.assertEqual(obs.get_layer_proximity_cost(10, 10, 1), 5000)
        self.assertEqual(obs.get_layer_proximity_cost(10, 10, 3), 0)

        # Digest distinguishes (owner=1, layer=0) vs (owner=16777217, layer=1)
        m_a = grid_router.GridObstacleMap(4)
        m_b = grid_router.GridObstacleMap(4)
        m_a.set_bga_ball_columns(np.asarray([[5, 5, 0, 0, 1]], dtype=np.int32), 5000)
        m_b.set_bga_ball_columns(np.asarray([[5, 5, 0, 1, 16777217]], dtype=np.int32), 5000)
        self.assertNotEqual(m_a.content_digest(), m_b.content_digest())

        # Atomic _RungTargetProxy.add_via_offset_span_groups + sv1 removal
        from obstacle_map import _RungTargetProxy, _remove_recorded_ops_rung
        obs2 = grid_router.GridObstacleMap(2)
        pt = _RungTargetProxy(obs2, 1)
        g_ok = (10, 10, np.asarray([[0, 0, 1]], dtype=np.int32))
        g_bad = (2_147_483_640, 0, np.asarray([[100, 0, 1]], dtype=np.int32))
        with self.assertRaises(ValueError):
            pt.add_via_offset_span_groups([g_ok, g_bad])
        self.assertFalse(obs2.is_via_blocked_rung(10, 10, 1), "Overflow in 2nd group must leave 0 cells stamped")
        obs2.add_blocked_via_rung(1, 3, 4)
        _remove_recorded_ops_rung(obs2, 1, [("sv1", (3, 4))])
        self.assertFalse(obs2.is_via_blocked_rung(3, 4, 1))



class TestCodexR2BlockerRegressions(unittest.TestCase):
    def test_r2_1_and_2_strict_int32_dtype_and_cost0_validation(self):
        obs = grid_router.GridObstacleMap(4)
        obs.set_bga_ball_columns(np.asarray([[10, 10, 1, 0, 5]], dtype=np.int32), 6000)
        d0 = obs.content_digest()
        # int64 narrowing (4294967297 -> 1) and float64 NaN must raise ValueError and preserve prior map
        with self.assertRaises(ValueError):
            obs.set_bga_ball_columns(np.asarray([[10, 10, 4294967297, 0, 5]], dtype=np.int64), 6000)
        with self.assertRaises(ValueError):
            obs.set_bga_ball_columns(np.asarray([[float("nan"), 10.0, 1.0, 0.0, 5.0]], dtype=np.float64), 6000)
        with self.assertRaises(ValueError):
            obs.add_blocked_via_spans_rung_batch(1, np.asarray([[10, 5, 7]], dtype=np.int64))
        # cost <= 0 with invalid radius=65 must STILL raise ValueError and preserve prior map
        with self.assertRaises(ValueError):
            obs.set_bga_ball_columns(np.asarray([[10, 10, 65, 0, 5]], dtype=np.int32), 0)
        self.assertTrue(obs.has_bga_ball_columns())
        self.assertEqual(obs.content_digest(), d0)

    def test_r2_3_three_overlapping_disks_order_independent_cost_and_digest(self):
        rows_fwd = np.asarray([[10, 10, 0, 3, 1], [10, 10, 0, 0, 2], [10, 10, 0, 0, 3]], dtype=np.int32)
        rows_rev = rows_fwd[::-1].copy()
        m1 = grid_router.GridObstacleMap(4)
        m2 = grid_router.GridObstacleMap(4)
        m1.set_bga_ball_columns(rows_fwd, 5000)
        m2.set_bga_ball_columns(rows_rev, 5000)
        self.assertEqual(m1.content_digest(), m2.content_digest())
        for exempt in (0, 1, 2, 3, 99):
            m1.set_bga_ball_exempt_net(exempt)
            m2.set_bga_ball_exempt_net(exempt)
            for lyr in range(4):
                c1 = m1.get_layer_proximity_cost(10, 10, lyr)
                c2 = m2.get_layer_proximity_cost(10, 10, lyr)
                self.assertEqual(c1, c2, f"Mismatch at exempt={exempt} lyr={lyr}")
        # Specifically verify net 2 exempt on layer 3 still sees contributor (3, 0) -> 5000
        m1.set_bga_ball_exempt_net(2)
        self.assertEqual(m1.get_layer_proximity_cost(10, 10, 3), 5000)

    def test_r2_4_fine_grid_6l_bga_caps_radius_cells_without_crash(self):
        from obstacle_map import build_base_obstacle_map
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pcb.pads_by_net[1].append(Pad(
            global_x=15.0, global_y=15.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["F.Cu"],
            net_id=1, net_name="N1", drill=0.0, pad_number="99", component_ref="R99",
        ))
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.09, via_size=0.25, via_drill=0.15,
            grid_step=0.004,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "In3.Cu", "In4.Cu", "B.Cu"],
        )
        obs = build_base_obstacle_map(pcb, cfg, [1])
        self.assertTrue(obs.has_bga_ball_columns())

    def test_r2_5_outer_memo_not_poisoned_by_48mm_pending_same_net_via(self):
        from unittest.mock import patch
        from single_ended_routing import _place_shrunk_via_in_pad
        import single_ended_routing as ser
        pcb, fp = _make_bga_pcb(pitch=0.8, rows=4, cols=4)
        pad_b2 = [p for p in fp.pads if p.pad_number == "B2"][0]
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.1, via_size=0.3, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            hole_to_hole_clearance=0.2, board_edge_clearance=0.2,
        )
        obs = grid_router.GridObstacleMap(4)
        # Pending via 4.8mm away (inside 6.0mm off-pad tap window)
        far_in_win = [Via(pad_b2.global_x + 4.8, pad_b2.global_y, 0.3, 0.15, ["F.Cu", "B.Cu"], 1)]
        with patch.object(ser, "_place_shrunk_via_in_pad_impl", return_value=None) as m_impl:
            r1 = _place_shrunk_via_in_pad(
                pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
                ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                same_net_inprogress_vias=far_in_win,
            )
            self.assertIsNone(r1)
            self.assertEqual(m_impl.call_count, 1)
            # Retry without pending via must NOT hit poisoned outer memo
            _place_shrunk_via_in_pad(
                pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
                ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                same_net_inprogress_vias=None,
            )
            self.assertEqual(m_impl.call_count, 2)

    def test_r2_7_underpad_rotated_square_contact_and_report_reset(self):
        from bga_fanout.underpad import generate_underpad_escape
        pcb, fp = _make_bga_pcb(pitch=1.0, rows=4, cols=4)
        p0 = fp.pads[0]
        p0.net_id = 77
        p0.net_name = "ROT_ONLY"
        pcb.nets[77] = Net(77, "ROT_ONLY")
        p_ext = Pad(
            global_x=30.0, global_y=30.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["F.Cu"],
            net_id=77, net_name="ROT_ONLY", drill=0.0, pad_number="1", component_ref="R_ROT",
        )
        pcb.pads_by_net[77] = [p0, p_ext]
        pcb.footprints["R_ROT"] = Footprint(
            reference="R_ROT", footprint_name="R", x=30.0, y=30.0,
            rotation=0.0, layer="F.Cu", pads=[p_ext],
        )
        # 0.8mm square rotated 45 deg -> corner reaches 0.8 * sqrt(2) / 2 = 0.5657mm along +X
        p0.shape = "rect"
        p0.size_x = 0.8
        p0.size_y = 0.8
        p0.rotation = 45.0
        p0.rect_rotation = 45.0
        # Segment endpoint 0.55mm from center touches the rotated corner!
        pcb.segments.append(Segment(
            p0.global_x + 0.55, p0.global_y, p0.global_x + 2.0, p0.global_y, 0.1, "F.Cu", 77
        ))
        report = {"gap_vias": 9, "pad_vias": 9, "failed": 3}
        segs, vias, failed = generate_underpad_escape(
            fp, pcb, analyze_bga_grid(fp), exit_margin=0.5,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.1, clearance=0.1, via_size=0.35, via_drill=0.2,
            net_filter_fn=lambda n: n == p0.net_name,
            plane_drop_report=report,
            verbose=False,
        )
        self.assertEqual((len(segs), len(vias), failed), (0, 0, []))
        self.assertEqual(report["gap_vias"], 0)
        self.assertEqual(report["pad_vias"], 0)
        self.assertEqual(report["failed"], 0)

    def test_r2_8_paste_only_pads_cannot_trick_detect_true_bga_pitch(self):
        from bga_fanout.grid import detect_true_bga_pitch
        # 5x5 perimeter QFN (16 perimeter copper pads, 0 interior copper pads)
        qfn_pads = []
        pid = 1
        for r in range(5):
            for c in range(5):
                if r in (0, 4) or c in (0, 4):
                    qfn_pads.append(Pad(
                        global_x=10.0 + c * 0.8, global_y=10.0 + r * 0.8,
                        local_x=c * 0.8, local_y=r * 0.8,
                        size_x=0.3, size_y=0.3, shape="rect", layers=["F.Cu"],
                        net_id=pid, net_name=f"N{pid}", drill=0.0,
                        pad_number=str(pid), component_ref="U_QFN5",
                    ))
                    pid += 1
        # Add 2 F.Paste-only pads outside the perimeter to try expanding bounds!
        for gx, gy in [(8.0, 8.0), (15.0, 15.0)]:
            qfn_pads.append(Pad(
                global_x=gx, global_y=gy, local_x=gx - 10.0, local_y=gy - 10.0,
                size_x=0.3, size_y=0.3, shape="rect", layers=["F.Paste"],
                net_id=0, net_name="", drill=0.0, pad_number="", component_ref="U_QFN5",
            ))
        fp = Footprint(reference="U_QFN5", footprint_name="QFN5x5",
                       x=10.0, y=10.0, rotation=0.0, layer="F.Cu", pads=qfn_pads)
        self.assertIsNone(detect_true_bga_pitch(fp))

    def test_r2_note_rung_target_proxy_validates_operands(self):
        from obstacle_map import _RungTargetProxy
        obs = grid_router.GridObstacleMap(2)
        pt = _RungTargetProxy(obs, 1)
        with self.assertRaises(ValueError):
            pt.add_via_offset_span_groups([(1.5, 0, np.asarray([[0, 0, 1]], dtype=np.int32))])
        with self.assertRaises(ValueError):
            pt.add_via_offset_span_groups([(0, 0, np.asarray([[0.0, 0.0, 1.0]], dtype=np.float64))])


    def test_r3_1_seal_probe_retry_forwards_attempted_configs(self):
        from unittest.mock import patch
        import single_ended_routing as ser
        import plane_pad_tap as ppt
        pcb, fp = _make_bga_pcb(pitch=0.4, rows=4, cols=4)
        pad_b2 = [p for p in fp.pads if p.pad_number == "B2"][0]
        # Track at +0.39mm: blocked at 0.325mm (0.125+0.05+0.325=0.50), CLEAR at 0.10mm (0.125+0.05+0.10=0.275)
        pcb.segments.append(Segment(pad_b2.global_x - 1.0, pad_b2.global_y + 0.39, pad_b2.global_x + 1.0, pad_b2.global_y + 0.39, 0.1, "In1.Cu", 9))
        cfg = GridRouteConfig(
            track_width=0.1, clearance=0.325, via_size=0.25, via_drill=0.15,
            grid_step=0.05, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            same_net_pad_clearance=0.2,
        )
        obs = grid_router.GridObstacleMap(4)
        call_n = [0]
        def fake_tap(*args, **kwargs):
            call_n[0] += 1
            out = kwargs.get("_attempted_configs_out")
            if out is not None:
                # Initial off-pad pass tries 0.325mm; seal-probe retry (max_search_radius=0.0) reaches 0.10mm
                if kwargs.get("max_search_radius", 0.0) == 0.0:
                    out.append(replace(cfg, clearance=0.10))
                else:
                    out.append(replace(cfg, clearance=0.325))
            return ppt.TapResult(success=False)
        from dataclasses import replace
        with patch("plane_pad_tap.tap_pad_with_escalation", side_effect=fake_tap):
            # Force _sealed=True by blocking pad_b2 cell on F.Cu
            gx, gy = GridCoord(0.05).to_grid(pad_b2.global_x, pad_b2.global_y)
            obs.add_blocked_cell(gx, gy, 0)
            res = _place_shrunk_via_in_pad_impl(
                pad_b2, obs, cfg, pcb, 1, GridCoord(0.05),
                ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            )
            self.assertIsNone(res)
        # Issue #9: explicit same_net_pad_clearance > 0 strictly forbids in-pad
        # (max_search_radius=0.0) fallback, so only off-pad retries run.
        # Verify _attempted_configs_out forwarding when in-pad fallback IS permitted
        # (same_net_pad_clearance == 0.0).
        cfg_vip = replace(cfg, same_net_pad_clearance=0.0)
        pcb._via_unblock_blame = {}
        with patch("plane_pad_tap.tap_pad_with_escalation", side_effect=fake_tap):
            res2 = _place_shrunk_via_in_pad_impl(
                pad_b2, obs, cfg_vip, pcb, 1, GridCoord(0.05),
                ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            )
            self.assertIsNone(res2)
        self.assertNotIn(9, getattr(pcb, "_via_unblock_blame", {}).get(1, set()))

    def test_r3_2_underpad_offset_drill_hole_x_contact(self):
        from bga_fanout.underpad import generate_underpad_escape
        pcb, fp = _make_bga_pcb(pitch=1.0, rows=4, cols=4)
        p0 = fp.pads[0]
        p0.net_id = 78
        p0.net_name = "OFF_DRILL"
        p0.pad_type = "thru_hole"
        p0.layers = ["*.Cu"]
        p0.drill = 0.2
        p0.drill_w = 0.2
        p0.drill_h = 0.2
        p0.hole_x = p0.global_x + 0.65
        p0.hole_y = p0.global_y
        p0.unconnected_layer_mode = "remove_except_start_end"
        pcb.nets[78] = Net(78, "OFF_DRILL")
        p_ext = Pad(
            global_x=30.0, global_y=30.0, local_x=0.0, local_y=0.0,
            size_x=0.4, size_y=0.4, shape="circle", layers=["F.Cu"],
            net_id=78, net_name="OFF_DRILL", drill=0.0, pad_number="1", component_ref="R_OD",
        )
        pcb.pads_by_net[78] = [p0, p_ext]
        pcb.footprints["R_OD"] = Footprint(
            reference="R_OD", footprint_name="R", x=30.0, y=30.0,
            rotation=0.0, layer="F.Cu", pads=[p_ext],
        )
        # In1.Cu segment hits the offset drill at +0.65mm (outside nominal pad center!)
        pcb.segments.append(Segment(
            p0.global_x + 0.65, p0.global_y, p0.global_x + 2.0, p0.global_y, 0.1, "In1.Cu", 78
        ))
        segs, vias, failed = generate_underpad_escape(
            fp, pcb, analyze_bga_grid(fp), exit_margin=0.5,
            layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            track_width=0.1, clearance=0.1, via_size=0.35, via_drill=0.2,
            net_filter_fn=lambda n: n == "OFF_DRILL", verbose=False,
        )
        self.assertEqual((len(segs), len(vias), failed), (0, 0, []))

    def test_r3_3_translated_qfn_and_proxy_operand_range(self):
        from bga_fanout.grid import detect_true_bga_pitch
        from obstacle_map import _RungTargetProxy
        for ox, oy in ((10.0, 10.0), (10.2, 10.2), (137.13, 88.77)):
            qfn_pads = []
            pid = 1
            for r in range(5):
                for c in range(5):
                    if r in (0, 4) or c in (0, 4):
                        qfn_pads.append(Pad(
                            global_x=ox + c * 0.8, global_y=oy + r * 0.8,
                            local_x=c * 0.8, local_y=r * 0.8,
                            size_x=0.3, size_y=0.3, shape="rect", layers=["F.Cu"],
                            net_id=pid, net_name=f"N{pid}", drill=0.0,
                            pad_number=str(pid), component_ref="U_QFN_T",
                        ))
                        pid += 1
            fp = Footprint(reference="U_QFN_T", footprint_name="QFN5x5",
                           x=ox, y=oy, rotation=0.0, layer="F.Cu", pads=qfn_pads)
            self.assertIsNone(detect_true_bga_pitch(fp), f"Translated QFN at {(ox, oy)} misclassified as BGA")
        # Operand range check before addition
        obs = grid_router.GridObstacleMap(2)
        pt = _RungTargetProxy(obs, 1)
        with self.assertRaises(ValueError):
            pt.add_via_offset_span_groups([(3_000_000_000, 0, np.asarray([[0, 0, 1]], dtype=np.int32))])
        with self.assertRaises(ValueError):
            pt.add_via_offset_span_groups([(0, 0, np.asarray([[3_000_000_000, 0, 1]], dtype=np.int64))])


if __name__ == "__main__":
    unittest.main()

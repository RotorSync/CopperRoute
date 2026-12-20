"""Unit and parity tests for Wave 8 Track 8B Rust & 8L speedups."""
import math
import os
import random
import sys
import unittest
from types import SimpleNamespace

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PY_ROUTER = os.path.join(REPO_ROOT, 'py_router')
RUST_ROUTER = os.path.join(REPO_ROOT, 'rust_router')
for p in (PY_ROUTER, RUST_ROUTER):
    if p not in sys.path:
        sys.path.insert(0, p)

import grid_router  # noqa: E402
from kicad_parser import PCBData, Segment, Via, Pad, BoardInfo  # noqa: E402
from routing_config import GridRouteConfig  # noqa: E402
import single_ended_routing as ser  # noqa: E402
import obstacle_cache as oc  # noqa: E402


class TestFastCopperDigest(unittest.TestCase):
    def test_detects_all_mutations(self):
        segs = [
            Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.1, layer='F.Cu', net_id=1),
            Segment(start_x=1.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.1, layer='In1.Cu', net_id=2),
            Segment(start_x=2.0, start_y=0.0, end_x=3.0, end_y=0.0, width=0.1, layer='B.Cu', net_id=3),
        ]
        vias = [
            Via(x=0.5, y=0.5, size=0.4, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1),
            Via(x=1.5, y=1.5, size=0.4, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=2),
        ]
        d0 = grid_router.fast_copper_list_digest(segs, vias)
        self.assertEqual(d0, grid_router.fast_copper_list_digest(segs, vias))

        # Order swap of segments
        segs_swapped = [segs[1], segs[0], segs[2]]
        self.assertNotEqual(d0, grid_router.fast_copper_list_digest(segs_swapped, vias))

        # Order swap of vias
        vias_swapped = [vias[1], vias[0]]
        self.assertNotEqual(d0, grid_router.fast_copper_list_digest(segs, vias_swapped))

        # In-place layer mutation (#803)
        segs[1].layer = 'In2.Cu'
        d_mut = grid_router.fast_copper_list_digest(segs, vias)
        self.assertNotEqual(d0, d_mut)
        segs[1].layer = 'In1.Cu'
        self.assertEqual(d0, grid_router.fast_copper_list_digest(segs, vias))

        # Non-list iterable fallback (tuple)
        self.assertEqual(d0, grid_router.fast_copper_list_digest(tuple(segs), tuple(vias)))


class TestSegForeignSegMinDist(unittest.TestCase):
    def test_fuzz_parity_with_numpy_exact(self):
        rng = random.Random(20260808)
        n = 120
        nid = np.array([rng.randint(0, 6) for _ in range(n)], dtype=np.int64)
        fax = np.array([rng.uniform(-20.0, 20.0) for _ in range(n)], dtype=float)
        fay = np.array([rng.uniform(-20.0, 20.0) for _ in range(n)], dtype=float)
        fbx = fax + np.array([0.0 if rng.random() < 0.25 else rng.uniform(-4.0, 4.0) for _ in range(n)], dtype=float)
        fby = fay + np.array([0.0 if rng.random() < 0.25 else rng.uniform(-4.0, 4.0) for _ in range(n)], dtype=float)
        fhw = np.array([rng.uniform(0.05, 0.35) for _ in range(n)], dtype=float)
        fminx = np.minimum(fax, fbx) - fhw
        fmaxx = np.maximum(fax, fbx) + fhw
        fminy = np.minimum(fay, fby) - fhw
        fmaxy = np.maximum(fay, fby) + fhw
        exempt = np.array([rng.random() < 0.1 for _ in range(n)], dtype=bool)
        net_clrs = {1: 0.25, 3: 0.4, 5: 0.15}
        trk_clrs = {2: 0.35, 3: 0.3}

        def numpy_ref(x1, y1, x2, y2, qnet, R, base_clr, nc, tc):
            near = ((fmaxx >= min(x1, x2) - R) & (fminx <= max(x1, x2) + R) &
                    (fmaxy >= min(y1, y2) - R) & (fminy <= max(y1, y2) + R) &
                    (nid != qnet) & (~exempt))
            if not near.any():
                return 1e9
            ax, ay, bx, by, hw = fax[near], fay[near], fbx[near], fby[near], fhw[near]
            abx = bx - ax
            aby = by - ay
            L2 = abx * abx + aby * aby
            safe_L2 = np.where(L2 > 0, L2, 1.0)
            def p2ab(px, py):
                pax = px - ax
                pay = py - ay
                tt = np.where(L2 > 0, np.clip((pax * abx + pay * aby) / safe_L2, 0.0, 1.0), 0.0)
                return np.hypot(px - (ax + tt * abx), py - (ay + tt * aby))
            d = np.minimum(p2ab(x1, y1), p2ab(x2, y2))
            ux, uy = x2 - x1, y2 - y1
            UL2 = ux * ux + uy * uy
            if UL2 > 0:
                for qx, qy in ((ax, ay), (bx, by)):
                    tt = np.clip(((qx - x1) * ux + (qy - y1) * uy) / UL2, 0.0, 1.0)
                    d = np.minimum(d, np.hypot(qx - (x1 + tt * ux), qy - (y1 + tt * uy)))
                c1 = ux * (ay - y1) - uy * (ax - x1)
                c2 = ux * (by - y1) - uy * (bx - x1)
                c3 = abx * (y1 - ay) - aby * (x1 - ax)
                c4 = abx * (y2 - ay) - aby * (x2 - ax)
                d = np.where((c1 * c2 < 0) & (c3 * c4 < 0), 0.0, d)
            dist = d - hw
            if nc or tc:
                fnid = nid[near]
                _nc = nc or {}
                _tc = tc or {}
                exc = np.array([max(0.0, max(_nc.get(int(f), base_clr), _tc.get(int(f), 0.0)) - base_clr)
                                for f in fnid], dtype=float)
                dist = dist - exc
            return float(np.min(dist))

        for trial in range(250):
            x1 = rng.uniform(-22.0, 22.0)
            y1 = rng.uniform(-22.0, 22.0)
            if trial % 5 == 0:
                x2, y2 = x1, y1  # degenerate point query (like _unblock_via_refit)
            else:
                x2 = x1 + rng.uniform(-5.0, 5.0)
                y2 = y1 + rng.uniform(-5.0, 5.0)
            qnet = rng.randint(0, 6)
            R = rng.choice([0.5, 2.0, 5.0])
            nc = net_clrs if trial % 2 == 0 else None
            tc = trk_clrs if trial % 3 == 0 else None
            base_clr = 0.2
            ref = numpy_ref(x1, y1, x2, y2, qnet, R, base_clr, nc, tc)
            fast = grid_router.seg_foreign_seg_min_dist(
                x1, y1, x2, y2, qnet, R,
                nid, fax, fay, fbx, fby, fhw,
                fminx, fmaxx, fminy, fmaxy, exempt,
                base_clr, nc, tc,
            )
            self.assertAlmostEqual(fast, ref, places=11, msg=f"mismatch on trial {trial}")


class TestResumableFrontierSearchAnd8L(unittest.TestCase):
    def test_resumable_matches_uninterrupted_8l_routed_and_exhausted(self):
        obs = grid_router.GridObstacleMap(8)
        cells = np.array([[20, y, l] for y in range(-25, 26) for l in range(6)], dtype=np.int32)
        obs.add_blocked_cells_batch(cells)
        router = grid_router.GridRouter(
            via_cost=1200, h_weight=1.5, turn_cost=500, via_proximity_cost=1,
            layer_costs=[1000, 1200, 1400, 1200, 1400, 1200, 1100, 1000],
        )
        p_ref, it_ref, blk_ref = router.route_with_frontier(
            obs, [(0, 0, 0)], [(40, 0, 0)], 50000,
        )
        self.assertIsNotNone(p_ref)
        self.assertGreater(it_ref, 30)

        h = router.start_frontier_search(obs, [(0, 0, 0)], [(40, 0, 0)], 25)
        p1, d1, t1, b1, ex1 = h.run(router, obs, 25, collect_blocked=False)
        self.assertIsNone(p1)
        self.assertFalse(ex1)
        self.assertEqual(d1, 25)
        self.assertEqual(t1, 25)
        self.assertEqual(b1, [])

        p2, d2, t2, b2, ex2 = h.run(router, obs, 50000, collect_blocked=True)
        self.assertEqual(p2, p_ref)
        self.assertEqual(t2, it_ref)
        self.assertEqual(d1 + d2, it_ref)
        self.assertEqual(b2, blk_ref)
        self.assertFalse(ex2)

    def test_span_batch_add_remove_balance_8l(self):
        obs = grid_router.GridObstacleMap(8)
        empty_digest = obs.content_digest()
        spans = np.array([
            [-10, -20, 25, 0],
            [-10, -20, 25, 7],
            [128, 60, 130, 3],
            [128, 60, 130, 3],  # duplicate refcount = 2
            [5000, -5000, -4990, 5],
        ], dtype=np.int32)
        obs.add_blocked_cell_spans_batch(spans)
        self.assertTrue(obs.is_blocked(-10, 0, 0))
        self.assertTrue(obs.is_blocked(-10, 0, 7))
        self.assertTrue(obs.is_blocked(128, 100, 3))
        self.assertTrue(obs.is_blocked(5000, -4995, 5))
        obs.remove_blocked_cell_spans_batch(spans)
        self.assertEqual(obs.content_digest(), empty_digest)
        self.assertEqual(obs.get_stats()[0], 0)


class TestSpatialInflightFilterAndCache(unittest.TestCase):
    def test_cached_net_items_index_invalidates_on_mutation(self):
        bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'])
        s1 = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.1, layer='F.Cu', net_id=1)
        pcb = PCBData(board_info=bi, segments=[s1], vias=[], pads_by_net={}, nets={}, footprints={})
        idx1 = oc._cached_net_items_index(pcb)
        self.assertEqual(len(idx1[1].segments), 1)
        s2 = Segment(start_x=1.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.1, layer='F.Cu', net_id=2)
        pcb.segments.append(s2)
        idx2 = oc._cached_net_items_index(pcb)
        self.assertEqual(len(idx2[2].segments), 1)


class TestPhase2RustConnectivityAndCaches(unittest.TestCase):
    def test_rust_connectivity_parity_rotated_custom_hole_only_and_crossings(self):
        import check_connected as cc
        # Rotated roundrect pad, oval pad, unflashed_hole_only TH pad, custom poly pad,
        # crossing X-segments, T-junction, and via-in-pad.
        p_rot = Pad(
            component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=2.0, size_y=0.8, shape='roundrect',
            layers=['F.Cu'], net_id=1, net_name='N1', roundrect_rratio=0.25,
            rect_rotation=45.0,
        )
        p_th = Pad(
            component_ref='J1', pad_number='1', global_x=10.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=1.4, size_y=1.4, shape='circle',
            layers=['*.Cu'], net_id=1, net_name='N1', drill=0.5,
            unconnected_layer_mode='remove',
        )
        p_cust = Pad(
            component_ref='U2', pad_number='1', global_x=20.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=2.0, size_y=2.0, shape='custom',
            layers=['F.Cu'], net_id=1, net_name='N1',
            polygons=[[(19.0, -1.0), (21.0, -1.0), (21.0, 1.0), (19.0, 1.0)]],
        )
        segs = [
            # Crossing X-pair linking p_rot to near p_th
            Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=2.0, width=0.2, layer='F.Cu', net_id=1),
            Segment(start_x=0.0, start_y=2.0, end_x=9.45, end_y=0.0, width=0.2, layer='In1.Cu', net_id=1),
            Segment(start_x=2.5, start_y=1.0, end_x=19.2, end_y=0.0, width=0.2, layer='F.Cu', net_id=1),
        ]
        vias = [
            Via(x=2.5, y=1.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1),
        ]
        pads = [p_rot, p_th, p_cust]
        prev = os.environ.get('KICAD_RUST_CONNECTIVITY')
        try:
            for strict in (False, True):
                for hole_only in (False, True):
                    for vm in (None, 0.02):
                        os.environ['KICAD_RUST_CONNECTIVITY'] = '0'
                        r_py = cc.check_net_connectivity(
                            1, segs, vias, pads, return_graph=True,
                            strict_fragments=strict, via_in_pad_margin=vm,
                            unflashed_hole_only=hole_only,
                        )
                        os.environ['KICAD_RUST_CONNECTIVITY'] = '1'
                        r_rs = cc.check_net_connectivity(
                            1, segs, vias, pads, return_graph=True,
                            strict_fragments=strict, via_in_pad_margin=vm,
                            unflashed_hole_only=hole_only,
                        )
                        self.assertEqual(r_rs['connected'], r_py['connected'])
                        self.assertEqual(r_rs['num_components'], r_py['num_components'])
                        self.assertEqual(len(r_rs['disconnected_pads']), len(r_py['disconnected_pads']))
                        # Verify analyze_conn_excluding parity on both graphs
                        e_py = cc.analyze_conn_excluding(r_py['graph'], excluded_seg_indices=[2])
                        e_rs = cc.analyze_conn_excluding(r_rs['graph'], excluded_seg_indices=[2])
                        self.assertEqual(e_rs['connected'], e_py['connected'])
                        self.assertEqual(e_rs['num_components'], e_py['num_components'])
        finally:
            if prev is None:
                os.environ.pop('KICAD_RUST_CONNECTIVITY', None)
            else:
                os.environ['KICAD_RUST_CONNECTIVITY'] = prev

    def test_tap_spatial_digest_and_window_value_pad_fast_path(self):
        import plane_pad_tap as ppt
        bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'],
                       board_bounds=(0.0, 0.0, 20.0, 20.0))
        s1 = Segment(start_x=1.0, start_y=1.0, end_x=5.0, end_y=1.0, width=0.2, layer='F.Cu', net_id=1)
        v1 = Via(x=3.0, y=3.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        p1 = Pad(component_ref='U1', pad_number='1', global_x=2.0, global_y=2.0,
                 local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
                 layers=['F.Cu'], net_id=1, net_name='N1')
        pcb = PCBData(board_info=bi, segments=[s1], vias=[v1], pads_by_net={1: [p1]}, nets={}, footprints={})
        idx1 = ppt._tap_spatial_index(pcb)
        idx2 = ppt._tap_spatial_index(pcb)
        self.assertIs(idx1, idx2)
        # In-place segment coordinate edit MUST invalidate spatial index
        s1.end_x = 6.0
        idx3 = ppt._tap_spatial_index(pcb)
        self.assertIsNot(idx1, idx3)
        # In-place pad move MUST invalidate spatial index
        p1.global_x = 4.0
        idx4 = ppt._tap_spatial_index(pcb)
        self.assertIsNot(idx3, idx4)
        # 37-field (+ optional _trapezoid_unrot_bbox) Pad fast path in _window_value
        wv = ppt._window_value(p1)
        self.assertIs(wv[0], Pad)
        self.assertEqual(len(wv[1]), 38)
        p1.trapezoid_layer_specs = (('F.Cu', 1.0, 1.0, 0.1, 0.0, 0.0, 0.0),)
        p1._trapezoid_unrot_bbox = (1.0, 1.0)
        wv_t1 = ppt._window_value(p1)
        p1._trapezoid_unrot_bbox = (1.2, 1.0)
        wv_t2 = ppt._window_value(p1)
        self.assertNotEqual(wv_t1, wv_t2)

    def test_fast_tap_window_items_digest_and_fallback(self):
        s1 = Segment(start_x=1.0, start_y=2.0, end_x=5.0, end_y=2.0, width=0.15, layer='F.Cu', net_id=1)
        v1 = Via(x=3.0, y=3.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
        p1 = Pad(component_ref='U1', pad_number='1', global_x=2.0, global_y=2.0,
                 local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='roundrect',
                 layers=['F.Cu'], net_id=1, net_name='N1')

        ds0 = grid_router.fast_tap_window_items_digest([s1], Segment, 0)
        self.assertIsNotNone(ds0)
        self.assertEqual(ds0, grid_router.fast_tap_window_items_digest([s1], Segment, 0))
        s1.width = 0.25
        self.assertNotEqual(ds0, grid_router.fast_tap_window_items_digest([s1], Segment, 0))
        s1.width = 0.15
        s1.clearance_override = 0.3
        self.assertIsNone(grid_router.fast_tap_window_items_digest([s1], Segment, 0))
        del s1.clearance_override
        # Exotic non-None field triggers clean None fallback
        s1.graphic_circle = (1.0, 2.0, 0.5)
        self.assertIsNone(grid_router.fast_tap_window_items_digest([s1], Segment, 0))
        s1.graphic_circle = None

        dv0 = grid_router.fast_tap_window_items_digest([v1], Via, 1)
        self.assertIsNotNone(dv0)
        v1.free = True
        self.assertNotEqual(dv0, grid_router.fast_tap_window_items_digest([v1], Via, 1))
        v1.free = False
        v1.layers = ['F.Cu', 'In1.Cu']
        self.assertNotEqual(dv0, grid_router.fast_tap_window_items_digest([v1], Via, 1))
        v1.layers = ['F.Cu', 'B.Cu']
        v1.tenting_attrs = {'top': True}
        self.assertIsNone(grid_router.fast_tap_window_items_digest([v1], Via, 1))
        v1.tenting_attrs = {}

        dp0 = grid_router.fast_tap_window_items_digest([p1], Pad, 2)
        self.assertIsNotNone(dp0)
        p1.rect_delta = (0.05, 0.0)
        dp_rd = grid_router.fast_tap_window_items_digest([p1], Pad, 2)
        self.assertIsNotNone(dp_rd)
        self.assertNotEqual(dp0, dp_rd)
        p1.rect_delta = (0.0, 0.0)
        p1.unconnected_layer_mode = 'remove'
        dp_ulm = grid_router.fast_tap_window_items_digest([p1], Pad, 2)
        self.assertIsNotNone(dp_ulm)
        self.assertNotEqual(dp0, dp_ulm)
        p1.unconnected_layer_mode = 'keep_all'
        # Custom polygons triggers clean None fallback
        p1.polygons = [[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]]
        self.assertIsNone(grid_router.fast_tap_window_items_digest([p1], Pad, 2))
        p1.polygons = None

        # Blocker 4: CPython hash(-1.0) == hash(-2.0) == -2 must NOT collide!
        p1.hole_x = -1.0
        d_m1 = grid_router.fast_tap_window_items_digest([p1], Pad, 2)
        p1.hole_x = -2.0
        d_m2 = grid_router.fast_tap_window_items_digest([p1], Pad, 2)
        self.assertIsNotNone(d_m1)
        self.assertIsNotNone(d_m2)
        self.assertNotEqual(d_m1, d_m2)

        s1.graphic_ring = ((-1.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        dg1 = grid_router.fast_tap_window_items_digest([s1], Segment, 0)
        s1.graphic_ring = ((-2.0, 0.0), (1.0, 0.0), (0.0, 1.0))
        dg2 = grid_router.fast_tap_window_items_digest([s1], Segment, 0)
        self.assertIsNotNone(dg1)
        self.assertIsNotNone(dg2)
        self.assertNotEqual(dg1, dg2)
        s1.graphic_ring = None

        # Blocker 4: fast_copper_geom_digest generic-iterable via path includes layers (same Via object!)
        v_same = Via(x=1.0, y=1.0, size=0.4, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
        d_va1 = grid_router.fast_copper_geom_digest((), (v_same,))
        v_same.layers = ['F.Cu', 'In1.Cu']
        d_va2 = grid_router.fast_copper_geom_digest((), (v_same,))
        self.assertNotEqual(d_va1, d_va2)

    def test_codex_blockers_overflow_frontier_keepout_and_crossing(self):
        import obstacle_map as om
        import check_connected as cc

        # Blocker 1: layer batch exceeding BITMAP_MAX_CELLS must NOT panic or drop cells
        m_ov = grid_router.GridObstacleMap(4)
        huge_xy = np.array([[0, 0], [500_000, 500_000]], dtype=np.int32)
        m_ov.add_blocked_cells_layer_batch(huge_xy, 1)
        self.assertTrue(m_ov.is_blocked(0, 0, 1))
        self.assertTrue(m_ov.is_blocked(500_000, 500_000, 1))
        m_ov_st = grid_router.GridObstacleMap(4)
        m_ov_st.add_static_blocked_cells_layer_batch(huge_xy, 2)
        self.assertTrue(m_ov_st.is_blocked(0, 0, 2))
        self.assertTrue(m_ov_st.is_blocked(500_000, 500_000, 2))

        # Blocker 2: FrontierSearch.run rejects mutated obs and mutated router
        obs = grid_router.GridObstacleMap(2)
        router = grid_router.GridRouter(via_cost=1000, h_weight=1.0, turn_cost=200)
        h = router.start_frontier_search(obs, [(0, 0, 0)], [(30, 0, 0)], 5000)
        h.run(router, obs, 5, collect_blocked=False)
        obs.add_blocked_cell(10, 10, 0)
        with self.assertRaises(ValueError):
            h.run(router, obs, 5000, collect_blocked=True)
        h2 = router.start_frontier_search(obs, [(0, 0, 0)], [(30, 0, 0)], 5000)
        h2.run(router, obs, 5, collect_blocked=False)
        router.set_proximity_heuristic_cost(50)
        with self.assertRaises(ValueError):
            h2.run(router, obs, 5000, collect_blocked=True)

        # Blocker 3: X-crossing edge preserved for analyze_conn_excluding even with bypass track
        pA = Pad(component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
                 local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
                 layers=['F.Cu'], net_id=1, net_name='N1')
        pB = Pad(component_ref='U2', pad_number='1', global_x=4.0, global_y=4.0,
                 local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
                 layers=['F.Cu'], net_id=1, net_name='N1')
        segs_x = [
            Segment(start_x=0.0, start_y=0.0, end_x=4.0, end_y=0.0, width=0.2, layer='F.Cu', net_id=1),  # bypass 0
            Segment(start_x=4.0, start_y=0.0, end_x=4.0, end_y=4.0, width=0.2, layer='F.Cu', net_id=1),  # bypass 1
            Segment(start_x=0.0, start_y=0.0, end_x=3.0, end_y=3.0, width=0.2, layer='F.Cu', net_id=1),  # X-arm 2
            Segment(start_x=1.0, start_y=3.0, end_x=4.0, end_y=4.0, width=0.2, layer='F.Cu', net_id=1),  # X-arm 3 (crosses 2 at (2,2)? Wait: (1,3)-(3,1)!)
        ]
        segs_x[2] = Segment(start_x=0.0, start_y=0.0, end_x=3.0, end_y=3.0, width=0.2, layer='F.Cu', net_id=1)
        segs_x[3] = Segment(start_x=1.0, start_y=3.0, end_x=3.0, end_y=1.0, width=0.2, layer='F.Cu', net_id=1)
        segs_x.append(Segment(start_x=3.0, start_y=1.0, end_x=4.0, end_y=4.0, width=0.2, layer='F.Cu', net_id=1))
        g_res = cc.check_net_connectivity(1, segs_x, [], [pA, pB], return_graph=True)
        ex_res = cc.analyze_conn_excluding(g_res['graph'], excluded_seg_indices=[0, 1])
        self.assertTrue(ex_res['connected'])

        # Blocker 5: user keepout replay cache keys config.keepout_enabled & zone.points
        bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'],
                       board_bounds=(0.0, 0.0, 20.0, 20.0))
        kz = SimpleNamespace(points=[(5.0, 5.0), (10.0, 5.0), (10.0, 10.0), (5.0, 10.0)])
        pcb_k = PCBData(board_info=bi, segments=[], vias=[], pads_by_net={}, nets={}, footprints={},
                        keepout_zones=[kz])
        cfg_off = GridRouteConfig(grid_step=0.2, track_width=0.2, clearance=0.2,
                                  via_size=0.4, via_drill=0.2, layers=['F.Cu', 'B.Cu'],
                                  keepout_enabled=False)
        cfg_on = GridRouteConfig(grid_step=0.2, track_width=0.2, clearance=0.2,
                                 via_size=0.4, via_drill=0.2, layers=['F.Cu', 'B.Cu'],
                                 keepout_enabled=True)
        m_off = om.build_base_obstacle_map(pcb_k, cfg_off, [])
        m_on = om.build_base_obstacle_map(pcb_k, cfg_on, [])
        gx, gy = int(round(7.5 / 0.2)), int(round(7.5 / 0.2))
        self.assertFalse(m_off.is_blocked(gx, gy, 0))
        self.assertTrue(m_on.is_blocked(gx, gy, 0))
        # Moving zone.points must invalidate replay cache
        kz.points = [(11.0, 11.0), (15.0, 11.0), (15.0, 15.0), (11.0, 15.0)]
        m_moved = om.build_base_obstacle_map(pcb_k, cfg_on, [])
        self.assertFalse(m_moved.is_blocked(gx, gy, 0))
        self.assertTrue(m_moved.is_blocked(int(round(13.0 / 0.2)), int(round(13.0 / 0.2)), 0))

    def test_route_with_probe_resumable_direct(self):
        # Exercises ser._probe_route_with_frontier_once directly (both
        # single-direction _fwd_handle AND bidirectional _fwd_handle/_bwd_handle
        # probe -> full resume) to guard against unbound locals & checkpoint regressions.
        obs = grid_router.GridObstacleMap(4)
        wall = np.array([[20, y, l] for y in range(-25, 26) for l in (0, 1, 2)], dtype=np.int32)
        obs.add_blocked_cells_batch(wall)
        router = grid_router.GridRouter(via_cost=1200, h_weight=1.5, turn_cost=400)
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.15, clearance=0.15, via_size=0.4, via_drill=0.2,
            layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            max_iterations=50000, max_probe_iterations=30,
        )
        p_sd, it_sd, _, _, _, _, _ = ser._probe_route_with_frontier_once(
            router, obs, [(0, 0, 0)], [(40, 0, 0)], cfg, single_direction=True,
        )
        self.assertIsNotNone(p_sd)
        self.assertGreater(it_sd, 30)
        p_bi, it_bi, _, _, _, _, _ = ser._probe_route_with_frontier_once(
            router, obs, [(0, 0, 0)], [(40, 0, 0)], cfg,
            single_direction=False, has_attraction=True,
        )
        self.assertIsNotNone(p_bi)
        self.assertGreater(it_bi, 30)

    def test_layer_batch_parity_dynamic_and_static(self):
        rng = random.Random(20260809)
        m_ref = grid_router.GridObstacleMap(8)
        m_fast = grid_router.GridObstacleMap(8)
        for layer in (0, 3, 7):
            pts = [[rng.randint(-400, 400), rng.randint(-400, 400)] for _ in range(150)]
            pts.extend(pts[:15])  # duplicate cells test refcount
            arr2 = np.array(pts, dtype=np.int32)
            arr3 = np.column_stack([arr2, np.full(len(pts), layer, dtype=np.int32)])
            m_ref.add_blocked_cells_batch(arr3)
            m_fast.add_blocked_cells_layer_batch(arr2, layer)
            # Static cells on another set
            spts = [[rng.randint(-400, 400), rng.randint(-400, 400)] for _ in range(80)]
            sarr2 = np.array(spts, dtype=np.int32)
            sarr3 = np.column_stack([sarr2, np.full(len(spts), layer, dtype=np.int32)])
            m_ref.add_static_blocked_cells_batch(sarr3)
            m_fast.add_static_blocked_cells_layer_batch(sarr2, layer)
        self.assertEqual(m_ref.content_digest(), m_fast.content_digest())
        d1 = m_ref.clone(); d1.subtract_counts(m_fast)
        d2 = m_fast.clone(); d2.subtract_counts(m_ref)
        self.assertEqual(d1.dynamic_refcount_stats(), (0, 0, 0, 0, 0))
        self.assertEqual(d2.dynamic_refcount_stats(), (0, 0, 0, 0, 0))

    def test_base_obstacle_map_template_exact_parity_and_invalidation(self):
        import obstacle_map as om
        bi = BoardInfo(layers={'F.Cu': 0, 'In1.Cu': 1, 'In2.Cu': 2, 'B.Cu': 31},
                       copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                       board_bounds=(0.0, 0.0, 30.0, 30.0))
        pads_by_net = {}
        segs = []
        vias = []
        for nid in range(1, 15):
            px = 2.0 + (nid % 7) * 3.5
            py = 3.0 + (nid // 7) * 6.0
            pads_by_net[nid] = [
                Pad(component_ref=f'U{nid}', pad_number='1', global_x=px, global_y=py,
                    local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
                    layers=['F.Cu'], net_id=nid, net_name=f'N{nid}'),
            ]
            segs.append(Segment(start_x=px, start_y=py, end_x=px + 1.5, end_y=py,
                                width=0.15, layer='F.Cu', net_id=nid))
            vias.append(Via(x=px + 1.5, y=py, size=0.4, drill=0.2,
                            layers=['F.Cu', 'B.Cu'], net_id=nid))
        pcb = PCBData(board_info=bi, segments=segs, vias=vias,
                      pads_by_net=pads_by_net, nets={}, footprints={})
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.15,
                              via_size=0.4, via_drill=0.2,
                              layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        prev = os.environ.get('KICAD_BASE_MAP_TEMPLATE')
        try:
            for nid in (1, 5, 14):
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = '0'
                m_ref = om.build_base_obstacle_map(pcb, cfg, [nid])
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = '1'
                m_tpl = om.build_base_obstacle_map(pcb, cfg, [nid])
                d1 = m_ref.clone(); d1.subtract_counts(m_tpl)
                d2 = m_tpl.clone(); d2.subtract_counts(m_ref)
                self.assertEqual(d1.dynamic_refcount_stats(), (0, 0, 0, 0, 0))
                self.assertEqual(d2.dynamic_refcount_stats(), (0, 0, 0, 0, 0))
            # Mutating returned clone must NOT corrupt cached template
            m_tpl.add_blocked_cell(100, 100, 0)
            m_tpl2 = om.build_base_obstacle_map(pcb, cfg, [14])
            self.assertFalse(m_tpl2.is_blocked(100, 100, 0))
            # Mutating board copper in-place MUST invalidate template cache
            segs[0].end_x += 1.0
            os.environ['KICAD_BASE_MAP_TEMPLATE'] = '0'
            m_ref_mut = om.build_base_obstacle_map(pcb, cfg, [5])
            os.environ['KICAD_BASE_MAP_TEMPLATE'] = '1'
            m_tpl_mut = om.build_base_obstacle_map(pcb, cfg, [5])
            d1 = m_ref_mut.clone(); d1.subtract_counts(m_tpl_mut)
            d2 = m_tpl_mut.clone(); d2.subtract_counts(m_ref_mut)
            self.assertEqual(d1.dynamic_refcount_stats(), (0, 0, 0, 0, 0))
            self.assertEqual(d2.dynamic_refcount_stats(), (0, 0, 0, 0, 0))
        finally:
            if prev is None:
                os.environ.pop('KICAD_BASE_MAP_TEMPLATE', None)
            else:
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = prev


if __name__ == '__main__':
    unittest.main()

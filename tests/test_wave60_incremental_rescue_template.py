"""Wave 60 regression tests: incremental rescue templates, Rust CopperDiffTracker,
lossless edge_pads_sig_rs, _ReplayStampProxy native edge bands, and every Codex
H1-H11 / M1-M7 / L1-L4 adversarial witness."""
import copy
import gc
import os
import sys
import unittest
import weakref

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PY_DIR = os.path.join(ROOT, 'py_router')
RUST_DIR = os.path.join(ROOT, 'rust_router')
for p in (PY_DIR, RUST_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import grid_router
import net_rescue as nr
import obstacle_map as om
from kicad_parser import BoardInfo, Footprint, Net, Pad, PCBData, Segment, Via
from routing_config import GridCoord, GridRouteConfig


def _make_board(
    bounds=(0.0, 0.0, 20.0, 20.0),
    outline=None,
    cutouts=None,
    with_graphic=False,
    with_custom_pad=False,
):
    bi = BoardInfo(
        layers={0: 'F.Cu', 31: 'B.Cu'},
        copper_layers=['F.Cu', 'B.Cu'],
        board_bounds=bounds,
        board_outline=outline or [],
        board_outlines=[outline] if outline else [],
        board_cutouts=cutouts or [],
        board_edge_contours=[],
    )
    p1 = Pad(
        local_x=0.0, local_y=0.0, net_name='N1',
        global_x=3.0, global_y=5.0, size_x=0.8, size_y=0.8,
        layers=['F.Cu'], net_id=1, shape='rect', pad_number='1',
        component_ref='U1',
    )
    p2 = Pad(
        local_x=0.0, local_y=0.0, net_name='N1',
        global_x=15.0, global_y=5.0, size_x=0.8, size_y=0.8,
        layers=['F.Cu'], net_id=1, shape='rect', pad_number='2',
        component_ref='U1',
    )
    p3 = Pad(
        local_x=0.0, local_y=0.0, net_name='N2',
        global_x=8.0, global_y=10.0, size_x=1.0, size_y=1.0,
        layers=['*.Cu'], net_id=2, shape='circle', pad_number='1',
        component_ref='U2', drill=0.4,
    )
    p4 = Pad(
        local_x=0.0, local_y=0.0, net_name='N3',
        global_x=12.0, global_y=14.0, size_x=1.0, size_y=1.0,
        layers=['F.Cu'], net_id=3, shape='roundrect', pad_number='2',
        component_ref='U2', roundrect_rratio=0.25,
    )
    fp1_pads = [p1, p2]
    fp2_pads = [p3, p4]
    if with_custom_pad:
        cp = Pad(
            local_x=0.0, local_y=0.0, net_name='N4',
            global_x=9.0, global_y=6.0, size_x=1.2, size_y=1.2,
            layers=['F.Cu'], net_id=4, shape='custom', pad_number='3',
            component_ref='U2',
            polygons=[[(8.4, 5.4), (9.6, 5.4), (9.6, 6.2), (9.0, 6.6), (8.4, 6.2)]],
        )
        fp2_pads.append(cp)

    fp1 = Footprint(reference='U1', footprint_name='U1', x=3.0, y=5.0, rotation=0.0, layer='F.Cu', pads=fp1_pads)
    fp2 = Footprint(reference='U2', footprint_name='U2', x=8.0, y=10.0, rotation=0.0, layer='F.Cu', pads=fp2_pads)
    pads_by_net = {1: [p1, p2], 2: [p3], 3: [p4]}
    if with_custom_pad:
        pads_by_net[4] = [fp2_pads[-1]]

    segs = [
        Segment(start_x=5.0, start_y=8.0, end_x=12.0, end_y=8.0,
                width=0.2, layer='F.Cu', net_id=2),
        Segment(start_x=6.0, start_y=12.0, end_x=14.0, end_y=12.0,
                width=0.2, layer='B.Cu', net_id=3),
    ]
    if with_graphic:
        ring = ((2.4, 4.4), (3.6, 4.4), (3.6, 5.6), (2.4, 5.6))
        for i in range(4):
            a = ring[i]
            b = ring[(i + 1) % 4]
            gs = Segment(
                start_x=a[0], start_y=a[1], end_x=b[0], end_y=b[1],
                width=0.1, layer='F.Cu', net_id=0,
            )
            gs.graphic = True
            gs.owner_ref = 'U1'
            gs.graphic_ring = ring
            segs.append(gs)

    vias = [
        Via(x=10.0, y=10.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2),
    ]
    nets = {i: Net(net_id=i, name=f'N{i}') for i in pads_by_net}
    pcb = PCBData(
        board_info=bi,
        nets=nets,
        segments=segs,
        vias=vias,
        pads_by_net=pads_by_net,
        footprints={'U1': fp1, 'U2': fp2},
    )
    pcb._copper_epoch = 1
    return pcb


def _obs_equal_in_box(a, b, num_layers, gx0, gy0, gx1, gy1):
    for l in range(num_layers):
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                if a.is_blocked(gx, gy, l) != b.is_blocked(gx, gy, l):
                    return False, ('cell', l, gx, gy, a.is_blocked(gx, gy, l), b.is_blocked(gx, gy, l))
    for gx in range(gx0, gx1 + 1):
        for gy in range(gy0, gy1 + 1):
            if a.is_via_blocked(gx, gy) != b.is_via_blocked(gx, gy):
                return False, ('via', gx, gy, a.is_via_blocked(gx, gy), b.is_via_blocked(gx, gy))
    return True, None


class TestWave60IncrementalRescue(unittest.TestCase):
    def test_copper_diff_tracker_mutations_callbacks_and_gc(self):
        Tracker = getattr(grid_router, 'CopperDiffTracker', None)
        self.assertIsNotNone(Tracker)
        s1 = Segment(start_x=1.0, start_y=1.0, end_x=3.0, end_y=1.0, width=0.2, layer='F.Cu', net_id=1)
        s2 = Segment(start_x=2.0, start_y=2.0, end_x=4.0, end_y=2.0, width=0.2, layer='B.Cu', net_id=2)
        v1 = Via(x=5.0, y=5.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        tr = Tracker.build([s1, s2], [v1])
        self.assertIsNotNone(tr)
        self.assertEqual(tr.seg_count(), 2)
        self.assertEqual(tr.via_count(), 1)

        # Codex H7: two-phase prepare_sync + abort_sync leaves snapshot unchanged
        s3 = Segment(start_x=6.0, start_y=1.0, end_x=8.0, end_y=1.0, width=0.2, layer='F.Cu', net_id=3)
        res = tr.prepare_sync([s1, s3], [v1])
        self.assertIsNotNone(res)
        added_s, removed_s, t_sn, added_v, removed_v, t_vn, pa_s, pa_v = res
        self.assertEqual([id(x) for x in added_s], [id(s3)])
        self.assertEqual([id(x) for x in removed_s], [id(s2)])
        self.assertEqual(set(t_sn), {2, 3})
        self.assertFalse(pa_s)
        tr.abort_sync()
        self.assertEqual(tr.seg_count(), 2)
        # Re-preparing still sees the exact same diff
        res2 = tr.prepare_sync([s1, s3], [v1])
        self.assertIsNotNone(res2)
        self.assertTrue(tr.commit_sync())

        # Pure append flag (Codex L3)
        s4 = Segment(start_x=7.0, start_y=1.0, end_x=9.0, end_y=1.0, width=0.2, layer='F.Cu', net_id=3)
        res3 = tr.prepare_sync([s1, s3, s4], [v1])
        self.assertIsNotNone(res3)
        self.assertTrue(res3[6])
        self.assertTrue(tr.commit_sync())

        # Duplicate object must invalidate
        self.assertIsNone(tr.prepare_sync([s1, s1], [v1]))

        # Adding graphic=True or graphic_ring segment must invalidate
        sg = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.1, layer='F.Cu', net_id=0)
        sg.graphic = True
        self.assertIsNone(tr.prepare_sync([s1, s3, s4, sg], [v1]))

        sr = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.1, layer='F.Cu', net_id=0)
        sr.graphic_ring = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0))
        self.assertIsNone(tr.prepare_sync([s1, s3, s4, sr], [v1]))

        # Codex H6: mutating graphic_ring coordinates on tracked segment MUST invalidate
        sg_ring = Segment(start_x=5.0, start_y=5.0, end_x=9.0, end_y=5.0, width=0.1, layer='F.Cu', net_id=0)
        sg_ring.graphic = True
        sg_ring.graphic_ring = ((5.0, 5.0), (9.0, 5.0), (9.0, 6.0), (5.0, 6.0))
        tr_r = Tracker.build([sg_ring], [])
        self.assertIsNotNone(tr_r)
        sg_ring.graphic_ring = ((5.0, 5.0), (9.0, 5.0), (9.0, 9.0), (5.0, 9.0))
        self.assertIsNone(tr_r.prepare_sync([sg_ring], []))

        # Codex M2: mutating via.via_type MUST invalidate
        v_mut = Via(x=5.0, y=5.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        tr_v = Tracker.build([], [v_mut])
        self.assertIsNotNone(tr_v)
        v_mut.via_type = 'blind'
        self.assertIsNone(tr_v.prepare_sync([], [v_mut]))

        # Codex H1: list-clearing callback during build/sync must NOT crash
        mut_list = []

        class _ClearingSeg:
            start_x = 0.0
            start_y = 0.0
            end_x = 1.0
            end_y = 0.0
            width = 0.2
            layer = 'F.Cu'

            @property
            def net_id(self):
                mut_list.clear()
                return 1

        mut_list.extend([_ClearingSeg(), Segment(1.0, 1.0, 2.0, 1.0, 0.2, 'F.Cu', 1)])
        tr_clr = Tracker.build(mut_list, [])
        self.assertIsNotNone(tr_clr)
        self.assertEqual(tr_clr.seg_count(), 2)

        # Codex L1: cyclic GC collects Tracker <-> Segment cycle
        s_cyc = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=2.0, width=0.2, layer='F.Cu', net_id=1)
        tr_cyc = Tracker.build([s_cyc], [])
        s_cyc._holder = tr_cyc
        wr = weakref.ref(s_cyc)
        del s_cyc, tr_cyc
        gc.collect()
        self.assertIsNone(wr())

        # Codex L4: integers beyond 2**53 fall back cleanly (return None)
        s_big = Segment(start_x=float(0), start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer='F.Cu', net_id=1)
        s_big.start_x = (1 << 53) + 1
        self.assertIsNone(Tracker.build([s_big], []))

        # Property raising exception must propagate
        class _BoomSeg:
            net_id = 1
            start_x = 0.0
            start_y = 0.0
            end_x = 1.0
            end_y = 0.0
            width = 0.2
            layer = 'F.Cu'

            @property
            def graphic(self):
                raise RuntimeError('boom-graphic')

        with self.assertRaisesRegex(RuntimeError, 'boom-graphic'):
            Tracker.build([_BoomSeg()], [])

    def test_edge_pads_sig_rs_codex_h8_h9_m1_and_h1(self):
        pcb = _make_board(with_custom_pad=True)
        cfg = GridRouteConfig(
            grid_step=0.1, clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, layers=['F.Cu', 'B.Cu'],
            board_edge_clearance=0.2,
        )
        # Codex H8: mixed-shape rect pad with trapezoid_layer_specs must distinguish deltas
        pcb_a = _make_board()
        pcb_b = _make_board()
        pa = pcb_a.footprints['U1'].pads[0]
        pb = pcb_b.footprints['U1'].pads[0]
        for p, d in ((pa, 0.2), (pb, -0.2)):
            p.global_x = 0.25
            p.global_y = 5.0
            p.layers = ['F.Cu', 'B.Cu']
            p.shape = 'rect'
            p.trapezoid_layer_specs = (
                ('F.Cu', 0.2, 0.2, 0.0, 0.0, 0.0, 0.0),
                ('B.Cu', 0.4, 0.4, 0.0, d, 0.0, 0.0),
            )
        self.assertNotEqual(
            om._edge_keepout_cache_key(pcb_a, cfg, 0.0),
            om._edge_keepout_cache_key(pcb_b, cfg, 0.0),
        )

        # Codex H9: sub-1e-6 polygon differences must NOT collide in _poly_sig / edge key
        pcb_p1 = _make_board(with_custom_pad=True)
        pcb_p2 = _make_board(with_custom_pad=True)
        cp1 = pcb_p1.footprints['U2'].pads[-1]
        cp2 = pcb_p2.footprints['U2'].pads[-1]
        cp1.global_x = cp2.global_x = 0.2
        cp1.polygons = [[(0.0999999, 4.8), (0.35, 4.8), (0.35, 5.2), (0.0999999, 5.2)]]
        cp2.polygons = [[(0.1000001, 4.8), (0.35, 4.8), (0.35, 5.2), (0.1000001, 5.2)]]
        self.assertNotEqual(
            om._edge_keepout_cache_key(pcb_p1, cfg, 0.0),
            om._edge_keepout_cache_key(pcb_p2, cfg, 0.0),
        )

        # Codex M1: 1-ULP hypot boundary pad must be included in Rust signature
        pcb_m1 = _make_board()
        pm = pcb_m1.footprints['U1'].pads[0]
        pm.global_x = 1.086335943985918
        pm.global_y = 5.0
        pm.size_x = 0.1
        pm.size_y = 1.87
        pm.rect_rotation = 86.93897020058235
        cfg_m1 = copy.copy(cfg)
        cfg_m1.board_edge_clearance = 0.15
        raw_b, _ = grid_router.edge_pads_sig_rs(pcb_m1.footprints, 0.0, 0.0, 20.0, 20.0, 0.15, False)
        self.assertGreater(len(raw_b), 0)

    def test_replay_stamp_proxy_parity_legacy_so_and_mock(self):
        outline = [(0.0, 0.0), (16.0, 0.0), (16.0, 12.0), (12.0, 16.0), (0.0, 16.0)]
        cutout = [(6.0, 6.0), (9.0, 6.0), (9.0, 9.0), (6.0, 9.0)]
        pcb = _make_board(bounds=(0.0, 0.0, 16.0, 16.0), outline=outline, cutouts=[cutout])
        cfg = GridRouteConfig(
            grid_step=0.25, clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, layers=['F.Cu', 'B.Cu'],
        )
        coord = GridCoord(cfg.grid_step)
        om._EDGE_KEEPOUT_CACHE.clear()

        direct = grid_router.GridObstacleMap(2)
        om.add_board_edge_obstacles(direct, pcb, cfg, 0.0)
        cached_cold = grid_router.GridObstacleMap(2)
        om._stamp_edges_and_keepouts_cached(cached_cold, pcb, cfg, coord, 2, 0.0, lambda *a, **k: None)
        cached_warm = grid_router.GridObstacleMap(2)
        om._stamp_edges_and_keepouts_cached(cached_warm, pcb, cfg, coord, 2, 0.0, lambda *a, **k: None)

        ok1, diff1 = _obs_equal_in_box(direct, cached_cold, 2, -2, -2, 66, 66)
        self.assertTrue(ok1, f'cold mismatch: {diff1}')
        ok2, diff2 = _obs_equal_in_box(direct, cached_warm, 2, -2, -2, 66, 66)
        self.assertTrue(ok2, f'warm mismatch: {diff2}')

        # Codex H10: _ReplayStampProxy wrapping a non-native target must NOT crash with AttributeError
        class _LegacyObs:
            def __init__(self):
                self.calls = 0

            def add_static_blocked_cells_batch(self, arr):
                self.calls += len(arr)

            def add_static_blocked_vias_batch(self, arr):
                self.calls += len(arr)

            def add_static_blocked_cell_spans_batch(self, arr):
                self.calls += len(arr)

            def add_static_blocked_via_spans_batch(self, arr):
                self.calls += len(arr)

            def add_static_blocked_cell(self, gx, gy, l):
                self.calls += 1

            def add_static_blocked_via(self, gx, gy):
                self.calls += 1

        leg = _LegacyObs()
        om._stamp_edges_and_keepouts_cached(leg, pcb, cfg, coord, 2, 0.0, lambda *a, **k: None)
        self.assertGreater(leg.calls, 0)

    def test_incremental_rescue_codex_h2_h3_h4_h5_h7_h11_m5_m6(self):
        pcb = _make_board(with_graphic=True, with_custom_pad=True)
        cfg = GridRouteConfig(
            grid_step=0.25, clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, layers=['F.Cu', 'B.Cu'],
        )
        win = copy.copy(pcb)
        win.board_info = copy.copy(pcb.board_info)
        win.board_info.board_bounds = (2.0, 3.0, 16.0, 16.0)
        win._skip_rect_edge_band = True

        # Codex M7: small board promotes on first hit
        inc = om.build_incremental_rescue_window_map(pcb, win, cfg, 1)
        self.assertIsNotNone(inc)

        base = om.build_base_obstacle_map(win, cfg, [1])
        op_c = (getattr(win, '_graphic_own_pad_lift', None) or {}).get(1)
        op_v = (getattr(win, '_graphic_own_pad_via_lift', None) or {}).get(1)
        if op_c is not None and len(op_c):
            base.remove_blocked_cell_spans_batch(op_c)
        if op_v is not None and len(op_v):
            base.remove_blocked_via_spans_batch(op_v)
        ok, diff = _obs_equal_in_box(base, inc, 2, 10, 14, 62, 62)
        self.assertTrue(ok, f'initial parity mismatch: {diff}')

        # Codex M5: moving an interior custom pad in place MUST invalidate template cache
        cp = pcb.footprints['U2'].pads[-1]
        cp.global_x = 11.0
        cp.polygons = [[(10.4, 5.4), (11.6, 5.4), (11.6, 6.2), (11.0, 6.6), (10.4, 6.2)]]
        inc_moved = om.build_incremental_rescue_window_map(pcb, win, cfg, 1)
        self.assertIsNotNone(inc_moved)
        base_moved = om.build_base_obstacle_map(win, cfg, [1])
        op_c2 = (getattr(win, '_graphic_own_pad_lift', None) or {}).get(1)
        op_v2 = (getattr(win, '_graphic_own_pad_via_lift', None) or {}).get(1)
        if op_c2 is not None and len(op_c2):
            base_moved.remove_blocked_cell_spans_batch(op_c2)
        if op_v2 is not None and len(op_v2):
            base_moved.remove_blocked_via_spans_batch(op_v2)
        ok_m, diff_m = _obs_equal_in_box(base_moved, inc_moved, 2, 10, 14, 62, 62)
        self.assertTrue(ok_m, f'post-pad-move parity mismatch: {diff_m}')

        # Codex H5: non-interior window (_skip_rect_edge_band=False) returns None
        win_nonint = copy.copy(win)
        win_nonint._skip_rect_edge_band = False
        self.assertIsNone(om.build_incremental_rescue_window_map(pcb, win_nonint, cfg, 1))

        # Codex H3: hole_clearance > config.clearance falls back (returns None)
        cfg_hc = copy.copy(cfg)
        cfg_hc.hole_clearance = 0.45
        self.assertIsNone(om.build_incremental_rescue_window_map(pcb, win, cfg_hc, 1))

        # Codex H11: extreme net clearance reaching across _ITEM_MARGIN (2.0mm) returns None
        self.assertIsNone(om.build_incremental_rescue_window_map(pcb, win, cfg, 1, net_clearances={2: 3.0}))

        # Codex H4: active-rung overlapping via drills retain exact refcount on removal
        pcb_r = _make_board()
        va = Via(x=5.0, y=5.0, size=0.5, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=1)
        vb = Via(x=6.0, y=5.0, size=0.5, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=1)
        pcb_r.vias = [va, vb]
        cfg_r = GridRouteConfig(
            grid_step=0.1, clearance=0.15, track_width=0.15,
            via_size=0.5, via_drill=0.3, hole_to_hole_clearance=0.5,
            layers=['F.Cu', 'B.Cu'],
        )
        tpl = om._IncrementalRescueTemplate(pcb_r, cfg_r, 0.15, {}, ((1, (0.6, 0.3)),))
        self.assertFalse(tpl.invalidated)
        pcb_r.vias = [vb]
        pcb_r._copper_epoch += 1
        self.assertTrue(tpl.sync_copper(pcb_r))
        cl = tpl.clone_window_for_net((3.0, 3.0, 9.0, 9.0), 1)
        self.assertIsNotNone(cl)
        # Surviving drill vb at (6.0, 5.0) must still block cell (55, 50) on rung 1
        self.assertIn((55, 50), set(cl.blocked_via_cells_at_rung(1)))

        # Codex H7: mid-sync exception must NOT leave tracker advanced
        pcb_tx = _make_board()
        pcb_tx.segments = []
        pcb_tx.vias = []
        win_tx = copy.copy(pcb_tx)
        win_tx.board_info = copy.copy(pcb_tx.board_info)
        win_tx.board_info.board_bounds = (2.0, 3.0, 16.0, 16.0)
        win_tx._skip_rect_edge_band = True
        self.assertIsNotNone(om.build_incremental_rescue_window_map(pcb_tx, win_tx, cfg, 1))

        class _FlakyVia:
            net_id = 2
            x = 10.0
            y = 10.0
            size = 0.5
            drill = 0.25
            layers = ['F.Cu', 'B.Cu']
            _reads = 0

            @property
            def via_type(self):
                self._reads += 1
                if self._reads == 2:
                    raise RuntimeError('transient-via-type')
                return 'through'

        fv = _FlakyVia()
        pcb_tx.vias.append(fv)
        pcb_tx._copper_epoch += 1
        with self.assertRaisesRegex(RuntimeError, 'transient-via-type'):
            om.build_incremental_rescue_window_map(pcb_tx, win_tx, cfg, 1)
        # Template was evicted on failure; retry builds fresh and includes fv
        obs_tx = om.build_incremental_rescue_window_map(pcb_tx, win_tx, cfg, 1)
        self.assertIsNotNone(obs_tx)
        gx_v, gy_v = GridCoord(cfg.grid_step).to_grid(10.0, 10.0)
        self.assertTrue(obs_tx.is_via_blocked(gx_v, gy_v))

        # Codex M6: _inc_rescue_seen_counts is bounded and isolated by _copper_savepoint
        pcb_big = _make_board(bounds=(0.0, 0.0, 100.0, 100.0))
        cfg_big = GridRouteConfig(
            grid_step=0.1, clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, layers=['F.Cu', 'B.Cu'],
        )
        win_big = copy.copy(pcb_big)
        win_big.board_info = copy.copy(pcb_big.board_info)
        win_big.board_info.board_bounds = (10.0, 10.0, 30.0, 30.0)
        win_big._skip_rect_edge_band = True
        with nr._copper_savepoint(pcb_big):
            for i in range(80):
                cfg_i = copy.copy(cfg_big)
                cfg_i.clearance = 0.1 + 0.001 * i
                om.build_incremental_rescue_window_map(pcb_big, win_big, cfg_i, 1)
            self.assertLessEqual(len(pcb_big._inc_rescue_seen_counts), om._INC_RESCUE_SEEN_CAP)
        self.assertFalse(hasattr(pcb_big, '_inc_rescue_seen_counts'))


if __name__ == '__main__':
    unittest.main()

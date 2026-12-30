"""Wave 82 regression tests:
- Rust expand_interior single-target fast path + outlined multibox + MASK3X3_TO_DIRS LUT
- Window-scoped same_net_pad_via_keepout_cells & paste_aperture_keepout_cells (#581/#962)
- Hoisted strict_endpoints anchor-split precheck in net_rescue._attempt_edge (#24)
"""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rust_router'))

import grid_router as gr
from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment, Via
from routing_config import GridRouteConfig, GridCoord
from obstacle_map import (
    same_net_pad_via_keepout_cells,
    paste_aperture_keepout_cells,
)
from paste_apertures import PasteAperture
import net_rescue


class TestWave82AStarAndRescueWindowSpeed(unittest.TestCase):
    def test_rust_astar_single_multibox_frontier_and_st_exemption(self):
        obs = gr.GridObstacleMap(4)
        for lyr in range(4):
            for y in range(5, 45):
                if y != 25:
                    obs.add_blocked_cell(20, y, lyr)
            obs.set_layer_proximity(19, 25, lyr, 250)
            obs.set_layer_proximity(21, 25, lyr, 250)
        # Exempt one blocked cell at (20, 15, 0) via source_target_cells so MASK3X3_TO_DIRS + st_set is exercised!
        obs.add_source_target_cell(20, 15, 0)
        router = gr.GridRouter(via_cost=4000, h_weight=1.0, turn_cost=100, proximity_heuristic_cost=0)

        # Single-target (hits Wave 82A fast path + MASK3X3_TO_DIRS + st_set exemption)
        p1, it1 = router.route_multi(obs, [(10, 15, 0)], [(30, 15, 0)], 50000)[:2]
        self.assertIsNotNone(p1)
        self.assertIn((20, 15, 0), p1, 'Exempt source_target_cell on blocked wall must remain traversable')

        # Multi-target (>1 target -> hits Wave 82A outlined expand_interior_multibox)
        p2, it2 = router.route_multi(obs, [(10, 15, 0)], [(30, 15, 0), (30, 35, 2), (32, 20, 3)], 50000)[:2]
        self.assertIsNotNone(p2)

        # Frontier search (RECORDS_BLOCKED=true branch in Wave 82A)
        obs_sealed = gr.GridObstacleMap(2)
        for x in range(18, 23):
            for lyr in range(2):
                obs_sealed.add_blocked_cell(x, 18, lyr)
                obs_sealed.add_blocked_cell(x, 22, lyr)
        for y in range(18, 23):
            for lyr in range(2):
                obs_sealed.add_blocked_cell(18, y, lyr)
                obs_sealed.add_blocked_cell(22, y, lyr)
        res_f = router.route_with_frontier(obs_sealed, [(10, 20, 0)], [(20, 20, 0)], 10000)
        self.assertIsNone(res_f[0])
        self.assertGreater(len(res_f[2]), 0, 'RECORDS_BLOCKED=true must still record blocked wall cells')

    def test_windowed_same_net_pad_and_paste_keepout_exact_parity(self):
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 100.0, 100.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        # Mix of:
        # - inside pad
        # - #581 outside-center wide pad whose copper reaches inside window [20..30, 20..30]
        # - rotated pad near window corner
        # - custom polygon pad reaching inside window
        # - far-away pads (must be skipped by window filter)
        pads = [
            Pad(local_x=0.0, local_y=0.0, global_x=25.0, global_y=25.0, size_x=1.0, size_y=0.6,
                shape='roundrect', layers=['F.Cu'], net_id=1, net_name='GND', pad_type='smd',
                drill=0.0, component_ref='U1', pad_number='1'),
            Pad(local_x=0.0, local_y=0.0, global_x=18.2, global_y=25.0, size_x=4.2, size_y=0.8,
                shape='rect', layers=['F.Cu'], net_id=1, net_name='GND', pad_type='smd',
                drill=0.0, component_ref='U2', pad_number='1'),
            Pad(local_x=0.0, local_y=0.0, global_x=30.7, global_y=30.7, size_x=2.2, size_y=0.6,
                shape='rect', layers=['F.Cu'], net_id=1, net_name='GND', pad_type='smd',
                drill=0.0, component_ref='U3', pad_number='1', rect_rotation=45.0),
            Pad(local_x=0.0, local_y=0.0, global_x=17.0, global_y=22.0, size_x=0.5, size_y=0.5,
                shape='custom', layers=['F.Cu'], net_id=1, net_name='GND', pad_type='smd',
                drill=0.0, component_ref='U4', pad_number='1',
                polygons=[[(17.0, 21.8), (20.3, 21.8), (20.3, 22.2), (17.0, 22.2)]]),
            Pad(local_x=0.0, local_y=0.0, global_x=80.0, global_y=80.0, size_x=1.5, size_y=1.5,
                shape='rect', layers=['F.Cu'], net_id=1, net_name='GND', pad_type='smd',
                drill=0.0, component_ref='U5', pad_number='1'),
        ]
        fps = {
            p.component_ref: Footprint(
                reference=p.component_ref, footprint_name='F', value='F',
                x=p.global_x, y=p.global_y, rotation=0.0, layer='F.Cu', pads=[p],
            )
            for p in pads
        }
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'GND')}, footprints=fps,
            pads_by_net={1: pads}, segments=[], vias=[], zones=[],
        )
        cfg = GridRouteConfig(
            track_width=0.15, clearance=0.1, via_size=0.45, via_drill=0.25,
            grid_step=0.05, layers=['F.Cu', 'B.Cu'], same_net_pad_clearance=0.05,
        )
        win = (20.0, 20.0, 30.0, 30.0)
        coord = GridCoord(cfg.grid_step)
        gx0, gy0 = coord.to_grid(win[0], win[1])
        gx1, gy1 = coord.to_grid(win[2], win[3])

        full_cells = same_net_pad_via_keepout_cells(pcb, 1, cfg)
        win_cells = same_net_pad_via_keepout_cells(pcb, 1, cfg, window=win)
        self.assertLess(len(win_cells), len(full_cells), 'Far-away U5 pad must be skipped')

        def in_win(arr):
            if not len(arr):
                return set()
            m = (arr[:, 0] >= gx0) & (arr[:, 0] <= gx1) & (arr[:, 1] >= gy0) & (arr[:, 1] <= gy1)
            return set(map(tuple, arr[m].tolist()))

        self.assertEqual(in_win(win_cells), in_win(full_cells),
                         'Windowed keepout cells inside window must match unscoped bit-for-bit (incl. #581 outside-center & rotated/custom pads)')

        # Malformed/NaN/inverted window falls back to full unscoped result
        bad_cells = same_net_pad_via_keepout_cells(pcb, 1, cfg, window=(30.0, 20.0, 20.0, 30.0))
        self.assertEqual(len(bad_cells), len(full_cells))
        nan_cells = same_net_pad_via_keepout_cells(pcb, 1, cfg, window=(float('nan'), 20.0, 30.0, 30.0))
        self.assertEqual(len(nan_cells), len(full_cells))

        # Paste apertures: both circle and polygon apertures near window kept; far ones skipped
        aps = [
            PasteAperture(owner_ref='U1', layer='F.Paste', source='graphic',
                          rings=[[(19.4, 24.5), (20.2, 24.5), (20.2, 25.5), (19.4, 25.5)]],
                          circle=None, width=0.0, filled=True, closed=True),
            PasteAperture(owner_ref='U1', layer='F.Paste', source='graphic',
                          rings=[], circle=(30.1, 25.0, 0.3),
                          width=0.0, filled=True, closed=True),
            PasteAperture(owner_ref='U5', layer='F.Paste', source='graphic',
                          rings=[], circle=(85.0, 85.0, 0.5),
                          width=0.0, filled=True, closed=True),
        ]
        ap_full = paste_aperture_keepout_cells(pcb, 1, cfg, 0.05, apertures=aps)
        ap_win = paste_aperture_keepout_cells(pcb, 1, cfg, 0.05, apertures=aps, window=win)
        self.assertLess(len(ap_win), len(ap_full))
        self.assertEqual(in_win(ap_win), in_win(ap_full))

    def test_strict_endpoints_split_err_skips_pristine_rescue_map(self):
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 60.0, 60.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        # Put only ONE pad at (50, 50), well outside the window around (5, 5) <-> (7, 5) -> split_err!
        p = Pad(local_x=0.0, local_y=0.0, global_x=50.0, global_y=50.0, size_x=1.0, size_y=1.0,
                shape='circle', layers=['F.Cu'], net_id=1, net_name='GND', pad_type='smd',
                drill=0.0, component_ref='U1', pad_number='1')
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'GND')},
            footprints={'U1': Footprint(reference='U1', footprint_name='F', x=50.0, y=50.0, rotation=0.0, layer='F.Cu', pads=[p])},
            pads_by_net={1: [p]}, segments=[], vias=[], zones=[],
        )
        cfg = GridRouteConfig(
            track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
            grid_step=0.1, layers=['F.Cu', 'B.Cu'], same_net_pad_clearance=0.05,
        )
        orig_prm = net_rescue._pristine_rescue_map
        calls = [0]

        def spy_prm(*args, **kwargs):
            calls[0] += 1
            return orig_prm(*args, **kwargs)

        net_rescue._pristine_rescue_map = spy_prm
        try:
            res, _ = net_rescue._attempt_edge(
                pcb, 1, (2.0, 5.0, 5.0, 7.0, 5.0), cfg, None, strict_endpoints=True)
            self.assertIsNone(res)
            self.assertEqual(calls[0], 0, 'strict_endpoints=True with split_err must skip _pristine_rescue_map completely')
        finally:
            net_rescue._pristine_rescue_map = orig_prm


    def test_codex_h1_shape_pad_paste_aperture_and_l2_malformed_windows(self):
        from obstacle_map import _parse_valid_keepout_window
        # Codex L2: malformed container inputs must safely fall back to None
        for bad in (None, 5, '1234', {'a': 1, 'b': 2, 'c': 3, 'd': 4}, (0, 0, 10),
                    (10**400, 0, 10, 10), (30.0, 20.0, 20.0, 30.0),
                    (float('nan'), 0.0, 10.0, 10.0)):
            self.assertIsNone(_parse_valid_keepout_window(bad), f'Expected None for {bad!r}')

        # Codex H1: pad-backed PasteAperture (shape_pad set, rings=[], circle=None)
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 100.0, 100.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        sp_in = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=15.0,
                    size_x=2.0, size_y=2.0, shape='rect', layers=['F.Cu', 'F.Paste'],
                    net_id=1, net_name='/A', pad_type='smd', drill=0.0,
                    component_ref='U1', pad_number='1')
        sp_rot = Pad(local_x=0.0, local_y=0.0, global_x=25.6, global_y=15.0,
                     size_x=2.4, size_y=0.8, shape='roundrect', layers=['F.Paste'],
                     net_id=1, net_name='/A', pad_type='smd', drill=0.0,
                     component_ref='U1', pad_number='2', rect_rotation=45.0)
        sp_far = Pad(local_x=0.0, local_y=0.0, global_x=80.0, global_y=80.0,
                     size_x=2.0, size_y=2.0, shape='rect', layers=['F.Cu', 'F.Paste'],
                     net_id=1, net_name='/A', pad_type='smd', drill=0.0,
                     component_ref='U9', pad_number='1')
        aps = [
            PasteAperture(owner_ref='U1', layer='F.Paste', source='pad',
                          pad_number='1', net_id=1, shape_pad=sp_in, margin=(0.5, 0.5)),
            PasteAperture(owner_ref='U1', layer='F.Paste', source='paste_only_pad',
                          pad_number='2', net_id=1, shape_pad=sp_rot, margin=(0.0, 0.0)),
            PasteAperture(owner_ref='U9', layer='F.Paste', source='pad',
                          pad_number='1', net_id=1, shape_pad=sp_far, margin=(0.5, 0.5)),
        ]
        pcb = PCBData(board_info=bi, nets={1: Net(1, '/A')}, footprints={},
                      pads_by_net={1: []}, segments=[], vias=[], zones=[])
        cfg = GridRouteConfig(track_width=0.15, clearance=0.1, via_size=0.3, via_drill=0.2,
                              grid_step=0.1, layers=['F.Cu', 'B.Cu'], same_net_pad_clearance=0.4)
        win = (15.0, 10.0, 25.0, 20.0)
        coord = GridCoord(cfg.grid_step)
        gx0, gy0 = coord.to_grid(win[0], win[1])
        gx1, gy1 = coord.to_grid(win[2], win[3])
        full = paste_aperture_keepout_cells(pcb, 1, cfg, 0.4, apertures=aps)
        wres = paste_aperture_keepout_cells(pcb, 1, cfg, 0.4, apertures=aps, window=win)
        self.assertGreater(len(wres), 0, 'shape_pad apertures inside window must NOT be dropped')
        self.assertLess(len(wres), len(full), 'far shape_pad aperture must be skipped')

        def in_win(arr):
            m = (arr[:, 0] >= gx0) & (arr[:, 0] <= gx1) & (arr[:, 1] >= gy0) & (arr[:, 1] <= gy1)
            return set(map(tuple, arr[m].tolist()))

        self.assertEqual(in_win(wres), in_win(full))

    def test_codex_m1_anchor_split_memo_invalidates_on_window_copper_epoch(self):
        # Verify net_rescue._attempt_edge re-runs get_net_endpoints_anchor_split
        # if window._copper_epoch changes between rungs (e.g. unblock copper committed).
        import connectivity
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 40.0, 40.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        p1 = Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=10.0, size_x=1.0, size_y=1.0,
                 shape='circle', layers=['F.Cu'], net_id=1, net_name='N1', pad_type='smd',
                 drill=0.0, component_ref='U1', pad_number='1')
        p2 = Pad(local_x=0.0, local_y=0.0, global_x=14.0, global_y=10.0, size_x=1.0, size_y=1.0,
                 shape='circle', layers=['F.Cu'], net_id=1, net_name='N1', pad_type='smd',
                 drill=0.0, component_ref='U2', pad_number='1')
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'N1')},
            footprints={
                'U1': Footprint(reference='U1', footprint_name='F', x=10.0, y=10.0, rotation=0.0, layer='F.Cu', pads=[p1]),
                'U2': Footprint(reference='U2', footprint_name='F', x=14.0, y=10.0, rotation=0.0, layer='F.Cu', pads=[p2]),
            },
            pads_by_net={1: [p1, p2]}, segments=[], vias=[], zones=[],
        )
        cfg = GridRouteConfig(
            track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
            grid_step=0.1, layers=['F.Cu', 'B.Cu'],
        )
        orig_split = connectivity.get_net_endpoints_anchor_split
        import single_ended_routing as ser
        orig_rnwo = ser.route_net_with_obstacles
        split_calls = []
        route_calls = [0]

        def spy_split(win, nid, c, a, b, **kw):
            split_calls.append((c.grid_step, getattr(win, '_copper_epoch', 0), len(win.vias)))
            return orig_split(win, nid, c, a, b, **kw)

        def fake_route(win, *args, **kwargs):
            route_calls[0] += 1
            if route_calls[0] == 1:
                # Simulate unblock committing a via into window on rung 0, followed by escape rejection
                win.vias.append(Via(x=12.0, y=10.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1))
                win._copper_epoch = getattr(win, '_copper_epoch', 0) + 1
                # Return a segment outside window so _result_escapes_window rejects rung 0
                return {'failed': False, 'new_segments': [Segment(0.0, 0.0, 1.0, 0.0, 0.2, 'F.Cu', 1)], 'new_vias': []}
            return None

        connectivity.get_net_endpoints_anchor_split = spy_split
        ser.route_net_with_obstacles = fake_route
        try:
            net_rescue._attempt_edge(
                pcb, 1, (4.0, 10.0, 10.0, 14.0, 10.0), cfg, None, strict_endpoints=True)
            # We must see at least one call with _copper_epoch == 0 and one after mutation with _copper_epoch == 1
            epochs_seen = {ep for (_, ep, _) in split_calls}
            self.assertIn(0, epochs_seen)
            self.assertIn(1, epochs_seen, f'Anchor split memo must re-query after window mutation; saw {split_calls}')
        finally:
            connectivity.get_net_endpoints_anchor_split = orig_split
            ser.route_net_with_obstacles = orig_rnwo

    def test_codex_m2_kicad_oracle_exact_equality_not_1e9(self):
        # Verify kicad_oracle.py uses exact ordered coordinate equality (not 1e-9 approx)
        # and checks _cur_copper_epoch() for Wave 82E duplicate suppression.
        ko_path = os.path.join(os.path.dirname(__file__), '..', 'py_router', 'kicad_oracle.py')
        with open(ko_path, 'r', encoding='utf-8') as f:
            ko_src = f.read()
        self.assertIn('(_pa[0], _pa[1], _pb[0], _pb[1]) == _tried_ae_gap[:4]', ko_src)
        self.assertIn('_cur_copper_epoch() == _tried_ae_gap[6]', ko_src)
        self.assertNotIn('abs(_pa[0] - _tried_ae_gap[0]) < 1e-9', ko_src)

if __name__ == '__main__':
    unittest.main()

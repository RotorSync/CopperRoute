"""Wave 83 regression tests:
- Wave 83A: 2-hit 16-bucket binary-tree ProximityField cache for rotating leave-one-out
  / leave-k-out track proximity sets (Phase 3 / Reroute / Reconcile #29)
- Wave 83B: Lazy _paste_parent_window memo reuse & window-filtered local via-map
  paste aperture keepout (#24 tap_pad_with_escalation & net_rescue)
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'py_router'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'rust_router'))

import numpy as np
import grid_router as gr
import obstacle_costs as oc
import paste_apertures as pa
from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment
from routing_config import GridRouteConfig, GridCoord
from plane_pad_tap import make_local_window
from plane_obstacle_builder import build_via_obstacle_map
from obstacle_map import paste_aperture_keepout_cells, paste_keepout_apertures


class TestWave83ProxTreeAndWindowPasteSpeed(unittest.TestCase):
    def tearDown(self):
        oc._BASE_PROX_CACHE.clear()
        oc._LAST_BASE_BY_DICT.clear()
        oc._BUCKET_PROX_CACHE.clear()
        oc._PAIR_PROX_CACHE.clear()
        oc._SEEN_BUCKET_SIGS.clear()

    def test_wave83a_bucketed_tree_bit_exact_and_no_cache_aliasing(self):
        # 48 nets (>= _PROX_TREE_MIN_ITEMS=32), overlapping cells across all 4 layers
        rng = np.random.RandomState(83)
        tpc = {}
        for nid in range(1, 49):
            n_rows = 40
            layers = rng.randint(0, 4, size=n_rows, dtype=np.int32)
            xs = rng.randint(0, 30, size=n_rows, dtype=np.int32)
            ys = rng.randint(0, 30, size=n_rows, dtype=np.int32)
            costs = rng.randint(10, 500, size=n_rows, dtype=np.int32)
            arr = np.column_stack([layers, xs, ys, costs]).astype(np.int32)
            if nid % 3 != 0:
                arr.setflags(write=False)
            tpc[nid] = arr

        # Rotate excluded nets (single leave-one-out + multi-sibling leave-k-out)
        for drop in ({1}, {2}, {17}, {1, 17, 33}, {5, 12, 29, 44}, set()):
            sub = {k: v for k, v in tpc.items() if k not in drop}
            obs_tree = gr.GridObstacleMap(4)
            oc.merge_track_proximity_costs(obs_tree, sub)

            # Reference direct build (bypass tree)
            ref = gr.ProximityField(4)
            for v in sub.values():
                ref.add_rows_batch(v)

            for lyr in range(4):
                for x in range(30):
                    for y in range(30):
                        self.assertEqual(
                            obs_tree.get_layer_proximity_cost(x, y, lyr),
                            ref.get(x, y, lyr),
                            f'Mismatch at drop={drop} ({x},{y},{lyr})',
                        )

        # In-place mutation of a writable array must invalidate bucket cache immediately
        mut_nid = 3  # writable (3 % 3 == 0)
        tpc[mut_nid][0, 3] = 9999
        mx, my, ml = int(tpc[mut_nid][0, 1]), int(tpc[mut_nid][0, 2]), int(tpc[mut_nid][0, 0])
        sub_mut = {k: v for k, v in tpc.items() if k != 1}
        obs_mut = gr.GridObstacleMap(4)
        oc.merge_track_proximity_costs(obs_mut, sub_mut)
        self.assertEqual(obs_mut.get_layer_proximity_cost(mx, my, ml), 9999)

        # Single-bucket-all-keys edge case: verify returned field is never aliased to cached bucket
        same_bucket = {16 * i: tpc[i] for i in range(1, 35)}
        obs_sb = gr.GridObstacleMap(4)
        oc.merge_track_proximity_costs(obs_sb, same_bucket)
        # Incremental append to same_bucket must not corrupt _BUCKET_PROX_CACHE
        snap_before = {k: v[0].len() for k, v in oc._BUCKET_PROX_CACHE.items()}
        extra = np.array([[0, 200, 200, 777]], dtype=np.int32)
        extra.setflags(write=False)
        same_bucket[16 * 40] = extra
        obs_sb2 = gr.GridObstacleMap(4)
        oc.merge_track_proximity_costs(obs_sb2, same_bucket)
        self.assertEqual(obs_sb2.get_layer_proximity_cost(200, 200, 0), 777)
        for k, old_len in snap_before.items():
            if k in oc._BUCKET_PROX_CACHE:
                self.assertEqual(oc._BUCKET_PROX_CACHE[k][0].len(), old_len)

    def test_wave83b_window_paste_parent_reuse_and_invalidation(self):
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 100.0, 100.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        p_in = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=20.0,
                   size_x=1.0, size_y=1.0, shape='rect', layers=['F.Cu', 'F.Paste'],
                   net_id=1, net_name='GND', pad_type='smd', drill=0.0,
                   component_ref='U1', pad_number='1')
        p_far = Pad(local_x=0.0, local_y=0.0, global_x=85.0, global_y=85.0,
                    size_x=1.0, size_y=1.0, shape='rect', layers=['F.Cu', 'F.Paste'],
                    net_id=1, net_name='GND', pad_type='smd', drill=0.0,
                    component_ref='U2', pad_number='1')
        sp_in = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=20.0,
                    size_x=2.0, size_y=2.0, shape='rect', layers=['F.Cu', 'F.Paste'],
                    net_id=1, net_name='GND', pad_type='smd', drill=0.0,
                    component_ref='U1', pad_number='1')
        sp_far = Pad(local_x=0.0, local_y=0.0, global_x=85.0, global_y=85.0,
                     size_x=2.0, size_y=2.0, shape='rect', layers=['F.Cu', 'F.Paste'],
                     net_id=1, net_name='GND', pad_type='smd', drill=0.0,
                     component_ref='U2', pad_number='1')
        aps = [
            pa.PasteAperture(owner_ref='U1', layer='F.Paste', source='pad',
                             pad_number='1', net_id=1, shape_pad=sp_in, margin=(0.5, 0.5)),
            pa.PasteAperture(owner_ref='U2', layer='F.Paste', source='pad',
                             pad_number='1', net_id=1, shape_pad=sp_far, margin=(0.5, 0.5)),
        ]
        gseg = Segment(1.0, 1.0, 2.0, 1.0, 0.2, 'F.Cu', 0)
        gseg.graphic = True
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'GND')},
            footprints={
                'U1': Footprint(reference='U1', footprint_name='F', x=20.0, y=20.0, rotation=0.0, layer='F.Cu', pads=[p_in]),
                'U2': Footprint(reference='U2', footprint_name='F', x=85.0, y=85.0, rotation=0.0, layer='F.Cu', pads=[p_far]),
            },
            pads_by_net={1: [p_in, p_far]}, segments=[gseg], vias=[], zones=[],
            paste_apertures=aps,
        )
        # Warm parent index
        parent_idx = pa.apertures_by_net(pcb)
        self.assertEqual(len(parent_idx.get(1, [])), 2)

        # Create local window around U1 (far from gseg at (1,1) and U2 at (85,85))
        local = make_local_window(pcb, 20.0, 20.0, 6.0)
        orig_an = pa.aperture_nets
        an_calls = [0]

        def spy_an(*args, **kwargs):
            an_calls[0] += 1
            return orig_an(*args, **kwargs)

        pa.aperture_nets = spy_an
        try:
            loc_idx = pa.apertures_by_net(local)
            self.assertEqual(an_calls[0], 0, 'Local window must reuse parent paste index without re-running aperture_nets')
            self.assertEqual(len(loc_idx.get(1, [])), 2)

            # build_via_obstacle_map on local must block ALL in-window aperture cells (U1)
            cfg = GridRouteConfig(track_width=0.15, clearance=0.1, via_size=0.3, via_drill=0.2,
                                  grid_step=0.1, layers=['F.Cu', 'B.Cu'], same_net_pad_clearance=0.4)
            vm_loc = build_via_obstacle_map(local, cfg, exclude_net_id=1, same_net_pad_clearance=0.4)
            u1_band = paste_aperture_keepout_cells(pcb, 1, cfg, 0.4, apertures=[aps[0]])
            self.assertGreater(len(u1_band), 0)
            self.assertTrue(all(vm_loc.is_via_blocked(int(a), int(b)) for a, b in u1_band))

            # Full-board build_via_obstacle_map remains completely unfiltered (Codex Wave 82 L1)
            vm_full = build_via_obstacle_map(pcb, cfg, exclude_net_id=1, same_net_pad_clearance=0.4)
            u2_band = paste_aperture_keepout_cells(pcb, 1, cfg, 0.4, apertures=[aps[1]])
            self.assertTrue(all(vm_full.is_via_blocked(int(a), int(b)) for a, b in u2_band))

            # Mutating graphic copper on local must invalidate parent reuse and recompute
            gseg2 = Segment(19.5, 20.0, 20.5, 20.0, 0.2, 'F.Cu', 0)
            gseg2.graphic = True
            local.segments.append(gseg2)
            pa.apertures_by_net(local)
            self.assertGreater(an_calls[0], 0, 'Graphic segment addition on local must invalidate parent paste index')
        finally:
            pa.aperture_nets = orig_an


    def test_codex_h1_oversized_inpad_paste_circle_stays_blocked(self):
        # Codex H1 reproducer: 20 mm circular pad at (20,20), max_search_radius=0.5,
        # graphic paste circle at (12.6, 12.6) r=0.65 outside local board_bounds+margin.
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 40.0, 40.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        pad = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=20.0,
                  size_x=20.0, size_y=20.0, shape='circle', layers=['F.Cu'],
                  net_id=1, net_name='GND', pad_type='smd', drill=0.0,
                  component_ref='U1', pad_number='1')
        ap = pa.PasteAperture(
            owner_ref='U1', layer='F.Paste', source='graphic',
            circle=(12.6, 12.6, 0.65), filled=True, closed=True,
            bounds=(11.95, 11.95, 13.25, 13.25),
        )
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'GND')},
            footprints={'U1': Footprint(reference='U1', footprint_name='F', x=20.0, y=20.0, rotation=0.0, layer='F.Cu', pads=[pad])},
            pads_by_net={1: [pad]}, segments=[], vias=[], zones=[], paste_apertures=[ap],
        )
        local = make_local_window(pcb, 20.0, 20.0, 3.5)
        cfg = GridRouteConfig(track_width=0.15, clearance=0.2, via_size=0.4, via_drill=0.2,
                              grid_step=0.1, layers=['F.Cu', 'B.Cu'], same_net_pad_clearance=0.1)
        vm = build_via_obstacle_map(local, cfg, exclude_net_id=1, same_net_pad_clearance=0.1)
        self.assertTrue(vm.is_via_blocked(126, 126), 'Oversized in-pad graphic paste circle at (12.6,12.6) must remain blocked')

    def test_codex_h2_swap_pad_nets_invalidates_parent_and_fresh_windows(self):
        from pcb_modification import swap_pad_nets_in_pcb_data
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 60.0, 60.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        p1 = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=20.0,
                 size_x=1.0, size_y=1.0, shape='rect', layers=['F.Cu'],
                 net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                 component_ref='U1', pad_number='1')
        p2 = Pad(local_x=0.0, local_y=0.0, global_x=24.0, global_y=20.0,
                 size_x=1.0, size_y=1.0, shape='rect', layers=['F.Cu'],
                 net_id=2, net_name='N2', pad_type='smd', drill=0.0,
                 component_ref='U1', pad_number='2')
        ap_g = pa.PasteAperture(
            owner_ref='U1', layer='F.Paste', source='graphic',
            rings=[[(19.5, 19.5), (21.6, 19.5), (21.6, 20.5), (19.5, 20.5)]],
            filled=True, closed=True, bounds=(19.5, 19.5, 21.6, 20.5),
        )
        ap_p = pa.PasteAperture(
            owner_ref='U1', layer='F.Paste', source='pad', pad_number='1',
            net_id=1, shape_pad=p1, margin=(0.5, 0.5),
        )
        gseg_far = Segment(1.0, 1.0, 2.0, 1.0, 0.2, 'F.Cu', 0)
        gseg_far.graphic = True
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'N1'), 2: Net(2, 'N2')},
            footprints={'U1': Footprint(reference='U1', footprint_name='F', x=20.0, y=20.0, rotation=0.0, layer='F.Cu', pads=[p1, p2])},
            pads_by_net={1: [p1], 2: [p2]}, segments=[gseg_far], vias=[], zones=[],
            paste_apertures=[ap_g, ap_p],
        )
        # Warm parent before swap
        self.assertEqual(len(pa.apertures_for_net(pcb, 1)), 2)
        self.assertEqual(len(pa.apertures_for_net(pcb, 2)), 0)
        # Swap p1 <-> p2
        swap_pad_nets_in_pcb_data(pcb, p1, p2)
        local = make_local_window(pcb, 20.0, 20.0, 6.0)
        self.assertEqual(len(pa.apertures_for_net(local, 2)), 2, 'Swapped pad apertures must move to net 2 in fresh window')
        self.assertEqual(len(pa.apertures_for_net(local, 1)), 0)

    def test_codex_m1_m2_nested_window_and_mutation_isolation(self):
        bi = BoardInfo(
            layers={0: 'F.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 60.0, 60.0),
            copper_layers=['F.Cu', 'B.Cu'],
        )
        p1 = Pad(local_x=0.0, local_y=0.0, global_x=20.0, global_y=20.0,
                 size_x=1.0, size_y=1.0, shape='rect', layers=['F.Cu'],
                 net_id=1, net_name='N1', pad_type='smd', drill=0.0,
                 component_ref='U1', pad_number='1')
        # Graphic paste opening offset from p1, bridged to p1 ONLY by graphic copper segment
        ap_g = pa.PasteAperture(
            owner_ref='U1', layer='F.Paste', source='graphic',
            rings=[[(22.0, 19.5), (23.0, 19.5), (23.0, 20.5), (22.0, 20.5)]],
            filled=True, closed=True, bounds=(22.0, 19.5, 23.0, 20.5),
        )
        gseg = Segment(20.0, 20.0, 22.5, 20.0, 0.5, 'F.Cu', 0)
        gseg.graphic = True
        gseg.owner_ref = 'U1'
        gseg.graphic_kind = 'line'
        pcb = PCBData(
            board_info=bi, nets={1: Net(1, 'N1')},
            footprints={'U1': Footprint(reference='U1', footprint_name='F', x=20.0, y=20.0, rotation=0.0, layer='F.Cu', pads=[p1])},
            pads_by_net={1: [p1]}, segments=[gseg], vias=[], zones=[],
            paste_apertures=[ap_g],
        )
        self.assertEqual(len(pa.apertures_for_net(pcb, 1)), 1)
        # M2: mutating child index/list must not corrupt parent or sibling
        loc_a = make_local_window(pcb, 20.0, 20.0, 6.0)
        loc_b = make_local_window(pcb, 20.0, 20.0, 6.0)
        idx_a = pa.apertures_by_net(loc_a)
        self.assertEqual(len(idx_a.get(1, [])), 1)
        idx_a[1].clear()
        idx_a.clear()
        self.assertEqual(len(pa.apertures_for_net(pcb, 1)), 1, 'Clearing child index must not corrupt parent')
        self.assertEqual(len(pa.apertures_for_net(loc_b, 1)), 1, 'Clearing child index must not corrupt sibling')

        # M1-C: nested window from modified local (with graphic removed) must NOT resurrect root graphic
        loc1 = make_local_window(pcb, 20.0, 20.0, 6.0)
        self.assertEqual(len(pa.apertures_for_net(loc1, 1)), 1)
        loc1.segments.clear()
        self.assertEqual(len(pa.apertures_for_net(loc1, 1)), 0)
        loc2 = make_local_window(loc1, 20.0, 20.0, 4.0)
        self.assertEqual(len(pa.apertures_for_net(loc2, 1)), 0, 'Nested window must not resurrect deleted graphic from root')

    def test_codex_m3_readonly_view_over_writable_owner_and_m4_fallback(self):
        # Codex M3: read-only view over a writable backing owner must invalidate when owner mutates
        owner = np.array([[0, 5, 5, 2]], dtype=np.int32)
        view = owner.view()
        view.flags.writeable = False
        tpc = {0: view}
        for i in range(1, 33):
            a = np.array([[0, i, 1, 10]], dtype=np.int32)
            a.setflags(write=False)
            tpc[i] = a
        obs1 = gr.GridObstacleMap(4)
        oc.merge_track_proximity_costs(obs1, tpc)
        self.assertEqual(obs1.get_layer_proximity_cost(5, 5, 0), 2)

        owner[0, 3] = 99
        # Replace an unrelated source in another bucket to force a base miss while bucket 0 is checked
        b = np.array([[0, 8, 2, 11]], dtype=np.int32)
        b.setflags(write=False)
        tpc[8] = b
        obs2 = gr.GridObstacleMap(4)
        oc.merge_track_proximity_costs(obs2, tpc)
        self.assertEqual(obs2.get_layer_proximity_cost(5, 5, 0), 99, 'Read-only view over mutated owner must not return stale bucket cost')

        # Codex M4: fallback cleanly when _PROX_TREE_SUPPORTED is False
        orig_sup = oc._PROX_TREE_SUPPORTED
        oc._PROX_TREE_SUPPORTED = False
        try:
            obs3 = gr.GridObstacleMap(4)
            oc.merge_track_proximity_costs(obs3, tpc)
            self.assertEqual(obs3.get_layer_proximity_cost(5, 5, 0), 99)
        finally:
            oc._PROX_TREE_SUPPORTED = orig_sup

if __name__ == '__main__':
    unittest.main()

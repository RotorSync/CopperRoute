"""Wave 20 tests: Rust keepout/halo/shell kernels, local-window cache safety,
and plane_fill_model spatial grid coherence."""
import os
import sys
import unittest
from dataclasses import replace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))
sys.path.insert(0, os.path.join(ROOT, 'rust_router'))

from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Footprint
from routing_config import GridRouteConfig
from plane_pad_tap import make_local_window, _tap_window_key
import net_keepouts as nk
import pairwise_clearances as pw
import plane_fill_model as pfm
from grid_router import (
    GridObstacleMap,
    keepout_polygon_vertical_spans_rs,
    merge_vertical_spans_rs,
    mask2d_to_vertical_spans_rs,
    paint_domain_halo_rs,
    concat_cells_to_vertical_spans_rs,
)


def _make_board():
    bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'],
                   board_bounds=(0.0, 0.0, 40.0, 40.0))
    bi.keepouts = [
        {
            'polygon': [(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0)],
            'holes': [],
            'layers': {'F.Cu', 'B.Cu'},
            'tracks_allowed': False,
            'vias_allowed': False,
        }
    ]
    nets = {
        1: Net(net_id=1, name='SIG1'),
        2: Net(net_id=2, name='ISO1'),
        3: Net(net_id=3, name='GND'),
    }
    p1 = Pad(component_ref='U1', pad_number='1', global_x=5.0, global_y=5.0,
             local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
             layers=['F.Cu'], net_id=1, net_name='SIG1', pad_type='smd')
    p2 = Pad(component_ref='U2', pad_number='1', global_x=25.0, global_y=25.0,
             local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
             layers=['F.Cu'], net_id=2, net_name='ISO1', pad_type='smd')
    segs = [
        Segment(start_x=24.0, start_y=24.0, end_x=26.0, end_y=26.0, width=0.2, layer='F.Cu', net_id=2),
        Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.2, layer='F.Cu', net_id=3),
    ]
    vias = [
        Via(x=25.0, y=25.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2),
    ]
    pcb = PCBData(
        board_info=bi,
        nets=nets,
        footprints={
            'U1': Footprint(reference='U1', footprint_name='FP', x=5.0, y=5.0, rotation=0.0, layer='F.Cu', pads=[p1]),
            'U2': Footprint(reference='U2', footprint_name='FP', x=25.0, y=25.0, rotation=0.0, layer='F.Cu', pads=[p2]),
        },
        vias=vias,
        segments=segs,
        pads_by_net={1: [p1], 2: [p2]},
        zones=[],
    )
    return pcb


def _spans_to_set(spans, has_layer: bool):
    out = set()
    for row in spans:
        gx, lo, hi = int(row[0]), int(row[1]), int(row[2])
        if has_layer:
            li = int(row[3])
            for gy in range(lo, hi + 1):
                out.add((gx, gy, li))
        else:
            for gy in range(lo, hi + 1):
                out.add((gx, gy))
    return out


class TestWave20SpeedAndCoherence(unittest.TestCase):
    def test_keepout_span_recorder_exact_parity_and_no_dict_mutation(self):
        pcb = _make_board()
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        ko1 = {
            'name': 'GUARD1', 'rule': 'r1',
            'polygon': [(12.0, 12.0), (22.0, 12.0), (22.0, 22.0), (12.0, 22.0)],
            'holes': [[(15.0, 15.0), (19.0, 15.0), (19.0, 19.0), (15.0, 19.0)]],
            'layers': {'F.Cu', 'B.Cu'},
            'tracks_allowed': False, 'vias_allowed': False,
            'nets': {'SIG1'}, 'keep_in': False,
        }
        ko2 = {
            'name': 'GUARD2', 'rule': 'r2',
            'polygon': [(18.0, 16.0), (26.0, 16.0), (26.0, 24.0), (18.0, 24.0)],
            'holes': [],
            'layers': {'F.Cu'},
            'tracks_allowed': False, 'vias_allowed': False,
            'nets': {'SIG1'}, 'keep_in': False,
        }
        ko3 = {
            'name': 'ISLAND', 'rule': 'r3',
            'polygon': [(20.0, 20.0), (30.0, 20.0), (30.0, 30.0), (20.0, 30.0)],
            'holes': [],
            'layers': {'F.Cu', 'B.Cu'},
            'tracks_allowed': False, 'vias_allowed': False,
            'nets': {'ISO1'}, 'keep_in': True,
        }
        nk.attach(pcb, [ko1, ko2, ko3])

        # Normal overlapping keepouts (with hole + multi-keepout merge)
        c_sp, v_sp = nk._spans_for(pcb, (0, 1), cfg)
        c_ref, v_ref = nk._cells_for(pcb, (0, 1), cfg)
        self.assertEqual(_spans_to_set(c_sp, True), {(int(r[0]), int(r[1]), int(r[2])) for r in c_ref})
        self.assertEqual(_spans_to_set(v_sp, False), {(int(r[0]), int(r[1])) for r in v_ref})
        # Audit LOW #6: shared keepout dicts must not be mutated with _bbox_cache
        self.assertNotIn('_bbox_cache', ko1)
        self.assertNotIn('_bbox_cache', ko2)

        # Keep-in region via add_blocked_2d_mask fast path
        ki_c_sp, ki_v_sp = nk._spans_for(pcb, (2,), cfg)
        ki_c_ref, ki_v_ref = nk._cells_for(pcb, (2,), cfg)
        self.assertEqual(_spans_to_set(ki_c_sp, True), {(int(r[0]), int(r[1]), int(r[2])) for r in ki_c_ref})
        self.assertEqual(_spans_to_set(ki_v_sp, False), {(int(r[0]), int(r[1])) for r in ki_v_ref})

    def test_pairwise_parent_crop_guards_extra_local_copper_and_coarse_reject(self):
        pcb = _make_board()
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        pw.attach(pcb, [{
            'name': 'MOAT', 'clearance': 2.0,
            'group_a': frozenset({1}), 'group_b': frozenset({2}),
            'layers': frozenset({'F.Cu', 'B.Cu'}),
        }])
        # Warm parent 0.1mm dynamic mask cache
        obs = GridObstacleMap(len(cfg.layers))
        with pw.stamp(obs, pcb, (1,), cfg):
            pass
        self.assertTrue(pcb.__dict__.get('_pairwise_dyn_masks'))

        # Far-away 0.025mm local window: coarse-mask ALL-FALSE rejection returns empty
        loc_far = make_local_window(pcb, 5.0, 5.0, 4.0, 4.0)
        cfg_fine = replace(cfg, grid_step=0.025)
        cs_far, vs_far = pw._spans_for(loc_far, (1,), cfg_fine)
        self.assertEqual(len(cs_far), 0)
        self.assertEqual(len(vs_far), 0)

        # Audit HIGH #1: appending an extra_via of net 2 onto local window MUST NOT
        # reuse parent's stale empty mask (try_tap_pad appends extra_vias/extra_segments)!
        loc_mut = make_local_window(pcb, 5.0, 5.0, 4.0, 4.0)
        loc_mut.vias.append(Via(x=5.0, y=5.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2))
        cs_mut, vs_mut = pw._spans_for(loc_mut, (1,), cfg)
        self.assertGreater(len(cs_mut), 0)
        self.assertGreater(len(vs_mut), 0)

    def test_pfm_copper_grid_detects_non_tail_in_place_mutation_even_when_trusted(self):
        pcb = _make_board()
        pcb._foreign_seg_arr_trust = True
        # Query around (10.0, 10.0) -> hits segment 1 (net 3)
        v0, s0 = pfm._foreign_copper(pcb, net_id=1, layer='F.Cu', bbox=(9.0, 9.0, 13.0, 11.0), margin=0.5)
        self.assertEqual(len(s0), 1)
        # Mutate non-tail segment 0 in place (moving it into the bbox without changing list len or tail!)
        pcb.segments[0].start_x = 10.5
        pcb.segments[0].start_y = 10.0
        pcb.segments[0].end_x = 11.5
        pcb.segments[0].end_y = 10.0
        v1, s1 = pfm._foreign_copper(pcb, net_id=1, layer='F.Cu', bbox=(9.0, 9.0, 13.0, 11.0), margin=0.5)
        self.assertEqual(len(s1), 2)

    def test_tap_window_key_detects_in_place_keepout_polygon_mutation(self):
        pcb = _make_board()
        loc1 = make_local_window(pcb, 5.0, 5.0, 6.0, 6.0)
        k1, _ = _tap_window_key(loc1, pcb)
        # Mutate polygon vertex in place while keeping same list object and length
        pcb.board_info.keepouts[0]['polygon'][0] = (3.0, 3.0)
        loc2 = make_local_window(pcb, 5.0, 5.0, 6.0, 6.0)
        k2, _ = _tap_window_key(loc2, pcb)
        self.assertNotEqual(k1, k2)

    def test_mask2d_all_true_fast_path_matches_shell_semantics(self):
        # > 40,000 cells triggers shell_wall=5 border frame
        ny, nx = 210, 210
        m = np.ones((ny, nx), dtype=bool)
        sp = mask2d_to_vertical_spans_rs(m, 10, 20, 0, 5)
        cells = _spans_to_set(sp, True)
        # Interior (5..204, 5..204) must be hollow; border [0..4] and [205..209] must be present
        self.assertNotIn((10 + 100, 20 + 100, 0), cells)
        self.assertIn((10 + 0, 20 + 100, 0), cells)
        self.assertIn((10 + 4, 20 + 100, 0), cells)
        self.assertNotIn((10 + 5, 20 + 100, 0), cells)
        self.assertIn((10 + 100, 20 + 4, 0), cells)
        self.assertNotIn((10 + 100, 20 + 5, 0), cells)
        self.assertEqual(len(cells), ny * nx - (ny - 10) * (nx - 10))


    def test_audit_h1_keepout_clearance_override_with_hole_parity(self):
        pcb = _make_board()
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        ko = {
            'name': 'GUARD_OVR', 'rule': 'r_ovr',
            'polygon': [(10.0, 10.0), (24.0, 10.0), (24.0, 24.0), (10.0, 24.0)],
            'holes': [[(14.0, 14.0), (20.0, 14.0), (20.0, 20.0), (14.0, 20.0)]],
            'layers': {'F.Cu', 'B.Cu'},
            'clearance': 0.55,
            'tracks_allowed': False, 'vias_allowed': False,
            'nets': {'SIG1'}, 'keep_in': False,
        }
        nk.attach(pcb, [ko])
        c_sp, v_sp = nk._spans_for(pcb, (0,), cfg)
        c_ref, v_ref = nk._cells_for(pcb, (0,), cfg)
        self.assertEqual(_spans_to_set(c_sp, True), {(int(r[0]), int(r[1]), int(r[2])) for r in c_ref})
        self.assertEqual(_spans_to_set(v_sp, False), {(int(r[0]), int(r[1])) for r in v_ref})

    def test_audit_h2_h3_interior_vertex_and_keepout_mutation(self):
        pcb = _make_board()
        loc1 = make_local_window(pcb, 5.0, 5.0, 6.0, 6.0)
        k1, _ = _tap_window_key(loc1, pcb)
        pcb.board_info.keepouts[0]['polygon'][1] = (7.5, 2.0)
        loc2 = make_local_window(pcb, 5.0, 5.0, 6.0, 6.0)
        k2, _ = _tap_window_key(loc2, pcb)
        self.assertNotEqual(k1, k2)

        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        ko = {
            'name': 'MUT', 'rule': 'rmut',
            'polygon': [(10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0)],
            'holes': [], 'layers': {'F.Cu'}, 'tracks_allowed': False, 'vias_allowed': False,
            'nets': {'SIG1'}, 'keep_in': False,
        }
        nk.attach(pcb, [ko])
        c1, _ = nk._spans_for(pcb, (0,), cfg)
        ko['polygon'][2] = (18.0, 18.0)
        c2, _ = nk._spans_for(pcb, (0,), cfg)
        self.assertGreater(len(_spans_to_set(c2, True)), len(_spans_to_set(c1, True)))

    def test_audit_m1_m2_same_length_replace_and_merge_spans(self):
        pcb = _make_board()
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        pw.attach(pcb, [{
            'name': 'MOAT', 'clearance': 2.0,
            'group_a': frozenset({1}), 'group_b': frozenset({2}),
            'layers': frozenset({'F.Cu', 'B.Cu'}),
        }])
        obs = GridObstacleMap(len(cfg.layers))
        with pw.stamp(obs, pcb, (1,), cfg):
            pass
        loc = make_local_window(pcb, 5.0, 5.0, 4.0, 4.0)
        loc.vias.append(Via(x=35.0, y=35.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=3))
        loc._window_orig_via_len = len(loc.vias)
        loc._window_via_list_id = id(loc.vias)
        loc._window_via_ids = tuple(id(v) for v in loc.vias)
        loc.vias[0] = Via(x=5.0, y=5.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)
        cs, vs = pw._spans_for(loc, (1,), cfg)
        self.assertGreater(len(cs), 0)
        self.assertGreater(len(vs), 0)

        a1 = np.array([[-5, -10, -2, 0], [3, 5, 8, 1]], dtype=np.int32)
        a2 = np.array([[-5, -1, 4, 0], [-5, -8, -5, 0], [3, 10, 12, 1]], dtype=np.int32)
        merged = merge_vertical_spans_rs([a1, a2], 4)
        self.assertEqual(merged.tolist(), [[-5, -10, 4, 0], [3, 5, 8, 1], [3, 10, 12, 1]])


if __name__ == '__main__':
    unittest.main()

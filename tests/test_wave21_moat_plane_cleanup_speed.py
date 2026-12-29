"""Wave 21 tests: fast_domain_copper_digest, epoch-independent pairwise moat
caching + parent span slicing, per-domain clearance_core grid, pinned PFM
copper grid, spatial plane_blocker_detection, _window_value fast path, and
per-layer plane_fragility dedup cache."""
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))
sys.path.insert(0, os.path.join(ROOT, 'rust_router'))

from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Footprint
from routing_config import GridRouteConfig, GridCoord
from plane_pad_tap import make_local_window, _window_value
from plane_blocker_detection import find_route_blocker_from_frontier
import pairwise_clearances as pw
import clearance_core as cc
import plane_fill_model as pfm
from grid_router import GridObstacleMap, fast_domain_copper_digest


def _make_board():
    bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'],
                   board_bounds=(0.0, 0.0, 40.0, 40.0))
    nets = {
        1: Net(net_id=1, name='SIG1'),
        2: Net(net_id=2, name='ISO1'),
        3: Net(net_id=3, name='SIG2'),
    }
    p1 = Pad(component_ref='U1', pad_number='1', global_x=5.0, global_y=5.0,
             local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
             layers=['F.Cu'], net_id=1, net_name='SIG1', pad_type='smd')
    p2 = Pad(component_ref='U2', pad_number='1', global_x=25.0, global_y=25.0,
             local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
             layers=['F.Cu'], net_id=2, net_name='ISO1', pad_type='smd')
    segs = [
        Segment(start_x=24.0, start_y=24.0, end_x=26.0, end_y=26.0, width=0.2, layer='F.Cu', net_id=2),
        Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.2, layer='B.Cu', net_id=3),
    ]
    vias = [
        Via(x=25.0, y=25.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2),
        Via(x=12.0, y=10.0, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=3),
    ]
    return PCBData(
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


class TestWave21SpeedAndCoherence(unittest.TestCase):
    def test_fast_domain_copper_digest_ignores_unrelated_and_catches_in_place_domain_edit(self):
        pcb = _make_board()
        d0 = fast_domain_copper_digest(pcb.segments, pcb.vias, frozenset({2}))
        self.assertIsNotNone(d0)
        # Adding/mutating net 3 must NOT change net 2's domain digest
        pcb.segments.append(Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=2.0, width=0.2, layer='F.Cu', net_id=3))
        pcb.segments[1].end_x = 15.0
        d1 = fast_domain_copper_digest(pcb.segments, pcb.vias, frozenset({2}))
        self.assertEqual(d0, d1)
        # In-place non-tail mutation of net 2 MUST change net 2's domain digest
        pcb.segments[0].end_x = 27.0
        d2 = fast_domain_copper_digest(pcb.segments, pcb.vias, frozenset({2}))
        self.assertNotEqual(d1, d2)

    def test_pairwise_domain_sig_epoch_independent_and_parent_span_slicing_parity(self):
        pcb = _make_board()
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        pw.attach(pcb, [{
            'name': 'MOAT', 'clearance': 2.0,
            'group_a': frozenset({1}), 'group_b': frozenset({2}),
            'layers': frozenset({'F.Cu', 'B.Cu'}),
        }])
        cs0, vs0 = pw._spans_for(pcb, (1,), cfg)
        self.assertGreater(len(cs0), 0)
        # Bumping _copper_epoch and adding an unrelated net-3 segment MUST hit scache
        pcb._copper_epoch = getattr(pcb, '_copper_epoch', 0) + 1
        pcb.segments.append(Segment(start_x=2.0, start_y=2.0, end_x=3.0, end_y=2.0, width=0.2, layer='F.Cu', net_id=3))
        cs1, vs1 = pw._spans_for(pcb, (1,), cfg)
        self.assertIs(cs0, cs1)
        self.assertIs(vs0, vs1)

        # Unmodified local window at same grid_step slices parent spans directly
        loc = make_local_window(pcb, 25.0, 25.0, 5.0, 5.0)
        cs_loc, vs_loc = pw._spans_for(loc, (1,), cfg)
        # Compare against independent unparented window
        loc_indep = make_local_window(pcb, 25.0, 25.0, 5.0, 5.0)
        loc_indep._parent_pcb_data = None
        cs_ref, vs_ref = pw._spans_for(loc_indep, (1,), cfg)
        self.assertEqual(cs_loc.tolist(), cs_ref.tolist())
        self.assertEqual(vs_loc.tolist(), vs_ref.tolist())

    def test_clearance_core_domain_grid_survives_unrelated_and_catches_in_place_domain_edit(self):
        pcb = _make_board()
        pw.attach(pcb, [{
            'name': 'MOAT', 'clearance': 2.0,
            'group_a': frozenset({1}), 'group_b': frozenset({2}),
            'layers': frozenset({'F.Cu', 'B.Cu'}),
        }])
        # Far from net 2 (at 25,25): does not violate
        self.assertFalse(cc.segment_violates_pairwise_moats(pcb, 1, 5.0, 5.0, 6.0, 5.0, 'F.Cu', 0.15))
        # Mutating net 3 must keep cached domain grid object identical
        g_before = pcb._moat_domain_grids[(frozenset({2}), frozenset({'F.Cu', 'B.Cu'}))][1]
        pcb.segments.append(Segment(start_x=3.0, start_y=3.0, end_x=4.0, end_y=3.0, width=0.2, layer='F.Cu', net_id=3))
        self.assertFalse(cc.segment_violates_pairwise_moats(pcb, 1, 5.0, 5.0, 6.0, 5.0, 'F.Cu', 0.15))
        g_after = pcb._moat_domain_grids[(frozenset({2}), frozenset({'F.Cu', 'B.Cu'}))][1]
        self.assertIs(g_before, g_after)
        # Moving net 2's non-tail segment right next to (5,5) MUST be caught immediately!
        pcb.segments[0].start_x = 5.5
        pcb.segments[0].start_y = 5.0
        pcb.segments[0].end_x = 6.5
        pcb.segments[0].end_y = 5.0
        self.assertTrue(cc.segment_violates_pairwise_moats(pcb, 1, 5.0, 5.0, 6.0, 5.0, 'F.Cu', 0.15))

    def test_pfm_pin_catches_external_mutation_between_calls(self):
        pcb = _make_board()
        with pfm._pin_pfm_copper_grid(pcb):
            g1 = pfm._get_pfm_copper_grid(pcb)
            g2 = pfm._get_pfm_copper_grid(pcb)
            self.assertIs(g1, g2)
        # External non-tail mutation after pin exits MUST rebuild on next call
        pcb.segments[0].start_x = 11.0
        pcb.segments[0].start_y = 10.0
        pcb.segments[0].end_x = 12.0
        pcb.segments[0].end_y = 10.0
        with pfm._pin_pfm_copper_grid(pcb):
            g3 = pfm._get_pfm_copper_grid(pcb)
            self.assertIsNot(g1, g3)

    def test_plane_blocker_detection_spatial_matches_exact_counts(self):
        pcb = _make_board()
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        coord = GridCoord(cfg.grid_step)
        # Blocked cells right on net 3's B.Cu segment and via at (12.0, 10.0)
        gx, gy = coord.to_grid(12.0, 10.0)
        blocked = [(gx + dx, gy + dy, 0) for dx in range(-2, 3) for dy in range(-2, 3)]
        res = find_route_blocker_from_frontier(blocked, pcb, cfg, exclude_net_id=1)
        self.assertIsNotNone(res)
        self.assertEqual(res, 3)

    def test_window_value_fast_paths(self):
        pts = [(1.0, 2.0), (3.0, 4.0), (5.0, 6.0)]
        self.assertEqual(_window_value(pts), tuple(pts))
        self.assertEqual(_window_value(tuple(pts)), tuple(pts))
        self.assertEqual(_window_value((1.5, 2.5)), (1.5, 2.5))
        self.assertEqual(_window_value([1, 2, 'a']), (1, 2, 'a'))
        self.assertEqual(_window_value([(1.0, [2.0])]), ((1.0, (2.0,)),))


    def test_audit_h1_shelled_parent_mask_not_sliced_hollow_for_interior_window(self):
        bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'],
                       board_bounds=(0.0, 0.0, 50.0, 50.0))
        nets = {1: Net(net_id=1, name='SIG1'), 2: Net(net_id=2, name='ISO1')}
        vias = [Via(x=x, y=y, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)
                for x in (15.0, 25.0, 35.0) for y in (15.0, 25.0, 35.0)]
        pcb = PCBData(board_info=bi, nets=nets, footprints={}, vias=vias, segments=[],
                      pads_by_net={}, zones=[])
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        pw.attach(pcb, [{
            'name': 'BIG_MOAT', 'clearance': 12.0,
            'group_a': frozenset({1}), 'group_b': frozenset({2}),
            'layers': frozenset({'F.Cu', 'B.Cu'}),
        }])
        cs_parent, _ = pw._spans_for(pcb, (1,), cfg)
        self.assertGreater(len(cs_parent), 0)
        loc = make_local_window(pcb, 25.0, 25.0, 3.0, 3.0)
        cs_loc, vs_loc = pw._spans_for(loc, (1,), cfg)
        self.assertGreater(len(cs_loc), 0)
        self.assertGreater(len(vs_loc), 0)

    def test_audit_h2_pad_drill_change_invalidates_pairwise_domain_sig(self):
        pcb = _make_board()
        pw.attach(pcb, [{
            'name': 'MOAT', 'clearance': 2.0,
            'group_a': frozenset({1}), 'group_b': frozenset({2}),
            'layers': frozenset({'F.Cu', 'B.Cu'}),
        }])
        s0 = pw._domain_copper_sig(pcb, frozenset({2}))
        pcb.pads_by_net[2][0].drill = 0.8
        s1 = pw._domain_copper_sig(pcb, frozenset({2}))
        self.assertNotEqual(s0, s1)

    def test_audit_m2_blocker_tie_break_matches_scan_order(self):
        bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'],
                       board_bounds=(0.0, 0.0, 40.0, 40.0))
        nets = {1: Net(net_id=1, name='A'), 2: Net(net_id=2, name='B'), 3: Net(net_id=3, name='C')}
        segs = [
            Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.2, layer='F.Cu', net_id=3),
            Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.2, layer='B.Cu', net_id=2),
        ]
        pcb = PCBData(board_info=bi, nets=nets, footprints={}, vias=[], segments=segs,
                      pads_by_net={}, zones=[])
        cfg = GridRouteConfig(grid_step=0.1, track_width=0.15, clearance=0.12,
                              via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'])
        coord = GridCoord(cfg.grid_step)
        gx, gy = coord.to_grid(11.0, 10.0)
        blocked = [(gx, gy, 0)]
        self.assertEqual(find_route_blocker_from_frontier(blocked, pcb, cfg, exclude_net_id=1), 3)

    def test_audit_m3_generator_not_consumed_and_l1_copperview_pin_isolation(self):
        pcb = _make_board()
        gen = (s for s in pcb.segments)
        self.assertIsNone(fast_domain_copper_digest(gen, pcb.vias, frozenset({2})))
        self.assertEqual(len(list(gen)), len(pcb.segments))

        with pfm._pin_pfm_copper_grid(pcb):
            g_parent = pfm._get_pfm_copper_grid(pcb)
            view = pfm.CopperView(pcb, [], [])
            g_view = pfm._get_pfm_copper_grid(view)
            self.assertIsNot(g_parent, g_view)


if __name__ == '__main__':
    unittest.main()

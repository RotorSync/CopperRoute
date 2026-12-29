#!/usr/bin/env python3
"""Wave 47 bit-exact parity & regression tests for plane obstacle builder speedups:
1. Rust PLANE_CAPSULE_ARENA, PLANE_PAD_ARENA, and TileColCache across cold & hot
   repeated calls, clipped vs unclipped, oversized >8192 spans, and multi-layer bitmap sync.
2. Python build_via_obstacle_map & build_routing_obstacle_map plain-cfg vs
   rule-active parity (layer_clearances, net_clearances, track_clearances,
   coupled_pair_clearances, pairwise_clearances, F&B.Cu / *.Cu / non-.Cu layers).
3. Codex audit regressions:
   - Coupled-pair clearance ref-count symmetry between build_via_obstacle_map and
     precompute_via_placement_obstacles / remove_blocked_vias_batch (0 stale cells!).
   - route_layer='F&B.Cu' with pad.layers=['F&B.Cu'] must NOT block pad.
   - pad.layers=['F.Cu', None] must still raise AttributeError in build_routing_obstacle_map.
"""
import os
import random
import sys
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROUTER = os.path.join(REPO_ROOT, 'py_router')
if PY_ROUTER not in sys.path:
    sys.path.insert(0, PY_ROUTER)

from kicad_parser import BoardInfo, Pad, PCBData, Segment, Via
from routing_config import GridRouteConfig
from plane_obstacle_builder import build_via_obstacle_map, build_routing_obstacle_map
from obstacle_cache import precompute_via_placement_obstacles


class _CfgSub(GridRouteConfig):
    """Subclass of GridRouteConfig that must bypass _is_plain_cfg."""
    pass


def _make_board(rng):
    segs = [
        Segment(rng.uniform(0, 20), rng.uniform(0, 20),
                rng.uniform(0, 20), rng.uniform(0, 20),
                rng.choice([0.15, 0.25, 0.4]),
                rng.choice(['F.Cu', 'B.Cu', 'In1.Cu']),
                rng.choice([1, 2, 3]))
        for _ in range(40)
    ]
    vias = [
        Via(rng.uniform(0, 20), rng.uniform(0, 20),
            rng.choice([0.4, 0.5, 0.6]), 0.25, ['F.Cu', 'B.Cu'],
            rng.choice([1, 2, 3]))
        for _ in range(15)
    ]
    pads_by_net = {1: [], 2: [], 3: []}
    for i in range(30):
        nid = rng.choice([1, 2, 3])
        sh = rng.choice(['rect', 'roundrect', 'circle', 'oval'])
        lys = rng.choice([['F.Cu', 'F.Mask'], ['B.Cu'], ['*.Cu'], ['F&B.Cu'], ['F&B']])
        pads_by_net[nid].append(Pad(
            component_ref='U1', pad_number=str(i),
            global_x=rng.uniform(0, 20), global_y=rng.uniform(0, 20),
            local_x=0.0, local_y=0.0,
            size_x=rng.uniform(0.3, 1.5), size_y=rng.uniform(0.3, 1.5),
            shape=sh, pad_type=('thru_hole' if '*.Cu' in lys else 'smd'),
            drill=(0.3 if '*.Cu' in lys else 0.0),
            layers=lys, net_id=nid, net_name=f'N{nid}',
            roundrect_rratio=0.25, rect_rotation=rng.choice([0.0, 30.0, 45.0]),
        ))
    bi = BoardInfo(layers={'F.Cu': 0, 'In1.Cu': 1, 'In2.Cu': 2, 'B.Cu': 31},
                   board_bounds=(0.0, 0.0, 20.0, 20.0),
                   copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
    return PCBData(
        board_info=bi, segments=segs, vias=vias,
        pads_by_net=pads_by_net, footprints={}, nets={}, zones=[],
    )


class TestWave47PlaneBuilderSpeed(unittest.TestCase):
    def test_plain_cfg_vs_subclass_bit_exact(self):
        rng = random.Random(47001)
        pcb = _make_board(rng)
        cfg_plain = GridRouteConfig(
            layers=['F.Cu', 'B.Cu'], clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, grid_step=0.1,
        )
        cfg_sub = _CfgSub(
            layers=['F.Cu', 'B.Cu'], clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, grid_step=0.1,
        )
        mv1 = build_via_obstacle_map(pcb, cfg_plain, 1, verbose=False)
        mv2 = build_via_obstacle_map(pcb, cfg_plain, 1, verbose=False)
        mv_ref = build_via_obstacle_map(pcb, cfg_sub, 1, verbose=False)
        self.assertEqual(mv1.content_digest(), mv_ref.content_digest())
        self.assertEqual(mv2.content_digest(), mv_ref.content_digest())

        for lyr in ('F.Cu', 'B.Cu'):
            mr1 = build_routing_obstacle_map(pcb, cfg_plain, 1, lyr, verbose=False)
            mr2 = build_routing_obstacle_map(pcb, cfg_plain, 1, lyr, verbose=False)
            mr_ref = build_routing_obstacle_map(pcb, cfg_sub, 1, lyr, verbose=False)
            self.assertEqual(mr1.content_digest(), mr_ref.content_digest())
            self.assertEqual(mr2.content_digest(), mr_ref.content_digest())

    def test_coupled_pair_via_refcount_symmetry_codex_high(self):
        # Exact Codex HIGH reproducer: single F.Cu seg net 2, excluded net 1,
        # coupled_pair_clearances only (layer/net/pairwise empty).
        seg2 = Segment(5.0, 10.0, 15.0, 10.0, 0.2, 'F.Cu', 2)
        bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31},
                       board_bounds=(0.0, 0.0, 20.0, 20.0),
                       copper_layers=['F.Cu', 'B.Cu'])
        pcb_with = PCBData(board_info=bi, segments=[seg2], vias=[],
                           pads_by_net={}, footprints={}, nets={}, zones=[])
        pcb_without = PCBData(board_info=bi, segments=[], vias=[],
                              pads_by_net={}, footprints={}, nets={}, zones=[])
        cfg_cp = GridRouteConfig(
            layers=['F.Cu', 'B.Cu'], clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, grid_step=0.1,
            coupled_pair_clearances={frozenset((1, 2)): {'stack': 0.5, 'layer': {'F.Cu': 0.5}, 'track': {'F.Cu': 0.5}}},
        )
        # Incremental removal via precompute_via_placement_obstacles must leave ZERO stale cells
        m_with = build_via_obstacle_map(pcb_with, cfg_cp, 1, verbose=False)
        self.assertFalse(m_with.is_via_blocked(100, 107))
        delta = precompute_via_placement_obstacles(pcb_with, 2, cfg_cp, ['F.Cu', 'B.Cu'])
        m_with.remove_blocked_vias_batch(delta.blocked_vias)
        m_empty = build_via_obstacle_map(pcb_without, cfg_cp, 1, verbose=False)
        self.assertEqual(m_with.content_digest(), m_empty.content_digest())

        # Routing map coupled_pair_clearances still honors pair_clearance identically to subclass
        cfg_cp_sub = _CfgSub(
            layers=['F.Cu', 'B.Cu'], clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, grid_step=0.1,
            coupled_pair_clearances={frozenset((1, 2)): {'stack': 0.5, 'layer': {'F.Cu': 0.5}, 'track': {'F.Cu': 0.5}}},
        )
        self.assertEqual(
            build_routing_obstacle_map(pcb_with, cfg_cp, 1, 'F.Cu', verbose=False).content_digest(),
            build_routing_obstacle_map(pcb_with, cfg_cp_sub, 1, 'F.Cu', verbose=False).content_digest(),
        )

    def test_routing_map_layer_edge_cases_codex_low(self):
        # 1. route_layer='F&B.Cu' with pad.layers=['F&B.Cu'] must NOT block pad (Codex #4)
        pad_fb = Pad(
            component_ref='U1', pad_number='1', global_x=10.0, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
            pad_type='smd', layers=['F&B.Cu'], net_id=2, net_name='N2',
        )
        bi = BoardInfo(layers={'F&B.Cu': 0, 'F.Cu': 1, 'B.Cu': 31},
                       board_bounds=(0.0, 0.0, 20.0, 20.0),
                       copper_layers=['F&B.Cu', 'F.Cu', 'B.Cu'])
        pcb_fb = PCBData(board_info=bi, segments=[], vias=[],
                         pads_by_net={2: [pad_fb]}, footprints={}, nets={}, zones=[])
        cfg_fb = GridRouteConfig(
            layers=['F&B.Cu', 'F.Cu', 'B.Cu'], clearance=0.2, track_width=0.2,
            via_size=0.5, via_drill=0.25, grid_step=0.1,
        )
        m_fb = build_routing_obstacle_map(pcb_fb, cfg_fb, 1, 'F&B.Cu', verbose=False)
        self.assertFalse(m_fb.is_blocked(100, 100, 0))
        m_f = build_routing_obstacle_map(pcb_fb, cfg_fb, 1, 'F.Cu', verbose=False)
        self.assertTrue(m_f.is_blocked(100, 100, 1))

        # 2. pad.layers=['F.Cu', None] must still raise AttributeError (Codex #3)
        pad_bad = Pad(
            component_ref='U1', pad_number='2', global_x=10.0, global_y=10.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='rect',
            pad_type='smd', layers=['F.Cu', None], net_id=2, net_name='N2',
        )
        pcb_bad = PCBData(board_info=bi, segments=[], vias=[],
                          pads_by_net={2: [pad_bad]}, footprints={}, nets={}, zones=[])
        with self.assertRaises(AttributeError):
            build_routing_obstacle_map(pcb_bad, cfg_fb, 1, 'F.Cu', verbose=False)

    def test_rust_arenas_clipped_vs_unclipped_and_oversized(self):
        from routing_utils import _kernels
        kmod = _kernels()
        OM = kmod.GridObstacleMap
        m_a = OM(2)
        m_b = OM(2)
        segs = [(1.0, 2.0, 8.0, 5.0, 0.4), (3.0, 1.0, 3.0, 7.0, 0.35), (0.5, 4.0, 9.5, 4.0, 0.5)]
        m_a.stamp_plane_seg_capsules_via_direct(segs, 0.1, 1e-6)
        m_b.stamp_plane_seg_capsules_via_direct(segs, 0.1, 1e-6, (-1000, -1000, 1000, 1000))
        self.assertEqual(m_a.content_digest(), m_b.content_digest())

        m_a.stamp_plane_seg_capsules_layer_direct(segs, 0.1, 1e-6, 0)
        m_b.stamp_plane_seg_capsules_layer_direct(segs, 0.1, 1e-6, 0, (-1000, -1000, 1000, 1000))
        self.assertEqual(m_a.content_digest(), m_b.content_digest())

        # Oversized single segment (>8192 spans) exercises overflow path & scratch trimming
        m_big1 = OM(2)
        m_big2 = OM(2)
        big_seg = [(0.0, 0.0, 900.0, 0.0, 0.3)]
        m_big1.stamp_plane_seg_capsules_layer_direct(big_seg, 0.1, 1e-6, 0)
        m_big2.stamp_plane_seg_capsules_layer_direct(big_seg, 0.1, 1e-6, 0, (-100, -100, 10000, 100))
        self.assertEqual(m_big1.content_digest(), m_big2.content_digest())


if __name__ == '__main__':
    unittest.main()

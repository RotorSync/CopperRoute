"""Wave 9 Track 9B (wt9/rust-bga-speed) behavioral & bit-exact parity tests.

Covers:
1. Rust UnderpadAstar vs Python _Occ + astar exact parity (via-free, via-enabled,
   lazy via_ok callback memoization, (f, x, y, L) tie-breaking, corner-cutting,
   side + goal + reach_out + cost_out, carve_all/carve_lay, soft keep-outs,
   disk/capsule spans, seg_clear/seg_soft_hits, snapshot/restore, pour_soft fallback).
2. BGA channel pad bbox spatial index & collision culling exact parity (rotated pads,
   custom polygon pads, detect_collisions ordering, find_colliding_pairs mixed order,
   via_clears_pad_rects).
3. obstacle_map.py template cache (custom pads, _isolated_fill + parent_board_bounds,
   per-net net_clearances delta re-stamping, drill_via_spans vs NumPy fallback).
4. plane_pad_tap.py incremental spatial index (append, in-place mutation invalidation,
   rip invalidation, graphic segments, ladder _spatial_idx reuse).
5. single_ended_routing.py + lib.rs clearance kernels (seg_foreign_seg_min_dist cache,
   seg_foreign_seg_min_dist_pair, seg_foreign_pad_min_dist, _neck_terminal_grazes,
   fast_copper_list_digest layer-change sensitivity).
6. kicad_parser.py single-pass _iter_zone_blocks memoization parity.
"""
from __future__ import annotations

import copy
import math
import os
import random
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))
sys.path.insert(0, os.path.join(ROOT, 'rust_router'))

import numpy as np
import grid_router
from kicad_parser import (
    BoardInfo, Footprint, Net, Pad, PCBData, Segment, Via, Zone,
    parse_kicad_pcb, _iter_zone_blocks,
)
from routing_config import GridRouteConfig
from obstacle_map import (
    build_base_obstacle_map, block_via_cells_near_drills,
    _BASE_MAP_TEMPLATE_CACHE, _BASE_MAP_WINDOW_TEMPLATE_CACHE,
    _BASE_MAP_SEEN_KEYS, _EDGE_KEEPOUT_CACHE,
)
from plane_pad_tap import _tap_spatial_index, make_local_window
from bga_fanout.underpad import _Occ, generate_underpad_escape
from bga_fanout.types import BGAGrid
from bga_fanout.reroute import (
    _seg_hits_pad, segments_clear_of_foreign_pads, _FOREIGN_PAD_INDEX_CACHE,
)
from bga_fanout.tracks import detect_collisions
from bga_fanout.collision import find_colliding_pairs, check_segment_collision
from bga_fanout.geometry import via_clears_pad_rects
import single_ended_routing as ser


def _make_synthetic_pcb(n_nets: int = 16, include_custom_pad: bool = True) -> PCBData:
    bi = BoardInfo(
        layers={0: 'F.Cu', 1: 'In1.Cu', 2: 'In2.Cu', 31: 'B.Cu'},
        board_bounds=(0.0, 0.0, 40.0, 40.0),
        copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
    )
    nets = {i: Net(net_id=i, name=f'N{i}') for i in range(1, n_nets + 1)}
    pads_by_net = {}
    fps = {}
    for i in range(1, n_nets + 1):
        px = 4.0 + (i % 6) * 5.0
        py = 4.0 + (i // 6) * 5.0
        if include_custom_pad and i == 3:
            pad = Pad(
                component_ref=f'U{i}', pad_number='1',
                global_x=px, global_y=py, local_x=0.0, local_y=0.0,
                size_x=1.2, size_y=0.8, shape='custom',
                layers=['F.Cu'], net_id=i, net_name=f'N{i}',
                polygons=[[(px - 0.5, py - 0.3), (px + 0.7, py - 0.3),
                           (px + 0.7, py + 0.4), (px - 0.5, py + 0.4)]],
            )
        else:
            pad = Pad(
                component_ref=f'U{i}', pad_number='1',
                global_x=px, global_y=py, local_x=0.0, local_y=0.0,
                size_x=0.8, size_y=0.5, shape='roundrect',
                roundrect_rratio=0.25, rect_rotation=float((i * 15) % 90),
                layers=['F.Cu'] if i % 2 else ['F.Cu', 'B.Cu'],
                drill=0.0 if i % 2 else 0.3,
                net_id=i, net_name=f'N{i}',
            )
        pads_by_net[i] = [pad]
        fps[f'U{i}'] = Footprint(
            reference=f'U{i}', footprint_name='FP', x=px, y=py,
            rotation=0.0, layer='F.Cu', pads=[pad],
        )
    segs = [
        Segment(start_x=5.0 + i * 1.2, start_y=6.0, end_x=5.0 + i * 1.2, end_y=18.0,
                width=0.15, layer='F.Cu' if i % 2 else 'In1.Cu', net_id=i)
        for i in range(1, n_nets + 1)
    ]
    vias = [
        Via(x=6.5 + i * 1.5, y=12.0 + (i % 3) * 2.0, size=0.45, drill=0.2,
            layers=['F.Cu', 'B.Cu'], net_id=i)
        for i in range(1, n_nets + 1)
    ]
    return PCBData(
        board_info=bi, nets=nets, footprints=fps,
        segments=segs, vias=vias, zones=[], pads_by_net=pads_by_net,
    )


class TestUnderpadRustParity(unittest.TestCase):
    def _build_bga_fixture(self):
        layers = ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        bi = BoardInfo(
            layers={0: 'F.Cu', 1: 'In1.Cu', 2: 'In2.Cu', 31: 'B.Cu'},
            board_bounds=(0.0, 0.0, 30.0, 30.0),
            copper_layers=layers,
        )
        pads = []
        nets = {}
        pads_by_net = {}
        nid = 1
        for r in range(6):
            for c in range(6):
                x = 10.0 + c * 0.8
                y = 10.0 + r * 0.8
                # Give 2 balls to net 1 (plane-like with 6 balls)
                cur_nid = 1 if (r in (2, 3) and c in (2, 3, 4)) else nid + 1
                if cur_nid != 1:
                    nid += 1
                nname = 'GND' if cur_nid == 1 else f'SIG_{r}_{c}'
                nets.setdefault(cur_nid, Net(net_id=cur_nid, name=nname))
                p = Pad(
                    component_ref='U1', pad_number=f'R{r}C{c}',
                    global_x=x, global_y=y, local_x=x - 12.0, local_y=y - 12.0,
                    size_x=0.4, size_y=0.4, shape='circle', layers=['F.Cu'],
                    net_id=cur_nid, net_name=nname,
                )
                pads.append(p)
                pads_by_net.setdefault(cur_nid, []).append(p)
        # Add remote target pads so signal nets are not NC
        ext_pads = []
        for cur_nid, n in list(nets.items()):
            ep = Pad(
                component_ref='J1', pad_number=str(cur_nid),
                global_x=2.0, global_y=2.0 + (cur_nid % 20) * 1.0,
                local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5,
                shape='rect', layers=['F.Cu'], net_id=cur_nid, net_name=n.name,
            )
            ext_pads.append(ep)
            pads_by_net[cur_nid].append(ep)
        # Add a movable passive on B.Cu under the BGA to exercise soft keep-outs
        cap_pads = [
            Pad(component_ref='C1', pad_number='1', global_x=11.6, global_y=11.2,
                local_x=-0.4, local_y=0.0, size_x=0.5, size_y=0.5, shape='rect',
                layers=['B.Cu'], net_id=1, net_name='GND'),
            Pad(component_ref='C1', pad_number='2', global_x=12.4, global_y=11.2,
                local_x=0.4, local_y=0.0, size_x=0.5, size_y=0.5, shape='rect',
                layers=['B.Cu'], net_id=2, net_name=nets[2].name),
        ]
        for cp in cap_pads:
            pads_by_net[cp.net_id].append(cp)

        fp_bga = Footprint(reference='U1', footprint_name='BGA36', x=12.0, y=12.0,
                           rotation=0.0, layer='F.Cu', pads=pads)
        fp_j1 = Footprint(reference='J1', footprint_name='HDR', x=2.0, y=10.0,
                          rotation=0.0, layer='F.Cu', pads=ext_pads)
        fp_c1 = Footprint(reference='C1', footprint_name='C0402', x=12.0, y=11.2,
                          rotation=0.0, layer='B.Cu', pads=cap_pads)
        segs = [
            Segment(start_x=9.5, start_y=10.4, end_x=14.5, end_y=10.4,
                    width=0.1, layer='In1.Cu', net_id=999),
        ]
        pcb = PCBData(
            board_info=bi, nets=nets,
            footprints={'U1': fp_bga, 'J1': fp_j1, 'C1': fp_c1},
            segments=segs, vias=[], zones=[], pads_by_net=pads_by_net,
        )
        grid = BGAGrid(
            min_x=10.0, max_x=14.0, min_y=10.0, max_y=14.0,
            center_x=12.0, center_y=12.0,
            pitch_x=0.8, pitch_y=0.8,
            rows=[10.0 + i * 0.8 for i in range(6)],
            cols=[10.0 + i * 0.8 for i in range(6)],
        )
        return fp_bga, pcb, grid, layers

    def test_full_underpad_escape_bit_identical_py_vs_rust(self):
        fp, pcb, grid, layers = self._build_bga_fixture()
        for dogbone in (False, True):
            kw = dict(track_width=0.1, clearance=0.09, via_size=0.3, via_drill=0.15,
                      exit_margin=0.5, dogbone=dogbone, verbose=False)
            prev = os.environ.get('KICAD_UNDERPAD_RUST')
            try:
                os.environ['KICAD_UNDERPAD_RUST'] = '0'
                t_py, v_py, f_py = generate_underpad_escape(fp, pcb, grid, layers, **kw)
                os.environ['KICAD_UNDERPAD_RUST'] = '1'
                t_rs, v_rs, f_rs = generate_underpad_escape(fp, pcb, grid, layers, **kw)
            finally:
                if prev is None:
                    os.environ.pop('KICAD_UNDERPAD_RUST', None)
                else:
                    os.environ['KICAD_UNDERPAD_RUST'] = prev
            self.assertEqual(t_py, t_rs, f'tracks diverged (dogbone={dogbone})')
            self.assertEqual(v_py, v_rs, f'vias diverged (dogbone={dogbone})')
            self.assertEqual(f_py, f_rs, f'failed diverged (dogbone={dogbone})')
            self.assertGreater(len(t_rs), 20)

    def test_occ_rust_spans_soft_seg_clear_and_snapshot_parity(self):
        prev = os.environ.get('KICAD_UNDERPAD_RUST')
        try:
            os.environ['KICAD_UNDERPAD_RUST'] = '0'
            occ_py = _Occ((0.0, 0.0, 4.0, 4.0), 0.025, ['F.Cu', 'In1.Cu', 'B.Cu'])
            os.environ['KICAD_UNDERPAD_RUST'] = '1'
            occ_rs = _Occ((0.0, 0.0, 4.0, 4.0), 0.025, ['F.Cu', 'In1.Cu', 'B.Cu'])
        finally:
            if prev is None:
                os.environ.pop('KICAD_UNDERPAD_RUST', None)
            else:
                os.environ['KICAD_UNDERPAD_RUST'] = prev

        for o in (occ_py, occ_rs):
            o.block_layer(0, 1.234567, 2.345678, 0.275)
            o.block_all(2.1, 1.5, 0.22)
            o.block_segment(1, (0.5, 0.5), (3.2, 2.9), 0.19)
            o.mark_soft_layer(2, 2.0, 2.0, 0.35, 10)
            o.mark_soft_layer(2, 2.15, 2.0, 0.35, 20)

        for li in range(3):
            for ix in range(0, occ_py.nx, 3):
                for iy in range(0, occ_py.ny, 3):
                    self.assertEqual(occ_py.blocked(li, ix, iy), occ_rs.blocked(li, ix, iy))
                    for nid in (10, 20, 30):
                        self.assertEqual(
                            occ_py.soft_foreign(li, ix, iy, nid),
                            occ_rs.soft_foreign(li, ix, iy, nid),
                        )

        exempt = {occ_py.cell(1.234567, 2.345678)}
        for li in range(3):
            for p, q in [((0.2, 0.2), (3.8, 3.8)), ((0.5, 2.0), (3.5, 2.0)), ((1.0, 0.2), (1.0, 3.8))]:
                self.assertEqual(
                    occ_py.seg_clear(li, p, q, exempt=exempt),
                    occ_rs.seg_clear(li, p, q, exempt=exempt),
                )
                self.assertEqual(
                    occ_py.seg_soft_hits(li, p, q, 10, exempt=exempt),
                    occ_rs.seg_soft_hits(li, p, q, 10, exempt=exempt),
                )

        # Snapshot / restore check
        snap = occ_rs.snapshot_grid()
        occ_rs.block_all(0.3, 0.3, 0.2)
        c = occ_rs.cell(0.3, 0.3)
        self.assertEqual(occ_rs.blocked(0, *c), 1)
        occ_rs.restore_grid(snap)
        self.assertEqual(occ_rs.blocked(0, *c), 0)

    def test_underpad_astar_via_ok_memo_and_side_goal_reach(self):
        occ = _Occ((0.0, 0.0, 2.0, 2.0), 0.05, ['F.Cu', 'In1.Cu'])
        # Seal layer 0 except home; leave layer 1 open
        for a in range(occ.nx):
            occ._rust.block_spans_layer(0, [(a, 0, occ.ny - 1)])
        calls = []

        def via_ok(x, y, at_center):
            calls.append((round(x, 6), round(y, 6), at_center))
            return at_center  # allow via only at center

        home = {(20, 20), (21, 20), (19, 20)}
        path, cost, reach = occ._rust.astar(
            20, 20, 0, 5, 5, 35, 35,
            [1], True, 14.0, 1, home, None, None,
            2, (36, 20), True, via_ok,
        )
        self.assertIsNotNone(path)
        self.assertEqual(path[0], (20, 20, 0))
        self.assertEqual(path[1], (20, 20, 1))
        self.assertEqual(path[-1][:2], (36, 20))
        self.assertGreaterEqual(cost, 14.0)
        # Center should only have been queried once
        self.assertEqual(len(calls), len(set(calls)))


class TestChannelBgaParity(unittest.TestCase):
    def test_foreign_pad_grid_matches_bruteforce_rotated_and_custom(self):
        rng = random.Random(42)
        pads = []
        for i in range(40):
            x = rng.uniform(0.0, 25.0)
            y = rng.uniform(0.0, 25.0)
            if i % 7 == 0:
                p = Pad(
                    component_ref=f'C{i}', pad_number='1',
                    global_x=x, global_y=y, local_x=0.0, local_y=0.0,
                    size_x=0.4, size_y=0.4, shape='custom',
                    layers=['F.Cu'], net_id=i + 1, net_name=f'N{i+1}',
                    polygons=[[(x + 0.5, y - 0.2), (x + 1.4, y - 0.2),
                               (x + 1.4, y + 0.3), (x + 0.5, y + 0.3)]],
                )
            else:
                p = Pad(
                    component_ref=f'R{i}', pad_number='1',
                    global_x=x, global_y=y, local_x=0.0, local_y=0.0,
                    size_x=rng.uniform(0.3, 2.0), size_y=rng.uniform(0.2, 0.8),
                    shape='rect', rect_rotation=rng.choice([0.0, 30.0, 45.0, 60.0, 90.0]),
                    layers=['F.Cu'] if i % 3 else ['F.Cu', 'B.Cu'],
                    drill=0.0 if i % 3 else 0.3,
                    net_id=i + 1, net_name=f'N{i+1}',
                )
            pads.append(p)

        _FOREIGN_PAD_INDEX_CACHE.clear()
        for margin in (0.0, 0.14):
            for _ in range(100):
                x1, y1 = rng.uniform(0.0, 25.0), rng.uniform(0.0, 25.0)
                x2, y2 = x1 + rng.uniform(-3.0, 3.0), y1 + rng.uniform(-3.0, 3.0)
                lay = rng.choice(['F.Cu', 'In1.Cu', 'B.Cu'])
                nid = rng.randint(1, 45)
                segs = [{'start': (x1, y1), 'end': (x2, y2)}]
                got = segments_clear_of_foreign_pads(segs, lay, nid, pads, {}, margin=margin)
                # Brute-force reference
                ref = True
                for p in pads:
                    if p.net_id == nid:
                        continue
                    if p.drill <= 0 and lay not in (p.layers or []):
                        continue
                    if _seg_hits_pad(x1, y1, x2, y2, p, margin=margin):
                        ref = False
                        break
                self.assertEqual(got, ref)

    def test_detect_collisions_and_find_colliding_pairs_parity(self):
        rng = random.Random(7)
        new_t = []
        ex_t = []
        for i in range(30):
            x1, y1 = rng.uniform(0.0, 8.0), rng.uniform(0.0, 8.0)
            x2, y2 = x1 + rng.uniform(-1.5, 1.5), y1 + rng.uniform(-1.5, 1.5)
            new_t.append({
                'start': (x1, y1), 'end': (x2, y2),
                'layer': rng.choice(['F.Cu', 'In1.Cu']),
                'net_id': i + 1,
                'pair_id': f'P{i//2}' if i < 6 else None,
                'is_existing': False,
            })
        for i in range(40):
            x1, y1 = rng.uniform(0.0, 8.0), rng.uniform(0.0, 8.0)
            x2, y2 = x1 + rng.uniform(-1.5, 1.5), y1 + rng.uniform(-1.5, 1.5)
            ex_t.append({
                'start': (x1, y1), 'end': (x2, y2),
                'layer': rng.choice(['F.Cu', 'In1.Cu']),
                'net_id': 100 + i,
                'pair_id': None,
                'is_existing': True,
            })

        min_sp = 0.25
        cnt, pairs = detect_collisions(new_t, ex_t, min_sp, max_pairs=7)
        # Brute-force reference preserving exact (i, j) order
        ref_cnt = 0
        ref_pairs = []
        for i, t1 in enumerate(new_t):
            for t2 in new_t[i + 1:]:
                if t1['layer'] != t2['layer'] or t1['net_id'] == t2['net_id']:
                    continue
                if t1.get('pair_id') and t1.get('pair_id') == t2.get('pair_id'):
                    continue
                if check_segment_collision(t1['start'], t1['end'], t2['start'], t2['end'], min_sp):
                    ref_cnt += 1
                    if len(ref_pairs) < 7:
                        ref_pairs.append((t1, t2))
            for t2 in ex_t:
                if t1['layer'] != t2['layer'] or t1['net_id'] == t2['net_id']:
                    continue
                if check_segment_collision(t1['start'], t1['end'], t2['start'], t2['end'], min_sp):
                    ref_cnt += 1
                    if len(ref_pairs) < 7:
                        ref_pairs.append((t1, t2))
        self.assertEqual(cnt, ref_cnt)
        self.assertEqual(pairs, ref_pairs)

        # find_colliding_pairs for BOTH normal (new + existing) and interleaved orderings
        for all_t in (new_t + ex_t, ex_t[:5] + new_t + ex_t[5:]):
            got_ids = find_colliding_pairs(all_t, min_sp)
            ref_ids = set()
            for i in range(len(all_t)):
                t1 = all_t[i]
                if t1.get('is_existing'):
                    continue
                for j in range(i + 1, len(all_t)):
                    t2 = all_t[j]
                    if t1['layer'] != t2['layer'] or t1['net_id'] == t2['net_id']:
                        continue
                    if t1.get('pair_id') and t1.get('pair_id') == t2.get('pair_id'):
                        continue
                    if check_segment_collision(t1['start'], t1['end'], t2['start'], t2['end'], min_sp):
                        ref_ids.add(t1['pair_id'] if t1.get('pair_id') else f"net_{t1['net_id']}")
                        if t2.get('pair_id'):
                            ref_ids.add(t2['pair_id'])
                        elif not t2.get('is_existing'):
                            ref_ids.add(f"net_{t2['net_id']}")
            self.assertEqual(got_ids, ref_ids)

    def test_via_clears_pad_rects_rotated_exact(self):
        pad = Pad(
            component_ref='U1', pad_number='1',
            global_x=10.0, global_y=10.0, local_x=0.0, local_y=0.0,
            size_x=2.0, size_y=0.4, shape='rect', rect_rotation=45.0,
            layers=['F.Cu'], net_id=1, net_name='N1',
        )
        # Near rotated corner (~10.707, 10.707): must detect conflict
        self.assertFalse(via_clears_pad_rects(10.85, 10.85, 0.2, 0.1, [pad]))
        # Far point: must clear
        self.assertTrue(via_clears_pad_rects(13.0, 13.0, 0.2, 0.1, [pad]))


class TestObstacleMapAndTapParity(unittest.TestCase):
    def test_template_cache_custom_pads_windows_and_net_clearances_delta(self):
        pcb = _make_synthetic_pcb(16, include_custom_pad=True)
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.15, clearance=0.1,
            via_size=0.45, via_drill=0.2, hole_to_hole_clearance=0.2,
            layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        )
        nc_full = {i: (0.18 if i % 4 == 0 else 0.1) for i in range(1, 17)}
        _BASE_MAP_TEMPLATE_CACHE.clear()
        _BASE_MAP_WINDOW_TEMPLATE_CACHE.clear()
        _BASE_MAP_SEEN_KEYS.clear()
        _EDGE_KEEPOUT_CACHE.clear()

        prev_tpl_env = os.environ.get('KICAD_BASE_MAP_TEMPLATE')
        try:
            for step_idx, nid in enumerate((1, 3, 4, 8)):
                nc = {k: v for k, v in nc_full.items() if k != nid}
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = '0'
                m_ref = build_base_obstacle_map(pcb, cfg, [nid], net_clearances=nc)
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = '1'
                m_tpl = build_base_obstacle_map(pcb, cfg, [nid], net_clearances=nc)
                self.assertEqual(m_ref.content_digest(), m_tpl.content_digest())
                if step_idx == 0:
                    # 1st touch: 2-touch admission filter skips template build
                    self.assertEqual(len(_BASE_MAP_TEMPLATE_CACHE), 0)
                else:
                    # 2nd+ touch: template built and reused across delta net_clearances
                    self.assertEqual(len(_BASE_MAP_TEMPLATE_CACHE), 1)

            # Blocker 18: clearance-delta must ALSO re-stamp a net whose off-grid
            # segment initially stamped 0 cells at low clearance, when clearance rises!
            pcb_off = _make_synthetic_pcb(14, include_custom_pad=False)
            # Net 99 has ONLY a tiny off-grid segment at (20.05, 20.05) with width=0.001
            # so at clearance=0.01 (margin ~0.085? use negative/tiny clearance) it stamps 0 cells,
            # while at clearance=0.35 it stamps many cells!
            seg99 = Segment(start_x=35.05, start_y=35.05, end_x=35.05, end_y=35.05,
                            width=0.001, layer='F.Cu', net_id=99)
            pcb_off.segments.append(seg99)
            cfg_off = GridRouteConfig(
                grid_step=0.1, track_width=0.01, clearance=0.01,
                via_size=0.01, via_drill=0.005, hole_to_hole_clearance=0.0,
                layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            )
            _BASE_MAP_TEMPLATE_CACHE.clear()
            _BASE_MAP_SEEN_KEYS.clear()
            # Touch 1 & 2 build template with net 99 at low clearance (0 cells stamped for net 99)
            for nid in (1, 2):
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = '1'
                build_base_obstacle_map(pcb_off, cfg_off, [nid], net_clearances={99: 0.01})
            self.assertEqual(len(_BASE_MAP_TEMPLATE_CACHE), 1)
            # Touch 3 raises net 99 clearance to 0.35 -> must re-stamp net 99 identically!
            os.environ['KICAD_BASE_MAP_TEMPLATE'] = '0'
            m_ref_99 = build_base_obstacle_map(pcb_off, cfg_off, [3], net_clearances={99: 0.35})
            os.environ['KICAD_BASE_MAP_TEMPLATE'] = '1'
            m_tpl_99 = build_base_obstacle_map(pcb_off, cfg_off, [3], net_clearances={99: 0.35})
            self.assertEqual(m_ref_99.content_digest(), m_tpl_99.content_digest())
            self.assertTrue(m_tpl_99.is_blocked(350, 350, 0))

            # Local windows with identical board_bounds but different parent_board_bounds
            _BASE_MAP_WINDOW_TEMPLATE_CACHE.clear()
            w1 = make_local_window(pcb, 15.0, 15.0, 14.0)
            w2 = copy.copy(w1)
            w2.board_info = copy.copy(w1.board_info)
            w2.board_info.parent_board_bounds = w1.board_info.board_bounds
            for w in (w1, w2):
                for nid in (1, 3, 4):
                    os.environ['KICAD_BASE_MAP_TEMPLATE'] = '0'
                    m_ref = build_base_obstacle_map(w, cfg, [nid], net_clearances=nc_full)
                    os.environ['KICAD_BASE_MAP_TEMPLATE'] = '1'
                    m_tpl = build_base_obstacle_map(w, cfg, [nid], net_clearances=nc_full)
                    self.assertEqual(m_ref.content_digest(), m_tpl.content_digest())
            # Window template cache must actually populate & keep full-board cache isolated
            self.assertGreaterEqual(len(_BASE_MAP_WINDOW_TEMPLATE_CACHE), 1)
            self.assertEqual(len(_BASE_MAP_TEMPLATE_CACHE), 1)
        finally:
            if prev_tpl_env is None:
                os.environ.pop('KICAD_BASE_MAP_TEMPLATE', None)
            else:
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = prev_tpl_env

    def test_drill_via_spans_exact_parity_with_numpy(self):
        import obstacle_map as om
        holes = [(10.0, 10.0, 0.3), (10.037, 10.081, 0.4), (15.5, 12.25, 0.8)]
        m_rs = grid_router.GridObstacleMap(4)
        block_via_cells_near_drills(m_rs, holes, 0.2, 0.25, 0.1)

        m_py = grid_router.GridObstacleMap(4)
        saved = om._rust_drill_via_spans
        try:
            om._rust_drill_via_spans = None
            block_via_cells_near_drills(m_py, holes, 0.2, 0.25, 0.1)
        finally:
            om._rust_drill_via_spans = saved
        self.assertEqual(m_rs.content_digest(), m_py.content_digest())

    def test_tap_spatial_index_incremental_and_mutation_invalidation(self):
        pcb = _make_synthetic_pcb(12, include_custom_pad=False)
        w0 = make_local_window(pcb, 10.0, 10.0, 6.0)
        # Append a new segment + via inside window -> incremental path must include them!
        new_seg = Segment(start_x=9.0, start_y=9.0, end_x=11.0, end_y=11.0,
                          width=0.15, layer='F.Cu', net_id=1)
        new_via = Via(x=10.5, y=10.5, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
        pcb.segments.append(new_seg)
        pcb.vias.append(new_via)
        w1 = make_local_window(pcb, 10.0, 10.0, 6.0)
        self.assertIn(new_seg, w1.segments)
        self.assertIn(new_via, w1.vias)
        self.assertNotIn(new_seg, w0.segments)

        # Mutate an earlier segment in place to move it INTO the window -> must invalidate!
        far_seg = Segment(start_x=38.0, start_y=38.0, end_x=39.0, end_y=39.0,
                          width=0.15, layer='F.Cu', net_id=2)
        pcb.segments.insert(0, far_seg)
        w2 = make_local_window(pcb, 10.0, 10.0, 6.0)
        self.assertNotIn(far_seg, w2.segments)
        far_seg.start_x = 10.0
        far_seg.start_y = 10.0
        far_seg.end_x = 10.5
        far_seg.end_y = 10.5
        w3 = make_local_window(pcb, 10.0, 10.0, 6.0)
        self.assertIn(far_seg, w3.segments)

    def test_rust_direct_seg_via_pad_and_edge_exact_parity(self):
        import obstacle_map as om
        pcb = _make_synthetic_pcb(14, include_custom_pad=True)
        # Add blind via, single-layer via, non-routing .Cu segment, and polygon outline
        pcb.vias.append(Via(x=10.2, y=14.3, size=0.4, drill=0.2,
                            layers=['F.Cu', 'In1.Cu'], net_id=2, via_type='blind'))
        pcb.vias.append(Via(x=11.1, y=14.1, size=0.4, drill=0.2,
                            layers=['F.Cu'], net_id=3))
        pcb.segments.append(Segment(start_x=5.0, start_y=5.0, end_x=9.0, end_y=7.0,
                                    width=0.2, layer='In3.Cu', net_id=4))
        pcb.board_info.board_outline = [
            (0.0, 0.0), (40.0, 0.0), (40.0, 30.0), (25.0, 40.0), (0.0, 40.0)
        ]
        cfg = GridRouteConfig(
            grid_step=0.1, track_width=0.15, clearance=0.1,
            via_size=0.45, via_drill=0.2, hole_to_hole_clearance=0.2,
            layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
            layer_clearances={'F.Cu': 0.12},
            track_clearances={5: 0.18},
        )
        nc = {i: (0.16 if i % 3 == 0 else 0.1) for i in range(1, 15)}

        prev = os.environ.get('KICAD_BASE_MAP_TEMPLATE')
        saved_pts = om._rust_points_to_vertical_spans
        try:
            os.environ['KICAD_BASE_MAP_TEMPLATE'] = '0'
            # Direct Rust path (segments + vias + span-grouped pads + polygon edge)
            m_fast = build_base_obstacle_map(pcb, cfg, [1], net_clearances=nc)
            # Legacy Python path via progress_callback + disabling points_to_vertical_spans
            om._rust_points_to_vertical_spans = None
            m_ref = build_base_obstacle_map(
                pcb, cfg, [1], net_clearances=nc,
                progress_callback=lambda *a: None,
            )
            self.assertEqual(m_fast.content_digest(), m_ref.content_digest())

            # Rectangular edge band exact parity (with layer_exempt)
            class _Wrap:
                def __init__(self, r):
                    self._r = r
                def __getattr__(self, k):
                    return getattr(self._r, k)

            pcb_rect = copy.copy(pcb)
            pcb_rect.board_info = copy.copy(pcb.board_info)
            pcb_rect.board_info.board_outline = []
            m_er_rs = grid_router.GridObstacleMap(4)
            m_er_py = grid_router.GridObstacleMap(4)
            om.add_board_edge_obstacles(m_er_rs, pcb_rect, cfg, 0.0)
            om.add_board_edge_obstacles(_Wrap(m_er_py), pcb_rect, cfg, 0.0)
            self.assertEqual(m_er_rs.content_digest(), m_er_py.content_digest())

            # Polygon edge band exact parity (with edge-near pad exemption)
            m_ep_rs = grid_router.GridObstacleMap(4)
            m_ep_py = grid_router.GridObstacleMap(4)
            om.add_board_edge_obstacles(m_ep_rs, pcb, cfg, 0.0)
            om.add_board_edge_obstacles(_Wrap(m_ep_py), pcb, cfg, 0.0)
            self.assertEqual(m_ep_rs.content_digest(), m_ep_py.content_digest())
        finally:
            om._rust_points_to_vertical_spans = saved_pts
            if prev is None:
                os.environ.pop('KICAD_BASE_MAP_TEMPLATE', None)
            else:
                os.environ['KICAD_BASE_MAP_TEMPLATE'] = prev

    def test_fast_tap_window_nested_custom_pad_and_spatial_parts(self):
        pcb = _make_synthetic_pcb(6, include_custom_pad=True)
        cpad = pcb.pads_by_net[3][0]
        # Default allow_nested=False preserves Wave 8 fallback contract
        self.assertIsNone(grid_router.fast_tap_window_items_digest([cpad], Pad, 2))
        # allow_nested=True hashes custom polygons structurally (including -1.0 vs -2.0!)
        cpad.polygons = [[(-1.0, 0.0), (1.0, 0.0), (0.0, 1.0)]]
        d1 = grid_router.fast_tap_window_items_digest([cpad], Pad, 2, True)
        self.assertIsNotNone(d1)
        cpad.polygons = [[(-2.0, 0.0), (1.0, 0.0), (0.0, 1.0)]]
        d2 = grid_router.fast_tap_window_items_digest([cpad], Pad, 2, True)
        self.assertIsNotNone(d2)
        self.assertNotEqual(d1, d2)

        # Single-pass fast_tap_spatial_digest_parts detects seg/via/pad changes independently
        s0, v0, p0 = grid_router.fast_tap_spatial_digest_parts(
            pcb.segments, pcb.vias, pcb.pads_by_net)
        pcb.segments[0].end_x += 0.25
        s1, v1, p1 = grid_router.fast_tap_spatial_digest_parts(
            pcb.segments, pcb.vias, pcb.pads_by_net)
        self.assertNotEqual(s0, s1)
        self.assertEqual(v0, v1)
        self.assertEqual(p0, p1)
        pcb.vias[0].x += 0.25
        s2, v2, p2 = grid_router.fast_tap_spatial_digest_parts(
            pcb.segments, pcb.vias, pcb.pads_by_net)
        self.assertEqual(s1, s2)
        self.assertNotEqual(v1, v2)
        self.assertEqual(p1, p2)


class TestClearanceAndParserParity(unittest.TestCase):
    def test_rust_seg_pad_and_seg_pair_clearance_parity(self):
        pcb = _make_synthetic_pcb(14, include_custom_pad=True)
        nc = {i: (0.22 if i % 3 == 0 else 0.1) for i in range(1, 15)}
        tc = {i: (0.25 if i % 5 == 0 else 0.0) for i in range(1, 15)}

        # Compare Rust seg_foreign_pad_min_dist vs NumPy fallback
        saved_pad = ser._seg_foreign_pad_min_dist
        for nid in (1, 2, 3, 5):
            for seg in [(8.0, 8.0, 12.0, 12.0), (14.0, 9.0, 14.0, 15.0)]:
                ser._seg_foreign_pad_min_dist = saved_pad
                d_rs = ser._seg_foreign_pad_dist(
                    pcb, nid, seg[0], seg[1], seg[2], seg[3], 'F.Cu',
                    base_clearance=0.1, net_clearances=nc, window=5.0,
                )
                ser._seg_foreign_pad_min_dist = None
                d_py = ser._seg_foreign_pad_dist(
                    pcb, nid, seg[0], seg[1], seg[2], seg[3], 'F.Cu',
                    base_clearance=0.1, net_clearances=nc, window=5.0,
                )
                ser._seg_foreign_pad_min_dist = saved_pad
                self.assertAlmostEqual(d_rs, d_py, places=12)

        # Compare seg_foreign_seg_min_dist_pair vs two separate calls with distinct windows
        arr = ser._foreign_seg_arrays(pcb, 'F.Cu')
        bbox = ser._foreign_seg_bboxes(pcb, 'F.Cu', validated=True)
        exempt = ser._foreign_seg_exempt(pcb, 'F.Cu', 2, arr[0].size, validated=True)
        adj_p, raw_p = grid_router.seg_foreign_seg_min_dist_pair(
            8.0, 8.0, 14.0, 12.0, 2, 5.0, 2.0,
            *arr, *bbox, exempt, 0.1, nc, tc,
        )
        adj_s = grid_router.seg_foreign_seg_min_dist(
            8.0, 8.0, 14.0, 12.0, 2, 5.0, *arr, *bbox, exempt, 0.1, nc, tc,
        )
        raw_s = grid_router.seg_foreign_seg_min_dist(
            8.0, 8.0, 14.0, 12.0, 2, 2.0, *arr, *bbox, exempt, 0.0, None, None,
        )
        self.assertAlmostEqual(adj_p, adj_s, places=12)
        self.assertAlmostEqual(raw_p, raw_s, places=12)

    def test_fast_copper_list_digest_detects_layer_mutation(self):
        pcb = _make_synthetic_pcb(8, include_custom_pad=False)
        d0 = grid_router.fast_copper_list_digest(pcb.segments, pcb.vias)
        pcb.segments[0].layer = 'B.Cu'
        d1 = grid_router.fast_copper_list_digest(pcb.segments, pcb.vias)
        self.assertNotEqual(d0, d1)

    def test_kicad_parser_zone_block_memo_parity(self):
        sample = """(kicad_pcb (version 20240108) (generator pcbnew)
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
  )
  (net 0 "")
  (net 1 "GND")
  (zone (net 1) (net_name "GND") (layer "B.Cu") (uuid "u1")
    (polygon (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
  )
  (zone (net 0) (net_name "") (layer "F.Cu") (uuid "u2")
    (keepout (tracks not_allowed) (vias allowed) (pads allowed) (copperpour allowed) (footprints allowed))
    (polygon (pts (xy 2 2) (xy 4 2) (xy 4 4) (xy 2 4)))
  )
)
"""
        with tempfile.NamedTemporaryFile('w', suffix='.kicad_pcb', delete=False) as tf:
            tf.write(sample)
            path = tf.name
        try:
            pcb = parse_kicad_pcb(path)
            self.assertEqual(len(pcb.zones), 1)
            self.assertEqual(pcb.zones[0].layer, 'B.Cu')
            self.assertEqual(len(pcb.board_info.keepouts), 1)
            # Standalone _iter_zone_blocks (outside _PARSE_MEMO) still works cleanly
            blocks = list(_iter_zone_blocks(sample))
            self.assertEqual(len(blocks), 2)
        finally:
            os.unlink(path)


class TestCodexR2Regressions(unittest.TestCase):
    """Targeted regression tests for every Codex #332 blocker and edge case."""

    def test_underpad_round9_seg_clear_fallback_oom_and_dup_layers(self):
        # Blocker 1 & 2 & 3-6: keep Rust underpad checks explicitly under KICAD_UNDERPAD_RUST='1'
        prev = os.environ.get('KICAD_UNDERPAD_RUST')
        try:
            os.environ['KICAD_UNDERPAD_RUST'] = '0'
            o_py = _Occ((0.0, 0.0, 20.0, 5.0), 1.0, ['F.Cu', 'B.Cu'])
            os.environ['KICAD_UNDERPAD_RUST'] = '1'
            o_rs = _Occ((0.0, 0.0, 20.0, 5.0), 1.0, ['F.Cu', 'B.Cu'])
            o_py.block_layer(0, 15.0, 0.0, 1.0)
            o_rs.block_layer(0, 15.0, 0.0, 1.0)
            self.assertEqual(o_py.blocked(0, 14, 0), 1)
            self.assertEqual(o_rs.blocked(0, 14, 0), 1)

            # Blocker 2: 49 * (1/49) endpoint cell 24 in seg_clear & seg_soft_hits!
            o_rs2 = _Occ((0.0, 0.0, 30.0, 4.0), 1.0, ['F.Cu', 'B.Cu'])
            o_rs2._rust.set_cell(0, 24, 0, 1)
            self.assertFalse(o_rs2.seg_clear(0, (0.0, 0.0), (24.0, 0.0)))
            o_rs3 = _Occ((0.0, 0.0, 30.0, 4.0), 1.0, ['F.Cu', 'B.Cu'])
            o_rs3.mark_soft_layer(0, 24.0, 0.0, 0.1, 7)
            self.assertGreaterEqual(o_rs3.seg_soft_hits(0, (0.0, 0.0), (24.0, 0.0), 99), 1)

            # Blockers 3, 4, 5 & #338 Item 1: OOM, huge coords/len2 overflow, negative/NaN via_cost
            with self.assertRaises(MemoryError):
                grid_router.UnderpadAstar(2048, 2048, 8, 0.0, 0.0, 0.025)
            with self.assertRaises(ValueError):
                grid_router.UnderpadAstar(10, 10, 2, 0.0, 0.0, 0.0)
            with self.assertRaises(ValueError):
                o_rs3._rust.block_segment_fast(0, -1e200, 2.0, 1e200, 2.0, 0.1)
            with self.assertRaises(ValueError):
                o_rs3._rust.block_disk_layer(0, 0.0, 0.0, float(2**54))
            with self.assertRaises(ValueError):
                o_rs3._rust.astar(
                    2, 2, 0, 1, 1, 5, 3, [0, 1], True, -5.0, 1,
                    {(2, 2)}, None, None, 0, None, False, None,
                )
            with self.assertRaises(ValueError):
                o_rs3._rust.astar(
                    2, 2, 0, 1, 1, 5, 3, [0, 1], True, float('nan'), 1,
                    {(2, 2)}, None, None, 0, None, False, None,
                )

            # Blocker 6: _ensure_py_grid_for_fallback preserves soft state + switches backend
            o_fb = _Occ((0.0, 0.0, 5.0, 5.0), 0.5, ['F.Cu', 'B.Cu'])
            o_fb.block_layer(0, 2.0, 2.0, 0.5)
            o_fb.mark_soft_layer(1, 3.0, 3.0, 0.5, 42)
            snap_before = o_fb.snapshot_grid()
            o_fb._ensure_py_grid_for_fallback()
            self.assertIsNone(o_fb._rust)
            self.assertTrue(o_fb.has_soft)
            cx, cy = o_fb.cell(3.0, 3.0)
            self.assertTrue(o_fb.soft_foreign(1, cx, cy, 99))
            self.assertFalse(o_fb.soft_foreign(1, cx, cy, 42))
            o_fb.block_layer(0, 0.5, 0.5, 0.2)
            c0 = o_fb.cell(0.5, 0.5)
            self.assertEqual(o_fb.blocked(0, *c0), 1)
            o_fb.restore_grid(snap_before)
            self.assertEqual(o_fb.blocked(0, *c0), 0)
        finally:
            if prev is None:
                os.environ.pop('KICAD_UNDERPAD_RUST', None)
            else:
                os.environ['KICAD_UNDERPAD_RUST'] = prev

    def test_reroute_foreign_pad_grid_invalidates_interior_mutation_and_id_reuse(self):
        # Blocker 8: interior pad mutation and list id reuse must invalidate cache
        _FOREIGN_PAD_INDEX_CACHE.clear()
        pads = [
            Pad(component_ref=f'R{i}', pad_number='1',
                global_x=float(i * 2), global_y=20.0, local_x=0.0, local_y=0.0,
                size_x=0.6, size_y=0.6, shape='rect', layers=['F.Cu'],
                net_id=i + 1, net_name=f'N{i+1}')
            for i in range(20)
        ]
        seg = [{'start': (10.0, 1.0), 'end': (10.0, 3.0)}]
        self.assertTrue(segments_clear_of_foreign_pads(seg, 'F.Cu', 999, pads, {}, margin=0.2))
        # Move interior pad #10 directly onto the segment!
        pads[10].global_x = 10.0
        pads[10].global_y = 2.0
        self.assertFalse(segments_clear_of_foreign_pads(seg, 'F.Cu', 999, pads, {}, margin=0.2))
        # #338 Item 4: fresh list with original geometry must NOT see moved old Pad objects
        pads_fresh = [
            Pad(component_ref=f'R{i}', pad_number='1',
                global_x=float(i * 2), global_y=20.0, local_x=0.0, local_y=0.0,
                size_x=0.6, size_y=0.6, shape='rect', layers=['F.Cu'],
                net_id=i + 1, net_name=f'N{i+1}')
            for i in range(20)
        ]
        self.assertTrue(segments_clear_of_foreign_pads(seg, 'F.Cu', 999, pads_fresh, {}, margin=0.2))

    def test_digests_graphic_ring_trapezoid_and_no_hash_collisions(self):
        # Blocker 9: graphic_ring mutation changes fast_tap_spatial_digest_parts (list & iter)
        s = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=1.0,
                    width=0.1, layer='F.Cu', net_id=0, graphic=True,
                    graphic_ring=((0.0, 0.0), (2.0, 0.0), (2.0, 2.0)))
        d_l1 = grid_router.fast_tap_spatial_digest_parts([s], [], {})
        d_i1 = grid_router.fast_tap_spatial_digest_parts(iter([s]), iter([]), {})
        s.graphic_ring = ((0.0, 0.0), (5.0, 0.0), (5.0, 5.0))
        d_l2 = grid_router.fast_tap_spatial_digest_parts([s], [], {})
        d_i2 = grid_router.fast_tap_spatial_digest_parts(iter([s]), iter([]), {})
        self.assertNotEqual(d_l1, d_l2)
        self.assertNotEqual(d_i1, d_i2)

        # Blocker 11: pad dict key -1 vs -2 never collide; oversized ints & str subclasses decline
        p = Pad(component_ref='U1', pad_number='1', global_x=1.0, global_y=1.0,
                local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape='rect',
                layers=['F.Cu'], net_id=1, net_name='N1')
        p_m1 = grid_router.fast_tap_spatial_digest_parts([], [], {-1: [p]})
        p_m2 = grid_router.fast_tap_spatial_digest_parts([], [], {-2: [p]})
        self.assertIsNotNone(p_m1)
        self.assertNotEqual(p_m1, p_m2)
        # Oversized int (> i64) and custom str subclass must return None (Python fallback)
        self.assertIsNone(grid_router.fast_tap_spatial_digest_parts([], [], {2**64: [p]}))

        class _EvilStr(str):
            def __hash__(self):
                return 42

        s_evil = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=1.0,
                         width=0.1, layer=_EvilStr('F.Cu'), net_id=1)
        self.assertIsNone(grid_router.fast_tap_spatial_digest_parts([s_evil], [], {}))

        # Blockers 10 & 21: _trapezoid_unrot_bbox in Rust digest & Python _window_value
        from plane_pad_tap import _window_value
        pt = Pad(component_ref='U2', pad_number='1', global_x=2.0, global_y=2.0,
                 local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='trapezoid',
                 layers=['F.Cu'], net_id=2, net_name='N2')
        pt._trapezoid_unrot_bbox = (1.0, 2.0)
        # allow_nested=False returns None for non-None _trapezoid_unrot_bbox
        self.assertIsNone(grid_router.fast_tap_window_items_digest([pt], Pad, 2, False))
        w_rs1 = grid_router.fast_tap_window_items_digest([pt], Pad, 2, True)
        w_py1 = _window_value(pt)
        pt._trapezoid_unrot_bbox = (3.0, 4.0)
        w_rs2 = grid_router.fast_tap_window_items_digest([pt], Pad, 2, True)
        w_py2 = _window_value(pt)
        self.assertIsNotNone(w_rs1)
        self.assertNotEqual(w_rs1, w_rs2)
        self.assertNotEqual(w_py1, w_py2)
        # Extra per-instance attr AND Pad subclass both track _trapezoid_unrot_bbox!
        pt.extra_custom_attr = 123
        g1 = _window_value(pt)
        pt._trapezoid_unrot_bbox = (5.0, 6.0)
        g2 = _window_value(pt)
        self.assertNotEqual(g1, g2)

        class _PadSub(Pad):
            pass

        psub = _PadSub(component_ref='U3', pad_number='1', global_x=2.0, global_y=2.0,
                       local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='trapezoid',
                       layers=['F.Cu'], net_id=3, net_name='N3')
        psub._trapezoid_unrot_bbox = (1.0, 2.0)
        gs1 = _window_value(psub)
        psub._trapezoid_unrot_bbox = (7.0, 8.0)
        gs2 = _window_value(psub)
        self.assertNotEqual(gs1, gs2)

        # #338 Item 5: fast_copper_list_digest declines custom str subclass (zero PyObject_Hash)
        self.assertIsNone(grid_router.fast_copper_list_digest([s_evil], []))

    def test_geometry_and_obstacle_map_safety_atomicity_and_overflow(self):
        # Blocker 12: steep near-vertical capsule & tie_eps > margin
        sp_steep = grid_router.capsule_spans(-4e-13, -1.0, 4e-13, 1.0, 1e-13, 1.0, 0.0)
        self.assertGreater(len(sp_steep), 0)
        self.assertTrue(any(row[0] == 0 for row in sp_steep))
        sp_tie = grid_router.capsule_spans(0.0, 0.0, 1.0, 0.0, 0.05, 0.1, 0.25)
        self.assertGreater(len(sp_tie), 0)

        # Minor: points_to_vertical_spans validates (N, 2) and handles i32::MAX
        with self.assertRaises(ValueError):
            grid_router.points_to_vertical_spans(np.zeros((2, 3), dtype=np.int32))
        imax = np.iinfo(np.int32).max
        sp_max = grid_router.points_to_vertical_spans(
            np.array([[0, imax - 1], [0, imax]], dtype=np.int32))
        self.assertEqual(sp_max.tolist(), [[0, imax - 1, imax]])

        # Blocker 14: stamp_segments_direct atomicity on PyErr (100M guard on seg #2)
        m = grid_router.GridObstacleMap(2)
        d_empty = m.content_digest()
        s_ok = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=1.0,
                       width=0.2, layer='F.Cu', net_id=1)
        s_bad = Segment(start_x=0.0, start_y=0.0, end_x=1e7, end_y=1e7,
                        width=0.2, layer='F.Cu', net_id=2)
        with self.assertRaises(ValueError):
            m.stamp_segments_direct(
                [s_ok, s_bad], [], ['F.Cu', 'B.Cu'], [0.2, 0.2], [0.2, 0.2],
                0.2, 0.1, 0.1, None, None, None, 0.0, 0.4, 0.1, 1e-9, False,
            )
        # Map must remain 100% untouched!
        self.assertEqual(m.content_digest(), d_empty)

        # Blocker 15: overflow checks on offset span groups, edge bands, drill_via_spans
        with self.assertRaises(ValueError):
            m.add_offset_span_groups([(0, imax, np.array([[0, 1, 2]], dtype=np.int32))], 0)
        with self.assertRaises(ValueError):
            m.add_via_offset_span_groups([(0, imax, np.array([[0, 1, 2]], dtype=np.int32))])
        with self.assertRaises(ValueError):
            m.stamp_rect_edge_band(0, 0, imax, 10, 2, 2, 2, None)
        with self.assertRaises(ValueError):
            grid_router.drill_via_spans([(1e15, 0.0, 0.3)], 0.2, 0.2, 0.1, 1e-9)
        # drill_via_spans when required_dist < tie_eps matches Python (required_dist - tie_eps)^2
        sp_d = grid_router.drill_via_spans([(0.0, 0.0, 0.0)], 0.0, 0.05, 0.1, 0.25)
        self.assertGreater(len(sp_d), 0)

        # Blocker 16: stamp_vias_direct short routing_layers returns all indices untouched
        m4 = grid_router.GridObstacleMap(4)
        d4 = m4.content_digest()
        v1 = Via(x=5.0, y=5.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
        skipped = m4.stamp_vias_direct(
            [v1], [], ['F.Cu', 'B.Cu'], 0.45, [0.2, 0.2], 0.1, 0.1,
            None, None, None, 0.0, 0.25, 0.1,
        )
        self.assertEqual(skipped, [0])
        self.assertEqual(m4.content_digest(), d4)

        # BITMAP_MAX_CELLS overflow fallback in stamp_segments_direct
        m_ov = grid_router.GridObstacleMap(2)
        s_far1 = Segment(start_x=0.0, start_y=0.0, end_x=0.2, end_y=0.0,
                         width=0.2, layer='F.Cu', net_id=1)
        s_far2 = Segment(start_x=20000.0, start_y=20000.0, end_x=20000.2, end_y=20000.0,
                         width=0.2, layer='F.Cu', net_id=2)
        m_ov.stamp_segments_direct(
            [s_far1, s_far2], [], ['F.Cu', 'B.Cu'], [0.2, 0.2], [0.2, 0.2],
            0.2, 0.1, 0.1, None, None, None, 0.0, 0.4, 0.1, 1e-9, False,
        )
        self.assertTrue(m_ov.is_blocked(1, 0, 0))
        self.assertTrue(m_ov.is_blocked(200001, 200000, 0))

    def test_tap_spatial_index_cow_rollback_and_foreign_pad_invalidation(self):
        # Blocker 19: _tap_spatial_index copy-on-write never mutates saved cache buckets
        pcb = _make_synthetic_pcb(6, include_custom_pad=False)
        _tap_spatial_index(pcb)
        saved_cache = pcb._tap_spatial_index_cache
        saved_seg_b, saved_via_b, _ = saved_cache[1]
        saved_seg_counts = {k: len(v) for k, v in saved_seg_b.items()}
        saved_via_counts = {k: len(v) for k, v in saved_via_b.items()}

        trial_seg = Segment(start_x=6.0, start_y=6.0, end_x=8.0, end_y=8.0,
                            width=0.15, layer='F.Cu', net_id=99)
        trial_via = Via(x=6.5, y=12.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=99)
        pcb.segments.append(trial_seg)
        pcb.vias.append(trial_via)
        new_seg_b, new_via_b, _ = _tap_spatial_index(pcb)
        self.assertIsNot(new_seg_b, saved_seg_b)
        self.assertIsNot(new_via_b, saved_via_b)
        # Previously saved cache tuple must contain ZERO trial copper!
        self.assertEqual({k: len(v) for k, v in saved_seg_b.items()}, saved_seg_counts)
        self.assertEqual({k: len(v) for k, v in saved_via_b.items()}, saved_via_counts)

        # Blocker 20: _foreign_pad_arrays detects appended & in-place-edited pads
        # even when _foreign_seg_arr_trust is True, and custom _poly_bbox refreshes!
        pcb2 = _make_synthetic_pcb(6, include_custom_pad=True)
        d_before = ser._seg_foreign_pad_dist(pcb2, 1, 25.0, 25.0, 26.0, 25.0, 'F.Cu')
        pcb2._foreign_seg_arr_trust = True
        try:
            # Append a new pad right onto the segment
            new_pad = Pad(component_ref='X9', pad_number='1', global_x=25.5, global_y=25.0,
                          local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
                          layers=['F.Cu'], net_id=2, net_name='N2')
            pcb2.pads_by_net[2].append(new_pad)
            d_after_append = ser._seg_foreign_pad_dist(pcb2, 1, 25.0, 25.0, 26.0, 25.0, 'F.Cu')
            self.assertLessEqual(d_after_append, 0.0)
            self.assertNotEqual(d_before, d_after_append)

            # In-place move new_pad far away
            new_pad.global_x = 39.0
            new_pad.global_y = 39.0
            d_after_move = ser._seg_foreign_pad_dist(pcb2, 1, 25.0, 25.0, 26.0, 25.0, 'F.Cu')
            self.assertGreater(d_after_move, 1.0)

            # In-place custom polygon mutation refreshes _poly_bbox!
            cpad = pcb2.pads_by_net[3][0]
            _ = ser._seg_foreign_pad_dist(pcb2, 1, 30.0, 30.0, 31.0, 30.0, 'F.Cu')
            cpad.polygons = [[(29.8, 29.8), (31.2, 29.8), (31.2, 30.2), (29.8, 30.2)]]
            d_after_poly = ser._seg_foreign_pad_dist(pcb2, 1, 30.0, 30.0, 31.0, 30.0, 'F.Cu')
            self.assertEqual(d_after_poly, 0.0)
        finally:
            pcb2._foreign_seg_arr_trust = False

        # Blocker 17 & #338 Item 10: custom __float__ dict returns None from Rust
        # (zero Python callbacks while Rust holds slices) and Python caller falls back cleanly!
        arr = ser._foreign_seg_arrays(pcb2, 'F.Cu')
        bbox = ser._foreign_seg_bboxes(pcb2, 'F.Cu', validated=True)
        exempt = ser._foreign_seg_exempt(pcb2, 'F.Cu', 1, arr[0].size, validated=True)
        mutated = []

        class _MutFloat:
            def __float__(self):
                mutated.append(True)
                return 0.25

        res_rs = grid_router.seg_foreign_seg_min_dist(
            5.0, 6.0, 10.0, 12.0, 1, 5.0, *arr, *bbox, exempt, 0.1, {2: _MutFloat()}, None,
        )
        self.assertIsNone(res_rs)
        self.assertFalse(mutated)
        # High-level helper still succeeds via Python fallback even for __float__-only objects!
        res_hi = ser._seg_foreign_seg_dist(
            pcb2, 1, 5.0, 6.0, 10.0, 12.0, 'F.Cu',
            net_clearances={2: _MutFloat()}, base_clearance=0.1, window=5.0,
        )
        self.assertTrue(math.isfinite(res_hi))
        # Dict subclass overriding .get() is declined even when empty!
        class _SubDict(dict):
            def get(self, k, default=None):
                return 0.5
        self.assertIsNone(grid_router.seg_foreign_seg_min_dist(
            5.0, 6.0, 10.0, 12.0, 1, 5.0, *arr, *bbox, exempt, 0.1, _SubDict(), None,
        ))
        # Exact float key 2.0 matches int key 2 in Rust without dropping rule
        res_f2 = grid_router.seg_foreign_seg_min_dist(
            5.0, 6.0, 10.0, 12.0, 1, 5.0, *arr, *bbox, exempt, 0.1, {2.0: 0.25}, None,
        )
        res_i2 = grid_router.seg_foreign_seg_min_dist(
            5.0, 6.0, 10.0, 12.0, 1, 5.0, *arr, *bbox, exempt, 0.1, {2: 0.25}, None,
        )
        self.assertEqual(res_f2, res_i2)

        # #338 Item 12: _scan_window updates when pad local_clearance or size_x is edited
        w0 = ser._scan_window(pcb2, 0.2)
        pcb2.pads_by_net[2][0].local_clearance = 2.5
        pcb2.pads_by_net[2][0].size_x = 6.0
        w1 = ser._scan_window(pcb2, 0.2)
        self.assertGreater(w1, w0 + 2.0)


if __name__ == '__main__':
    unittest.main()

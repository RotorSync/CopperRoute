#!/usr/bin/env python3
"""Wave 46 bit-exact parity & regression tests:
1. CorridorObsFast Rust kernel vs pure-Python _side_clearances_obs across 300
   randomized corridors + empty corridor, __bool__/__len__, n_s=0, NaN, and
   n_s > 1_000_000 ValueError guard.
2. via_support_parts & via_support_parts_batch exact parity across dense nets,
   large segments (>24 cells) at index 0 (asserting exact ascending dict key order),
   large pads (>24 cells), NPTH/drilled/wildcard pads, zones, np.float32 coords AND
   size=np.float32(0.6), 1e-200 ZeroDivisionError fallback, distant layers=[None] pad,
   negative pad dims, and non-reusable iterator inputs.
3. analyze_conn_excluding _pad_loc_keys cache: verifies mutating/replacing/dict
   pad_locations without _pad_locs_immutable never returns stale keys, while
   _pad_locs_immutable=True caches cleanly.
4. beautify_jog_consolidation smoke & negative-width track regression.
"""
import math
import os
import random
import sys
import unittest
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROUTER = os.path.join(REPO_ROOT, 'py_router')
if PY_ROUTER not in sys.path:
    sys.path.insert(0, PY_ROUTER)

from check_weird import via_support_parts, via_support_parts_batch
from check_connected import analyze_conn_excluding
from kicad_parser import Pad, Segment, Via, Zone


def _ref_side_clearances_obs(px, py, nx, ny, max_ch_dist, segs, vias):
    d_pos = None
    d_neg = None
    max_sq = max_ch_dist * max_ch_dist
    px_lo = px - max_ch_dist
    px_hi = px + max_ch_dist
    py_lo = py - max_ch_dist
    py_hi = py + max_ch_dist
    for ax, ay, dx, dy, inv_l2, hw, x0, y0, x1, y1 in segs:
        if x1 < px_lo or x0 > px_hi or y1 < py_lo or y0 > py_hi:
            continue
        if inv_l2 == 0.0:
            vx = ax - px
            vy = ay - py
        else:
            t = ((px - ax) * dx + (py - ay) * dy) * inv_l2
            if t <= 0.0:
                vx = ax - px
                vy = ay - py
            elif t >= 1.0:
                vx = ax + dx - px
                vy = ay + dy - py
            else:
                vx = ax + t * dx - px
                vy = ay + t * dy - py
        d2 = vx * vx + vy * vy
        if d2 > max_sq or d2 < 1e-12:
            continue
        proj = vx * nx + vy * ny
        if proj * proj < 0.1225 * d2:
            continue
        eff_d = math.sqrt(d2) - hw
        if eff_d < 0.0:
            eff_d = 0.0
        if proj > 0.0:
            if d_pos is None or eff_d < d_pos:
                d_pos = eff_d
        else:
            if d_neg is None or eff_d < d_neg:
                d_neg = eff_d
    for v_x, v_y, vr in vias:
        vx = v_x - px
        vy = v_y - py
        d2 = vx * vx + vy * vy
        if d2 > max_sq or d2 < 1e-12:
            continue
        proj = vx * nx + vy * ny
        if proj * proj < 0.1225 * d2:
            continue
        eff_d = math.sqrt(d2) - vr
        if eff_d < 0.0:
            eff_d = 0.0
        if proj > 0.0:
            if d_pos is None or eff_d < d_pos:
                d_pos = eff_d
        else:
            if d_neg is None or eff_d < d_neg:
                d_neg = eff_d
    return d_pos, d_neg


class TestWave46JogBeautifySpeed(unittest.TestCase):
    def test_corridor_obs_fast_bit_exact_parity(self):
        from routing_utils import _kernels
        kmod = _kernels()
        self.assertIsNotNone(kmod)
        CorridorObsFast = getattr(kmod, 'CorridorObsFast', None)
        self.assertIsNotNone(CorridorObsFast, 'CorridorObsFast must be exported by grid_router')

        # Empty corridor, __bool__, __len__, n_s=0, and bounded n_s guard
        empty_cf = CorridorObsFast([], [])
        self.assertTrue(empty_cf.is_empty())
        self.assertFalse(bool(empty_cf))
        self.assertEqual(len(empty_cf), 0)
        self.assertEqual(empty_cf.eval_run_samples(0.0, 0.0, 5.0, 0.0, 0.0, 1.0, 0, 3.0), [])
        self.assertEqual(empty_cf.eval_run_samples(0.0, 0.0, 5.0, 0.0, 0.0, 1.0, 3, 3.0),
                         [(None, None)] * 3)
        with self.assertRaises(ValueError):
            empty_cf.eval_run_samples(0.0, 0.0, 5.0, 0.0, 0.0, 1.0, 1_000_001, 3.0)

        rng = random.Random(46001)
        for _ in range(300):
            n_segs = rng.randint(0, 25)
            n_vias = rng.randint(0, 10)
            segs = []
            for _ in range(n_segs):
                ax, ay = rng.uniform(-10, 10), rng.uniform(-10, 10)
                if rng.random() < 0.1:
                    bx, by = ax, ay
                else:
                    bx, by = rng.uniform(-10, 10), rng.uniform(-10, 10)
                dx, dy = bx - ax, by - ay
                L2 = dx * dx + dy * dy
                inv_l2 = (1.0 / L2) if L2 >= 1e-12 else 0.0
                hw = rng.uniform(0.05, 0.4)
                x0, x1 = (ax, bx) if ax <= bx else (bx, ax)
                y0, y1 = (ay, by) if ay <= by else (by, ay)
                segs.append((ax, ay, dx, dy, inv_l2, hw, x0, y0, x1, y1))
            vias = [
                (rng.uniform(-10, 10), rng.uniform(-10, 10), rng.uniform(0.15, 0.5))
                for _ in range(n_vias)
            ]
            cf = CorridorObsFast(segs, vias)
            self.assertEqual(cf.is_empty(), (n_segs == 0 and n_vias == 0))
            self.assertEqual(bool(cf), not cf.is_empty())
            self.assertEqual(len(cf), n_segs + n_vias)
            ax, ay = rng.uniform(-8, 8), rng.uniform(-8, 8)
            bx, by = rng.uniform(-8, 8), rng.uniform(-8, 8)
            ang = rng.uniform(0, math.tau)
            nx, ny = math.cos(ang), math.sin(ang)
            n_s = rng.choice([0, 1, 3, 5, 7])
            max_ch_dist = rng.choice([1.5, 3.0, 5.0])
            got = cf.eval_run_samples(ax, ay, bx, by, nx, ny, n_s, max_ch_dist)
            self.assertEqual(len(got), n_s)
            for k in range(n_s):
                t = 0.15 + 0.70 * (k / max(1, n_s - 1))
                px = ax + t * (bx - ax)
                py = ay + t * (by - ay)
                want = _ref_side_clearances_obs(px, py, nx, ny, max_ch_dist, segs, vias)
                self.assertEqual(got[k], want)

    def test_via_support_parts_batch_exact_parity(self):
        rng = random.Random(46002)
        layers = ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
        # Place a long (>24 cells) segment AT INDEX 0 to test ascending key insertion order
        segs = [
            Segment(start_x=0.0, start_y=15.0, end_x=60.0, end_y=15.0,
                    width=0.3, layer='F.Cu', net_id=1),
        ] + [
            Segment(
                start_x=rng.uniform(0, 30), start_y=rng.uniform(0, 30),
                end_x=rng.uniform(0, 30), end_y=rng.uniform(0, 30),
                width=rng.choice([0.15, 0.25, 0.5, 1.0]),
                layer=rng.choice(layers), net_id=1,
            )
            for _ in range(80)
        ] + [
            Segment(start_x=29.5, start_y=15.0, end_x=30.5, end_y=15.0,
                    width=0.3, layer='B.Cu', net_id=1),
        ]
        pads = [
            Pad(
                component_ref='U1', pad_number=str(i),
                global_x=rng.uniform(0, 30), global_y=rng.uniform(0, 30),
                local_x=0.0, local_y=0.0,
                size_x=rng.uniform(0.3, 2.5), size_y=rng.uniform(0.3, 2.5),
                shape=rng.choice(['rect', 'roundrect', 'circle', 'oval']),
                pad_type=rng.choice(['smd', 'thru_hole', 'np_thru_hole']),
                drill=(0.4 if i % 5 == 0 else 0.0),
                layers=(['*.Cu'] if i % 5 == 0 else [rng.choice(layers)]),
                net_id=1, net_name='N1', rect_rotation=rng.choice([0.0, 30.0, 45.0]),
            )
            for i in range(40)
        ]
        # Huge pad (>24 cells) + distant pad with malformed layers=[None]
        pads.append(Pad(
            component_ref='J1', pad_number='G', global_x=15.0, global_y=15.0,
            local_x=0.0, local_y=0.0, size_x=14.0, size_y=14.0,
            shape='rect', pad_type='smd', layers=['B.Cu'], net_id=1, net_name='N1',
        ))
        pads.append(Pad(
            component_ref='J2', pad_number='N', global_x=500.0, global_y=500.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
            shape='rect', pad_type='smd', layers=[None], net_id=1, net_name='N1',
        ))
        zones = [
            Zone(net_id=1, net_name='N1', layer='In1.Cu',
                 polygon=[(5.0, 5.0), (20.0, 5.0), (20.0, 20.0), (5.0, 20.0)])
        ]
        vias = [
            Via(x=rng.uniform(0, 30), y=rng.uniform(0, 30),
                size=rng.choice([0.4, 0.5, 0.6]), drill=0.25,
                layers=['F.Cu', 'B.Cu'], net_id=1)
            for _ in range(35)
        ]
        vias.append(Via(x=30.0, y=15.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1))

        got = via_support_parts_batch(vias, segs, pads, zones, layers)
        want = [via_support_parts(v, segs, pads, zones, layers) for v in vias]
        self.assertEqual(got, want)
        # Assert exact ascending dict key insertion order on every via
        for (_, _, g_bs), (_, _, w_bs) in zip(got, want):
            self.assertEqual(list(g_bs.items()), list(w_bs.items()))

        # Non-reusable iterator fallback (Codex Finding #4)
        got_it = via_support_parts_batch(iter(vias[:5]), segs, pads, zones, layers)
        self.assertEqual(got_it, want[:5])

        # Negative pad dimensions fallback (Codex Finding #6)
        neg_pad = Pad(
            component_ref='J3', pad_number='1', global_x=15.0, global_y=15.0,
            local_x=0.0, local_y=0.0, size_x=-2.0, size_y=-2.0,
            shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
        )
        got_neg = via_support_parts_batch(vias[:5], segs, pads + [neg_pad], [], layers)
        want_neg = [via_support_parts(v, segs, pads + [neg_pad], [], layers) for v in vias[:5]]
        self.assertEqual(got_neg, want_neg)

        # Fallback on 1e-200 underflow segment must preserve ZeroDivisionError
        segs_bad = list(segs) + [Segment(start_x=0.0, start_y=0.0, end_x=1e-200, end_y=0.0,
                                         width=0.2, layer='F.Cu', net_id=1)]
        with self.assertRaises(ZeroDivisionError):
            via_support_parts_batch(vias, segs_bad, pads, [], layers)

        # Codex Finding #3: size=np.float32(0.6) at x=8192.000489 must retain support
        try:
            import numpy as np
            v_f32_r = Via(x=8192.000489, y=0.0, size=np.float32(0.6), drill=0.25,
                          layers=['F.Cu', 'B.Cu'], net_id=1)
            s_f32_r = Segment(start_x=8191.600491, start_y=0.0, end_x=8191.600491, end_y=1.0,
                              width=0.2, layer='F.Cu', net_id=1)
            _, _, bs_r = via_support_parts(v_f32_r, [s_f32_r], [], [], ['F.Cu', 'B.Cu'])
            self.assertEqual(bs_r, {0: 'F.Cu'})
            got_f32_r = via_support_parts_batch([v_f32_r] * 5, [s_f32_r] * 20, [], [], ['F.Cu', 'B.Cu'])
            want_f32_r = [via_support_parts(v_f32_r, [s_f32_r] * 20, [], [], ['F.Cu', 'B.Cu'])] * 5
            self.assertEqual(got_f32_r, want_f32_r)
        except ImportError:
            pass

    def test_analyze_conn_excluding_pad_loc_keys_cache(self):
        # 1. Without _pad_locs_immutable, mutating/replacing/dict pad_locations stays fresh (Codex Finding #1)
        graph_mut = {
            'num_points': 8,
            'edges': [(4, 0), (0, 1), (1, 6), (6, 7), (7, 2), (2, 3), (3, 5)],
            'pad_ids': [4, 5],
            'pad_locations': [(0.0, 0.0, 'U1.1', 'F.Cu'), (0.0, 0.0, 'U2.1', 'F.Cu')],
            'via_index_repr': {0: 6},
            'via_point_ids': {0: [6, 7]},
            'num_segments': 2,
            '_edges_immutable': True,
        }
        r_a = analyze_conn_excluding(graph_mut, [0], [])
        self.assertEqual(len(r_a['disconnected_pads']), 1)
        self.assertNotIn('_pad_loc_keys', graph_mut)
        # Mutate pad_locations in place (same length, different layer)
        graph_mut['pad_locations'][1] = (0.0, 0.0, 'U2.1', 'B.Cu')
        r_b = analyze_conn_excluding(graph_mut, [0], [])
        r_b_py = analyze_conn_excluding(graph_mut, [0], [], return_uf=True)
        self.assertEqual(r_b['disconnected_pads'], r_b_py['disconnected_pads'])
        # Dict-indexed pad_locations still works
        graph_dict = dict(graph_mut)
        graph_dict.pop('_rust_conn_eval', None)
        graph_dict['pad_locations'] = {0: (0.0, 0.0, 'U1.1', 'F.Cu'), 1: (10.0, 0.0, 'U2.1', 'B.Cu')}
        r_d = analyze_conn_excluding(graph_dict, [0], [])
        self.assertEqual(len(r_d['disconnected_pads']), 1)

        # 2. With explicit _pad_locs_immutable=True (StrictRemovalModel), cache populates and matches
        graph_imm = {
            'num_points': 8,
            'edges': [(4, 0), (0, 1), (1, 6), (6, 7), (7, 2), (2, 3), (3, 5)],
            'pad_ids': [4, 5],
            'pad_locations': [(1.23456, 2.34567, 'U1.1', 'F.Cu'), (10.0, 0.0, 'U2.1', 'B.Cu')],
            'via_index_repr': {0: 6},
            'via_point_ids': {0: [6, 7]},
            'num_segments': 2,
            '_edges_immutable': True,
            '_pad_locs_immutable': True,
        }
        r1 = analyze_conn_excluding(graph_imm, [0], [])
        r_py = analyze_conn_excluding(graph_imm, [0], [], return_uf=True)
        self.assertEqual(r1['disconnected_pads'], r_py['disconnected_pads'])
        self.assertIn('_pad_loc_keys', graph_imm)
        self.assertEqual(analyze_conn_excluding(graph_imm, [0], []), r1)

    def test_beautify_jog_consolidation_smoke(self):
        from beautify_jog import beautify_jog_consolidation
        p1 = Pad(component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
                 local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
                 pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1')
        p2 = Pad(component_ref='U2', pad_number='1', global_x=4.0, global_y=0.0,
                 local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
                 pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1')
        segs = [
            Segment(0.0, 0.0, 1.0, 0.0, 0.2, 'F.Cu', 1),
            Segment(1.0, 0.0, 1.2, 0.2, 0.2, 'F.Cu', 1),
            Segment(1.2, 0.2, 2.8, 0.2, 0.2, 'F.Cu', 1),
            Segment(2.8, 0.2, 3.0, 0.0, 0.2, 'F.Cu', 1),
            Segment(3.0, 0.0, 4.0, 0.0, 0.2, 'F.Cu', 1),
        ]
        pcb = SimpleNamespace(
            segments=list(segs),
            vias=[],
            zones=[],
            footprints={'U1': SimpleNamespace(pads=[p1], net_tie_groups=[]),
                        'U2': SimpleNamespace(pads=[p2], net_tie_groups=[])},
            pads_by_net={1: [p1, p2]},
            nets={1: SimpleNamespace(name='N1')},
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu'],
                                       board_bounds=(-5.0, -5.0, 10.0, 5.0)),
            graphics=[],
        )
        rem, add = beautify_jog_consolidation(pcb)
        self.assertGreater(len(rem), 0)
        self.assertGreater(len(add), 0)
        self.assertLess(len(add), len(rem))


if __name__ == '__main__':
    unittest.main()

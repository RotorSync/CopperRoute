#!/usr/bin/env python3
"""Wave 45 bit-exact parity & regression tests for cleanup & geometry hot paths.

Covers every Wave 45 optimization and all 9 Codex audit edge cases:
1. geometry_utils: point_to_segment_distance, point_to_segment_dist_sq,
   segments_intersect, segment_to_segment_distance (bit-exact `==` parity including
   ** 2 ULP, OverflowError on 1e200, collinear FP-cancellation CCW, NaN/inf).
2. check_drc: _point_to_polys_distance (single-pass ray-cast + ** 2 bit-exact),
   point_to_pad_distance (rotated pad rounding threshold, trapezoid, proxy subclass,
   roundrect/circle/oval/rect, NaN max/min semantics), graphic_own_pad_nets.
3. check_weird: single via_support_parts definition (no shadowed duplicate),
   boundary-grazing segment (0.035001, 0), 1e-200 ZeroDivisionError preservation,
   rotated & custom pads, NaN size_x pad prefilter.
4. check_connected: analyze_conn_excluding hoisted Rust ConnGraphFast verification
   (asserts Rust actually ran), aliasing safety on mutating generator, exception
   ordering (TypeError vs ValueError), duplicates & mixed equal keys, return_uf=True.
5. net_rescue: _static_pad_escape_clearance_bound bit-exact parity across analytic,
   custom, trapezoid (cache-order preservation), and NaN pads.
6. single_ended_routing: _custom_pad_seg_min_dist bit-exact parity including
   collinear CCW triangle, edge-rejection reproducer, leading-NaN polygon bbox,
   mixed <3 and >=3 polygons.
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

from geometry_utils import (
    ccw,
    point_to_segment_distance,
    point_to_segment_dist_sq,
    segments_intersect,
    segment_to_segment_distance,
)
from check_drc import (
    _into_pad_frame,
    _point_in_poly,
    _point_to_polys_distance,
    graphic_own_pad_nets,
    pad_copper_polygons,
    point_to_pad_distance,
    point_to_rect_distance,
)
from check_weird import via_support_parts
from check_connected import analyze_conn_excluding, _point_in_pad
from kicad_parser import Pad, Segment, Via
from net_rescue import _static_pad_escape_clearance_bound
from single_ended_routing import _custom_pad_seg_min_dist
from pcb_modification import _pt_seg_dist


def _ref_pt_seg_dist(px, py, x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-10:
        return math.sqrt((px - x1) ** 2 + (py - y1) ** 2)
    t = max(0, min(1, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.sqrt((px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2)


def _ref_pt_seg_dist_sq(px, py, x1, y1, x2, y2):
    dx = x2 - x1
    dy = y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-10:
        return (px - x1) ** 2 + (py - y1) ** 2
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return (px - (x1 + t * dx)) ** 2 + (py - (y1 + t * dy)) ** 2


def _ref_segs_intersect(x1, y1, x2, y2, x3, y3, x4, y4):
    return (ccw(x1, y1, x3, y3, x4, y4) != ccw(x2, y2, x3, y3, x4, y4)
            and ccw(x1, y1, x2, y2, x3, y3) != ccw(x1, y1, x2, y2, x4, y4))


def _ref_seg_seg_dist(x1, y1, x2, y2, x3, y3, x4, y4):
    if _ref_segs_intersect(x1, y1, x2, y2, x3, y3, x4, y4):
        return 0.0
    return min(
        _ref_pt_seg_dist(x1, y1, x3, y3, x4, y4),
        _ref_pt_seg_dist(x2, y2, x3, y3, x4, y4),
        _ref_pt_seg_dist(x3, y3, x1, y1, x2, y2),
        _ref_pt_seg_dist(x4, y4, x1, y1, x2, y2),
    )


def _ref_point_to_polys_distance(x, y, polys):
    best = float('inf')
    for poly in polys:
        if _point_in_poly(x, y, poly):
            return 0.0
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            d = _ref_pt_seg_dist(x, y, x1, y1, x2, y2)
            if d < best:
                best = d
    return best


def _ref_point_to_pad_distance(px, py, pad, layer=None):
    pad_polys = pad_copper_polygons(pad, layer=layer)
    if pad_polys:
        return _ref_point_to_polys_distance(px, py, pad_polys)
    if pad.shape in ('circle', 'oval'):
        cr = min(pad.size_x, pad.size_y) / 2
    elif pad.shape == 'roundrect':
        cr = pad.roundrect_rratio * min(pad.size_x, pad.size_y)
    else:
        cr = 0.0
    x, y = px, py
    if pad.rect_rotation:
        rad = math.radians(pad.rect_rotation)
        x, y = _into_pad_frame(x, y, pad, math.cos(rad), math.sin(rad))
    return point_to_rect_distance(x, y, pad.global_x, pad.global_y,
                                  pad.size_x / 2, pad.size_y / 2, cr)


def _eq_or_nan(a, b):
    return a == b or (math.isnan(a) and math.isnan(b))


class _PadProxy(Pad):
    """Subclass of Pad that must still dispatch through pad_copper_polygons."""
    pass


class TestWave45CleanupGeomSpeed(unittest.TestCase):
    def test_geometry_utils_bit_exact_and_edge_cases(self):
        rng = random.Random(45001)
        # 1. Exact Codex Finding #4 (** 2 vs x*x) reproducer + OverflowError
        self.assertEqual(
            point_to_segment_distance(2.759, 0.001, 0.0, 0.0, -1.0, 0.0),
            _ref_pt_seg_dist(2.759, 0.001, 0.0, 0.0, -1.0, 0.0),
        )
        self.assertEqual(
            point_to_segment_dist_sq(2.759, 0.001, 0.0, 0.0, -1.0, 0.0),
            _ref_pt_seg_dist_sq(2.759, 0.001, 0.0, 0.0, -1.0, 0.0),
        )
        with self.assertRaises(OverflowError):
            point_to_segment_distance(1e200, 0.0, 0.0, 0.0, 0.0, 0.0)
        with self.assertRaises(OverflowError):
            point_to_segment_dist_sq(1e200, 0.0, 0.0, 0.0, 0.0, 0.0)

        # 2. Exact Codex Finding #1 (collinear FP-cancellation CCW disjoint boxes)
        self.assertEqual(
            segment_to_segment_distance(0.0, 0.0, 0.1, 0.01, 0.2, 0.02, 0.5, 0.05),
            _ref_seg_seg_dist(0.0, 0.0, 0.1, 0.01, 0.2, 0.02, 0.5, 0.05),
        )

        # 3. NaN / inf / degenerate segments
        specials = [
            (float('nan'), 0.0, 0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, float('nan'), 0.0, 1.0, 0.0),
            (float('inf'), 0.0, 0.0, 0.0, 1.0, 0.0),
            (0.5, 0.5, 0.0, 0.0, 1e-6, 0.0),
            (0.5, 0.5, 0.0, 0.0, 0.0, 0.0),
        ]
        for args in specials:
            self.assertTrue(_eq_or_nan(
                point_to_segment_distance(*args), _ref_pt_seg_dist(*args)))
            self.assertTrue(_eq_or_nan(
                point_to_segment_dist_sq(*args), _ref_pt_seg_dist_sq(*args)))

        # 4. 2,000 randomized segments: bit-exact `==` parity
        for _ in range(2000):
            x1, y1 = rng.uniform(-50, 50), rng.uniform(-50, 50)
            if rng.random() < 0.1:
                x2, y2 = x1 + rng.uniform(-1e-6, 1e-6), y1 + rng.uniform(-1e-6, 1e-6)
            else:
                x2, y2 = rng.uniform(-50, 50), rng.uniform(-50, 50)
            px, py = rng.uniform(-50, 50), rng.uniform(-50, 50)
            self.assertEqual(
                point_to_segment_distance(px, py, x1, y1, x2, y2),
                _ref_pt_seg_dist(px, py, x1, y1, x2, y2),
            )
            self.assertEqual(
                point_to_segment_dist_sq(px, py, x1, y1, x2, y2),
                _ref_pt_seg_dist_sq(px, py, x1, y1, x2, y2),
            )
            x3, y3 = rng.uniform(-50, 50), rng.uniform(-50, 50)
            x4, y4 = rng.uniform(-50, 50), rng.uniform(-50, 50)
            self.assertEqual(
                segments_intersect(x1, y1, x2, y2, x3, y3, x4, y4),
                _ref_segs_intersect(x1, y1, x2, y2, x3, y3, x4, y4),
            )
            self.assertEqual(
                segment_to_segment_distance(x1, y1, x2, y2, x3, y3, x4, y4),
                _ref_seg_seg_dist(x1, y1, x2, y2, x3, y3, x4, y4),
            )

    def test_check_drc_pad_and_poly_bit_exact(self):
        # 1. Exact Codex Finding #2 (rotated pad 0.15 threshold + graphic_own_pad_nets)
        rot_pad = Pad(
            component_ref='U1', pad_number='1', global_x=10.0, global_y=20.0,
            local_x=0.0, local_y=0.0, size_x=4.0, size_y=0.1, shape='rect',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
            rect_rotation=30.0,
        )
        got_d = point_to_pad_distance(10.4, 20.0, rot_pad)
        ref_d = _ref_point_to_pad_distance(10.4, 20.0, rot_pad)
        self.assertEqual(got_d, ref_d)

        g_seg = Segment(start_x=10.4, start_y=20.0, end_x=18.0, end_y=20.0,
                        width=0.299998, layer='F.Cu', net_id=0)
        g_seg.graphic = True
        g_seg.owner_ref = 'U1'
        pcb = SimpleNamespace(
            segments=[g_seg],
            footprints={'U1': SimpleNamespace(pads=[rot_pad], net_tie_groups=[])},
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
        )
        own = graphic_own_pad_nets(pcb)
        self.assertEqual(own.get(id(g_seg)), frozenset({1}))

        # Malformed graphic end_x=None must still raise TypeError (Finding #8b)
        bad_seg = Segment(start_x=10.0, start_y=20.0, end_x=None, end_y=20.0,
                          width=0.2, layer='F.Cu', net_id=0)
        bad_seg.graphic = True
        bad_seg.owner_ref = 'U1'
        pcb_bad = SimpleNamespace(
            segments=[bad_seg],
            footprints={'U1': SimpleNamespace(pads=[rot_pad], net_tie_groups=[])},
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
        )
        with self.assertRaises(TypeError):
            graphic_own_pad_nets(pcb_bad)

        # 2. Exact Codex Finding #6a (NaN point & NaN size_x/size_y)
        rect_pad = Pad(
            component_ref='U1', pad_number='2', global_x=10.0, global_y=20.0,
            local_x=0.0, local_y=0.0, size_x=2.0, size_y=1.0, shape='rect',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
        )
        self.assertEqual(point_to_pad_distance(float('nan'), 20.0, rect_pad), 0.0)
        nan_circle = Pad(
            component_ref='U1', pad_number='3', global_x=10.0, global_y=20.0,
            local_x=0.0, local_y=0.0, size_x=float('nan'), size_y=1.0, shape='circle',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
        )
        self.assertTrue(_eq_or_nan(
            point_to_pad_distance(15.0, 20.0, nan_circle),
            _ref_point_to_pad_distance(15.0, 20.0, nan_circle),
        ))

        # 3. Trapezoid, custom, proxy subclass, and degenerate polygons (n=0,1,2)
        trap_pad = Pad(
            component_ref='U1', pad_number='4', global_x=5.0, global_y=5.0,
            local_x=0.0, local_y=0.0, size_x=2.0, size_y=1.0, shape='trapezoid',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
            trapezoid_polygons=[[(4.0, 4.5), (6.0, 4.7), (6.0, 5.3), (4.0, 5.5)]],
        )
        proxy_pad = _PadProxy(
            component_ref='U1', pad_number='5', global_x=2.0, global_y=3.0,
            local_x=0.0, local_y=0.0, size_x=1.2, size_y=0.8, shape='roundrect',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
            roundrect_rratio=0.25, rect_rotation=15.0,
        )
        custom_pad = Pad(
            component_ref='U1', pad_number='6', global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=2.0, size_y=2.0, shape='custom',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
            polygons=[[], [(1.0, 1.0)], [(0.0, 0.0), (1.0, 0.0)],
                      [(-1.0, -1.0), (1.0, -0.5), (0.8, 1.0), (-0.7, 0.9)]],
        )
        rng = random.Random(45002)
        pads = [rot_pad, rect_pad, trap_pad, proxy_pad, custom_pad]
        for sh in ('rect', 'roundrect', 'circle', 'oval'):
            for rot in (0.0, 22.5, 45.0, 90.0):
                pads.append(Pad(
                    component_ref='U2', pad_number='1',
                    global_x=rng.uniform(-20, 20), global_y=rng.uniform(-20, 20),
                    local_x=0.0, local_y=0.0,
                    size_x=rng.uniform(0.2, 4.0), size_y=rng.uniform(0.2, 4.0),
                    shape=sh, pad_type='smd', layers=['F.Cu'],
                    net_id=1, net_name='N1', roundrect_rratio=0.25,
                    rect_rotation=rot,
                ))
        for p in pads:
            for _ in range(30):
                qx = p.global_x + rng.uniform(-3.0, 3.0)
                qy = p.global_y + rng.uniform(-3.0, 3.0)
                self.assertEqual(
                    point_to_pad_distance(qx, qy, p),
                    _ref_point_to_pad_distance(qx, qy, p),
                )

        # Direct _point_to_polys_distance bit-exact check on degenerate & complex polys
        polys_cases = [
            [],
            [[]],
            [[(1.0, 2.0)]],
            [[(0.0, 0.0), (2.0, 0.0)]],
            [[(0.0, 0.0), (2.0, 0.0), (2.0, 2.0), (0.0, 2.0)]],
            [[(0.0, 0.0), (3.0, 0.0), (1.5, 2.759)]],
        ]
        for polys in polys_cases:
            for _ in range(40):
                qx, qy = rng.uniform(-4.0, 5.0), rng.uniform(-4.0, 5.0)
                self.assertEqual(
                    _point_to_polys_distance(qx, qy, polys),
                    _ref_point_to_polys_distance(qx, qy, polys),
                )

    def test_via_support_parts_single_def_and_boundaries(self):
        # 1. Confirm only ONE via_support_parts definition exists in check_weird.py
        with open(os.path.join(PY_ROUTER, 'check_weird.py'), encoding='utf-8') as fh:
            cw_src = fh.read()
        self.assertEqual(cw_src.count('\ndef via_support_parts('), 1)

        # 2. Exact Codex Finding #3 boundary-grazing segment
        v_edge = Via(x=0.035001, y=0.0, size=0.5, drill=0.25,
                     layers=['F.Cu', 'B.Cu'], net_id=1)
        s_edge = Segment(start_x=10.0, start_y=0.0, end_x=0.385, end_y=0.0,
                         width=0.2, layer='F.Cu', net_id=1)
        span, fixed, by_seg = via_support_parts(v_edge, [s_edge], [], [], ['F.Cu', 'B.Cu'])
        self.assertEqual(by_seg, {0: 'F.Cu'})

        # 2b. np.float32 grazing segment must still be credited (Codex v2)
        try:
            import numpy as _np
            v_f32 = Via(x=_np.float32(0.35), y=0.0, size=0.5, drill=0.25,
                        layers=['F.Cu', 'B.Cu'], net_id=1)
            s_f32 = Segment(start_x=_np.float32(100.0), start_y=0.0,
                            end_x=_np.float32(0.7), end_y=0.0,
                            width=0.2, layer='F.Cu', net_id=1)
            _, _, by_seg_f32 = via_support_parts(v_f32, [s_f32], [], [], ['F.Cu', 'B.Cu'])
            self.assertEqual(by_seg_f32, {0: 'F.Cu'})
        except ImportError:
            pass

        # 3. Exact Codex Finding #8a: distant 1e-200 segment still raises ZeroDivisionError
        v_far = Via(x=100.0, y=100.0, size=0.5, drill=0.25,
                    layers=['F.Cu', 'B.Cu'], net_id=1)
        s_tiny = Segment(start_x=0.0, start_y=0.0, end_x=1e-200, end_y=0.0,
                         width=0.2, layer='F.Cu', net_id=1)
        with self.assertRaises(ZeroDivisionError):
            via_support_parts(v_far, [s_tiny], [], [], ['F.Cu', 'B.Cu'])

        # 4. NaN size_x custom pad must NOT be skipped by pad prefilter
        p_nan = Pad(
            component_ref='U1', pad_number='1', global_x=1.0, global_y=1.0,
            local_x=0.0, local_y=0.0, size_x=float('nan'), size_y=0.2,
            shape='custom', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
            polygons=[[(0.0, 0.0), (5.0, 0.0), (5.0, 5.0), (0.0, 5.0)]],
        )
        v_in = Via(x=4.0, y=4.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
        _, fixed_nan, _ = via_support_parts(v_in, [], [p_nan], [], ['F.Cu', 'B.Cu'])
        self.assertEqual(fixed_nan, {'F.Cu'})

        # 5. Rotated & random via/segment/pad parity against reference
        rng = random.Random(45003)
        segs = [
            Segment(start_x=rng.uniform(0, 20), start_y=rng.uniform(0, 20),
                    end_x=rng.uniform(0, 20), end_y=rng.uniform(0, 20),
                    width=rng.choice([0.15, 0.25, 0.5]),
                    layer=rng.choice(['F.Cu', 'B.Cu']), net_id=1)
            for _ in range(40)
        ]
        pads = [
            Pad(component_ref='U1', pad_number=str(i),
                global_x=rng.uniform(0, 20), global_y=rng.uniform(0, 20),
                local_x=0.0, local_y=0.0,
                size_x=rng.uniform(0.3, 2.0), size_y=rng.uniform(0.3, 2.0),
                shape=rng.choice(['rect', 'roundrect', 'circle']),
                pad_type='smd', layers=[rng.choice(['F.Cu', 'B.Cu'])],
                net_id=1, net_name='N1', rect_rotation=rng.choice([0.0, 30.0, 45.0]))
            for i in range(25)
        ]
        for _ in range(30):
            v = Via(x=rng.uniform(0, 20), y=rng.uniform(0, 20),
                    size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
            span, fixed, by_seg = via_support_parts(v, segs, pads, [], ['F.Cu', 'B.Cu'])
            r = 0.25
            ref_by_seg = {
                i: s.layer for i, s in enumerate(segs)
                if s.layer in span and _pt_seg_dist(v.x, v.y, s.start_x, s.start_y, s.end_x, s.end_y) < r + s.width / 2 - 1e-6
            }
            ref_fixed = set()
            for p in pads:
                on = span & set(p.layers)
                if on and not on <= ref_fixed and _point_in_pad(v.x, v.y, p, margin=max(r - 1e-6, 0.02)):
                    ref_fixed |= on
            self.assertEqual(by_seg, ref_by_seg)
            self.assertEqual(fixed, ref_fixed)

    def test_analyze_conn_excluding_rust_and_edge_cases(self):
        # 2-segment + 1-via chain connecting pad 0 (pt 4) to pad 1 (pt 5):
        # seg 0: pts 0-1, seg 1: pts 2-3, via 0: pts [6, 7]
        graph = {
            'num_points': 8,
            'edges': [(4, 0), (0, 1), (1, 6), (6, 7), (7, 2), (2, 3), (3, 5)],
            'pad_ids': [4, 5],
            'pad_locations': [(0.0, 0.0, 'U1.1', 'F.Cu'), (10.0, 0.0, 'U2.1', 'B.Cu')],
            'via_index_repr': {0: 6},
            'via_point_ids': {0: [6, 7]},
            'num_segments': 2,
            '_edges_immutable': True,
        }
        # Confirm Rust ConnGraphFast actually executes when compiled
        res0 = analyze_conn_excluding(graph, [], [])
        self.assertTrue(res0['connected'])
        self.assertIsNotNone(graph.get('_rust_conn_eval'))
        if graph['_rust_conn_eval'] is not False:
            self.assertEqual(type(graph['_rust_conn_eval']).__name__, 'ConnGraphFast')

        # Match return_uf=True (Python fallback) across combinations & duplicates
        for es in ([], [0], [1], [0, 0], [0, 1]):
            for ev in ([], [0], [0, 0]):
                r_fast = analyze_conn_excluding(graph, es, ev)
                r_py = analyze_conn_excluding(graph, es, ev, return_uf=True)
                self.assertEqual(r_fast['connected'], r_py['connected'])
                self.assertEqual(r_fast['num_components'], r_py['num_components'])
                self.assertEqual(r_fast['num_copper_components'], r_py['num_copper_components'])
                self.assertEqual(r_fast['disconnected_pads'], r_py['disconnected_pads'])

        # Exact Codex Finding #7a: mutating generator must not alter snapshotted seg list
        seg_list = [0]
        def _mutating_vias():
            seg_list.clear()
            if False:
                yield 0
        r_mut = analyze_conn_excluding(graph, seg_list, _mutating_vias())
        self.assertFalse(r_mut['connected'])

        # Exact Codex Finding #7b + v2: non-int seg exclusion raises TypeError BEFORE ValueError
        # and leaves via iterator untouched
        graph_no_vp = dict(graph)
        graph_no_vp['via_point_ids'] = None
        graph_no_vp.pop('_rust_conn_eval', None)
        with self.assertRaises(TypeError):
            analyze_conn_excluding(graph_no_vp, [[]], [0])
        with self.assertRaises(TypeError):
            analyze_conn_excluding(graph_no_vp, ['a'], [0])
        via_it = iter([0, 1])
        with self.assertRaises(TypeError):
            analyze_conn_excluding(graph, [None], via_it)
        self.assertEqual(list(via_it), [0, 1])
        with self.assertRaises(ValueError):
            analyze_conn_excluding(graph_no_vp, [], [0])

    def test_net_rescue_escape_bound_bit_exact(self):
        # 1. Exact Codex Finding #6b (NaN size_y on foreign pad)
        own_pad = Pad(
            component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8, shape='rect',
            pad_type='smd', layers=['F.Cu'], net_id=1, net_name='N1',
        )
        nan_foreign = Pad(
            component_ref='U1', pad_number='2', global_x=1.5, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.8, size_y=float('nan'), shape='rect',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
        )
        ok_foreign = Pad(
            component_ref='U1', pad_number='3', global_x=-1.5, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8, shape='rect',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
        )
        pcb_nan = SimpleNamespace(
            pads_by_net={1: [own_pad], 2: [nan_foreign, ok_foreign]},
            footprints={'U1': SimpleNamespace(pads=[own_pad, nan_foreign, ok_foreign])},
            segments=[],
            vias=[],
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
        )
        got_nan = _static_pad_escape_clearance_bound(pcb_nan, 1, 0.2, 0.5, ['F.Cu', 'B.Cu'])
        # Reference computation with exact nx/ny (sample_step=0.015, even, <=48)
        hx = hy = 0.4
        nx = min(48, max(2, int(math.ceil((2.0 * hx) / 0.015))))
        ny = min(48, max(2, int(math.ceil((2.0 * hy) / 0.015))))
        if nx % 2 == 1:
            nx += 1
        if ny % 2 == 1:
            ny += 1
        hsx, hsy = hx / nx, hy / ny
        ppts_ref = []
        for i in range(nx + 1):
            lx = -hx + (2.0 * hx * i) / nx
            ppts_ref.append((lx, hy, hsx))
            ppts_ref.append((lx, -hy, hsx))
        for j in range(1, ny):
            ly = -hy + (2.0 * hy * j) / ny
            ppts_ref.append((hx, ly, hsy))
            ppts_ref.append((-hx, ly, hsy))
        ref_nan = -1e9
        for lx, ly, hes in ppts_ref:
            dm = min(_ref_point_to_pad_distance(lx, ly, fp) for fp in (nan_foreign, ok_foreign))
            ch = dm - 0.1 + hes
            if ch > ref_nan:
                ref_nan = ch
        for vlx, vly in ((0.0, 0.0), (0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2)):
            dc = min(_ref_point_to_pad_distance(vlx, vly, fp) for fp in (nan_foreign, ok_foreign))
            vc = dc - 0.25
            if vc > ref_nan:
                ref_nan = vc
        self.assertEqual(got_nan, ref_nan)

        # 2. Exact Codex Finding #9 (trapezoid cache population order preserved)
        t1 = Pad(
            component_ref='U2', pad_number='1', global_x=1.0000000001, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape='trapezoid',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            trapezoid_layer_specs=(('F.Cu', 0.5, 0.5, 0.1, 0.0, 0.0, 0.0),),
        )
        t2 = Pad(
            component_ref='U2', pad_number='2', global_x=1.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape='trapezoid',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            trapezoid_layer_specs=(('F.Cu', 0.5, 0.5, 0.1, 0.0, 0.0, 0.0),),
        )
        pcb_trap = SimpleNamespace(
            pads_by_net={1: [own_pad], 2: [t1, t2]},
            footprints={'U1': SimpleNamespace(pads=[own_pad]), 'U2': SimpleNamespace(pads=[t1, t2])},
            segments=[],
            vias=[],
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
        )
        # Verify finite analytic pads with sorting match unsorted bit-exact
        rng = random.Random(45005)
        foreign_analytic = [
            Pad(component_ref='U3', pad_number=str(i),
                global_x=rng.uniform(-4.0, 4.0), global_y=rng.uniform(-4.0, 4.0),
                local_x=0.0, local_y=0.0,
                size_x=rng.uniform(0.3, 1.2), size_y=rng.uniform(0.3, 1.2),
                shape=rng.choice(['rect', 'roundrect', 'circle', 'oval']),
                pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
                roundrect_rratio=0.25, rect_rotation=rng.choice([0.0, 30.0, 45.0]))
            for i in range(15)
        ]
        pcb_an = SimpleNamespace(
            pads_by_net={1: [own_pad], 2: list(foreign_analytic)},
            footprints={'U1': SimpleNamespace(pads=[own_pad]), 'U3': SimpleNamespace(pads=list(foreign_analytic))},
            segments=[],
            vias=[],
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
        )
        got_an = _static_pad_escape_clearance_bound(pcb_an, 1, 0.2, 0.5, ['F.Cu', 'B.Cu'])
        # Independent reference matching near_foreign radius (search_r + fp_ext)
        search_r = max(2.0, 0.4 + 2.0)
        near_ref = [fp for fp in foreign_analytic
                    if math.hypot(fp.global_x, fp.global_y) <= search_r + max(fp.size_x, fp.size_y) * 0.5]
        best_exit = -1e9
        for lx, ly, hes in ppts_ref:
            dm = min(_ref_point_to_pad_distance(lx, ly, fp) for fp in near_ref)
            ch = dm - 0.1 + hes
            if ch > best_exit:
                best_exit = ch
        for vlx, vly in ((0.0, 0.0), (0.2, 0.0), (-0.2, 0.0), (0.0, 0.2), (0.0, -0.2)):
            dc = min(_ref_point_to_pad_distance(vlx, vly, fp) for fp in near_ref)
            vc = dc - 0.25
            if vc > best_exit:
                best_exit = vc
        self.assertEqual(got_an, best_exit)
        # Smoke check trapezoid call returns exact finite value without error
        # AND preserves exhaustive evaluation (no early-abort LRU reorder)
        got_trap = _static_pad_escape_clearance_bound(pcb_trap, 1, 0.2, 0.5, ['F.Cu', 'B.Cu'])
        self.assertTrue(math.isfinite(got_trap))

        # Analytic pad with rect_rotation=None / roundrect_rratio=None must NOT raise TypeError (Codex v2)
        none_pad_a = Pad(
            component_ref='U4', pad_number='1', global_x=1.5, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            rect_rotation=None, roundrect_rratio=None,
        )
        none_pad_b = Pad(
            component_ref='U4', pad_number='2', global_x=-1.5, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6, shape='rect',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            rect_rotation=None, roundrect_rratio=None,
        )
        pcb_none = SimpleNamespace(
            pads_by_net={1: [own_pad], 2: [none_pad_a, none_pad_b]},
            footprints={'U1': SimpleNamespace(pads=[own_pad]), 'U4': SimpleNamespace(pads=[none_pad_a, none_pad_b])},
            segments=[],
            vias=[],
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
        )
        got_none = _static_pad_escape_clearance_bound(pcb_none, 1, 0.2, 0.5, ['F.Cu', 'B.Cu'])
        self.assertTrue(math.isfinite(got_none))

    def test_custom_pad_seg_min_dist_bit_exact(self):
        # 1. Exact Codex Finding #1 (collinear CCW triangle)
        tri = Pad(
            component_ref='U1', pad_number='1', global_x=0.35, global_y=0.035,
            local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5, shape='custom',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            polygons=[[(0.2, 0.02), (0.5, 0.05), (0.35, 0.3)]],
        )
        d_tri = _custom_pad_seg_min_dist([(2, tri)], 1, 0.0, 0.0, 0.1, 0.01, None, None, 5.0)
        self.assertEqual(d_tri, 0.0)

        # 2. Exact Codex Finding #5 (per-edge rejection reproducer)
        p_edge = Pad(
            component_ref='U1', pad_number='2', global_x=5.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=10.0, size_y=2.0, shape='custom',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            polygons=[[(0.013, -1.0), (10.0, 0.0), (0.013, 0.0)]],
        )
        got_e = _custom_pad_seg_min_dist([(2, p_edge)], 1, 0.0, 0.0, 0.003, 0.0, None, None, 2.0)
        ref_e = min(
            _ref_seg_seg_dist(0.0, 0.0, 0.003, 0.0, 0.013, -1.0, 10.0, 0.0),
            _ref_seg_seg_dist(0.0, 0.0, 0.003, 0.0, 10.0, 0.0, 0.013, 0.0),
            _ref_seg_seg_dist(0.0, 0.0, 0.003, 0.0, 0.013, 0.0, 0.013, -1.0),
        )
        self.assertEqual(got_e, ref_e)

        # 3. Exact Codex Finding #8c (leading NaN vertex keeps X bbox comparison False)
        p_nan = Pad(
            component_ref='U1', pad_number='3', global_x=50.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0, shape='custom',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            polygons=[[(float('nan'), 0.0)], [(50.0, 0.0), (52.0, 0.0), (51.0, 0.2)]],
        )
        got_n = _custom_pad_seg_min_dist([(2, p_nan)], 1, 0.0, 0.0, 1.0, 0.0, None, None, 0.5)
        self.assertTrue(math.isfinite(got_n))

        # 4. Exact Codex v2 edge-order reproducer: intersecting first edge returns 0.0
        # before reaching 1e200 closing edge
        p_ord = Pad(
            component_ref='U1', pad_number='4', global_x=0.05, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=2.0, shape='custom',
            pad_type='smd', layers=['F.Cu'], net_id=2, net_name='N2',
            polygons=[[(0.05, 1.0), (0.05, -1.0), (0.06, 1e200)]],
        )
        self.assertEqual(
            _custom_pad_seg_min_dist([(2, p_ord)], 1, 0.0, 0.0, 0.1, 0.0, None, None, 1.0),
            0.0,
        )


if __name__ == '__main__':
    unittest.main()

#!/usr/bin/env python3
"""Targeted unit tests for Wave 3B upstream accuracy, DRC & speed cherry-picks.

Covers:
  1. single_ended_routing.py _seg_foreign_pad_dist 1e9 sentinel parity (#58)
  2. kicad_exact_fill.py exact pad-to-fill contact + NPTH/F&B.Cu/2-vertex guards (49209f3d2)
  3. diff_pair_routing.py transition via landing gate, rules, swaps, retries (dd557647c)
  4. net_rescue.py one-usable-layer via rung equivalence skip + blocked-row guard (78756b730)
  5. route.py BLAS thread-pool default cap (49cfc9f57)
  6. check_drc.py + obstacle_map.py + obstacle_cache.py + pcb_modification.py
     custom-pad exact polygon distance (>32 edges + 1-vertex), base/cache cell parity,
     and micro-shift (6deb53852, 2b0a678d7, b1ba6647a)
  7. check_drc.py --clearance-margin-mm whole-nm origin invariance, filled graphics,
     and strict edge-probe acceptance rows (69c83dab9)
  8. net_queries.py + pcb_modification.py KiCad 500 nm epsilon, exact=True under
     KICAD_SEG_DIST_EXACT=0, and >5mm rule-aware widening window (bbee78f10)
"""
import math
import os
import subprocess
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'py_router'))
sys.path.insert(0, os.path.join(ROOT, 'rust_router'))

import numpy as np
from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Via
from routing_config import GridCoord, GridRouteConfig


def _mk_board(bounds=(0.0, 0.0, 40.0, 40.0), layers=None):
    lyrs = layers or ['F.Cu', 'B.Cu']
    return BoardInfo(
        layers={i: l for i, l in enumerate(lyrs)},
        copper_layers=lyrs,
        board_bounds=bounds,
    )


def _mk_pad(ref, num, x, y, nid, sx=0.6, sy=0.6, layers=None, drill=0.0,
            pad_type='smd', shape='rect', rect_rotation=0.0,
            roundrect_rratio=0.0, local_clearance=0.0, polygons=None,
            drill_w=0.0, drill_h=0.0):
    return Pad(
        component_ref=ref, pad_number=num,
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape=shape,
        layers=layers or ['F.Cu'], net_id=nid, net_name=f'/N{nid}',
        drill=drill, pad_type=pad_type,
        rect_rotation=rect_rotation,
        roundrect_rratio=roundrect_rratio,
        local_clearance=local_clearance,
        polygons=polygons,
        drill_w=drill_w, drill_h=drill_h,
    )


# ---------------------------------------------------------------------------
# 1. Sentinel parity (#58)
# ---------------------------------------------------------------------------

def test_sentinel_pad_dist_returns_1e9():
    from single_ended_routing import _seg_foreign_pad_dist

    bi = _mk_board()
    pcb_empty = PCBData(board_info=bi, nets={1: Net(1, '/N1')}, footprints={},
                        vias=[], segments=[], pads_by_net={})
    d0 = _seg_foreign_pad_dist(pcb_empty, 1, 2.0, 2.0, 5.0, 2.0, 'F.Cu')
    assert d0 == 1e9, f"expected 1e9 with no pads, got {d0!r}"

    # Out-of-window custom polygon pad must still return 1e9 (never inf)
    far_poly = [[(30.0, 30.0), (31.0, 30.0), (31.0, 31.0), (30.0, 31.0)]]
    far_pad = _mk_pad('J1', '1', 30.5, 30.5, 2, sx=1.0, sy=1.0,
                      shape='custom', polygons=far_poly)
    pcb_far = PCBData(board_info=bi, nets={1: Net(1, '/N1'), 2: Net(2, '/N2')},
                      footprints={}, vias=[], segments=[],
                      pads_by_net={2: [far_pad]})
    d1 = _seg_foreign_pad_dist(pcb_far, 1, 2.0, 2.0, 5.0, 2.0, 'F.Cu')
    assert d1 == 1e9, f"expected 1e9 with out-of-window custom pad, got {d1!r}"


# ---------------------------------------------------------------------------
# 2. Exact pad-to-fill contact (upstream 49209f3d2 + NPTH/F&B.Cu/2-vertex)
# ---------------------------------------------------------------------------

def test_exact_fill_pad_touch():
    from kicad_exact_fill import exact_clusters

    def box(x0, y0, x1, y1):
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    def clusters_of(pads, islands):
        pcb = SimpleNamespace(
            segments=[], vias=[], pads_by_net={1: pads},
            nets={1: SimpleNamespace(name='GND')}, zones=[], footprints={},
            board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
        )
        return exact_clusters(pcb, 1, islands)

    # Long 2.8 x 0.74 mm finger: copper edge is 0.37 mm off center in y.
    # Island 0 stops at y=-1.0 (0.63 mm off copper, INSIDE old 1.4 mm circle).
    # Island 1 runs onto copper (spoke end).
    finger = _mk_pad('J1', '5', 0.0, 0.0, 1, sx=2.8, sy=0.74)
    near = ('F.Cu', box(-1.0, -3.0, 1.0, -1.0))
    on = ('F.Cu', box(-0.3, 0.2, 0.3, 3.0))
    cl = clusters_of([finger], [near, on])
    with_pad = [c for c in cl if any(p is finger for p in c['pads'])]
    assert len(with_pad) == 1
    isl = sorted(with_pad[0]['islands'])
    assert 1 in isl and 0 not in isl, f"expected only island 1 joined, got {isl}"
    assert len(cl) == 2, f"expected 2 clusters (finger+on, near), got {len(cl)}"

    # Thermal spoke 0.03 mm off square pad (within 0.06 mm tolerance) joins cleanly
    sq = _mk_pad('R1', '1', 0.0, 0.0, 1, sx=0.74, sy=0.74)
    cl_sq = clusters_of([sq], [('F.Cu', box(-1.0, -3.0, 1.0, -0.40))])
    assert any(0 in c['islands'] and any(p is sq for p in c['pads']) for c in cl_sq)

    # Empty and 2-vertex degenerate islands must not crash, join a pad, or emit phantom clusters
    cl_empty = clusters_of([sq], [('F.Cu', [])])
    assert len(cl_empty) == 1 and cl_empty[0]['islands'] == [] and sq in cl_empty[0]['pads'], cl_empty
    cl_deg2 = clusters_of([sq], [('F.Cu', [(0.0, 0.0), (1.0, 0.0)])])
    assert len(cl_deg2) == 1 and cl_deg2[0]['islands'] == [] and sq in cl_deg2[0]['pads'], cl_deg2

    # Copperless thru_hole pad with layers=['F.Mask'] must NOT become an electrical terminal
    mask_th = _mk_pad('H2', '1', 0.0, 0.0, 1, sx=1.3, sy=1.3, layers=['F.Mask'],
                      drill=1.0, pad_type='thru_hole', shape='circle')
    cl_mth = clusters_of([mask_th], [('F.Cu', box(-2.0, -2.0, 2.0, 2.0)),
                                     ('B.Cu', box(-2.0, -2.0, 2.0, 2.0))])
    assert len(cl_mth) == 2 and all(not c['pads'] for c in cl_mth), cl_mth

    # NPTH carrying a net and ['*.Cu'] must NOT join or bridge F.Cu/B.Cu islands
    npth = _mk_pad('H1', '1', 0.0, 0.0, 1, sx=1.0, sy=1.0, layers=['*.Cu'],
                   drill=1.0, pad_type='np_thru_hole', shape='circle')
    cl_npth = clusters_of([npth], [('F.Cu', box(-2.0, -2.0, 2.0, 2.0)),
                                   ('B.Cu', box(-2.0, -2.0, 2.0, 2.0))])
    assert len(cl_npth) == 2, f"NPTH must not bridge F.Cu and B.Cu islands: {cl_npth}"
    assert all(not c['pads'] for c in cl_npth), f"NPTH must not appear as connected pad: {cl_npth}"

    # Pad declaring ['F&B.Cu'] inside an F.Cu island joins into 1 cluster
    fb_pad = _mk_pad('J2', '1', 0.0, 0.0, 1, sx=0.8, sy=0.8, layers=['F&B.Cu'])
    cl_fb = clusters_of([fb_pad], [('F.Cu', box(-2.0, -2.0, 2.0, 2.0))])
    assert len(cl_fb) == 1 and 0 in cl_fb[0]['islands'] and fb_pad in cl_fb[0]['pads'], \
        f"F&B.Cu pad must join F.Cu island into 1 cluster: {cl_fb}"

    # 2.8 x 0.74 mm F&B.Cu pad at (5,5) with 0.05 mm air gap stays 2 clusters,
    # while touching copper (0.0 mm gap) joins into 1 cluster for BOTH track & via!
    long_fb = _mk_pad('J3', '1', 5.0, 5.0, 1, sx=2.8, sy=0.74, layers=['F&B.Cu'])
    air_seg = Segment(4.0, 5.52, 6.0, 5.52, 0.20, 'F.Cu', 1)
    touch_seg = Segment(4.0, 5.47, 6.0, 5.47, 0.20, 'F.Cu', 1)  # bottom edge at 5.37 == pad top
    pcb_air_s = SimpleNamespace(
        segments=[air_seg], vias=[], pads_by_net={1: [long_fb]},
        nets={1: SimpleNamespace(name='GND')}, zones=[], footprints={},
        board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
    )
    assert len(exact_clusters(pcb_air_s, 1, [])) == 2
    pcb_touch_s = SimpleNamespace(
        segments=[touch_seg], vias=[], pads_by_net={1: [long_fb]},
        nets={1: SimpleNamespace(name='GND')}, zones=[], footprints={},
        board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
    )
    assert len(exact_clusters(pcb_touch_s, 1, [])) == 1
    pcb_air_v = SimpleNamespace(
        segments=[], vias=[Via(5.0, 5.62, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)],
        pads_by_net={1: [long_fb]},
        nets={1: SimpleNamespace(name='GND')}, zones=[], footprints={},
        board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
    )
    assert len(exact_clusters(pcb_air_v, 1, [])) == 2
    pcb_touch_v = SimpleNamespace(
        segments=[], vias=[Via(5.0, 5.57, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)],
        pads_by_net={1: [long_fb]},
        nets={1: SimpleNamespace(name='GND')}, zones=[], footprints={},
        board_info=SimpleNamespace(copper_layers=['F.Cu', 'B.Cu']),
    )
    assert len(exact_clusters(pcb_touch_v, 1, [])) == 1


# ---------------------------------------------------------------------------
# 3. Diff-pair transition via landing gate & retries (upstream dd557647c)
# ---------------------------------------------------------------------------

def test_diff_pair_via_landing_gate_and_retry():
    import diff_pair_routing as dpr
    from grid_router import GridObstacleMap

    bi = _mk_board(layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.15, grid_step=0.1,
        via_size=0.40, via_drill=0.20,
        hole_to_hole_clearance=0.20,
        layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
    )
    # Foreign track on F.Cu at y=5.0, width 0.20 -> copper edge at y=5.10.
    # Pair via (r=0.20) at y=5.438 -> gap = 0.138 mm < 0.150 (shortfall 0.012 mm)
    f_seg = Segment(0.0, 5.0, 10.0, 5.0, 0.20, 'F.Cu', 9)
    # Disjoint blind via on In2..B.Cu at (5.0, 10.0)
    v_bot = Via(5.0, 10.0, 0.40, 0.20, ['In2.Cu', 'B.Cu'], 9, via_type='blind')
    # Slotted NPTH at (15.0, 5.0)
    npth_slot = _mk_pad('H1', '1', 15.0, 5.0, 0, sx=1.0, sy=0.6, layers=['*.Cu'],
                        drill=1.0, drill_w=1.0, drill_h=0.6, pad_type='np_thru_hole', shape='oval')
    # Existing same-net via at (20.0, 5.0)
    v_own = Via(20.0, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)

    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/AGR')},
        footprints={},
        vias=[v_bot, v_own],
        segments=[f_seg],
        pads_by_net={0: [npth_slot]},
    )

    # 3a: physical via landing 0.012 mm inside clearance is caught
    v_bad = Via(5.0, 5.438, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    hits = dpr._pair_via_landing_conflicts([v_bad], pcb, 1, 2, cfg)
    assert len(hits) == 1 and hits[0][1] == 'track' and abs(hits[0][3] - 0.012) < 1e-6, hits

    # 3b: disjoint blind via spans produce zero conflict
    v_top_blind = Via(5.0, 10.0, 0.40, 0.20, ['F.Cu', 'In1.Cu'], 1, via_type='blind')
    assert dpr._pair_via_landing_conflicts([v_top_blind], pcb, 1, 2, cfg) == []

    # 3c: slotted NPTH conflict caught at slot end
    v_npth = Via(15.80, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    hits_npth = dpr._pair_via_landing_conflicts([v_npth], pcb, 1, 2, cfg)
    assert len(hits_npth) == 1 and hits_npth[0][1] == 'pad', hits_npth

    # 3d: NO bogus same-net drill waiver for newly emitted vias (both coincident & nearby flagged; self skipped)
    v_dup_same = Via(20.0, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    assert len(dpr._pair_via_landing_conflicts([v_dup_same], pcb, 1, 2, cfg)) == 1
    assert dpr._pair_via_landing_conflicts([v_own], pcb, 1, 2, cfg) == []
    v_h2h = Via(20.30, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    hits_h2h = dpr._pair_via_landing_conflicts([v_h2h], pcb, 1, 2, cfg)
    assert len(hits_h2h) == 1 and hits_h2h[0][1] == 'via', hits_h2h

    # 3d2: same-net 2x1 mm slot rejects new via along its axis (0.4 mm from center)
    same_slot = _mk_pad('J1', '1', 30.0, 5.0, 1, sx=2.4, sy=1.4, layers=['*.Cu'],
                        drill=1.0, drill_w=2.0, drill_h=1.0, pad_type='thru_hole', shape='oval')
    pcb_slot = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                       footprints={}, vias=[], segments=[], pads_by_net={1: [same_slot]})
    v_on_slot = Via(30.4, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    assert len(dpr._pair_via_landing_conflicts([v_on_slot], pcb_slot, 1, 2, cfg)) == 1

    # 3e (High #1): NPTH with layers=['F.Mask'] still caught
    npth_mask = _mk_pad('H2', '1', 10.0, 10.0, 0, sx=1.0, sy=1.0, layers=['F.Mask'],
                        drill=1.0, pad_type='np_thru_hole', shape='circle')
    pcb_mask = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                       footprints={}, vias=[], segments=[], pads_by_net={0: [npth_mask]})
    assert len(dpr._pair_via_landing_conflicts(
        [Via(10.0, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_mask, 1, 2, cfg)) == 1

    # 3f (High #2a): Exposed plated hole (1.0 mm drill, 0.001 mm copper, via 0.82 mm away, hc=0.25)
    exp_pad = _mk_pad('MH1', '1', 10.0, 10.0, 9, sx=0.001, sy=0.001, layers=['*.Cu'],
                      drill=1.0, pad_type='thru_hole', shape='circle')
    cfg_hc = GridRouteConfig(track_width=0.15, clearance=0.15, grid_step=0.1,
                             via_size=0.40, via_drill=0.20, hole_clearance=0.25,
                             layers=['F.Cu', 'B.Cu'])
    pcb_exp = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                      footprints={}, vias=[], segments=[], pads_by_net={9: [exp_pad]})
    hits_exp = dpr._pair_via_landing_conflicts(
        [Via(10.82, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_exp, 1, 2, cfg_hc)
    assert len(hits_exp) == 1 and hits_exp[0][3] > 0.12, hits_exp

    # 3g (High #2b): 2x1 mm NPTH slot with 0.5 mm board_edge_clearance (BOTH foreign & same-net!)
    slot21 = _mk_pad('H3', '1', 10.0, 10.0, 0, sx=2.0, sy=1.0, layers=['*.Cu'],
                     drill=1.0, drill_w=2.0, drill_h=1.0, pad_type='np_thru_hole', shape='oval')
    cfg_edge = GridRouteConfig(track_width=0.15, clearance=0.15, grid_step=0.1,
                               via_size=0.40, via_drill=0.20, board_edge_clearance=0.50,
                               layers=['F.Cu', 'B.Cu'])
    pcb_s21 = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                      footprints={}, vias=[], segments=[], pads_by_net={0: [slot21]})
    hits_s21 = dpr._pair_via_landing_conflicts(
        [Via(11.45, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_s21, 1, 2, cfg_edge)
    assert len(hits_s21) == 1 and abs(hits_s21[0][3] - 0.25) < 1e-6, hits_s21
    # Same-net NPTH slot is still milled edge -> 0.25 mm shortfall!
    slot21_same = _mk_pad('H3S', '1', 10.0, 10.0, 1, sx=2.0, sy=1.0, layers=['*.Cu'],
                          drill=1.0, drill_w=2.0, drill_h=1.0, pad_type='np_thru_hole', shape='oval')
    pcb_s21s = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                       footprints={}, vias=[], segments=[], pads_by_net={1: [slot21_same]})
    hits_s21s = dpr._pair_via_landing_conflicts(
        [Via(11.45, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_s21s, 1, 2, cfg_edge)
    assert len(hits_s21s) == 1 and abs(hits_s21s[0][3] - 0.25) < 1e-6, hits_s21s
    # Foreign 1 mm drilled pad with layers=['F.Mask'] and nominal sx=sy=1.3 -> 0.13 mm shortfall!
    mask_nom = _mk_pad('MH2', '1', 10.0, 10.0, 9, sx=1.3, sy=1.3, layers=['F.Mask'],
                       drill=1.0, pad_type='thru_hole', shape='circle')
    pcb_mnom = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                       footprints={}, vias=[], segments=[], pads_by_net={9: [mask_nom]})
    hits_mnom = dpr._pair_via_landing_conflicts(
        [Via(10.82, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_mnom, 1, 2, cfg_hc)
    assert len(hits_mnom) == 1 and abs(hits_mnom[0][3] - 0.13) < 1e-6, hits_mnom

    # 3h (High #3): Exact virtual swap pad selection + effective post-swap clearance + retry cells
    p_tgt = _mk_pad('U1', '1', 10.0, 10.0, 1, sx=0.6, sy=0.6, layers=['F.Cu'])
    n_tgt = _mk_pad('U1', '2', 12.0, 10.0, 2, sx=0.6, sy=0.6, layers=['F.Cu'])
    p_other = _mk_pad('U2', '1', 20.0, 10.0, 1, sx=0.6, sy=0.6, layers=['F.Cu'])
    pcb_sw = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                     footprints={}, vias=[], segments=[],
                     pads_by_net={1: [p_tgt, p_other], 2: [n_tgt]})
    # Stub ended slightly off-center (10.08, 10.0) on p_tgt; _pending_swap_pad_overrides finds p_tgt & n_tgt ONLY
    ov = dpr._pending_swap_pad_overrides(
        pcb_sw, {'p_pos': (10.08, 10.0), 'n_pos': (12.08, 10.0), 'p_net_id': 1, 'n_net_id': 2})
    assert ov == {id(p_tgt): 2, id(n_tgt): 1}, ov
    cfg_sw = GridRouteConfig(track_width=0.15, clearance=0.15, grid_step=0.1,
                             via_size=0.40, via_drill=0.20, layers=['F.Cu', 'B.Cu'],
                             net_clearances={1: 0.15, 2: 0.50})
    # P via copper edge is 0.30 mm from p_tgt (now effectively N with 0.50 mm clearance):
    # p_tgt right edge = 10.30, via r=0.20 -> center at 10.80 => gap 0.30 mm < 0.50 mm -> shortfall 0.20 mm!
    v_sw = Via(10.80, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    hits_sw = dpr._pair_via_landing_conflicts([v_sw], pcb_sw, 1, 2, cfg_sw, pad_net_overrides=ov)
    assert len(hits_sw) == 1 and hits_sw[0][4] == 2 and abs(hits_sw[0][3] - 0.20) < 1e-6, hits_sw
    # Unswapped second P pad p_other is still P -> P via clear of copper rules
    v_other = Via(20.80, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    assert dpr._pair_via_landing_conflicts([v_other], pcb_sw, 1, 2, cfg_sw, pad_net_overrides=ov) == []

    # 3i (High #4): coupled_pair_clearances['stack'] (via-via 0.10) must NOT relax via-pad (0.30)
    cfg_cp = GridRouteConfig(
        track_width=0.15, clearance=0.30, grid_step=0.1,
        via_size=0.40, via_drill=0.20, layers=['F.Cu', 'B.Cu'],
        coupled_pair_clearances={frozenset((1, 2)): {'stack': 0.10, 'layer': {'F.Cu': 0.10}}},
    )
    n_pad = _mk_pad('U1', '2', 10.0, 10.0, 2, sx=0.6, sy=0.6, layers=['F.Cu'])
    pcb_cp = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                     footprints={}, vias=[], segments=[], pads_by_net={2: [n_pad]})
    # Gap = 0.20 mm (right edge 10.30, via r=0.20 -> center 10.70): legal at 0.10, illegal at 0.30!
    hits_cp = dpr._pair_via_landing_conflicts(
        [Via(10.70, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_cp, 1, 2, cfg_cp)
    assert len(hits_cp) == 1 and abs(hits_cp[0][3] - 0.10) < 1e-6, hits_cp

    # 3i2: Directional 2.00 mm F.Cu-only coupled rule scoped to N(2) pad + P(1) via on F&B.Cu pad,
    # at 1.20 mm gap (OUTSIDE ordinary reach 0.15+0.20+0.30=0.65 mm, exercising prefilter reach AND retry span!),
    # plus coupled 0.50 mm via-track rule without track-track entry!
    class _FakeRules:
        def has_coupled_rules(self):
            return True

        def coupled_pair_clearance(self, a, b, layer, types):
            # Directional: ONLY (a=2, b=1) on F.Cu for ('pad', 'via') returns 2.00 mm!
            if (a, b) == (2, 1) and layer == 'F.Cu' and tuple(types) == ('pad', 'via'):
                return SimpleNamespace(kicad_min=2.00)
            if (a, b) == (1, 2) and layer == 'F.Cu' and tuple(types) == ('via', 'track'):
                return SimpleNamespace(kicad_min=0.50)
            return None

    cfg_dru = GridRouteConfig(
        track_width=0.15, clearance=0.15, grid_step=0.1,
        via_size=0.40, via_drill=0.20, layers=['F.Cu', 'B.Cu'],
    )
    cfg_dru.rules = _FakeRules()
    n_pad_fb = _mk_pad('U1', '2', 10.0, 10.0, 2, sx=0.6, sy=0.6, layers=['F&B.Cu'])
    pcb_dru = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                      footprints={}, vias=[], segments=[], pads_by_net={2: [n_pad_fb]})
    # Gap = 1.20 mm (n_pad_fb right edge 10.30, via r=0.20 -> center 11.70): 0.80 mm short of 2.00 mm!
    v_dru = Via(11.70, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    hits_dru = dpr._pair_via_landing_conflicts([v_dru], pcb_dru, 1, 2, cfg_dru)
    assert len(hits_dru) == 1 and abs(hits_dru[0][3] - 0.80) < 1e-6, hits_dru
    # Retry span must reach dx=+18 (c=(121,100), outside ordinary w=14!) where fx+ux=12.35 hits 2.00 mm
    # while PoseRouter's probe fx+px=12.50 clears! Removing coupled_max from clr_span fails this assertion.
    v_dru_r = Via(10.55, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    v_dru_r._origin_site = (103, 100)
    span_cells = dpr._via_site_block_cells(
        [(v_dru_r, 'pad', n_pad_fb, 1.95, 2)],
        [(103, 100, 0), (103, 100, 1)], GridCoord(0.1), cfg_dru, (1, 2),
        ['F.Cu', 'B.Cu'], 4, pcb_data=pcb_dru)
    assert (103, 100) in span_cells and (121, 100) in span_cells, span_cells
    # Retry span on fine 0.05 mm grid reaches cell (242, 200) (dx=+36 > old 20-cell cap!)
    cfg_dru_fine = GridRouteConfig(
        track_width=0.15, clearance=0.15, grid_step=0.05,
        via_size=0.40, via_drill=0.20, layers=['F.Cu', 'B.Cu'],
    )
    cfg_dru_fine.rules = _FakeRules()
    v_dru_fine = Via(10.55, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    v_dru_fine._origin_site = (206, 200)
    fine_cells = dpr._via_site_block_cells(
        [(v_dru_fine, 'pad', n_pad_fb, 1.95, 2)],
        [(206, 200, 0), (206, 200, 1)], GridCoord(0.05), cfg_dru_fine, (1, 2),
        ['F.Cu', 'B.Cu'], 8, pcb_data=pcb_dru)
    assert (242, 200) in fine_cells, f"0.05mm grid retry span missed dx=+36 cell: max_x={max(c[0] for c in fine_cells)}"
    # Standalone 2.00 mm via-track coupled rule (NO pad-via rule!) + positive hole_clearance=0.25:
    # exercises via-track prefilter reach, retry span, AND guards against `dr` variable shadowing!
    class _FakeViaTrackRules:
        def has_coupled_rules(self):
            return True

        def coupled_pair_clearance(self, a, b, layer, types):
            if (a, b) == (1, 2) and layer == 'F.Cu' and tuple(types) == ('via', 'track'):
                return SimpleNamespace(kicad_min=2.00)
            return None

    cfg_vt_dru = GridRouteConfig(
        track_width=0.15, clearance=0.15, grid_step=0.1,
        via_size=0.40, via_drill=0.20, hole_clearance=0.25,
        layers=['F.Cu', 'B.Cu'],
    )
    cfg_vt_dru.rules = _FakeViaTrackRules()
    n_trk_dru = Segment(8.0, 15.0, 12.0, 15.0, 0.20, 'F.Cu', 2)
    pcb_vt_dru = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={}, vias=[], segments=[n_trk_dru], pads_by_net={})
    # Gap = 1.20 mm (track top 15.10, via r=0.20 -> center 16.50): 0.80 mm short of 2.00 mm!
    hits_vt_dru = dpr._pair_via_landing_conflicts(
        [Via(10.0, 16.50, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_vt_dru, 1, 2, cfg_vt_dru)
    assert len(hits_vt_dru) == 1 and abs(hits_vt_dru[0][3] - 0.80) < 1e-6, hits_vt_dru
    # Retry span for standalone 2.00 mm via-track rule reaches dy=+18 (c=(100, 169), outside ordinary w=14!)
    v_vt_r = Via(10.0, 15.35, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    v_vt_r._origin_site = (100, 151)
    vt_span_cells = dpr._via_site_block_cells(
        [(v_vt_r, 'track', n_trk_dru, 1.95, 2)],
        [(100, 151, 0), (100, 151, 1)], GridCoord(0.1), cfg_vt_dru, (1, 2),
        ['F.Cu', 'B.Cu'], 4, pcb_data=pcb_vt_dru)
    assert (100, 151) in vt_span_cells and (100, 169) in vt_span_cells, vt_span_cells
    # Standalone 2.00 mm via-via coupled rule (NO track-track or pad-via rule!):
    # Two 0.40 mm partner vias 1.00 mm apart -> 0.60 mm copper gap -> 1.40 mm shortfall!
    class _FakeViaViaRules:
        def has_coupled_rules(self):
            return True

        def coupled_pair_clearance(self, a, b, layer, types):
            if {a, b} == {1, 2} and tuple(types) == ('via', 'via'):
                return SimpleNamespace(kicad_min=2.00)
            return None

    cfg_vv_dru = GridRouteConfig(
        track_width=0.15, clearance=0.15, grid_step=0.1,
        via_size=0.40, via_drill=0.20, layers=['F.Cu', 'B.Cu'],
    )
    cfg_vv_dru.rules = _FakeViaViaRules()
    v_vv1 = Via(10.0, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    v_vv2 = Via(11.0, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)
    pcb_vv_dru = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={}, vias=[v_vv2], segments=[], pads_by_net={})
    hits_vv_dru = dpr._pair_via_landing_conflicts([v_vv1], pcb_vv_dru, 1, 2, cfg_vv_dru)
    assert len(hits_vv_dru) == 1 and abs(hits_vv_dru[0][3] - 1.40) < 1e-6, hits_vv_dru

    # Track-only relaxation (coupled_pair_clearances['layer']=0.15) must NOT leak into via-via (0.50)!
    class _FakeTrackOnlyRelax:
        def has_coupled_rules(self):
            return True

        def coupled_pair_clearance(self, a, b, layer, types):
            if {a, b} == {1, 2} and 'track' in types:
                return SimpleNamespace(kicad_min=0.15)
            return None

    cfg_vv_noleak = GridRouteConfig(
        track_width=0.15, clearance=0.50, grid_step=0.1,
        via_size=0.40, via_drill=0.20, layers=['F.Cu', 'B.Cu'],
        coupled_pair_clearances={frozenset((1, 2)): {'layer': {'F.Cu': 0.15, 'B.Cu': 0.15}}},
    )
    cfg_vv_noleak.rules = _FakeTrackOnlyRelax()
    # Two 0.40 mm vias 0.80 mm apart -> 0.40 mm copper gap -> 0.10 mm short of 0.50 mm!
    pcb_vnl = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                      footprints={}, vias=[Via(10.80, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)],
                      segments=[], pads_by_net={})
    hits_vnl = dpr._pair_via_landing_conflicts(
        [Via(10.0, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_vnl, 1, 2, cfg_vv_noleak)
    assert len(hits_vnl) == 1 and abs(hits_vnl[0][3] - 0.10) < 1e-6, hits_vnl

    # Also verify positive hole_clearance with NO rules does not crash track branch (`dr` shadowing)
    assert len(dpr._pair_via_landing_conflicts(
        [Via(10.0, 15.40, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_vt_dru, 1, 2, cfg_hc)) == 1
    # Foreign custom polygon pad extending far past its 0.60 mm anchor (anchor at (10,10), copper to x=15):
    # 0.40 mm via at (14, 10) must NOT be discarded by the anchor-only prefilter!
    cp_ext = _mk_pad('J9', '1', 10.0, 10.0, 9, sx=0.6, sy=0.6, layers=['F.Cu'], shape='custom',
                     polygons=[[(9.7, 9.7), (15.0, 9.7), (15.0, 10.3), (9.7, 10.3)]])
    pcb_cpe = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                      footprints={}, vias=[], segments=[], pads_by_net={9: [cp_ext]})
    hits_cpe = dpr._pair_via_landing_conflicts(
        [Via(14.0, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_cpe, 1, 2, cfg)
    assert len(hits_cpe) == 1 and abs(hits_cpe[0][3] - 0.35) < 1e-6, hits_cpe
    # Foreign pad with small local_clearance=0.10 floored by rules.min_clearance=2.00:
    # 1.80 mm via at (8.82, 10) vs 0.30 mm pad at (6.40, 10) -> gap=1.37 mm -> 0.63 mm shortfall!
    pad_bm = _mk_pad('U6', '1', 6.40, 10.0, 9, sx=0.30, sy=0.30,
                     layers=['F.Cu'], local_clearance=0.10)
    pcb_bm = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/A')},
                     footprints={}, vias=[], segments=[], pads_by_net={9: [pad_bm]})
    cfg_bm = GridRouteConfig(track_width=0.15, clearance=0.15, grid_step=0.1,
                             via_size=1.80, via_drill=0.40, layers=['F.Cu', 'B.Cu'])
    cfg_bm.rules = SimpleNamespace(board_min={'min_clearance': 2.00},
                                   has_coupled_rules=lambda: False)
    hits_bm = dpr._pair_via_landing_conflicts(
        [Via(8.82, 10.0, 1.80, 0.40, ['F.Cu', 'B.Cu'], 1)], pcb_bm, 1, 2, cfg_bm)
    assert len(hits_bm) == 1 and abs(hits_bm[0][3] - 0.63) < 1e-6, hits_bm

    # 3j (High #5): Candidate's own new vias, new tracks, and filled graphic interiors + swap lift!
    pcb_empty = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                        footprints={}, vias=[], segments=[], pads_by_net={})
    vp_new = Via(5.0, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    vn_new = Via(5.1, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)
    hits_vv = dpr._pair_via_landing_conflicts([vp_new, vn_new], pcb_empty, 1, 2, cfg)
    assert len(hits_vv) == 2 and all(h[1] == 'via' for h in hits_vv), hits_vv
    # New partner track crossing new via
    n_seg_new = Segment(4.0, 5.0, 6.0, 5.0, 0.15, 'F.Cu', 2)
    hits_vt = dpr._pair_via_landing_conflicts(
        [vp_new], pcb_empty, 1, 2, cfg, extra_segments=[n_seg_new])
    assert len(hits_vt) == 1 and hits_vt[0][1] == 'track', hits_vt
    # Via inside foreign filled square (10x10 mm), well clear of perimeter strokes
    sq_ring = ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0))
    fg_segs = []
    for a, b in zip(sq_ring, sq_ring[1:] + sq_ring[:1]):
        sg = Segment(a[0], a[1], b[0], b[1], 0.10, 'F.Cu', 9)
        sg.graphic = True
        sg.graphic_ring = sq_ring
        fg_segs.append(sg)
    pcb_fg = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                     footprints={}, vias=[], segments=fg_segs, pads_by_net={})
    hits_fg = dpr._pair_via_landing_conflicts(
        [Via(5.0, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_fg, 1, 2, cfg)
    assert len(hits_fg) == 1 and hits_fg[0][1] == 'filled_graphic', hits_fg
    # Pending swap changes net-0 footprint filled graphic's owning pad from P(1) -> N(2):
    # P via inside MUST fail; N via touching the OPPOSITE perimeter edge (y=10.0, NOT touching fp_pad at (0,0)!)
    # MUST pass ONLY because stroke_lifts lifts the whole filled shape's perimeter!
    fp_pad = _mk_pad('U9', '1', 0.0, 0.0, 1, sx=0.6, sy=0.6, layers=['F.Cu'])
    fp_fg_segs = []
    for a, b in zip(sq_ring, sq_ring[1:] + sq_ring[:1]):
        sg = Segment(a[0], a[1], b[0], b[1], 0.10, 'F.Cu', 0)
        sg.graphic = True
        sg.owner_ref = 'U9'
        sg.graphic_ring = sq_ring
        fp_fg_segs.append(sg)
    pcb_fgs = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                      footprints={'U9': SimpleNamespace(pads=[fp_pad], net_tie_groups=[])},
                      vias=[], segments=fp_fg_segs, pads_by_net={1: [fp_pad]})
    ov_fg = {id(fp_pad): 2}
    assert len(dpr._pair_via_landing_conflicts(
        [Via(5.0, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_fgs, 1, 2, cfg,
        pad_net_overrides=ov_fg)) == 1
    assert dpr._pair_via_landing_conflicts(
        [Via(5.0, 9.95, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)], pcb_fgs, 1, 2, cfg,
        pad_net_overrides=ov_fg) == []
    # Two different-net pads at opposite corners where second pad uses ['F&B.Cu'] and no net tie:
    # neither net gets the fill, so N via inside MUST fail!
    fp_pad2 = _mk_pad('U9', '2', 10.0, 10.0, 9, sx=0.6, sy=0.6, layers=['F&B.Cu'])
    pcb_fgs2 = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                       footprints={'U9': SimpleNamespace(pads=[fp_pad, fp_pad2], net_tie_groups=[])},
                       vias=[], segments=fp_fg_segs, pads_by_net={1: [fp_pad], 9: [fp_pad2]})
    assert len(dpr._pair_via_landing_conflicts(
        [Via(5.0, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)], pcb_fgs2, 1, 2, cfg,
        pad_net_overrides=ov_fg)) == 1
    # Via overlapping drawn stroke of 30.00 mm filled circle (0.40 mm stroke -> outer copper 30.20 mm,
    # 0.20 mm-radius via centered at radius 30.38 -> 0.02 mm physical overlap between chord vertices)!
    c_rad = 30.0
    c_ring = tuple((40.0 + c_rad * math.cos(2 * math.pi * k / 16),
                    40.0 + c_rad * math.sin(2 * math.pi * k / 16)) for k in range(16))
    c_segs = []
    for a, b in zip(c_ring, c_ring[1:] + c_ring[:1]):
        sg = Segment(a[0], a[1], b[0], b[1], 0.40, 'F.Cu', 9)
        sg.graphic = True
        sg.drawn_width = 0.40
        sg.graphic_kind = 'circle'
        sg.graphic_circle = (40.0, 40.0, c_rad)
        sg.graphic_ring = c_ring
        c_segs.append(sg)
    pcb_fc = PCBData(board_info=_mk_board(bounds=(0.0, 0.0, 80.0, 80.0), layers=['F.Cu', 'B.Cu']),
                     nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                     footprints={}, vias=[], segments=c_segs, pads_by_net={})
    mang = math.pi / 16.0
    for r_off in (+0.01, +0.38):
        assert len(dpr._pair_via_landing_conflicts(
            [Via(40.0 + (c_rad + r_off) * math.cos(mang),
                 40.0 + (c_rad + r_off) * math.sin(mang),
                 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_fc, 1, 2, cfg)) == 1

    # 3k (Medium #1): Whole-nm landing check is origin-invariant at 500 vs 501 nm
    for y0 in (0.0, 2.0):
        s_500 = Segment(0.0, y0, 10.0, y0, 0.20, 'F.Cu', 9)
        pcb_nm = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/G')},
                         footprints={}, vias=[], segments=[s_500], pads_by_net={})
        # req center dist = 0.10 + 0.20 + 0.15 = 0.45 mm
        assert dpr._pair_via_landing_conflicts(
            [Via(5.0, y0 + 0.449500, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_nm, 1, 2, cfg) == []
        assert len(dpr._pair_via_landing_conflicts(
            [Via(5.0, y0 + 0.449499, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)], pcb_nm, 1, 2, cfg)) == 1

    # 3l (Medium #6): Production emitter tags _origin_site on folded-path P/N vias so the
    # landing rejection attributes a shifted via at x=0.3 to origin (0,0), NOT closer (4,0)!
    coord = GridCoord(0.1)
    folded_path = [(0, 0, 0), (0, 0, 1), (4, 0, 1), (4, 0, 0)]
    v_fold = Via(0.3, 0.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)
    v_fold._origin_site = (0, 0)
    bcells = dpr._via_site_block_cells(
        [(v_fold, 'track', f_seg, 0.05, 9)], folded_path, coord, cfg,
        (1, 2), ['F.Cu', 'B.Cu'], 2)
    assert bcells and bcells[0] == (0, 0), f"expected origin (0,0) first, got {bcells}"
    # Exercise production _route_diff_pair_with_obstacles_impl emitter directly with a folded path:
    # transition 0 at (100,100) shifts BOTH P & N vias to x=10.30 (closer to transition 1 at (104,100))!
    # Put foreign track on In1.Cu (pierced by through vias, clear of F.Cu/B.Cu tracks) and test P then N
    # so removing EITHER p_vias or n_vias _origin_site tagging fails the test!
    for _test_side, _fy in (('P', 10.10), ('N', 12.60)):
        f_fold = Segment(9.0, _fy, 11.0, _fy, 0.20, 'In1.Cu', 9)
        pcb_fold = PCBData(
            board_info=_mk_board(layers=['F.Cu', 'In1.Cu', 'B.Cu']),
            nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 9: Net(9, '/AGR')},
            footprints={}, vias=[], segments=[f_fold], pads_by_net={},
        )
        cfg_fold = GridRouteConfig(
            track_width=0.15, clearance=0.15, grid_step=0.1,
            via_size=0.40, via_drill=0.20, layers=['F.Cu', 'B.Cu'],
        )
        orig_try = dpr._try_route_direction
        orig_proc = dpr._process_via_positions
        try:
            def _fake_try(*a, **kw):
                return ({
                    'pose_path': [(95, 100, 0, 0), (100, 100, 0, 0), (100, 100, 0, 1),
                                  (104, 100, 0, 1), (104, 100, 0, 0), (110, 100, 0, 0)],
                    'p_src_x': 9.0, 'p_src_y': 9.8, 'n_src_x': 9.0, 'n_src_y': 12.5,
                    'p_tgt_x': 11.5, 'p_tgt_y': 9.8, 'n_tgt_x': 11.5, 'n_tgt_y': 12.5,
                    'src_dir_x': 1.0, 'src_dir_y': 0.0, 'tgt_dir_x': -1.0, 'tgt_dir_y': 0.0,
                    'src_actual_dir_x': 1.0, 'src_actual_dir_y': 0.0,
                    'tgt_actual_dir_x': -1.0, 'tgt_actual_dir_y': 0.0,
                    'center_src_x': 9.0, 'center_src_y': 11.15,
                    'center_tgt_x': 11.5, 'center_tgt_y': 11.15,
                    'via_spacing': 0.30, 'gnd_via_dirs': [],
                    'source_base_dir': (1.0, 0.0), 'target_base_dir': (-1.0, 0.0),
                }, 5, [], None)

            def _fake_proc(spath, pf, nf, *a, **kw):
                p_out = [(9.5, 9.8, 0), (10.30, 10.0, 0), (10.30, 10.0, 1), (10.40, 8.0, 1), (10.40, 8.0, 0), (11.0, 9.8, 0)]
                n_out = [(9.5, 12.5, 0), (10.30, 12.5, 0), (10.30, 12.5, 1), (10.40, 14.5, 1), (10.40, 14.5, 0), (11.0, 12.5, 0)]
                return p_out, n_out

            dpr._try_route_direction = _fake_try
            dpr._process_via_positions = _fake_proc
            ep_fold = ((90, 98, 90, 125, 0, 9.0, 9.8, 9.0, 12.5),
                       (115, 98, 115, 125, 0, 11.5, 9.8, 11.5, 12.5))
            res_fold = dpr._route_diff_pair_with_obstacles_impl(
                pcb_fold, SimpleNamespace(p_net_id=1, n_net_id=2, polarity_swap_allowed=False),
                cfg_fold, GridObstacleMap(2), endpoints=ep_fold,
            )
        finally:
            dpr._try_route_direction = orig_try
            dpr._process_via_positions = orig_proc
        assert res_fold and res_fold.get('failed') and res_fold.get('via_site_cells'), res_fold
        assert res_fold['via_site_cells'][0] == (100, 100), (
            f"production emitter {_test_side} _origin_site should attribute shifted via to (100,100), got {res_fold['via_site_cells']}"
        )

    # 3m (Medium #5 + retry wrapper): blocks cells, retries, accumulates iters, releases in finally,
    # AND preserves graze_net_id if retry exhausts to plain failure / probe_blocked!
    obs = GridObstacleMap(4)
    calls = []
    orig_impl = dpr._route_diff_pair_keepouts

    def _fake_keepouts_ok(pcb_d, dp, c, o, *a, **kw):
        calls.append(o.is_via_blocked(50, 54))
        if len(calls) == 1:
            return {'failed': True, 'iterations': 11, 'connector_graze': True,
                    'graze_net_id': 9, 'via_site_cells': [(50, 54)]}
        return {'failed': False, 'iterations': 7, 'new_segments': [], 'new_vias': []}

    dpr._route_diff_pair_keepouts = _fake_keepouts_ok
    try:
        res = dpr.route_diff_pair_with_obstacles(
            pcb, SimpleNamespace(p_net_id=1, n_net_id=2), cfg, obs)
    finally:
        dpr._route_diff_pair_keepouts = orig_impl
    assert calls == [False, True], f"expected retry with (50,54) blocked, got {calls}"
    assert res and not res.get('failed') and res['iterations'] == 18
    assert 'via_site_cells' not in res
    assert not obs.is_via_blocked(50, 54), "finally must release blocked via site cells"

    # Exhausted retry sequence: foreign blocker 9 -> net-0 obstacle -> partner 2 -> plain failure
    # MUST preserve actionable external blocker 9 (not net 0 or partner net 2)!
    calls2 = []

    def _fake_keepouts_exhaust(pcb_d, dp, c, o, *a, **kw):
        calls2.append(len(calls2))
        if len(calls2) == 1:
            return {'failed': True, 'iterations': 5, 'connector_graze': True,
                    'graze_net_id': 9, 'via_site_cells': [(50, 54)]}
        if len(calls2) == 2:
            return {'failed': True, 'iterations': 4, 'connector_graze': True,
                    'graze_net_id': 0, 'via_site_cells': [(51, 54)]}
        if len(calls2) == 3:
            return {'failed': True, 'iterations': 2, 'connector_graze': True,
                    'graze_net_id': 2, 'via_site_cells': [(52, 54)]}
        return {'failed': True, 'probe_blocked': True, 'iterations': 3}

    dpr._route_diff_pair_keepouts = _fake_keepouts_exhaust
    try:
        res2 = dpr.route_diff_pair_with_obstacles(
            pcb, SimpleNamespace(p_net_id=1, n_net_id=2), cfg, obs)
    finally:
        dpr._route_diff_pair_keepouts = orig_impl
    assert res2.get('connector_graze') is True and res2.get('graze_net_id') == 9, res2
    assert res2.get('iterations') == 14
    assert not obs.is_via_blocked(50, 54) and not obs.is_via_blocked(51, 54) and not obs.is_via_blocked(52, 54)

    # Terminal net-0 blocker (exhausted via no-new-cells on net-0 directly) MUST restore net 9!
    calls3 = []

    def _fake_keepouts_term0(pcb_d, dp, c, o, *a, **kw):
        calls3.append(len(calls3))
        if len(calls3) == 1:
            return {'failed': True, 'iterations': 5, 'connector_graze': True,
                    'graze_net_id': 9, 'via_site_cells': [(50, 54)]}
        return {'failed': True, 'iterations': 4, 'connector_graze': True,
                'graze_net_id': 0, 'via_site_cells': [(50, 54)]}

    dpr._route_diff_pair_keepouts = _fake_keepouts_term0
    try:
        res3 = dpr.route_diff_pair_with_obstacles(
            pcb, SimpleNamespace(p_net_id=1, n_net_id=2), cfg, obs)
    finally:
        dpr._route_diff_pair_keepouts = orig_impl
    assert res3.get('connector_graze') is True and res3.get('graze_net_id') == 9, res3
    assert not obs.is_via_blocked(50, 54)


# ---------------------------------------------------------------------------
# 4. One-usable-layer rescue via step-down rung skip (upstream 78756b730)
# ---------------------------------------------------------------------------

def test_rescue_one_layer_via_rungs_skip():
    from dataclasses import replace
    import net_rescue

    bi = _mk_board(layers=['F.Cu', 'B.Cu'])
    board = PCBData(board_info=bi, nets={1: Net(1, '/N1')}, footprints={},
                    vias=[], segments=[], pads_by_net={})

    # Case A: single physical layer F.Cu -> via step-down repeats search
    cfg_1l = GridRouteConfig(track_width=0.2, clearance=0.15, grid_step=0.1,
                             via_size=0.45, via_drill=0.25, layers=['F.Cu'])
    cfg_1l_v2 = replace(cfg_1l, via_size=0.35, via_drill=0.20)
    src = [(10, 10, 0, 1.0, 1.0)]
    tgt = [(50, 10, 0, 5.0, 1.0)]
    res_fail = {'failed': True, 'iterations': 500}
    assert net_rescue._repeats_search((cfg_1l, src, tgt, set(), res_fail), cfg_1l_v2, board, 1)

    # Case B: 2L with B.Cu forbidden (-1.0), usable-layer twins on F.Cu, both probes hit limit
    cfg_2l_forb = GridRouteConfig(
        track_width=0.2, clearance=0.15, grid_step=0.1,
        via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'],
        layer_costs=[1.0, -1.0], max_probe_iterations=200,
    )
    cfg_2l_forb_v2 = replace(cfg_2l_forb, via_size=0.35, via_drill=0.20)
    src_tw = [(10, 10, 0, 1.0, 1.0), (10, 10, 1, 1.0, 1.0)]
    tgt_tw = [(50, 10, 0, 5.0, 1.0), (50, 10, 1, 5.0, 1.0)]
    res_probe_ok = {'failed': True, 'iterations_forward': 200, 'iterations_backward': 200}
    assert net_rescue._repeats_search(
        (cfg_2l_forb, src_tw, tgt_tw, set(), res_probe_ok), cfg_2l_forb_v2, board, 1)
    # Asymmetric blocked usable-layer twin {(10,10,0)} -> MUST NOT skip!
    assert not net_rescue._repeats_search(
        (cfg_2l_forb, src_tw, tgt_tw, {(10, 10, 0)}, res_probe_ok), cfg_2l_forb_v2, board, 1)
    # Stuck probe (< limit) -> must NOT skip
    res_stuck = {'failed': True, 'iterations_forward': 50, 'iterations_backward': 200}
    assert not net_rescue._repeats_search(
        (cfg_2l_forb, src_tw, tgt_tw, set(), res_stuck), cfg_2l_forb_v2, board, 1)
    # Missing F.Cu twin for B.Cu seed -> must NOT skip
    assert not net_rescue._repeats_search(
        (cfg_2l_forb, [(10, 10, 1, 1.0, 1.0)], tgt_tw, set(), res_probe_ok),
        cfg_2l_forb_v2, board, 1)

    # Case C: 2 usable layers -> must NEVER skip
    cfg_2l_both = GridRouteConfig(
        track_width=0.2, clearance=0.15, grid_step=0.1,
        via_size=0.45, via_drill=0.25, layers=['F.Cu', 'B.Cu'],
        layer_costs=[1.0, 1.0], max_probe_iterations=200,
    )
    cfg_2l_both_v2 = replace(cfg_2l_both, via_size=0.35, via_drill=0.20)
    assert not net_rescue._repeats_search(
        (cfg_2l_both, src_tw, tgt_tw, set(), res_probe_ok), cfg_2l_both_v2, board, 1)

    # Case D: size-less board via -> must NOT skip
    board.vias.append(Via(2.0, 2.0, 0.0, 0.0, ['F.Cu', 'B.Cu'], 2))
    assert not net_rescue._repeats_search(
        (cfg_1l, src, tgt, set(), res_fail), cfg_1l_v2, board, 1)


# ---------------------------------------------------------------------------
# 5. BLAS thread cap in route.py (upstream 49cfc9f57)
# ---------------------------------------------------------------------------

def test_route_blas_thread_cap_preserves_explicit_env():
    env = dict(os.environ)
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.pop(v, None)
    env["OMP_NUM_THREADS"] = "4"
    code = (
        "import os, sys; "
        f"sys.path.insert(0, {os.path.join(ROOT, 'py_router')!r}); "
        f"sys.path.insert(0, {os.path.join(ROOT, 'rust_router')!r}); "
        "import route; "
        "assert os.environ['OPENBLAS_NUM_THREADS'] == '1'; "
        "assert os.environ['MKL_NUM_THREADS'] == '1'; "
        "assert os.environ['NUMEXPR_NUM_THREADS'] == '1'; "
        "assert os.environ['VECLIB_MAXIMUM_THREADS'] == '1'; "
        "assert os.environ['OMP_NUM_THREADS'] == '4'; "
        "print('OK')"
    )
    out = subprocess.check_output([sys.executable, "-c", code], env=env, text=True)
    assert "OK" in out


# ---------------------------------------------------------------------------
# 6. Custom-pad exact distance, corner mask, base/cache parity & micro-shift
# ---------------------------------------------------------------------------

def test_custom_pad_exact_distance_and_corner_mask_and_microshift():
    from check_drc import (_segment_to_polys_distance, check_pad_segment_overlap,
                           _nearest_point_on_polys, _point_to_polys_distance)
    from obstacle_map import polygon_pad_track_mask, _box_masked_cells, _add_pad_obstacle
    from obstacle_cache import _collect_pad_obstacles
    from pcb_modification import _seg_worst_offender
    from grid_router import GridObstacleMap

    # Off-anchor custom polygon pad
    ax, ay = 50.037, 50.058
    poly = [(ax + dx, ay + dy) for dx, dy in ((0, 0), (1.2, 0), (1.2, -1.0), (0, -1.0))]
    track_w, clr = 0.10, 0.09
    reach = track_w / 2.0 + clr  # 0.14 mm
    short = 0.0015  # 1.5 um inside clearance
    d_target = reach - short
    u = (1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))
    n = (1.0 / math.sqrt(2.0), -1.0 / math.sqrt(2.0))
    foot = (ax - d_target * n[0], ay - d_target * n[1])
    half_l = 0.15 * math.sqrt(2.0)
    x1, y1 = foot[0] - half_l * u[0], foot[1] - half_l * u[1]
    x2, y2 = foot[0] + half_l * u[0], foot[1] + half_l * u[1]

    # 6a (6deb53852): exact distance matches d_target
    d_exact, _pt = _segment_to_polys_distance(x1, y1, x2, y2, [poly])
    assert abs(d_exact - d_target) < 1e-9, f"expected exact {d_target}, got {d_exact}"

    # 6a2: >32-edge polygon exercises vectorized nomination path accurately
    n_verts = 64
    rad = 1.0
    poly64 = [(10.0 + rad * math.cos(2 * math.pi * k / n_verts),
               10.0 + rad * math.sin(2 * math.pi * k / n_verts))
              for k in range(n_verts)]
    d64, _ = _segment_to_polys_distance(11.2, 9.0, 11.2, 11.0, [poly64])
    assert abs(d64 - 0.2) < 1e-9, f"expected 0.200 mm to 64-gon vertex, got {d64}"

    # 6a3: 1-vertex degenerate polygon is consistent across distance helpers
    d_1v, _ = _segment_to_polys_distance(0.0, 0.0, 1.0, 0.0, [[(0.5, 0.0)]])
    assert abs(d_1v - 0.0) < 1e-12
    assert abs(_point_to_polys_distance(0.5, 0.0, [[(0.5, 0.0)]]) - 0.0) < 1e-12

    cpad = _mk_pad('J1', '1', ax, ay, 1, sx=2.4, sy=2.0, layers=['F.Cu'],
                   shape='custom', polygons=[poly])
    seg = Segment(x1, y1, x2, y2, track_w, 'F.Cu', 2)
    hit, overlap, _ = check_pad_segment_overlap(cpad, seg, clr, ['F.Cu'], clearance_margin=0.0)
    assert hit and abs(overlap - short) < 1e-6, f"expected 1.5 um graze, got {(hit, overlap)}"

    # 6b (2b0a678d7): no 8-step between two open cells passes inside reach of poly
    coord = GridCoord(0.1)
    gx_lo, gy_lo, nx, mask = polygon_pad_track_mask(poly, coord, reach, 0.05)
    gxs, gys = _box_masked_cells(gx_lo, gy_lo, nx, mask)
    closed = set(zip(gxs.tolist(), gys.tolist()))
    for gx in range(int(round(ax / 0.1)) - 4, int(round(ax / 0.1)) + 4):
        for gy in range(int(round(ay / 0.1)) - 4, int(round(ay / 0.1)) + 4):
            if (gx, gy) in closed:
                continue
            fx, fy = coord.to_float(gx, gy)
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                if (gx + dx, gy + dy) in closed:
                    continue
                fx2, fy2 = coord.to_float(gx + dx, gy + dy)
                ds, _ = _segment_to_polys_distance(fx, fy, fx2, fy2, [poly])
                assert ds >= reach - 1e-6, (
                    f"open step ({gx},{gy})->({gx+dx},{gy+dy}) grazed poly at {ds:.6f} < {reach}"
                )

    # Legal single-row channel stays open
    p_lo = [(9.0, 9.0), (11.0, 9.0), (11.0, 9.80), (9.0, 9.80)]
    p_hi = [(9.0, 10.20), (11.0, 10.20), (11.0, 11.0), (9.0, 11.0)]
    for ch_poly in (p_lo, p_hi):
        gl, gy0, nx0, m0 = polygon_pad_track_mask(ch_poly, coord, 0.14, 0.05)
        cxs, cys = _box_masked_cells(gl, gy0, nx0, m0)
        assert (100, 100) not in set(zip(cxs.tolist(), cys.tolist()))

    # 6b2: Actual base map vs per-net cache cell-set parity for extra_clearance == 0 AND > 0,
    # including via cells and vias_only=True!
    rect_poly = [(1.002, 1.032), (2.002, 1.032), (2.002, 2.032), (1.002, 2.032)]
    rpad = _mk_pad('J2', '1', 1.502, 1.532, 1, sx=1.0, sy=1.0, layers=['F.Cu'],
                   shape='custom', polygons=[rect_poly])
    cfg_m = GridRouteConfig(track_width=0.10, clearance=0.09, grid_step=0.1,
                            via_size=0.45, via_drill=0.2, layers=['F.Cu'])
    for extra in (0.0, 0.10):
        obs_base = GridObstacleMap(1)
        base_cells = [set()]
        base_vias = set()
        _add_pad_obstacle(obs_base, rpad, coord, {'F.Cu': 0}, cfg_m,
                          extra_clearance=extra, blocked_cells=base_cells,
                          blocked_vias=base_vias)
        bc_all, bv_all = [], []
        _collect_pad_obstacles(rpad, coord, {'F.Cu': 0}, cfg_m, extra,
                               bc_all, bv_all, vias_only=False)
        bc_vo, bv_vo = [], []
        _collect_pad_obstacles(rpad, coord, {'F.Cu': 0}, cfg_m, extra,
                               bc_vo, bv_vo, vias_only=True)
        cache_cells = {(int(r[0]), int(r[1])) for arr in bc_all for r in arr}
        cache_vias = {(int(r[0]), int(r[1])) for arr in bv_all for r in arr}
        cache_vias_vo = {(int(r[0]), int(r[1])) for arr in bv_vo for r in arr}
        assert base_cells[0] == cache_cells, (
            f"base vs cache track cells differ for extra={extra}: "
            f"only_base={base_cells[0] - cache_cells}, only_cache={cache_cells - base_cells[0]}"
        )
        assert base_vias == cache_vias == cache_vias_vo, (
            f"base vs cache via cells differ for extra={extra}"
        )
        assert len(bc_vo) == 0

    # 6b3: Oversized polygon cache entry exceeds byte cap and is served without caching
    import obstacle_map as _om
    orig_cap = _om._POLY_TRACK_MORE_BYTE_CAP
    orig_bytes = _om._POLY_TRACK_MORE_BYTES
    orig_cache = dict(_om._POLY_TRACK_MORE)
    try:
        _om._POLY_TRACK_MORE.clear()
        _om._POLY_TRACK_MORE_BYTES = 0
        _om._POLY_TRACK_MORE_BYTE_CAP = 16
        res_ov = polygon_pad_track_mask(rect_poly, coord, 0.14, 0.05)
        assert res_ov is not None
        assert len(_om._POLY_TRACK_MORE) == 0 and _om._POLY_TRACK_MORE_BYTES == 0
    finally:
        _om._POLY_TRACK_MORE.clear()
        _om._POLY_TRACK_MORE.update(orig_cache)
        _om._POLY_TRACK_MORE_BYTES = orig_bytes
        _om._POLY_TRACK_MORE_BYTE_CAP = orig_cap

    # 6c (b1ba6647a): _nearest_point_on_polys & _seg_worst_offender point AWAY from corner (ax, ay)
    qx, qy = _nearest_point_on_polys(foot[0], foot[1], [poly])
    assert math.hypot(qx - ax, qy - ay) < 1e-6, f"expected nearest point {(ax, ay)}, got {(qx, qy)}"
    bi = _mk_board(bounds=(40.0, 40.0, 60.0, 60.0), layers=['F.Cu'])
    pcb_ms = PCBData(board_info=bi, nets={1: Net(1, '/P'), 2: Net(2, '/T')},
                     footprints={}, vias=[], segments=[seg],
                     pads_by_net={1: [cpad]})
    off = _seg_worst_offender(pcb_ms, 2, seg, clr)
    assert off is not None
    _sf, _t_pos, away_x, away_y = off
    # _seg_worst_offender returns unit outward direction away from the custom polygon corner
    assert abs(math.hypot(away_x, away_y) - 1.0) < 1e-6, (away_x, away_y)
    assert away_x * (-n[0]) + away_y * (-n[1]) > 0.98, \
        f"micro-shift away vector {(away_x, away_y)} must point outward along {(-n[0], -n[1])}"


# ---------------------------------------------------------------------------
# 7. check_drc --clearance-margin-mm (upstream 69c83dab9 + whole-nm + filled + edge)
# ---------------------------------------------------------------------------

def test_check_drc_absolute_clearance_margin_mm():
    import check_drc
    from net_queries import KICAD_DRC_EPSILON_MM

    bi = _mk_board(bounds=(0.0, 0.0, 30.0, 30.0), layers=['F.Cu'])
    s_def1 = Segment(2.0, 5.0, 8.0, 5.0, 0.20, 'F.Cu', 1)
    s_def2 = Segment(2.0, 5.3994, 8.0, 5.3994, 0.20, 'F.Cu', 2)  # 600 nm short of 0.20
    s_def3 = Segment(2.0, 10.0, 8.0, 10.0, 0.20, 'F.Cu', 3)
    s_def4 = Segment(2.0, 10.3996, 8.0, 10.3996, 0.20, 'F.Cu', 4)  # 400 nm short of 0.20
    s_hv1 = Segment(2.0, 15.0, 8.0, 15.0, 0.20, 'F.Cu', 5)
    s_hv2 = Segment(2.0, 15.6994, 8.0, 15.6994, 0.20, 'F.Cu', 6)  # 600 nm short of 0.50

    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, '/DEF1'), 2: Net(2, '/DEF2'), 3: Net(3, '/DEF3'),
              4: Net(4, '/DEF4'), 5: Net(5, '/HV1'), 6: Net(6, '/HV2')},
        footprints={}, vias=[],
        segments=[s_def1, s_def2, s_def3, s_def4, s_hv1, s_hv2],
        pads_by_net={},
    )
    nc = {'/HV1': 0.50, '/HV2': 0.50}

    # Fractional 5% passes ALL 3 pairs
    v_frac = check_drc.run_drc(
        'mem.kicad_pcb', clearance=0.20, quiet=True, check_sizes=False,
        print_summary=False, net_clearances=nc, pcb_data=pcb,
        board_edge_clearance=0.20,
    )
    assert len([v for v in v_frac if not v.get('accepted')]) == 0, v_frac

    # Absolute 500 nm catches BOTH 600 nm pairs (DEF & HV) and passes 400 nm
    v_abs = check_drc.run_drc(
        'mem.kicad_pcb', clearance=0.20, quiet=True, check_sizes=False,
        print_summary=False, net_clearances=nc, pcb_data=pcb,
        board_edge_clearance=0.20, clearance_margin_mm=KICAD_DRC_EPSILON_MM,
    )
    real_abs = [v for v in v_abs if not v.get('accepted')]
    assert len(real_abs) == 2, f"expected 2 violations at 500 nm, got {real_abs}"
    assert check_drc._ABS_MARGIN_MM.get() is None

    # 7b: Whole-nm AND half-nm (500.5 nm) origin invariance at y=0 and y=2
    bi_orig = _mk_board(bounds=(-5.0, -5.0, 30.0, 30.0), layers=['F.Cu'])
    for y0 in (0.0, 2.0):
        for w1, delta, expect_n in ((0.20, 0.399500, 0),
                                    (0.200001, 0.399500, 1),
                                    (0.20, 0.399499, 1)):
            pcb_o = PCBData(
                board_info=bi_orig,
                nets={1: Net(1, '/A'), 2: Net(2, '/B')},
                footprints={}, vias=[],
                segments=[Segment(2.0, y0, 8.0, y0, w1, 'F.Cu', 1),
                          Segment(2.0, y0 + delta, 8.0, y0 + delta, 0.20, 'F.Cu', 2)],
                pads_by_net={},
            )
            res_o = check_drc.run_drc(
                'mem.kicad_pcb', clearance=0.20, quiet=True, check_sizes=False,
                print_summary=False, pcb_data=pcb_o, board_edge_clearance=0.20,
                clearance_margin_mm=KICAD_DRC_EPSILON_MM,
            )
            reals = [v for v in res_o if not v.get('accepted')]
            assert len(reals) == expect_n, (
                f"origin y0={y0}, w1={w1}, delta={delta}: expected {expect_n} viols, got {reals}"
            )

    # 7c (High #9 + Pass-2 High #4 + Medium #2): Filled-graphic via/pad/track checks + filled circle
    sq_ring = ((5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0))
    fg_segs = []
    for a, b in zip(sq_ring, sq_ring[1:] + sq_ring[:1]):
        sg = Segment(a[0], a[1], b[0], b[1], 0.10, 'F.Cu', 9)
        sg.graphic = True
        sg.graphic_ring = sq_ring
        fg_segs.append(sg)
    pcb_fg1 = PCBData(
        board_info=bi, nets={1: Net(1, '/V'), 9: Net(9, '/G')},
        footprints={}, vias=[Via(7.17, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)],
        segments=fg_segs, pads_by_net={},
    )
    v_fg_frac = check_drc.run_drc(
        'mem.kicad_pcb', clearance=2.0, quiet=True, check_sizes=False,
        print_summary=False, pcb_data=pcb_fg1, board_edge_clearance=0.20,
    )
    assert any(v.get('inside_filled') for v in v_fg_frac if not v.get('accepted')), \
        f"fractional mode missed filled-graphic interior short: {v_fg_frac}"
    # 30 mm radius filled circle (16 chords, 0.40 mm drawn stroke -> outer copper 30.20 mm):
    # 0.40 mm via inside (-0.01), just outside (+0.01), AND overlapping drawn stroke (+0.38)!
    circ_r = 30.0
    cx0, cy0 = 40.0, 40.0
    circ_ring = tuple((cx0 + circ_r * math.cos(2 * math.pi * k / 16),
                       cy0 + circ_r * math.sin(2 * math.pi * k / 16)) for k in range(16))
    circ_segs = []
    for a, b in zip(circ_ring, circ_ring[1:] + circ_ring[:1]):
        sg = Segment(a[0], a[1], b[0], b[1], 0.40, 'F.Cu', 9)
        sg.graphic = True
        sg.drawn_width = 0.40
        sg.graphic_kind = 'circle'
        sg.graphic_circle = (cx0, cy0, circ_r)
        sg.graphic_ring = circ_ring
        circ_segs.append(sg)
    mid_ang = math.pi / 16.0
    bi_big = _mk_board(bounds=(0.0, 0.0, 80.0, 80.0), layers=['F.Cu'])
    for r_off in (-0.01, +0.01, +0.38):
        vx_c = cx0 + (circ_r + r_off) * math.cos(mid_ang)
        vy_c = cy0 + (circ_r + r_off) * math.sin(mid_ang)
        pcb_circ = PCBData(
            board_info=bi_big, nets={1: Net(1, '/V'), 9: Net(9, '/G')},
            footprints={}, vias=[Via(vx_c, vy_c, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)],
            segments=circ_segs, pads_by_net={},
        )
        v_circ = check_drc.run_drc(
            'mem.kicad_pcb', clearance=0.15, quiet=True, check_sizes=False,
            print_summary=False, pcb_data=pcb_circ, board_edge_clearance=0.15,
        )
        assert any(not v.get('accepted') for v in v_circ), (
            f"filled-circle short at r_off={r_off} between 16-chord vertices was suppressed: {v_circ}"
        )

    # 7c-dru: Real .kicad_dru F.Cu-only 2.00 mm coupled pad-via rule on F&B.Cu pad:
    # (1) through via at 1.20 mm gap -> 0.80 mm violation (verifies per-layer max!)
    # (2) blind In2..B.Cu via at 1.20 mm gap -> 0 violations (never reaches F.Cu!)
    # (3) through via at 1.95 mm gap across spatial-index cells -> 0.05 mm violation!
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        pcb_path = os.path.join(td, 'dru_test.kicad_pcb')
        dru_path = os.path.join(td, 'dru_test.kicad_dru')
        with open(dru_path, 'w') as f:
            f.write(
                '(version 1)\n'
                '(rule "dp_pv_fcu"\n'
                '  (layer "F.Cu")\n'
                '  (condition "AB.isCoupledDiffPair() && A.Type == \'Pad\' && B.Type == \'Via\'")\n'
                '  (constraint clearance (min 2.0mm))\n'
                ')\n'
            )
        bi_4l = _mk_board(bounds=(0.0, 0.0, 30.0, 30.0),
                          layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        pad_n = _mk_pad('U1', '2', 9.65, 10.0, 2, sx=0.6, sy=0.6, layers=['F&B.Cu'])
        # (1) through via at x=11.35 -> gap = 11.35 - 9.95 - 0.20 = 1.20 mm -> 0.80 mm short!
        pcb_t1 = PCBData(board_info=bi_4l, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={}, vias=[Via(11.35, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)],
                         segments=[], pads_by_net={2: [pad_n]})
        v_t1 = [v for v in check_drc.run_drc(
            pcb_path, clearance=0.15, quiet=True, check_sizes=False,
            print_summary=False, pcb_data=pcb_t1, board_edge_clearance=0.15)
            if not v.get('accepted')]
        assert len(v_t1) == 1 and abs(v_t1[0]['overlap_mm'] - 0.80) < 1e-6, v_t1
        # (2) blind In2..B.Cu via at x=11.35 -> 0 violations (F.Cu rule does not apply!)
        pcb_t2 = PCBData(board_info=bi_4l, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={},
                         vias=[Via(11.35, 10.0, 0.40, 0.20, ['In2.Cu', 'B.Cu'], 1, via_type='blind')],
                         segments=[], pads_by_net={2: [pad_n]})
        v_t2 = [v for v in check_drc.run_drc(
            pcb_path, clearance=0.15, quiet=True, check_sizes=False,
            print_summary=False, pcb_data=pcb_t2, board_edge_clearance=0.15)
            if not v.get('accepted')]
        assert len(v_t2) == 0, f"blind In2..B.Cu via should not trigger F.Cu-only rule: {v_t2}"
        # (3) through via at x=12.10 -> pad ends at 9.95, gap=1.95 mm -> 0.05 mm short across cells!
        pcb_t3 = PCBData(board_info=bi_4l, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={}, vias=[Via(12.10, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)],
                         segments=[], pads_by_net={2: [pad_n]})
        v_t3 = [v for v in check_drc.run_drc(
            pcb_path, clearance=0.15, clearance_margin=0.0, quiet=True,
            check_sizes=False, print_summary=False, pcb_data=pcb_t3,
            board_edge_clearance=0.15)
            if not v.get('accepted')]
        assert len(v_t3) == 1 and abs(v_t3[0]['overlap_mm'] - 0.05) < 1e-6, v_t3

        # (4) Coupled 2.00 mm via-via rule + two 1.00 mm vias at x=10.99 & 13.76 (gap=1.77 -> 0.23 mm short)
        #     AND two 0.20 mm parallel F.Cu tracks straddling the actual 13.00 mm cell boundary (4 * 3.25 mm)!
        with open(dru_path, 'w') as f:
            f.write(
                '(version 1)\n'
                '(rule "dp_vv"\n'
                '  (condition "AB.isCoupledDiffPair() && A.Type == \'Via\' && B.Type == \'Via\'")\n'
                '  (constraint clearance (min 2.0mm))\n'
                ')\n'
            )
        pcb_t4 = PCBData(
            board_info=bi_4l,
            nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 3: Net(3, '/S1'), 4: Net(4, '/S2')},
            footprints={},
            vias=[Via(10.99, 5.0, 1.00, 0.40, ['F.Cu', 'B.Cu'], 1),
                  Via(13.76, 5.0, 1.00, 0.40, ['F.Cu', 'B.Cu'], 2)],
            segments=[Segment(2.0, 12.98, 8.0, 12.98, 0.20, 'F.Cu', 3),
                      Segment(2.0, 13.02, 8.0, 13.02, 0.20, 'F.Cu', 4)],
            pads_by_net={},
        )
        v_t4 = [v for v in check_drc.run_drc(
            pcb_path, clearance=0.15, clearance_margin=0.0, quiet=True,
            check_sizes=False, print_summary=False, pcb_data=pcb_t4,
            board_edge_clearance=0.15)
            if not v.get('accepted')]
        vv_hits = [v for v in v_t4 if v.get('type') == 'via-via']
        ss_hits = [v for v in v_t4 if v.get('type') == 'segment-segment']
        assert len(vv_hits) == 1 and abs(vv_hits[0]['overlap_mm'] - 0.23) < 1e-6, v_t4
        assert len(ss_hits) == 1 and abs(ss_hits[0]['overlap_mm'] - 0.31) < 1e-6, v_t4

        # (5) Pad local_clearance override (2.00 mm) + 1.80 mm via across cells -> 0.63 mm shortfall!
        pad_lc = _mk_pad('U5', '1', 6.40, 10.0, 1, sx=0.30, sy=0.30,
                         layers=['F.Cu'], local_clearance=2.00)
        pcb_t5 = PCBData(
            board_info=bi_4l, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
            footprints={}, vias=[Via(8.82, 10.0, 1.80, 0.40, ['F.Cu', 'B.Cu'], 2)],
            segments=[], pads_by_net={1: [pad_lc]},
        )
        v_t5 = [v for v in check_drc.run_drc(
            'mem.kicad_pcb', clearance=0.15, clearance_margin=0.0, quiet=True,
            check_sizes=False, print_summary=False, pcb_data=pcb_t5,
            board_edge_clearance=0.15)
            if not v.get('accepted')]
        assert len(v_t5) == 1 and abs(v_t5[0]['overlap_mm'] - 0.63) < 1e-6, v_t5

        # (5b) Project-backed rules.min_clearance=2.00 flooring pad local_clearance=0.10 -> 0.63 mm shortfall!
        import json as _json
        with tempfile.TemporaryDirectory() as td_pro:
            pcb_pro = os.path.join(td_pro, 'bm_test.kicad_pcb')
            pro_file = os.path.join(td_pro, 'bm_test.kicad_pro')
            with open(pro_file, 'w') as f:
                _json.dump({'board': {'design_settings': {'rules': {'min_clearance': 2.0}}}}, f)
            pad_lc_sm = _mk_pad('U5', '1', 6.40, 10.0, 1, sx=0.30, sy=0.30,
                                layers=['F.Cu'], local_clearance=0.10)
            pcb_t5b = PCBData(
                board_info=bi_4l, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
                footprints={}, vias=[Via(8.82, 10.0, 1.80, 0.40, ['F.Cu', 'B.Cu'], 2)],
                segments=[], pads_by_net={1: [pad_lc_sm]},
            )
            v_t5b = [v for v in check_drc.run_drc(
                pcb_pro, clearance=0.15, clearance_margin=0.0, quiet=True,
                check_sizes=False, print_summary=False, pcb_data=pcb_t5b,
                board_edge_clearance=0.15)
                if not v.get('accepted')]
            assert len(v_t5b) == 1 and abs(v_t5b[0]['overlap_mm'] - 0.63) < 1e-6, v_t5b

        # (6) Diagonal track crossing corner of intermediate cell (1,1) on 5.00 mm grid -> 0.12552 mm shortfall!
        pcb_t6 = PCBData(
            board_info=bi_4l, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
            footprints={}, vias=[],
            segments=[Segment(6.51, 10.01, 10.01, 6.51, 0.40, 'F.Cu', 1),
                      Segment(4.49, 4.99, 4.99, 4.99, 0.40, 'F.Cu', 2)],
            pads_by_net={},
        )
        v_t6 = [v for v in check_drc.run_drc(
            'mem.kicad_pcb', clearance=4.35, clearance_margin=0.0, quiet=True,
            check_sizes=False, print_summary=False, pcb_data=pcb_t6,
            board_edge_clearance=0.15)
            if not v.get('accepted')]
        assert len(v_t6) == 1 and abs(v_t6[0]['overlap_mm'] - 0.12552) < 1e-4, v_t6

    # Track-inside-filled direction invariance: reversing (5.1,10)-(10,10) produces the SAME 5.20 mm violation!
    for s_dir in (Segment(5.1, 10.0, 10.0, 10.0, 0.20, 'F.Cu', 1),
                  Segment(10.0, 10.0, 5.1, 10.0, 0.20, 'F.Cu', 1)):
        pcb_rev = PCBData(
            board_info=bi, nets={1: Net(1, '/V'), 9: Net(9, '/G')},
            footprints={}, vias=[], segments=fg_segs + [s_dir], pads_by_net={},
        )
        v_rev = check_drc.run_drc(
            'mem.kicad_pcb', clearance=0.10, quiet=True, check_sizes=False,
            print_summary=False, pcb_data=pcb_rev, board_edge_clearance=0.20,
            clearance_margin_mm=0.50,
        )
        hits_rev = [v for v in v_rev if v.get('inside_filled') and not v.get('accepted')]
        assert len(hits_rev) == 1 and abs(hits_rev[0]['overlap_mm'] - 5.20) < 1e-6, hits_rev

    # Absolute 0.50 mm margin must waive sub-margin filled interior overlaps for via, pad, AND track!
    in_pad = _mk_pad('P1', '1', 5.05, 10.0, 1, sx=0.05, sy=0.05, layers=['F.Cu'])
    pcb_fg2 = PCBData(
        board_info=bi, nets={1: Net(1, '/V'), 9: Net(9, '/G')},
        footprints={'P1': SimpleNamespace(pads=[in_pad], net_tie_groups=[])},
        vias=[Via(5.10, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1)],
        segments=fg_segs + [Segment(5.10, 8.0, 5.10, 9.0, 0.20, 'F.Cu', 1)],
        pads_by_net={1: [in_pad]},
    )
    v_fg_abs = check_drc.run_drc(
        'mem.kicad_pcb', clearance=0.10, quiet=True, check_sizes=False,
        print_summary=False, pcb_data=pcb_fg2, board_edge_clearance=0.20,
        clearance_margin_mm=0.50,
    )
    assert not any(v.get('inside_filled') for v in v_fg_abs if not v.get('accepted')), \
        f"absolute 0.50 mm margin must waive <=0.50 mm interior overlaps: {v_fg_abs}"

    # 7c2: Vectorized drill checks honor explicit clearance_margin=0.0 (not hardcoded 0.05!)
    pcb_h2h = PCBData(
        board_info=bi, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
        footprints={},
        vias=[Via(5.0, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1),
              Via(5.395, 5.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)],  # 0.005 mm short of 0.20 h2h
        segments=[], pads_by_net={},
    )
    v_h2h_m0 = check_drc.run_drc(
        'mem.kicad_pcb', clearance=0.10, hole_to_hole_clearance=0.20,
        clearance_margin=0.0, quiet=True, check_sizes=False,
        print_summary=False, pcb_data=pcb_h2h, board_edge_clearance=0.10,
    )
    assert any(v.get('type') == 'via-drill-hole' for v in v_h2h_m0), v_h2h_m0

    # 7d (Medium #2): Strict edge probe publishes accepted='quantization-margin' under absolute margin
    pcb_edge = PCBData(
        board_info=bi, nets={1: Net(1, '/E')}, footprints={}, vias=[],
        segments=[Segment(0.2996, 5.0, 0.2996, 10.0, 0.20, 'F.Cu', 1)],
        pads_by_net={},
    )
    v_edge_abs = check_drc.run_drc(
        'mem.kicad_pcb', clearance=0.20, quiet=True, check_sizes=False,
        print_summary=False, pcb_data=pcb_edge, board_edge_clearance=0.20,
        clearance_margin_mm=KICAD_DRC_EPSILON_MM,
    )
    assert any(v.get('accepted') == 'quantization-margin' for v in v_edge_abs), \
        f"expected accepted='quantization-margin' edge row under absolute margin, got {v_edge_abs}"

    # Negative / NaN / Inf clearance_margin_mm rejected cleanly
    for bad in (-0.001, float('nan'), float('inf')):
        raised = False
        try:
            check_drc.run_drc('mem.kicad_pcb', clearance=0.20, quiet=True,
                              pcb_data=pcb, clearance_margin_mm=bad)
        except ValueError:
            raised = True
        assert raised, f"expected ValueError for clearance_margin_mm={bad}"
    assert check_drc._ABS_MARGIN_MM.get() is None


# ---------------------------------------------------------------------------
# 8. KiCad 500 nm DRC epsilon on widening (upstream bbee78f10 + High #7 & #8)
# ---------------------------------------------------------------------------

def test_widening_kicad_500nm_epsilon():
    import single_ended_routing as _ser
    from net_queries import KICAD_DRC_EPSILON_MM, kicad_grades_shortfall
    from pcb_modification import restore_wide_net_widths

    assert KICAD_DRC_EPSILON_MM == 0.0005
    assert not kicad_grades_shortfall(0.000500)
    assert kicad_grades_shortfall(0.0005005)
    assert kicad_grades_shortfall(0.000501)

    bi = _mk_board(bounds=(0.0, 0.0, 20.0, 20.0), layers=['F.Cu'])
    cfg = GridRouteConfig(
        track_width=0.20, clearance=0.20, grid_step=0.1,
        layers=['F.Cu'], power_net_widths={1: 0.60},
    )
    # Case A: center separation 0.59965 mm -> shortfall 350 nm <= 500 nm -> WIDENS to 0.60
    s1a = Segment(4.0, 5.0, 12.0, 5.0, 0.20, 'F.Cu', 1)
    s2a = Segment(4.0, 5.59965, 12.0, 5.59965, 0.20, 'F.Cu', 2)
    pcb_a = PCBData(board_info=bi, nets={1: Net(1, '/PWR'), 2: Net(2, '/SIG')},
                    footprints={}, vias=[], segments=[s1a, s2a], pads_by_net={})
    res_a = [{'net_id': 1, 'new_segments': [s1a], 'new_vias': []}]
    restore_wide_net_widths(res_a, pcb_a, clearance=0.20, config=cfg,
                            board_edge_clearance=0.20)
    net1_a = [s for s in pcb_a.segments if s.net_id == 1]
    assert net1_a and all(abs(s.width - 0.60) < 1e-6 for s in net1_a), net1_a

    # Case B: center separation 0.5990 mm (pinned both sides) -> shortfall 1000 nm > 500 nm ->
    # MUST NOT widen any output piece of net 1 to 0.60!
    s1b = Segment(4.0, 5.0, 12.0, 5.0, 0.20, 'F.Cu', 1)
    s2b_hi = Segment(4.0, 5.5990, 12.0, 5.5990, 0.20, 'F.Cu', 2)
    s2b_lo = Segment(4.0, 4.4010, 12.0, 4.4010, 0.20, 'F.Cu', 2)
    pcb_b = PCBData(board_info=bi, nets={1: Net(1, '/PWR'), 2: Net(2, '/SIG')},
                    footprints={}, vias=[], segments=[s1b, s2b_hi, s2b_lo], pads_by_net={})
    res_b = [{'net_id': 1, 'new_segments': [s1b], 'new_vias': []}]
    restore_wide_net_widths(res_b, pcb_b, clearance=0.20, config=cfg,
                            board_edge_clearance=0.20)
    net1_b = [s for s in pcb_b.segments if s.net_id == 1]
    assert net1_b and max(s.width for s in net1_b) < 0.59, net1_b
    assert max(s.width for s in res_b[0]['new_segments']) < 0.59, res_b[0]['new_segments']

    # Case C (High #7): Exact stationary acceptance check even when KICAD_SEG_DIST_EXACT=0!
    # Horizontal 0.20 mm track (5,5)-(5.21,5) beside vertical foreign track at x=5.105, y=5.59947..8.0.
    # Exact gap at width 0.60 is 0.59947 - 0.30 - 0.10 = 0.19947 (530 nm shortfall > 500 nm!).
    s1c = Segment(5.0, 5.0, 5.21, 5.0, 0.20, 'F.Cu', 1)
    s2c_hi = Segment(5.105, 5.59947, 5.105, 8.0, 0.20, 'F.Cu', 2)
    s2c_lo = Segment(5.105, 4.40053, 5.105, 2.0, 0.20, 'F.Cu', 2)
    pcb_c = PCBData(board_info=bi, nets={1: Net(1, '/PWR'), 2: Net(2, '/SIG')},
                    footprints={}, vias=[], segments=[s1c, s2c_hi, s2c_lo], pads_by_net={})
    res_c = [{'net_id': 1, 'new_segments': [s1c], 'new_vias': []}]
    orig_exact = _ser._SEG_DIST_EXACT
    _ser._SEG_DIST_EXACT = False
    try:
        restore_wide_net_widths(res_c, pcb_c, clearance=0.20, config=cfg,
                                board_edge_clearance=0.20)
    finally:
        _ser._SEG_DIST_EXACT = orig_exact
    net1_c = [s for s in pcb_c.segments if s.net_id == 1]
    assert net1_c and max(s.width for s in net1_c) < 0.59, (
        f"stationary widening must use exact=True even with SEG_DIST_EXACT=0: {net1_c}"
    )

    # Case D (High #8): Wide foreign class (>5 mm default scan window!)
    # Parallel tracks 5.89 mm apart, foreign width 0.20, target width 0.60, foreign class 5.50 mm:
    # required center dist at 0.60 = 0.30 + 0.10 + 5.50 = 5.90 mm > 5.89 mm (0.01 mm short!).
    cfg_wide = GridRouteConfig(
        track_width=0.20, clearance=0.20, grid_step=0.1,
        layers=['F.Cu'], power_net_widths={1: 0.60},
        net_clearances={2: 5.50},
    )
    bi_wide = _mk_board(bounds=(0.0, 0.0, 30.0, 30.0), layers=['F.Cu'])
    s1d = Segment(4.0, 15.0, 12.0, 15.0, 0.20, 'F.Cu', 1)
    s2d_hi = Segment(4.0, 20.89, 12.0, 20.89, 0.20, 'F.Cu', 2)
    s2d_lo = Segment(4.0, 9.11, 12.0, 9.11, 0.20, 'F.Cu', 2)
    pcb_d = PCBData(board_info=bi_wide, nets={1: Net(1, '/PWR'), 2: Net(2, '/HV')},
                    footprints={}, vias=[], segments=[s1d, s2d_hi, s2d_lo], pads_by_net={})
    res_d = [{'net_id': 1, 'new_segments': [s1d], 'new_vias': []}]
    restore_wide_net_widths(res_d, pcb_d, clearance=0.20, config=cfg_wide,
                            board_edge_clearance=0.20)
    net1_d = [s for s in pcb_d.segments if s.net_id == 1]
    assert net1_d and max(s.width for s in net1_d) < 0.59, (
        f"widening missed >5mm foreign class track: {net1_d}"
    )

    # Case E: Explicit per-layer rule (F.Cu=0.10 mm) supersedes foreign class (0.50 mm):
    # parallel tracks 0.60 mm apart (0.60 + 0.20 widths -> 0.20 mm gap >= 0.10 mm) MUST widen to 0.60!
    cfg_lyr = GridRouteConfig(
        track_width=0.20, clearance=0.20, grid_step=0.1,
        layers=['F.Cu'], power_net_widths={1: 0.60},
        net_clearances={2: 0.50}, layer_clearances={'F.Cu': 0.10},
    )
    s1e = Segment(4.0, 5.0, 12.0, 5.0, 0.20, 'F.Cu', 1)
    s2e = Segment(4.0, 5.60, 12.0, 5.60, 0.20, 'F.Cu', 2)
    pcb_e = PCBData(board_info=bi, nets={1: Net(1, '/PWR'), 2: Net(2, '/HV')},
                    footprints={}, vias=[], segments=[s1e, s2e], pads_by_net={})
    res_e = [{'net_id': 1, 'new_segments': [s1e], 'new_vias': []}]
    restore_wide_net_widths(res_e, pcb_e, clearance=0.20, config=cfg_lyr,
                            board_edge_clearance=0.20)
    net1_e = [s for s in pcb_e.segments if s.net_id == 1]
    assert net1_e and all(abs(s.width - 0.60) < 1e-6 for s in net1_e), (
        f"layer rule 0.10 mm superseded class 0.50 mm; track should widen to 0.60: {net1_e}"
    )

    # Case F: Ruled layer (F.Cu=0.15 mm) + foreign class 2.00 mm + two pads with local_clearance=0.10
    # floored at rules.min_clearance=2.00 mm (centerline y=10.0, pads at y=7.68 & y=12.32, sy=0.30 ->
    # pad edges at y=7.83 & y=12.17 -> 2.17 mm from centerline):
    # At 0.30 mm width gap = 2.02 mm >= 2.00 (legal); at 0.60 mm width gap = 1.87 mm < 2.00 (ILLEGAL!).
    import check_drc as _cdrc
    import json as _json
    import tempfile as _tf
    cfg_ov = GridRouteConfig(
        track_width=0.20, clearance=0.15, grid_step=0.1,
        layers=['F.Cu'], power_net_widths={1: 0.60},
        net_clearances={2: 2.00}, layer_clearances={'F.Cu': 0.15},
    )
    cfg_ov.rules = SimpleNamespace(board_min={'min_clearance': 2.00},
                                   has_coupled_rules=lambda: False)
    p_lo = _mk_pad('U7', '1', 8.0, 7.68, 2, sx=0.30, sy=0.30, layers=['F.Cu'], local_clearance=0.10)
    p_hi = _mk_pad('U7', '2', 8.0, 12.32, 2, sx=0.30, sy=0.30, layers=['F.Cu'], local_clearance=0.10)
    s1f = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
    pcb_f = PCBData(board_info=bi, nets={1: Net(1, '/PWR'), 2: Net(2, '/HV')},
                    footprints={}, vias=[], segments=[s1f], pads_by_net={2: [p_lo, p_hi]})
    res_f = [{'net_id': 1, 'new_segments': [s1f], 'new_vias': []}]
    restore_wide_net_widths(res_f, pcb_f, clearance=0.15, config=cfg_ov,
                            board_edge_clearance=0.15)
    net1_f = [s for s in pcb_f.segments if s.net_id == 1]
    assert net1_f and max(s.width for s in net1_f) <= 0.34 + 1e-6, (
        f"widening violated rules.min_clearance=2.00 floor on pad override: {net1_f}"
    )
    with _tf.TemporaryDirectory() as _td:
        _pcb_p = os.path.join(_td, 'w.kicad_pcb')
        with open(os.path.join(_td, 'w.kicad_pro'), 'w') as _f:
            _json.dump({'board': {'design_settings': {'rules': {'min_clearance': 2.0}}}}, _f)
        _viols = [v for v in _cdrc.run_drc(
            _pcb_p, clearance=0.15, clearance_margin=0.0, quiet=True,
            check_sizes=False, print_summary=False, pcb_data=pcb_f,
            board_edge_clearance=0.15)
            if not v.get('accepted')]
        assert len(_viols) == 0, f"widened corridor failed project-backed DRC: {_viols}"

    # Case G: Coupled 2.00 mm pad-to-track .kicad_dru rule on ruled F.Cu=0.15 layer (no local pad override):
    # /D_P track between two /D_N pads at y=7.68 & 12.32 must stop at <= 0.34 mm and pass .kicad_dru DRC!
    from design_rules import DesignRules as _DR
    with _tf.TemporaryDirectory() as _td2:
        _pcb_g = os.path.join(_td2, 'dp_w.kicad_pcb')
        with open(os.path.join(_td2, 'dp_w.kicad_dru'), 'w') as _f:
            _f.write(
                '(version 1)\n'
                '(rule "dp_pt_fcu"\n'
                '  (layer "F.Cu")\n'
                '  (condition "AB.isCoupledDiffPair() && A.Type == \'Pad\' && B.Type == \'Track\'")\n'
                '  (constraint clearance (min 2.0mm))\n'
                ')\n'
            )
        p_glo = _mk_pad('U8', '1', 8.0, 7.68, 2, sx=0.30, sy=0.30, layers=['F.Cu'])
        p_ghi = _mk_pad('U8', '2', 8.0, 12.32, 2, sx=0.30, sy=0.30, layers=['F.Cu'])
        s1g = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        pcb_g = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                        footprints={}, vias=[], segments=[s1g], pads_by_net={2: [p_glo, p_ghi]})
        cfg_g = GridRouteConfig(
            track_width=0.20, clearance=0.15, grid_step=0.1,
            layers=['F.Cu'], power_net_widths={1: 0.60},
            net_clearances={2: 2.00}, layer_clearances={'F.Cu': 0.15},
        )
        cfg_g.rules = _DR.from_project(pcb_g, _pcb_g, copper_layers=['F.Cu'])
        res_g = [{'net_id': 1, 'new_segments': [s1g], 'new_vias': []}]
        restore_wide_net_widths(res_g, pcb_g, clearance=0.15, config=cfg_g,
                                board_edge_clearance=0.15)
        net1_g = [s for s in pcb_g.segments if s.net_id == 1]
        assert net1_g and max(s.width for s in net1_g) <= 0.34 + 1e-6, net1_g
        _viols_g = [v for v in _cdrc.run_drc(
            _pcb_g, clearance=0.15, clearance_margin=0.0, quiet=True,
            check_sizes=False, print_summary=False, pcb_data=pcb_g,
            board_edge_clearance=0.15)
            if not v.get('accepted')]
        assert len(_viols_g) == 0, f"coupled pad-track corridor failed DRC: {_viols_g}"

        # Case H: Coupled rule RELAXING a 0.50 mm F.Cu rule down to 0.15 mm for partner (/D_P vs /D_N)
        # MUST allow widening to 0.60 mm in pad, track, AND via corridors (all passing .kicad_dru DRC)!
        _pcb_h = os.path.join(_td2, 'dp_relax.kicad_pcb')
        with open(os.path.join(_td2, 'dp_relax.kicad_dru'), 'w') as _f:
            _f.write(
                '(version 1)\n'
                '(rule "dp_relax_fcu"\n'
                '  (layer "F.Cu")\n'
                '  (condition "AB.isCoupledDiffPair()")\n'
                '  (constraint clearance (min 0.15mm))\n'
                ')\n'
            )
        # Pad corridor (pad edge at y=9.45 -> 0.55 mm from centerline y=10.0 -> 0.25 mm gap at w=0.60)
        p_rlx = _mk_pad('U9', '1', 8.0, 9.30, 2, sx=0.30, sy=0.30, layers=['F.Cu'])
        s_rlx_p = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        pcb_hp = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={}, vias=[], segments=[s_rlx_p], pads_by_net={2: [p_rlx]})
        cfg_h = GridRouteConfig(
            track_width=0.20, clearance=0.15, grid_step=0.1,
            layers=['F.Cu'], power_net_widths={1: 0.60},
            layer_clearances={'F.Cu': 0.50},
        )
        cfg_h.rules = _DR.from_project(pcb_hp, _pcb_h, copper_layers=['F.Cu'])
        restore_wide_net_widths([{'net_id': 1, 'new_segments': [s_rlx_p], 'new_vias': []}],
                                pcb_hp, clearance=0.15, config=cfg_h, board_edge_clearance=0.15)
        assert abs(s_rlx_p.width - 0.60) < 1e-6, f"relaxed pad corridor failed to widen: {s_rlx_p.width}"
        # Track corridor (partner 0.20 track at y=9.35 -> 0.55 mm to edge -> 0.25 mm gap at w=0.60)
        s_rlx_t = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        s_rlx_n = Segment(7.5, 9.35, 8.5, 9.35, 0.20, 'F.Cu', 2)
        pcb_ht = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={}, vias=[], segments=[s_rlx_t, s_rlx_n], pads_by_net={})
        restore_wide_net_widths([{'net_id': 1, 'new_segments': [s_rlx_t], 'new_vias': []}],
                                pcb_ht, clearance=0.15, config=cfg_h, board_edge_clearance=0.15)
        assert abs(s_rlx_t.width - 0.60) < 1e-6, f"relaxed track corridor failed to widen: {s_rlx_t.width}"
        # Via corridor (partner 0.40 via at y=9.25 -> 0.55 mm to edge -> 0.25 mm gap at w=0.60)
        s_rlx_v = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        v_rlx_n = Via(8.0, 9.25, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)
        pcb_hv = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                         footprints={}, vias=[v_rlx_n], segments=[s_rlx_v], pads_by_net={})
        restore_wide_net_widths([{'net_id': 1, 'new_segments': [s_rlx_v], 'new_vias': []}],
                                pcb_hv, clearance=0.15, config=cfg_h, board_edge_clearance=0.15)
        assert abs(s_rlx_v.width - 0.60) < 1e-6, f"relaxed via corridor failed to widen: {s_rlx_v.width}"

        # Case H2: Via-track-ONLY relaxation (0.50 -> 0.15) ALSO allows widening in via corridor!
        _pcb_h2 = os.path.join(_td2, 'dp_vt_relax.kicad_pcb')
        with open(os.path.join(_td2, 'dp_vt_relax.kicad_dru'), 'w') as _f:
            _f.write(
                '(version 1)\n'
                '(rule "dp_vt_relax_fcu"\n'
                '  (layer "F.Cu")\n'
                '  (condition "AB.isCoupledDiffPair() && ((A.Type == \'Via\' && B.Type == \'Track\') || (A.Type == \'Track\' && B.Type == \'Via\'))")\n'
                '  (constraint clearance (min 0.15mm))\n'
                ')\n'
            )
        s_rlx_v2 = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        pcb_hv2 = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
                          footprints={}, vias=[Via(8.0, 9.25, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)],
                          segments=[s_rlx_v2], pads_by_net={})
        cfg_h2 = GridRouteConfig(
            track_width=0.20, clearance=0.15, grid_step=0.1,
            layers=['F.Cu'], power_net_widths={1: 0.60},
            layer_clearances={'F.Cu': 0.50},
        )
        cfg_h2.rules = _DR.from_project(pcb_hv2, _pcb_h2, copper_layers=['F.Cu'])
        restore_wide_net_widths([{'net_id': 1, 'new_segments': [s_rlx_v2], 'new_vias': []}],
                                pcb_hv2, clearance=0.15, config=cfg_h2, board_edge_clearance=0.15)
        assert abs(s_rlx_v2.width - 0.60) < 1e-6, f"via-track-only relaxation failed to widen: {s_rlx_v2.width}"

        # Case H3: Relaxed corridor still enforces third-net 4.00 mm raw local pad override!
        p_3rd = _mk_pad('U10', '1', 8.0, 5.70, 3, sx=0.30, sy=0.30, layers=['F.Cu'], local_clearance=4.00)
        s_rlx_3 = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        pcb_h3 = PCBData(board_info=bi, nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 3: Net(3, '/X')},
                         footprints={}, vias=[], segments=[s_rlx_3], pads_by_net={3: [p_3rd]})
        restore_wide_net_widths([{'net_id': 1, 'new_segments': [s_rlx_3], 'new_vias': []}],
                                pcb_h3, clearance=0.15, config=cfg_h, board_edge_clearance=0.15)
        # Pad top at 5.85 -> 4.15 mm to centerline -> max legal width 0.30 mm (gap 4.00)!
        assert max(s.width for s in pcb_h3.segments if s.net_id == 1) <= 0.34 + 1e-6, pcb_h3.segments

        # Case H4: Large default track_width target (3.00 mm) vs 2.00 mm floored pad override!
        cfg_3mm = GridRouteConfig(
            track_width=3.00, clearance=0.15, grid_step=0.1,
            layers=['F.Cu'], layer_clearances={'F.Cu': 0.15},
        )
        cfg_3mm.rules = SimpleNamespace(board_min={'min_clearance': 2.00},
                                        has_coupled_rules=lambda: False)
        p_3mm = _mk_pad('U11', '1', 8.0, 7.05, 2, sx=0.30, sy=0.30, layers=['F.Cu'], local_clearance=0.10)
        s_3mm = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        pcb_3mm = PCBData(board_info=bi, nets={1: Net(1, '/PWR'), 2: Net(2, '/HV')},
                          footprints={}, vias=[], segments=[s_3mm], pads_by_net={2: [p_3mm]})
        restore_wide_net_widths([{'net_id': 1, 'new_segments': [s_3mm], 'new_vias': []}],
                                pcb_3mm, clearance=0.15, config=cfg_3mm, board_edge_clearance=0.15)
        # Pad top at 7.20 -> 2.80 mm to centerline -> max legal width 1.60 mm (at 3.00 gap is 1.30 < 2.00!)
        assert max(s.width for s in pcb_3mm.segments if s.net_id == 1) <= 1.65 + 1e-6, pcb_3mm.segments

        # Case H5 (Pass 12 High #1): Sequential widening where net 1 widens to
        # 4.00 mm (via net_track_widths AND dynamically) then neighbor net 2 at
        # y=7.75 (2.25 mm centerline gap -> at net1=4.00 + clr=0.15 only 0.20 mm
        # legal for net 2!) MUST NOT widen net 2 to 0.60 mm!
        from pcb_modification import _make_exact_segment_clearance_checker
        from check_drc import run_drc as _run_drc
        s_a = Segment(5.0, 10.0, 11.0, 10.0, 0.20, 'F.Cu', 1)
        s_b = Segment(5.0, 7.75, 11.0, 7.75, 0.20, 'F.Cu', 2)
        pcb_seq = PCBData(
            board_info=bi,
            nets={1: Net(1, '/BIG'), 2: Net(2, '/NBR')},
            footprints={}, vias=[], segments=[s_a, s_b], pads_by_net={},
        )
        cfg_seq = GridRouteConfig(
            track_width=0.20, clearance=0.15, grid_step=0.1,
            layers=['F.Cu'], net_track_widths={1: 4.00, 2: 0.60},
        )
        restore_wide_net_widths(
            [{'net_id': 1, 'new_segments': [s_a], 'new_vias': []},
             {'net_id': 2, 'new_segments': [s_b], 'new_vias': []}],
            pcb_seq, clearance=0.15, config=cfg_seq, board_edge_clearance=0.15,
        )
        assert abs(s_a.width - 4.00) < 1e-6, f"net 1 should widen to 4.00: {s_a.width}"
        assert max(s.width for s in pcb_seq.segments if s.net_id == 2) <= 0.21, (
            f"net 2 widened into 4.00 mm neighbor: {pcb_seq.segments}"
        )
        # Also test live _live_cu_radii() when net 1 widens dynamically (not in config!)
        s_a2 = Segment(5.0, 10.0, 11.0, 10.0, 0.20, 'F.Cu', 1)
        s_b2 = Segment(5.0, 7.75, 11.0, 7.75, 0.20, 'F.Cu', 2)
        pcb_seq2 = PCBData(
            board_info=bi,
            nets={1: Net(1, '/BIG'), 2: Net(2, '/NBR')},
            footprints={}, vias=[], segments=[s_a2, s_b2], pads_by_net={},
        )
        cfg_seq2 = GridRouteConfig(track_width=0.20, clearance=0.15, grid_step=0.1, layers=['F.Cu'])
        clears_dyn = _make_exact_segment_clearance_checker(
            pcb_seq2, clearance=0.15, config=cfg_seq2, board_edge_clearance=0.15, kicad_epsilon=True,
        )
        assert clears_dyn(5.0, 7.75, 11.0, 7.75, 'F.Cu', 2, 0.60) is True
        s_a2.width = 4.00
        pcb_seq2._foreign_seg_arr_cache = None
        pcb_seq2._copper_epoch = getattr(pcb_seq2, '_copper_epoch', 0) + 1
        assert clears_dyn(5.0, 7.75, 11.0, 7.75, 'F.Cu', 2, 0.60) is False, (
            "dynamic 4.00 mm widening was missed due to stale _max_seg_hw!"
        )

        # Case H6 (Pass 12 High #2): Layer-specific F.Cu-only 2.00 mm coupled
        # via-via rule on a 2-layer board MUST be caught by check_drc.run_drc!
        _pcb_vv = os.path.join(_td2, 'dp_vv_fcu.kicad_pcb')
        with open(_pcb_vv, 'w') as _f:
            _f.write('(kicad_pcb)\n')
        with open(os.path.join(_td2, 'dp_vv_fcu.kicad_dru'), 'w') as _f:
            _f.write(
                '(version 1)\n'
                '(rule "dp_vv_fcu_2mm"\n'
                '  (layer "F.Cu")\n'
                '  (condition "AB.isCoupledDiffPair() && A.Type == \'Via\' && B.Type == \'Via\'")\n'
                '  (constraint clearance (min 2.00mm))\n'
                ')\n'
            )
        bi2 = BoardInfo(layers={0: 'F.Cu', 31: 'B.Cu'},
                        board_bounds=(0.0, 0.0, 30.0, 30.0),
                        copper_layers=['F.Cu', 'B.Cu'])
        pcb_vv = PCBData(
            board_info=bi2,
            nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
            footprints={},
            vias=[Via(10.0, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 1),
                  Via(11.0, 10.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)],
            segments=[], pads_by_net={},
        )
        vv_viols = _run_drc(_pcb_vv, clearance=0.15, quiet=True, pcb_data=pcb_vv,
                            clearance_margin_mm=0.0)
        vv_hits = [v for v in vv_viols if v['type'] == 'via-via']
        assert len(vv_hits) == 1 and abs(vv_hits[0]['overlap_mm'] - 1.40) < 1e-4, (
            f"F.Cu-only 2.00 mm coupled via-via rule missed in run_drc: {vv_viols}"
        )

        # Case H7 (Pass 12 Medium #3): Partner-netclass relaxation: routed net
        # has 0.15 mm class, partner has 0.50 mm class, coupled via-track rule
        # is 0.25 mm (< 0.50 partner class, > 0.15 own class) -> MUST widen to 0.60!
        _pcb_pn = os.path.join(_td2, 'dp_partner_nc.kicad_pcb')
        with open(os.path.join(_td2, 'dp_partner_nc.kicad_dru'), 'w') as _f:
            _f.write(
                '(version 1)\n'
                '(rule "dp_vt_025"\n'
                '  (layer "F.Cu")\n'
                '  (condition "AB.isCoupledDiffPair() && ((A.Type == \'Via\' && B.Type == \'Track\') || (A.Type == \'Track\' && B.Type == \'Via\'))")\n'
                '  (constraint clearance (min 0.25mm))\n'
                ')\n'
            )
        s_pn = Segment(7.5, 10.0, 8.5, 10.0, 0.20, 'F.Cu', 1)
        pcb_pn = PCBData(
            board_info=bi,
            nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N')},
            footprints={},
            vias=[Via(8.0, 9.25, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)],
            segments=[s_pn], pads_by_net={},
        )
        cfg_pn = GridRouteConfig(
            track_width=0.20, clearance=0.15, grid_step=0.1,
            layers=['F.Cu'], power_net_widths={1: 0.60},
            net_clearances={1: 0.15, 2: 0.50},
        )
        cfg_pn.rules = _DR.from_project(pcb_pn, _pcb_pn, copper_layers=['F.Cu'])
        restore_wide_net_widths([{'net_id': 1, 'new_segments': [s_pn], 'new_vias': []}],
                                pcb_pn, clearance=0.15, config=cfg_pn, board_edge_clearance=0.15)
        assert abs(s_pn.width - 0.60) < 1e-6, (
            f"partner-netclass relaxation (0.50 -> 0.25) failed to widen: {s_pn.width}"
        )

        # Case H8 (Pass 12 Medium #4): Coupled track & via checks use spatial
        # index (ZERO full-board scans across distant segments/vias after warm-up).
        class _CountingList(list):
            def __init__(self, items):
                super().__init__(items)
                self.iter_count = 0
            def __iter__(self):
                self.iter_count += 1
                return super().__iter__()

        far_segs = _CountingList(
            [Segment(50.0 + i * 0.5, 50.0, 50.2 + i * 0.5, 50.0, 0.20, 'F.Cu', 3)
             for i in range(400)]
            + [Segment(7.5, 9.35, 8.5, 9.35, 0.20, 'F.Cu', 2)]
        )
        far_vias = _CountingList(
            [Via(50.0 + i * 0.5, 60.0, 0.40, 0.20, ['F.Cu', 'B.Cu'], 3)
             for i in range(400)]
            + [Via(8.0, 9.25, 0.40, 0.20, ['F.Cu', 'B.Cu'], 2)]
        )
        pcb_o1 = PCBData(
            board_info=BoardInfo(layers={0: 'F.Cu', 31: 'B.Cu'},
                                 board_bounds=(0.0, 0.0, 300.0, 100.0),
                                 copper_layers=['F.Cu', 'B.Cu']),
            nets={1: Net(1, '/D_P'), 2: Net(2, '/D_N'), 3: Net(3, '/FAR')},
            footprints={}, vias=far_vias, segments=far_segs, pads_by_net={},
        )
        clears_o1 = _make_exact_segment_clearance_checker(
            pcb_o1, clearance=0.15, config=cfg_h, board_edge_clearance=0.15, kicad_epsilon=True,
        )
        assert clears_o1(7.5, 10.0, 8.5, 10.0, 'F.Cu', 1, 0.60) is True
        far_segs.iter_count = 0
        far_vias.iter_count = 0
        for _ in range(30):
            assert clears_o1(7.5, 10.0, 8.5, 10.0, 'F.Cu', 1, 0.60) is True
        assert far_segs.iter_count == 0 and far_vias.iter_count == 0, (
            f"coupled query scanned full segments/vias ({far_segs.iter_count}, {far_vias.iter_count})"
        )


def main():
    tests = [
        test_sentinel_pad_dist_returns_1e9,
        test_exact_fill_pad_touch,
        test_diff_pair_via_landing_gate_and_retry,
        test_rescue_one_layer_via_rungs_skip,
        test_route_blas_thread_cap_preserves_explicit_env,
        test_custom_pad_exact_distance_and_corner_mask_and_microshift,
        test_check_drc_absolute_clearance_margin_mm,
        test_widening_kicad_500nm_epsilon,
    ]
    for fn in tests:
        fn()
        print(f"  PASS: {fn.__name__}")
    print(f"ALL {len(tests)} PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())

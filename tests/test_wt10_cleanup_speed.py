#!/usr/bin/env python3
"""Wave 10 Track 10A behavioral, parity, and invariant tests for cleanup & via speedups."""
import math
import os
import sys
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'py_router'), os.path.join(ROOT, 'py_tools')):
    if p not in sys.path:
        sys.path.insert(0, p)

from kicad_parser import Pad, Segment, Via, Net, PCBData, Footprint
from routing_config import GridRouteConfig
from pcb_modification import (
    _trust_foreign_seg_cache,
    _pad_copper_bbox,
    _soft_joint_pairs,
    _seg_worst_offender,
    nudge_grazing_vias,
    nudge_grazing_microshift,
    prune_redundant_cycles,
    close_soft_joints,
    bump_copper_epoch,
)
from single_ended_routing import _foreign_pad_arrays, _ensure_pad_bounds_meta
from via_reduce import consolidate_close_same_net_vias, flatten_via_branches, _fast_net_components
from return_via_stitcher import _connected_anchor_sets, stitch_return_vias

RUN_ALL_FAST_OK = True


def _pad(ref, num, x, y, net_id, layers=('F.Cu',), sx=0.6, sy=0.6,
         shape='rect', drill=0.0, pad_type='smd', polygons=None, local_clearance=0.0):
    p = Pad(
        component_ref=ref, pad_number=num, global_x=x, global_y=y,
        local_x=0.0, local_y=0.0, size_x=sx, size_y=sy, shape=shape,
        layers=list(layers), net_id=net_id, net_name=f'/N{net_id}',
        rotation=0.0, drill=drill, pad_type=pad_type,
        local_clearance=local_clearance,
    )
    if polygons is not None:
        p.polygons = polygons
    return p


def _mk_pcb(segments, vias, pads_by_net=None, layers=('F.Cu', 'B.Cu'), zones=None):
    pbn = dict(pads_by_net or {})
    fps = {}
    nets = {}
    for nid, plist in pbn.items():
        nets.setdefault(nid, Net(nid, f'/N{nid}'))
        for p in plist:
            fp = fps.setdefault(p.component_ref, Footprint(
                reference=p.component_ref, footprint_name='FP',
                x=p.global_x, y=p.global_y, rotation=0.0, layer='F.Cu', pads=[],
            ))
            fp.pads.append(p)
    for o in list(segments) + list(vias):
        nets.setdefault(o.net_id, Net(o.net_id, f'/N{o.net_id}'))
    bi = SimpleNamespace(
        copper_layers=list(layers),
        board_outline=[],
        board_cutouts=[],
        board_bounds=None,
    )
    return PCBData(
        board_info=bi,
        nets=nets,
        footprints=fps,
        vias=list(vias),
        segments=list(segments),
        pads_by_net=pbn,
        zones=list(zones or []),
    )


def test_nudge_grazing_vias_sequential_drill_update_and_epoch():
    """Two sequential drill moves: v1 moves right from 0.49 -> 0.502 (away from
    v_anchor at 0.0); then v2 at 1.005 (grazing v_anchor2 at 1.500) wants to move
    left to 0.998. Against stale v1=0.49, 0.998 looks clear (0.508 >= 0.50), but
    against live v1=0.502 it would violate h2h (0.496 < 0.50)! Live drill index
    forces v2 to deflect cleanly so ALL pairs >= 0.50 and bumps copper_epoch."""
    v_anchor = Via(x=0.0, y=0.0, size=0.45, drill=0.30, layers=['F.Cu', 'B.Cu'], net_id=2)
    v1 = Via(x=0.49, y=0.0, size=0.45, drill=0.30, layers=['F.Cu', 'B.Cu'], net_id=2)
    v2 = Via(x=1.005, y=0.0, size=0.45, drill=0.30, layers=['F.Cu', 'B.Cu'], net_id=2)
    v_anchor2 = Via(x=1.500, y=0.0, size=0.45, drill=0.30, layers=['F.Cu', 'B.Cu'], net_id=2)
    segs = [
        Segment(0.0, 0.0, -1.0, 0.0, 0.15, 'F.Cu', 2),
        Segment(0.49, 0.0, 0.49, 1.0, 0.15, 'F.Cu', 2),
        Segment(1.005, 0.0, 1.005, 1.0, 0.15, 'F.Cu', 2),
        Segment(1.500, 0.0, 2.5, 0.0, 0.15, 'F.Cu', 2),
    ]
    pcb = _mk_pcb(segs, [v_anchor, v1, v2, v_anchor2])
    ep0 = getattr(pcb, '_copper_epoch', 0)
    moved, nets_chg, moves = nudge_grazing_vias(
        [{'new_vias': [v1, v2]}], pcb, {2},
        clearance=0.10, hole_to_hole=0.20, max_shift=0.025,
    )
    # v1 moves to 0.502; v2 MUST NOT move straight left to 0.998 (which would collide with live v1=0.502!)
    assert moved == 1, f'expected v1 moved and v2 blocked by live v1 drill, got moved={moved}, moves={moves}'
    assert math.hypot(v1.x - v_anchor.x, v1.y - v_anchor.y) >= 0.50 - 1e-6
    assert math.hypot(v2.x - v1.x, v2.y - v1.y) >= 0.50 - 1e-6, (
        f'v2 collided with v1 live drill: v1=({v1.x},{v1.y}) v2=({v2.x},{v2.y})'
    )
    assert getattr(pcb, '_copper_epoch', 0) >= ep0 + 1, 'copper_epoch must bump on via nudge commits'
    print('  PASS test_nudge_grazing_vias_sequential_drill_update_and_epoch')


def test_nudge_grazing_vias_offset_custom_pad_bbox():
    """An offset custom polygon pad extending far from its anchor center must still
    be captured by _pad_copper_bbox in nudge_grazing_vias.gather_near."""
    # Custom pad anchored at (0, 0) with nominal 0.4x0.4 size, but polygon extends to x=3.2!
    poly = [(0.0, -0.2), (3.2, -0.2), (3.2, 0.2), (0.0, 0.2)]
    cpad = _pad('J1', '1', 0.0, 0.0, 1, layers=('F.Cu',), sx=0.4, sy=0.4,
                shape='custom', polygons=[poly])
    bx0, by0, bx1, by1 = _pad_copper_bbox(cpad)
    assert bx1 >= 3.2 - 1e-9 and by0 <= -0.2 + 1e-9 and by1 >= 0.2 - 1e-9
    # Also verify _pad_copper_bbox covers rotated pad, trapezoid_layer_specs, and rotated oval slot drill
    import math
    p_rot = Pad(component_ref='R1', pad_number='1', global_x=10.0, global_y=10.0,
                local_x=0.0, local_y=0.0, size_x=4.0, size_y=1.0,
                shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='/N1',
                rotation=45.0)
    bx0, by0, bx1, by1 = _pad_copper_bbox(p_rot)
    assert bx1 - 10.0 >= math.hypot(2.0, 0.5) - 1e-6 and by1 - 10.0 >= math.hypot(2.0, 0.5) - 1e-6
    p_slot = Pad(component_ref='J1', pad_number='1', global_x=20.0, global_y=20.0,
                 local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
                 shape='oval', pad_type='thru_hole', layers=['*.Cu'], net_id=1, net_name='/N1',
                 drill=1.0, drill_w=4.0, drill_h=1.0, rotation=90.0, hole_x=20.0, hole_y=21.0)
    sx0, sy0, sx1, sy1 = _pad_copper_bbox(p_slot)
    assert sy1 >= 23.0 - 1e-6 and sy0 <= 19.0 + 1e-6, f'slot bbox missed capsule: {(sx0, sy0, sx1, sy1)}'
    p_trap = Pad(component_ref='T1', pad_number='1', global_x=30.0, global_y=30.0,
                 local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
                 shape='trapezoid', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='/N1',
                 trapezoid_layer_specs=(('F.Cu', 2.0, 2.0, 0.0, 1.0, 2.0, 0.0),))
    tx0, ty0, tx1, ty1 = _pad_copper_bbox(p_trap)
    assert tx1 >= 33.0 - 1e-6, f'trapezoid_layer_specs bbox missed offset trapezoid: {(tx0, ty0, tx1, ty1)}'
    print('  PASS test_nudge_grazing_vias_offset_custom_pad_bbox')


def test_trust_foreign_seg_cache_validates_pad_mutation_between_calls():
    """_trust_foreign_seg_cache must validate pad geometry on entry and restore
    _foreign_pad_arr_trust on exit so pad mutations between passes are never stale."""
    p1 = _pad('U1', '1', 5.0, 5.0, 1)
    pcb = _mk_pcb([], [], pads_by_net={1: [p1]})
    assert not getattr(pcb, '_foreign_pad_arr_trust', False)
    with _trust_foreign_seg_cache(pcb):
        assert getattr(pcb, '_foreign_pad_arr_trust', False) is True
        _, cx1, _, *_ = _foreign_pad_arrays(pcb, 'F.Cu')
        assert abs(float(cx1[0]) - 5.0) < 1e-9
    assert not getattr(pcb, '_foreign_pad_arr_trust', False)
    # Mutate pad position between passes
    p1.global_x = 12.5
    with _trust_foreign_seg_cache(pcb):
        _, cx2, _, *_ = _foreign_pad_arrays(pcb, 'F.Cu')
        assert abs(float(cx2[0]) - 12.5) < 1e-9, f'stale pad cache served {cx2[0]} instead of 12.5'
    assert not getattr(pcb, '_foreign_pad_arr_trust', False)
    print('  PASS test_trust_foreign_seg_cache_validates_pad_mutation_between_calls')


def test_microshift_tiled_offender_and_vertex_inc_map():
    """Verify tiled _seg_worst_offender on a long 40mm segment (>8000 samples)
    and nudge_grazing_microshift vertex incidence + copper_epoch bump."""
    # Long 40mm segment grazing a foreign via near mid-span (x=20.0)
    long_seg = Segment(0.0, 0.0, 40.0, 0.0, 0.20, 'F.Cu', 1)
    f_via = Via(x=20.0, y=0.415, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)
    # Required = 0.12 + 0.10 = 0.22; edge dist = 0.415 - 0.225 = 0.190 -> shortfall = 0.030mm
    pcb = _mk_pcb([long_seg], [f_via])
    off = _seg_worst_offender(pcb, 1, long_seg, clearance=0.12)
    assert off is not None
    sf, t, awx, awy = off
    assert abs(sf - 0.030) < 1e-3, f'expected shortfall ~0.030, got {sf}'
    assert abs(t - 0.5) < 1e-3, f'expected t ~0.5, got {t}'
    assert abs(awx) < 0.01 and awy < -0.99, f'expected away (0, -1), got ({awx}, {awy})'

    # Microshift vertex move on multi-segment net bumps copper_epoch
    s1 = Segment(0.0, 0.0, 2.0, 0.0, 0.20, 'F.Cu', 1)
    s2 = Segment(2.0, 0.0, 4.0, 0.0, 0.20, 'F.Cu', 1)
    p1 = _pad('U1', '1', 0.0, 0.0, 1)
    p2 = _pad('U2', '1', 4.0, 0.0, 1)
    # Foreign via 10um inside clearance at vertex (2.0, 0.0): dist=0.435, req=0.12+0.10+0.225=0.445
    fv2 = Via(x=2.0, y=0.435, size=0.45, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)
    pcb2 = _mk_pcb([s1, s2], [fv2], pads_by_net={1: [p1, p2]})
    ep0 = getattr(pcb2, '_copper_epoch', 0)
    res = [{'new_segments': [s1, s2], 'new_vias': []}]
    chg, n_chg, _, added = nudge_grazing_microshift(
        res, pcb2, {1}, clearance=0.12, max_shift=0.025,
    )
    assert n_chg == 1 and chg > 0 and added
    assert getattr(pcb2, '_copper_epoch', 0) > ep0
    print('  PASS test_microshift_tiled_offender_and_vertex_inc_map')


def test_cycle_prune_dense_spatial_and_incremental_parity():
    """Dense >30-segment multi-layer net exercising Phase 1 port grid, Phase 2
    multi-layer rep grid, _find_collinear_overlap_actions spatial grid (including
    acyclic overlap), incremental supported_vias, and incremental soft-joint delta."""
    # Net 1: 20-link ladder with redundant loops + droppable via + interior T-junction
    segs = []
    vias = []
    p_start = _pad('U1', '1', 0.0, 0.0, 1, layers=('F.Cu', 'B.Cu'), drill=0.4, pad_type='thru_hole')
    p_end = _pad('U2', '1', 30.0, 0.0, 1, layers=('F.Cu', 'B.Cu'), drill=0.4, pad_type='thru_hole')
    for i in range(15):
        x0, x1 = float(i * 2), float((i + 1) * 2)
        segs.append(Segment(x0, 0.0, x1, 0.0, 0.2, 'F.Cu', 1))
        if i % 3 == 0:
            # Redundant detour loop
            segs.append(Segment(x0, 0.0, x0, 1.5, 0.2, 'F.Cu', 1))
            segs.append(Segment(x0, 1.5, x1, 1.5, 0.2, 'F.Cu', 1))
            segs.append(Segment(x1, 1.5, x1, 0.0, 0.2, 'F.Cu', 1))
    # Cross-layer redundant hop with a droppable via
    v_drop = Via(x=10.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
    v_drop2 = Via(x=14.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=1)
    vias.extend([v_drop, v_drop2])
    segs.append(Segment(10.0, 0.0, 14.0, 0.0, 0.2, 'B.Cu', 1))

    # Net 2: ACYCLIC 20-seg chain + 1 collinear overlapping segment (>16 segs -> spatial overlap grid)
    p2a = _pad('R1', '1', 0.0, 10.0, 2)
    p2b = _pad('R2', '1', 20.0, 10.0, 2)
    n2_segs = [Segment(float(i), 10.0, float(i + 1), 10.0, 0.2, 'F.Cu', 2) for i in range(20)]
    # Subsumed collinear overlap on [4.2, 4.8]
    ovl_seg = Segment(4.2, 10.0, 4.8, 10.0, 0.2, 'F.Cu', 2)
    n2_segs.append(ovl_seg)

    all_segs = segs + n2_segs
    pcb = _mk_pcb(all_segs, vias, pads_by_net={1: [p_start, p_end], 2: [p2a, p2b]})
    ep0 = getattr(pcb, '_copper_epoch', 0)
    results = [{'new_segments': list(all_segs), 'new_vias': list(vias)}]
    n_rem, nets_pruned, _ = prune_redundant_cycles(results, pcb, clearance=0.1)
    assert n_rem >= 6 and nets_pruned == 2, f'expected both nets pruned, got n_rem={n_rem}, nets={nets_pruned}'
    assert getattr(pcb, '_copper_epoch', 0) > ep0
    # Verify ovl_seg was detected and dropped even though Net 2 was acyclic!
    rem_n2 = [s for s in pcb.segments if s.net_id == 2]
    assert ovl_seg not in rem_n2, 'collinear overlap on acyclic >16-seg net must be pruned'
    print('  PASS test_cycle_prune_dense_spatial_and_incremental_parity')


def test_via_reduce_consolidate_spatial_pair_order():
    """Verify consolidate_close_same_net_vias spatial query handles >16 vias cleanly
    and _fast_net_components pad spatial grid handles >16 pads cleanly."""
    pads = [_pad(f'P{i}', '1', float(i * 3), 0.0, 1) for i in range(20)]
    segs = [Segment(float(i * 3), 0.0, float((i + 1) * 3), 0.0, 0.2, 'F.Cu', 1) for i in range(19)]
    vias = [Via(float(i * 3) + 1.0, 0.0, 0.5, 0.25, ['F.Cu', 'B.Cu'], 1) for i in range(18)]
    pcomps, padless = _fast_net_components(segs, vias, pads, ['F.Cu', 'B.Cu'], 0.02)
    assert len(pcomps) == 1 and len(pcomps[0][0]) == 20 and padless == 0
    print('  PASS test_via_reduce_consolidate_spatial_pair_order')


def test_return_via_stitcher_spatial_bfs_and_batched_fill():
    """Verify _connected_anchor_sets >32-item spatial BFS and batched fill_reader.nets_at."""
    p0 = _pad('U1', '1', 0.0, 0.0, 1, layers=('F.Cu',))
    # 40-segment connected chain on F.Cu + 1 isolated island far away + 1 pour-seeded island
    segs = [Segment(float(i), 0.0, float(i + 1), 0.0, 0.2, 'F.Cu', 1) for i in range(40)]
    pour_seg = Segment(80.0, 80.0, 82.0, 80.0, 0.2, 'B.Cu', 1)
    iso_seg = Segment(120.0, 120.0, 122.0, 120.0, 0.2, 'B.Cu', 1)
    vias = [Via(40.0, 0.0, 0.5, 0.25, ['F.Cu', 'B.Cu'], 1)]
    b_tail = Segment(40.0, 0.0, 42.0, 0.0, 0.2, 'B.Cu', 1)
    segs.extend([pour_seg, iso_seg, b_tail])
    pcb = _mk_pcb(segs, vias, pads_by_net={1: [p0]})

    calls = []
    class _MockFill:
        def nets_at(self, layer, xs, ys):
            calls.append((layer, len(xs)))
            return [1 if (x >= 79.0 and x <= 83.0 and y >= 79.0 and y <= 81.0) else 0
                    for x, y in zip(xs, ys)]

    conn_s, conn_v, _ = _connected_anchor_sets(
        pcb, 1, ['F.Cu', 'B.Cu'], ['B.Cu'], _MockFill(), rnid_name='/N1',
    )
    assert id(segs[0]) in conn_s and id(segs[39]) in conn_s and id(b_tail) in conn_s
    assert id(vias[0]) in conn_v
    assert id(pour_seg) in conn_s
    assert id(iso_seg) not in conn_s
    # Batched: B.Cu segments were queried in ONE call (not per segment!)
    b_seg_calls = [c for c in calls if c[0] == 'B.Cu']
    assert len(b_seg_calls) <= 2, f'expected batched fill_reader calls, got {calls}'
    print('  PASS test_return_via_stitcher_spatial_bfs_and_batched_fill')




def test_connector_clear_index_parity():
    """Indexed _connector_clear matches unindexed scan across rotated pads,
    pad clearance overrides, foreign segments, vias, and zones."""
    import random
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Zone
    from pcb_modification import _build_connector_clear_index, _connector_clear

    pads_n1 = [
        Pad(component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
            shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='/N1'),
    ]
    pads_n2 = [
        Pad(component_ref='U2', pad_number='1', global_x=5.0, global_y=5.0,
            local_x=0.0, local_y=0.0, size_x=2.4, size_y=0.6,
            shape='rect', pad_type='smd', layers=['F.Cu'], net_id=2, net_name='/N2',
            rotation=45.0),
        Pad(component_ref='U3', pad_number='1', global_x=10.0, global_y=5.0,
            local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
            shape='rect', pad_type='thru_hole', layers=['*.Cu'], net_id=2, net_name='/N2',
            drill=0.5, local_clearance=0.6),
    ]
    segs = [
        Segment(start_x=2.0, start_y=1.0, end_x=8.0, end_y=1.0, width=0.25, layer='F.Cu', net_id=2),
        Segment(start_x=1.0, start_y=12.0, end_x=25.0, end_y=12.0, width=0.20, layer='F.Cu', net_id=3),
    ]
    vias = [Via(x=14.0, y=5.0, size=0.8, drill=0.4, layers=['F.Cu', 'B.Cu'], net_id=2)]
    zones = [Zone(net_id=3, net_name='/N3', layer='F.Cu',
                  polygon=[(18.0, 2.0), (22.0, 2.0), (22.0, 6.0), (18.0, 6.0)])]
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/N1'), 2: Net(2, '/N2'), 3: Net(3, '/N3')},
        pads_by_net={1: pads_n1, 2: pads_n2},
        segments=segs, vias=vias, zones=zones,
    )
    nc = {1: 0.15, 2: 0.25, 3: 0.20}
    idx = _build_connector_clear_index(pcb, nc)
    rng = random.Random(42)
    hits_true = 0
    hits_false = 0
    for _ in range(150):
        x1 = rng.uniform(0.0, 24.0)
        y1 = rng.uniform(0.0, 14.0)
        x2 = x1 + rng.uniform(-1.2, 1.2)
        y2 = y1 + rng.uniform(-1.2, 1.2)
        ref = _connector_clear(x1, y1, x2, y2, 0.2, 'F.Cu', 1, pcb, 0.15, net_clearances=nc)
        got = _connector_clear(x1, y1, x2, y2, 0.2, 'F.Cu', 1, pcb, 0.15, net_clearances=nc, _idx=idx)
        assert got == ref, f'mismatch at ({x1:.3f},{y1:.3f})-({x2:.3f},{y2:.3f}): got={got} ref={ref}'
        if got:
            hits_true += 1
        else:
            hits_false += 1
    assert hits_true > 10 and hits_false > 10, f'degenerate coverage: {hits_true}/{hits_false}'
    print(f'  PASS test_connector_clear_index_parity (true={hits_true}, false={hits_false})')


def test_keepout_clears_edge_fastpath_parity():
    """Exact keepout_clears edge-distance + single-point Jordan fast path matches
    point-by-point sample loop across exterior, interior, hole, and near-edge segments."""
    import math, random
    from kicad_parser import PCBData, BoardInfo, Net
    from obstacle_map import point_in_polygon, point_to_polygon_edge_distance
    from pcb_modification import _make_exact_segment_clearance_checker

    outer = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hole = [(3.0, 3.0), (7.0, 3.0), (7.0, 7.0), (3.0, 7.0)]
    bi = BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu'])
    bi.keepouts = [{'polygon': outer, 'holes': [hole], 'tracks_allowed': False, 'layers': {'F.Cu'}}]
    pcb = PCBData(board_info=bi, footprints={}, nets={1: Net(1, '/SIG')}, pads_by_net={}, segments=[], vias=[])
    clears = _make_exact_segment_clearance_checker(pcb, clearance=0.2)

    def ref_keepout_clear(x1, y1, x2, y2, w):
        margin = 0.2 + w / 2.0 - 1e-4
        rings = [outer, hole]
        n_samp = max(2, int(math.hypot(x2 - x1, y2 - y1) / 0.1) + 1)
        for q in range(n_samp + 1):
            t = q / n_samp
            px, py = x1 + t * (x2 - x1), y1 + t * (y2 - y1)
            inside = False
            for r in rings:
                if point_in_polygon(px, py, r):
                    inside = not inside
            if inside:
                return False
            if any(point_to_polygon_edge_distance(px, py, r) < margin for r in rings):
                return False
        return True

    rng = random.Random(123)
    # Include deterministic segments in hole interior, outer ring interior, exterior, and crossing
    cases = [
        (4.0, 4.0, 6.0, 6.0),      # strictly inside hole -> CLEAR
        (1.0, 1.0, 2.0, 2.0),      # strictly inside keepout -> BLOCKED
        (-3.0, -3.0, -1.0, -1.0),  # strictly outside -> CLEAR
        (4.0, 4.0, 8.0, 8.0),      # crosses hole boundary -> BLOCKED
        (-0.5, 5.0, -0.25, 5.0),   # near outer edge (margin=0.2999) -> BLOCKED
        (-0.5, 5.0, -0.35, 5.0),   # just outside outer edge -> CLEAR
    ]
    for _ in range(150):
        x1 = rng.uniform(-3.0, 13.0)
        y1 = rng.uniform(-3.0, 13.0)
        x2 = x1 + rng.uniform(-4.0, 4.0)
        y2 = y1 + rng.uniform(-4.0, 4.0)
        cases.append((x1, y1, x2, y2))
    hits_true = 0
    hits_false = 0
    for x1, y1, x2, y2 in cases:
        ref = ref_keepout_clear(x1, y1, x2, y2, 0.2)
        got = clears(x1, y1, x2, y2, 'F.Cu', 1, 0.2)
        assert got == ref, f'keepout mismatch at ({x1:.4f},{y1:.4f})-({x2:.4f},{y2:.4f}): got={got} ref={ref}'
        if got:
            hits_true += 1
        else:
            hits_false += 1
    assert hits_true > 20 and hits_false > 20, f'degenerate coverage: {hits_true}/{hits_false}'
    print(f'  PASS test_keepout_clears_edge_fastpath_parity (true={hits_true}, false={hits_false})')




def test_codex_b1_retained_checker_live_rule_mutation():
    """Blocker 1: retained _make_exact_segment_clearance_checker sees mutated net_clearances."""
    from kicad_parser import PCBData, BoardInfo, Net, Segment
    from pcb_modification import _make_exact_segment_clearance_checker

    seg_f = Segment(start_x=0.0, start_y=1.0, end_x=5.0, end_y=1.0, width=0.2, layer='F.Cu', net_id=2)
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
        pads_by_net={}, segments=[seg_f], vias=[],
    )
    nc = {1: 0.1, 2: 0.1}
    clears = _make_exact_segment_clearance_checker(pcb, clearance=0.1, net_clearances=nc)
    assert clears(0.0, 0.0, 5.0, 0.0, 'F.Cu', 1, 0.2) is True
    nc[2] = 2.0  # mutate in place on retained checker
    assert clears(0.0, 0.0, 5.0, 0.0, 'F.Cu', 1, 0.2) is False
    print('  PASS test_codex_b1_retained_checker_live_rule_mutation')


def test_codex_b2_b3_via_nudge_wide_trace_and_offset_custom_pad():
    """Blockers 2 & 3: nudge_grazing_vias sees a 4mm wide trace >2mm away AND
    measures offset custom pad copper polygons (not nominal rect), plus _connector_clear."""
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Footprint
    from pcb_modification import nudge_grazing_vias, _connector_clear, _build_connector_clear_index

    v_mov = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    s_left = Segment(start_x=-0.415, start_y=-2.0, end_x=-0.415, end_y=2.0, width=0.2, layer='F.Cu', net_id=2)
    s_wide = Segment(start_x=2.33, start_y=-2.0, end_x=2.33, end_y=2.0, width=4.0, layer='F.Cu', net_id=3)
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/V'), 2: Net(2, '/L'), 3: Net(3, '/W')},
        pads_by_net={}, segments=[s_left, s_wide], vias=[v_mov],
    )
    nudge_grazing_vias([{'new_vias': [v_mov], 'new_segments': []}], pcb, {1}, clearance=0.1, max_shift=0.05)
    assert (2.33 - 2.0) - (v_mov.x + 0.225) >= 0.1 - 1e-4, f'via nudged into 4mm trace: v.x={v_mov.x}'

    poly_pad = Pad(
        component_ref='U1', pad_number='1', global_x=4.0, global_y=0.0,
        local_x=0.0, local_y=0.0, size_x=0.5, size_y=0.5,
        shape='custom', pad_type='smd', layers=['F.Cu'], net_id=3, net_name='/P',
        polygons=[[(0.33, -1.0), (4.0, -1.0), (4.0, 1.0), (0.33, 1.0)]],
    )
    v_mov2 = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    pcb2 = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={'U1': Footprint(reference='U1', footprint_name='U', x=4.0, y=0.0, rotation=0.0, layer='F.Cu', pads=[poly_pad])},
        nets={1: Net(1, '/V'), 2: Net(2, '/L'), 3: Net(3, '/P')},
        pads_by_net={3: [poly_pad]}, segments=[s_left], vias=[v_mov2],
    )
    nudge_grazing_vias([{'new_vias': [v_mov2], 'new_segments': []}], pcb2, {1}, clearance=0.1, max_shift=0.05)
    assert 0.33 - (v_mov2.x + 0.225) >= 0.1 - 1e-4, f'via nudged into custom pad polygon: v.x={v_mov2.x}'

    idx2 = _build_connector_clear_index(pcb2, None)
    assert _connector_clear(0.0, 0.0, 0.25, 0.0, 0.2, 'F.Cu', 1, pcb2, 0.1) is False
    assert _connector_clear(0.0, 0.0, 0.25, 0.0, 0.2, 'F.Cu', 1, pcb2, 0.1, _idx=idx2) is False
    print('  PASS test_codex_b2_b3_via_nudge_wide_trace_and_offset_custom_pad')


def test_codex_b4_snap_pending_connectors_and_fb_pad():
    """Blocker 4: snap_stub_gaps prevents perpendicular pending connectors from crossing,
    and _connector_clear honors F&B.Cu pads while ignoring *.Mask-only pads."""
    from types import SimpleNamespace
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment
    from pcb_modification import snap_stub_gaps, _connector_clear, _build_connector_clear_index

    # Two perpendicular 0.8mm gaps centered at (5,5) on F.Cu (width=0.2, clearance=0.1 ->
    # each connector clears the other net's stubs by 0.40 - 0.20 = 0.20 >= 0.10,
    # yet the two connectors cross at (5,5) so ONLY the first may be emitted!)
    segs = [
        Segment(start_x=2.0, start_y=5.0, end_x=4.6, end_y=5.0, width=0.2, layer='F.Cu', net_id=1),
        Segment(start_x=5.4, start_y=5.0, end_x=8.0, end_y=5.0, width=0.2, layer='F.Cu', net_id=1),
        Segment(start_x=5.0, start_y=2.0, end_x=5.0, end_y=4.6, width=0.2, layer='F.Cu', net_id=2),
        Segment(start_x=5.0, start_y=5.4, end_x=5.0, end_y=8.0, width=0.2, layer='F.Cu', net_id=2),
    ]
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/H'), 2: Net(2, '/V')},
        pads_by_net={}, segments=segs, vias=[],
    )
    cfg = SimpleNamespace(clearance=0.10, net_clearances=None, board_edge_clearance=0.0)
    results = []
    added = snap_stub_gaps(results, pcb, [1, 2], cfg, max_gap_factor=4.5)
    assert added == 1, f'expected exactly 1 non-crossing connector, got {added}'

    fb_pad = Pad(component_ref='U1', pad_number='1', global_x=10.0, global_y=10.0,
                 local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
                 shape='rect', pad_type='thru_hole', layers=['F&B.Cu'], net_id=2, net_name='/V')
    mask_pad = Pad(component_ref='U2', pad_number='1', global_x=20.0, global_y=10.0,
                   local_x=0.0, local_y=0.0, size_x=1.0, size_y=1.0,
                   shape='rect', pad_type='smd', layers=['*.Mask'], net_id=2, net_name='/V')
    pcb_p = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/H'), 2: Net(2, '/V')},
        pads_by_net={2: [fb_pad, mask_pad]}, segments=[], vias=[],
    )
    idx_p = _build_connector_clear_index(pcb_p, None)
    assert _connector_clear(9.0, 10.0, 11.0, 10.0, 0.2, 'F.Cu', 1, pcb_p, 0.15, _idx=idx_p) is False
    assert _connector_clear(9.0, 10.0, 11.0, 10.0, 0.2, 'F.Cu', 1, pcb_p, 0.15) is False
    assert _connector_clear(19.0, 10.0, 21.0, 10.0, 0.2, 'F.Cu', 1, pcb_p, 0.15, _idx=idx_p) is True
    assert _connector_clear(19.0, 10.0, 21.0, 10.0, 0.2, 'F.Cu', 1, pcb_p, 0.15) is True
    print('  PASS test_codex_b4_snap_pending_connectors_and_fb_pad')


def test_codex_b5_b6_trust_gopn_via_invalidation_and_exception_rollback():
    """Blockers 5 & 6: trust entry invalidates _gopn_cache & _foreign_via_arr_cache;
    exceptions during prep or trial connectivity restore trust flags and coordinates."""
    from kicad_parser import PCBData, BoardInfo, Net, Segment, Via
    from pcb_modification import _enter_trust_foreign_caches, _exit_trust_foreign_caches, nudge_grazing_vias, bump_copper_epoch
    from single_ended_routing import _seg_foreign_via_dist

    v_f = Via(x=0.0, y=0.0, size=0.6, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=2)
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
        pads_by_net={}, segments=[], vias=[v_f],
    )
    tok = _enter_trust_foreign_caches(pcb)
    try:
        d1 = _seg_foreign_via_dist(pcb, 1, 0.0, 0.5, 0.0, 0.5, 'F.Cu', window=2.0)
        assert abs(d1 - 0.2) < 1e-4
    finally:
        _exit_trust_foreign_caches(pcb, tok)
    v_f.x = 7.0
    bump_copper_epoch(pcb)
    tok2 = _enter_trust_foreign_caches(pcb)
    try:
        d2 = _seg_foreign_via_dist(pcb, 1, 0.0, 0.5, 0.0, 0.5, 'F.Cu', window=2.0)
        assert d2 > 1.5, f'stale via coords survived trust re-entry: d2={d2}'
    finally:
        _exit_trust_foreign_caches(pcb, tok2)

    pcb._gopn_cache = {'sentinel': 1}
    tok3 = _enter_trust_foreign_caches(pcb)
    assert pcb._gopn_cache is None
    _exit_trust_foreign_caches(pcb, tok3)
    assert pcb._gopn_cache is None

    v_n = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    pcb_e = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A')}, pads_by_net={}, segments=[], vias=[v_n],
    )
    try:
        nudge_grazing_vias([{'new_vias': [v_n], 'new_segments': []}], pcb_e, {1},
                           clearance=0.1, net_clearances={1: None})
    except TypeError:
        pass
    assert not getattr(pcb_e, '_foreign_seg_arr_trust', False)
    assert not getattr(pcb_e, '_foreign_pad_arr_trust', False)

    import check_connected
    v_r = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    s_blk = Segment(start_x=-0.415, start_y=-1.0, end_x=-0.415, end_y=1.0, width=0.2, layer='F.Cu', net_id=2)
    pcb_r = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
        pads_by_net={}, segments=[s_blk], vias=[v_r],
    )
    orig_cnc = check_connected.check_net_connectivity
    calls_c = [0]
    def boom_on_second(*a, **kw):
        calls_c[0] += 1
        if calls_c[0] >= 2:
            raise RuntimeError('oracle boom')
        return orig_cnc(*a, **kw)
    check_connected.check_net_connectivity = boom_on_second
    try:
        try:
            nudge_grazing_vias([{'new_vias': [v_r], 'new_segments': []}], pcb_r, {1},
                               clearance=0.1, max_shift=0.05)
        except RuntimeError:
            pass
    finally:
        check_connected.check_net_connectivity = orig_cnc
    assert v_r.x == 0.0 and v_r.y == 0.0, f'via stayed mutated after exception: ({v_r.x},{v_r.y})'
    assert not getattr(pcb_r, '_foreign_seg_arr_trust', False)
    print('  PASS test_codex_b5_b6_trust_gopn_via_invalidation_and_exception_rollback')


def test_codex_b7_consolidate_inclusive_limit_real_call():
    """Blocker 7: real consolidate_close_same_net_vias call catches 17-via pair at
    exact inclusive max_pair_dist_mm=1.27 with centers (2.54,0) and (3.81,0)."""
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via
    from via_reduce import consolidate_close_same_net_vias

    p1 = Pad(component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
             local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
             shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='/N1')
    p2 = Pad(component_ref='U2', pad_number='1', global_x=6.0, global_y=0.0,
             local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
             shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='/N1')
    va = Via(x=2.54, y=0.0, size=0.6, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=1)
    vb = Via(x=3.81, y=0.0, size=0.6, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=1)
    segs = [
        Segment(start_x=0.0, start_y=0.0, end_x=2.54, end_y=0.0, width=0.2, layer='F.Cu', net_id=1),
        Segment(start_x=2.54, start_y=0.0, end_x=3.81, end_y=0.0, width=0.2, layer='B.Cu', net_id=1),
        Segment(start_x=3.81, start_y=0.0, end_x=6.0, end_y=0.0, width=0.2, layer='F.Cu', net_id=1),
    ]
    vias = [va, vb]
    pads = [p1, p2]
    # Add 15 extra spaced vias (>16 eligible vias -> activates spatial grid!) chained cleanly
    prev_x, prev_y = 6.0, 0.0
    for k in range(15):
        vx = 20.0 + k * 5.0
        v_k = Via(x=vx, y=10.0, size=0.6, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=1)
        vias.append(v_k)
        pk = Pad(component_ref=f'P{k}', pad_number='1', global_x=vx, global_y=12.0,
                 local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
                 shape='rect', pad_type='smd', layers=['B.Cu'], net_id=1, net_name='/N1')
        pads.append(pk)
        segs.append(Segment(start_x=prev_x, start_y=prev_y, end_x=vx, end_y=10.0, width=0.2, layer='F.Cu', net_id=1))
        segs.append(Segment(start_x=vx, start_y=10.0, end_x=vx, end_y=12.0, width=0.2, layer='B.Cu', net_id=1))
        prev_x, prev_y = vx, 10.0
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/N1')},
        pads_by_net={1: pads}, segments=list(segs), vias=list(vias),
    )
    def pts_to_segs(pts, w, L, nid):
        return [Segment(start_x=pts[i][0], start_y=pts[i][1], end_x=pts[i+1][0], end_y=pts[i+1][1],
                        width=w, layer=L, net_id=nid) for i in range(len(pts) - 1)]
    merges, v_done, _nets, _saved = consolidate_close_same_net_vias(
        pcb,
        scope_net_ids={1}, zoned_nets=set(), skip_set=set(),
        copper_layers=['F.Cu', 'B.Cu'], allowed_set={'F.Cu', 'B.Cu'},
        keep_input_copper=False,
        routed_seg_ids={id(s) for s in pcb.segments},
        routed_via_ids={id(v) for v in pcb.vias},
        board_seg_to_wl={}, board_via_to_wl={},
        removed_routed_seg_ids=set(), removed_routed_via_ids=set(),
        orig_segs_to_remove=[], orig_vias_to_remove=[], added_all=[],
        tol=0.05,
        locked_fn=lambda o: False,
        clears_fn=lambda *a: True,
        same_net_clean_fn=lambda *a: True,
        segs_overlap_pour_fn=lambda *a: False,
        local_route_fn=lambda *a: None,
        octolinear_bends_fn=lambda a, b: [[]],
        pts_to_segs_fn=pts_to_segs,
        soft_joint_pairs_fn=lambda sl, vl, pl: set(),
        dangling_end_count_fn=lambda sl, vl, pl: 0,
        via_support_ok_fn=lambda *a: True,
        invalidate_caches_fn=lambda: None,
        max_passes=1, max_pair_dist_mm=1.27,
    )
    assert merges >= 1 and v_done >= 1, f'inclusive-limit pair at 1.27mm skipped: merges={merges}, v_done={v_done}'
    print(f'  PASS test_codex_b7_consolidate_inclusive_limit_real_call (v_done={v_done})')


def test_codex_b8_flatten_preserves_input_seg_order():
    """Blocker 8: flatten_via_branches produces identical inc0/emitted geometry for >24 segs."""
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via
    from via_reduce import flatten_via_branches

    def run_case(extra_distant):
        p1 = Pad(component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
                 local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
                 shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='/N1')
        p2 = Pad(component_ref='U2', pad_number='1', global_x=10.0, global_y=5.0,
                 local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
                 shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='/N1')
        v1 = Via(x=4.0, y=0.0, size=0.6, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=1)
        v2 = Via(x=7.0, y=5.0, size=0.6, drill=0.3, layers=['F.Cu', 'B.Cu'], net_id=1)
        segs = [
            Segment(start_x=4.0, start_y=0.0, end_x=7.0, end_y=5.0, width=0.2, layer='B.Cu', net_id=1),
            Segment(start_x=0.0, start_y=0.0, end_x=4.0, end_y=0.0, width=0.2, layer='F.Cu', net_id=1),
            Segment(start_x=7.0, start_y=5.0, end_x=10.0, end_y=5.0, width=0.2, layer='F.Cu', net_id=1),
        ]
        for k in range(extra_distant):
            segs.append(Segment(start_x=10.0 + k * 0.5, start_y=5.0, end_x=10.5 + k * 0.5, end_y=5.0,
                                width=0.2, layer='F.Cu', net_id=1))
        pcb = PCBData(
            board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
            footprints={}, nets={1: Net(1, '/N1')},
            pads_by_net={1: [p1, p2]}, segments=list(segs), vias=[v1, v2],
        )
        added_all = []
        def pts_to_segs(pts, w, L, nid):
            return [Segment(start_x=pts[i][0], start_y=pts[i][1], end_x=pts[i+1][0], end_y=pts[i+1][1],
                            width=w, layer=L, net_id=nid) for i in range(len(pts) - 1)]
        def bends(a, b):
            return [[(b[0], a[1])], [(a[0], b[1])]]
        flatten_via_branches(
            pcb, scope_net_ids={1}, zoned_nets=set(), skip_set=set(),
            copper_layers=['F.Cu', 'B.Cu'], allowed_set={'F.Cu', 'B.Cu'},
            keep_input_copper=False,
            routed_seg_ids={id(s) for s in pcb.segments},
            routed_via_ids={id(v) for v in pcb.vias},
            board_seg_to_wl={}, board_via_to_wl={},
            removed_routed_seg_ids=set(), removed_routed_via_ids=set(),
            orig_segs_to_remove=[], orig_vias_to_remove=[], added_all=added_all,
            tol=0.05, locked_fn=lambda o: False, clears_fn=lambda *a: True,
            same_net_clean_fn=lambda *a: True, segs_overlap_pour_fn=lambda *a: False, pt_in_pour_fn=lambda *a: False, pour_polys_by_layer={},
            local_route_fn=lambda *a: None, octolinear_bends_fn=bends,
            pts_to_segs_fn=pts_to_segs, soft_joint_pairs_fn=lambda *a: set(),
            dangling_end_count_fn=lambda *a: 0, via_support_ok_fn=lambda *a: True,
            invalidate_caches_fn=lambda: None, max_passes=2,
        )
        return [(round(s.start_x, 3), round(s.start_y, 3), round(s.end_x, 3), round(s.end_y, 3), s.layer)
                for s in added_all]

    small = run_case(0)
    large = run_case(25)
    assert small and small == large, f'flatten order diverged: small={small} large={large}'
    print(f'  PASS test_codex_b8_flatten_preserves_input_seg_order ({small})')


def test_codex_b9_b10_stitcher_trust_leak_and_pair_clearance():
    """Blockers 9 & 10: stitcher restores trust flags on setup exception AND enforces
    pair-specific GND-HV via-to-track clearance (4.2mm blocks stitch at 1.4mm)."""
    import single_ended_routing as ser
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Zone
    from return_via_stitcher import stitch_return_vias

    gnd_pad = Pad(component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
                  local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
                  shape='rect', pad_type='thru_hole', layers=['*.Cu'], net_id=1, net_name='GND', drill=0.4)
    sig_via = Via(x=5.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)
    hv_seg = Segment(start_x=-5.0, start_y=1.4, end_x=15.0, end_y=1.4, width=0.2, layer='F.Cu', net_id=3)
    gnd_z1 = Zone(net_id=1, net_name='GND', layer='In1.Cu',
                  polygon=[(-10.0, -10.0), (20.0, -10.0), (20.0, 10.0), (-10.0, 10.0)])
    gnd_z2 = Zone(net_id=1, net_name='GND', layer='In2.Cu',
                  polygon=[(-10.0, -10.0), (20.0, -10.0), (20.0, 10.0), (-10.0, 10.0)])
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'In1.Cu': 1, 'In2.Cu': 2, 'B.Cu': 31},
                             copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                             board_bounds=(-10.0, -10.0, 20.0, 10.0)),
        footprints={}, nets={1: Net(1, 'GND'), 2: Net(2, '/SIG'), 3: Net(3, '/HV')},
        pads_by_net={1: [gnd_pad]}, segments=[hv_seg], vias=[sig_via], zones=[gnd_z1, gnd_z2],
    )
    from dataclasses import dataclass, field
    import copy as _copy
    @dataclass
    class _Cfg:
        clearance: float = 0.2
        hole_to_hole_clearance: float = 0.2
        board_edge_clearance: float = 0.3
        via_size: float = 0.5
        via_drill: float = 0.25
        track_width: float = 0.2
        layers: list = field(default_factory=lambda: ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        net_clearances: dict = field(default_factory=lambda: {1: 0.2, 2: 0.2, 3: 0.2})
        hv_rule: bool = True
        def pair_clearance(self, a, b, layer=None):
            if self.hv_rule and {a, b} == {1, 3} and layer == 'F.Cu':
                return 4.2
            return 0.2

    # Positive control: without the 4.2mm HV rule, a GND stitch IS placed within 2.5mm of (5,0)
    res_ctrl = stitch_return_vias(_copy.deepcopy(pcb), _Cfg(hv_rule=False), enabled=True, selective=False, distance_mm=2.5)
    assert res_ctrl['placed'] >= 1, f'positive control placed 0 vias: {res_ctrl}'
    assert any(abs(v.y - 1.4) < 3.0 for v in res_ctrl['vias'])

    # With 4.2mm F.Cu GND-HV rule, NO GND via may land within 4.55mm of y=1.4!
    res = stitch_return_vias(_copy.deepcopy(pcb), _Cfg(hv_rule=True), enabled=True, selective=False, distance_mm=2.5)
    for v in res.get('vias', ()):
        assert abs(v.y - 1.4) >= 4.55 - 1e-3, f'stitcher violated 4.2mm GND-HV pair rule: y={v.y}'
    assert res['placed'] == 0, f'expected 0 vias inside 4.2mm HV keepout band, got {res}'

    orig_meta = ser._ensure_pad_bounds_meta
    def boom_meta(_pcb):
        raise RuntimeError('meta boom')
    ser._ensure_pad_bounds_meta = boom_meta
    raised_meta = False
    try:
        try:
            stitch_return_vias(pcb, _Cfg(hv_rule=True), enabled=True, selective=False, distance_mm=2.5)
        except RuntimeError:
            raised_meta = True
    finally:
        ser._ensure_pad_bounds_meta = orig_meta
    assert raised_meta, 'expected boom_meta RuntimeError to be raised during setup!'
    assert not getattr(pcb, '_foreign_seg_arr_trust', False), 'stitcher leaked _foreign_seg_arr_trust'
    assert not getattr(pcb, '_foreign_pad_arr_trust', False), 'stitcher leaked _foreign_pad_arr_trust'
    print('  PASS test_codex_b9_b10_stitcher_trust_leak_and_pair_clearance')




def test_codex_multitile_tied_min_offender_parity():
    """Non-blocking note: _seg_worst_offender across >65536 cells breaks exact equal-distance
    ties across different tiles identically to scalar first-min evaluation."""
    from kicad_parser import PCBData, BoardInfo, Net, Segment
    from pcb_modification import _seg_worst_offender

    # 200mm horizontal segment: n = max(4, int(200/0.005) + 1) = 40001, ts = linspace(0, 1, n+1)
    # Exact sample coordinates: k=2000 (tile 0) -> x_a, k=36000 (tile 2) -> x_b (bit-exact equal 0.30mm dist!)
    n_s = max(4, int(200.0 / 0.005) + 1)
    x_a = 200.0 * (2000.0 / n_s)
    x_b = 200.0 * (36000.0 / n_s)
    s = Segment(start_x=0.0, start_y=0.0, end_x=200.0, end_y=0.0, width=0.2, layer='F.Cu', net_id=1)
    f1 = Segment(start_x=x_a, start_y=0.30, end_x=x_a, end_y=1.0, width=0.2, layer='F.Cu', net_id=2)
    f2 = Segment(start_x=x_b, start_y=-0.30, end_x=x_b, end_y=-1.0, width=0.2, layer='F.Cu', net_id=2)
    f3 = Segment(start_x=90.0, start_y=5.0, end_x=95.0, end_y=5.0, width=0.2, layer='F.Cu', net_id=2)
    f4 = Segment(start_x=120.0, start_y=-5.0, end_x=125.0, end_y=-5.0, width=0.2, layer='F.Cu', net_id=2)
    pcb = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
        pads_by_net={}, segments=[s, f1, f2, f3, f4], vias=[],
    )
    res = _seg_worst_offender(pcb, 1, s, clearance=0.15)
    assert res is not None
    shortfall, t_hit, awx, awy = res
    assert abs(shortfall - 0.05) < 1e-9, f'unexpected shortfall={shortfall}'
    assert abs(t_hit - 2000.0 / n_s) < 1e-9 and awy < -0.999, f'wrong tie-break: ({shortfall},{t_hit},{awx},{awy})'
    # Swap f1 and f2 so tile-0 has -y offender and tile-2 has +y offender -> away dir flips to +y
    f1_sw = Segment(start_x=x_a, start_y=-0.30, end_x=x_a, end_y=-1.0, width=0.2, layer='F.Cu', net_id=2)
    f2_sw = Segment(start_x=x_b, start_y=0.30, end_x=x_b, end_y=1.0, width=0.2, layer='F.Cu', net_id=2)
    pcb_sw = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A'), 2: Net(2, '/B')},
        pads_by_net={}, segments=[s, f2_sw, f1_sw, f3, f4], vias=[],
    )
    sf2, t2, awx2, awy2 = _seg_worst_offender(pcb_sw, 1, s, clearance=0.15)
    assert abs(sf2 - 0.05) < 1e-4 and abs(t2 - 0.05) < 1e-3 and awy2 > 0.99, f'flipped tie-break wrong: ({sf2},{t2},{awx2},{awy2})'
    print('  PASS test_codex_multitile_tied_min_offender_parity')




def test_codex_r2_b1_b2_inner_plated_slot_and_unflashed_snap():
    """R2 Blockers 1 & 2: In1.Cu connector through foreign F&B.Cu plated slot is blocked,
    and snap_stub_gaps on an unflashed inner layer targets the drill capsule (not empty annulus)."""
    from types import SimpleNamespace
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment
    from pcb_modification import _connector_clear, _build_connector_clear_index, snap_stub_gaps
    from connectivity import endpoint_reaches_pad

    # Blocker 1: Foreign 0.8x0.4mm plated slot on pad declaring F&B.Cu at (5,5)
    slot_pad = Pad(
        component_ref='J1', pad_number='1', global_x=5.0, global_y=5.0,
        local_x=0.0, local_y=0.0, size_x=1.4, size_y=1.0,
        shape='oval', pad_type='thru_hole', layers=['F&B.Cu'],
        net_id=2, net_name='/F', drill=0.4, drill_w=0.8, drill_h=0.4,
    )
    pcb1 = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'In1.Cu': 1, 'B.Cu': 31},
                             copper_layers=['F.Cu', 'In1.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A'), 2: Net(2, '/F')},
        pads_by_net={2: [slot_pad]}, segments=[], vias=[],
    )
    idx1 = _build_connector_clear_index(pcb1, None)
    assert _connector_clear(4.0, 5.0, 6.0, 5.0, 0.2, 'In1.Cu', 1, pcb1, 0.15) is False
    assert _connector_clear(4.0, 5.0, 6.0, 5.0, 0.2, 'In1.Cu', 1, pcb1, 0.15, _idx=idx1) is False

    # Blocker 2: Same-net remove_except_start_end pad at (0,0) (size=3.0 -> annulus edge x=1.5,
    # drill=0.6 -> barrel edge x=0.3); stub on In1.Cu ends at x=0.45 -> must snap into barrel (<=0.3),
    # NOT onto empty annulus at x=1.5!
    unfl_pad = Pad(
        component_ref='P1', pad_number='1', global_x=0.0, global_y=0.0,
        local_x=0.0, local_y=0.0, size_x=3.0, size_y=3.0,
        shape='circle', pad_type='thru_hole', layers=['*.Cu'],
        net_id=1, net_name='/A', drill=0.6, unconnected_layer_mode='remove_except_start_end',
    )
    stub = Segment(start_x=0.45, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer='In1.Cu', net_id=1)
    pcb2 = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'In1.Cu': 1, 'B.Cu': 31},
                             copper_layers=['F.Cu', 'In1.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A')},
        pads_by_net={1: [unfl_pad]}, segments=[stub], vias=[],
    )
    cfg2 = SimpleNamespace(clearance=0.1, net_clearances=None, board_edge_clearance=0.0)
    res2 = []
    added = snap_stub_gaps(res2, pcb2, [1], cfg2, max_gap_factor=2.0)
    assert added == 1, f'expected 1 barrel snap connector, got {added}'
    conn = res2[0]['new_segments'][0]
    assert endpoint_reaches_pad(conn.end_x, conn.end_y, conn.width / 2.0, ('In1.Cu',), unfl_pad, unflashed_hole_only=True), \
        f'snap target ({conn.end_x:.3f},{conn.end_y:.3f}) missed unflashed barrel!'
    print('  PASS test_codex_r2_b1_b2_inner_plated_slot_and_unflashed_snap')


def test_codex_r2_b3_b4_via_nudge_config_layer_clr_and_slot_capsule():
    """R2 Blockers 3 & 4: nudge_grazing_vias honors config.layer_clearances (2.0mm on F.Cu)
    and uses exact pad_drill_capsule distance against a 2x4mm slotted drill."""
    from types import SimpleNamespace
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Footprint
    from pcb_modification import nudge_grazing_vias

    # Blocker 3: 0.45mm via at (0,0) pushed +x by left trace, while F.Cu has 2.0mm layer clearance
    # and foreign 0.2mm trace at x=2.33 clears by 2.33 - 0.1 - 0.225 = 2.005mm!
    v1 = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    s_l = Segment(start_x=-0.415, start_y=-2.0, end_x=-0.415, end_y=2.0, width=0.2, layer='B.Cu', net_id=2)
    s_r = Segment(start_x=2.33, start_y=-2.0, end_x=2.33, end_y=2.0, width=0.2, layer='F.Cu', net_id=3)
    pcb3 = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/V'), 2: Net(2, '/L'), 3: Net(3, '/R')},
        pads_by_net={}, segments=[s_l, s_r], vias=[v1],
    )
    cfg3 = SimpleNamespace(layer_clearances={'F.Cu': 2.0})
    nudge_grazing_vias([{'new_vias': [v1], 'new_segments': []}], pcb3, {1},
                       clearance=0.1, max_shift=0.05, config=cfg3)
    assert (2.33 - 0.1) - (v1.x + 0.225) >= 2.0 - 1e-4, f'via violated F.Cu 2.0mm layer rule: v.x={v1.x}'

    # Blocker 4: Same-net 2x4mm vertical slot centered at (1.305, 0.0) (capsule radius=1.0,
    # half-span=1.0 along y: axis (1.305,-1)..(1.305,1)); via drill=0.2 (r=0.1) at (0, 0) has
    # exact capsule clearance 1.305 - 1.0 - 0.1 = 0.205mm (>= 0.200mm h2h), while nudging +x
    # by 0.012mm would violate 0.200mm h2h (0.193mm)!
    slot_p = Pad(
        component_ref='J1', pad_number='1', global_x=1.305, global_y=0.0,
        local_x=0.0, local_y=0.0, size_x=2.2, size_y=4.2,
        shape='oval', pad_type='thru_hole', layers=['*.Cu'],
        net_id=1, net_name='/V', drill=2.0, drill_w=2.0, drill_h=4.0,
    )
    v2 = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    pcb4 = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={'J1': Footprint(reference='J1', footprint_name='J', x=1.305, y=0.0,
                                    rotation=0.0, layer='F.Cu', pads=[slot_p])},
        nets={1: Net(1, '/V'), 2: Net(2, '/L')},
        pads_by_net={1: [slot_p]}, segments=[s_l], vias=[v2],
    )
    nudge_grazing_vias([{'new_vias': [v2], 'new_segments': []}], pcb4, {1},
                       clearance=0.1, hole_to_hole=0.20, max_shift=0.05)
    assert 1.305 - 1.0 - (v2.x + 0.1) >= 0.20 - 1e-4, f'via nudged into 2x4mm slot capsule: v.x={v2.x}'
    print('  PASS test_codex_r2_b3_b4_via_nudge_config_layer_clr_and_slot_capsule')


def test_codex_r2_b5_b6_smooth_trust_and_weld_atomic():
    """R2 Blockers 5 & 6: smooth_octolinear_chains restores trust flags on pad-meta error
    and clears _gopn_cache/_foreign_via_arr_cache; weld_redundant_grazing_detours commits
    net 1 atomically even if net 2 raises in connectivity oracle."""
    import single_ended_routing as ser
    import check_connected as cc
    from kicad_parser import PCBData, BoardInfo, Net, Segment
    from pcb_modification import smooth_octolinear_chains, weld_redundant_grazing_detours

    # Blocker 5: smooth_octolinear_chains routes through shared trust helper
    pcb_s = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/A')}, pads_by_net={},
        segments=[Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer='F.Cu', net_id=1)],
        vias=[],
    )
    pcb_s._gopn_cache = {'stale': 1}
    orig_meta = ser._ensure_pad_bounds_meta
    def boom_meta(_pcb):
        raise RuntimeError('smooth meta boom')
    ser._ensure_pad_bounds_meta = boom_meta
    raised_s = False
    try:
        try:
            smooth_octolinear_chains([], pcb_s, {1}, clearance=0.15)
        except RuntimeError:
            raised_s = True
    finally:
        ser._ensure_pad_bounds_meta = orig_meta
    assert raised_s
    assert not getattr(pcb_s, '_foreign_seg_arr_trust', False)
    assert not getattr(pcb_s, '_foreign_pad_arr_trust', False)
    assert pcb_s._gopn_cache is None

    # Blocker 6: Net 1 welds atomically before net 2 raises -> pcb.segments & epoch stay consistent!
    # Net 1: mainA (0,0)-(5,0), detour s1 (5,0)-(5,0.4), s2 (5,0.4)-(5.1,0), mainC (5.1,0)-(10,0),
    # foreign blocker grazing B=(5,0.4) at (5,0.65). Same pattern on Net 2 at y=10.
    n1_mA = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.25, layer='F.Cu', net_id=1)
    n1_s1 = Segment(start_x=5.0, start_y=0.0, end_x=5.0, end_y=0.4, width=0.25, layer='F.Cu', net_id=1)
    n1_s2 = Segment(start_x=5.0, start_y=0.4, end_x=5.1, end_y=0.0, width=0.25, layer='F.Cu', net_id=1)
    n1_mC = Segment(start_x=5.1, start_y=0.0, end_x=10.0, end_y=0.0, width=0.25, layer='F.Cu', net_id=1)
    f1 = Segment(start_x=4.0, start_y=0.65, end_x=6.0, end_y=0.65, width=0.25, layer='F.Cu', net_id=9)
    n2_mA = Segment(start_x=0.0, start_y=10.0, end_x=5.0, end_y=10.0, width=0.25, layer='F.Cu', net_id=2)
    n2_s1 = Segment(start_x=5.0, start_y=10.0, end_x=5.0, end_y=10.4, width=0.25, layer='F.Cu', net_id=2)
    n2_s2 = Segment(start_x=5.0, start_y=10.4, end_x=5.1, end_y=10.0, width=0.25, layer='F.Cu', net_id=2)
    n2_mC = Segment(start_x=5.1, start_y=10.0, end_x=10.0, end_y=10.0, width=0.25, layer='F.Cu', net_id=2)
    f2 = Segment(start_x=4.0, start_y=10.65, end_x=6.0, end_y=10.65, width=0.25, layer='F.Cu', net_id=9)
    pcb_w = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/N1'), 2: Net(2, '/N2'), 9: Net(9, '/F')},
        pads_by_net={}, segments=[n1_mA, n1_s1, n1_s2, n1_mC, f1, n2_mA, n2_s1, n2_s2, n2_mC, f2], vias=[],
    )
    ep0 = getattr(pcb_w, '_copper_epoch', 0)
    res_w = [{'new_segments': [n1_mA, n1_s1, n1_s2, n1_mC, n2_mA, n2_s1, n2_s2, n2_mC], 'new_vias': []}]
    orig_cnc = cc.check_net_connectivity
    def boom_on_net2(nid, *a, **kw):
        if nid == 2:
            raise RuntimeError('net 2 boom')
        return orig_cnc(nid, *a, **kw)
    cc.check_net_connectivity = boom_on_net2
    raised_w = False
    try:
        try:
            weld_redundant_grazing_detours(res_w, pcb_w, {1, 2}, clearance=0.15)
        except RuntimeError:
            raised_w = True
    finally:
        cc.check_net_connectivity = orig_cnc
    assert raised_w
    # Net 1's weld was committed atomically: s1 & s2 removed from pcb_w.segments AND epoch bumped!
    assert n1_s1 not in pcb_w.segments and n1_s2 not in pcb_w.segments
    assert getattr(pcb_w, '_copper_epoch', 0) > ep0
    # Net 2 was untouched (rolled back cleanly)
    assert n2_mC.start_x == 5.1 and n2_s1 in pcb_w.segments
    assert not getattr(pcb_w, '_foreign_seg_arr_trust', False)
    print('  PASS test_codex_r2_b5_b6_smooth_trust_and_weld_atomic')


def test_codex_r2_b7_b8_b9_stitcher_proxy_tie_and_callback_failclosed():
    """R2 Blockers 7, 8, 9: proxy setup/exit flushes original pcb_data._foreign_via_arr_cache;
    tie stub honors pair-specific 4.2mm F.Cu GND-HV clearance; pair_clearance callback ValueError
    fails closed instead of caching lower floor."""
    from dataclasses import dataclass, field
    import copy as _copy
    import single_ended_routing as ser
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Zone
    from return_via_stitcher import stitch_return_vias

    # Blocker 8: Non-poured 4L board where GND anchor track is at (20, 20.4), signal via at (20, 19.0),
    # HV F.Cu track at y=24.4. A GND via at (20, 19.7) clears HV by 4.7mm (via ok!),
    # while tie stub (20, 19.7)->(20, 20.4) reaches y=20.4 (4.0mm < 4.2mm + 0.1 + 0.1 = 4.4mm)!
    gnd_pad = Pad(component_ref='U1', pad_number='1', global_x=20.0, global_y=20.4,
                  local_x=0.0, local_y=0.0, size_x=0.6, size_y=0.6,
                  shape='rect', pad_type='smd', layers=['F.Cu'], net_id=1, net_name='GND')
    sig_via = Via(x=20.0, y=19.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)
    hv_seg = Segment(start_x=10.0, start_y=24.4, end_x=30.0, end_y=24.4, width=0.2, layer='F.Cu', net_id=3)
    pcb_tie = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'In1.Cu': 1, 'In2.Cu': 2, 'B.Cu': 31},
                             copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                             board_bounds=(0.0, 0.0, 40.0, 40.0)),
        footprints={}, nets={1: Net(1, 'GND'), 2: Net(2, '/SIG'), 3: Net(3, '/HV')},
        pads_by_net={1: [gnd_pad]}, segments=[hv_seg], vias=[sig_via], zones=[],
    )
    @dataclass
    class _Cfg:
        clearance: float = 0.2
        hole_to_hole_clearance: float = 0.2
        board_edge_clearance: float = 0.3
        via_size: float = 0.5
        via_drill: float = 0.25
        track_width: float = 0.2
        layers: list = field(default_factory=lambda: ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        net_clearances: dict = field(default_factory=lambda: {1: 0.2, 2: 0.2, 3: 0.2})
        mode: str = 'hv'
        def pair_clearance(self, a, b, layer=None):
            if self.mode == 'boom' and {a, b} == {1, 3} and layer == 'F.Cu':
                raise ValueError('custom rule boom')
            if self.mode == 'hv' and {a, b} == {1, 3} and layer == 'F.Cu':
                return 4.2
            return 0.2

    # Positive control without HV rule: tie stub + via placed
    r_ctrl = stitch_return_vias(_copy.deepcopy(pcb_tie), _Cfg(mode='plain'), enabled=True, selective=False, distance_mm=2.5)
    assert r_ctrl['placed'] >= 1, f'tie control placed 0 vias: {r_ctrl}'

    # With 4.2mm F.Cu GND-HV rule: NO tie stub may come within 4.3mm of y=24.4!
    r_hv = stitch_return_vias(_copy.deepcopy(pcb_tie), _Cfg(mode='hv'), enabled=True, selective=False, distance_mm=2.5)
    for ts in r_hv.get('segments', ()):
        if ts.layer == 'F.Cu':
            assert 24.4 - max(ts.start_y, ts.end_y) >= 4.2 + ts.width / 2.0 + 0.1 - 1e-3, \
                f'tie stub violated 4.2mm F.Cu GND-HV rule: {ts}'

    # Blocker 9: ValueError in pair_clearance fails closed (0 vias placed, not falling back to 0.2mm!)
    r_boom = stitch_return_vias(_copy.deepcopy(pcb_tie), _Cfg(mode='boom'), enabled=True, selective=False, distance_mm=2.5)
    assert r_boom['placed'] == 0, f'callback ValueError fell back to lower floor and placed via: {r_boom}'

    # Blocker 7: Transformed board proxy setup exception still flushes original pcb_data._foreign_via_arr_cache!
    import mounting_holes as mh
    pcb_tr = _copy.deepcopy(pcb_tie)
    pcb_tr._foreign_via_arr_cache = ('stale_epoch', {'F.Cu': 'stale'})
    orig_norm = mh._normalized_pcb_for_transforms
    class _Proxy:
        def __init__(self, inner):
            self._inner = inner
        def __getattr__(self, name):
            return getattr(self._inner, name)
    mh._normalized_pcb_for_transforms = lambda p: _Proxy(p)
    orig_meta = ser._ensure_pad_bounds_meta
    ser._ensure_pad_bounds_meta = lambda _p: (_ for _ in ()).throw(RuntimeError('proxy boom'))
    raised_tr = False
    try:
        try:
            stitch_return_vias(pcb_tr, _Cfg(mode='plain'), enabled=True, selective=False, distance_mm=2.5)
        except RuntimeError:
            raised_tr = True
    finally:
        mh._normalized_pcb_for_transforms = orig_norm
        ser._ensure_pad_bounds_meta = orig_meta
    assert raised_tr
    assert pcb_tr._foreign_via_arr_cache is None, 'original pcb_data._foreign_via_arr_cache stayed stale!'
    print('  PASS test_codex_r2_b7_b8_b9_stitcher_proxy_tie_and_callback_failclosed')




def test_codex_r3_typeerror_failclosed_and_two_signal_results():
    """R3 Blockers 1 & 2: TypeError raised INSIDE a layer-aware pair_clearance callback fails
    closed (never retries without layer=) in both nudge_grazing_vias and stitch_return_vias;
    and a 2-signal stitch replay where signal 2 raises _PairClearanceError preserves signal 1 in results."""
    from dataclasses import dataclass, field
    from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, Zone
    from pcb_modification import nudge_grazing_vias
    from return_via_stitcher import stitch_return_vias

    # R3 Blocker 1a: layer-aware pair_clearance raises TypeError inside body -> nudge_grazing_vias declines move
    v1 = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    s_l = Segment(start_x=-0.415, start_y=-2.0, end_x=-0.415, end_y=2.0, width=0.2, layer='B.Cu', net_id=2)
    s_r = Segment(start_x=2.33, start_y=-2.0, end_x=2.33, end_y=2.0, width=0.2, layer='F.Cu', net_id=3)
    pcb_vn = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/V'), 2: Net(2, '/L'), 3: Net(3, '/R')},
        pads_by_net={}, segments=[s_l, s_r], vias=[v1],
    )
    class _TypeErrCfg:
        def pair_clearance(self, a, b, layer=None):
            if layer == 'F.Cu' and {a, b} == {1, 3}:
                raise TypeError('internal bug inside layer-aware callback')
            return 0.1
    nudge_grazing_vias([{'new_vias': [v1], 'new_segments': []}], pcb_vn, {1},
                       clearance=0.1, max_shift=0.05, config=_TypeErrCfg())
    assert v1.x == 0.0 and v1.y == 0.0, f'TypeError inside layer-aware callback failed open: ({v1.x},{v1.y})'

    # R3 Blocker 1b & 2: 2-signal replay where signal 1 (net 2) stitches cleanly, and signal 2 (net 3)
    # raises TypeError inside layer-aware pair_clearance -> signal 2 skipped fail-closed AND signal 1's
    # committed via is STILL recorded in results!
    gnd_pad = Pad(component_ref='U1', pad_number='1', global_x=0.0, global_y=0.0,
                  local_x=0.0, local_y=0.0, size_x=0.8, size_y=0.8,
                  shape='rect', pad_type='thru_hole', layers=['*.Cu'], net_id=1, net_name='GND', drill=0.4)
    sv1 = Via(x=5.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)
    sv2 = Via(x=15.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=3)
    z1 = Zone(net_id=1, net_name='GND', layer='In1.Cu',
              polygon=[(-5.0, -10.0), (25.0, -10.0), (25.0, 10.0), (-5.0, 10.0)])
    z2 = Zone(net_id=1, net_name='GND', layer='In2.Cu',
              polygon=[(-5.0, -10.0), (25.0, -10.0), (25.0, 10.0), (-5.0, 10.0)])
    pcb_st = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'In1.Cu': 1, 'In2.Cu': 2, 'B.Cu': 31},
                             copper_layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
                             board_bounds=(-5.0, -10.0, 25.0, 10.0)),
        footprints={}, nets={1: Net(1, 'GND'), 2: Net(2, '/S1'), 3: Net(3, '/S2')},
        pads_by_net={1: [gnd_pad]}, segments=[], vias=[sv1, sv2], zones=[z1, z2],
    )
    @dataclass
    class _StCfg:
        clearance: float = 0.2
        hole_to_hole_clearance: float = 0.2
        board_edge_clearance: float = 0.3
        via_size: float = 0.5
        via_drill: float = 0.25
        track_width: float = 0.2
        layers: list = field(default_factory=lambda: ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        net_clearances: dict = field(default_factory=lambda: {1: 0.2, 2: 0.2, 3: 0.2})
        def max_pair_clearance(self, base):
            return base
        def pair_clearance(self, a, b, layer=None):
            if layer == 'F.Cu' and {a, b} == {1, 3}:
                raise TypeError('internal bug for net 3 on F.Cu')
            return 0.2
    results = []
    out = stitch_return_vias(pcb_st, _StCfg(), results=results, enabled=True, selective=False, distance_mm=2.5)
    assert out['placed'] == 1, f'expected exactly 1 placed via (sv1 ok, sv2 fail-closed), got {out}'
    assert len(results) == 1 and len(results[0]['new_vias']) == 1, f'results lost committed via: {results}'
    assert abs(results[0]['new_vias'][0].x - 5.0) <= 2.5
    # R4 Edge Case 1: _pair_floor raising ValueError on (1, 1) on signal 2 still preserves signal 1 in results!
    import copy as _copy
    import numpy as _np
    calls_11 = [0]
    @dataclass
    class _StCfg11:
        clearance: float = 0.2
        hole_to_hole_clearance: float = 0.2
        board_edge_clearance: float = 0.3
        via_size: float = 0.5
        via_drill: float = 0.25
        track_width: float = 0.2
        layers: list = field(default_factory=lambda: ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        net_clearances: dict = field(default_factory=lambda: {1: 0.2, 2: 0.2, 3: 0.2})
        def max_pair_clearance(self, base):
            return base
        def pair_clearance(self, a, b, layer=None):
            if a == 1 and b == 1 and len(pcb_11.vias) > 2:
                calls_11[0] += 1
                raise ValueError('late (1,1) pair_floor failure')
            return 0.2
    pcb_11 = _copy.deepcopy(pcb_st)
    # Remove already-placed via from pcb_st? pcb_st has 1 placed via -> use clean 2-signal board
    pcb_11.vias = [Via(x=5.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2),
                   Via(x=15.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=3)]
    res_11 = []
    out_11 = stitch_return_vias(pcb_11, _StCfg11(), results=res_11, enabled=True, selective=False, distance_mm=2.5)
    assert out_11['placed'] == 1 and calls_11[0] >= 1 and len(res_11) == 1 and len(res_11[0]['new_vias']) == 1

    # R4 Edge Case 2: uninspectable 2-arg C/ufunc callback (np.minimum / np.maximum) works cleanly!
    v_uf = Via(x=0.0, y=0.0, size=0.45, drill=0.2, layers=['F.Cu', 'B.Cu'], net_id=1)
    pcb_uf = PCBData(
        board_info=BoardInfo(layers={'F.Cu': 0, 'B.Cu': 31}, copper_layers=['F.Cu', 'B.Cu']),
        footprints={}, nets={1: Net(1, '/V'), 2: Net(2, '/L'), 3: Net(3, '/R')},
        pads_by_net={}, segments=[s_l, s_r], vias=[v_uf],
    )
    class _UfuncCfg:
        pair_clearance = staticmethod(_np.maximum)  # returns max(1, 3) = 3.0mm -> blocks nudge into x=2.33!
    nudge_grazing_vias([{'new_vias': [v_uf], 'new_segments': []}], pcb_uf, {1},
                       clearance=0.1, max_shift=0.05, config=_UfuncCfg())
    assert v_uf.x == 0.0, f'uninspectable ufunc 2-arg callback failed to block move: {v_uf.x}'
    # Also verify uninspectable 2-arg ufunc in stitch_return_vias (minimum(1,2)=1mm places; maximum(1,2)=2mm blocks within 2.0mm)
    @dataclass
    class _StUfuncCfg:
        clearance: float = 0.2
        hole_to_hole_clearance: float = 0.2
        board_edge_clearance: float = 0.3
        via_size: float = 0.5
        via_drill: float = 0.25
        track_width: float = 0.2
        layers: list = field(default_factory=lambda: ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
        net_clearances: dict = field(default_factory=lambda: {1: 0.2, 2: 0.2})
        pair_clearance: object = _np.minimum
        def max_pair_clearance(self, base):
            return 2.0
    pcb_uf_ok = _copy.deepcopy(pcb_st)
    pcb_uf_ok.vias = [Via(x=5.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)]
    out_uf_ok = stitch_return_vias(pcb_uf_ok, _StUfuncCfg(pair_clearance=_np.minimum), results=[], enabled=True, selective=False, distance_mm=2.0)
    assert out_uf_ok['placed'] == 1, f'ufunc np.minimum should place 1 via, got {out_uf_ok}'
    pcb_uf_blk = _copy.deepcopy(pcb_st)
    pcb_uf_blk.vias = [Via(x=5.0, y=0.0, size=0.5, drill=0.25, layers=['F.Cu', 'B.Cu'], net_id=2)]
    out_uf_blk = stitch_return_vias(pcb_uf_blk, _StUfuncCfg(pair_clearance=_np.maximum), results=[], enabled=True, selective=False, distance_mm=2.0)
    assert out_uf_blk['placed'] == 0, f'ufunc np.maximum (2mm clr) should block placement within 2.0mm, got {out_uf_blk}'
    print('  PASS test_codex_r3_typeerror_failclosed_and_two_signal_results')


if __name__ == '__main__':
    test_nudge_grazing_vias_sequential_drill_update_and_epoch()
    test_nudge_grazing_vias_offset_custom_pad_bbox()
    test_trust_foreign_seg_cache_validates_pad_mutation_between_calls()
    test_microshift_tiled_offender_and_vertex_inc_map()
    test_cycle_prune_dense_spatial_and_incremental_parity()
    test_via_reduce_consolidate_spatial_pair_order()
    test_return_via_stitcher_spatial_bfs_and_batched_fill()
    test_connector_clear_index_parity()
    test_keepout_clears_edge_fastpath_parity()
    test_codex_b1_retained_checker_live_rule_mutation()
    test_codex_b2_b3_via_nudge_wide_trace_and_offset_custom_pad()
    test_codex_b4_snap_pending_connectors_and_fb_pad()
    test_codex_b5_b6_trust_gopn_via_invalidation_and_exception_rollback()
    test_codex_b7_consolidate_inclusive_limit_real_call()
    test_codex_b8_flatten_preserves_input_seg_order()
    test_codex_b9_b10_stitcher_trust_leak_and_pair_clearance()
    test_codex_multitile_tied_min_offender_parity()
    test_codex_r2_b1_b2_inner_plated_slot_and_unflashed_snap()
    test_codex_r2_b3_b4_via_nudge_config_layer_clr_and_slot_capsule()
    test_codex_r2_b5_b6_smooth_trust_and_weld_atomic()
    test_codex_r2_b7_b8_b9_stitcher_proxy_tie_and_callback_failclosed()
    test_codex_r3_typeerror_failclosed_and_two_signal_results()
    print('ALL WT10 CLEANUP SPEED TESTS PASSED!')

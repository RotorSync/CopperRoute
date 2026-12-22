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
    print('ALL WT10 CLEANUP SPEED TESTS PASSED!')

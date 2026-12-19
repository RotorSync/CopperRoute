#!/usr/bin/env python3
"""Unit tests for Track 4 (wt/state-planner) fixes across rollback, restore,
net rescue, layer swap fallback, plane obstacles/taps, global planner,
obstacle cache, and fast s-expr balance check.
"""
import math
import os
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'py_router'), os.path.join(ROOT, 'py_tools')):
    if p not in sys.path:
        sys.path.insert(0, p)

from kicad_parser import (
    BoardInfo, Footprint, Net, PCBData, Pad, Segment, Via,
)
from routing_config import GridRouteConfig, GridCoord

RUN_ALL_FAST_OK = True


def _mk_pad(ref, num, x, y, net_id, sx=0.5, sy=0.5, layers=None, drill=0.0, pad_type='smd'):
    return Pad(
        component_ref=ref, pad_number=num,
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape='rect',
        layers=list(layers or ['F.Cu']),
        net_id=net_id, net_name=f'/N{net_id}',
        rotation=0.0, drill=drill, pad_type=pad_type,
    )


def _mk_board(bounds=(0.0, 0.0, 20.0, 20.0), copper_layers=None):
    lyrs = list(copper_layers or ['F.Cu', 'B.Cu'])
    bi = BoardInfo(layers={i: l for i, l in enumerate(lyrs)}, copper_layers=lyrs)
    bi.board_bounds = bounds
    bi.board_outline = []
    bi.board_cutouts = []
    bi.keepouts = []
    return bi


# ---------------------------------------------------------------------------
# 1. Restore hole-to-hole drill spacing & partial-leg cache refresh
# ---------------------------------------------------------------------------

def test_restore_detects_hole_to_hole_violation():
    from rip_restore import _copper_conflicts
    from rip_up_reroute import _saved_route_collides

    bi = _mk_board()
    # Existing foreign via at (5.0, 5.0), size=0.35, drill=0.25
    v_existing = Via(x=5.0, y=5.0, size=0.35, drill=0.25,
                     layers=['F.Cu', 'B.Cu'], net_id=2)
    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, '/N1'), 2: Net(2, '/N2')},
        footprints={}, vias=[v_existing], segments=[], pads_by_net={},
    )
    # Candidate restored via 0.46 mm away: copper gap = 0.46 - 0.35 = 0.11 >= 0.10,
    # BUT drill gap = 0.46 - 0.25 = 0.21 < 0.25 hole_to_hole_clearance!
    v_cand = Via(x=5.46, y=5.0, size=0.35, drill=0.25,
                 layers=['F.Cu', 'B.Cu'], net_id=1)
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.10, via_size=0.35, via_drill=0.25,
        hole_to_hole_clearance=0.25, layers=['F.Cu', 'B.Cu'],
    )
    assert _copper_conflicts(pcb, cfg, {1}, [], [v_cand]), \
        "rip_restore._copper_conflicts missed hole-to-hole drill violation"
    assert _saved_route_collides({'new_segments': [], 'new_vias': [v_cand]},
                                 pcb, [1], cfg.clearance, config=cfg), \
        "rip_up_reroute._saved_route_collides missed hole-to-hole drill violation"

    # At 0.52 mm away (drill gap 0.27 >= 0.25, copper gap 0.17 >= 0.10): must pass
    v_ok = Via(x=5.52, y=5.0, size=0.35, drill=0.25,
               layers=['F.Cu', 'B.Cu'], net_id=1)
    assert not _copper_conflicts(pcb, cfg, {1}, [], [v_ok])
    assert not _saved_route_collides({'new_segments': [], 'new_vias': [v_ok]},
                                     pcb, [1], cfg.clearance, config=cfg)


def test_partial_leg_restore_refreshes_obstacle_map_and_clears_avoidance():
    from rip_up_reroute import restore_net
    from obstacle_cache import (
        precompute_net_obstacles, add_net_obstacles_from_cache,
    )
    from grid_router import GridObstacleMap

    bi = _mk_board((0.0, 0.0, 10.0, 10.0))
    p1 = _mk_pad('R1', '1', 1.0, 1.0, 1, sx=0.5, sy=0.5)
    p2 = _mk_pad('R2', '1', 6.0, 1.0, 1, sx=0.5, sy=0.5)
    s_keep = Segment(1.0, 1.0, 3.0, 1.0, 0.2, 'F.Cu', 1)
    s_ripped = Segment(3.0, 1.0, 6.0, 1.0, 0.2, 'F.Cu', 1)
    pcb = PCBData(
        board_info=bi, nets={1: Net(1, '/N1')}, footprints={},
        vias=[], segments=[s_keep], pads_by_net={1: [p1, p2]},
    )
    cfg = GridRouteConfig(track_width=0.2, clearance=0.15, grid_step=0.1,
                          layers=['F.Cu', 'B.Cu'])
    coord = GridCoord(cfg.grid_step)
    working = GridObstacleMap(2)
    cache = {1: precompute_net_obstacles(pcb, 1, cfg)}
    add_net_obstacles_from_cache(working, cache[1])

    gx, gy = coord.to_grid(5.0, 1.0)
    assert not working.is_blocked(gx, gy, 0), "ripped branch should initially be open"

    owner = {'net_id': 1, 'new_segments': [s_keep], 'new_vias': []}
    saved = {
        'partial_leg_rip': True,
        '_owner_result': owner,
        'new_segments': [s_ripped],
        'new_vias': [],
    }
    ripped_lc = {1: 'stale_cost'}
    ripped_vp = {1: [(50, 10)]}
    routed_ids = []
    remaining_ids = [1]
    routed_results = {}
    restore_net(
        1, saved, [1], True, pcb, routed_ids, {}, routed_results, {},
        remaining_ids, [owner], cfg,
        track_proximity_cache={}, layer_map={'F.Cu': 0, 'B.Cu': 1},
        working_obstacles=working, net_obstacles_cache=cache,
        ripped_route_layer_costs=ripped_lc,
        ripped_route_via_positions=ripped_vp,
    )
    assert working.is_blocked(gx, gy, 0), \
        "partial-leg restore failed to re-block restored copper in working_obstacles"
    assert 1 not in ripped_lc and 1 not in ripped_vp, \
        "partial-leg restore failed to clear rip-avoidance costs"


# ---------------------------------------------------------------------------
# 2. Net rescue: DRC gate, iteration cap, escape bound, extends cleanup
# ---------------------------------------------------------------------------

def test_blocker_rip_drc_ok_catches_wide_pad_and_equal_base_class():
    from net_rescue import _blocker_rip_drc_ok

    bi = _mk_board((0.0, 0.0, 20.0, 20.0))
    # Case A: 6mm-wide foreign pad centered at (10.0, 10.0) extends x=[7.0, 13.0].
    # Short candidate segment at x=7.2 is 2.8mm from pad center (> 2.5+0.2=2.7mm)
    # yet sits squarely INSIDE the pad's copper!
    wide_pad = _mk_pad('U1', '1', 10.0, 10.0, net_id=2, sx=6.0, sy=2.0)
    fp = Footprint('U1', 'BIGPAD', 10.0, 10.0, 0.0, 'F.Cu', [wide_pad])
    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, '/N1'), 2: Net(2, '/N2')},
        footprints={'U1': fp}, vias=[], segments=[],
        pads_by_net={2: [wide_pad]},
    )
    cfg = GridRouteConfig(track_width=0.15, clearance=0.20, layers=['F.Cu', 'B.Cu'])
    s_hit = Segment(7.2, 9.8, 7.2, 10.2, 0.15, 'F.Cu', 1)
    assert not _blocker_rip_drc_ok(pcb, [(1, [s_hit], [], 0.20)], cfg, {}), \
        "_blocker_rip_drc_ok missed overlap with 6mm-wide foreign pad"

    # Case B: foreign net 3 has explicit class clearance 0.20 == base_clr (0.20).
    # Rescued net 1 routed at used_clr=0.10 sits 0.12mm edge-to-edge from net 3:
    # must FAIL because net 3 demands 0.20mm (> 0.12 + 0.05 tolerance).
    seg_f = Segment(2.0, 2.0, 6.0, 2.0, 0.20, 'F.Cu', 3)
    pcb2 = PCBData(
        board_info=bi,
        nets={1: Net(1, '/N1'), 3: Net(3, '/PWR')},
        footprints={}, vias=[], segments=[seg_f], pads_by_net={},
    )
    # center-to-center = 0.32 -> edge-to-edge = 0.32 - 0.20 = 0.12 < 0.20 - 0.05 = 0.15
    s_near = Segment(2.0, 2.32, 6.0, 2.32, 0.20, 'F.Cu', 1)
    assert not _blocker_rip_drc_ok(pcb2, [(1, [s_near], [], 0.10)], cfg, {3: 0.20}), \
        "_blocker_rip_drc_ok ignored foreign class clearance equal to base_clr"


def test_rescue_rungs_honors_caller_iteration_cap():
    from net_rescue import _rescue_rungs

    bi = _mk_board((0.0, 0.0, 20.0, 20.0))
    pcb = PCBData(
        board_info=bi, nets={1: Net(1, '/N1')}, footprints={},
        vias=[], segments=[], pads_by_net={1: []},
    )
    cfg = GridRouteConfig(
        track_width=0.20, clearance=0.20, grid_step=0.10,
        via_size=0.50, via_drill=0.25,
        max_iterations=200_000, dynamic_iter_ceiling=300_000,
        layers=['F.Cu', 'B.Cu'],
    )
    rungs = _rescue_rungs(cfg, 0.025, pcb, 1)
    assert rungs, "expected non-empty rescue rungs"
    for r in rungs:
        assert r.max_iterations <= 300_000, f"max_iterations exceeded cap: {r.max_iterations}"
        assert r.dynamic_iter_ceiling <= 300_000, f"ceiling exceeded cap: {r.dynamic_iter_ceiling}"


def test_static_pad_escape_bound_handles_elongated_pad_and_gap_scope():
    from net_rescue import _static_pad_escape_clearance_bound

    bi = _mk_board((-5.0, -5.0, 20.0, 20.0))
    # Elongated pad 4.0 x 0.4 mm centered at (0, 0): flanked tightly near its
    # ends (x=-2.0, +2.0) and center (x=0.0) on both top/bottom, but wide open
    # around x=+1.0! Coarse 8-point sampling missed the x=+1.0 opening.
    p_long = _mk_pad('U1', '1', 0.0, 0.0, net_id=1, sx=4.0, sy=0.4)
    flankers = [
        _mk_pad('U1', '2', -2.0, 0.45, net_id=2, sx=0.4, sy=0.2),
        _mk_pad('U1', '3', -2.0, -0.45, net_id=2, sx=0.4, sy=0.2),
        _mk_pad('U1', '4', 0.0, 0.45, net_id=2, sx=0.4, sy=0.2),
        _mk_pad('U1', '5', 0.0, -0.45, net_id=2, sx=0.4, sy=0.2),
        _mk_pad('U1', '6', 2.0, 0.45, net_id=2, sx=0.4, sy=0.2),
        _mk_pad('U1', '7', 2.0, -0.45, net_id=2, sx=0.4, sy=0.2),
        _mk_pad('U1', '8', -2.45, 0.0, net_id=2, sx=0.2, sy=0.4),
        _mk_pad('U1', '9', 2.45, 0.0, net_id=2, sx=0.2, sy=0.4),
    ]
    # Unrelated tightly flanked pad elsewhere on net 1
    p_tight = _mk_pad('U2', '2', 10.0, 0.0, net_id=1, sx=0.2, sy=0.9)
    p_tl = _mk_pad('U2', '1', 9.6, 0.0, net_id=3, sx=0.2, sy=0.9)
    p_tr = _mk_pad('U2', '3', 10.4, 0.0, net_id=4, sx=0.2, sy=0.9)

    fp1 = Footprint('U1', 'LONG', 0.0, 0.0, 0.0, 'F.Cu', [p_long] + flankers)
    fp2 = Footprint('U2', 'QFN', 10.0, 0.0, 0.0, 'F.Cu', [p_tl, p_tight, p_tr])
    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, '/N1'), 2: Net(2, '/N2'), 3: Net(3, '/N3'), 4: Net(4, '/N4')},
        footprints={'U1': fp1, 'U2': fp2}, vias=[], segments=[],
        pads_by_net={1: [p_long, p_tight], 2: flankers, 3: [p_tl], 4: [p_tr]},
    )
    # Inspecting only p_long (gap_pads=[p_long]) must find the wide exit near x=+1.0
    bnd = _static_pad_escape_clearance_bound(
        pcb, 1, 0.20, 0.50, ['F.Cu', 'B.Cu'], gap_pads=[p_long])
    assert bnd is None or bnd > 0.40, \
        f"elongated pad open exit was misestimated as tight bound {bnd}"


def test_polish_high_via_nets_default_max_pads_supports_multipoint():
    import inspect
    from net_rescue import polish_high_via_nets

    sig = inspect.signature(polish_high_via_nets)
    assert sig.parameters['max_pads'].default >= 12, \
        f"expected max_pads default >= 12, got {sig.parameters['max_pads'].default}"


# ---------------------------------------------------------------------------
# 3. Plane tap legality & plane obstacle builder accuracy
# ---------------------------------------------------------------------------

def test_plane_tap_site_legal_rejects_unclamped_edge_and_moved_collision():
    from plane_pad_tap import clamp_tap_via_to_edge, _tap_via_site_legal

    bi = _mk_board((0.0, 0.0, 20.0, 20.0))
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.15, via_size=0.45, via_drill=0.25,
        grid_step=0.1, board_edge_clearance=0.5, hole_to_hole_clearance=0.25,
        layers=['F.Cu', 'B.Cu'],
    )
    # Tiny edge pad at y=0.30, h=0.30 -> inner edge at y=0.45 < required 0.725
    pad = _mk_pad('U1', '1', 10.0, 0.30, net_id=1, sx=0.3, sy=0.3)
    pcb = PCBData(board_info=bi, nets={1: Net(1, 'GND')}, footprints={},
                  vias=[], segments=[], pads_by_net={1: [pad]})
    pos, moved = clamp_tap_via_to_edge((10.0, 0.30), pad, pcb, cfg, 0.45)
    assert not _tap_via_site_legal(pos, 0.45, 0.25, 1, pcb, cfg, check_copper=moved), \
        "still-illegal edge via after pad-capped clamp must be rejected"

    # Moved via that clears edge (y=0.73 >= 0.725) but collides with a foreign trace
    pad2 = _mk_pad('U1', '2', 10.0, 0.71, net_id=1, sx=0.6, sy=0.6)
    f_seg = Segment(9.0, 0.90, 11.0, 0.90, 0.20, 'B.Cu', 2)
    pcb2 = PCBData(board_info=bi, nets={1: Net(1, 'GND'), 2: Net(2, '/SIG')},
                   footprints={}, vias=[], segments=[f_seg], pads_by_net={1: [pad2]})
    pos2, moved2 = clamp_tap_via_to_edge((10.0, 0.71), pad2, pcb2, cfg, 0.45)
    assert moved2
    assert not _tap_via_site_legal(pos2, 0.45, 0.25, 1, pcb2, cfg, check_copper=True), \
        "moved via colliding with foreign B.Cu trace must be rejected"


def test_cutout_fingerprint_distinguishes_changed_vertex():
    from plane_obstacle_builder import _cutout_fingerprint

    poly_a = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    poly_b = [(0.0, 0.0), (2.5, 0.0), (1.0, 1.0), (0.0, 1.0)]  # only vertex[1] changed
    assert _cutout_fingerprint(poly_a) != _cutout_fingerprint(poly_b), \
        "_cutout_fingerprint aliased distinct 4-vertex cutouts"


def test_plane_via_map_diagonal_offgrid_and_cache_parity():
    from plane_obstacle_builder import build_via_obstacle_map
    from obstacle_cache import precompute_via_placement_obstacles

    bi = _mk_board((-2.0, -2.0, 4.0, 4.0))
    # Existing via at (0.049, 0.049), candidate at (0.4, 0.4):
    # true distance = hypot(0.351, 0.351) = 0.496389 mm < 0.500 mm required!
    v_ex = Via(x=0.049, y=0.049, size=0.30, drill=0.15,
               layers=['F.Cu', 'B.Cu'], net_id=2)
    pcb = PCBData(
        board_info=bi, nets={1: Net(1, 'GND'), 2: Net(2, '/S')},
        footprints={}, vias=[v_ex], segments=[], pads_by_net={},
    )
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.20, via_size=0.30, via_drill=0.15,
        grid_step=0.10, hole_to_hole_clearance=0.0, layers=['F.Cu', 'B.Cu'],
    )
    obs = build_via_obstacle_map(pcb, cfg, exclude_net_id=1, verbose=False)
    coord = GridCoord(cfg.grid_step)
    gx, gy = coord.to_grid(0.4, 0.4)
    assert obs.is_via_blocked(gx, gy), \
        "off-grid diagonal via under-blocked candidate at (0.4, 0.4)"

    # Verify exact parity with precompute_via_placement_obstacles
    vdata = precompute_via_placement_obstacles(pcb, 2, cfg, ['F.Cu', 'B.Cu'], exclude_net_id=1)
    cached_set = {(int(r[0]), int(r[1])) for r in vdata.blocked_vias}
    assert (gx, gy) in cached_set, \
        "precompute_via_placement_obstacles out of sync with build_via_obstacle_map"


def test_plane_maps_block_filled_foreign_copper_and_respect_blind_via_span():
    from plane_obstacle_builder import (
        build_via_obstacle_map, build_routing_obstacle_map,
    )
    from obstacle_cache import precompute_via_placement_obstacles

    bi = _mk_board((-2.0, -2.0, 12.0, 12.0), ['F.Cu', 'In1.Cu', 'B.Cu'])
    # 4x4 mm filled foreign F.Cu square centered at (4, 4) -> perimeter segments
    # flagged graphic=True + filled_shape
    # Check using pcb_data.graphic_shapes if present or filled_graphic_shapes
    from check_drc import filled_graphic_shapes
    # Build a real parser-shaped filled rect graphic with `graphic_ring` metadata
    # so filled_graphic_shapes(pcb) MUST recognize exactly 1 shape (non-vacuous!).
    ring = ((2.0, 2.0), (6.0, 2.0), (6.0, 6.0), (2.0, 6.0))
    g_segs = [
        Segment(2.0, 2.0, 6.0, 2.0, 0.1, 'F.Cu', 2, graphic=True, graphic_ring=ring),
        Segment(6.0, 2.0, 6.0, 6.0, 0.1, 'F.Cu', 2, graphic=True, graphic_ring=ring),
        Segment(6.0, 6.0, 2.0, 6.0, 0.1, 'F.Cu', 2, graphic=True, graphic_ring=ring),
        Segment(2.0, 6.0, 2.0, 2.0, 0.1, 'F.Cu', 2, graphic=True, graphic_ring=ring),
    ]
    # Blind microvia spanning ONLY F.Cu -> In1.Cu at (9.0, 9.0)
    v_blind = Via(x=9.0, y=9.0, size=0.35, drill=0.15,
                  layers=['F.Cu', 'In1.Cu'], net_id=2, via_type='micro')
    pcb = PCBData(
        board_info=bi, nets={1: Net(1, 'GND'), 2: Net(2, '/SIG')},
        footprints={}, vias=[v_blind], segments=g_segs, pads_by_net={},
    )
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.15, via_size=0.35, via_drill=0.15,
        grid_step=0.10, layers=['F.Cu', 'In1.Cu', 'B.Cu'],
    )
    coord = GridCoord(cfg.grid_step)

    # Blind via F.Cu-In1.Cu must NOT block B.Cu routing map or cache
    r_bcu = build_routing_obstacle_map(pcb, cfg, exclude_net_id=1, route_layer='B.Cu', verbose=False)
    bgx, bgy = coord.to_grid(9.0, 9.0)
    assert not r_bcu.is_blocked(bgx, bgy, 0), \
        "F.Cu-In1.Cu blind via wrongly blocked B.Cu in build_routing_obstacle_map"
    vdata = precompute_via_placement_obstacles(pcb, 2, cfg, ['F.Cu', 'In1.Cu', 'B.Cu'], exclude_net_id=1)
    bcu_cells = {(int(r[0]), int(r[1])) for r in vdata.blocked_cells_by_layer['B.Cu']}
    assert (bgx, bgy) not in bcu_cells, \
        "F.Cu-In1.Cu blind via wrongly blocked B.Cu in precompute_via_placement_obstacles"

    # Unconditional assertion: filled_graphic_shapes MUST recognize the shape
    shapes = filled_graphic_shapes(pcb)
    assert len(shapes) == 1, f"expected 1 filled graphic shape, got {len(shapes)}"
    v_obs = build_via_obstacle_map(pcb, cfg, exclude_net_id=1, verbose=False)
    r_fcu = build_routing_obstacle_map(pcb, cfg, exclude_net_id=1, route_layer='F.Cu', verbose=False)
    cgx, cgy = coord.to_grid(4.0, 4.0)
    assert v_obs.is_via_blocked(cgx, cgy), \
        "filled foreign copper interior left open in build_via_obstacle_map"
    assert r_fcu.is_blocked(cgx, cgy, 0), \
        "filled foreign copper interior left open in build_routing_obstacle_map"


# ---------------------------------------------------------------------------
# 4. Global multi-layer planner: no free SMD jump + rip-up uses new_occ
# ---------------------------------------------------------------------------

def test_multi_layer_planner_no_free_smd_layer_jump_and_ripup_uses_new_occ():
    from global_planner.capacity_graph import build_capacity_graph
    from global_planner.multi_layer_planner import (
        MultiLayerGraph, _route_two_pin, plan_board_multi,
    )

    pa = _mk_pad('U1', '1', 2.0, 5.0, net_id=1, sx=1.0, sy=1.0, layers=['F.Cu'])
    pb = _mk_pad('U2', '1', 8.0, 5.0, net_id=1, sx=1.0, sy=1.0, layers=['F.Cu'])
    graphs = {
        'F.Cu': build_capacity_graph('F.Cu', [pa, pb], [], (0, 0, 10, 10), 0.2, 0.3),
        'B.Cu': build_capacity_graph('B.Cu', [], [], (0, 0, 10, 10), 0.2, 0.3),
    }
    # Build MultiLayerGraph with ZERO via edges and saturate F.Cu occupancy at pa/pb
    mg_no_via = MultiLayerGraph(
        graphs=graphs, via_edges=[], via_by_node={},
        trace_width=0.2, clearance=0.3, via_size=0.3,
    )
    occ = {'F.Cu': {n: 999 for n in range(graphs['F.Cu'].num_nodes())}, 'B.Cu': {}}
    plan = _route_two_pin(mg_no_via, pa, pb, occ, alpha=2.0, via_units=2, congestion_threshold=2)
    assert plan is not None
    used_layers = {lyr for lyr, _ in plan.path}
    assert used_layers == {'F.Cu'}, \
        f"F.Cu-only SMD pads teleported to {used_layers} with zero via edges!"
    assert occ['F.Cu'][plan.path[0][1]] > 999, "F.Cu start occupancy was not recorded"

    # Through-hole pad with '*.Cu' wildcard must still resolve to a valid layer
    p_tht_a = _mk_pad('J1', '1', 2.0, 2.0, net_id=2, sx=1.0, sy=1.0, layers=['*.Cu'])
    p_tht_b = _mk_pad('J2', '1', 8.0, 2.0, net_id=2, sx=1.0, sy=1.0, layers=['*.Cu'])
    pcb_tht = SimpleNamespace(
        nets={2: SimpleNamespace(net_id=2, name='/THT', pads=[p_tht_a, p_tht_b])},
        pads_by_net={2: [p_tht_a, p_tht_b]}, segments=[],
        board_info=_mk_board((0, 0, 10, 10), ['F.Cu', 'B.Cu']),
    )
    graphs_tht = {
        'F.Cu': build_capacity_graph('F.Cu', [p_tht_a, p_tht_b], [], (0, 0, 10, 10), 0.2, 0.2),
        'B.Cu': build_capacity_graph('B.Cu', [p_tht_a, p_tht_b], [], (0, 0, 10, 10), 0.2, 0.2),
    }
    res_tht = plan_board_multi(pcb_tht, graphs_tht, 0.2, 0.2, via_size=0.3)
    assert len(res_tht.nets) == 1, "THT '*.Cu' pad net was dropped by multi-layer planner"

    # Multi-round ripup test: force overfull F.Cu node capacity=1 with 2 nets so ripup executes
    p_top = _mk_pad('U1', '1', 2.0, 5.0, net_id=1, sx=1.0, sy=1.0, layers=['F.Cu'])
    p_bot = _mk_pad('U2', '1', 8.0, 5.0, net_id=1, sx=1.0, sy=1.0, layers=['B.Cu'])
    net1 = SimpleNamespace(net_id=1, name='/N1', pads=[p_top, p_bot])
    pcb_ml = SimpleNamespace(
        nets={1: net1}, pads_by_net={1: [p_top, p_bot]}, segments=[],
        board_info=_mk_board((0, 0, 10, 10), ['F.Cu', 'B.Cu']),
    )
    graphs2 = {
        'F.Cu': build_capacity_graph('F.Cu', [p_top], [], (0, 0, 10, 10), 0.1, 0.1),
        'B.Cu': build_capacity_graph('B.Cu', [p_bot], [], (0, 0, 10, 10), 0.1, 0.1),
    }
    # Force capacity=1 everywhere so via_units=2 triggers ripup round
    for g in graphs2.values():
        g.node_capacity = [1] * g.num_nodes()
    res = plan_board_multi(pcb_ml, graphs2, 0.1, 0.1, via_size=0.4, ripup_rounds=2)
    assert len(res.nets) == 1 and res.nets[0].via_count >= 1
    # via_units = ceil(0.4 / 0.2) = 2 -> via endpoints in final occupancy must be >= 2
    p0 = res.nets[0].path
    checked_via = False
    for i in range(1, len(p0)):
        if p0[i - 1][0] != p0[i][0]:
            checked_via = True
            assert res.occupancy[p0[i - 1][0]][p0[i - 1][1]] >= 2
            assert res.occupancy[p0[i][0]][p0[i][1]] >= 2
            break
    assert checked_via


# ---------------------------------------------------------------------------
# 5. Fast C-accelerated assert_balanced_sexpr
# ---------------------------------------------------------------------------

def test_assert_balanced_sexpr_accuracy_and_speed():
    from kicad_writer import assert_balanced_sexpr

    # Valid tricky strings with escaped quotes, backslashes, parens inside strings
    assert_balanced_sexpr('(kicad_pcb (net 1 "foo (bar) \\"baz\\" \\\\") (segment (start 0 0)))')
    # Unbalanced parens, negative prefix depth ')(', and unclosed escaped quotes
    for bad in ('(a (b)', '(a (b)))', ')(', '())(', '(a "unclosed (str)',
                '(a "unclosed \\"', '(a "' + '\\"' * 5000):
        raised = False
        try:
            assert_balanced_sexpr(bad)
        except ValueError:
            raised = True
        assert raised, f"expected ValueError for malformed s-expr: {bad[:40]!r}"

    # Speed check on ~2 MB synthetic board string (< 0.25s)
    chunk = '  (segment (start 1.234 5.678) (end 9.012 3.456) (width 0.15) (layer "F.Cu") (net 1))\n'
    big = '(kicad_pcb\n' + chunk * 25000 + ')\n'
    t0 = time.time()
    assert_balanced_sexpr(big)
    dt = time.time() - t0
    assert dt < 0.25, f"assert_balanced_sexpr took {dt:.3f}s on 2MB text (too slow)"


# ---------------------------------------------------------------------------
# 6. Obstacle cache secondary via-rung pass skips track work cleanly
# ---------------------------------------------------------------------------

def test_obstacle_cache_small_pass_matches_full_pass_vias():
    from obstacle_cache import precompute_net_obstacles, expand_via_spans

    bi = _mk_board((0.0, 0.0, 10.0, 10.0))
    seg = Segment(2.0, 2.0, 6.0, 2.0, 0.20, 'F.Cu', 1)
    via = Via(x=6.0, y=2.0, size=0.45, drill=0.20, layers=['F.Cu', 'B.Cu'], net_id=1)
    pad = _mk_pad('R1', '1', 2.0, 2.0, net_id=1, sx=0.6, sy=0.6)
    pcb = PCBData(
        board_info=bi, nets={1: Net(1, '/N1')}, footprints={},
        vias=[via], segments=[seg], pads_by_net={1: [pad]},
    )
    cfg = GridRouteConfig(
        track_width=0.15, clearance=0.15, via_size=0.30, via_drill=0.15,
        grid_step=0.10, layers=['F.Cu', 'B.Cu'],
    )
    d_full = precompute_net_obstacles(pcb, 1, cfg, _small_pass=False)
    d_small = precompute_net_obstacles(
        pcb, 1, cfg, _small_pass=True,
        _seg_by_net={1: [seg]}, _via_by_net={1: [via]},
    )
    assert len(d_small.blocked_cells) == 0 and len(d_small.blocked_cell_spans) == 0, \
        "_small_pass should skip discarded track cell/span rasterization"
    v_full = {(int(r[0]), int(r[1])) for r in d_full.blocked_vias}
    v_full |= {(int(r[0]), int(r[1])) for r in expand_via_spans(d_full.blocked_via_spans)}
    v_small = {(int(r[0]), int(r[1])) for r in d_small.blocked_vias}
    v_small |= {(int(r[0]), int(r[1])) for r in expand_via_spans(d_small.blocked_via_spans)}
    assert v_full == v_small, "small_pass via obstacle set diverged from full pass"


# ---------------------------------------------------------------------------
# 7. Wave-2 cross-track hardening tests (net_rescue + route.py)
# ---------------------------------------------------------------------------

def test_polish_preserves_forbidden_layers_and_fcu_guard():
    import net_rescue
    import single_ended_routing as ser
    from kicad_parser import Zone
    from grid_router import GridObstacleMap
    from obstacle_cache import precompute_net_obstacles, add_net_obstacles_from_cache

    bi = _mk_board((0.0, 0.0, 20.0, 20.0), ['F.Cu', 'In1.Cu', 'B.Cu'])
    p1 = _mk_pad('R1', '1', 2.0, 5.0, 1, sx=0.6, sy=0.6, layers=['*.Cu'], drill=0.3, pad_type='thru_hole')
    p2 = _mk_pad('R2', '1', 8.0, 5.0, 1, sx=0.6, sy=0.6, layers=['*.Cu'], drill=0.3, pad_type='thru_hole')
    # Existing route has 2 vias (In1.Cu -> B.Cu -> In1.Cu)
    s1 = Segment(2.0, 5.0, 4.0, 5.0, 0.2, 'In1.Cu', 1)
    s2 = Segment(4.0, 5.0, 6.0, 5.0, 0.2, 'B.Cu', 1)
    s3 = Segment(6.0, 5.0, 8.0, 5.0, 0.2, 'In1.Cu', 1)
    v1 = Via(4.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    v2 = Via(6.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    # Pour zone on B.Cu + B.Cu AND F.Cu FORBIDDEN (-1.0) in layer_costs!
    z_bcu = Zone(net_id=9, net_name='GND', layer='B.Cu',
                 polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)])
    pcb = PCBData(
        board_info=bi,
        nets={1: Net(1, '/N1'), 9: Net(9, 'GND')},
        footprints={}, vias=[v1, v2], segments=[s1, s2, s3],
        pads_by_net={1: [p1, p2]}, zones=[z_bcu],
    )
    cfg = GridRouteConfig(
        track_width=0.2, clearance=0.15, grid_step=0.1, via_size=0.45, via_drill=0.2,
        layers=['F.Cu', 'In1.Cu', 'B.Cu'],
        layer_costs=[-1.0, 1.0, -1.0],
    )
    working = GridObstacleMap(3)
    cache = {1: precompute_net_obstacles(pcb, 1, cfg)}
    add_net_obstacles_from_cache(working, cache[1])
    res1 = {'net_id': 1, 'new_segments': [s1, s2, s3], 'new_vias': [v1, v2]}
    state = SimpleNamespace(
        pcb_data=pcb, config=cfg, routed_results={1: res1}, results=[res1],
        working_obstacles=working, net_obstacles_cache=cache,
        all_unrouted_net_ids=set(), routed_net_ids=[1], remaining_net_ids=[],
        track_proximity_cache={}, layer_map={'F.Cu': 0, 'In1.Cu': 1, 'B.Cu': 2},
        diff_pair_by_net_id={},
    )
    seen_layer_costs = []
    orig_route = ser.route_net_with_obstacles

    def _spy_route(pcb_d, nid, cfg_try, obs, **kw):
        seen_layer_costs.append(list(cfg_try.layer_costs))
        # Simulate router illegally returning a forbidden-layer F.Cu shortcut
        return {
            'net_id': nid,
            'new_segments': [Segment(2.0, 5.0, 8.0, 5.0, 0.2, 'F.Cu', nid)],
            'new_vias': [],
        }

    ser.route_net_with_obstacles = _spy_route
    try:
        out = net_rescue.polish_high_via_nets(state, [('/N1', 1)])
    finally:
        ser.route_net_with_obstacles = orig_route

    assert seen_layer_costs, "expected polish trial to run"
    for lc in seen_layer_costs:
        assert lc[0] < 0.0, f"polish re-enabled forbidden F.Cu: {lc}"
        assert lc[2] < 0.0, f"polish re-enabled forbidden poured B.Cu: {lc}"
    assert out['improved'] == 0, "polish accepted segments on forbidden F.Cu"

    # Subcase B: F.Cu forbidden on 4L board; router emits B.Cu track + through-via
    # landing on an F.Cu-only SMD pad -> MUST BE REJECTED by via layer guard!
    bi4 = _mk_board((0.0, 0.0, 20.0, 20.0), ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'])
    p_smd = _mk_pad('R1', '1', 2.0, 5.0, 1, sx=0.6, sy=0.6, layers=['F.Cu'], drill=0.0, pad_type='smd')
    p_th = _mk_pad('R2', '1', 8.0, 5.0, 1, sx=0.6, sy=0.6, layers=['*.Cu'], drill=0.3, pad_type='thru_hole')
    sa = Segment(2.0, 5.0, 4.0, 5.0, 0.2, 'In1.Cu', 1)
    sb = Segment(4.0, 5.0, 8.0, 5.0, 0.2, 'B.Cu', 1)
    va = Via(2.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    vb = Via(4.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    pcb4 = PCBData(
        board_info=bi4, nets={1: Net(1, '/N1')}, footprints={},
        vias=[va, vb], segments=[sa, sb], pads_by_net={1: [p_smd, p_th]},
    )
    cfg4 = GridRouteConfig(
        track_width=0.2, clearance=0.15, grid_step=0.1, via_size=0.45, via_drill=0.2,
        layers=['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu'],
        layer_costs=[-1.0, 1.0, 1.0, 1.0],
    )
    w4 = GridObstacleMap(4)
    c4 = {1: precompute_net_obstacles(pcb4, 1, cfg4)}
    add_net_obstacles_from_cache(w4, c4[1])
    res4 = {'net_id': 1, 'new_segments': [sa, sb], 'new_vias': [va, vb]}
    st4 = SimpleNamespace(
        pcb_data=pcb4, config=cfg4, routed_results={1: res4}, results=[res4],
        working_obstacles=w4, net_obstacles_cache=c4,
        all_unrouted_net_ids=set(), routed_net_ids=[1], remaining_net_ids=[],
        track_proximity_cache={}, layer_map={'F.Cu': 0, 'In1.Cu': 1, 'In2.Cu': 2, 'B.Cu': 3},
        diff_pair_by_net_id={},
    )

    def _illegal_smd_via(pcb_d, nid, cfg_try, obs, **kw):
        return {
            'net_id': nid,
            'new_segments': [Segment(2.0, 5.0, 8.0, 5.0, 0.2, 'B.Cu', nid)],
            'new_vias': [Via(2.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], nid)],
        }

    ser.route_net_with_obstacles = _illegal_smd_via
    try:
        out4 = net_rescue.polish_high_via_nets(st4, [('/N1', 1)])
    finally:
        ser.route_net_with_obstacles = orig_route
    assert out4['improved'] == 0, "polish accepted a new via landing on forbidden-layer SMD pad"

    # Subcase B2: off-center via at corner (+0.94, +0.94) of a 2x2mm square F.Cu SMD pad
    p_sq = _mk_pad('R1', '1', 2.0, 5.0, 1, sx=2.0, sy=2.0, layers=['F.Cu'], drill=0.0, pad_type='smd')
    v_corner = Via(2.94, 5.94, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    assert not net_rescue._vias_layers_legal(
        [v_corner], [Segment(2.94, 5.94, 8.0, 5.0, 0.2, 'B.Cu', 1)], [p_sq],
        {'In1.Cu', 'In2.Cu', 'B.Cu'}, ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
    ), "off-center via inside 2x2mm forbidden-layer square SMD pad must be rejected"

    # Subcase B3: 90-deg elongated pad whose size_x/size_y are ALREADY in board frame
    p_rot90 = _mk_pad('R1', '1', 2.0, 5.0, 1, sx=0.6, sy=3.0, layers=['F.Cu'], drill=0.0, pad_type='smd')
    p_rot90.rotation = 90.0
    p_rot90.rect_rotation = 0.0
    v_elong = Via(2.0, 6.2, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    assert not net_rescue._vias_layers_legal(
        [v_elong], [Segment(2.0, 6.2, 8.0, 6.2, 0.2, 'B.Cu', 1)], [p_rot90],
        {'In1.Cu', 'In2.Cu', 'B.Cu'}, ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
    ), "via inside 90-deg elongated pad (size_y=3.0 already in board frame) must be rejected"

    # Subcase B4: analytic pour-neck crossing catches a 0.4mm neck crossed by a 20mm segment,
    # respects Zone.holes cutouts, and treats opposite collinear edges symmetrically.
    neck_poly = [(9.8, 0.0), (10.2, 0.0), (10.2, 10.0), (9.8, 10.0)]
    zmap = {'B.Cu': [(9, (9.8, 0.0, 10.2, 10.0), neck_poly, ())]}
    cut = net_rescue._pour_cut_len_by_layer(
        [Segment(0.0, 5.0, 20.0, 5.0, 0.2, 'B.Cu', 1)], zmap, own_net_id=1
    )
    assert abs(cut['B.Cu'] - 0.4) < 1e-6, f"expected exact 0.4mm pour neck cut, got {cut}"
    outer_poly = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    hole_poly = [(2.0, 2.0), (8.0, 2.0), (8.0, 8.0), (2.0, 8.0)]
    zmap_h = {'B.Cu': [(9, (0.0, 0.0, 10.0, 10.0), outer_poly, (hole_poly,))]}
    cut_in_hole = net_rescue._pour_cut_len_by_layer(
        [Segment(3.0, 5.0, 7.0, 5.0, 0.2, 'B.Cu', 1)], zmap_h, own_net_id=1
    )
    assert abs(cut_in_hole['B.Cu']) < 1e-6, f"segment inside pour hole must measure 0.0mm, got {cut_in_hole}"
    cut_bot_edge = net_rescue._pour_cut_len_by_layer(
        [Segment(2.0, 0.0, 6.0, 0.0, 0.2, 'B.Cu', 1)], zmap_h, own_net_id=1
    )
    cut_top_edge = net_rescue._pour_cut_len_by_layer(
        [Segment(2.0, 10.0, 6.0, 10.0, 0.2, 'B.Cu', 1)], zmap_h, own_net_id=1
    )
    assert abs(cut_bot_edge['B.Cu'] - 4.0) < 1e-6 and abs(cut_top_edge['B.Cu'] - 4.0) < 1e-6, \
        f"opposite collinear edges must measure identically: {cut_bot_edge}, {cut_top_edge}"

    # Subcase C: direct via-legality check: legal through-via spanning forbidden inner
    # layer passes, while blind via terminating on forbidden F.Cu fails.
    th_via = Via(5.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    s_top = Segment(2.0, 5.0, 5.0, 5.0, 0.2, 'F.Cu', 1)
    s_bot = Segment(5.0, 5.0, 8.0, 5.0, 0.2, 'B.Cu', 1)
    assert net_rescue._vias_layers_legal(
        [th_via], [s_top, s_bot], [], {'F.Cu', 'B.Cu'}, ['F.Cu', 'In1.Cu', 'B.Cu']
    ), "through-via bridging allowed F.Cu/B.Cu across forbidden In1.Cu must be legal"
    blind_bad = Via(5.0, 5.0, 0.45, 0.2, ['F.Cu', 'In1.Cu'], 1, via_type='blind')
    assert not net_rescue._vias_layers_legal(
        [blind_bad], [Segment(5.0, 5.0, 8.0, 5.0, 0.2, 'In1.Cu', 1)], [],
        {'In1.Cu', 'In2.Cu', 'B.Cu'}, ['F.Cu', 'In1.Cu', 'In2.Cu', 'B.Cu']
    ), "blind via with <2 allowed layers in span must be rejected"

    # Subcase D: trial-local layer check: during F.Cu-only planar trial ([1.0, -1.0]),
    # a mocked B.Cu segment MUST be rejected on that trial (not committed early).
    bi2 = _mk_board((0.0, 0.0, 20.0, 20.0), ['F.Cu', 'B.Cu'])
    pt1 = _mk_pad('R1', '1', 2.0, 5.0, 1, sx=0.6, sy=0.6, layers=['*.Cu'], drill=0.3, pad_type='thru_hole')
    pt2 = _mk_pad('R2', '1', 8.0, 5.0, 1, sx=0.6, sy=0.6, layers=['*.Cu'], drill=0.3, pad_type='thru_hole')
    sx1 = Segment(2.0, 5.0, 4.0, 5.0, 0.2, 'F.Cu', 1)
    sx2 = Segment(4.0, 5.0, 6.0, 5.0, 0.2, 'B.Cu', 1)
    sx3 = Segment(6.0, 5.0, 8.0, 5.0, 0.2, 'F.Cu', 1)
    vx1 = Via(4.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    vx2 = Via(6.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    pcb2 = PCBData(
        board_info=bi2, nets={1: Net(1, '/N1')}, footprints={},
        vias=[vx1, vx2], segments=[sx1, sx2, sx3], pads_by_net={1: [pt1, pt2]},
    )
    cfg2 = GridRouteConfig(track_width=0.2, clearance=0.15, grid_step=0.1,
                           layers=['F.Cu', 'B.Cu'], layer_costs=[1.0, 1.0])
    w2 = GridObstacleMap(2)
    c2 = {1: precompute_net_obstacles(pcb2, 1, cfg2)}
    add_net_obstacles_from_cache(w2, c2[1])
    res2 = {'net_id': 1, 'new_segments': [sx1, sx2, sx3], 'new_vias': [vx1, vx2]}
    st2 = SimpleNamespace(
        pcb_data=pcb2, config=cfg2, routed_results={1: res2}, results=[res2],
        working_obstacles=w2, net_obstacles_cache=c2,
        all_unrouted_net_ids=set(), routed_net_ids=[1], remaining_net_ids=[],
        track_proximity_cache={}, layer_map={'F.Cu': 0, 'B.Cu': 1},
        diff_pair_by_net_id={},
    )
    trial_calls = []
    seen_uvs_on_fallback = []

    def _bcu_only_on_fcu_trial(pcb_d, nid, cfg_try, obs, **kw):
        trial_calls.append(list(cfg_try.layer_costs))
        if cfg_try.layer_costs[1] < 0.0:
            # Leak a reduced via-size entry on the rejected F.Cu-only trial
            pcb_d._unblock_via_sizes = {(99, 99): (0.25, 0.15)}
            # Illegally return B.Cu on F.Cu-only trial
            return {'net_id': nid, 'new_segments': [Segment(2.0, 5.0, 8.0, 5.0, 0.2, 'B.Cu', nid)], 'new_vias': []}
        seen_uvs_on_fallback.append(getattr(pcb_d, '_unblock_via_sizes', None))
        return {'net_id': nid, 'failed': True, 'new_segments': [], 'new_vias': []}

    ser.route_net_with_obstacles = _bcu_only_on_fcu_trial
    try:
        out2 = net_rescue.polish_high_via_nets(st2, [('/N1', 1)])
    finally:
        ser.route_net_with_obstacles = orig_route
    assert len(trial_calls) == 2, f"F.Cu-only trial should reject B.Cu and fall through, got {trial_calls}"
    assert seen_uvs_on_fallback == [None], \
        f"rejected F.Cu-only trial leaked _unblock_via_sizes into fallback trial: {seen_uvs_on_fallback}"
    assert out2['improved'] == 0, "F.Cu-only trial committed a B.Cu segment"


def test_blocker_rip_protects_state_diff_pairs_and_auto_length_matched():
    import net_rescue
    from grid_router import GridObstacleMap
    from obstacle_cache import precompute_net_obstacles, add_net_obstacles_from_cache

    bi = _mk_board((0.0, 0.0, 20.0, 20.0))
    # Stranded net 1 pads at (5, 5) and (15, 5)
    p1a = _mk_pad('U1', '1', 5.0, 5.0, 1)
    p1b = _mk_pad('U2', '1', 15.0, 5.0, 1)
    # Blocker net 2 (diff pair via state.diff_pair_by_net_id ONLY) passes right over (5, 5)
    p2a = _mk_pad('U3', '1', 4.0, 4.0, 2)
    p2b = _mk_pad('U4', '1', 6.0, 6.0, 2)
    s2 = Segment(4.0, 4.0, 6.0, 6.0, 0.2, 'F.Cu', 2)
    # Blocker net 3 (auto length-matched via config._length_matched_names ONLY) passes right over (5, 5)
    p3a = _mk_pad('U5', '1', 4.0, 6.0, 3)
    p3b = _mk_pad('U6', '1', 6.0, 4.0, 3)
    s3 = Segment(4.0, 6.0, 6.0, 4.0, 0.2, 'F.Cu', 3)
    # Blocker net 4 (persisted protection via live_records_provider)
    p4a = _mk_pad('U7', '1', 5.0, 4.0, 4)
    p4b = _mk_pad('U8', '1', 5.0, 6.0, 4)
    s4 = Segment(5.0, 4.0, 5.0, 6.0, 0.2, 'F.Cu', 4)
    # Blocker net 5 (matched by canonical regex pattern DQ[^0], NOT fnmatch ?)
    p5a = _mk_pad('U9', '1', 4.5, 5.0, 5)
    p5b = _mk_pad('U10', '1', 5.5, 5.0, 5)
    s5 = Segment(4.5, 5.0, 5.5, 5.0, 0.2, 'F.Cu', 5)
    # Stranded protected target net 6 (in _length_matched_names)
    p6a = _mk_pad('U11', '1', 10.0, 5.0, 6)
    p6b = _mk_pad('U12', '1', 14.0, 5.0, 6)
    # Unprotected net 7 (DQ0) — must NOT be matched by 'DQ[^0]' or 'DQ?'
    # Placed clear of net 1's (5,5)-(15,5) gap so gap-crossing blocker-rip does not rip it.
    p7a = _mk_pad('U13', '1', 10.0, 14.0, 7)
    p7b = _mk_pad('U14', '1', 10.0, 16.0, 7)
    s7 = Segment(10.0, 14.0, 10.0, 16.0, 0.2, 'F.Cu', 7)

    pcb = PCBData(
        board_info=bi,
        nets={
            1: Net(1, '/STRANDED'),
            2: Net(2, '/USB_P'),
            3: Net(3, '/DDR_D0'),
            4: Net(4, '/PERSISTED'),
            5: Net(5, 'DQ1'),
            6: Net(6, '/LM_TARGET'),
            7: Net(7, 'DQ0'),
        },
        footprints={}, vias=[], segments=[s2, s3, s4, s5, s7],
        pads_by_net={
            1: [p1a, p1b], 2: [p2a, p2b], 3: [p3a, p3b],
            4: [p4a, p4b], 5: [p5a, p5b], 6: [p6a, p6b], 7: [p7a, p7b],
        },
    )
    pcb.live_records_provider = lambda: {'protected_nets': {'/PERSISTED': 'diff-pair'}}
    cfg = GridRouteConfig(track_width=0.2, clearance=0.15, grid_step=0.1,
                          layers=['F.Cu', 'B.Cu'])
    cfg._length_matched_names = {'/DDR_D0', '/LM_TARGET'}
    cfg.length_match_groups = [['DQ[1-9]', 'DQ?', 'auto']]
    res2 = {'net_id': 2, 'new_segments': [s2], 'new_vias': []}
    res3 = {'net_id': 3, 'new_segments': [s3], 'new_vias': []}
    res4 = {'net_id': 4, 'new_segments': [s4], 'new_vias': []}
    res5 = {'net_id': 5, 'new_segments': [s5], 'new_vias': []}
    res7 = {'net_id': 7, 'new_segments': [s7], 'new_vias': []}
    state = SimpleNamespace(
        pcb_data=pcb, config=cfg,
        routed_results={2: res2, 3: res3, 4: res4, 5: res5, 7: res7},
        results=[res2, res3, res4, res5, res7],
        remaining_net_ids=[1, 6], routed_net_ids=[2, 3, 4, 5, 7],
        diff_pair_by_net_id={2: ('USB', SimpleNamespace(p_net_id=2, n_net_id=99))},
    )
    # Verify canonical pattern matching: DQ1 matches DQ[^0], DQ0 does NOT match DQ[^0] or DQ?
    lm_ids = net_rescue._length_matched_net_ids(pcb, cfg)
    assert 5 in lm_ids and 3 in lm_ids and 6 in lm_ids, f"expected 3,5,6 in lm_ids, got {lm_ids}"
    assert 7 not in lm_ids, f"DQ? must not overprotect DQ0 via fnmatch, got {lm_ids}"

    # Spy: neither protected blockers (2,3,4,5) nor protected stranded target (6) may be attempted!
    called = []
    orig_rcn = net_rescue._rescue_connect_net
    net_rescue._rescue_connect_net = lambda *a, **k: (called.append(a[1]), ([], [], 2))[1]
    try:
        out = net_rescue.rescue_with_blocker_rip(state, [('/STRANDED', 1), ('/LM_TARGET', 6)])
    finally:
        net_rescue._rescue_connect_net = orig_rcn
    assert not called, f"blocker-rip attempted to touch protected target or blockers: {called}"
    assert out['attempted'] == 1 and out['recovered'] == [] and out['unrecovered'] == ['/STRANDED']

    # Also verify polish_high_via_nets skips diff-pair (2), auto-LM (3), persisted (4), pattern-LM (5)
    for nid, res, x0 in ((2, res2, 4.5), (3, res3, 4.5), (4, res4, 5.0), (5, res5, 4.8)):
        va = Via(x0, 4.5, 0.45, 0.2, ['F.Cu', 'B.Cu'], nid)
        vb = Via(x0, 5.5, 0.45, 0.2, ['F.Cu', 'B.Cu'], nid)
        pcb.vias.extend([va, vb])
        res['new_vias'] = [va, vb]
    working = GridObstacleMap(2)
    cache = {nid: precompute_net_obstacles(pcb, nid, cfg) for nid in (2, 3, 4, 5)}
    for entry in cache.values():
        add_net_obstacles_from_cache(working, entry)
    state.working_obstacles = working
    state.net_obstacles_cache = cache
    p_out = net_rescue.polish_high_via_nets(
        state, [('/USB_P', 2), ('/DDR_D0', 3), ('/PERSISTED', 4), ('DQ1', 5)]
    )
    assert p_out is None, f"polish_high_via_nets should skip all protected nets, got {p_out}"


def test_partial_blocker_rip_preserves_failed_pads_and_remaining_net_ids():
    import net_rescue

    def _run_case(prev_result, init_remaining, init_routed):
        bi = _mk_board((0.0, 0.0, 20.0, 20.0))
        p1a = _mk_pad('U1', '1', 2.0, 5.0, 1)
        p1b = _mk_pad('U2', '1', 6.0, 5.0, 1)
        p1c = _mk_pad('U3', '1', 16.0, 5.0, 1)
        p2a = _mk_pad('R1', '1', 2.0, 3.0, 2)
        p2b = _mk_pad('R2', '1', 2.0, 7.0, 2)
        s2 = Segment(2.0, 3.0, 2.0, 7.0, 0.2, 'F.Cu', 2)
        pcb = PCBData(
            board_info=bi,
            nets={1: Net(1, '/MP'), 2: Net(2, '/BLK')},
            footprints={}, vias=[], segments=[s2],
            pads_by_net={1: [p1a, p1b, p1c], 2: [p2a, p2b]},
        )
        cfg = GridRouteConfig(track_width=0.2, clearance=0.15, grid_step=0.1,
                              layers=['F.Cu', 'B.Cu'])
        res2 = {'net_id': 2, 'new_segments': [s2], 'new_vias': []}
        routed_res = {2: res2}
        res_list = [res2]
        if prev_result is not None:
            routed_res[1] = prev_result
            res_list.append(prev_result)
        state = SimpleNamespace(
            pcb_data=pcb, config=cfg, routed_results=routed_res, results=res_list,
            remaining_net_ids=list(init_remaining), routed_net_ids=list(init_routed),
            diff_pair_by_net_id={},
        )

        orig_rcn = net_rescue._rescue_connect_net

        def _fake_rcn(pcb_d, nid, cfg_in, nc, **kw):
            if nid == 1:
                ns = Segment(2.0, 5.0, 6.0, 5.0, 0.2, 'F.Cu', 1)
                pcb_d.segments.append(ns)
                return ([{'net_id': 1, 'new_segments': [ns], 'new_vias': []}], [cfg_in], 2)
            ns2 = Segment(2.0, 3.0, 2.0, 7.0, 0.2, 'B.Cu', 2)
            v2a = Via(2.0, 3.0, 0.4, 0.2, ['F.Cu', 'B.Cu'], 2)
            v2b = Via(2.0, 7.0, 0.4, 0.2, ['F.Cu', 'B.Cu'], 2)
            pcb_d.segments.append(ns2)
            pcb_d.vias.extend([v2a, v2b])
            return ([{'net_id': 2, 'new_segments': [ns2], 'new_vias': [v2a, v2b]}], [cfg_in], 1)

        net_rescue._rescue_connect_net = _fake_rcn
        try:
            out = net_rescue.rescue_with_blocker_rip(state, [('/MP', 1)])
        finally:
            net_rescue._rescue_connect_net = orig_rcn
        return out, state

    # Case 1: fresh partial (prev is None, contradictory initial routed membership)
    out1, st1 = _run_case(None, init_remaining=[], init_routed=[1, 2])
    assert out1['unrecovered'] == ['/MP']
    assert 1 in st1.remaining_net_ids and 1 not in st1.routed_net_ids, \
        "partial commit must keep remaining_net_ids and routed_net_ids disjoint"
    r1 = st1.routed_results[1]
    assert r1.get('is_multipoint') is True
    assert r1.get('tap_pads_total') == 3 and r1.get('tap_pads_connected') == 2
    fp1 = r1.get('failed_pads_info') or []
    assert len(fp1) == 1 and fp1[0]['component_ref'] == 'U3'

    # Case 2: pre-existing terrain-only partial WITHOUT is_multipoint pre-set,
    # stale tap_pads_connected=3, and contradictory routed membership
    prev_terrain = {
        'net_id': 1, 'net_name': '/MP', 'new_segments': [], 'new_vias': [],
        'rescue_terrain': True,
        'tap_pads_total': 3, 'tap_pads_connected': 3,
        'failed_pads_info': [{'component_ref': 'U2'}, {'component_ref': 'U3'}],
    }
    out2, st2 = _run_case(prev_terrain, init_remaining=[], init_routed=[1, 2])
    assert out2['unrecovered'] == ['/MP']
    assert 1 in st2.remaining_net_ids and 1 not in st2.routed_net_ids
    r2 = st2.routed_results[1]
    assert r2.get('is_multipoint') is True, "3-pad terrain partial must receive is_multipoint=True"
    assert not r2.get('rescue_terrain'), "real progress 3->2 must clear rescue_terrain"
    assert r2.get('tap_pads_connected') == 2, \
        f"tap_pads_connected must be recomputed from partition (2), not overcounted: {r2.get('tap_pads_connected')}"
    fp2 = r2.get('failed_pads_info') or []
    assert len(fp2) == 1 and fp2[0]['component_ref'] == 'U3'


def test_exception_during_trial_restores_pcb_data_verbatim():
    import net_rescue
    import single_ended_routing as ser
    import obstacle_cache
    from grid_router import GridObstacleMap
    from obstacle_cache import precompute_net_obstacles, add_net_obstacles_from_cache

    class _BoomError(Exception):
        pass

    # Case A: exception mid-trial in rescue_with_blocker_rip preserves list identity & contents
    bi = _mk_board((0.0, 0.0, 20.0, 20.0))
    p1a, p1b = _mk_pad('U1', '1', 5.0, 5.0, 1), _mk_pad('U2', '1', 15.0, 5.0, 1)
    p2a, p2b = _mk_pad('R1', '1', 5.0, 3.0, 2), _mk_pad('R2', '1', 5.0, 7.0, 2)
    s2 = Segment(5.0, 3.0, 5.0, 7.0, 0.2, 'F.Cu', 2)
    pcb = PCBData(
        board_info=bi, nets={1: Net(1, '/S'), 2: Net(2, '/B')},
        footprints={}, vias=[], segments=[s2],
        pads_by_net={1: [p1a, p1b], 2: [p2a, p2b]},
    )
    segs_alias = pcb.segments
    vias_alias = pcb.vias
    cfg = GridRouteConfig(track_width=0.2, clearance=0.15, grid_step=0.1, layers=['F.Cu', 'B.Cu'])
    res2 = {'net_id': 2, 'new_segments': [s2], 'new_vias': []}
    state = SimpleNamespace(
        pcb_data=pcb, config=cfg, routed_results={2: res2}, results=[res2],
        remaining_net_ids=[1], routed_net_ids=[2], diff_pair_by_net_id={},
    )
    orig_rcn = net_rescue._rescue_connect_net

    def _boom(*a, **k):
        raise _BoomError("simulated trial boom")

    def _boom_rebind(board, *a, **k):
        from pcb_modification import remove_route_from_pcb_data
        stub = Segment(1.0, 1.0, 2.0, 1.0, 0.2, 'F.Cu', 1)
        board.segments.append(stub)
        board._unblock_via_sizes = {(10, 10): (0.25, 0.15)}
        remove_route_from_pcb_data(board, {'new_segments': [stub], 'new_vias': []})
        raise _BoomError("simulated trial boom")

    pcb._unblock_via_sizes = {(5, 5): (0.45, 0.2)}
    net_rescue._rescue_connect_net = _boom_rebind
    caught = False
    try:
        net_rescue.rescue_with_blocker_rip(state, [('/S', 1)])
    except _BoomError:
        caught = True
    finally:
        net_rescue._rescue_connect_net = orig_rcn
    assert caught
    assert pcb.segments is segs_alias and pcb.vias is vias_alias, \
        "rollback must restore pcb_data list references even after remove_route_from_pcb_data"
    assert pcb.segments == [s2] and pcb.vias == []
    assert pcb._unblock_via_sizes == {(5, 5): (0.45, 0.2)}, \
        "rollback must restore _unblock_via_sizes"

    # Case A2: batch-level rollback inside _atomic_refresh_obstacles when
    # add_blocked_vias_batch raises AFTER add_blocked_cells_batch succeeded
    class _FailingViaObs:
        def __init__(self):
            self.cells = {}
            self.vias = {}
            self.fail_add_via = False
        def add_blocked_cells_batch(self, arr):
            for r in arr.tolist():
                k = tuple(r)
                self.cells[k] = self.cells.get(k, 0) + 1
        def remove_blocked_cells_batch(self, arr):
            for r in arr.tolist():
                k = tuple(r)
                self.cells[k] = self.cells.get(k, 0) - 1
                if self.cells[k] == 0:
                    del self.cells[k]
        def add_blocked_vias_batch(self, arr):
            if self.fail_add_via:
                self.fail_add_via = False
                raise _BoomError("via batch boom")
            for r in arr.tolist():
                k = tuple(r)
                self.vias[k] = self.vias.get(k, 0) + 1
        def remove_blocked_vias_batch(self, arr):
            for r in arr.tolist():
                k = tuple(r)
                self.vias[k] = self.vias.get(k, 0) - 1
                if self.vias[k] == 0:
                    del self.vias[k]
        def add_blocked_cell_spans_batch(self, arr): pass
        def remove_blocked_cell_spans_batch(self, arr): pass
        def add_blocked_via_spans_batch(self, arr): pass
        def remove_blocked_via_spans_batch(self, arr): pass
        def add_blocked_vias_small_batch(self, arr): pass
        def remove_blocked_vias_small_batch(self, arr): pass
        def add_blocked_vias_rung_batch(self, r, arr): pass
        def remove_blocked_vias_rung_batch(self, r, arr): pass

    fake_obs = _FailingViaObs()
    orig_e2 = precompute_net_obstacles(pcb, 2, cfg)
    obstacle_cache.add_net_obstacles_from_cache(fake_obs, orig_e2)
    snap_cells = dict(fake_obs.cells)
    snap_vias_map = dict(fake_obs.vias)
    fake_cache = {2: orig_e2}
    # Add a via to net 2 so new entry has non-empty blocked_vias
    tmp_v = Via(5.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 2)
    pcb.vias.append(tmp_v)
    fake_obs.fail_add_via = True
    caught_a2 = False
    try:
        net_rescue._atomic_refresh_obstacles(fake_obs, fake_cache, pcb, cfg, [2])
    except _BoomError:
        caught_a2 = True
    finally:
        pcb.vias.pop()
    assert caught_a2
    assert fake_obs.cells == snap_cells and fake_obs.vias == snap_vias_map, \
        "batch-level failure in _atomic_refresh_obstacles leaked cells/vias!"
    assert fake_cache[2] is orig_e2

    # Case B: exception during commit obstacle refresh in rescue_with_blocker_rip
    # must leave board, routed_results, results, and caches untouched!
    w_br = GridObstacleMap(2)
    c_br = {2: precompute_net_obstacles(pcb, 2, cfg)}
    add_net_obstacles_from_cache(w_br, c_br[2])
    state.working_obstacles = w_br
    state.net_obstacles_cache = c_br
    state.track_proximity_cache = {2: 'orig_prox_2'}
    state.layer_map = {'F.Cu': 0, 'B.Cu': 1}

    def _ok_rescue(pcb_d, nid, cfg_in, nc, **kw):
        if nid == 1:
            ns = Segment(5.0, 5.0, 15.0, 5.0, 0.2, 'F.Cu', 1)
            pcb_d.segments.append(ns)
            return ([{'net_id': 1, 'new_segments': [ns], 'new_vias': []}], [cfg_in], 1)
        ns2 = Segment(5.0, 3.0, 5.0, 7.0, 0.2, 'B.Cu', 2)
        v2a = Via(5.0, 3.0, 0.4, 0.2, ['F.Cu', 'B.Cu'], 2)
        v2b = Via(5.0, 7.0, 0.4, 0.2, ['F.Cu', 'B.Cu'], 2)
        pcb_d.segments.append(ns2)
        pcb_d.vias.extend([v2a, v2b])
        return ([{'net_id': 2, 'new_segments': [ns2], 'new_vias': [v2a, v2b]}], [cfg_in], 1)

    orig_precomp = obstacle_cache.precompute_net_obstacles
    net_rescue._rescue_connect_net = _ok_rescue
    obstacle_cache.precompute_net_obstacles = _boom
    caught_b = False
    try:
        net_rescue.rescue_with_blocker_rip(state, [('/S', 1)])
    except _BoomError:
        caught_b = True
    finally:
        net_rescue._rescue_connect_net = orig_rcn
        obstacle_cache.precompute_net_obstacles = orig_precomp
    assert caught_b
    assert pcb.segments == [s2] and pcb.vias == []
    assert 1 not in state.routed_results and state.routed_results[2]['new_segments'] == [s2]
    assert state.results == [res2] and state.remaining_net_ids == [1]
    assert state.track_proximity_cache == {2: 'orig_prox_2'}

    # Case C: exception during commit refresh in polish_high_via_nets rolls back
    # board, routed_results, obstacle cache, AND proximity cache verbatim!
    s_a = Segment(2.0, 5.0, 4.0, 5.0, 0.2, 'F.Cu', 1)
    s_b = Segment(4.0, 5.0, 6.0, 5.0, 0.2, 'B.Cu', 1)
    s_c = Segment(6.0, 5.0, 8.0, 5.0, 0.2, 'F.Cu', 1)
    v_a = Via(4.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    v_b = Via(6.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    p_x, p_y = _mk_pad('R1', '1', 2.0, 5.0, 1), _mk_pad('R2', '1', 8.0, 5.0, 1)
    pcb2 = PCBData(
        board_info=bi, nets={1: Net(1, '/N1')}, footprints={},
        vias=[v_a, v_b], segments=[s_a, s_b, s_c], pads_by_net={1: [p_x, p_y]},
    )
    segs2_alias = pcb2.segments
    working = GridObstacleMap(2)
    orig_obs1 = precompute_net_obstacles(pcb2, 1, cfg)
    cache = {1: orig_obs1}
    add_net_obstacles_from_cache(working, orig_obs1)
    res1 = {'net_id': 1, 'new_segments': [s_a, s_b, s_c], 'new_vias': [v_a, v_b]}
    state2 = SimpleNamespace(
        pcb_data=pcb2, config=cfg, routed_results={1: res1}, results=[res1],
        working_obstacles=working, net_obstacles_cache=cache,
        all_unrouted_net_ids=set(), routed_net_ids=[1], remaining_net_ids=[],
        track_proximity_cache={1: 'orig_prox_1'}, layer_map={'F.Cu': 0, 'B.Cu': 1},
        diff_pair_by_net_id={},
    )
    orig_route = ser.route_net_with_obstacles
    ser.route_net_with_obstacles = lambda pcb_d, nid, ct, obs, **kw: {
        'net_id': nid, 'new_segments': [Segment(2.0, 5.0, 8.0, 5.0, 0.2, 'F.Cu', nid)], 'new_vias': []
    }
    obstacle_cache.precompute_net_obstacles = _boom
    caught_c = False
    try:
        net_rescue.polish_high_via_nets(state2, [('/N1', 1)])
    except _BoomError:
        caught_c = True
    finally:
        ser.route_net_with_obstacles = orig_route
        obstacle_cache.precompute_net_obstacles = orig_precomp
    assert caught_c
    assert pcb2.segments is segs2_alias
    assert pcb2.segments == [s_a, s_b, s_c] and pcb2.vias == [v_a, v_b]
    assert res1['new_segments'] == [s_a, s_b, s_c] and res1['new_vias'] == [v_a, v_b]
    assert cache[1] is orig_obs1 and state2.track_proximity_cache[1] == 'orig_prox_1'

    # Case D: exception mid-trial in multipoint branch polish (>4 pads) restores verbatim!
    mp_pads = [
        _mk_pad('U1', '1', 2.0, 5.0, 1),
        _mk_pad('U2', '1', 4.0, 5.0, 1),
        _mk_pad('U3', '1', 6.0, 5.0, 1),
        _mk_pad('U4', '1', 12.0, 5.0, 1),
        _mk_pad('U5', '1', 14.0, 5.0, 1),
    ]
    ms1 = Segment(2.0, 5.0, 6.0, 5.0, 0.2, 'F.Cu', 1)
    ms2 = Segment(6.0, 5.0, 8.0, 5.0, 0.2, 'F.Cu', 1)
    ms_dip = Segment(8.0, 5.0, 10.0, 5.0, 0.2, 'B.Cu', 1)
    ms3 = Segment(10.0, 5.0, 14.0, 5.0, 0.2, 'F.Cu', 1)
    mv1 = Via(8.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    mv2 = Via(10.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    pcb3 = PCBData(
        board_info=bi, nets={1: Net(1, '/MP5')}, footprints={},
        vias=[mv1, mv2], segments=[ms1, ms2, ms_dip, ms3], pads_by_net={1: mp_pads},
    )
    segs3_alias = pcb3.segments
    w3 = GridObstacleMap(2)
    c3 = {1: precompute_net_obstacles(pcb3, 1, cfg)}
    add_net_obstacles_from_cache(w3, c3[1])
    res3 = {'net_id': 1, 'new_segments': [ms1, ms2, ms_dip, ms3], 'new_vias': [mv1, mv2]}
    st3 = SimpleNamespace(
        pcb_data=pcb3, config=cfg, routed_results={1: res3}, results=[res3],
        working_obstacles=w3, net_obstacles_cache=c3,
        all_unrouted_net_ids=set(), routed_net_ids=[1], remaining_net_ids=[],
        track_proximity_cache={}, layer_map={'F.Cu': 0, 'B.Cu': 1},
        diff_pair_by_net_id={},
    )
    ser.route_net_with_obstacles = _boom
    caught_d = False
    try:
        net_rescue.polish_high_via_nets(st3, [('/MP5', 1)])
    except _BoomError:
        caught_d = True
    finally:
        ser.route_net_with_obstacles = orig_route
    assert caught_d
    assert pcb3.segments is segs3_alias
    assert pcb3.segments == [ms1, ms2, ms_dip, ms3] and pcb3.vias == [mv1, mv2]


def test_polish_refreshes_track_proximity_cache_on_commit():
    import numpy as np
    import net_rescue
    import single_ended_routing as ser
    from grid_router import GridObstacleMap
    from obstacle_cache import precompute_net_obstacles, add_net_obstacles_from_cache
    from obstacle_costs import compute_track_proximity_for_net

    bi = _mk_board((0.0, 0.0, 20.0, 20.0))
    p_x, p_y = _mk_pad('R1', '1', 2.0, 5.0, 1), _mk_pad('R2', '1', 8.0, 5.0, 1)
    s_a = Segment(2.0, 5.0, 4.0, 5.0, 0.2, 'F.Cu', 1)
    s_b = Segment(4.0, 5.0, 6.0, 5.0, 0.2, 'B.Cu', 1)
    s_c = Segment(6.0, 5.0, 8.0, 5.0, 0.2, 'F.Cu', 1)
    v_a = Via(4.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    v_b = Via(6.0, 5.0, 0.45, 0.2, ['F.Cu', 'B.Cu'], 1)
    pcb = PCBData(
        board_info=bi, nets={1: Net(1, '/N1')}, footprints={},
        vias=[v_a, v_b], segments=[s_a, s_b, s_c], pads_by_net={1: [p_x, p_y]},
    )
    # Nonzero proximity distance & cost so canonical rebuild produces real rows!
    cfg = GridRouteConfig(
        track_width=0.2, clearance=0.15, grid_step=0.1, layers=['F.Cu', 'B.Cu'],
        track_proximity_distance=0.8, track_proximity_cost=5.0,
    )
    layer_map = {'F.Cu': 0, 'B.Cu': 1}
    working = GridObstacleMap(2)
    cache = {1: precompute_net_obstacles(pcb, 1, cfg)}
    add_net_obstacles_from_cache(working, cache[1])
    res1 = {'net_id': 1, 'new_segments': [s_a, s_b, s_c], 'new_vias': [v_a, v_b]}
    old_prox = compute_track_proximity_for_net(pcb, 1, cfg, layer_map)
    assert old_prox.shape[0] > 0 and old_prox.shape[1] == 4
    state = SimpleNamespace(
        pcb_data=pcb, config=cfg, routed_results={1: res1}, results=[res1],
        working_obstacles=working, net_obstacles_cache=cache,
        all_unrouted_net_ids=set(), routed_net_ids=[1], remaining_net_ids=[],
        track_proximity_cache={1: old_prox},
        layer_map=layer_map, diff_pair_by_net_id={},
    )
    orig_route = ser.route_net_with_obstacles

    def _clean_fcu(pcb_d, nid, cfg_try, obs, **kw):
        return {'net_id': nid, 'new_segments': [Segment(2.0, 5.0, 8.0, 5.0, 0.2, 'F.Cu', nid)], 'new_vias': []}

    ser.route_net_with_obstacles = _clean_fcu
    try:
        out = net_rescue.polish_high_via_nets(state, [('/N1', 1)])
    finally:
        ser.route_net_with_obstacles = orig_route
    assert out and out['improved'] == 1
    expected_prox = compute_track_proximity_for_net(pcb, 1, cfg, layer_map)
    got_prox = state.track_proximity_cache[1]
    assert isinstance(got_prox, np.ndarray) and got_prox.dtype == np.int32
    assert got_prox.ndim == 2 and got_prox.shape[1] == 4 and got_prox.shape[0] > 0
    assert not np.array_equal(got_prox, old_prox), "proximity cache did not change after B.Cu->F.Cu polish"
    assert np.array_equal(got_prox, expected_prox), "proximity cache disagrees with canonical rebuild"

    # Also verify rescue_with_blocker_rip refreshes proximity for BOTH target and blocker!
    p1a, p1b = _mk_pad('U1', '1', 5.0, 5.0, 1), _mk_pad('U2', '1', 12.0, 5.0, 1)
    p2a, p2b = _mk_pad('R1', '1', 5.0, 3.0, 2), _mk_pad('R2', '1', 5.0, 7.0, 2)
    s2 = Segment(5.0, 3.0, 5.0, 7.0, 0.2, 'F.Cu', 2)
    pcb_br = PCBData(
        board_info=bi, nets={1: Net(1, '/S'), 2: Net(2, '/B')},
        footprints={}, vias=[], segments=[s2],
        pads_by_net={1: [p1a, p1b], 2: [p2a, p2b]},
    )
    old_p2 = compute_track_proximity_for_net(pcb_br, 2, cfg, layer_map)
    res2 = {'net_id': 2, 'new_segments': [s2], 'new_vias': []}
    st_br = SimpleNamespace(
        pcb_data=pcb_br, config=cfg, routed_results={2: res2}, results=[res2],
        remaining_net_ids=[1], routed_net_ids=[2], diff_pair_by_net_id={},
        track_proximity_cache={2: old_p2}, layer_map=layer_map,
    )
    orig_rcn = net_rescue._rescue_connect_net

    def _fake_br(pcb_d, nid, cfg_in, nc, **kw):
        if nid == 1:
            ns = Segment(5.0, 5.0, 12.0, 5.0, 0.2, 'F.Cu', 1)
            pcb_d.segments.append(ns)
            return ([{'net_id': 1, 'new_segments': [ns], 'new_vias': []}], [cfg_in], 1)
        ns2 = Segment(5.0, 3.0, 5.0, 7.0, 0.2, 'B.Cu', 2)
        v2a = Via(5.0, 3.0, 0.4, 0.2, ['F.Cu', 'B.Cu'], 2)
        v2b = Via(5.0, 7.0, 0.4, 0.2, ['F.Cu', 'B.Cu'], 2)
        pcb_d.segments.append(ns2)
        pcb_d.vias.extend([v2a, v2b])
        return ([{'net_id': 2, 'new_segments': [ns2], 'new_vias': [v2a, v2b]}], [cfg_in], 1)

    net_rescue._rescue_connect_net = _fake_br
    try:
        out_br = net_rescue.rescue_with_blocker_rip(st_br, [('/S', 1)])
    finally:
        net_rescue._rescue_connect_net = orig_rcn
    assert out_br['recovered'] == ['/S']
    for nid in (1, 2):
        exp = compute_track_proximity_for_net(pcb_br, nid, cfg, layer_map)
        got = st_br.track_proximity_cache[nid]
        assert isinstance(got, np.ndarray) and got.dtype == np.int32 and got.shape[0] > 0
        assert np.array_equal(got, exp), f"blocker-rip proximity cache mismatch for net {nid}"


def main():
    tests = [
        test_restore_detects_hole_to_hole_violation,
        test_partial_leg_restore_refreshes_obstacle_map_and_clears_avoidance,
        test_blocker_rip_drc_ok_catches_wide_pad_and_equal_base_class,
        test_rescue_rungs_honors_caller_iteration_cap,
        test_static_pad_escape_bound_handles_elongated_pad_and_gap_scope,
        test_polish_high_via_nets_default_max_pads_supports_multipoint,
        test_plane_tap_site_legal_rejects_unclamped_edge_and_moved_collision,
        test_cutout_fingerprint_distinguishes_changed_vertex,
        test_plane_via_map_diagonal_offgrid_and_cache_parity,
        test_plane_maps_block_filled_foreign_copper_and_respect_blind_via_span,
        test_multi_layer_planner_no_free_smd_layer_jump_and_ripup_uses_new_occ,
        test_assert_balanced_sexpr_accuracy_and_speed,
        test_obstacle_cache_small_pass_matches_full_pass_vias,
        test_polish_preserves_forbidden_layers_and_fcu_guard,
        test_blocker_rip_protects_state_diff_pairs_and_auto_length_matched,
        test_partial_blocker_rip_preserves_failed_pads_and_remaining_net_ids,
        test_exception_during_trial_restores_pcb_data_verbatim,
        test_polish_refreshes_track_proximity_cache_on_commit,
    ]
    for fn in tests:
        fn()
        print(f"  PASS: {fn.__name__}")
    print(f"ALL {len(tests)} PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())

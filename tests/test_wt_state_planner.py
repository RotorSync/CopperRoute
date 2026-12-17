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
    ]
    for fn in tests:
        fn()
        print(f"  PASS: {fn.__name__}")
    print(f"ALL {len(tests)} PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())

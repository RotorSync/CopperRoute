"""Wave 56 unit & regression tests: custom polygon pad LRU cache, deferred
cell_sink/via_sink batching, _RungPassStampProxy track skip, and incremental
rescue template Codex safety guards (#2, #5, #8, #9, #10)."""
import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (os.path.join(ROOT, "py_router"), os.path.join(ROOT, "rust_router")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via
from routing_config import GridRouteConfig, GridCoord
from grid_router import GridObstacleMap
import obstacle_map as om
import net_rescue as nr


def _make_board(segs=None, vias=None, pads_by_net=None):
    bi = BoardInfo(
        layers=["F.Cu", "B.Cu"],
        board_bounds=(0.0, 0.0, 30.0, 30.0),
        copper_layers=["F.Cu", "B.Cu"],
    )
    return PCBData(
        board_info=bi,
        nets={0: Net(0, ""), 1: Net(1, "N1"), 2: Net(2, "N2")},
        footprints={},
        vias=list(vias or []),
        segments=list(segs or []),
        pads_by_net=dict(pads_by_net or {}),
    )


def _make_win(pcb, wbb, skip_rect=True):
    wb = copy.copy(pcb)
    bi = copy.copy(pcb.board_info)
    bi.board_bounds = wbb
    wb.board_info = bi
    wb._skip_rect_edge_band = skip_rect
    wb._skip_single_net_template = True
    return wb


def test_poly_pad_cells_cached_parity_readonly_and_sinks():
    coord = GridCoord(0.1)
    poly = [(7.2, 4.4), (8.8, 4.4), (8.8, 5.0), (8.0, 5.0), (8.0, 5.6), (7.2, 5.6)]
    # Track pass cache vs direct polygon_pad_track_mask
    res_t = om._poly_pad_cells_cached(poly, coord, 0.225, 0.05)
    assert res_t is not None
    gxs, gys, pts = res_t
    assert not gxs.flags.writeable and not gys.flags.writeable and not pts.flags.writeable
    gx_lo, gy_lo, nx, mask = om.polygon_pad_track_mask(poly, coord, 0.225, 0.05)
    ref_x, ref_y = om._box_masked_cells(gx_lo, gy_lo, nx, mask)
    assert np.array_equal(gxs, ref_x) and np.array_equal(gys, ref_y)
    # Cache hit returns identical cached tuple
    assert om._poly_pad_cells_cached(poly, coord, 0.225, 0.05) is res_t

    # Via pass cache vs direct _rasterize_polygon_box
    res_v = om._poly_pad_cells_cached(poly, coord, 0.375, None)
    assert res_v is not None
    assert res_v is not res_t
    assert not res_v[2].flags.writeable

    # Custom pad with cell_sink / via_sink matches direct stamping bit-for-bit
    pad = Pad(
        local_x=8.0, local_y=5.0, global_x=8.0, global_y=5.0, size_x=1.6, size_y=1.2,
        shape="custom", pad_type="smd", layers=["F.Cu"], net_id=2, net_name="N2",
        component_ref="U1", pad_number="2", polygons=[poly],
    )
    cfg = GridRouteConfig(
        grid_step=0.1, track_width=0.15, clearance=0.15,
        via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
    )
    lmap = om.build_layer_map(cfg.layers)
    obs_direct = GridObstacleMap(2)
    om._add_pad_obstacle(obs_direct, pad, coord, lmap, cfg, 0.0)

    obs_sink = GridObstacleMap(2)
    cs, vs = {}, []
    # Mix a span array into cs alongside custom pad points to test mixed _flush_cell_sink
    om._add_pad_obstacle(obs_sink, pad, coord, lmap, cfg, 0.0, cell_sink=cs, via_sink=vs)
    assert 0 in cs and len(cs[0]) > 0 and len(vs) > 0
    om._flush_cell_sink(obs_sink, cs)
    om._flush_via_sink(obs_sink, vs)

    for gx in range(65, 95):
        for gy in range(38, 62):
            assert obs_direct.is_blocked(gx, gy, 0) == obs_sink.is_blocked(gx, gy, 0)
            assert obs_direct.is_via_blocked(gx, gy) == obs_sink.is_via_blocked(gx, gy)

    # _RungPassStampProxy skips track cells when blocked_cells is None
    sub = GridObstacleMap(2)
    proxy = om._RungPassStampProxy(sub)
    cs_r, vs_r = {}, []
    om._add_pad_obstacle(proxy, pad, coord, lmap, cfg, 0.0, cell_sink=cs_r, via_sink=vs_r)
    assert not cs_r and len(vs_r) > 0


def test_codex_guard_rect_edge_band_and_custom_hole_rules():
    s1 = Segment(10.0, 10.0, 15.0, 10.0, 0.2, "F.Cu", 2)
    pcb = _make_board(segs=[s1])
    cfg = GridRouteConfig(
        grid_step=0.1, track_width=0.15, clearance=0.15,
        via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
    )
    # Codex #5: rectangular window without _skip_rect_edge_band must fall back (return None)
    wb_rect = _make_win(pcb, (5.0, 5.0, 20.0, 20.0), skip_rect=False)
    assert om.build_incremental_rescue_window_map(pcb, wb_rect, cfg, 1) is None

    # Interior window with _skip_rect_edge_band=True succeeds
    wb_int = _make_win(pcb, (5.0, 5.0, 20.0, 20.0), skip_rect=True)
    assert om.build_incremental_rescue_window_map(pcb, wb_int, cfg, 1) is not None

    # Codex #8: custom hole_clearance rules must fall back (return None)
    class _FakeRules:
        def has_custom_hole_clearance_rules(self):
            return True

    cfg_rules = copy.copy(cfg)
    cfg_rules.rules = _FakeRules()
    assert om.build_incremental_rescue_window_map(pcb, wb_int, cfg_rules, 1) is None


def test_codex_guard_savepoint_rollback_mutated_removed_and_dup_id():
    sA = Segment(14.0, 10.0, 16.0, 10.0, 0.2, "F.Cu", 2)
    sB = Segment(14.0, 14.0, 16.0, 14.0, 0.2, "F.Cu", 2)
    pcb = _make_board(segs=[sA, sB])
    cfg = GridRouteConfig(
        grid_step=0.1, track_width=0.15, clearance=0.15,
        via_size=0.45, via_drill=0.25, layers=["F.Cu", "B.Cu"],
    )
    coord = GridCoord(cfg.grid_step)
    wbb = (10.0, 8.0, 20.0, 18.0)

    # Codex #2: _copper_savepoint must isolate _inc_rescue_templates across rollback
    wb = _make_win(pcb, wbb, skip_rect=True)
    assert om.build_incremental_rescue_window_map(pcb, wb, cfg, 1) is not None
    with nr._copper_savepoint(pcb):
        nr._lift_trial_copper(pcb, {id(sA)})
        m1 = om.build_incremental_rescue_window_map(pcb, _make_win(pcb, wbb, True), cfg, 1)
        assert m1 is not None
        gxA, gyA = coord.to_grid(15.0, 10.0)
        assert not m1.is_blocked(gxA, gyA, 0)
    # Rolled back: Trial 2 lifts sB instead (same epoch & len) -> sA MUST remain blocked!
    with nr._copper_savepoint(pcb):
        nr._lift_trial_copper(pcb, {id(sB)})
        m2 = om.build_incremental_rescue_window_map(pcb, _make_win(pcb, wbb, True), cfg, 1)
        assert m2 is not None
        gxA, gyA = coord.to_grid(15.0, 10.0)
        gxB, gyB = coord.to_grid(15.0, 14.0)
        assert m2.is_blocked(gxA, gyA, 0)
        assert not m2.is_blocked(gxB, gyB, 0)

    # Codex #9: removing sA and mutating its retained coords onto sB must invalidate & rebuild
    pcb9 = _make_board(segs=[Segment(14.0, 10.0, 16.0, 10.0, 0.2, "F.Cu", 2),
                             Segment(14.0, 14.0, 16.0, 14.0, 0.2, "F.Cu", 2)])
    s0 = pcb9.segments[0]
    assert om.build_incremental_rescue_window_map(pcb9, _make_win(pcb9, wbb, True), cfg, 1) is not None
    pcb9.segments.pop(0)
    s0.start_y = 14.0
    s0.end_y = 14.0
    pcb9._copper_epoch = 1
    m9 = om.build_incremental_rescue_window_map(pcb9, _make_win(pcb9, wbb, True), cfg, 1)
    assert m9 is not None
    assert not m9.is_blocked(*coord.to_grid(15.0, 10.0), 0)
    assert m9.is_blocked(*coord.to_grid(15.0, 14.0), 0)

    # Codex #10: duplicate object identity in pcb.segments must reject incremental template
    dup = Segment(14.0, 10.0, 16.0, 10.0, 0.2, "F.Cu", 2)
    pcb10 = _make_board(segs=[dup, dup])
    assert om.build_incremental_rescue_window_map(pcb10, _make_win(pcb10, wbb, True), cfg, 1) is None


if __name__ == "__main__":
    test_poly_pad_cells_cached_parity_readonly_and_sinks()
    test_codex_guard_rect_edge_band_and_custom_hole_rules()
    test_codex_guard_savepoint_rollback_mutated_removed_and_dup_id()
    print("ALL WAVE 56 GUARD & CACHE TESTS PASSED")

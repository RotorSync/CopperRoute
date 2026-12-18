#!/usr/bin/env python3
"""Wave 4B (wt4/pro-si) regression & contract tests.

Covers:
  1. Mounting-hole screw-head keepouts (net-aware, own-pad carve-out, opt-out,
     via-rung isolation, board_info.keepouts registration, _exact_seg_clear_pro).
  2. Reference-plane split & dynamic-slot avoidance field + uniform layer-cost
     preservation.
  3. Post-route GND return-via stitcher (poured plane, on-track, tie-stub,
     floating-via refusal, mounting-hole/keepout/netclass clearance gates,
     idempotency, keep_input_copper, opt-out).
  4. Phase 3 wide-power-trunk ordering & fab_tiers strict board-floor mode +
     explicit .kicad_pro relaxation tracking.
  5. Hybrid blocker selection (cost/near-target depth-1 -> mincut depth>=2) &
     Track 4A feature-detected hooks (route_bidirectional, set_lane_path).
"""
import os
import sys
from types import SimpleNamespace
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "py_router"))
sys.path.insert(0, os.path.join(REPO, "rust_router"))

import numpy as np
import grid_router
from kicad_parser import BoardInfo, Footprint, Net, PCBData, Pad, Segment, Via, Zone
from routing_config import GridCoord, GridRouteConfig


def _make_board(layers=("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 40.0, 40.0)):
    binfo = BoardInfo(
        layers={i: l for i, l in enumerate(layers)},
        board_bounds=bounds,
        copper_layers=list(layers),
        board_outline=[
            (bounds[0], bounds[1]),
            (bounds[2], bounds[1]),
            (bounds[2], bounds[3]),
            (bounds[0], bounds[3]),
        ],
    )
    return PCBData(
        segments=[],
        vias=[],
        board_info=binfo,
        nets={0: Net(0, "")},
        pads_by_net={},
        footprints={},
        zones=[],
    )


def _add_net(pcb, nid, name):
    pcb.nets[nid] = Net(nid, name)
    pcb.pads_by_net.setdefault(nid, [])


def _add_pad(pcb, ref, pad_num, nid, x, y, sx=1.0, sy=1.0, drill=0.0,
             layers=("F.Cu",), pad_type="smd"):
    net_name = pcb.nets[nid].name if nid in pcb.nets else ""
    p = Pad(
        component_ref=ref,
        pad_number=str(pad_num),
        global_x=x,
        global_y=y,
        local_x=0.0,
        local_y=0.0,
        size_x=sx,
        size_y=sy,
        shape="circle" if drill > 0 else "rect",
        layers=list(layers),
        net_id=nid,
        net_name=net_name,
        drill=drill,
        pad_type=pad_type,
        hole_x=x if drill > 0 else None,
        hole_y=y if drill > 0 else None,
    )
    fp = pcb.footprints.get(ref)
    if fp is None:
        fp = Footprint(reference=ref, footprint_name="TestFP", x=x, y=y, rotation=0.0, layer="F.Cu", pads=[])
        pcb.footprints[ref] = fp
    fp.pads.append(p)
    pcb.pads_by_net.setdefault(nid, []).append(p)
    return p


def test_mounting_hole_keepouts_stamp_and_rungs():
    from si_enforce import (
        mounting_hole_keepout_stamp,
        register_mounting_hole_keepouts,
    )
    from single_ended_routing import _exact_seg_clear_pro

    pcb = _make_board()
    _add_net(pcb, 1, "GND")
    _add_net(pcb, 2, "SIG_A")
    # Un-netted M3 mounting hole H1 at (10, 10), drill 3.2 -> reach = 2.88 mm
    _add_pad(pcb, "H1", "1", 0, 10.0, 10.0, sx=3.2, sy=3.2, drill=3.2,
             layers=("*.Cu", "*.Mask"), pad_type="np_thru_hole")
    # GND-plated M3 mounting hole H2 at (30, 10), drill 3.2, net=GND (id=1)
    _add_pad(pcb, "H2", "1", 1, 30.0, 10.0, sx=5.5, sy=5.5, drill=3.2,
             layers=("*.Cu", "*.Mask"), pad_type="thru_hole")

    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"],
        grid_step=0.1,
        track_width=0.2,
        clearance=0.2,
        via_size=0.6,
        via_drill=0.3,
    )
    obs = grid_router.GridObstacleMap(2)
    coord = GridCoord(0.1)
    # Center of H1 at grid (100, 100); edge of ring at (125, 100) (2.5mm < 2.88mm)
    gx_h1, gy_h1 = coord.to_grid(12.5, 10.0)
    gx_h2, gy_h2 = coord.to_grid(32.5, 10.0)

    assert not obs.is_blocked(gx_h1, gy_h1, 0)
    assert not obs.is_via_blocked(gx_h1, gy_h1)

    # For SIG_A (net 2): BOTH H1 and H2 rings are blocked; unpopulated small rung stays empty!
    with mounting_hole_keepout_stamp(obs, pcb, 2, cfg):
        assert obs.is_blocked(gx_h1, gy_h1, 0), "H1 ring must block SIG_A"
        assert obs.is_blocked(gx_h2, gy_h2, 0), "H2 ring must block SIG_A"
        assert obs.is_via_blocked(gx_h1, gy_h1), "H1 ring must block SIG_A vias"
        # Unpopulated rung 1 must NOT be populated by mounting holes alone!
        if hasattr(obs, "rung_len"):
            assert obs.rung_len(1) == 0, "Unpopulated small rung must remain empty"

    # Symmetric refcount cleanup after exit
    assert not obs.is_blocked(gx_h1, gy_h1, 0), "H1 cells must unstamp cleanly"
    assert not obs.is_via_blocked(gx_h1, gy_h1), "H1 vias must unstamp cleanly"

    # For GND (net 1): H2 belongs to GND so H2 is NOT blocked, while H1 IS blocked!
    with mounting_hole_keepout_stamp(obs, pcb, 1, cfg):
        assert obs.is_blocked(gx_h1, gy_h1, 0), "H1 must still block GND"
        assert not obs.is_blocked(gx_h2, gy_h2, 0), "H2 belongs to GND and must NOT block GND"

    # Env opt-out disables stamping
    with mock.patch.dict(os.environ, {"KICAD_MOUNTING_HOLE_KEEPOUTS": "0"}):
        with mounting_hole_keepout_stamp(obs, pcb, 2, cfg):
            assert not obs.is_blocked(gx_h1, gy_h1, 0), "opt-out must skip stamping"

    # _exact_seg_clear_pro rejects a segment entering H1's ring for SIG_A, allows GND in H2
    assert not _exact_seg_clear_pro(pcb, 2, 5.0, 12.2, 15.0, 12.2, "F.Cu", 0.2, cfg)
    assert _exact_seg_clear_pro(pcb, 2, 5.0, 14.0, 15.0, 14.0, "F.Cu", 0.2, cfg)

    # register_mounting_hole_keepouts installs ONLY un-netted H1 (not GND-netted H2)
    n_reg = register_mounting_hole_keepouts(pcb, cfg)
    assert n_reg == 1, f"expected 1 un-netted hole registered, got {n_reg}"
    # Idempotent re-call
    n_reg2 = register_mounting_hole_keepouts(pcb, cfg)
    assert n_reg2 == 1 and len(pcb.board_info.keepouts) == 1
    print("PASS test_mounting_hole_keepouts_stamp_and_rungs")


def test_reference_plane_void_and_slot_avoidance():
    from si_enforce import compute_reference_plane_field, effective_ref_plane_layer_costs

    pcb = _make_board(bounds=(0.0, 0.0, 30.0, 30.0))
    _add_net(pcb, 1, "GND")
    _add_net(pcb, 2, "CLK_OUT")
    _add_net(pcb, 3, "SIG_B")
    _add_pad(pcb, "U1", "1", 1, 2.0, 2.0, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb, "U1", "2", 2, 3.0, 15.0, layers=("F.Cu",))
    _add_pad(pcb, "U2", "1", 2, 27.0, 15.0, layers=("F.Cu",))

    # GND pour on B.Cu covering ONLY left half (0..12) and right half (18..30) -> split void at x in (12, 18)
    pcb.zones.append(Zone(
        net_id=1, net_name="GND", layer="B.Cu",
        polygon=[(0.0, 0.0), (12.0, 0.0), (12.0, 30.0), (0.0, 30.0)],
        clearance=0.25,
    ))
    pcb.zones.append(Zone(
        net_id=1, net_name="GND", layer="B.Cu",
        polygon=[(18.0, 0.0), (30.0, 0.0), (30.0, 30.0), (18.0, 30.0)],
        clearance=0.25,
    ))
    # Also add a dynamic B.Cu non-GND track slicing a slot at y=8
    pcb.segments.append(Segment(
        start_x=4.0, start_y=8.0, end_x=10.0, end_y=8.0,
        width=0.25, layer="B.Cu", net_id=3,
    ))

    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], grid_step=0.2, track_width=0.2, clearance=0.2)
    arr = compute_reference_plane_field(pcb, cfg, 2)
    assert len(arr) > 0, "Expected non-empty reference plane avoidance field"
    # Check F.Cu (layer 0) has penalty in the static split (x=15, y=15 -> gx=75, gy=75)
    fcu_cells = {(int(r[1]), int(r[2])) for r in arr if int(r[0]) == 0}
    assert (75, 75) in fcu_cells, "Static split void at (15, 15) must be penalized on F.Cu"
    # Check F.Cu has penalty over dynamic B.Cu slot at (7, 8 -> gx=35, gy=40)
    assert (35, 40) in fcu_cells, "Dynamic B.Cu slot at (7, 8) must be penalized on F.Cu"
    # Own pad at (3, 15 -> gx=15, gy=75) must be exempt
    assert (15, 75) not in fcu_cells, "Own-pad cells must stay exempt"

    # Opt-out returns empty
    with mock.patch.dict(os.environ, {"KICAD_REF_PLANE_AVOID": "0"}):
        assert len(compute_reference_plane_field(pcb, cfg, 2)) == 0

    # Uniform layer costs elevate B.Cu for non-GND net, NOT for GND, NOT when caller set explicit costs
    lc_sig = effective_ref_plane_layer_costs(pcb, cfg, 2)
    lc_gnd = effective_ref_plane_layer_costs(pcb, cfg, 1)
    assert lc_sig[1] > lc_sig[0], f"Expected poured B.Cu cost > F.Cu for signal: {lc_sig}"
    assert lc_gnd[1] == lc_gnd[0], f"GND must not be penalized on its own pour: {lc_gnd}"
    cfg_explicit = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 2.0])
    assert effective_ref_plane_layer_costs(pcb, cfg_explicit, 2) == [1000, 2000]
    print("PASS test_reference_plane_void_and_slot_avoidance")


def test_return_via_stitcher_poured_track_and_safety():
    from return_via_stitcher import stitch_return_vias
    from return_vias import return_via_coverage

    # Case 1: Board with NO GND pour and NO GND copper -> must NOT drop floating via!
    pcb_empty = _make_board()
    _add_net(pcb_empty, 1, "GND")
    _add_net(pcb_empty, 2, "SIG_1")
    pcb_empty.vias.append(Via(x=15.0, y=15.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2, via_size=0.6, via_drill=0.3)
    rep0 = stitch_return_vias(pcb_empty, cfg, [])
    assert rep0["placed"] == 0, f"Must never place floating GND via without GND copper/pour, got {rep0}"

    # Case 2: Poured GND plane on B.Cu -> places DRC-safe return via within 2mm & idempotent
    pcb_pour = _make_board()
    _add_net(pcb_pour, 1, "GND")
    _add_net(pcb_pour, 2, "SIG_1")
    _add_pad(pcb_pour, "J1", "1", 1, 4.0, 4.0, sx=1.6, sy=1.6, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb_pour.zones.append(Zone(
        net_id=1, net_name="GND", layer="B.Cu",
        polygon=[(1.0, 1.0), (39.0, 1.0), (39.0, 39.0), (1.0, 39.0)],
        clearance=0.25,
    ))
    pcb_pour.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    # Add mounting hole right next to signal via at (22.0, 20.0) so stitcher avoids its screw ring
    _add_pad(pcb_pour, "H1", "1", 0, 22.0, 20.0, sx=2.2, sy=2.2, drill=2.2,
             layers=("*.Cu", "*.Mask"), pad_type="np_thru_hole")

    results = []
    rep = stitch_return_vias(pcb_pour, cfg, results)
    assert rep["placed"] == 1, f"Expected 1 return via placed, got {rep}"
    assert rep["uncovered_before"] == 1 and rep["uncovered_after"] == 0
    assert len(results) == 1 and results[0]["return_via_stitch"] is True
    assert len(results[0]["new_vias"]) == 1
    v_new = results[0]["new_vias"][0]
    assert v_new.net_id == 1
    # Verify outside mounting hole screw ring (drill 2.2 -> reach = 1.98 mm, + via r 0.3 = 2.28 mm)
    import math
    assert math.hypot(v_new.x - 22.0, v_new.y - 20.0) >= 1.98 + 0.3, "Return via violated mounting hole ring!"
    # Verify coverage report sees 0 uncovered
    cov = return_via_coverage(pcb_pour, 2.0)
    assert cov["uncovered"] == 0

    # Idempotency: calling a second time places 0
    rep_again = stitch_return_vias(pcb_pour, cfg, results)
    assert rep_again["placed"] == 0

    # Case 3: Non-poured board with existing GND track near signal via -> additive on-track via
    pcb_trk = _make_board()
    _add_net(pcb_trk, 1, "GND")
    _add_net(pcb_trk, 2, "SIG_1")
    _add_pad(pcb_trk, "J1", "1", 1, 5.0, 21.2, sx=1.6, sy=1.6, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    gnd_seg = Segment(start_x=5.0, start_y=21.2, end_x=35.0, end_y=21.2, width=0.3, layer="B.Cu", net_id=1)
    pcb_trk.segments.append(gnd_seg)
    pcb_trk.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    res_trk = []
    rep_trk = stitch_return_vias(pcb_trk, cfg, res_trk, respect_keep_input_copper=True)
    assert rep_trk["placed"] == 1 and len(rep_trk["segments"]) == 0, f"Expected on-track via with 0 tie segs: {rep_trk}"
    assert gnd_seg in pcb_trk.segments, "keep_input_copper must never remove existing GND track"
    assert abs(rep_trk["vias"][0].y - 21.2) < 1e-3, "Via must sit on existing GND track"

    # Opt-out via env var
    pcb_opt = _make_board()
    _add_net(pcb_opt, 1, "GND")
    _add_net(pcb_opt, 2, "SIG_1")
    pcb_opt.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu",
                              polygon=[(1.0, 1.0), (39.0, 1.0), (39.0, 39.0), (1.0, 39.0)], clearance=0.25))
    pcb_opt.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    with mock.patch.dict(os.environ, {"KICAD_AUTO_RETURN_VIAS": "0"}):
        assert stitch_return_vias(pcb_opt, cfg, [])["placed"] == 0
    print("PASS test_return_via_stitcher_poured_track_and_safety")


def test_phase3_power_order_and_fab_floor_discipline():
    import fab_tiers
    from phase3_routing import _order_nets_by_boxed_in_risk

    # Phase 3 wide power trunk ordering
    pcb = _make_board()
    _add_net(pcb, 1, "SIG_A")
    _add_net(pcb, 2, "+5V")
    _add_net(pcb, 3, "SIG_B")
    _add_pad(pcb, "U1", "1", 1, 5.0, 5.0)
    _add_pad(pcb, "U1", "2", 1, 15.0, 5.0)
    _add_pad(pcb, "U1", "3", 2, 5.0, 15.0)
    _add_pad(pcb, "U1", "4", 2, 15.0, 15.0)
    _add_pad(pcb, "U1", "5", 3, 5.0, 25.0)
    _add_pad(pcb, "U1", "6", 3, 15.0, 25.0)

    pending = {
        1: {"multipoint_pad_info": [(None, None, None, 5.0, 5.0), (None, None, None, 15.0, 5.0)], "routed_pad_indices": {0}},
        2: {"multipoint_pad_info": [(None, None, None, 5.0, 15.0), (None, None, None, 15.0, 15.0)], "routed_pad_indices": {0}},
        3: {"multipoint_pad_info": [(None, None, None, 5.0, 25.0), (None, None, None, 15.0, 25.0)], "routed_pad_indices": {0}},
    }
    cfg = GridRouteConfig(track_width=0.20, power_net_widths={2: 0.70})
    ordered = _order_nets_by_boxed_in_risk(pending, pcb, config=cfg)
    assert ordered[0][0] == 2, f"Expected wide power net +5V first in Phase 3, got {[k for k, _ in ordered]}"
    with mock.patch.dict(os.environ, {"KICAD_PHASE3_POWER_FIRST": "0"}):
        ordered_off = _order_nets_by_boxed_in_risk(pending, pcb, config=cfg)
        assert ordered_off[0][0] == 1

    # fab_tiers strict board-floor mode + relaxation tracking
    prev_pol = fab_tiers.get_escalation_policy()
    prev_tier = fab_tiers.get_default_fab_tier()
    try:
        fab_tiers.set_default_fab_tier("auto")
        fab_tiers.set_escalation_policy("fab", board_floors={"track_width": 0.25, "clearance": 0.20, "via_diameter": 0.50})
        # Under 'fab' without strict mode, ladder can descend below board floor
        assert fab_tiers.fab_floor_min(4)["track_width"] < 0.25
        # Under KICAD_STRICT_BOARD_FLOOR=1, ladder MUST honor board floor even if policy=='fab'!
        with mock.patch.dict(os.environ, {"KICAD_STRICT_BOARD_FLOOR": "1"}):
            assert fab_tiers.strict_board_floor_active() is True
            assert fab_tiers.fab_floor_min(4)["track_width"] >= 0.25
            assert fab_tiers.fab_floor_min(4)["via_diameter"] >= 0.50
        # Relaxation tracking in note_narrowing + escalation_summary + escalation_report_line
        fab_tiers.reset_ledger()
        fab_tiers.note_narrowing(5, "track_width", 0.30, 0.15, "terminal neck", net_name="SIG_X")
        summ = fab_tiers.escalation_summary()
        assert summ["board_floor_relaxed"] is True
        assert len(summ["board_floor_relaxations"]) == 1
        assert summ["board_floor_relaxations"][0]["board_floor"] == 0.25
        assert summ["board_floor_relaxations"][0]["delivered"] == 0.15
        line = fab_tiers.escalation_report_line()
        assert "board-floor relaxation(s):" in line
        assert "0.15 < board floor 0.25 mm" in line
    finally:
        fab_tiers.set_strict_board_floor(False)
        fab_tiers.set_default_fab_tier(*prev_tier)
        fab_tiers.set_escalation_policy(*prev_pol)
    print("PASS test_phase3_power_order_and_fab_floor_discipline")


def test_hybrid_blocker_and_track4a_hooks():
    from blocking_analysis import BlockingInfo, select_hybrid_blockers
    from bus_corridor import apply_router_lane_or_attraction, compute_lane_terms
    from single_ended_routing import _probe_route_with_frontier_once

    # 1. Hybrid blocker selection: depth 1 uses fast ranking (no mincut), depth >= 2 uses mincut
    pcb = _make_board()
    _add_net(pcb, 1, "BIG_NET")
    _add_net(pcb, 2, "CHEAP_NET")
    for k in range(10):
        _add_pad(pcb, f"R{k}", "1", 1, float(k * 3), 5.0)
    _add_pad(pcb, "C1", "1", 2, 10.0, 10.0)
    _add_pad(pcb, "C2", "1", 2, 12.0, 10.0)
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"])
    b1 = BlockingInfo(net_id=1, net_name="BIG_NET", blocked_count=20, track_cells=20, via_cells=0, unique_cells=20, near_target_cells=0, near_source_cells=0, details="")
    b2 = BlockingInfo(net_id=2, net_name="CHEAP_NET", blocked_count=18, track_cells=18, via_cells=0, unique_cells=18, near_target_cells=0, near_source_cells=0, details="")

    with mock.patch("blocking_analysis.mincut_probe_order") as mc_mock:
        ord1, mode1 = select_hybrid_blockers([b1, b2], depth=1, pcb_data=pcb, config=cfg,
                                             working_obstacles=object(), net_id=3,
                                             net_obstacles_cache={1: object(), 2: object()},
                                             depth1_algo="cost")
        assert mode1 == "cost"
        assert mc_mock.call_count == 0, "Depth 1 must NOT invoke mincut_probe_order"
        assert ord1[0].net_id == 2, "Cost ranking should prefer cheaper victim at similar count"

        mc_mock.return_value = ([1], True)
        ord2, mode2 = select_hybrid_blockers([b1, b2], depth=2, pcb_data=pcb, config=cfg,
                                             working_obstacles=object(), net_id=3,
                                             net_obstacles_cache={1: object(), 2: object()},
                                             depth1_algo="cost")
        assert mode2 == "mincut"
        assert mc_mock.call_count == 1
        assert ord2[0].net_id == 1, "Depth 2 mincut cut must be placed first"

    # 2. Track 4A set_lane_path hook (present vs fallback)
    lane_path = [(10, 10, 0), (15, 10, 0), (20, 10, 0)]
    lf, lr, lp = compute_lane_terms(cfg, 2, lane_path)
    assert lf > 0 and lr >= 1 and len(lp) == 2 and lp[0] > 0

    class MockLaneRouter:
        def __init__(self):
            self.lane_calls = []
            self.attr_calls = []
        def set_lane_path(self, path, lane_free=None, lane_ramp=None, lane_prices=None):
            self.lane_calls.append((path, lane_free, lane_ramp, lane_prices))
        def set_attraction_path(self, path):
            self.attr_calls.append(path)

    r_lane = MockLaneRouter()
    used = apply_router_lane_or_attraction(r_lane, cfg, 2, lane_path)
    assert used == "lane" and len(r_lane.lane_calls) == 1 and len(r_lane.attr_calls) == 0
    assert r_lane.lane_calls[0][1] == lf and r_lane.lane_calls[0][3] == lp

    with mock.patch.dict(os.environ, {"KICAD_OFF_LANE_PRICING": "0"}):
        r_off = MockLaneRouter()
        used_off = apply_router_lane_or_attraction(r_off, cfg, 2, lane_path)
        assert used_off == "attraction" and len(r_off.attr_calls) == 1

    class MockLegacyRouter:
        def __init__(self):
            self.attr_calls = []
        def set_attraction_path(self, path):
            self.attr_calls.append(path)

    r_leg = MockLegacyRouter()
    assert apply_router_lane_or_attraction(r_leg, cfg, 2, lane_path) == "attraction"

    # 3. Track 4A route_bidirectional hook inside _probe_route_with_frontier_once
    class MockBidirRouter:
        has_attraction_path = False
        has_neck_zone = False
        def __init__(self, bidir_path):
            self.bidir_path = bidir_path
            self.fwd_calls = 0
            self.bidir_calls = 0
            self._exhausted = False
        def route_with_frontier(self, obstacles, src, tgt, max_iters, **kwargs):
            self.fwd_calls += 1
            # Both probes hit max_probe_iterations
            return None, max_iters, [(1, 1, 0)]
        def route_bidirectional(self, obstacles, src, tgt, max_iters, **kwargs):
            self.bidir_calls += 1
            if self.bidir_path is None:
                self._exhausted = True
                return None, 123, [(2, 2, 0)]
            return self.bidir_path, 456, []
        def last_search_exhausted(self):
            return self._exhausted

    obs = grid_router.GridObstacleMap(2)
    cfg_b = GridRouteConfig(layers=["F.Cu", "B.Cu"], max_probe_iterations=50, max_iterations=5000)
    with mock.patch.dict(os.environ, {"KICAD_PLANAR_FIRST": "0"}):
        rb_ok = MockBidirRouter([(10, 10, 0), (50, 10, 0)])
        path, iters, fb, bb, rev, fi, bi = _probe_route_with_frontier_once(
            rb_ok, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_b)
        assert path == [(10, 10, 0), (50, 10, 0)]
        assert rb_ok.bidir_calls == 1 and rb_ok.fwd_calls == 2
        assert rev is False

        rb_fail = MockBidirRouter(None)
        path2, iters2, fb2, bb2, rev2, fi2, bi2 = _probe_route_with_frontier_once(
            rb_fail, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_b)
        assert path2 is None and rb_fail.bidir_calls == 1 and rb_fail.fwd_calls == 2
    print("PASS test_hybrid_blocker_and_track4a_hooks")




def test_codex_round1_regressions():
    """Targeted regression tests covering every P1 & P2 catch from Codex Round 1."""
    import math
    import fab_tiers
    import routing_defaults
    from si_enforce import (
        mounting_hole_keepout_stamp,
        compute_reference_plane_field,
    )
    from single_ended_routing import _exact_seg_clear_pro, _probe_route_with_frontier_once
    from return_via_stitcher import stitch_return_vias
    from bus_corridor import apply_router_lane_or_attraction

    # 1. P1 #1/#2/#3: return_via_stitcher enforces high foreign-net clearance (2.0mm) on pads & tracks
    #    AND per-layer clearance rules (0.8mm on F.Cu)
    pcb_clr = _make_board()
    _add_net(pcb_clr, 1, "GND")
    _add_net(pcb_clr, 2, "SIG_1")
    _add_net(pcb_clr, 3, "HV_NET")
    _add_pad(pcb_clr, "J1", "1", 1, 4.0, 4.0, sx=1.6, sy=1.6, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb_clr.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu",
                              polygon=[(1.0, 1.0), (39.0, 1.0), (39.0, 39.0), (1.0, 39.0)], clearance=0.25))
    pcb_clr.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    # HV pad at (22.5, 20.0), width 1.0 (edge at x=22.0) -> with 2.0mm HV clearance + 0.3mm via_r,
    # any placed via must be >= 2.3mm from pad edge!
    _add_pad(pcb_clr, "U_HV", "1", 3, 22.5, 20.0, sx=1.0, sy=1.0, layers=("F.Cu",))
    # HV track along y=22.6 on F.Cu -> must stay >= 2.0 + 0.1 + 0.3 = 2.4mm from y=22.6!
    pcb_clr.segments.append(Segment(start_x=15.0, start_y=22.6, end_x=25.0, end_y=22.6,
                                    width=0.2, layer="F.Cu", net_id=3))
    cfg_clr = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2, via_size=0.6, via_drill=0.3,
        net_clearances={3: 2.0},
    )
    rep_clr = stitch_return_vias(pcb_clr, cfg_clr, [])
    assert rep_clr["placed"] == 1
    v_c = rep_clr["vias"][0]
    from check_drc import point_to_pad_distance
    hv_pad = pcb_clr.pads_by_net[3][0]
    assert point_to_pad_distance(v_c.x, v_c.y, hv_pad) >= 2.0 + 0.3, "Violated HV pad clearance!"
    assert abs(v_c.y - 22.6) >= 2.0 + 0.1 + 0.3 or not (15.0 <= v_c.x <= 25.0), "Violated HV track clearance!"

    # 2. P1 #5: Disconnected floating GND segment (no GND pad, no GND pour) must NOT anchor a return via!
    pcb_float = _make_board()
    _add_net(pcb_float, 1, "GND")
    _add_net(pcb_float, 2, "SIG_1")
    pcb_float.segments.append(Segment(start_x=15.0, start_y=21.0, end_x=25.0, end_y=21.0,
                                      width=0.3, layer="B.Cu", net_id=1))
    pcb_float.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    cfg_std = GridRouteConfig(layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2, via_size=0.6, via_drill=0.3)
    assert stitch_return_vias(pcb_float, cfg_std, [])["placed"] == 0, "Floating GND segment must not anchor!"

    # 3. P2 #14: SMD-only GND pad CAN anchor a connected return via via short tie stub!
    pcb_smd = _make_board()
    _add_net(pcb_smd, 1, "GND")
    _add_net(pcb_smd, 2, "SIG_1")
    _add_pad(pcb_smd, "C1", "2", 1, 21.5, 20.0, sx=0.8, sy=0.8, layers=("F.Cu",), pad_type="smd")
    pcb_smd.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    rep_smd = stitch_return_vias(pcb_smd, cfg_std, [])
    assert rep_smd["placed"] == 1 and len(rep_smd["segments"]) == 1, f"SMD GND pad should anchor via tie: {rep_smd}"

    # 4. P1 #8: _exact_seg_clear_pro rejects a newly proposed endpoint stepping INTO mounting-hole ring
    pcb_mh = _make_board()
    _add_net(pcb_mh, 1, "GND")
    _add_net(pcb_mh, 2, "SIG_A")
    _add_pad(pcb_mh, "H1", "1", 1, 10.0, 10.0, sx=5.5, sy=5.5, drill=3.2,
             layers=("*.Cu", "*.Mask"), pad_type="thru_hole")
    assert not _exact_seg_clear_pro(pcb_mh, 2, 13.5, 10.0, 12.65, 10.0, "F.Cu", 0.2, cfg_std),         "Segment with newly proposed endpoint inside M3 ring must be rejected!"

    # 5. P1 #9: Mounting-hole cache invalidates when footprint moves in place
    obs = grid_router.GridObstacleMap(2)
    coord = GridCoord(0.1)
    gx_old, gy_old = coord.to_grid(12.0, 10.0)
    gx_new, gy_new = coord.to_grid(27.0, 10.0)
    with mounting_hole_keepout_stamp(obs, pcb_mh, 2, cfg_std):
        assert obs.is_blocked(gx_old, gy_old, 0)
        assert not obs.is_blocked(gx_new, gy_new, 0)
    # Move H1 in place from (10, 10) -> (25, 10)
    pcb_mh.footprints["H1"].x = 25.0
    pcb_mh.footprints["H1"].pads[0].global_x = 25.0
    pcb_mh.footprints["H1"].pads[0].hole_x = 25.0
    with mounting_hole_keepout_stamp(obs, pcb_mh, 2, cfg_std):
        assert not obs.is_blocked(gx_old, gy_old, 0), "Old H1 position stayed cached!"
        assert obs.is_blocked(gx_new, gy_new, 0), "Moved H1 position was not stamped!"

    # 6. P2 #11: Atomic rollback if a later batch raises during mounting_hole_keepout_stamp setup
    class FailingViaObs:
        def __init__(self):
            self.removed_t = 0
        def add_blocked_cell_spans_batch(self, sp):
            pass
        def remove_blocked_cell_spans_batch(self, sp):
            self.removed_t += 1
        def add_blocked_via_spans_batch(self, sp):
            raise RuntimeError("injected failure")
        def remove_blocked_via_spans_batch(self, sp):
            pass
    fobs = FailingViaObs()
    try:
        with mounting_hole_keepout_stamp(fobs, pcb_mh, 2, cfg_std):
            pass
        assert False, "Expected RuntimeError"
    except RuntimeError:
        assert fobs.removed_t == 1, "Track spans must be rolled back on partial setup failure!"

    # 7. P2 #12: Reference-plane static void cache invalidates when zone polygon expands in place
    pcb_z = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_z, 1, "GND")
    _add_net(pcb_z, 2, "SIG")
    z = Zone(net_id=1, net_name="GND", layer="B.Cu",
             polygon=[(0.0, 0.0), (10.0, 0.0), (10.0, 20.0), (0.0, 20.0)], clearance=0.25)
    pcb_z.zones.append(z)
    cfg_z = GridRouteConfig(layers=["F.Cu", "B.Cu"], grid_step=0.5)
    f1 = compute_reference_plane_field(pcb_z, cfg_z, 2)
    assert (30, 20) in {(int(r[1]), int(r[2])) for r in f1 if int(r[0]) == 0}
    z.polygon = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
    f2 = compute_reference_plane_field(pcb_z, cfg_z, 2)
    assert (30, 20) not in {(int(r[1]), int(r[2])) for r in f2 if int(r[0]) == 0}, "Stale zone void cache!"

    # 8. P1 #10 & P2 #15: GUI set_fab_tier_from_config under KICAD_STRICT_BOARD_FLOOR=1 + reconciled relaxation ledger
    prev_pol = fab_tiers.get_escalation_policy()
    prev_tier = fab_tiers.get_default_fab_tier()
    try:
        with mock.patch.dict(os.environ, {"KICAD_STRICT_BOARD_FLOOR": "1"}):
            fab_tiers.set_fab_tier_from_config({
                "fab_tier": "auto",
                "escalation": "fab",
                "board_floors": {"track_width": 0.25, "clearance": 0.20},
                "track_width": 0.20,
                "clearance": 0.20,
                "fix_drc_settings": False,
            })
            assert fab_tiers.fab_floor_min(4)["track_width"] >= 0.25, "GUI strict board floor dropped!"
        # Reconciled relaxation ledger stays synced after replace_power_track_rows
        fab_tiers.set_escalation_policy("fab", board_floors={"track_width": 0.25})
        fab_tiers.note_narrowing(7, "track_width", 0.50, 0.15, "retry attempt")
        assert fab_tiers.escalation_summary()["board_floor_relaxed"] is True
        fab_tiers.replace_power_track_rows({7}, [])  # retry discarded -> shipped copper clean!
        summ_after = fab_tiers.escalation_summary()
        assert summ_after["count"] == 0 and summ_after["board_floor_relaxed"] is False
    finally:
        fab_tiers.set_strict_board_floor(False)
        fab_tiers.set_default_fab_tier(*prev_tier)
        fab_tiers.set_escalation_policy(*prev_pol)

    # 9. P2 #16: route_bidirectional budget-stop (not exhausted) falls through to directional fallback
    class MockBidirBudgetStop:
        has_attraction_path = False
        has_neck_zone = False
        def __init__(self):
            self.fwd_calls = 0
            self.bidir_calls = 0
        def route_with_frontier(self, obstacles, src, tgt, max_iters, **kwargs):
            self.fwd_calls += 1
            if self.fwd_calls <= 2:
                return None, max_iters, [(1, 1, 0)]
            return [(10, 10, 0), (50, 10, 0)], 500, []
        def route_bidirectional(self, obstacles, src, tgt, max_iters, **kwargs):
            self.bidir_calls += 1
            return None, max_iters, [(2, 2, 0)]  # hit budget, NOT exhausted
        def last_search_exhausted(self):
            return False

    cfg_bb = GridRouteConfig(layers=["F.Cu", "B.Cu"], max_probe_iterations=50, max_iterations=5000)
    with mock.patch.dict(os.environ, {"KICAD_PLANAR_FIRST": "0"}):
        rb_b = MockBidirBudgetStop()
        path_b, _, _, _, _, _, _ = _probe_route_with_frontier_once(
            rb_b, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_bb)
        assert path_b is not None and rb_b.bidir_calls == 1 and rb_b.fwd_calls == 3

    # 10. P2 #18 & #19: CLI choices include hybrid/hybrid-near & 1-arg set_lane_path without ctor terms falls back
    assert "hybrid" in routing_defaults.RIPUP_BLOCKER_SELECT_CHOICES
    assert "hybrid-near" in routing_defaults.RIPUP_BLOCKER_SELECT_CHOICES

    class OneArgLaneRouter:
        def __init__(self):
            self.lane_called = False
            self.attr_called = False
        def set_lane_path(self, path):
            self.lane_called = True
        def set_attraction_path(self, path):
            self.attr_called = True

    r1 = OneArgLaneRouter()
    assert apply_router_lane_or_attraction(r1, cfg_std, 2, [(1, 1, 0)], lane_terms_configured=False) == "attraction"
    assert r1.attr_called and not r1.lane_called
    r2 = OneArgLaneRouter()
    assert apply_router_lane_or_attraction(r2, cfg_std, 2, [(1, 1, 0)], lane_terms_configured=True) == "lane"
    assert r2.lane_called and not r2.attr_called
    print("PASS test_codex_round1_regressions")




def test_codex_round2_regressions():
    """Targeted regression tests covering every P1 & P2 catch from Codex Round 2."""
    import math
    import fab_tiers
    from si_enforce import compute_reference_plane_field
    from single_ended_routing import _exact_seg_clear_pro, _probe_route_with_frontier_once
    from return_via_stitcher import stitch_return_vias, _board_safe_via_dims
    from blocking_analysis import BlockingInfo, select_hybrid_blockers

    cfg_std = GridRouteConfig(layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2, via_size=0.6, via_drill=0.3)

    # 1. R2 P1 #1: Inward chord from own pad inside mounting-hole ring MUST be rejected;
    #    F.Cu-only pad must NOT authorize a B.Cu escape!
    pcb_mh = _make_board(bounds=(-10.0, -10.0, 20.0, 20.0))
    _add_net(pcb_mh, 1, "GND")
    _add_net(pcb_mh, 2, "SIG")
    _add_pad(pcb_mh, "H1", "1", 0, 0.0, 0.0, sx=3.2, sy=3.2, drill=3.2,
             layers=("*.Cu", "*.Mask"), pad_type="np_thru_hole")
    _add_pad(pcb_mh, "P1", "1", 2, 2.8, 0.0, sx=0.2, sy=0.2, layers=("F.Cu",))
    # Inward chord (2.8, 0) -> (0, 3.3) dips to 2.135mm < 2.88mm -> rejected!
    assert not _exact_seg_clear_pro(pcb_mh, 2, 2.8, 0.0, 0.0, 3.3, "F.Cu", 0.2, cfg_std)
    # Outward radial escape (2.8, 0) -> (5.0, 0) on F.Cu -> accepted!
    assert _exact_seg_clear_pro(pcb_mh, 2, 2.8, 0.0, 5.0, 0.0, "F.Cu", 0.2, cfg_std)
    # B.Cu escape over F.Cu-only pad -> rejected!
    assert not _exact_seg_clear_pro(pcb_mh, 2, 2.8, 0.0, 5.0, 0.0, "B.Cu", 0.2, cfg_std)

    # 2. R2 P1 #2: Gapped GND track (0.03mm gap from GND pad) must NOT qualify as connected anchor!
    pcb_gap = _make_board()
    _add_net(pcb_gap, 1, "GND")
    _add_net(pcb_gap, 2, "SIG")
    _add_pad(pcb_gap, "J1", "1", 1, 5.0, 21.0, sx=1.0, sy=1.0, layers=("F.Cu",), pad_type="smd")
    # Pad right edge at x=5.5; track starts at x=5.63 with width 0.2 (left edge 5.53 -> 0.03mm gap!)
    pcb_gap.segments.append(Segment(start_x=5.63, start_y=21.0, end_x=25.0, end_y=21.0,
                                    width=0.2, layer="F.Cu", net_id=1))
    pcb_gap.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    assert stitch_return_vias(pcb_gap, cfg_std, [], allow_tie_stub=False)["placed"] == 0

    # 3. R2 P1 #3: Blind via F.Cu-In1.Cu under B.Cu-only GND pad must NOT ground floating F.Cu track!
    pcb_bl = _make_board(layers=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb_bl, 1, "GND")
    _add_net(pcb_bl, 2, "SIG")
    _add_pad(pcb_bl, "J1", "1", 1, 5.0, 21.0, sx=1.0, sy=1.0, layers=("B.Cu",), pad_type="smd")
    pcb_bl.vias.append(Via(x=5.0, y=21.0, size=0.6, drill=0.3, layers=["F.Cu", "In1.Cu"], net_id=1))
    pcb_bl.segments.append(Segment(start_x=5.0, start_y=21.0, end_x=25.0, end_y=21.0,
                                   width=0.2, layer="F.Cu", net_id=1))
    pcb_bl.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    cfg_4l = GridRouteConfig(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], track_width=0.2, clearance=0.2, via_size=0.6, via_drill=0.3)
    assert stitch_return_vias(pcb_bl, cfg_4l, [], allow_tie_stub=False)["placed"] == 0

    # 4. R2 P1 #5: Protected foreign pour_barriers block return vias!
    pcb_pb = _make_board(layers=("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb_pb, 1, "GND")
    _add_net(pcb_pb, 2, "SIG")
    _add_net(pcb_pb, 3, "PWR_ISLAND")
    _add_pad(pcb_pb, "J1", "1", 1, 4.0, 4.0, sx=1.6, sy=1.6, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb_pb.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu",
                             polygon=[(1.0, 1.0), (39.0, 1.0), (39.0, 39.0), (1.0, 39.0)], clearance=0.25))
    pcb_pb.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    # Huge protected foreign pour barrier covering the entire region around (20, 20) on In1.Cu
    cfg_pb = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], track_width=0.2, clearance=0.2, via_size=0.6, via_drill=0.3,
        pour_barriers=[{"layer": "In1.Cu", "net": "PWR_ISLAND", "clearance": 0.25,
                        "polygon": [(15.0, 15.0), (25.0, 15.0), (25.0, 25.0), (15.0, 25.0)]}],
    )
    assert stitch_return_vias(pcb_pb, cfg_pb, [])["placed"] == 0, "Return via must not punch foreign pour_barrier!"

    # 5. R2 P1 #6: Copperless NPTH pad local_clearance is enforced!
    pcb_np = _make_board()
    _add_net(pcb_np, 1, "GND")
    _add_net(pcb_np, 2, "SIG")
    _add_pad(pcb_np, "J1", "1", 1, 4.0, 4.0, sx=1.6, sy=1.6, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb_np.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu",
                             polygon=[(1.0, 1.0), (39.0, 1.0), (39.0, 39.0), (1.0, 39.0)], clearance=0.25))
    pcb_np.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    np_pad = _add_pad(pcb_np, "NP1", "1", 0, 21.6, 20.0, sx=1.0, sy=1.0, drill=1.0,
                      layers=("*.Mask",), pad_type="np_thru_hole")
    np_pad.local_clearance = 1.5
    rep_np = stitch_return_vias(pcb_np, cfg_std, [])
    assert rep_np["placed"] == 1
    v_np = rep_np["vias"][0]
    assert math.hypot(v_np.x - 21.6, v_np.y - 20.0) - 0.5 >= 1.5 + 0.3, "NPTH local_clearance violated!"

    # 6. R2 P2 #9: Tie stub never emitted on a forbidden layer (layer_costs < 0)!
    pcb_fb = _make_board()
    _add_net(pcb_fb, 1, "GND")
    _add_net(pcb_fb, 2, "SIG")
    _add_pad(pcb_fb, "J1", "1", 1, 21.4, 20.0, sx=1.0, sy=1.0, drill=0.5, layers=("*.Cu",), pad_type="thru_hole")
    pcb_fb.vias.append(Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    cfg_fb = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, -1.0], track_width=0.2, clearance=0.2, via_size=0.6, via_drill=0.3)
    rep_fb = stitch_return_vias(pcb_fb, cfg_fb, [])
    for seg in rep_fb["segments"]:
        assert seg.layer == "F.Cu", f"Tie stub emitted on forbidden layer {seg.layer}!"

    # 7. R2 P2 #10: Smaller per-net via size is honored (not inflated to global 0.6/0.3)!
    cfg_nv = GridRouteConfig(layers=["F.Cu", "B.Cu"], via_size=0.6, via_drill=0.3, net_via_sizes={1: (0.45, 0.20)})
    vs, vd = _board_safe_via_dims(pcb_fb, cfg_nv, 1, None, None)
    assert abs(vs - 0.45) < 1e-4 and abs(vd - 0.20) < 1e-4, f"Expected 0.45/0.20, got {vs}/{vd}"

    # 8. R2 P1 #7, #8 & P2 #15: annular->via_diameter coupling, CLI strict graded floors, GUI fab relaxation tracking
    prev_pol = fab_tiers.get_escalation_policy()
    prev_tier = fab_tiers.get_default_fab_tier()
    try:
        fab_tiers.set_default_fab_tier("auto")
        fab_tiers.set_strict_board_floor(True)
        fab_tiers.set_escalation_policy("fab", board_floors={"annular": 0.25})
        r_min = fab_tiers.escalation_rungs(4)[-1]
        assert (r_min["via_diameter"] - r_min["via_drill"]) / 2.0 >= 0.25 - 1e-6

        fab_tiers.set_strict_board_floor(False)
        fab_tiers.set_fab_tier_from_config({
            "fab_tier": "auto", "escalation": "fab",
            "board_floors": {"track_width": 0.25}, "track_width": 0.20,
            "fix_drc_settings": True,
        })
        fab_tiers.note_narrowing(1, "track_width", 0.20, 0.15, "neck")
        assert fab_tiers.escalation_summary()["board_floor_relaxed"] is True
    finally:
        fab_tiers.set_strict_board_floor(False)
        fab_tiers.set_default_fab_tier(*prev_tier)
        fab_tiers.set_escalation_policy(*prev_pol)

    # 9. R2 P2 #12: Split-plane crossing track stamps foreign portion even when midpoint is in own pour!
    pcb_sp = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_sp, 1, "GND")
    _add_net(pcb_sp, 2, "SIG")
    _add_net(pcb_sp, 3, "+3V3")
    pcb_sp.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu",
                             polygon=[(0.0, 0.0), (8.0, 0.0), (8.0, 20.0), (0.0, 20.0)], clearance=0.25, priority=1))
    pcb_sp.zones.append(Zone(net_id=3, net_name="+3V3", layer="B.Cu",
                             polygon=[(8.0, 0.0), (20.0, 0.0), (20.0, 20.0), (8.0, 20.0)], clearance=0.25, priority=1))
    # GND track x=0..12 at y=10 -> midpoint at x=6 (inside GND!), but x=8..12 crosses +3V3!
    pcb_sp.segments.append(Segment(start_x=0.0, start_y=10.0, end_x=12.0, end_y=10.0,
                                   width=0.25, layer="B.Cu", net_id=1))
    cfg_sp = GridRouteConfig(layers=["F.Cu", "B.Cu"], grid_step=0.5)
    f_sp = compute_reference_plane_field(pcb_sp, cfg_sp, 2)
    fcu_sp = {(int(r[1]), int(r[2])) for r in f_sp if int(r[0]) == 0}
    assert (22, 20) in fcu_sp, "Foreign crossing portion at x=11, y=10 must be penalized!"

    # 10. R2 P2 #13: Short bidirectional stop with last_search_exhausted()==False still falls through!
    class MockBidirShortCap:
        has_attraction_path = False
        has_neck_zone = False
        def __init__(self):
            self.fwd_calls = 0
            self.bidir_calls = 0
        def route_with_frontier(self, obstacles, src, tgt, max_iters, **kwargs):
            self.fwd_calls += 1
            if self.fwd_calls <= 2:
                return None, max_iters, [(1, 1, 0)]
            return [(10, 10, 0), (50, 10, 0)], 400, []
        def route_bidirectional(self, obstacles, src, tgt, max_iters, **kwargs):
            self.bidir_calls += 1
            return None, 100, [(2, 2, 0)]  # full_iters < _dyn_base, but NOT exhausted!
        def last_search_exhausted(self):
            return False

    obs = grid_router.GridObstacleMap(2)
    cfg_sc = GridRouteConfig(layers=["F.Cu", "B.Cu"], max_probe_iterations=50, max_iterations=5000)
    with mock.patch.dict(os.environ, {"KICAD_PLANAR_FIRST": "0"}):
        rb_sc = MockBidirShortCap()
        p_sc, _, _, _, _, _, _ = _probe_route_with_frontier_once(
            rb_sc, obs, [(10, 10, 0)], [(50, 10, 0)], cfg_sc)
        assert p_sc is not None and rb_sc.bidir_calls == 1 and rb_sc.fwd_calls == 3

    # 11. R2 P2 #14: cut_only=True returns ONLY measured mincut nets (no bystanders!)
    b1 = BlockingInfo(net_id=1, net_name="CUT", blocked_count=10, track_cells=10, via_cells=0, unique_cells=10, near_target_cells=0, near_source_cells=0, details="")
    b2 = BlockingInfo(net_id=2, net_name="BYSTANDER", blocked_count=9, track_cells=9, via_cells=0, unique_cells=9, near_target_cells=0, near_source_cells=0, details="")
    with mock.patch("blocking_analysis.mincut_probe_order", return_value=([1], True)):
        cut_res, cut_mode = select_hybrid_blockers(
            [b1, b2], depth=2, pcb_data=pcb_mh, config=cfg_std,
            working_obstacles=object(), net_id=3,
            net_obstacles_cache={1: object(), 2: object()}, cut_only=True)
        assert cut_mode == "mincut" and [b.net_id for b in cut_res] == [1]

    print("PASS test_codex_round2_regressions")



def test_codex_round3_regressions():
    from kicad_parser import Pad, Segment, Via, Zone
    import fab_tiers
    import grid_router
    from return_via_stitcher import stitch_return_vias, _board_safe_via_dims
    from single_ended_routing import _exact_seg_clear_pro, _probe_route_with_frontier_once

    # 1. R3 P1: _apply_board_floors must NOT inflate 4L advanced 0.25/0.15 via on clearance-only board floor!
    prev_tier = fab_tiers.get_default_fab_tier()
    prev_pol = fab_tiers.get_escalation_policy()
    try:
        fab_tiers.set_default_fab_tier("advanced")
        fab_tiers.set_strict_board_floor(False)
        fab_tiers.set_escalation_policy("board", {"clearance": 0.15, "track_width": 0.15})
        r_adv = fab_tiers.fab_floor_ladder(4, "advanced")[0]
        assert abs(r_adv["via_diameter"] - 0.25) < 1e-6 and abs(r_adv["via_drill"] - 0.15) < 1e-6, (
            f"Clearance-only board floor inflated advanced via: {r_adv}"
        )
        # Explicit annular floor MUST still be honored
        fab_tiers.set_escalation_policy("board", {"annular": 0.15})
        r_ann = fab_tiers.fab_floor_ladder(4, "advanced")[0]
        assert (r_ann["via_diameter"] - r_ann["via_drill"]) / 2.0 >= 0.15 - 1e-6
    finally:
        fab_tiers.set_strict_board_floor(False)
        fab_tiers.set_default_fab_tier(*prev_tier)
        fab_tiers.set_escalation_policy(*prev_pol)

    # 2. R3 P2: _board_safe_via_dims preserves 0.30/0.15 via when no annular floor declared
    pcb_v = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_v, 1, "GND")
    cfg_v = GridRouteConfig(layers=["F.Cu", "B.Cu"], via_size=0.30, via_drill=0.15)
    vs_out, vd_out = _board_safe_via_dims(pcb_v, cfg_v, 1, 0.30, 0.15)
    assert abs(vs_out - 0.30) < 1e-6 and abs(vd_out - 0.15) < 1e-6, f"Unexpected via enlargement: {vs_out}/{vd_out}"

    # 3. R3 P1: pour_barriers with documented plural `polygons` key blocks return via placement
    pcb_pb = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_pb, 1, "GND")
    _add_net(pcb_pb, 2, "SIG")
    pcb_pb.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu",
                             polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)], clearance=0.2))
    pcb_pb.zones.append(Zone(net_id=1, net_name="GND", layer="F.Cu",
                             polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)], clearance=0.2))
    pcb_pb.vias.append(Via(x=10.0, y=10.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_pb.segments.append(Segment(start_x=2.0, start_y=10.0, end_x=10.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2))
    pcb_pb.segments.append(Segment(start_x=10.0, start_y=10.0, end_x=18.0, end_y=10.0, width=0.2, layer="B.Cu", net_id=2))
    cfg_pb = GridRouteConfig(layers=["F.Cu", "B.Cu"], via_size=0.5, via_drill=0.3, clearance=0.2,
                             board_edge_clearance=0.3)
    cfg_pb.pour_barriers = [{
        "polygons": [[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]],
        "layers": ["F.Cu", "B.Cu"],
        "net_id": 1,
    }]
    res_pb = stitch_return_vias(pcb_pb, cfg_pb, allow_tie_stub=False)
    assert res_pb["placed"] == 0, f"Plural pour_barriers.polygons failed to block via: {res_pb}"

    # 4. R3 P1: Blind-via anchor must NOT fall back to layers[0] when unreachable from tie_layers
    pcb_bv = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_bv, 1, "GND")
    _add_net(pcb_bv, 2, "SIG")
    pcb_bv.pads_by_net[1] = [Pad(
        local_x=0.0, local_y=0.0, global_x=12.0, global_y=10.0, size_x=0.8, size_y=0.8,
        shape="circle", pad_type="smd", layers=["In1.Cu"], net_id=1, net_name="GND",
        component_ref="U1", pad_number="1")]
    pcb_bv.vias.append(Via(x=12.0, y=10.0, size=0.45, drill=0.25, layers=["In1.Cu", "In2.Cu"], net_id=1))
    pcb_bv.vias.append(Via(x=10.0, y=10.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_bv.segments.append(Segment(start_x=2.0, start_y=10.0, end_x=10.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2))
    pcb_bv.segments.append(Segment(start_x=10.0, start_y=10.0, end_x=18.0, end_y=10.0, width=0.2, layer="B.Cu", net_id=2))
    cfg_bv = GridRouteConfig(layers=["F.Cu", "B.Cu"], via_size=0.45, via_drill=0.25, clearance=0.2,
                             board_edge_clearance=0.3)
    res_bv = stitch_return_vias(pcb_bv, cfg_bv, allow_tie_stub=True)
    assert res_bv["placed"] == 0, f"Blind via anchor illegally tied on F.Cu: {res_bv}"

    # 5. R3 P1: Two different own-net pads inside mounting-hole ring must reject inward chord
    pcb_2p = _make_board(bounds=(0.0, 0.0, 30.0, 30.0))
    _add_net(pcb_2p, 1, "SIG")
    pcb_2p.pads_by_net[0] = [
        Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=10.0, size_x=3.2, size_y=3.2, shape="circle",
            pad_type="np_thru_hole", drill=3.2, layers=["*.Cu"], net_id=0, net_name="",
            component_ref="H1", pad_number="1"),
    ]
    pcb_2p.pads_by_net[1] = [
        Pad(local_x=0.0, local_y=0.0, global_x=12.5, global_y=10.0, size_x=0.6, size_y=0.6, shape="circle",
            pad_type="smd", layers=["F.Cu"], net_id=1, net_name="SIG",
            component_ref="C1", pad_number="1"),
        Pad(local_x=0.0, local_y=0.0, global_x=10.0, global_y=12.5, size_x=0.6, size_y=0.6, shape="circle",
            pad_type="smd", layers=["F.Cu"], net_id=1, net_name="SIG",
            component_ref="C2", pad_number="1"),
    ]
    cfg_2p = GridRouteConfig(layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2)
    assert not _exact_seg_clear_pro(pcb_2p, 1, 12.5, 10.0, 10.0, 12.5, "F.Cu", 0.2, cfg_2p), (
        "Inward chord between two own-net pads inside mounting-hole ring should be rejected"
    )

    # 6. R3 P1: Exposed plated drill (drill > pad copper size) must reject via too close to drill
    pcb_ed = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_ed, 1, "GND")
    _add_net(pcb_ed, 2, "SIG")
    pcb_ed.zones.append(Zone(net_id=1, net_name="GND", layer="B.Cu",
                             polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)], clearance=0.2))
    pcb_ed.zones.append(Zone(net_id=1, net_name="GND", layer="F.Cu",
                             polygon=[(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)], clearance=0.2))
    pcb_ed.pads_by_net[2] = [Pad(
        local_x=0.0, local_y=0.0, global_x=11.0, global_y=10.0, size_x=0.2, size_y=0.2, drill=2.0,
        shape="circle", pad_type="thru_hole", layers=["*.Cu"], net_id=2, net_name="SIG",
        component_ref="J1", pad_number="1")]
    pcb_ed.vias.append(Via(x=10.0, y=10.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_ed.segments.append(Segment(start_x=2.0, start_y=10.0, end_x=10.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2))
    pcb_ed.segments.append(Segment(start_x=10.0, start_y=10.0, end_x=18.0, end_y=10.0, width=0.2, layer="B.Cu", net_id=2))
    cfg_ed = GridRouteConfig(layers=["F.Cu", "B.Cu"], via_size=0.5, via_drill=0.3, clearance=0.2,
                             board_edge_clearance=0.3)
    res_ed = stitch_return_vias(pcb_ed, cfg_ed, allow_tie_stub=False)
    for v in res_ed["vias"]:
        assert math.hypot(v.x - 11.0, v.y - 10.0) >= 1.0 + 0.25 + 0.2 - 1e-4, (
            f"Stitched via collided with exposed plated drill: {v}"
        )

    # 7. R3 P1: config.rule_floors net-specific minima must govern stitched via sizing
    pcb_rf = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_rf, 1, "GND")
    cfg_rf = GridRouteConfig(layers=["F.Cu", "B.Cu"], via_size=0.30, via_drill=0.15)
    cfg_rf.rule_floors = lambda nid: ({"via_diameter": 0.60, "via_drill": 0.30} if nid == 1 else {})
    vs_rf, vd_rf = _board_safe_via_dims(pcb_rf, cfg_rf, 1, 0.30, 0.15)
    assert vs_rf >= 0.60 - 1e-6 and vd_rf >= 0.30 - 1e-6, f"rule_floors ignored: {vs_rf}/{vd_rf}"

    # 8. R3 P2: Perpendicular crossing GND segments propagate connectivity without shared endpoint
    pcb_cx = _make_board(bounds=(0.0, 0.0, 20.0, 20.0))
    _add_net(pcb_cx, 1, "GND")
    _add_net(pcb_cx, 2, "SIG")
    pcb_cx.pads_by_net[1] = [Pad(
        local_x=0.0, local_y=0.0, global_x=2.0, global_y=10.0, size_x=1.0, size_y=1.0, shape="circle",
        pad_type="thru_hole", drill=0.5, layers=["*.Cu"], net_id=1, net_name="GND",
        component_ref="J1", pad_number="1")]
    pcb_cx.segments.append(Segment(start_x=2.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.25, layer="B.Cu", net_id=1))
    pcb_cx.segments.append(Segment(start_x=11.0, start_y=6.0, end_x=11.0, end_y=14.0, width=0.25, layer="B.Cu", net_id=1))
    pcb_cx.vias.append(Via(x=10.0, y=13.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_cx.segments.append(Segment(start_x=2.0, start_y=13.0, end_x=10.0, end_y=13.0, width=0.2, layer="F.Cu", net_id=2))
    pcb_cx.segments.append(Segment(start_x=10.0, start_y=13.0, end_x=18.0, end_y=13.0, width=0.2, layer="B.Cu", net_id=2))
    cfg_cx = GridRouteConfig(layers=["F.Cu", "B.Cu"], via_size=0.5, via_drill=0.3, clearance=0.2,
                             board_edge_clearance=0.3)
    res_cx = stitch_return_vias(pcb_cx, cfg_cx, allow_tie_stub=False)
    assert res_cx["placed"] >= 1, f"Perpendicular crossing GND track was not recognized as connected: {res_cx}"

    # 9. R3 P2: Forward fallback must still run when forward search was NOT exhausted
    class MockFwdNotExhausted:
        has_attraction_path = False
        has_neck_zone = False
        def __init__(self):
            self.fwd_calls = 0
        def route_with_frontier(self, obstacles, src, tgt, max_iters, **kwargs):
            self.fwd_calls += 1
            if self.fwd_calls <= 2:
                return None, 50, [(1, 1, 0)]
            return [(10, 10, 0), (50, 10, 0)], 300, []
        def last_search_exhausted(self):
            return False

    obs_f = grid_router.GridObstacleMap(2)
    cfg_f = GridRouteConfig(layers=["F.Cu", "B.Cu"], max_probe_iterations=50, max_iterations=5000)
    with mock.patch.dict(os.environ, {"KICAD_PLANAR_FIRST": "0"}):
        rf = MockFwdNotExhausted()
        pf, _, _, _, _, _, _ = _probe_route_with_frontier_once(
            rf, obs_f, [(10, 10, 0)], [(50, 10, 0)], cfg_f)
        assert pf is not None and rf.fwd_calls == 3, f"Forward fallback skipped when not exhausted: calls={rf.fwd_calls}"

    print("PASS test_codex_round3_regressions")


if __name__ == "__main__":
    test_mounting_hole_keepouts_stamp_and_rungs()
    test_reference_plane_void_and_slot_avoidance()
    test_return_via_stitcher_poured_track_and_safety()
    test_phase3_power_order_and_fab_floor_discipline()
    test_hybrid_blocker_and_track4a_hooks()
    test_codex_round1_regressions()
    test_codex_round2_regressions()
    test_codex_round3_regressions()
    print("ALL WT4 PRO-SI TESTS PASSED")

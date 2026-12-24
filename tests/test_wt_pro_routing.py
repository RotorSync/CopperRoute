#!/usr/bin/env python3
"""Unit tests for Track 3 (wt/pro-routing):
  1. SI enforcement fixes (_same_interface, negative-gy packing, bidirectional
     AGGRESSOR<->VICTIM stamping, own-pad exemption, upgraded defaults)
  2. Grid-scaled turn_cost_units() & 2L effective_direction_preference_cost()
  3. Pad exit direction helper (compute_pad_exit_direction)
  4. Octolinear terminal snapping (_snap_terminal_octolinear_entry: zero-bend
     axis shift, 45-deg knee, mid-trunk tap guard, foreign clearance guard)
  5. Stepped _power_width_ladder & symmetric exhaustion guard in
     _probe_route_with_frontier_once
  6. Unrouted-pad escape shadows (stamp_unrouted_pad_escape_shadows)
  7. Same-net drill-spacing _ring_rungs / _ring_cells NameError regression
"""
from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import si_enforce
from routing_config import GridRouteConfig
from kicad_parser import PCBData, Pad, Segment, Net, Footprint, BoardInfo
import single_ended_routing as ser
from single_ended_loop import stamp_unrouted_pad_escape_shadows


def _make_pcb(layers=("F.Cu", "B.Cu")):
    bi = BoardInfo(layers={i: L for i, L in enumerate(layers)}, copper_layers=list(layers))
    return PCBData(board_info=bi, nets={}, footprints={}, vias=[], segments=[], pads_by_net={})


def _make_pad(gx, gy, sx=0.5, sy=0.5, layers=None, net_id=1, net_name="N1",
              ref="U1", num="1", shape="rect", rotation=0.0, drill=0.0):
    return Pad(
        component_ref=ref, pad_number=num,
        global_x=gx, global_y=gy, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape=shape,
        layers=list(layers or ["F.Cu"]),
        net_id=net_id, net_name=net_name,
        rotation=rotation, drill=drill,
    )


def test_si_same_interface_fixes():
    # Previously falsely exempted by 4-char sheet prefix or broken Net-( regex
    assert not si_enforce._same_interface("/board/XTAL_IN", "/board/SW_NODE")
    assert not si_enforce._same_interface("Net-(U1-REF)", "Net-(U3-SW)")
    assert not si_enforce._same_interface("Net-(U1-MOSI)", "Net-(U1-SW)")
    assert not si_enforce._same_interface("/RP2354A/FPGA.MOSI", "+1V1")
    assert not si_enforce._same_interface("IO_MOSI", "EXT_PLL+")
    assert not si_enforce._same_interface("USB_D-", "SD0_CLK")

    # Genuine same-bus pairs MUST remain exempt
    assert si_enforce._same_interface("SPI1_MOSI", "SPI1_SCK")
    assert si_enforce._same_interface("/sheet/SPI0_MISO", "/sheet/SPI0_SCLK")
    assert si_enforce._same_interface("I2C0_SDA", "I2C0_SCL")
    assert si_enforce._same_interface("DDR_DQ3", "DDR_DQS0")
    assert si_enforce._same_interface("SD0_D0", "SD0_CLK")
    assert si_enforce._same_interface("LVDS_D1_P", "LVDS_CLK_P")
    assert si_enforce._same_interface("SWDIO", "SWCLK")
    print("PASS test_si_same_interface_fixes")


def test_si_negative_coord_packing():
    pts = np.asarray([
        [-500, -1],
        [-1, -12345],
        [0, -1],
        [12345, -999],
        [-100000, 100000],
        [0, 0],
    ], dtype=np.int64)
    keys = si_enforce._pack_xy_np(pts)
    gx, gy = si_enforce._unpack_xy_np(keys)
    assert np.array_equal(gx, pts[:, 0]), f"gx mismatch: {gx} vs {pts[:, 0]}"
    assert np.array_equal(gy, pts[:, 1]), f"gy mismatch: {gy} vs {pts[:, 1]}"
    print("PASS test_si_negative_coord_packing")


def test_si_bidirectional_and_own_pad_exempt():
    pcb = _make_pcb()
    pcb.nets = {
        1: Net(net_id=1, name="SPI_MOSI"),
        2: Net(net_id=2, name="SW_NODE"),
    }
    pcb.pads_by_net = {
        1: [_make_pad(0.0, 0.0, net_id=1, net_name="SPI_MOSI")],
        2: [_make_pad(10.0, 0.0, net_id=2, net_name="SW_NODE")],
    }
    # Place victim copper at negative coords (-5,-5)->(5,-5) to also exercise packing
    pcb.segments = [
        Segment(start_x=-5.0, start_y=-5.0, end_x=5.0, end_y=-5.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    classes = {
        1: {"class": "VICTIM", "name": "SPI_MOSI"},
        2: {"class": "AGGRESSOR", "name": "SW_NODE"},
    }
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], grid_step=0.1)

    # Routing AGGRESSOR (2) must see field stamped around VICTIM (1) copper
    arr_agg = si_enforce.compute_victim_si_field(pcb, cfg, 2, classes=classes)
    assert len(arr_agg) > 0, "AGGRESSOR must receive SI field around routed VICTIM copper"
    assert int(arr_agg[:, 1].min()) < 0 and int(arr_agg[:, 2].min()) < 0, "negative coords preserved"

    # Now add AGGRESSOR copper across VICTIM pad (0, 0) -> (5, 0)
    pcb.segments.append(
        Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=2)
    )
    arr_vic = si_enforce.compute_victim_si_field(pcb, cfg, 1, classes=classes)
    assert len(arr_vic) > 0, "VICTIM must receive SI field around routed AGGRESSOR copper"
    hit_own_pad_fcu = np.any((arr_vic[:, 0] == 0) & (arr_vic[:, 1] == 0) & (arr_vic[:, 2] == 0))
    assert not hit_own_pad_fcu, "Own-pad cell (F.Cu, 0, 0) must be exempt from SI penalty"
    hit_bcu_broadside = np.any((arr_vic[:, 0] == 1) & (arr_vic[:, 1] == 0) & (arr_vic[:, 2] == 0))
    assert hit_bcu_broadside, "B.Cu broadside SI at (0,0) must NOT be stripped by F.Cu-only pad"
    if not os.environ.get("KICAD_SI_ENFORCE_RADIUS"):
        assert abs(si_enforce._radius_mm() - 1.0) < 1e-6
    if not os.environ.get("KICAD_SI_ENFORCE_COST"):
        assert abs(si_enforce._cost_mm() - 0.55) < 1e-6
    print("PASS test_si_bidirectional_and_own_pad_exempt")


def test_turn_cost_scaling_and_2l_dir_pref():
    c1 = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0])
    c2 = GridRouteConfig(grid_step=0.05, layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0])
    c3 = GridRouteConfig(grid_step=0.025, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                         layer_costs=[1.0, 1.0, 1.0, 1.0])
    assert c2.turn_cost_units() == 2 * c1.turn_cost_units()
    assert c3.turn_cost_units() == 4 * c1.turn_cost_units()
    assert c1.effective_direction_preference_cost() <= 75
    assert c3.effective_direction_preference_cost() == c3.direction_preference_cost
    print("PASS test_turn_cost_scaling_and_2l_dir_pref")


def test_compute_pad_exit_direction():
    pcb = _make_pcb()
    p_right = _make_pad(13.0, 10.0, sx=1.5, sy=0.4, rotation=0.0, shape="roundrect", ref="U1", net_id=1)
    p_left = _make_pad(7.0, 10.0, sx=1.5, sy=0.4, rotation=0.0, shape="roundrect", ref="U1", net_id=2)
    p_circ = _make_pad(10.0, 10.0, sx=0.5, sy=0.5, shape="circle", ref="U1", net_id=3)
    pcb.footprints = {"U1": Footprint(reference="U1", footprint_name="QFP", x=10.0, y=10.0,
                                      rotation=0.0, layer="F.Cu",
                                      pads=[p_right, p_left, p_circ])}
    assert ser.compute_pad_exit_direction(p_right, pcb) == (1, 0)
    assert ser.compute_pad_exit_direction(p_left, pcb) == (-1, 0)
    assert ser.compute_pad_exit_direction(p_circ, pcb) is None
    print("PASS test_compute_pad_exit_direction")


def test_snap_terminal_octolinear_entry():
    pcb = _make_pcb()
    cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15, layers=["F.Cu", "B.Cu"])
    layers = ["F.Cu", "B.Cu"]

    # Case 1: Zero-bend orthogonal axis shift (len=4, H leg followed by V leg)
    path = [(100, 50, 0), (120, 50, 0), (120, 80, 0), (140, 80, 0)]
    pts = [(10.0, 5.0), (12.0, 5.0), (12.0, 8.0), (14.0, 8.0)]
    orig = (10.03, 5.04, "F.Cu")
    handled, knee = ser._snap_terminal_octolinear_entry(
        path, 0, 1, orig, pts, pcb, 1, cfg, layers)
    assert handled and knee is None, f"Expected zero-bend shift, got {(handled, knee)}"
    assert abs(pts[0][0] - 10.03) < 1e-6 and abs(pts[0][1] - 5.04) < 1e-6
    assert abs(pts[1][0] - 12.0) < 1e-6 and abs(pts[1][1] - 5.04) < 1e-6

    # Case 2: 45-deg landing knee when len=2 (axis shift disabled)
    path2 = [(100, 50, 0), (120, 50, 0)]
    pts2 = [(10.0, 5.0), (12.0, 5.0)]
    handled2, knee2 = ser._snap_terminal_octolinear_entry(
        path2, 0, 1, orig, pts2, pcb, 1, cfg, layers)
    assert handled2 and knee2 is not None
    assert abs(abs(knee2[0] - orig[0]) - abs(knee2[1] - orig[1])) < 1e-6
    assert abs(knee2[1] - 5.0) < 1e-6

    # Case 3: Foreign track blocking shifted line -> must refuse snap cleanly!
    pcb_blk = _make_pcb()
    pcb_blk.segments = [Segment(start_x=10.5, start_y=5.30, end_x=11.5, end_y=5.30,
                                width=0.2, layer="F.Cu", net_id=99)]
    pts_b = [(10.0, 5.0), (12.0, 5.0), (12.0, 8.0), (14.0, 8.0)]
    hb, kb = ser._snap_terminal_octolinear_entry(
        path, 0, 1, orig, pts_b, pcb_blk, 1, cfg, layers)
    # Shifted line at y=5.04 is only 0.26mm from y=5.30 (needs 0.35mm), so axis shift MUST reject!
    assert not (hb and kb is None), "Axis shift must respect foreign segment clearance"

    # Case 4: Mid-trunk existing same-net segment -> must NOT snap (no micro-loop!)
    pcb.segments = [Segment(start_x=10.03, start_y=4.0, end_x=10.03, end_y=6.0,
                            width=0.2, layer="F.Cu", net_id=1)]
    pts3 = [(10.0, 5.0), (12.0, 5.0), (12.0, 8.0), (14.0, 8.0)]
    handled3, knee3 = ser._snap_terminal_octolinear_entry(
        path, 0, 1, orig, pts3, pcb, 1, cfg, layers)
    assert not handled3 and knee3 is None
    print("PASS test_snap_terminal_octolinear_entry")


def test_power_width_ladder_and_exhaustion_guard():
    lad = ser._power_width_ladder(0.7, 0.2)
    assert abs(lad[0] - 0.525) < 1e-4, f"Expected 0.75*0.7=0.525 top rung, got {lad}"
    assert abs(lad[-1] - 0.2) < 1e-4

    class MockRouter:
        def __init__(self):
            self.calls = []
        def last_search_exhausted(self):
            return True
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append((len(srcs), len(tgts), max_iters))
            if max_iters <= 5000:
                return None, max_iters, [(0, 0, 0)]
            return None, 1234, [(1, 1, 0)]

    mr = MockRouter()
    cfg = GridRouteConfig(max_probe_iterations=5000, max_iterations=50000,
                          layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0])
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        res = ser._probe_route_with_frontier_once(
            mr, None, [(0, 0, 0)], [(100, 100, 1)], cfg)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert res[0] is None
    assert len(mr.calls) == 3, f"Expected 3 calls (bwd skipped on exhaustion), got {mr.calls}"
    print("PASS test_power_width_ladder_and_exhaustion_guard")


def test_unrouted_pad_escape_shadows():
    pcb = _make_pcb()
    p_fine = _make_pad(5.0, 5.0, sx=0.3, sy=0.6, layers=["F.Cu", "F.Paste"], net_id=2, ref="U1")
    p_th = _make_pad(15.0, 15.0, sx=1.5, sy=1.5, layers=["*.Cu"], drill=0.8, net_id=3, ref="J1")
    pcb.pads_by_net = {2: [p_fine], 3: [p_th]}
    cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"])

    class MockObs:
        def __init__(self):
            self.stamped = None
        def set_layer_proximity_batch(self, arr):
            self.stamped = arr

    obs = MockObs()
    n = stamp_unrouted_pad_escape_shadows(obs, pcb, cfg, current_net_id=1,
                                          unrouted_net_ids={1, 2, 3},
                                          layer_map={"F.Cu": 0, "B.Cu": 1})
    assert n > 0 and obs.stamped is not None
    assert np.all(obs.stamped[:, 0] == 0)
    obs2 = MockObs()
    n2 = stamp_unrouted_pad_escape_shadows(obs2, pcb, cfg, current_net_id=2,
                                           unrouted_net_ids={2, 3},
                                           layer_map={"F.Cu": 0, "B.Cu": 1})
    assert n2 == 0
    print("PASS test_unrouted_pad_escape_shadows")


def test_h2h_small_rung_nameerror_fixed():
    with open(os.path.join(ROOT, "py_router", "single_ended_routing.py"), "r", encoding="utf-8") as f:
        text = f.read()
    assert "_small_rung_on" not in text, "Undefined _small_rung_on still present!"
    print("PASS test_h2h_small_rung_nameerror_fixed")


def test_codex_catches_regression():
    # Catch #9: cross-sheet & distinct bus instances NOT exempt; compact bus IS exempt
    assert not si_enforce._same_interface("/a/SPI_MOSI", "/b/SPI_SCK")
    assert not si_enforce._same_interface("FPGA_SPI0_MOSI", "FPGA_SPI1_SCK")
    assert si_enforce._same_interface("spi0mosi", "spi0sck")

    # Catch #17: full int32 packing (beyond 21-bit boundary)
    big_pts = np.asarray([[-2000000, -1048577], [2000000, 1048577]], dtype=np.int64)
    k = si_enforce._pack_xy_np(big_pts)
    gx, gy = si_enforce._unpack_xy_np(k)
    assert np.array_equal(gx, big_pts[:, 0]) and np.array_equal(gy, big_pts[:, 1])

    # Catch #10: F.Cu-only pad MUST NOT strip B.Cu SI protection
    pcb = _make_pcb()
    pcb.pads_by_net = {1: [_make_pad(0.0, 0.0, layers=["F.Cu"], net_id=1)]}
    cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"])
    arr = np.asarray([[0, 0, 0, 500], [1, 0, 0, 500]], dtype=np.int32)
    filtered = si_enforce._filter_own_pad_exempt(arr, pcb, cfg, 1)
    assert len(filtered) == 1 and int(filtered[0, 0]) == 1, f"B.Cu SI row must survive: {filtered}"

    # Catch #11: sub-micron move across 0.05 grid rounding boundary invalidates SI fingerprint
    pcb_fp = _make_pcb()
    pcb_fp.segments = [Segment(start_x=0.0499, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=2)]
    cls_fp = {2: {"class": "AGGRESSOR", "name": "SW"}}
    fp1 = si_enforce._role_fingerprint(pcb_fp, cls_fp, "AGGRESSOR", grid_step=0.1)
    pcb_fp.segments[0].start_x = 0.0501
    fp2 = si_enforce._role_fingerprint(pcb_fp, cls_fp, "AGGRESSOR", grid_step=0.1)
    assert fp1 != fp2, "Grid-boundary move 0.0499->0.0501 must change fingerprint"

    # Catch #14: diagonal leg snaps via exact H/V knee (no 63.4-deg stub)
    pcb_d = _make_pcb()
    cfg_d = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15, layers=["F.Cu", "B.Cu"])
    path_d = [(0, 0, 0), (10, 10, 0)]
    pts_d = [(0.0, 0.0), (1.0, 1.0)]
    orig_d = (0.02, 0.04, "F.Cu")
    hd, kd = ser._snap_terminal_octolinear_entry(path_d, 0, 1, orig_d, pts_d, pcb_d, 1, cfg_d, ["F.Cu", "B.Cu"])
    assert hd and kd is not None
    # Lead orig_d -> kd must be strictly horizontal or vertical
    assert abs(kd[0] - orig_d[0]) < 1e-6 or abs(kd[1] - orig_d[1]) < 1e-6

    # Catch #2: board-edge violation rejects terminal snap
    pcb_e = _make_pcb()
    pcb_e.board_info.board_outline = [(0.0, 0.0), (20.0, 0.0), (20.0, 5.20), (0.0, 5.20)]
    cfg_e = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.15,
                            board_edge_clearance=0.20, layers=["F.Cu", "B.Cu"])
    path_e = [(100, 50, 0), (120, 50, 0), (120, 40, 0), (140, 40, 0)]
    pts_e = [(10.0, 5.0), (12.0, 5.0), (12.0, 4.0), (14.0, 4.0)]
    # Shifting y=5.0 -> y=5.04 brings track within 0.16mm of y=5.20 edge (needs 0.30mm) -> reject!
    he, ke = ser._snap_terminal_octolinear_entry(path_e, 0, 1, (10.03, 5.04, "F.Cu"), pts_e, pcb_e, 1, cfg_e, ["F.Cu", "B.Cu"])
    assert not (he and ke is None), "Axis shift violating board edge must be rejected"

    # Catch #1: exhaustion guard MUST NOT skip backward when target is segment_blocked
    class MockObsBlocked:
        def segment_blocked(self, x1, y1, x2, y2, layer, margin):
            return (x1, y1, layer) == (100, 100, 1)  # target blocked on its layer!
    class MockRouterBwd:
        def __init__(self):
            self.calls = 0
        def last_search_exhausted(self):
            return True
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls += 1
            if self.calls <= 2:
                return None, max_iters, [(0, 0, 0)]
            if self.calls == 3:
                return None, 571, [(1, 1, 0)]  # forward exhausts
            return [(100, 100, 1), (100, 100, 0), (0, 0, 0)], 19, []  # reverse finds!
    mrb = MockRouterBwd()
    cfg_b = GridRouteConfig(max_probe_iterations=5000, max_iterations=50000,
                            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0])
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        res_b = ser._probe_route_with_frontier_once(
            mrb, MockObsBlocked(), [(0, 0, 0)], [(100, 100, 1)], cfg_b)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert res_b[0] is not None and res_b[4] is True and mrb.calls == 4

    # Catch #15: parser board-frame 90-deg pad is NOT double-rotated
    pcb_r = _make_pcb()
    # Parser already swapped size_x/size_y -> tall vertically (0.4 x 1.5), rotation=90, rect_rotation=0
    p_top = _make_pad(10.0, 13.0, sx=0.4, sy=1.5, rotation=90.0, shape="roundrect", ref="U2", net_id=1)
    p_bot = _make_pad(10.0, 7.0, sx=0.4, sy=1.5, rotation=90.0, shape="roundrect", ref="U2", net_id=2)
    pcb_r.footprints = {"U2": Footprint(reference="U2", footprint_name="QFP", x=10.0, y=10.0,
                                        rotation=0.0, layer="F.Cu", pads=[p_top, p_bot])}
    assert ser.compute_pad_exit_direction(p_top, pcb_r) == (0, 1)
    assert ser.compute_pad_exit_direction(p_bot, pcb_r) == (0, -1)

    # Catch #16: 0.025mm fine grid pad shadow reaches exterior of 1.0 x 0.6 pad
    pcb_fg = _make_pcb()
    pcb_fg.pads_by_net = {2: [_make_pad(5.0, 5.0, sx=1.0, sy=0.6, layers=["F.Cu"], net_id=2, ref="U1")]}
    cfg_fg = GridRouteConfig(grid_step=0.025, layers=["F.Cu", "B.Cu"])
    class MockObsFG:
        def __init__(self): self.stamped = None
        def set_layer_proximity_batch(self, arr): self.stamped = arr
    ofg = MockObsFG()
    stamp_unrouted_pad_escape_shadows(ofg, pcb_fg, cfg_fg, 1, {2}, {"F.Cu": 0, "B.Cu": 1})
    assert ofg.stamped is not None and len(ofg.stamped) > 0
    # Must contain cells outside pad half-width 0.5mm (20 cells from gx=200 -> >220 or <180)
    assert int(ofg.stamped[:, 1].max()) > 220 or int(ofg.stamped[:, 2].max()) > 212
    print("PASS test_codex_catches_regression")





def test_wt2_neck_zone_post_failure_and_layer_floor():
    """Wave 2 #35 §1.1: never arm set_neck_zone on initial full-width pass;
    arm only post-failure with physical pad anchors; preserve neckdown_length=0;
    clamp _neck_pass width to layer floor."""
    from routing_config import GridCoord

    class SpyRouter:
        def __init__(self):
            self.neck_calls = []
            self.dip_calls = []
            self.dir_calls = []
        def set_neck_zone(self, margin, radius):
            self.neck_calls.append((margin, radius))
        def set_via_short_dip_penalty(self, span, pen):
            self.dip_calls.append((span, pen))
        def set_direction_soft_penalty(self, pen):
            self.dir_calls.append(pen)

    cfg = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        power_net_widths={1: 0.7}, neckdown_length=2.0,
    )
    spy = SpyRouter()
    ser._configure_pro_router_features(spy, cfg, pcb_data=None, net_id=1)
    assert spy.neck_calls == [], f"set_neck_zone must not be armed initially, got {spy.neck_calls}"
    assert len(spy.dip_calls) == 1 and len(spy.dir_calls) == 1

    pcb = _make_pcb()
    pcb.nets = {1: Net(net_id=1, name="+5V")}
    pcb.pads_by_net = {1: [
        _make_pad(1.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="+5V", ref="U1"),
        _make_pad(25.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="+5V", ref="U2"),
    ]}
    coord = GridCoord(0.1)
    p1 = coord.to_grid(1.0, 1.0)
    p2 = coord.to_grid(25.0, 1.0)
    trunk_cell = coord.to_grid(10.0, 1.0)

    class MockObsOpen:
        def is_blocked(self, *a): return False
        def segment_blocked(self, *a): return False
        def is_via_blocked(self, *a): return False

    class TwoZoneRouter:
        def __init__(self):
            self.calls = []
        def set_neck_zone(self, margin, radius):
            pass
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append(dict(kw))
            if kw.get("neck_anchors"):
                return [(p1[0], p1[1], 0), (p2[0], p2[1], 0)], 42, []
            return None, 10, []

    tzr = TwoZoneRouter()
    cfg_nz = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        power_net_widths={1: 0.7}, neckdown_length=2.0,
        max_probe_iterations=50, max_iterations=100,
    )
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        res = ser._route_main_connection(
            tzr, MockObsOpen(), cfg_nz,
            [(p1[0], p1[1], 0), (trunk_cell[0], trunk_cell[1], 0)],
            [(p2[0], p2[1], 0)],
            cfg_nz.track_margins_for_width(0.7),
            pcb, 1,
        )
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert res[0] is not None and res[-2] is True and res[-1] is None
    assert tzr.calls[0].get("neck_margin") is None
    win_call = tzr.calls[-1]
    assert win_call["neck_margin"] == 0.0 and win_call["neck_radius_cells"] == 20
    assert set(win_call["neck_anchors"]) == {p1, p2}
    assert trunk_cell not in win_call["neck_anchors"]

    # neckdown_length == 0 disables two-zone attempt
    tzr0 = TwoZoneRouter()
    cfg_nz0 = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        power_net_widths={1: 0.7}, neckdown_length=0.0,
        max_probe_iterations=50, max_iterations=100,
    )
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        ser._route_main_connection(
            tzr0, MockObsOpen(), cfg_nz0,
            [(p1[0], p1[1], 0)], [(p2[0], p2[1], 0)],
            cfg_nz0.track_margins_for_width(0.7),
            pcb, 1,
        )
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert all(c.get("neck_anchors") is None for c in tzr0.calls)

    # _neck_width_for_net respects per-layer floor
    cfg_lf = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "In1.Cu"],
        layer_widths={"F.Cu": 0.2, "In1.Cu": 0.45},
        power_net_widths={1: 0.7},
    )
    assert ser._neck_width_for_net(cfg_lf, 1, "In1.Cu") >= 0.45
    print("PASS test_wt2_neck_zone_post_failure_and_layer_floor")


def test_wt2_exact_seg_clear_pro_npth_slots_and_keepouts():
    """Wave 2 #35 §1.2: fix segment_to_npth_slots_distance arg order,
    point_in_polygon / 8-scalar segments_intersect, and native KiCad keepouts (incl. holes)."""
    from types import SimpleNamespace

    cfg = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2,
                          board_edge_clearance=0.4, hole_clearance=0.3,
                          layers=["F.Cu", "B.Cu"])
    cfg_ko = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2,
                             board_edge_clearance=0.4, hole_clearance=0.3,
                             layers=["F.Cu", "B.Cu"], keepout_enabled=True)

    # 1. NPTH slot collision (would raise TypeError before arg-order fix)
    slot_pad = Pad(
        component_ref="H1", pad_number="",
        global_x=5.0, global_y=5.0, local_x=0.0, local_y=0.0,
        size_x=0.8, size_y=2.0, shape="oval", layers=["*.Cu", "*.Mask"],
        net_id=0, net_name="", rotation=0.0, drill=0.8, drill_w=0.8, drill_h=2.0,
        pad_type="np_thru_hole",
    )
    pcb_slot = _make_pcb()
    pcb_slot.nets = {1: Net(net_id=1, name="SIG")}
    pcb_slot.footprints = {
        "H1": Footprint(reference="H1", footprint_name="Slot", x=5.0, y=5.0,
                        rotation=0.0, layer="F.Cu", pads=[slot_pad]),
    }
    assert ser._exact_seg_clear_pro(pcb_slot, 1, 4.0, 5.0, 6.0, 5.0, "F.Cu", 0.2, cfg) is False
    assert ser._exact_seg_clear_pro(pcb_slot, 1, 10.0, 10.0, 12.0, 10.0, "F.Cu", 0.2, cfg) is True

    # 2. keepout_zones polygon containment & edge intersection (8-scalar segments_intersect)
    kz = SimpleNamespace(
        no_tracks=True, layers=["F.Cu"],
        polygon=[(10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0)],
        holes=[],
    )
    pcb_kz = _make_pcb()
    pcb_kz.nets = {1: Net(net_id=1, name="SIG")}
    pcb_kz.keepout_zones = [kz]
    # User-drawn keepout_zones gated on config.keepout_enabled (default False -> ignored)
    assert ser._exact_seg_clear_pro(pcb_kz, 1, 11.0, 12.0, 13.0, 12.0, "F.Cu", 0.2, cfg) is True
    assert ser._exact_seg_clear_pro(pcb_kz, 1, 11.0, 12.0, 13.0, 12.0, "F.Cu", 0.2, cfg_ko) is False
    assert ser._exact_seg_clear_pro(pcb_kz, 1, 11.0, 12.0, 13.0, 12.0, "B.Cu", 0.2, cfg_ko) is True
    assert ser._exact_seg_clear_pro(pcb_kz, 1, 8.0, 12.0, 16.0, 12.0, "F.Cu", 0.2, cfg_ko) is False
    assert ser._exact_seg_clear_pro(pcb_kz, 1, 20.0, 20.0, 22.0, 20.0, "F.Cu", 0.2, cfg_ko) is True

    # 3. Native KiCad board_info.keepouts with hole exemption
    native_ko = {
        "tracks_allowed": False,
        "layers": ["F.Cu"],
        "polygon": [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)],
        "holes": [[(6.0, 6.0), (14.0, 6.0), (14.0, 14.0), (6.0, 14.0)]],
    }
    pcb_nat = _make_pcb()
    pcb_nat.nets = {1: Net(net_id=1, name="SIG")}
    pcb_nat.board_info.keepouts = [native_ko]
    assert ser._exact_seg_clear_pro(pcb_nat, 1, 1.0, 1.0, 3.0, 1.0, "F.Cu", 0.2, cfg) is False
    assert ser._exact_seg_clear_pro(pcb_nat, 1, 8.0, 10.0, 12.0, 10.0, "F.Cu", 0.2, cfg) is True
    print("PASS test_wt2_exact_seg_clear_pro_npth_slots_and_keepouts")


def test_wt2_symmetry_guard_short_probe_and_full_search():
    """Wave 2 #35 §1.3: asymmetric features (neck_zone, forbidden layers, has_neck_zone)
    must disable BOTH short-probe single-sided exhaustion and full-search skip."""
    cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"],
                          layer_costs=[1.0, 1.0], max_probe_iterations=500,
                          max_iterations=2000)

    class ClearObs:
        def segment_blocked(self, *a):
            return False

    assert ser._search_is_symmetric(ClearObs(), [(0, 0, 0)], [(50, 0, 0)], 0.0, cfg, False, 0) is True
    # Wave 11B: explicit two-zone NeckZone with open endpoints is symmetric (undirected).
    assert ser._search_is_symmetric(ClearObs(), [(0, 0, 0)], [(50, 0, 0)], 0.0, cfg, False, 0,
                                    neck_zone=(0.0, 10, [(0, 0)])) is True

    class RouterWithNeckProp:
        has_neck_zone = True
    assert ser._search_is_symmetric(ClearObs(), [(0, 0, 0)], [(50, 0, 0)], 0.0, cfg, False, 0,
                                    router=RouterWithNeckProp()) is False

    cfg_forbid = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"],
                                 layer_costs=[1.0, -1.0])
    assert ser._search_is_symmetric(ClearObs(), [(0, 0, 0)], [(50, 0, 0)], 0.0, cfg_forbid, False, 0) is False

    class AsymProbeRouter:
        has_neck_zone = True
        def __init__(self):
            self.calls = 0
        def set_neck_zone(self, m, r):
            pass
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls += 1
            if self.calls == 1:
                return None, 120, [(1, 0, 0)]
            if self.calls == 2:
                return None, 500, [(2, 0, 0)]
            return [(50, 0, 0), (0, 0, 0)], 600, []

    ar = AsymProbeRouter()
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        res = ser._probe_route_with_frontier_once(
            ar, ClearObs(), [(0, 0, 0)], [(50, 0, 0)], cfg,
            neck_zone=None,
        )
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert res[0] is not None and ar.calls == 3, f"Expected full open-direction search, calls={ar.calls}"
    print("PASS test_wt2_symmetry_guard_short_probe_and_full_search")


def test_wt2_pad_exit_soft_wiring_attraction_and_planar_iters():
    """Wave 2 #35 §1.4: soft pad-exit directions wired & reversed cleanly;
    has_attraction disables planar-first on __slots__ router; planar iters don't mask probe iters."""
    from routing_config import GridCoord

    p1 = _make_pad(10.0, 12.0, sx=0.4, sy=1.2, shape="roundrect", ref="U1", net_id=1, net_name="SIG")
    p2 = _make_pad(20.0, 10.0, sx=1.2, sy=0.4, shape="roundrect", ref="U2", net_id=1, net_name="SIG")
    pcb = _make_pcb()
    pcb.nets = {1: Net(net_id=1, name="SIG")}
    pcb.pads_by_net = {1: [p1, p2]}
    pcb.footprints = {
        "U1": Footprint(reference="U1", footprint_name="Q", x=10.0, y=10.0,
                        rotation=0.0, layer="F.Cu", pads=[p1]),
        "U2": Footprint(reference="U2", footprint_name="Q", x=18.0, y=10.0,
                        rotation=0.0, layer="F.Cu", pads=[p2]),
    }
    coord = GridCoord(0.1)
    s_cell = (*coord.to_grid(10.0, 12.0), 0)
    t_cell = (*coord.to_grid(20.0, 10.0), 0)
    cfg = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"],
                          layer_costs=[1.0, 1.0], max_probe_iterations=500,
                          max_iterations=2000)

    class SoftDirRouter:
        def __init__(self):
            self.calls = []
        def set_direction_soft_penalty(self, p):
            pass
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append((srcs, tgts, kw.get("start_direction"), kw.get("end_direction")))
            if len(self.calls) == 1:
                return None, 500, []
            return [t_cell, s_cell], 123, []

    sdr = SoftDirRouter()
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        res = ser._probe_route_with_frontier_once(
            sdr, None, [s_cell], [t_cell], cfg, pcb_data=pcb, current_net_id=1)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert res[0] is not None and len(sdr.calls) == 2
    assert sdr.calls[0][2] == (0, 1) and sdr.calls[0][3] == (-1.0, 0.0)
    assert sdr.calls[1][2] == (1, 0) and sdr.calls[1][3] == (0.0, -1.0)

    class LegacyRouter:
        __slots__ = ("calls", "has_attraction_path")
        def __init__(self):
            self.calls = []
            self.has_attraction_path = True
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append(dict(kw))
            return [s_cell, t_cell], 50, []

    lr = LegacyRouter()
    res_l = ser._probe_route_with_frontier_once(
        lr, None, [s_cell], [t_cell], cfg, pcb_data=pcb, current_net_id=1,
        has_attraction=True)
    assert res_l[0] is not None
    assert "start_direction" not in lr.calls[0] and "end_direction" not in lr.calls[0]

    class MockObsOpen2:
        def is_blocked(self, *a): return False
        def segment_blocked(self, *a): return False
        def is_via_blocked(self, *a): return False

    class FailingMainRouter:
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            return None, 17, [(1, 1, 0)]
    orig_gr = ser.GridRouter
    class FakePlanarGR:
        def __init__(self, *a, **kw):
            pass
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            return None, 9500, []
    ser.GridRouter = FakePlanarGR
    try:
        res_p = ser._probe_route_with_frontier_once(
            FailingMainRouter(), MockObsOpen2(), [s_cell], [t_cell], cfg,
            pcb_data=pcb, current_net_id=1)
    finally:
        ser.GridRouter = orig_gr
    path_p, total_p, _, _, _, fwd_p, bwd_p = res_p
    assert path_p is None
    assert fwd_p == 17 and bwd_p == 17, f"Planar iters leaked into probe counts: fwd={fwd_p}, bwd={bwd_p}"
    assert total_p == 9500 + 17 + 17
    print("PASS test_wt2_pad_exit_soft_wiring_attraction_and_planar_iters")


def test_wt2_seg_foreign_seg_dist_window_and_si_layer_scale():
    """Wave 2 #35 §2.3 & §3.5: _seg_foreign_seg_dist honors window + exact capsule default;
    si_enforce uses GridCoord.to_grid and scales SI penalty with layer_costs."""
    from routing_config import GridCoord

    pcb = _make_pcb()
    pcb.nets = {1: Net(net_id=1, name="A"), 2: Net(net_id=2, name="B")}
    pcb.segments = [Segment(start_x=0.0, start_y=6.0, end_x=5.0, end_y=6.0,
                            width=0.2, layer="F.Cu", net_id=2)]
    d_miss = ser._seg_foreign_seg_dist(pcb, 1, 0.0, 0.0, 5.0, 0.0, "F.Cu", window=4.0)
    assert d_miss > 1e8, f"Expected miss (>1e8) with window=4.0, got {d_miss}"
    d_hit = ser._seg_foreign_seg_dist(pcb, 1, 0.0, 0.0, 5.0, 0.0, "F.Cu", window=7.0)
    assert abs(d_hit - 5.9) < 1e-6, f"Expected 5.9mm (6.0 - 0.2/2) with window=7.0, got {d_hit}"

    coord = GridCoord(0.1)
    assert coord.to_grid(0.15, -0.15) == (int(round(0.15 * coord.inv_step)),
                                          int(round(-0.15 * coord.inv_step)))
    pcb_si = _make_pcb()
    pcb_si.nets = {1: Net(net_id=1, name="/CAN_RX"), 2: Net(net_id=2, name="/SW")}
    pcb_si.segments = [Segment(start_x=5.0, start_y=5.0, end_x=8.0, end_y=5.0,
                               width=0.2, layer="B.Cu", net_id=2)]
    cfg_1x = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0])
    cfg_8x = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 8.0])
    f1 = si_enforce.compute_victim_si_field(pcb_si, cfg_1x, 1)
    f8 = si_enforce.compute_victim_si_field(pcb_si, cfg_8x, 1)
    b1 = int(f1[f1[:, 0] == 1, 3].max())
    b8 = int(f8[f8[:, 0] == 1, 3].max())
    assert abs(b8 / max(b1, 1) - 6.0) < 0.05, f"Expected ~6x B.Cu SI cost scale, got {b8}/{b1}"
    print("PASS test_wt2_seg_foreign_seg_dist_window_and_si_layer_scale")




def test_wt2_codex_review_catches():
    """Regression tests for all Wave 2 Pass-1 Codex review catches."""
    from routing_config import GridCoord

    # Catch #1: two-zone skipped when any base_track_margins() > 0; short edge respects per-layer floor
    cfg_lay = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        layer_widths={"F.Cu": 0.2, "B.Cu": 0.45},
        power_net_widths={1: 0.7}, neckdown_length=2.0,
        max_probe_iterations=50, max_iterations=100,
    )
    pcb_l = _make_pcb()
    pcb_l.nets = {1: Net(net_id=1, name="+5V")}
    pcb_l.pads_by_net = {1: [
        _make_pad(1.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="+5V", ref="U1"),
        _make_pad(25.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="+5V", ref="U2"),
    ]}
    coord = GridCoord(0.1)
    p1 = coord.to_grid(1.0, 1.0)
    p2 = coord.to_grid(25.0, 1.0)

    class ObsOpen:
        def is_blocked(self, *a): return False
        def segment_blocked(self, *a): return False
        def is_via_blocked(self, *a): return False

    class SpyLayRouter:
        def __init__(self):
            self.calls = []
        def set_neck_zone(self, m, r): pass
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append(dict(kw))
            return None, 10, []

    slr = SpyLayRouter()
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        ser._route_main_connection(
            slr, ObsOpen(), cfg_lay, [(p1[0], p1[1], 0)], [(p2[0], p2[1], 0)],
            cfg_lay.track_margins_for_net(1), pcb_l, 1)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert all(c.get("neck_margin") is None for c in slr.calls), "Must skip scalar neck_margin=0 when B.Cu base margin > 0"
    # Short-edge ladder must keep B.Cu margin >= base_track_margins()[1]
    base_bcu = cfg_lay.base_track_margins()[1]
    slr_s = SpyLayRouter()
    p_short = coord.to_grid(4.0, 1.0)
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        ser._route_main_connection(
            slr_s, ObsOpen(), cfg_lay, [(p1[0], p1[1], 0)], [(p_short[0], p_short[1], 0)],
            cfg_lay.track_margins_for_net(1), pcb_l, 1)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    for c in slr_s.calls:
        tm = c.get("track_margin")
        if isinstance(tm, (list, tuple)):
            assert tm[1] >= base_bcu, f"Short-edge B.Cu margin {tm[1]} dropped below base floor {base_bcu}"

    # Catch #2 & #3: net_keepouts.binds (bound vs exempt), F&B token, keepout clearance band
    cfg_k = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2,
                            board_edge_clearance=0.4, layers=["F.Cu", "B.Cu"])
    pcb_nk = _make_pcb()
    pcb_nk.nets = {1: Net(net_id=1, name="BOUND_NET"), 2: Net(net_id=2, name="EXEMPT_NET")}
    pcb_nk._net_keepouts = [{
        "tracks_allowed": False,
        "layers": ["F&B"],
        "polygon": [(10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0)],
        "holes": [],
        "nets": {"BOUND_NET"},
    }]
    # Bound net inside F&B keepout -> blocked; exempt net -> allowed
    assert ser._exact_seg_clear_pro(pcb_nk, 1, 11.0, 12.0, 13.0, 12.0, "F.Cu", 0.2, cfg_k) is False
    assert ser._exact_seg_clear_pro(pcb_nk, 2, 11.0, 12.0, 13.0, 12.0, "F.Cu", 0.2, cfg_k) is True
    # 0.05mm outside keepout edge with 0.20mm clearance + 0.10mm half-width -> blocked!
    assert ser._exact_seg_clear_pro(pcb_nk, 1, 11.0, 9.85, 13.0, 9.85, "F.Cu", 0.2, cfg_k) is False
    # 0.50mm outside keepout edge -> clear!
    assert ser._exact_seg_clear_pro(pcb_nk, 1, 11.0, 9.40, 13.0, 9.40, "F.Cu", 0.2, cfg_k) is True

    # Catch #4: board_bounds fallback + continuous segment-to-pad distance (0.199994mm graze)
    pcb_bb = _make_pcb()
    pcb_bb.nets = {1: Net(net_id=1, name="A")}
    pcb_bb.board_info.board_bounds = (0.0, 0.0, 5.0, 5.0)
    assert ser._exact_seg_clear_pro(pcb_bb, 1, 6.0, 2.0, 7.0, 2.0, "F.Cu", 0.2, cfg_k) is False
    assert ser._exact_seg_clear_pro(pcb_bb, 1, 1.0, 2.0, 4.0, 2.0, "F.Cu", 0.2, cfg_k) is True

    pcb_pad = _make_pcb()
    pcb_pad.nets = {1: Net(net_id=1, name="A"), 2: Net(net_id=2, name="B")}
    pcb_pad.pads_by_net = {2: [_make_pad(0.5, 0.399994, sx=0.2, sy=0.2, shape="circle", net_id=2, net_name="B")]}
    # True copper gap = 0.399994 - 0.10(pad) - 0.10(track) = 0.199994 < 0.20 -> MUST reject!
    assert ser._exact_seg_clear_pro(pcb_pad, 1, 0.0, 0.0, 1.0, 0.0, "F.Cu", 0.2, cfg_k) is False

    # Catch #9: zero SI cost returns empty field, forbidden layer -1 skipped as destination
    pcb_si = _make_pcb()
    pcb_si.nets = {1: Net(net_id=1, name="/CAN_RX"), 2: Net(net_id=2, name="/SW")}
    pcb_si.segments = [Segment(start_x=5.0, start_y=5.0, end_x=8.0, end_y=5.0,
                               width=0.2, layer="B.Cu", net_id=2)]
    cfg_zero = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 8.0])
    os.environ["KICAD_SI_ENFORCE_COST"] = "0"
    try:
        import env_knobs
        old_c = env_knobs.SI_ENFORCE_COST
        env_knobs.SI_ENFORCE_COST = 0.0
        try:
            f0 = si_enforce.compute_victim_si_field(pcb_si, cfg_zero, 1)
            assert len(f0) == 0, f"Expected empty SI field for zero cost, got {len(f0)}"
        finally:
            env_knobs.SI_ENFORCE_COST = old_c
    finally:
        os.environ.pop("KICAD_SI_ENFORCE_COST", None)

    # Forbidden destination layer (-1) skipped in output, while its copper STILL projects onto F.Cu!
    cfg_forb = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"], layer_costs=[1.0, -1.0])
    ff = si_enforce.compute_victim_si_field(pcb_si, cfg_forb, 1)
    assert len(ff) > 0, "B.Cu copper must still project SI field onto unshielded adjacent F.Cu"
    assert not np.any(ff[:, 0] == 1), "Forbidden B.Cu destination layer must have 0 stamped cells"
    assert np.any(ff[:, 0] == 0), "Routable F.Cu destination layer must receive adjacent B.Cu SI field"
    print("PASS test_wt2_codex_review_catches")




def test_wt2_codex_pass2_catches():
    """Regression tests for all Wave 2 Pass-2 Codex catches."""
    from routing_config import GridCoord

    cfg_k = GridRouteConfig(grid_step=0.1, track_width=0.2, clearance=0.2,
                            board_edge_clearance=0.4, layers=["F.Cu", "B.Cu"])

    # 1. Mixed-layer impedance/power retry searches at >= emitted width on EVERY layer!
    cfg_mix = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        layer_widths={"F.Cu": 0.45, "B.Cu": 0.50},
        power_net_widths={1: 0.70},  # Wait: test impedance on F.Cu=0.45, power on B.Cu=0.70
        max_probe_iterations=50, max_iterations=100,
    )
    # Override get_net_track_width to simulate F.Cu=0.45 (not power_wide on layer 0), B.Cu=0.70 (power_wide on layer 1)
    orig_gntw = cfg_mix.get_net_track_width
    cfg_mix.get_net_track_width = lambda nid, L: 0.45 if L == "F.Cu" else 0.70
    pcb_m = _make_pcb()
    pcb_m.nets = {1: Net(net_id=1, name="MIX")}
    pcb_m.pads_by_net = {1: [
        _make_pad(1.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="MIX", ref="U1"),
        _make_pad(4.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="MIX", ref="U2"),
    ]}
    coord = GridCoord(0.1)
    p1 = coord.to_grid(1.0, 1.0)
    p2 = coord.to_grid(4.0, 1.0)

    class ObsAllowAll:
        def is_blocked(self, *a): return False
        def segment_blocked(self, *a): return False
        def is_via_blocked(self, *a): return False

    class WinOnSecondRouter:
        def __init__(self):
            self.calls = []
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append(dict(kw))
            if len(self.calls) <= 2:
                return None, 10, []  # full-width probe fails
            # Short-edge retry succeeds on B.Cu!
            return [(p1[0], p1[1], 1), (p2[0], p2[1], 1)], 20, []

    w2r = WinOnSecondRouter()
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        res_m = ser._route_main_connection(
            w2r, ObsAllowAll(), cfg_mix, [(p1[0], p1[1], 0)], [(p2[0], p2[1], 0)],
            cfg_mix.track_margins_for_net(1), pcb_m, 1)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert res_m[0] is not None
    win_tm = w2r.calls[-1]["track_margin"]
    # Emit segments through _assign_wide_route_widths and verify search margin covered emitted B.Cu width!
    segs = [Segment(start_x=1.0, start_y=1.0, end_x=4.0, end_y=1.0, width=0.70, layer="B.Cu", net_id=1)]
    emitted = ser._assign_wide_route_widths(
        segs, cfg_mix, 1, ObsAllowAll(), coord, ["F.Cu", "B.Cu"],
        cfg_mix.track_margins_for_net(1), res_m[-2], res_m[-1], neck_start=True)
    # Note: with ObsAllowAll, widen-back may keep 0.70, whereas _neck_width_for_net floor is 0.50 on B.Cu
    req_bcu_margin = cfg_mix.track_margins_for_width(0.50)[1]
    assert isinstance(win_tm, (list, tuple)) and win_tm[1] >= req_bcu_margin, (
        f"B.Cu retry margin {win_tm} < required {req_bcu_margin} for emitted floor 0.50mm"
    )
    assert all(s.width >= 0.50 - 1e-9 for s in emitted)

    # 2. Custom triangular polygon pad with 0.19999mm true copper gap MUST be rejected!
    pcb_tri = _make_pcb()
    pcb_tri.nets = {1: Net(net_id=1, name="A"), 2: Net(net_id=2, name="B")}
    tri_pad = _make_pad(0.5, 0.4, sx=0.2, sy=0.2, shape="custom", net_id=2, net_name="B")
    tri_pad.polygons = [[(0.5, 0.29999), (0.6, 0.5), (0.4, 0.5)]]
    pcb_tri.pads_by_net = {2: [tri_pad]}
    assert ser._exact_seg_clear_pro(pcb_tri, 1, 0.0, 0.0, 1.0, 0.0, "F.Cu", 0.2, cfg_k) is False
    # Further away (y=0.35 apex -> 0.25mm gap > 0.20) -> accepted!
    tri_pad2 = _make_pad(0.5, 0.45, sx=0.2, sy=0.2, shape="custom", net_id=2, net_name="B")
    tri_pad2.polygons = [[(0.5, 0.35), (0.6, 0.55), (0.4, 0.55)]]
    pcb_tri2 = _make_pcb()
    pcb_tri2.nets = {1: Net(net_id=1, name="A"), 2: Net(net_id=2, name="B")}
    pcb_tri2.pads_by_net = {2: [tri_pad2]}
    assert ser._exact_seg_clear_pro(pcb_tri2, 1, 0.0, 0.0, 1.0, 0.0, "F.Cu", 0.2, cfg_k) is True

    # 3. Board-bounds fallback STILL enforces off-board rejection when cutouts exist without outer ring!
    pcb_cut = _make_pcb()
    pcb_cut.nets = {1: Net(net_id=1, name="A")}
    pcb_cut.board_info.board_bounds = (0.0, 0.0, 5.0, 5.0)
    pcb_cut.board_info.board_cutouts = [[(1.0, 1.0), (2.0, 1.0), (2.0, 2.0), (1.0, 2.0)]]
    assert ser._exact_seg_clear_pro(pcb_cut, 1, 6.0, 2.0, 7.0, 2.0, "F.Cu", 0.2, cfg_k) is False
    assert ser._exact_seg_clear_pro(pcb_cut, 1, 1.2, 1.5, 1.8, 1.5, "F.Cu", 0.2, cfg_k) is False
    assert ser._exact_seg_clear_pro(pcb_cut, 1, 3.0, 1.0, 4.0, 1.0, "F.Cu", 0.2, cfg_k) is True

    # 4. _exact_seg_clear_pro rejects 0.199994mm track graze even if _SEG_DIST_EXACT is False!
    pcb_trk = _make_pcb()
    pcb_trk.nets = {1: Net(net_id=1, name="A"), 2: Net(net_id=2, name="B")}
    pcb_trk.segments = [Segment(start_x=0.5, start_y=0.399994, end_x=0.5, end_y=1.0,
                                width=0.2, layer="F.Cu", net_id=2)]
    old_ex = ser._SEG_DIST_EXACT
    ser._SEG_DIST_EXACT = False
    try:
        assert ser._exact_seg_clear_pro(pcb_trk, 1, 0.0, 0.0, 1.0, 0.0, "F.Cu", 0.2, cfg_k) is False
    finally:
        ser._SEG_DIST_EXACT = old_ex

    # 5. 0.20mm round pad on 0.10mm grid MUST NOT accept diagonal (1,1) as a neck anchor!
    pcb_rnd = _make_pcb()
    pcb_rnd.nets = {1: Net(net_id=1, name="+5V")}
    pcb_rnd.pads_by_net = {1: [
        _make_pad(1.0, 1.0, sx=0.2, sy=0.2, shape="circle", net_id=1, net_name="+5V", ref="U1"),
        _make_pad(25.0, 1.0, sx=0.6, sy=0.6, shape="rect", net_id=1, net_name="+5V", ref="U2"),
    ]}
    cfg_rnd = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        power_net_widths={1: 0.7}, neckdown_length=2.0,
        max_probe_iterations=50, max_iterations=100,
    )
    class SpyRndRouter:
        def __init__(self): self.calls = []
        def set_neck_zone(self, m, r): pass
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append(dict(kw))
            return None, 10, []
    srr = SpyRndRouter()
    p1_g = coord.to_grid(1.0, 1.0)
    p2_g = coord.to_grid(25.0, 1.0)
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        # Source is diagonal (p1_g[0]+1, p1_g[1]+1) = 0.1414mm from 0.10mm-radius circle center -> NOT on pad!
        ser._route_main_connection(
            srr, ObsAllowAll(), cfg_rnd,
            [(p1_g[0] + 1, p1_g[1] + 1, 0)], [(p2_g[0], p2_g[1], 0)],
            cfg_rnd.track_margins_for_net(1), pcb_rnd, 1)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    nz_calls = [c for c in srr.calls if c.get("neck_anchors")]
    assert nz_calls and p1_g not in nz_calls[0]["neck_anchors"] and p2_g in nz_calls[0]["neck_anchors"]

    # 6. Backward-first probe MUST align forward_blocked / backward_blocked with fwd_iters / bwd_iters!
    class BwdFirstRouter:
        def __init__(self): self.n = 0
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.n += 1
            if self.n == 1:
                return None, 2, [(90, 0, 0)]   # first attempt ("backward")
            return None, 7, [(10, 0, 0)]       # second attempt ("forward")
    cfg_bf = GridRouteConfig(grid_step=0.1, layers=["F.Cu", "B.Cu"],
                             layer_costs=[1.0, 1.0], max_probe_iterations=500, max_iterations=1000)
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        _, _, fb, bb, _, fi, bi = ser._probe_route_with_frontier_once(
            BwdFirstRouter(), ObsAllowAll(), [(90, 0, 0)], [(10, 0, 0)], cfg_bf,
            direction_labels=("backward", "forward"))
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert fi == 7 and fb == [(10, 0, 0)], f"Logical forward mismatch: fi={fi}, fb={fb}"
    assert bi == 2 and bb == [(90, 0, 0)], f"Logical backward mismatch: bi={bi}, bb={bb}"
    print("PASS test_wt2_codex_pass2_catches")




def test_wt2_codex_pass3_catches():
    """Regression tests for all Wave 2 Pass-3 Codex catches."""
    import env_knobs
    from routing_config import GridCoord

    class ObsBlockWide:
        def is_blocked(self, *a): return False
        def segment_blocked(self, x1, y1, x2, y2, layer, margin):
            return margin > 2.5  # blocks full 0.70mm widen-back, allows narrow floor!
        def is_via_blocked(self, *a): return False

    # 1. Final fallback computes per-layer margins directly from _layer_floors ([>0, 0], NOT [>0, >0])
    cfg_fb = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        layer_widths={"F.Cu": 0.50, "B.Cu": 0.20},
        power_net_widths={1: 0.70}, neckdown_length=2.0,
        max_probe_iterations=50, max_iterations=100,
    )
    pcb_fb = _make_pcb()
    pcb_fb.nets = {1: Net(net_id=1, name="+5V")}
    pcb_fb.pads_by_net = {1: [
        _make_pad(1.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="+5V", ref="U1"),
        _make_pad(25.0, 1.0, sx=0.6, sy=0.6, net_id=1, net_name="+5V", ref="U2"),
    ]}
    coord = GridCoord(0.1)
    p1 = coord.to_grid(1.0, 1.0)
    p2 = coord.to_grid(25.0, 1.0)

    class FallbackWinRouter:
        def __init__(self): self.calls = []
        def route_with_frontier(self, obs, srcs, tgts, max_iters, **kw):
            self.calls.append(dict(kw))
            tm = kw.get("track_margin")
            # Succeed ONLY when B.Cu margin == 0.0 (floor 0.20mm)!
            if isinstance(tm, (list, tuple)) and tm[1] <= 1e-9:
                return [(p1[0], p1[1], 1), (p2[0], p2[1], 1)], 15, []
            return None, 10, []

    fwr = FallbackWinRouter()
    os.environ["KICAD_PLANAR_FIRST"] = "0"
    try:
        res_fb = ser._route_main_connection(
            fwr, ObsBlockWide(), cfg_fb, [(p1[0], p1[1], 0)], [(p2[0], p2[1], 0)],
            cfg_fb.track_margins_for_net(1), pcb_fb, 1)
    finally:
        os.environ.pop("KICAD_PLANAR_FIRST", None)
    assert res_fb[0] is not None, "Fallback must try B.Cu at its 0.20mm floor (margin 0)!"
    win_fb_tm = fwr.calls[-1]["track_margin"]
    assert win_fb_tm[0] > 1.0 and win_fb_tm[1] == 0.0
    # Emit through _assign_wide_route_widths (with ObsBlockWide blocking full 0.70mm) and verify every piece <= win margin!
    segs_fb = [Segment(start_x=1.0, start_y=1.0, end_x=25.0, end_y=1.0, width=0.70, layer="B.Cu", net_id=1)]
    em_fb = ser._assign_wide_route_widths(
        segs_fb, cfg_fb, 1, ObsBlockWide(), coord, ["F.Cu", "B.Cu"],
        cfg_fb.track_margins_for_net(1), res_fb[-2], res_fb[-1], neck_start=True)
    assert len(em_fb) > 0
    for s in em_fb:
        li = 0 if s.layer == "F.Cu" else 1
        req_m = cfg_fb.track_margins_for_width(s.width)[li]
        assert req_m <= win_fb_tm[li] + 1e-9, f"Emitted {s.width} on {s.layer} needs margin {req_m} > {win_fb_tm[li]}"

    # 2. Strict impedance (KICAD_IMPEDANCE_NECKDOWN=0) preserved on B.Cu during mixed-layer power ladder!
    cfg_imp = GridRouteConfig(
        grid_step=0.1, track_width=0.2, layers=["F.Cu", "B.Cu"],
        layer_widths={"F.Cu": 0.20, "B.Cu": 0.50},
        power_net_widths={1: 0.70}, neckdown_length=2.0,
        max_probe_iterations=50, max_iterations=100,
    )
    cfg_imp.get_net_track_width = lambda nid, L: 0.70 if L == "F.Cu" else 0.50
    old_imp = env_knobs.IMPEDANCE_NECKDOWN
    env_knobs.IMPEDANCE_NECKDOWN = False
    try:
        assert abs(ser._neck_width_for_net(cfg_imp, 1, "B.Cu") - 0.50) < 1e-9
        segs_imp = [Segment(start_x=1.0, start_y=1.0, end_x=25.0, end_y=1.0, width=0.50, layer="B.Cu", net_id=1)]
        em_imp = ser._assign_wide_route_widths(
            segs_imp, cfg_imp, 1, ObsBlockWide(), coord, ["F.Cu", "B.Cu"],
            cfg_imp.track_margins_for_net(1), False, 0.35, neck_start=True)
        assert len(em_imp) > 0 and all(abs(s.width - 0.50) < 1e-9 for s in em_imp)
    finally:
        env_knobs.IMPEDANCE_NECKDOWN = old_imp

    # 3. Off-pad 0.08mm round pad centered at (0.049, 0.049): (0,0) is 0.0293mm outside copper -> NOT anchor & NOT pad touch!
    pcb_off = _make_pcb()
    pcb_off.nets = {1: Net(net_id=1, name="+5V")}
    pcb_off.pads_by_net = {1: [
        _make_pad(0.049, 0.049, sx=0.08, sy=0.08, shape="circle", layers=["F.Cu", "*.Mask"], net_id=1, net_name="+5V", ref="U1"),
    ]}
    assert ser._point_touches_own_pad(pcb_off, 1, (0.0, 0.0, "F.Cu"), routing_layers=["F.Cu", "B.Cu"]) is False
    # 4. Non-plated pad with ['F.Cu', '*.Mask'] MUST NOT match B.Cu!
    assert ser._point_touches_own_pad(pcb_off, 1, (0.049, 0.049, "F.Cu"), routing_layers=["F.Cu", "B.Cu"]) is True
    assert ser._point_touches_own_pad(pcb_off, 1, (0.049, 0.049, "B.Cu"), routing_layers=["F.Cu", "B.Cu"]) is False
    print("PASS test_wt2_codex_pass3_catches")


if __name__ == "__main__":
    test_si_same_interface_fixes()
    test_si_negative_coord_packing()
    test_si_bidirectional_and_own_pad_exempt()
    test_turn_cost_scaling_and_2l_dir_pref()
    test_compute_pad_exit_direction()
    test_snap_terminal_octolinear_entry()
    test_power_width_ladder_and_exhaustion_guard()
    test_unrouted_pad_escape_shadows()
    test_h2h_small_rung_nameerror_fixed()
    test_codex_catches_regression()
    test_wt2_neck_zone_post_failure_and_layer_floor()
    test_wt2_exact_seg_clear_pro_npth_slots_and_keepouts()
    test_wt2_symmetry_guard_short_probe_and_full_search()
    test_wt2_pad_exit_soft_wiring_attraction_and_planar_iters()
    test_wt2_seg_foreign_seg_dist_window_and_si_layer_scale()
    test_wt2_codex_review_catches()
    test_wt2_codex_pass2_catches()
    test_wt2_codex_pass3_catches()
    print("ALL WT PRO-ROUTING TESTS PASSED")

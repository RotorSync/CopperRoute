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
    print("ALL WT PRO-ROUTING TESTS PASSED")



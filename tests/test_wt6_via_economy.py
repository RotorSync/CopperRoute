#!/usr/bin/env python3
"""Unit tests for Wave 6A Via Economy & Pro-PCB Via Discipline (incl. Codex R1 regressions)."""
import math
import os
import sys
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "py_router"))

from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Via, Zone
from routing_config import GridRouteConfig
import routing_defaults as defaults


def _make_board(layers=("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 60.0, 60.0)):
    binfo = BoardInfo(
        layers={i: l for i, l in enumerate(layers)},
        copper_layers=list(layers),
        board_bounds=bounds,
    )
    return PCBData(
        board_info=binfo,
        nets={0: Net(net_id=0, name="")},
        pads_by_net={},
        segments=[],
        vias=[],
        zones=[],
        footprints={},
    )


def _add_net(pcb, nid, name):
    pcb.nets[nid] = Net(net_id=nid, name=name)
    pcb.pads_by_net.setdefault(nid, [])


def _add_pad(pcb, ref, num, nid, x, y, sx=1.0, sy=1.0, drill=0.0,
             layers=("F.Cu",), pad_type="smd"):
    net_name = pcb.nets[nid].name if nid in pcb.nets else ""
    p = Pad(
        local_x=0.0, local_y=0.0, global_x=x, global_y=y,
        size_x=sx, size_y=sy, drill=drill,
        shape="circle", pad_type=pad_type,
        layers=list(layers), net_id=nid, net_name=net_name,
        component_ref=ref, pad_number=num,
    )
    pcb.pads_by_net.setdefault(nid, []).append(p)
    return p


def test_selective_return_via_stitcher_2l_and_4l():
    from return_via_stitcher import stitch_return_vias

    cfg_2l = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2,
        via_size=0.5, via_drill=0.3,
    )

    # 1. 2L unpoured board with GND trace -> selective mode places 0
    pcb_2l_np = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_2l_np, 1, "GND")
    _add_net(pcb_2l_np, 2, "GPIO_1")
    _add_net(pcb_2l_np, 3, "SPI_CLK")
    _add_net(pcb_2l_np, 4, "LED_STAT")
    _add_pad(pcb_2l_np, "J1", "1", 1, 5.0, 21.0, sx=1.6, sy=1.6, drill=0.8,
             layers=("*.Cu",), pad_type="thru_hole")
    pcb_2l_np.segments.append(Segment(5.0, 21.0, 45.0, 21.0, 0.3, "B.Cu", 1))
    pcb_2l_np.vias.append(Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_2l_np.vias.append(Via(x=30.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3))
    rep_np = stitch_return_vias(pcb_2l_np, cfg_2l, [], selective=True)
    assert rep_np["placed"] == 0, f"Unpoured 2L board must not get dead-end return vias: {rep_np}"

    # 2. 2L single-pour (B.Cu only) -> selective mode places 0
    pcb_2l_1p = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_2l_1p, 1, "GND")
    _add_net(pcb_2l_1p, 2, "GPIO_1")
    _add_net(pcb_2l_1p, 3, "SPI_CLK")
    _add_net(pcb_2l_1p, 4, "LED_STAT")
    _add_pad(pcb_2l_1p, "J1", "1", 1, 5.0, 5.0, sx=1.6, sy=1.6, drill=0.8,
             layers=("*.Cu",), pad_type="thru_hole")
    pcb_2l_1p.zones.append(Zone(
        net_id=1, net_name="GND", layer="B.Cu",
        polygon=[(1.0, 1.0), (59.0, 1.0), (59.0, 59.0), (1.0, 59.0)], clearance=0.2,
    ))
    pcb_2l_1p.vias.append(Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_2l_1p.vias.append(Via(x=30.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3))
    rep_1p = stitch_return_vias(pcb_2l_1p, cfg_2l, [], selective=True)
    assert rep_1p["placed"] == 0, f"Single-pour 2L board must not get dead-end return vias: {rep_1p}"

    # 3. 2L disjoint F.Cu + B.Cu pours (Codex R1 #3): clock via near ONLY F.Cu pour must place 0!
    pcb_disj = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_disj, 1, "GND")
    _add_net(pcb_disj, 2, "SPI_CLK")
    _add_net(pcb_disj, 3, "GPIO_1")
    _add_net(pcb_disj, 4, "GPIO_2")
    _add_pad(pcb_disj, "J1", "1", 1, 5.0, 5.0, sx=1.6, sy=1.6, drill=0.8,
             layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_disj, "J2", "1", 1, 50.0, 50.0, sx=1.6, sy=1.6, drill=0.8,
             layers=("*.Cu",), pad_type="thru_hole")
    pcb_disj.zones.append(Zone(
        net_id=1, net_name="GND", layer="F.Cu",
        polygon=[(1.0, 1.0), (25.0, 1.0), (25.0, 25.0), (1.0, 25.0)], clearance=0.2,
    ))
    pcb_disj.zones.append(Zone(
        net_id=1, net_name="GND", layer="B.Cu",
        polygon=[(35.0, 35.0), (59.0, 35.0), (59.0, 59.0), (35.0, 59.0)], clearance=0.2,
    ))
    pcb_disj.vias.append(Via(x=15.0, y=15.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    rep_disj = stitch_return_vias(pcb_disj, cfg_2l, [], selective=True)
    assert rep_disj["placed"] == 0, f"Disjoint 2L pours must NOT stitch single-side hit (Codex #3): {rep_disj}"

    # 4. 2L overlapping dual-pour (F.Cu + B.Cu) -> stitches HS net (SPI_CLK), skips slow nets
    pcb_2l_2p = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_2l_2p, 1, "GND")
    _add_net(pcb_2l_2p, 2, "GPIO_1")
    _add_net(pcb_2l_2p, 3, "SPI_CLK")
    _add_net(pcb_2l_2p, 4, "LED_CLK_BLINK")
    _add_pad(pcb_2l_2p, "J1", "1", 1, 5.0, 5.0, sx=1.6, sy=1.6, drill=0.8,
             layers=("*.Cu",), pad_type="thru_hole")
    for L in ("F.Cu", "B.Cu"):
        pcb_2l_2p.zones.append(Zone(
            net_id=1, net_name="GND", layer=L,
            polygon=[(1.0, 1.0), (59.0, 1.0), (59.0, 59.0), (1.0, 59.0)], clearance=0.2,
        ))
    pcb_2l_2p.vias.append(Via(x=15.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_2l_2p.vias.append(Via(x=30.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3))
    pcb_2l_2p.vias.append(Via(x=45.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=4))
    rep_2p = stitch_return_vias(pcb_2l_2p, cfg_2l, [], selective=True)
    assert rep_2p["placed"] == 1 and len(rep_2p["segments"]) == 0, f"Expected 1 pour-connected HS stitch: {rep_2p}"
    assert math.hypot(rep_2p["vias"][0].x - 30.0, rep_2p["vias"][0].y - 20.0) <= 2.0

    # 5. 4L unpoured board -> stitches HS/clock/diff-pair only, shared cluster via
    cfg_4l = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], track_width=0.2, clearance=0.2,
        via_size=0.5, via_drill=0.3,
    )
    pcb_4l = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb_4l, 1, "GND")
    _add_net(pcb_4l, 2, "GPIO_2")
    _add_net(pcb_4l, 3, "ETH_RMII_CLK")
    _add_net(pcb_4l, 4, "USB_D+")
    _add_net(pcb_4l, 5, "USB_D-")
    _add_pad(pcb_4l, "J1", "1", 1, 5.0, 21.0, sx=1.6, sy=1.6, drill=0.8,
             layers=("*.Cu",), pad_type="thru_hole")
    pcb_4l.segments.append(Segment(5.0, 21.0, 50.0, 21.0, 0.3, "In1.Cu", 1))
    pcb_4l.vias.append(Via(x=15.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_4l.vias.append(Via(x=30.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3))
    pcb_4l.vias.append(Via(x=40.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=4))
    pcb_4l.vias.append(Via(x=41.2, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=5))
    rep_4l = stitch_return_vias(pcb_4l, cfg_4l, [], selective=True)
    assert rep_4l["placed"] == 2, f"Expected 2 shared HS return vias (CLK + shared USB pair), got {rep_4l}"

    # 6. Env override KICAD_RETURN_VIA_SELECTIVE=0 restores legacy full stitching
    with mock.patch.dict(os.environ, {"KICAD_RETURN_VIA_SELECTIVE": "0"}):
        rep_leg = stitch_return_vias(pcb_2l_np, cfg_2l, [])
        assert rep_leg["placed"] == 2, f"Env override=0 should stitch both vias: {rep_leg}"

    print("PASS test_selective_return_via_stitcher_2l_and_4l")


def test_high_speed_classifier_explicit_rules_and_leaf_names():
    """Codex R1 #5 & #6: net_layer_widths, keep_away string rules, TXP/TXN, sheet leaf names."""
    from return_via_stitcher import _build_high_speed_net_ids

    pcb = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb, 1, "GND")
    _add_net(pcb, 2, "TXP")
    _add_net(pcb, 3, "TXN")
    _add_net(pcb, 4, "/USB/RESET")
    _add_net(pcb, 5, "/LED/REFCLK")
    _add_net(pcb, 6, "HOT")
    _add_net(pcb, 7, "QUIET")
    _add_net(pcb, 8, "IMP_50")
    cfg = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        net_layer_widths={8: {"F.Cu": 0.2}},
        keep_away=("HOT:QUIET:0.5",),
    )
    hs = _build_high_speed_net_ids(pcb, cfg)
    assert 2 in hs and 3 in hs, f"TXP/TXN diff pair missed: {hs}"
    assert 4 not in hs, f"/USB/RESET sheet prefix falsely classified as HS: {hs}"
    assert 5 in hs, f"/LED/REFCLK leaf clock missed due to /LED/ sheet prefix: {hs}"
    assert 6 in hs and 7 in hs, f"keep_away string rule nets missed: {hs}"
    assert 8 in hs, f"net_layer_widths controlled-impedance net missed: {hs}"
    print("PASS test_high_speed_classifier_explicit_rules_and_leaf_names")


def test_net_cycle_rank_and_topology_edge_cases():
    """Codex R1 #4: T-junction U-loop, SMD-pad join, blind via, short <tol segment."""
    from via_reduce import net_cycle_rank, copper_component_count

    layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    p1 = Pad(local_x=0, local_y=0, global_x=0.0, global_y=0.0, size_x=1.0, size_y=1.0,
             shape="circle", pad_type="thru_hole", layers=["*.Cu"], net_id=1, net_name="S",
             component_ref="J1", pad_number="1", drill=0.6)
    p2 = Pad(local_x=0, local_y=0, global_x=10.0, global_y=0.0, size_x=1.0, size_y=1.0,
             shape="circle", pad_type="thru_hole", layers=["*.Cu"], net_id=1, net_name="S",
             component_ref="J2", pad_number="1", drill=0.6)
    s1 = Segment(0.0, 0.0, 5.0, 0.0, 0.2, "F.Cu", 1)
    s2 = Segment(5.0, 0.0, 10.0, 0.0, 0.2, "B.Cu", 1)
    v1 = Via(x=5.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    assert net_cycle_rank([s1, s2], [v1], [p1, p2], layers) == 0

    # Parallel B.Cu segment closes loop through TH pad p1
    s_loop = Segment(0.0, 0.0, 5.0, 0.0, 0.2, "B.Cu", 1)
    assert net_cycle_rank([s1, s2, s_loop], [v1], [p1, p2], layers) == 1

    # U-shaped trace with both ends landing on interior of unsplit straight trace -> rank 1!
    trunk = Segment(0.0, 0.0, 10.0, 0.0, 0.2, "F.Cu", 1)
    u1 = Segment(2.0, 0.0, 2.0, 3.0, 0.2, "F.Cu", 1)
    u2 = Segment(2.0, 3.0, 8.0, 3.0, 0.2, "F.Cu", 1)
    u3 = Segment(8.0, 3.0, 8.0, 0.0, 0.2, "F.Cu", 1)
    assert net_cycle_rank([trunk, u1, u2, u3], [], [], layers) == 1, "Unsplit T-junction U-loop missed!"

    # Nonzero segment shorter than tol (0.03mm) must NOT be counted as self-loop
    s_tiny = Segment(0.0, 0.0, 0.03, 0.0, 0.2, "F.Cu", 1)
    assert net_cycle_rank([s_tiny], [], [], layers) == 0, "Tiny <tol segment falsely flagged as self-loop!"

    # Blind via F.Cu..In1.Cu must NOT bridge F.Cu to B.Cu
    v_blind = Via(x=5.0, y=0.0, size=0.5, drill=0.3, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="blind")
    assert copper_component_count([s1, s2], [v_blind], [], layers) == 2, "Blind via wrongly bridged B.Cu!"

    print("PASS test_net_cycle_rank_and_topology_edge_cases")


def test_via_reduce_safety_gates_codex_r1():
    """Codex R1 #1, #2, #7, #8: foreign pour veto, padless ring preservation, layer_cost gate, max_rounds=0."""
    from pcb_modification import eliminate_redundant_layer_hops

    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
        clearance=0.15, via_cost=250, board_edge_clearance=0.2,
    )

    # 1. TH-pad via leaf absorption works on open F.Cu
    pcb = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb, 1, "SIG")
    _add_pad(pcb, "J1", "1", 1, 10.0, 20.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb, "U1", "1", 1, 25.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb, "U2", "1", 1, 10.0, 35.0, 0.8, 0.8, layers=("B.Cu",))
    sb_main = Segment(10.0, 20.0, 10.0, 35.0, 0.2, "B.Cu", 1)
    sb_leaf = Segment(10.0, 20.0, 13.0, 20.0, 0.2, "B.Cu", 1)
    sf_run = Segment(13.0, 20.0, 25.0, 20.0, 0.2, "F.Cu", 1)
    v1 = Via(x=13.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb.segments.extend([sb_main, sb_leaf, sf_run])
    pcb.vias.append(v1)
    res = [{"net_id": 1, "new_segments": [sb_main, sb_leaf, sf_run], "new_vias": [v1]}]
    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(res, pcb, {1}, clearance=0.15, config=cfg)
    assert vias_rm == 1 and len(pcb.vias) == 0, f"TH-pad via leaf should be absorbed: {hops}/{vias_rm}"

    # 2. Codex R1 #1: TH-pad leaf absorption MUST NOT cut into a destination F.Cu pour even if src is poured!
    pcb_cut = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_cut, 1, "SIG")
    _add_net(pcb_cut, 2, "GND")
    _add_pad(pcb_cut, "J1", "1", 1, 10.0, 20.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_cut, "U1", "1", 1, 25.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_cut, "U2", "1", 1, 10.0, 35.0, 0.8, 0.8, layers=("B.Cu",))
    pcb_cut.zones.append(Zone(net_id=2, net_name="GND", layer="B.Cu",
                              polygon=[(8.0, 18.0), (15.0, 18.0), (15.0, 22.0), (8.0, 22.0)], clearance=0.2))
    pcb_cut.zones.append(Zone(net_id=2, net_name="GND", layer="F.Cu",
                              polygon=[(11.0, 15.0), (12.0, 15.0), (12.0, 25.0), (11.0, 25.0)], clearance=0.2))
    sb_m2 = Segment(10.0, 20.0, 10.0, 35.0, 0.2, "B.Cu", 1)
    sb_l2 = Segment(10.0, 20.0, 13.0, 20.0, 0.2, "B.Cu", 1)
    sf_r2 = Segment(13.0, 20.0, 25.0, 20.0, 0.2, "F.Cu", 1)
    v_c = Via(x=13.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_cut.segments.extend([sb_m2, sb_l2, sf_r2])
    pcb_cut.vias.append(v_c)
    res_c = [{"net_id": 1, "new_segments": [sb_m2, sb_l2, sf_r2], "new_vias": [v_c]}]
    _, vias_cut, _, _, _, _ = eliminate_redundant_layer_hops(res_c, pcb_cut, {1}, clearance=0.15, config=cfg)
    assert vias_cut == 0 and len(pcb_cut.vias) == 1, "Codex #1: TH-leaf must not cut destination F.Cu pour!"

    # 3. Codex R1 #2: Close-via consolidation must NOT disconnect a retained padless B.Cu ring!
    pcb_ring = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_ring, 1, "SIG")
    _add_pad(pcb_ring, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_ring, "U2", "1", 1, 30.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_ring, "U3", "1", 1, 20.0, 15.0, 0.8, 0.8, layers=("B.Cu",))
    sf_1 = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 1)
    sf_2 = Segment(20.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1)
    sf_3 = Segment(22.0, 20.0, 30.0, 20.0, 0.2, "F.Cu", 1)
    sb_k = Segment(20.0, 20.0, 20.0, 15.0, 0.2, "B.Cu", 1)
    # Retained input closed ring attached ONLY to vb at (22, 20)
    r1 = Segment(22.0, 20.0, 24.0, 20.0, 0.2, "B.Cu", 1)
    r2 = Segment(24.0, 20.0, 24.0, 22.0, 0.2, "B.Cu", 1)
    r3 = Segment(24.0, 22.0, 22.0, 22.0, 0.2, "B.Cu", 1)
    r4 = Segment(22.0, 22.0, 22.0, 20.0, 0.2, "B.Cu", 1)
    va_r = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    vb_r = Via(x=22.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_ring.segments.extend([sf_1, sf_2, sf_3, sb_k, r1, r2, r3, r4])
    pcb_ring.vias.extend([va_r, vb_r])
    # Block B.Cu between va_r and vb_r with a foreign segment so 0-bridge is the only option
    _add_net(pcb_ring, 2, "BLK")
    pcb_ring.segments.append(Segment(21.0, 18.0, 21.0, 22.0, 0.3, "B.Cu", 2))
    res_r = [{"net_id": 1, "new_segments": [sf_1, sf_2, sf_3, sb_k], "new_vias": [va_r, vb_r]}]
    _, vias_r, _, _, _, _ = eliminate_redundant_layer_hops(
        res_r, pcb_ring, {1}, clearance=0.15, keep_input_copper=True, config=cfg)
    assert vias_r == 0 and len(pcb_ring.vias) == 2, f"Codex #2: disconnected retained padless ring! vias_r={vias_r}"

    # 4. Codex R1 #7 & #8: High B.Cu layer_cost [1, 10000] must veto F.Cu->B.Cu bridge;
    #    and max_rounds=0 must be a strict no-op!
    pcb_lc = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_lc, 1, "SIG")
    _add_pad(pcb_lc, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_lc, "U2", "1", 1, 30.0, 20.0, 0.8, 0.8, layers=("B.Cu",))
    _add_pad(pcb_lc, "U3", "1", 1, 20.0, 35.0, 0.8, 0.8, layers=("B.Cu",))
    sfa = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 1)
    sfb = Segment(20.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1)
    sba = Segment(20.0, 20.0, 20.0, 35.0, 0.2, "B.Cu", 1)
    sbb = Segment(22.0, 20.0, 30.0, 20.0, 0.2, "B.Cu", 1)
    va_l = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    vb_l = Via(x=22.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_lc.segments.extend([sfa, sfb, sba, sbb])
    pcb_lc.vias.extend([va_l, vb_l])
    res_lc = [{"net_id": 1, "new_segments": [sfa, sfb, sba, sbb], "new_vias": [va_l, vb_l]}]
    cfg_hi = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 10000.0],
                             clearance=0.15, via_cost=250, board_edge_clearance=0.2)
    _, vias_hi, _, _, _, _ = eliminate_redundant_layer_hops(res_lc, pcb_lc, {1}, clearance=0.15, config=cfg_hi)
    assert vias_hi == 0 and len(pcb_lc.vias) == 2, "Codex #7: must not add B.Cu bridge when B.Cu cost=10000!"

    # max_rounds=0 must be a strict no-op even on equal-cost 4L consolidation
    cfg_4eq = GridRouteConfig(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                              layer_costs=[1.0, 1.0, 1.0, 1.0], clearance=0.15, via_cost=250)
    _, vias_mr0, _, _, _, _ = eliminate_redundant_layer_hops(
        res_lc, pcb_lc, {1}, clearance=0.15, max_rounds=0, config=cfg_4eq)
    assert vias_mr0 == 0 and len(pcb_lc.vias) == 2, "Codex #8: max_rounds=0 must be a no-op!"

    print("PASS test_via_reduce_safety_gates_codex_r1")


def test_via_cost_defaults_and_scaling():
    cfg = GridRouteConfig()
    assert cfg.via_cost == defaults.VIA_COST
    assert cfg.via_cost >= 150
    c01 = GridRouteConfig(grid_step=0.1, via_cost=defaults.VIA_COST).via_cost_units()
    c05 = GridRouteConfig(grid_step=0.05, via_cost=defaults.VIA_COST).via_cost_units()
    assert c05 == 2 * c01
    print("PASS test_via_cost_defaults_and_scaling")


def test_codex_r2_regressions():
    """Verify all 6 Codex Round 2 findings stay permanently fixed."""
    from return_via_stitcher import stitch_return_vias
    from via_reduce import net_cycle_rank
    from pcb_modification import eliminate_redundant_layer_hops

    layers_4l = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]

    # 1. R2 P2 #4: Copper-width U-loop (0.20mm U-trace ends 0.09mm from 0.20mm trunk -> rank 1!)
    trunk = Segment(0.0, 0.0, 10.0, 0.0, 0.2, "F.Cu", 1)
    u1 = Segment(2.0, 0.09, 2.0, 3.0, 0.2, "F.Cu", 1)
    u2 = Segment(2.0, 3.0, 8.0, 3.0, 0.2, "F.Cu", 1)
    u3 = Segment(8.0, 3.0, 8.0, 0.09, 0.2, "F.Cu", 1)
    assert net_cycle_rank([trunk, u1, u2, u3], [], [], layers_4l, tol=0.02) == 1, "R2 #4: copper-width U-loop missed!"

    # 2. R2 P1 #2: Shifted ring 0.33mm from via center (r=0.25 + hw=0.10 = 0.35mm overlap) stays connected!
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
                          clearance=0.15, via_cost=250, board_edge_clearance=0.2)
    pcb_r = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_r, 1, "SIG")
    _add_net(pcb_r, 2, "BLK")
    _add_pad(pcb_r, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_r, "U2", "1", 1, 30.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_r, "U3", "1", 1, 20.0, 15.0, 0.8, 0.8, layers=("B.Cu",))
    sf1 = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 1)
    sf2 = Segment(20.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1)
    sf3 = Segment(22.0, 20.0, 30.0, 20.0, 0.2, "F.Cu", 1)
    sbk = Segment(20.0, 20.0, 20.0, 15.0, 0.2, "B.Cu", 1)
    # Ring shifted +0.33mm in X from vb=(22.0, 20.0) -> overlaps via copper!
    r1 = Segment(22.33, 20.0, 24.33, 20.0, 0.2, "B.Cu", 1)
    r2 = Segment(24.33, 20.0, 24.33, 22.0, 0.2, "B.Cu", 1)
    r3 = Segment(24.33, 22.0, 22.33, 22.0, 0.2, "B.Cu", 1)
    r4 = Segment(22.33, 22.0, 22.33, 20.0, 0.2, "B.Cu", 1)
    va = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    vb = Via(x=22.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_r.segments.extend([sf1, sf2, sf3, sbk, r1, r2, r3, r4,
                           Segment(21.0, 18.0, 21.0, 22.0, 0.3, "B.Cu", 2)])
    pcb_r.vias.extend([va, vb])
    res_r = [{"net_id": 1, "new_segments": [sf1, sf2, sf3, sbk], "new_vias": [va, vb]}]
    _, vias_r, _, _, _, _ = eliminate_redundant_layer_hops(
        res_r, pcb_r, {1}, clearance=0.15, keep_input_copper=True, config=cfg)
    assert vias_r == 0 and len(pcb_r.vias) == 2, "R2 P1 #2: edge-touching ring disconnected!"

    # 3. R2 P1 #1: Ordinary 2-via hop must NOT cut a narrow destination F.Cu pour strip even if src is poured
    pcb_h = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_h, 1, "SIG")
    _add_net(pcb_h, 2, "GND")
    _add_pad(pcb_h, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_h, "U2", "1", 1, 25.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    sfa = Segment(10.0, 20.0, 15.0, 20.0, 0.2, "F.Cu", 1)
    sbm = Segment(15.0, 20.0, 20.0, 20.0, 0.2, "B.Cu", 1)
    sfb = Segment(20.0, 20.0, 25.0, 20.0, 0.2, "F.Cu", 1)
    v1 = Via(x=15.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v2 = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_h.segments.extend([sfa, sbm, sfb])
    pcb_h.vias.extend([v1, v2])
    pcb_h.zones.append(Zone(net_id=2, net_name="GND", layer="B.Cu",
                            polygon=[(14.0, 18.0), (21.0, 18.0), (21.0, 22.0), (14.0, 22.0)], clearance=0.2))
    pcb_h.zones.append(Zone(net_id=2, net_name="GND", layer="F.Cu",
                            polygon=[(17.0, 5.0), (18.0, 5.0), (18.0, 35.0), (17.0, 35.0)], clearance=0.2))
    res_h = [{"net_id": 1, "new_segments": [sfa, sbm, sfb], "new_vias": [v1, v2]}]
    _, vias_h, _, _, _, _ = eliminate_redundant_layer_hops(res_h, pcb_h, {1}, clearance=0.15, config=cfg)
    assert vias_h == 0 and len(pcb_h.vias) == 2, "R2 P1 #1: ordinary hop cut destination F.Cu pour strip!"

    # 4. R2 P2: Selective 4L stitching must skip slow GPIO via whose segments stay on a single layer
    pcb_4s = _make_board(tuple(layers_4l))
    for i, nm in [(1, "GND"), (2, "GPIO_1"), (3, "LED"), (4, "AUX")]:
        _add_net(pcb_4s, i, nm)
    _add_pad(pcb_4s, "J1", "1", 1, 5.0, 5.0, sx=1.6, sy=1.6, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    for ly in ("In1.Cu", "B.Cu"):
        pcb_4s.zones.append(Zone(net_id=1, net_name="GND", layer=ly,
                                 polygon=[(1.0, 1.0), (59.0, 1.0), (59.0, 59.0), (1.0, 59.0)], clearance=0.2))
    pcb_4s.vias.append(Via(x=15.0, y=15.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
    pcb_4s.segments.extend([Segment(9.0, 15.0, 15.0, 15.0, 0.2, "F.Cu", 2),
                            Segment(15.0, 15.0, 20.0, 15.0, 0.2, "F.Cu", 2)])
    rep_4s = stitch_return_vias(pcb_4s, GridRouteConfig(layers=layers_4l), [], selective=True)
    assert rep_4s["placed"] == 0, f"R2 P2: single-layer slow GPIO via must not be stitched: {rep_4s}"

    print("PASS test_codex_r2_regressions")


if __name__ == "__main__":
    test_selective_return_via_stitcher_2l_and_4l()
    test_high_speed_classifier_explicit_rules_and_leaf_names()
    test_net_cycle_rank_and_topology_edge_cases()
    test_via_reduce_safety_gates_codex_r1()
    test_via_cost_defaults_and_scaling()
    test_codex_r2_regressions()
    print("ALL WT6 VIA ECONOMY TESTS PASSED")

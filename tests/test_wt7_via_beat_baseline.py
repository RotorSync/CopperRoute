"""Wave 7C Via-Economy Finisher unit tests (incl. Codex Round 1 regression guards).

Covers:
1. Unpoured 2L TH-rich & B.Cu-SMD-dominant adaptive effective layer costs
   (and strict preservation of poured 2L boards, non-2L stackups with 2
   selected layers, and explicit caller layer_costs).
2. Bilateral unpoured-2L hop collapse, steep-cost/pour vetoes, and
   `flatten_via_branches` multi-via branch flattening with non-anchor pad
   interior, single-supported via, destination layer-width, and remote-pour
   safety gates.
3. 4L cross-layer through-via consolidation (both symmetric and asymmetric
   blind-via -> through-via merging).
4. `VIA_COST` default parity between `routing_defaults` and `GridRouteConfig`.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

import routing_defaults as defaults
from kicad_parser import (
    BoardInfo,
    Net,
    PCBData,
    Pad,
    Segment,
    Via,
    Zone,
)
from routing_config import GridRouteConfig


def _make_board(layers=("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 80.0, 60.0)):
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


def _add_net(pcb, net_id, name):
    pcb.nets[net_id] = Net(net_id=net_id, name=name)
    pcb.pads_by_net.setdefault(net_id, [])


def _add_pad(pcb, ref, num, net_id, x, y, sx=0.8, sy=0.8, drill=0.0,
             layers=("F.Cu",), pad_type="smd"):
    net_name = pcb.nets[net_id].name if net_id in pcb.nets else ""
    p = Pad(
        local_x=0.0, local_y=0.0, global_x=x, global_y=y,
        size_x=sx, size_y=sy, drill=drill,
        shape="circle" if drill > 0 else "rect", pad_type=pad_type,
        layers=list(layers), net_id=net_id, net_name=net_name,
        component_ref=ref, pad_number=num,
    )
    pcb.pads_by_net.setdefault(net_id, []).append(p)
    return p


def test_unpoured_2l_adaptive_layer_costs_and_safety_gates():
    from single_ended_routing import _effective_layer_costs

    # 1. Unpoured 2L TH-rich board (100% TH, default [1.0, 3.0]) -> B.Cu softened below 3000
    pcb_th = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_th, 1, "SIG1")
    for i in range(6):
        _add_pad(pcb_th, "J1", str(i + 1), 1, 10.0 + i * 2.54, 10.0, 1.4, 1.4,
                 drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    cfg_def = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0])
    # Default keeps [1000, 3000] to prevent routing-time TH box-ins; opt-in env softens B.Cu
    assert _effective_layer_costs(pcb_th, cfg_def, 1) == [1000, 3000]
    os.environ["KICAD_UNPOURED_2L_BCU_COST"] = "1.8"
    os.environ["KICAD_FLIP_BSMD_2L"] = "1"
    try:
        lc_th = _effective_layer_costs(pcb_th, cfg_def, 1)
        assert lc_th[0] == 1000 and 1000 < lc_th[1] < 3000, f"Expected softened B.Cu on unpoured TH 2L: {lc_th}"

        # 2. Poured 2L board (GND pour on B.Cu) -> MUST NOT soften B.Cu!
        pcb_poured = _make_board(("F.Cu", "B.Cu"))
        _add_net(pcb_poured, 1, "SIG1")
        _add_net(pcb_poured, 2, "GND")
        for i in range(6):
            _add_pad(pcb_poured, "J1", str(i + 1), 1, 10.0 + i * 2.54, 10.0, 1.4, 1.4,
                     drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
        pcb_poured.zones.append(Zone(
            net_id=2, net_name="GND", layer="B.Cu",
            polygon=[(0.0, 0.0), (80.0, 0.0), (80.0, 60.0), (0.0, 60.0)],
            clearance=0.2,
        ))
        lc_poured = _effective_layer_costs(pcb_poured, cfg_def, 1)
        assert lc_poured == [1000, 3000], f"Poured 2L board must keep [1000, 3000]: {lc_poured}"

        # 3. Explicit non-default caller layer_costs (e.g. [1.0, 8.0] or [1.0, -1]) -> untouched!
        cfg_exp = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 8.0])
        assert _effective_layer_costs(pcb_th, cfg_exp, 1) == [1000, 8000]
        cfg_forb = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, -1.0])
        assert _effective_layer_costs(pcb_th, cfg_forb, 1)[1] < 0

        # 4. Unpoured 2L B.Cu-SMD-dominant board (>=20 B_SMD, 0 F_SMD) -> flips primary to B.Cu!
        pcb_bsmd = _make_board(("F.Cu", "B.Cu"))
        _add_net(pcb_bsmd, 1, "SIG1")
        for i in range(24):
            _add_pad(pcb_bsmd, "U1", str(i + 1), 1, 10.0 + (i % 8) * 2.0, 10.0 + (i // 8) * 4.0,
                     0.8, 0.8, layers=("B.Cu",), pad_type="smd")
        lc_bsmd = _effective_layer_costs(pcb_bsmd, cfg_def, 1)
        assert lc_bsmd[1] == 1000 and 1000 < lc_bsmd[0] < 3000, f"Expected flipped B.Cu primary: {lc_bsmd}"

        # 5. Pure F.Cu SMD board (0% TH, 0 B_SMD) -> stays [1000, 3000]!
        pcb_fsmd = _make_board(("F.Cu", "B.Cu"))
        _add_net(pcb_fsmd, 1, "SIG1")
        for i in range(10):
            _add_pad(pcb_fsmd, "U1", str(i + 1), 1, 10.0 + i * 2.0, 10.0,
                     0.8, 0.8, layers=("F.Cu",), pad_type="smd")
        lc_fsmd = _effective_layer_costs(pcb_fsmd, cfg_def, 1)
        assert lc_fsmd == [1000, 3000], f"Pure F.Cu SMD board should keep [1000, 3000]: {lc_fsmd}"

        # 6. Codex R1 P2 #8: 4L physical stackup with 2 selected layers ['In1.Cu', 'B.Cu'] -> NEVER rewrite!
        pcb_4l = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
        _add_net(pcb_4l, 1, "SIG1")
        for i in range(6):
            _add_pad(pcb_4l, "J1", str(i + 1), 1, 10.0 + i * 2.54, 10.0, 1.4, 1.4,
                     drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
        cfg_sub = GridRouteConfig(layers=["In1.Cu", "B.Cu"], layer_costs=[1.0, 3.0])
        assert _effective_layer_costs(pcb_4l, cfg_sub, 1) == [1000, 3000], "Must not rewrite non-2L subset!"
        cfg_sub_fb = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0])
        assert _effective_layer_costs(pcb_4l, cfg_sub_fb, 1) == [1000, 3000], "Must not rewrite 4L physical board!"
    finally:
        os.environ.pop("KICAD_UNPOURED_2L_BCU_COST", None)
        os.environ.pop("KICAD_FLIP_BSMD_2L", None)
    print("PASS test_unpoured_2l_adaptive_layer_costs_and_safety_gates")


def test_bilateral_unpoured_2l_hop_collapse_and_pour_veto():
    from pcb_modification import eliminate_redundant_layer_hops

    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
        clearance=0.15, via_cost=defaults.VIA_COST, board_edge_clearance=0.2,
    )

    # 1. Unpoured 2L TH-to-TH net with 1-via F.Cu->B.Cu transition -> collapses to B.Cu, 0 vias!
    pcb = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb, 1, "TH_NET")
    _add_net(pcb, 2, "BLK_F")
    _add_pad(pcb, "J1", "1", 1, 10.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb, "J2", "1", 1, 24.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb.segments.append(Segment(18.0, 10.0, 18.0, 30.0, 0.3, "F.Cu", 2))
    sf = Segment(10.0, 20.0, 14.0, 20.0, 0.25, "F.Cu", 1)
    sb = Segment(14.0, 20.0, 24.0, 20.0, 0.25, "B.Cu", 1)
    v1 = Via(x=14.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb.segments.extend([sf, sb])
    pcb.vias.append(v1)
    res = [{"net_id": 1, "new_segments": [sf, sb], "new_vias": [v1]}]
    hops, v_rm, _, _, _, _ = eliminate_redundant_layer_hops(res, pcb, {1}, clearance=0.15, config=cfg)
    assert v_rm == 1 and len(pcb.vias) == 0, f"Unpoured 2L F.Cu->B.Cu collapse failed: hops={hops} v_rm={v_rm}"

    # 2. Same topology WITH a B.Cu GND pour -> MUST VETO F.Cu->B.Cu collapse!
    pcb_p = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_p, 1, "TH_NET")
    _add_net(pcb_p, 2, "BLK_F")
    _add_net(pcb_p, 3, "GND")
    _add_pad(pcb_p, "J1", "1", 1, 10.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_p, "J2", "1", 1, 24.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb_p.zones.append(Zone(
        net_id=3, net_name="GND", layer="B.Cu",
        polygon=[(5.0, 10.0), (30.0, 10.0), (30.0, 30.0), (5.0, 30.0)],
        clearance=0.2,
    ))
    pcb_p.segments.append(Segment(18.0, 10.0, 18.0, 30.0, 0.3, "F.Cu", 2))
    sf2 = Segment(10.0, 20.0, 14.0, 20.0, 0.25, "F.Cu", 1)
    sb2 = Segment(14.0, 20.0, 24.0, 20.0, 0.25, "B.Cu", 1)
    v2 = Via(x=14.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_p.segments.extend([sf2, sb2])
    pcb_p.vias.append(v2)
    res_p = [{"net_id": 1, "new_segments": [sf2, sb2], "new_vias": [v2]}]
    _, v_rm_p, _, _, _, _ = eliminate_redundant_layer_hops(res_p, pcb_p, {1}, clearance=0.15, config=cfg)
    assert v_rm_p == 0 and len(pcb_p.vias) == 1, f"Poured B.Cu must veto F.Cu->B.Cu collapse: v_rm={v_rm_p}"

    # 3. Steep explicit layer_costs [1.0, 10.0] -> MUST VETO F.Cu->B.Cu collapse!
    cfg_steep = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 10.0],
        clearance=0.15, via_cost=defaults.VIA_COST, board_edge_clearance=0.2,
    )
    pcb_s = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_s, 1, "TH_NET")
    _add_net(pcb_s, 2, "BLK_F")
    _add_pad(pcb_s, "J1", "1", 1, 10.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_s, "J2", "1", 1, 24.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb_s.segments.append(Segment(18.0, 10.0, 18.0, 30.0, 0.3, "F.Cu", 2))
    sf3 = Segment(10.0, 20.0, 14.0, 20.0, 0.25, "F.Cu", 1)
    sb3 = Segment(14.0, 20.0, 24.0, 20.0, 0.25, "B.Cu", 1)
    v3 = Via(x=14.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_s.segments.extend([sf3, sb3])
    pcb_s.vias.append(v3)
    res_s = [{"net_id": 1, "new_segments": [sf3, sb3], "new_vias": [v3]}]
    _, v_rm_s, _, _, _, _ = eliminate_redundant_layer_hops(res_s, pcb_s, {1}, clearance=0.15, config=cfg_steep)
    assert v_rm_s == 0 and len(pcb_s.vias) == 1, f"Steep layer_costs=[1, 10] must veto F.Cu->B.Cu: v_rm={v_rm_s}"
    print("PASS test_bilateral_unpoured_2l_hop_collapse_and_pour_veto")


def test_flatten_via_branches_and_codex_r1_safety_gates():
    from pcb_modification import eliminate_redundant_layer_hops

    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
        clearance=0.15, via_cost=defaults.VIA_COST, board_edge_clearance=0.2,
    )

    # 1. 2-via hop boxed on F.Cu collapses around obstacle to 0 vias
    pcb = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb, 1, "SIG")
    _add_net(pcb, 2, "BLK")
    _add_pad(pcb, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb, "U2", "1", 1, 22.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    pcb.segments.append(Segment(16.0, 17.0, 16.0, 21.5, 0.4, "F.Cu", 2))
    s1 = Segment(10.0, 20.0, 14.0, 20.0, 0.2, "F.Cu", 1)
    s2 = Segment(14.0, 20.0, 18.0, 20.0, 0.2, "B.Cu", 1)
    s3 = Segment(18.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1)
    v1 = Via(x=14.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v2 = Via(x=18.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb.segments.extend([s1, s2, s3])
    pcb.vias.extend([v1, v2])
    res = [{"net_id": 1, "new_segments": [s1, s2, s3], "new_vias": [v1, v2]}]
    hops, v_rm, _, _, _, _ = eliminate_redundant_layer_hops(res, pcb, {1}, clearance=0.15, config=cfg)
    assert v_rm == 2 and len(pcb.vias) == 0, f"Expected 2-via hop to flatten to 0 vias: hops={hops} v_rm={v_rm}"

    # 2. Codex R1 P1 #4: Destination layer_widths enforced (0.15mm chain -> In1.Cu min 0.25mm!)
    pcb_w = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb_w, 1, "TH_W")
    _add_pad(pcb_w, "J1", "1", 1, 10.0, 20.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_w, "J2", "1", 1, 20.0, 20.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    sw1 = Segment(10.0, 20.0, 15.0, 20.0, 0.15, "F.Cu", 1)
    sw2 = Segment(15.0, 20.0, 20.0, 20.0, 0.15, "B.Cu", 1)
    vw = Via(x=15.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_w.segments.extend([sw1, sw2])
    pcb_w.vias.append(vw)
    res_w = [{"net_id": 1, "new_segments": [sw1, sw2], "new_vias": [vw]}]
    cfg_w = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        layer_costs=[2.0, 1.0, 2.0, 2.0],
        layer_widths={"F.Cu": 0.15, "In1.Cu": 0.25, "In2.Cu": 0.15, "B.Cu": 0.15},
        clearance=0.15, via_cost=defaults.VIA_COST, board_edge_clearance=0.2,
    )
    _, v_rm_w, _, _, _, _ = eliminate_redundant_layer_hops(res_w, pcb_w, {1}, clearance=0.15, config=cfg_w)
    if v_rm_w > 0:
        for seg in pcb_w.segments:
            if seg.layer == "In1.Cu":
                assert seg.width >= 0.25 - 1e-6, f"Codex P1 #4: undersized In1.Cu track {seg.width} < 0.25!"

    # 3. Codex R1 P1 #3: Single-supported locked via mid-segment MUST NOT be orphaned!
    pcb_v = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_v, 1, "SIG_LOCK")
    _add_pad(pcb_v, "J1", "1", 1, 10.0, 20.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_v, "J2", "1", 1, 24.0, 20.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    sv1 = Segment(10.0, 20.0, 18.0, 20.0, 0.2, "F.Cu", 1)
    sv2 = Segment(18.0, 20.0, 24.0, 20.0, 0.2, "B.Cu", 1)
    v_drop = Via(x=18.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    # Single-supported retained input via sitting on the interior of sv1 at (14, 20)
    v_locked = Via(x=14.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_v.segments.extend([sv1, sv2])
    pcb_v.vias.extend([v_drop, v_locked])
    res_v = [{"net_id": 1, "new_segments": [sv1, sv2], "new_vias": [v_drop]}]
    eliminate_redundant_layer_hops(res_v, pcb_v, {1}, clearance=0.15, keep_input_copper=True, config=cfg)
    # v_locked must still have >= 1 touching segment!
    from check_weird import via_support_parts
    _, fx, bs = via_support_parts(v_locked, pcb_v.segments, pcb_v.pads_by_net[1], [], ["F.Cu", "B.Cu"])
    assert len(set(fx) | set(bs.values())) >= 1, "Codex P1 #3: single-supported retained via was orphaned!"
    print("PASS test_flatten_via_branches_and_codex_r1_safety_gates")


def test_4l_cross_layer_and_blind_via_consolidation():
    from pcb_modification import eliminate_redundant_layer_hops

    # 1. Two through-vias: va (F.Cu, In1.Cu) and vb (F.Cu, In2.Cu) -> merge into va!
    pcb = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb, 1, "SIG4L")
    _add_pad(pcb, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb, "U2", "1", 1, 20.0, 35.0, 0.8, 0.8, layers=("In1.Cu",))
    _add_pad(pcb, "U3", "1", 1, 32.0, 20.0, 0.8, 0.8, layers=("In2.Cu",))
    sf1 = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 1)
    sf2 = Segment(20.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1)
    si1 = Segment(20.0, 20.0, 20.0, 35.0, 0.2, "In1.Cu", 1)
    si2 = Segment(22.0, 20.0, 32.0, 20.0, 0.2, "In2.Cu", 1)
    va = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    vb = Via(x=22.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb.segments.extend([sf1, sf2, si1, si2])
    pcb.vias.extend([va, vb])
    res = [{"net_id": 1, "new_segments": [sf1, sf2, si1, si2], "new_vias": [va, vb]}]
    cfg = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        layer_costs=[1.0, 1.0, 1.0, 1.0],
        clearance=0.15, via_cost=defaults.VIA_COST, board_edge_clearance=0.2,
    )
    hops, v_rm, _, _, _, _ = eliminate_redundant_layer_hops(res, pcb, {1}, clearance=0.15, config=cfg)
    assert v_rm == 1 and len(pcb.vias) == 1, f"Expected 4L cross-layer merge: hops={hops} v_rm={v_rm}"

    # 2. Codex R1 P2 #9: Blind via (F.Cu->In1.Cu) beside through-via (F.Cu->B.Cu serving In2.Cu)
    #    MUST drop the blind via into the through-via, NEVER drop the through-via!
    pcb_b = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb_b, 1, "SIG_BLIND")
    _add_pad(pcb_b, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_b, "U2", "1", 1, 22.0, 35.0, 0.8, 0.8, layers=("In1.Cu",))
    _add_pad(pcb_b, "U3", "1", 1, 32.0, 20.0, 0.8, 0.8, layers=("In2.Cu",))
    sbf1 = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 1)
    sbf2 = Segment(20.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1)
    sbi1 = Segment(22.0, 20.0, 22.0, 35.0, 0.2, "In1.Cu", 1)
    sbi2 = Segment(20.0, 20.0, 32.0, 20.0, 0.2, "In2.Cu", 1)
    v_thru = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v_blind = Via(x=22.0, y=20.0, size=0.4, drill=0.2, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="blind")
    pcb_b.segments.extend([sbf1, sbf2, sbi1, sbi2])
    pcb_b.vias.extend([v_thru, v_blind])
    res_b = [{"net_id": 1, "new_segments": [sbf1, sbf2, sbi1, sbi2], "new_vias": [v_thru, v_blind]}]
    _, v_rm_b, _, _, _, _ = eliminate_redundant_layer_hops(res_b, pcb_b, {1}, clearance=0.15, config=cfg)
    assert v_rm_b == 1 and len(pcb_b.vias) == 1 and pcb_b.vias[0] is v_thru, (
        f"Codex P2 #9: expected blind via merged into through-via, got v_rm={v_rm_b} vias={pcb_b.vias}"
    )
    print("PASS test_4l_cross_layer_and_blind_via_consolidation")


def test_codex_r2_regression_guards():
    from pcb_modification import eliminate_redundant_layer_hops

    # 1. Codex R2 P1 #4 (main hop pass uphill width): B.Cu layer_width=0.35mm must NOT emit 0.15mm on B.Cu!
    pcb_u = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb_u, 1, "TH_U")
    _add_net(pcb_u, 2, "BLK_F")
    _add_pad(pcb_u, "J1", "1", 1, 10.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_u, "J2", "1", 1, 24.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    pcb_u.segments.append(Segment(18.0, 10.0, 18.0, 30.0, 0.3, "F.Cu", 2))
    sf = Segment(10.0, 20.0, 14.0, 20.0, 0.15, "F.Cu", 1)
    sb = Segment(14.0, 20.0, 24.0, 20.0, 0.35, "B.Cu", 1)
    v1 = Via(x=14.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_u.segments.extend([sf, sb])
    pcb_u.vias.append(v1)
    res_u = [{"net_id": 1, "new_segments": [sf, sb], "new_vias": [v1]}]
    cfg_u = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
        layer_widths={"F.Cu": 0.15, "B.Cu": 0.35},
        clearance=0.15, via_cost=defaults.VIA_COST, board_edge_clearance=0.2,
    )
    _, v_rm_u, _, _, _, _ = eliminate_redundant_layer_hops(res_u, pcb_u, {1}, clearance=0.15, config=cfg_u)
    assert v_rm_u == 1 and len(pcb_u.vias) == 0
    for seg in pcb_u.segments:
        if seg.layer == "B.Cu":
            assert seg.width >= 0.35 - 1e-6, f"Codex R2 P1 #4: uphill B.Cu track {seg.width} < 0.35!"

    # 2. Codex R2 P1 #3 (main hop pass retained single-supported blind via):
    #    F.Cu track moved to B.Cu must NOT strip the only support from a retained F.Cu-In1.Cu blind via!
    pcb_s = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb_s, 1, "BLIND_SUP")
    _add_pad(pcb_s, "J1", "1", 1, 10.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb_s, "J2", "1", 1, 24.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    sfs = Segment(10.0, 20.0, 18.0, 20.0, 0.2, "F.Cu", 1)
    sbs = Segment(18.0, 20.0, 24.0, 20.0, 0.2, "B.Cu", 1)
    v_main = Via(x=18.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v_bl = Via(x=14.0, y=20.0, size=0.4, drill=0.2, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="blind")
    pcb_s.segments.extend([sfs, sbs])
    pcb_s.vias.extend([v_main, v_bl])
    res_s = [{"net_id": 1, "new_segments": [sfs, sbs], "new_vias": [v_main]}]
    cfg_4 = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], layer_costs=[1.0, 1.0, 1.0, 1.0],
        clearance=0.15, via_cost=defaults.VIA_COST, board_edge_clearance=0.2,
    )
    eliminate_redundant_layer_hops(res_s, pcb_s, {1}, clearance=0.15, keep_input_copper=True, config=cfg_4)
    from check_weird import via_support_parts
    _, fx, bs = via_support_parts(v_bl, pcb_s.segments, pcb_s.pads_by_net[1], [], ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
    assert len(set(fx) | set(bs.values())) >= 1, "Codex R2 P1 #3: single-supported blind via lost support!"

    # 3. Codex R2 P2 #9: Blind via (F.Cu->In1.Cu) with unrelated B.Cu crossing track still consolidates!
    pcb_x = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb_x, 1, "SIG_BLIND_X")
    _add_pad(pcb_x, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb_x, "U2", "1", 1, 22.0, 35.0, 0.8, 0.8, layers=("In1.Cu",))
    _add_pad(pcb_x, "U3", "1", 1, 32.0, 20.0, 0.8, 0.8, layers=("In2.Cu",))
    _add_pad(pcb_x, "U4", "1", 1, 22.0, 10.0, 0.8, 0.8, layers=("B.Cu",))
    _add_pad(pcb_x, "U5", "1", 1, 22.0, 28.0, 0.8, 0.8, layers=("B.Cu",))
    sxf1 = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 1)
    sxf2 = Segment(20.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1)
    sxi1 = Segment(22.0, 20.0, 22.0, 35.0, 0.2, "In1.Cu", 1)
    sxi2 = Segment(20.0, 20.0, 32.0, 20.0, 0.2, "In2.Cu", 1)
    # Same-net B.Cu track crossing (22, 20) underneath blind via (F.Cu-In1.Cu), connected via a remote TH pad/via
    _add_pad(pcb_x, "J9", "1", 1, 10.0, 20.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    sxb = Segment(22.0, 10.0, 22.0, 28.0, 0.2, "B.Cu", 1)
    sxb_link = Segment(10.0, 20.0, 22.0, 10.0, 0.2, "B.Cu", 1)
    vt_x = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    vb_x = Via(x=22.0, y=20.0, size=0.4, drill=0.2, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="blind")
    pcb_x.segments.extend([sxf1, sxf2, sxi1, sxi2, sxb, sxb_link])
    pcb_x.vias.extend([vt_x, vb_x])
    res_x = [{"net_id": 1, "new_segments": [sxf1, sxf2, sxi1, sxi2, sxb, sxb_link], "new_vias": [vt_x, vb_x]}]
    _, v_rm_x, _, _, _, _ = eliminate_redundant_layer_hops(res_x, pcb_x, {1}, clearance=0.15, config=cfg_4)
    assert v_rm_x == 1 and len(pcb_x.vias) == 1 and pcb_x.vias[0] is vt_x, (
        f"Codex R2 P2 #9: unrelated B.Cu track suppressed blind-via merge! v_rm={v_rm_x}"
    )

    # 4. Codex R2 P1 #1: Incremental via-tap builder emits ONLY physical span layers for blind vias!
    from single_ended_routing import get_all_segment_tap_points
    from routing_config import GridCoord
    blind_v = Via(x=10.0, y=10.0, size=0.4, drill=0.2, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="blind")
    taps = get_all_segment_tap_points([], GridCoord(0.1), ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], vias=[blind_v])
    tap_layers = {t[2] for t in taps}
    assert tap_layers == {0, 1}, f"Codex R2 P1 #1: blind via emitted non-span layers {tap_layers}!"
    print("PASS test_codex_r2_regression_guards")


def test_via_cost_parity_and_range():
    cfg = GridRouteConfig()
    assert cfg.via_cost == defaults.VIA_COST
    assert 225 <= cfg.via_cost <= 400
    print("PASS test_via_cost_parity_and_range")


if __name__ == "__main__":
    test_unpoured_2l_adaptive_layer_costs_and_safety_gates()
    test_bilateral_unpoured_2l_hop_collapse_and_pour_veto()
    test_flatten_via_branches_and_codex_r1_safety_gates()
    test_4l_cross_layer_and_blind_via_consolidation()
    test_codex_r2_regression_guards()
    test_via_cost_parity_and_range()
    print("ALL WT7 VIA BEAT BASELINE TESTS PASSED")

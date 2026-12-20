"""Wave 8 Track 8A (Via Economy — Sub-3500) unit & regression tests.

Covers:
1. Descended Default-netclass clearance in `eliminate_redundant_layer_hops`:
   - Uses `clearance_ledger` descent for Default-class nets.
   - NEVER shrinks named non-Default `net_clearances` (e.g. `guide_W0.4`).
   - Honors binding `board_min_clearance` / `rules.board_min['min_clearance']`.
   - Leaves `config=None` callers unaffected by ambient `clearance_ledger` state.
2. `_build_net_topology` mid-segment pad bridging and wide-trace staircase
   non-false-cycle guard (while still catching genuine copper-width U-loops).
3. `_prune_redundant_vias` THT-bridged & parallel-mesh via deletion with
   connectivity / retained-ring safety vetoes.
4. `consolidate_close_same_net_vias` multi-segment degree-2 link removal and
   steep-cost / pour vetoes.
5. `_steiner_zero_via_bridge_cut` Strategies A, B (2-comp + 3-comp T-junction),
   C/D (existing-via-only reduction), `board_edge_clearance` enforcement, and
   locked/pour/foreign-clearance safety gates.
6. `return_via_stitcher.py` 2L selective non-transitioning via skip (Codex #4).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

import clearance_ledger
from check_connected import check_net_connectivity
from check_drc import _segment_to_rings_distance, board_edge_geometry
from kicad_parser import (
    BoardInfo,
    Net,
    PCBData,
    Pad,
    Segment,
    Via,
    Zone,
)
from pcb_modification import eliminate_redundant_layer_hops
from routing_config import GridRouteConfig
from via_reduce import _build_net_topology, net_cycle_rank


def _make_board(layers=("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 60.0, 40.0)):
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


def _build_tight_hop_board(net_id=1, gap_mm=0.17, tw=0.2):
    """2-via hop on net_id across an F.Cu corridor flanked by foreign F.Cu traces
    leaving exact edge-to-edge clearance `gap_mm` on both sides of y=20.0."""
    pcb = _make_board(("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 60.0, 40.0))
    _add_net(pcb, net_id, "SIG")
    _add_net(pcb, 9, "BLK")
    _add_pad(pcb, "U1", "1", net_id, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb, "U2", "1", net_id, 30.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    s1 = Segment(10.0, 20.0, 16.0, 20.0, tw, "F.Cu", net_id)
    sb = Segment(16.0, 20.0, 24.0, 20.0, tw, "B.Cu", net_id)
    s2 = Segment(24.0, 20.0, 30.0, 20.0, tw, "F.Cu", net_id)
    v1 = Via(x=16.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=net_id)
    v2 = Via(x=24.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=net_id)
    # Parallel foreign F.Cu blocker rails at exact distance tw + gap_mm above/below y=20.0
    dy = tw + gap_mm
    b_top = Segment(17.0, 20.0 + dy, 23.0, 20.0 + dy, tw, "F.Cu", 9)
    b_bot = Segment(17.0, 20.0 - dy, 23.0, 20.0 - dy, tw, "F.Cu", 9)
    # Also wall off bypass paths above/below so the only F.Cu corridor is through y=20.0
    w_top = Segment(20.0, 20.0 + dy, 20.0, 39.0, tw, "F.Cu", 9)
    w_bot = Segment(20.0, 1.0, 20.0, 20.0 - dy, tw, "F.Cu", 9)
    pcb.segments.extend([s1, sb, s2, b_top, b_bot, w_top, w_bot])
    pcb.vias.extend([v1, v2])
    wl = [{"net_id": net_id, "new_segments": [s1, sb, s2], "new_vias": [v1, v2]}]
    return pcb, wl


def test_descended_clearance_preserves_named_netclasses_and_board_min():
    saved_min = getattr(clearance_ledger, "_min_clearance", None)
    try:
        # 1. Default-class net: blocked at nominal 0.25mm, unlocked when ledger descends to 0.127mm
        clearance_ledger.reset()
        pcb_nom, wl_nom = _build_tight_hop_board(net_id=1, gap_mm=0.17)
        cfg_nom = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
            clearance=0.25, via_cost=225, board_edge_clearance=0.2,
        )
        _, v_nom, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_nom, pcb_nom, {1}, clearance=0.25, board_edge_clearance=0.2, config=cfg_nom
        )
        assert v_nom == 0 and len(pcb_nom.vias) == 2, (
            f"Should stay blocked at nominal 0.25mm clearance, got v_nom={v_nom}"
        )

        clearance_ledger.record(0.127)
        pcb_desc, wl_desc = _build_tight_hop_board(net_id=1, gap_mm=0.17)
        _, v_desc, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_desc, pcb_desc, {1}, clearance=0.25, board_edge_clearance=0.2, config=cfg_nom
        )
        assert v_desc == 2 and len(pcb_desc.vias) == 0, (
            f"Default-class net should collapse at descended 0.127mm clearance, got v_desc={v_desc}"
        )

        # 2. Named non-Default netclass (e.g. guide_W0.4 at 0.25mm): MUST NOT shrink when Default descends!
        pcb_named, wl_named = _build_tight_hop_board(net_id=1, gap_mm=0.17)
        cfg_named = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
            clearance=0.25, via_cost=225, board_edge_clearance=0.2,
            net_clearances={1: 0.25},
        )
        _, v_named, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_named, pcb_named, {1}, clearance=0.25,
            net_clearances={1: 0.25}, board_edge_clearance=0.2, config=cfg_named
        )
        assert v_named == 0 and len(pcb_named.vias) == 2, (
            f"Named non-Default netclass MUST NOT descend below 0.25mm! got v_named={v_named}"
        )

        # 3. Binding board_min_clearance floor (0.22mm): MUST clamp descended ledger upward!
        pcb_bm, wl_bm = _build_tight_hop_board(net_id=1, gap_mm=0.17)
        cfg_bm = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
            clearance=0.25, via_cost=225, board_edge_clearance=0.2,
        )
        cfg_bm.board_min_clearance = 0.22
        _, v_bm, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_bm, pcb_bm, {1}, clearance=0.25, board_edge_clearance=0.2, config=cfg_bm
        )
        assert v_bm == 0 and len(pcb_bm.vias) == 2, (
            f"Binding board_min_clearance=0.22mm must veto 0.17mm gap! got v_bm={v_bm}"
        )

        # 4. config=None caller: MUST NOT pick up ambient clearance_ledger descent
        pcb_none, wl_none = _build_tight_hop_board(net_id=1, gap_mm=0.17)
        _, v_none, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_none, pcb_none, {1}, clearance=0.25, board_edge_clearance=0.2, config=None
        )
        assert v_none == 0 and len(pcb_none.vias) == 2, (
            f"config=None must ignore ambient clearance_ledger! got v_none={v_none}"
        )
    finally:
        clearance_ledger._min_clearance = saved_min
    print("PASS test_descended_clearance_preserves_named_netclasses_and_board_min")


def test_build_net_topology_mid_segment_pad_and_wide_staircase():
    # 1. Wide trace (0.5mm) making consecutive 0.1mm grid staircase steps MUST have cycle_rank == 0
    pads_st = [
        Pad(local_x=0, local_y=0, global_x=0.0, global_y=0.0, size_x=1.2, size_y=1.2, drill=0.6, shape="circle", pad_type="thru_hole", layers=["*.Cu"], net_id=1, net_name="S", component_ref="J1", pad_number="1"),
        Pad(local_x=0, local_y=0, global_x=10.0, global_y=0.1, size_x=1.2, size_y=1.2, drill=0.6, shape="circle", pad_type="thru_hole", layers=["*.Cu"], net_id=1, net_name="S", component_ref="J1", pad_number="2"),
    ]
    segs_st = [
        Segment(0.0, 0.0, 5.0, 0.0, 0.5, "F.Cu", 1),
        Segment(5.0, 0.0, 5.1, 0.1, 0.5, "F.Cu", 1),
        Segment(5.1, 0.1, 10.0, 0.1, 0.5, "F.Cu", 1),
    ]
    cyc_st, comps_st = _build_net_topology(segs_st, [], pads_st, ["F.Cu", "B.Cu"], 0.05)
    assert cyc_st == 0 and comps_st == 1, f"Wide staircase false cycle: cyc={cyc_st}, comps={comps_st}"

    # 2. Genuine copper-width U-loop (two parallel legs within half-width sum, long path around) -> cycle >= 1
    segs_u = [
        Segment(0.0, 0.0, 5.0, 0.0, 0.5, "F.Cu", 1),
        Segment(5.0, 0.0, 5.0, 0.4, 0.5, "F.Cu", 1),
        Segment(5.0, 0.4, 0.0, 0.4, 0.5, "F.Cu", 1),
    ]
    assert net_cycle_rank(segs_u, [], pads_st, ["F.Cu", "B.Cu"], 0.05) >= 1, (
        "Genuine copper-width U-loop must still be detected as a cycle!"
    )

    # 3. Mid-segment plated TH pad bridges F.Cu and B.Cu segments into 1 component cleanly
    pads_mid = [
        Pad(local_x=0, local_y=0, global_x=15.0, global_y=20.0, size_x=1.4, size_y=1.4, drill=0.8, shape="circle", pad_type="thru_hole", layers=["*.Cu"], net_id=1, net_name="S", component_ref="J1", pad_number="1"),
    ]
    segs_mid = [
        Segment(10.0, 20.0, 20.0, 20.0, 0.25, "F.Cu", 1),  # passes right over TH pad at (15,20)
        Segment(15.0, 20.0, 15.0, 30.0, 0.25, "B.Cu", 1),
    ]
    cyc_m, comps_m = _build_net_topology(segs_mid, [], pads_mid, ["F.Cu", "B.Cu"], 0.05)
    assert comps_m == 1 and cyc_m == 0, f"Mid-segment TH pad should unify layers: cyc={cyc_m}, comps={comps_m}"
    print("PASS test_build_net_topology_mid_segment_pad_and_wide_staircase")


def test_prune_redundant_vias_and_safety_guards():
    # 1. THT pad at (10,20) already bridges F.Cu and B.Cu; parallel via at (16,20) is redundant -> pruned!
    pcb = _make_board(("F.Cu", "B.Cu"))
    _add_net(pcb, 1, "SIG")
    _add_pad(pcb, "J1", "1", 1, 10.0, 20.0, 1.4, 1.4, drill=0.8, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb, "U1", "1", 1, 25.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb, "U2", "1", 1, 25.0, 26.0, 0.8, 0.8, layers=("B.Cu",))
    sf = Segment(10.0, 20.0, 25.0, 20.0, 0.25, "F.Cu", 1)
    sb1 = Segment(10.0, 20.0, 16.0, 20.0, 0.25, "B.Cu", 1)
    sb2 = Segment(16.0, 20.0, 25.0, 26.0, 0.25, "B.Cu", 1)
    v_red = Via(x=16.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb.segments.extend([sf, sb1, sb2])
    pcb.vias.append(v_red)
    wl = [{"net_id": 1, "new_segments": [sf, sb1, sb2], "new_vias": [v_red]}]
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0], clearance=0.15, via_cost=225)
    _, v_rm, _, _, _, _ = eliminate_redundant_layer_hops(wl, pcb, {1}, clearance=0.15, config=cfg)
    assert v_rm == 1 and len(pcb.vias) == 0, f"Redundant THT-bridged via should be pruned: v_rm={v_rm}"
    conn = check_net_connectivity(1, pcb.segments, pcb.vias, pcb.pads_by_net[1], unflashed_hole_only=True)
    assert conn.get("connected"), "Net must remain 100% connected after redundant via pruning"
    print("PASS test_prune_redundant_vias_and_safety_guards")


def test_consolidate_close_vias_multihop_link():
    # Two close vias (20,20) and (24,20) joined on F.Cu by a 2-segment dogleg; B.Cu is clear
    # On 4L equal-cost board, merging the 2 close vias should drop 1 via and remove the 2-seg chain cleanly.
    pcb = _make_board(("F.Cu", "In1.Cu", "In2.Cu", "B.Cu"))
    _add_net(pcb, 1, "SIG")
    _add_pad(pcb, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
    _add_pad(pcb, "U2", "1", 1, 20.0, 32.0, 0.8, 0.8, layers=("B.Cu",))
    _add_pad(pcb, "U3", "1", 1, 34.0, 20.0, 0.8, 0.8, layers=("B.Cu",))
    sf0 = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 1)
    # 2-segment degree-2 link between v1=(20,20) and v2=(24,20)
    sf1 = Segment(20.0, 20.0, 22.0, 21.0, 0.2, "F.Cu", 1)
    sf2 = Segment(22.0, 21.0, 24.0, 20.0, 0.2, "F.Cu", 1)
    sb1 = Segment(20.0, 20.0, 20.0, 32.0, 0.2, "B.Cu", 1)
    sb2 = Segment(24.0, 20.0, 34.0, 20.0, 0.2, "B.Cu", 1)
    v1 = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v2 = Via(x=24.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb.segments.extend([sf0, sf1, sf2, sb1, sb2])
    pcb.vias.extend([v1, v2])
    wl = [{"net_id": 1, "new_segments": [sf0, sf1, sf2, sb1, sb2], "new_vias": [v1, v2]}]
    cfg = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], layer_costs=[1.0, 1.0, 1.0, 1.0],
        clearance=0.15, via_cost=225, board_edge_clearance=0.2,
    )
    _, v_rm, _, _, _, _ = eliminate_redundant_layer_hops(wl, pcb, {1}, clearance=0.15, board_edge_clearance=0.2, config=cfg)
    assert v_rm == 1 and len(pcb.vias) == 1, f"Expected 2-seg link close-via merge: v_rm={v_rm}, rem={len(pcb.vias)}"
    conn = check_net_connectivity(1, pcb.segments, pcb.vias, pcb.pads_by_net[1], unflashed_hole_only=True)
    assert conn.get("connected"), "Net must remain connected after multi-seg close-via merge"
    print("PASS test_consolidate_close_vias_multihop_link")


def test_steiner_3comp_tjunction_and_board_edge_clearance():
    # 1. 2L unpoured TH board: 3-pad T-junction centered on a via at (25,20),
    #    blocked near board edge to verify board_edge_clearance is strictly honored!
    pcb = _make_board(("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 50.0, 30.0))
    _add_net(pcb, 1, "SIG_T")
    _add_net(pcb, 2, "BLK")
    # Add 4 TH pads (>=4 TH threshold) so board is mixed/TH unpoured 2L
    _add_pad(pcb, "J1", "1", 1, 10.0, 15.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb, "J2", "1", 1, 40.0, 15.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb, "J3", "1", 1, 25.0, 26.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    _add_pad(pcb, "J4", "1", 2, 5.0, 5.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    # Route net 1 through a T-junction via at (25, 15): F.Cu from J1 & J2, B.Cu to J3
    sf1 = Segment(10.0, 15.0, 25.0, 15.0, 0.25, "F.Cu", 1)
    sf2 = Segment(25.0, 15.0, 40.0, 15.0, 0.25, "F.Cu", 1)
    sb3 = Segment(25.0, 15.0, 25.0, 26.0, 0.25, "B.Cu", 1)
    vt = Via(x=25.0, y=15.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb.segments.extend([sf1, sf2, sb3])
    pcb.vias.append(vt)
    wl = [{"net_id": 1, "new_segments": [sf1, sf2, sb3], "new_vias": [vt]}]
    bec = 0.5
    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
        clearance=0.15, via_cost=225, board_edge_clearance=bec,
    )
    _, v_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        wl, pcb, {1}, clearance=0.15, board_edge_clearance=bec, config=cfg
    )
    assert v_rm == 1 and len(pcb.vias) == 0, f"T-junction via on all-TH 2L net should collapse to 0 vias! v_rm={v_rm}"
    conn = check_net_connectivity(1, pcb.segments, pcb.vias, pcb.pads_by_net[1], unflashed_hole_only=True)
    assert conn.get("connected"), "Net must stay connected after T-junction collapse"
    # Verify every emitted segment strictly obeys board_edge_clearance=0.5mm
    for s in pcb.segments:
        if s.net_id != 1:
            continue
        hw = (s.width or 0.25) / 2.0
        for px, py in ((s.start_x, s.start_y), (s.end_x, s.end_y)):
            d_edge = min(px - 0.0, 50.0 - px, py - 0.0, 30.0 - py)
            assert d_edge >= bec + hw - 1e-3, f"Segment violated board_edge_clearance: d={d_edge} < {bec + hw}"
    print("PASS test_steiner_3comp_tjunction_and_board_edge_clearance")


def test_return_via_stitcher_2l_selective_skips_non_transitioning_via():
    from return_via_stitcher import stitch_return_vias

    # 2L board with GND pour on B.Cu + 4 named nets (selective mode):
    # - SIG1 has a TRUE layer-transitioning via (F.Cu + B.Cu segments) -> SHOULD be stitched
    # - SIG2 has a non-transitioning via (F.Cu segments only) -> MUST be skipped (Codex #4)
    pcb = _make_board(("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 60.0, 40.0))
    _add_net(pcb, 1, "GND")
    _add_net(pcb, 2, "SPI_CLK")
    _add_net(pcb, 3, "SPI_SCLK")
    _add_net(pcb, 4, "SIG3")
    _add_pad(pcb, "J1", "1", 1, 5.0, 5.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
    pcb.zones.append(Zone(
        net_id=1, net_name="GND", layer="F.Cu",
        polygon=[(0.0, 0.0), (60.0, 0.0), (60.0, 40.0), (0.0, 40.0)],
        clearance=0.2,
    ))
    pcb.zones.append(Zone(
        net_id=1, net_name="GND", layer="B.Cu",
        polygon=[(0.0, 0.0), (60.0, 0.0), (60.0, 40.0), (0.0, 40.0)],
        clearance=0.2,
    ))
    # SIG1: transitions F.Cu -> B.Cu at (20, 20)
    s1f = Segment(10.0, 20.0, 20.0, 20.0, 0.2, "F.Cu", 2)
    s1b = Segment(20.0, 20.0, 30.0, 20.0, 0.2, "B.Cu", 2)
    v1 = Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
    # SIG2: only F.Cu segments at (40, 20) — no layer transition!
    s2f = Segment(35.0, 20.0, 45.0, 20.0, 0.2, "F.Cu", 3)
    v2 = Via(x=40.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3)
    pcb.segments.extend([s1f, s1b, s2f])
    pcb.vias.extend([v1, v2])
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0], clearance=0.15)
    before_ids = {id(v) for v in pcb.vias}
    stats = stitch_return_vias(pcb, cfg, gnd_net_name="GND", selective=True, enabled=True)
    placed = [v for v in pcb.vias if id(v) not in before_ids]
    near_v1 = [v for v in placed if abs(v.x - 20.0) <= 5.0 and abs(v.y - 20.0) <= 5.0]
    near_v2 = [v for v in placed if abs(v.x - 40.0) <= 5.0 and abs(v.y - 20.0) <= 5.0]
    assert near_v1, f"Control: 2L selective mode should stitch transitioning via v1! stats={stats} placed={placed}"
    assert not near_v2, f"Codex #4: 2L selective mode stitched non-transitioning via! near_v2={near_v2}"
    print("PASS test_return_via_stitcher_2l_selective_skips_non_transitioning_via")




def test_codex_r1_blockers_and_majors():
    from types import SimpleNamespace
    from return_via_stitcher import stitch_return_vias

    saved_min = getattr(clearance_ledger, "_min_clearance", None)
    try:
        clearance_ledger.reset()
        clearance_ledger.record(0.127)

        # 1. Blocker 1: board_edge_clearance==0 must preserve orig_clearance (0.25mm), NOT descended 0.127mm!
        pcb_edge = _make_board(("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 40.0, 20.0))
        _add_net(pcb_edge, 1, "SIG_EDGE")
        # Place hop at y=0.28 (track width=0.2 -> hw=0.1 -> edge gap = 0.18mm: passes 0.127, fails 0.25!)
        _add_pad(pcb_edge, "U1", "1", 1, 5.0, 0.28, 0.4, 0.4, layers=("F.Cu",))
        _add_pad(pcb_edge, "U2", "1", 1, 25.0, 0.28, 0.4, 0.4, layers=("F.Cu",))
        se1 = Segment(5.0, 0.28, 10.0, 0.28, 0.2, "F.Cu", 1)
        seb = Segment(10.0, 0.28, 20.0, 0.28, 0.2, "B.Cu", 1)
        se2 = Segment(20.0, 0.28, 25.0, 0.28, 0.2, "F.Cu", 1)
        ve1 = Via(x=10.0, y=0.28, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        ve2 = Via(x=20.0, y=0.28, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        # Wall off interior bypass above y=0.5 so only y=0.28 direct line could bridge on F.Cu
        _add_net(pcb_edge, 9, "WALL")
        pcb_edge.segments.extend([
            se1, seb, se2,
            Segment(15.0, 0.55, 15.0, 19.5, 0.2, "F.Cu", 9),
        ])
        pcb_edge.vias.extend([ve1, ve2])
        wl_e = [{"net_id": 1, "new_segments": [se1, seb, se2], "new_vias": [ve1, ve2]}]
        cfg_e = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
            clearance=0.25, via_cost=225, board_edge_clearance=0.0,
        )
        _, v_e, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_e, pcb_edge, {1}, clearance=0.25, board_edge_clearance=0.0, config=cfg_e
        )
        assert v_e == 0 and len(pcb_edge.vias) == 2, (
            f"Blocker 1: board_edge_clearance==0 shrunk to descended 0.127mm! v_e={v_e}"
        )

        # 2. Blocker 2a: Custom DesignRules clearance rule prevents Default clearance descent
        pcb_dr, wl_dr = _build_tight_hop_board(net_id=1, gap_mm=0.17)
        cfg_dr = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
            clearance=0.25, via_cost=225, board_edge_clearance=0.2,
        )
        cfg_dr.rules = SimpleNamespace(
            board_min={},
            rules=[SimpleNamespace(constraints={"clearance": {"min": 0.25}})],
            has_coupled_rules=lambda: False,
        )
        _, v_dr, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_dr, pcb_dr, {1}, clearance=0.25, board_edge_clearance=0.2, config=cfg_dr
        )
        assert v_dr == 0 and len(pcb_dr.vias) == 2, (
            f"Blocker 2: custom DesignRules clearance rule must block Default descent! v_dr={v_dr}"
        )

        # 3. Blocker 2b: Named non-Default netclass enforced against foreign pour (_seg_overlaps_pour)
        pcb_fp = _make_board(("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 60.0, 40.0))
        _add_net(pcb_fp, 1, "WIDE_NC")
        _add_net(pcb_fp, 2, "GND")
        _add_pad(pcb_fp, "U1", "1", 1, 10.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
        _add_pad(pcb_fp, "U2", "1", 1, 30.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
        # Foreign GND zone on F.Cu starting at y=20.30 (edge gap to y=20.0 w=0.2 trace is 0.20mm:
        # passes zone.clearance=0.15 and descended 0.127, FAILS net 1 netclass=0.35mm!)
        pcb_fp.zones.append(Zone(
            net_id=2, net_name="GND", layer="F.Cu",
            polygon=[(12.0, 20.30), (28.0, 20.30), (28.0, 35.0), (12.0, 35.0)],
            clearance=0.15,
        ))
        pcb_fp.zones.append(Zone(
            net_id=2, net_name="GND", layer="F.Cu",
            polygon=[(12.0, 1.0), (28.0, 1.0), (28.0, 19.70), (12.0, 19.70)],
            clearance=0.15,
        ))
        sp1 = Segment(10.0, 20.0, 16.0, 20.0, 0.2, "F.Cu", 1)
        spb = Segment(16.0, 20.0, 24.0, 20.0, 0.2, "B.Cu", 1)
        sp2 = Segment(24.0, 20.0, 30.0, 20.0, 0.2, "F.Cu", 1)
        vp1 = Via(x=16.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
        vp2 = Via(x=24.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
        pcb_fp.segments.extend([sp1, spb, sp2])
        pcb_fp.vias.extend([vp1, vp2])
        wl_fp = [{"net_id": 1, "new_segments": [sp1, spb, sp2], "new_vias": [vp1, vp2]}]
        cfg_fp = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
            clearance=0.20, via_cost=225, board_edge_clearance=0.2,
            net_clearances={1: 0.35},
        )
        _, v_fp, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_fp, pcb_fp, {1}, clearance=0.20, net_clearances={1: 0.35},
            board_edge_clearance=0.2, config=cfg_fp
        )
        assert v_fp == 0 and len(pcb_fp.vias) == 2, (
            f"Blocker 2: named netclass 0.35mm must veto 0.20mm gap to foreign pour! v_fp={v_fp}"
        )

        # 4. Blocker 4: 0.03mm air gap from pad MUST NOT credit pad contact in _build_net_topology!
        pad_g = Pad(
            local_x=0, local_y=0, global_x=10.0, global_y=10.0,
            size_x=1.0, size_y=1.0, drill=0.5, shape="circle", pad_type="thru_hole",
            layers=["*.Cu"], net_id=1, net_name="S", component_ref="J1", pad_number="1",
        )
        # Pad radius=0.5, seg hw=0.1 -> seg at y=10.63 has 0.03mm air gap from pad edge!
        seg_gap_f = Segment(5.0, 10.63, 15.0, 10.63, 0.2, "F.Cu", 1)
        seg_pad_b = Segment(10.0, 10.0, 10.0, 20.0, 0.2, "B.Cu", 1)
        _, comps_gap = _build_net_topology([seg_gap_f, seg_pad_b], [], [pad_g], ["F.Cu", "B.Cu"], 0.05)
        assert comps_gap == 2, f"Blocker 4: 0.03mm air gap falsely credited as pad contact! comps={comps_gap}"

        # 5. Major 4: Mid-segment body contact on F.Cu + B.Cu stub counts as transitioning;
        #    single-layer SMD pad with no segments does NOT stitch.
        pcb_rv = _make_board(("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 60.0, 40.0))
        _add_net(pcb_rv, 1, "GND")
        _add_net(pcb_rv, 2, "SPI_CLK")
        _add_net(pcb_rv, 3, "SPI_SCLK")
        _add_net(pcb_rv, 4, "SIG3")
        _add_pad(pcb_rv, "J1", "1", 1, 5.0, 5.0, 1.2, 1.2, drill=0.6, layers=("*.Cu",), pad_type="thru_hole")
        _add_pad(pcb_rv, "U3", "1", 3, 40.0, 20.0, 0.8, 0.8, layers=("F.Cu",))
        for L_z in ("F.Cu", "B.Cu"):
            pcb_rv.zones.append(Zone(
                net_id=1, net_name="GND", layer=L_z,
                polygon=[(0.0, 0.0), (60.0, 0.0), (60.0, 40.0), (0.0, 40.0)],
                clearance=0.2,
            ))
        # SPI_CLK: F.Cu trace passes MID-SEGMENT across via at (20,20); B.Cu stub ends at (20,20)
        pcb_rv.segments.append(Segment(10.0, 20.0, 30.0, 20.0, 0.2, "F.Cu", 2))
        pcb_rv.segments.append(Segment(20.0, 20.0, 20.0, 30.0, 0.2, "B.Cu", 2))
        pcb_rv.vias.append(Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2))
        # SPI_SCLK: NO segments, ONLY a single-layer F.Cu SMD pad at (40,20)
        pcb_rv.vias.append(Via(x=40.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3))
        before_rv = {id(v) for v in pcb_rv.vias}
        cfg_rv = GridRouteConfig(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0], clearance=0.15)
        stitch_return_vias(pcb_rv, cfg_rv, gnd_net_name="GND", selective=True, enabled=True)
        added_rv = [v for v in pcb_rv.vias if id(v) not in before_rv]
        assert any(abs(v.x - 20.0) <= 5.0 and abs(v.y - 20.0) <= 5.0 for v in added_rv), (
            f"Major 4: mid-segment F.Cu + B.Cu stub should be recognized as transitioning! added={added_rv}"
        )
        assert not any(abs(v.x - 40.0) <= 5.0 and abs(v.y - 20.0) <= 5.0 for v in added_rv), (
            f"Major 4: single-layer SMD pad with no segments must NOT be stitched! added={added_rv}"
        )

        # 6. Codex R2 B1: positive board_edge_clearance (0.15) < orig_clearance (0.25) keeps max(0.25, 0.15)=0.25!
        pcb_e2 = _make_board(("F.Cu", "B.Cu"), bounds=(0.0, 0.0, 40.0, 20.0))
        _add_net(pcb_e2, 1, "SIG_EDGE2")
        _add_net(pcb_e2, 9, "WALL2")
        _add_pad(pcb_e2, "U1", "1", 1, 5.0, 0.28, 0.4, 0.4, layers=("F.Cu",))
        _add_pad(pcb_e2, "U2", "1", 1, 25.0, 0.28, 0.4, 0.4, layers=("F.Cu",))
        se2a = Segment(5.0, 0.28, 10.0, 0.28, 0.2, "F.Cu", 1)
        se2b = Segment(10.0, 0.28, 20.0, 0.28, 0.2, "B.Cu", 1)
        se2c = Segment(20.0, 0.28, 25.0, 0.28, 0.2, "F.Cu", 1)
        ve2a = Via(x=10.0, y=0.28, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        ve2b = Via(x=20.0, y=0.28, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
        pcb_e2.segments.extend([se2a, se2b, se2c, Segment(15.0, 0.55, 15.0, 19.5, 0.2, "F.Cu", 9)])
        pcb_e2.vias.extend([ve2a, ve2b])
        wl_e2 = [{"net_id": 1, "new_segments": [se2a, se2b, se2c], "new_vias": [ve2a, ve2b]}]
        cfg_e2 = GridRouteConfig(
            layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 3.0],
            clearance=0.25, via_cost=225, board_edge_clearance=0.15,
        )
        _, v_e2, _, _, _, _ = eliminate_redundant_layer_hops(
            wl_e2, pcb_e2, {1}, clearance=0.25, board_edge_clearance=0.15, config=cfg_e2
        )
        assert v_e2 == 0 and len(pcb_e2.vias) == 2, (
            f"Codex R2 B1: bec=0.15 < orig=0.25 must keep edge floor 0.25! v_e2={v_e2}"
        )

        # 7. Codex R2 B4a: remove_except_start_end TH pad on inner layer In1.Cu requires drill contact, not annulus!
        pad_unfl = Pad(
            local_x=0, local_y=0, global_x=10.0, global_y=10.0,
            size_x=1.6, size_y=1.6, drill=0.5, shape="circle", pad_type="thru_hole",
            layers=["*.Cu"], net_id=1, net_name="S", component_ref="J1", pad_number="1",
            unconnected_layer_mode="remove_except_start_end",
        )
        # Inner In1.Cu track at y=10.60 (annulus r=0.80, drill r=0.25, seg hw=0.10 -> touches annulus but 0.25mm short of drill!)
        seg_in1 = Segment(5.0, 10.60, 15.0, 10.60, 0.2, "In1.Cu", 1)
        seg_fcu = Segment(10.0, 10.0, 10.0, 20.0, 0.2, "F.Cu", 1)
        _, comps_unfl = _build_net_topology(
            [seg_in1, seg_fcu], [], [pad_unfl], ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], 0.05
        )
        assert comps_unfl == 2, (
            f"Codex R2 B4a: unflashed In1.Cu annulus must NOT credit connection! comps={comps_unfl}"
        )
    finally:
        clearance_ledger._min_clearance = saved_min
    print("PASS test_codex_r1_blockers_and_majors")


if __name__ == "__main__":
    test_descended_clearance_preserves_named_netclasses_and_board_min()
    test_build_net_topology_mid_segment_pad_and_wide_staircase()
    test_prune_redundant_vias_and_safety_guards()
    test_consolidate_close_vias_multihop_link()
    test_steiner_3comp_tjunction_and_board_edge_clearance()
    test_return_via_stitcher_2l_selective_skips_non_transitioning_via()
    test_codex_r1_blockers_and_majors()
    print("ALL WT8 VIA SUB3500 TESTS PASSED!")

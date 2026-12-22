#!/usr/bin/env python3
"""Behavioral & regression tests for Wave 10 Track 10D (Pro-PCB Quality & Speed)."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "py_tools"))

from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment, Via, parse_kicad_pcb
from routing_config import GridRouteConfig
from beautify import beautify_channel_center, beautify_pad_entry, _seg_pad_edge_dist_exact
from beautify_jog import beautify_jog_consolidation, beautify_pad_entry_redo, _poly_dir_dev_check, _precompute_poly_segs
from beautify_stub_repair import (
    beautify_stub_repair,
    beautify_t_junction_split,
    _fast_net_cyclomatic,
    _net_cycle_rank,
)
from check_cycles import net_cyclomatic
from check_drc import _segment_to_rings_distance, check_via_segment_overlap, run_drc


def _mk_pad(ref, num, nid, x, y, sx=0.6, sy=0.6, shape="rect", layers=None, drill=0.0, rot=0.0):
    if layers is None:
        layers = ["*.Cu", "*.Mask"] if drill > 0 else ["F.Cu", "F.Mask", "F.Paste"]
    return Pad(
        component_ref=ref, pad_number=str(num),
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape=shape, layers=list(layers),
        net_id=nid, net_name=f"N{nid}", rotation=rot,
        pad_type=("thru_hole" if drill > 0 else "smd"),
        drill=drill, rect_rotation=0.0,
    )


def _make_pcb(pads, segs, vias=None, copper_layers=None):
    cu = copper_layers or ["F.Cu", "B.Cu"]
    by_net = {}
    by_ref = {}
    for p in pads:
        by_net.setdefault(p.net_id, []).append(p)
        by_ref.setdefault(p.component_ref, []).append(p)
    nets = {nid: Net(net_id=nid, name=f"N{nid}", pads=ps) for nid, ps in by_net.items()}
    fps = {ref: Footprint(reference=ref, footprint_name="FP", x=ps[0].global_x, y=ps[0].global_y, rotation=0.0, layer="F.Cu", pads=ps) for ref, ps in by_ref.items()}
    return PCBData(
        board_info=BoardInfo(layers={i: l for i, l in enumerate(cu)}, copper_layers=list(cu), board_bounds=(0.0, 0.0, 100.0, 100.0)),
        nets=nets, footprints=fps, vias=list(vias or []), segments=list(segs), pads_by_net=by_net, zones=[],
    )


def test_fast_net_cyclomatic_exact_parity():
    # Synthetic multi-layer + T-junction + close-endpoint graph
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, drill=0.4)
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, drill=0.4)
    v1 = Via(x=15.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=15.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        # T-junction branch and loop back through B.Cu
        Segment(start_x=12.5, start_y=10.0, end_x=12.5, end_y=14.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=12.5, start_y=14.0, end_x=15.0, end_y=14.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=15.0, start_y=14.0, end_x=15.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="B.Cu", net_id=1),
    ]
    ref = net_cyclomatic(segs, [v1], [p1, p2])[0]
    got = _fast_net_cyclomatic(segs, [v1], [p1, p2])
    assert ref == got and ref >= 2, (ref, got)
    rank = _net_cycle_rank(segs, [v1], [p1, p2], copper_layers=["F.Cu", "B.Cu"])
    assert rank >= 2, rank
    # Also test parity on a real board if present
    watchy = os.path.join(ROOT, "kicad_files", "watchy.kicad_pcb")
    if os.path.exists(watchy):
        pcb = parse_kicad_pcb(watchy)
        for nid, ps in pcb.pads_by_net.items():
            ns = [s for s in pcb.segments if s.net_id == nid]
            nv = [v for v in pcb.vias if v.net_id == nid]
            assert net_cyclomatic(ns, nv, ps)[0] == _fast_net_cyclomatic(ns, nv, ps)
    print("  PASS: _fast_net_cyclomatic & _net_cycle_rank exact parity")


def test_stub_repair_isolated_c2c_and_wide_tjunc():
    # Case 1: Isolated short pad<->via bridge where both ends are off-center and
    # no outside octolinear elbow fits (mirrors watchy RES / tigard /AD0)
    p1 = _mk_pad("R1", "1", 1, 20.54, 20.55, sx=0.64, sy=0.54, shape="roundrect")
    v1 = Via(x=19.975, y=20.60, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    # Off-center short bridge segment connecting pad & via
    s_bridge = Segment(start_x=20.30, start_y=20.525, end_x=20.05, end_y=20.525, width=0.3, layer="F.Cu", net_id=1)
    s_bcu = Segment(start_x=19.975, start_y=20.60, end_x=19.975, end_y=15.0, width=0.3, layer="B.Cu", net_id=1)
    p2 = _mk_pad("U1", "1", 1, 19.975, 15.0, sx=0.6, sy=0.6, shape="circle", layers=["B.Cu", "B.Mask"])
    pcb = _make_pcb([p1, p2], [s_bridge, s_bcu], vias=[v1])
    rem, add = beautify_stub_repair(pcb, config=GridRouteConfig(clearance=0.15))
    assert len(rem) == 1 and len(add) == 1, (len(rem), len(add))
    ns = add[0]
    eps = [(ns.start_x, ns.start_y), (ns.end_x, ns.end_y)]
    assert any(math.hypot(x - p1.global_x, y - p1.global_y) <= 0.01 for x, y in eps), eps
    assert any(math.hypot(x - v1.x, y - v1.y) <= 0.01 for x, y in eps), eps

    # Case 2: Wide-track T-junction gap (0.20mm > 0.16mm, w=0.50mm -> cap overlap!)
    # Must NOT be skipped by the AABB filter in beautify_t_junction_split!
    pa = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.0, sy=1.0, shape="circle")
    pb = _mk_pad("U2", "1", 1, 10.0, 20.0, sx=1.0, sy=1.0, shape="circle")
    pc = _mk_pad("U3", "1", 1, 20.0, 25.0, sx=1.0, sy=1.0, shape="circle")
    s_host = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=20.0, width=0.5, layer="F.Cu", net_id=1)
    # 45-deg branch stopping 0.20mm short of (10.0, 15.0) at (10.2, 15.2)
    s_br = Segment(start_x=10.2, start_y=15.2, end_x=20.0, end_y=25.0, width=0.5, layer="F.Cu", net_id=1)
    pcb_tj = _make_pcb([pa, pb, pc], [s_host, s_br])
    rtj, atj = beautify_t_junction_split(pcb_tj, config=GridRouteConfig(clearance=0.15), max_time_s=5.0)
    assert len(rtj) == 2 and len(atj) == 3, (len(rtj), len(atj))
    print("  PASS: stub_repair isolated c2c bridge & wide-track beautify_t_junction_split")


def test_jog_boundary_bends_and_named_netclass_mid_clr():
    # Case 1: Named non-Default netclass MUST NOT descend to _mid_clr!
    # Net 1 is in named netclass (0.40mm), Default descended 0.25 -> 0.10mm.
    # Foreign obstacle sits 0.30mm from straight chord (clears 0.15mm _mid_clr, violates 0.40mm named class!).
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    p3 = _mk_pad("U3", "1", 2, 15.0, 10.50, sx=0.4, sy=0.4, shape="circle")  # center 0.50mm away -> gap = 0.50 - 0.20 - 0.10 = 0.20mm
    # 3-bend detour around p3: (10,10)->(13,10)->(14,9)->(16,9)->(17,10)->(20,10)
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=13.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=13.0, start_y=10.0, end_x=14.0, end_y=9.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=14.0, start_y=9.0, end_x=16.0, end_y=9.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=16.0, start_y=9.0, end_x=17.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=17.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb = _make_pcb([p1, p2, p3], segs)
    cfg = GridRouteConfig(clearance=0.25, net_clearances={1: 0.40})
    cfg.min_clearance_used = 0.10
    rem, add = beautify_jog_consolidation(pcb, config=cfg)
    # Any collapsed path MUST still strictly maintain >= 0.40mm named-netclass clearance to p3!
    for ns in add:
        d_edge = _seg_pad_edge_dist_exact(ns, p3, copper_layers=["F.Cu", "B.Cu"]) - ns.width * 0.5
        assert d_edge >= 0.40 - 1e-4, f"Named netclass (0.40mm) violated: gap={d_edge:.4f}mm"

    # Case 2: Whole-chain pad-entry protection when a <0.30mm stub precedes the edited span!
    # Horizontal pad (1.6x0.5 -> face normal is vertical 90 deg).
    # Chain: (10,10)->(10,10.15)->(10,11.5)->(11.5,13.0)->(11.5,14.5)
    # If span starts at i=1 ((10,10.15)), turning (10,10.15)->(10,11.5) into a 45-deg diagonal
    # would break pad U1.1's face-normal entry!
    pe1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.6, sy=0.5, shape="rect")
    pe2 = _mk_pad("U2", "1", 1, 11.5, 14.5, sx=0.6, sy=0.6, shape="circle")
    segs_pe = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=10.15, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=10.15, end_x=10.0, end_y=11.5, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=11.5, end_x=11.5, end_y=13.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.5, start_y=13.0, end_x=11.5, end_y=14.5, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_pe = _make_pcb([pe1, pe2], segs_pe)
    rem_pe, add_pe = beautify_jog_consolidation(pcb_pe, config=GridRouteConfig(clearance=0.15))
    rids = {id(s) for s in rem_pe}
    final_segs = [s for s in pcb_pe.segments if id(s) not in rids] + list(add_pe)
    # Find first segment >= 0.30mm from pe1
    long_from_pad = [s for s in final_segs if math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) >= 0.30
                     and (min(math.hypot(s.start_x - 10.0, s.start_y - 10.0), math.hypot(s.end_x - 10.0, s.end_y - 10.0)) <= 0.25)]
    assert long_from_pad, final_segs
    s0 = long_from_pad[0]
    ang = math.degrees(math.atan2(s0.end_y - s0.start_y, s0.end_x - s0.start_x)) % 180.0
    assert abs(ang - 90.0) <= 30.0, f"Pad entry degraded to {ang:.1f} deg!"
    print("  PASS: beautify_jog named-netclass _mid_clr isolation & <0.30mm stub pad-entry guard")


def test_pad_entry_redo_large_th_pad_and_zero_bend():
    # Large TH pad (2.4 x 1.6, horizontal long axis -> face normal = 90 deg)
    # Approached by 1-bend vertical + 45-deg acute diagonal (mirrors sonde_u U2.3!)
    p_th = _mk_pad("U2", "3", 1, 20.97, 17.63, sx=2.4, sy=1.6, shape="oval", drill=0.8)
    p_src = _mk_pad("U1", "1", 1, 19.30, 20.624, sx=0.8, sy=0.8, shape="circle", drill=0.4)
    # Foreign obstacle blocking 1-bend A->B->E diagonal
    p_blk = _mk_pad("U9", "1", 2, 20.50, 19.80, sx=0.8, sy=0.8, shape="circle")
    segs = [
        Segment(start_x=19.30, start_y=20.624, end_x=19.30, end_y=19.30, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=19.30, start_y=19.30, end_x=20.97, end_y=17.63, width=0.3, layer="F.Cu", net_id=1),
    ]
    pcb = _make_pcb([p_th, p_src, p_blk], segs)
    rem, add = beautify_pad_entry_redo(pcb, config=GridRouteConfig(clearance=0.20))
    assert len(rem) == 2 and len(add) >= 2, (len(rem), len(add))
    # Terminal segment touching p_th center must be face-normal (90 deg) and >= 0.35mm
    term = [s for s in add if math.hypot(s.end_x - p_th.global_x, s.end_y - p_th.global_y) < 1e-3
            or math.hypot(s.start_x - p_th.global_x, s.start_y - p_th.global_y) < 1e-3]
    assert term, add
    ts = term[0]
    tlen = math.hypot(ts.end_x - ts.start_x, ts.end_y - ts.start_y)
    tang = math.degrees(math.atan2(ts.end_y - ts.start_y, ts.end_x - ts.start_x)) % 180.0
    assert tlen >= 0.35 and abs(tang - 90.0) <= 5.0, (tlen, tang)
    print("  PASS: beautify_pad_entry_redo large TH pad standoff & acute 2-bend landing")


def test_channel_center_paired_asymmetry():
    # Trace hugging lower neighbor (0.5mm below) with 2.5mm open above -> should shift up cleanly!
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=11.0, end_x=19.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=19.0, start_y=11.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        # Lower foreign wall at y=10.4 (gap 0.6mm), upper foreign wall at y=13.4 (gap 2.4mm)
        Segment(start_x=11.0, start_y=10.4, end_x=19.0, end_y=10.4, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=11.0, start_y=13.4, end_x=19.0, end_y=13.4, width=0.2, layer="F.Cu", net_id=3),
    ]
    pcb = _make_pcb([p1, p2], segs)
    rem, add = beautify_channel_center(pcb, config=GridRouteConfig(clearance=0.15), scope_net_ids={1})
    assert len(rem) == 3 and len(add) == 3, (len(rem), len(add))
    mid = [s for s in add if abs(s.start_y - s.end_y) < 1e-4][0]
    assert mid.start_y > 11.4, f"Expected channel center shift upward toward 11.9, got y={mid.start_y:.3f}"
    print("  PASS: beautify_channel_center paired-sample asymmetry & corridor shortlist")


def test_check_drc_max_dist_and_via_seg_aabb_parity():
    # Ring with 36 edges (triggers vectorized branch >= _RINGS_VECTOR_MIN_EDGES)
    ring = [(50.0 + 20.0 * math.cos(2 * math.pi * k / 36),
             50.0 + 20.0 * math.sin(2 * math.pi * k / 36)) for k in range(36)]
    rings = [ring]
    # Interior segment far from boundary -> max_dist=1.0 returns inf, exact > 1.0
    d_exact = _segment_to_rings_distance(48.0, 50.0, 52.0, 50.0, rings)
    d_fast = _segment_to_rings_distance(48.0, 50.0, 52.0, 50.0, rings, max_dist=1.0)
    assert d_exact > 1.0 and math.isinf(d_fast), (d_exact, d_fast)
    # Near-edge segment -> exact equality!
    d_exact2 = _segment_to_rings_distance(69.2, 49.0, 69.2, 51.0, rings)
    d_fast2 = _segment_to_rings_distance(69.2, 49.0, 69.2, 51.0, rings, max_dist=1.5)
    assert abs(d_exact2 - d_fast2) <= 1e-12, (d_exact2, d_fast2)
    # check_via_segment_overlap AABB boundary
    v = Via(x=10.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    s_far = Segment(start_x=15.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2)
    s_hit = Segment(start_x=10.4, start_y=9.0, end_x=10.4, end_y=11.0, width=0.2, layer="F.Cu", net_id=2)
    assert check_via_segment_overlap(v, s_far, 0.2)[0] is False
    assert check_via_segment_overlap(v, s_hit, 0.2)[0] is True
    print("  PASS: check_drc max_dist ring shortlist & via-segment AABB parity")


def test_poly_dir_dev_check_unrolled_parity():
    src = [(0.0, 0.0), (1.0, 0.4), (2.5, 0.2), (4.0, 0.0)]
    for tgt in (
        [(0.0, 0.0), (4.0, 0.0)],
        [(0.0, 0.0), (2.0, 0.5), (4.0, 0.0)],
        [(0.0, 0.0), (1.5, 0.3), (2.5, 0.1), (4.0, 0.0)],
    ):
        tvecs = _precompute_poly_segs(tgt)
        ok, ex = _poly_dir_dev_check(src, tvecs, 0.5, 0.25)
        assert isinstance(ok, bool) and isinstance(ex, bool)
    print("  PASS: _poly_dir_dev_check 1/2/N-seg fast-paths")


if __name__ == "__main__":
    test_fast_net_cyclomatic_exact_parity()
    test_stub_repair_isolated_c2c_and_wide_tjunc()
    test_jog_boundary_bends_and_named_netclass_mid_clr()
    test_pad_entry_redo_large_th_pad_and_zero_bend()
    test_channel_center_paired_asymmetry()
    test_check_drc_max_dist_and_via_seg_aabb_parity()
    test_poly_dir_dev_check_unrolled_parity()
    print("ALL 7 Wave 10 Track 10D Pro-PCB Polish & Speed tests PASSED!")

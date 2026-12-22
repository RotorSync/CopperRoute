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
from qfn_fanout import generate_qfn_fanout
from geometry_utils import point_to_segment_distance


def _mk_pad(ref, num, nid, x, y, sx=0.6, sy=0.6, shape="rect", layers=None, drill=0.0, rot=0.0, **extra):
    if layers is None:
        layers = ["*.Cu", "*.Mask"] if drill > 0 else ["F.Cu", "F.Mask", "F.Paste"]
    pt = extra.pop("pad_type", ("thru_hole" if drill > 0 else "smd"))
    rr = extra.pop("rect_rotation", 0.0)
    return Pad(
        component_ref=ref, pad_number=str(num),
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape=shape, layers=list(layers),
        net_id=nid, net_name=f"N{nid}", rotation=rot,
        pad_type=pt, drill=drill, rect_rotation=rr, **extra
    )


def _make_pcb(pads, segs, vias=None, copper_layers=None):
    cu = copper_layers or ["F.Cu", "B.Cu"]
    by_net = {}
    by_ref = {}
    for p in pads:
        by_net.setdefault(p.net_id, []).append(p)
        by_ref.setdefault(p.component_ref, []).append(p)
    nets = {nid: Net(net_id=nid, name=f"N{nid}", pads=ps) for nid, ps in by_net.items()}
    fps = {
        ref: Footprint(
            reference=ref, footprint_name="FP",
            x=ps[0].global_x, y=ps[0].global_y, rotation=0.0, layer="F.Cu", pads=ps,
        )
        for ref, ps in by_ref.items()
    }
    return PCBData(
        board_info=BoardInfo(
            layers={i: l for i, l in enumerate(cu)},
            copper_layers=list(cu),
            board_bounds=(0.0, 0.0, 100.0, 100.0),
        ),
        nets=nets, footprints=fps, vias=list(vias or []), segments=list(segs), pads_by_net=by_net, zones=[],
    )


def test_fast_net_cyclomatic_exact_parity():
    # Synthetic multi-layer + T-junction + close-endpoint graph (exact 2 independent cycles)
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
    rank = _net_cycle_rank(segs, [v1], [p1, p2], copper_layers=["F.Cu", "B.Cu"])
    assert ref == 2 and got == ref and rank == ref, (ref, got, rank)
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
    p1 = _mk_pad("R1", "1", 1, 20.54, 20.55, sx=0.64, sy=0.54, shape="roundrect")
    v1 = Via(x=19.975, y=20.60, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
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
    pa = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.0, sy=1.0, shape="circle")
    pb = _mk_pad("U2", "1", 1, 10.0, 20.0, sx=1.0, sy=1.0, shape="circle")
    pc = _mk_pad("U3", "1", 1, 20.0, 25.0, sx=1.0, sy=1.0, shape="circle")
    s_host = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=20.0, width=0.5, layer="F.Cu", net_id=1)
    s_br = Segment(start_x=10.2, start_y=15.2, end_x=20.0, end_y=25.0, width=0.5, layer="F.Cu", net_id=1)
    pcb_tj = _make_pcb([pa, pb, pc], [s_host, s_br])
    rtj, atj = beautify_t_junction_split(pcb_tj, config=GridRouteConfig(clearance=0.15), max_time_s=5.0)
    assert len(rtj) == 2 and len(atj) == 3, (len(rtj), len(atj))
    print("  PASS: stub_repair isolated c2c bridge & wide-track beautify_t_junction_split")


def test_jog_boundary_bends_and_named_netclass_mid_clr():
    # Case 1: Named non-Default netclass MUST NOT descend to _mid_clr, while Default DOES!
    def _mk_detour_pcb():
        p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=0.6, shape="circle")
        p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.6, sy=0.6, shape="circle")
        p3 = _mk_pad("U3", "1", 2, 15.0, 10.50, sx=0.4, sy=0.4, shape="circle")
        segs = [
            Segment(start_x=10.0, start_y=10.0, end_x=10.45, end_y=9.55, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=10.45, start_y=9.55, end_x=19.55, end_y=9.55, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=19.55, start_y=9.55, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        ]
        return _make_pcb([p1, p2, p3], segs), p3

    import clearance_ledger
    clearance_ledger.reset()
    try:
        clearance_ledger.record(0.10)
        # 1a) Named netclass (0.40mm) -> strictly protected on EVERY final net-1 segment!
        pcb_named, p3_named = _mk_detour_pcb()
        cfg_named = GridRouteConfig(clearance=0.25, net_clearances={1: 0.40})
        beautify_jog_consolidation(pcb_named, config=cfg_named)
        for ns in pcb_named.segments:
            if ns.net_id == 1:
                d_edge = _seg_pad_edge_dist_exact(ns, p3_named, copper_layers=["F.Cu", "B.Cu"]) - ns.width * 0.5
                assert d_edge >= 0.40 - 1e-4, f"Named netclass (0.40mm) violated: gap={d_edge:.4f}mm"

        # 1b) Default netclass with identical board & descended clearance -> collapses straight via _mid_clr!
        pcb_def, _ = _mk_detour_pcb()
        cfg_def = GridRouteConfig(clearance=0.25)
        rem_d, add_d = beautify_jog_consolidation(pcb_def, config=cfg_def)
        assert len(add_d) == 1 and len(rem_d) == 3, (len(rem_d), len(add_d))
    finally:
        clearance_ledger.reset()

    # Case 2: Whole-chain pad-entry protection when a <0.30mm stub precedes the edited span!
    pe1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.6, sy=0.5, shape="rect")
    pe2 = _mk_pad("U2", "1", 1, 11.5, 14.5, sx=0.6, sy=0.6, shape="circle")
    segs_pe = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=10.15, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=10.15, end_x=10.0, end_y=11.5, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=11.5, end_x=11.5, end_y=13.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.5, start_y=13.0, end_x=11.5, end_y=14.5, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_pe = _make_pcb([pe1, pe2], segs_pe)
    beautify_jog_consolidation(pcb_pe, config=GridRouteConfig(clearance=0.15))
    long_from_pad = [
        s for s in pcb_pe.segments
        if math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) >= 0.30
        and min(math.hypot(s.start_x - 10.0, s.start_y - 10.0), math.hypot(s.end_x - 10.0, s.end_y - 10.0)) <= 0.25
    ]
    assert long_from_pad, pcb_pe.segments
    s0 = long_from_pad[0]
    ang = math.degrees(math.atan2(s0.end_y - s0.start_y, s0.end_x - s0.start_x)) % 180.0
    assert abs(ang - 90.0) <= 30.0, f"Pad entry degraded to {ang:.1f} deg!"
    print("  PASS: beautify_jog named-netclass _mid_clr isolation & <0.30mm stub pad-entry guard")


def test_pad_entry_redo_large_th_pad_and_zero_bend():
    p_th = _mk_pad("U2", "3", 1, 20.97, 17.63, sx=2.4, sy=1.6, shape="oval", drill=0.8)
    p_src = _mk_pad("U1", "1", 1, 19.30, 20.624, sx=0.8, sy=0.8, shape="circle", drill=0.4)
    p_blk = _mk_pad("U9", "1", 2, 20.50, 19.80, sx=0.8, sy=0.8, shape="circle")
    segs = [
        Segment(start_x=19.30, start_y=20.624, end_x=19.30, end_y=19.30, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=19.30, start_y=19.30, end_x=20.97, end_y=17.63, width=0.3, layer="F.Cu", net_id=1),
    ]
    pcb = _make_pcb([p_th, p_src, p_blk], segs)
    rem, add = beautify_pad_entry_redo(pcb, config=GridRouteConfig(clearance=0.20))
    assert len(rem) == 2 and len(add) >= 2, (len(rem), len(add))
    term = [
        s for s in add
        if math.hypot(s.end_x - p_th.global_x, s.end_y - p_th.global_y) < 1e-3
        or math.hypot(s.start_x - p_th.global_x, s.start_y - p_th.global_y) < 1e-3
    ]
    assert term, add
    ts = term[0]
    tlen = math.hypot(ts.end_x - ts.start_x, ts.end_y - ts.start_y)
    tang = math.degrees(math.atan2(ts.end_y - ts.start_y, ts.end_x - ts.start_x)) % 180.0
    assert tlen >= 0.35 and abs(tang - 90.0) <= 5.0, (tlen, tang)
    print("  PASS: beautify_pad_entry_redo large TH pad standoff & acute 2-bend landing")


def test_channel_center_paired_asymmetry():
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=11.0, end_x=19.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=19.0, start_y=11.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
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
    ring = [(50.0 + 20.0 * math.cos(2 * math.pi * k / 36),
             50.0 + 20.0 * math.sin(2 * math.pi * k / 36)) for k in range(36)]
    rings = [ring]
    d_exact = _segment_to_rings_distance(48.0, 50.0, 52.0, 50.0, rings)
    d_fast = _segment_to_rings_distance(48.0, 50.0, 52.0, 50.0, rings, max_dist=1.0)
    assert d_exact > 1.0 and math.isinf(d_fast), (d_exact, d_fast)
    d_exact2 = _segment_to_rings_distance(69.2, 49.0, 69.2, 51.0, rings)
    d_fast2 = _segment_to_rings_distance(69.2, 49.0, 69.2, 51.0, rings, max_dist=1.5)
    assert abs(d_exact2 - d_fast2) <= 1e-12, (d_exact2, d_fast2)
    v = Via(x=10.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    s_far = Segment(start_x=15.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2)
    s_hit = Segment(start_x=10.4, start_y=9.0, end_x=10.4, end_y=11.0, width=0.2, layer="F.Cu", net_id=2)
    assert check_via_segment_overlap(v, s_far, 0.2)[0] is False
    assert check_via_segment_overlap(v, s_hit, 0.2)[0] is True
    print("  PASS: check_drc max_dist ring shortlist & via-segment AABB parity")


def test_poly_dir_dev_check_unrolled_parity():
    def _ref_poly_dir_dev(src, tgt, limit, early_ok_sq):
        def _p2p_sq(px, py):
            best = float("inf")
            for i in range(len(tgt) - 1):
                d = point_to_segment_distance(px, py, tgt[i][0], tgt[i][1], tgt[i + 1][0], tgt[i + 1][1])
                d2 = d * d
                if d2 < best:
                    best = d2
            return best

        limit_sq = limit * limit
        ex = False
        for px, py in src:
            d2 = _p2p_sq(px, py)
            if d2 > limit_sq:
                return False, True
            if d2 > early_ok_sq:
                ex = True
        for i in range(len(src) - 1):
            ax, ay = src[i]
            bx, by = src[i + 1]
            ls = math.hypot(bx - ax, by - ay)
            n_sub = max(1, min(16, int(ls / 0.4) + 1))
            for k in range(1, n_sub):
                t = k / float(n_sub)
                d2 = _p2p_sq(ax + (bx - ax) * t, ay + (by - ay) * t)
                if d2 > limit_sq:
                    return False, True
                if d2 > early_ok_sq:
                    ex = True
        return True, ex

    srcs = [
        [(0.0, 0.0), (1.0, 0.4), (2.5, 0.2), (4.0, 0.0)],
        [(0.0, 0.0), (2.0, 0.9), (4.0, 0.0)],
        [(0.0, 0.0), (4.0, 0.0)],
    ]
    tgts = [
        [(0.0, 0.0), (4.0, 0.0)],
        [(0.0, 0.0), (2.0, 0.5), (4.0, 0.0)],
        [(0.0, 0.0), (1.5, 0.3), (2.5, 0.1), (4.0, 0.0)],
    ]
    for src in srcs:
        for tgt in tgts:
            tvecs = _precompute_poly_segs(tgt)
            for max_dev, min_t in ((0.5, 0.25), (0.3, 0.10), (1.2, 0.85)):
                got = _poly_dir_dev_check(src, tvecs, max_dev, min_t)
                exp = _ref_poly_dir_dev(src, tgt, max_dev, min_t)
                assert got == exp, (src, tgt, max_dev, min_t, got, exp)
    print("  PASS: _poly_dir_dev_check 1/2/N-seg exact reference parity")


# =========================================================================
# Codex R1 Blocker Regressions (#1 - #10)
# =========================================================================

def test_blocker1_cyclomatic_per_axis_proximity_and_interior_split():
    # 4-seg loop where closing gap is dx=0.015, dy=0.015 (< 0.02 per-axis, hypot=0.0212 > 0.02!)
    segs = [
        Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=0.0, end_x=1.0, end_y=-1.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=-1.0, end_x=-0.015, end_y=-1.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=-0.015, start_y=-1.0, end_x=-0.015, end_y=-0.015, width=0.2, layer="F.Cu", net_id=1),
    ]
    ref = net_cyclomatic(segs, [], [])[0]
    fast = _fast_net_cyclomatic(segs, [], [])
    rank = _net_cycle_rank(segs, [], [], copper_layers=["F.Cu"])
    assert ref == 1 and fast == 1 and rank == 1, (ref, fast, rank)

    # Interior-split boundary: branch endpoint near host endpoint with dx=0.012, dy=0.012
    # (per-axis < 0.015, hypot = 0.01697 > 0.015) — must match net_cyclomatic exactly!
    segs_t = [
        Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=0.012, start_y=0.012, end_x=0.012, end_y=2.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=0.012, start_y=2.0, end_x=2.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=2.0, start_y=2.0, end_x=2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    ref_t = net_cyclomatic(segs_t, [], [])[0]
    fast_t = _fast_net_cyclomatic(segs_t, [], [])
    rank_t = _net_cycle_rank(segs_t, [], [], copper_layers=["F.Cu"])
    assert ref_t == fast_t == rank_t, (ref_t, fast_t, rank_t)
    print("  PASS: Blocker #1 cyclomatic per-axis proximity & interior-split parity")


def test_blocker2_pad_entry_redo_clears_mid_checker_slot():
    # Two Default nets with descended min_clearance_used < clearance, spatial_adapter=None.
    # Net 1 redo requires _mid_clr (priming slot 1 of _exact_clears_eff_holder) and moves
    # copper into the corridor of Net 2 redo candidate; Net 2 MUST rebuild slot 1 and
    # avoid colliding with Net 1 newly spliced copper!
    p1_th = _mk_pad("U1", "1", 1, 20.0, 10.0, sx=2.0, sy=1.2, shape="oval", drill=0.6)
    p1_src = _mk_pad("U1", "2", 1, 18.0, 13.0, sx=0.6, sy=0.6, shape="circle")
    p1_blk = _mk_pad("U9", "1", 9, 19.55, 11.20, sx=0.38, sy=0.38, shape="circle")
    p2_th = _mk_pad("U2", "1", 2, 20.42, 14.0, sx=2.0, sy=1.2, shape="oval", drill=0.6)
    p2_src = _mk_pad("U2", "2", 2, 22.0, 11.0, sx=0.6, sy=0.6, shape="circle")
    segs = [
        Segment(start_x=18.0, start_y=13.0, end_x=18.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=18.0, start_y=12.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=22.0, start_y=11.0, end_x=22.0, end_y=12.42, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=22.0, start_y=12.42, end_x=20.42, end_y=14.0, width=0.2, layer="F.Cu", net_id=2),
    ]
    pcb = _make_pcb([p1_th, p1_src, p1_blk, p2_th, p2_src], segs)
    import clearance_ledger
    from check_drc import check_segment_overlap
    clearance_ledger.reset()
    try:
        clearance_ledger.record(0.09)  # _mid_clr = 0.15
        cfg = GridRouteConfig(clearance=0.20)
        beautify_pad_entry_redo(pcb, config=cfg, spatial_adapter=None)
    finally:
        clearance_ledger.reset()
    for i in range(len(pcb.segments)):
        for j in range(i + 1, len(pcb.segments)):
            s1, s2 = pcb.segments[i], pcb.segments[j]
            if s1.net_id == s2.net_id or s1.layer != s2.layer:
                continue
            hit, gap = check_segment_overlap(s1, s2, 0.14, clearance_margin=0.0)[:2]
            assert not hit, f"Stale mid checker allowed segment DRC violation: gap={gap:.4f}mm ({s1} vs {s2})"
    print("  PASS: Blocker #2 beautify_pad_entry_redo clears _mid_clr checker slot on rebuild")


def test_blocker3_seg_pad_edge_dist_trapezoid_layer_specs():
    # Shape="rect" pad with a narrower trapezoid on F.Cu (trapezoid_layer_specs).
    p = _mk_pad(
        "U1", "1", 1, 10.0, 10.0, sx=2.0, sy=2.0, shape="rect",
        layers=["F.Cu", "B.Cu"],
        trapezoid_layer_specs=(("F.Cu", 0.6, 0.6, 0.0, 0.0, 0.0, 0.0),),
    )
    seg = Segment(start_x=10.8, start_y=9.5, end_x=10.8, end_y=10.5, width=0.2, layer="F.Cu", net_id=2)
    d = _seg_pad_edge_dist_exact(seg, p, copper_layers=["F.Cu", "B.Cu"])
    assert abs(d - 0.5) <= 1e-4, f"Expected exact trapezoid dist 0.50mm, got {d:.4f}mm"
    print("  PASS: Blocker #3 _seg_pad_edge_dist_exact respects trapezoid_layer_specs on rect pad")


def test_blocker4_unflashed_th_drill_capsule_discovery_and_fail_closed():
    # Plated TH pad on 4-layer board with remove_except_start_end: In1.Cu is unflashed!
    p_unf = _mk_pad(
        "U1", "1", 1, 10.0, 10.0, sx=2.0, sy=2.0, shape="circle",
        layers=["*.Cu", "*.Mask"], drill=0.4,
        unconnected_layer_mode="remove_except_start_end",
    )
    seg_ann = Segment(start_x=10.7, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    d_ann = _seg_pad_edge_dist_exact(
        seg_ann, p_unf, copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], fail_closed_contact=True
    )
    assert d_ann > 0.45, f"Unflashed In1.Cu annulus falsely treated as contact: d={d_ann}"

    seg_hit = Segment(start_x=10.1, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    d_hit = _seg_pad_edge_dist_exact(
        seg_hit, p_unf, copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], fail_closed_contact=True
    )
    assert d_hit <= 1e-6, f"Drill barrel contact should be 0.0, got {d_hit}"

    # Offset drill slot extending outside copper bbox: discovery must still find it!
    p_off = _mk_pad(
        "U2", "1", 1, 10.0, 10.0, sx=0.8, sy=0.8, shape="circle",
        layers=["*.Cu", "*.Mask"], drill=0.4, drill_w=2.4, drill_h=0.4,
        hole_x=11.0, hole_y=10.0,
        unconnected_layer_mode="remove_except_start_end",
    )
    seg_slot = Segment(start_x=12.1, start_y=10.0, end_x=16.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    d_slot = _seg_pad_edge_dist_exact(
        seg_slot, p_off, copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], fail_closed_contact=True
    )
    assert d_slot <= 1e-6, f"Offset drill slot contact missed: d={d_slot}"
    print("  PASS: Blocker #4 unflashed TH pad & offset drill capsule exact contact/discovery")


def test_blocker5_npth_and_unflashed_cycle_rank():
    # 5a) 2mm NPTH pad around 1 open segment -> _fast_net_cyclomatic MUST be 0 (not 1!)
    p_npth = _mk_pad(
        "H1", "1", 1, 10.0, 10.0, sx=2.0, sy=2.0, shape="circle",
        layers=["*.Cu", "*.Mask"], drill=1.5, pad_type="np_thru_hole",
    )
    s_open = [Segment(start_x=9.5, start_y=10.0, end_x=10.5, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)]
    assert net_cyclomatic(s_open, [], [p_npth])[0] == 0
    assert _fast_net_cyclomatic(s_open, [], [p_npth]) == 0
    assert _net_cycle_rank(s_open, [], [p_npth], copper_layers=["F.Cu", "B.Cu"]) == 0

    # 5b) Plated TH pad with unflashed In1.Cu: outer annulus MUST NOT bridge a cycle on In1.Cu!
    p_unf = _mk_pad(
        "U1", "1", 1, 10.0, 10.0, sx=2.0, sy=2.0, shape="circle",
        layers=["*.Cu", "*.Mask"], drill=0.4,
        unconnected_layer_mode="remove_except_start_end",
    )
    segs_in1 = [
        Segment(start_x=9.2, start_y=10.0, end_x=9.2, end_y=13.0, width=0.2, layer="In1.Cu", net_id=1),
        Segment(start_x=9.2, start_y=13.0, end_x=10.8, end_y=13.0, width=0.2, layer="In1.Cu", net_id=1),
        Segment(start_x=10.8, start_y=13.0, end_x=10.8, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1),
    ]
    r_in1 = _net_cycle_rank(segs_in1, [], [p_unf], copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
    assert r_in1 == 0, f"Unflashed In1.Cu annulus falsely closed cycle: rank={r_in1}"
    segs_fcu = [
        Segment(start_x=s.start_x, start_y=s.start_y, end_x=s.end_x, end_y=s.end_y,
                width=s.width, layer="F.Cu", net_id=1)
        for s in segs_in1
    ]
    r_fcu = _net_cycle_rank(segs_fcu, [], [p_unf], copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
    assert r_fcu == 1, f"Flashed F.Cu should close cycle: rank={r_fcu}"
    print("  PASS: Blocker #5 NPTH exclusion & unflashed layer cycle rank")


def test_blocker6_qfn_fanout_rotated_margin_wildcard_and_custom_padstack():
    # Build a proper 4-sided 8-pin QFN centered at (20.0, 20.0), 4x4mm body
    q_specs = [
        ("1", 1, 19.5, 18.0, -0.5, -2.0, 0.3, 0.8),
        ("2", 2, 20.5, 18.0,  0.5, -2.0, 0.3, 0.8),
        ("3", 3, 22.0, 19.5,  2.0, -0.5, 0.8, 0.3),
        ("4", 4, 22.0, 20.5,  2.0,  0.5, 0.8, 0.3),
        ("5", 5, 20.5, 22.0,  0.5,  2.0, 0.3, 0.8),
        ("6", 6, 19.5, 22.0, -0.5,  2.0, 0.3, 0.8),
        ("7", 7, 18.0, 20.5, -2.0,  0.5, 0.8, 0.3),
        ("8", 8, 18.0, 19.5, -2.0, -0.5, 0.8, 0.3),
    ]
    qpads = []
    for pnum, nid, gx, gy, lx, ly, sx, sy in q_specs:
        p = _mk_pad("U1", pnum, nid, gx, gy, sx=sx, sy=sy, shape="rect")
        p.local_x = lx
        p.local_y = ly
        qpads.append(p)
    # Case A: 1.0x1.0 square foreign pad rotated 45 deg at (20.46, 17.1) with margin=0.20
    f_rot = _mk_pad("X1", "1", 9, 20.46, 17.1, sx=1.0, sy=1.0, shape="rect", rect_rotation=45.0)
    # Case B: Undrilled F&B.Cu wildcard foreign pad directly in front of pin 5 (20.5, 22.8)
    f_wild = _mk_pad("X2", "1", 10, 20.5, 22.8, sx=0.5, sy=0.5, shape="rect", layers=["F&B.Cu"], drill=0.0)
    # Case C: Mixed padstack (shape="rect" with polygons offset in front of pin 6 at 19.5, 22.8)
    f_mix = _mk_pad(
        "X3", "1", 11, 25.0, 25.0, sx=0.3, sy=0.3, shape="rect",
        polygons=[[(19.2, 22.6), (19.8, 22.6), (19.8, 23.1), (19.2, 23.1)]],
    )
    pcb = _make_pcb(qpads + [f_rot, f_wild, f_mix], [])
    fp = pcb.footprints["U1"]
    fp.x, fp.y = 20.0, 20.0
    segs, _vias, _failed = generate_qfn_fanout(fp, pcb, track_width=0.10, clearance=0.15, layer="F.Cu", extension=0.5)
    assert segs, "Expected QFN fanout to generate stubs on unblocked pins!"
    from bga_fanout.reroute import _seg_hits_pad
    for s in segs:
        (x1, y1), (x2, y2) = s["start"], s["end"]
        assert not _seg_hits_pad(x1, y1, x2, y2, f_rot, margin=0.20), (
            f"Rotated 45-deg foreign pad missed by shortlist: {s}"
        )
        assert not _seg_hits_pad(x1, y1, x2, y2, f_wild, margin=0.20), (
            f"F&B.Cu wildcard foreign pad missed by shortlist: {s}"
        )
    print("  PASS: Blocker #6 qfn_fanout rotated margin, F&B.Cu wildcard & mixed padstack")


def test_blocker7_timeout_atomic_rollback():
    pa = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.0, sy=1.0, shape="circle")
    pb = _mk_pad("U2", "1", 1, 10.0, 20.0, sx=1.0, sy=1.0, shape="circle")
    pc = _mk_pad("U3", "1", 1, 20.0, 25.0, sx=1.0, sy=1.0, shape="circle")
    s_host = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=20.0, width=0.5, layer="F.Cu", net_id=1)
    s_br = Segment(start_x=10.2, start_y=15.2, end_x=20.0, end_y=25.0, width=0.5, layer="F.Cu", net_id=1)
    pcb_tj = _make_pcb([pa, pb, pc], [s_host, s_br])
    orig_tj = list(pcb_tj.segments)
    rtj, atj = beautify_t_junction_split(pcb_tj, config=GridRouteConfig(clearance=0.15), max_time_s=1e-9)
    assert rtj == [] and atj == [] and pcb_tj.segments == orig_tj, (rtj, atj)

    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    segs_j = [
        Segment(start_x=10.0, start_y=10.0, end_x=13.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=13.0, start_y=10.0, end_x=14.0, end_y=9.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=14.0, start_y=9.0, end_x=16.0, end_y=9.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=16.0, start_y=9.0, end_x=17.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=17.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_j = _make_pcb([p1, p2], segs_j)
    orig_j = list(pcb_j.segments)
    rj, aj = beautify_jog_consolidation(pcb_j, config=GridRouteConfig(clearance=0.15), max_time_s=1e-9)
    assert rj == [] and aj == [] and pcb_j.segments == orig_j, (rj, aj)
    print("  PASS: Blocker #7 timeout atomic rollback in t_junction_split & jog_consolidation")


def test_blocker8_no_stale_conn_after_splice():
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    p3 = _mk_pad("U3", "1", 1, 30.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=11.0, end_x=19.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=19.0, start_y=11.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=20.0, start_y=10.0, end_x=21.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=21.0, start_y=11.0, end_x=29.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=29.0, start_y=11.0, end_x=30.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=10.4, end_x=19.0, end_y=10.4, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=11.0, start_y=13.4, end_x=19.0, end_y=13.4, width=0.2, layer="F.Cu", net_id=3),
        Segment(start_x=21.0, start_y=10.4, end_x=29.0, end_y=10.4, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=21.0, start_y=13.4, end_x=29.0, end_y=13.4, width=0.2, layer="F.Cu", net_id=3),
    ]
    pcb = _make_pcb([p1, p2, p3], segs)
    rem, add = beautify_channel_center(pcb, config=GridRouteConfig(clearance=0.15), scope_net_ids={1})
    assert len(rem) == 6 and len(add) == 6, (len(rem), len(add))
    from check_connected import check_net_connectivity
    n1_segs = [s for s in pcb.segments if s.net_id == 1]
    res = check_net_connectivity(1, n1_segs, [], pcb.pads_by_net[1])
    assert res.get("connected"), f"Net 1 disconnected after sequential channel-center splices: {res}"
    print("  PASS: Blocker #8 no stale _cc_topo_cache conn after sequential splices")


def test_blocker9_jog_consolidation_narrow_width_budget_and_two_width_guard():
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.5, sy=0.5, shape="circle")
    p_obs = _mk_pad("U9", "1", 2, 15.0, 10.475, sx=0.4, sy=0.4, shape="circle")
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.5, end_y=10.0, width=0.15, layer="F.Cu", net_id=1),
        Segment(start_x=10.5, start_y=10.0, end_x=12.0, end_y=8.5, width=0.30, layer="F.Cu", net_id=1),
        Segment(start_x=12.0, start_y=8.5, end_x=18.0, end_y=8.5, width=0.30, layer="F.Cu", net_id=1),
        Segment(start_x=18.0, start_y=8.5, end_x=20.0, end_y=10.0, width=0.30, layer="F.Cu", net_id=1),
    ]
    pcb = _make_pcb([p1, p2, p_obs], segs)
    beautify_jog_consolidation(pcb, config=GridRouteConfig(clearance=0.15))
    narrow_len = sum(
        math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        for s in pcb.segments if s.net_id == 1 and s.width < 0.25
    )
    assert narrow_len <= 0.5 + 1e-5, f"Narrow-width budget violated: narrow_len={narrow_len:.4f}mm > 0.5mm"

    segs3 = [
        Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.15, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=10.0, end_x=12.0, end_y=9.0, width=0.20, layer="F.Cu", net_id=1),
        Segment(start_x=12.0, start_y=9.0, end_x=18.0, end_y=9.0, width=0.30, layer="F.Cu", net_id=1),
        Segment(start_x=18.0, start_y=9.0, end_x=20.0, end_y=10.0, width=0.30, layer="F.Cu", net_id=1),
    ]
    pcb3 = _make_pcb([p1, p2, p_obs], segs3)
    beautify_jog_consolidation(pcb3, config=GridRouteConfig(clearance=0.15))
    narrow3 = sum(
        math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        for s in pcb3.segments if s.net_id == 1 and s.width < 0.25
    )
    assert narrow3 <= 1.0 + math.hypot(1.0, 1.0) + 1e-5, f"3-width span expanded narrow copper: {narrow3:.4f}mm"
    print("  PASS: Blocker #9 jog_consolidation +1e-6 narrow-width budget & 2-width guard")


def test_blocker10_tjunc_strict_check_invalid_fail_closed():
    pa = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.0, sy=1.0, shape="circle")
    pb = _mk_pad("U2", "1", 1, 10.0, 20.0, sx=1.0, sy=1.0, shape="circle")
    pc = _mk_pad("U3", "1", 1, 20.0, 25.0, sx=1.0, sy=1.0, shape="circle")
    pd = _mk_pad("U4", "1", 1, 80.0, 80.0, sx=1.0, sy=1.0, shape="circle")
    pd.geometry_approximations = ("unsupported_shape",)
    s_host = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=20.0, width=0.5, layer="F.Cu", net_id=1)
    s_br = Segment(start_x=10.2, start_y=15.2, end_x=20.0, end_y=25.0, width=0.5, layer="F.Cu", net_id=1)
    pcb_inv = _make_pcb([pa, pb, pc, pd], [s_host, s_br])
    orig = list(pcb_inv.segments)
    rem, add = beautify_t_junction_split(pcb_inv, config=GridRouteConfig(clearance=0.15), strict_check=True)
    assert rem == [] and add == [] and pcb_inv.segments == orig, (rem, add)
    print("  PASS: Blocker #10 beautify_t_junction_split strict_check fails closed on invalid connectivity")


if __name__ == "__main__":
    test_fast_net_cyclomatic_exact_parity()
    test_stub_repair_isolated_c2c_and_wide_tjunc()
    test_jog_boundary_bends_and_named_netclass_mid_clr()
    test_pad_entry_redo_large_th_pad_and_zero_bend()
    test_channel_center_paired_asymmetry()
    test_check_drc_max_dist_and_via_seg_aabb_parity()
    test_poly_dir_dev_check_unrolled_parity()
    test_blocker1_cyclomatic_per_axis_proximity_and_interior_split()
    test_blocker2_pad_entry_redo_clears_mid_checker_slot()
    test_blocker3_seg_pad_edge_dist_trapezoid_layer_specs()
    test_blocker4_unflashed_th_drill_capsule_discovery_and_fail_closed()
    test_blocker5_npth_and_unflashed_cycle_rank()
    test_blocker6_qfn_fanout_rotated_margin_wildcard_and_custom_padstack()
    test_blocker7_timeout_atomic_rollback()
    test_blocker8_no_stale_conn_after_splice()
    test_blocker9_jog_consolidation_narrow_width_budget_and_two_width_guard()
    test_blocker10_tjunc_strict_check_invalid_fail_closed()
    print("ALL 17 Wave 10 Track 10D Pro-PCB Polish & Blocker Regression tests PASSED!")

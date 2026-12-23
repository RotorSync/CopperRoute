#!/usr/bin/env python3
"""Behavioral & regression tests for Wave 10 Track 10D (Pro-PCB Quality & Speed)."""
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "py_tools"))

from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment, Via, Zone, parse_kicad_pcb, pad_copper_polygons
from routing_config import GridRouteConfig
from beautify import beautify_channel_center, beautify_pad_entry, _seg_pad_edge_dist_exact
from beautify_jog import beautify_jog_consolidation, beautify_pad_entry_redo, _poly_dir_dev_check, _precompute_poly_segs
from beautify_stub_repair import (
    beautify_stub_repair,
    beautify_t_junction_split,
    _fast_net_cyclomatic,
    _net_cycle_rank,
    _local_splice_preserves_connectivity,
)
from check_cycles import net_cyclomatic
from check_drc import _segment_to_rings_distance, check_via_segment_overlap, check_segment_overlap, _segment_to_polys_distance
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


def _apply_edits(pcb, rem, add):
    rids = {id(s) for s in rem}
    return [s for s in pcb.segments if id(s) not in rids] + list(add)


def test_fast_net_cyclomatic_exact_parity():
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, drill=0.4)
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, drill=0.4)
    v1 = Via(x=15.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=15.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=12.5, start_y=10.0, end_x=12.5, end_y=14.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=12.5, start_y=14.0, end_x=15.0, end_y=14.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=15.0, start_y=14.0, end_x=15.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="B.Cu", net_id=1),
    ]
    ref = net_cyclomatic(segs, [v1], [p1, p2])[0]
    got = _fast_net_cyclomatic(segs, [v1], [p1, p2])
    rank = _net_cycle_rank(segs, [v1], [p1, p2], copper_layers=["F.Cu", "B.Cu"])
    assert ref == 2 and got == ref and rank == ref, (ref, got, rank)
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
        # 1a) Named netclass (0.40mm) -> strictly protected on EVERY applied net-1 segment!
        pcb_named, p3_named = _mk_detour_pcb()
        cfg_named = GridRouteConfig(clearance=0.25, net_clearances={1: 0.40})
        rem_n, add_n = beautify_jog_consolidation(pcb_named, config=cfg_named)
        final_named = _apply_edits(pcb_named, rem_n, add_n)
        assert rem_n == [] and add_n == [], (rem_n, add_n)
        for ns in final_named:
            if ns.net_id == 1:
                d_edge = _seg_pad_edge_dist_exact(ns, p3_named, copper_layers=["F.Cu", "B.Cu"]) - ns.width * 0.5
                assert d_edge >= 0.40 - 1e-4, f"Named netclass (0.40mm) violated: gap={d_edge:.4f}mm"

        # 1b) Default netclass with identical board & descended clearance -> collapses straight via _mid_clr!
        pcb_def, _ = _mk_detour_pcb()
        cfg_def = GridRouteConfig(clearance=0.25)
        rem_d, add_d = beautify_jog_consolidation(pcb_def, config=cfg_def)
        final_def = _apply_edits(pcb_def, rem_d, add_d)
        assert len(add_d) == 1 and len(rem_d) == 3 and len(final_def) == 1, (len(rem_d), len(add_d), len(final_def))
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
    rem_pe, add_pe = beautify_jog_consolidation(pcb_pe, config=GridRouteConfig(clearance=0.15))
    final_pe = _apply_edits(pcb_pe, rem_pe, add_pe)
    long_from_pad = [
        s for s in final_pe
        if math.hypot(s.end_x - s.start_x, s.end_y - s.start_y) >= 0.30
        and min(math.hypot(s.start_x - 10.0, s.start_y - 10.0), math.hypot(s.end_x - 10.0, s.end_y - 10.0)) <= 0.25
    ]
    assert long_from_pad, final_pe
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
# Codex R1 & R2 Blocker Regressions
# =========================================================================

def test_blocker1_and_r2_b3_cyclomatic_exact_parity():
    # R1 Blocker #1: 4-seg F.Cu loop with per-axis dx=0.015, dy=0.015 (hypot=0.0212 > 0.02)
    segs = [
        Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=0.0, end_x=1.0, end_y=-1.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=-1.0, end_x=-0.015, end_y=-1.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=-0.015, start_y=-1.0, end_x=-0.015, end_y=-0.015, width=0.2, layer="F.Cu", net_id=1),
    ]
    assert net_cyclomatic(segs, [], [])[0] == _fast_net_cyclomatic(segs, [], []) == _net_cycle_rank(segs, [], [], copper_layers=["F.Cu"]) == 1

    # R2 Blocker #3a: clamped projection interior split
    s3a = [
        Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=0.0, end_x=1.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=1.0, end_x=-0.02, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    r3a = (net_cyclomatic(s3a, [], [])[0], _fast_net_cyclomatic(s3a, [], []), _net_cycle_rank(s3a, [], [], copper_layers=["F.Cu"]))
    assert r3a == (2, 2, 2), r3a

    # R2 Blocker #3b: short host inclusive boundary rounding
    s3b = [
        Segment(start_x=-0.04, start_y=-0.04, end_x=0.1, end_y=0.03, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=0.1, start_y=0.05, end_x=0.06, end_y=0.008, width=0.2, layer="F.Cu", net_id=1),
    ]
    r3b = (net_cyclomatic(s3b, [], [])[0], _fast_net_cyclomatic(s3b, [], []), _net_cycle_rank(s3b, [], [], copper_layers=["F.Cu"]))
    assert r3b == (2, 2, 2), r3b
    # R3 B4: near-pair hypot vs sqrt tie-breaking parity (12,000-case random reproducer)
    s3c = [
        Segment(start_x=-0.05, start_y=0.0, end_x=0.01, end_y=0.02, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=0.03, start_y=0.05, end_x=-0.04, end_y=0.01, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=0.02, start_y=0.01, end_x=0.0, end_y=0.03, width=0.2, layer="F.Cu", net_id=1),
    ]
    r3c = (net_cyclomatic(s3c, [], [])[0], _fast_net_cyclomatic(s3c, [], []), _net_cycle_rank(s3c, [], [], copper_layers=["F.Cu"]))
    assert r3c == (1, 1, 1), r3c
    print("  PASS: R1 B1, R2 B3 & R3 B4 cyclomatic per-axis, interior-split & hypot ordering parity")


def test_blocker2_pad_entry_redo_clears_mid_checker_slot():
    # Two Default nets with descended clearance, spatial_adapter=None.
    # Net 1 redo runs (must produce edits!) and primes _mid_clr slot 1; Net 2 must see
    # Net 1's newly spliced copper and produce ZERO DRC violations on APPLIED segments!
    p1_th = _mk_pad("U1", "1", 1, 20.0, 10.0, sx=2.0, sy=1.2, shape="oval", drill=0.6)
    p1_src = _mk_pad("U1", "2", 1, 18.0, 13.0, sx=0.6, sy=0.6, shape="circle")
    p1_blk = _mk_pad("U9", "1", 9, 20.47, 11.0, sx=0.40, sy=0.40, shape="circle")
    p2_th = _mk_pad("U2", "1", 2, 19.40, 13.80, sx=2.0, sy=1.2, shape="oval", drill=0.6)
    p2_src = _mk_pad("U2", "2", 2, 21.40, 10.80, sx=0.6, sy=0.6, shape="circle")
    segs = [
        Segment(start_x=18.0, start_y=13.0, end_x=18.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=18.0, start_y=12.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=21.40, start_y=10.80, end_x=21.40, end_y=11.80, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=21.40, start_y=11.80, end_x=19.40, end_y=13.80, width=0.2, layer="F.Cu", net_id=2),
    ]
    pcb = _make_pcb([p1_th, p1_src, p1_blk, p2_th, p2_src], segs)
    import clearance_ledger
    clearance_ledger.reset()
    try:
        clearance_ledger.record(0.09)  # _mid_clr = 0.15
        cfg = GridRouteConfig(clearance=0.20)
        rem, add = beautify_pad_entry_redo(pcb, config=cfg, spatial_adapter=None)
    finally:
        clearance_ledger.reset()
    assert len(add) >= 2 and any(s.net_id == 1 for s in add), f"Expected Net 1 redo to fire, got rem={len(rem)} add={len(add)}"
    final_segs = _apply_edits(pcb, rem, add)
    for i in range(len(final_segs)):
        for j in range(i + 1, len(final_segs)):
            s1, s2 = final_segs[i], final_segs[j]
            if s1.net_id == s2.net_id or s1.layer != s2.layer:
                continue
            hit, gap = check_segment_overlap(s1, s2, 0.14, clearance_margin=0.0)[:2]
            assert not hit, f"Stale mid checker allowed segment DRC violation: gap={gap:.4f}mm ({s1} vs {s2})"
    print("  PASS: Blocker #2 beautify_pad_entry_redo clears _mid_clr slot (applied segments DRC-clean)")


def test_blocker3_seg_pad_edge_dist_trapezoid_layer_specs():
    p = _mk_pad(
        "U1", "1", 1, 10.0, 10.0, sx=2.0, sy=2.0, shape="rect",
        layers=["F.Cu", "B.Cu"],
        trapezoid_layer_specs=(("F.Cu", 0.6, 0.6, 0.0, 0.0, 0.0, 0.0),),
    )
    seg = Segment(start_x=10.8, start_y=9.5, end_x=10.8, end_y=10.5, width=0.2, layer="F.Cu", net_id=2)
    d = _seg_pad_edge_dist_exact(seg, p, copper_layers=["F.Cu", "B.Cu"])
    assert abs(d - 0.5) <= 1e-4, f"Expected exact trapezoid dist 0.50mm, got {d:.4f}mm"
    print("  PASS: Blocker #3 _seg_pad_edge_dist_exact respects trapezoid_layer_specs on rect pad")


def test_blocker4_and_r2_b1_unflashed_offset_drill_contact_and_stub_repair():
    # Live Codex R2 B1 reproducer: 0.26mm plated drill at (10.7, 10) inside 2mm pad at (10, 10),
    # unflashed on In1.Cu, track (10.7, 10)->(10, 12) (w=0.20mm).
    # Must NEVER move track to (10, 10) leaving 0.47mm of air!
    cu4 = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    p_unf = _mk_pad(
        "U1", "1", 1, 10.0, 10.0, sx=2.0, sy=2.0, shape="circle",
        layers=["*.Cu", "*.Mask"], drill=0.26, hole_x=10.7, hole_y=10.0,
        unconnected_layer_mode="remove_except_start_end",
    )
    p_dst = _mk_pad("U2", "1", 1, 10.0, 12.0, sx=0.8, sy=0.8, shape="circle", drill=0.4)
    s_old = Segment(start_x=10.7, start_y=10.0, end_x=10.0, end_y=12.0, width=0.20, layer="In1.Cu", net_id=1)
    pcb = _make_pcb([p_unf, p_dst], [s_old], copper_layers=cu4)
    rem, add = beautify_stub_repair(pcb, config=GridRouteConfig(clearance=0.15))
    final = _apply_edits(pcb, rem, add)
    assert any(
        _seg_pad_edge_dist_exact(s, p_unf, copper_layers=cu4, fail_closed_contact=True) <= s.width * 0.5 - 1e-4
        for s in final
    ), f"Unflashed offset drill opened after stub repair: {final}"

    # Direct check on _local_splice_preserves_connectivity: moving to (10, 10) MUST return False!
    s_bad = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=12.0, width=0.20, layer="In1.Cu", net_id=1)
    assert _local_splice_preserves_connectivity([s_old], [s_bad], "In1.Cu", [], [p_unf], [], None, cu4) is False

    # Offset drill slot extending outside copper bbox: fail-closed contact detects barrel, rejects annulus
    p_slot = _mk_pad(
        "U3", "1", 1, 10.0, 10.0, sx=0.8, sy=0.8, shape="circle",
        layers=["*.Cu", "*.Mask"], drill=0.4, drill_w=2.4, drill_h=0.4,
        hole_x=11.0, hole_y=10.0,
        unconnected_layer_mode="remove_except_start_end",
    )
    seg_slot = Segment(start_x=12.1, start_y=10.0, end_x=16.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    assert _seg_pad_edge_dist_exact(seg_slot, p_slot, copper_layers=cu4, fail_closed_contact=True) <= 1e-6
    print("  PASS: R1 B4 & R2 B1 unflashed offset drill contact proof & stub repair")


def test_blocker5_npth_and_unflashed_cycle_rank():
    p_npth = _mk_pad(
        "H1", "1", 1, 10.0, 10.0, sx=2.0, sy=2.0, shape="circle",
        layers=["*.Cu", "*.Mask"], drill=1.5, pad_type="np_thru_hole",
    )
    s_open = [Segment(start_x=9.5, start_y=10.0, end_x=10.5, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)]
    assert net_cyclomatic(s_open, [], [p_npth])[0] == 0
    assert _fast_net_cyclomatic(s_open, [], [p_npth]) == 0
    assert _net_cycle_rank(s_open, [], [p_npth], copper_layers=["F.Cu", "B.Cu"]) == 0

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
    assert _net_cycle_rank(segs_in1, [], [p_unf], copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]) == 0
    segs_fcu = [
        Segment(start_x=s.start_x, start_y=s.start_y, end_x=s.end_x, end_y=s.end_y,
                width=s.width, layer="F.Cu", net_id=1)
        for s in segs_in1
    ]
    assert _net_cycle_rank(segs_fcu, [], [p_unf], copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]) == 1
    print("  PASS: Blocker #5 NPTH exclusion & unflashed layer cycle rank")


def test_blocker6_and_r2_b2_qfn_fanout_outer_rotated_wildcard_mixed():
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
    def _mk_qfn_pads():
        out = []
        for pnum, nid, gx, gy, lx, ly, sx, sy in q_specs:
            p = _mk_pad("U1", pnum, nid, gx, gy, sx=sx, sy=sy, shape="rect")
            p.local_x, p.local_y = lx, ly
            out.append(p)
        return out

    # Probe unconstrained outermost stub endpoint on +X side
    pcb0 = _make_pcb(_mk_qfn_pads(), [])
    pcb0.footprints["U1"].x, pcb0.footprints["U1"].y = 20.0, 20.0
    t0, _, _ = generate_qfn_fanout(pcb0.footprints["U1"], pcb0, track_width=0.10, clearance=0.15, layer="F.Cu", extension=0.5)
    max_x0 = max(max(t["start"][0], t["end"][0]) for t in t0)
    tgt_stub = [t for t in t0 if abs(t["end"][0] - max_x0) < 1e-3][0]
    y_at_max = tgt_stub["end"][1]
    tgt_nid = tgt_stub["net_id"]

    # R2 B2 live reproducer: 1mm 45-deg rotated square 0.96mm BEYOND outermost stub endpoint!
    f_rot = _mk_pad("X1", "1", 9, max_x0 + 0.96, y_at_max, sx=1.0, sy=1.0, shape="rect", rect_rotation=45.0)
    # Undrilled F&B.Cu wildcard foreign pad directly in front of pin 5 (20.5, 22.8)
    f_wild = _mk_pad("X2", "1", 10, 20.5, 22.8, sx=0.5, sy=0.5, shape="rect", layers=["F&B.Cu"], drill=0.0)
    # Custom polygon pad with center far outside _pad_near bbox (at x=30, y=30) whose copper sits in front of pin 6!
    f_cust = _mk_pad(
        "X3", "1", 11, 30.0, 30.0, sx=0.3, sy=0.3, shape="custom",
        polygons=[[(19.2, 22.6), (19.8, 22.6), (19.8, 23.1), (19.2, 23.1)]],
    )
    pcb = _make_pcb(_mk_qfn_pads() + [f_rot, f_wild, f_cust], [])
    pcb.footprints["U1"].x, pcb.footprints["U1"].y = 20.0, 20.0
    segs, _vias, _failed = generate_qfn_fanout(pcb.footprints["U1"], pcb, track_width=0.10, clearance=0.15, layer="F.Cu", extension=0.5)
    assert segs, "Expected unblocked QFN pins to fan out!"
    # Prove rotated outer pad ACTUALLY shortened/blocked the +X stub!
    tgt_segs1 = [t for t in segs if t["net_id"] == tgt_nid]
    max_x1 = max(max(t["start"][0], t["end"][0]) for t in tgt_segs1) if tgt_segs1 else 0.0
    assert max_x1 < max_x0 - 1e-3, f"Outer rotated pad did not affect pin net {tgt_nid}: {max_x1} vs {max_x0}"
    from bga_fanout.reroute import _seg_hits_pad
    for s in segs:
        (x1, y1), (x2, y2) = s["start"], s["end"]
        assert not _seg_hits_pad(x1, y1, x2, y2, f_rot, margin=0.20), f"Rotated outer pad grazed: {s}"
        assert not _seg_hits_pad(x1, y1, x2, y2, f_wild, margin=0.20), f"F&B.Cu wildcard pad grazed: {s}"
        assert not _seg_hits_pad(x1, y1, x2, y2, f_cust, margin=0.20), f"Offset custom pad grazed: {s}"

    # R3 B2: Mixed padstack (shape="rect" with offset F.Cu trapezoid_layer_specs right in front of pin 8 at x=17.1, y=19.5)
    f_trap = _mk_pad(
        "X4", "1", 12, 15.0, 19.5, sx=0.3, sy=0.3, shape="rect",
        layers=["F.Cu", "B.Cu"],
        trapezoid_layer_specs=(("F.Cu", 0.6, 0.6, 0.0, 0.0, 2.2, 0.0),),
    )
    trap_polys = pad_copper_polygons(f_trap, layer="F.Cu")
    assert trap_polys, "Expected F.Cu trapezoid polygons on mixed padstack"
    pcb_t = _make_pcb(_mk_qfn_pads() + [f_trap], [])
    pcb_t.footprints["U1"].x, pcb_t.footprints["U1"].y = 20.0, 20.0
    segs_t, _, _ = generate_qfn_fanout(pcb_t.footprints["U1"], pcb_t, track_width=0.10, clearance=0.15, layer="F.Cu", extension=0.5)
    margin_t = 0.127 / 2.0 + 0.15
    for s in segs_t:
        (x1, y1), (x2, y2) = s["start"], s["end"]
        dt = _segment_to_polys_distance(x1, y1, x2, y2, trap_polys)[0]
        assert dt >= margin_t - 1e-5, f"Mixed-padstack offset F.Cu trapezoid shorted: d={dt:.4f} < {margin_t:.4f}"
    print("  PASS: R1 B6, R2 B2 & R3 B2 qfn_fanout outer rotated, wildcard, custom & mixed trapezoid")


def test_blocker7_and_r2_b4_midrun_timeout_atomic_rollback_and_epoch():
    # Mid-run timeout test: expire AFTER the first commit, BEFORE the second/final return!
    # Verify atomic rollback returns ([], []), restores pcb.segments, and bumps _copper_epoch!
    pa1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.0, sy=1.0, shape="circle")
    pb1 = _mk_pad("U2", "1", 1, 10.0, 20.0, sx=1.0, sy=1.0, shape="circle")
    pc1 = _mk_pad("U3", "1", 1, 20.0, 25.0, sx=1.0, sy=1.0, shape="circle")
    pa2 = _mk_pad("U4", "1", 2, 40.0, 10.0, sx=1.0, sy=1.0, shape="circle")
    pb2 = _mk_pad("U5", "1", 2, 40.0, 20.0, sx=1.0, sy=1.0, shape="circle")
    pc2 = _mk_pad("U6", "1", 2, 50.0, 25.0, sx=1.0, sy=1.0, shape="circle")
    segs_tj = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=20.0, width=0.5, layer="F.Cu", net_id=1),
        Segment(start_x=10.2, start_y=15.2, end_x=20.0, end_y=25.0, width=0.5, layer="F.Cu", net_id=1),
        Segment(start_x=40.0, start_y=10.0, end_x=40.0, end_y=20.0, width=0.5, layer="F.Cu", net_id=2),
        Segment(start_x=40.2, start_y=15.2, end_x=50.0, end_y=25.0, width=0.5, layer="F.Cu", net_id=2),
    ]
    pcb_tj = _make_pcb([pa1, pb1, pc1, pa2, pb2, pc2], segs_tj)
    orig_tj = list(pcb_tj.segments)
    ep_before = getattr(pcb_tj, "_copper_epoch", 0)
    # Fake monotonic clock: stays at 0.0 for the first 4 polls (allowing edit 1 to commit!),
    # then jumps to 999.0 so timeout fires mid-run!
    _real_mono = time.monotonic
    _cnt = [0]
    def _fake_mono_tj():
        _cnt[0] += 1
        return 0.0 if _cnt[0] <= 5 else 999.0
    time.monotonic = _fake_mono_tj
    try:
        rtj, atj = beautify_t_junction_split(pcb_tj, config=GridRouteConfig(clearance=0.15), max_time_s=1.0)
    finally:
        time.monotonic = _real_mono
    ep_after = getattr(pcb_tj, "_copper_epoch", 0)
    assert rtj == [] and atj == [] and pcb_tj.segments == orig_tj, (rtj, atj)
    assert ep_after >= ep_before + 2, f"Expected >=2 _copper_epoch bumps (commit+rollback), got {ep_before}->{ep_after}"

    # Mid-run timeout on beautify_jog_consolidation (expires during validation before commit!)
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    p2 = _mk_pad("U2", "1", 1, 20.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    segs_j = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.45, end_y=9.55, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.45, start_y=9.55, end_x=19.55, end_y=9.55, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=19.55, start_y=9.55, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_j = _make_pcb([p1, p2], segs_j)
    orig_j = list(pcb_j.segments)
    _cnt2 = [0]
    def _fake_mono_j():
        _cnt2[0] += 1
        # Call 1: deadline init; Call 2: entry check; Call 3: loop entry -> still 0.0; Call 4 (pre-commit): expires!
        return 0.0 if _cnt2[0] <= 3 else 999.0
    time.monotonic = _fake_mono_j
    try:
        rj, aj = beautify_jog_consolidation(pcb_j, config=GridRouteConfig(clearance=0.15), max_time_s=1.0)
    finally:
        time.monotonic = _real_mono
    assert rj == [] and aj == [] and pcb_j.segments == orig_j, (rj, aj)
    print("  PASS: R1 B7 & R2 B4 mid-run timeout atomic rollback & _copper_epoch bump")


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
    final_segs = _apply_edits(pcb, rem, add)
    n1_final = [s for s in final_segs if s.net_id == 1]
    horiz_ys = [s.start_y for s in n1_final if abs(s.start_y - s.end_y) < 1e-4]
    assert len(horiz_ys) == 2 and all(y > 11.4 for y in horiz_ys), horiz_ys
    from check_connected import check_net_connectivity
    res = check_net_connectivity(1, n1_final, [], pcb.pads_by_net[1])
    assert res.get("connected"), f"Net 1 disconnected after sequential channel-center splices: {res}"

    # R3 B1: Real same-net pour Zone in channel centering — must not crash (_has_pour_cc)
    # and CopperView trials must NEVER mutate original pcb._plane_fill_models!
    p_z2 = _mk_pad("U9", "1", 2, 15.0, 10.4, sx=0.5, sy=0.5, shape="circle")
    pcb_pour = _make_pcb([p1, p2, p3, p_z2], list(segs))
    # Two overlapping priority-0 / priority-1 pours on F.Cu (net 1 priority=0 outside movable spans,
    # overlapping net 2 priority=1 covering the movable corridor so foreign copper shifts affect priority=1!)
    z_net1 = Zone(net_id=1, net_name="N1", layer="F.Cu",
                  polygon=[(50.0, 50.0), (70.0, 50.0), (70.0, 70.0), (50.0, 70.0)], priority=0)
    z_net2 = Zone(net_id=2, net_name="N2", layer="F.Cu",
                  polygon=[(8.0, 8.0), (60.0, 8.0), (60.0, 60.0), (8.0, 60.0)], priority=1)
    pcb_pour.zones.extend([z_net1, z_net2])
    from check_connected import check_net_connectivity as _cnc_seed
    _cnc_seed(1, [s for s in pcb_pour.segments if s.net_id == 1], [], pcb_pour.pads_by_net[1], [z_net1], pcb_data=pcb_pour)
    orig_models_snap = dict(getattr(pcb_pour, "_plane_fill_models", {}))
    assert len(orig_models_snap) >= 2, f"Expected both priority-0 and priority-1 models cached, got {len(orig_models_snap)}"
    rem_p, add_p = beautify_channel_center(pcb_pour, config=GridRouteConfig(clearance=0.15), scope_net_ids={1})
    assert len(rem_p) == 6 and len(add_p) == 6, (len(rem_p), len(add_p))
    # Verify BOTH cached _plane_fill_models survived 2 successive shifts completely untouched!
    after_models_snap = getattr(pcb_pour, "_plane_fill_models", {})
    assert len(after_models_snap) == len(orig_models_snap)
    for k_m, v_m in orig_models_snap.items():
        assert after_models_snap.get(k_m) is v_m, f"Trial/baseline cnc() mutated original _plane_fill_models[{k_m}]!"
    print("  PASS: Blocker #8 & R3 B1 channel centering + same-net pour CopperView isolation")


def test_blocker9_and_r2_b6_narrow_width_budget_and_collinear_1e6():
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
    rem1, add1 = beautify_jog_consolidation(pcb, config=GridRouteConfig(clearance=0.15))
    final1 = _apply_edits(pcb, rem1, add1)
    narrow_len = sum(
        math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        for s in final1 if s.net_id == 1 and s.width < 0.25
    )
    assert narrow_len <= 0.5 + 1e-6, f"Narrow-width budget violated: narrow_len={narrow_len:.6f}mm > 0.5mm"

    # R2 B6 live reproducer: collinear 0.20000mm + 0.20005mm tracks MUST NOT merge into 2mm @ 0.20000mm!
    p6a = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    p6b = _mk_pad("U2", "1", 1, 12.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    segs_col = [
        Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.20000, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.20005, layer="F.Cu", net_id=1),
    ]
    pcb_col = _make_pcb([p6a, p6b], segs_col)
    rc, ac = beautify_jog_consolidation(pcb_col, config=GridRouteConfig(clearance=0.15))
    final_col = _apply_edits(pcb_col, rc, ac)
    min_w_len = sum(
        math.hypot(s.end_x - s.start_x, s.end_y - s.start_y)
        for s in final_col if abs(s.width - 0.20000) <= 1e-6
    )
    assert min_w_len <= 1.0 + 1e-6, f"Collinear merge bypassed +1e-6 budget: min_w_len={min_w_len:.6f}mm"
    print("  PASS: R1 B9 & R2 B6 +1e-6 narrow-width budget & collinear merge consistency")


def test_blocker10_and_r2_b7_strict_check_invalid_fail_closed():
    # 10a) beautify_t_junction_split(strict_check=True) with invalid StrictRemovalModel fails closed
    pa = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.0, sy=1.0, shape="circle")
    pb = _mk_pad("U2", "1", 1, 10.0, 20.0, sx=1.0, sy=1.0, shape="circle")
    pc = _mk_pad("U3", "1", 1, 20.0, 25.0, sx=1.0, sy=1.0, shape="circle")
    pd = _mk_pad("U4", "1", 1, 80.0, 80.0, sx=1.0, sy=1.0, shape="circle")
    s_host = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=20.0, width=0.5, layer="F.Cu", net_id=1)
    s_br = Segment(start_x=10.2, start_y=15.2, end_x=20.0, end_y=25.0, width=0.5, layer="F.Cu", net_id=1)
    pcb_inv = _make_pcb([pa, pb, pc, pd], [s_host, s_br])
    orig = list(pcb_inv.segments)
    rem, add = beautify_t_junction_split(pcb_inv, config=GridRouteConfig(clearance=0.15), strict_check=True)
    assert rem == [] and add == [] and pcb_inv.segments == orig, (rem, add)

    # 10b) R2 B7: main beautify_stub_repair(strict_check=True) with disconnected pad fails closed
    pb1 = _mk_pad("R1", "1", 1, 20.54, 20.55, sx=0.64, sy=0.54, shape="roundrect")
    vb1 = Via(x=19.975, y=20.60, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    sb_br = Segment(start_x=20.30, start_y=20.525, end_x=20.05, end_y=20.525, width=0.3, layer="F.Cu", net_id=1)
    sb_bc = Segment(start_x=19.975, start_y=20.60, end_x=19.975, end_y=15.0, width=0.3, layer="B.Cu", net_id=1)
    pb2 = _mk_pad("U1", "1", 1, 19.975, 15.0, sx=0.6, sy=0.6, shape="circle", layers=["B.Cu", "B.Mask"])
    pb3 = _mk_pad("U9", "1", 1, 80.0, 80.0, sx=0.6, sy=0.6, shape="circle")
    pcb_main = _make_pcb([pb1, pb2, pb3], [sb_br, sb_bc], vias=[vb1])
    rm, am = beautify_stub_repair(pcb_main, config=GridRouteConfig(clearance=0.15), strict_check=True)
    assert rm == [] and am == [], (rm, am)
    print("  PASS: R1 B10 & R2 B7 strict_check fails closed on invalid connectivity in both passes")


def test_r3_b3_and_b6_legacy_2leg_fail_closed_and_redo_1e6_width_guard():
    # R3 B3: legacy beautify_pad_entry 2-leg rebend must fail closed when geometry_approximations is set!
    p_approx = _mk_pad("U1", "1", 1, 20.0, 10.0, sx=2.0, sy=0.8, shape="rect")
    p_approx.geometry_approximations = ("unsupported_pad_feature",)
    p_src = _mk_pad("U2", "1", 1, 16.0, 14.0, sx=0.6, sy=0.6, shape="circle")
    segs_a = [
        Segment(start_x=16.0, start_y=14.0, end_x=16.0, end_y=13.5, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=16.0, start_y=13.5, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_a = _make_pcb([p_approx, p_src], segs_a)
    ra, aa = beautify_pad_entry(pcb_a, config=GridRouteConfig(clearance=0.15))
    assert ra == [] and aa == [], f"Legacy 2-leg rebend accepted geometry_approximations pad: {ra}, {aa}"

    # R3 B6: beautify_pad_entry_redo 2-width guard uses 1e-6 tolerance (98%-split 0.20000/0.20005/0.30000 -> MUST skip!)
    # Foreign blocker blocks 0.30000mm straight vertical entry so only a narrow-width collapse would fit;
    # with 3 distinct widths (> 1e-6), redo MUST reject the entire window (r3w == [] and a3w == [])!
    p_th = _mk_pad("U2", "3", 1, 20.0, 10.0, sx=2.4, sy=1.6, shape="oval", drill=0.8)
    p_s2 = _mk_pad("U1", "1", 1, 18.0, 14.0, sx=0.8, sy=0.8, shape="circle", drill=0.4)
    p_bl = _mk_pad("U9", "1", 2, 20.47, 11.5, sx=0.38, sy=0.38, shape="circle")
    segs_3w = [
        Segment(start_x=18.0, start_y=14.0, end_x=18.0, end_y=12.02, width=0.30000, layer="F.Cu", net_id=1),
        Segment(start_x=18.0, start_y=12.02, end_x=18.04, end_y=11.96, width=0.20005, layer="F.Cu", net_id=1),
        Segment(start_x=18.04, start_y=11.96, end_x=20.0, end_y=10.0, width=0.20000, layer="F.Cu", net_id=1),
    ]
    pcb_3w = _make_pcb([p_th, p_s2, p_bl], segs_3w)
    r3w, a3w = beautify_pad_entry_redo(pcb_3w, config=GridRouteConfig(clearance=0.15))
    assert r3w == [] and a3w == [], f"Redo 3-width (0.20000/0.20005/0.30000) should be skipped, got {r3w}, {a3w}"

    # R4 B2: End-to-end beautify_pad_entry_redo on unflashed In1.Cu offset drill at (12.0, 10.0)!
    # Pad copper center is at (10.0, 10.0) (2.4x1.2 oval, horizontal long axis -> face normal = 90 deg),
    # plated drill offset to (12.0, 10.0), acute 45-deg approach into (12.0, 10.0) on unflashed In1.Cu.
    cu4 = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    p_off_rd = _mk_pad(
        "U3", "1", 1, 10.0, 10.0, sx=2.4, sy=1.2, shape="oval",
        layers=["*.Cu", "*.Mask"], drill=0.5, hole_x=12.0, hole_y=10.0,
        unconnected_layer_mode="remove_except_start_end",
    )
    p_src_rd = _mk_pad("U4", "1", 1, 10.0, 13.0, sx=0.8, sy=0.8, shape="circle", drill=0.4)
    segs_off_rd = [
        Segment(start_x=10.0, start_y=13.0, end_x=10.0, end_y=12.0, width=0.2, layer="In1.Cu", net_id=1),
        Segment(start_x=10.0, start_y=12.0, end_x=12.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1),
    ]
    pcb_off_rd = _make_pcb([p_off_rd, p_src_rd], segs_off_rd, copper_layers=cu4)
    roff, aoff = beautify_pad_entry_redo(pcb_off_rd, config=GridRouteConfig(clearance=0.15))
    assert len(roff) == 2 and len(aoff) >= 2, f"Expected redo to re-embed unflashed offset drill, got {len(roff)}, {len(aoff)}"
    final_off = _apply_edits(pcb_off_rd, roff, aoff)
    assert any(
        _seg_pad_edge_dist_exact(s, p_off_rd, copper_layers=cu4, fail_closed_contact=True) <= s.width * 0.5 - 1e-4
        for s in final_off
    ), f"Unflashed offset drill lost contact after redo: {final_off}"
    # R5 negative cases on _net_gate_passes._anchored:
    # (a) B.Cu kept segment at (12.0, 9.62) MUST NOT anchor an In1.Cu endpoint missing the 0.5mm drill by 0.03mm!
    from beautify_jog import _net_gate_passes
    s_bcu_decoy = Segment(start_x=12.0, start_y=9.62, end_x=15.0, end_y=9.62, width=0.2, layer="B.Cu", net_id=1)
    s_in1_miss = Segment(start_x=10.0, start_y=13.0, end_x=12.0, end_y=9.62, width=0.2, layer="In1.Cu", net_id=1)
    pcb_neg = _make_pcb([p_off_rd, p_src_rd], segs_off_rd + [s_bcu_decoy], copper_layers=cu4)
    assert _net_gate_passes(
        1, pcb_neg.segments, [], pcb_neg.pads_by_net[1], [],
        {id(s) for s in segs_off_rd}, [s_in1_miss], pcb_neg,
    ) is False, "B.Cu kept segment falsely anchored In1.Cu endpoint missing drill!"
    # (b) Nominal pad center (10.0, 10.0) on unflashed In1.Cu (drill at 12.0, 10.0) MUST NOT anchor!
    s_in1_nom = Segment(start_x=10.0, start_y=13.0, end_x=10.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    assert _net_gate_passes(
        1, pcb_off_rd.segments, [], pcb_off_rd.pads_by_net[1], [],
        {id(s) for s in segs_off_rd}, [s_in1_nom], pcb_off_rd,
    ) is False, "Nominal pad center falsely anchored unflashed In1.Cu endpoint!"
    # (c) R6 B1: Offset custom pad whose copper sits at x=12..13 while nominal center is (10,10):
    #     a segment from (10,10)->(13,10) crosses copper at its far half, NOT at endpoint (10,10) -> MUST return False!
    p_cust_off = _mk_pad(
        "U5", "1", 1, 10.0, 10.0, sx=0.4, sy=0.4, shape="custom",
        layers=["F.Cu", "F.Mask"],
        polygons=[[(11.7, 9.7), (12.5, 9.7), (12.5, 10.3), (11.7, 10.3)]],
    )
    p_dst_c = _mk_pad("U6", "1", 1, 13.0, 10.0, sx=0.6, sy=0.6, shape="circle", layers=["F.Cu", "F.Mask"])
    s_old_c = Segment(start_x=12.0, start_y=10.0, end_x=13.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s_bad_c = Segment(start_x=10.0, start_y=10.0, end_x=13.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_c = _make_pcb([p_cust_off, p_dst_c], [s_old_c])
    assert _net_gate_passes(
        1, pcb_c.segments, [], pcb_c.pads_by_net[1], [],
        {id(s_old_c)}, [s_bad_c], pcb_c,
    ) is False, "Far-half crossing falsely anchored floating endpoint (10,10)!"

    # (d) R6 B2: PTH declaring only ['F.Cu', 'B.Cu'] (not '*.Cu') with offset drill at (12, 10):
    #     on In1.Cu it is drill-only -> (12, 10) anchored (True), (10, 10) rejected (False)!
    p_pth_fb = _mk_pad(
        "U7", "1", 1, 10.0, 10.0, sx=2.4, sy=1.2, shape="oval",
        layers=["F.Cu", "B.Cu", "*.Mask"], drill=0.5, hole_x=12.0, hole_y=10.0,
    )
    s_fb_old = Segment(start_x=10.0, start_y=13.0, end_x=12.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    s_fb_ok = Segment(start_x=10.0, start_y=13.0, end_x=12.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    s_fb_bad = Segment(start_x=10.0, start_y=13.0, end_x=10.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)
    pcb_fb = _make_pcb([p_pth_fb, p_src_rd], [s_fb_old], copper_layers=cu4)
    assert _net_gate_passes(
        1, pcb_fb.segments, [], pcb_fb.pads_by_net[1], [],
        {id(s_fb_old)}, [s_fb_ok], pcb_fb,
    ) is True, "PTH F.Cu/B.Cu offset drill at (12,10) should be anchored on In1.Cu!"
    assert _net_gate_passes(
        1, pcb_fb.segments, [], pcb_fb.pads_by_net[1], [],
        {id(s_fb_old)}, [s_fb_bad], pcb_fb,
    ) is False, "PTH F.Cu/B.Cu nominal center (10,10) should NOT be anchored on In1.Cu!"
    print("  PASS: R3 B3/B6, R4 B2, R5 & R6 layer/endpoint-exact _anchored")


if __name__ == "__main__":
    test_fast_net_cyclomatic_exact_parity()
    test_stub_repair_isolated_c2c_and_wide_tjunc()
    test_jog_boundary_bends_and_named_netclass_mid_clr()
    test_pad_entry_redo_large_th_pad_and_zero_bend()
    test_channel_center_paired_asymmetry()
    test_check_drc_max_dist_and_via_seg_aabb_parity()
    test_poly_dir_dev_check_unrolled_parity()
    test_blocker1_and_r2_b3_cyclomatic_exact_parity()
    test_blocker2_pad_entry_redo_clears_mid_checker_slot()
    test_blocker3_seg_pad_edge_dist_trapezoid_layer_specs()
    test_blocker4_and_r2_b1_unflashed_offset_drill_contact_and_stub_repair()
    test_blocker5_npth_and_unflashed_cycle_rank()
    test_blocker6_and_r2_b2_qfn_fanout_outer_rotated_wildcard_mixed()
    test_blocker7_and_r2_b4_midrun_timeout_atomic_rollback_and_epoch()
    test_blocker8_no_stale_conn_after_splice()
    test_blocker9_and_r2_b6_narrow_width_budget_and_collinear_1e6()
    test_blocker10_and_r2_b7_strict_check_invalid_fail_closed()
    test_r3_b3_and_b6_legacy_2leg_fail_closed_and_redo_1e6_width_guard()
    print("ALL 18 Wave 10 Track 10D R7 Polish & Blocker Regression tests PASSED!")

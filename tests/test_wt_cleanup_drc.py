#!/usr/bin/env python3
"""Unit tests for Track 2 (Cleanup, Beautify & DRC Accuracy) fixes."""
from __future__ import annotations

import json
import math
import os
import sys
import tempfile
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "py_tools"))
sys.path.insert(0, os.path.join(ROOT, "rust_router"))

import numpy as np
from kicad_parser import PCBData, Segment, Via, Pad, Net, BoardInfo, Zone


def _make_board(segs=None, vias=None, pads_by_net=None, zones=None,
                layers=None, bounds=(0.0, 0.0, 100.0, 100.0)):
    layers = layers or ["F.Cu", "B.Cu"]
    bi = BoardInfo(layers={i: l for i, l in enumerate(layers)}, copper_layers=layers, board_bounds=bounds)
    nets = {}
    all_nids = set()
    for s in (segs or []):
        all_nids.add(s.net_id)
    for v in (vias or []):
        all_nids.add(v.net_id)
    for nid in (pads_by_net or {}):
        all_nids.add(nid)
    for nid in all_nids:
        nets[nid] = Net(net_id=nid, name=f"N{nid}")
    return PCBData(
        segments=list(segs or []),
        vias=list(vias or []),
        board_info=bi,
        nets=nets,
        footprints={},
        pads_by_net=dict(pads_by_net or {}),
        zones=list(zones or []),
    )


def _make_pad(nid, x, y, sx=1.0, sy=1.0, shape="rect", layers=None,
              rotation=0.0, pad_type="smd", drill=0.0, ref="U1", num="1"):
    layers = layers or (["*.Cu"] if pad_type == "thru_hole" else ["F.Cu"])
    return Pad(
        component_ref=ref, pad_number=num,
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape=shape, layers=layers,
        net_id=nid, net_name=f"N{nid}",
        drill=drill, pad_type=pad_type,
        rotation=rotation, rect_rotation=rotation,
    )


def test_crossing_segment_distances():
    from geometry_utils import segment_to_segment_closest_points
    from beautify_jog import _seg_seg_dist
    from plane_region_connector import wide_route_clear

    s1 = Segment(start_x=-2.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=0.0, start_y=-2.0, end_x=0.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=2)
    d, p1, p2 = segment_to_segment_closest_points(s1, s2)
    assert d == 0.0, f"expected 0.0 on crossing, got {d}"
    assert math.hypot(p1[0], p1[1]) < 1e-9 and math.hypot(p2[0], p2[1]) < 1e-9

    # Collinear overlapping segments
    c1 = Segment(start_x=0.0, start_y=0.0, end_x=4.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
    c2 = Segment(start_x=2.0, start_y=0.0, end_x=6.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=2)
    dc, pc1, pc2 = segment_to_segment_closest_points(c1, c2)
    assert dc == 0.0 and 2.0 <= pc1[0] <= 4.0 and pc1 == pc2

    # Non-crossing segments
    n1 = Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
    n2 = Segment(start_x=0.0, start_y=1.5, end_x=2.0, end_y=1.5, width=0.2, layer="F.Cu", net_id=2)
    dn, _, _ = segment_to_segment_closest_points(n1, n2)
    assert abs(dn - 1.5) < 1e-9

    # beautify_jog._seg_seg_dist
    assert _seg_seg_dist(-2.0, 0.0, 2.0, 0.0, 0.0, -2.0, 0.0, 2.0) == 0.0

    # plane_region_connector.wide_route_clear must reject crossing foreign segment
    pcb = _make_board(segs=[Segment(start_x=50.0, start_y=45.0, end_x=50.0, end_y=55.0,
                                    width=0.2, layer="F.Cu", net_id=2)])
    from routing_config import GridRouteConfig
    cfg = GridRouteConfig(clearance=0.2, board_edge_clearance=0.2)
    ok = wide_route_clear([(45.0, 50.0, "F.Cu"), (55.0, 50.0, "F.Cu")],
                          0.4, pcb, 1, cfg)
    assert not ok, "wide_route_clear accepted a crossing foreign track!"
    print("  PASS: crossing segment distance fixes")


def test_clearance_batch_compaction_parity():
    from clearance_batch import (
        _seg_foreign_pad_dist_batch,
        _seg_foreign_seg_dist_batch,
        _seg_foreign_via_dist_batch,
        _seg_foreign_hole_dist_batch,
    )
    from single_ended_routing import (
        _seg_foreign_pad_dist,
        _seg_foreign_seg_dist,
        _seg_foreign_via_dist,
        _seg_foreign_hole_dist,
    )
    pads = {
        2: [_make_pad(2, 10.0, 10.0, 1.0, 0.6, ref="U1", num="1"),
            _make_pad(2, 80.0, 80.0, 1.0, 0.6, ref="U2", num="1")],
        3: [_make_pad(3, 12.0, 10.5, 0.8, 0.8, shape="circle", ref="U3", num="1")],
    }
    segs = [
        Segment(start_x=10.0, start_y=12.0, end_x=14.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=85.0, start_y=85.0, end_x=90.0, end_y=85.0, width=0.2, layer="F.Cu", net_id=3),
    ]
    vias = [
        Via(x=11.0, y=11.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2),
        Via(x=90.0, y=90.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3),
    ]
    pcb = _make_board(segs=segs, vias=vias, pads_by_net=pads)
    x1s = np.array([10.0, 50.0, 11.5])
    y1s = np.array([11.2, 50.0, 11.5])
    x2s = np.array([12.0, 52.0, 13.5])
    y2s = np.array([11.2, 50.0, 11.5])
    nids = [1, 1, 1]
    nc = {1: 0.15, 2: 0.25, 3: 0.15}

    bp = _seg_foreign_pad_dist_batch(pcb, nids, x1s, y1s, x2s, y2s, "F.Cu",
                                     base_clearance=0.15, net_clearances=nc)
    bs = _seg_foreign_seg_dist_batch(pcb, nids, x1s, y1s, x2s, y2s, "F.Cu",
                                     base_clearance=0.15, net_clearances=nc)
    bv = _seg_foreign_via_dist_batch(pcb, nids, x1s, y1s, x2s, y2s, "F.Cu",
                                     base_clearance=0.15, net_clearances=nc)
    bh = _seg_foreign_hole_dist_batch(pcb, nids, x1s, y1s, x2s, y2s)

    for i in range(len(nids)):
        sp = _seg_foreign_pad_dist(pcb, nids[i], x1s[i], y1s[i], x2s[i], y2s[i], "F.Cu",
                                   base_clearance=0.15, net_clearances=nc)
        ss = _seg_foreign_seg_dist(pcb, nids[i], x1s[i], y1s[i], x2s[i], y2s[i], "F.Cu",
                                   base_clearance=0.15, net_clearances=nc)
        sv = _seg_foreign_via_dist(pcb, nids[i], x1s[i], y1s[i], x2s[i], y2s[i], "F.Cu",
                                   base_clearance=0.15, net_clearances=nc)
        sh = _seg_foreign_hole_dist(pcb, nids[i], x1s[i], y1s[i], x2s[i], y2s[i])
        assert abs(bp[i] - sp) < 1e-3, f"pad mismatch {bp[i]} vs {sp}"
        assert abs(bs[i] - ss) < 1e-3, f"seg mismatch {bs[i]} vs {ss}"
        assert abs(bv[i] - sv) < 1e-9, f"via mismatch {bv[i]} vs {sv}"
        assert abs(bh[i] - sh) < 1e-9, f"hole mismatch {bh[i]} vs {sh}"
    print("  PASS: clearance_batch compaction parity")


def test_merge_close_same_net_vias_clearance_gate():
    from pcb_modification import merge_close_same_net_vias

    # Case 1: Swept track crosses foreign track -> MUST refuse merge!
    v_exist = Via(x=10.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v_new = Via(x=10.4, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    # Track from (10.4, 10.0) to (10.4, 15.0); foreign track sits vertically at x=10.2!
    s_new = Segment(start_x=10.4, start_y=10.0, end_x=10.4, end_y=15.0,
                    width=0.2, layer="F.Cu", net_id=1)
    s_foreign = Segment(start_x=10.15, start_y=11.0, end_x=10.15, end_y=14.0,
                        width=0.2, layer="F.Cu", net_id=2)
    pcb = _make_board(segs=[s_new, s_foreign], vias=[v_exist, v_new])
    all_v = [v_new]
    all_s = [s_new]
    merged = merge_close_same_net_vias(all_v, all_s, pcb, hole_to_hole_clearance=0.25,
                                       verbose=False, clearance=0.15)
    assert merged == 0, f"expected 0 merges when swept track shorts foreign copper, got {merged}"
    assert len(all_v) == 1
    assert abs(s_new.start_x - 10.4) < 1e-6

    # Case 2: Clear path -> MUST succeed!
    s_new2 = Segment(start_x=10.4, start_y=10.0, end_x=10.4, end_y=15.0,
                     width=0.2, layer="F.Cu", net_id=1)
    v_new2 = Via(x=10.4, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb2 = _make_board(segs=[s_new2], vias=[v_exist, v_new2])
    all_v2 = [v_new2]
    all_s2 = [s_new2]
    merged2 = merge_close_same_net_vias(all_v2, all_s2, pcb2, hole_to_hole_clearance=0.25,
                                        verbose=False, clearance=0.15)
    assert merged2 == 1, f"expected 1 clean merge, got {merged2}"
    assert len(all_v2) == 0
    assert abs(s_new2.start_x - 10.0) < 1e-6
    print("  PASS: merge_close_same_net_vias staged clearance + connectivity gate")


def test_microshift_preserves_side_attached_pad():
    from pcb_modification import restore_wide_net_widths

    # Reproduce Codex #13 §2.2: 10mm trunk at y=20.0 (w=0.2), target_w=0.5.
    # Side-attached same-net pad sits above at y=20.59 (height 1.0 -> bottom edge y=20.09,
    # overlapping w=0.2 trunk top edge y=20.10 by 0.01mm!).
    # Foreign obstacle sits above at y=20.60, x=25.0 blocking widening upward,
    # so microshift would want to shift DOWN by -0.12mm -> turning 0.01mm overlap into open!
    trunk = Segment(start_x=10.0, start_y=20.0, end_x=20.0, end_y=20.0,
                    width=0.2, layer="F.Cu", net_id=1)
    p_left = _make_pad(1, 10.0, 20.0, 0.6, 0.6, ref="U1", num="1")
    p_right = _make_pad(1, 20.0, 20.0, 0.6, 0.6, ref="U1", num="2")
    p_side = _make_pad(1, 15.0, 20.59, 0.6, 1.0, ref="C1", num="1")  # bottom edge = 20.09
    f_seg = Segment(start_x=12.0, start_y=20.50, end_x=18.0, end_y=20.50,
                    width=0.2, layer="F.Cu", net_id=2)  # blocks upward widening at y=20.0
    pcb = _make_board(segs=[trunk, f_seg], pads_by_net={1: [p_left, p_right, p_side]})
    cfg = SimpleNamespace(
        clearance=0.15, board_edge_clearance=0.2, net_clearances={},
        get_net_track_width=lambda nid, layer: 0.5 if nid == 1 else 0.2,
    )
    results = [{"net_id": 1, "new_segments": [trunk]}]
    restore_wide_net_widths(results, pcb, {1}, clearance=0.15, config=cfg)

    # Check that net 1 STILL overlaps p_side (no open!)
    from check_drc import point_to_pad_distance
    min_gap = 1e9
    for s in pcb.segments:
        if s.net_id != 1:
            continue
        for k in range(21):
            t = k / 20.0
            px = s.start_x + t * (s.end_x - s.start_x)
            py = s.start_y + t * (s.end_y - s.start_y)
            g = point_to_pad_distance(px, py, p_side) - s.width / 2.0
            if g < min_gap:
                min_gap = g
    assert min_gap <= 0.0, f"side-attached pad disconnected! min_gap={min_gap:.4f}mm"
    print("  PASS: restore_wide_net_widths preserves side-attached pad contact")


def test_layer_hop_local_pour_not_blanket_veto():
    from pcb_modification import eliminate_redundant_layer_hops

    # Local pour on B.Cu at (0,0)-(5,5) ONLY; 2-via hop F.Cu -> B.Cu -> F.Cu?
    # Better: 2-via hop B.Cu -> F.Cu -> B.Cu at (50,50)-(53,50) with equal layer costs [1.0, 1.0],
    # where F.Cu is source (cost 1.0) and B.Cu is destination (cost 1.0) with a distant tiny pour at (0..5, 0..5).
    p1 = _make_pad(1, 45.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="1")
    p2 = _make_pad(1, 58.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="2")
    s_b1 = Segment(start_x=45.0, start_y=50.0, end_x=50.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    s_f = Segment(start_x=50.0, start_y=50.0, end_x=53.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    s_b2 = Segment(start_x=53.0, start_y=50.0, end_x=58.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    v1 = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v2 = Via(x=53.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    tiny_pour = Zone(net_id=99, net_name="GND", layer="B.Cu",
                     polygon=[(1.0, 1.0), (5.0, 1.0), (5.0, 5.0), (1.0, 5.0)])
    pcb = _make_board(segs=[s_b1, s_f, s_b2], vias=[v1, v2],
                      pads_by_net={1: [p1, p2]}, zones=[tiny_pour])
    cfg = SimpleNamespace(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0],
                          clearance=0.15, grid_step=0.1, via_cost=75,
                          board_edge_clearance=0.2, net_clearances={})
    results = [{"net_id": 1, "new_segments": [s_b1, s_f, s_b2], "new_vias": [v1, v2]}]
    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        results, pcb, {1}, clearance=0.15, config=cfg)
    assert hops == 1 and vias_rm == 2, f"distant tiny pour wrongly vetoed hop collapse: hops={hops}, vias={vias_rm}"

    # Now put the pour right over (44..60, 48..52) on B.Cu -> MUST veto!
    s_b1b = Segment(start_x=45.0, start_y=50.0, end_x=50.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    s_fb = Segment(start_x=50.0, start_y=50.0, end_x=53.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    s_b2b = Segment(start_x=53.0, start_y=50.0, end_x=58.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    v1b = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v2b = Via(x=53.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    big_pour = Zone(net_id=99, net_name="GND", layer="B.Cu",
                    polygon=[(40.0, 40.0), (65.0, 40.0), (65.0, 60.0), (40.0, 60.0)])
    pcb_b = _make_board(segs=[s_b1b, s_fb, s_b2b], vias=[v1b, v2b],
                        pads_by_net={1: [p1, p2]}, zones=[big_pour])
    results_b = [{"net_id": 1, "new_segments": [s_b1b, s_fb, s_b2b], "new_vias": [v1b, v2b]}]
    hops_b, vias_b, _, _, _, _ = eliminate_redundant_layer_hops(
        results_b, pcb_b, {1}, clearance=0.15, config=cfg)
    assert hops_b == 0 and vias_b == 0, f"overlapping pour should veto hop collapse: hops={hops_b}"
    print("  PASS: eliminate_redundant_layer_hops geometric pour check")


def test_beautify_jog_preserves_locked():
    from beautify_jog import beautify_jog_consolidation

    # Staircase jog with a locked segment in the middle -> must NOT remove or unlock it
    p1 = _make_pad(1, 10.0, 10.0, 0.5, 0.5, ref="U1", num="1")
    p2 = _make_pad(1, 20.0, 10.1, 0.5, 0.5, ref="U1", num="2")
    s1 = Segment(start_x=10.0, start_y=10.0, end_x=13.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=13.0, start_y=10.0, end_x=13.1, end_y=10.1, width=0.2, layer="F.Cu", net_id=1, locked=True)
    s3 = Segment(start_x=13.1, start_y=10.1, end_x=15.0, end_y=10.1, width=0.2, layer="F.Cu", net_id=1)
    s4 = Segment(start_x=15.0, start_y=10.1, end_x=15.1, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s5 = Segment(start_x=15.1, start_y=10.0, end_x=17.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s6 = Segment(start_x=17.0, start_y=10.0, end_x=17.1, end_y=10.1, width=0.2, layer="F.Cu", net_id=1)
    s7 = Segment(start_x=17.1, start_y=10.1, end_x=20.0, end_y=10.1, width=0.2, layer="F.Cu", net_id=1)
    pcb = _make_board(segs=[s1, s2, s3, s4, s5, s6, s7], pads_by_net={1: [p1, p2]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_jog_consolidation(pcb, config=cfg, scope_net_ids={1})
    assert all(id(r) != id(s2) for r in rem), "beautify_jog_consolidation removed a locked segment!"
    assert s2.locked is True
    print("  PASS: beautify_jog_consolidation preserves locked segments")


def test_beautify_stub_repair_offcenter_pad_and_via_survives_strict_collapse():
    from beautify_stub_repair import beautify_stub_repair
    from pcb_modification import collapse_strict_redundant

    # Rotated rectangular pad (1.5x2.0 @ 90 -> X half=1.0, Y half=0.75) at (50, 50)
    # Segment lands off-center at (50.0, 50.55) from (50.0, 54.0) (collinear)
    # AND another pad at (60, 50) where segment lands off-center laterally at (59.95, 50.04) from (56.0, 50.04)
    p1 = _make_pad(1, 50.0, 50.0, 1.5, 2.0, rotation=90.0, ref="U1", num="1")
    p2 = _make_pad(1, 60.0, 50.0, 1.7, 1.7, rotation=0.0, ref="U1", num="2")
    s1 = Segment(start_x=50.0, start_y=54.0, end_x=50.0, end_y=50.55, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=50.0, start_y=54.0, end_x=56.0, end_y=54.0, width=0.2, layer="F.Cu", net_id=1)
    s3 = Segment(start_x=56.0, start_y=54.0, end_x=56.0, end_y=50.04, width=0.2, layer="F.Cu", net_id=1)
    s4 = Segment(start_x=56.0, start_y=50.04, end_x=59.95, end_y=50.04, width=0.2, layer="F.Cu", net_id=1)
    pcb = _make_board(segs=[s1, s2, s3, s4], pads_by_net={1: [p1, p2]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_stub_repair(pcb, config=cfg, scope_net_ids={1})
    assert len(rem) >= 2 and len(add) >= 2, f"expected off-center pad landings repaired: rem={len(rem)}, add={len(add)}"

    # Apply repair and run StrictRemovalModel / collapse_strict_redundant
    rem_ids = {id(r) for r in rem}
    pcb.segments = [s for s in pcb.segments if id(s) not in rem_ids] + add
    results = [{"net_id": 1, "new_segments": list(pcb.segments), "new_vias": []}]
    n_col, _ = collapse_strict_redundant(results, pcb, {1})
    assert n_col == 0, f"StrictRemovalModel stripped repaired segments (n_col={n_col})!"

    # Both pad centers must now have an endpoint within 0.02mm
    for p in (p1, p2):
        hit = any(
            math.hypot(s.start_x - p.global_x, s.start_y - p.global_y) <= 0.02
            or math.hypot(s.end_x - p.global_x, s.end_y - p.global_y) <= 0.02
            for s in pcb.segments
        )
        assert hit, f"pad {p.pad_number} still not centered!"
    print("  PASS: beautify_stub_repair centers off-center pads & survives StrictRemovalModel")


def test_beautify_pad_entry_walks_past_quantization_stub():
    from beautify import beautify_pad_entry

    # Pad at (50, 50) size 1.0x0.5 (long_axis=0, face_normal=90).
    # 0.06mm off-angle quantization stub (50,50)->(50.05,50.03) attached to diagonal entry leg!
    p1 = _make_pad(1, 50.0, 50.0, 1.0, 0.5, rotation=0.0, ref="U1", num="1")
    p2 = _make_pad(1, 52.0, 55.0, 1.0, 0.5, rotation=0.0, ref="U1", num="2")
    s_stub = Segment(start_x=50.0, start_y=50.0, end_x=50.05, end_y=50.03, width=0.2, layer="F.Cu", net_id=1)
    s_leg = Segment(start_x=50.05, start_y=50.03, end_x=52.0, end_y=51.98, width=0.2, layer="F.Cu", net_id=1)
    s_far = Segment(start_x=52.0, start_y=51.98, end_x=52.0, end_y=55.0, width=0.2, layer="F.Cu", net_id=1)
    pcb = _make_board(segs=[s_stub, s_leg, s_far], pads_by_net={1: [p1, p2]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_pad_entry(pcb, config=cfg, scope_net_ids={1})
    assert id(s_stub) in {id(r) for r in rem} and id(s_leg) in {id(r) for r in rem}, (
        f"beautify_pad_entry did not walk past 0.06mm quantization stub! rem={len(rem)}"
    )
    assert len(add) in (1, 2)
    print("  PASS: beautify_pad_entry walks past <0.15mm quantization stub")


def test_beautify_channel_center():
    from beautify import beautify_channel_center

    # Trace U-shape: (20,20)->(20,21)->(30,21)->(30,20) hugging bottom obstacle at y=20.4
    # while top obstacle sits far away at y=23.6 (asymmetric channel!).
    p1 = _make_pad(1, 20.0, 18.0, 0.6, 0.6, ref="U1", num="1")
    p2 = _make_pad(1, 30.0, 18.0, 0.6, 0.6, ref="U1", num="2")
    s_a = Segment(start_x=20.0, start_y=18.0, end_x=20.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=1)
    s_b = Segment(start_x=20.0, start_y=21.0, end_x=30.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=1)
    s_c = Segment(start_x=30.0, start_y=21.0, end_x=30.0, end_y=18.0, width=0.2, layer="F.Cu", net_id=1)
    obs_bot = Segment(start_x=21.0, start_y=20.4, end_x=29.0, end_y=20.4, width=0.2, layer="F.Cu", net_id=2)
    obs_top = Segment(start_x=21.0, start_y=23.6, end_x=29.0, end_y=23.6, width=0.2, layer="F.Cu", net_id=3)
    pcb = _make_board(segs=[s_a, s_b, s_c, obs_bot, obs_top], pads_by_net={1: [p1, p2]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_channel_center(pcb, config=cfg, scope_net_ids={1})
    assert len(rem) == 3 and len(add) == 3, f"expected 3-seg slide, got rem={len(rem)} add={len(add)}"
    new_mid = add[1]
    assert new_mid.start_y > 21.5 and abs(new_mid.start_y - new_mid.end_y) < 1e-6, (
        f"middle run did not move toward channel midline y=22.0: y={new_mid.start_y}"
    )
    # Outer endpoints preserved verbatim
    assert abs(add[0].start_x - 20.0) < 1e-9 and abs(add[0].start_y - 18.0) < 1e-9
    assert abs(add[2].end_x - 30.0) < 1e-9 and abs(add[2].end_y - 18.0) < 1e-9
    print("  PASS: beautify_channel_center slides interior run toward channel midline")


def test_cleanup_pipeline_sig_no_diagonal_collision():
    # Verify opposite diagonals (0,0)->(1,1) and (0,1)->(1,0) have distinct signatures
    from cleanup_pipeline import _seg_ledger_sig
    d1 = Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=1)
    d2 = Segment(start_x=0.0, start_y=1.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
    assert _seg_ledger_sig(d1) != _seg_ledger_sig(d2)
    print("  PASS: diagonal segment signature uniqueness")


def test_best_of_rule_floor_relaxed_fail_closed():
    import best_of

    with tempfile.TemporaryDirectory() as td:
        in_pcb = os.path.join(td, "in.kicad_pcb")
        out_pcb = os.path.join(td, "out.kicad_pcb")
        in_pro = os.path.join(td, "in.kicad_pro")
        out_pro = os.path.join(td, "out.kicad_pro")
        in_dru = os.path.join(td, "in.kicad_dru")
        out_dru = os.path.join(td, "out.kicad_dru")

        base_pro = {
            "board": {
                "design_settings": {
                    "rules": {
                        "min_clearance": 0.20,
                        "min_track_width": 0.20,
                        "min_via_diameter": 0.60,
                        "min_via_annular_width": 0.15,
                        "min_copper_edge_clearance": 0.30,
                    }
                }
            },
            "net_settings": {
                "classes": [
                    {"name": "Default", "clearance": 0.20, "track_width": 0.20, "via_diameter": 0.60, "via_drill": 0.30},
                    {"name": "Power", "clearance": 0.35, "track_width": 0.60, "via_diameter": 0.80, "via_drill": 0.40},
                ]
            },
        }
        dru_txt = '(version 1)\n(rule "HV" (constraint clearance (min 0.5mm)))\n'
        with open(in_pro, "w") as f:
            json.dump(base_pro, f)
        with open(in_dru, "w") as f:
            f.write(dru_txt)

        floors = best_of._read_rule_floors(in_pcb)
        assert floors["min_via_diameter"] == 0.60
        assert floors["min_copper_edge_clearance"] == 0.30
        assert floors["class:Power:clearance"] == 0.35
        assert floors["dru:HV:clearance"][0] == 0.5

        # 1. Missing output .kicad_pro -> MUST fail closed (1)
        assert best_of._rule_floor_relaxed(floors, out_pcb) == 1

        # 2. Identical output -> MUST pass (0)
        with open(out_pro, "w") as f:
            json.dump(base_pro, f)
        with open(out_dru, "w") as f:
            f.write(dru_txt)
        assert best_of._rule_floor_relaxed(floors, out_pcb) == 0

        # 3. Lowered min_via_diameter -> MUST fail (1)
        mod = json.loads(json.dumps(base_pro))
        mod["board"]["design_settings"]["rules"]["min_via_diameter"] = 0.45
        with open(out_pro, "w") as f:
            json.dump(mod, f)
        assert best_of._rule_floor_relaxed(floors, out_pcb) == 1

        # 4. Lowered named netclass Power.clearance -> MUST fail (1)
        mod = json.loads(json.dumps(base_pro))
        mod["net_settings"]["classes"][1]["clearance"] = 0.20
        with open(out_pro, "w") as f:
            json.dump(mod, f)
        assert best_of._rule_floor_relaxed(floors, out_pcb) == 1

        # 5. Zeroed min_copper_edge_clearance -> MUST fail closed (1)
        mod = json.loads(json.dumps(base_pro))
        mod["board"]["design_settings"]["rules"]["min_copper_edge_clearance"] = 0.0
        with open(out_pro, "w") as f:
            json.dump(mod, f)
        assert best_of._rule_floor_relaxed(floors, out_pcb) == 1

        # 6. Lowered .kicad_dru constraint -> MUST fail (1)
        with open(out_pro, "w") as f:
            json.dump(base_pro, f)
        with open(out_dru, "w") as f:
            f.write('(version 1)\n(rule "HV" (constraint clearance (min 0.25mm)))\n')
        assert best_of._rule_floor_relaxed(floors, out_pcb) == 1

    print("  PASS: best_of._rule_floor_relaxed checks all floors & fails closed")




def test_codex_regressions():
    from beautify import beautify_channel_center, beautify_pad_entry
    from beautify_stub_repair import beautify_stub_repair
    import best_of

    # 1. Codex #5: channel center must NOT slide away from a mid-run same-net via
    p1 = _make_pad(1, 20.0, 18.0, 0.6, 0.6, ref="U1", num="1")
    p2 = _make_pad(1, 30.0, 18.0, 0.6, 0.6, ref="U1", num="2")
    s_a = Segment(start_x=20.0, start_y=18.0, end_x=20.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=1)
    s_b = Segment(start_x=20.0, start_y=21.0, end_x=30.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=1)
    s_c = Segment(start_x=30.0, start_y=21.0, end_x=30.0, end_y=18.0, width=0.2, layer="F.Cu", net_id=1)
    v_mid = Via(x=25.0, y=21.0, size=0.5, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
    obs_bot = Segment(start_x=21.0, start_y=20.4, end_x=29.0, end_y=20.4, width=0.2, layer="F.Cu", net_id=2)
    obs_top = Segment(start_x=21.0, start_y=23.6, end_x=29.0, end_y=23.6, width=0.2, layer="F.Cu", net_id=3)
    pcb = _make_board(segs=[s_a, s_b, s_c, obs_bot, obs_top], vias=[v_mid], pads_by_net={1: [p1, p2]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_channel_center(pcb, config=cfg, scope_net_ids={1})
    assert len(rem) == 0 and len(add) == 0, "channel center disconnected a mid-run same-net via!"

    # 2. Codex #6: stub repair phase 2 must NOT duplicate an isolated 0.1mm segment
    s_iso = Segment(start_x=50.0, start_y=50.0, end_x=50.1, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_iso = _make_board(segs=[s_iso], pads_by_net={1: []})
    rem_i, add_i = beautify_stub_repair(pcb_iso, config=cfg, scope_net_ids={1})
    assert len(add_i) == 0, f"stub repair duplicated isolated segment: {add_i}"

    # 3. Codex #8: stub repair must NOT extend B.Cu segment to an F.Cu-In1.Cu blind via
    v_blind = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "In1.Cu"], net_id=1, via_type="blind")
    s_bcu = Segment(start_x=48.0, start_y=50.0, end_x=49.9, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    pcb_bl = _make_board(segs=[s_bcu], vias=[v_blind], layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
    rem_b, add_b = beautify_stub_repair(pcb_bl, config=cfg, scope_net_ids={1})
    assert len(add_b) == 0, "stub repair extended B.Cu segment onto blind F.Cu-In1.Cu via!"

    # 4. Codex #22/#23/#24: multiline + mil .kicad_dru + severity ignore + min_via_drill
    with tempfile.TemporaryDirectory() as td:
        in_pcb = os.path.join(td, "a.kicad_pcb")
        out_pcb = os.path.join(td, "b.kicad_pcb")
        with open(os.path.join(td, "a.kicad_pro"), "w") as f:
            json.dump({"board": {"design_settings": {"rules": {"min_via_drill": 0.35}}}}, f)
        with open(os.path.join(td, "a.kicad_dru"), "w") as f:
            f.write('(version 1)\n(rule "MIL"\n  (constraint clearance\n    (min 10mil)))\n')
        fl = best_of._read_rule_floors(in_pcb)
        assert fl["min_via_drill"] == 0.35
        assert abs(fl["dru:MIL:clearance"][0] - 0.254) < 1e-4

        # Output lowering min_via_drill OR changing dru severity to ignore -> MUST fail closed (1)
        with open(os.path.join(td, "b.kicad_pro"), "w") as f:
            json.dump({"board": {"design_settings": {"rules": {"min_via_drill": 0.25}}}}, f)
        with open(os.path.join(td, "b.kicad_dru"), "w") as f:
            f.write('(version 1)\n(rule "MIL" (constraint clearance (min 0.254mm)))\n')
        assert best_of._rule_floor_relaxed(fl, out_pcb) == 1

        with open(os.path.join(td, "b.kicad_pro"), "w") as f:
            json.dump({"board": {"design_settings": {"rules": {"min_via_drill": 0.35}}}}, f)
        with open(os.path.join(td, "b.kicad_dru"), "w") as f:
            f.write('(version 1)\n(rule "MIL" (severity ignore) (constraint clearance (min 0.254mm)))\n')
        assert best_of._rule_floor_relaxed(fl, out_pcb) == 1

        # Exact mm equivalent of 10mil -> MUST pass (0)
        with open(os.path.join(td, "b.kicad_dru"), "w") as f:
            f.write('(version 1)\n(rule "MIL" (constraint clearance (min 0.254mm)))\n')
        assert best_of._rule_floor_relaxed(fl, out_pcb) == 0

    print("  PASS: Codex regression tests (mid-run via, isolated seg, blind via, mil/multiline/severity DRU)")




def test_wave2_cross_track_regressions():
    from beautify import (beautify_channel_center, beautify_pad_entry,
                          _same_net_segments_clean)
    from beautify_jog import beautify_jog_consolidation
    from beautify_stub_repair import beautify_stub_repair
    from pcb_modification import (merge_close_same_net_vias,
                                  eliminate_redundant_layer_hops,
                                  _seg_seg_min_dist)
    from cleanup_pipeline import run_post_route_cleanup
    from routing_config import GridRouteConfig

    cfg = GridRouteConfig(clearance=0.15, board_edge_clearance=0.2)

    # 1. #35 §2.1: <=0.15mm gap repair MUST succeed (was 100% killed by 15% < 0.025mm bug!)
    p1 = _make_pad(1, 40.0, 50.0, 0.8, 0.8, ref="U1", num="1")
    p2 = _make_pad(1, 50.0, 50.0, 0.8, 0.8, ref="U1", num="2")
    s_left = Segment(start_x=40.0, start_y=50.0, end_x=45.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    s_right = Segment(start_x=45.10, start_y=50.0, end_x=50.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_gap = _make_board(segs=[s_left, s_right], pads_by_net={1: [p1, p2]})
    rem_g, add_g = beautify_stub_repair(pcb_gap, config=cfg, scope_net_ids={1}, gap=0.15)
    assert len(add_g) == 1, f"0.10mm gap repair still rejected! add={add_g}"

    # Verify collinear overlap is STILL rejected by _same_net_segments_clean
    cand_ovl = [Segment(start_x=40.0, start_y=50.0, end_x=45.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)]
    existing_short = [Segment(start_x=40.0, start_y=50.0, end_x=41.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)]
    assert not _same_net_segments_clean(cand_ovl, existing_short, ((40.0, 50.0), (45.0, 50.0)))

    # 2. #35 §2.2a: beautify_jog_consolidation MUST NOT sweep across a same-net via (closing a cycle)
    pa = _make_pad(1, 10.0, 10.0, 0.6, 0.6, ref="U1", num="1")
    pb = _make_pad(1, 20.0, 10.0, 0.6, 0.6, ref="U1", num="2")
    j1 = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    j2 = Segment(start_x=14.0, start_y=10.0, end_x=14.15, end_y=10.15, width=0.2, layer="F.Cu", net_id=1)
    j3 = Segment(start_x=14.15, start_y=10.15, end_x=16.0, end_y=10.15, width=0.2, layer="F.Cu", net_id=1)
    j4 = Segment(start_x=16.0, start_y=10.15, end_x=16.15, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    j5 = Segment(start_x=16.15, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    # Place same-net via at (15.0, 10.0) directly in the path of the straight chord (14,10)->(16.15,10)
    v_cyc = Via(x=15.0, y=10.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_j = _make_board(segs=[j1, j2, j3, j4, j5], vias=[v_cyc], pads_by_net={1: [pa, pb]})
    rem_j, add_j = beautify_jog_consolidation(pcb_j, config=cfg, scope_net_ids={1})
    assert len(rem_j) == 0 and len(add_j) == 0, "beautify_jog_consolidation swept across a same-net via!"

    # 3. #35 §2.2b: _seg_seg_min_dist & beautify_channel_center must detect X-crossing same-net branch
    assert _seg_seg_min_dist(-1.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0) == 0.0
    ca = Segment(start_x=20.0, start_y=18.0, end_x=20.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=1)
    cb = Segment(start_x=20.0, start_y=21.0, end_x=30.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=1)
    cc = Segment(start_x=30.0, start_y=21.0, end_x=30.0, end_y=18.0, width=0.2, layer="F.Cu", net_id=1)
    # Crossing same-net branch at x=25 from y=20.0 to y=22.0 (endpoints 1.0mm away from cb!)
    c_cross = Segment(start_x=25.0, start_y=20.0, end_x=25.0, end_y=22.0, width=0.2, layer="F.Cu", net_id=1)
    obs_bot = Segment(start_x=21.0, start_y=20.4, end_x=29.0, end_y=20.4, width=0.2, layer="F.Cu", net_id=2)
    obs_top = Segment(start_x=21.0, start_y=23.6, end_x=29.0, end_y=23.6, width=0.2, layer="F.Cu", net_id=3)
    pcb_cc = _make_board(segs=[ca, cb, cc, c_cross, obs_bot, obs_top],
                         pads_by_net={1: [_make_pad(1, 20.0, 18.0, 0.6, 0.6, ref="U1", num="1"),
                                          _make_pad(1, 30.0, 18.0, 0.6, 0.6, ref="U1", num="2")]})
    rem_c, add_c = beautify_channel_center(pcb_cc, config=cfg, scope_net_ids={1})
    assert len(rem_c) == 0 and len(add_c) == 0, "beautify_channel_center slid off an X-crossing same-net branch!"

    # 4. #35 §2.2c / Codex #21: non-vacuous positive-control pad-entry test
    p_end = _make_pad(1, 50.0, 50.0, 1.0, 0.5, ref="U1", num="1")
    s_ctrl = Segment(start_x=50.0, start_y=50.0, end_x=51.7, end_y=50.58, width=0.2, layer="F.Cu", net_id=1)
    pcb_ctrl = _make_board(segs=[s_ctrl], pads_by_net={1: [p_end]})
    rem_ctrl, add_ctrl = beautify_pad_entry(pcb_ctrl, config=cfg, scope_net_ids={1})
    assert len(rem_ctrl) == 1 and len(add_ctrl) == 2, f"positive control failed: {rem_ctrl}, {add_ctrl}"
    # Now place intermediate pad touching track body -> must suppress rewrite
    p_mid = _make_pad(1, 50.425, 50.145, 0.3, 0.3, ref="U1", num="2")
    pcb_pe = _make_board(segs=[s_ctrl], pads_by_net={1: [p_end, p_mid]})
    rem_pe, add_pe = beautify_pad_entry(pcb_pe, config=cfg, scope_net_ids={1})
    assert len(rem_pe) == 0 and len(add_pe) == 0, "beautify_pad_entry re-bent off an intermediate pad!"
    # B.Cu-only pad at same XY must NOT veto F.Cu repair (Codex #15)
    p_mid_bcu = _make_pad(1, 50.425, 50.145, 0.3, 0.3, layers=["B.Cu"], ref="U1", num="3")
    pcb_pe_b = _make_board(segs=[s_ctrl], pads_by_net={1: [p_end, p_mid_bcu]})
    rem_pe_b, add_pe_b = beautify_pad_entry(pcb_pe_b, config=cfg, scope_net_ids={1})
    assert len(rem_pe_b) == 1 and len(add_pe_b) == 2, "B.Cu-only pad falsely vetoed F.Cu pad-entry repair!"

    # 5. #35 §2.2d / Codex #21: beautify_stub_repair Phase 3 removes ONLY net 24's segment
    s_n12_bcu = Segment(start_x=30.0, start_y=30.0, end_x=35.0, end_y=30.0, width=0.2, layer="B.Cu", net_id=12)
    s_n24_fcu = Segment(start_x=30.0, start_y=30.0, end_x=30.0, end_y=35.0, width=0.2, layer="F.Cu", net_id=24)
    pcb_ph3 = _make_board(segs=[s_n12_bcu, s_n24_fcu], pads_by_net={12: [], 24: []})
    rem_p3, _ = beautify_stub_repair(pcb_ph3, config=cfg, scope_net_ids={24})
    assert len(rem_p3) == 1 and rem_p3[0] is s_n24_fcu, f"Phase 3 unexpected removal: {rem_p3}"

    # 6. #35 §2.3a: merge_close_same_net_vias with two coincident new through-vias keeps 1 in pcb_data.vias
    v_c1 = Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v_c2 = Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_cv = _make_board(vias=[v_c1, v_c2])
    all_v = [v_c1, v_c2]
    m_cnt = merge_close_same_net_vias(all_v, [], pcb_cv, hole_to_hole_clearance=0.25, verbose=False, clearance=0.15)
    assert m_cnt == 1 and len(all_v) == 1 and len(pcb_cv.vias) == 1, (
        f"coincident via merge deleted both from pcb_data.vias! m={m_cnt}, wl={len(all_v)}, pcb={len(pcb_cv.vias)}"
    )

    # 7. #35 §2.3b: eliminate_redundant_layer_hops lazily creates writable bucket when results=[]
    hp1 = _make_pad(1, 45.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="1")
    hp2 = _make_pad(1, 58.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="2")
    hb1 = Segment(start_x=45.0, start_y=50.0, end_x=50.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    hf = Segment(start_x=50.0, start_y=50.0, end_x=53.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    hb2 = Segment(start_x=53.0, start_y=50.0, end_x=58.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    hv1 = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    hv2 = Via(x=53.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_h = _make_board(segs=[hb1, hf, hb2], vias=[hv1, hv2], pads_by_net={1: [hp1, hp2]})
    h_cfg = SimpleNamespace(layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0],
                            clearance=0.15, grid_step=0.1, via_cost=75,
                            board_edge_clearance=0.2, net_clearances={})
    empty_res = []
    hops, vias_rm, _, _, added_h, _ = eliminate_redundant_layer_hops(
        empty_res, pcb_h, {1}, clearance=0.15, config=h_cfg)
    assert hops == 1 and vias_rm == 2 and len(empty_res) == 1 and len(empty_res[0]["new_segments"]) == len(added_h)

    print("  PASS: Wave 2 cross-track regression tests (#35 §2.1, §2.2, §2.3)")


def test_wave2_codex_adversarial_fixes():
    """Explicit reproducers for all Codex Wave 2 adversarial review findings (#1-#20)."""
    from beautify import (
        _same_net_segments_clean,
        _seg_pad_edge_dist_exact,
        beautify_pad_entry,
    )
    from beautify_jog import beautify_jog_consolidation
    from beautify_stub_repair import beautify_stub_repair
    from check_weird import via_support_parts
    from pcb_modification import (
        StrictRemovalModel,
        eliminate_redundant_layer_hops,
        merge_close_same_net_vias,
    )

    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={},
                          min_track_width=0.127, grid_step=0.1,
                          layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0], via_cost=75)

    # Finding #1: eliminate_redundant_layer_hops must protect is_existing_route under keep_input_copper=True
    hp1 = _make_pad(1, 45.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="1")
    hp2 = _make_pad(1, 58.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="2")
    hb1 = Segment(start_x=45.0, start_y=50.0, end_x=50.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    hf = Segment(start_x=50.0, start_y=50.0, end_x=53.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    hb2 = Segment(start_x=53.0, start_y=50.0, end_x=58.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    hv1 = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    hv2 = Via(x=53.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_h1 = _make_board(segs=[hb1, hf, hb2], vias=[hv1, hv2], pads_by_net={1: [hp1, hp2]})
    ex_res = [{"is_existing_route": True, "new_segments": [hb1, hf, hb2], "new_vias": [hv1, hv2]}]
    hops1, vias1, _, _, _, _ = eliminate_redundant_layer_hops(
        ex_res, pcb_h1, {1}, clearance=0.15, keep_input_copper=True, config=cfg)
    assert hops1 == 0 and vias1 == 0 and len(pcb_h1.vias) == 2 and len(ex_res) == 1, "Finding #1 failed!"

    # Finding #2: nested F.Cu -> In1.Cu -> B.Cu hops must cancel transient In1.Cu segment from write-list
    cfg4 = SimpleNamespace(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                           layer_costs=[1.0, 1.0, 1.0, 1.0],
                           clearance=0.15, grid_step=0.1, via_cost=75,
                           board_edge_clearance=0.2, net_clearances={})
    np1 = _make_pad(1, 40.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="1")
    np2 = _make_pad(1, 63.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="2")
    ns_b1 = Segment(start_x=40.0, start_y=50.0, end_x=46.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    ns_i1 = Segment(start_x=46.0, start_y=50.0, end_x=50.0, end_y=50.0, width=0.2, layer="In1.Cu", net_id=1)
    ns_f = Segment(start_x=50.0, start_y=50.0, end_x=53.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    ns_i2 = Segment(start_x=53.0, start_y=50.0, end_x=57.0, end_y=50.0, width=0.2, layer="In1.Cu", net_id=1)
    ns_b2 = Segment(start_x=57.0, start_y=50.0, end_x=63.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    nv_1 = Via(x=46.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    nv_2 = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    nv_3 = Via(x=53.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    nv_4 = Via(x=57.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_h2 = _make_board(segs=[ns_b1, ns_i1, ns_f, ns_i2, ns_b2],
                         vias=[nv_1, nv_2, nv_3, nv_4],
                         pads_by_net={1: [np1, np2]})
    pcb_h2.board_info.copper_layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    res_h2 = []
    hops2, _, _, _, added_h2, _ = eliminate_redundant_layer_hops(
        res_h2, pcb_h2, {1}, clearance=0.15, config=cfg4)
    assert hops2 == 2, f"Expected 2 nested hops, got {hops2}"
    board_ids = {id(s) for s in pcb_h2.segments}
    wl_segs = [s for r in res_h2 for s in r.get("new_segments", [])]
    assert all(id(s) in board_ids for s in wl_segs), "Finding #2: stale transient seg in write-list!"
    assert all(id(s) in board_ids for s in added_h2), "Finding #2: stale transient seg in returned added_all!"

    # Finding #3 & #15: beautify_pad_entry must NOT drop near-cur_F pad (0.005mm gap) or sweep new pad
    p3_end = _make_pad(1, 50.0, 50.0, 1.0, 0.5, ref="U1", num="1")
    p3_near_f = _make_pad(1, 51.635, 50.425, 0.10, 0.10, shape="circle", ref="U1", num="2")
    s3 = Segment(start_x=50.0, start_y=50.0, end_x=51.7, end_y=50.58, width=0.2, layer="F.Cu", net_id=1)
    pcb_f3 = _make_board(segs=[s3], pads_by_net={1: [p3_end, p3_near_f]})
    r3, a3 = beautify_pad_entry(pcb_f3, config=cfg, scope_net_ids={1})
    assert len(r3) == 0 and len(a3) == 0, "Finding #3: disconnected intermediate pad near cur_F!"
    p15_sweep = _make_pad(1, 50.0, 50.45, 0.10, 0.10, shape="circle", ref="U1", num="3")
    pcb_f15 = _make_board(segs=[s3], pads_by_net={1: [p3_end, p15_sweep]})
    r15, a15 = beautify_pad_entry(pcb_f15, config=cfg, scope_net_ids={1})
    assert len(r15) == 0 and len(a15) == 0, "Finding #15: elbow swept across unrelated same-net pad!"

    # Finding #4: Phase 1 must NOT drop F.Cu via support when via sits mid-span on replaced track
    p4_a = _make_pad(1, 50.0, 50.0, 0.8, 0.8, ref="U1", num="1")
    p4_b = _make_pad(1, 52.0, 54.0, 0.8, 0.8, ref="U1", num="2")
    s4_f = Segment(start_x=52.0, start_y=54.0, end_x=50.3, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    v4 = Via(x=51.15, y=52.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    s4_b = Segment(start_x=51.15, start_y=52.0, end_x=55.0, end_y=52.0, width=0.2, layer="B.Cu", net_id=1)
    pcb_f4 = _make_board(segs=[s4_f, s4_b], vias=[v4], pads_by_net={1: [p4_a, p4_b]})
    r4, a4 = beautify_stub_repair(pcb_f4, config=cfg, scope_net_ids={1}, phase1_only=True)
    after4 = [s for s in pcb_f4.segments if id(s) not in {id(x) for x in r4}] + a4
    _sp4, _fx4, _bs4 = via_support_parts(v4, after4, [p4_a, p4_b], [], ["F.Cu", "B.Cu"])
    assert {"F.Cu", "B.Cu"} <= (_fx4 | set(_bs4.values())), "Finding #4: dropped F.Cu via support!"

    # Finding #5: Two 0.60 vias at (50,50) & (55,50) joined by (50.1,50)->(54.9,50) must NOT be deleted by Phase 3
    v5_a = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v5_b = Via(x=55.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    s5_f = Segment(start_x=50.1, start_y=50.0, end_x=54.9, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    s5_ba = Segment(start_x=50.0, start_y=50.0, end_x=46.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    s5_bb = Segment(start_x=55.0, start_y=50.0, end_x=59.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    pcb_f5 = _make_board(segs=[s5_f, s5_ba, s5_bb], vias=[v5_a, v5_b], pads_by_net={1: []})
    r5, a5 = beautify_stub_repair(pcb_f5, config=cfg, scope_net_ids={1},
                                  readonly_seg_ids={id(s5_ba), id(s5_bb)})
    after5 = [s for s in pcb_f5.segments if id(s) not in {id(x) for x in r5}] + a5
    assert any(s.layer == "F.Cu" for s in after5), "Finding #5: Phase 3 deleted valid via-to-via F.Cu track!"

    # Finding #6: Large source pad must not receive strictly-removable in-source-pad elbow
    p6_t = _make_pad(1, 50.0, 50.0, 0.8, 0.8, ref="U1", num="1")
    p6_s = _make_pad(1, 52.0, 54.0, 4.5, 4.5, ref="U1", num="2")
    s6 = Segment(start_x=52.0, start_y=54.0, end_x=50.3, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_f6 = _make_board(segs=[s6], pads_by_net={1: [p6_t, p6_s]})
    r6, a6 = beautify_stub_repair(pcb_f6, config=cfg, scope_net_ids={1}, phase1_only=True, strict_check=True)
    after6 = [s for s in pcb_f6.segments if id(s) not in {id(x) for x in r6}] + a6
    m6 = StrictRemovalModel(1, after6, [], [p6_t, p6_s], copper_layers=["F.Cu", "B.Cu"])
    assert not m6.valid or len(m6.greedy()[0]) == 0, "Finding #6: introduced strictly removable copper!"

    # Finding #7: merge_close_same_net_vias coincident existing+new AND write-only size mismatch
    v7_ex = Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v7_nw = Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_f7a = _make_board(vias=[v7_ex, v7_nw])
    wl7a = [v7_nw]
    m7a = merge_close_same_net_vias(wl7a, [], pcb_f7a, hole_to_hole_clearance=0.25, verbose=False, clearance=0.15)
    assert m7a == 1 and len(wl7a) == 0 and len(pcb_f7a.vias) == 1 and pcb_f7a.vias[0] is v7_ex, "Finding #7a failed!"

    v7_keep = Via(x=25.0, y=25.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_f7b = _make_board(vias=[v7_keep])
    wl7b = [
        {"x": 25.0, "y": 25.0, "size": 0.6, "drill": 0.3, "layers": ["F.Cu", "B.Cu"], "net_id": 1},
        {"x": 25.0, "y": 25.0, "size": 0.8, "drill": 0.3, "layers": ["F.Cu", "B.Cu"], "net_id": 1},
    ]
    m7b = merge_close_same_net_vias(wl7b, [], pcb_f7b, hole_to_hole_clearance=0.25, verbose=False, clearance=0.15)
    assert m7b == 1 and len(wl7b) == 1 and len(pcb_f7b.vias) == 1 and pcb_f7b.vias[0] is v7_keep, "Finding #7b failed!"

    # Finding #9 & #10: _same_net_segments_clean exact overlap, crossing, and short continuation
    cs_9 = [Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    osg_9a = [Segment(start_x=0.020, start_y=0.0, end_x=-1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    osg_9b = [Segment(start_x=0.012, start_y=-0.012, end_x=0.012, end_y=1.0, width=0.2, layer="F.Cu", net_id=1)]
    assert not _same_net_segments_clean(cs_9, osg_9a, ((0.0, 0.0),)), "Finding #9a: accepted 0.020 collinear overlap!"
    assert not _same_net_segments_clean(cs_9, osg_9b, ((0.0, 0.0),)), "Finding #9b: accepted interior crossing!"
    cs_10 = [Segment(start_x=0.0, start_y=0.0, end_x=0.021, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    osg_10 = [Segment(start_x=0.0, start_y=0.0, end_x=-1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    assert _same_net_segments_clean(cs_10, osg_10, ((0.0, 0.0),)), "Finding #10: rejected legal 0.021 continuation!"

    # Finding #11 & #12: Phase 2 alternate path through mid-span pad AND cross-layer cache invalidation
    p11_mid = _make_pad(1, 52.0, 52.0, 0.8, 0.8, layers=["*.Cu"], drill=0.4, pad_type="thru_hole", ref="U1", num="1")
    v11 = Via(x=48.0, y=52.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    s11_f1 = Segment(start_x=48.0, start_y=52.0, end_x=49.95, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    s11_f2 = Segment(start_x=50.05, start_y=50.0, end_x=52.0, end_y=52.0, width=0.2, layer="F.Cu", net_id=1)
    s11_b = Segment(start_x=48.0, start_y=52.0, end_x=56.0, end_y=52.0, width=0.2, layer="B.Cu", net_id=1)
    pcb_f11 = _make_board(segs=[s11_f1, s11_f2, s11_b], vias=[v11], pads_by_net={1: [p11_mid]})
    _r11, a11 = beautify_stub_repair(pcb_f11, config=cfg, scope_net_ids={1}, gap=0.15)
    assert len(a11) == 0, f"Finding #11: Phase 2 closed loop through mid-span plated pad! added={a11}"

    # Finding #12: parallel F.Cu and B.Cu gaps between same two via-connected components -> at most 1 bridge
    v12_l = Via(x=45.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    v12_r = Via(x=55.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    s12_fl = Segment(start_x=45.0, start_y=50.0, end_x=49.95, end_y=50.0, width=0.08, layer="F.Cu", net_id=1)
    s12_fr = Segment(start_x=50.05, start_y=50.0, end_x=55.0, end_y=50.0, width=0.08, layer="F.Cu", net_id=1)
    s12_bl = Segment(start_x=45.0, start_y=50.0, end_x=49.95, end_y=50.0, width=0.08, layer="B.Cu", net_id=1)
    s12_br = Segment(start_x=50.05, start_y=50.0, end_x=55.0, end_y=50.0, width=0.08, layer="B.Cu", net_id=1)
    pcb_f12 = _make_board(segs=[s12_bl, s12_br, s12_fl, s12_fr], vias=[v12_l, v12_r], pads_by_net={1: []})
    _r12, a12 = beautify_stub_repair(pcb_f12, config=cfg, scope_net_ids={1}, gap=0.15)
    assert len(a12) == 1, f"Finding #12: Phase 2 bridged BOTH layers (stale cross-layer cache)! added={a12}"

    # Finding #13 & #14: beautify_jog_consolidation rotated-pad exemption & mid-span protected T-branch
    p13_a = _make_pad(1, 14.4, 10.0, 0.2, 0.2, ref="U1", num="1")
    p13_b = _make_pad(1, 20.0, 10.0, 0.2, 0.2, ref="U1", num="2")
    p13_tall = _make_pad(1, 15.0, 10.0, 0.2, 1.8, ref="U1", num="3")
    u13 = [
        Segment(start_x=14.4, start_y=10.0, end_x=14.4, end_y=16.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=14.4, start_y=16.0, end_x=20.0, end_y=16.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=20.0, start_y=16.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_f13 = _make_board(segs=u13, pads_by_net={1: [p13_a, p13_b, p13_tall]})
    r13, a13 = beautify_jog_consolidation(pcb_f13, config=cfg, scope_net_ids={1})
    assert len(r13) == 0 and len(a13) == 0, "Finding #13: jog chord swept across 0.2x1.8 tall pad!"

    p14_a = _make_pad(1, 10.0, 10.0, 0.6, 0.6, ref="U1", num="1")
    p14_b = _make_pad(1, 20.0, 10.0, 0.6, 0.6, ref="U1", num="2")
    p14_t = _make_pad(1, 15.0, 18.0, 0.6, 0.6, ref="U1", num="3")
    u14 = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=15.0, end_x=20.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=20.0, start_y=15.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    br14 = Segment(start_x=15.0, start_y=15.0, end_x=15.0, end_y=18.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_f14 = _make_board(segs=u14 + [br14], pads_by_net={1: [p14_a, p14_b, p14_t]})
    r14, a14 = beautify_jog_consolidation(pcb_f14, config=cfg, scope_net_ids={1}, readonly_seg_ids={id(br14)})
    assert len(r14) == 0 and len(a14) == 0, "Finding #14: jog consolidation detached protected mid-span T-branch!"

    # Finding #16: _seg_pad_edge_dist_exact exact analytical circle distance (0.119500, not 0.120244)
    s16 = Segment(start_x=50.0, start_y=50.0, end_x=51.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    p16 = _make_pad(1, 50.025, 50.4195, 0.60, 0.60, shape="circle", ref="U1", num="1")
    d16 = _seg_pad_edge_dist_exact(s16, p16)
    assert abs(d16 - 0.1195) < 1e-6, f"Finding #16: expected 0.119500, got {d16}"

    # Finding #18: Square 1x1 pad chooses direct 1-segment 45-deg centerline over 2-seg elbow
    p18 = _make_pad(1, 50.0, 50.0, 1.0, 1.0, shape="rect", ref="U1", num="1")
    s18 = Segment(start_x=51.0, start_y=51.0, end_x=49.7, end_y=50.25, width=0.2, layer="F.Cu", net_id=1)
    pcb_f18 = _make_board(segs=[s18], pads_by_net={1: [p18]})
    r18, a18 = beautify_stub_repair(pcb_f18, config=cfg, scope_net_ids={1}, phase1_only=True)
    assert len(r18) == 1 and len(a18) == 1, f"Finding #18: square pad added unnecessary bend! add={a18}"

    print("  PASS: Wave 2 Codex adversarial regression suite (Findings #1-#21)")




def test_wave2_codex_pass2_fixes():
    """Explicit reproducers for every Codex Pass-2 finding (A-K, P2 #9/#10, P2 #15)."""
    import copy as _cp
    from beautify import _same_net_segments_clean, beautify_pad_entry
    from beautify_jog import beautify_jog_consolidation
    from beautify_stub_repair import beautify_stub_repair
    from kicad_parser import Zone
    from pcb_modification import (
        StrictRemovalModel,
        collapse_strict_redundant,
        eliminate_redundant_layer_hops,
        merge_close_same_net_vias,
    )

    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={},
                          min_track_width=0.127, grid_step=0.1,
                          layers=["F.Cu", "B.Cu"], layer_costs=[1.0, 1.0], via_cost=75)

    # Finding B: collapse_strict_redundant must protect is_existing_route under keep_input_copper=True
    pb1 = _make_pad(1, 50.0, 50.0, 1.0, 1.0, ref="U1", num="1")
    pb2 = _make_pad(1, 55.0, 50.0, 1.0, 1.0, ref="U1", num="2")
    sb_main = Segment(start_x=50.0, start_y=50.0, end_x=55.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    sb_tail = Segment(start_x=50.0, start_y=50.0, end_x=50.10, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_b = _make_board(segs=[sb_main, sb_tail], pads_by_net={1: [pb1, pb2]})
    ex_rows_b = [{"is_existing_route": True, "new_segments": [sb_main, sb_tail], "new_vias": []}]
    rm_b, strip_b = collapse_strict_redundant(ex_rows_b, pcb_b, {1}, keep_input_copper=True)
    assert rm_b == 0 and len(pcb_b.segments) == 2 and len(strip_b) == 0, f"Finding B failed: {rm_b}, {strip_b}"

    # Finding C: eliminate_redundant_layer_hops with copied writable entries reconciles write-list
    hp1 = _make_pad(1, 45.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="1")
    hp2 = _make_pad(1, 58.0, 50.0, 0.8, 0.8, layers=["B.Cu"], ref="U1", num="2")
    hb1 = Segment(start_x=45.0, start_y=50.0, end_x=50.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    hf = Segment(start_x=50.0, start_y=50.0, end_x=53.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    hb2 = Segment(start_x=53.0, start_y=50.0, end_x=58.0, end_y=50.0, width=0.2, layer="B.Cu", net_id=1)
    hv1 = Via(x=50.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    hv2 = Via(x=53.0, y=50.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_c = _make_board(segs=[hb1, hf, hb2], vias=[hv1, hv2], pads_by_net={1: [hp1, hp2]})
    res_c = [{"new_segments": [_cp.copy(hb1), _cp.copy(hf), _cp.copy(hb2)],
              "new_vias": [_cp.copy(hv1), _cp.copy(hv2)]}]
    hops_c, vias_c, _, _, _, _ = eliminate_redundant_layer_hops(res_c, pcb_c, {1}, clearance=0.15, config=cfg)
    assert hops_c == 1 and vias_c == 2, f"Finding C expected 1 hop: {hops_c}"
    assert len(res_c[0]["new_vias"]) == 0, f"Finding C: copied vias remained in write-list: {res_c[0]['new_vias']}"
    assert all(s.layer == "B.Cu" for s in res_c[0]["new_segments"]), "Finding C: copied F.Cu seg remained in write-list!"

    # Finding D: locked original placed LAST must NOT be deleted when dict write entry matches unlocked copy
    vd_unlocked = Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    vd_locked = Via(x=20.0, y=20.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1, locked=True)
    pcb_d = _make_board(vias=[vd_unlocked, vd_locked])
    wl_d = [{"x": 20.0, "y": 20.0, "size": 0.6, "drill": 0.3, "layers": ["F.Cu", "B.Cu"], "net_id": 1}]
    md = merge_close_same_net_vias(wl_d, [], pcb_d, hole_to_hole_clearance=0.25, verbose=False, clearance=0.15)
    assert md == 1 and len(pcb_d.vias) == 1 and pcb_d.vias[0] is vd_locked, "Finding D: deleted locked original via!"

    # Finding E1 & E2: via merge must NOT mutate untracked board segment or detach barrel-grazing lead
    ve_surv = Via(x=25.0, y=25.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    ve_new = Via(x=25.5, y=25.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    se_orig = Segment(start_x=25.5, start_y=25.0, end_x=28.0, end_y=25.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_e1 = _make_board(segs=[se_orig], vias=[ve_surv, ve_new])
    wl_e1 = [ve_new]
    me1 = merge_close_same_net_vias(wl_e1, [], pcb_e1, hole_to_hole_clearance=0.6, verbose=False, clearance=0.15)
    assert me1 == 0 and se_orig.start_x == 25.5, "Finding E1: mutated untracked board segment!"

    se_graze = Segment(start_x=25.5, start_y=25.2, end_x=28.0, end_y=25.2, width=0.2, layer="F.Cu", net_id=1)
    ve_new2 = Via(x=25.5, y=25.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb_e2 = _make_board(segs=[se_graze], vias=[ve_surv, ve_new2])
    wl_e2 = [ve_new2]
    me2 = merge_close_same_net_vias(wl_e2, [se_graze], pcb_e2, hole_to_hole_clearance=0.6, verbose=False, clearance=0.15)
    assert me2 == 0, "Finding E2: merged via detaching barrel-overlapping lead on 0-pad net!"

    # Finding F & P2 #15: target pad disconnect, kept branch overlap, and blind In1->B.Cu via
    pf_t = _make_pad(1, 50.0, 50.0, 1.0, 0.5, ref="U1", num="1")
    sf1 = Segment(start_x=49.37, start_y=49.70, end_x=51.07, end_y=49.12, width=0.2, layer="F.Cu", net_id=1)
    pcb_f1 = _make_board(segs=[sf1], pads_by_net={1: [pf_t]})
    rf1, af1 = beautify_pad_entry(pcb_f1, config=cfg, scope_net_ids={1})
    assert len(rf1) == 0 and len(af1) == 0, "Finding F1: disconnected target pad!"

    sf_ctrl = Segment(start_x=50.0, start_y=50.0, end_x=51.7, end_y=50.58, width=0.2, layer="F.Cu", net_id=1)
    sf_br = Segment(start_x=50.85, start_y=50.145, end_x=50.85, end_y=48.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_f2 = _make_board(segs=[sf_ctrl, sf_br], pads_by_net={1: [pf_t]})
    rf2, af2 = beautify_pad_entry(pcb_f2, config=cfg, scope_net_ids={1}, readonly_seg_ids={id(sf_br)})
    assert len(rf2) == 0 and len(af2) == 0, "Finding F2: detached kept branch overlapping body!"

    v_blind = Via(x=50.85, y=50.29, size=0.6, drill=0.3, layers=["In1.Cu", "B.Cu"], net_id=1, via_type="blind")
    pcb_p15 = _make_board(segs=[sf_ctrl], vias=[v_blind], pads_by_net={1: [pf_t]})
    pcb_p15.board_info.copper_layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    rp15, ap15 = beautify_pad_entry(pcb_p15, config=cfg, scope_net_ids={1})
    assert len(rp15) == 1 and len(ap15) == 2, "P2 #15: blind In1->B.Cu via vetoed F.Cu pad-entry repair!"

    # Finding G: Phase 1 must NOT detach protected branch attached near the MOVED endpoint (x, y)
    pg_t = _make_pad(1, 50.0, 50.0, 0.8, 0.8, ref="U1", num="1")
    pg_s = _make_pad(1, 52.0, 54.0, 0.8, 0.8, ref="U1", num="2")
    sg_main = Segment(start_x=52.0, start_y=54.0, end_x=50.3, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    sg_br = Segment(start_x=50.49, start_y=50.0, end_x=51.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_g = _make_board(segs=[sg_main, sg_br], pads_by_net={1: [pg_t, pg_s]})
    rg, ag = beautify_stub_repair(pcb_g, config=cfg, scope_net_ids={1}, phase1_only=True,
                                  strict_check=True, readonly_seg_ids={id(sg_br)})
    assert len(rg) == 0 and len(ag) == 0, "Finding G: detached protected branch near moved endpoint!"

    # Finding H: distant non-pour teardrop zone must NOT skip strict_check=True
    ph_t = _make_pad(1, 50.0, 50.0, 2.0, 1.0, ref="U1", num="1")
    ph_t.rect_rotation = 15.0
    ph_s = _make_pad(1, 52.6, 50.62, 0.8, 0.8, ref="U1", num="2")
    sh = Segment(start_x=52.6, start_y=50.62, end_x=50.6, end_y=50.15, width=0.2, layer="F.Cu", net_id=1)
    td_zone = Zone(net_id=1, net_name="SIG1", layer="F.Cu", polygon=[(10.0, 10.0), (11.0, 10.0), (11.0, 11.0)], teardrop=True)
    pcb_h = _make_board(segs=[sh], pads_by_net={1: [ph_t, ph_s]}, zones=[td_zone])
    rh, ah = beautify_stub_repair(pcb_h, config=cfg, scope_net_ids={1}, phase1_only=True, strict_check=True)
    after_h = [s for s in pcb_h.segments if id(s) not in {id(x) for x in rh}] + ah
    mh = StrictRemovalModel(1, after_h, [], [ph_t, ph_s], copper_layers=["F.Cu", "B.Cu"])
    assert not mh.valid or len(mh.greedy()[0]) == 0, "Finding H: teardrop bypassed strict_check!"

    # Finding I: Phase 2 must NOT bridge tips of two tracks already sharing a far-end joint
    si1 = Segment(start_x=40.0, start_y=50.0, end_x=50.0, end_y=50.0, width=0.08, layer="F.Cu", net_id=1)
    si2 = Segment(start_x=40.0, start_y=50.0, end_x=50.0, end_y=50.1, width=0.08, layer="F.Cu", net_id=1)
    pcb_i = _make_board(segs=[si1, si2], pads_by_net={1: []})
    _ri, ai = beautify_stub_repair(pcb_i, config=cfg, scope_net_ids={1}, gap=0.15)
    assert len(ai) == 0, f"Finding I: bridged two tips sharing far-end joint! added={ai}"

    # Finding J: Phase 3 must NOT delete padless horizontal bridge joining two protected crossing verticals
    sj_h = Segment(start_x=48.0, start_y=50.0, end_x=58.0, end_y=50.0, width=0.2, layer="F.Cu", net_id=1)
    sj_v1 = Segment(start_x=50.0, start_y=45.0, end_x=50.0, end_y=55.0, width=0.2, layer="F.Cu", net_id=1)
    sj_v2 = Segment(start_x=55.0, start_y=45.0, end_x=55.0, end_y=55.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_j = _make_board(segs=[sj_h, sj_v1, sj_v2], pads_by_net={1: []})
    rj, _ = beautify_stub_repair(pcb_j, config=cfg, scope_net_ids={1},
                                 readonly_seg_ids={id(sj_v1), id(sj_v2)})
    assert len(rj) == 0, f"Finding J: Phase 3 deleted conducting bridge! rem={rj}"

    # Finding K: jog terminal pad exemption (no 0.010 slack) & kept-track detachment
    pk_a = _make_pad(1, 10.0, 10.0, 0.2, 0.2, ref="U1", num="1")
    pk_b = _make_pad(1, 20.0, 10.0, 0.2, 0.2, ref="U1", num="2")
    pk_near = _make_pad(1, 10.205, 10.0, 0.2, 0.2, shape="circle", ref="U1", num="3")
    uk = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=16.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=16.0, end_x=20.0, end_y=16.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=20.0, start_y=16.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_k1 = _make_board(segs=uk, pads_by_net={1: [pk_a, pk_b, pk_near]})
    rk1, ak1 = beautify_jog_consolidation(pcb_k1, config=cfg, scope_net_ids={1})
    assert len(rk1) == 0 and len(ak1) == 0, "Finding K1: jog chord swept across pad 0.005mm outside cap!"

    sk_br = Segment(start_x=9.805, start_y=10.12, end_x=8.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_k2 = _make_board(segs=uk + [sk_br], pads_by_net={1: [pk_a, pk_b]})
    rk2, ak2 = beautify_jog_consolidation(pcb_k2, config=cfg, scope_net_ids={1}, readonly_seg_ids={id(sk_br)})
    assert len(rk2) == 0 and len(ak2) == 0, "Finding K2: jog chord detached protected branch near terminal!"

    # P2 #9 & #10: 0.00005 collinear overlap, 0.0004 crossing, and two opposite 0.021 legs
    c_p9 = [Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    o_p9a = [Segment(start_x=0.00005, start_y=0.0, end_x=-1.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    o_p9b = [Segment(start_x=0.0004, start_y=-0.0004, end_x=0.0004, end_y=1.0, width=0.2, layer="F.Cu", net_id=1)]
    assert not _same_net_segments_clean(c_p9, o_p9a, ((0.0, 0.0),)), "P2 #9a: accepted 0.00005 overlap!"
    assert not _same_net_segments_clean(c_p9, o_p9b, ((0.0, 0.0),)), "P2 #9b: accepted 0.0004 crossing!"
    c_p10 = [Segment(start_x=0.0, start_y=0.0, end_x=0.021, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    o_p10 = [Segment(start_x=0.0, start_y=0.0, end_x=-0.021, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    assert _same_net_segments_clean(c_p10, o_p10, ((0.0, 0.0),)), "P2 #10: rejected opposite 0.021 legs!"

    print("  PASS: Wave 2 Codex Pass-2 adversarial suite (Findings A-K, P2 #9/#10, P2 #15)")


if __name__ == "__main__":
    test_crossing_segment_distances()
    test_clearance_batch_compaction_parity()
    test_merge_close_same_net_vias_clearance_gate()
    test_microshift_preserves_side_attached_pad()
    test_layer_hop_local_pour_not_blanket_veto()
    test_beautify_jog_preserves_locked()
    test_beautify_stub_repair_offcenter_pad_and_via_survives_strict_collapse()
    test_beautify_pad_entry_walks_past_quantization_stub()
    test_beautify_channel_center()
    test_cleanup_pipeline_sig_no_diagonal_collision()
    test_best_of_rule_floor_relaxed_fail_closed()
    test_codex_regressions()
    test_wave2_cross_track_regressions()
    test_wave2_codex_adversarial_fixes()
    test_wave2_codex_pass2_fixes()
    print("ALL 15 Track 2 unit tests PASSED!")

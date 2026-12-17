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
    print("ALL 12 Track 2 unit tests PASSED!")

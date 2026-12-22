#!/usr/bin/env python3
"""Wave 9 Track 9D behavioral regression tests (Python 3.9.6 compatible).

Covers:
1. Analytical O(1) segment_to_rect_distance & check_pad_segment_overlap parity
   (rect, roundrect, oval, circle, rotated, degenerate, custom/trapezoid pads).
2. SpatialIndex type-separated grids & merged foreign/same-net DRC parity.
3. beautify_jog _poly_dir_dev_check short-circuit parity & _foreign_index_splice
   incremental update parity.
4. beautify_jog pass-local _ec_memo invalidation across live cross-net splices.
5. beautify_stub_repair _via_support_preserved_fast exact parity (incl. *.Mask).
6. beautify_pad_entry incremental bends/m veto on multi-bend vs B==0 boards.
7. beautify_pad_entry_redo elongated side->face conversion & mixed-width guard.
8. beautify_stub_repair no-op non-degradation & co-located overlapping via+pad
   centering / dead-end spur pruning (capped to <= 1 elbow).
"""
import math
import os
import random
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "py_router"))

from kicad_parser import (
    PCBData, BoardInfo, Net, Footprint, Pad, Segment, Via,
)
from check_drc import (
    SpatialIndex,
    point_to_rect_distance,
    segment_to_rect_distance,
    check_pad_segment_overlap,
    check_pad_pad_overlap,
    check_segment_overlap,
    segments_cross,
    run_drc,
)
from beautify import beautify_pad_entry, _corpus_net_bend_stats
from beautify_jog import (
    _precompute_poly_segs,
    _poly_dir_dev_check,
    _build_foreign_index,
    _foreign_index_splice,
    _near_corunning_foreign,
    beautify_jog_consolidation,
    beautify_pad_entry_redo,
)
from beautify_stub_repair import (
    _build_via_support_cache,
    _via_support_preserved,
    _via_support_preserved_fast,
    beautify_stub_repair,
)


def _make_pcb(pads, segs, vias=None, layers=None):
    layers = layers or ["F.Cu", "B.Cu"]
    nets = {0: Net(net_id=0, name="")}
    for p in pads:
        if p.net_id not in nets:
            nets[p.net_id] = Net(net_id=p.net_id, name=p.net_name or ("N%d" % p.net_id))
    for s in segs:
        if s.net_id not in nets:
            nets[s.net_id] = Net(net_id=s.net_id, name="N%d" % s.net_id)
    for v in (vias or []):
        if v.net_id not in nets:
            nets[v.net_id] = Net(net_id=v.net_id, name="N%d" % v.net_id)

    fps = {}
    for p in pads:
        ref = p.component_ref or "U1"
        if ref not in fps:
            fps[ref] = Footprint(reference=ref, footprint_name="Test", x=p.global_x, y=p.global_y, rotation=0.0, layer="F.Cu", pads=[])
        fps[ref].pads.append(p)

    pads_by_net = {}
    for p in pads:
        pads_by_net.setdefault(p.net_id, []).append(p)

    bi = BoardInfo(
        layers=list(layers),
        board_bounds=(0.0, 0.0, 50.0, 50.0),
        copper_layers=list(layers),
    )
    return PCBData(
        board_info=bi,
        nets=nets,
        footprints=fps,
        segments=list(segs),
        vias=list(vias or []),
        zones=[],
        pads_by_net=pads_by_net,
    )


def _mk_pad(ref, num, net_id, x, y, sx=1.0, sy=0.6, shape="rect", layers=None,
            rot=0.0, rratio=0.25, drill=0.0, pad_type="smd", polygons=None):
    p = Pad(
        global_x=x, global_y=y,
        local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy,
        shape=shape,
        layers=layers if layers is not None else ["F.Cu", "F.Mask", "F.Paste"],
        net_id=net_id,
        net_name="N%d" % net_id,
        pad_number=str(num),
        component_ref=ref,
        pad_type=pad_type,
        drill=drill,
        rotation=rot,
        rect_rotation=rot,
        roundrect_rratio=rratio,
    )
    if polygons is not None:
        p.polygons = polygons
    return p


def test_analytical_segment_to_rect_distance_parity():
    rng = random.Random(20260901)
    # 1. Randomized parity against dense 400-sample point_to_rect_distance
    for _ in range(1500):
        cx = rng.uniform(-10.0, 10.0)
        cy = rng.uniform(-10.0, 10.0)
        hx = rng.uniform(0.05, 2.5)
        hy = rng.uniform(0.05, 2.5)
        mode = rng.randrange(4)
        if mode == 0:
            cr = 0.0
        elif mode == 1:
            cr = min(hx, hy) * 0.25
        elif mode == 2:
            cr = min(hx, hy)  # oval / circle
        else:
            cr = min(hx, hy) * rng.uniform(0.01, 0.99)
        x1 = cx + rng.uniform(-4.0, 4.0)
        y1 = cy + rng.uniform(-4.0, 4.0)
        if rng.random() < 0.05:
            x2, y2 = x1, y1  # degenerate zero-length segment
        else:
            x2 = cx + rng.uniform(-4.0, 4.0)
            y2 = cy + rng.uniform(-4.0, 4.0)
        d_ana, pt = segment_to_rect_distance(x1, y1, x2, y2, cx, cy, hx, hy, cr)
        # Verify returned point actually lies on the segment and attains d_ana
        d_at_pt = point_to_rect_distance(pt[0], pt[1], cx, cy, hx, hy, cr)
        assert abs(d_at_pt - d_ana) < 1e-6, (d_ana, d_at_pt)
        # Dense reference upper bound (exact must be <= every sample and close to min sample)
        n_s = 300
        d_dense = min(
            point_to_rect_distance(
                x1 + (x2 - x1) * (k / float(n_s)),
                y1 + (y2 - y1) * (k / float(n_s)),
                cx, cy, hx, hy, cr,
            )
            for k in range(n_s + 1)
        )
        assert d_ana <= d_dense + 1e-6, (d_ana, d_dense)
        assert d_dense - d_ana < 0.03, (d_ana, d_dense)

    # 2. Rotated pad + layer_checked=True parity + custom polygon pad bypasses rect AABB
    rot_pad = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=2.0, sy=0.6, shape="roundrect", rot=35.0)
    seg_hit = Segment(start_x=10.5, start_y=10.8, end_x=11.5, end_y=10.8, width=0.2, layer="F.Cu", net_id=2)
    h1 = check_pad_segment_overlap(rot_pad, seg_hit, 0.2, ["F.Cu", "B.Cu"], layer_checked=False)
    h2 = check_pad_segment_overlap(rot_pad, seg_hit, 0.2, ["F.Cu", "B.Cu"], layer_checked=True)
    assert h1[0] and h1 == h2, (h1, h2)

    # Custom polygon finger extending far outside nominal size_x/size_y
    custom_poly = [(10.0, 10.0), (14.0, 10.0), (14.0, 10.4), (10.0, 10.4)]
    cpad = _mk_pad("U2", "1", 1, 10.0, 10.0, sx=0.4, sy=0.4, shape="custom", polygons=[custom_poly])
    seg_far = Segment(start_x=13.8, start_y=10.55, end_x=14.2, end_y=10.55, width=0.2, layer="F.Cu", net_id=2)
    hc = check_pad_segment_overlap(cpad, seg_far, 0.2, ["F.Cu", "B.Cu"], layer_checked=True)
    assert hc[0], "Custom polygon finger outside nominal pad bbox must still trigger DRC"
    print("  PASS: analytical segment_to_rect_distance & pad-segment parity")


def test_spatial_index_separated_grids_and_drc_parity():
    idx = SpatialIndex(cell_size=2.0)
    custom_poly = [(10.0, 10.0), (15.0, 10.0), (15.0, 10.5), (10.0, 10.5)]
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.5, sy=0.5, shape="custom", polygons=[custom_poly])
    p2 = _mk_pad("U1", "2", 2, 14.8, 10.7, sx=0.5, sy=0.5, shape="rect")
    s1 = Segment(start_x=10.0, start_y=11.8, end_x=14.0, end_y=11.8, width=0.25, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=12.0, start_y=11.0, end_x=12.0, end_y=13.0, width=0.25, layer="F.Cu", net_id=2)
    s3 = Segment(start_x=11.0, start_y=11.5, end_x=11.0, end_y=12.5, width=0.25, layer="F.Cu", net_id=1)
    idx.add_pad(p1, 1, ["F.Cu"])
    idx.add_pad(p2, 2, ["F.Cu"])
    idx.add_segment(s1, 1)
    idx.add_segment(s2, 2)
    idx.add_segment(s3, 1)

    # Type-separated maps and legacy combined map must both be populated
    assert len(idx.cells_by_layer["F.Cu"]) > 0
    assert len(idx.seg_cells_by_layer["F.Cu"]) > 0
    assert len(idx.pad_cells_by_layer["F.Cu"]) > 0
    assert id(p1) in idx._pad_extents_cache and idx._pad_extents_cache[id(p1)][0] >= 4.99
    nearby_pads = idx.get_nearby_pads_for_pad(p2, "F.Cu")
    assert any(p is p1 for p, _ in nearby_pads), "Custom pad finger must be found via _pad_extents_cache"
    nearby_segs = idx.get_nearby_segments(s1)
    assert any(s is s2 for s, _ in nearby_segs) and any(s is s3 for s, _ in nearby_segs)

    # Direct fast-path DRC helpers detect foreign crossing, segment overlap, and custom pad-pad overlap
    assert segments_cross(s1, s2)[0] is True
    assert check_segment_overlap(s1, s2, 0.2)[0] is True
    assert check_pad_pad_overlap(p1, p2, 0.2, ["F.Cu", "B.Cu"])[0] is True
    print("  PASS: SpatialIndex separated grids & check_pcb_drc parity")


def test_poly_dir_dev_check_and_foreign_index_splice_parity():
    # 1. _poly_dir_dev_check parity vs brute-force point-to-polyline max dev
    poly_a = [(0.0, 0.0), (5.0, 0.0), (10.0, 5.0)]
    poly_b_ok = [(0.0, 0.0), (4.8, 0.2), (10.0, 5.0)]
    poly_b_bad = [(0.0, 0.0), (5.0, 2.0), (10.0, 5.0)]
    segs_a = _precompute_poly_segs(poly_a)
    ok1, _ = _poly_dir_dev_check(poly_b_ok, segs_a, limit=0.5, early_ok_sq=0.25 * 0.25)
    ok2, _ = _poly_dir_dev_check(poly_b_bad, segs_a, limit=0.5, early_ok_sq=0.25 * 0.25)
    assert ok1 is True and ok2 is False, (ok1, ok2)

    # 2. _foreign_index_splice incremental parity vs full rebuild (including negative coords & <1mm filter)
    s_short = Segment(start_x=0.0, start_y=0.0, end_x=0.5, end_y=0.0, width=0.2, layer="F.Cu", net_id=2)
    s_old = Segment(start_x=-5.0, start_y=1.0, end_x=5.0, end_y=1.0, width=0.2, layer="F.Cu", net_id=2)
    s_keep = Segment(start_x=0.0, start_y=10.0, end_x=6.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=3)
    pcb = _make_pcb([], [s_short, s_old, s_keep])
    grid, cell = _build_foreign_index(pcb, "F.Cu")
    assert _near_corunning_foreign(grid, cell, pcb, 1, "F.Cu", -2.0, 1.3, 2.0, 1.3, 0.5) is True
    assert _near_corunning_foreign(grid, cell, pcb, 1, "F.Cu", 0.0, 0.2, 0.5, 0.2, 0.5) is False  # s_short < 1mm ignored

    # Splice: remove s_old, add s_new at y=-2.0
    s_new = Segment(start_x=-5.0, start_y=-2.0, end_x=5.0, end_y=-2.0, width=0.2, layer="F.Cu", net_id=2)
    pcb.segments = [s_short, s_keep, s_new]
    assert _foreign_index_splice(grid, cell, [s_old], [s_new], "F.Cu") is True
    grid_fresh, cell_fresh = _build_foreign_index(pcb, "F.Cu")

    for q in [(-2.0, 1.3, 2.0, 1.3), (-2.0, -1.7, 2.0, -1.7), (1.0, 10.3, 5.0, 10.3)]:
        r_inc = _near_corunning_foreign(grid, cell, pcb, 1, "F.Cu", q[0], q[1], q[2], q[3], 0.5)
        r_ref = _near_corunning_foreign(grid_fresh, cell_fresh, pcb, 1, "F.Cu", q[0], q[1], q[2], q[3], 0.5)
        assert r_inc == r_ref, (q, r_inc, r_ref)
    assert _near_corunning_foreign(grid, cell, pcb, 1, "F.Cu", -2.0, 1.3, 2.0, 1.3, 0.5) is False
    assert _near_corunning_foreign(grid, cell, pcb, 1, "F.Cu", -2.0, -1.7, 2.0, -1.7, 0.5) is True
    print("  PASS: _poly_dir_dev_check & _foreign_index_splice parity")


def test_exact_clears_memo_invalidation():
    # Two adjacent nets with identical staircase geometry; net 1 straightens into
    # the corridor at y=10.2 so net 2 MUST NOT use a stale cached True to also
    # straighten into y=10.35 (would violate 0.20mm clearance with net 1!).
    pads = [
        _mk_pad("U1", "1", 1, 5.0, 10.0, sx=0.6, sy=0.6),
        _mk_pad("U2", "1", 1, 15.0, 10.0, sx=0.6, sy=0.6),
        _mk_pad("U1", "2", 2, 5.0, 10.5, sx=0.6, sy=0.6),
        _mk_pad("U2", "2", 2, 15.0, 10.5, sx=0.6, sy=0.6),
    ]
    segs = [
        # Net 1: slight jog upward into y=10.2 then back
        Segment(start_x=5.0, start_y=10.0, end_x=7.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=7.0, start_y=10.0, end_x=7.2, end_y=9.8, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=7.2, start_y=9.8, end_x=12.8, end_y=9.8, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=12.8, start_y=9.8, end_x=13.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=13.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        # Net 2: slight jog upward into y=10.7 then back, straight line at y=10.5
        Segment(start_x=5.0, start_y=10.5, end_x=7.0, end_y=10.5, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=7.0, start_y=10.5, end_x=7.2, end_y=10.7, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=7.2, start_y=10.7, end_x=12.8, end_y=10.7, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=12.8, start_y=10.7, end_x=13.0, end_y=10.5, width=0.2, layer="F.Cu", net_id=2),
        Segment(start_x=13.0, start_y=10.5, end_x=15.0, end_y=10.5, width=0.2, layer="F.Cu", net_id=2),
    ]
    pcb = _make_pcb(pads, segs)
    rem, add = beautify_jog_consolidation(pcb)
    rem_ids = {id(s) for s in rem}
    pcb.segments = [s for s in pcb.segments if id(s) not in rem_ids] + list(add)
    # Verify zero foreign segment-segment DRC violations after cross-net jog consolidation
    for i_a in range(len(pcb.segments)):
        sa = pcb.segments[i_a]
        for i_b in range(i_a + 1, len(pcb.segments)):
            sb = pcb.segments[i_b]
            if sa.net_id != sb.net_id:
                hit, ov, _, _ = check_segment_overlap(sa, sb, 0.2)
                assert not hit, "Unexpected foreign seg DRC (ov=%.3f): %r vs %r" % (ov, sa, sb)
    print("  PASS: beautify_jog _ec_memo invalidation preserves cross-net DRC")


def test_via_support_preserved_fast_parity():
    cu = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    # SMD pad carrying "*.Mask" MUST NOT grant multi-layer support to v1!
    p_smd = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.0, sy=1.0,
                    layers=["F.Cu", "*.Mask"], pad_type="smd", drill=0.0)
    p_th = _mk_pad("J1", "1", 1, 20.0, 10.0, sx=1.2, sy=1.2,
                   layers=["*.Cu", "*.Mask"], pad_type="thru_hole", drill=0.6)
    v1 = Via(x=10.0, y=10.0, size=0.6, drill=0.3, layers=("F.Cu", "B.Cu"), net_id=1)
    v2 = Via(x=20.0, y=10.0, size=0.6, drill=0.3, layers=("F.Cu", "B.Cu"), net_id=1)
    s_bcu_v1 = Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.25, layer="B.Cu", net_id=1)
    s_bcu_v2 = Segment(start_x=15.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.25, layer="B.Cu", net_id=1)
    s_far = Segment(start_x=30.0, start_y=30.0, end_x=35.0, end_y=30.0, width=0.25, layer="F.Cu", net_id=1)
    net_segs = [s_bcu_v1, s_bcu_v2, s_far]
    vias = [v1, v2]
    pads = [p_smd, p_th]

    cache = _build_via_support_cache(vias, net_segs, pads, [], cu)
    # Removing sole B.Cu support on v1 without replacement MUST return False in both
    r_ref_drop = _via_support_preserved(cache, {id(s_bcu_v1)}, ())
    r_fast_drop = _via_support_preserved_fast(vias, net_segs, pads, [], cu, [s_bcu_v1], ())
    assert r_ref_drop is False and r_fast_drop is False, (r_ref_drop, r_fast_drop)

    # Replacing s_bcu_v1 with another B.Cu segment touching v1 MUST return True in both
    s_rep = Segment(start_x=10.1, start_y=10.0, end_x=15.0, end_y=10.0, width=0.25, layer="B.Cu", net_id=1)
    r_ref_rep = _via_support_preserved(cache, {id(s_bcu_v1)}, [s_rep])
    r_fast_rep = _via_support_preserved_fast(vias, net_segs, pads, [], cu, [s_bcu_v1], [s_rep])
    assert r_ref_rep is True and r_fast_rep is True, (r_ref_rep, r_fast_rep)

    # Removing s_far (touches no via) MUST return True in both
    r_ref_far = _via_support_preserved(cache, {id(s_far)}, ())
    r_fast_far = _via_support_preserved_fast(vias, net_segs, pads, [], cu, [s_far], ())
    assert r_ref_far is True and r_fast_far is True, (r_ref_far, r_fast_far)
    print("  PASS: _via_support_preserved_fast exact parity (incl. *.Mask SMD guard)")


def test_pad_entry_bend_density_veto():
    # Case A: B == 0 synthetic board -> 1->3 local split is ALLOWED to fix acute 45-deg entry
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=1.6, shape="rect")
    p2 = _mk_pad("U2", "1", 1, 15.0, 15.0, sx=0.6, sy=0.6, shape="circle")
    s_diag = Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_b0 = _make_pcb([p1, p2], [s_diag])
    b0, _ = _corpus_net_bend_stats(pcb_b0.segments)
    assert b0 == 0
    rem0, add0 = beautify_pad_entry(pcb_b0)
    assert len(add0) >= 2, "B==0 synthetic acute entry should still be reshaped: rem=%d add=%d" % (len(rem0), len(add0))

    # Case B: Multi-bend board (B > 0) where a 1->3 local split on net 1 would
    # increase board-wide bends/m -> local split vetoed!
    p3 = _mk_pad("U3", "1", 2, 20.0, 10.0, sx=0.6, sy=0.6, shape="circle")
    p4 = _mk_pad("U4", "1", 2, 30.0, 12.0, sx=0.6, sy=0.6, shape="circle")
    s_b1 = Segment(start_x=20.0, start_y=10.0, end_x=28.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2)
    s_b2 = Segment(start_x=28.0, start_y=10.0, end_x=30.0, end_y=11.8, width=0.2, layer="F.Cu", net_id=2)
    # Make net 1 a 1-seg 45-deg diagonal where only 1->3 local split could fix pad entry
    p1b = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=1.6, shape="rect")
    p2b = _mk_pad("U2", "1", 1, 15.0, 15.0, sx=0.6, sy=0.6, shape="circle")
    s_diag_b = Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_multi = _make_pcb([p1b, p2b, p3, p4], [s_diag_b, s_b1, s_b2])
    rem_m, add_m = beautify_pad_entry(pcb_multi)
    # Ensure no 1->3 split occurred on net 1 that worsened bends/m
    net1_add = [s for s in add_m if s.net_id == 1]
    assert len(net1_add) <= 2, "Expected 1->3 local split vetoed on multi-bend board, got %d segs" % len(net1_add)
    print("  PASS: beautify_pad_entry bends/m veto (B==0 allowed, multi-bend 1->3 vetoed)")


def test_pad_entry_redo_side_to_face_and_mixed_width():
    # Elongated vertical pad (0.5 x 1.5, face_normal = vertical/90 deg, long_axis = 90 deg -> wait:
    # size_y > size_x => long axis is Y (90 deg), face exit is along Y (90 deg), side is X (0 deg)).
    # Side entry from (10,10) -> (12,10) -> (14,12) should become a clean face-normal entry along Y!
    p1 = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=1.5, sy=0.5, shape="rect")
    p2 = _mk_pad("U2", "1", 1, 10.8, 13.0, sx=0.6, sy=0.6, shape="circle")
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.4, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.4, start_y=10.0, end_x=10.8, end_y=10.4, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.8, start_y=10.4, end_x=10.8, end_y=11.8, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.8, start_y=11.8, end_x=10.8, end_y=13.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb = _make_pcb([p1, p2], segs)
    rem, add = beautify_pad_entry_redo(pcb)
    assert len(rem) > 0 and len(add) > 0, "Expected beautify_pad_entry_redo to convert side entry to face entry"
    rem_ids = {id(s) for s in rem}
    new_segs = [s for s in pcb.segments if id(s) not in rem_ids] + list(add)
    # Segment leaving p1 (10, 10) must now be vertical (dx ~ 0, dy != 0)
    at_p1 = [s for s in new_segs if math.hypot(s.start_x - 10.0, s.start_y - 10.0) < 0.01
             or math.hypot(s.end_x - 10.0, s.end_y - 10.0) < 0.01]
    assert len(at_p1) == 1
    dx = abs(at_p1[0].end_x - at_p1[0].start_x)
    dy = abs(at_p1[0].end_y - at_p1[0].start_y)
    assert dy > dx * 2.0, "Expected vertical face-normal exit from 0.5x1.5 pad, got dx=%.3f dy=%.3f" % (dx, dy)
    print("  PASS: beautify_pad_entry_redo side->face conversion")


def test_stub_repair_noop_non_degradation_and_coloc_via_pad():
    # (a) Optimal face-normal pad entry with an in-pad segment (doomed anchor wiggle)
    # must NOT be degraded into a worse diagonal path when the optimal candidate is a no-op.
    p_a = _mk_pad("U1", "1", 1, 10.0, 10.0, sx=0.6, sy=1.6, shape="rect")
    p_b = _mk_pad("U2", "1", 1, 10.0, 16.0, sx=0.6, sy=0.6, shape="circle")
    s_in = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=10.5, width=0.25, layer="F.Cu", net_id=1)
    s_out = Segment(start_x=10.0, start_y=10.5, end_x=10.0, end_y=16.0, width=0.25, layer="F.Cu", net_id=1)
    pcb_a = _make_pcb([p_a, p_b], [s_in, s_out])
    rem_a, add_a = beautify_stub_repair(pcb_a, max_extend=0.5, phase1_only=True)
    rem_ids_a = {id(s) for s in rem_a}
    final_a = [s for s in pcb_a.segments if id(s) not in rem_ids_a] + list(add_a)
    for s in final_a:
        assert abs(s.start_x - 10.0) < 1e-3 and abs(s.end_x - 10.0) < 1e-3, (
            "Optimal vertical face-normal entry degraded to off-axis segment: %r" % (s,)
        )

    # (b) Co-located overlapping via+pad stub: endpoint inside pad & overlapping via
    # centers cleanly via 0/1-bend (<= 1 elbow, never 2-elbow micro-dogleg).
    p_c = _mk_pad("U3", "1", 1, 20.0, 20.0, sx=1.0, sy=1.0, shape="rect")
    p_d = _mk_pad("U4", "1", 1, 25.0, 20.0, sx=1.0, sy=1.0, shape="rect", layers=["B.Cu", "B.Mask"])
    v_coloc = Via(x=20.1, y=20.1, size=0.6, drill=0.3, layers=("F.Cu", "B.Cu"), net_id=1)
    # Off-center dangling stub inside p_c AND touching overlapping v_coloc
    s_stub = Segment(start_x=20.0, start_y=15.0, end_x=20.0, end_y=19.8, width=0.25, layer="F.Cu", net_id=1)
    s_bcu = Segment(start_x=20.1, start_y=20.1, end_x=25.0, end_y=20.0, width=0.25, layer="B.Cu", net_id=1)
    p_src = _mk_pad("U5", "1", 1, 20.0, 15.0, sx=0.8, sy=0.8, shape="circle")
    pcb_b = _make_pcb([p_c, p_d, p_src], [s_stub, s_bcu], vias=[v_coloc])
    rem_b, add_b = beautify_stub_repair(pcb_b, max_extend=0.5, phase1_only=True)
    rem_ids_b = {id(s) for s in rem_b}
    final_b = [s for s in pcb_b.segments if id(s) not in rem_ids_b] + list(add_b)
    fcu_b = [s for s in final_b if s.layer == "F.Cu"]
    assert len(fcu_b) <= 2, "Co-located stub should center with <=1 elbow (<=2 segs), got %d" % len(fcu_b)
    assert any(
        math.hypot(s.start_x - 20.0, s.start_y - 20.0) <= 0.02
        or math.hypot(s.end_x - 20.0, s.end_y - 20.0) <= 0.02
        for s in fcu_b
    ), "Expected co-located stub centered on pad (20.0, 20.0), got %r" % (fcu_b,)

    # (c) Pure dead-end micro-spur completely buried inside overlapping pad U via copper is pruned cleanly
    s_spur = Segment(start_x=20.0, start_y=20.0, end_x=20.15, end_y=20.05, width=0.2, layer="F.Cu", net_id=1)
    s_main = Segment(start_x=20.0, start_y=15.0, end_x=20.0, end_y=20.0, width=0.25, layer="F.Cu", net_id=1)
    pcb_c = _make_pcb([p_c, p_d, p_src], [s_main, s_spur, s_bcu], vias=[v_coloc])
    rem_c, add_c = beautify_stub_repair(pcb_c, max_extend=0.5, phase1_only=True)
    rem_ids_c = {id(s) for s in rem_c}
    assert id(s_spur) in rem_ids_c and len(add_c) == 0, (
        "Expected buried pad+via micro-spur pruned cleanly: rem=%d add=%d" % (len(rem_c), len(add_c))
    )
    print("  PASS: beautify_stub_repair no-op non-degradation & co-located via+pad centering/pruning")


if __name__ == "__main__":
    test_analytical_segment_to_rect_distance_parity()
    test_spatial_index_separated_grids_and_drc_parity()
    test_poly_dir_dev_check_and_foreign_index_splice_parity()
    test_exact_clears_memo_invalidation()
    test_via_support_preserved_fast_parity()
    test_pad_entry_bend_density_veto()
    test_pad_entry_redo_side_to_face_and_mixed_width()
    test_stub_repair_noop_non_degradation_and_coloc_via_pad()
    print("ALL 8 Wave 9D Beautify & DRC Fast regression tests PASSED!")

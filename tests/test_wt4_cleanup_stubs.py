#!/usr/bin/env python3
"""Wave 4D unit & regression tests for Track 4D (cleanup, stub killer, cycle
eliminator, soft-joint descent, incremental spatial cache, Track 4A/4B hooks,
and quality/geometry.py 90-deg double-rotation fix)."""
import math
import os
import sys
import types
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "py_tools"))
sys.path.insert(0, os.path.join(ROOT, "quality"))

import clearance_ledger
from kicad_parser import PCBData, BoardInfo, Net, Pad, Segment, Via, _resolve_pad_rect
from beautify_stub_repair import beautify_stub_repair, beautify_t_junction_split
from pcb_modification import (
    close_soft_joints,
    prune_redundant_cycles,
    smooth_octolinear_chains,
    StrictRemovalModel,
    _soft_joint_pairs,
)
from clearance_batch import (
    IncrementalForeignSegCache,
    SpatialClearanceAdapter,
    _seg_foreign_seg_dist_batch,
)
from cleanup_pipeline import run_post_route_cleanup
from check_cycles import net_cyclomatic
from single_ended_routing import _seg_foreign_seg_dist
import geometry as G
import score as QScore
import numpy as np


def _make_board(segments, vias=None, pads_by_net=None, layers=None):
    layers = layers or ["F.Cu", "B.Cu"]
    nets = {0: Net(net_id=0, name="")}
    all_nids = {s.net_id for s in segments} | {v.net_id for v in (vias or [])} | set((pads_by_net or {}).keys())
    for nid in sorted(all_nids):
        if nid:
            nets[nid] = Net(net_id=nid, name=f"NET_{nid}")
    bi = BoardInfo(layers={i: nm for i, nm in enumerate(layers)}, board_bounds=(0.0, 0.0, 200.0, 200.0), copper_layers=layers)
    return PCBData(
        footprints={},
        nets=nets,
        segments=list(segments),
        vias=list(vias or []),
        zones=[],
        pads_by_net={k: list(v) for k, v in (pads_by_net or {}).items()},
        board_info=bi,
    )


_PAD_SEQ = [0]


def _make_pad(nid, x, y, sx, sy, rot=0.0, shape="roundrect", layers=None, drill=0.0,
              local_clearance=0.0, pad_type="smd"):
    _PAD_SEQ[0] += 1
    rsx, rsy, rrot = _resolve_pad_rect(sx, sy, rot)
    p = Pad(
        component_ref=f"U{_PAD_SEQ[0]}",
        pad_number="1",
        local_x=0.0, local_y=0.0,
        global_x=x, global_y=y,
        size_x=rsx, size_y=rsy,
        rotation=rot, rect_rotation=rrot,
        shape=shape,
        layers=list(layers or ["F.Cu"]),
        net_id=nid,
        net_name=f"NET_{nid}" if nid else "",
        drill=drill,
        pad_type=pad_type,
        local_clearance=local_clearance,
    )
    return p


def _cfg(clearance=0.15, net_clearances=None, track_width=0.25):
    return SimpleNamespace(
        clearance=clearance,
        board_edge_clearance=0.2,
        hole_clearance=0.1,
        hole_to_hole_clearance=0.2,
        net_clearances=net_clearances or {},
        track_width=track_width,
        min_track_width=0.0889,
        grid_step=0.1,
    )


def test_geometry_90deg_double_rotation_fix():
    """90/270-deg pads already have swapped size_x/size_y and rect_rotation=0.
    pad_entry_angle_deg must NOT rotate them a second time."""
    # Pad originally 2.4(X) x 1.0(Y), rotated 90 deg -> board size_x=1.0, size_y=2.4, rect_rotation=0.0
    p90 = _make_pad(1, 10.0, 10.0, 2.4, 1.0, rot=90.0)
    assert abs(p90.size_x - 1.0) < 1e-6 and abs(p90.size_y - 2.4) < 1e-6
    assert abs(p90.rect_rotation) < 1e-6
    # Long axis is vertical (90 deg), face normal is horizontal (0 deg)
    d_head_on = G.pad_entry_angle_deg(p90, 0.0)
    d_side = G.pad_entry_angle_deg(p90, 90.0)
    assert d_head_on is not None and abs(d_head_on) < 1e-6, f"expected 0 deg, got {d_head_on}"
    assert d_side is not None and abs(d_side - 90.0) < 1e-6, f"expected 90 deg, got {d_side}"
    assert G.classify_pad_entry(d_head_on) == "good"
    assert G.classify_pad_entry(d_side) == "side"

    # 270 deg identical to 90 deg
    p270 = _make_pad(1, 10.0, 10.0, 2.4, 1.0, rot=270.0)
    assert abs(G.pad_entry_angle_deg(p270, 0.0)) < 1e-6
    assert abs(G.pad_entry_angle_deg(p270, 90.0) - 90.0) < 1e-6

    # 0 deg pad: size_x=2.4, size_y=1.0 -> face normal is 90 deg
    p0 = _make_pad(1, 10.0, 10.0, 2.4, 1.0, rot=0.0)
    assert abs(G.pad_entry_angle_deg(p0, 90.0)) < 1e-6
    assert abs(G.pad_entry_angle_deg(p0, 0.0) - 90.0) < 1e-6

    # 45 deg diagonal pad: residual rect_rotation = -45 deg
    p45 = _make_pad(1, 10.0, 10.0, 2.4, 1.0, rot=45.0)
    assert abs(p45.rect_rotation - (-45.0)) < 1e-6
    # Long axis at -45 (135 deg), face normal at 45 deg
    assert abs(G.pad_entry_angle_deg(p45, 45.0)) < 1e-6

    # Mock pad without rect_rotation still uses rotation cleanly
    mock_pad = SimpleNamespace(size_x=2.4, size_y=1.0, rotation=0.0, shape="roundrect")
    assert abs(G.pad_entry_angle_deg(mock_pad, 90.0)) < 1e-6
    print("  PASS: quality/geometry.py 90/270/0/45 deg pad_entry_angle_deg fix")


def test_t_junction_host_splitting_and_protection():
    """Exact + multi-T + ray-extended T-junction host splitting, respecting
    keep_input_copper / readonly_seg_ids and foreign clearance."""
    clearance_ledger.reset()
    # Host from (10,10) -> (20,10); two branches landing at (13,10) and (17,10)
    h = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1)
    b1 = Segment(start_x=13.0, start_y=10.0, end_x=13.0, end_y=14.0, width=0.25, layer="F.Cu", net_id=1)
    b2 = Segment(start_x=17.0, start_y=10.0, end_x=17.0, end_y=6.0, width=0.25, layer="F.Cu", net_id=1)
    pads = {
        1: [
            _make_pad(1, 10.0, 10.0, 0.6, 0.6),
            _make_pad(1, 20.0, 10.0, 0.6, 0.6),
            _make_pad(1, 13.0, 14.0, 0.6, 0.6),
            _make_pad(1, 17.0, 6.0, 0.6, 0.6),
        ]
    }
    pcb = _make_board([h, b1, b2], pads_by_net=pads)
    assert QScore.metric_stubs(pcb)["value"] == 2

    # Readonly host must NOT be split
    rem_ro, add_ro = beautify_t_junction_split(pcb, config=_cfg(0.15), readonly_seg_ids={id(h)})
    assert not rem_ro and not add_ro, "readonly host must not be split"

    # Writable host splits cleanly into 3 pieces (even if b1 is readonly!)
    rem, add = beautify_t_junction_split(pcb, config=_cfg(0.15), readonly_seg_ids={id(b1)}, strict_check=True)
    assert len(rem) == 1 and rem[0] is h
    assert len(add) == 3
    pcb.segments = [s for s in pcb.segments if id(s) not in {id(x) for x in rem}] + add
    assert QScore.metric_stubs(pcb)["value"] == 0, f"expected 0 stubs, got {QScore.metric_stubs(pcb)['value']}"

    # Near-interior cap-overlapping branch (stops 0.15mm short of host centerline)
    h2 = Segment(start_x=10.0, start_y=20.0, end_x=20.0, end_y=20.0, width=0.3, layer="F.Cu", net_id=1)
    b3 = Segment(start_x=15.0, start_y=20.15, end_x=15.0, end_y=24.0, width=0.3, layer="F.Cu", net_id=1)
    pads2 = {
        1: [
            _make_pad(1, 10.0, 20.0, 0.6, 0.6),
            _make_pad(1, 20.0, 20.0, 0.6, 0.6),
            _make_pad(1, 15.0, 24.0, 0.6, 0.6),
        ]
    }
    pcb2 = _make_board([h2, b3], pads_by_net=pads2)
    rem2, add2 = beautify_t_junction_split(pcb2, config=_cfg(0.15), strict_check=True)
    assert len(rem2) == 2 and len(add2) == 3
    pcb2.segments = [s for s in pcb2.segments if id(s) not in {id(x) for x in rem2}] + add2
    assert QScore.metric_stubs(pcb2)["value"] == 0
    print("  PASS: beautify_t_junction_split multi-T, readonly protection & ray extension")


def test_phase1_midpoint_dogleg_standoff_and_descent():
    """Phase 1 centers pad-to-pad off-center spans via 2-elbow midpoint dogleg,
    diagonal approaches via cardinal standoff exits, and descended clearance."""
    # Case A: Pad-to-pad span where BOTH ends are slightly off-center (like tigard U5-RN3)
    p1 = _make_pad(1, 10.0, 10.0, 1.48, 0.40)
    p2 = _make_pad(1, 12.0, 10.2, 0.50, 0.40)
    s = Segment(start_x=10.05, start_y=10.03, end_x=11.90, end_y=10.03, width=0.25, layer="F.Cu", net_id=1)
    pcb = _make_board([s], pads_by_net={1: [p1, p2]})
    assert QScore.metric_stubs(pcb)["value"] == 2
    clearance_ledger.reset()
    rem, add = beautify_stub_repair(pcb, config=_cfg(0.15), phase1_only=True, strict_check=True)
    assert rem and add, "expected dual-off-center / midpoint dogleg repair"
    pcb.segments = [x for x in pcb.segments if id(x) not in {id(r) for r in rem}] + add
    assert QScore.metric_stubs(pcb)["value"] == 0, f"expected 0 stubs, got {QScore.metric_stubs(pcb)}"
    # Verify survives StrictRemovalModel
    sm = StrictRemovalModel(1, pcb.segments, [], [p1, p2], copper_layers=["F.Cu", "B.Cu"])
    assert sm.valid and len(sm.greedy()[0]) == 0

    # Case B: Diagonal approach into large rect pad (cardinal standoff exit)
    p3 = _make_pad(1, 20.0, 20.0, 1.0, 1.0)
    p4 = _make_pad(1, 21.85, 22.40, 1.0, 1.40)
    sd = Segment(start_x=20.0, start_y=20.0, end_x=21.80, end_y=21.80, width=0.2, layer="F.Cu", net_id=1)
    pcb_d = _make_board([sd], pads_by_net={1: [p3, p4]})
    assert QScore.metric_stubs(pcb_d)["value"] == 1
    rem_d, add_d = beautify_stub_repair(pcb_d, config=_cfg(0.15), phase1_only=True, strict_check=True)
    assert rem_d and add_d, "expected cardinal standoff repair for diagonal pad approach"
    pcb_d.segments = [x for x in pcb_d.segments if id(x) not in {id(r) for r in rem_d}] + add_d
    assert QScore.metric_stubs(pcb_d)["value"] == 0

    # Case C: Descended clearance unlocks repair when nominal 0.25 fails but ledger=0.10 passes
    p5 = _make_pad(1, 30.0, 30.0, 0.8, 0.8)
    p6 = _make_pad(1, 33.0, 30.0, 0.8, 0.8)
    fpad = _make_pad(2, 31.5, 30.52, 0.4, 0.4)  # edge gap to y=30 track (w=0.25) = 0.52 - 0.2 - 0.125 = 0.195mm
    s_desc = Segment(start_x=30.0, start_y=30.0, end_x=32.85, end_y=30.0, width=0.25, layer="F.Cu", net_id=1)
    pcb_c = _make_board([s_desc], pads_by_net={1: [p5, p6], 2: [fpad]})
    clearance_ledger.reset()
    r_nom, a_nom = beautify_stub_repair(pcb_c, config=_cfg(0.25), phase1_only=True, strict_check=True)
    assert not r_nom and not a_nom, "nominal 0.25 should reject 0.195mm gap"
    clearance_ledger.record(0.10)
    r_eff, a_eff = beautify_stub_repair(pcb_c, config=_cfg(0.25), phase1_only=True, strict_check=True)
    assert len(r_eff) == 1 and len(a_eff) == 1, "descended 0.10 should accept 0.195mm gap"
    clearance_ledger.reset()
    print("  PASS: Phase 1 midpoint dogleg, cardinal standoff exit & clearance-descent tiering")


def test_coldfire_soft_joint_descent_fix():
    """close_soft_joints bridges a 0.112mm soft joint with 0.1985mm foreign pad gap
    when nominal clearance=0.25 and clearance_ledger descended to 0.10, while still
    refusing bridges that violate explicit high-clearance net_clearances."""
    s1 = Segment(start_x=131.00, start_y=110.30, end_x=132.05, end_y=110.30, width=0.3, layer="F.Cu", net_id=104)
    s2 = Segment(start_x=132.15, start_y=110.25, end_x=133.00, end_y=110.00, width=0.3, layer="F.Cu", net_id=104)
    p_a = _make_pad(104, 131.00, 110.30, 0.5, 0.5)
    p_b = _make_pad(104, 133.00, 110.00, 0.5, 0.5)
    fpad = _make_pad(91, 131.882, 109.148, 0.3, 1.6)  # ~0.1985mm edge gap to bridge
    pcb = _make_board([s1, s2], pads_by_net={104: [p_a, p_b], 91: [fpad]})
    assert len(_soft_joint_pairs(pcb.segments, [], [p_a, p_b])) == 1

    # Without descent (nominal 0.25): refuses bridge
    clearance_ledger.reset()
    res0 = []
    assert close_soft_joints(res0, pcb, {104}, _cfg(0.25)) == 0

    # With descent to 0.10: bridges cleanly!
    clearance_ledger.record(0.10)
    res1 = []
    assert close_soft_joints(res1, pcb, {104}, _cfg(0.25)) == 1
    assert len(_soft_joint_pairs(pcb.segments, [], [p_a, p_b])) == 0

    # With explicit HV net_clearances=0.35 on foreign net 91: still refuses!
    pcb_hv = _make_board([s1, s2], pads_by_net={104: [p_a, p_b], 91: [fpad]})
    res2 = []
    assert close_soft_joints(res2, pcb_hv, {104}, _cfg(0.25, net_clearances={91: 0.35})) == 0
    clearance_ledger.reset()
    print("  PASS: coldfire_4L soft-joint descent bridging + HV net_clearances guard")


def test_tigard_collinear_overlap_cycle_elimination():
    """Collinear and slightly-tilted overlapping segments whose overlap ends sit
    inside SMD pads (tigard +3V3 pattern) are trimmed cleanly -> 0 cycles."""
    pads = [
        _make_pad(1, 56.50, 59.35, 0.5, 0.3),
        _make_pad(1, 56.50, 59.85, 0.5, 0.3),
        _make_pad(1, 56.50, 60.35, 0.5, 0.4),
        _make_pad(1, 56.50, 61.45, 0.5, 0.4),
        _make_pad(1, 56.50, 61.95, 0.5, 0.3),
        _make_pad(1, 56.50, 62.45, 0.5, 0.3),
        _make_pad(1, 56.50, 62.95, 0.5, 0.4),
    ]
    segs = [
        Segment(start_x=56.50, start_y=59.35, end_x=56.50, end_y=59.85, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=56.50, start_y=59.75, end_x=56.50, end_y=60.35, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=56.50, start_y=60.35, end_x=56.50, end_y=61.45, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=56.50, start_y=61.35, end_x=56.50, end_y=61.95, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=56.50, start_y=61.95, end_x=56.50, end_y=62.45, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=56.50, start_y=62.35, end_x=56.4578, end_y=62.95, width=0.3, layer="F.Cu", net_id=1),
    ]
    pcb = _make_board(segs, pads_by_net={1: pads})
    assert net_cyclomatic(pcb.segments, [], pads)[0] == 3
    wl = [{"net_id": 1, "new_segments": list(pcb.segments), "new_vias": []}]
    added_out = []
    n_rem, _, _ = prune_redundant_cycles(wl, pcb, {1}, clearance=0.1, added_segments_out=added_out)
    assert n_rem == 3 and len(added_out) == 3
    assert net_cyclomatic(pcb.segments, [], pads)[0] == 0
    assert len(_soft_joint_pairs(pcb.segments, [], pads)) == 0
    print("  PASS: tigard +3V3 collinear/near-collinear overlap cycle elimination (3 -> 0)")


def test_incremental_seg_cache_and_track4a_spatial_index_contract():
    """IncrementalForeignSegCache matches full rebuild bit-for-bit across splices,
    and SpatialClearanceAdapter honors Track 4A's exact 8-method contract."""
    s1 = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=10.0, start_y=11.0, end_x=20.0, end_y=11.0, width=0.3, layer="F.Cu", net_id=2)
    s3 = Segment(start_x=10.0, start_y=12.0, end_x=20.0, end_y=12.0, width=0.25, layer="B.Cu", net_id=2)
    v1 = Via(x=15.0, y=10.5, size=0.5, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=3)
    p2 = _make_pad(2, 12.0, 10.6, 0.4, 0.4)
    pcb = _make_board([s1, s2, s3], vias=[v1], pads_by_net={2: [p2]})
    pcb._foreign_seg_arr_trust = True

    inc = IncrementalForeignSegCache(pcb)
    inc.ensure_layer_cached("F.Cu")
    inc.ensure_layer_cached("B.Cu")

    # Perform splice: remove s2, add s2_new on F.Cu
    s2_new = Segment(start_x=10.0, start_y=10.8, end_x=20.0, end_y=10.8, width=0.4, layer="F.Cu", net_id=2)
    pcb.segments = [s for s in pcb.segments if s is not s2] + [s2_new]
    inc.apply_splice([s2], [s2_new])

    d_inc = _seg_foreign_seg_dist(pcb, 1, 10.0, 10.0, 20.0, 10.0, "F.Cu")
    db_inc = _seg_foreign_seg_dist_batch(
        pcb, np.array([1]), np.array([10.0]), np.array([10.0]),
        np.array([20.0]), np.array([10.0]), "F.Cu"
    )[0]
    # Compare with fresh full rebuild
    pcb._foreign_seg_arr_cache = None
    pcb._foreign_seg_arr_trust = False
    d_fresh = _seg_foreign_seg_dist(pcb, 1, 10.0, 10.0, 20.0, 10.0, "F.Cu")
    assert abs(d_inc - d_fresh) < 1e-12, f"inc={d_inc} vs fresh={d_fresh}"
    assert abs(db_inc - d_fresh) < 1e-12, f"batch={db_inc} vs fresh={d_fresh}"

    # Mock Track 4A SpatialClearanceIndex matching exact contract (#89)
    class MockSpatialClearanceIndex:
        def __init__(self, cell_size_mm=2.0):
            self.cell_size_mm = cell_size_mm
            self.segs = {}
            self.pads = {}
            self.vias = {}

        def add_segment(self, seg_id, net_id, layer, x1, y1, x2, y2, half_w):
            self.segs[seg_id] = (net_id, layer, x1, y1, x2, y2, half_w)

        def remove_segment(self, seg_id):
            self.segs.pop(seg_id, None)

        def add_pad(self, pad_id, net_id, layer, cx, cy, sx, sy, rot_deg, shape, corner_r):
            self.pads[(layer, pad_id)] = (net_id, cx, cy, sx, sy, rot_deg, shape, corner_r)

        def add_via(self, via_id, net_id, layer_mask, x, y, half_d, drill_r):
            self.vias[via_id] = (net_id, layer_mask, x, y, max(half_d, drill_r))

        def min_foreign_seg_dist(self, net_id, layer, x1, y1, x2, y2, search_r):
            from pcb_modification import _seg_seg_min_dist
            best = 1e9
            for nid, lyr, ax, ay, bx, by, hw in self.segs.values():
                if nid == net_id or lyr != layer:
                    continue
                d = _seg_seg_min_dist(x1, y1, x2, y2, ax, ay, bx, by) - hw
                if d < best:
                    best = d
            return best

        def min_foreign_pad_dist(self, net_id, layer, x1, y1, x2, y2, search_r):
            from pcb_modification import _seg_seg_min_dist
            best = 1e9
            for (lyr, _pid), (nid, cx, cy, sx, sy, *_rest) in self.pads.items():
                if nid == net_id or lyr != layer:
                    continue
                d = _seg_seg_min_dist(x1, y1, x2, y2, cx, cy, cx, cy) - max(sx, sy) / 2.0
                if d < best:
                    best = d
            return best

        def min_foreign_via_dist(self, net_id, layer_bit, x1, y1, x2, y2, search_r):
            from pcb_modification import _seg_seg_min_dist
            best = 1e9
            for nid, lmask, vx, vy, r in self.vias.values():
                if nid == net_id or (lmask != -1 and (lmask & layer_bit) == 0):
                    continue
                d = _seg_seg_min_dist(x1, y1, x2, y2, vx, vy, vx, vy) - r
                if d < best:
                    best = d
            return best

    adapter = SpatialClearanceAdapter(pcb, base_clearance=0.1, index_cls=MockSpatialClearanceIndex)
    assert adapter.available
    # Far query provably passes
    assert adapter.fast_copper_verdict(1, "F.Cu", 50.0, 50.0, 60.0, 50.0, 0.2, 0.1, 2.0) is True
    # Query right over via at (15.0, 10.5) provably fails
    assert adapter.fast_copper_verdict(1, "F.Cu", 14.0, 10.5, 16.0, 10.5, 0.2, 0.1, 2.0) is False
    # Splice removes s2_new and adds far segment
    s2_far = Segment(start_x=80.0, start_y=80.0, end_x=90.0, end_y=80.0, width=0.2, layer="F.Cu", net_id=2)
    adapter.apply_splice([s2_new], [s2_far])
    assert adapter.fast_copper_verdict(1, "F.Cu", 80.0, 80.0, 90.0, 80.0, 0.2, 0.1, 2.0) is False
    # With high net_clearances, narrow boundary band returns None (falls back to exact numpy)
    adapter_nc = SpatialClearanceAdapter(pcb, net_clearances={2: 2.0}, base_clearance=0.1,
                                         index_cls=MockSpatialClearanceIndex)
    assert adapter_nc.fast_copper_verdict(1, "F.Cu", 10.0, 9.5, 20.0, 9.5, 0.2, 0.1, 3.0) is None
    print("  PASS: IncrementalForeignSegCache parity & Track 4A SpatialClearanceIndex contract")


def test_track4b_return_via_stitcher_hook():
    """cleanup_pipeline invokes return_via_stitcher.stitch_return_vias when present
    and KICAD_AUTO_RETURN_VIAS != 0, and skips when KICAD_AUTO_RETURN_VIAS=0."""
    calls = []
    fake_mod = types.ModuleType("return_via_stitcher")

    def fake_stitch(pcb_data, config, results=None, *, gnd_net_name=None,
                    distance_mm=None, via_size=None, via_drill=None,
                    respect_keep_input_copper=True, verbose=False):
        calls.append((respect_keep_input_copper, results is not None))
        v = Via(x=25.0, y=25.0, size=0.5, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2)
        pcb_data.vias.append(v)
        if results is not None:
            results.append({"net_id": 2, "new_segments": [], "new_vias": [v], "return_via_stitch": True})
        return {"placed": 1, "skipped": 0, "uncovered_before": 1, "uncovered_after": 0,
                "vias": [v], "segments": []}

    fake_mod.stitch_return_vias = fake_stitch
    prev_mod = sys.modules.get("return_via_stitcher")
    prev_env = os.environ.get("KICAD_AUTO_RETURN_VIAS")
    try:
        sys.modules["return_via_stitcher"] = fake_mod
        s = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1)
        p1 = _make_pad(1, 10.0, 10.0, 0.6, 0.6)
        p2 = _make_pad(1, 20.0, 10.0, 0.6, 0.6)

        from dataclasses import dataclass, field
        @dataclass
        class _DCCfg:
            clearance: float = 0.15
            board_edge_clearance: float = 0.2
            hole_clearance: float = 0.1
            hole_to_hole_clearance: float = 0.2
            net_clearances: dict = field(default_factory=dict)
            track_width: float = 0.25
            min_track_width: float = 0.0889
            grid_step: float = 0.1

        os.environ["KICAD_AUTO_RETURN_VIAS"] = "1"
        # Plane cleanup SimpleNamespace must safely skip hook (Codex R1 P1 #12)
        pcb0 = _make_board([s], pads_by_net={1: [p1, p2]})
        res0 = [{"net_id": 1, "new_segments": [s], "new_vias": []}]
        run_post_route_cleanup(res0, pcb0, {1}, _cfg(0.15), keep_input_copper=False,
                               snap=False, phantom=False, graze=False, octolinear=False,
                               via_nudge=False, cycles=False, neck=False, smooth=False,
                               strict_collapse=False)
        assert len(calls) == 0, "SimpleNamespace/plane cleanup must skip return-via stitcher"

        # Dataclass config with via_nudge=True, smooth=True fires hook cleanly!
        pcb1 = _make_board([s], pads_by_net={1: [p1, p2]})
        res1 = [{"net_id": 1, "new_segments": [s], "new_vias": []}]
        out1 = run_post_route_cleanup(res1, pcb1, {1}, _DCCfg(), keep_input_copper=True,
                                      snap=False, phantom=False, graze=False, octolinear=False,
                                      via_nudge=True, cycles=False, neck=False, smooth=True,
                                      strict_collapse=False)
        assert len(calls) == 1 and calls[0] == (True, True)
        assert out1.counts.get("return_vias_placed") == 1
        assert len(pcb1.vias) == 1

        os.environ["KICAD_AUTO_RETURN_VIAS"] = "0"
        pcb2 = _make_board([s], pads_by_net={1: [p1, p2]})
        res2 = [{"net_id": 1, "new_segments": [s], "new_vias": []}]
        out2 = run_post_route_cleanup(res2, pcb2, {1}, _DCCfg(), keep_input_copper=False,
                                      snap=False, phantom=False, graze=False, octolinear=False,
                                      via_nudge=True, cycles=False, neck=False, smooth=True,
                                      strict_collapse=False)
        assert len(calls) == 1, "KICAD_AUTO_RETURN_VIAS=0 must skip stitcher"
        assert len(pcb2.vias) == 0
    finally:
        if prev_mod is None:
            sys.modules.pop("return_via_stitcher", None)
        else:
            sys.modules["return_via_stitcher"] = prev_mod
        if prev_env is None:
            os.environ.pop("KICAD_AUTO_RETURN_VIAS", None)
        else:
            os.environ["KICAD_AUTO_RETURN_VIAS"] = prev_env
    print("  PASS: Track 4B return_via_stitcher optional hook in cleanup_pipeline")




def test_codex_r1_regressions():
    """Targeted regression tests for Codex Round 1 P1 findings:
    1) Cross-net perpendicular T-junction extensions never short each other.
    2) Near-interior T-junction extension never closes an open loop.
    3) smooth_octolinear_chains does not crash when _foreign_seg_arr_cache is initialized.
    4) Collinear overlap trimmer does not strand a third branch on the removed interval.
    """
    clearance_ledger.reset()

    # 1) Two perpendicular near-interior branches on different nets aiming at the same intersection
    h1 = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1)
    b1 = Segment(start_x=15.0, start_y=10.22, end_x=15.0, end_y=14.0, width=0.25, layer="F.Cu", net_id=1)
    h2 = Segment(start_x=14.75, start_y=7.0, end_x=14.75, end_y=13.0, width=0.25, layer="F.Cu", net_id=2)
    # Use a crossing pair where both extensions would cross at (15.0, 10.12)
    h_a = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    b_a = Segment(start_x=15.0, start_y=10.20, end_x=15.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1)
    h_b = Segment(start_x=14.70, start_y=10.50, end_x=14.70, end_y=15.0, width=0.2, layer="F.Cu", net_id=2)
    # Better: net 1 horizontal host at y=10.0, branch from (15,10.20)->(15,14);
    # net 2 vertical host at x=15.20, branch from (14.95,10.10)->(10.0,10.10)? Make them non-violating before!
    # Net 1: host y=10.0 (x=10..20), branch x=15.0 (y=10.24..14.0) [gap to host=0.24 <= 0.25]
    # Net 2: host x=15.24 (y=10.12..14.0)? Instead test exact geometry where both clear original board:
    # Net 1 host at y=10.0, branch at x=15.0 y=10.24->15.0 (needs to extend to y=10.0)
    # Net 2 host at x=15.0? No, keep net 2 0.24mm away: x=15.24..20.0 at y=10.12 -> extends left to x=15.0!
    ha = Segment(start_x=10.0, start_y=10.0, end_x=14.6, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    # Simple direct crossing test:
    # Net 1 host (10,10)->(20,10) w=0.2; branch (15,10.22)->(15,14) w=0.2 (cap=0.25, extends to (15,10))
    # Net 2 host (14.5,10.12)->(14.5,14) w=0.2; branch (14.72,10.12)->(20,10.12)? Wait (14.72,10.12) is near (15,10).
    # Verify our immediate commit checks extra_foreign: if both branches try to claim (15.0, 10.12),
    # at most ONE is accepted and final board has ZERO net1-net2 crossings!
    from pcb_modification import _seg_seg_min_dist
    ha1 = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    ba1 = Segment(start_x=15.0, start_y=10.22, end_x=15.0, end_y=14.0, width=0.2, layer="F.Cu", net_id=1)
    hb2 = Segment(start_x=15.22, start_y=10.11, end_x=20.0, end_y=10.11, width=0.2, layer="F.Cu", net_id=2)
    bb2 = Segment(start_x=14.70, start_y=10.11, end_x=14.70, end_y=14.0, width=0.2, layer="F.Cu", net_id=2)
    # Check that beautify_t_junction_split never accepts two crossing foreign edits
    pads_x = {
        1: [_make_pad(1, 10.0, 10.0, 0.4, 0.4), _make_pad(1, 20.0, 10.0, 0.4, 0.4), _make_pad(1, 15.0, 14.0, 0.4, 0.4)],
        2: [_make_pad(2, 20.0, 10.11, 0.4, 0.4), _make_pad(2, 14.70, 14.0, 0.4, 0.4)],
    }
    pcb_x = _make_board([ha1, ba1, hb2, bb2], pads_by_net=pads_x)
    rx, ax = beautify_t_junction_split(pcb_x, config=_cfg(0.05), strict_check=False)
    res_segs = [s for s in pcb_x.segments if id(s) not in {id(r) for r in rx}] + ax
    for s1 in res_segs:
        for s2 in res_segs:
            if s1.net_id < s2.net_id:
                assert _seg_seg_min_dist(s1.start_x, s1.start_y, s1.end_x, s1.end_y,
                                         s2.start_x, s2.start_y, s2.end_x, s2.end_y) > 0.01

    # 2) Three-sided return path whose free end stops 0.13mm from its own host (must NOT close loop!)
    l_host = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.1, layer="F.Cu", net_id=1)
    l_s1 = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=12.0, width=0.1, layer="F.Cu", net_id=1)
    l_s2 = Segment(start_x=10.0, start_y=12.0, end_x=15.0, end_y=12.0, width=0.1, layer="F.Cu", net_id=1)
    l_s3 = Segment(start_x=15.0, start_y=12.0, end_x=15.0, end_y=10.13, width=0.1, layer="F.Cu", net_id=1)
    pcb_l = _make_board([l_host, l_s1, l_s2, l_s3],
                        pads_by_net={1: [_make_pad(1, 10.0, 10.0, 0.4, 0.4), _make_pad(1, 20.0, 10.0, 0.4, 0.4)]})
    rl, al = beautify_t_junction_split(pcb_l, config=_cfg(0.1), strict_check=False)
    assert not rl and not al, "must NOT close open 3-sided loop via T-junction extension!"

    # 3) smooth_octolinear_chains with pre-existing _foreign_seg_arr_cache (must NOT crash!)
    sm_segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=10.0, end_x=11.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=11.0, end_x=12.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_sm = _make_board(sm_segs, pads_by_net={1: [_make_pad(1, 10.0, 10.0, 0.4, 0.4), _make_pad(1, 12.0, 11.0, 0.4, 0.4)]})
    pcb_sm._foreign_seg_arr_cache = ("stale", {})
    wl_sm = [{"net_id": 1, "new_segments": list(sm_segs), "new_vias": []}]
    smooth_octolinear_chains(wl_sm, pcb_sm, {1}, clearance=0.1, config=_cfg(0.1))
    assert not getattr(pcb_sm, "_foreign_seg_arr_trust", False), "trust flag must be restored"

    # 4) Collinear overlap trimmer (SMD-pad hidden overlap) must NOT strand a third branch touching only the removed interval
    ov_a = Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1, locked=True)
    ov_b = Segment(start_x=10.5, start_y=10.015, end_x=12.0, end_y=10.015, width=0.2, layer="F.Cu", net_id=1)
    ov_c = Segment(start_x=10.75, start_y=10.20, end_x=10.75, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)
    # SMD pad covers both (10.5, 10.015) and (11.0, 10.0) so Kruskal skips it and ONLY _find_collinear_overlap_actions evaluates it
    pads_ov = {1: [_make_pad(1, 10.0, 10.0, 0.4, 0.4), _make_pad(1, 10.75, 10.0, 0.8, 0.2), _make_pad(1, 12.0, 10.015, 0.4, 0.4)]}
    pcb_ov = _make_board([ov_a, ov_b, ov_c], pads_by_net=pads_ov)
    wl_ov = [{"net_id": 1, "new_segments": list(pcb_ov.segments), "new_vias": []}]
    n_ov, _, _ = prune_redundant_cycles(wl_ov, pcb_ov, {1}, clearance=0.1, added_segments_out=[])
    assert n_ov == 0, f"must NOT trim overlap that strands a third branch! got n_ov={n_ov}"
    print("  PASS: Codex Round 1 adversarial regressions (4/4)")




def test_codex_r2_regressions():
    """Targeted regression tests for Codex Round 2 P1/P2 findings:
    1) smooth_octolinear_chains refuses diagonal shortcut through an own-net NPTH drill.
    2) _resolve_descended_clearance respects config.rules.board_min['min_clearance'].
    3) beautify_t_junction_split rejects closing a loop through an elongated SMD pad.
    4) IncrementalForeignSegCache rebuilds cleanly after external graphic segment addition.
    """
    from pcb_modification import _resolve_descended_clearance

    # 1) Own-net NPTH drill at (11,11) blocks smoothing shortcut (10,10)->(10,12)->(12,12)
    npth = _make_pad(1, 11.0, 11.0, 0.3, 0.3, shape="circle", layers=["*.Cu"], drill=0.3, pad_type="np_thru_hole")
    p_s = _make_pad(1, 10.0, 10.0, 0.4, 0.4)
    p_e = _make_pad(1, 12.0, 12.0, 0.4, 0.4)
    s1 = Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=10.0, start_y=12.0, end_x=12.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_npth = _make_board([s1, s2], pads_by_net={1: [p_s, p_e, npth]})
    wl_npth = [{"net_id": 1, "new_segments": [s1, s2], "new_vias": []}]
    n_sm, _, _, _, _ = smooth_octolinear_chains(wl_npth, pcb_npth, {1}, clearance=0.1, config=_cfg(0.1))
    assert n_sm == 0, f"smoothing must not route through own-net NPTH drill! got n_sm={n_sm}"

    # 2) board_min['min_clearance'] floors clearance_ledger descent
    clearance_ledger.reset()
    clearance_ledger.record(0.10)
    cfg_bm = _cfg(0.25)
    cfg_bm.rules = SimpleNamespace(board_min={"min_clearance": 0.20})
    assert abs(_resolve_descended_clearance(0.25, cfg_bm) - 0.20) < 1e-9
    clearance_ledger.reset()

    # 3) Elongated SMD pad connecting two sibling tracks: extending one onto the other closes a loop -> reject!
    smd_p = _make_pad(1, 10.0, 10.0, 2.0, 0.4)
    t_host = Segment(start_x=9.2, start_y=10.0, end_x=9.2, end_y=14.0, width=0.2, layer="F.Cu", net_id=1)
    t_b1 = Segment(start_x=10.8, start_y=10.0, end_x=10.8, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)
    t_b2 = Segment(start_x=10.8, start_y=12.0, end_x=9.33, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_smd = _make_board([t_host, t_b1, t_b2], pads_by_net={1: [smd_p, _make_pad(1, 9.2, 14.0, 0.4, 0.4)]})
    rs, as_ = beautify_t_junction_split(pcb_smd, config=_cfg(0.1), strict_check=False)
    assert not rs and not as_, "must NOT close loop through elongated SMD pad!"

    # 4) IncrementalForeignSegCache catches external graphic addition before ordinary splice
    g_s1 = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    g_s2 = Segment(start_x=10.0, start_y=15.0, end_x=20.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=2)
    pcb_g = _make_board([g_s1, g_s2])
    pcb_g._foreign_seg_arr_trust = True
    inc_g = IncrementalForeignSegCache(pcb_g)
    inc_g.ensure_layer_cached("F.Cu")
    # External graphic segment added right across net 1!
    ext_g = Segment(start_x=15.0, start_y=8.0, end_x=15.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=3)
    ext_g.graphic = True
    pcb_g.segments.append(ext_g)
    # Ordinary splice on net 2
    g_s2_new = Segment(start_x=10.0, start_y=16.0, end_x=20.0, end_y=16.0, width=0.2, layer="F.Cu", net_id=2)
    pcb_g.segments = [s for s in pcb_g.segments if s is not g_s2] + [g_s2_new]
    inc_g.apply_splice([g_s2], [g_s2_new])
    d_cross = _seg_foreign_seg_dist(pcb_g, 1, 10.0, 10.0, 20.0, 10.0, "F.Cu")
    assert d_cross < 0.0, f"expected crossing graphic segment distance < 0, got {d_cross}"
    print("  PASS: Codex Round 2 adversarial regressions (4/4)")


if __name__ == "__main__":
    test_geometry_90deg_double_rotation_fix()
    test_t_junction_host_splitting_and_protection()
    test_phase1_midpoint_dogleg_standoff_and_descent()
    test_coldfire_soft_joint_descent_fix()
    test_tigard_collinear_overlap_cycle_elimination()
    test_incremental_seg_cache_and_track4a_spatial_index_contract()
    test_track4b_return_via_stitcher_hook()
    test_codex_r1_regressions()
    test_codex_r2_regressions()
    print("ALL 9 Wave 4D unit tests PASSED!")

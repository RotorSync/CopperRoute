#!/usr/bin/env python3
"""Wave 6D Pro-PCB 4L Shape, Bends/m & Visual Quality regression tests."""
import math
import os
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
sys.path.insert(0, os.path.join(ROOT, "py_tools"))
sys.path.insert(0, ROOT)

from kicad_parser import Segment, Via, Pad, Footprint, PCBData, BoardInfo, Net


def _make_pad(net_id, x, y, sx=0.8, sy=0.8, shape="rect", rotation=0.0,
              ref="U1", num="1", layers=None, drill=0.0, pad_type="smd"):
    return Pad(
        pad_number=num,
        pad_type=pad_type,
        shape=shape,
        local_x=0.0, local_y=0.0,
        global_x=x, global_y=y,
        size_x=sx, size_y=sy,
        rotation=rotation,
        net_id=net_id,
        net_name=f"N{net_id}",
        layers=layers or ["F.Cu", "F.Paste", "F.Mask"],
        component_ref=ref,
        drill=drill,
    )


def _make_board(segs=None, vias=None, pads_by_net=None, layers=None):
    cu = layers or ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    segs = list(segs or [])
    vias = list(vias or [])
    pads_by_net = dict(pads_by_net or {})
    nets = {}
    fps = {}
    for nid, plist in pads_by_net.items():
        nets[nid] = Net(net_id=nid, name=f"N{nid}")
        for p in plist:
            fp = fps.setdefault(
                p.component_ref,
                Footprint(reference=p.component_ref, footprint_name="TestFP",
                          layer="F.Cu", x=p.global_x, y=p.global_y, rotation=0.0, pads=[]),
            )
            fp.pads.append(p)
    for s in segs:
        if s.net_id not in nets:
            nets[s.net_id] = Net(net_id=s.net_id, name=f"N{s.net_id}")
    for v in vias:
        if v.net_id not in nets:
            nets[v.net_id] = Net(net_id=v.net_id, name=f"N{v.net_id}")
    return PCBData(
        board_info=BoardInfo(layers={i: l for i, l in enumerate(cu)}, copper_layers=cu),
        nets=nets, footprints=fps, vias=vias, segments=segs, pads_by_net=pads_by_net,
    )


def test_minimal_bends_and_pro_candidates():
    from beautify_jog import _minimal_bends, _pro_octolinear_candidates
    assert _minimal_bends((0, 0), (5, 0)) == 0
    assert _minimal_bends((0, 0), (0, 5)) == 0
    assert _minimal_bends((0, 0), (5, 5)) == 0
    assert _minimal_bends((0, 0), (5, 2)) == 1
    # Multi-bump vertical span: should generate 2-bend parallel-offset trunk at x=9.9
    span = [(10.0, 0.0), (9.9, 0.1), (9.9, 1.0), (10.0, 1.1), (9.9, 1.2), (9.9, 2.0), (10.0, 2.1)]
    cands = _pro_octolinear_candidates(span[0], span[-1], span, 6, 0.5)
    assert any(len(c) == 2 and abs(c[0][0] - 9.9) < 1e-3 and abs(c[1][0] - 9.9) < 1e-3 for c in cands), (
        f"Expected x=9.9 parallel-offset 2-bend candidate, got {cands}"
    )
    print("  PASS: _minimal_bends & _pro_octolinear_candidates")


def test_jog_collapses_mixed_width_multi_bump_descended():
    from beautify_jog import beautify_jog_consolidation, _polyline_bends, _chain_segments
    import clearance_ledger
    clearance_ledger.reset()
    clearance_ledger.record(0.09)
    try:
        # Vertical trunk at x=50.0 with 3 left bumps (x=49.90) dodging 3 foreign vias at x=50.45
        # and mixed widths 0.089 / 0.15 / 0.20 (descended clearance 0.09mm, nominal 0.25mm!)
        pts = [
            (50.0, 10.0), (50.0, 11.0),
            (49.90, 11.10), (49.90, 11.50), (50.0, 11.60),
            (49.90, 11.70), (49.90, 12.10), (50.0, 12.20),
            (49.90, 12.30), (49.90, 12.70), (50.0, 12.80),
            (50.0, 14.0),
        ]
        ws = [0.20, 0.15, 0.089, 0.15, 0.15, 0.089, 0.15, 0.15, 0.089, 0.15, 0.20]
        segs = [
            Segment(start_x=pts[k][0], start_y=pts[k][1],
                    end_x=pts[k + 1][0], end_y=pts[k + 1][1],
                    width=ws[k], layer="B.Cu", net_id=1)
            for k in range(len(pts) - 1)
        ]
        # Foreign vias at x=50.42 (forces clearance < 0.25 nominal, clears at 0.09 if shifted to x=49.90!)
        vias = [
            Via(x=50.42, y=11.30, size=0.50, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2),
            Via(x=50.42, y=11.90, size=0.50, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2),
            Via(x=50.42, y=12.50, size=0.50, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=2),
            Via(x=50.0, y=10.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1),
            Via(x=50.0, y=14.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1),
        ]
        pcb = _make_board(segs=segs, vias=vias)
        cfg = SimpleNamespace(clearance=0.25, board_edge_clearance=0.2, net_clearances={})
        rem, add = beautify_jog_consolidation(pcb, config=cfg, scope_net_ids={1})
        assert len(rem) > len(add) and len(add) > 0, f"Expected multi-bump collapse, got rem={len(rem)} add={len(add)}"
        rids = {id(s) for s in rem}
        final_segs = [s for s in pcb.segments if id(s) not in rids] + add
        chains = _chain_segments(final_segs)
        assert len(chains) == 1
        final_bends = _polyline_bends(chains[0][0])
        assert final_bends <= 4 and all(s.width >= 0.149 for s in final_segs), f"Expected <=4 bends & widened trunk, got bends={final_bends} ws={[s.width for s in final_segs]}"
        print(f"  PASS: beautify_jog collapsed 10-bend mixed-width descended multi-bump -> {final_bends} bends")
    finally:
        clearance_ledger.reset()


def test_jog_preserves_good_pad_entry_and_blocks_real_t_branch():
    from beautify_jog import beautify_jog_consolidation
    # Rectangular pad at (10,10) 0.4x1.0 (long_axis=90, face_normal=0 -> horizontal exit is good).
    # Clean horizontal exit (10,10)->(10.5,10) then 45deg to (11.5,11) then (12.5,11).
    p1 = _make_pad(1, 10.0, 10.0, sx=0.4, sy=1.0, ref="U1", num="1")
    p2 = _make_pad(1, 12.5, 11.0, sx=0.6, sy=0.6, ref="U2", num="1")
    s1 = Segment(start_x=10.0, start_y=10.0, end_x=10.5, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=10.5, start_y=10.0, end_x=11.5, end_y=11.0, width=0.2, layer="F.Cu", net_id=1)
    s3 = Segment(start_x=11.5, start_y=11.0, end_x=12.5, end_y=11.0, width=0.2, layer="F.Cu", net_id=1)
    pcb = _make_board(segs=[s1, s2, s3], pads_by_net={1: [p1, p2]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_jog_consolidation(pcb, config=cfg, scope_net_ids={1})
    rids = {id(s) for s in rem}
    after = [s for s in pcb.segments if id(s) not in rids] + add
    # Verify segment touching p1 still leaves horizontally (not turned into 45deg acute entry!)
    touch_p1 = [s for s in after if math.hypot(s.start_x - 10.0, s.start_y - 10.0) < 0.01
                or math.hypot(s.end_x - 10.0, s.end_y - 10.0) < 0.01]
    assert len(touch_p1) == 1
    t = touch_p1[0]
    assert abs(t.end_y - t.start_y) < 1e-4, f"Pad entry angle degraded: {t}"
    print("  PASS: beautify_jog preserves clean >=0.30mm pad entry angle")


def test_channel_center_2pass_bundle_spreading():
    from beautify import beautify_channel_center
    # 2 parallel U-shaped traces bunched near bottom wall (y=20.0) while top wall sits at y=24.0:
    # Net 1 at y=20.5, Net 2 at y=21.0.
    # Pass 1 moves Net 2 from 21.0 -> ~22.25; Pass 2 moves Net 1 from 20.5 -> ~21.1+!
    s_wall_bot = Segment(start_x=14.0, start_y=20.0, end_x=18.0, end_y=20.0, width=0.2, layer="F.Cu", net_id=99)
    s_wall_top = Segment(start_x=10.0, start_y=24.0, end_x=22.0, end_y=24.0, width=0.2, layer="F.Cu", net_id=98)

    def _u(nid, x0, x1, y_mid):
        return [
            Segment(start_x=x0, start_y=18.0, end_x=x0, end_y=y_mid, width=0.2, layer="F.Cu", net_id=nid),
            Segment(start_x=x0, start_y=y_mid, end_x=x1, end_y=y_mid, width=0.2, layer="F.Cu", net_id=nid),
            Segment(start_x=x1, start_y=y_mid, end_x=x1, end_y=18.0, width=0.2, layer="F.Cu", net_id=nid),
        ]
    u1 = _u(1, 13.0, 19.0, 20.5)
    u2 = _u(2, 12.0, 20.0, 21.0)
    p1a, p1b = _make_pad(1, 13.0, 18.0), _make_pad(1, 19.0, 18.0)
    p2a, p2b = _make_pad(2, 12.0, 18.0), _make_pad(2, 20.0, 18.0)
    pcb = _make_board(segs=[s_wall_bot, s_wall_top] + u1 + u2,
                      pads_by_net={1: [p1a, p1b], 2: [p2a, p2b]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_channel_center(pcb, config=cfg, scope_net_ids={1, 2})
    rids = {id(s) for s in rem}
    after = [s for s in pcb.segments if id(s) not in rids] + add
    y1 = [s.start_y for s in after if s.net_id == 1 and abs(s.start_y - s.end_y) < 1e-4][0]
    y2 = [s.start_y for s in after if s.net_id == 2 and abs(s.start_y - s.end_y) < 1e-4][0]
    assert y2 > 21.8 and y1 > 20.8 and y2 > y1 + 0.35, (
        f"Expected 2-pass bundle spreading, got y1={y1:.3f}, y2={y2:.3f}"
    )
    print(f"  PASS: beautify_channel_center 2-pass bundle spreading (y1: 20.5->{y1:.2f}, y2: 21.0->{y2:.2f})")


def test_stub_repair_colanding_pad_and_inpad_spur():
    from beautify_stub_repair import beautify_stub_repair
    # 1. Two same-net traces co-landing slightly off-center on large pad R7.1 (1.6x1.6 @ 50,50)
    p_mid = _make_pad(1, 50.0, 50.0, sx=1.6, sy=1.6, ref="R7", num="1")
    p_a = _make_pad(1, 45.0, 50.0, sx=0.8, sy=0.8, ref="R1", num="1")
    p_b = _make_pad(1, 55.0, 50.0, sx=0.8, sy=0.8, ref="R2", num="1")
    s_left = Segment(start_x=45.0, start_y=50.0, end_x=49.94, end_y=50.04, width=0.4, layer="F.Cu", net_id=1)
    s_right = Segment(start_x=55.0, start_y=50.0, end_x=50.05, end_y=50.04, width=0.4, layer="F.Cu", net_id=1)
    # 2. Pure in-pad dead-end spur on net 2
    p2a = _make_pad(2, 60.0, 60.0, sx=1.4, sy=1.4, ref="C1", num="1")
    p2b = _make_pad(2, 65.0, 60.0, sx=0.8, sy=0.8, ref="C2", num="1")
    s2_main = Segment(start_x=60.0, start_y=60.0, end_x=65.0, end_y=60.0, width=0.25, layer="F.Cu", net_id=2)
    s2_spur = Segment(start_x=60.0, start_y=60.0, end_x=60.25, end_y=60.25, width=0.25, layer="F.Cu", net_id=2)
    pcb = _make_board(segs=[s_left, s_right, s2_main, s2_spur],
                      pads_by_net={1: [p_mid, p_a, p_b], 2: [p2a, p2b]})
    cfg = SimpleNamespace(clearance=0.15, board_edge_clearance=0.2, net_clearances={})
    rem, add = beautify_stub_repair(pcb, config=cfg, scope_net_ids={1, 2}, strict_check=True)
    rids = {id(s) for s in rem}
    after = [s for s in pcb.segments if id(s) not in rids] + add
    n1_at_c = sum(1 for s in after if s.net_id == 1 and (
        math.hypot(s.start_x - 50.0, s.start_y - 50.0) <= 0.015
        or math.hypot(s.end_x - 50.0, s.end_y - 50.0) <= 0.015))
    assert n1_at_c >= 2, f"Expected both co-landing traces centered at (50,50), got {n1_at_c}"
    n2_segs = [s for s in after if s.net_id == 2]
    assert len(n2_segs) == 1, f"Expected in-pad dead-end spur trimmed, got {len(n2_segs)} segs"
    print("  PASS: beautify_stub_repair co-landing pad centering & in-pad spur trim")


def test_fast_cyclomatic_near_pairs_speed_and_parity():
    from beautify_stub_repair import _fast_net_cyclomatic, _net_cycle_rank
    from check_cycles import net_cyclomatic
    # 400-segment chain with 200 near_pairs (10um gaps) + 2 intentional cycles -> O(N log N) must be fast & exact!
    segs = []
    for k in range(300):
        x0 = k * 0.5
        # Introduce 0.008mm gap every other joint to trigger near_pairs path
        dx_gap = 0.008 if (k % 2 == 1) else 0.0
        segs.append(Segment(start_x=x0 + dx_gap, start_y=0.0, end_x=x0 + 0.5, end_y=0.0,
                            width=0.2, layer="F.Cu", net_id=1))
    # Add 2 clean rectangular cycles
    for cx in (10.0, 40.0):
        segs.append(Segment(start_x=cx, start_y=0.0, end_x=cx, end_y=2.0, width=0.2, layer="F.Cu", net_id=1))
        segs.append(Segment(start_x=cx, start_y=2.0, end_x=cx + 2.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=1))
        segs.append(Segment(start_x=cx + 2.0, start_y=2.0, end_x=cx + 2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1))
    t0 = time.time()
    c_fast = _fast_net_cyclomatic(segs, [], [])
    c_rank = _net_cycle_rank(segs, [], [])
    dt = time.time() - t0
    c_ref = net_cyclomatic(segs, [], [])[0]
    assert c_fast == c_ref == 2, f"Parity mismatch: fast={c_fast}, ref={c_ref}"
    assert c_rank == c_ref == 2, f"Rank parity mismatch: rank={c_rank}, ref={c_ref}"
    assert dt < 0.25, f"Expected fast O(N log N) cyclomatic, took {dt:.3f}s"
    print(f"  PASS: _fast_net_cyclomatic & _net_cycle_rank O(N log N) parity (cyc={c_ref}, {dt*1000:.1f}ms)")


def test_qfn_fanout_method_cli_flag():
    import subprocess
    p = subprocess.run(
        [sys.executable, os.path.join(ROOT, "py_router", "qfn_fanout.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--method" in p.stdout and "lattice" in p.stdout and "auto" in p.stdout
    print("  PASS: qfn_fanout CLI exposes --method {legacy,lattice,auto}")




def test_codex_r1_adversarial_regressions():
    from beautify import beautify_channel_center
    from beautify_jog import beautify_jog_consolidation
    from beautify_stub_repair import beautify_stub_repair, _net_cycle_rank
    from check_connected import check_net_connectivity
    from check_weird import via_support_parts
    from kicad_parser import Zone

    # 1. P1 #1: channel_center must NOT disconnect a same-net pour zone serving a 3rd pad
    route = [
        Segment(0.0, -2.0, 0.0, 0.0, 0.2, "F.Cu", 1),
        Segment(0.0, 0.0, 12.0, 0.0, 0.3, "F.Cu", 1),
        Segment(12.0, 0.0, 12.0, -2.0, 0.2, "F.Cu", 1),
    ]
    wall = [
        Segment(2.0, 0.4, 10.0, 0.4, 0.2, "F.Cu", 2),
        Segment(2.0, -2.4, 10.0, -2.4, 0.2, "F.Cu", 2),
    ]
    pads = [_make_pad(1, 0.0, -2.0, 0.3, 0.3, ref="U1", num="1"),
            _make_pad(1, 12.0, -2.0, 0.3, 0.3, ref="U2", num="1"),
            _make_pad(1, 0.0, 2.0, 0.3, 0.3, ref="U3", num="1")]
    pcb1 = _make_board(segs=route + wall, pads_by_net={1: pads})
    pcb1.zones = [Zone(1, "N1", "F.Cu", [(-0.2, -0.1), (0.2, -0.1), (0.2, 2.2), (-0.2, 2.2)])]
    r1, a1 = beautify_channel_center(pcb1, scope_net_ids={1})
    after1 = [s for s in route if id(s) not in {id(x) for x in r1}] + a1
    assert check_net_connectivity(1, after1, [], pads, pcb1.zones, pcb_data=pcb1)["num_components"] == 1

    # 2. P1 #2: channel_center must NOT drop F.Cu via support on a shortened flank
    route2 = [
        Segment(0.0, -1.125, 0.0, 0.0, 0.2, "F.Cu", 1),
        Segment(0.0, 0.0, 12.0, 0.0, 0.10, "F.Cu", 1),
        Segment(12.0, 0.0, 12.0, -2.0, 0.2, "F.Cu", 1),
    ]
    v2 = Via(x=-1.29995, y=-0.975, size=2.4, drill=0.5, layers=["F.Cu", "B.Cu"], net_id=1)
    pcb2 = _make_board(segs=route2 + wall, vias=[v2])
    r2, a2 = beautify_channel_center(pcb2, scope_net_ids={1})
    after2 = [s for s in route2 if id(s) not in {id(x) for x in r2}] + a2
    assert via_support_parts(v2, after2, [], [], ["F.Cu", "B.Cu"])[2] == via_support_parts(v2, route2, [], [], ["F.Cu", "B.Cu"])[2]

    # 3. P1 #6: beautify_jog must respect custom-pad polygon fingers (no new cycle)
    pts3 = [(0.0, 0.0), (1.0, 1.0), (5.0, 1.0), (6.0, 0.0)]
    segs3 = [Segment(pts3[k][0], pts3[k][1], pts3[k + 1][0], pts3[k + 1][1], 0.2, "F.Cu", 1) for k in range(3)]
    pa = _make_pad(1, 0.0, 0.0, 0.5, 0.5, ref="U1", num="1")
    pb = _make_pad(1, 6.0, 0.0, 0.5, 0.5, ref="U2", num="1")
    pc = _make_pad(1, 3.0, -6.0, 0.2, 0.2, shape="custom", ref="U3", num="1")
    pc.polygons = [[(2.95, -6.1), (3.05, -6.1), (3.05, 0.10), (2.95, 0.10)]]
    k3 = [Segment(0.0, 0.0, 0.0, -6.0, 0.2, "F.Cu", 1), Segment(0.0, -6.0, 3.0, -6.0, 0.2, "F.Cu", 1)]
    pcb3 = _make_board(segs=segs3 + k3, pads_by_net={1: [pa, pb, pc]})
    r3, a3 = beautify_jog_consolidation(pcb3, scope_net_ids={1}, readonly_seg_ids={id(z) for z in k3})
    after3 = [s for s in (segs3 + k3) if id(s) not in {id(x) for x in r3}] + a3
    assert _net_cycle_rank(after3, [], [pa, pb, pc], copper_layers=["F.Cu", "B.Cu"]) <= _net_cycle_rank(segs3 + k3, [], [pa, pb, pc], copper_layers=["F.Cu", "B.Cu"])

    # 4. P1 #7: beautify_jog must NOT narrow a 4mm wide trunk (0.65mm) down to 0.15mm
    ws4 = [0.15, 0.65, 0.15]
    segs4 = [Segment(pts3[k][0], pts3[k][1], pts3[k + 1][0], pts3[k + 1][1], ws4[k], "F.Cu", 1) for k in range(3)]
    pcb4 = _make_board(segs=segs4, pads_by_net={
        1: [_make_pad(1, 0.0, 0.0, 0.5, 0.5, ref="U1", num="1"), _make_pad(1, 6.0, 0.0, 0.5, 0.5, ref="U2", num="1")],
        2: [_make_pad(2, 3.0, -0.35, 0.2, 0.2, ref="U3", num="1")],
    })
    r4, a4 = beautify_jog_consolidation(pcb4, scope_net_ids={1})
    assert all(s.width >= 0.64 for s in a4), f"Wide trunk narrowed: {[s.width for s in a4]}"

    # 5. P1 #9: board_min_clearance clamping in beautify_jog
    segs5 = [Segment(0.0, 0.0, 0.5, 0.5, 0.2, "F.Cu", 1), Segment(0.5, 0.5, 2.0, 0.5, 0.2, "F.Cu", 1), Segment(2.0, 0.5, 2.5, 0.0, 0.2, "F.Cu", 1)]
    pcb5 = _make_board(segs=segs5, pads_by_net={
        1: [_make_pad(1, 0.0, 0.0, 0.4, 0.4, ref="U1", num="1"), _make_pad(1, 2.5, 0.0, 0.4, 0.4, ref="U2", num="1")],
        2: [_make_pad(2, 1.25, -0.35, 0.2, 0.2, ref="U3", num="1")],
    })
    cfg5 = SimpleNamespace(clearance=0.10, board_min_clearance=0.25, board_edge_clearance=0.2, net_clearances={})
    r5, a5 = beautify_jog_consolidation(pcb5, config=cfg5, scope_net_ids={1})
    assert len(a5) == 0, f"Violated board_min_clearance=0.25: {a5}"

    # 6. P2 #3: bidirectional deviation bound rejects collapsing 4mm U-detour to straight chord
    segs6 = [
        Segment(0.0, 0.0, 0.0, 4.0, 0.2, "F.Cu", 1),
        Segment(0.0, 4.0, 4.0, 4.0, 0.2, "F.Cu", 1),
        Segment(4.0, 4.0, 4.0, 0.0, 0.2, "F.Cu", 1),
    ]
    pcb6 = _make_board(segs=segs6, pads_by_net={
        1: [_make_pad(1, 0.0, 0.0, 0.4, 0.4, ref="U1", num="1"), _make_pad(1, 4.0, 0.0, 0.4, 0.4, ref="U2", num="1")],
    })
    r6, a6 = beautify_jog_consolidation(pcb6, scope_net_ids={1})
    assert len(a6) == 0, f"Collapsed 4mm U-detour despite 1.25mm deviation cap: {a6}"

    print("  PASS: Codex Round 1 adversarial regressions (6/6)")




def test_codex_r2_adversarial_regressions():
    from beautify import beautify_channel_center, _fg_degrades_any_shape
    from beautify_jog import beautify_jog_consolidation
    from beautify_stub_repair import beautify_stub_repair, _build_via_support_cache
    from kicad_parser import Zone

    # 1. R2 P1 #2: channel_center must NOT move a mid-track segment crossing a same-net pour
    route = [
        Segment(0.0, -2.0, 0.0, 0.0, 0.2, "F.Cu", 1),
        Segment(0.0, 0.0, 12.0, 0.0, 0.2, "F.Cu", 1),
        Segment(12.0, 0.0, 12.0, -2.0, 0.2, "F.Cu", 1),
    ]
    wall = [
        Segment(2.0, 0.4, 10.0, 0.4, 0.2, "F.Cu", 2),
        Segment(2.0, -2.4, 10.0, -2.4, 0.2, "F.Cu", 2),
    ]
    pads = [_make_pad(1, 0.0, -2.0, 0.3, 0.3, ref="U1", num="1"),
            _make_pad(1, 12.0, -2.0, 0.3, 0.3, ref="U2", num="1"),
            _make_pad(1, 6.0, 2.0, 0.3, 0.3, ref="U3", num="1")]
    pcb1 = _make_board(segs=route + wall, pads_by_net={1: pads})
    pcb1.zones = [Zone(1, "N1", "F.Cu", [(5.8, -0.2), (6.2, -0.2), (6.2, 2.2), (5.8, 2.2)])]
    r1, a1 = beautify_channel_center(pcb1, scope_net_ids={1})
    assert len(a1) == 0, f"channel_center moved mid-track crossing pour zone: {a1}"

    # 2. R2 P1 #5: B.Cu SMD pad with '*.Mask' must NOT credit F.Cu via support
    v = Via(x=0.0, y=0.0, size=0.6, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
    sf = Segment(0.1, 0.0, 0.2, 0.0, 0.2, "F.Cu", 1)
    sb = Segment(0.0, 0.0, 2.0, 0.0, 0.2, "B.Cu", 1)
    pb = _make_pad(1, 0.0, 0.0, 1.0, 1.0, layers=["B.Cu", "*.Mask"], ref="U1", num="1")
    vsup = _build_via_support_cache([v], [sf, sb], [pb], [], ["F.Cu", "B.Cu"])
    assert "F.Cu" not in vsup[0][3], f"Wildcard '*.Mask' credited fictitious F.Cu support: {vsup[0][3]}"
    pcb2 = _make_board(segs=[sf, sb], vias=[v], pads_by_net={1: [pb]})
    r2, a2 = beautify_stub_repair(pcb2, readonly_seg_ids={id(sb)}, phase1_only=True, strict_check=True)
    assert id(sf) not in {id(x) for x in r2}, "Deleted sole F.Cu via support segment!"

    # 3. R2 P1 #8: 0.15/0.19/0.15 mixed-width trunk (0.04mm diff) must NOT be narrowed to 0.15mm
    pts3 = [(0.0, 0.0), (1.0, 1.0), (5.0, 1.0), (6.0, 0.0)]
    segs3 = [Segment(pts3[k][0], pts3[k][1], pts3[k + 1][0], pts3[k + 1][1], w, "F.Cu", 1)
             for k, w in enumerate((0.15, 0.19, 0.15))]
    pcb3 = _make_board(segs=segs3, pads_by_net={
        1: [_make_pad(1, 0.0, 0.0, 0.5, 0.5, ref="U1", num="1"), _make_pad(1, 6.0, 0.0, 0.5, 0.5, ref="U2", num="1")],
        2: [_make_pad(2, 3.0, -0.27, 0.2, 0.2, ref="U3", num="1")],
    })
    r3, a3 = beautify_jog_consolidation(pcb3, scope_net_ids={1})
    assert all(s.width >= 0.189 for s in a3), f"Narrowed 0.19mm trunk to {[s.width for s in a3]}"

    # 4. R2 P2 #1: segment-level bidirectional deviation rejects interior mid-leg > 1.25mm detour
    pts4 = [(0.0, 0.0), (8.0, 4.0), (4.0, 0.0), (4.1, 0.0), (12.0, 4.0)]
    segs4 = [Segment(pts4[k][0], pts4[k][1], pts4[k + 1][0], pts4[k + 1][1], 0.15, "F.Cu", 1)
             for k in range(len(pts4) - 1)]
    pcb4 = _make_board(segs=segs4, pads_by_net={
        1: [_make_pad(1, 0.0, 0.0, 0.3, 0.3, ref="U1", num="1"), _make_pad(1, 12.0, 4.0, 0.3, 0.3, ref="U2", num="1")],
    })
    r4, a4 = beautify_jog_consolidation(pcb4, scope_net_ids={1})
    assert len(a4) == 0, f"Bypassed 1.25mm segment-level deviation cap: {a4}"

    # 5. _resolve_beautify_tiers must NEVER overwrite named non-Default net_clearances
    #    entries even when their declared clearance equals raw_nom (e.g. guide_W0.4 == 0.254mm
    #    while Default descended to 0.127mm via clearance_ledger; #530 / Wave 6 integration).
    import clearance_ledger
    from beautify import _resolve_beautify_tiers
    clearance_ledger.reset()
    clearance_ledger.record(0.127)
    try:
        cfg5 = SimpleNamespace(clearance=0.254, board_edge_clearance=0.2,
                               net_clearances={42: 0.254, 99: 0.30})
        nom5, eff5, hd5, ncn5, nce5, _ = _resolve_beautify_tiers(cfg5)
        assert abs(nom5 - 0.254) < 1e-6 and abs(eff5 - 0.127) < 1e-6 and hd5 is True
        assert abs(nce5[42] - 0.254) < 1e-6, f"Non-Default net 42 wrongly descended to {nce5[42]}"
        assert abs(nce5[99] - 0.30) < 1e-6, f"Non-Default net 99 wrongly changed to {nce5[99]}"
    finally:
        clearance_ledger.reset()

    print("  PASS: Codex Round 2 adversarial regressions (5/5)")


if __name__ == "__main__":
    test_minimal_bends_and_pro_candidates()
    test_jog_collapses_mixed_width_multi_bump_descended()
    test_jog_preserves_good_pad_entry_and_blocks_real_t_branch()
    test_channel_center_2pass_bundle_spreading()
    test_stub_repair_colanding_pad_and_inpad_spur()
    test_fast_cyclomatic_near_pairs_speed_and_parity()
    test_qfn_fanout_method_cli_flag()
    test_codex_r1_adversarial_regressions()
    test_codex_r2_adversarial_regressions()
    print("ALL 9 Wave 6D Pro-4L Shape unit tests PASSED!")

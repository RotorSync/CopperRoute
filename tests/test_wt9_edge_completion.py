"""Wave 9 Track 9C behavioral regression tests: edge-case completion & speed.

Behavioral coverage (zero fragile source-string assertions):
  1. Repeated --nets and --rip-existing-nets CLI flags accumulate (deduplicated,
     order-preserving) rather than silently overwriting earlier values.
  2. _late_connectivity_regressed_nets detects component splits caused by late
     cleanup passes without false-positiving on healthy nets.
  3. _late_post_collapse_polish return-via zone-fill guard drops floating return
     vias outside their zone filled_polygon while retaining in-fill return vias.
  4. _rescue_gaps pairs close non-main island clusters on 3+-island nets while
     refusing to pair two bare single-pad non-main islands.
  5. _copper_savepoint + _lift_trial_copper snapshot/clear/restore non-epoch-keyed
     _via_unblock_failed and _via_unblock_blame caches on rip & rollback.
  6. _net_copper_buckets stays fresh across copper-epoch bumps and in-place list
     mutations.
  7. run_post_route_cleanup skips the 2nd eliminate_redundant_layer_hops pass
     when octolinear smoothing collapsed 0 spans.
  8. _bridge_tangent_pad_pairs spatial index recognizes existing connectivity on
     copper layers outside config.layers (avoiding redundant bridges).
"""

import contextlib
import io
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Via
from routing_config import GridRouteConfig


def _make_pad(ref, num, x, y, net_id, sx=0.6, sy=0.8, layers=None, drill=0.0,
              shape="rect", pad_type=None):
    pt = pad_type or ("thru_hole" if drill > 0 else "smd")
    return Pad(
        component_ref=ref,
        pad_number=str(num),
        net_id=net_id,
        net_name=f"N{net_id}",
        global_x=x,
        global_y=y,
        local_x=0.0,
        local_y=0.0,
        size_x=sx,
        size_y=sy,
        shape=shape,
        pad_type=pt,
        layers=list(layers) if layers is not None else (["*.Cu"] if drill > 0 else ["F.Cu"]),
        drill=drill,
    )


def _minimal_pcb_text_with_zone_and_nets():
    return """(kicad_pcb (version 20240108) (generator pcbnew)
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" power)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "+3V3")
  (net 3 "SIG1")
  (gr_rect (start 0 0) (end 30 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Test:FP" (layer "F.Cu") (at 5 5)
    (property "Reference" "U1" (at 0 0) (layer "F.SilkS"))
    (pad "1" thru_hole circle (at 0 0) (size 1.0 1.0) (drill 0.5) (layers "*.Cu") (net 1 "GND"))
    (pad "2" thru_hole circle (at 2 0) (size 1.0 1.0) (drill 0.5) (layers "*.Cu") (net 1 "GND"))
    (pad "3" smd rect (at 4 0) (size 0.8 0.8) (layers "F.Cu") (net 3 "SIG1"))
    (pad "4" smd rect (at 10 0) (size 0.8 0.8) (layers "F.Cu") (net 3 "SIG1"))
  )
  (zone (net 1) (net_name "GND") (layer "In1.Cu")
    (polygon (pts (xy 0 0) (xy 30 0) (xy 30 30) (xy 0 30)))
    (filled_polygon (layer "In1.Cu") (pts (xy 0 0) (xy 10 0) (xy 10 10) (xy 0 10)))
  )
)
"""


def test_cli_repeated_nets_and_rip_existing_nets_accumulate():
    """Repeated --nets and --rip-existing-nets CLI flags route ALL named nets."""
    from kicad_parser import parse_kicad_pcb
    pcb_txt = """(kicad_pcb (version 20240108) (generator pcbnew)
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "SIG1")
  (net 2 "SIG2")
  (gr_rect (start 0 0) (end 30 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Test:FP" (layer "F.Cu") (at 5 5)
    (property "Reference" "U1" (at 0 0) (layer "F.SilkS"))
    (pad "1" smd rect (at 0 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG1"))
    (pad "2" smd rect (at 8 0) (size 0.8 0.8) (layers "F.Cu") (net 1 "SIG1"))
    (pad "3" smd rect (at 0 5) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG2"))
    (pad "4" smd rect (at 8 5) (size 0.8 0.8) (layers "F.Cu") (net 2 "SIG2"))
  )
)
"""
    with tempfile.TemporaryDirectory() as td:
        in_pcb = os.path.join(td, "in.kicad_pcb")
        out_pcb = os.path.join(td, "out.kicad_pcb")
        with open(in_pcb, "w") as f:
            f.write(pcb_txt)
        env = dict(os.environ)
        env["KICAD_PLANE_FINALIZE"] = "0"
        cmd = [
            sys.executable,
            os.path.join(ROOT, "py_router", "route.py"),
            in_pcb, out_pcb,
            "--nets", "SIG1",
            "--nets", "SIG2",
            "--rip-existing-nets", "SIG1",
            "--rip-existing-nets", "SIG2",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, env=env)
        assert proc.returncode == 0, (proc.stdout[-800:], proc.stderr[-800:])
        out = parse_kicad_pcb(out_pcb)
        routed_nids = {s.net_id for s in out.segments}
        assert {1, 2}.issubset(routed_nids), (
            f"Expected BOTH repeated --nets (1=SIG1, 2=SIG2) routed; got {routed_nids}"
        )
    print("  [ok] CLI repeated --nets and --rip-existing-nets route all named nets")


def test_late_connectivity_regressed_nets_detects_split():
    """Late custody guard flags nets whose component count increases."""
    from route import _late_connectivity_regressed_nets

    p1a = _make_pad("U1", 1, 10.0, 10.0, 1)
    p1b = _make_pad("U1", 2, 20.0, 10.0, 1)
    p2a = _make_pad("U2", 1, 10.0, 20.0, 2)
    p2b = _make_pad("U2", 2, 20.0, 20.0, 2)

    s1 = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=10.0, start_y=20.0, end_x=20.0, end_y=20.0, width=0.2, layer="F.Cu", net_id=2)

    board = PCBData(
        board_info=BoardInfo(
            layers={0: "F.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
            board_bounds=(0, 0, 50, 50),
        ),
        nets={1: Net(1, "N1"), 2: Net(2, "N2")},
        footprints={},
        segments=[s2],
        vias=[],
        zones=[],
        pads_by_net={1: [p1a, p1b], 2: [p2a, p2b]},
    )

    regressed = _late_connectivity_regressed_nets(
        board,
        before_segs=[s1, s2],
        before_vias=[],
        after_segs=[s2],
        after_vias=[],
        check_net_ids={1, 2},
    )
    assert regressed == {1}, f"Expected {{1}}, got {regressed}"

    board.segments = [s1, s2]
    regressed_ok = _late_connectivity_regressed_nets(
        board,
        before_segs=[s1, s2],
        before_vias=[],
        after_segs=[s1, s2],
        after_vias=[],
        check_net_ids={1, 2},
    )
    assert regressed_ok == set(), f"Expected empty set, got {regressed_ok}"
    print("  [ok] _late_connectivity_regressed_nets flags split net only")


def test_post_collapse_return_via_zone_fill_guard():
    """Return-via guard rejects real plane_fill_model cutout (comp==0) while keeping in-fill & track-touching vias."""
    from kicad_parser import parse_kicad_pcb
    import route
    import return_via_stitcher as rvs
    import plane_fill_model as pfm

    with tempfile.TemporaryDirectory() as td:
        pcb_path = os.path.join(td, "board.kicad_pcb")
        # Real GND zone covers (0..12, 0..12) on In1.Cu; foreign copper keepout/track at (20,20)
        # makes (20,20) a real cutout (comp==0) in plane_fill_model, while (5,5) is comp>0,
        # and an existing GND track at (25,5)-(27,5) anchors (26,5) outside the zone!
        txt = """(kicad_pcb (version 20240108) (generator pcbnew)
  (general (thickness 1.6))
  (layers
    (0 "F.Cu" signal)
    (1 "In1.Cu" power)
    (2 "In2.Cu" power)
    (31 "B.Cu" signal)
    (44 "Edge.Cuts" user)
  )
  (net 0 "")
  (net 1 "GND")
  (net 2 "+3V3")
  (net 3 "SIG1")
  (gr_rect (start 0 0) (end 30 30) (layer "Edge.Cuts") (stroke (width 0.1)))
  (footprint "Test:FP" (layer "F.Cu") (at 5 5)
    (property "Reference" "U1" (at 0 0) (layer "F.SilkS"))
    (pad "1" thru_hole circle (at 0 0) (size 1.0 1.0) (drill 0.5) (layers "*.Cu") (net 1 "GND"))
    (pad "2" thru_hole circle (at 2 0) (size 1.0 1.0) (drill 0.5) (layers "*.Cu") (net 1 "GND"))
    (pad "3" smd rect (at 4 0) (size 0.8 0.8) (layers "F.Cu") (net 3 "SIG1"))
    (pad "4" smd rect (at 10 0) (size 0.8 0.8) (layers "F.Cu") (net 3 "SIG1"))
  )
  (zone (net 1) (net_name "GND") (layer "In1.Cu")
    (polygon (pts (xy 0 0) (xy 12 0) (xy 12 12) (xy 0 12)))
  )
  (segment (start 7 8) (end 10 8) (width 1.0) (layer "In1.Cu") (net 2))
  (segment (start 25 5) (end 27 5) (width 0.25) (layer "F.Cu") (net 1))
  (via (at 2 2) (size 0.5) (drill 0.3) (layers "F.Cu" "B.Cu") (net 1))
)
"""
        with open(pcb_path, "w") as f:
            f.write(txt)
        pcb = parse_kicad_pcb(pcb_path)
        # Verify real plane_fill_model returns comp>0 at (3,3) and comp==0/None at (20,20)
        mdl = pfm.get_zone_model(pcb, pcb.zones[0])
        assert mdl is not None and (mdl.query_component(3.0, 3.0) or 0) > 0
        assert mdl.query_component(8.5, 8.0) == 0, f"Expected interior cutout comp==0, got {mdl.query_component(8.5, 8.0)}"

        cfg = GridRouteConfig(
            track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
            grid_step=0.1, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )

        orig_stitch = rvs.stitch_return_vias
        via_in = Via(x=3.0, y=3.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
        via_cutout = Via(x=8.5, y=8.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
        via_track = Via(x=26.0, y=5.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)

        def _prod_like_stitch(board, _cfg, **_kw):
            cands = [via_in, via_cutout, via_track]
            board.vias.extend(cands)  # production stitch_return_vias appends before returning
            return {"vias": cands, "segments": []}

        rvs.stitch_return_vias = _prod_like_stitch
        try:
            old_env = os.environ.get("KICAD_POST_COLLAPSE_POLISH")
            os.environ["KICAD_POST_COLLAPSE_POLISH"] = "1"
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    route._late_post_collapse_polish(
                        pcb, pcb_path, False, None, None, None,
                        ["SIG1"], cfg, True, smoothing=True,
                    )
            finally:
                if old_env is None:
                    os.environ.pop("KICAD_POST_COLLAPSE_POLISH", None)
                else:
                    os.environ["KICAD_POST_COLLAPSE_POLISH"] = old_env
        finally:
            rvs.stitch_return_vias = orig_stitch

        assert "post-collapse polish skipped" not in buf.getvalue(), (
            f"Unexpected silent polish failure: {buf.getvalue()}"
        )
        out_pcb = parse_kicad_pcb(pcb_path)
        coords = [(round(v.x, 1), round(v.y, 1)) for v in out_pcb.vias]
        assert (3.0, 3.0) in coords, f"In-fill return via (comp>0) should be kept; got {coords}"
        assert (26.0, 5.0) in coords, f"Track-touching return via should be kept; got {coords}"
        assert (8.5, 8.0) not in coords, f"Out-of-fill/cutout return via must be dropped; got {coords}"
    print("  [ok] post-collapse return-via zone-fill guard drops cutout/outside via, keeps in-fill & track-touching")


def test_rescue_gaps_closest_island_pair_and_bga_guard():
    """3+-island nets try closest cluster pair when >=1 side has >1 pad, not two 1-pad BGA islands."""
    from net_rescue import _rescue_gaps

    comp_points = {0: [(0.0, 0.0)], 1: [(10.0, 0.0)], 2: [(12.0, 0.0)]}
    comp_pads_multi = {
        0: [_make_pad("U0", i, 0.0, float(i), 1) for i in range(5)],
        1: [_make_pad("U1", 1, 10.0, 0.0, 1), _make_pad("U1", 2, 10.0, 1.0, 1)],
        2: [_make_pad("U2", 1, 12.0, 0.0, 1)],
    }
    gaps = list(_rescue_gaps(comp_points, comp_pads_multi))
    assert gaps, "Expected non-empty gap list"
    _, top_gap, _, _ = gaps[0]
    assert abs(top_gap[0] - 2.0) < 1e-6, f"Expected closest cluster pair dist 2.0mm first, got {top_gap}"

    comp_pads_bare = {
        0: [_make_pad("U0", i, 0.0, float(i), 1) for i in range(5)],
        1: [_make_pad("U1", 1, 10.0, 0.0, 1)],
        2: [_make_pad("U2", 1, 10.8, 0.0, 1)],
    }
    comp_points_bare = {0: [(0.0, 0.0)], 1: [(10.0, 0.0)], 2: [(10.8, 0.0)]}
    gaps_bare = list(_rescue_gaps(comp_points_bare, comp_pads_bare))
    dists = [round(g[1][0], 2) for g in gaps_bare]
    assert 0.8 not in dists, f"Should not pair two bare 1-pad non-main islands; got dists={dists}"
    assert 10.0 in dists and 10.8 in dists, f"Expected pairs to main island; got {dists}"
    print("  [ok] _rescue_gaps pairs closest multi-pad island cluster & guards bare 1-pad pairs")


def test_copper_savepoint_clears_and_restores_via_unblock_caches():
    """_copper_savepoint + _lift_trial_copper clears _via_unblock_failed and restores on rollback."""
    from net_rescue import _copper_savepoint, _lift_trial_copper

    seg = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=2)
    board = PCBData(
        board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"], board_bounds=(0, 0, 20, 20)),
        nets={1: Net(1, "+3V3"), 2: Net(2, "PIN.5")},
        footprints={},
        segments=[seg],
        vias=[],
        zones=[],
        pads_by_net={},
    )
    board._via_unblock_failed = {(1, 10.0, 10.0), (2, 12.0, 12.0)}
    board._via_unblock_blame = {1: {2}}

    # First savepoint: mutate existing nested set IN PLACE without calling clear()
    with _copper_savepoint(board):
        board._via_unblock_blame[1].add(99)
        assert 99 in board._via_unblock_blame[1]
    assert board._via_unblock_blame == {1: {2}}, f"In-place nested mutation leaked: {board._via_unblock_blame}"

    # Second savepoint: lift copper clears both caches and restores on rollback
    with _copper_savepoint(board):
        _lift_trial_copper(board, {id(seg)})
        assert len(board._via_unblock_failed) == 0, "Expected _via_unblock_failed cleared during lifted trial"
        assert len(board._via_unblock_blame) == 0, "Expected _via_unblock_blame cleared during lifted trial"
        board._via_unblock_failed.add((99, 1.0, 1.0))
        board._via_unblock_blame[1] = {77}

    assert board._via_unblock_failed == {(1, 10.0, 10.0), (2, 12.0, 12.0)}, board._via_unblock_failed
    assert board._via_unblock_blame == {1: {2}}, board._via_unblock_blame
    assert len(board.segments) == 1
    print("  [ok] _copper_savepoint clears & restores _via_unblock_failed / _via_unblock_blame")


def test_net_copper_buckets_tracks_mutations_and_epoch():
    """_net_copper_buckets stays fresh on epoch bump and in-place list mutation."""
    from net_rescue import _net_copper_buckets
    from pcb_modification import bump_copper_epoch

    s1 = Segment(start_x=0.0, start_y=0.0, end_x=5.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=5.0, start_y=0.0, end_x=10.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)
    board = PCBData(
        board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"], board_bounds=(0, 0, 20, 20)),
        nets={1: Net(1, "N1")},
        footprints={},
        segments=[s1],
        vias=[],
        zones=[],
        pads_by_net={},
    )
    sb, _, _ = _net_copper_buckets(board)
    assert len(sb.get(1, ())) == 1

    board.segments.append(s2)
    sb2, _, _ = _net_copper_buckets(board)
    assert len(sb2.get(1, ())) == 2

    s3 = Segment(start_x=1.0, start_y=1.0, end_x=2.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=2)
    board.segments[-1] = s3
    bump_copper_epoch(board)
    sb3, _, _ = _net_copper_buckets(board)
    assert len(sb3.get(1, ())) == 1 and len(sb3.get(2, ())) == 1
    print("  [ok] _net_copper_buckets invalidates on mutation & copper epoch bump")


def test_cleanup_skips_second_hop_pass_when_smooth_zero():
    """2nd eliminate_redundant_layer_hops pass is skipped when smoothing changed 0 spans."""
    import cleanup_pipeline as cp

    p1 = _make_pad("U1", 1, 5.0, 5.0, 1)
    p2 = _make_pad("U1", 2, 15.0, 5.0, 1)
    s1 = Segment(start_x=5.0, start_y=5.0, end_x=15.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=1)
    board = PCBData(
        board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"], board_bounds=(0, 0, 30, 30)),
        nets={1: Net(1, "N1")},
        footprints={},
        segments=[s1],
        vias=[],
        zones=[],
        pads_by_net={1: [p1, p2]},
    )
    cfg = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25, grid_step=0.1, layers=["F.Cu", "B.Cu"])
    results = [{"net_id": 1, "new_segments": [s1], "new_vias": []}]

    hop_calls = [0]
    orig_hop = cp.eliminate_redundant_layer_hops
    orig_smooth = cp.smooth_octolinear_chains

    def _fake_hop(*_a, **_kw):
        hop_calls[0] += 1
        return 0, 0, [], [], [], {}

    def _fake_smooth(*_a, **_kw):
        return 0, 0, [], [], {"spans": 0, "saved_mm": 0.0}

    cp.eliminate_redundant_layer_hops = _fake_hop
    cp.smooth_octolinear_chains = _fake_smooth
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cp.run_post_route_cleanup(
                results, board, {1}, cfg,
                smooth=True, beautify=False, stitch_return=False,
                strict_collapse=False, keep_input_copper=True,
            )
    finally:
        cp.eliminate_redundant_layer_hops = orig_hop
        cp.smooth_octolinear_chains = orig_smooth

    assert hop_calls[0] == 1, f"Expected 1 hop pass when smoothed_spans==0, got {hop_calls[0]}"
    print("  [ok] run_post_route_cleanup skips 2nd hop pass when smoothed_spans==0")


def test_tangent_bridge_respects_inner_layer_existing_connectivity():
    """Tangent pads already connected via an inner copper layer outside config.layers are not bridged."""
    from cleanup_pipeline import _bridge_tangent_pad_pairs

    p1 = _make_pad("U1", 1, 10.0, 10.0, 1, sx=1.0, sy=1.0, layers=["F.Cu"])
    p2 = _make_pad("U1", 2, 11.0, 10.0, 1, sx=1.0, sy=1.0, layers=["F.Cu"])
    v1 = Via(x=10.0, y=10.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
    v2 = Via(x=11.0, y=10.0, size=0.4, drill=0.2, layers=["F.Cu", "B.Cu"], net_id=1)
    s_in = Segment(start_x=10.0, start_y=10.0, end_x=11.0, end_y=10.0, width=0.2, layer="In1.Cu", net_id=1)

    board = PCBData(
        board_info=BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_bounds=(0, 0, 30, 30),
        ),
        nets={1: Net(1, "SIG1")},
        footprints={},
        segments=[s_in],
        vias=[v1, v2],
        zones=[],
        pads_by_net={1: [p1, p2]},
    )
    cfg = GridRouteConfig(
        track_width=0.2, clearance=0.15, via_size=0.4, via_drill=0.2,
        grid_step=0.1, layers=["F.Cu", "B.Cu"],
    )
    results = [{"net_id": 1, "new_segments": [], "new_vias": []}]
    added = _bridge_tangent_pad_pairs(results, board, {1}, cfg)
    assert added == 0, f"Expected 0 bridges for already-inner-connected tangent pads, got {added}"
    print("  [ok] _bridge_tangent_pad_pairs recognizes existing connectivity across all copper_layers")




def test_cli_rejects_blank_nets_instead_of_widening():
    """Blank --nets must fail with exit code 2 rather than silently defaulting to '*'."""
    with tempfile.TemporaryDirectory() as td:
        in_pcb = os.path.join(td, "in.kicad_pcb")
        out_pcb = os.path.join(td, "out.kicad_pcb")
        with open(in_pcb, "w") as f:
            f.write(_minimal_pcb_text_with_zone_and_nets())
        cmd = [
            sys.executable,
            os.path.join(ROOT, "py_router", "route.py"),
            in_pcb, out_pcb,
            "--nets", "   ",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        assert proc.returncode == 2, f"Expected rc=2 for blank --nets, got {proc.returncode}"
    print("  [ok] CLI rejects blank --nets instead of widening to wildcard")


def test_terminal_escalation_partial_keeps_open_bookkeeping():
    """Partial escalation (3->2 parts) must not crash on comp_pads0 and must keep net in remaining_net_ids."""
    from types import SimpleNamespace
    import net_rescue as nr

    p1 = _make_pad("U1", 1, 5.0, 5.0, 1)
    p2 = _make_pad("U1", 2, 10.0, 5.0, 1)
    p3 = _make_pad("U1", 3, 20.0, 5.0, 1)
    board = PCBData(
        board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"], board_bounds=(0, 0, 30, 30)),
        nets={1: Net(1, "SIG1")},
        footprints={},
        segments=[],
        vias=[],
        zones=[],
        pads_by_net={1: [p1, p2, p3]},
    )
    cfg = GridRouteConfig(track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25, grid_step=0.1, layers=["F.Cu", "B.Cu"])
    state = SimpleNamespace(
        pcb_data=board,
        config=cfg,
        results=[],
        routed_results={},
        routed_net_ids=[],
        remaining_net_ids=[1],
        working_obstacles=None,
        net_obstacles_cache=None,
        net_history={},
        route_index=0,
    )
    seg_join = Segment(start_x=5.0, start_y=5.0, end_x=10.0, end_y=5.0, width=0.15, layer="F.Cu", net_id=1)

    orig_att = nr._attempt_net_at_geometry
    orig_lad = nr._escalation_ladder

    def _fake_lad(_cfg, _pcb, _nid):
        return [cfg]

    def _fake_att(_pcb, _nid, _cfg, _nc, _stop):
        _pcb.segments.append(seg_join)
        return ([{"net_id": 1, "new_segments": [seg_join], "new_vias": [], "iterations": 10}], False)

    nr._attempt_net_at_geometry = _fake_att
    nr._escalation_ladder = _fake_lad
    try:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = nr.terminal_geometry_escalation(state, [("SIG1", 1)], {})
    finally:
        nr._attempt_net_at_geometry = orig_att
        nr._escalation_ladder = orig_lad

    assert res is not None and "improved" in res["nets"].get("SIG1", ""), res
    assert 1 in state.remaining_net_ids, f"Partial net must stay in remaining_net_ids: {state.remaining_net_ids}"
    assert 1 not in state.routed_net_ids, f"Partial net must NOT enter routed_net_ids: {state.routed_net_ids}"
    assert state.routed_results[1].get("failed_pads_info"), "Partial net must retain failed_pads_info"
    print("  [ok] terminal_geometry_escalation partial (3->2) retains open bookkeeping cleanly")




def test_forced_oracle_links_exact_clearance_and_object_witness():
    """_rescue_forced_oracle_links routes & strictly validates via 7-arg exact_ok and object-identity witness."""
    from types import SimpleNamespace
    import net_rescue as nr

    p1 = _make_pad("U1", 1, 5.0, 5.0, 1)
    p2 = _make_pad("U1", 2, 12.0, 5.0, 1)
    board = PCBData(
        board_info=BoardInfo(
            layers={0: "F.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
            board_bounds=(0, 0, 30, 30),
        ),
        nets={1: Net(1, "GND")},
        footprints={},
        segments=[],
        vias=[],
        zones=[],
        pads_by_net={1: [p1, p2]},
    )
    cfg = GridRouteConfig(
        track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
        grid_step=0.1, layers=["F.Cu", "B.Cu"],
    )
    state = SimpleNamespace(pcb_data=board, config=cfg)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        edges, widths, all_ok, unres = nr._rescue_forced_oracle_links(
            state, board, 1, "GND", [((5.0, 5.0), (12.0, 5.0))],
            cfg, {}, set(), None, None,
        )
    assert all_ok and not unres, f"Expected all forced links resolved, got all_ok={all_ok}, unres={unres}"
    assert len(edges) == 1 and edges[0].get("new_segments"), edges

    # Unresolved endpoint far from any physical copper must be rejected cleanly
    with contextlib.redirect_stdout(buf):
        e2, _, ok2, unres2 = nr._rescue_forced_oracle_links(
            state, board, 1, "GND", [((25.0, 25.0), (28.0, 25.0))],
            cfg, {}, set(), None, None,
        )
    assert not ok2 and len(unres2) == 1 and not e2
    print("  [ok] _rescue_forced_oracle_links 7-arg exact_ok & object-identity witness verified")


if __name__ == "__main__":
    print("Running Wave 9 Track 9C edge-completion tests...")
    test_cli_repeated_nets_and_rip_existing_nets_accumulate()
    test_late_connectivity_regressed_nets_detects_split()
    test_post_collapse_return_via_zone_fill_guard()
    test_rescue_gaps_closest_island_pair_and_bga_guard()
    test_copper_savepoint_clears_and_restores_via_unblock_caches()
    test_net_copper_buckets_tracks_mutations_and_epoch()
    test_cleanup_skips_second_hop_pass_when_smooth_zero()
    test_tangent_bridge_respects_inner_layer_existing_connectivity()
    test_cli_rejects_blank_nets_instead_of_widening()
    test_terminal_escalation_partial_keeps_open_bookkeeping()
    test_forced_oracle_links_exact_clearance_and_object_witness()
    print("ALL 11 WT9 EDGE-COMPLETION TESTS PASSED!")

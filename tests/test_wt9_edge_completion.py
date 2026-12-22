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
    """Floating return vias outside filled_polygon are dropped; in-fill kept."""
    from kicad_parser import parse_kicad_pcb
    import route
    import return_via_stitcher as rvs

    with tempfile.TemporaryDirectory() as td:
        pcb_path = os.path.join(td, "board.kicad_pcb")
        with open(pcb_path, "w") as f:
            f.write(_minimal_pcb_text_with_zone_and_nets())
        pcb = parse_kicad_pcb(pcb_path)
        cfg = GridRouteConfig(
            track_width=0.2, clearance=0.15, via_size=0.45, via_drill=0.25,
            grid_step=0.1, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        )

        orig_stitch = rvs.stitch_return_vias
        via_in = Via(x=5.0, y=5.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
        via_out = Via(x=20.0, y=20.0, size=0.45, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)

        def _fake_stitch(board, _cfg, **_kw):
            return {"vias": [via_in, via_out], "segments": []}

        rvs.stitch_return_vias = _fake_stitch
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

        out_pcb = parse_kicad_pcb(pcb_path)
        coords = [(round(v.x, 1), round(v.y, 1)) for v in out_pcb.vias]
        assert (5.0, 5.0) in coords, f"In-fill return via should be kept; got {coords}"
        assert (20.0, 20.0) not in coords, f"Floating out-of-fill via should be dropped; got {coords}"
    print("  [ok] post-collapse return-via zone-fill guard drops floating via, keeps in-fill")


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

    with _copper_savepoint(board):
        _lift_trial_copper(board, {id(seg)})
        assert len(board._via_unblock_failed) == 0, "Expected _via_unblock_failed cleared during lifted trial"
        assert len(board._via_unblock_blame) == 0, "Expected _via_unblock_blame cleared during lifted trial"
        board._via_unblock_failed.add((99, 1.0, 1.0))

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
    print("ALL 8 WT9 EDGE-COMPLETION TESTS PASSED!")

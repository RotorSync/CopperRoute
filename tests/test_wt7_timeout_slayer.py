#!/usr/bin/env python3
"""Unit tests for Wave 7B Timeout Slayer & Big-Board Speed optimizations."""
import os
import sys
import time
from types import SimpleNamespace

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "py_router"))

from kicad_parser import PCBData, BoardInfo, Footprint, Pad, Segment, Via, Net
from routing_config import GridRouteConfig


def _make_pad(ref, num, x, y, net_id, sx=1.0, sy=1.0, layers=("F.Cu",), drill=0.0):
    return Pad(
        global_x=x, global_y=y, local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy, shape="rect", pad_type="thru_hole" if drill > 0 else "smd",
        layers=list(layers), net_id=net_id, net_name=f"N{net_id}",
        pad_number=str(num), component_ref=ref, drill=drill,
    )


def test_scope_config_net_vias():
    from net_rescue import _scope_config_net_vias
    cfg = GridRouteConfig(
        track_width=0.25, clearance=0.2, via_size=0.75, via_drill=0.4,
        grid_step=0.1, layers=["F.Cu", "B.Cu"],
        net_via_sizes={1: (1.6, 0.8), 2: (1.2, 0.6), 3: (0.9, 0.45)},
    )
    c1 = _scope_config_net_vias(cfg, 1)
    assert c1.net_via_sizes == {1: (1.6, 0.8)}, c1.net_via_sizes
    c99 = _scope_config_net_vias(cfg, 99)
    assert c99.net_via_sizes == {}, c99.net_via_sizes
    # Already scoped returns unchanged
    c1_again = _scope_config_net_vias(c1, 1)
    assert c1_again is c1
    print("  [ok] _scope_config_net_vias isolates single-net via rungs")


def test_window_is_strictly_interior():
    from net_rescue import _window_is_strictly_interior, _interior_map_board
    # 100x100 polygon outline
    outline = [(0.0, 0.0), (100.0, 0.0), (100.0, 100.0), (0.0, 100.0)]
    cutout = [(45.0, 45.0), (55.0, 45.0), (55.0, 55.0), (45.0, 55.0)]
    pcb = SimpleNamespace(
        board_info=SimpleNamespace(
            board_bounds=(0.0, 0.0, 100.0, 100.0),
            board_outlines=[outline],
            board_outline=outline,
            board_cutouts=[cutout],
            board_edge_contours=[],
        )
    )
    # Interior window far from outline and cutout
    win_ok = SimpleNamespace(
        board_info=SimpleNamespace(
            board_bounds=(15.0, 15.0, 30.0, 30.0),
            board_outlines=[outline],
            board_outline=outline,
            board_cutouts=[cutout],
            board_edge_contours=[],
        )
    )
    assert _window_is_strictly_interior(pcb, win_ok, 1.0) is True
    mb = _interior_map_board(win_ok, 1.0)
    assert mb.board_info.board_outlines == []
    assert mb.board_info.board_bounds == (14.0, 14.0, 31.0, 31.0)
    # Original window untouched
    assert win_ok.board_info.board_bounds == (15.0, 15.0, 30.0, 30.0)

    # Window near board edge -> False
    win_edge = SimpleNamespace(board_info=SimpleNamespace(board_bounds=(0.5, 15.0, 20.0, 30.0)))
    assert _window_is_strictly_interior(pcb, win_edge, 1.0) is False

    # Window overlapping cutout -> False
    win_cut = SimpleNamespace(board_info=SimpleNamespace(board_bounds=(40.0, 40.0, 50.0, 50.0)))
    assert _window_is_strictly_interior(pcb, win_cut, 1.0) is False

    # Window completely outside polygon -> False
    win_out = SimpleNamespace(board_info=SimpleNamespace(board_bounds=(120.0, 120.0, 130.0, 130.0)))
    assert _window_is_strictly_interior(pcb, win_out, 1.0) is False
    print("  [ok] _window_is_strictly_interior & _interior_map_board Jordan-curve exactness")


def test_fast_ladder_reduces_rungs():
    from net_rescue import _rescue_rungs
    pcb = PCBData(
        board_info=BoardInfo(layers={0: "F.Cu", 31: "B.Cu"}, copper_layers=["F.Cu", "B.Cu"], board_bounds=(0, 0, 50, 50)),
        nets={1: Net(1, "SIG1")},
        footprints={},
        segments=[],
        vias=[],
        zones=[],
        pads_by_net={1: [_make_pad("U1", 1, 10, 10, 1), _make_pad("U2", 1, 20, 10, 1)]},
    )
    cfg = GridRouteConfig(
        track_width=0.25, clearance=0.2, via_size=0.75, via_drill=0.4,
        grid_step=0.1, layers=["F.Cu", "B.Cu"],
        net_via_sizes={2: (1.6, 0.8)},
    )
    full = list(_rescue_rungs(cfg, 0.025, pcb, 1, fast_ladder=False))
    fast = list(_rescue_rungs(cfg, 0.025, pcb, 1, fast_ladder=True))
    assert len(fast) < len(full), (len(fast), len(full))
    # Both keep nominal rung 0 and tightest via floor rung, and scope out foreign net_via_sizes
    assert fast[0].clearance == full[0].clearance
    assert fast[-1].via_size == full[-1].via_size
    assert all(not r.net_via_sizes for r in full)
    assert all(not r.net_via_sizes for r in fast)
    print(f"  [ok] _rescue_rungs fast_ladder reduces rungs ({len(full)} -> {len(fast)}) and scopes net_via_sizes")


def test_local_splice_preserves_connectivity():
    from beautify_stub_repair import _local_splice_preserves_connectivity
    # Replacing a 2-segment crooked stub from A(0,0) -> (1,0.2) -> C(2,0) with straight A(0,0) -> C(2,0)
    trunk = Segment(start_x=-5.0, start_y=0.0, end_x=0.0, end_y=0.0, width=0.5, layer="F.Cu", net_id=1)
    rem = [
        Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.2, width=0.5, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=0.2, end_x=2.0, end_y=0.0, width=0.5, layer="F.Cu", net_id=1),
    ]
    add_ok = [Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.5, layer="F.Cu", net_id=1)]
    p_end = _make_pad("R1", 1, 2.0, 0.0, 1, sx=0.8, sy=0.8)
    assert _local_splice_preserves_connectivity(
        rem, add_ok, "F.Cu", [trunk], [p_end], [], None, ["F.Cu", "B.Cu"]
    ) is True

    # If an extra mid-span pad sat at (1.0, 0.2) that rem touched but add_ok misses -> must return False
    p_mid = _make_pad("TP1", 1, 1.0, 0.2, 1, sx=0.4, sy=0.4)
    # Use smaller track width so add_ok at y=0 does not overlap p_mid at (1, 0.5)
    rem2 = [
        Segment(start_x=0.0, start_y=0.0, end_x=1.0, end_y=0.8, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=1.0, start_y=0.8, end_x=2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    add_miss = [Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1)]
    p_mid2 = _make_pad("TP2", 1, 1.0, 0.8, 1, sx=0.4, sy=0.4)
    assert _local_splice_preserves_connectivity(
        rem2, add_miss, "F.Cu", [trunk], [p_end, p_mid2], [], None, ["F.Cu", "B.Cu"]
    ) is False

    # Disconnected add_segs -> False
    add_disc = [
        Segment(start_x=0.0, start_y=0.0, end_x=0.5, end_y=0.0, width=0.5, layer="F.Cu", net_id=1),
        Segment(start_x=1.5, start_y=0.0, end_x=2.0, end_y=0.0, width=0.5, layer="F.Cu", net_id=1),
    ]
    assert _local_splice_preserves_connectivity(
        rem, add_disc, "F.Cu", [trunk], [p_end], [], None, ["F.Cu", "B.Cu"]
    ) is False

    # Zones present -> conservatively returns False (falls back to cnc())
    assert _local_splice_preserves_connectivity(
        rem, add_ok, "F.Cu", [trunk], [p_end], [], [SimpleNamespace(net_id=1)], ["F.Cu", "B.Cu"]
    ) is False
    print("  [ok] _local_splice_preserves_connectivity soundness checks passed")


def test_giant_whole_net_rip_guard():
    from phase3_routing import _is_giant_whole_net_rip
    pcb = SimpleNamespace(
        pads_by_net={
            1: [object()] * 150,  # Giant GND rail
            2: [object()] * 4,    # Small signal net
            3: [object()] * 10,   # Medium net
        }
    )
    routed_results = {
        1: {"new_segments": [object()] * 300},
        2: {"new_segments": [object()] * 6},
        3: {"new_segments": [object()] * 20},
    }
    # Small net whole-net ripping giant GND -> blocked (True)
    assert _is_giant_whole_net_rip(pcb, routed_results, 1, 2, 0, None) is True
    # Leg-rip (only_segments provided) -> allowed (False)
    assert _is_giant_whole_net_rip(pcb, routed_results, 1, 2, 0, [object()]) is False
    # Normal small/medium blocker -> allowed (False)
    assert _is_giant_whole_net_rip(pcb, routed_results, 3, 2, 0, None) is False
    # Nested cascade (reroute_depth >= 1) ripping giant net -> blocked (True)
    assert _is_giant_whole_net_rip(pcb, routed_results, 1, 1, 1, None) is True
    print("  [ok] _is_giant_whole_net_rip guards giant rails while preserving normal & leg rips")


def test_terminal_escalation_budget_kwargs():
    import inspect
    from net_rescue import terminal_geometry_escalation
    from cleanup_pipeline import run_post_route_cleanup
    sig_esc = inspect.signature(terminal_geometry_escalation)
    assert "pass_budget_s" in sig_esc.parameters
    assert "per_net_budget_s" in sig_esc.parameters
    sig_cln = inspect.signature(run_post_route_cleanup)
    assert "beautify" in sig_cln.parameters
    assert sig_cln.parameters["beautify"].default is True
    print("  [ok] terminal_geometry_escalation & run_post_route_cleanup budget/beautify signatures OK")


def test_codex_r1_regressions():
    from beautify_stub_repair import _local_splice_preserves_connectivity
    from check_connected import check_net_connectivity
    from net_rescue import _fence_window
    import inspect

    # Codex R1 P1 #1: 0.08mm round pad, 0.04mm track, endpoint offset (0.095, 0.095)
    # check_net_connectivity credits axis-wise tolerance=0.10mm; moving the endpoint
    # away MUST cause _local_splice_preserves_connectivity to return False!
    tiny_pad = Pad(
        global_x=0.0, global_y=0.0, local_x=0.0, local_y=0.0,
        size_x=0.08, size_y=0.08, shape="circle", pad_type="smd",
        layers=["F.Cu"], net_id=1, net_name="N1", pad_number="1",
        component_ref="U1", drill=0.0,
    )
    anchor_pad = _make_pad("U2", 1, 2.0, 0.0, 1, sx=0.5, sy=0.5)
    rem = [Segment(start_x=0.095, start_y=0.095, end_x=2.0, end_y=0.0, width=0.04, layer="F.Cu", net_id=1)]
    add_away = [Segment(start_x=0.5, start_y=0.5, end_x=2.0, end_y=0.0, width=0.04, layer="F.Cu", net_id=1)]
    before = check_net_connectivity(1, rem, [], [tiny_pad, anchor_pad], None)
    after = check_net_connectivity(1, add_away, [], [tiny_pad, anchor_pad], None)
    assert before["num_components"] == 1 and after["num_components"] == 2
    assert _local_splice_preserves_connectivity(
        rem, add_away, "F.Cu", [], [tiny_pad, anchor_pad], [], None, ["F.Cu", "B.Cu"]
    ) is False

    # Codex R1 P2 #5: _fence_window exposes force=True for rectangular interior windows
    sig_fw = inspect.signature(_fence_window)
    assert "force" in sig_fw.parameters
    assert sig_fw.parameters["force"].default is False

    # Codex R1 P2 #8: _reroute_phase3_ripped_nets accepts ripup_deadline
    from phase3_routing import _reroute_phase3_ripped_nets
    sig_rr = inspect.signature(_reroute_phase3_ripped_nets)
    assert "ripup_deadline" in sig_rr.parameters

    # Codex R2 P1: removed track passing through custom pad's center when copper polygon is offset
    offset_custom_pad = Pad(
        global_x=1.0, global_y=0.0, local_x=0.0, local_y=0.0,
        size_x=0.2, size_y=0.2, shape="custom", pad_type="smd",
        layers=["F.Cu"], net_id=1, net_name="N1", pad_number="2",
        component_ref="U3", drill=0.0,
        polygons=[[(1.8, 1.8), (2.2, 1.8), (2.2, 2.2), (1.8, 2.2)]],
    )
    rem_c = [Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.0, width=0.1, layer="F.Cu", net_id=1)]
    add_c = [Segment(start_x=0.0, start_y=0.0, end_x=2.0, end_y=0.5, width=0.1, layer="F.Cu", net_id=1)]
    assert _local_splice_preserves_connectivity(
        rem_c, add_c, "F.Cu", [], [offset_custom_pad, anchor_pad], [], None, ["F.Cu", "B.Cu"]
    ) is False

    # Codex R2 P2: _retry_victim_main_with_ripup accepts ripup_deadline
    from phase3_routing import _retry_victim_main_with_ripup
    assert "ripup_deadline" in inspect.signature(_retry_victim_main_with_ripup).parameters

    print("  [ok] Codex R1 + R2 adversarial regressions passed")


if __name__ == "__main__":
    test_scope_config_net_vias()
    test_window_is_strictly_interior()
    test_fast_ladder_reduces_rungs()
    test_local_splice_preserves_connectivity()
    test_giant_whole_net_rip_guard()
    test_terminal_escalation_budget_kwargs()
    test_codex_r1_regressions()
    print("\nALL WT7 TIMEOUT SLAYER UNIT TESTS PASSED!")



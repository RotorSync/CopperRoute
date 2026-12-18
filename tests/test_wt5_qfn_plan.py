#!/usr/bin/env python3
"""Wave 5A integration & unit tests: crate 0.28.0, QFN radial lattice fanout,
Rust negotiated congestion (plan_search + plan_together), and best_of.py arm.

    python3 tests/test_wt5_qfn_plan.py
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    ROOT,
    os.path.join(ROOT, "py_router"),
    os.path.join(ROOT, "py_tools"),
    os.path.join(ROOT, "awx"),
    os.path.join(ROOT, "rust_router"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import best_of
import grid_router
import plan_together
from kicad_parser import parse_kicad_pcb
from qfn_fanout.lattice_compat import (
    FilledCopperGate,
    on_own_plane_with_holes,
    zone_regions_with_keepouts,
)
from qfn_fanout.lattice_method import (
    DEFAULT_METHOD,
    FanoutSizes,
    fanout_qfn_lattice,
    plan_qfn_lattice,
    write_qfn_lattice,
)

RUN_ALL_FAST_OK = True


def test_version_and_rust_exports():
    assert grid_router.__version__ == "0.28.0", f"got {grid_router.__version__}"
    cargo_txt = open(os.path.join(ROOT, "rust_router", "Cargo.toml"), encoding="utf-8").read()
    assert 'version = "0.28.0"' in cargo_txt

    for sym in (
        "plan_search",
        "lattice_route",
        "LatticeState",
        "EndsKernel",
        "EndsNbhd",
        "cage_test",
        "far_cage_test",
    ):
        assert hasattr(grid_router, sym), f"missing upstream Rust export {sym}"

    for sym in (
        "GridObstacleMap",
        "ProximityField",
        "SpatialClearanceIndex",
        "GridRouter",
        "PoseRouter",
        "assert_balanced_sexpr_fast",
        "strip_segments_fast",
        "strip_vias_fast",
        "capsule_cells",
        "component_labels",
    ):
        assert hasattr(grid_router, sym), f"missing Wave 1-4 Rust export {sym}"
    print("  PASS: grid_router v0.28.0 metadata and all Rust exports verified")


def test_rust_plan_search_congestion_and_no_row_wrap():
    w, hgt, nl = 12, 7, 2
    n = w * hgt
    own = np.zeros(nl * n, dtype=np.int32)
    vown = np.zeros(n, dtype=np.int32)
    used = np.zeros(nl * n, dtype=np.int32)
    vused = np.zeros(n, dtype=np.int32)
    hist = np.zeros(nl * n, dtype=np.float64)
    vhist = np.zeros(n, dtype=np.float64)
    inz = np.ones(n, dtype=np.uint8)
    lc = [1.0, 1.0]

    src = [3 * w + 1]
    tgt = [3 * w + 10]
    txy = [(10, 3)]

    p_clean = grid_router.plan_search(
        own, vown, used, vused, hist, vhist, inz, lc,
        w, 1, 0.1, 1.0, 0.8, 0.5, src, tgt, txy, [], (0, 0, w - 1, hgt - 1)
    )
    assert p_clean is not None and p_clean[0] == src[0] and p_clean[-1] == tgt[0]
    assert all((c % n) // w == 3 for c in p_clean)

    for x in range(3, 9):
        cell = 3 * w + x
        used[cell] = 5
        hist[cell] = 20.0
    p_detour = grid_router.plan_search(
        own, vown, used, vused, hist, vhist, inz, lc,
        w, 1, 0.1, 1.0, 0.8, 2.0, src, tgt, txy, [], (0, 0, w - 1, hgt - 1)
    )
    assert p_detour is not None and p_detour[0] == src[0] and p_detour[-1] == tgt[0]
    assert p_detour != p_clean

    # Regression P2-7: unpadded 4-column grid must NEVER wrap (3,0)->(0,1) in one step
    w4, h4 = 4, 3
    n4 = w4 * h4
    p_edge = grid_router.plan_search(
        np.zeros(n4, dtype=np.int32),
        np.zeros(n4, dtype=np.int32),
        np.zeros(n4, dtype=np.int32),
        np.zeros(n4, dtype=np.int32),
        np.zeros(n4, dtype=np.float64),
        np.zeros(n4, dtype=np.float64),
        np.ones(n4, dtype=np.uint8),
        [1.0],
        w4, 1, 0.1, 1.0, 0.8, 0.5, [3], [4], [(0, 1)], [], (0, 0, w4 - 1, h4 - 1)
    )
    assert p_edge is not None and len(p_edge) >= 4, f"wrapped across row edge: {p_edge}"
    for a, b in zip(p_edge, p_edge[1:]):
        ax, ay = a % w4, a // w4
        bx, by = b % w4, b // w4
        assert abs(ax - bx) <= 1 and abs(ay - by) <= 1, f"non-adjacent step {(ax, ay)} -> {(bx, by)}"
    print(f"  PASS: grid_router.plan_search detour + no-row-wrap (edge steps={len(p_edge)-1})")


def test_qfn_radial_lattice_fanout_and_guards():
    assert DEFAULT_METHOD == "auto"
    board1 = os.path.join(ROOT, "kicad_files", "qfn_csi_underpad_diff.kicad_pcb")
    res1 = plan_qfn_lattice(board1, "U1", sizes=FanoutSizes(0.10, 0.10, 0.40, 0.20))
    assert res1.lanes_total == 4 and res1.lanes_routed == 4
    assert len(res1.no_way) == 0 and res1.clean
    assert len(res1.tracks) > 0 and len(res1.vias) > 0

    # Regression P1-9: parsed PCBData carries source_path so path vs object produce identical sizes
    pcb1 = parse_kicad_pcb(board1)
    res1_obj = plan_qfn_lattice(pcb1, "U1")
    res1_path = plan_qfn_lattice(board1, "U1")
    assert res1_obj.sizes == res1_path.sizes and res1_obj.grid_mm == res1_path.grid_mm

    with tempfile.TemporaryDirectory() as td:
        out1 = os.path.join(td, "qfn_out.kicad_pcb")
        # Plant a stale .kicad_dru at destination to verify clean sibling sync (P2-3)
        stale_dru = os.path.join(td, "qfn_out.kicad_dru")
        open(stale_dru, "w", encoding="utf-8").write("(version 1)\n")
        write_qfn_lattice(board1, out1, res1)
        assert os.path.isfile(out1)
        assert not os.path.isfile(stale_dru), "stale destination-only .kicad_dru should be removed"
        pcb_after = parse_kicad_pcb(out1)
        assert len(pcb_after.segments) >= len(pcb1.segments) + len(res1.tracks)
        assert len(pcb_after.vias) >= len(pcb1.vias) + len(res1.vias)

        # Regression P1-14: reject mismatched source board
        other_board = os.path.join(ROOT, "kicad_files", "watchy.kicad_pcb")
        bad_err = False
        try:
            write_qfn_lattice(other_board, os.path.join(td, "bad.kicad_pcb"), res1)
        except ValueError:
            bad_err = True
        assert bad_err, "write_qfn_lattice must reject mismatched source board"

    # Regression P1-11: hole-aware zone plane test
    sq = lambda lo, hi: [(lo, lo), (lo, hi), (hi, hi), (hi, lo)]
    fake_board = SimpleNamespace(
        zones=[SimpleNamespace(layer="F.Cu", polygon=sq(0, 10), holes=[sq(3, 7)], net_id=5, priority=0)],
        board_info=SimpleNamespace(keepouts=[]),
    )
    regs = zone_regions_with_keepouts(fake_board)
    assert on_own_plane_with_holes(regs, 5, (1.0, 1.0)) is True
    assert on_own_plane_with_holes(regs, 5, (5.0, 5.0)) is False, "must not credit pour inside central hole"

    # Regression P1-12: FilledCopperGate exact circle segment clearance
    gate = FilledCopperGate(SimpleNamespace(segments=[], footprints={}))
    circle_shape = SimpleNamespace(
        layer="F.Cu",
        _bbox=(-1.0, -1.0, 1.0, 1.0),
        members=[SimpleNamespace(width=0.0)],
        owner_ref=None,
        net_id=1,
        ring=[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)],
        circle=(0.0, 0.0, 1.0),
        contains=lambda x, y: (x * x + y * y) <= 1.0,
        boundary_distance=lambda x, y: abs((x * x + y * y) ** 0.5 - 1.0),
    )
    gate.shapes = [circle_shape]
    # Segment at y = 1.09, width = 0.0 -> distance 0.09 < 0.10 required
    assert gate.segment_hit(-0.2, 1.09, 0.2, 1.09, 0.0, "F.Cu", 2, 0.10) is circle_shape
    assert gate.segment_hit(-0.2, 1.15, 0.2, 1.15, 0.0, "F.Cu", 2, 0.10) is None

    # Larger 4-layer real board QFN/connector lattice
    board2 = os.path.join(ROOT, "kicad_files", "watchy.kicad_pcb")
    res2 = fanout_qfn_lattice(board2, "J3", sizes=FanoutSizes(0.10, 0.10, 0.40, 0.20))
    assert res2.lanes_total >= 10 and res2.lanes_routed == res2.lanes_total
    assert res2.clean
    print(
        f"  PASS: QFN lattice fanout + P1-9/11/12/14 guards "
        f"(U1: {res1.lanes_routed}/{res1.lanes_total}, J3: {res2.lanes_routed}/{res2.lanes_total})"
    )


def test_plan_together_parity_scope_and_flags():
    board = os.path.join(ROOT, "kicad_files", "sonde_u.kicad_pcb")
    planned_rs, rep_rs, _pcb, _cfg = plan_together.plan_board_copper(
        board, rounds=20, search="rust", verbose=False
    )
    planned_py, rep_py, _pcb2, _cfg2 = plan_together.plan_board_copper(
        board, rounds=20, search="py", verbose=False
    )
    assert len(planned_rs) >= 20
    assert set(planned_rs.keys()) == set(planned_py.keys())
    assert rep_rs["rounds"] == rep_py["rounds"]

    # Regression P1-1: scoped --nets must NEVER plan out-of-scope nets
    planned_scoped, rep_scoped, _, _ = plan_together.plan_board_copper(
        board, route_args=["--nets", "/CLK-D1"], rounds=20, search="rust"
    )
    assert len(planned_scoped) == 0 and rep_scoped["nets"] <= 1

    # Regression P1-3 & P2-4: signed layer costs + --flag=value parsing
    ov = plan_together._parse_flag_overrides([
        "--grid-step=0.05", "--layer-costs", "1", "-1", "-1", "3", "--board-edge-clearance=0.4"
    ])
    assert abs(ov["--grid-step"] - 0.05) < 1e-9
    assert ov["--layer-costs"] == [1.0, -1.0, -1.0, 3.0]
    assert abs(ov["--board-edge-clearance"] - 0.4) < 1e-9

    # Regression P1-7: _audit_items_hits must not raise NameError
    pcb0 = parse_kicad_pcb(board)
    assert plan_together._audit_items_hits(pcb0, [], [], []) is False

    # Regression P2-8: CLI JSON distinguishes complete `planned` from `partial_kept`
    with tempfile.TemporaryDirectory() as td:
        jpath = os.path.join(td, "plan.json")
        out_dummy = os.path.join(td, "unused.kicad_pcb")
        subprocess.run(
            [
                sys.executable,
                os.path.join(ROOT, "py_router", "plan_together.py"),
                board,
                "--output",
                out_dummy,
                "--rounds",
                "20",
                "--plan-only-json",
                jpath,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.load(open(jpath, encoding="utf-8"))
        assert data["planned"] == rep_rs["planned"]
        assert "partial_kept" in data and "staged_nets" in data
    print(
        f"  PASS: plan_together Rust/Py parity + scope/flag/audit guards "
        f'({rep_rs["planned"]}/{rep_rs["nets"]} nets)'
    )


def test_best_of_plan_together_arm_and_dru_disallow():
    assert "plan_together" in best_of.DEFAULT_VARIANTS
    assert best_of._is_slow_variant("plan_together") is True
    assert best_of._is_slow_variant("plan_together=1") is True
    assert best_of._is_slow_variant("plan_together+track=0.15") is True
    assert best_of._is_slow_variant("plan_together=0+grid_step=0.05") is True
    assert best_of._is_slow_variant("plan_together=0+track=0.15") is False
    assert best_of._is_slow_variant("default") is False

    # Regression P2-1: plan_together=0 consumes selector and preserves remaining flags
    is_pt, had, flags = best_of._split_plan_together_variant("plan_together")
    assert is_pt is True and had is True and flags == []
    is_pt2, had2, flags2 = best_of._split_plan_together_variant("plan_together+track=0.15+via_cost=500")
    assert is_pt2 is True and had2 is True and flags2 == ["--track-width", "0.15", "--via-cost", "500"]
    is_pt3, had3, flags3 = best_of._split_plan_together_variant("plan_together=0+grid_step=0.05")
    assert is_pt3 is False and had3 is True and flags3 == ["--grid-step", "0.05"]
    bad_bool = False
    try:
        best_of._split_plan_together_variant("plan_together=maybe")
    except SystemExit:
        bad_bool = True
    assert bad_bool, "invalid plan_together boolean value must fail fast"

    # Regression P2-2: removing a .kicad_dru disallow rule flags rule_relaxed == 1
    with tempfile.TemporaryDirectory() as td:
        in_pcb = os.path.join(td, "in.kicad_pcb")
        out_ok = os.path.join(td, "ok.kicad_pcb")
        out_bad = os.path.join(td, "bad.kicad_pcb")
        dru_txt = "(version 1)\n(rule \"no copper\" (layer \"F.Cu\") (constraint disallow track via))\n"
        open(os.path.join(td, "in.kicad_dru"), "w", encoding="utf-8").write(dru_txt)
        open(os.path.join(td, "ok.kicad_dru"), "w", encoding="utf-8").write(dru_txt)
        floors = best_of._read_rule_floors(in_pcb)
        assert best_of._rule_floor_relaxed(floors, out_ok) == 0
        assert best_of._rule_floor_relaxed(floors, out_bad) == 1

    assert os.path.isfile(best_of.PLAN_TOGETHER)
    print("  PASS: best_of.py plan_together arm + P2-1/P2-2 regressions")


def test_python39_syntax_compatibility():
    files = [
        "py_router/plan_together.py",
        "py_router/mask_artwork.py",
        "py_router/progress_stages.py",
        "py_router/qfn_fanout/lattice_compat.py",
        "py_router/qfn_fanout/lattice_method.py",
        "awx/qfn_lattice.py",
        "awx/lattice_qfn.py",
        "awx/lattice_array.py",
        "awx/lattice_ends.py",
        "awx/lattice_plan.py",
        "awx/lattice_group.py",
        "py_tools/best_of.py",
        "tests/test_wt5_qfn_plan.py",
    ]
    for rel in files:
        src = open(os.path.join(ROOT, rel), encoding="utf-8").read()
        ast.parse(src, filename=rel, feature_version=(3, 9))
    print(f"  PASS: {len(files)} new/modified Python files pass Python 3.9 AST check")



def test_round2_regressions():
    # 1. Rotated circle bbox in FilledCopperGate: inscribed octagon bbox shrinks below circle radius!
    import math
    ring_rot = [
        (math.cos(math.radians(11.25 + k * 45)), math.sin(math.radians(11.25 + k * 45)))
        for k in range(8)
    ]
    xs = [q[0] for q in ring_rot]
    ys = [q[1] for q in ring_rot]
    inscribed_bbox = (min(xs), min(ys), max(xs), max(ys))
    assert inscribed_bbox[3] < 0.99, "rotated octagon bbox must be strictly inside unit circle"
    gate = FilledCopperGate(SimpleNamespace(segments=[], footprints={}))
    sh = SimpleNamespace(
        layer="F.Cu",
        _bbox=inscribed_bbox,
        members=[SimpleNamespace(width=0.0)],
        owner_ref=None,
        net_id=1,
        ring=ring_rot,
        circle=(0.0, 0.0, 1.0),
        contains=lambda x, y: (x * x + y * y) <= 1.0,
        boundary_distance=lambda x, y: abs((x * x + y * y) ** 0.5 - 1.0),
    )
    gate.shapes = [sh]
    assert gate.segment_hit(-0.2, 1.09, 0.2, 1.09, 0.0, "F.Cu", 2, 0.10) is sh

    # 2. _violation_sig distinguishes distinct segment-segment violations using net1/net2/loc1/loc2
    v1 = {"type": "segment-segment", "net1": "A", "net2": "B", "loc1": (1.0, 2.0), "loc2": (1.1, 2.0), "layer": "F.Cu"}
    v2 = {"type": "segment-segment", "net1": "C", "net2": "D", "loc1": (9.0, 8.0), "loc2": (9.1, 8.0), "layer": "F.Cu"}
    assert plan_together._violation_sig(v1) != plan_together._violation_sig(v2)

    # 3. Short scope flags (-n, -C, --group, --impedance, --hole-to-hole-clearance)
    ov_n = plan_together._parse_flag_overrides(["-n", "/CLK-D1", "--hole-to-hole-clearance", "0.35"])
    assert ov_n["--nets"] == ["/CLK-D1"]
    assert abs(ov_n["--hole-to-hole-clearance"] - 0.35) < 1e-9
    ov_c = plan_together._parse_flag_overrides(["-C", "U1"])
    assert ov_c.get("_bypass_prepass") is True
    ov_imp = plan_together._parse_flag_overrides(["--impedance", "50"])
    assert ov_imp.get("_bypass_prepass") is True

    # 4. netclass_assignments resolution in both plan_together and lattice_method
    fake_pcb = SimpleNamespace(nets={1: SimpleNamespace(name="/HV_SIG"), 2: SimpleNamespace(name="/STD")})
    fake_pro = {
        "net_settings": {
            "classes": [
                {"name": "Default", "clearance": 0.15, "track_width": 0.15, "via_diameter": 0.45, "via_drill": 0.25},
                {"name": "HV", "clearance": 0.50, "track_width": 0.40, "via_diameter": 0.80, "via_drill": 0.40},
            ],
            "netclass_assignments": {"/HV_SIG": "HV"},
        }
    }
    ncl, nw, nv = plan_together._resolve_project_classes(fake_pcb, fake_pro)
    assert abs(ncl[1] - 0.50) < 1e-9 and abs(nw[1] - 0.40) < 1e-9 and nv[1] == ((0.80, 0.40),)

    # 4b. Round 3 regressions: attached -n/CLK, repeated -n last-wins, _expand_layer_costs preserves -n,
    #     via_loc/seg_loc signature distinctness, and annular ring clamping
    ov_att = plan_together._parse_flag_overrides(["-n/A", "-n", "/B"])
    assert ov_att["--nets"] == ["/B"]
    expanded = best_of._expand_layer_costs(
        os.path.join(ROOT, "kicad_files", "sonde_u.kicad_pcb"),
        ["--layer-costs", "1.0", "-n", "/CLK"],
    )
    assert expanded == ["--layer-costs", "1.0", "1.0", "-n", "/CLK"], f"got {expanded}"
    vs1 = plan_together._violation_sig({"type": "via-segment", "net1": "A", "net2": "B", "via_loc": (1.0, 2.0), "seg_loc": (1.1, 2.0, 2.0, 2.0), "layer": "F.Cu"})
    vs2 = plan_together._violation_sig({"type": "via-segment", "net1": "A", "net2": "B", "via_loc": (5.0, 6.0), "seg_loc": (5.1, 6.0, 6.0, 6.0), "layer": "F.Cu"})
    assert vs1 != vs2
    from qfn_fanout.lattice_method import _resolve_net_class_clearances
    qnc = _resolve_net_class_clearances(fake_pcb, fake_pro)
    assert abs(qnc[1] - 0.50) < 1e-9

    # 5. best_of exclusion severity on disallow rule triggers rule_relaxed == 1
    with tempfile.TemporaryDirectory() as td:
        in_pcb = os.path.join(td, "in.kicad_pcb")
        out_exc = os.path.join(td, "exc.kicad_pcb")
        open(os.path.join(td, "in.kicad_dru"), "w", encoding="utf-8").write(
            "(version 1)\n(rule \"no copper\" (layer \"F.Cu\") (constraint disallow track via))\n"
        )
        open(os.path.join(td, "exc.kicad_dru"), "w", encoding="utf-8").write(
            "(version 1)\n(rule \"no copper\" (severity exclusion) (layer \"F.Cu\") (constraint disallow track via))\n"
        )
        fl = best_of._read_rule_floors(in_pcb)
        assert best_of._rule_floor_relaxed(fl, out_exc) == 1

    # 6. End-to-end plan_and_route_board on sonde_u (exercises full staging + copy_siblings + route.py)
    board = os.path.join(ROOT, "kicad_files", "sonde_u.kicad_pcb")
    with tempfile.TemporaryDirectory() as td:
        out_pcb = os.path.join(td, "routed.kicad_pcb")
        rc, rep = plan_together.plan_and_route_board(board, out_pcb, rounds=20, search="rust")
        assert rc == 0 and os.path.isfile(out_pcb) and os.path.getsize(out_pcb) > 0
        assert rep.get("planned", 0) >= 20
    print("  PASS: Round 2 regressions (rotated circle, DRC sig, scopes, netclass_assignments, exclusion DRU, e2e publish)")


def main():
    test_version_and_rust_exports()
    test_rust_plan_search_congestion_and_no_row_wrap()
    test_qfn_radial_lattice_fanout_and_guards()
    test_plan_together_parity_scope_and_flags()
    test_best_of_plan_together_arm_and_dru_disallow()
    test_round2_regressions()
    test_python39_syntax_compatibility()
    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())

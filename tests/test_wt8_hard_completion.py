"""Wave 8 Track 8C regression tests: hard-board completion & recovery.

Covers:
  1. 2-step generous-first fast clearance ladder in net_rescue._rescue_rungs.
  2. DRC-verified zero-overlap tangent-pad bridging in cleanup_pipeline and
     post-collapse survival via route._late_tangent_pad_bridge.
  3. Stranded nested cascade victim re-route on Phase-3 tap abandon.
  4. Post-plane-finalize disconnected-signal backstop (#293) in route.py,
     beautify deadline parity in cleanup_pipeline.py, and terminal escalation
     deadline placement in net_rescue.py.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))

from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment
from routing_config import GridRouteConfig


def _make_pad(ref, num, x, y, net_id, sx=0.610, sy=0.889, layers=None, drill=0.0, shape="rect"):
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
        pad_type="thru_hole" if drill > 0 else "smd",
        layers=list(layers) if layers is not None else (["*.Cu"] if drill > 0 else ["F.Cu"]),
        drill=drill,
    )


def test_fast_ladder_generous_first_two_steps():
    from net_rescue import _rescue_rungs

    pcb = PCBData(
        board_info=BoardInfo(
            layers={0: "F.Cu", 1: "In1.Cu", 2: "In2.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
            board_bounds=(0, 0, 100, 100),
        ),
        nets={1: Net(1, "SIG1")},
        footprints={},
        segments=[],
        vias=[],
        zones=[],
        pads_by_net={1: [_make_pad("U1", 1, 10, 10, 1), _make_pad("U2", 1, 20, 10, 1)]},
    )
    cfg = GridRouteConfig(
        track_width=0.3,
        clearance=0.25,
        via_size=0.5,
        via_drill=0.3,
        grid_step=0.1,
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
    )
    full = list(_rescue_rungs(cfg, 0.025, pcb, 1, fast_ladder=False))
    fast = list(_rescue_rungs(cfg, 0.025, pcb, 1, fast_ladder=True))

    assert len(fast) < len(full), (len(fast), len(full))
    fast_clrs = [r.clearance for r in fast if r.via_size == cfg.via_size]
    assert len(fast_clrs) == 3, fast_clrs  # [nominal, gentle, floor]
    assert abs(fast_clrs[0] - 0.25) < 1e-6, fast_clrs
    assert fast_clrs[0] > fast_clrs[1] > fast_clrs[2], fast_clrs
    assert abs(fast_clrs[1] - 0.2125) < 1e-4, fast_clrs
    assert abs(fast_clrs[2] - 0.10) < 1e-4, fast_clrs
    # When nominal clearance is already near fab floor (e.g. 0.127 -> 0.10),
    # intermediate step is < 0.05mm above floor so fast_ladder stays 1-step.
    cfg_tight = GridRouteConfig(
        track_width=0.254, clearance=0.127, via_size=0.75, via_drill=0.4,
        grid_step=0.1, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
    )
    fast_tight = list(_rescue_rungs(cfg_tight, 0.025, pcb, 1, fast_ladder=True))
    tight_clrs = [r.clearance for r in fast_tight if r.via_size == cfg_tight.via_size]
    assert len(tight_clrs) == 2, tight_clrs  # [nominal 0.127, floor 0.10]
    print("  [ok] _rescue_rungs fast_ladder 2-step wide (0.25->0.2125->0.10) & 1-step tight (0.127->0.10)")


def test_bridge_tangent_pad_pairs():
    from cleanup_pipeline import _bridge_tangent_pad_pairs, _pads_strictly_overlap

    # Case 1: exact zero-gap tangent SMD + PTH pair (opendous_Upconverter IC1.2 <-> V315.1)
    p_smd = _make_pad("IC1", 2, 46.990, 41.910, 1, sx=0.610, sy=0.889, layers=["F.Cu"], shape="rect")
    p_pth = _make_pad("V315", 1, 46.990, 42.926, 1, sx=1.143, sy=1.143, layers=["*.Cu"], drill=0.635, shape="circle")
    assert not _pads_strictly_overlap(p_smd, p_pth), "Exact tangent kiss must NOT count as strict overlap"

    # Case 2: strictly overlapping castellated pair (overlap = 0.5mm) -> must NOT emit bridge
    p_ov1 = _make_pad("M1", 1, 10.0, 10.0, 2, sx=1.0, sy=1.0, layers=["F.Cu"], shape="rect")
    p_ov2 = _make_pad("M1", 2, 10.5, 10.0, 2, sx=1.0, sy=1.0, layers=["*.Cu"], drill=0.4, shape="circle")
    assert _pads_strictly_overlap(p_ov1, p_ov2), "0.5mm overlap must count as strict overlap"

    # Case 3: tangent pair ALREADY joined by a track -> must NOT emit duplicate bridge
    p_al1 = _make_pad("IC2", 2, 20.0, 20.0, 3, sx=0.610, sy=0.889, layers=["F.Cu"], shape="rect")
    p_al2 = _make_pad("V2", 1, 20.0, 21.016, 3, sx=1.143, sy=1.143, layers=["*.Cu"], drill=0.635, shape="circle")
    existing_seg = Segment(start_x=20.0, start_y=20.0, end_x=20.0, end_y=21.016, width=0.25, layer="F.Cu", net_id=3)

    # Case 4: tangent pair blocked by a foreign segment right across the kiss -> DRC must REJECT
    p_bl1 = _make_pad("IC3", 2, 30.0, 30.0, 4, sx=0.610, sy=0.889, layers=["F.Cu"], shape="rect")
    p_bl2 = _make_pad("V3", 1, 30.0, 31.016, 4, sx=1.143, sy=1.143, layers=["*.Cu"], drill=0.635, shape="circle")
    foreign_blocker = Segment(start_x=29.0, start_y=30.45, end_x=31.0, end_y=30.45, width=0.25, layer="F.Cu", net_id=99)

    pcb = PCBData(
        board_info=BoardInfo(
            layers={0: "F.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
            board_bounds=(0, 0, 100, 100),
        ),
        nets={1: Net(1, "GND"), 2: Net(2, "OV"), 3: Net(3, "ALREADY"), 4: Net(4, "BLOCKED"), 99: Net(99, "FOREIGN")},
        footprints={},
        segments=[existing_seg, foreign_blocker],
        vias=[],
        zones=[],
        pads_by_net={
            1: [p_smd, p_pth],
            2: [p_ov1, p_ov2],
            3: [p_al1, p_al2],
            4: [p_bl1, p_bl2],
        },
    )
    cfg = GridRouteConfig(
        track_width=0.3,
        clearance=0.15,
        via_size=0.6,
        via_drill=0.3,
        grid_step=0.1,
        layers=["F.Cu", "B.Cu"],
    )
    results = []
    n_bridged = _bridge_tangent_pad_pairs(results, pcb, {1, 2, 3, 4}, cfg)
    assert n_bridged == 1, f"Expected exactly 1 bridge (net 1 only), got {n_bridged}"
    assert len(results) == 1 and results[0]["cleanup"] == "soft_joint_bridge"
    bseg = results[0]["new_segments"][0]
    assert bseg.net_id == 1 and bseg.layer == "F.Cu"
    assert abs(bseg.start_x - 46.990) < 1e-6 and abs(bseg.end_y - 42.926) < 1e-6
    print("  [ok] _bridge_tangent_pad_pairs bridged exact tangent net 1, skipped overlap/connected/blocked")


def test_late_tangent_pad_bridge_gui_mode():
    from route import _late_tangent_pad_bridge

    p_bcu = _make_pad("U4", 1, 108.585, 31.7246, 1, sx=1.1176, sy=1.1176, layers=["B.Cu"], shape="rect")
    p_pth = _make_pad("V468", 1, 109.601, 31.496, 1, sx=0.9144, sy=0.9144, layers=["*.Cu"], drill=0.508, shape="circle")
    pcb = PCBData(
        board_info=BoardInfo(
            layers={0: "F.Cu", 31: "B.Cu"},
            copper_layers=["F.Cu", "B.Cu"],
            board_bounds=(0, 0, 150, 100),
        ),
        nets={1: Net(1, "N-0000041")},
        footprints={},
        segments=[],
        vias=[],
        zones=[],
        pads_by_net={1: [p_bcu, p_pth]},
    )
    cfg = GridRouteConfig(
        track_width=0.508,
        clearance=0.2032,
        via_size=0.9144,
        via_drill=0.508,
        grid_step=0.1,
        layers=["F.Cu", "B.Cu"],
    )
    rd = {"results": []}
    n = _late_tangent_pad_bridge(pcb, None, True, rd, None, {"N-0000041"}, cfg)
    assert n == 1, n
    assert len(pcb.segments) == 1 and pcb.segments[0].layer == "B.Cu"
    assert len(rd["results"]) == 1 and rd["results"][0]["cleanup"] == "soft_joint_bridge"
    print("  [ok] _late_tangent_pad_bridge bridges B.Cu tangent pair on GUI write-model")


def test_source_invariants_phase3_route_cleanup():
    with open(os.path.join(ROOT, "py_router/phase3_routing.py"), "r", encoding="utf-8") as f:
        p3 = f.read()
    assert "re-routing stranded cascade victim" in p3
    assert "for s_item, _s_lost in stranded:" in p3

    with open(os.path.join(ROOT, "py_router/route.py"), "r", encoding="utf-8") as f:
        rt = f.read()
    assert "Plane-finalize connectivity backstop (#293)" in rt
    assert "_pf_disc_pre9" in rt
    assert "_late_tangent_pad_bridge(" in rt

    with open(os.path.join(ROOT, "py_router/cleanup_pipeline.py"), "r", encoding="utf-8") as f:
        cp = f.read()
    assert cp.count("_b_lim_s <= 0 or (_ct_time.monotonic() - _b_t0) < _b_lim_s") >= 3

    with open(os.path.join(ROOT, "py_router/net_rescue.py"), "r", encoding="utf-8") as f:
        nr = f.read()
    idx_cand = nr.index("if not candidates:\n        return None")
    idx_esc_dl = nr.index("_esc_pass_deadline = (pass_start + _esc_total_s)")
    assert idx_esc_dl > idx_cand, "terminal escalation deadline must start after candidate scan"
    print("  [ok] phase3 abandon, route #293 backstop, late tangent bridge, cleanup budget & escalation deadline verified")


if __name__ == "__main__":
    test_fast_ladder_generous_first_two_steps()
    test_bridge_tangent_pad_pairs()
    test_late_tangent_pad_bridge_gui_mode()
    test_source_invariants_phase3_route_cleanup()
    print("\nALL WT8 HARD COMPLETION UNIT TESTS PASSED!")

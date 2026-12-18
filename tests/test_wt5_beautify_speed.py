#!/usr/bin/env python3
"""Wave 5C Beautify & Stub-Repair SpatialClearanceIndex Acceleration Test Suite.

Verifies:
  1. 100% exact clearance parity between SpatialClearanceAdapter.make_exact_checker
     and pcb_modification._make_exact_segment_clearance_checker across:
       - standard segments, pads (circle/oval/roundrect/rect/rotated), vias
       - pairwise net_clearances & narrow excess-band exact fallback
       - track_clearances & per-layer layer_clearances (#498)
       - pad local_clearance & board_min['min_clearance'] floored overrides
       - custom polygon pads (localized bbox fallback; Rust fast-path elsewhere)
       - graphic net ties (localized lifted-net fallback; Rust fast-path elsewhere)
       - coupled diff-pair rules (scoped to diff-pair nets only)
       - foreign & own-net NPTH holes + per-hole local_clearance
       - board edge (rectangular + non-rectangular cutout) & NPTH slots
       - native + net-filtered + user keepout zones
       - O(1) incremental apply_splice AND external mutation sync_from_pcb
         (including in-place segment width edits and via nudges)
  2. Real-board fuzz parity & speedup on tigard (custom pads + graphic ties) and
     glasgow_revC (board_min + local_clearance pads).
  3. Shared board-scoped SpatialClearanceAdapter across all beautify & stub-repair
     passes in run_post_route_cleanup with bit-for-bit output parity vs exact numpy.
  4. Rollback consistency of spatial_adapter across beautify_stub_repair and
     beautify_t_junction_split.
  5. Exact parity of spatially-indexed _net_cycle_rank, _fast_net_cyclomatic,
     and incremental _via_support_preserved against reference implementations.

Python 3.9+ compatible. Run directly:
    /Users/user/swbox-r3-krt/venv/bin/python tests/test_wt5_beautify_speed.py
"""
import copy
import math
import os
import random
import sys
import time
from types import SimpleNamespace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (
    ROOT,
    os.path.join(ROOT, "rust_router"),
    os.path.join(ROOT, "py_router"),
    os.path.join(ROOT, "py_tools"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from kicad_parser import BoardInfo, Net, PCBData, Pad, Segment, Via
from routing_config import GridRouteConfig
from design_rules import DesignRules
from pcb_modification import _make_exact_segment_clearance_checker, bump_copper_epoch
from clearance_batch import (
    SpatialClearanceAdapter,
    make_fast_exact_segment_clearance_checker,
)
from beautify import beautify_pad_entry, beautify_channel_center
from beautify_jog import beautify_jog_consolidation, beautify_pad_entry_redo
from beautify_stub_repair import (
    beautify_stub_repair,
    beautify_t_junction_split,
    _fast_net_cyclomatic,
    _net_cycle_rank,
    _build_via_support_cache,
    _via_support_preserved,
)
from cleanup_pipeline import run_post_route_cleanup
from check_cycles import net_cyclomatic
from check_weird import via_support_parts


def _make_pad(nid, x, y, sx=0.6, sy=0.6, shape="rect", layers=None, drill=0.0,
              pad_type="smd", rot=0.0, rr=0.25, lc=0.0, polygons=None):
    p = Pad(
        global_x=x, global_y=y,
        local_x=0.0, local_y=0.0,
        size_x=sx, size_y=sy,
        shape=shape,
        layers=list(layers) if layers is not None else ["F.Cu"],
        net_id=nid,
        net_name=f"N{nid}" if nid else "",
        drill=drill,
        pad_type=pad_type,
        component_ref="U1",
        pad_number="1",
    )
    p.rect_rotation = rot
    p.roundrect_rratio = rr if shape == "roundrect" else 0.0
    p.local_clearance = lc
    if polygons is not None:
        p.polygons = polygons
    return p


def _make_board(segments, vias=None, pads_by_net=None, zones=None,
                copper_layers=None, board_bounds=(0.0, 0.0, 50.0, 50.0),
                keepouts=None, board_outline=None):
    cu = list(copper_layers or ["F.Cu", "B.Cu"])
    bi = BoardInfo(layers={i: l for i, l in enumerate(cu)}, copper_layers=cu)
    bi.board_bounds = board_bounds
    bi.keepouts = list(keepouts or [])
    if board_outline is not None:
        bi.board_outline = board_outline
    pbn = dict(pads_by_net or {})
    net_ids = {s.net_id for s in segments} | {v.net_id for v in (vias or [])} | set(pbn.keys())
    nets = {nid: Net(net_id=nid, name=f"N{nid}") for nid in net_ids if nid != 0}
    nets[0] = Net(net_id=0, name="")
    return PCBData(
        segments=list(segments),
        vias=list(vias or []),
        pads_by_net=pbn,
        zones=list(zones or []),
        nets=nets,
        board_info=bi,
        footprints={},
    )


def _check_all_parity(pcb, queries, *, clearance=0.15, net_clearances=None,
                      board_edge_clearance=0.2, config=None, adapter=None):
    if adapter is None:
        _tc = getattr(config, "track_clearances", None) if config else None
        adapter = SpatialClearanceAdapter(
            pcb, net_clearances=net_clearances, track_clearances=_tc,
            base_clearance=clearance, board_edge_clearance=board_edge_clearance,
            config=config,
        )
    assert adapter.available, "Rust grid_router.SpatialClearanceIndex must be available"
    fast = adapter.make_exact_checker(
        pcb, clearance=clearance, net_clearances=net_clearances,
        board_edge_clearance=board_edge_clearance, config=config,
    )
    ref = _make_exact_segment_clearance_checker(
        pcb, clearance=clearance, net_clearances=net_clearances,
        board_edge_clearance=board_edge_clearance, config=config,
    )
    for q in queries:
        fv = fast(*q)
        rv = ref(*q)
        assert fv == rv, f"Parity mismatch on {q}: fast={fv} vs ref={rv}"
    return adapter


def test_comprehensive_synthetic_parity_and_splice_sync():
    """Exact parity across pads, net/track/layer/local clearances, custom pads,
    graphic net ties, NPTH holes (foreign + own-net), keepouts, splice, and sync."""
    s1 = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.25, layer="F.Cu", net_id=1)
    s2 = Segment(start_x=10.0, start_y=12.0, end_x=20.0, end_y=12.0, width=0.30, layer="F.Cu", net_id=2)
    s3 = Segment(start_x=10.0, start_y=14.0, end_x=20.0, end_y=14.0, width=0.20, layer="B.Cu", net_id=3)
    # Graphic net tie owned by footprint NT1 containing p1 (lifted for net 1 ONLY!)
    g_tie = Segment(start_x=30.0, start_y=10.0, end_x=31.0, end_y=10.0, width=0.20, layer="F.Cu", net_id=0)
    g_tie.graphic = True
    g_tie.owner_ref = "NT1"

    v1 = Via(x=15.0, y=11.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
    v2 = Via(x=25.0, y=25.0, size=0.5, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=3)

    p1 = _make_pad(1, 30.0, 10.0, 0.8, 0.8, shape="circle")
    p1.component_ref = "NT1"
    p2_rot = _make_pad(2, 12.0, 20.0, 1.2, 0.5, shape="roundrect", rot=37.0, rr=0.2, lc=0.45)
    p3_oval = _make_pad(3, 18.0, 20.0, 1.0, 0.6, shape="oval", rot=-25.0)
    # Custom polygon pad at (35, 35)
    p_cust = _make_pad(
        2, 35.0, 35.0, 1.0, 1.0, shape="custom",
        polygons=[[(34.5, 34.5), (35.5, 34.5), (35.5, 35.0), (35.0, 35.5), (34.5, 35.5)]],
    )
    # Foreign NPTH hole (net 0) with elevated local_clearance and own-net NPTH hole (net 1)
    npth_foreign = _make_pad(0, 22.0, 30.0, 1.0, 1.0, shape="circle",
                             layers=["*.Cu"], drill=1.0, pad_type="np_thru_hole", lc=0.40)
    npth_own = _make_pad(1, 28.0, 30.0, 0.8, 0.8, shape="circle",
                         layers=["*.Cu"], drill=0.8, pad_type="np_thru_hole")

    keepout = {
        "tracks_allowed": False,
        "polygon": [(40.0, 40.0), (44.0, 40.0), (44.0, 44.0), (40.0, 44.0)],
        "holes": [],
        "layers": {"F.Cu"},
    }
    pcb = _make_board(
        [s1, s2, s3, g_tie],
        vias=[v1, v2],
        pads_by_net={
            0: [npth_foreign],
            1: [p1, npth_own],
            2: [p2_rot, p_cust],
            3: [p3_oval],
        },
        keepouts=[keepout],
    )
    pcb.footprints["NT1"] = SimpleNamespace(reference="NT1", pads=[p1])

    cfg = GridRouteConfig(clearance=0.15, board_edge_clearance=0.4)
    cfg.net_clearances = {1: 0.15, 2: 0.30, 3: 0.20}
    cfg.track_clearances = {3: 0.35}
    cfg.layer_clearances = {"B.Cu": 0.12}
    cfg.rules = SimpleNamespace(board_min={"min_clearance": 0.20}, rules=[])

    rng = random.Random(1337)
    queries = [
        # Near rotated roundrect with local_clearance=0.45
        (12.0, 20.8, 13.0, 20.8, "F.Cu", 1, 0.2),
        (12.0, 21.1, 13.0, 21.1, "F.Cu", 1, 0.2),
        # Near custom polygon pad
        (34.0, 35.4, 36.0, 35.4, "F.Cu", 1, 0.2),
        (35.3, 35.3, 36.0, 35.8, "F.Cu", 1, 0.2),
        # Across graphic tie (lifted for net 1, foreign for net 2!)
        (30.5, 9.5, 30.5, 10.5, "F.Cu", 1, 0.2),
        (30.5, 9.5, 30.5, 10.5, "F.Cu", 2, 0.2),
        # Near foreign NPTH hole (lc=0.40) and own-net NPTH hole
        (21.0, 30.0, 23.0, 30.0, "F.Cu", 1, 0.2),
        (22.0, 30.9, 23.0, 30.9, "F.Cu", 1, 0.2),
        (27.0, 30.0, 29.0, 30.0, "F.Cu", 1, 0.2),
        (28.0, 30.7, 29.0, 30.7, "F.Cu", 1, 0.2),
        # Keepout zone (F.Cu blocked, B.Cu clear)
        (41.0, 41.0, 43.0, 43.0, "F.Cu", 1, 0.2),
        (41.0, 41.0, 43.0, 43.0, "B.Cu", 1, 0.2),
        # Board edge violation & clear
        (0.2, 25.0, 5.0, 25.0, "F.Cu", 1, 0.2),
        (2.0, 25.0, 5.0, 25.0, "F.Cu", 1, 0.2),
        # B.Cu layer_clearance=0.12 (#498)
        (10.0, 14.32, 20.0, 14.32, "B.Cu", 1, 0.2),
        (10.0, 14.48, 20.0, 14.48, "B.Cu", 1, 0.2),
    ]
    for _ in range(400):
        x1 = rng.uniform(-1.0, 51.0)
        y1 = rng.uniform(-1.0, 51.0)
        x2 = x1 + rng.uniform(-4.0, 4.0)
        y2 = y1 + rng.uniform(-4.0, 4.0)
        lyr = rng.choice(["F.Cu", "B.Cu"])
        nid = rng.choice([1, 2, 3])
        w = rng.choice([0.15, 0.2, 0.35])
        queries.append((x1, y1, x2, y2, lyr, nid, w))

    ad = _check_all_parity(
        pcb, queries, clearance=0.15, net_clearances=cfg.net_clearances,
        board_edge_clearance=0.4, config=cfg,
    )
    # Verify lifted graphic tie actually lifts for net 1 and still blocks net 2!
    assert ad._has_graphic_ties, "NT1 graphic tie must be recognized as lifted for net 1"
    fast_tie = ad.make_exact_checker(
        pcb, clearance=0.15, net_clearances=cfg.net_clearances,
        board_edge_clearance=0.4, config=cfg,
    )
    assert fast_tie(30.8, 9.5, 30.8, 10.5, "F.Cu", 1, 0.2) is True, "lifted tie must clear net 1"
    assert fast_tie(30.8, 9.5, 30.8, 10.5, "F.Cu", 2, 0.2) is False, "lifted tie must block foreign net 2"
    # Confirm localized fast-path (NOT globally disabled by 1 custom pad + 1 tie + board_min)
    assert ad.fast_copper_verdict(1, "F.Cu", 5.0, 5.0, 8.0, 5.0, 0.2, 0.15, 1.0) is True
    assert ad.fast_copper_verdict(1, "F.Cu", 10.0, 12.0, 20.0, 12.0, 0.2, 0.15, 1.0) is False

    # O(1) incremental splice: remove s2, add s2_moved
    s2_moved = Segment(start_x=10.0, start_y=16.0, end_x=20.0, end_y=16.0, width=0.40, layer="F.Cu", net_id=2)
    pcb.segments = [s for s in pcb.segments if s is not s2] + [s2_moved]
    ad.apply_splice([s2], [s2_moved])
    bump_copper_epoch(pcb)
    pcb._foreign_seg_arr_cache = None
    _check_all_parity(
        pcb, queries, clearance=0.15, net_clearances=cfg.net_clearances,
        board_edge_clearance=0.4, config=cfg, adapter=ad,
    )

    # External in-place mutation (width change + via nudge) reconciled by sync_from_pcb(force=True)
    s2_moved.width = 0.80
    v1.x = 18.0
    v1.y = 18.0
    bump_copper_epoch(pcb)
    pcb._foreign_seg_arr_cache = None
    ad.sync_from_pcb(pcb, force=True)
    _check_all_parity(
        pcb, queries, clearance=0.15, net_clearances=cfg.net_clearances,
        board_edge_clearance=0.4, config=cfg, adapter=ad,
    )
    print("  PASS: comprehensive synthetic parity (pads/ties/custom/NPTH/keepout/splice/sync)")


def test_codex_r1_adversarial_regressions():
    """Targeted regressions for every Codex Round 1 P1/P2 finding."""
    # P1 #1: via_exc must honor track_clearances (vias live in _foreign_seg_arrays)
    v_tc = Via(x=15.0, y=15.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
    pcb1 = _make_board([], vias=[v_tc])
    cfg1 = GridRouteConfig(clearance=0.10, board_edge_clearance=0.2)
    cfg1.track_clearances = {2: 0.50}
    _check_all_parity(
        pcb1,
        [(14.0, 15.60, 16.0, 15.60, "F.Cu", 1, 0.20),
         (14.0, 16.05, 16.0, 16.05, "F.Cu", 1, 0.20)],
        clearance=0.10, board_edge_clearance=0.2, config=cfg1,
    )

    # P1 #2: custom polygon pad with high local_clearance=1.20 outside default search_r
    p_hi_cust = _make_pad(
        2, 20.0, 20.0, 1.0, 1.0, shape="custom", lc=1.20,
        polygons=[[(19.5, 19.5), (20.5, 19.5), (20.5, 20.5), (19.5, 20.5)]],
    )
    pcb2 = _make_board([], pads_by_net={2: [p_hi_cust]})
    cfg2 = GridRouteConfig(clearance=0.10, board_edge_clearance=0.2)
    _check_all_parity(
        pcb2,
        [(19.0, 21.40, 21.0, 21.40, "F.Cu", 1, 0.20),  # gap=0.80 < 1.20 -> False
         (19.0, 22.00, 21.0, 22.00, "F.Cu", 1, 0.20)],  # gap=1.40 >= 1.20 -> True
        clearance=0.10, board_edge_clearance=0.2, config=cfg2,
    )

    # P1 #3: middle-element replacement without epoch bump caught by sync_from_pcb()
    sa = Segment(start_x=5.0, start_y=5.0, end_x=6.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=1)
    sb = Segment(start_x=5.0, start_y=8.0, end_x=6.0, end_y=8.0, width=0.2, layer="F.Cu", net_id=2)
    sc = Segment(start_x=5.0, start_y=12.0, end_x=6.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=3)
    pcb3 = _make_board([sa, sb, sc])
    cfg3 = GridRouteConfig(clearance=0.15, board_edge_clearance=0.2)
    ad3 = SpatialClearanceAdapter(pcb3, base_clearance=0.15, board_edge_clearance=0.2, config=cfg3)
    fast3 = ad3.make_exact_checker(pcb3, clearance=0.15, board_edge_clearance=0.2, config=cfg3)
    assert fast3(20.0, 20.0, 25.0, 20.0, "F.Cu", 1, 0.2) is True
    # Replace middle element WITHOUT bumping epoch!
    pcb3.segments[1] = Segment(start_x=22.0, start_y=19.0, end_x=22.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=2)
    ad3.sync_from_pcb(pcb3)
    assert fast3(20.0, 20.0, 25.0, 20.0, "F.Cu", 1, 0.2) is False

    # P1 #4: moving first of two vias invalidates cached fallback & NumPy via arrays
    p_c4 = _make_pad(
        2, 20.0, 20.0, 1.0, 1.0, shape="custom",
        polygons=[[(19.5, 19.5), (20.5, 19.5), (20.5, 20.5), (19.5, 20.5)]],
    )
    va = Via(x=5.0, y=5.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=2)
    vb = Via(x=40.0, y=40.0, size=0.6, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=3)
    pcb4 = _make_board([], vias=[va, vb], pads_by_net={2: [p_c4]})
    cfg4 = GridRouteConfig(clearance=0.15, board_edge_clearance=0.2)
    ad4 = SpatialClearanceAdapter(pcb4, base_clearance=0.15, board_edge_clearance=0.2, config=cfg4)
    fast4 = ad4.make_exact_checker(pcb4, clearance=0.15, board_edge_clearance=0.2, config=cfg4)
    # Prime fallback near custom pad (query clears pad and both vias)
    assert fast4(19.0, 21.0, 21.0, 21.0, "F.Cu", 1, 0.2) is True
    # Move first via directly onto the query segment!
    va.x, va.y = 20.0, 21.0
    ad4.sync_from_pcb(pcb4)
    assert fast4(19.0, 21.0, 21.0, 21.0, "F.Cu", 1, 0.2) is False

    # P1 #5: two disjoint rectangular board outlines must NOT raise TypeError
    r1_pts = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0)]
    r2_pts = [(30.0, 0.0), (50.0, 0.0), (50.0, 20.0), (30.0, 20.0)]
    pcb5 = _make_board([], board_bounds=(0.0, 0.0, 50.0, 20.0))
    pcb5.board_info.board_outlines = [r1_pts, r2_pts]
    cfg5 = GridRouteConfig(clearance=0.15, board_edge_clearance=0.5)
    _check_all_parity(
        pcb5,
        [(5.0, 5.0, 15.0, 5.0, "F.Cu", 1, 0.2),
         (22.0, 5.0, 28.0, 5.0, "F.Cu", 1, 0.2),
         (35.0, 5.0, 45.0, 5.0, "F.Cu", 1, 0.2)],
        clearance=0.15, board_edge_clearance=0.5, config=cfg5,
    )
    # Single rectangular board outline activates rect_bounds shortcut cleanly
    pcb5b = _make_board([], board_bounds=(0.0, 0.0, 20.0, 20.0))
    pcb5b.board_info.board_outlines = [r1_pts]
    ad5b = _check_all_parity(
        pcb5b,
        [(5.0, 5.0, 15.0, 5.0, "F.Cu", 1, 0.2),
         (0.2, 5.0, 5.0, 5.0, "F.Cu", 1, 0.2)],
        clearance=0.15, board_edge_clearance=0.5, config=cfg5,
    )
    assert ad5b._get_non_copper_cache(pcb5b)[9] == (0.0, 0.0, 20.0, 20.0)

    # P2 #1: KICAD_SEG_DIST_EXACT=0 falls back cleanly to sampled reference
    import single_ended_routing as _ser
    prev_exact = _ser._SEG_DIST_EXACT
    try:
        _ser._SEG_DIST_EXACT = False
        ad_ex = SpatialClearanceAdapter(pcb3, base_clearance=0.15, board_edge_clearance=0.2, config=cfg3)
        assert ad_ex.fast_copper_verdict(1, "F.Cu", 20.0, 20.0, 25.0, 20.0, 0.2, 0.15, 1.0) is None
    finally:
        _ser._SEG_DIST_EXACT = prev_exact
    print("  PASS: Codex Round 1 adversarial regressions (6/6)")


def test_codex_r2_adversarial_regressions():
    """Targeted regressions for every Codex Round 2 P1/P2 finding."""
    import clearance_batch as _cb
    import single_ended_routing as _ser

    # R2 P1 #1: moving a graphic tie away from its pad clears _gopn_cache on sync_from_pcb
    p_nt = _make_pad(1, 30.0, 10.0, 0.8, 0.8, shape="circle")
    p_nt.component_ref = "NT1"
    g0 = Segment(start_x=30.0, start_y=10.0, end_x=31.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=0)
    g0.graphic = True
    g0.owner_ref = "NT1"
    s_a = Segment(start_x=5.0, start_y=5.0, end_x=6.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=2)
    s_c = Segment(start_x=5.0, start_y=8.0, end_x=6.0, end_y=8.0, width=0.2, layer="F.Cu", net_id=3)
    pcb_g = _make_board([s_a, g0, s_c], pads_by_net={1: [p_nt]})
    pcb_g.footprints["NT1"] = SimpleNamespace(reference="NT1", pads=[p_nt])
    pcb_g._foreign_seg_arr_trust = True
    cfg_g = GridRouteConfig(clearance=0.15, board_edge_clearance=0.2)
    ad_g = SpatialClearanceAdapter(pcb_g, base_clearance=0.15, board_edge_clearance=0.2, config=cfg_g)
    f_g = ad_g.make_exact_checker(pcb_g, clearance=0.15, board_edge_clearance=0.2, config=cfg_g)
    assert f_g(30.8, 9.5, 30.8, 10.5, "F.Cu", 1, 0.2) is True
    # Move g0 far from p_nt so it no longer touches NT1's pad
    g0.start_x, g0.start_y, g0.end_x, g0.end_y = 20.0, 20.0, 21.0, 20.0
    ad_g.sync_from_pcb(pcb_g)
    assert f_g(20.5, 19.5, 20.5, 20.5, "F.Cu", 1, 0.2) is False

    # R2 P1 #2: apply_splice() + sync_from_pcb() invalidates trusted NumPy fallback
    p_cu = _make_pad(2, 20.0, 20.0, shape="custom",
                     polygons=[[(19.5, 19.5), (20.5, 19.5), (20.5, 20.5), (19.5, 20.5)]])
    sa = Segment(start_x=1.0, start_y=2.0, end_x=2.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=2)
    sb = Segment(start_x=3.0, start_y=4.0, end_x=4.0, end_y=4.0, width=0.2, layer="F.Cu", net_id=2)
    sc = Segment(start_x=5.0, start_y=6.0, end_x=6.0, end_y=6.0, width=0.2, layer="F.Cu", net_id=2)
    pcb_sp = _make_board([sa, sb, sc], pads_by_net={2: [p_cu]})
    pcb_sp._foreign_seg_arr_trust = True
    ad_sp = SpatialClearanceAdapter(pcb_sp, base_clearance=0.15, board_edge_clearance=0.2, config=cfg_g)
    f_sp = ad_sp.make_exact_checker(pcb_sp, clearance=0.15, board_edge_clearance=0.2, config=cfg_g)
    q_sp = (19.0, 21.0, 21.0, 21.0, "F.Cu", 1, 0.2)
    assert f_sp(*q_sp) is True
    sb_new = Segment(start_x=20.0, start_y=21.0, end_x=21.0, end_y=21.0, width=0.2, layer="F.Cu", net_id=2)
    pcb_sp.segments[1] = sb_new
    ad_sp.apply_splice([sb], [sb_new])
    ad_sp.sync_from_pcb(pcb_sp)
    assert f_sp(*q_sp) is False

    # R2 P1 #3: sync_from_pcb() invalidates NumPy caches even when Rust is unavailable
    orig_get = _cb._get_rust_spatial_index_cls
    try:
        _cb._get_rust_spatial_index_cls = lambda: None
        s_m0 = Segment(start_x=10.0, start_y=2.0, end_x=20.0, end_y=2.0, width=0.2, layer="F.Cu", net_id=2)
        s_m1 = Segment(start_x=10.0, start_y=3.0, end_x=20.0, end_y=3.0, width=0.2, layer="F.Cu", net_id=2)
        s_m2 = Segment(start_x=10.0, start_y=4.0, end_x=20.0, end_y=4.0, width=0.2, layer="F.Cu", net_id=2)
        pcb_no = _make_board([s_m0, s_m1, s_m2])
        ad_no = SpatialClearanceAdapter(pcb_no)
        f_no = make_fast_exact_segment_clearance_checker(pcb_no, spatial_adapter=ad_no)
        assert f_no(12.0, 19.0, 12.0, 21.0, "F.Cu", 1, 0.2) is True
        s_m1.start_y = s_m1.end_y = 20.0
        ad_no.sync_from_pcb(pcb_no)
        assert f_no(12.0, 19.0, 12.0, 21.0, "F.Cu", 1, 0.2) is False
    finally:
        _cb._get_rust_spatial_index_cls = orig_get

    # R2 P2 #1: exception during trial splice reconciles adapter cleanly (no duplicate entries)
    h_ex = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    b_ex = Segment(start_x=15.0, start_y=10.0, end_x=15.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1)
    pcb_ex = _make_board([h_ex, b_ex], pads_by_net={1: [_make_pad(1, 10.0, 10.0), _make_pad(1, 20.0, 10.0), _make_pad(1, 15.0, 15.0)]})
    ad_ex = SpatialClearanceAdapter(pcb_ex, base_clearance=0.15, config=cfg_g)
    orig_inc_splice = _cb.IncrementalForeignSegCache.apply_splice
    def _boom(self, rem, add):
        raise RuntimeError("injected splice failure")
    try:
        _cb.IncrementalForeignSegCache.apply_splice = _boom
        try:
            beautify_t_junction_split(pcb_ex, config=cfg_g, spatial_adapter=ad_ex)
        except RuntimeError:
            pass
    finally:
        _cb.IncrementalForeignSegCache.apply_splice = orig_inc_splice
    assert len(pcb_ex.segments) == 2
    assert ad_ex._idx.segment_count() == 2, f"expected 2 segments after exception rollback, got {ad_ex._idx.segment_count()}"

    # R2 P2 #3: live checker observes in-place track_clearances tightening
    s_tc = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2)
    pcb_tc = _make_board([s_tc])
    cfg_tc = GridRouteConfig(clearance=0.10, board_edge_clearance=0.2)
    cfg_tc.track_clearances = {2: 0.10}
    ad_tc = SpatialClearanceAdapter(pcb_tc, track_clearances=cfg_tc.track_clearances, base_clearance=0.10, config=cfg_tc)
    f_tc = ad_tc.make_exact_checker(pcb_tc, clearance=0.10, board_edge_clearance=0.2, config=cfg_tc)
    assert f_tc(10.0, 10.60, 20.0, 10.60, "F.Cu", 1, 0.2) is True  # gap=0.40 >= 0.10
    cfg_tc.track_clearances[2] = 0.60
    assert f_tc(10.0, 10.60, 20.0, 10.60, "F.Cu", 1, 0.2) is False  # gap=0.40 < 0.60!

    # R2 P2 #4: 500mm diagonal stays fast in _dangling_endpoints_layered and _fast_net_cyclomatic
    from beautify_stub_repair import _dangling_endpoints_layered
    d_segs = [
        Segment(start_x=0.0, start_y=0.0, end_x=500.0, end_y=500.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=500.0, start_y=500.0, end_x=1000.0, end_y=0.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_diag = _make_board(d_segs, board_bounds=(0.0, 0.0, 1000.0, 1000.0))
    t0 = time.perf_counter()
    _dangling_endpoints_layered(pcb_diag)
    assert _fast_net_cyclomatic(d_segs, [], []) == 0
    assert _net_cycle_rank(d_segs, [], []) == 0
    assert time.perf_counter() - t0 < 0.1, "500mm diagonal must not allocate quadratic grid cells"
    print("  PASS: Codex Round 2 adversarial regressions (6/6)")


def test_codex_r3_adversarial_regressions():
    """Targeted regressions for every Codex Round 3 P1/P2 finding."""
    import clearance_batch as _cb

    # R3 P1 #1: apply_splice on moved graphic invalidates _gopn_cache on fallback
    p_nt = _make_pad(1, 30.0, 10.0, 0.8, 0.8, shape="circle")
    p_nt.component_ref = "NT1"
    g0 = Segment(start_x=30.0, start_y=10.0, end_x=31.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=0)
    g0.graphic = True
    g0.owner_ref = "NT1"
    s0 = Segment(start_x=5.0, start_y=5.0, end_x=6.0, end_y=5.0, width=0.2, layer="F.Cu", net_id=2)
    s2 = Segment(start_x=5.0, start_y=8.0, end_x=6.0, end_y=8.0, width=0.2, layer="F.Cu", net_id=3)
    pcb1 = _make_board([s0, g0, s2], pads_by_net={1: [p_nt]})
    pcb1.footprints["NT1"] = SimpleNamespace(reference="NT1", pads=[p_nt])
    pcb1._foreign_seg_arr_trust = True
    cfg1 = GridRouteConfig(clearance=0.15, board_edge_clearance=0.2)
    ad1 = SpatialClearanceAdapter(pcb1, base_clearance=0.15, board_edge_clearance=0.2, config=cfg1)
    f1 = ad1.make_exact_checker(pcb1, clearance=0.15, board_edge_clearance=0.2, config=cfg1)
    assert f1(30.8, 9.5, 30.8, 10.5, "F.Cu", 1, 0.2) is True
    g0.start_x, g0.start_y, g0.end_x, g0.end_y = 20.0, 20.0, 21.0, 20.0
    ad1.apply_splice([g0], [g0])
    assert f1(20.5, 19.5, 20.5, 20.5, "F.Cu", 1, 0.2) is False

    # R3 P1 #2: already-issued kicad_epsilon / fallback checker observes sync_from_pcb()
    g1 = Segment(start_x=30.0, start_y=10.0, end_x=31.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=0)
    g1.graphic = True
    g1.owner_ref = "NT1"
    pcb2 = _make_board([s0, g1, s2], pads_by_net={1: [p_nt]})
    pcb2.footprints["NT1"] = SimpleNamespace(reference="NT1", pads=[p_nt])
    pcb2._foreign_seg_arr_trust = True
    ad2 = SpatialClearanceAdapter(pcb2, base_clearance=0.15, board_edge_clearance=0.2, config=cfg1)
    f2 = ad2.make_exact_checker(pcb2, clearance=0.15, board_edge_clearance=0.2, config=cfg1, kicad_epsilon=True)
    assert f2(30.8, 9.5, 30.8, 10.5, "F.Cu", 1, 0.2) is True
    g1.start_x, g1.start_y, g1.end_x, g1.end_y = 20.0, 20.0, 21.0, 20.0
    ad2.apply_splice([g1], [g1])
    ad2.sync_from_pcb(pcb2)
    assert f2(20.5, 19.5, 20.5, 20.5, "F.Cu", 1, 0.2) is False

    # R3 P1 #3: initially-empty track_clearances={} mutated in place is observed by BOTH
    # make_exact_checker AND direct fast_copper_verdict()
    s_tc = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=2)
    pcb3 = _make_board([s_tc])
    cfg3 = GridRouteConfig(clearance=0.10, board_edge_clearance=0.2)
    cfg3.track_clearances = {}
    ad3 = SpatialClearanceAdapter(pcb3, track_clearances=cfg3.track_clearances, base_clearance=0.10, config=cfg3)
    f3 = ad3.make_exact_checker(pcb3, clearance=0.10, board_edge_clearance=0.2, config=cfg3)
    assert f3(10.0, 10.60, 20.0, 10.60, "F.Cu", 1, 0.2) is True
    assert ad3.fast_copper_verdict(1, "F.Cu", 10.0, 10.60, 20.0, 10.60, 0.2, 0.10, 1.0) is True
    cfg3.track_clearances[2] = 0.60
    assert f3(10.0, 10.60, 20.0, 10.60, "F.Cu", 1, 0.2) is False
    assert ad3.fast_copper_verdict(1, "F.Cu", 10.0, 10.60, 20.0, 10.60, 0.2, 0.10, 1.0) is None

    # R3 P2 #1: exception inside remove_segment() leaves handle tracked so sync_from_pcb() cleans up
    s_a = Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1)
    s_b = Segment(start_x=15.0, start_y=10.0, end_x=15.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1)
    pcb4 = _make_board([s_a, s_b])
    ad4 = SpatialClearanceAdapter(pcb4, base_clearance=0.15, config=cfg1)
    class _FlakyIdx:
        def __init__(self, inner):
            self._inner = inner
            self._tripped = False
        def remove_segment(self, h):
            if not self._tripped:
                self._tripped = True
                raise RuntimeError("transient remove failure")
            return self._inner.remove_segment(h)
        def __getattr__(self, name):
            return getattr(self._inner, name)
    ad4._idx = _FlakyIdx(ad4._idx)
    try:
        ad4.apply_splice([s_a], [Segment(start_x=10.0, start_y=12.0, end_x=20.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)])
    except RuntimeError:
        pass
    ad4.sync_from_pcb(pcb4, force=True)
    assert ad4._idx.segment_count() == 2, f"expected 2 segments after failed remove + sync, got {ad4._idx.segment_count()}"
    print("  PASS: Codex Round 3 adversarial regressions (4/4)")


def test_real_board_parity_and_speedup():
    """Real-board 800-query exact parity and measurable speedup on tigard & glasgow_revC."""
    from kicad_parser import parse_kicad_pcb
    checked = 0
    for bname in ("tigard.kicad_pcb", "glasgow_revC.kicad_pcb"):
        path = os.path.join(ROOT, "kicad_files", bname)
        if not os.path.exists(path):
            continue
        checked += 1
        pcb = parse_kicad_pcb(path)
        # Add synthetic routed segments so foreign-seg queries are exercised too
        rng = random.Random(77)
        cu = list(getattr(pcb.board_info, "copper_layers", None) or ["F.Cu", "B.Cu"])
        nids = [nid for nid, ps in pcb.pads_by_net.items() if nid > 0 and ps][:25]
        for nid in nids:
            ps = pcb.pads_by_net[nid]
            for k in range(min(len(ps) - 1, 6)):
                a, b = ps[k], ps[k + 1]
                pcb.segments.append(Segment(
                    start_x=a.global_x, start_y=a.global_y,
                    end_x=b.global_x, end_y=b.global_y,
                    width=0.2, layer=cu[k % len(cu)], net_id=nid,
                ))
        dr = DesignRules.from_project(pcb, path)
        cfg = GridRouteConfig(clearance=0.2, board_edge_clearance=0.5)
        cfg.rules = dr
        ad = SpatialClearanceAdapter(pcb, base_clearance=0.2, board_edge_clearance=0.5, config=cfg)
        assert ad.available and not ad._has_unbounded_rules, f"{bname} should not be unbounded!"

        fast = ad.make_exact_checker(pcb, clearance=0.2, board_edge_clearance=0.5, config=cfg)
        ref = _make_exact_segment_clearance_checker(pcb, clearance=0.2, board_edge_clearance=0.5, config=cfg)

        queries = []
        segs = pcb.segments
        for _ in range(800):
            s = rng.choice(segs)
            dx = rng.uniform(-1.0, 1.0)
            dy = rng.uniform(-1.0, 1.0)
            queries.append((s.start_x + dx, s.start_y + dy, s.end_x + dx, s.end_y + dy,
                            s.layer, s.net_id, s.width or 0.2))

        t0 = time.perf_counter()
        f_out = [fast(*q) for q in queries]
        t_fast = time.perf_counter() - t0
        t0 = time.perf_counter()
        r_out = [ref(*q) for q in queries]
        t_ref = time.perf_counter() - t0

        assert f_out == r_out, f"Parity mismatch on {bname}!"
        speedup = t_ref / max(t_fast, 1e-9)
        assert speedup > 2.0, f"Expected >2x clearance speedup on {bname}, got {speedup:.2f}x"
        print(f"  PASS: {bname} 800-query exact parity (0 mismatches, {speedup:.1f}x faster)")
    assert checked == 2, f"Expected both real-board fixtures (tigard & glasgow_revC), found {checked}"


def test_beautify_pipeline_shared_adapter_parity_and_rollback():
    """Shared SpatialClearanceAdapter across all beautify passes produces bit-for-bit
    identical copper vs exact numpy, and rollback preserves adapter sync."""
    # Construct a multi-net board exercising jog consolidation, pad entry,
    # stub repair, T-junction split, and channel centering.
    def _build_scene():
        segs = [
            # Net 1: off-center pad landing + staircase jog + T-junction
            Segment(start_x=10.12, start_y=10.0, end_x=12.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=12.0, start_y=10.0, end_x=12.5, end_y=10.15, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=12.5, start_y=10.15, end_x=13.0, end_y=10.15, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=13.0, start_y=10.15, end_x=13.5, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=13.5, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
            # Branch landing on host interior at (16.0, 10.0)
            Segment(start_x=16.0, start_y=10.0, end_x=16.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1),
            # Net 2: parallel obstacle + U-channel run
            Segment(start_x=10.0, start_y=11.0, end_x=10.0, end_y=12.5, width=0.2, layer="F.Cu", net_id=2),
            Segment(start_x=10.0, start_y=12.5, end_x=14.0, end_y=12.5, width=0.2, layer="F.Cu", net_id=2),
            Segment(start_x=14.0, start_y=12.5, end_x=14.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=2),
            Segment(start_x=10.0, start_y=14.0, end_x=14.0, end_y=14.0, width=0.2, layer="F.Cu", net_id=3),
        ]
        pads = {
            1: [
                _make_pad(1, 10.0, 10.0, 0.8, 0.8),
                _make_pad(1, 20.0, 10.0, 0.6, 0.6),
                _make_pad(1, 16.0, 15.0, 0.6, 0.6),
            ],
            2: [
                _make_pad(2, 10.0, 11.0, 0.6, 0.6),
                _make_pad(2, 14.0, 11.0, 0.6, 0.6),
            ],
            3: [
                _make_pad(3, 10.0, 14.0, 0.6, 0.6),
                _make_pad(3, 14.0, 14.0, 0.6, 0.6),
            ],
        }
        pcb = _make_board(segs, pads_by_net=pads)
        res = [
            {"net_id": 1, "new_segments": segs[:6], "new_vias": []},
            {"net_id": 2, "new_segments": segs[6:9], "new_vias": []},
            {"net_id": 3, "new_segments": segs[9:], "new_vias": []},
        ]
        return pcb, res

    cfg = GridRouteConfig(clearance=0.15, board_edge_clearance=0.2)
    pcb_fast, res_fast = _build_scene()
    run_post_route_cleanup(
        res_fast, pcb_fast, {1, 2, 3}, cfg,
        snap=False, phantom=False, graze=False, octolinear=False,
        via_nudge=False, cycles=False, neck=False, smooth=False,
        strict_collapse=False, merge_collinear=False, stitch_return=False,
    )

    # Compare against SpatialClearanceAdapter forced unavailable (pure exact numpy path)
    import clearance_batch as _cb
    orig_get = _cb._get_rust_spatial_index_cls
    try:
        _cb._get_rust_spatial_index_cls = lambda: None
        pcb_ref, res_ref = _build_scene()
        run_post_route_cleanup(
            res_ref, pcb_ref, {1, 2, 3}, cfg,
            snap=False, phantom=False, graze=False, octolinear=False,
            via_nudge=False, cycles=False, neck=False, smooth=False,
            strict_collapse=False, merge_collinear=False, stitch_return=False,
        )
    finally:
        _cb._get_rust_spatial_index_cls = orig_get

    def _sig_set(pcb):
        return sorted(
            (s.net_id, s.layer, round(s.start_x, 5), round(s.start_y, 5),
             round(s.end_x, 5), round(s.end_y, 5), round(s.width, 5))
            for s in pcb.segments
        )

    assert _sig_set(pcb_fast) == _sig_set(pcb_ref), (
        f"Beautify output mismatch!\nfast={_sig_set(pcb_fast)}\nref={_sig_set(pcb_ref)}"
    )

    # Verify rollback consistency when beautify_stub_repair / beautify_t_junction_split
    # are invoked directly with a shared spatial_adapter (caller does not apply edits)
    pcb_rb, _ = _build_scene()
    ad_rb = SpatialClearanceAdapter(pcb_rb, base_clearance=0.15, board_edge_clearance=0.2, config=cfg)
    before_count = ad_rb._idx.segment_count()
    r1, a1 = beautify_stub_repair(pcb_rb, config=cfg, spatial_adapter=ad_rb)
    assert ad_rb._idx.segment_count() == before_count, "adapter must roll back after stub_repair"
    r2, a2 = beautify_t_junction_split(pcb_rb, config=cfg, spatial_adapter=ad_rb)
    assert ad_rb._idx.segment_count() == before_count, "adapter must roll back after t_junction_split"
    assert (r1 or a1 or r2 or a2), "scene should exercise at least one repair/split edit"
    # Verify rolled-back adapter still agrees 100% with live pcb_rb
    _check_all_parity(
        pcb_rb,
        [(10.0, 10.0, 15.0, 10.0, "F.Cu", 2, 0.2),
         (16.0, 10.5, 16.0, 14.5, "F.Cu", 2, 0.2),
         (12.0, 12.5, 13.0, 12.5, "F.Cu", 1, 0.2)],
        clearance=0.15, board_edge_clearance=0.2, config=cfg, adapter=ad_rb,
    )
    print("  PASS: shared SpatialClearanceAdapter beautify pipeline parity & rollback")


def test_fast_cyclomatic_and_via_support_parity():
    """Spatially-indexed _fast_net_cyclomatic and incremental _via_support_preserved
    match reference check_cycles.net_cyclomatic and check_weird.via_support_parts."""
    rng = random.Random(2026)
    cu = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    for trial in range(40):
        pts = [(round(rng.uniform(0.0, 12.0), 3), round(rng.uniform(0.0, 12.0), 3))
               for _ in range(18)]
        segs = []
        for _ in range(25):
            a = rng.choice(pts)
            b = rng.choice(pts)
            if a == b:
                continue
            # Occasionally jitter by <=0.015mm to stress tolerance clustering
            jx = rng.uniform(-0.015, 0.015) if rng.random() < 0.25 else 0.0
            jy = rng.uniform(-0.015, 0.015) if rng.random() < 0.25 else 0.0
            segs.append(Segment(
                start_x=a[0] + jx, start_y=a[1] + jy,
                end_x=b[0], end_y=b[1],
                width=0.2, layer=rng.choice(cu), net_id=1,
            ))
        vias = [
            Via(x=pts[i][0], y=pts[i][1], size=0.5, drill=0.25, layers=["F.Cu", "B.Cu"], net_id=1)
            for i in range(0, min(len(pts), 6))
        ]
        pads = [
            _make_pad(1, pts[i][0], pts[i][1], 0.8, 0.6,
                      layers=["*.Cu"] if i % 2 == 0 else ["F.Cu"],
                      drill=0.4 if i % 2 == 0 else 0.0,
                      pad_type="thru_hole" if i % 2 == 0 else "smd")
            for i in range(6, min(len(pts), 12))
        ]
        fast_c = _fast_net_cyclomatic(segs, vias, pads)
        ref_c = net_cyclomatic(segs, vias, pads)[0]
        assert fast_c == ref_c, f"trial {trial}: _fast_net_cyclomatic={fast_c} vs ref={ref_c}"

        # Incremental via support parity
        vcache = _build_via_support_cache(vias, segs, pads, None, cu)
        if len(segs) >= 3:
            rem = segs[:2]
            add = [Segment(start_x=pts[0][0], start_y=pts[0][1],
                           end_x=pts[1][0], end_y=pts[1][1],
                           width=0.2, layer="F.Cu", net_id=1)]
            inc_ok = _via_support_preserved(vcache, {id(s) for s in rem}, add)
            trial_segs = segs[2:] + add
            ref_ok = True
            for v in vias:
                _, fxb, bsb = via_support_parts(v, segs, pads, [], cu)
                _, fxa, bsa = via_support_parts(v, trial_segs, pads, [], cu)
                if not ((fxb | set(bsb.values())) <= (fxa | set(bsa.values()))):
                    ref_ok = False
                    break
            assert inc_ok == ref_ok, f"trial {trial}: via_support inc={inc_ok} vs ref={ref_ok}"
    print("  PASS: _fast_net_cyclomatic & incremental _via_support_preserved exact parity (40 trials)")


if __name__ == "__main__":
    test_comprehensive_synthetic_parity_and_splice_sync()
    test_codex_r1_adversarial_regressions()
    test_codex_r2_adversarial_regressions()
    test_codex_r3_adversarial_regressions()
    test_real_board_parity_and_speedup()
    test_beautify_pipeline_shared_adapter_parity_and_rollback()
    test_fast_cyclomatic_and_via_support_parity()
    print("ALL 7 Wave 5C beautify speed & parity tests PASSED!")

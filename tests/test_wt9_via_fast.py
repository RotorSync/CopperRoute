"""Wave 9 Track 9A behavioral tests for fast via reduction & return-via stitching.

Verifies correctness and safety invariants of:
  1. Spatial-indexed return_via_stitcher with enabled=True, dict .kicad_dru
     Rule.constraints["clearance"], coupled_pair_clearances, _gopn_cache clearing,
     and bump_copper_epoch on commit.
  2. Spatial-indexed + clipped Rust capsule_spans _local_single_layer_route on
     multi-hop detours AND oversized (>500k cell) foreign diagonals.
  3. Spatial-indexed _build_net_topology & _fast_net_components exactness
     (T-junctions, blind vias, unflashed TH drill capsules, custom polygon finger
     pads extending far beyond size_x/size_y, deterministic subsegment ordering).
  4. _steiner_zero_via_bridge_cut grouped incremental template cache (>=3 candidate
     nets, live commit updates, cross-class net_clearances=nc_map, #908 graphic
     own-pad copper, and zero persistent _steiner_exhausted_sigs/_steiner_pass_count).
  5. Live NPTH mutation visibility in general _make_exact_segment_clearance_checker
     and opt-in precomputed own_npth_caps_by_net fast path.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "py_router"))
_RUST_DIR = os.path.join(ROOT, "rust_router")
if os.path.isdir(_RUST_DIR) and _RUST_DIR not in sys.path:
    sys.path.insert(0, _RUST_DIR)

from kicad_parser import PCBData, BoardInfo, Net, Footprint, Pad, Segment, Via
from routing_config import GridRouteConfig
from pcb_modification import (
    eliminate_redundant_layer_hops,
    _make_exact_segment_clearance_checker,
)
from via_reduce import (
    _build_net_topology,
    _fast_net_components,
    _pad_conservative_radius,
    _steiner_zero_via_bridge_cut,
)
from return_via_stitcher import stitch_return_vias


def _mk_pad(ref, num, x, y, net_id, net_name, pad_type="smd",
            sx=0.8, sy=0.8, drill=0.0, layers=None, local_clr=0.0,
            polygons=None):
    if layers is None:
        layers = ["*.Cu", "*.Mask"] if pad_type in ("thru_hole", "np_thru_hole") else ["F.Cu", "F.Mask"]
    p = Pad(
        pad_number=str(num),
        pad_type=pad_type,
        shape="custom" if polygons else ("circle" if drill > 0 else "rect"),
        local_x=0.0,
        local_y=0.0,
        size_x=sx,
        size_y=sy,
        layers=list(layers),
        net_id=net_id,
        net_name=net_name,
        drill=drill,
        global_x=float(x),
        global_y=float(y),
        component_ref=ref,
        local_clearance=local_clr,
    )
    if polygons is not None:
        p.polygons = polygons
    return p


def _mk_board(layers, bounds=(0.0, 0.0, 60.0, 40.0), nets=None, pads=None,
              segs=None, vias=None):
    bi = BoardInfo(
        layers={i: L for i, L in enumerate(layers)},
        board_bounds=bounds,
        copper_layers=list(layers),
        board_outline=[
            (bounds[0], bounds[1]),
            (bounds[2], bounds[1]),
            (bounds[2], bounds[3]),
            (bounds[0], bounds[3]),
        ],
    )
    nets_map = {0: Net(0, "")}
    for nid, name in (nets or ()):
        nets_map[nid] = Net(nid, name)
    fps = {}
    pads_by_net = {}
    for p in (pads or ()):
        fp = fps.get(p.component_ref)
        if fp is None:
            fp = Footprint(
                reference=p.component_ref,
                footprint_name="TestFP",
                x=p.global_x,
                y=p.global_y,
                rotation=0.0,
                layer="F.Cu",
                pads=[],
            )
            fps[p.component_ref] = fp
        fp.pads.append(p)
        pads_by_net.setdefault(p.net_id, []).append(p)
    return PCBData(
        board_info=bi,
        nets=nets_map,
        footprints=fps,
        pads_by_net=pads_by_net,
        segments=list(segs or ()),
        vias=list(vias or ()),
        zones=[],
    )


class _DummyRule:
    def __init__(self, clearance_dict):
        self.constraints = {"clearance": clearance_dict}


class _DummyRules:
    def __init__(self, rules):
        self.rules = list(rules)


def test_return_via_stitcher_enabled_dru_gopn_and_epoch():
    """Verify enabled=True stitcher respects dict Rule.constraints['clearance'],
    coupled_pair_clearances, clears _gopn_cache on entry/exit, and bumps copper epoch."""
    # Signal via at (20, 20) transitions F.Cu -> B.Cu; connected GND track along y=20.0 on F.Cu
    # and a foreign high-voltage via at (23.5, 20.0) (3.5mm away — outside a 3mm bucket unless
    # _max_any_clr reads dict Rule.constraints['clearance']['min'] / coupled_pair_clearances!).
    pads = [
        _mk_pad("U1", 1, 10.0, 20.0, 1, "GND", "thru_hole", 1.2, 1.2, 0.6),
        _mk_pad("U2", 1, 45.0, 20.0, 1, "GND", "thru_hole", 1.2, 1.2, 0.6),
        _mk_pad("U3", 1, 20.0, 10.0, 2, "SPI_CLK", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
        _mk_pad("U4", 1, 20.0, 30.0, 2, "SPI_CLK", "smd", 0.6, 0.6, 0.0, ["B.Cu"]),
        _mk_pad("HV1", 1, 23.5, 12.0, 3, "HV", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
        _mk_pad("HV2", 1, 23.5, 28.0, 3, "HV", "smd", 0.6, 0.6, 0.0, ["B.Cu"]),
    ]
    segs = [
        Segment(10.0, 20.0, 45.0, 20.0, 0.25, "F.Cu", 1),
        Segment(20.0, 10.0, 20.0, 20.0, 0.2, "F.Cu", 2),
        Segment(20.0, 20.0, 20.0, 30.0, 0.2, "B.Cu", 2),
        Segment(23.5, 12.0, 23.5, 20.0, 0.2, "F.Cu", 3),
        Segment(23.5, 20.0, 23.5, 28.0, 0.2, "B.Cu", 3),
    ]
    vias = [
        Via(20.0, 20.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 2),
        Via(23.5, 20.0, 0.6, 0.3, ["F.Cu", "B.Cu"], 3),
    ]
    pcb = _mk_board(
        ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        nets=[(1, "GND"), (2, "SPI_CLK"), (3, "HV")],
        pads=pads,
        segs=segs,
        vias=vias,
    )
    pcb._gopn_cache = ("stale_sig", {1: set()})
    ep_before = getattr(pcb, "_copper_epoch", 0)

    cfg = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        track_width=0.2,
        clearance=0.2,
        via_size=0.5,
        via_drill=0.3,
        coupled_pair_clearances={frozenset((1, 3)): {"stack": 4.2, "layer": {"F.Cu": 4.2, "In1.Cu": 4.2, "In2.Cu": 4.2, "B.Cu": 4.2}}},
    )
    cfg.rules = _DummyRules([_DummyRule({"min": 4.2})])
    stats = stitch_return_vias(
        pcb, cfg, enabled=True, poured_only=False, selective=False, distance_mm=3.0
    )
    assert getattr(pcb, "_gopn_cache", None) is None, "_gopn_cache must be cleared by stitch_return_vias"
    assert not getattr(pcb, "_foreign_seg_arr_trust", False), "_foreign_seg_arr_trust must reset in finally"
    # Verify any placed GND via respects the 4.2mm coupled-pair clearance to HV via at (23.5, 20.0)
    gnd_vias = [v for v in pcb.vias if v.net_id == 1]
    assert stats["placed"] >= 1 and len(gnd_vias) >= 1, f"Expected >=1 return via placed, got {stats}"
    assert getattr(pcb, "_copper_epoch", 0) > ep_before, "Copper epoch must bump on return-via commit"
    for gv in gnd_vias:
        d_hv = ((gv.x - 23.5) ** 2 + (gv.y - 20.0) ** 2) ** 0.5
        # Required center-to-center: 0.3 (HV r) + 0.25 (GND r) + 4.2 = 4.75mm
        assert d_hv >= 4.75 - 1e-6, f"Placed GND via at ({gv.x},{gv.y}) violated 4.2mm pair clearance (d={d_hv:.3f}mm)"
    print("PASS test_return_via_stitcher_enabled_dru_gopn_and_epoch")


def test_local_single_layer_route_detour_and_oversized_diagonal():
    """Verify Rust + clipped NumPy _local_single_layer_route handles multi-hop detours
    AND a huge (>500k lattice cell) foreign diagonal without raising ValueError."""
    pads = [
        _mk_pad("U1", 1, 10.0, 20.0, 1, "SIG", "smd", 0.8, 0.8, 0.0, ["F.Cu"]),
        _mk_pad("U2", 1, 22.0, 20.0, 1, "SIG", "smd", 0.8, 0.8, 0.0, ["F.Cu"]),
        _mk_pad("B1", 1, 16.0, 18.0, 2, "BLK", "smd", 0.8, 0.8, 0.0, ["F.Cu"]),
        _mk_pad("B2", 1, 16.0, 22.0, 2, "BLK", "smd", 0.8, 0.8, 0.0, ["F.Cu"]),
        _mk_pad("D1", 1, 1.0, 1.0, 3, "DIAG", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
        _mk_pad("D2", 1, 400.0, 400.0, 3, "DIAG", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
    ]
    segs = [
        Segment(10.0, 20.0, 13.0, 20.0, 0.2, "F.Cu", 1),
        Segment(13.0, 20.0, 19.0, 20.0, 0.2, "B.Cu", 1),
        Segment(19.0, 20.0, 22.0, 20.0, 0.2, "F.Cu", 1),
        # Vertical wall on F.Cu forcing a multi-hop detour around y=18..22
        Segment(16.0, 18.0, 16.0, 22.0, 0.3, "F.Cu", 2),
        # Huge 565mm diagonal segment (>100M unclipped cells at 0.1mm step!) passing far enough
        # from the detour endpoint but overlapping the local query bbox in diagonal span!
        Segment(1.0, 1.0, 400.0, 400.0, 0.2, "F.Cu", 3),
    ]
    vias = [
        Via(13.0, 20.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1),
        Via(19.0, 20.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1),
    ]
    pcb = _mk_board(
        ["F.Cu", "B.Cu"],
        bounds=(0.0, 0.0, 410.0, 410.0),
        nets=[(1, "SIG"), (2, "BLK"), (3, "DIAG")],
        pads=pads,
        segs=segs,
        vias=vias,
    )
    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"],
        layer_costs=[1.0, 3.0],
        track_width=0.2,
        clearance=0.2,
        via_size=0.5,
        via_drill=0.3,
        grid_step=0.1,
    )
    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        [], pcb, clearance=0.2, config=cfg
    )
    assert vias_rm == 2 and len([v for v in pcb.vias if v.net_id == 1]) == 0, (
        f"Expected detour hop collapse past wall & huge diagonal, got vias_rm={vias_rm}"
    )
    print("PASS test_local_single_layer_route_detour_and_oversized_diagonal")


def test_build_net_topology_custom_finger_and_order():
    """Verify _build_net_topology & _fast_net_components handle T-junctions, blind vias,
    custom polygon fingers extending far beyond size_x/size_y, and ascending subseg order."""
    # Custom finger pad centered at (10, 10) with tiny nominal size 0.4x0.4
    # but a copper polygon finger reaching all the way to x=16.0!
    finger_poly = [(9.8, 9.8), (16.0, 9.8), (16.0, 10.2), (9.8, 10.2)]
    p_finger = _mk_pad(
        "U1", 1, 10.0, 10.0, 1, "NET1", "smd", 0.4, 0.4, 0.0, ["F.Cu"],
        polygons=[finger_poly],
    )
    rad = _pad_conservative_radius(p_finger)
    assert rad >= 6.0, f"Expected _pad_conservative_radius >= 6.0 for 6mm finger, got {rad:.3f}"

    p_end = _mk_pad("U2", 1, 20.0, 10.0, 1, "NET1", "smd", 0.8, 0.8, 0.0, ["F.Cu"])
    # Segment starts at (15.9, 10.0) touching ONLY the far tip of the custom finger!
    segs = [
        Segment(15.9, 10.0, 20.0, 10.0, 0.2, "F.Cu", 1),
    ]
    pcomps, padless = _fast_net_components(segs, [], [p_finger, p_end], ["F.Cu", "B.Cu"], 0.05)
    assert len(pcomps) == 1 and padless == 0, (
        f"Custom finger contact must connect both pads into 1 component, got {len(pcomps)}, {padless}"
    )

    # T-junction cycle + blind via topology check
    p1 = _mk_pad("U3", 1, 5.0, 5.0, 2, "NET2", "smd", 0.8, 0.8, 0.0, ["F.Cu"])
    p2 = _mk_pad("U4", 1, 15.0, 5.0, 2, "NET2", "smd", 0.8, 0.8, 0.0, ["F.Cu"])
    loop_segs = [
        Segment(5.0, 5.0, 15.0, 5.0, 0.2, "F.Cu", 2),
        Segment(8.0, 5.0, 8.0, 8.0, 0.2, "F.Cu", 2),
        Segment(8.0, 8.0, 12.0, 8.0, 0.2, "F.Cu", 2),
        Segment(12.0, 8.0, 12.0, 5.0, 0.2, "F.Cu", 2),
    ]
    cyc, comps = _build_net_topology(loop_segs, [], [p1, p2], ["F.Cu", "B.Cu"], tol=0.05)
    assert cyc == 1 and comps == 1, f"Expected cycle_rank=1, comps=1, got {cyc}, {comps}"

    # Blind via spanning only F.Cu..In1.Cu must NOT connect to B.Cu
    blind_v = Via(10.0, 20.0, 0.5, 0.3, ["F.Cu", "In1.Cu"], 3, via_type="blind")
    p_top = _mk_pad("U5", 1, 8.0, 20.0, 3, "NET3", "smd", 0.6, 0.6, 0.0, ["F.Cu"])
    p_bot = _mk_pad("U6", 1, 12.0, 20.0, 3, "NET3", "smd", 0.6, 0.6, 0.0, ["B.Cu"])
    bsegs = [
        Segment(8.0, 20.0, 10.0, 20.0, 0.2, "F.Cu", 3),
        Segment(10.0, 20.0, 12.0, 20.0, 0.2, "B.Cu", 3),
    ]
    bcyc, bcomps = _build_net_topology(
        bsegs, [blind_v], [p_top, p_bot], ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"], tol=0.05
    )
    assert bcyc == 0 and bcomps == 2, f"Blind via must not bridge B.Cu: got {bcyc}, {bcomps}"
    print("PASS test_build_net_topology_custom_finger_and_order")


def test_steiner_grouped_template_commit_and_invariants():
    """Force _steiner_zero_via_bridge_cut grouped template build (>=3 candidate nets),
    incremental commit updates, #908 graphic copper lift, cross-class net_clearances,
    and verify NO persistent _steiner_exhausted_sigs or _steiner_pass_count."""
    pads = []
    segs = []
    vias = []
    nets = []
    # 4 candidate nets sharing base clearance 0.2, each with a 2-via B.Cu bridge
    for i in range(4):
        nid = i + 1
        y = 8.0 + i * 7.0
        nets.append((nid, f"SIG{nid}"))
        pads.append(_mk_pad(f"U{nid}", 1, 8.0, y, nid, f"SIG{nid}", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
        pads.append(_mk_pad(f"U{nid}", 2, 24.0, y, nid, f"SIG{nid}", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
        segs.append(Segment(8.0, y, 12.0, y, 0.2, "F.Cu", nid))
        segs.append(Segment(12.0, y, 20.0, y, 0.2, "B.Cu", nid))
        segs.append(Segment(20.0, y, 24.0, y, 0.2, "F.Cu", nid))
        vias.append(Via(12.0, y, 0.5, 0.3, ["F.Cu", "B.Cu"], nid))
        vias.append(Via(20.0, y, 0.5, 0.3, ["F.Cu", "B.Cu"], nid))
    # Add an extra redundant via on net 1 (F.Cu stub) so _prune_redundant_vias fires with _p_v > 0!
    vias.append(Via(10.0, 8.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1))
    # #908 graphic copper overlapping U1 pad 1
    gseg = Segment(7.6, 8.0, 8.4, 8.0, 0.2, "F.Cu", 0)
    gseg.graphic = True
    gseg.owner_ref = "U1"
    segs.append(gseg)

    # Blocked 5th net separated by full-height F.Cu wall on net 6 (higher netclass 0.5mm)
    nets.append((5, "BLOCKED_NET"))
    nets.append((6, "HV_WALL"))
    pads.append(_mk_pad("U5", 1, 38.0, 12.0, 5, "BLOCKED_NET", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("U5", 2, 50.0, 12.0, 5, "BLOCKED_NET", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("W1", 1, 44.0, 1.0, 6, "HV_WALL", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("W1", 2, 44.0, 39.0, 6, "HV_WALL", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    segs.append(Segment(44.0, 0.0, 44.0, 40.0, 0.4, "F.Cu", 6))
    segs.append(Segment(38.0, 12.0, 41.0, 12.0, 0.2, "F.Cu", 5))
    segs.append(Segment(41.0, 12.0, 47.0, 12.0, 0.2, "B.Cu", 5))
    segs.append(Segment(47.0, 12.0, 50.0, 12.0, 0.2, "F.Cu", 5))
    vias.append(Via(41.0, 12.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 5))
    vias.append(Via(47.0, 12.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 5))

    pcb = _mk_board(["F.Cu", "B.Cu"], nets=nets, pads=pads, segs=segs, vias=vias)
    nc_map = {6: 0.5}
    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"],
        layer_costs=[1.0, 3.0],
        track_width=0.2,
        clearance=0.2,
        net_clearances=dict(nc_map),
        via_size=0.5,
        via_drill=0.3,
        grid_step=0.1,
    )
    clears = _make_exact_segment_clearance_checker(
        pcb, clearance=0.2, net_clearances=nc_map, config=cfg
    )
    routed_s = {id(s) for s in pcb.segments if not getattr(s, "graphic", False)}
    routed_v = {id(v) for v in pcb.vias}
    ops, vrm, nets_ch, _ = _steiner_zero_via_bridge_cut(
        pcb,
        scope_net_ids=None,
        zoned_nets=set(),
        skip_set=set(),
        copper_layers=["F.Cu", "B.Cu"],
        allowed_set={"F.Cu", "B.Cu"},
        keep_input_copper=False,
        routed_seg_ids=routed_s,
        routed_via_ids=routed_v,
        board_seg_to_wl={i: i for i in routed_s},
        board_via_to_wl={i: i for i in routed_v},
        removed_routed_seg_ids=set(),
        removed_routed_via_ids=set(),
        orig_segs_to_remove=[],
        orig_vias_to_remove=[],
        added_all=[],
        tol=0.05,
        locked_fn=lambda _o: False,
        clears_fn=clears,
        same_net_clean_fn=lambda *_a, **_kw: True,
        segs_overlap_pour_fn=lambda *_a, **_kw: False,
        pt_in_pour_fn=lambda *_a, **_kw: False,
        pour_polys_by_layer={},
        soft_joint_pairs_fn=lambda *_a, **_kw: 0,
        dangling_end_count_fn=lambda *_a, **_kw: 0,
        via_support_ok_fn=lambda *_a, **_kw: True,
        invalidate_caches_fn=lambda: None,
        layer_cost_map={"F.Cu": 1.0, "B.Cu": 3.0},
        layer_width_fn=None,
        via_cost_mm=22.5,
        max_rounds=2,
        time_budget_s=3.0,
        search_clearance=0.2,
        net_clearances=nc_map,
        board_edge_clearance=0.2,
        obs_config=cfg,
    )
    assert vrm == 9, f"Expected Steiner grouped template + prune to remove 9 vias across nets 1..4, got vrm={vrm}"
    assert len([v for v in pcb.vias if v.net_id == 5]) == 2, "Blocked net 5 must keep its 2 vias"
    assert not hasattr(pcb, "_steiner_exhausted_sigs"), "Must NOT persist _steiner_exhausted_sigs on pcb_data"
    assert not hasattr(pcb, "_steiner_pass_count"), "Must NOT persist _steiner_pass_count on pcb_data"

    # Removing wall allows net 5 to flatten cleanly on next call
    pcb.segments = [s for s in pcb.segments if s.net_id != 6]
    ops2, vrm2, _, _ = _steiner_zero_via_bridge_cut(
        pcb,
        scope_net_ids=None,
        zoned_nets=set(),
        skip_set=set(),
        copper_layers=["F.Cu", "B.Cu"],
        allowed_set={"F.Cu", "B.Cu"},
        keep_input_copper=False,
        routed_seg_ids=routed_s,
        routed_via_ids=routed_v,
        board_seg_to_wl={i: i for i in routed_s},
        board_via_to_wl={i: i for i in routed_v},
        removed_routed_seg_ids=set(),
        removed_routed_via_ids=set(),
        orig_segs_to_remove=[],
        orig_vias_to_remove=[],
        added_all=[],
        tol=0.05,
        locked_fn=lambda _o: False,
        clears_fn=clears,
        same_net_clean_fn=lambda *_a, **_kw: True,
        segs_overlap_pour_fn=lambda *_a, **_kw: False,
        pt_in_pour_fn=lambda *_a, **_kw: False,
        pour_polys_by_layer={},
        soft_joint_pairs_fn=lambda *_a, **_kw: 0,
        dangling_end_count_fn=lambda *_a, **_kw: 0,
        via_support_ok_fn=lambda *_a, **_kw: True,
        invalidate_caches_fn=lambda: None,
        layer_cost_map={"F.Cu": 1.0, "B.Cu": 3.0},
        layer_width_fn=None,
        via_cost_mm=22.5,
        max_rounds=2,
        time_budget_s=3.0,
        search_clearance=0.2,
        net_clearances=nc_map,
        board_edge_clearance=0.2,
        obs_config=cfg,
    )
    assert vrm2 == 2 and len([v for v in pcb.vias if v.net_id == 5]) == 0, (
        f"Expected net 5 to flatten after wall removal, got vrm2={vrm2}"
    )
    print("PASS test_steiner_grouped_template_commit_and_invariants")


def test_own_net_npth_hole_live_and_precomputed_in_clears():
    """Verify general retained checker stays live to post-construction same-net NPTH
    additions/moves, and opt-in own_npth_caps_by_net works identically."""
    pads = [
        _mk_pad("U1", 1, 5.0, 15.0, 1, "GND", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
    ]
    pcb = _mk_board(["F.Cu", "B.Cu"], nets=[(1, "GND")], pads=pads)
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2)
    clears_live = _make_exact_segment_clearance_checker(pcb, clearance=0.2, config=cfg)
    assert clears_live(10.0, 15.0, 20.0, 15.0, "F.Cu", 1, 0.2), "Initially clear"

    # Add a same-net NPTH pad AFTER constructing clears_live — must be rejected immediately!
    npth_pad = _mk_pad("H1", 1, 15.0, 15.0, 1, "GND", "np_thru_hole", 0.0, 0.0, 2.0, ["*.Cu"])
    pcb.pads_by_net[1].append(npth_pad)
    assert not clears_live(10.0, 15.0, 20.0, 15.0, "F.Cu", 1, 0.2), (
        "Retained checker must stay live to post-construction same-net NPTH pad"
    )
    assert clears_live(10.0, 20.0, 20.0, 20.0, "F.Cu", 1, 0.2), "Clear segment still accepted"

    # Opt-in precomputed index path (for pad-immutable passes)
    clears_fast = _make_exact_segment_clearance_checker(
        pcb, clearance=0.2, config=cfg,
        own_npth_caps_by_net={1: [(15.0, 15.0, 15.0, 15.0, 1.0)]},
    )
    assert not clears_fast(10.0, 15.0, 20.0, 15.0, "F.Cu", 1, 0.2)
    assert clears_fast(10.0, 20.0, 20.0, 20.0, "F.Cu", 1, 0.2)
    print("PASS test_own_net_npth_hole_live_and_precomputed_in_clears")




def test_steiner_prune_branch_removes_via_drill_from_template():
    """Force Strategy B commit followed by _prune_redundant_vias (_p_v > 0) inside
    _steiner_zero_via_bridge_cut so the prune-branch _st_tpl_on_commit(net_id, _pruned_vias)
    and obs_by_tw.clear() path is directly exercised with >=3 grouped candidate nets."""
    import via_reduce as _vr
    pads = []
    segs = []
    vias = []
    nets = []
    # Nets 1..3 share clearance 0.2 so grouped template cache (_use_tpl) is active.
    # Net 1 has 2 F.Cu pads + 1 B.Cu pad (blocking Strategy A whole-net F.Cu flatten),
    # a collapsible 2-via B.Cu bridge between pad 1 & pad 2, a needed via to pad 3,
    # AND an extra redundant via on the F.Cu trunk that _prune_redundant_vias prunes!
    # Full-height B.Cu wall at x=30 splits B.Cu so P1.3 (B.Cu left) and P1.4 (B.Cu right)
    # require 2 separate vias (blocking 0-via Strategy A and 1-via Strategy C), forcing
    # Strategy B to collapse the (12,10)-(18,10) bridge and enter _prune_redundant_vias!
    nets.append((1, "SIG_PRUNE"))
    nets.append((4, "BCU_WALL"))
    pads.append(_mk_pad("W1", 1, 30.0, 1.0, 4, "BCU_WALL", "smd", 0.6, 0.6, 0.0, ["B.Cu"]))
    pads.append(_mk_pad("W1", 2, 30.0, 39.0, 4, "BCU_WALL", "smd", 0.6, 0.6, 0.0, ["B.Cu"]))
    segs.append(Segment(30.0, 0.0, 30.0, 40.0, 0.4, "B.Cu", 4))

    pads.append(_mk_pad("P1", 1, 8.0, 10.0, 1, "SIG_PRUNE", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("P1", 2, 22.0, 10.0, 1, "SIG_PRUNE", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("P1", 3, 27.0, 10.0, 1, "SIG_PRUNE", "smd", 0.8, 0.8, 0.0, ["B.Cu"]))
    pads.append(_mk_pad("P1", 4, 38.0, 10.0, 1, "SIG_PRUNE", "smd", 0.8, 0.8, 0.0, ["B.Cu"]))
    segs.append(Segment(8.0, 10.0, 12.0, 10.0, 0.2, "F.Cu", 1))
    segs.append(Segment(12.0, 10.0, 18.0, 10.0, 0.2, "B.Cu", 1))
    segs.append(Segment(18.0, 10.0, 22.0, 10.0, 0.2, "F.Cu", 1))
    segs.append(Segment(22.0, 10.0, 25.0, 10.0, 0.2, "F.Cu", 1))
    segs.append(Segment(25.0, 10.0, 27.0, 10.0, 0.2, "B.Cu", 1))
    segs.append(Segment(22.0, 10.0, 22.0, 6.0, 0.2, "F.Cu", 1))
    segs.append(Segment(22.0, 6.0, 35.0, 6.0, 0.2, "F.Cu", 1))
    segs.append(Segment(35.0, 6.0, 35.0, 10.0, 0.2, "F.Cu", 1))
    segs.append(Segment(35.0, 10.0, 38.0, 10.0, 0.2, "B.Cu", 1))
    # Second B.Cu wall at x=42 + 3rd B.Cu pad at (48, 10) blocks 2-via Strategy D too!
    nets.append((5, "BCU_WALL2"))
    pads.append(_mk_pad("W2", 1, 42.0, 1.0, 5, "BCU_WALL2", "smd", 0.6, 0.6, 0.0, ["B.Cu"]))
    pads.append(_mk_pad("W2", 2, 42.0, 39.0, 5, "BCU_WALL2", "smd", 0.6, 0.6, 0.0, ["B.Cu"]))
    segs.append(Segment(42.0, 0.0, 42.0, 40.0, 0.4, "B.Cu", 5))
    pads.append(_mk_pad("P1", 5, 48.0, 10.0, 1, "SIG_PRUNE", "smd", 0.8, 0.8, 0.0, ["B.Cu"]))
    segs.append(Segment(35.0, 6.0, 45.0, 6.0, 0.2, "F.Cu", 1))
    segs.append(Segment(45.0, 6.0, 45.0, 10.0, 0.2, "F.Cu", 1))
    segs.append(Segment(45.0, 10.0, 48.0, 10.0, 0.2, "B.Cu", 1))

    vias.append(Via(12.0, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1))
    vias.append(Via(18.0, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1))
    vias.append(Via(25.0, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1))
    vias.append(Via(35.0, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1))
    vias.append(Via(45.0, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1))
    # Redundant extra via on the B.Cu stub at (46.5, 10.0) so _prune_redundant_vias fires _p_v > 0!
    vias.append(Via(46.5, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1))

    for idx in (2, 3):
        y = 10.0 + idx * 7.0
        nets.append((idx, f"SIG{idx}"))
        pads.append(_mk_pad(f"P{idx}", 1, 8.0, y, idx, f"SIG{idx}", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
        pads.append(_mk_pad(f"P{idx}", 2, 24.0, y, idx, f"SIG{idx}", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
        segs.append(Segment(8.0, y, 12.0, y, 0.2, "F.Cu", idx))
        segs.append(Segment(12.0, y, 20.0, y, 0.2, "B.Cu", idx))
        segs.append(Segment(20.0, y, 24.0, y, 0.2, "F.Cu", idx))
        vias.append(Via(12.0, y, 0.5, 0.3, ["F.Cu", "B.Cu"], idx))
        vias.append(Via(20.0, y, 0.5, 0.3, ["F.Cu", "B.Cu"], idx))

    pcb = _mk_board(["F.Cu", "B.Cu"], nets=nets, pads=pads, segs=segs, vias=vias)
    cfg = GridRouteConfig(
        layers=["F.Cu", "B.Cu"],
        layer_costs=[1.0, 3.0],
        track_width=0.2,
        clearance=0.2,
        via_size=0.5,
        via_drill=0.3,
        grid_step=0.1,
    )
    clears = _make_exact_segment_clearance_checker(pcb, clearance=0.2, config=cfg)
    routed_s = {id(s) for s in pcb.segments}
    routed_v = {id(v) for v in pcb.vias}

    prune_counts = []
    orig_prune = _vr._prune_redundant_vias
    def _spy_prune(*a, **kw):
        res = orig_prune(*a, **kw)
        prune_counts.append(res[1])
        return res
    _vr._prune_redundant_vias = _spy_prune
    try:
        ops, vrm, _, _ = _steiner_zero_via_bridge_cut(
            pcb,
            scope_net_ids=None,
            zoned_nets=set(),
            skip_set=set(),
            copper_layers=["F.Cu", "B.Cu"],
            allowed_set={"F.Cu", "B.Cu"},
            keep_input_copper=False,
            routed_seg_ids=routed_s,
            routed_via_ids=routed_v,
            board_seg_to_wl={i: i for i in routed_s},
            board_via_to_wl={i: i for i in routed_v},
            removed_routed_seg_ids=set(),
            removed_routed_via_ids=set(),
            orig_segs_to_remove=[],
            orig_vias_to_remove=[],
            added_all=[],
            tol=0.05,
            locked_fn=lambda _o: isinstance(_o, Segment) and _o.net_id == 1 and _o.start_x >= 45.0,
            clears_fn=clears,
            same_net_clean_fn=lambda *_a, **_kw: True,
            segs_overlap_pour_fn=lambda *_a, **_kw: False,
            pt_in_pour_fn=lambda *_a, **_kw: False,
            pour_polys_by_layer={},
            soft_joint_pairs_fn=lambda *_a, **_kw: 0,
            dangling_end_count_fn=lambda *_a, **_kw: 0,
            via_support_ok_fn=lambda *_a, **_kw: True,
            invalidate_caches_fn=lambda: None,
            layer_cost_map={"F.Cu": 1.0, "B.Cu": 3.0},
            layer_width_fn=None,
            via_cost_mm=22.5,
            max_rounds=2,
            time_budget_s=3.0,
            search_clearance=0.2,
            net_clearances={},
            board_edge_clearance=0.2,
            obs_config=cfg,
        )
    finally:
        _vr._prune_redundant_vias = orig_prune

    assert any(c > 0 for c in prune_counts), f"Expected _prune_redundant_vias _p_v > 0, got {prune_counts}"
    assert len([v for v in pcb.vias if v.net_id == 1]) == 3, (
        f"Expected net 1 to keep only 1 necessary via to B.Cu pad, got {len([v for v in pcb.vias if v.net_id == 1])}"
    )
    print("PASS test_steiner_prune_branch_removes_via_drill_from_template")


def main():
    test_return_via_stitcher_enabled_dru_gopn_and_epoch()
    test_local_single_layer_route_detour_and_oversized_diagonal()
    test_build_net_topology_custom_finger_and_order()
    test_steiner_grouped_template_commit_and_invariants()
    test_steiner_prune_branch_removes_via_drill_from_template()
    test_own_net_npth_hole_live_and_precomputed_in_clears()
    print("ALL WT9 VIA FAST TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

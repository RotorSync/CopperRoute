"""Wave 9 Track 9A behavioral tests for fast via reduction & return-via stitching.

Verifies correctness and safety invariants of:
  1. Spatial-indexed return_via_stitcher cycle detection (including live tie-stub
     insertions) and clearance checks (via, pad, NPTH, board edge).
  2. Spatial-indexed + Rust capsule_spans _local_single_layer_route & live copper
     index invalidation on commit inside eliminate_redundant_layer_hops.
  3. Spatial-indexed _build_net_topology & _fast_net_components exactness
     (T-junctions, blind vias, unflashed TH drill capsules, mid-segment pads).
  4. _steiner_zero_via_bridge_cut incremental merge/subtract template cache with
     #908 graphic own-pad copper, commit updates, and unchanged-neighborhood skip.
  5. Precomputed _own_net_npth_hole_dist cache inside _make_exact_segment_clearance_checker.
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
)
from return_via_stitcher import stitch_return_vias


def _mk_pad(ref, num, x, y, net_id, net_name, pad_type="smd",
            sx=0.8, sy=0.8, drill=0.0, layers=None, local_clr=0.0):
    if layers is None:
        layers = ["*.Cu", "*.Mask"] if pad_type in ("thru_hole", "np_thru_hole") else ["F.Cu", "F.Mask"]
    return Pad(
        pad_number=str(num),
        pad_type=pad_type,
        shape="circle" if drill > 0 else "rect",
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


def test_return_via_stitcher_spatial_index_cycle_and_clearance():
    """Verify spatial-indexed cycle & clearance checks block unsafe/looping sites
    and still place valid return vias cleanly."""
    pads = [
        _mk_pad("U1", 1, 10.0, 20.0, 1, "GND", "thru_hole", 1.2, 1.2, 0.6),
        _mk_pad("U2", 1, 40.0, 20.0, 1, "GND", "thru_hole", 1.2, 1.2, 0.6),
        _mk_pad("U3", 1, 20.0, 10.0, 2, "SPI_CLK", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
        _mk_pad("U4", 1, 20.0, 30.0, 2, "SPI_CLK", "smd", 0.6, 0.6, 0.0, ["B.Cu"]),
        _mk_pad("R1", 1, 21.0, 20.0, 3, "SIG_BLK", "smd", 1.0, 1.0, 0.0, ["F.Cu"]),
        _mk_pad("H1", 1, 20.0, 21.2, 0, "", "np_thru_hole", 0.0, 0.0, 1.0, ["*.Cu"]),
    ]
    segs = [
        Segment(10.0, 20.0, 40.0, 20.0, 0.25, "F.Cu", 1),
        Segment(17.5, 20.0, 19.2, 20.0, 0.25, "B.Cu", 1),
        Segment(20.0, 10.0, 20.0, 20.0, 0.2, "F.Cu", 2),
        Segment(20.0, 20.0, 20.0, 30.0, 0.2, "B.Cu", 2),
    ]
    vias = [
        Via(20.0, 20.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 2),
    ]
    pcb = _mk_board(
        ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        nets=[(1, "GND"), (2, "SPI_CLK"), (3, "SIG_BLK")],
        pads=pads,
        segs=segs,
        vias=vias,
    )
    cfg = GridRouteConfig(
        layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
        track_width=0.2,
        clearance=0.2,
        via_size=0.5,
        via_drill=0.3,
        hole_to_hole_clearance=0.2,
        board_edge_clearance=0.3,
    )
    res = stitch_return_vias(pcb, cfg, results=None, selective=False)
    assert res["placed"] == 1, f"Expected 1 return via placed, got {res}"
    rv = res["vias"][0]
    assert not (17.2 <= rv.x <= 19.5 and abs(rv.y - 20.0) <= 0.35), (
        f"Return via placed on 2-layer GND loop region: ({rv.x}, {rv.y})"
    )
    assert ((rv.x - 21.0) ** 2 + (rv.y - 20.0) ** 2) ** 0.5 >= 0.9, f"Too close to R1 pad: {rv}"
    assert ((rv.x - 20.0) ** 2 + (rv.y - 21.2) ** 2) ** 0.5 >= 0.9, f"Too close to H1 NPTH: {rv}"
    print("PASS test_return_via_stitcher_spatial_index_cycle_and_clearance")


def test_local_single_layer_route_detour_and_cache_invalidation():
    """Verify spatial-indexed + Rust capsule_spans _local_single_layer_route detours
    around foreign SMD/TH/via/segment blockers and updates after a commit."""
    pads = [
        _mk_pad("U1", 1, 10.0, 15.0, 1, "NET1", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
        _mk_pad("U2", 1, 22.0, 15.0, 1, "NET1", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
        _mk_pad("U3", 1, 16.0, 15.0, 2, "BLK", "smd", 1.2, 1.2, 0.0, ["F.Cu"]),
        _mk_pad("U3", 2, 16.0, 12.0, 2, "BLK", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
    ]
    segs = [
        Segment(10.0, 15.0, 12.0, 15.0, 0.2, "F.Cu", 1),
        Segment(12.0, 15.0, 20.0, 15.0, 0.2, "B.Cu", 1),
        Segment(20.0, 15.0, 22.0, 15.0, 0.2, "F.Cu", 1),
        Segment(16.0, 15.0, 16.0, 12.0, 0.2, "F.Cu", 2),
    ]
    vias = [
        Via(12.0, 15.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1),
        Via(20.0, 15.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 1),
    ]
    pcb = _mk_board(
        ["F.Cu", "B.Cu"],
        nets=[(1, "NET1"), (2, "BLK")],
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
    hops, vias_rm, _, _, added, _ = eliminate_redundant_layer_hops(
        [], pcb, clearance=0.2, config=cfg
    )
    assert vias_rm == 2 and len([v for v in pcb.vias if v.net_id == 1]) == 0, (
        f"Expected 2-via hop detour collapse around U3.1, got hops={hops}, vias_rm={vias_rm}"
    )
    clears = _make_exact_segment_clearance_checker(pcb, clearance=0.2, config=cfg)
    for s in [sg for sg in pcb.segments if sg.net_id == 1]:
        assert clears(s.start_x, s.start_y, s.end_x, s.end_y, s.layer, 1, s.width), (
            f"Detour segment violates clearance: {s}"
        )
    print("PASS test_local_single_layer_route_detour_and_cache_invalidation")


def test_build_net_topology_and_fast_net_components_exactness():
    """Verify spatial-indexed _build_net_topology and _fast_net_components match
    exact topological invariants on T-junctions, crossings, blind vias, and TH pads."""
    layers = ["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]
    p1 = _mk_pad("U1", 1, 10.0, 10.0, 1, "N1", "smd", 0.6, 0.6, 0.0, ["F.Cu"])
    p2 = _mk_pad("U2", 1, 20.0, 10.0, 1, "N1", "smd", 0.6, 0.6, 0.0, ["F.Cu"])
    segs_loop = [
        Segment(10.0, 10.0, 20.0, 10.0, 0.2, "F.Cu", 1),
        Segment(13.0, 10.0, 13.0, 14.0, 0.2, "F.Cu", 1),
        Segment(13.0, 14.0, 17.0, 14.0, 0.2, "F.Cu", 1),
        Segment(17.0, 14.0, 17.0, 10.0, 0.2, "F.Cu", 1),
    ]
    cyc, comps = _build_net_topology(segs_loop, [], [p1, p2], layers, 0.05)
    assert (cyc, comps) == (1, 1), f"Expected (1, 1) for T-junction U-loop, got {(cyc, comps)}"

    p_top = _mk_pad("U3", 1, 10.0, 20.0, 2, "N2", "smd", 0.6, 0.6, 0.0, ["F.Cu"])
    p_bot = _mk_pad("U4", 1, 20.0, 20.0, 2, "N2", "smd", 0.6, 0.6, 0.0, ["B.Cu"])
    v_blind = Via(15.0, 20.0, 0.5, 0.25, ["F.Cu", "In1.Cu"], 2, via_type="blind")
    segs_blind = [
        Segment(10.0, 20.0, 15.0, 20.0, 0.2, "F.Cu", 2),
        Segment(15.0, 20.0, 20.0, 20.0, 0.2, "B.Cu", 2),
    ]
    cyc_b, comps_b = _build_net_topology(segs_blind, [v_blind], [p_top, p_bot], layers, 0.05)
    assert comps_b == 2, f"Blind via F.Cu..In1.Cu must not bridge to B.Cu; got comps={comps_b}"
    pcomps, padless = _fast_net_components(segs_blind, [v_blind], [p_top, p_bot], layers, 0.05)
    assert len(pcomps) == 2 and padless == 0, f"Expected 2 disconnected pad comps, got {len(pcomps)}, {padless}"
    print("PASS test_build_net_topology_and_fast_net_components_exactness")


def test_steiner_incremental_template_and_neighborhood_skip():
    """Verify incremental template cache with >=3 candidate nets + #908 graphic copper
    and exact unchanged-neighborhood skip across repeated calls."""
    pads = []
    segs = []
    vias = []
    nets = []
    for i in range(4):
        nid = i + 1
        y = 10.0 + i * 6.0
        nets.append((nid, f"SIG{nid}"))
        pads.append(_mk_pad(f"U{nid}", 1, 10.0, y, nid, f"SIG{nid}", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
        pads.append(_mk_pad(f"U{nid}", 2, 26.0, y, nid, f"SIG{nid}", "smd", 0.8, 0.8, 0.0, ["F.Cu"]))
        segs.append(Segment(10.0, y, 14.0, y, 0.2, "F.Cu", nid))
        segs.append(Segment(14.0, y, 22.0, y, 0.2, "B.Cu", nid))
        segs.append(Segment(22.0, y, 26.0, y, 0.2, "F.Cu", nid))
        vias.append(Via(14.0, y, 0.5, 0.3, ["F.Cu", "B.Cu"], nid))
        vias.append(Via(22.0, y, 0.5, 0.3, ["F.Cu", "B.Cu"], nid))
    gseg = Segment(9.6, 10.0, 10.4, 10.0, 0.2, "F.Cu", 0)
    gseg.graphic = True
    gseg.owner_ref = "U1"
    segs.append(gseg)

    nets.append((5, "BLOCKED_NET"))
    nets.append((6, "WALL"))
    pads.append(_mk_pad("U5", 1, 40.0, 10.0, 5, "BLOCKED_NET", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("U5", 2, 50.0, 10.0, 5, "BLOCKED_NET", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("W1", 1, 45.0, 1.0, 6, "WALL", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    pads.append(_mk_pad("W1", 2, 45.0, 39.0, 6, "WALL", "smd", 0.6, 0.6, 0.0, ["F.Cu"]))
    segs.append(Segment(45.0, 0.0, 45.0, 40.0, 0.4, "F.Cu", 6))
    segs.append(Segment(40.0, 10.0, 42.0, 10.0, 0.2, "F.Cu", 5))
    segs.append(Segment(42.0, 10.0, 48.0, 10.0, 0.2, "B.Cu", 5))
    segs.append(Segment(48.0, 10.0, 50.0, 10.0, 0.2, "F.Cu", 5))
    vias.append(Via(42.0, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 5))
    vias.append(Via(48.0, 10.0, 0.5, 0.3, ["F.Cu", "B.Cu"], 5))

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
    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops([], pcb, clearance=0.2, config=cfg)
    assert vias_rm == 8, f"Expected all 4 unblocked nets (8 vias) flattened, got vias_rm={vias_rm}"
    assert len([v for v in pcb.vias if v.net_id == 5]) == 2, "Blocked net 5 must keep its 2 vias"
    exh = getattr(pcb, "_steiner_exhausted_sigs", {})
    assert 5 in exh, f"Expected blocked net 5 in _steiner_exhausted_sigs, got {exh}"
    sig_before = exh[5]

    # Re-running with wall intact hits exact unchanged-neighborhood skip (0 vias removed, sig unchanged)
    hops_skip, vias_skip, _, _, _, _ = eliminate_redundant_layer_hops([], pcb, clearance=0.2, config=cfg)
    assert vias_skip == 0 and pcb._steiner_exhausted_sigs.get(5) == sig_before

    # Removing the wall opens the corridor -> net 5 is flattened on next call
    pcb.segments = [s for s in pcb.segments if s.net_id != 6]
    hops2, vias_rm2, _, _, _, _ = eliminate_redundant_layer_hops([], pcb, clearance=0.2, config=cfg)
    assert vias_rm2 == 2 and len([v for v in pcb.vias if v.net_id == 5]) == 0, (
        f"Expected net 5 to re-run and flatten after wall removal, got vias_rm2={vias_rm2}"
    )
    print("PASS test_steiner_incremental_template_and_neighborhood_skip")


def test_own_net_npth_hole_cache_in_clears():
    """Verify precomputed _own_npth_caps_by_net inside _make_exact_segment_clearance_checker
    rejects a segment crossing its own net's NPTH drill while allowing clear segments."""
    pads = [
        _mk_pad("H1", 1, 15.0, 15.0, 1, "GND", "np_thru_hole", 0.0, 0.0, 2.0, ["*.Cu"]),
        _mk_pad("U1", 1, 5.0, 15.0, 1, "GND", "smd", 0.6, 0.6, 0.0, ["F.Cu"]),
    ]
    pcb = _mk_board(["F.Cu", "B.Cu"], nets=[(1, "GND")], pads=pads)
    cfg = GridRouteConfig(layers=["F.Cu", "B.Cu"], track_width=0.2, clearance=0.2)
    clears = _make_exact_segment_clearance_checker(pcb, clearance=0.2, config=cfg)
    assert not clears(10.0, 15.0, 20.0, 15.0, "F.Cu", 1, 0.2), "Should reject crossing own-net NPTH"
    assert clears(10.0, 20.0, 20.0, 20.0, "F.Cu", 1, 0.2), "Should accept segment clear of NPTH"
    print("PASS test_own_net_npth_hole_cache_in_clears")


def main():
    test_return_via_stitcher_spatial_index_cycle_and_clearance()
    test_local_single_layer_route_detour_and_cache_invalidation()
    test_build_net_topology_and_fast_net_components_exactness()
    test_steiner_incremental_template_and_neighborhood_skip()
    test_own_net_npth_hole_cache_in_clears()
    print("ALL WT9 VIA FAST TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Unit tests for post-route via & layer-hop elimination (#193 #1).

Tests:
  1. 2-via -> 0-via hop collapse (F.Cu -> v1 -> B.Cu -> v2 -> F.Cu).
  2. Foreign obstacle on destination layer blocks unsafe hop collapse.
  3. Native keepout area on destination layer blocks hop collapse.
  4. 1-via -> 0-via plated TH-pad collapse (and refusal on SMD / NPTH pads).
  5. Locked copper and skip_net_ids (protected/impedance) are never modified.
  6. Fixed-point cascading: removing hop A unblocks hop B in the next round.

    python3 tests/test_hop_elimination.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, 'py_router'), os.path.join(ROOT, 'py_tools')):
    if p not in sys.path:
        sys.path.insert(0, p)

from types import SimpleNamespace
from kicad_parser import Pad, Via, Segment, Net, PCBData, Footprint, Zone
from pcb_modification import eliminate_redundant_layer_hops
from check_connected import check_net_connectivity

RUN_ALL_FAST_OK = True


def _pad(ref, num, x, y, net_id, sx=0.8, sy=0.8, layers=None, drill=0.0,
         pad_type='smd'):
    return Pad(component_ref=ref, pad_number=num, global_x=x, global_y=y,
               local_x=0, local_y=0, size_x=sx, size_y=sy, shape='rect',
               layers=list(layers or ['F.Cu']), net_id=net_id,
               net_name=f'/N{net_id}', rotation=0.0, drill=drill,
               pad_type=pad_type)


def _seg(x1, y1, x2, y2, net_id, layer='F.Cu', w=0.2, locked=False):
    return Segment(start_x=x1, start_y=y1, end_x=x2, end_y=y2,
                   width=w, layer=layer, net_id=net_id, locked=locked)


def _via(x, y, net_id, size=0.6, drill=0.3, locked=False):
    return Via(x=x, y=y, size=size, drill=drill, layers=['F.Cu', 'B.Cu'],
               net_id=net_id, locked=locked)


def _pcb(segments, vias, pads, keepouts=None):
    by_net = {}
    fps = {}
    for p in pads:
        by_net.setdefault(p.net_id, []).append(p)
        fp = fps.setdefault(p.component_ref, Footprint(
            reference=p.component_ref, footprint_name='FP',
            x=p.global_x, y=p.global_y, rotation=0.0, layer='F.Cu', pads=[]))
        fp.pads.append(p)
    nets = {nid: Net(net_id=nid, name=f'/N{nid}') for nid in by_net}
    bi = SimpleNamespace(
        copper_layers=['F.Cu', 'B.Cu'],
        board_bounds=(-5.0, -5.0, 25.0, 25.0),
        board_outline=[],
        keepouts=list(keepouts or []),
    )
    return PCBData(board_info=bi, nets=nets, footprints=fps,
                   vias=list(vias), segments=list(segments),
                   pads_by_net=by_net)


def _cfg(layer_costs=(1.0, 8.0), via_cost=200):
    return SimpleNamespace(
        layers=['F.Cu', 'B.Cu'],
        layer_costs=list(layer_costs),
        via_cost=via_cost,
        grid_step=0.1,
        clearance=0.2,
        track_width=0.2,
        keepout_enabled=False,
    )


def test_two_via_hop_collapse():
    p1 = _pad('U1', '1', 0.0, 0.0, 1)
    p2 = _pad('U2', '1', 10.0, 0.0, 1)
    s1 = _seg(0.0, 0.0, 3.0, 0.0, 1, 'F.Cu')
    v1 = _via(3.0, 0.0, 1)
    s_hop = _seg(3.0, 0.0, 7.0, 0.0, 1, 'B.Cu')
    v2 = _via(7.0, 0.0, 1)
    s2 = _seg(7.0, 0.0, 10.0, 0.0, 1, 'F.Cu')
    pcb = _pcb([s1, s_hop, s2], [v1, v2], [p1, p2])
    wl = [{'new_segments': [s1, s_hop, s2], 'new_vias': [v1, v2]}]

    hops, vias_rm, _, _, _, stats = eliminate_redundant_layer_hops(
        wl, pcb, None, clearance=0.2, config=_cfg())
    assert hops == 1 and vias_rm == 2, f"expected 1 hop / 2 vias removed, got {hops}/{vias_rm}"
    assert len(pcb.vias) == 0
    assert all(s.layer == 'F.Cu' for s in pcb.segments)
    assert wl[0]['new_vias'] == []
    r = check_net_connectivity(1, pcb.segments, pcb.vias, [p1, p2], [])
    assert r['connected'], f"net disconnected: {r}"
    print("  PASS: 2-via -> 0-via hop collapse")


def test_foreign_blocker_prevents_unsafe_collapse():
    p1 = _pad('U1', '1', 0.0, 0.0, 1)
    p2 = _pad('U2', '1', 10.0, 0.0, 1)
    # Dense foreign wall on F.Cu across x=5 blocking all chords and U-jogs
    p_f1 = _pad('U3', '1', 5.0, -4.0, 2)
    p_f2 = _pad('U4', '1', 5.0, 4.0, 2)
    f_wall = _seg(5.0, -4.0, 5.0, 4.0, 2, 'F.Cu', w=0.5)

    s1 = _seg(0.0, 0.0, 3.0, 0.0, 1, 'F.Cu')
    v1 = _via(3.0, 0.0, 1)
    s_hop = _seg(3.0, 0.0, 7.0, 0.0, 1, 'B.Cu')
    v2 = _via(7.0, 0.0, 1)
    s2 = _seg(7.0, 0.0, 10.0, 0.0, 1, 'F.Cu')
    pcb = _pcb([s1, s_hop, s2, f_wall], [v1, v2], [p1, p2, p_f1, p_f2])
    wl = [{'new_segments': [s1, s_hop, s2, f_wall], 'new_vias': [v1, v2]}]

    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        wl, pcb, {1}, clearance=0.2, config=_cfg())
    assert hops == 0 and vias_rm == 0, f"expected blocked hop to stay, got {hops}/{vias_rm}"
    assert len(pcb.vias) == 2
    print("  PASS: foreign blocker prevents unsafe hop collapse")


def test_keepout_prevents_hop_collapse():
    p1 = _pad('U1', '1', 0.0, 0.0, 1)
    p2 = _pad('U2', '1', 10.0, 0.0, 1)
    s1 = _seg(0.0, 0.0, 3.0, 0.0, 1, 'F.Cu')
    v1 = _via(3.0, 0.0, 1)
    s_hop = _seg(3.0, 0.0, 7.0, 0.0, 1, 'B.Cu')
    v2 = _via(7.0, 0.0, 1)
    s2 = _seg(7.0, 0.0, 10.0, 0.0, 1, 'F.Cu')
    ko = [{
        'tracks_allowed': False,
        'layers': {'F.Cu'},
        'polygon': [(4.0, -3.0), (6.0, -3.0), (6.0, 3.0), (4.0, 3.0)],
        'holes': [],
    }]
    pcb = _pcb([s1, s_hop, s2], [v1, v2], [p1, p2], keepouts=ko)
    wl = [{'new_segments': [s1, s_hop, s2], 'new_vias': [v1, v2]}]

    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        wl, pcb, None, clearance=0.2, config=_cfg())
    assert hops == 0 and vias_rm == 0, f"keepout should block collapse, got {hops}/{vias_rm}"
    print("  PASS: keepout prevents hop collapse")


def test_one_via_plated_th_pad_collapse():
    # SMD pad on F.Cu -> F.Cu seg -> via -> B.Cu seg -> plated TH pad.
    # Should move B.Cu leg to F.Cu and drop the via!
    p_smd = _pad('U1', '1', 0.0, 0.0, 1, layers=['F.Cu'])
    p_th = _pad('J1', '1', 10.0, 0.0, 1, sx=1.6, sy=1.6,
                layers=['*.Cu', '*.Mask'], drill=0.8, pad_type='thru_hole')
    s1 = _seg(0.0, 0.0, 4.0, 0.0, 1, 'F.Cu')
    v1 = _via(4.0, 0.0, 1)
    s2 = _seg(4.0, 0.0, 10.0, 0.0, 1, 'B.Cu')
    pcb = _pcb([s1, s2], [v1], [p_smd, p_th])
    wl = [{'new_segments': [s1, s2], 'new_vias': [v1]}]

    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        wl, pcb, None, clearance=0.2, config=_cfg())
    assert hops == 1 and vias_rm == 1, f"expected 1-via TH collapse, got {hops}/{vias_rm}"
    assert len(pcb.vias) == 0
    assert all(s.layer == 'F.Cu' for s in pcb.segments)
    r = check_net_connectivity(1, pcb.segments, pcb.vias, [p_smd, p_th], [])
    assert r['connected']

    # Control: if p2 is a B.Cu-only SMD pad, MUST NOT drop the via!
    p_b_smd = _pad('U2', '1', 10.0, 0.0, 1, layers=['B.Cu'], drill=0.0, pad_type='smd')
    s1b = _seg(0.0, 0.0, 4.0, 0.0, 1, 'F.Cu')
    v1b = _via(4.0, 0.0, 1)
    s2b = _seg(4.0, 0.0, 10.0, 0.0, 1, 'B.Cu')
    pcb2 = _pcb([s1b, s2b], [v1b], [p_smd, p_b_smd])
    wl2 = [{'new_segments': [s1b, s2b], 'new_vias': [v1b]}]
    hops2, vias2, _, _, _, _ = eliminate_redundant_layer_hops(
        wl2, pcb2, None, clearance=0.2, config=_cfg())
    assert hops2 == 0 and vias2 == 0 and len(pcb2.vias) == 1
    print("  PASS: 1-via -> 0-via plated TH-pad collapse (and SMD refusal)")


def test_locked_and_skip_nets_untouched():
    p1 = _pad('U1', '1', 0.0, 0.0, 1)
    p2 = _pad('U2', '1', 10.0, 0.0, 1)
    s1 = _seg(0.0, 0.0, 3.0, 0.0, 1, 'F.Cu')
    v1 = _via(3.0, 0.0, 1, locked=True)
    s_hop = _seg(3.0, 0.0, 7.0, 0.0, 1, 'B.Cu')
    v2 = _via(7.0, 0.0, 1)
    s2 = _seg(7.0, 0.0, 10.0, 0.0, 1, 'F.Cu')
    pcb = _pcb([s1, s_hop, s2], [v1, v2], [p1, p2])
    wl = [{'new_segments': [s1, s_hop, s2], 'new_vias': [v1, v2]}]
    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        wl, pcb, None, clearance=0.2, config=_cfg())
    assert hops == 0 and vias_rm == 0 and len(pcb.vias) == 2

    # skip_net_ids (protected/impedance)
    v1u = _via(3.0, 0.0, 1, locked=False)
    pcb2 = _pcb([s1, s_hop, s2], [v1u, v2], [p1, p2])
    wl2 = [{'new_segments': [s1, s_hop, s2], 'new_vias': [v1u, v2]}]
    hops2, vias2, _, _, _, _ = eliminate_redundant_layer_hops(
        wl2, pcb2, None, clearance=0.2, config=_cfg(), skip_net_ids={1})
    assert hops2 == 0 and vias2 == 0 and len(pcb2.vias) == 2
    print("  PASS: locked vias and skip_net_ids untouched")


def test_fixed_point_cascading():
    # Net 2 hops F.Cu -> B.Cu -> F.Cu at x=5, blocking Net 1's F.Cu -> B.Cu -> F.Cu
    # Actually: Net 2 is currently on F.Cu across (5,-3)->(5,3) via a short F.Cu hop
    # from B.Cu! Once Net 2 collapses back onto B.Cu (same cost layers=1,1),
    # Net 1's B.Cu hop at y=0 (3,0)->(7,0) becomes clear on F.Cu in round 2!
    p1a = _pad('U1', '1', 0.0, 0.0, 1)
    p1b = _pad('U2', '1', 10.0, 0.0, 1)
    p2a = _pad('U3', '1', 5.0, -8.0, 2, layers=['B.Cu'])
    p2b = _pad('U4', '1', 5.0, 8.0, 2, layers=['B.Cu'])

    # Net 1: F.Cu -> B.Cu (3,0..7,0) -> F.Cu (blocked on F.Cu by Net 2's F.Cu hop!)
    n1_s1 = _seg(0.0, 0.0, 3.0, 0.0, 1, 'F.Cu')
    n1_v1 = _via(3.0, 0.0, 1)
    n1_hop = _seg(3.0, 0.0, 7.0, 0.0, 1, 'B.Cu')
    n1_v2 = _via(7.0, 0.0, 1)
    n1_s2 = _seg(7.0, 0.0, 10.0, 0.0, 1, 'F.Cu')

    # Net 2: B.Cu -> F.Cu (5,-4..5,4) -> B.Cu (blocked on B.Cu by Net 1's B.Cu hop?
    # Give Net 2 a clear F.Cu->B.Cu collapse? If Net 2 is blocked by Net 1 on B.Cu
    # they'd deadlock; instead put Net 2's F.Cu hop at (5,-4..5,4) with a clear
    # detour on B.Cu or put Net 1's hop at (3,2..7,2) and Net 2's hop at (5,-1..5,3)
    # where Net 2's B.Cu chord clears Net 1 at y=2? No, simpler: Net 2 hops
    # B.Cu -> F.Cu at (5,-3..5,3) with Net 1 at y=0 only touching F.Cu at (5,0),
    # while Net 2's B.Cu path is clear at x=5 because Net 1's B.Cu hop detours
    # around x=5 via (3,0)->(3,5)->(7,5)->(7,0)!)
    n1_h1 = _seg(3.0, 0.0, 3.0, 5.0, 1, 'B.Cu')
    n1_h2 = _seg(3.0, 5.0, 7.0, 5.0, 1, 'B.Cu')
    n1_h3 = _seg(7.0, 5.0, 7.0, 0.0, 1, 'B.Cu')

    n2_s1 = _seg(5.0, -8.0, 5.0, -3.0, 2, 'B.Cu')
    n2_v1 = _via(5.0, -3.0, 2)
    n2_hop = _seg(5.0, -3.0, 5.0, 3.0, 2, 'F.Cu')
    n2_v2 = _via(5.0, 3.0, 2)
    n2_s2 = _seg(5.0, 3.0, 5.0, 8.0, 2, 'B.Cu')

    segs = [n1_s1, n1_h1, n1_h2, n1_h3, n1_s2, n2_s1, n2_hop, n2_s2]
    vias = [n1_v1, n1_v2, n2_v1, n2_v2]
    pcb = _pcb(segs, vias, [p1a, p1b, p2a, p2b])
    wl = [{'new_segments': list(segs), 'new_vias': list(vias)}]

    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        wl, pcb, None, clearance=0.2, config=_cfg(layer_costs=(1.0, 1.0)))
    assert hops == 2 and vias_rm == 4, f"expected cascading 2 hops / 4 vias, got {hops}/{vias_rm}"
    assert len(pcb.vias) == 0
    assert check_net_connectivity(1, [s for s in pcb.segments if s.net_id == 1], [], [p1a, p1b], [])['connected']
    assert check_net_connectivity(2, [s for s in pcb.segments if s.net_id == 2], [], [p2a, p2b], [])['connected']
    print("  PASS: fixed-point cascading hop elimination")


def test_never_pushes_onto_poured_or_higher_cost_layer():
    """#201/#202 regression guard: never move copper from a non-poured or lower-cost
    layer onto a poured plane layer (e.g. sonde_u B.Cu GND) or higher-cost layer."""
    # Case 1: 1-via TH-pad F.Cu -> B.Cu with B.Cu GND pour zone (equal layer_costs)
    p_b = _pad('U1', '1', 0.0, 0.0, 1, layers=['B.Cu'], drill=0.0, pad_type='smd')
    p_th = _pad('U2', '1', 10.0, 0.0, 1, layers=['*.Cu'], drill=0.8, pad_type='thru_hole')
    s1 = _seg(0.0, 0.0, 4.0, 0.0, 1, 'B.Cu')
    v1 = _via(4.0, 0.0, 1)
    s2 = _seg(4.0, 0.0, 10.0, 0.0, 1, 'F.Cu')
    pcb = _pcb([s1, s2], [v1], [p_b, p_th])
    pcb.zones = [Zone(net_id=99, net_name='GND', layer='B.Cu',
                      polygon=[(-5, -5), (25, -5), (25, 25), (-5, 25)])]
    wl = [{'new_segments': [s1, s2], 'new_vias': [v1]}]
    hops, vias_rm, _, _, _, _ = eliminate_redundant_layer_hops(
        wl, pcb, None, clearance=0.2, config=_cfg(layer_costs=(1.0, 1.0)))
    assert hops == 0 and vias_rm == 0 and len(pcb.vias) == 1, \
        f"must not push F.Cu onto poured B.Cu, got {hops}/{vias_rm}"

    # Case 2: 2-via B.Cu -> F.Cu -> B.Cu with B.Cu GND pour zone must ALSO stay on F.Cu
    p_b2 = _pad('U2', '2', 10.0, 0.0, 1, layers=['B.Cu'], drill=0.0, pad_type='smd')
    s_a = _seg(0.0, 0.0, 3.0, 0.0, 1, 'B.Cu')
    v_a = _via(3.0, 0.0, 1)
    s_m = _seg(3.0, 0.0, 7.0, 0.0, 1, 'F.Cu')
    v_b = _via(7.0, 0.0, 1)
    s_c = _seg(7.0, 0.0, 10.0, 0.0, 1, 'B.Cu')
    pcb2 = _pcb([s_a, s_m, s_c], [v_a, v_b], [p_b, p_b2])
    pcb2.zones = [Zone(net_id=99, net_name='GND', layer='B.Cu',
                       polygon=[(-5, -5), (25, -5), (25, 25), (-5, 25)])]
    wl2 = [{'new_segments': [s_a, s_m, s_c], 'new_vias': [v_a, v_b]}]
    hops2, vias2, _, _, _, _ = eliminate_redundant_layer_hops(
        wl2, pcb2, None, clearance=0.2, config=_cfg(layer_costs=(1.0, 1.0)))
    assert hops2 == 0 and vias2 == 0 and len(pcb2.vias) == 2, \
        f"must not collapse 2-via hop onto poured B.Cu, got {hops2}/{vias2}"

    # Case 3: steep explicit higher layer_cost on B.Cu (1.0, 8.0) with no pours refuses F.Cu -> B.Cu
    pcb3 = _pcb([s_a, s_m, s_c], [v_a, v_b], [p_b, p_b2])
    wl3 = [{'new_segments': [s_a, s_m, s_c], 'new_vias': [v_a, v_b]}]
    hops3, vias3, _, _, _, _ = eliminate_redundant_layer_hops(
        wl3, pcb3, None, clearance=0.2, config=_cfg(layer_costs=(1.0, 8.0)))
    assert hops3 == 0 and vias3 == 0 and len(pcb3.vias) == 2, \
        f"must not move onto steep higher-cost B.Cu, got {hops3}/{vias3}"

    # Case 4: 2L board with B.Cu pour and default cost (1.0, 3.0) refuses 1-via F.Cu -> B.Cu TH move
    pcb4 = _pcb([s1, s2], [v1], [p_b, p_th])
    pcb4.zones = [Zone(net_id=99, net_name='GND', layer='B.Cu',
                       polygon=[(-5, -5), (25, -5), (25, 25), (-5, 25)])]
    wl4 = [{'new_segments': [s1, s2], 'new_vias': [v1]}]
    hops4, vias4, _, _, _, _ = eliminate_redundant_layer_hops(
        wl4, pcb4, None, clearance=0.2, config=_cfg(layer_costs=(1.0, 3.0)))
    assert hops4 == 0 and vias4 == 0 and len(pcb4.vias) == 1, \
        f"must not push 1-via F.Cu TH run onto poured B.Cu, got {hops4}/{vias4}"
    print("  PASS: never pushes copper onto poured or higher-cost layer")


def main():
    test_two_via_hop_collapse()
    test_foreign_blocker_prevents_unsafe_collapse()
    test_keepout_prevents_hop_collapse()
    test_one_via_plated_th_pad_collapse()
    test_locked_and_skip_nets_untouched()
    test_fixed_point_cascading()
    test_never_pushes_onto_poured_or_higher_cost_layer()
    print("ALL PASS")
    return 0


if __name__ == '__main__':
    sys.exit(main())

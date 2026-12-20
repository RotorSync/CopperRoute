#!/usr/bin/env python3
"""Wave 8D regression tests: Pro-PCB 4L shaping, multi-net fp_poly DRC hardening,
collinear fold-back safety, same-net half-width overlap, and named-netclass parity."""
import math
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "py_router"))

from kicad_parser import (
    PCBData, BoardInfo, Net, Pad, Segment, Via, Footprint,
    parse_kicad_pcb,
)


def test_multi_net_bridging_cluster_drc():
    """Multi-net unnetted footprint graphic clusters (watchy AE1, tigard JP1) must:
      1. Catch rogue tracks across the antenna arm / outside forced pad window (unaccepted DRC).
      2. Catch rogue vias grazing a forced pad edge whose disk extends onto the arm.
      3. Refuse to waive a pad belonging to a DIFFERENT footprint touching AE1.
      4. Accept a forced pad landing strictly inside AE1's own covered pad window.
    Uses repo-local kicad_files fixtures (no silent skips)."""
    from check_drc import run_drc, _build_graphic_unification, _graphic_pair_is_same_net

    watchy_path = os.path.join(REPO_ROOT, "kicad_files", "watchy.kicad_pcb")
    tigard_path = os.path.join(REPO_ROOT, "kicad_files", "tigard.kicad_pcb")
    assert os.path.isfile(watchy_path), "Missing repo fixture: %s" % watchy_path
    assert os.path.isfile(tigard_path), "Missing repo fixture: %s" % tigard_path

    def _unaccepted_vios(path, pcb):
        _res = run_drc(path, clearance=0.15, quiet=True, print_summary=False, pcb_data=pcb)
        rows = _res[1] if isinstance(_res, tuple) else _res
        return [v for v in (rows or []) if not v.get("accepted")]

    # Baseline unrouted watchy DRC count
    pcb0 = parse_kicad_pcb(watchy_path)
    base_vios = len(_unaccepted_vios(watchy_path, pcb0))

    # 1) Rogue GND track running across AE1 antenna arm (y=75.5) -> MUST add unaccepted violations
    pcb1 = parse_kicad_pcb(watchy_path)
    gnd_id = [nid for nid, n in pcb1.nets.items() if n.name == "GND"][0]
    pcb1.segments.append(Segment(
        start_x=82.0, start_y=75.5, end_x=86.0, end_y=75.5,
        width=0.3, layer="F.Cu", net_id=gnd_id,
    ))
    v1 = _unaccepted_vios(watchy_path, pcb1)
    assert len(v1) > base_vios, "Expected rogue GND track across AE1 arm to trigger unaccepted DRC"

    # 2) Rogue GND via grazing AE1 Pad 2 north edge (y=79.05, r=0.25) -> center outside pad, disk hits arm!
    pcb2 = parse_kicad_pcb(watchy_path)
    pcb2.vias.append(Via(x=90.825, y=79.00, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=gnd_id))
    v2 = _unaccepted_vios(watchy_path, pcb2)
    assert len(v2) > base_vios, "Expected rogue via extending onto AE1 arm to trigger unaccepted DRC"

    # 3) Foreign-footprint pad touching AE1 must NOT be waived by partner_pad!
    _build_graphic_unification(pcb0)
    ae1_g = [s for s in pcb0.segments if getattr(s, "graphic", False) and getattr(s, "owner_ref", None) == "AE1"][0]
    foreign_pad = Pad(
        component_ref="U_OTHER", pad_number="1", local_x=0.0, local_y=0.0,
        global_x=90.825, global_y=79.430, size_x=0.5, size_y=0.5,
        shape="rect", layers=["F.Cu"], net_id=gnd_id, net_name="GND", pad_type="smd",
    )
    own_pad = Pad(
        component_ref="AE1", pad_number="2", local_x=0.0, local_y=0.0,
        global_x=90.825, global_y=79.430, size_x=0.9, size_y=0.5,
        shape="rect", layers=["F.Cu"], net_id=gnd_id, net_name="GND", pad_type="smd",
    )
    assert not _graphic_pair_is_same_net(ae1_g, None, 0, gnd_id, partner_pad=foreign_pad), (
        "Foreign-footprint pad must NOT be waived against AE1 bridging cluster"
    )
    assert _graphic_pair_is_same_net(ae1_g, None, 0, gnd_id, partner_pad=own_pad), (
        "AE1 own pad must remain waived against AE1 cluster"
    )

    # 4) Forced pad landing strictly entering AE1 Pad 2 from south (y=80.2 -> 79.43) -> 0 new unaccepted DRC!
    pcb3 = parse_kicad_pcb(watchy_path)
    pcb3.segments.append(Segment(
        start_x=90.825, start_y=80.20, end_x=90.825, end_y=79.430,
        width=0.25, layer="F.Cu", net_id=gnd_id,
    ))
    v3 = _unaccepted_vios(watchy_path, pcb3)
    assert len(v3) == base_vios, "Expected forced Pad 2 landing on AE1 to add 0 unaccepted DRC (%d vs %d)" % (len(v3), base_vios)

    # 5) Tigard JP1: rogue VREF track crossing JP1 bridge polygon -> MUST trigger unaccepted DRC
    pt0 = parse_kicad_pcb(tigard_path)
    t_base = len(_unaccepted_vios(tigard_path, pt0))
    pt1 = parse_kicad_pcb(tigard_path)
    vref_id = [nid for nid, n in pt1.nets.items() if n.name == "VREF"][0]
    jp1_g = [s for s in pt1.segments if getattr(s, "graphic", False) and getattr(s, "owner_ref", None) == "JP1"]
    assert jp1_g, "Expected JP1 graphic segments in tigard fixture"
    gx = 0.5 * (jp1_g[0].start_x + jp1_g[0].end_x)
    gy = 0.5 * (jp1_g[0].start_y + jp1_g[0].end_y)
    pt1.segments.append(Segment(
        start_x=gx, start_y=gy - 0.8, end_x=gx, end_y=gy + 0.8,
        width=0.2, layer=jp1_g[0].layer, net_id=vref_id,
    ))
    vt1 = _unaccepted_vios(tigard_path, pt1)
    assert len(vt1) > t_base, "Expected rogue VREF track across tigard JP1 to trigger unaccepted DRC"
    print("  PASS: multi-net bridging cluster DRC (tracks, vias, foreign-pad, forced window, JP1)")


def test_unified_filled_copper_guard():
    """_fg_degrades_foreign_shapes must block splices encroaching on BOTH net_id==0
    and foreign-net filled graphic polygons using actual stroke radius & pair rules."""
    from beautify import _fg_degrades_foreign_shapes
    from check_drc import FilledGraphic

    poly = [(10.0, 10.0), (14.0, 10.0), (14.0, 14.0), (10.0, 14.0)]
    m_stroke = Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=0)
    sh_zero = FilledGraphic(poly, "F.Cu", 0, "AE1", None)
    sh_zero.members = [m_stroke]
    sh_foreign = FilledGraphic(poly, "F.Cu", 2, None, None)
    sh_foreign.members = [m_stroke]

    old_far = [Segment(start_x=5.0, start_y=12.0, end_x=8.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)]
    new_in = [Segment(start_x=5.0, start_y=12.0, end_x=11.0, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)]
    new_ok = [Segment(start_x=5.0, start_y=12.0, end_x=8.5, end_y=12.0, width=0.2, layer="F.Cu", net_id=1)]

    assert _fg_degrades_foreign_shapes([sh_zero], 1, old_far, new_in, 0.2, layer="F.Cu")
    assert _fg_degrades_foreign_shapes([sh_foreign], 1, old_far, new_in, 0.2, layer="F.Cu")
    assert not _fg_degrades_foreign_shapes([sh_zero, sh_foreign], 1, old_far, new_ok, 0.2, layer="F.Cu")
    print("  PASS: unified filled-copper guard blocks splices into filled gr_poly (net=0 and foreign net)")


def test_4l_pad_entry_redo_layer_and_orientation():
    """beautify_pad_entry_redo must isolate copper layers, ignore non-copper (*.Mask)
    pads, and produce non-empty face-normal edits for BOTH chain orientations (eidx==0 and n-1)."""
    from beautify_jog import beautify_pad_entry_redo

    def _run_case(reverse_chain):
        pad_src = Pad(
            component_ref="U2", pad_number="1", local_x=0.0, local_y=0.0,
            global_x=19.5, global_y=19.0, size_x=0.4, size_y=0.4,
            shape="rect", layers=["F.Cu"], net_id=1, net_name="SIG", pad_type="smd",
        )
        pad_smd = Pad(
            component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
            global_x=20.0, global_y=20.0, size_x=1.2, size_y=0.5,
            shape="rect", layers=["F.Cu"], net_id=1, net_name="SIG", pad_type="smd",
        )
        pad_smd.rect_rotation = 0.0
        s1 = Segment(start_x=19.5, start_y=19.0, end_x=19.7, end_y=19.0, width=0.2, layer="F.Cu", net_id=1)
        s2 = Segment(start_x=19.7, start_y=19.0, end_x=19.5, end_y=19.5, width=0.2, layer="F.Cu", net_id=1)
        s3 = Segment(start_x=19.5, start_y=19.5, end_x=20.0, end_y=20.0, width=0.2, layer="F.Cu", net_id=1)
        s_in = Segment(start_x=20.0, start_y=20.0, end_x=22.0, end_y=22.0, width=0.2, layer="In1.Cu", net_id=1)
        segs = [s3, s2, s1, s_in] if reverse_chain else [s1, s2, s3, s_in]
        pcb = PCBData(
            board_info=BoardInfo(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                                 board_bounds=(0.0, 0.0, 40.0, 40.0),
                                 copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]),
            nets={1: Net(1, "SIG")},
            pads_by_net={1: [pad_src, pad_smd]},
            segments=segs,
            vias=[],
            zones=[],
            footprints={},
        )
        rem, add = beautify_pad_entry_redo(pcb)
        assert rem and add, "Expected non-empty redo edit for reverse_chain=%s" % reverse_chain
        assert all(s.layer == "F.Cu" for s in rem), "Inner-layer In1.Cu segment must NOT be removed!"
        assert all(s.layer == "F.Cu" for s in add), "Replacement must stay on F.Cu!"

    _run_case(False)
    _run_case(True)

    # Negative check: non-copper *.Mask pad must NOT trigger beautify_pad_entry_redo
    pad_mask = Pad(
        component_ref="M1", pad_number="1", local_x=0.0, local_y=0.0,
        global_x=20.0, global_y=20.0, size_x=1.2, size_y=0.5,
        shape="rect", layers=["*.Mask"], net_id=1, net_name="SIG", pad_type="smd",
    )
    pad_src2 = Pad(
        component_ref="U2", pad_number="1", local_x=0.0, local_y=0.0,
        global_x=19.5, global_y=19.0, size_x=0.4, size_y=0.4,
        shape="rect", layers=["F.Cu"], net_id=1, net_name="SIG", pad_type="smd",
    )
    pcb_m = PCBData(
        board_info=BoardInfo(layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"],
                             board_bounds=(0.0, 0.0, 40.0, 40.0),
                             copper_layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"]),
        nets={1: Net(1, "SIG")},
        pads_by_net={1: [pad_src2, pad_mask]},
        segments=[
            Segment(start_x=19.5, start_y=19.0, end_x=19.7, end_y=19.0, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=19.7, start_y=19.0, end_x=19.5, end_y=19.5, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=19.5, start_y=19.5, end_x=20.0, end_y=20.0, width=0.2, layer="F.Cu", net_id=1),
        ],
        vias=[], zones=[], footprints={},
    )
    rm, am = beautify_pad_entry_redo(pcb_m)
    assert not rm and not am, "Non-copper *.Mask pad must be ignored by beautify_pad_entry_redo" 
    print("  PASS: 4L beautify_pad_entry_redo respects pad layer, skips *.Mask, edits both orientations")


def test_jog_eliminates_135_hook_and_preserves_foldback():
    """beautify_jog_consolidation must eliminate 135-deg overshoot switchback hooks
    AND collinear merger must NEVER merge/delete a 180-deg fold-back spur."""
    from beautify_jog import beautify_jog_consolidation

    # Part A: 135-deg switchback hook
    p1 = Pad(component_ref="R1", pad_number="1", local_x=0.0, local_y=0.0,
             global_x=10.0, global_y=10.0, size_x=0.6, size_y=0.6,
             shape="rect", layers=["F.Cu"], net_id=1, net_name="N1", pad_type="smd")
    p2 = Pad(component_ref="R2", pad_number="1", local_x=0.0, local_y=0.0,
             global_x=13.0, global_y=11.0, size_x=0.6, size_y=0.6,
             shape="rect", layers=["F.Cu"], net_id=1, net_name="N1", pad_type="smd")
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=14.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=14.0, start_y=10.0, end_x=13.0, end_y=11.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb = PCBData(
        board_info=BoardInfo(layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 30.0, 30.0),
                             copper_layers=["F.Cu", "B.Cu"]),
        nets={1: Net(1, "N1")},
        pads_by_net={1: [p1, p2]},
        segments=segs, vias=[], zones=[], footprints={},
    )
    rem, add = beautify_jog_consolidation(pcb)
    assert rem and add, "Expected 135-deg overshoot hook to be eliminated"
    max_x = max(max(s.start_x, s.end_x) for s in add)
    assert max_x <= 13.01, "Overshoot x=%.2f should have been eliminated" % max_x

    # Part B: Collinear 180-deg fold-back (0,0)->(10,0)->(9,0) must NOT delete the 1mm copper
    pf1 = Pad(component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
              global_x=10.0, global_y=10.0, size_x=0.6, size_y=0.6,
              shape="rect", layers=["F.Cu"], net_id=1, net_name="FB", pad_type="smd")
    pf2 = Pad(component_ref="U2", pad_number="1", local_x=0.0, local_y=0.0,
              global_x=19.0, global_y=10.0, size_x=0.6, size_y=0.6,
              shape="rect", layers=["F.Cu"], net_id=1, net_name="FB", pad_type="smd")
    # Place a pad whose CENTER is at (20.25, 10.0) (NOT at vertex (20.0, 10.0) so not in pad_pts/via_pts),
    # with left copper edge at x=20.05 (shallow positive overlap with width=0.20 at x=20.0).
    # Only the forward-dot check + shallow pad-contact guard prevent merging (10,10)->(20,10)->(19,10).
    pf_peak = Pad(component_ref="U3", pad_number="1", local_x=0.0, local_y=0.0,
                  global_x=20.25, global_y=10.0, size_x=0.4, size_y=0.4,
                  shape="rect", layers=["F.Cu"], net_id=1, net_name="FB", pad_type="smd")
    segs_fb = [
        Segment(start_x=10.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=20.0, start_y=10.0, end_x=19.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ]
    pcb_fb = PCBData(
        board_info=BoardInfo(layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 30.0, 30.0),
                             copper_layers=["F.Cu", "B.Cu"]),
        nets={1: Net(1, "FB")},
        pads_by_net={1: [pf1, pf2, pf_peak]},
        segments=segs_fb, vias=[], zones=[], footprints={},
    )
    rem_fb, add_fb = beautify_jog_consolidation(pcb_fb)
    final_fb = [s for s in segs_fb if id(s) not in {id(x) for x in rem_fb}] + list(add_fb)
    assert any(abs(max(s.start_x, s.end_x) - 20.0) < 1e-3 for s in final_fb), (
        "Collinear merger must NOT delete 180-deg fold-back copper reaching x=20.0 (off via_pts/pad_pts)"
    )
    print("  PASS: beautify_jog_consolidation eliminates 135-deg hook and preserves fold-back copper")


def test_stub_repair_nearest_anchor_and_both_end_centering():
    """beautify_stub_repair must center both ends of an isolated off-center bridge
    without triggering false +0.01mm near-via rejections."""
    from beautify_stub_repair import beautify_stub_repair

    p1 = Pad(component_ref="J5", pad_number="3", local_x=0.0, local_y=0.0,
             global_x=10.0, global_y=10.0, size_x=1.0, size_y=1.0,
             shape="rect", layers=["F.Cu"], net_id=1, net_name="SIG", pad_type="smd")
    p2 = Pad(component_ref="J5", pad_number="5", local_x=0.0, local_y=0.0,
             global_x=13.0, global_y=10.0, size_x=1.0, size_y=1.0,
             shape="rect", layers=["F.Cu"], net_id=1, net_name="SIG", pad_type="smd")
    seg = Segment(start_x=10.20, start_y=10.0, end_x=12.80, end_y=10.0,
                  width=0.2, layer="F.Cu", net_id=1)
    pcb = PCBData(
        board_info=BoardInfo(layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 30.0, 30.0),
                             copper_layers=["F.Cu", "B.Cu"]),
        nets={1: Net(1, "SIG")},
        pads_by_net={1: [p1, p2]},
        segments=[seg], vias=[], zones=[], footprints={},
    )
    rem, add = beautify_stub_repair(pcb, phase1_only=True)
    assert len(rem) == 1 and len(add) >= 1, "Expected isolated dual-off-center bridge to be centered"
    pts = {(round(s.start_x, 3), round(s.start_y, 3)) for s in add} | {
        (round(s.end_x, 3), round(s.end_y, 3)) for s in add
    }
    assert (10.0, 10.0) in pts and (13.0, 10.0) in pts, "Expected both pad centers in %s" % (pts,)
    print("  PASS: beautify_stub_repair both-end centering works cleanly")


def test_named_netclass_clearance_preserved():
    """Named non-Default netclass clearance (0.40mm) must remain strictly >= 0.40mm
    edge-to-edge even when Default clearance descends to 0.10mm."""
    from beautify_jog import beautify_jog_consolidation
    from beautify import _resolve_beautify_tiers
    from check_drc import segment_to_segment_distance

    class _Cfg:
        clearance = 0.25
        clearance_ledger = {'track_clearance': 0.10}
        descended_clearance = 0.10
        board_edge_clearance = 0.25
        min_track_width = 0.10
        net_clearances = {1: 0.40, 2: 0.25}
        net_class_map = {1: "guide_W0.4", 2: "Default"}

    import clearance_ledger
    cfg = _Cfg()
    clearance_ledger.reset()
    try:
        clearance_ledger.record(0.10)
        nom_c, eff_c, has_d, nc_nom, nc_eff, _ = _resolve_beautify_tiers(cfg)
        assert has_d and abs(eff_c - 0.10) < 1e-6, "Expected descended eff=0.10, got %s" % eff_c
        assert abs(nc_eff[1] - 0.40) < 1e-6, "Named netclass 1 clearance must stay 0.40mm, got %s" % nc_eff[1]

        # Foreign blocker segment at y=10.50 (w=0.20 -> half=0.10); net 1 (w=0.20, clr=0.40) needs dy >= 0.60
        blocker = Segment(start_x=11.0, start_y=10.50, end_x=15.0, end_y=10.50, width=0.2, layer="F.Cu", net_id=2)
        # Net 1 detours down to y=9.80 (dy=0.70 -> edge gap 0.50 >= 0.40); straight y=10.0 would be gap 0.30 < 0.40!
        p1 = Pad(component_ref="R1", pad_number="1", local_x=0.0, local_y=0.0,
                 global_x=10.0, global_y=10.0, size_x=0.5, size_y=0.5,
                 shape="rect", layers=["F.Cu"], net_id=1, net_name="WIDE", pad_type="smd")
        p2 = Pad(component_ref="R2", pad_number="1", local_x=0.0, local_y=0.0,
                 global_x=16.0, global_y=10.0, size_x=0.5, size_y=0.5,
                 shape="rect", layers=["F.Cu"], net_id=1, net_name="WIDE", pad_type="smd")
        segs = [
            Segment(start_x=10.0, start_y=10.0, end_x=10.2, end_y=9.8, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=10.2, start_y=9.8, end_x=15.8, end_y=9.8, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=15.8, start_y=9.8, end_x=16.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
            blocker,
        ]
        pcb = PCBData(
            board_info=BoardInfo(layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 30.0, 30.0),
                                 copper_layers=["F.Cu", "B.Cu"]),
            nets={1: Net(1, "WIDE"), 2: Net(2, "DEF")},
            pads_by_net={1: [p1, p2], 2: []},
            segments=segs, vias=[], zones=[], footprints={},
        )
        rem, add = beautify_jog_consolidation(pcb, config=cfg, scope_net_ids={1})
        final_n1 = [s for s in segs if s.net_id == 1 and id(s) not in {id(x) for x in rem}] + list(add)
        min_edge_gap = min(
            segment_to_segment_distance(s, blocker) - (s.width + blocker.width) / 2.0
            for s in final_n1
        )
        assert min_edge_gap >= 0.40 - 1e-4, "Named netclass edge gap degraded to %.4f (< 0.40mm)" % min_edge_gap
    finally:
        clearance_ledger.reset()
    print("  PASS: named non-Default netclass clearance strictly preserved (min_gap=%.3fmm >= 0.40mm)" % min_edge_gap)


def test_jog_preserves_face_normal_pad_entry():
    """beautify_jog_consolidation must NEVER degrade a >=0.30mm face-normal entry into side/acute."""
    from beautify_jog import beautify_jog_consolidation
    pad = Pad(
        component_ref="U1", pad_number="1", local_x=0.0, local_y=0.0,
        global_x=10.0, global_y=10.0, size_x=2.4, size_y=1.6,
        shape="oval", layers=["*.Cu"], net_id=1, net_name="NET1", pad_type="thru_hole",
    )
    pad.rect_rotation = 0.0
    segs = [
        Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=10.86, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=10.86, end_x=10.86, end_y=10.86, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=10.86, start_y=10.86, end_x=14.0, end_y=14.0, width=0.3, layer="F.Cu", net_id=1),
    ]
    pcb = PCBData(
        board_info=BoardInfo(layers=["F.Cu", "B.Cu"], board_bounds=(0.0, 0.0, 30.0, 30.0),
                             copper_layers=["F.Cu", "B.Cu"]),
        nets={1: Net(1, "NET1")},
        pads_by_net={1: [pad]},
        segments=segs, vias=[], zones=[], footprints={},
    )
    rem, add = beautify_jog_consolidation(pcb)
    final_segs = [s for s in pcb.segments if id(s) not in {id(x) for x in rem}] + list(add)
    at_u1 = [s for s in final_segs
             if math.hypot(s.start_x - 10.0, s.start_y - 10.0) < 0.01
             or math.hypot(s.end_x - 10.0, s.end_y - 10.0) < 0.01]
    assert at_u1 and abs(at_u1[0].end_x - at_u1[0].start_x) < 1e-3, (
        "Degraded face-normal vertical entry: %s" % (at_u1,)
    )
    print("  PASS: beautify_jog_consolidation preserves face-normal pad entry")


def test_try_rebend_local_split_and_same_net_halfwidth():
    """1) Long 45-deg segment on oblong pad gets local-split face-normal landing F->P->B->E.
    2) Non-copper (*.Mask) pad is ignored by beautify_pad_entry.
    3) _same_net_segments_clean rejects half-width copper overlap away from anchors."""
    from beautify import beautify_pad_entry, _pad_entry_info, _angle_between, _same_net_segments_clean

    # 1) Long acute 45-deg segment -> local split
    pad = Pad(
        component_ref="P3", pad_number="32", local_x=0.0, local_y=0.0,
        global_x=190.5, global_y=71.12, size_x=2.4, size_y=1.6,
        shape="oval", layers=["*.Cu"], net_id=1, net_name="VCC_PIC", pad_type="thru_hole",
    )
    pad.rect_rotation = 0.0
    seg = Segment(start_x=185.4, start_y=76.2, end_x=190.5, end_y=71.12,
                  width=0.4, layer="F.Cu", net_id=1)
    pcb = PCBData(
        board_info=BoardInfo(layers=["F.Cu", "B.Cu"],
                             board_bounds=(170.0, 50.0, 210.0, 90.0),
                             copper_layers=["F.Cu", "B.Cu"]),
        nets={1: Net(1, "VCC_PIC")},
        pads_by_net={1: [pad]},
        segments=[seg], vias=[], zones=[], footprints={},
    )
    rem, add = beautify_pad_entry(pcb)
    assert len(rem) == 1 and len(add) == 3, "Expected 3-seg local split, got rem=%d add=%d" % (len(rem), len(add))
    last = add[-1]
    assert math.hypot(last.end_x - last.start_x, last.end_y - last.start_y) >= 0.30
    _, fn = _pad_entry_info(pad)
    ang = math.degrees(math.atan2(last.end_y - last.start_y, last.end_x - last.start_x)) % 180.0
    assert _angle_between(ang, fn) <= 1.0

    # 2) Non-copper *.Mask pad must NOT trigger beautify_pad_entry
    pad_m = Pad(
        component_ref="M1", pad_number="1", local_x=0.0, local_y=0.0,
        global_x=190.5, global_y=71.12, size_x=2.4, size_y=1.6,
        shape="rect", layers=["*.Mask"], net_id=1, net_name="VCC_PIC", pad_type="smd",
    )
    pcb_m = PCBData(
        board_info=BoardInfo(layers=["F.Cu", "B.Cu"],
                             board_bounds=(170.0, 50.0, 210.0, 90.0),
                             copper_layers=["F.Cu", "B.Cu"]),
        nets={1: Net(1, "VCC_PIC")},
        pads_by_net={1: [pad_m]},
        segments=[seg], vias=[], zones=[], footprints={},
    )
    rem_m, add_m = beautify_pad_entry(pcb_m)
    assert not rem_m and not add_m, "Non-copper *.Mask pad must be ignored"

    # 3) _same_net_segments_clean rejects two 0.20mm parallel traces 0.10mm apart BOTH away
    #    from anchors AND even when they start right beside an authorized anchor!
    cand = Segment(start_x=10.0, start_y=10.0, end_x=15.0, end_y=10.0, width=0.20, layer="F.Cu", net_id=1)
    other_mid = Segment(start_x=11.0, start_y=10.10, end_x=14.0, end_y=10.10, width=0.20, layer="F.Cu", net_id=1)
    other_anc = Segment(start_x=10.0, start_y=10.10, end_x=14.0, end_y=10.10, width=0.20, layer="F.Cu", net_id=1)
    assert not _same_net_segments_clean([cand], [other_mid], ((10.0, 10.0), (15.0, 10.0)))
    assert not _same_net_segments_clean([cand], [other_anc], ((10.0, 10.0), (15.0, 10.0))), (
        "Parallel 0.20mm traces 0.10mm apart starting near an anchor must STILL be rejected"
    )
    print("  PASS: _try_rebend local-split, *.Mask ignore, and same-net half-width overlap guard")


def main():
    test_multi_net_bridging_cluster_drc()
    test_unified_filled_copper_guard()
    test_4l_pad_entry_redo_layer_and_orientation()
    test_jog_eliminates_135_hook_and_preserves_foldback()
    test_stub_repair_nearest_anchor_and_both_end_centering()
    test_named_netclass_clearance_preserved()
    test_jog_preserves_face_normal_pad_entry()
    test_try_rebend_local_split_and_same_net_halfwidth()
    print("ALL 8 Wave 8D Pro-4L Shape & DRC regression tests PASSED!")


if __name__ == "__main__":
    main()

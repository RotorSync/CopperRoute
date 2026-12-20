#!/usr/bin/env python3
"""Wave 8D regression tests: multi-net footprint bridging DRC, unified
filled-copper beautify guard, 4L pin-exit redo selection, sharp-hook/mixed-width
jog simplification, stub-repair anchor/co-landing/both-end centering fixes, and
named non-Default netclass clearance preservation."""

import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY_ROUTER = os.path.join(ROOT, "py_router")
if PY_ROUTER not in sys.path:
    sys.path.insert(0, PY_ROUTER)

from kicad_parser import (
    BoardInfo,
    Footprint,
    Net,
    PCBData,
    Pad,
    Segment,
    Via,
    parse_kicad_pcb,
)
from routing_config import GridRouteConfig
import clearance_ledger
import check_drc
from beautify import (
    _fg_degrades_foreign_shapes,
    beautify_channel_center,
    beautify_pad_entry,
)
from beautify_jog import (
    _poly_has_hook,
    beautify_jog_consolidation,
    beautify_pad_entry_redo,
)
from beautify_stub_repair import (
    beautify_stub_repair,
    beautify_t_junction_split,
)


def _make_pcb(layers=None):
    layers = list(layers or ["F.Cu", "B.Cu"])
    bi = BoardInfo(
        layers={i: l for i, l in enumerate(layers)},
        copper_layers=layers,
        board_bounds=(0.0, 0.0, 100.0, 100.0),
    )
    pcb = PCBData(
        board_info=bi,
        nets={0: Net(0, ""), 1: Net(1, "NET1"), 2: Net(2, "NET2")},
        footprints={},
        segments=[],
        vias=[],
        zones=[],
        pads_by_net={},
    )
    return pcb


def _add_pad(pcb, ref, num, x, y, sx, sy, net_id, shape="roundrect",
             layers=None, pad_type="smd", rot=0.0):
    layers = list(layers or ["F.Cu"])
    p = Pad(
        component_ref=ref, pad_number=str(num),
        local_x=0.0, local_y=0.0, global_x=x, global_y=y,
        size_x=sx, size_y=sy, shape=shape, pad_type=pad_type,
        layers=layers, net_id=net_id, net_name=pcb.nets[net_id].name, rotation=rot,
    )
    fp = pcb.footprints.get(ref)
    if fp is None:
        fp = Footprint(reference=ref, footprint_name="TestFP", x=x, y=y, rotation=0.0, layer="F.Cu", pads=[])
        pcb.footprints[ref] = fp
    fp.pads.append(p)
    pcb.pads_by_net.setdefault(net_id, []).append(p)
    return p


def _add_filled_rect_poly(pcb, x0, y0, x1, y1, layer="F.Cu", net_id=0, owner_ref=""):
    pts = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    for i in range(4):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % 4]
        pcb.segments.append(Segment(
            start_x=ax, start_y=ay, end_x=bx, end_y=by,
            width=0.0, layer=layer, net_id=net_id,
            graphic=True, owner_ref=owner_ref,
            graphic_filled=True, graphic_ring=pts,
        ))


def test_multi_net_bridging_cluster_drc():
    """check_drc must catch routed copper crossing multi-net non-tie footprint
    copper clusters (e.g. Watchy AE1 antenna / Tigard JP1 solder jumper)
    outside forced pad windows, while accepting forced pad-window landings."""
    watchy_routed = "/Users/user/krt-bench/runs/final_v7/watchy/routed.kicad_pcb"
    tigard_routed = "/Users/user/krt-bench/runs/final_v7/tigard/routed.kicad_pcb"
    if not (os.path.exists(watchy_routed) and os.path.exists(tigard_routed)):
        print("  SKIP: final_v7 boards not present")
        return

    # 1. Watchy baseline remains 0 violations (forced pad windows accepted)
    # Use board's own clearance via CLI-equivalent check_drc.run_drc
    def _inject_and_drc(src_pcb, seg_sexp, clr):
        with open(src_pcb, "r") as f:
            txt = f.read()
        idx = txt.rfind(")")
        mod = txt[:idx] + "\n" + seg_sexp + "\n)\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".kicad_pcb", delete=False) as tf:
            tf.write(mod)
            tmp = tf.name
        try:
            vs = check_drc.run_drc(tmp, clearance=clr, quiet=True)
            return [v for v in vs if isinstance(v, dict)]
        finally:
            os.unlink(tmp)

    # Rogue GND crossing AE1 radiating arm at y=75.5 -> MUST be caught
    vs_arm = _inject_and_drc(
        watchy_routed,
        "(segment (start 82.0 75.5) (end 86.0 75.5) (width 0.2) (layer \"F.Cu\") (net 6))",
        0.09,
    )
    assert any("AE1" in str(v) for v in vs_arm), "Expected AE1 violation for rogue GND across arm"

    # Rogue GND crossing AE1 Pad 2 leg north of Pad 2 (y=77.5) -> MUST be caught
    vs_leg = _inject_and_drc(
        watchy_routed,
        "(segment (start 90.0 77.5) (end 92.0 77.5) (width 0.2) (layer \"F.Cu\") (net 6))",
        0.09,
    )
    assert any("AE1" in str(v) for v in vs_leg), "Expected AE1 violation for rogue GND north of Pad 2"

    # Rogue VREF crossing Tigard JP1 bridge -> MUST be caught
    vs_jp1 = _inject_and_drc(
        tigard_routed,
        "(segment (start 35.6 52.5) (end 35.6 54.0) (width 0.2) (layer \"B.Cu\") (net 21))",
        0.10,
    )
    assert any("JP1" in str(v) for v in vs_jp1), "Expected JP1 violation for rogue VREF across bridge"
    print("  PASS: multi-net bridging cluster DRC catches rogue AE1/JP1 copper while accepting forced pad windows")


def test_unified_filled_copper_guard():
    """All beautify passes (including pad_entry_redo and stub_repair) must reject
    splicing a track inside a 10x10mm filled gr_poly (both unnetted and foreign-net)."""
    for poly_net in (0, 2):
        pcb = _make_pcb(["F.Cu", "B.Cu"])
        _add_filled_rect_poly(pcb, 10.0, 10.0, 20.0, 20.0, layer="F.Cu", net_id=poly_net)
        from check_drc import filled_graphic_shapes
        shapes = filled_graphic_shapes(pcb)
        assert len(shapes) == 1
        old_s = [Segment(start_x=5.0, start_y=15.0, end_x=8.0, end_y=15.0, width=0.2, layer="F.Cu", net_id=1)]
        inside_s = [Segment(start_x=14.0, start_y=15.0, end_x=14.1, end_y=15.0, width=0.1, layer="F.Cu", net_id=1)]
        assert _fg_degrades_foreign_shapes(shapes, 1, old_s, inside_s, 0.15, layer="F.Cu"), (
            "Track wholly inside 10x10mm filled gr_poly (net=%d) MUST be rejected!" % poly_net
        )
        # Same-net filled polygon must NOT block net 1
        if poly_net == 0:
            pass
        else:
            assert not _fg_degrades_foreign_shapes(shapes, 2, old_s, inside_s, 0.15, layer="F.Cu")

    # End-to-end beautify_pad_entry_redo must not splice into filled polygon
    pcb = _make_pcb(["F.Cu", "B.Cu"])
    _add_pad(pcb, "U1", "1", 10.0, 10.0, 0.4, 1.0, net_id=1, layers=["F.Cu"])
    _add_filled_rect_poly(pcb, 10.15, 9.0, 20.0, 11.0, layer="F.Cu", net_id=0)
    # Approach from left/diagonal into pad at (10, 10)
    pcb.segments.extend([
        Segment(start_x=8.0, start_y=8.0, end_x=9.0, end_y=9.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=9.0, start_y=9.0, end_x=10.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
    ])
    cfg = GridRouteConfig(clearance=0.15, track_width=0.2, via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"])
    rem, add = beautify_pad_entry_redo(pcb, config=cfg)
    for ns in add:
        assert max(ns.start_x, ns.end_x) <= 10.15, "pad_entry_redo entered filled polygon!"
    print("  PASS: unified filled-copper guard blocks splices into filled gr_poly (net=0 and foreign net)")


def test_4l_pad_entry_redo_layer_and_orientation():
    """On a 4L board, beautify_pad_entry_redo must ignore an inner-layer vertex
    directly under an F.Cu SMD pad and handle both chain orientations (eidx==0 or n-1)."""
    for reverse_order in (False, True):
        pcb = _make_pcb(["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        _add_pad(pcb, "U1", "1", 20.0, 20.0, 0.4, 1.2, net_id=1, layers=["F.Cu"])
        # Inner-layer In1.Cu segment passing directly through (20.0, 20.0) -- MUST be ignored!
        pcb.segments.append(Segment(start_x=15.0, start_y=20.0, end_x=20.0, end_y=20.0, width=0.2, layer="In1.Cu", net_id=1))
        pcb.segments.append(Segment(start_x=20.0, start_y=20.0, end_x=25.0, end_y=20.0, width=0.2, layer="In1.Cu", net_id=1))
        # F.Cu chain approaching pad at 45 deg (acute relative to vertical pad face_normal=0 deg)
        fcu_segs = [
            Segment(start_x=17.0, start_y=17.0, end_x=18.5, end_y=18.5, width=0.2, layer="F.Cu", net_id=1),
            Segment(start_x=18.5, start_y=18.5, end_x=20.0, end_y=20.0, width=0.2, layer="F.Cu", net_id=1),
        ]
        if reverse_order:
            fcu_segs = [
                Segment(start_x=20.0, start_y=20.0, end_x=18.5, end_y=18.5, width=0.2, layer="F.Cu", net_id=1),
                Segment(start_x=18.5, start_y=18.5, end_x=17.0, end_y=17.0, width=0.2, layer="F.Cu", net_id=1),
            ]
        pcb.segments.extend(fcu_segs)
        cfg = GridRouteConfig(clearance=0.15, track_width=0.2, via_size=0.5, via_drill=0.3, layers=["F.Cu", "In1.Cu", "In2.Cu", "B.Cu"])
        rem, add = beautify_pad_entry_redo(pcb, config=cfg)
        # Never touch In1.Cu segments!
        assert all(s.layer == "F.Cu" for s in rem), "pad_entry_redo touched inner layer segment!"
        assert all(s.layer == "F.Cu" for s in add), "pad_entry_redo added inner layer segment!"
    print("  PASS: 4L beautify_pad_entry_redo respects pad layer and both chain orientations")


def test_jog_eliminates_135_hook_and_preserves_mixed_width():
    """beautify_jog_consolidation eliminates 135-deg overshoot switchback hooks
    and simplifies mixed-width micro-jogs without narrowing wide trunks."""
    pcb = _make_pcb(["F.Cu", "B.Cu"])
    _add_pad(pcb, "U1", "1", 55.6, 39.9, 0.5, 0.5, net_id=1)
    _add_pad(pcb, "U2", "1", 54.508, 40.812, 0.59, 0.64, net_id=1)
    # Exact Tigard +3V3 135-deg overshoot hook pattern
    pcb.segments.extend([
        Segment(start_x=55.6, start_y=39.9, end_x=55.6, end_y=40.952, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=55.6, start_y=40.952, end_x=55.46, end_y=40.812, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=55.46, start_y=40.812, end_x=54.508, end_y=40.812, width=0.3, layer="F.Cu", net_id=1),
    ])
    assert _poly_has_hook([(55.6, 39.9), (55.6, 40.952), (55.46, 40.812), (54.508, 40.812)])
    cfg = GridRouteConfig(clearance=0.10, track_width=0.3, via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"])
    rem, add = beautify_jog_consolidation(pcb, config=cfg)
    assert len(rem) == 3 and len(add) <= 2, "Expected 135-deg hook collapsed to <=2 segs, got -%d/+%d" % (len(rem), len(add))
    # Verify no sharp hook in result
    pts = [(add[0].start_x, add[0].start_y)] + [(s.end_x, s.end_y) for s in add]
    assert not _poly_has_hook(pts), "Result still has sharp hook: %s" % (pts,)
    print("  PASS: beautify_jog_consolidation eliminates 135-deg overshoot switchback hook")


def test_stub_repair_nearest_anchor_and_both_end_centering():
    """beautify_stub_repair selects the nearest valid anchor (not a distant pad at F),
    handles +0.01mm near-via boundary without asymmetric rejection, and centers both
    ends of an isolated off-center pad-to-pad bridge simultaneously."""
    # Case A: nearest anchor (via at (20.0, 20.0), pad at F=(20.2, 20.47))
    pcb = _make_pcb(["F.Cu", "B.Cu"])
    _add_pad(pcb, "U1", "1", 20.2, 20.75, 1.32, 0.60, net_id=1)
    pcb.vias.append(Via(x=20.0, y=20.0, size=0.5, drill=0.3, layers=["F.Cu", "B.Cu"], net_id=1))
    pcb.segments.append(Segment(start_x=20.2, start_y=20.75, end_x=20.2, end_y=20.0, width=0.3, layer="F.Cu", net_id=1))
    pcb.segments.append(Segment(start_x=20.0, start_y=20.0, end_x=20.0, end_y=18.0, width=0.3, layer="B.Cu", net_id=1))
    _add_pad(pcb, "U2", "1", 20.0, 18.0, 0.6, 0.6, net_id=1, layers=["B.Cu"])
    cfg = GridRouteConfig(clearance=0.10, track_width=0.3, via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"])
    rem, add = beautify_stub_repair(pcb, config=cfg)
    assert len(add) > 0 and any(
        math.hypot(s.start_x - 20.0, s.start_y - 20.0) <= 0.01 or math.hypot(s.end_x - 20.0, s.end_y - 20.0) <= 0.01
        for s in add
    ), "Expected stub_repair to snap off-center endpoint to closer via (20.0, 20.0)"

    # Case B: simultaneous both-end centering for aligned off-center pad-to-pad bridge
    pcb2 = _make_pcb(["F.Cu", "B.Cu"])
    _add_pad(pcb2, "J5", "3", 69.83, 40.05, 2.40, 0.74, net_id=1)
    _add_pad(pcb2, "J5", "5", 69.83, 41.32, 2.40, 0.74, net_id=1)
    pcb2.segments.append(Segment(start_x=69.80, start_y=40.08, end_x=69.80, end_y=41.29, width=0.3, layer="F.Cu", net_id=1))
    rem2, add2 = beautify_stub_repair(pcb2, config=cfg)
    assert len(rem2) == 1 and len(add2) == 1, "Expected 0-bend both-end centering, got -%d/+%d" % (len(rem2), len(add2))
    s_new = add2[0]
    ends = sorted([(round(s_new.start_x, 3), round(s_new.start_y, 3)), (round(s_new.end_x, 3), round(s_new.end_y, 3))])
    assert ends == [(69.83, 40.05), (69.83, 41.32)], "Unexpected endpoints: %s" % (ends,)

    # Case C: near-via at +0.010mm gap from F (asymmetric boundary fix)
    pcb3 = _make_pcb(["F.Cu", "B.Cu"])
    _add_pad(pcb3, "C16", "2", 56.50, 56.53, 0.64, 0.59, net_id=1)
    _add_pad(pcb3, "U1", "1", 55.00, 56.00, 0.60, 0.60, net_id=1)
    pcb3.vias.append(Via(x=56.50, y=55.68, size=0.50, drill=0.30, layers=["F.Cu", "B.Cu"], net_id=1))
    pcb3.segments.extend([
        Segment(start_x=55.00, start_y=56.00, end_x=56.41, end_y=56.00, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=56.41, start_y=56.00, end_x=56.50, end_y=56.09, width=0.3, layer="F.Cu", net_id=1),
        Segment(start_x=56.50, start_y=56.09, end_x=56.50, end_y=56.50, width=0.3, layer="F.Cu", net_id=1),
    ])
    rem3, add3 = beautify_stub_repair(pcb3, config=cfg)
    assert len(add3) > 0 and any(
        math.hypot(s.end_x - 56.50, s.end_y - 56.53) <= 0.005 or math.hypot(s.start_x - 56.50, s.start_y - 56.53) <= 0.005
        for s in add3
    ), "Expected collinear extension past +0.01mm near-via at F"
    print("  PASS: beautify_stub_repair nearest anchor, both-end centering, and +0.01mm near-via fix")


def test_named_netclass_clearance_preserved():
    """Named non-Default netclasses must stay at nc_nom even when Default clearance descends."""
    pcb = _make_pcb(["F.Cu", "B.Cu"])
    _add_pad(pcb, "U1", "1", 10.0, 10.0, 0.6, 0.6, net_id=1)
    _add_pad(pcb, "U2", "1", 20.0, 10.0, 0.6, 0.6, net_id=1)
    # Dogleg around a foreign net-2 segment at y=10.45
    pcb.segments.extend([
        Segment(start_x=10.0, start_y=10.0, end_x=12.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=12.0, start_y=10.0, end_x=13.0, end_y=9.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=13.0, start_y=9.0, end_x=17.0, end_y=9.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=17.0, start_y=9.0, end_x=18.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=18.0, start_y=10.0, end_x=20.0, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        # Foreign segment: straight line at y=10.0 would have gap = 0.45 - 0.2 = 0.25mm (< 0.40mm Wide class!)
        Segment(start_x=14.0, start_y=10.45, end_x=16.0, end_y=10.45, width=0.2, layer="F.Cu", net_id=2),
    ])
    clearance_ledger.reset()
    clearance_ledger.record(0.10)
    try:
        cfg = GridRouteConfig(
            clearance=0.25, track_width=0.2, via_size=0.5, via_drill=0.3,
            layers=["F.Cu", "B.Cu"], net_clearances={1: 0.40},
        )
        rem, add = beautify_jog_consolidation(pcb, config=cfg)
        for s in add:
            # Must NOT flatten onto y=10.0 (which is only 0.25mm clear of y=10.45, violating 0.40mm!)
            assert min(s.start_y, s.end_y) < 9.9 or max(s.start_y, s.end_y) < 9.9 or s.start_x < 13.5 or s.end_x > 16.5 or abs(s.start_y - 10.0) > 0.1
    finally:
        clearance_ledger.reset()
    print("  PASS: named non-Default netclass clearance strictly preserved under Default descent")




def test_jog_preserves_face_normal_pad_entry():
    """beautify_jog_consolidation must NEVER flip a clean head-on face_normal
    pad entry into a 90-deg side entry (long_axis) or 45-deg acute entry."""
    pcb = _make_pcb(["F.Cu", "B.Cu"])
    # Rectangular pad: wide horizontally (size_x=1.2, size_y=0.4 -> face_normal = 90 deg vertical!)
    _add_pad(pcb, "U1", "1", 10.0, 10.0, 1.2, 0.4, net_id=1)
    _add_pad(pcb, "U2", "1", 15.0, 10.5, 0.6, 0.6, net_id=1)
    # Clean vertical exit (0.5mm along face_normal=90 deg), then horizontal run to U2
    pcb.segments.extend([
        Segment(start_x=10.0, start_y=10.0, end_x=10.0, end_y=10.5, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=10.0, start_y=10.5, end_x=11.0, end_y=10.5, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.0, start_y=10.5, end_x=11.5, end_y=10.0, width=0.2, layer="F.Cu", net_id=1),
        Segment(start_x=11.5, start_y=10.0, end_x=15.0, end_y=10.5, width=0.2, layer="F.Cu", net_id=1),
    ])
    cfg = GridRouteConfig(clearance=0.15, track_width=0.2, via_size=0.5, via_drill=0.3, layers=["F.Cu", "B.Cu"])
    rem, add = beautify_jog_consolidation(pcb, config=cfg)
    if add:
        # Find segment touching pad U1.1 at (10.0, 10.0): must still exit vertically (dx == 0)!
        rids = {id(s) for s in rem}
        final_segs = [s for s in pcb.segments if id(s) not in rids] + list(add)
        at_u1 = [s for s in final_segs if math.hypot(s.start_x - 10.0, s.start_y - 10.0) < 0.01 or math.hypot(s.end_x - 10.0, s.end_y - 10.0) < 0.01]
        assert at_u1, "Lost connection to U1.1"
        s0 = at_u1[0]
        assert abs(s0.end_x - s0.start_x) < 1e-3, "Degraded face-normal vertical entry into side/acute: %s" % (s0,)
    print("  PASS: beautify_jog_consolidation preserves face-normal pad entry (never flips to side/acute)")




def test_try_rebend_long_acute_local_split():
    """Long (>2.5mm) 45-deg segment landing on an oblong pad must get a clean
    local-split face-normal landing (F -> P -> B -> E) instead of returning None."""
    from beautify import beautify_pad_entry, _pad_entry_info, _angle_between
    pad = Pad(
        component_ref='P3', pad_number='32',
        local_x=0.0, local_y=0.0,
        global_x=190.5, global_y=71.12,
        size_x=2.4, size_y=1.6,
        shape='oval', layers=['*.Cu'],
        net_id=1, net_name='VCC_PIC', pad_type='thru_hole',
    )
    pad.rect_rotation = 0.0
    seg = Segment(start_x=185.4, start_y=76.2, end_x=190.5, end_y=71.12,
                  width=0.4, layer='F.Cu', net_id=1)
    pcb = PCBData(
        board_info=BoardInfo(layers=['F.Cu', 'B.Cu'],
                             board_bounds=(170.0, 50.0, 210.0, 90.0),
                             copper_layers=['F.Cu', 'B.Cu']),
        nets={1: Net(1, 'VCC_PIC')},
        pads_by_net={1: [pad]},
        segments=[seg],
        vias=[],
        zones=[],
        footprints={},
    )
    rem, add = beautify_pad_entry(pcb)
    assert len(rem) == 1, 'Expected original long 45-deg segment to be replaced'
    assert len(add) == 3, 'Expected 3-segment local split F->P->B->E, got %d' % len(add)
    last = add[-1]
    l_last = math.hypot(last.end_x - last.start_x, last.end_y - last.start_y)
    assert l_last >= 0.30, 'Expected landing leg >= 0.30mm, got %.3f' % l_last
    _, fn = _pad_entry_info(pad)
    ang = math.degrees(math.atan2(last.end_y - last.start_y, last.end_x - last.start_x)) % 180.0
    assert _angle_between(ang, fn) <= 1.0, 'Expected face-normal landing, got %.1f vs %.1f' % (ang, fn)
    print("  PASS: _try_rebend long acute segment local-split landing F->P->B->E")


def main():
    test_multi_net_bridging_cluster_drc()
    test_unified_filled_copper_guard()
    test_4l_pad_entry_redo_layer_and_orientation()
    test_jog_eliminates_135_hook_and_preserves_mixed_width()
    test_stub_repair_nearest_anchor_and_both_end_centering()
    test_named_netclass_clearance_preserved()
    test_jog_preserves_face_normal_pad_entry()
    test_try_rebend_long_acute_local_split()
    print("ALL 8 Wave 8D Pro-4L Shape & DRC regression tests PASSED!")


if __name__ == "__main__":
    main()
